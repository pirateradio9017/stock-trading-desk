"""M3 Research Engine: stateful governance, Gemini causal synthesis, and 6-dim self-audit."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import re
from typing import Literal

from src.ingestion import IngestionBundle
from src.models.schemas import MainlineItem, RedTeamReview, StateResponse, ThemeComparison, WatchGate
from src.research.analyst import (
    ResearchDraft,
    SynthesisOutput,
    build_deterministic_draft,
    build_research_context,
    run_red_team_verifier,
    synthesize_research_state,
)
from src.research.auditor import AuditCheck, AuditReport, audit_and_repair_state
from src.config import TZ_CN, TZ_ET
from src.research.evolution import (
    EVAL_HORIZON_SESSIONS,
    EVOLUTION_RULES_VERSION,
    _make_publish_batch_id,
    _run_causal_walkforward_replay,
    evaluate_and_calibrate_evolution,
    prepare_cycle_predictions,
    record_cycle_predictions,
)
from src.storage import commit_research_batch
from src.research.macro_regime_signals import build_macro_regime_signals
from src.research.quant_signals import (
    compute_symbol_quant_profile,
    evaluate_macro_environment,
    evaluate_quant_guard,
)
from src.research.rotation import THEMES, overseas_watch, ranked_baskets, rotation_candidates
from src.research.setups import build_anchor_reviews, build_setups
from src.research.state_machine import (
    GovernanceDecision,
    default_state_path,
    evaluate_governance_window,
    evolve_state,
    load_previous_state,
    save_state,
)


@dataclass
class ResearchResult:
    """Complete output of one M3 research cycle."""

    state: StateResponse
    audit: AuditReport
    governance: GovernanceDecision
    engine_mode: Literal["gemini", "deepseek", "deterministic_fallback"]
    model_used: str
    fallback_reason: str = ""
    saved_path: Path | None = None


def _carry_forward_red_team_review(
    prev_state: StateResponse | None,
    now_utc: datetime,
) -> RedTeamReview | None:
    """Preserve the latest post-close Red-Team Verifier audit across non-rebalance cycles (<24h)."""
    if prev_state is None or prev_state.red_team_review is None:
        return None
    as_of = prev_state.red_team_review.as_of.strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?", as_of)
    if not m:
        return None
    try:
        dt_cn = datetime(
            int(m.group(1)),
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
            int(m.group(6) or 0),
            tzinfo=TZ_CN,
        )
        age_sec = (now_utc.astimezone(timezone.utc) - dt_cn.astimezone(timezone.utc)).total_seconds()
        if -300.0 <= age_sec <= 86_400.0:
            return prev_state.red_team_review
    except ValueError:
        return None
    return None


def _build_meta_watch_gates(
    mainlines: list[MainlineItem],
    market: Any,
) -> list[WatchGate]:
    """Extract structured M1-M5 live price gates for co-located Stock Scout Desk bridge (Contract C-05)."""
    gates: list[WatchGate] = []
    seen: set[tuple[str, str]] = set()
    for m in mainlines[:5]:
        if m.ruler_status != "anchored" or m.flip is None or m.accel is None:
            continue
        sym = (m.anchor_sym or "").strip().upper()
        if not sym:
            continue
        q = market.get_quote(sym) if hasattr(market, "get_quote") else None
        px = float(q.price) if (q and q.price is not None and q.price > 0) else None
        if px is not None and not (0 < m.flip < px < m.accel):
            continue
        if not (0 < m.flip < m.accel):
            continue
        if (sym, "hold_above") not in seen:
            gates.append(WatchGate(symbol=sym, op="hold_above", level=round(float(m.flip), 4)))
            seen.add((sym, "hold_above"))
        if (sym, "break_above") not in seen:
            gates.append(WatchGate(symbol=sym, op="break_above", level=round(float(m.accel), 4)))
            seen.add((sym, "break_above"))
        if len(gates) >= 10:
            break
    return gates[:10]


def _sync_stance_with_setups(meta: Any, setups: list[Any], *, engine_mode: str, portfolio_pct: int | None) -> Any:
    if engine_mode not in ("deepseek", "gemini"):
        return meta
    total_alloc = int(round(sum(s.position_pct for s in setups if s.position_pct > 0)))
    if total_alloc > 0 or portfolio_pct == 0:
        clean_stance = re.sub(r"^\d+%\s*(?:研究)?仓位\s*[·|｜:：-]\s*", "", meta.stance.strip()).strip()
        return meta.model_copy(update={"stance": f"{total_alloc}% 仓位 · {clean_stance}"})
    return meta


async def run_research_cycle(
    bundle: IngestionBundle,
    *,
    state_path: Path | None = None,
    persist: bool = True,
    force_rebalance: bool = False,
    use_llm: bool = True,
    models: tuple[str, ...] | None = None,
    timeout_sec: float = 35.0,
    enable_verifier: bool | None = None,
    fast_event_mode: bool = False,
    event_context: str = "",
) -> ResearchResult:
    """Execute full M3 pipeline: load prev -> govern -> synthesize -> evolve -> audit -> save."""
    target_path = state_path or default_state_path()
    prev_state = load_previous_state(target_path)
    now_utc = bundle.fetched_at_utc

    governance = evaluate_governance_window(
        now_utc,
        has_prev_state=prev_state is not None,
        force_rebalance=force_rebalance,
    )

    replay_entries = _run_causal_walkforward_replay(
        bundle.market,
        window_days=20,
        horizon=EVAL_HORIZON_SESSIONS,
    )
    # Evaluate in memory first (persist=False) so ledger NEVER commits ahead of validated state.json.
    pre_evolution, cal_map = evaluate_and_calibrate_evolution(
        bundle.market,
        prev_state,
        state_path=target_path,
        persist=False,
        replay_entries=replay_entries,
    )

    synthesis = await synthesize_research_state(
        bundle,
        prev_state,
        governance,
        use_llm=use_llm,
        models=models,
        timeout_sec=timeout_sec,
        evolution_summary=pre_evolution,
        fast_event_mode=fast_event_mode,
        event_context=event_context,
    )

    if use_llm and prev_state is not None and synthesis.engine_mode == "deterministic_fallback":
        raise RuntimeError("Model unavailable; preserving previous accepted research: " + synthesis.fallback_reason)

    evolved = evolve_state(
        synthesis.draft_state,
        prev_state,
        governance,
        now_utc,
        bundle.market,
        history_note=synthesis.history_note,
        evolution_summary=pre_evolution,
    )
    ranks = ranked_baskets(bundle.market)
    use_llm_candidates = (
        synthesis.engine_mode in ("deepseek", "gemini")
        and len(evolved.candidates) == 6
        and any((c.r5 != 0.0 or c.r20 != 0.0) for c in evolved.candidates)
        and not all("QQQ:" in c.stocks and "SPY:" in c.stocks for c in evolved.candidates)
    )
    if len(ranks) >= 6:
        candidates = (
            evolved.candidates
            if use_llm_candidates
            else rotation_candidates(
                ranks,
                evolved.mainlines,
                prev_state.candidates if prev_state else [],
                now_utc.astimezone(TZ_ET).date().isoformat(),
                market=bundle.market,
            )
        )
        sig = bundle.market.live.session_rotation
        note = f"美股收盘动量截至 {ranks[0]['as_of']} · {len(ranks)}/{len(THEMES)} 个主题数据齐全（1日40%/5日45%/20日15%相对标普加权，展示前六）。"
        if sig and sig.themes and sig.themes[0].name != ranks[0]["name"]:
            stage = "夜盘" if sig.session == "NIGHT_SESSION" else ("盘前" if sig.session == "PRE_MARKET" else "盘中")
            note = (
                f"口径对照：当下{stage}实时领涨为「{sig.themes[0].name}」（{sig.themes[0].change:+.2f}%）；"
                f"多日收盘动量截至 {ranks[0]['as_of']} 榜首为「{ranks[0]['name']}」（5日 {ranks[0]['r5']:+.2f}%），可在上方展开查看全部主题 RRG 象限。"
            )
    else:
        candidates = evolved.candidates if use_llm_candidates else (prev_state.candidates if prev_state else evolved.candidates)
        note = f"本轮仅 {len(ranks)}/{len(THEMES)} 个主题数据齐全，暂停横向排名。" + ("展示研究候补席位。" if use_llm_candidates else ("展示上期候补。" if prev_state else "展示初始研究候补。"))
    macro_env = evaluate_macro_environment(bundle.market, fred_metrics=bundle.primary.fred_metrics)
    macro_regime_signals = build_macro_regime_signals(
        bundle.market,
        fred_metrics=bundle.primary.fred_metrics,
        fred_history=bundle.primary.fred_history,
    )
    sec_funds = bundle.primary.sec_fundamentals
    initial_setups = build_setups(
        evolved.mainlines,
        bundle.market,
        macro_budget_pct=macro_env.risk_budget_pct,
        sec_fundamentals=sec_funds,
        calibration_map=cal_map,
        candidates=candidates,
        llm_setup_hints=synthesis.setup_hints,
        target_portfolio_pct=synthesis.portfolio_pct,
    )
    meta_pre_audit = _sync_stance_with_setups(
        evolved.meta.model_copy(
            update={
                "brief_session": bundle.market.live.marketSession,
                "watch_gates": _build_meta_watch_gates(evolved.mainlines, bundle.market),
            }
        ),
        initial_setups,
        engine_mode=synthesis.engine_mode,
        portfolio_pct=synthesis.portfolio_pct,
    )
    evolved = evolved.model_copy(
        update={
            "meta": meta_pre_audit,
            "candidates": candidates,
            "rotation_note": note,
            "session_rotation": bundle.market.live.session_rotation,
            "macro_regime_signals": macro_regime_signals,
            "theme_comparison": [
                ThemeComparison(
                    name=r["name"],
                    members=list(r["members"]),
                    as_of=r["as_of"],
                    r5=r["r5"],
                    r20=r["r20"],
                    excess5=r["rs5"],
                    rrg_quadrant=r.get("rrg_quadrant"),
                    rrg_rs_ratio=r.get("rrg_rs_ratio"),
                    rrg_rs_momentum=r.get("rrg_rs_momentum"),
                )
                for r in ranks
            ],
            "overseas_watch": overseas_watch(bundle.market),
            "setups": initial_setups,
            "anchor_reviews": build_anchor_reviews(evolved.mainlines, bundle.market, governance),
        }
    )

    audited_state, audit_report = audit_and_repair_state(
        evolved,
        bundle,
        engine_mode=synthesis.engine_mode,
        model_used=synthesis.model_used,
        prev_state=prev_state,
    )

    if not audit_report.passed:
        raise ValueError("Research audit rejected publication: " + audit_report.summary)

    # P1-1: Only rebuild setups if audit repaired mainlines or candidates, and ALWAYS re-audit after any rebuild
    # so final setups and meta.stance never bypass audit_and_repair_state.
    need_setup_rebuild = (
        audited_state.mainlines != evolved.mainlines
        or audited_state.candidates != evolved.candidates
    )
    if need_setup_rebuild:
        rebuilt_setups = build_setups(
            audited_state.mainlines,
            bundle.market,
            macro_budget_pct=macro_env.risk_budget_pct,
            sec_fundamentals=sec_funds,
            calibration_map=cal_map,
            candidates=audited_state.candidates,
            llm_setup_hints=synthesis.setup_hints,
            target_portfolio_pct=synthesis.portfolio_pct,
        )
        rebuilt_meta = _sync_stance_with_setups(
            audited_state.meta.model_copy(
                update={
                    "brief_session": bundle.market.live.marketSession,
                    "watch_gates": _build_meta_watch_gates(audited_state.mainlines, bundle.market),
                }
            ),
            rebuilt_setups,
            engine_mode=synthesis.engine_mode,
            portfolio_pct=synthesis.portfolio_pct,
        )
        audited_state = audited_state.model_copy(
            update={
                "meta": rebuilt_meta,
                "setups": rebuilt_setups,
                "anchor_reviews": build_anchor_reviews(audited_state.mainlines, bundle.market, governance),
            }
        )
        audited_state, audit_report = audit_and_repair_state(
            audited_state,
            bundle,
            engine_mode=synthesis.engine_mode,
            model_used=synthesis.model_used,
            prev_state=prev_state,
        )
        if not audit_report.passed:
            raise ValueError("Research audit rejected post-rebuild publication: " + audit_report.summary)

    # P3: Optional read-only cross-provider Verifier Lite during post-close rebalance (never blocks publish).
    # Unify DESK_ENABLE_RED_TEAM_VERIFIER (primary) with legacy alias DESK_ENABLE_VERIFIER so disabling via
    # env cleanly carries forward prior red_team_review instead of invoking verifier and clearing it to None.
    env_verifier_raw = os.getenv("DESK_ENABLE_RED_TEAM_VERIFIER")
    if env_verifier_raw is None or not env_verifier_raw.strip():
        env_verifier_raw = os.getenv("DESK_ENABLE_VERIFIER", "auto")
    env_verifier = env_verifier_raw.strip().lower()
    should_verify = (
        use_llm
        and synthesis.engine_mode in ("deepseek", "gemini")
        and (
            enable_verifier is True
            or (
                enable_verifier is None
                and env_verifier not in {"0", "false", "no", "off"}
                and prev_state is not None
                and (governance.window == "REBALANCE_WINDOW" or force_rebalance)
            )
        )
    )
    red_team_review: RedTeamReview | None = None
    carried_review = False
    red_team_status: dict[str, Any] = {
        "status": "NOT_SCHEDULED",
        "reason": f"window={governance.window}",
        "basis_batch_id": "",
        "stale": False,
    }
    if should_verify:
        red_team_review = await run_red_team_verifier(
            audited_state,
            bundle,
            governance,
            primary_engine=synthesis.engine_mode,
            timeout_sec=min(25.0, timeout_sec),
            evolution_summary=pre_evolution,
            force_enable=(enable_verifier is True),
        )
        if red_team_review is not None:
            red_team_status = {
                "status": "COMPLETED",
                "reason": "verified_current_cycle",
                "basis_batch_id": "",
                "stale": False,
            }
        else:
            red_team_review = None
            carried_review = False
            red_team_status = {
                "status": "RUN_FAILED",
                "reason": "verifier_unavailable_or_failed",
                "basis_batch_id": "",
                "stale": True,
            }
    else:
        red_team_review = _carry_forward_red_team_review(prev_state, now_utc)
        carried_review = red_team_review is not None
        if env_verifier in {"0", "false", "no", "off"}:
            red_team_status = {
                "status": "CARRIED_FORWARD" if carried_review else "DISABLED_BY_CONFIG",
                "reason": "disabled_by_env",
                "basis_batch_id": str((prev_state.evolution.publish_batch_id if (prev_state and prev_state.evolution) else "") or ""),
                "stale": not carried_review,
            }
        else:
            red_team_status = {
                "status": "CARRIED_FORWARD" if carried_review else "NOT_SCHEDULED",
                "reason": f"window={governance.window}",
                "basis_batch_id": str((prev_state.evolution.publish_batch_id if (prev_state and prev_state.evolution) else "") or ""),
                "stale": False,
            }

    meta_final = audited_state.meta.model_copy(
        update={
            "brief_session": bundle.market.live.marketSession,
            "watch_gates": _build_meta_watch_gates(audited_state.mainlines, bundle.market),
        }
    )
    if red_team_review is not None:
        tag = "红队冷审(延续)" if carried_review else "红队冷审"
        meta_final = meta_final.model_copy(
            update={"self_review": f"{meta_final.self_review} | {tag}: {red_team_review.verdict}"}
        )

    pre_evo_state = audited_state.model_copy(
        update={
            "meta": meta_final,
            "red_team_review": red_team_review,
            "red_team_status": red_team_status,
        }
    )
    publish_batch_id = _make_publish_batch_id(pre_evo_state, now_utc)
    if red_team_status["status"] == "COMPLETED":
        red_team_status["basis_batch_id"] = publish_batch_id
    build_meta = {
        "data_batch_id": publish_batch_id,
        "generated_at_utc": now_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "build_sha": os.getenv("DESK_BUILD_SHA", "").strip() or "local",
        "rules_version": EVOLUTION_RULES_VERSION,
    }
    final_evolution, ledger_payload = prepare_cycle_predictions(
        pre_evo_state,
        bundle.market,
        state_path=target_path,
        prev_state=prev_state,
        replay_entries=replay_entries,
        publish_batch_id=publish_batch_id,
    )

    # Validate final StateResponse completely BEFORE touching disk so failed validation never leaves orphaned ledger entries.
    audited_state = StateResponse.model_validate(
        pre_evo_state.model_copy(
            update={
                "evolution": final_evolution,
                "red_team_status": red_team_status,
                "build_meta": build_meta,
            }
        ).model_dump(mode="json")
    )

    saved: Path | None = None
    if persist:
        if target_path.name == "state.json":
            commit_research_batch(
                target_path.parent,
                batch_id=publish_batch_id,
                rules_version=final_evolution.rules_version or EVOLUTION_RULES_VERSION,
                state_payload=audited_state.model_dump(mode="json"),
                ledger_payload=ledger_payload,
                ledger_sha256=final_evolution.ledger_sha256,
            )
            saved = target_path
        else:
            saved = save_state(audited_state, target_path)

    return ResearchResult(
        state=audited_state,
        audit=audit_report,
        governance=governance,
        engine_mode=synthesis.engine_mode,
        model_used=synthesis.model_used,
        fallback_reason=synthesis.fallback_reason,
        saved_path=saved,
    )


__all__ = [
    "AuditCheck",
    "AuditReport",
    "GovernanceDecision",
    "ResearchDraft",
    "ResearchResult",
    "SynthesisOutput",
    "audit_and_repair_state",
    "build_deterministic_draft",
    "build_research_context",
    "default_state_path",
    "evaluate_governance_window",
    "evolve_state",
    "load_previous_state",
    "run_research_cycle",
    "save_state",
    "synthesize_research_state",
]
