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
)
from src.storage import commit_research_batch
from src.research.macro_regime_signals import build_macro_regime_signals
from src.research.quant_signals import (
    evaluate_macro_environment,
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


DEFAULT_SCOUT_US_BRIDGE_PATH = Path("/opt/stock-scout-desk/data/scout_us_bridge.json")


def load_scout_us_bridge(
    *,
    max_age_hours: float = 18.0,
    max_picks: int = 5,
    now_utc: datetime | None = None,
) -> list[dict[str, object]]:
    """Read-only lightweight cross-desk bridge: ingest up to 5 vetted US picks from Stock Scout Desk.

    Strictly observation-only hints (`alloc_pct=0.0`): never bypasses Trading Desk risk gates,
    mainline ownership, or portfolio allocation caps, and silently returns [] if absent or stale.
    """
    import json as _json

    raw_path = os.getenv("DESK_SCOUT_BRIDGE_PATH", "").strip()
    bridge_path = Path(raw_path) if raw_path else DEFAULT_SCOUT_US_BRIDGE_PATH
    if not bridge_path.is_file():
        return []
    try:
        ref_now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        payload = _json.loads(bridge_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return []
        gen_raw = str(payload.get("generated_at") or "").strip()
        event_ts: float | None = None
        if gen_raw:
            try:
                norm_iso = gen_raw[:-1] + "+00:00" if gen_raw.endswith("Z") else gen_raw
                dt_gen = datetime.fromisoformat(norm_iso)
                if dt_gen.tzinfo is None:
                    dt_gen = dt_gen.replace(tzinfo=timezone.utc)
                event_ts = dt_gen.astimezone(timezone.utc).timestamp()
            except ValueError:
                event_ts = None
        basis_ts = event_ts if event_ts is not None else bridge_path.stat().st_mtime
        delta_sec = ref_now.timestamp() - basis_ts
        if delta_sec < -300.0 or (delta_sec / 3600.0) > max_age_hours:
            return []
        picks = payload.get("picks")
        if not isinstance(picks, list):
            return []
        cap = max(1, min(8, int(max_picks)))
        valid: list[dict[str, object]] = []
        seen: set[str] = set()
        for item in picks:
            if not isinstance(item, dict):
                continue
            sym = str(item.get("symbol") or "").strip().upper()
            if not re.fullmatch(r"[A-Z]{1,5}(?:[.-][A-Z]{1,2})?", sym) or sym in seen:
                continue
            seen.add(sym)
            row_hint: dict[str, object] = {
                "symbol": sym,
                "role_label": str(item.get("role_label") or "筛选台全池精选").strip()[:28],
                "catalyst_thesis": str(item.get("catalyst_thesis") or item.get("short_call") or "").strip()[:140],
                "valuation_tag": str(item.get("valuation_tag") or "").strip()[:48],
                "alloc_pct": 0.0,
            }
            for opt_k in (
                "forward_pe",
                "reference_forward_pe",
                "forward_pe_discount_pct",
                "quality_grade",
                "roe_pct",
                "fcf_to_assets_pct",
                "rev_yoy_pct",
            ):
                if item.get(opt_k) is not None:
                    row_hint[opt_k] = item[opt_k]
            valid.append(row_hint)
            if len(valid) >= cap:
                break
        return valid
    except Exception:
        return []


def _parse_syms_from_stocks_field(stocks: str) -> list[str]:
    out: list[str] = []
    for chunk in re.split(r"[,，、;；|]", str(stocks or "")):
        sym = chunk.partition(":")[0].strip().upper()
        if sym and re.fullmatch(r"[A-Z0-9.^=-]{1,10}", sym) and sym not in out:
            out.append(sym)
    return out


def _deduplicate_candidates_against_mainlines(
    candidates: list[object],
    mainlines: list[MainlineItem],
    fallback_candidates: list[object],
) -> list[object]:
    """Ensure C1-C6 substitute bench never clones active M1-M5 mainlines (e.g. C5/C6 duplicating M5/M4)."""
    from src.models.schemas import CandidateItem

    ml_anchors = {(m.anchor_sym or "").strip().upper() for m in mainlines if m.anchor_sym}
    ml_sets = [
        set([m.anchor_sym.strip().upper(), *_parse_syms_from_stocks_field(m.stocks)]) - {""}
        for m in mainlines
    ]

    def _overlaps_mainline(cand: CandidateItem) -> bool:
        c_syms = set(_parse_syms_from_stocks_field(cand.stocks))
        if not c_syms:
            return False
        if c_syms & ml_anchors and len(c_syms & ml_anchors) * 2 >= min(2, len(c_syms)):
            return True
        for m_set in ml_sets:
            if m_set and len(c_syms & m_set) * 2 >= min(len(c_syms), len(m_set)):
                return True
        return False

    kept: list[CandidateItem] = []
    seen_names: set[str] = set()
    kept_sym_sets: list[set[str]] = []

    def _overlaps_kept(c_syms: set[str]) -> bool:
        if not c_syms:
            return False
        for k_set in kept_sym_sets:
            overlap = len(c_syms & k_set)
            if overlap and overlap * 2 >= min(len(c_syms), len(k_set)):
                return True
        return False

    for raw_c in list(candidates) + list(fallback_candidates):
        if not isinstance(raw_c, CandidateItem):
            continue
        if _overlaps_mainline(raw_c):
            continue
        c_syms = set(_parse_syms_from_stocks_field(raw_c.stocks))
        norm_name = raw_c.name.strip()
        if norm_name in seen_names or _overlaps_kept(c_syms):
            continue
        seen_names.add(norm_name)
        if c_syms:
            kept_sym_sets.append(c_syms)
        kept.append(raw_c)
        if len(kept) >= 6:
            break

    if len(kept) < 6:
        for raw_c in list(fallback_candidates) + list(candidates):
            if not isinstance(raw_c, CandidateItem):
                continue
            c_syms = set(_parse_syms_from_stocks_field(raw_c.stocks))
            if raw_c.name.strip() not in seen_names and not _overlaps_kept(c_syms):
                seen_names.add(raw_c.name.strip())
                if c_syms:
                    kept_sym_sets.append(c_syms)
                kept.append(raw_c)
                if len(kept) >= 6:
                    break

    return [c.model_copy(update={"id": f"C{idx}"}) for idx, c in enumerate(kept[:6], start=1)]


_HOLDING_FRAME_RE = re.compile(r"锁定|持仓|重仓|配置|底仓|骨架|持有|主攻|实配")
_WATCH_QUALIFIER_RE = re.compile(r"0%|盯盘|观察|观望|回踩|突破|验证|待确认")


def _build_ledger_aligned_stance(
    setups: list[Any],
    mainlines: list[MainlineItem] | None = None,
) -> str:
    """Deterministic SSOT stance: exact non-zero holdings + M1-M3 offensive watch focus."""
    ml_alloc: dict[str, int] = {f"M{i}": 0 for i in range(1, 6)}
    indep_alloc = 0
    nonzero_items: list[tuple[int, str, str]] = []
    for s in setups:
        pct = int(round(float(getattr(s, "position_pct", 0.0) or 0.0)))
        if pct <= 0:
            continue
        sym = str(getattr(s, "symbol", "") or "").upper()
        ml_id = str(getattr(s, "mainline", "") or "").upper()
        if ml_id in ml_alloc:
            ml_alloc[ml_id] += pct
        else:
            indep_alloc += pct
        nonzero_items.append((pct, sym, ml_id))

    nonzero_items.sort(key=lambda it: (-it[0], it[1]))
    total_alloc = sum(it[0] for it in nonzero_items)
    if nonzero_items:
        holding_bits = [f"{sym} {pct}%" for pct, sym, _ in nonzero_items]
        ranked_mls = [ml for ml, pct in sorted(ml_alloc.items(), key=lambda kv: (-kv[1], kv[0])) if pct > 0]
        if ranked_mls:
            ml_bits = [f"{ml}({ml_alloc[ml]}%)" for ml in ranked_mls[:3]]
            if indep_alloc > 0:
                ml_bits.append(f"独立({indep_alloc}%)")
            alloc_detail = " + ".join(holding_bits) + " · " + "/".join(ml_bits)
        else:
            alloc_detail = " + ".join(holding_bits)
    else:
        alloc_detail = "全现金观望"

    watch_bits: list[str] = []
    if mainlines:
        core_mls = [m for m in mainlines if str(getattr(m, "id", "")).upper() in {"M1", "M2", "M3"}]
        if not core_mls:
            core_mls = list(mainlines[:3])
        for m in core_mls[:3]:
            anchor = str(getattr(m, "anchor_sym", "") or "").strip().upper()
            accel = getattr(m, "accel", None)
            flip = getattr(m, "flip", None)
            if accel is not None and flip is not None:
                trig = f"破${float(accel):.2f}/守${float(flip):.2f}"
            elif accel is not None:
                trig = f"破${float(accel):.2f}"
            elif flip is not None:
                trig = f"守${float(flip):.2f}"
            else:
                trig = "等放量突破"
            watch_bits.append(f"{m.id} {anchor} {trig}" if anchor else f"{m.id} {trig}")
    else:
        zero_mls = [ml for ml in ("M1", "M2", "M3", "M4", "M5") if ml_alloc[ml] == 0]
        zero_syms = [
            str(getattr(s, "symbol", "") or "").upper()
            for s in setups
            if int(round(float(getattr(s, "position_pct", 0.0) or 0.0))) <= 0
            and str(getattr(s, "category", "") or "") != "avoid"
            and str(getattr(s, "conviction_tier", "") or "") != "D"
        ]
        if zero_mls:
            watch_bits.append(f"{'/'.join(zero_mls[:3])}暂0%观望")
        if zero_syms:
            watch_bits.append("/".join(zero_syms[:3]) + "待触发")

    watch_focus = " / ".join(watch_bits) if watch_bits else "M1–M3核心锚点待右侧放量触发"
    return f"当前配置 {total_alloc}%（{alloc_detail}）· 主线进攻盯盘（{watch_focus}）"


def _reconcile_stance_clause_with_allocations(
    clean_stance: str,
    setups: list[Any],
    mainlines: list[MainlineItem] | None = None,
) -> tuple[str, bool]:
    """Eliminate factual contradictions between LLM narrative stance and actual setup allocations.

    Returns (reconciled_text, overwritten_with_ssot_template).
    """
    ml_alloc: dict[str, int] = {f"M{i}": 0 for i in range(1, 6)}
    indep_alloc = 0
    nonzero_syms: list[str] = []
    zero_syms: list[str] = []
    for s in setups:
        sym = str(getattr(s, "symbol", "") or "").strip().upper()
        pct = int(round(float(getattr(s, "position_pct", 0.0) or 0.0)))
        if pct > 0:
            if sym:
                nonzero_syms.append(sym)
            ml_id = str(getattr(s, "mainline", "") or "").upper()
            if ml_id in ml_alloc:
                ml_alloc[ml_id] += pct
            else:
                indep_alloc += pct
        elif sym:
            zero_syms.append(sym)

    ranked_mls = [ml for ml, pct in sorted(ml_alloc.items(), key=lambda kv: (-kv[1], kv[0])) if pct > 0]
    if not ranked_mls and indep_alloc <= 0:
        return clean_stance, False

    # (1) M-line narrative conflict (claiming 0% M-line is offensive base, or >=6% M-line is avoid)
    has_ml_conflict = False
    for m_pair in re.finditer(r"(M[1-5])(?:\s*[/、与和]\s*(M[1-5]))?\s*为\s*(进攻|主攻|核心|底仓|减持|规避|回避)", clean_stance):
        m_ids = [g for g in (m_pair.group(1), m_pair.group(2)) if g]
        role_kw = m_pair.group(3)
        if role_kw in ("进攻", "主攻", "核心", "底仓") and any(ml_alloc.get(mid, 0) == 0 for mid in m_ids):
            has_ml_conflict = True
            break
        if role_kw in ("减持", "规避", "回避") and any(ml_alloc.get(mid, 0) >= 6 for mid in m_ids):
            has_ml_conflict = True
            break

    # (2) Missing ANY actual non-zero holding ticker from stance
    upper_stance = clean_stance.upper()
    missing_holding = any(
        not re.search(rf"(?<![A-Z0-9]){re.escape(sym)}(?![A-Z0-9])", upper_stance)
        for sym in nonzero_syms
    )

    # (3) Portraying ANY 0%-weight watch ticker as active holding/skeleton
    zero_as_holding = False
    for clause in re.split(r"[·|｜；;，,。]", clean_stance):
        if not clause.strip():
            continue
        clause_u = clause.upper()
        mentioned_zero = [
            sym
            for sym in zero_syms
            if re.search(rf"(?<![A-Z0-9]){re.escape(sym)}(?![A-Z0-9])", clause_u)
        ]
        if mentioned_zero and _HOLDING_FRAME_RE.search(clause) and not _WATCH_QUALIFIER_RE.search(clause):
            zero_as_holding = True
            break

    if has_ml_conflict or missing_holding or zero_as_holding:
        return _build_ledger_aligned_stance(setups, mainlines=mainlines), True

    return clean_stance, False


def _sync_stance_with_setups(
    meta: Any,
    setups: list[Any],
    *,
    mainlines: list[MainlineItem] | None = None,
    engine_mode: str,
    portfolio_pct: int | None,
) -> Any:
    if engine_mode not in ("deepseek", "gemini"):
        return meta
    total_alloc = int(round(sum(s.position_pct for s in setups if s.position_pct > 0)))
    if total_alloc > 0 or portfolio_pct == 0:
        clean_stance = re.sub(r"^(?:当前配置\s*)?\d+%\s*(?:(?:研究)?仓位\s*[·|｜:：-]\s*)?", "", meta.stance.strip()).strip()
        reconciled, overwritten = _reconcile_stance_clause_with_allocations(
            clean_stance,
            setups,
            mainlines=mainlines,
        )
        if overwritten:
            return meta.model_copy(update={"stance": reconciled})
        return meta.model_copy(update={"stance": f"{total_alloc}% 仓位 · {reconciled}"})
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
        det_pool = rotation_candidates(
            ranks,
            evolved.mainlines,
            prev_state.candidates if prev_state else [],
            now_utc.astimezone(TZ_ET).date().isoformat(),
            market=bundle.market,
            limit=None,
        )
        candidates = _deduplicate_candidates_against_mainlines(
            evolved.candidates if use_llm_candidates else [],
            evolved.mainlines,
            det_pool,
        )  # type: ignore[assignment]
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
    merged_hints: dict[str, dict[str, object]] = {}
    for sb_item in load_scout_us_bridge(now_utc=now_utc):
        sb_sym = str(sb_item.get("symbol") or "").upper()
        if sb_sym:
            merged_hints[sb_sym] = sb_item
    if synthesis.setup_hints:
        merged_hints.update(synthesis.setup_hints)
    eff_setup_hints = merged_hints or None
    initial_setups = build_setups(
        evolved.mainlines,
        bundle.market,
        macro_budget_pct=macro_env.risk_budget_pct,
        sec_fundamentals=sec_funds,
        calibration_map=cal_map,
        candidates=candidates,
        llm_setup_hints=eff_setup_hints,  # type: ignore[arg-type]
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
        mainlines=evolved.mainlines,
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
            llm_setup_hints=eff_setup_hints,  # type: ignore[arg-type]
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
            mainlines=audited_state.mainlines,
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
