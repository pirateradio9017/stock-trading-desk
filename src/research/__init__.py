"""M3 Research Engine: stateful governance, Gemini causal synthesis, and 6-dim self-audit."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
from typing import Any, Literal

from src.ingestion import IngestionBundle
from src.models.schemas import (
    CalendarEvent,
    CandidateItem,
    MainlineItem,
    RedTeamReview,
    StateResponse,
    ThemeComparison,
    WatchGate,
)
from src.research.analyst import (
    ResearchDraft,
    SynthesisOutput,
    build_deterministic_draft,
    build_research_context,
    persist_llm_synthesis_gate,
    run_red_team_verifier,
    should_reuse_prev_llm_synthesis,
    synthesize_research_state,
)
from src.research.auditor import (
    AuditCheck,
    AuditReport,
    audit_and_repair_state,
    resolve_effective_watch_gate_price,
)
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
    compute_symbol_quant_profile,
    evaluate_macro_environment,
    resolve_tactical_ruler,
    strip_mismatched_indicator_price_tags,
    sync_directional_ruler_text,
)
from src.research.rotation import THEMES, overseas_watch, ranked_baskets, rotation_candidates
from src.research.setups import EARNINGS_BLINDBOX_CAP_REASON, build_anchor_reviews, build_setups
from src.research.state_machine import (
    GovernanceDecision,
    MainlineBreadthStats,
    apply_mainlines_breadth_cap,
    default_state_path,
    evaluate_governance_window,
    evaluate_mainline_breadth,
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



def _clamp_mainlines_tactical_rulers(mainlines: list[MainlineItem], market: Any) -> list[MainlineItem]:
    """Deterministically enforce tactical accel/flip bounds and sync mainline trigger copy."""
    if not mainlines or market is None or not hasattr(market, "get_quote"):
        return mainlines
    series_map = getattr(market, "series_map", None) or {}
    fetched_at = getattr(market, "fetched_at_utc", None)
    out: list[MainlineItem] = []
    for m in mainlines:
        if m.ruler_status in ("stale_unverified", "historical_unverified", "unverifiable"):
            out.append(m)
            continue
        sym = str(m.anchor_sym or "").strip().upper()
        q = market.get_quote(sym) if sym else None
        px = float(q.price) if (q and q.price is not None and math.isfinite(q.price) and q.price > 0) else None
        if px is None or m.accel is None or m.flip is None:
            out.append(m)
            continue
        ser = series_map.get(sym)
        prof = compute_symbol_quant_profile(ser, now_utc=fetched_at) if ser is not None else None
        peer_profs: dict[str, Any] = {}
        for psym in _parse_syms_from_stocks_field(m.stocks):
            if psym != sym and psym not in peer_profs:
                pser = series_map.get(psym)
                if pser is not None:
                    pprof = compute_symbol_quant_profile(pser, now_utc=fetched_at)
                    if pprof is not None:
                        peer_profs[psym] = pprof
        new_a, new_f, was_rep = resolve_tactical_ruler(
            px, m.accel, m.flip, r5=getattr(q, "r5", None), series=ser, quant_profile=prof
        )
        upd: dict[str, Any] = {}
        if was_rep and new_a is not None and new_f is not None:
            upd["accel"] = new_a
            upd["flip"] = new_f
            for field_name in ("action", "chain", "watch_points", "plain", "summary"):
                val = getattr(m, field_name)
                nv = sync_directional_ruler_text(
                    val,
                    m.accel,
                    m.flip,
                    new_a,
                    new_f,
                    quant_profile=prof,
                    peer_profiles=peer_profs or None,
                )
                if nv != val:
                    upd[field_name] = nv
        if prof is not None:
            for field_name in ("action", "chain", "watch_points", "plain", "summary"):
                val = upd.get(field_name, getattr(m, field_name))
                if isinstance(val, str) and val:
                    nv = strip_mismatched_indicator_price_tags(val, prof, peer_profiles=peer_profs or None)
                    if nv != val:
                        upd[field_name] = nv
        if m.reasoning is not None and ((was_rep and new_a is not None and new_f is not None) or prof is not None):
            rsn_upd: dict[str, str] = {}
            for rf_name in ("hypothesis", "confirmation", "invalidation", "uncertainty"):
                rv = getattr(m.reasoning, rf_name, "")
                if isinstance(rv, str) and rv:
                    nv = (
                        sync_directional_ruler_text(
                            rv,
                            m.accel,
                            m.flip,
                            new_a,
                            new_f,
                            quant_profile=prof,
                            peer_profiles=peer_profs or None,
                        )
                        if (was_rep and new_a is not None and new_f is not None)
                        else strip_mismatched_indicator_price_tags(rv, prof, peer_profiles=peer_profs or None)
                    )
                    if nv != rv:
                        rsn_upd[rf_name] = nv
            if rsn_upd:
                upd["reasoning"] = m.reasoning.model_copy(update=rsn_upd)
        out.append(m.model_copy(update=upd) if upd else m)
    return out


_effective_watch_gate_quote_price = resolve_effective_watch_gate_price


def _build_meta_watch_gates(
    mainlines: list[MainlineItem],
    market: Any,
) -> list[WatchGate]:
    """Extract structured M1-M5 live price gates for co-located Stock Scout Desk bridge (Contract C-05)."""
    gates: list[WatchGate] = []
    seen: set[tuple[str, str]] = set()
    live_obj = getattr(market, "live", None)
    mkt_sess = str(getattr(live_obj, "marketSession", "") or "").strip().upper()
    for m in mainlines[:5]:
        if m.ruler_status != "anchored" or m.flip is None or m.accel is None:
            continue
        sym = (m.anchor_sym or "").strip().upper()
        if not sym:
            continue
        q = market.get_quote(sym) if hasattr(market, "get_quote") else None
        px = _effective_watch_gate_quote_price(q, mkt_sess, market.fetched_at_utc)
        if px is not None and not (0 < m.flip <= px < m.accel):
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
LOCAL_SCOUT_US_BRIDGE_FALLBACK_PATH = (
    Path(__file__).resolve().parents[3] / "stock-scout-desk" / "data" / "scout_us_bridge.json"
)
DEFAULT_SCOUT_US_BRIDGE_MAX_AGE_HOURS = 30.0


def _bridge_blocked(row: dict) -> bool:
    """Explicit vetoes override scores, tiers and conflicting positive signals."""
    veto = row.get("veto") or {}
    plan = row.get("trade_plan") or {}
    ext = row.get("extended_guard") or {}
    if not all(isinstance(value, dict) for value in (veto, plan, ext)):
        return True
    if any(veto.get(k) or row.get(k) for k in ("ice_veto", "hard_veto", "blacklist_veto")):
        return True
    if str(row.get("category", "")).lower() == "avoid" or str(row.get("conviction_tier", "")).upper() == "D":
        return True
    if str(ext.get("code", "")).upper() in {"EXT_GAP_BELOW_STOP", "EXT_TRADING_HALTED", "EXT_CLOCK_SKEW_QUARANTINE"}:
        return True
    blocked = {"NO_BUY", "AVOID_EXIT", "HOLD_TRIM", "STOP_BREACHED", "STOP_BREACHED_INVALIDATED", "VETO_AVOID"}
    if any(str(obj.get(k) or "").strip().upper() in blocked
           for obj in (row, plan) for k in ("action", "action_state", "execution_status")):
        return True
    try:
        price = float(plan.get("price") or row.get("price") or row.get("last_price") or 0)
        stop = float(plan.get("stop_loss") or row.get("stop_loss") or row.get("invalidation_price") or 0)
        return not (math.isfinite(price) and math.isfinite(stop)) or 0 < price <= stop
    except (ValueError, TypeError, OverflowError):
        return True


def load_scout_us_bridge(
    *,
    max_age_hours: float | None = None,
    max_picks: int = 5,
    now_utc: datetime | None = None,
) -> list[dict[str, object]]:
    """Read-only lightweight cross-desk bridge: ingest up to 5 vetted US picks from Stock Scout Desk.

    Strictly observation-only hints (`alloc_pct=0.0`): never bypasses Trading Desk risk gates,
    mainline ownership, or portfolio allocation caps, and silently returns [] if absent or stale.
    """
    import json as _json

    eff_max_age_hours = max_age_hours
    if eff_max_age_hours is None:
        raw_ttl = os.getenv("DESK_SCOUT_BRIDGE_MAX_AGE_HOURS", "").strip()
        try:
            eff_max_age_hours = float(raw_ttl) if raw_ttl else DEFAULT_SCOUT_US_BRIDGE_MAX_AGE_HOURS
        except ValueError:
            eff_max_age_hours = DEFAULT_SCOUT_US_BRIDGE_MAX_AGE_HOURS
        if not math.isfinite(eff_max_age_hours) or eff_max_age_hours <= 0.0:
            eff_max_age_hours = DEFAULT_SCOUT_US_BRIDGE_MAX_AGE_HOURS

    raw_path = (os.getenv("DESK_SCOUT_BRIDGE_PATH") or os.getenv("SCOUT_US_BRIDGE_PATH") or "").strip()
    if raw_path:
        bridge_path = Path(raw_path)
    else:
        bridge_path = (
            DEFAULT_SCOUT_US_BRIDGE_PATH
            if DEFAULT_SCOUT_US_BRIDGE_PATH.is_file()
            else LOCAL_SCOUT_US_BRIDGE_FALLBACK_PATH
        )
    if not bridge_path.is_file():
        return []
    try:
        ref_now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        payload = _json.loads(bridge_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return []
        gen_raw = str(payload.get("generated_at") or payload.get("generated_at_utc") or "").strip()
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
        if event_ts is None or not re.search(r"[T ]\d{2}:\d{2}", gen_raw):
            return []
        basis_ts = event_ts
        delta_sec = ref_now.timestamp() - basis_ts
        if delta_sec < -300.0 or (delta_sec / 3600.0) > eff_max_age_hours:
            return []
        picks = payload.get("picks")
        if not isinstance(picks, list):
            return []
        cap = max(1, min(8, int(max_picks)))
        valid: list[dict[str, object]] = []
        seen: set[str] = set()
        disallowed = {str(it.get("symbol") or "").strip().upper() for it in picks
                      if isinstance(it, dict) and _bridge_blocked(it)}
        for item in picks:
            if not isinstance(item, dict):
                continue
            sym = str(item.get("symbol") or "").strip().upper()
            if not re.fullmatch(r"[A-Z]{1,5}(?:[.-][A-Z]{1,2})?", sym) or sym in seen or sym in disallowed:
                continue
            seen.add(sym)
            row_hint: dict[str, object] = {
                "symbol": sym,
                "role_label": str(item.get("role_label") or "筛选台全池精选").strip()[:28],
                "catalyst_thesis": str(item.get("catalyst_thesis") or item.get("short_call") or "").strip()[:140],
                "valuation_tag": str(item.get("valuation_tag") or "").strip()[:48],
                "alloc_pct": 0.0,
                "observation_only": True,
            }
            raw_bridge_name = str(
                item.get("name_zh") or item.get("cn_name") or item.get("name") or ""
            ).strip()
            if raw_bridge_name and raw_bridge_name.upper() != sym:
                row_hint["name"] = raw_bridge_name[:32]
            for opt_k in (
                "forward_pe",
                "reference_forward_pe",
                "forward_pe_discount_pct",
                "quality_grade",
                "roe_pct",
                "fcf_to_assets_pct",
                "rev_yoy_pct",
                "conviction_tier",
                "conviction_score",
                "pod_id",
            ):
                if item.get(opt_k) is not None:
                    row_hint[opt_k] = item[opt_k]
            valid.append(row_hint)
            if len(valid) >= cap:
                break
        return valid
    except Exception:
        return []


def _merge_setup_hints_preserving_bridge_guard(
    *,
    scout_bridge_items: list[dict[str, object]],
    synthesis_hints: dict[str, dict[str, object]] | None,
    mainlines: list[MainlineItem],
    candidates: list[object],
) -> dict[str, dict[str, object]]:
    """Merge Scout US bridge hints with LLM synthesis hints while keeping external bridge stocks observation-only.

    Protects native mainline & candidate pool symbols from being downgraded to observation-only if they
    also appear in `scout_us_bridge.json`, while locking external bridge-only stocks to `observation_only=True`
    and `alloc_pct=0.0` even when `synthesis_hints` also mentions them.
    """
    native_syms: set[str] = set()
    for ml in mainlines:
        anc = str(getattr(ml, "anchor_sym", "") or "").strip().upper()
        if anc:
            native_syms.add(anc)
        for s in _parse_syms_from_stocks_field(str(getattr(ml, "stocks", "") or "")):
            native_syms.add(s)
    for cand in candidates:
        for s in _parse_syms_from_stocks_field(str(getattr(cand, "stocks", "") or "")):
            native_syms.add(s)

    merged: dict[str, dict[str, object]] = {}
    bridge_external_syms: set[str] = set()
    for sb_item in scout_bridge_items:
        sb_sym = str(sb_item.get("symbol") or "").strip().upper()
        if not sb_sym:
            continue
        entry = dict(sb_item)
        if sb_sym in native_syms:
            entry["observation_only"] = False
            entry.pop("alloc_pct", None)
        else:
            entry["observation_only"] = True
            entry["alloc_pct"] = 0.0
            bridge_external_syms.add(sb_sym)
        merged[sb_sym] = entry

    if synthesis_hints:
        for raw_sym, raw_hint in synthesis_hints.items():
            sym_u = str(raw_sym or "").strip().upper()
            if not sym_u or not isinstance(raw_hint, dict):
                continue
            combined = {**(merged.get(sym_u) or {}), **dict(raw_hint)}
            if sym_u in bridge_external_syms:
                combined["observation_only"] = True
                combined["alloc_pct"] = 0.0
            elif sym_u in native_syms and "observation_only" not in raw_hint:
                combined["observation_only"] = False
            merged[sym_u] = combined

    return merged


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
    """Ensure C1-C6 substitute bench never clones active M1-M5 mainlines (e.g. C1/C5 duplicating M5/M4)."""
    from src.models.schemas import CandidateItem
    from src.research.state_machine import is_candidate_duplicate_of_mainline

    def _overlaps_mainline(cand: CandidateItem) -> bool:
        return is_candidate_duplicate_of_mainline(cand, mainlines)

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

    # Pass 1: Prioritize LLM-authored non-overlapping candidates
    for raw_c in list(candidates):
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

    # Pass 2: Backfill remaining slots (<6) with RRG-aligned quantitative candidates
    if len(kept) < 6:
        for raw_c in list(fallback_candidates):
            if not isinstance(raw_c, CandidateItem):
                continue
            if _overlaps_mainline(raw_c):
                continue
            c_syms = set(_parse_syms_from_stocks_field(raw_c.stocks))
            norm_name = raw_c.name.strip()
            if norm_name not in seen_names and not _overlaps_kept(c_syms):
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
_WATCH_QUALIFIER_RE = re.compile(r"0%|盯盘|盯紧|观察|观望|回踩|突破|验证|待确认|候补|不追")
_GUIDE_CLAUSE_DELIM_CHARS = frozenset("，,。；;！？!\n")
_GUIDE_TOTAL_PCT_BEFORE_RE = re.compile(
    r"(不足|不到|低于|超|超过|约|近)?\s*(\d+(?:\.\d+)?)\s*%\s*(?:左右的?|以下的?|以内的?)?\s*(?:总?仓位|总仓|轻仓|重仓|底仓|配置|持仓)"
)
_GUIDE_TOTAL_PCT_AFTER_RE = re.compile(
    r"(?:总?仓位|总仓|持仓|配置|底仓)\s*(?:仅|约|为|在|维持在?|控制在?|压缩至?|降[至到])?\s*(不足|不到|低于|超|超过)?\s*(\d+(?:\.\d+)?)\s*%"
)
_GUIDE_HOLDING_CONTEXT_RE = re.compile(r"仓位|总仓|持仓|持有|底仓|重仓|轻仓|实配|配置|锁定|空仓|全现金")
_GUIDE_CURRENT_PREFIX_RE = re.compile(r"仅|维持|保持|当前|目前|现有|实配|仍|重仓|轻仓|持有|持仓|底仓|配置|锁定|不足\s*\d")
_GUIDE_CONDITIONAL_FUTURE_RE = re.compile(r"^(?:若|如果|一旦|届时|如能|若能)|(?:可加仓|再加仓|才考虑|上限|红线|目标仓位|风险预算)")
_ACTIVE_MAINLINE_IDS = frozenset({"M1", "M2", "M3", "M4", "M5"})
_CAL_NON_TICKER_TOKENS = frozenset(
    {"SEC", "ET", "USD", "EPS", "FOMC", "CPI", "PCE", "GDP", "PMI", "NFP", "ISM", "ADP", "NYSE", "BLS", "BEA", "UTC"}
)


def _align_calendar_tags_with_mainlines(
    calendar: list[CalendarEvent],
    mainlines: list[MainlineItem],
    setups: list[Any] | None = None,
) -> list[CalendarEvent]:
    """Deterministically align earnings & SEC calendar tags with active M1-M5 mainlines (never stale hardcoding)."""
    sym_to_ml: dict[str, str] = {}
    for m in mainlines:
        mid = str(getattr(m, "id", "") or "").strip().upper()
        if mid not in _ACTIVE_MAINLINE_IDS:
            continue
        anchor = str(getattr(m, "anchor_sym", "") or "").strip().upper()
        if anchor and anchor not in sym_to_ml:
            sym_to_ml[anchor] = mid
    for m in mainlines:
        mid = str(getattr(m, "id", "") or "").strip().upper()
        if mid not in _ACTIVE_MAINLINE_IDS:
            continue
        for sym in _parse_syms_from_stocks_field(getattr(m, "stocks", "")):
            if sym not in sym_to_ml:
                sym_to_ml[sym] = mid
    for s in (setups or []):
        mid = str(getattr(s, "mainline", "") or "").strip().upper()
        sym = str(getattr(s, "symbol", "") or "").strip().upper()
        if mid in _ACTIVE_MAINLINE_IDS and sym and sym not in sym_to_ml:
            sym_to_ml[sym] = mid

    def _extract_event_symbol(ev: CalendarEvent, kind: Literal["earnings", "sec"]) -> str | None:
        if kind == "sec":
            m_sec = re.search(r"SEC\s*披露跟踪[：:]\s*([A-Z]{1,5}(?:\.[A-Z])?)\b", ev.title)
            if m_sec:
                return m_sec.group(1).upper()
        else:
            m_earn = re.search(r"财报发布[：:]\s*([A-Z]{1,5}(?:\.[A-Z])?)\b", ev.title)
            if m_earn:
                return m_earn.group(1).upper()
        for tok in re.findall(r"(?<![A-Z0-9])([A-Z]{1,5}(?:\.[A-Z])?)(?![A-Z0-9])", ev.title):
            if tok not in _CAL_NON_TICKER_TOKENS and not re.fullmatch(r"M[1-5]", tok):
                return tok
        m_desc = re.search(r"\(([A-Z]{1,5}(?:\.[A-Z])?)\)", ev.desc)
        if m_desc and m_desc.group(1) not in _CAL_NON_TICKER_TOKENS:
            return m_desc.group(1).upper()
        return None

    aligned: list[CalendarEvent] = []
    for ev in calendar:
        is_sec = ("一手公告核验" in ev.tag) or ev.title.startswith("SEC 披露跟踪")
        is_earnings = ("财报" in ev.tag) or ev.title.startswith("财报发布")
        if not is_sec and not is_earnings:
            aligned.append(ev)
            continue
        kind: Literal["earnings", "sec"] = "sec" if is_sec else "earnings"
        sym = _extract_event_symbol(ev, kind)
        matched_ml = sym_to_ml.get(sym) if sym else None
        if kind == "earnings":
            new_tag = f"{matched_ml} 财报催化" if matched_ml else "核心财报催化"
        else:
            new_tag = f"{matched_ml} 一手公告核验" if matched_ml else "SEC 一手公告核验"
        aligned.append(ev.model_copy(update={"tag": new_tag}) if new_tag != ev.tag else ev)
    return aligned


def _split_clauses_with_delims(text: str) -> list[tuple[str, str]]:
    """Split text into (clause, delimiter) pairs at top-level punctuation without breaking inside parentheses."""
    out: list[tuple[str, str]] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in ("(", "（"):
            depth += 1
        elif ch in (")", "）") and depth > 0:
            depth -= 1
        if depth == 0 and ch in _GUIDE_CLAUSE_DELIM_CHARS:
            out.append(("".join(buf), ch))
            buf = []
        else:
            buf.append(ch)
    if buf:
        out.append(("".join(buf), ""))
    return out


def _reconcile_plain_guide_holdings(
    plain_guide: str,
    setups: list[Any],
) -> str:
    """Deterministically repair distorted position-percentage or holding-ticker clauses in meta.plain_guide."""
    if not plain_guide or not plain_guide.strip():
        return plain_guide

    nonzero_items: list[tuple[int, str]] = []
    zero_syms: set[str] = set()
    for s in setups:
        sym = str(getattr(s, "symbol", "") or "").strip().upper()
        pct = int(round(float(getattr(s, "position_pct", 0.0) or 0.0)))
        if pct > 0 and sym:
            nonzero_items.append((pct, sym))
        elif sym:
            zero_syms.add(sym)

    nonzero_items.sort(key=lambda it: (-it[0], it[1]))
    total_alloc = sum(pct for pct, _ in nonzero_items)
    nonzero_pct_map = {sym: pct for pct, sym in nonzero_items}
    nonzero_syms = set(nonzero_pct_map.keys())
    known_setup_syms = nonzero_syms | zero_syms

    if total_alloc == 0 or not nonzero_items:
        ledger_summary = "当前 0% 空仓观望"
    else:
        detail = " + ".join(f"{sym} {pct}%" for pct, sym in nonzero_items)
        prefix = "当前仅配置" if total_alloc <= 15 else "当前配置"
        ledger_summary = f"{prefix} {total_alloc}% 仓位（{detail}）"

    rebuilt_parts: list[str] = []
    changed = False
    for raw_clause, delim in _split_clauses_with_delims(plain_guide):
        clause = raw_clause.strip()
        if not clause:
            rebuilt_parts.append(raw_clause + delim)
            continue

        pct_matches = list(_GUIDE_TOTAL_PCT_BEFORE_RE.finditer(clause)) + list(_GUIDE_TOTAL_PCT_AFTER_RE.finditer(clause))
        clause_u = clause.upper()
        mentioned_nonzero = [
            sym for sym in nonzero_syms if re.search(rf"(?<![A-Z0-9]){re.escape(sym)}(?![A-Z0-9])", clause_u)
        ]
        mentioned_zero = [
            sym for sym in zero_syms if re.search(rf"(?<![A-Z0-9]){re.escape(sym)}(?![A-Z0-9])", clause_u)
        ]
        has_empty_claim = bool(re.search(r"(?:空仓|全现金)", clause))
        has_holding_context = bool(_GUIDE_HOLDING_CONTEXT_RE.search(clause))
        has_current_prefix = bool(_GUIDE_CURRENT_PREFIX_RE.search(clause))
        is_conditional_future = bool(_GUIDE_CONDITIONAL_FUTURE_RE.search(clause)) and not bool(
            re.search(r"当前|目前|现有|仅.{0,16}仓位|不足\s*\d+(?:\.\d+)?\s*%\s*仓位", clause)
        )

        is_holding_clause = not is_conditional_future and (
            bool(pct_matches)
            or (has_empty_claim and has_current_prefix)
            or (has_holding_context and has_current_prefix and (bool(mentioned_nonzero) or bool(mentioned_zero)))
        )
        if not is_holding_clause:
            rebuilt_parts.append(raw_clause + delim)
            continue

        distorted = False
        # 1) Total position percentage mismatch or misleading inequality qualifier (e.g. 不足5%仓位 when actual is 8%)
        for m_pct in pct_matches:
            qual = (m_pct.group(1) or "").strip()
            claimed_pct = int(round(float(m_pct.group(2))))
            if claimed_pct != total_alloc:
                distorted = True
                break
            if qual in ("不足", "不到", "低于", "超", "超过"):
                distorted = True
                break

        # 2) Claiming empty cash when holding positions, or naming holdings when actual is 0%
        if not distorted:
            if total_alloc > 0 and has_empty_claim:
                distorted = True
            elif total_alloc == 0 and (
                (mentioned_zero and not _WATCH_QUALIFIER_RE.search(clause))
                or any(int(round(float(m.group(2)))) > 0 for m in pct_matches)
            ):
                distorted = True

        # 3) Missing any actual non-zero holding ticker when the clause enumerates holding tickers
        if not distorted and nonzero_syms and (mentioned_nonzero or mentioned_zero):
            if len(mentioned_nonzero) < len(nonzero_syms):
                distorted = True

        # 4) Portraying any 0%-weight watch ticker as active holding
        if not distorted and mentioned_zero and not _WATCH_QUALIFIER_RE.search(clause):
            distorted = True

        # 5) Per-symbol percentage mismatch inside an enumerated holding clause
        if not distorted and mentioned_nonzero:
            for sym in mentioned_nonzero:
                m_sym_pct = re.search(rf"(?<![A-Z0-9]){re.escape(sym)}\s*(\d+(?:\.\d+)?)\s*%", clause_u)
                if m_sym_pct and int(round(float(m_sym_pct.group(1)))) != nonzero_pct_map[sym]:
                    distorted = True
                    break

        # 6) Check for any unknown/hallucinated uppercase ticker explicitly framed with '+' or holding verbs when setups exist
        if not distorted and known_setup_syms and (mentioned_nonzero or mentioned_zero):
            for tok in re.findall(r"(?<![A-Z0-9])([A-Z]{2,5})(?![A-Z0-9])", clause_u):
                if tok in zero_syms and not _WATCH_QUALIFIER_RE.search(clause):
                    distorted = True
                    break

        if distorted:
            lead_ws = raw_clause[: len(raw_clause) - len(raw_clause.lstrip())]
            rebuilt_parts.append(lead_ws + ledger_summary + delim)
            changed = True
        else:
            rebuilt_parts.append(raw_clause + delim)

    return "".join(rebuilt_parts) if changed else plain_guide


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
        ml_bits = [f"{ml}({ml_alloc[ml]}%)" for ml in ranked_mls]
        if indep_alloc > 0:
            ml_bits.append(f"独立({indep_alloc}%)")
        alloc_detail = " + ".join(holding_bits) + (" · " + "/".join(ml_bits) if ml_bits else "")
    else:
        alloc_detail = "全现金观望"

    def _is_defensive_anchor(anchor_sym: str) -> bool:
        if not anchor_sym:
            return False
        st_match = next(
            (s for s in setups if str(getattr(s, "symbol", "") or "").strip().upper() == anchor_sym),
            None,
        )
        if st_match is None:
            return False
        return bool(
            EARNINGS_BLINDBOX_CAP_REASON in (getattr(st_match, "cap_reasons", None) or [])
            or str(getattr(st_match, "category", "") or "") == "avoid"
            or str(getattr(st_match, "conviction_tier", "") or "") == "D"
            or str(getattr(st_match, "execution_status", "") or "") == "VETO_AVOID"
        )

    offensive_bits: list[str] = []
    defensive_bits: list[str] = []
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
            bit = f"{m.id} {anchor} {trig}" if anchor else f"{m.id} {trig}"
            if _is_defensive_anchor(anchor):
                defensive_bits.append(bit)
            else:
                offensive_bits.append(bit)
    else:
        zero_mls = [ml for ml in ("M1", "M2", "M3", "M4", "M5") if ml_alloc[ml] == 0]
        zero_syms = [
            str(getattr(s, "symbol", "") or "").upper()
            for s in setups
            if int(round(float(getattr(s, "position_pct", 0.0) or 0.0))) <= 0
            and str(getattr(s, "category", "") or "") != "avoid"
            and str(getattr(s, "conviction_tier", "") or "") != "D"
            and EARNINGS_BLINDBOX_CAP_REASON not in (getattr(s, "cap_reasons", None) or [])
        ]
        if zero_mls:
            offensive_bits.append(f"{'/'.join(zero_mls[:3])}暂0%观望")
        if zero_syms:
            offensive_bits.append("/".join(zero_syms[:3]) + "待触发")

    if offensive_bits and defensive_bits:
        return (
            f"当前配置 {total_alloc}%（{alloc_detail}）"
            f"· 主线进攻盯盘（{' / '.join(offensive_bits)}）"
            f"· 事件/防守观察（{' / '.join(defensive_bits)}）"
        )
    if defensive_bits and not offensive_bits:
        return f"当前配置 {total_alloc}%（{alloc_detail}）· 事件/防守观察（{' / '.join(defensive_bits)}）"
    watch_focus = " / ".join(offensive_bits) if offensive_bits else "M1–M3核心锚点待右侧放量触发"
    return f"当前配置 {total_alloc}%（{alloc_detail}）· 主线进攻盯盘（{watch_focus}）"


def _sync_stance_watch_prices(
    clean_stance: str,
    mainlines: list[MainlineItem] | None,
    *,
    defensive_anchors: set[str] | None = None,
) -> str:
    if not mainlines:
        return clean_stance
    def_set = defensive_anchors or set()
    core_mls = [m for m in mainlines if str(getattr(m, "id", "")).upper() in {"M1", "M2", "M3"}] or list(mainlines[:3])
    off_bits: list[str] = []
    def_bits: list[str] = []
    for m in core_mls[:3]:
        anc = str(m.anchor_sym or "").strip().upper()
        bit = (
            f"{m.id} {anc} "
            + (f"破${float(m.accel):.2f}/守${float(m.flip):.2f}" if (m.accel is not None and m.flip is not None) else "等放量突破")
        )
        if anc and anc in def_set:
            def_bits.append(bit)
        else:
            off_bits.append(bit)
    if off_bits:
        cfoc = " / ".join(off_bits)
        clean_stance = re.sub(r"((?:主线)?进攻盯盘\s*)[（(][^）)]*[）)]", lambda mo: f"{mo.group(1)}（{cfoc}）", clean_stance)
    if def_bits:
        dfoc = " / ".join(def_bits)
        clean_stance = re.sub(r"(事件/防守观察\s*)[（(][^）)]*[）)]", lambda mo: f"{mo.group(1)}（{dfoc}）", clean_stance)
    for m in core_mls[:3]:
        anc = str(m.anchor_sym or "").strip().upper()
        if anc and m.accel is not None:
            clean_stance = re.sub(rf"(\b{re.escape(anc)}\b[^/；;。，,\n]{{0,18}}?(?:破|突破)\s*\$?)\d+(?:\.\d+)?", rf"\g<1>{float(m.accel):.2f}", clean_stance)
        if anc and m.flip is not None:
            clean_stance = re.sub(rf"(\b{re.escape(anc)}\b[^；;。，,\n]{{0,28}}?(?:守|防守)\s*\$?)\d+(?:\.\d+)?", rf"\g<1>{float(m.flip):.2f}", clean_stance)
    return clean_stance


_STANCE_NON_TICKER_TOKENS = frozenset(
    {
        "M1", "M2", "M3", "M4", "M5",
        "PE", "PB", "PS", "ROE", "ROA", "ROIC", "FCF",
        "ATR", "POC", "BBI", "EMA", "SMA", "VWAP", "AVWAP", "RSI", "MACD", "VR", "IV", "HV", "RS", "RR",
        "EPS", "CPI", "PCE", "GDP", "PMI", "NFP", "ISM", "ADP", "FOMC", "SEC", "FED",
        "YOY", "QOQ", "MOM", "YTD", "MTD", "QTD", "CAGR",
        "USD", "CNY", "ET", "UTC", "AI", "ETF", "CASH", "US", "TNX", "VIX", "DXY",
    }
)
_STANCE_RISK_BUDGET_RE = re.compile(
    r"(?:风险预算|目标仓位|仓位上限|上限|红线)[^，,；;。·|｜）)\n]{0,12}?\d+(?:\.\d+)?\s*%?(?:(?:研究)?总?仓位|总仓|持仓|配置)?"
)
_STANCE_TOTAL_ALLOC_PREFIX_RE = re.compile(
    r"(?<![A-Z0-9])(?:(?:当前|实际|目前|现有|非零|合计|总计)(?:非零)?"
    r"(?:(?:配置|持仓|实配|总?仓位|研究总?仓位)\s*)?"
    r"(?:仅|共|合计|总计|为|约)?|"
    r"(?:仅|共|合计|总计)\s*(?:配置|持仓|实配|总?仓位|研究总?仓位)|"
    r"(?:总仓位|总仓|研究总?仓位)\s*(?:仅|共|合计|总计|为|约)?)\s*(\d+(?:\.\d+)?)\s*%"
)
_STANCE_TOTAL_ALLOC_SUFFIX_RE = re.compile(
    r"(?<![A-Z0-9+\-.])(\d+(?:\.\d+)?)\s*%\s*(?:(?:研究)?总?仓位|总仓|持仓|配置)"
)
_STANCE_TOTAL_ALLOC_LEAD_BARE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*%\s*(?:[·|｜:：\-—，,]|$)")
_STANCE_SYM_PCT_RE = re.compile(
    r"(?<![A-Z0-9.])([A-Z]{1,5}(?:\.[A-Z])?)\s*[（(]?(?![+\-])\s*(?<![+\-])(\d+(?:\.\d+)?)\s*%\s*[）)]?"
)
_STANCE_ML_BUCKET_PCT_RE = re.compile(
    r"(?<![A-Z0-9])(M[1-5])\s*[（(]\s*(\d+(?:\.\d+)?)\s*%\s*[）)]"
)
_STANCE_INDEP_BUCKET_PCT_RE = re.compile(
    r"独立\s*[（(]\s*(\d+(?:\.\d+)?)\s*%\s*[）)]"
)
_STANCE_WATCH_TRIGGER_PRICE_RE = re.compile(r"(?:破|突破|守|防守)\s*\$\d")
_STANCE_PROMPT_ECHO_RE = re.compile(r"禁误写为|严禁误写|禁止误写")


def _reconcile_stance_clause_with_allocations(
    clean_stance: str,
    setups: list[Any],
    mainlines: list[MainlineItem] | None = None,
    *,
    raw_stance: str = "",
) -> tuple[str, bool]:
    """Eliminate factual contradictions between LLM narrative stance and actual setup allocations.

    Returns (reconciled_text, overwritten_with_ssot_template).
    """
    ml_alloc: dict[str, int] = {f"M{i}": 0 for i in range(1, 6)}
    nonzero_pct_map: dict[str, int] = {}
    nonzero_syms: list[str] = []
    zero_syms: list[str] = []
    for s in setups:
        sym = str(getattr(s, "symbol", "") or "").strip().upper()
        pct = int(round(float(getattr(s, "position_pct", 0.0) or 0.0)))
        if pct > 0:
            if sym:
                nonzero_pct_map[sym] = nonzero_pct_map.get(sym, 0) + pct
                if sym not in nonzero_syms:
                    nonzero_syms.append(sym)
            ml_id = str(getattr(s, "mainline", "") or "").upper()
            if ml_id in ml_alloc:
                ml_alloc[ml_id] += pct
        elif sym:
            zero_syms.append(sym)

    total_alloc = sum(nonzero_pct_map.values())
    indep_alloc = total_alloc - sum(ml_alloc.values())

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

    # (4) Explicit total allocation number mismatch in raw/clean stance (excluding risk budget mentions)
    has_total_alloc_conflict = False
    total_scan_text = _STANCE_RISK_BUDGET_RE.sub(" ", raw_stance or clean_stance)
    for m_tot in _STANCE_TOTAL_ALLOC_PREFIX_RE.finditer(total_scan_text):
        if int(round(float(m_tot.group(1)))) != total_alloc:
            has_total_alloc_conflict = True
            break
    if not has_total_alloc_conflict:
        m_lead_bare = _STANCE_TOTAL_ALLOC_LEAD_BARE_RE.match(total_scan_text)
        if m_lead_bare and int(round(float(m_lead_bare.group(1)))) != total_alloc:
            has_total_alloc_conflict = True
    if not has_total_alloc_conflict:
        for m_suf in _STANCE_TOTAL_ALLOC_SUFFIX_RE.finditer(total_scan_text):
            claimed_tot = int(round(float(m_suf.group(1))))
            left_ctx = total_scan_text[: m_suf.start()]
            # Skip per-ticker allocations like "TLT 3%持仓" (validated by check (5))
            if re.search(r"(?<![A-Z0-9])[A-Z]{1,5}\s*$", left_ctx):
                continue
            # Skip 0% watch mainline phrasing like "M1-M3半导体0%持仓观察"
            clause_start = max(
                left_ctx.rfind(ch) for ch in ("·", "|", "｜", "；", ";", "，", ",", "。")
            ) + 1
            clause_tail = total_scan_text[clause_start:]
            clause_end_m = re.search(r"[·|｜；;，,。]", clause_tail)
            clause_seg = clause_tail[: clause_end_m.start()] if clause_end_m else clause_tail
            if claimed_tot == 0 and re.search(r"M[1-5]|主线|半导体|光模块", clause_seg) and _WATCH_QUALIFIER_RE.search(clause_seg):
                continue
            if claimed_tot != total_alloc:
                has_total_alloc_conflict = True
                break

    # (5) Ghost dropped holdings & per-symbol weight drift check (unsigned SYM N% pairs)
    has_symbol_alloc_conflict = False
    for m_sym in _STANCE_SYM_PCT_RE.finditer(clean_stance):
        tok = m_sym.group(1).upper()
        if tok in _STANCE_NON_TICKER_TOKENS or re.fullmatch(r"M[1-5]", tok):
            continue
        claimed_pct = int(round(float(m_sym.group(2))))
        actual_pct = nonzero_pct_map.get(tok, 0)
        if claimed_pct > 0 and actual_pct != claimed_pct:
            has_symbol_alloc_conflict = True
            break
        if claimed_pct == 0 and tok in nonzero_pct_map:
            has_symbol_alloc_conflict = True
            break

    # (5b) Mainline & independent bucket completeness + arithmetic conservation check
    has_bucket_alloc_conflict = False
    reported_mls: dict[str, int] = {}
    for m_bkt in _STANCE_ML_BUCKET_PCT_RE.finditer(clean_stance):
        mid = m_bkt.group(1).upper()
        val = int(round(float(m_bkt.group(2))))
        if mid in reported_mls and reported_mls[mid] != val:
            has_bucket_alloc_conflict = True
            break
        reported_mls[mid] = val
        if val != ml_alloc.get(mid, 0):
            has_bucket_alloc_conflict = True
            break
    reported_indep: int | None = None
    if not has_bucket_alloc_conflict:
        for m_ind in _STANCE_INDEP_BUCKET_PCT_RE.finditer(clean_stance):
            val = int(round(float(m_ind.group(1))))
            if reported_indep is not None and reported_indep != val:
                has_bucket_alloc_conflict = True
                break
            reported_indep = val
            if val != indep_alloc:
                has_bucket_alloc_conflict = True
                break
    if not has_bucket_alloc_conflict:
        if total_alloc == 0:
            if any(v > 0 for v in reported_mls.values()) or (reported_indep or 0) > 0:
                has_bucket_alloc_conflict = True
        else:
            missing_nonzero_mls = [mid for mid, pct in ml_alloc.items() if pct > 0 and reported_mls.get(mid) != pct]
            missing_indep = indep_alloc > 0 and reported_indep != indep_alloc
            extra_indep = indep_alloc == 0 and (reported_indep or 0) > 0
            reported_sum = sum(reported_mls.values()) + (reported_indep or 0)
            if missing_nonzero_mls or missing_indep or extra_indep or reported_sum != total_alloc:
                has_bucket_alloc_conflict = True

    defensive_anchors: set[str] = {
        str(getattr(s, "symbol", "") or "").strip().upper()
        for s in setups
        if str(getattr(s, "symbol", "") or "").strip()
        and (
            EARNINGS_BLINDBOX_CAP_REASON in (getattr(s, "cap_reasons", None) or [])
            or str(getattr(s, "category", "") or "") == "avoid"
            or str(getattr(s, "conviction_tier", "") or "") == "D"
            or str(getattr(s, "execution_status", "") or "") == "VETO_AVOID"
        )
    }
    has_defensive_in_offensive_watch = False
    m_off_watch = re.search(r"(?:主线)?进攻盯盘\s*[（(]([^）)]*)[）)]", clean_stance)
    if m_off_watch and defensive_anchors:
        off_u = m_off_watch.group(1).upper()
        if any(re.search(rf"(?<![A-Z0-9]){re.escape(sym)}(?![A-Z0-9])", off_u) for sym in defensive_anchors):
            has_defensive_in_offensive_watch = True

    if (
        has_ml_conflict
        or missing_holding
        or zero_as_holding
        or has_total_alloc_conflict
        or has_symbol_alloc_conflict
        or has_bucket_alloc_conflict
        or has_defensive_in_offensive_watch
    ):
        return _build_ledger_aligned_stance(setups, mainlines=mainlines), True

    # (6) Guarantee M1-M3 offensive watch trigger prices (破$/守$) when mainlines provide valid rulers
    synced_stance = _sync_stance_watch_prices(clean_stance, mainlines, defensive_anchors=defensive_anchors)
    if _STANCE_PROMPT_ECHO_RE.search(synced_stance):
        return _build_ledger_aligned_stance(setups, mainlines=mainlines), True

    has_m1_m3_triggers = bool(mainlines) and any(
        str(getattr(m, "id", "") or "").upper() in {"M1", "M2", "M3"}
        and (getattr(m, "accel", None) is not None or getattr(m, "flip", None) is not None)
        for m in mainlines
    )
    if has_m1_m3_triggers and not _STANCE_WATCH_TRIGGER_PRICE_RE.search(synced_stance):
        return _build_ledger_aligned_stance(setups, mainlines=mainlines), True

    return synced_stance, False


_STANCE_LEADING_ALLOC_RE = re.compile(
    r"^(?:"
    r"(?:(?:当前|实际|目前|现有|非零|仅|共|合计|总计)+(?:\s*(?:配置|持仓|实配|总?仓位|研究总?仓位))?(?:\s*(?:仅|共|合计|总计|为|约))?\s*"
    r"|(?:配置|持仓|实配|总?仓位|研究总?仓位)\s*(?:仅|共|合计|总计|为|约)?\s*)"
    r"\d+(?:\.\d+)?\s*%\s*(?:(?:研究)?(?:总?仓位|持仓|配置)\s*[·|｜:：\-—，,]*\s*|(?:[·|｜:：\-—，,]+|(?=[（(\sA-Z]|$))\s*)"
    r"|\d+(?:\.\d+)?\s*%\s*(?:(?:研究)?(?:总?仓位|持仓|配置))\s*[·|｜:：\-—，,]*\s*"
    r"|\d+(?:\.\d+)?\s*%\s*[·|｜:：\-—，,]+\s*"
    r")"
)
_STANCE_ZERO_WATCH_RE = re.compile(r"0%\s*仓(?:位)?(?=(?:仅作|仅|观望|观察|盯盘|待))")


def _strip_leading_stance_alloc_prefixes(raw_stance: str) -> str:
    """Iteratively strip all redundant leading total-allocation prefixes until stable."""
    cleaned = str(raw_stance or "").strip()
    while cleaned:
        nxt = _STANCE_LEADING_ALLOC_RE.sub("", cleaned, count=1).strip()
        if nxt == cleaned:
            break
        cleaned = nxt
    return _STANCE_ZERO_WATCH_RE.sub("0% ", cleaned)


_MAINLINE_ZERO_ACTION_RE = re.compile(r"^0%\s*(?:观察|观望|跟踪|回避)[，,、；;：:\s·]*")


def _reconcile_mainline_actions_with_setups(
    mainlines: list[MainlineItem],
    setups: list[Any],
) -> list[MainlineItem]:
    """Reconcile mainline `action` text when bound setups carry positive allocation (`position_pct > 0`)."""
    if not mainlines or not setups:
        return mainlines
    bound_by_ml: dict[str, float] = {}
    for s in setups:
        pos = float(getattr(s, "position_pct", 0.0) or 0.0)
        ml_id = str(getattr(s, "mainline", "") or "").strip()
        if pos > 0 and ml_id:
            bound_by_ml[ml_id] = bound_by_ml.get(ml_id, 0.0) + pos
    if not bound_by_ml:
        return mainlines
    out: list[MainlineItem] = []
    for m in mainlines:
        bound_pct = bound_by_ml.get(m.id, 0.0)
        act = str(m.action or "").strip()
        if bound_pct > 0 and _MAINLINE_ZERO_ACTION_RE.match(act):
            pct_i = int(round(bound_pct))
            rest = _MAINLINE_ZERO_ACTION_RE.sub("", act, count=1).strip()
            new_act = f"参考配比{pct_i}%，{rest}" if rest else f"参考配比{pct_i}%跟踪"
            out.append(m.model_copy(update={"action": new_act}))
        else:
            out.append(m)
    return out


def _sync_stance_with_setups(
    meta: Any,
    setups: list[Any],
    *,
    mainlines: list[MainlineItem] | None = None,
    engine_mode: str,
    portfolio_pct: int | None,
) -> Any:
    if engine_mode not in ("deepseek", "gemini", "deterministic_fallback"):
        return meta
    total_alloc = int(round(sum(s.position_pct for s in setups if s.position_pct > 0)))
    updates: dict[str, Any] = {}
    if total_alloc > 0 or portfolio_pct == 0 or bool(setups):
        raw_stance = str(meta.stance or "")
        clean_stance = _strip_leading_stance_alloc_prefixes(raw_stance)
        reconciled, overwritten = _reconcile_stance_clause_with_allocations(
            clean_stance,
            setups,
            mainlines=mainlines,
            raw_stance=raw_stance,
        )
        reconciled = _STANCE_ZERO_WATCH_RE.sub("0% ", reconciled).strip()
        if overwritten:
            updates["stance"] = reconciled
        elif raw_stance.strip().startswith(f"当前配置 {total_alloc}%（") and reconciled.startswith("（"):
            updates["stance"] = f"当前配置 {total_alloc}%{reconciled}"
        else:
            updates["stance"] = f"{total_alloc}% 仓位 · {reconciled}" if reconciled else f"{total_alloc}% 仓位"
    if total_alloc > 0 or portfolio_pct == 0 or bool(setups):
        orig_guide = str(getattr(meta, "plain_guide", "") or "")
        reconciled_guide = _reconcile_plain_guide_holdings(orig_guide, setups)
        if reconciled_guide != orig_guide:
            updates["plain_guide"] = reconciled_guide
    return meta.model_copy(update=updates) if updates else meta


_MAINLINE_ID_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])M[1-5](?![A-Za-z0-9_])")


def _normalize_mainlines_rank_order(
    mainlines: list[MainlineItem],
    candidates: list[CandidateItem],
    *,
    allow_structural_rebalance: bool,
    hysteresis_margin: int = 5,
    setups: list[Any] | None = None,
) -> tuple[list[MainlineItem], list[CandidateItem]]:
    """Enforce descending M1..M5 score ordering with lock-window hysteresis (always keeping M4 >= M5) and sync candidate linked_to."""
    if not mainlines:
        return list(mainlines), list(candidates)

    if allow_structural_rebalance:
        indexed = list(enumerate(mainlines))
        indexed.sort(key=lambda pair: (-int(pair[1].score), pair[0]))
        ordered = [m for _, m in indexed]
    else:
        margin = max(1, int(hysteresis_margin))
        ordered = list(mainlines)
        while True:
            swapped = False
            for i in range(len(ordered) - 1):
                if int(ordered[i + 1].score) >= int(ordered[i].score) + margin:
                    ordered[i], ordered[i + 1] = ordered[i + 1], ordered[i]
                    swapped = True
            if swapped:
                continue
            promoted = False
            for j in range(1, len(ordered)):
                for i in range(j):
                    if int(ordered[j].score) >= int(ordered[i].score) + margin:
                        item = ordered.pop(j)
                        ordered.insert(i, item)
                        promoted = True
                        break
                if promoted:
                    break
            if not promoted:
                break
        # Non-locked tail slots (M4, M5) must never remain score-inverted after caps/deductions
        if len(ordered) >= 5 and int(ordered[3].score) < int(ordered[4].score):
            ordered[3], ordered[4] = ordered[4], ordered[3]

    id_map: dict[str, str] = {}
    renumbered_mainlines: list[MainlineItem] = []
    for idx, m in enumerate(ordered, start=1):
        new_id = f"M{idx}"
        old_id = str(m.id or "").strip().upper()
        if old_id:
            id_map[old_id] = new_id
        renumbered_mainlines.append(m.model_copy(update={"id": new_id}) if m.id != new_id else m)

    if setups is not None and any(old_k != new_v for old_k, new_v in id_map.items()):
        for idx_s, st in enumerate(setups):
            old_ml = str(getattr(st, "mainline", "") or "").strip().upper()
            if old_ml in id_map and id_map[old_ml] != old_ml:
                setups[idx_s] = st.model_copy(update={"mainline": id_map[old_ml]})

    if not candidates or not any(old_k != new_v for old_k, new_v in id_map.items()):
        return renumbered_mainlines, list(candidates)

    remapped_candidates: list[CandidateItem] = []
    for c in candidates:
        raw_linked = str(getattr(c, "linked_to", "") or "")
        if raw_linked:
            new_linked = _MAINLINE_ID_TOKEN_RE.sub(
                lambda match: id_map.get(match.group(0), match.group(0)),
                raw_linked,
            )
            remapped_candidates.append(
                c.model_copy(update={"linked_to": new_linked}) if new_linked != raw_linked else c
            )
        else:
            remapped_candidates.append(c)
    return renumbered_mainlines, remapped_candidates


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

    prompt_prev_state = (
        prev_state.model_copy(update={"mainlines": _clamp_mainlines_tactical_rulers(prev_state.mainlines, bundle.market)})
        if prev_state is not None
        else None
    )
    gate_path = target_path.parent / "llm_synthesis_gate.json"
    synthesis = await synthesize_research_state(
        bundle,
        prompt_prev_state,
        governance,
        use_llm=use_llm,
        models=models,
        timeout_sec=timeout_sec,
        evolution_summary=pre_evolution,
        fast_event_mode=fast_event_mode,
        event_context=event_context,
        gate_path=gate_path,
        persist_gate=False,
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
    breadth_capped_mls = apply_mainlines_breadth_cap(evolved.mainlines, bundle.market)
    if breadth_capped_mls != evolved.mainlines:
        evolved = evolved.model_copy(update={"mainlines": breadth_capped_mls})
    clamped_mls = _clamp_mainlines_tactical_rulers(evolved.mainlines, bundle.market)
    if clamped_mls != evolved.mainlines:
        evolved = evolved.model_copy(update={"mainlines": clamped_mls})
    norm_mls, norm_cands = _normalize_mainlines_rank_order(
        evolved.mainlines,
        evolved.candidates,
        allow_structural_rebalance=governance.allow_structural_rebalance,
    )
    if norm_mls != evolved.mainlines or norm_cands != evolved.candidates:
        evolved = evolved.model_copy(update={"mainlines": norm_mls, "candidates": norm_cands})
    ranks = ranked_baskets(bundle.market)
    use_llm_candidates = (
        synthesis.engine_mode in ("deepseek", "gemini")
        and len(evolved.candidates) >= 1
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
    merged_hints = _merge_setup_hints_preserving_bridge_guard(
        scout_bridge_items=load_scout_us_bridge(now_utc=now_utc),
        synthesis_hints=synthesis.setup_hints,
        mainlines=evolved.mainlines,
        candidates=candidates,
    )
    eff_setup_hints = merged_hints or None
    merged_initial_cal = list(evolved.calendar or []) + [
        ev for ev in (bundle.primary.calendar_events or []) if ev not in (evolved.calendar or [])
    ]
    initial_setups = build_setups(
        evolved.mainlines,
        bundle.market,
        macro_budget_pct=macro_env.risk_budget_pct,
        sec_fundamentals=sec_funds,
        calibration_map=cal_map,
        candidates=candidates,
        llm_setup_hints=eff_setup_hints,  # type: ignore[arg-type]
        target_portfolio_pct=synthesis.portfolio_pct,
        calendar_events=merged_initial_cal,
    )
    reconciled_mls = _reconcile_mainline_actions_with_setups(evolved.mainlines, initial_setups)
    if reconciled_mls != evolved.mainlines:
        evolved = evolved.model_copy(update={"mainlines": reconciled_mls})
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
            "calendar": _align_calendar_tags_with_mainlines(
                evolved.calendar,
                evolved.mainlines,
                initial_setups,
            ),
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
        merged_rebuilt_cal = list(audited_state.calendar or []) + [
            ev for ev in (bundle.primary.calendar_events or []) if ev not in (audited_state.calendar or [])
        ]
        rebuilt_setups = build_setups(
            audited_state.mainlines,
            bundle.market,
            macro_budget_pct=macro_env.risk_budget_pct,
            sec_fundamentals=sec_funds,
            calibration_map=cal_map,
            candidates=audited_state.candidates,
            llm_setup_hints=eff_setup_hints,  # type: ignore[arg-type]
            target_portfolio_pct=synthesis.portfolio_pct,
            calendar_events=merged_rebuilt_cal,
        )
        rebuilt_mls = _reconcile_mainline_actions_with_setups(audited_state.mainlines, rebuilt_setups)
        if rebuilt_mls != audited_state.mainlines:
            audited_state = audited_state.model_copy(update={"mainlines": rebuilt_mls})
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
                "calendar": _align_calendar_tags_with_mainlines(
                    audited_state.calendar,
                    audited_state.mainlines,
                    rebuilt_setups,
                ),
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
    # Fail-safe default ("0"): disabled unless explicitly opted in via 1/true/yes/on or enable_verifier=True.
    env_verifier_raw = os.getenv("DESK_ENABLE_RED_TEAM_VERIFIER")
    if env_verifier_raw is None or not env_verifier_raw.strip():
        env_verifier_raw = os.getenv("DESK_ENABLE_VERIFIER", "0")
    env_verifier = env_verifier_raw.strip().lower()
    env_verifier_enabled = env_verifier in {"1", "true", "yes", "on"}
    is_real_llm_call = (
        synthesis.engine_mode in ("deepseek", "gemini")
        and not synthesis.model_used.endswith("+fp-cache")
        and not bool((synthesis.llm_usage or {}).get("fp_cache_reused"))
    )
    should_verify = (
        use_llm
        and synthesis.engine_mode in ("deepseek", "gemini")
        and (
            enable_verifier is True
            or (
                enable_verifier is None
                and env_verifier_enabled
                and is_real_llm_call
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
        if not env_verifier_enabled:
            if carried_review:
                red_team_status = {
                    "status": "CARRIED_FORWARD",
                    "reason": "disabled_by_env",
                    "basis_batch_id": str((prev_state.evolution.publish_batch_id if (prev_state and prev_state.evolution) else "") or ""),
                    "stale": False,
                }
            else:
                red_team_status = {
                    "status": "DISABLED_BY_CONFIG",
                    "reason": "disabled_by_env",
                    "basis_batch_id": None,
                    "stale": False,
                }
        else:
            red_team_status = {
                "status": "CARRIED_FORWARD" if carried_review else "NOT_SCHEDULED",
                "reason": f"window={governance.window}",
                "basis_batch_id": str((prev_state.evolution.publish_batch_id if (prev_state and prev_state.evolution) else "") or ""),
                "stale": False,
            }

    final_mls = _clamp_mainlines_tactical_rulers(audited_state.mainlines, bundle.market)
    final_mls = _reconcile_mainline_actions_with_setups(final_mls, audited_state.setups)
    final_setups = list(audited_state.setups)
    final_mls, final_cands = _normalize_mainlines_rank_order(
        final_mls,
        audited_state.candidates,
        allow_structural_rebalance=governance.allow_structural_rebalance,
        setups=final_setups,
    )
    if (
        final_mls != audited_state.mainlines
        or final_cands != audited_state.candidates
        or final_setups != audited_state.setups
    ):
        audited_state = audited_state.model_copy(
            update={
                "mainlines": final_mls,
                "candidates": final_cands,
                "setups": final_setups,
            }
        )
    meta_final = _sync_stance_with_setups(
        audited_state.meta.model_copy(
            update={
                "brief_session": bundle.market.live.marketSession,
                "watch_gates": _build_meta_watch_gates(audited_state.mainlines, bundle.market),
            }
        ),
        audited_state.setups,
        mainlines=audited_state.mainlines,
        engine_mode=synthesis.engine_mode,
        portfolio_pct=synthesis.portfolio_pct,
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
    from src.config import resolve_build_sha

    build_meta: dict[str, Any] = {
        "data_batch_id": publish_batch_id,
        "generated_at_utc": now_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "build_sha": resolve_build_sha(),
        "rules_version": EVOLUTION_RULES_VERSION,
    }
    if synthesis.llm_usage is not None:
        build_meta["llm_usage"] = synthesis.llm_usage
    else:
        build_meta["llm_usage"] = {
            "engine": synthesis.engine_mode,
            "model": synthesis.model_used,
            "fp_cache_reused": False,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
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

        if is_real_llm_call:
            persist_llm_synthesis_gate(
                bundle,
                synthesis,
                mainlines=audited_state.mainlines,
                setups=audited_state.setups,
                gate_path=gate_path,
            )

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
    "MainlineBreadthStats",
    "ResearchDraft",
    "ResearchResult",
    "SynthesisOutput",
    "apply_mainlines_breadth_cap",
    "audit_and_repair_state",
    "build_deterministic_draft",
    "build_research_context",
    "default_state_path",
    "evaluate_governance_window",
    "evaluate_mainline_breadth",
    "evolve_state",
    "load_previous_state",
    "persist_llm_synthesis_gate",
    "resolve_tactical_ruler",
    "run_research_cycle",
    "save_state",
    "should_reuse_prev_llm_synthesis",
    "sync_directional_ruler_text",
    "synthesize_research_state",
]