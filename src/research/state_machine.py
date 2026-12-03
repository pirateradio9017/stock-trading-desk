"""Stateful M1-M5 mainline & C1-C6 candidate governance state machine with ET anti-jitter locks."""

from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from src.config import (
    TZ_CN,
    TZ_ET,
    format_cn_timestamp,
    format_et_short,
    get_market_session,
    get_market_close,
    get_research_window,
    get_us_holiday_name,
    is_us_market_holiday,
    load_settings,
)
from src.ingestion.market_data import MarketSnapshot
from src.models.schemas import (
    CandidateItem,
    EvolutionSummary,
    HistoryEntry,
    MainlineItem,
    MarketSession,
    QuantTechnicals,
    StateResponse,
)
from src.research.quant_signals import compute_atr_ruler, compute_symbol_quant_profile

logger = logging.getLogger(__name__)

GovernanceWindow = Literal[
    "HOLIDAY_LOCK",
    "INTRADAY_LOCK",
    "POST_CLOSE_SETTLE",
    "REBALANCE_WINDOW",
    "PRE_MARKET",
    "OFF_HOURS",
]

_STATUS_PREFIX_RE = re.compile(r"^\[First_seen:[^\]]*\]\s*")

_TIER_LABELS: dict[str, tuple[str, Literal["sage", "ochre", "slate"]]] = {
    "upgrade": ("准备升级", "sage"),
    "watch": ("强化跟踪", "ochre"),
    "demote": ("弱化/淘汰", "slate"),
}


@dataclass(frozen=True)
class GovernanceDecision:
    """Resolved session governance window and anti-jitter lock policy."""

    window: GovernanceWindow
    market_session: MarketSession
    allow_structural_rebalance: bool
    is_holiday: bool
    holiday_name: str | None
    reason: str
    badge_suffix: str


def evaluate_governance_window(
    now_utc: datetime,
    *,
    has_prev_state: bool = True,
    force_rebalance: bool = False,
) -> GovernanceDecision:
    """Evaluate ET market session rules to determine whether structural rebalance is allowed.

    Rules:
      - Cold start (no previous state): always allow initial mainline construction.
      - HOLIDAY_LOCK (NYSE full-day holiday): strict anti-jitter lock unless force_rebalance=True.
      - INTRADAY_LOCK (09:30-15:30 ET): strict anti-jitter lock unless force_rebalance=True.
      - POST_CLOSE_SETTLE (15:30-16:30 ET): hold structure until 16:30 ET rebalance window.
      - REBALANCE_WINDOW (16:30-17:00 ET): allow full structural rebalance, promotions, and demotions.
      - PRE_MARKET / OFF_HOURS: preserve prior structure unless cold start or force_rebalance=True.
    """
    et_dt = now_utc.astimezone(TZ_ET)
    close_hour = get_market_close(et_dt.date()).hour
    window = get_research_window(now_utc)
    session = get_market_session(now_utc)
    holiday_name = get_us_holiday_name(et_dt.date())
    is_holiday = holiday_name is not None

    if not has_prev_state:
        suffix = f"{holiday_name}休市建档" if is_holiday else "冷启动初始化建档"
        return GovernanceDecision(
            window=window,
            market_session=session,
            allow_structural_rebalance=True,
            is_holiday=is_holiday,
            holiday_name=holiday_name,
            reason="首次运行无历史 state.json，执行主线与候补池初始化建档",
            badge_suffix=suffix,
        )

    if force_rebalance:
        suffix = "强制复盘重排"
        return GovernanceDecision(
            window=window,
            market_session=session,
            allow_structural_rebalance=True,
            is_holiday=is_holiday,
            holiday_name=holiday_name,
            reason="用户或调度器显式触发强制调仓评估（force_rebalance=True）",
            badge_suffix=suffix,
        )

    if window == "HOLIDAY_LOCK":
        h_label = holiday_name or "美股休市"
        return GovernanceDecision(
            window=window,
            market_session=session,
            allow_structural_rebalance=False,
            is_holiday=True,
            holiday_name=holiday_name,
            reason=f"{h_label}全天休市，锁定 M1-M5 主线与候补骨架，仅刷新跨市场/新闻上下文",
            badge_suffix=f"{h_label}休市防抖动锁定",
        )

    if window == "INTRADAY_LOCK":
        return GovernanceDecision(
            window=window,
            market_session=session,
            allow_structural_rebalance=False,
            is_holiday=False,
            holiday_name=None,
            reason=f"美股盘中 09:30-{close_hour-1}:30 ET 防抖窗口，锁定主线骨架防止盘中噪音频繁换线",
            badge_suffix=f"盘中防抖动锁定 (09:30-{close_hour-1}:30 ET)",
        )

    if window == "POST_CLOSE_SETTLE":
        return GovernanceDecision(
            window=window,
            market_session=session,
            allow_structural_rebalance=False,
            is_holiday=False,
            holiday_name=None,
            reason=f"尾盘及盘后结算期 ({close_hour-1}:30-{close_hour}:30 ET)，等待研究调整窗口定型",
            badge_suffix="尾盘结算等待调仓",
        )

    if window == "REBALANCE_WINDOW":
        return GovernanceDecision(
            window=window,
            market_session=session,
            allow_structural_rebalance=True,
            is_holiday=False,
            holiday_name=None,
            reason=f"美股收盘后 {close_hour}:30-{close_hour+1}:00 ET 研究窗口，允许主线晋级、淘汰与权重重排",
            badge_suffix=f"盘后研究评估窗口 ({close_hour}:30 ET)",
        )

    if window == "PRE_MARKET":
        return GovernanceDecision(
            window=window,
            market_session=session,
            allow_structural_rebalance=False,
            is_holiday=False,
            holiday_name=None,
            reason="盘前流动性较薄 (04:00-09:30 ET)，锁定昨日主线骨架并更新盘前观察要点",
            badge_suffix="盘前防抖观察锁定",
        )

    return GovernanceDecision(
        window=window,
        market_session=session,
        allow_structural_rebalance=False,
        is_holiday=False,
        holiday_name=None,
        reason="非交易/周末时段防抖锁定，维持主线结构并跟踪跨市场与公告催化",
        badge_suffix="盘后/周末防抖动锁定",
    )


def default_state_path() -> Path:
    """Return default persisted state.json path from dynamic settings."""
    return load_settings().data_dir / "state.json"


def load_previous_state(state_path: Path | None = None) -> StateResponse | None:
    """Load and validate previous state.json if it exists; return None on cold start or corruption."""
    path = state_path or default_state_path()
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return StateResponse.model_validate(raw)
    except Exception as exc:
        logger.warning("Failed to load previous state from %s: %s", path, exc)
        raise ValueError(f"Invalid previous research state: {path}") from exc


def save_state(state: StateResponse, state_path: Path | None = None) -> Path:
    """Atomically persist StateResponse to state.json."""
    path = state_path or default_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    payload = state.model_dump(mode="json")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)
    return path


def _extract_syms(stocks_str: str) -> list[str]:
    syms: list[str] = []
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", stocks_str or "")
    depth = 0
    buf: list[str] = []
    parts: list[str] = []
    for ch in cleaned:
        if ch in ("(", "（"):
            depth += 1
        elif ch in (")", "）") and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf))
    for part in parts:
        part = part.strip()
        if ":" in part:
            sym = part.split(":", 1)[0].strip()
            if sym:
                syms.append(sym)
    return syms


def _strip_status_prefix(status: str) -> str:
    cleaned = _STATUS_PREFIX_RE.sub("", (status or "").strip()).strip()
    return cleaned or "持续跟踪量价与催化"


def _format_status(first_seen: str, score: int, body: str) -> str:
    clean_body = _strip_status_prefix(body)
    return f"[First_seen: {first_seen} | Score: {score}] {clean_body}"


def _refresh_spark(anchor_sym: str, fallback_spark: list[float], market: MarketSnapshot) -> list[float]:
    live_spark = market.symbol_sparks.get(anchor_sym)
    if live_spark and len(live_spark) == 11 and all(math.isfinite(x) for x in live_spark):
        return [round(float(x), 2) for x in live_spark]
    valid = [round(float(x), 2) for x in fallback_spark if math.isfinite(x)]
    if len(valid) == 11:
        return valid
    if len(valid) >= 2:
        if len(valid) > 11:
            return valid[-11:]
        return [valid[0]] * (11 - len(valid)) + valid
    return [100.0] * 11


def _compute_basket_returns(
    stocks_str: str,
    market: MarketSnapshot,
    fallback_r5: float,
    fallback_r20: float,
) -> tuple[float, float]:
    r5_vals: list[float] = []
    r20_vals: list[float] = []
    for sym in _extract_syms(stocks_str):
        q = market.get_quote(sym)
        if q:
            if q.r5 is not None and math.isfinite(q.r5):
                r5_vals.append(float(q.r5))
            if q.r20 is not None and math.isfinite(q.r20):
                r20_vals.append(float(q.r20))
    r5 = round(sum(r5_vals) / len(r5_vals), 2) if r5_vals else round(float(fallback_r5), 2)
    r20 = round(sum(r20_vals) / len(r20_vals), 2) if r20_vals else round(float(fallback_r20), 2)
    return r5, r20


def _refresh_technicals(anchor_sym: str, market: MarketSnapshot) -> QuantTechnicals | None:
    s = market.series_map.get(anchor_sym)
    if s is None or len(s.closes) < 5:
        return None
    bench_series = market.series_map.get("SPY")
    return compute_symbol_quant_profile(s, now_utc=market.fetched_at_utc, bench_series=bench_series).to_schema()


def _ensure_ruler_levels(
    anchor_sym: str,
    accel: float,
    flip: float,
    market: MarketSnapshot,
) -> tuple[float, float]:
    q = market.get_quote(anchor_sym)
    price = q.price if (q and q.price and q.price > 0) else None
    a = float(accel) if (math.isfinite(accel) and accel > 0) else 0.0
    f = float(flip) if (math.isfinite(flip) and flip > 0) else 0.0

    if price is not None:
        s = market.series_map.get(anchor_sym)
        atr14 = compute_symbol_quant_profile(s, now_utc=market.fetched_at_utc).atr14 if s is not None else None
        fb_a, fb_f = compute_atr_ruler(price, atr14=atr14, r5=q.r5 if q else None)
        if a <= 0 or a < price * 0.6 or a > price * 1.4:
            a = fb_a
        if f <= 0 or f < price * 0.6 or f > price * 1.4:
            f = fb_f
        if abs(a - f) < max(0.01, price * 0.005):
            a, f = fb_a, fb_f
    else:
        if a <= 0:
            a = 105.0
        if f <= 0 or abs(a - f) < 0.01:
            f = round(max(0.01, a * 0.92), 2)

    return round(a, 2), round(f, 2)


def _prev_state_et_date(prev_state: StateResponse) -> date | None:
    """Extract previous state's America/New_York trading date from serverSyncedAt (UTC+8)."""
    m = re.match(
        r"^(\d{4})[-/](\d{2})[-/](\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?",
        prev_state.serverSyncedAt,
    )
    if m:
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
            return dt_cn.astimezone(TZ_ET).date()
        except ValueError:
            pass
    if prev_state.history:
        m2 = re.match(
            r"^(\d{4})[-/](\d{2})[-/](\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?",
            prev_state.history[0].time,
        )
        if m2:
            try:
                if m2.group(4) is not None:
                    dt_cn = datetime(
                        int(m2.group(1)),
                        int(m2.group(2)),
                        int(m2.group(3)),
                        int(m2.group(4)),
                        int(m2.group(5) or 0),
                        int(m2.group(6) or 0),
                        tzinfo=TZ_CN,
                    )
                    return dt_cn.astimezone(TZ_ET).date()
                return date(int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
            except ValueError:
                pass
    return None


def _match_mainline(target: MainlineItem, pool: list[MainlineItem]) -> MainlineItem | None:
    for item in pool:
        if item.anchor_sym.upper() == target.anchor_sym.upper():
            return item
    return None


def _match_candidate(target: CandidateItem, pool: list[CandidateItem]) -> CandidateItem | None:
    # Slots and overlapping tickers are not stable research identities.
    return next((item for item in pool if item.name == target.name
                 and set(_extract_syms(item.stocks)) == set(_extract_syms(target.stocks))), None)



def evolve_state(
    draft_state: StateResponse,
    prev_state: StateResponse | None,
    decision: GovernanceDecision,
    now_utc: datetime,
    market: MarketSnapshot,
    *,
    history_note: tuple[str, str, str] | None = None,
    evolution_summary: EvolutionSummary | None = None,
) -> StateResponse:
    """Apply stateful M1-M5/C1-C6 evolution, anti-jitter locks, and history[20] governance."""
    et_today = now_utc.astimezone(TZ_ET).date()
    et_today_iso = et_today.isoformat()
    cn_ts = now_utc.astimezone(TZ_CN).strftime("%Y-%m-%d %H:%M UTC+8")
    et_short = format_et_short(now_utc)
    updated_at_full = f"{et_short} · {decision.badge_suffix}"[:120]

    meta = draft_state.meta.model_copy(
        update={
            "updated_at": updated_at_full,
            "updated_at_short": et_short,
        }
    )

    # Case 1: Cold start (no previous state)
    if prev_state is None:
        evolved_mainlines: list[MainlineItem] = []
        for idx, m in enumerate(draft_state.mainlines[:5], start=1):
            score = int(max(10, min(98, round(m.score))))
            accel, flip = _ensure_ruler_levels(m.anchor_sym, m.accel, m.flip, market)
            evolved_mainlines.append(
                m.model_copy(
                    update={
                        "id": f"M{idx}",
                        "first_seen": et_today_iso,
                        "score": score,
                        "status": _format_status(et_today_iso, score, m.status),
                        "accel": accel,
                        "flip": flip,
                        "spark": _refresh_spark(m.anchor_sym, m.spark, market),
                        "technicals": _refresh_technicals(m.anchor_sym, market) or m.technicals,
                    }
                )
            )

        evolved_candidates: list[CandidateItem] = []
        for idx, c in enumerate(draft_state.candidates[:6], start=1):
            r5, r20 = _compute_basket_returns(c.stocks, market, c.r5, c.r20)
            tier = c.tier
            if r5 <= -6.0 and r20 <= -12.0:
                tier = "demote"
            elif tier == "upgrade" and r5 < 0.0 and r20 < 0.0:
                tier = "watch"
            tier_label, default_tone = _TIER_LABELS[tier]
            keep_custom = (tier == c.tier and bool(c.tier_label.strip()))
            final_label = c.tier_label.strip() if keep_custom else tier_label
            final_tone = c.tone if keep_custom else ("terra" if tier == "demote" else default_tone)
            log_text = c.history_log.strip() or f"{et_today_iso} 初始纳入候补观察（5D {r5:+.2f}% / 20D {r20:+.2f}%）"
            if tier != c.tier:
                log_text = re.sub(r"纳入升级候选", "转入降级/防守观察", log_text)
                log_text = f"{log_text} -> {et_today_iso}:量化规则调整为{tier_label}(5D {r5:+.1f}%/20D {r20:+.1f}%)"
            evolved_candidates.append(
                c.model_copy(
                    update={
                        "id": f"C{idx}",
                        "tier": tier,
                        "tier_label": final_label,
                        "tone": final_tone,
                        "r5": r5,
                        "r20": r20,
                        "first_seen": et_today_iso,
                        "stale_days": 0,
                        "history_log": log_text,
                    }
                )
            )

        note_title, note_detail, note_lesson = history_note or (
            f"初始化建档 · {meta.badge}",
            f"基于 {market.live.count} 只跨市场实时行情与一手公告完成 M1-M5 主线及 C1-C6 候补池首次建档。",
            "首版建档锚定量价与因果传导证据，后续盘中与休市期启用防抖锁定，仅在收盘后研究窗口评估换线。",
        )
        init_entry = HistoryEntry(
            time=cn_ts,
            type="主线复盘",
            tone="sage",
            title=note_title,
            detail=note_detail,
            lesson=note_lesson,
        )
        return draft_state.model_copy(
            update={
                "serverSyncedAt": format_cn_timestamp(now_utc),
                "meta": meta,
                "mainlines": evolved_mainlines,
                "candidates": evolved_candidates,
                "history": [init_entry],
            }
        )

    prev_date = _prev_state_et_date(prev_state)
    day_advanced = prev_date is not None and et_today > prev_date and et_today.weekday() < 5 and not is_us_market_holiday(et_today)

    # Case 2: Locked governance window (anti-jitter lock preserves M1-M5 structural slots)
    if not decision.allow_structural_rebalance:
        locked_mainlines: list[MainlineItem] = []
        for idx, prev_m in enumerate(prev_state.mainlines[:5], start=1):
            matched = _match_mainline(prev_m, draft_state.mainlines)
            if matched is not None:
                raw_delta = matched.score - prev_m.score
                clamped_delta = max(-5, min(5, raw_delta))
                new_score = int(max(10, min(98, prev_m.score + clamped_delta)))
                same_anchor = matched.anchor_sym.upper() == prev_m.anchor_sym.upper()
                new_action = matched.action if same_anchor else prev_m.action
                new_action_tone = matched.action_tone if same_anchor else prev_m.action_tone
                new_chain = matched.chain if same_anchor else prev_m.chain
                new_plain = matched.plain if same_anchor else prev_m.plain
                new_summary = matched.summary if same_anchor else prev_m.summary
                new_watch = matched.watch_points if same_anchor else prev_m.watch_points
                new_url = (matched.source_url or prev_m.source_url) if same_anchor else prev_m.source_url
                new_reasoning = (matched.reasoning or prev_m.reasoning) if same_anchor else prev_m.reasoning
                cand_accel = matched.accel if same_anchor else prev_m.accel
                cand_flip = matched.flip if same_anchor else prev_m.flip
                matched_syms = _extract_syms(matched.stocks)
                new_stocks = (
                    matched.stocks
                    if (
                        same_anchor
                        and len(matched_syms) >= 2
                        and any(s.upper() == prev_m.anchor_sym.upper() for s in matched_syms)
                    )
                    else prev_m.stocks
                )
                matched_status = _strip_status_prefix(matched.status) if same_anchor else ""
                status_body = matched_status if matched_status else f"防抖锁定保持骨架（{decision.window}）"
            else:
                new_score = prev_m.score
                new_action = prev_m.action
                new_action_tone = prev_m.action_tone
                new_chain = prev_m.chain
                new_plain = prev_m.plain
                new_summary = prev_m.summary
                new_watch = prev_m.watch_points
                new_url = prev_m.source_url
                new_reasoning = prev_m.reasoning
                cand_accel = prev_m.accel
                cand_flip = prev_m.flip
                new_stocks = prev_m.stocks
                status_body = _strip_status_prefix(prev_m.status) or f"防抖锁定保持骨架（{decision.window}）"

            accel, flip = _ensure_ruler_levels(prev_m.anchor_sym, cand_accel, cand_flip, market)
            locked_mainlines.append(
                prev_m.model_copy(
                    update={
                        "id": f"M{idx}",
                        "action": new_action,
                        "action_tone": new_action_tone,
                        "score": new_score,
                        "status": _format_status(prev_m.first_seen, new_score, status_body),
                        "chain": new_chain,
                        "stocks": new_stocks,
                        "accel": accel,
                        "flip": flip,
                        "spark": _refresh_spark(prev_m.anchor_sym, prev_m.spark, market),
                        "plain": new_plain,
                        "summary": new_summary,
                        "watch_points": new_watch,
                        "source_url": new_url,
                        "reasoning": new_reasoning,
                        "technicals": _refresh_technicals(prev_m.anchor_sym, market) or prev_m.technicals,
                    }
                )
            )

        locked_candidates: list[CandidateItem] = []
        for idx, prev_c in enumerate(prev_state.candidates[:6], start=1):
            matched_c = _match_candidate(prev_c, draft_state.candidates)
            if matched_c is None:
                prev_syms = set(_extract_syms(prev_c.stocks))
                matched_c = next(
                    (
                        item for item in draft_state.candidates
                        if item.id == prev_c.id and prev_syms and (prev_syms & set(_extract_syms(item.stocks)))
                    ),
                    None,
                )
            eff_stocks = (
                matched_c.stocks
                if (matched_c and _extract_syms(matched_c.stocks))
                else prev_c.stocks
            )
            r5, r20 = _compute_basket_returns(eff_stocks, market, prev_c.r5, prev_c.r20)
            stale = prev_c.stale_days
            if day_advanced:
                stale = stale + 1 if abs(r5) < 1.5 else 0
            tier = prev_c.tier
            # Structural demotion is deferred until the rebalance window, while commentary refreshes when matched.
            tier_label, default_tone = _TIER_LABELS[tier]
            final_c_label = (
                matched_c.tier_label.strip()
                if (matched_c and matched_c.tier == tier and matched_c.tier_label.strip())
                else (prev_c.tier_label or tier_label)
            )
            final_c_tone = (
                matched_c.tone
                if (matched_c and matched_c.tier == tier)
                else (default_tone if tier != prev_c.tier else prev_c.tone)
            )
            new_plain = matched_c.plain if matched_c and matched_c.plain.strip() else prev_c.plain
            new_rule = matched_c.rule if matched_c and matched_c.rule.strip() else prev_c.rule
            log_text = (
                matched_c.history_log.strip()
                if (matched_c and matched_c.history_log.strip() and prev_c.tier == matched_c.tier)
                else (prev_c.history_log.strip() or f"{prev_c.first_seen} 持续跟踪")
            )
            if tier == "demote" and "纳入升级候选" in log_text:
                log_text = log_text.replace("纳入升级候选", "触发弱化/淘汰观察")
            locked_candidates.append(
                prev_c.model_copy(
                    update={
                        "id": f"C{idx}",
                        "tier": tier,
                        "tier_label": final_c_label,
                        "tone": final_c_tone,
                        "stocks": eff_stocks,
                        "r5": r5,
                        "r20": r20,
                        "plain": new_plain,
                        "rule": new_rule,
                        "stale_days": stale,
                        "history_log": log_text,
                    }
                )
            )

        has_live_note = bool(
            history_note
            and history_note[0].strip()
            and not history_note[0].strip().startswith("定量研判同步")
        )
        if has_live_note and history_note is not None:
            session_type_map = {
                "OFF_HOURS": "亚盘/夜盘巡检",
                "PRE_MARKET": "盘前巡检",
                "INTRADAY": "盘中巡检",
                "AFTER_HOURS": "盘后巡检",
                "HOLIDAY": "休市巡检",
            }
            insp_type = session_type_map.get(decision.market_session, "防抖锁定")
            lock_entry = HistoryEntry(
                time=cn_ts,
                type=insp_type,
                tone="sage",
                title=history_note[0].strip(),
                detail=history_note[1].strip(),
                lesson=history_note[2].strip() or "按跨时区实盘催化剂动态校准关键观察位与风险边界。",
            )
        else:
            lock_entry = HistoryEntry(
                time=cn_ts,
                type="防抖锁定",
                tone="slate",
                title=f"{decision.badge_suffix} · 维持 M1-M5 主线骨架",
                detail=f"{decision.reason}。最新行情与跨市场动态已同步，主线排名与归属等待收盘后研究窗口统一复核。",
                lesson="遵守时段纪律：盘中噪音与休市无量期不随意切换主线，避免追涨杀跌导致观察框架漂移。",
            )
        history = list(prev_state.history)
        same_et_day = prev_date == et_today
        if (
            history
            and history[0].type == lock_entry.type
            and same_et_day
            and (lock_entry.type != "防抖锁定" or decision.badge_suffix in history[0].title)
        ):
            history[0] = lock_entry
        else:
            history.insert(0, lock_entry)

        return draft_state.model_copy(
            update={
                "serverSyncedAt": format_cn_timestamp(now_utc),
                "meta": meta,
                "mainlines": locked_mainlines,
                "candidates": locked_candidates,
                "history": history[:20],
            }
        )

    # Case 3: Rebalance window (16:30 ET or force_rebalance=True)
    prev_anchors = {m.anchor_sym.upper(): m for m in prev_state.mainlines}
    prev_cand_anchors = {
        sym.upper(): c
        for c in prev_state.candidates
        for sym in _extract_syms(c.stocks)
    }

    rebalanced_mainlines: list[MainlineItem] = []
    promoted_titles: list[str] = []
    new_anchors: set[str] = set()

    for idx, m in enumerate(draft_state.mainlines[:5], start=1):
        matched_prev = _match_mainline(m, prev_state.mainlines)
        anchor_upper = m.anchor_sym.upper()
        new_anchors.add(anchor_upper)

        if matched_prev is not None and matched_prev.anchor_sym.upper() == anchor_upper:
            first_seen = matched_prev.first_seen
            status_body = _strip_status_prefix(m.status)
        else:
            first_seen = et_today_iso
            promoted_titles.append(f"{m.title}({m.anchor_sym})")
            from_cand = prev_cand_anchors.get(anchor_upper)
            status_body = (
                f"由候补 {from_cand.id} 晋升主线 · {_strip_status_prefix(m.status)}"
                if from_cand
                else f"新晋主线 · {_strip_status_prefix(m.status)}"
            )

        score = int(max(10, min(98, round(m.score))))
        accel, flip = _ensure_ruler_levels(m.anchor_sym, m.accel, m.flip, market)
        rebalanced_mainlines.append(
            m.model_copy(
                update={
                    "id": f"M{idx}",
                    "first_seen": first_seen,
                    "score": score,
                    "status": _format_status(first_seen, score, status_body),
                    "accel": accel,
                    "flip": flip,
                    "spark": _refresh_spark(m.anchor_sym, m.spark, market),
                    "technicals": _refresh_technicals(m.anchor_sym, market) or m.technicals,
                }
            )
        )

    dropped_titles = [
        f"{pm.title}({pm.anchor_sym})"
        for anchor, pm in prev_anchors.items()
        if anchor not in new_anchors
    ]

    rebalanced_candidates: list[CandidateItem] = []
    demoted_cands: list[str] = []
    for idx, c in enumerate(draft_state.candidates[:6], start=1):
        matched_prev_c = _match_candidate(c, prev_state.candidates)
        r5, r20 = _compute_basket_returns(c.stocks, market, c.r5, c.r20)
        if matched_prev_c is not None:
            first_seen = matched_prev_c.first_seen
            stale = matched_prev_c.stale_days
            if day_advanced:
                if abs(r5) < 1.5 and r20 < 3.0:
                    stale += 1
                elif abs(r5) >= 2.5:
                    stale = 0
        else:
            first_seen = et_today_iso
            stale = 0

        tier = c.tier
        if stale >= 5 or (r5 <= -6.0 and r20 <= -12.0):
            tier = "demote"
            demoted_cands.append(c.name)
        elif r5 >= 2.5 and r20 >= 6.0 and stale == 0:
            tier = "upgrade"

        tier_label, default_tone = _TIER_LABELS[tier]
        keep_rebal_custom = (tier == c.tier and bool(c.tier_label.strip()))
        final_rebal_label = c.tier_label.strip() if keep_rebal_custom else tier_label
        final_rebal_tone = c.tone if keep_rebal_custom else ("terra" if tier == "demote" else default_tone)
        prev_log = (matched_prev_c.history_log if matched_prev_c else "").strip()
        step_note = f"{et_today_iso}:{final_rebal_label}(5D {r5:+.1f}%)"
        combined_log = f"{prev_log} -> {step_note}" if prev_log and step_note not in prev_log else (c.history_log.strip() or step_note)
        while len(combined_log) > 200 and " -> " in combined_log:
            combined_log = combined_log.split(" -> ", 1)[1]
        if len(combined_log) > 200:
            combined_log = combined_log[:199] + "…"

        rebalanced_candidates.append(
            c.model_copy(
                update={
                    "id": f"C{idx}",
                    "tier": tier,
                    "tier_label": final_rebal_label,
                    "tone": final_rebal_tone,
                    "r5": r5,
                    "r20": r20,
                    "first_seen": first_seen,
                    "stale_days": stale,
                    "history_log": combined_log,
                }
            )
        )

    history = list(prev_state.history)
    if promoted_titles:
        ev_type = "晋升主线"
        ev_tone: Literal["sage", "terra", "ochre", "slate"] = "sage"
        ev_title = f"盘后研究晋升：{', '.join(promoted_titles[:2])}"
        drop_clause = f"；同时移出 {', '.join(dropped_titles[:2])}" if dropped_titles else ""
        ev_detail = f"收盘定型确认资金强弱切换，新晋主线 {', '.join(promoted_titles)}{drop_clause}。"
        ev_lesson = "主线轮动必须由收盘后多日量价与基本面催化共同确认，淘汰转弱旧线才能保持组合锐度。"
    elif dropped_titles or demoted_cands:
        ev_type = "降级淘汰"
        ev_tone = "terra"
        targets = dropped_titles or demoted_cands
        ev_title = f"调仓弱化/淘汰：{', '.join(targets[:2])}"
        ev_detail = f"动量衰减或持续停滞触发降级规则（{', '.join(targets[:3])}），收紧跟踪权重。"
        ev_lesson = "对长期停滞或显著跑输基准的伪主线果断降级，把注意力集中在资金真实共识链条。"
    else:
        ev_type = "主线复盘"
        ev_tone = "ochre"
        if history_note:
            ev_title, ev_detail, ev_lesson = history_note
        else:
            ev_title = f"收盘复盘定型 · {meta.badge}"
            ev_detail = f"盘后研究复核 M1-M5 主线与 C1-C6 候补强弱，核心主线结构延续，更新评分与触发锚点。"
            ev_lesson = "趋势延续期以关键加速位/证伪位跟踪为主，不因单日波动破坏主线框架。"

    if evolution_summary is not None and evolution_summary.adaptive_rules:
        top_rule = evolution_summary.adaptive_rules[0]
        if top_rule not in ev_lesson:
            ev_lesson = f"{ev_lesson.rstrip('。')}。{top_rule}"

    history.insert(
        0,
        HistoryEntry(
            time=cn_ts,
            type=ev_type,
            tone=ev_tone,
            title=ev_title,
            detail=ev_detail,
            lesson=ev_lesson,
        ),
    )

    return draft_state.model_copy(
        update={
            "serverSyncedAt": format_cn_timestamp(now_utc),
            "meta": meta,
            "mainlines": rebalanced_mainlines,
            "candidates": rebalanced_candidates,
            "history": history[:20],
        }
    )
