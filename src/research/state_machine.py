"""Stateful M1-M5 mainline & C1-C6 candidate governance state machine with ET anti-jitter locks."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

from src.config import (
    ROTATION_THEMES,
    SYMBOL_SPEC_MAP,
    TZ_CN,
    TZ_ET,
    format_cn_timestamp,
    format_et_short,
    get_market_session,
    get_market_close,
    get_research_window,
    get_us_holiday_name,
    is_daily_clearing_pause,
    is_us_market_holiday,
    is_us_weekend_closed,
    load_settings,
)
from src.ingestion import classify_quote_freshness
from src.ingestion.market_data import MarketSnapshot
from src.models.schemas import (
    CandidateItem,
    EvolutionSummary,
    HistoryEntry,
    MainlineItem,
    MarketSession,
    QuantTechnicals,
    RulerStatus,
    StateResponse,
)
from src.research.quant_signals import (
    compute_atr_ruler,
    compute_symbol_quant_profile,
    compute_theme_rrg_map,
    resolve_tactical_ruler,
)
from src.storage import atomic_write_json_file, resolve_committed_artifact_path

logger = logging.getLogger(__name__)

GovernanceWindow = Literal[
    "HOLIDAY_LOCK",
    "INTRADAY_LOCK",
    "POST_CLOSE_SETTLE",
    "REBALANCE_WINDOW",
    "PRE_MARKET",
    "NIGHT_SESSION",
    "OFF_HOURS",
]

_STATUS_PREFIX_RE = re.compile(r"^\[First_seen:[^\]]*\]\s*")
_BREADTH_TAG_RE = re.compile(r"\[宽度\s+\d+/\d+[^\]]*\]\s*")
_OFFENSIVE_ACTION_RE = re.compile(r"(?:核心|重仓|全线|积极|防守).{0,2}主攻|积极进攻")
_OFFENSIVE_OR_SPLIT_ACTION_RE = re.compile(r"(?:核心|重仓|全线|积极|防守).{0,2}主攻|积极进攻|分化观察")

_TIER_LABELS: dict[str, tuple[str, Literal["sage", "ochre", "slate"]]] = {
    "upgrade": ("晋升预备", "sage"),
    "watch": ("强化跟踪", "ochre"),
    "demote": ("弱化/淘汰", "slate"),
}
_LINKED_ML_ID_RE = re.compile(r"^(M[1-5])\b", re.IGNORECASE)
_CORE_TITLE_CLEAN_RE = re.compile(r"[\s·•\-—–:：/()（）\[\]【】,，、.。]+")
_CAND_LEGACY_UPGRADE_LABEL_RE = re.compile(r"(?:已)?晋升(?:事件)?主攻")
_CAND_LAGGING_FORBIDDEN_LABEL_RE = re.compile(r"晋升|主攻|领涨象限")


def sanitize_candidate_tier_label(tier_label: str, name: str, tier: str) -> str:
    """Prevent candidate.tier_label from echoing the sector name, using legacy '已晋升主攻', or staying empty."""
    default_label = _TIER_LABELS.get(tier, ("强化跟踪", "ochre"))[0]
    raw_lbl = (tier_label or "").strip()
    raw_name = (name or "").strip()
    if not raw_lbl:
        return default_label
    if _CAND_LEGACY_UPGRADE_LABEL_RE.search(raw_lbl):
        raw_lbl = _CAND_LEGACY_UPGRADE_LABEL_RE.sub("晋升预备", raw_lbl) if tier == "upgrade" else default_label
    if tier != "upgrade" and "晋升" in raw_lbl:
        return default_label
    if raw_name and (
        raw_lbl == raw_name
        or _CORE_TITLE_CLEAN_RE.sub("", raw_lbl) == _CORE_TITLE_CLEAN_RE.sub("", raw_name)
    ):
        return default_label
    return raw_lbl


def _build_theme_rrg_rows(
    market: MarketSnapshot,
    draft_state: StateResponse,
) -> list[dict[str, object]]:
    """Build candidate-matchable theme RRG rows from live market history and draft theme_comparison."""
    rrg_map = compute_theme_rrg_map(market)
    rows: list[dict[str, object]] = []
    seen_names: set[str] = set()
    for tname, members in ROTATION_THEMES.items():
        info = rrg_map.get(tname)
        if info and info.get("quadrant"):
            rows.append(
                {
                    "name": tname,
                    "members": tuple(members),
                    "rrg_quadrant": str(info["quadrant"]).upper(),
                }
            )
            seen_names.add(tname)
    for tc in draft_state.theme_comparison or ():
        quad = str(tc.rrg_quadrant or "").upper()
        if quad and tc.name not in seen_names:
            rows.append(
                {
                    "name": tc.name,
                    "members": tuple(tc.members or ()),
                    "rrg_quadrant": quad,
                }
            )
            seen_names.add(tc.name)
    return rows


def _resolve_candidate_rrg_quadrant(
    name: str,
    stocks: str,
    theme_rrg_rows: list[dict[str, object]],
) -> str:
    """Resolve matched standard theme RRG quadrant for a candidate card."""
    if not theme_rrg_rows:
        return ""
    cname = str(name or "").strip()
    if cname:
        for row in theme_rrg_rows:
            tname = str(row.get("name") or "").strip()
            if tname and tname == cname:
                return str(row.get("rrg_quadrant") or "").upper()
        for row in theme_rrg_rows:
            tname = str(row.get("name") or "").strip()
            if tname and (tname in cname or (len(cname) >= 4 and cname in tname)):
                return str(row.get("rrg_quadrant") or "").upper()
    cand_syms = set(_extract_syms(stocks or ""))
    if len(cand_syms) >= 2:
        best_quad = ""
        best_overlap = 0
        for row in theme_rrg_rows:
            members = {str(s).strip().upper() for s in (row.get("members") or ()) if str(s).strip()}
            if not members:
                continue
            ov = len(cand_syms & members)
            if ov >= 2 and ov * 2 >= len(cand_syms) and ov * 2 >= len(members) and ov > best_overlap:
                best_overlap = ov
                best_quad = str(row.get("rrg_quadrant") or "").upper()
        if best_quad:
            return best_quad
    return ""


def _titles_share_core_prefix(cand_name: str, ml_title: str) -> bool:
    c_clean = _CORE_TITLE_CLEAN_RE.sub("", (cand_name or "").strip())
    m_clean = _CORE_TITLE_CLEAN_RE.sub("", (ml_title or "").strip())
    if len(c_clean) < 3 or len(m_clean) < 3:
        return False
    if m_clean.startswith(c_clean) or c_clean.startswith(m_clean):
        return True
    prefix_len = 0
    for ch_a, ch_b in zip(c_clean, m_clean):
        if ch_a == ch_b:
            prefix_len += 1
        else:
            break
    return prefix_len >= 4


def is_candidate_duplicate_of_mainline(
    cand: CandidateItem,
    mainlines: list[MainlineItem],
) -> bool:
    """Detect whether a C1-C6 candidate duplicates an active M1-M5 mainline via roster, anchor, or linked_to."""
    c_syms = {s.upper() for s in _extract_syms(cand.stocks)}
    ml_by_id = {str(m.id or "").strip().upper(): m for m in mainlines}
    ml_anchors = {(m.anchor_sym or "").strip().upper() for m in mainlines if m.anchor_sym}

    # 1) Direct linked_to -> active M1-M5 with same core title prefix OR any shared member stock
    m_link = _LINKED_ML_ID_RE.match((cand.linked_to or "").strip())
    if m_link:
        target_ml = ml_by_id.get(m_link.group(1).upper())
        if target_ml is not None:
            t_syms = {(target_ml.anchor_sym or "").strip().upper(), *(s.upper() for s in _extract_syms(target_ml.stocks))} - {""}
            if _titles_share_core_prefix(cand.name, target_ml.title) or bool(c_syms & t_syms):
                return True

    # 2) Anchor / >=50% roster overlap / title prefix + shared stock against any active mainline
    for m in mainlines:
        m_syms = {(m.anchor_sym or "").strip().upper(), *(s.upper() for s in _extract_syms(m.stocks))} - {""}
        if c_syms and m_syms:
            if c_syms & ml_anchors and len(c_syms & ml_anchors) * 2 >= min(2, len(c_syms)):
                return True
            if len(c_syms & m_syms) * 2 >= min(len(c_syms), len(m_syms)):
                return True
            if _titles_share_core_prefix(cand.name, m.title) and bool(c_syms & m_syms):
                return True
    return False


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

    if window == "NIGHT_SESSION":
        return GovernanceDecision(
            window=window,
            market_session=session,
            allow_structural_rebalance=False,
            is_holiday=False,
            holiday_name=None,
            reason="美股 23 小时夜盘时段 (21:00-04:00 ET)，锁定主线骨架防薄量抖动，实时追踪夜盘报价、亚欧联动与突发消息催化",
            badge_suffix="23H夜盘实时跟踪锁定",
        )

    if is_us_weekend_closed(now_utc):
        return GovernanceDecision(
            window=window,
            market_session=session,
            allow_structural_rebalance=False,
            is_holiday=False,
            holiday_name=None,
            reason="美股周末双休闭市（周五盘后至周日开市前），锁定周五收盘主线骨架并跟踪周末突发催化与下周开盘预案",
            badge_suffix="周末休市复盘锁定",
        )

    if is_daily_clearing_pause(now_utc):
        return GovernanceDecision(
            window=window,
            market_session=session,
            allow_structural_rebalance=False,
            is_holiday=False,
            holiday_name=None,
            reason="美股 23/5 日度清算维护暂停 (20:00-21:00 ET)，维持主线结构待 21:00 ET 夜盘开启",
            badge_suffix="23/5 日度清算暂停",
        )

    return GovernanceDecision(
        window=window,
        market_session=session,
        allow_structural_rebalance=False,
        is_holiday=False,
        holiday_name=None,
        reason="非交易/跨市场时段防抖锁定，维持主线结构并跟踪期指、亚欧盘面与公告催化",
        badge_suffix="休市/跨市场防抖锁定",
    )


def default_state_path() -> Path:
    """Return default persisted state.json path from dynamic settings."""
    return load_settings().data_dir / "state.json"


def load_previous_state(state_path: Path | None = None) -> StateResponse | None:
    """Load and validate previous state.json; return None when missing and raise ValueError on parse/schema failure."""
    path = resolve_committed_artifact_path(state_path or default_state_path(), "state")
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return StateResponse.model_validate(raw)
    except Exception as exc:
        logger.warning("Failed to load previous state from %s: %s", path, exc)
        raise ValueError(f"Invalid previous research state: {path}") from exc


def save_state(state: StateResponse, state_path: Path | None = None) -> Path:
    """Atomically persist StateResponse to state.json using a unique temp file."""
    path = state_path or default_state_path()
    payload = state.model_dump(mode="json")
    return atomic_write_json_file(path, payload)


_MA_BUYOUT_TARGET_TOKEN_RE = re.compile(r"并购标的|被收购方|收购标的|洽购标的|并购目标", re.IGNORECASE)
_MA_BUYOUT_CAND_RE = re.compile(
    r"并购标的|被收购方|换股并购|并购套利|收购套利|并购折价|洽购|收购.{0,18}(?:引爆|暴涨|溢价)",
    re.IGNORECASE,
)


def _split_stock_entries(stocks_str: str) -> list[str]:
    """Split top-level stock entries outside parentheses across comma / middle-dot / Chinese pause separators."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", stocks_str or "")
    depth = 0
    buf: list[str] = []
    parts: list[str] = []
    for ch in cleaned:
        if ch in ("(", "（"):
            depth += 1
        elif ch in (")", "）") and depth > 0:
            depth -= 1
        if ch in (",", "，", "、", "·", ";", "；", "|") and depth == 0:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_syms(stocks_str: str) -> list[str]:
    syms: list[str] = []
    for part in _split_stock_entries(stocks_str):
        if ":" in part:
            sym = part.split(":", 1)[0].strip()
            if sym and re.fullmatch(r"[A-Za-z0-9^.=_-]{1,12}", sym):
                syms.append(sym)
    return syms


def _extract_tradable_syms_for_returns(stocks_str: str) -> list[str]:
    """Extract basket symbols while excluding capped M&A buyout targets whenever tradable peers exist."""
    all_syms: list[str] = []
    non_buyout: list[str] = []
    for part in _split_stock_entries(stocks_str):
        if ":" not in part:
            continue
        sym, desc = part.split(":", 1)
        sym = sym.strip()
        if not sym or not re.fullmatch(r"[A-Za-z0-9^.=_-]{1,12}", sym):
            continue
        all_syms.append(sym)
        if not _MA_BUYOUT_TARGET_TOKEN_RE.search(desc):
            non_buyout.append(sym)
    return non_buyout if non_buyout else all_syms


def _is_ma_buyout_candidate(name: str, stocks: str, plain: str = "") -> bool:
    return bool(_MA_BUYOUT_CAND_RE.search(f"{name} {stocks} {plain}"))


def _compute_basket_1d_avg(stocks_str: str, market: MarketSnapshot) -> float | None:
    vals: list[float] = []
    for sym in _extract_tradable_syms_for_returns(stocks_str):
        q = market.get_quote(sym)
        if q and q.chg is not None and math.isfinite(q.chg):
            vals.append(float(q.chg))
    return round(sum(vals) / len(vals), 2) if vals else None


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
    *,
    is_buyout: bool = False,
) -> tuple[float, float]:
    r5_vals: list[float] = []
    r20_vals: list[float] = []
    for sym in _extract_tradable_syms_for_returns(stocks_str):
        q = market.get_quote(sym)
        if q:
            if q.r5 is not None and math.isfinite(q.r5):
                r5_vals.append(float(q.r5))
            if q.r20 is not None and math.isfinite(q.r20):
                r20_vals.append(float(q.r20))
    fb_r5 = float(fallback_r5) if (fallback_r5 is not None and math.isfinite(float(fallback_r5))) else 0.0
    fb_r20 = float(fallback_r20) if (fallback_r20 is not None and math.isfinite(float(fallback_r20))) else 0.0
    if r5_vals:
        r5 = round(sum(r5_vals) / len(r5_vals), 2)
    elif is_buyout and abs(fb_r5) > 25.0:
        r5 = 0.0
    else:
        r5 = round(fb_r5, 2)
    if r20_vals:
        r20 = round(sum(r20_vals) / len(r20_vals), 2)
    elif is_buyout and abs(fb_r20) > 50.0:
        r20 = 0.0
    else:
        r20 = round(fb_r20, 2)
    return r5, r20


def _count_trading_days_between(start_iso: str, end_date: date) -> int:
    try:
        cur = date.fromisoformat(str(start_iso or "")[:10])
    except ValueError:
        return 0
    if cur >= end_date:
        return 0
    days = 0
    while cur < end_date:
        cur += timedelta(days=1)
        if cur.weekday() < 5 and not is_us_market_holiday(cur):
            days += 1
    return days


def _build_rotation_replacement_pool(
    market: MarketSnapshot,
    mainlines: list[MainlineItem],
    existing_syms: set[str],
    existing_names: set[str],
    et_today_iso: str,
) -> list[CandidateItem]:
    """Build fresh non-overlapping rotation candidates from canonical 19 themes when rebalance slots go stale/duplicate."""
    from src.config import ROTATION_THEMES, SYMBOL_NAME_MAP
    from src.research.rotation import RULE as ROTATION_RULE, ranked_baskets, rotation_candidates

    ml_syms = {
        s.upper()
        for m in mainlines
        for s in (m.anchor_sym, *_extract_syms(m.stocks))
        if s
    }
    rows = ranked_baskets(market)
    filtered_rows = []
    for row in rows:
        name = str(row.get("name") or "")
        members = {str(s).upper() for s in (row.get("members") or ())}
        if not name or not members or name in existing_names:
            continue
        if len(members & ml_syms) / max(1, len(members)) >= 0.5:
            continue
        if len(members & existing_syms) / max(1, len(members)) >= 0.5:
            continue
        filtered_rows.append(row)
    if filtered_rows:
        return rotation_candidates(filtered_rows, mainlines, [], et_today_iso, market=market)

    # Quote-based fallback when aligned daily series are partial
    spy_q = market.get_quote("SPY")
    spy_r5 = float(spy_q.r5) if (spy_q and spy_q.r5 is not None and math.isfinite(spy_q.r5)) else 0.0
    fallback_items: list[tuple[float, CandidateItem]] = []
    for name, syms in ROTATION_THEMES.items():
        if name in existing_names:
            continue
        mem_set = {s.upper() for s in syms}
        if len(mem_set & ml_syms) / max(1, len(mem_set)) >= 0.5:
            continue
        if len(mem_set & existing_syms) / max(1, len(mem_set)) >= 0.5:
            continue
        valid = []
        for s in syms:
            q = market.get_quote(s)
            if q and q.price is not None and q.r5 is not None and q.r20 is not None:
                valid.append((s, float(q.r5), float(q.r20)))
        if len(valid) < min(2, len(syms)):
            continue
        r5 = round(sum(x[1] for x in valid) / len(valid), 2)
        r20 = round(sum(x[2] for x in valid) / len(valid), 2)
        ex5 = round(r5 - spy_r5, 2)
        tier: Literal["upgrade", "watch", "demote"] = (
            "upgrade" if (r5 >= 2.5 and r20 >= 6.0 and ex5 > 0) else ("demote" if (r5 <= -6.0 and r20 <= -12.0) else "watch")
        )
        lbl, tone = _TIER_LABELS[tier]
        stocks = ", ".join(f"{s}:{SYMBOL_NAME_MAP.get(s, s)}" for s, _, _ in valid)
        fallback_items.append(
            (
                r5 + 0.3 * r20,
                CandidateItem(
                    id="C1",
                    tier=tier,
                    tier_label=lbl,
                    tone=tone,
                    name=name,
                    linked_to="独立轮动观察",
                    stocks=stocks,
                    r5=r5,
                    r20=r20,
                    as_of=et_today_iso,
                    excess5=ex5,
                    first_seen=et_today_iso,
                    plain=f"5日等权 {r5:+.2f}%（相对标普 {ex5:+.2f}pp），20日 {r20:+.2f}%，由 19 大标准主题自动补位跟踪。",
                    rule=ROTATION_RULE,
                    history_log=f"{et_today_iso} 自动轮动补位（5D {r5:+.1f}%）",
                ),
            )
        )
    fallback_items.sort(key=lambda x: -x[0])
    return [item for _, item in fallback_items]


def _refresh_technicals(anchor_sym: str, market: MarketSnapshot) -> QuantTechnicals | None:
    s = market.series_map.get(anchor_sym)
    if s is None or len(s.closes) < 5:
        return None
    bench_series = market.series_map.get("SPY")
    return compute_symbol_quant_profile(s, now_utc=market.fetched_at_utc, bench_series=bench_series).to_schema()


@dataclass(frozen=True)
class MainlineBreadthStats:
    """Deterministic constituent-level breadth audit for a single mainline."""

    healthy_count: int
    total_count: int
    healthy_syms: tuple[str, ...]
    unhealthy_syms: tuple[str, ...]
    cap_score: int | None
    tag: str


def _resolve_symbol_5d_return(sym: str, market: MarketSnapshot) -> float | None:
    q = market.get_quote(sym)
    if q is not None and q.r5 is not None and math.isfinite(q.r5):
        return float(q.r5)
    ser = market.series_map.get(sym)
    if ser is not None and len(ser.closes) >= 6:
        c_now = ser.closes[-1]
        c_prev = ser.closes[-6]
        if (
            c_now is not None
            and c_prev is not None
            and math.isfinite(c_now)
            and math.isfinite(c_prev)
            and c_prev > 0
        ):
            return ((float(c_now) - float(c_prev)) / float(c_prev)) * 100.0
    return None


def evaluate_mainline_breadth(
    mainline: MainlineItem,
    market: MarketSnapshot,
) -> MainlineBreadthStats:
    """Measure constituent breadth via underlying quant_profile: not ice_veto AND (above_bbi OR 5D excess vs SPY > 0)."""
    ordered_syms: list[str] = []
    seen: set[str] = set()
    raw_members = _extract_syms(mainline.stocks)
    anchor_u = str(mainline.anchor_sym or "").strip().upper()
    if anchor_u:
        ordered_syms.append(anchor_u)
        seen.add(anchor_u)
    for raw_s in raw_members:
        su = str(raw_s or "").strip().upper()
        if su and su not in seen:
            ordered_syms.append(su)
            seen.add(su)

    spy_ser = market.series_map.get("SPY") or market.series_map.get("^GSPC")
    spy_r5 = _resolve_symbol_5d_return("SPY", market)
    if spy_r5 is None:
        spy_r5 = _resolve_symbol_5d_return("^GSPC", market)

    healthy_syms: list[str] = []
    unhealthy_syms: list[str] = []
    for sym in ordered_syms:
        ser = market.series_map.get(sym)
        prof = (
            compute_symbol_quant_profile(ser, now_utc=market.fetched_at_utc, bench_series=spy_ser)
            if ser is not None
            else None
        )
        sym_r5 = _resolve_symbol_5d_return(sym, market)
        excess_5d = (sym_r5 - spy_r5) if (sym_r5 is not None and spy_r5 is not None) else None

        ice_veto = bool(prof.ice_veto) if prof is not None else False
        above_bbi = prof.above_bbi if prof is not None else None
        has_signal = (prof is not None and (ice_veto or above_bbi is not None)) or (excess_5d is not None)
        if not has_signal:
            continue

        is_healthy = (not ice_veto) and (
            (above_bbi is True) or (excess_5d is not None and excess_5d > 0.0)
        )
        if is_healthy:
            healthy_syms.append(sym)
        else:
            unhealthy_syms.append(sym)

    healthy_count = len(healthy_syms)
    total_count = healthy_count + len(unhealthy_syms)
    if total_count >= 1 and healthy_count == 0:
        cap_score: int | None = 40
        tag = f"[宽度 0/{total_count}·全线走弱待淘汰]"
    elif total_count >= 2 and healthy_count <= 1:
        cap_score = 65
        tag = f"[宽度 {healthy_count}/{total_count}·仅龙头独撑]"
    else:
        cap_score = None
        tag = ""

    return MainlineBreadthStats(
        healthy_count=healthy_count,
        total_count=total_count,
        healthy_syms=tuple(healthy_syms),
        unhealthy_syms=tuple(unhealthy_syms),
        cap_score=cap_score,
        tag=tag,
    )


def apply_mainlines_breadth_cap(
    mainlines: list[MainlineItem],
    market: MarketSnapshot,
) -> list[MainlineItem]:
    """Deterministically enforce sector breadth score caps (<=65 for solo leader, <=40 for 0 healthy)."""
    if not mainlines or market is None or not hasattr(market, "series_map"):
        return list(mainlines)
    out: list[MainlineItem] = []
    for m in mainlines:
        br = evaluate_mainline_breadth(m, market)
        raw_body = _strip_status_prefix(m.status)
        clean_body = _BREADTH_TAG_RE.sub("", raw_body).strip()
        if br.cap_score is not None:
            new_score = min(int(m.score), br.cap_score)
            new_body = f"{br.tag} {clean_body}".strip() if clean_body else br.tag
            new_status = _format_status(m.first_seen, new_score, new_body)
            upd: dict[str, object] = {}
            if new_score != m.score:
                upd["score"] = new_score
            if new_status != m.status:
                upd["status"] = new_status
            if br.healthy_count == 0:
                if m.action_tone in ("sage", "ochre"):
                    upd["action_tone"] = "terra"
                if _OFFENSIVE_OR_SPLIT_ACTION_RE.search(m.action or ""):
                    upd["action"] = _OFFENSIVE_OR_SPLIT_ACTION_RE.sub("全线走弱待淘汰", m.action)
            else:
                if m.action_tone == "sage":
                    upd["action_tone"] = "ochre"
                if _OFFENSIVE_ACTION_RE.search(m.action or ""):
                    upd["action"] = _OFFENSIVE_ACTION_RE.sub("分化观察", m.action)
            out.append(m.model_copy(update=upd) if upd else m)
        else:
            if _BREADTH_TAG_RE.search(raw_body):
                new_status = _format_status(m.first_seen, int(m.score), clean_body)
                out.append(m.model_copy(update={"status": new_status}) if new_status != m.status else m)
            else:
                out.append(m)
    return out


def _resolve_ruler_levels(
    anchor_sym: str,
    accel: float | None,
    flip: float | None,
    market: MarketSnapshot,
    *,
    prev_mainline: MainlineItem | None = None,
    prev_synced_at: str | None = None,
) -> tuple[float | None, float | None, RulerStatus, str | None, str]:
    """Resolve directional ruler levels without fabricating constants or certifying stale/missing quotes (H3)."""
    q = market.get_quote(anchor_sym)
    price = q.price if (q and q.price is not None and math.isfinite(q.price) and q.price > 0) else None
    is_fresh, _, fresh_reason = classify_quote_freshness(
        q,
        now_utc=market.fetched_at_utc,
        market_session=market.live.marketSession,
    )
    a = float(accel) if (accel is not None and math.isfinite(accel) and accel > 0) else 0.0
    f = float(flip) if (flip is not None and math.isfinite(flip) and flip > 0) else 0.0

    if price is not None and is_fresh:
        s = market.series_map.get(anchor_sym)
        prof = compute_symbol_quant_profile(s, now_utc=market.fetched_at_utc) if s is not None else None
        res_a, res_f, _ = resolve_tactical_ruler(
            price,
            accel,
            flip,
            r5=q.r5 if q else None,
            series=s,
            quant_profile=prof,
        )
        if res_a is None or res_f is None:
            return None, None, "unverifiable", None, "本轮缺失现价，价位不可验证"
        return (
            res_a,
            res_f,
            "anchored",
            q.tsUtc if q else None,
            f"{q.source} 现价 {price:.2f}" if q else f"实测现价 {price:.2f}",
        )

    if price is not None and not is_fresh:
        scale_lo, scale_hi = price * 0.50, price * 1.50
        if a > 0 and f > 0 and a > f and scale_lo <= f < a <= scale_hi:
            return (
                round(a, 2),
                round(f, 2),
                "stale_unverified",
                q.tsUtc if q else None,
                f"过时报价未核验（{fresh_reason}）",
            )
        if (
            prev_mainline is not None
            and prev_mainline.anchor_sym.upper() == anchor_sym.upper()
            and prev_mainline.accel is not None
            and prev_mainline.flip is not None
            and prev_mainline.accel > 0
            and prev_mainline.flip > 0
            and prev_mainline.accel > prev_mainline.flip
            and scale_lo <= float(prev_mainline.flip) < float(prev_mainline.accel) <= scale_hi
        ):
            return (
                round(float(prev_mainline.accel), 2),
                round(float(prev_mainline.flip), 2),
                "stale_unverified",
                q.tsUtc if q else (prev_mainline.ruler_as_of or prev_synced_at),
                f"过时报价未核验（{fresh_reason}）",
            )
        fb_a, fb_f = compute_atr_ruler(price, atr14=None, r5=q.r5 if q else None)
        if fb_a is not None and fb_f is not None and (a > 0 or f > 0):
            logger.warning(
                "_resolve_ruler_levels: stale scale mismatch for %s (price=%.4f raw=%.4f/%.4f); "
                "falling back to same-scale ATR ruler (%.4f/%.4f)",
                anchor_sym,
                price,
                a,
                f,
                fb_a,
                fb_f,
            )
            return (
                round(float(fb_a), 2),
                round(float(fb_f), 2),
                "stale_unverified",
                q.tsUtc if q else None,
                f"过时报价同口径回退（{fresh_reason}）",
            )
        return None, None, "unverifiable", None, f"报价过时且无有效历史标尺（{fresh_reason}）"

    if (
        prev_mainline is not None
        and prev_mainline.anchor_sym.upper() == anchor_sym.upper()
        and prev_mainline.accel is not None
        and prev_mainline.flip is not None
        and prev_mainline.accel > 0
        and prev_mainline.flip > 0
        and prev_mainline.accel > prev_mainline.flip
    ):
        orig_as_of = prev_mainline.ruler_as_of or prev_synced_at or prev_mainline.first_seen
        orig_source = prev_mainline.ruler_source or f"上期主线快照({prev_mainline.first_seen})"
        return (
            round(float(prev_mainline.accel), 2),
            round(float(prev_mainline.flip), 2),
            "historical_unverified",
            orig_as_of,
            orig_source,
        )

    return None, None, "unverifiable", None, "本轮缺失现价且无有效历史标尺"


def _ensure_ruler_levels(
    anchor_sym: str,
    accel: float | None,
    flip: float | None,
    market: MarketSnapshot,
) -> tuple[float | None, float | None]:
    a, f, _, _, _ = _resolve_ruler_levels(anchor_sym, accel, flip, market)
    return a, f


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


_THESIS_BOILERPLATE_RE = re.compile(
    r"\[[^\]]*\]|【[^】]*】|\$\d[\d,.]*|[+-]?\d+(?:\.\d+)?%?|20\d{2}[-/]\d{1,2}[-/]\d{1,2}|\b\d{2}-\d{2}\b",
)

_THESIS_STOPWORDS: frozenset[str] = frozenset({
    "观察", "跟踪", "确认", "防守", "突破", "主线", "标的", "链条", "资金", "市场",
    "盘后", "盘前", "盘中", "现价", "今日", "昨日", "关注", "逻辑", "结构", "维持",
    "继续", "同步", "核心", "龙头", "板块", "带动", "表现", "走势", "支撑", "阻力",
    "波动", "区间", "催化", "验证", "风险", "机会", "判断", "策略", "关键", "短期",
    "短线", "中期", "当前", "近期", "持续", "形成", "围绕", "重点", "等待", "回落",
    "反弹", "走强", "承压", "偏强", "弱势", "方向", "量价", "趋势", "节奏", "配置",
    "仓位", "锚定", "观察位", "证伪位", "加速位", "预期", "影响", "变化", "延续",
    "the", "and", "for", "with", "from", "into", "that", "this", "stock", "price",
})


def _strip_stock_identity_terms(text: str, m: MainlineItem) -> str:
    """Remove anchor/member tickers and company names so thesis similarity measures catalyst/chain, not stock identity."""
    out = _THESIS_BOILERPLATE_RE.sub(" ", text or "")
    syms = {m.anchor_sym.strip().upper(), *(s.upper() for s in _extract_syms(m.stocks))}
    for sym in sorted(syms, key=len, reverse=True):
        if not sym:
            continue
        out = re.sub(rf"(?<![A-Za-z0-9]){re.escape(sym)}(?![A-Za-z0-9])", " ", out, flags=re.I)
        spec = SYMBOL_SPEC_MAP.get(sym)
        if spec and spec.name:
            base_name = re.sub(r"\s*ETF\b", "", spec.name, flags=re.I).strip()
            if len(base_name) >= 2:
                out = re.sub(re.escape(base_name), " ", out, flags=re.I)
    for stop in _THESIS_STOPWORDS:
        if len(stop) >= 2 and re.search(r"[\u4e00-\u9fff]", stop):
            out = out.replace(stop, " ")
    return out


def _extract_thesis_tokens(text: str, m: MainlineItem) -> set[str]:
    """Extract CJK 2-grams and English domain words from non-ticker thesis text."""
    cleaned = _strip_stock_identity_terms(text, m)
    tokens: set[str] = set()
    for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]{1,}", cleaned):
        lw = word.lower()
        if len(lw) >= 2 and lw not in _THESIS_STOPWORDS:
            tokens.add(lw)
    for seq in re.findall(r"[\u4e00-\u9fff]{2,}", cleaned):
        for i in range(len(seq) - 1):
            bg = seq[i : i + 2]
            if bg not in _THESIS_STOPWORDS:
                tokens.add(bg)
    return tokens


def _dice_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return (2.0 * len(a & b)) / (len(a) + len(b))


def _make_thesis_id(anchor_sym: str, title: str, chain: str, *, version: int = 1) -> str:
    """Create a stable deterministic thesis identifier separating thesis lineage from stock identity."""
    norm = re.sub(r"\s+", " ", f"{title.strip()}|{chain.strip()[:120]}").lower()
    digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:8]
    return f"{anchor_sym.strip().upper()}-T{version}-{digest}"


def _assess_thesis_continuity(prev_m: MainlineItem, cand_m: MainlineItem) -> tuple[bool, float, str]:
    """Judge whether two mainlines on the same anchor share the same research thesis vs a distinct new thesis."""
    if prev_m.anchor_sym.upper() != cand_m.anchor_sym.upper():
        return False, 0.0, "different_anchor"
    if prev_m.thesis_id and cand_m.thesis_id:
        if prev_m.thesis_id == cand_m.thesis_id:
            return True, 1.0, "same_thesis_id"
        return False, 0.0, "explicit_thesis_id_changed"

    title_prev = _extract_thesis_tokens(prev_m.title, prev_m)
    title_cand = _extract_thesis_tokens(cand_m.title, cand_m)
    chain_prev = _extract_thesis_tokens(f"{prev_m.title} {prev_m.chain}", prev_m)
    chain_cand = _extract_thesis_tokens(f"{cand_m.title} {cand_m.chain}", cand_m)
    full_prev = _extract_thesis_tokens(
        f"{prev_m.title} {prev_m.chain} {prev_m.plain} {prev_m.summary}", prev_m
    )
    full_cand = _extract_thesis_tokens(
        f"{cand_m.title} {cand_m.chain} {cand_m.plain} {cand_m.summary}", cand_m
    )

    title_sim = _dice_similarity(title_prev, title_cand)
    chain_sim = _dice_similarity(chain_prev, chain_cand)
    full_sim = _dice_similarity(full_prev, full_cand)
    combined = max(chain_sim, 0.70 * full_sim + 0.30 * title_sim)

    tone_flipped = {prev_m.action_tone, cand_m.action_tone} == {"sage", "terra"}
    if tone_flipped:
        same = combined >= 0.35
        return same, round(combined, 3), ("same_thesis_tone_shift" if same else "thesis_flipped_and_diverged")

    same = combined >= 0.18 or (title_sim >= 0.35 and full_sim >= 0.12)
    return same, round(combined, 3), ("same_thesis" if same else "distinct_catalyst_chain")


def _match_mainline_by_anchor(target: MainlineItem, pool: list[MainlineItem]) -> MainlineItem | None:
    for item in pool:
        if item.anchor_sym.upper() == target.anchor_sym.upper():
            return item
    return None


def _match_mainline(target: MainlineItem, pool: list[MainlineItem]) -> MainlineItem | None:
    """Match a mainline only when BOTH anchor stock identity AND research thesis identity align."""
    for item in pool:
        if item.anchor_sym.upper() == target.anchor_sym.upper():
            same_thesis, _, _ = _assess_thesis_continuity(target, item)
            if same_thesis:
                return item
    return None


def _name_bigrams(text: str) -> set[str]:
    cleaned = (text or "").strip().lower()
    toks: set[str] = set(re.findall(r"[a-z][a-z0-9_-]{1,}", cleaned))
    for seq in re.findall(r"[\u4e00-\u9fff]{2,}", cleaned):
        for i in range(len(seq) - 1):
            toks.add(seq[i : i + 2])
    return toks


def _match_candidate(target: CandidateItem, pool: list[CandidateItem]) -> CandidateItem | None:
    target_syms = {s.upper() for s in _extract_syms(target.stocks)}
    exact = next(
        (
            item
            for item in pool
            if item.name == target.name and {s.upper() for s in _extract_syms(item.stocks)} == target_syms
        ),
        None,
    )
    if exact is not None:
        return exact
    if not target_syms:
        return None
    # Soft identity match: overlapping ticker set + meaningful name similarity prevents stale commentary freeze
    target_toks = _name_bigrams(target.name)
    best: CandidateItem | None = None
    best_score = 0.0
    for item in pool:
        item_syms = {s.upper() for s in _extract_syms(item.stocks)}
        if not (target_syms & item_syms):
            continue
        overlap = len(target_syms & item_syms) / max(1, len(target_syms | item_syms))
        name_sim = _dice_similarity(target_toks, _name_bigrams(item.name))
        if overlap >= 0.5 and (name_sim >= 0.25 or item.id == target.id):
            sc = overlap + name_sim
            if sc > best_score:
                best_score = sc
                best = item
    return best


def _candidate_copy_is_stale(cand: CandidateItem, market: MarketSnapshot, market_session: str) -> bool:
    """Detect frozen extended-hours candidate copy whose quoted prices diverge materially from live tape."""
    blob = f"{cand.stocks} {cand.plain}"
    if market_session == "INTRADAY" and re.search(r"盘后\s*\$|盘前\s*\$", blob):
        return True
    for sym in _extract_syms(cand.stocks):
        q = market.get_quote(sym)
        if not q or q.price is None or q.price <= 0:
            continue
        m_px = re.search(rf"{re.escape(sym)}[^,]*?\$([0-9]+(?:\.[0-9]+)?)", cand.stocks)
        if m_px:
            claimed = float(m_px.group(1))
            if abs(claimed - float(q.price)) / max(float(q.price), 0.01) >= 0.06:
                return True
    return False


def _refresh_stale_candidate_copy(
    cand: CandidateItem,
    market: MarketSnapshot,
    et_today_iso: str,
) -> tuple[str, str]:
    """Rebuild factual live quote annotations for a candidate whose locked-window copy went stale."""
    entries = _split_stock_entries(cand.stocks)
    rebuilt_parts: list[str] = []
    summary_bits: list[str] = []
    for part in entries:
        if ":" not in part:
            continue
        sym, desc = part.split(":", 1)
        sym_u = sym.strip().upper()
        base_role = re.sub(r"[（(][^）)]*[）)]", "", desc).strip() or sym_u
        q = market.get_quote(sym_u)
        if q and q.price is not None:
            chg_txt = f" {q.chg:+.2f}%" if (q.chg is not None and math.isfinite(q.chg)) else ""
            rebuilt_parts.append(f"{sym_u}:{base_role}(最新${q.price:.2f}{chg_txt})")
            summary_bits.append(f"{sym_u} 现价 ${q.price:.2f}({chg_txt.strip() or '平盘'})")
        else:
            rebuilt_parts.append(f"{sym_u}:{base_role}")
    new_stocks = ", ".join(rebuilt_parts) if rebuilt_parts else cand.stocks
    if summary_bits:
        new_plain = f"{et_today_iso} 实盘跟踪更新：{'、'.join(summary_bits)}；此前旧时段文案已过期，以当下现价承接与 5日/20日结构为准。"
    else:
        new_plain = cand.plain
    return new_stocks, new_plain



def _evict_and_replace_zombie_mainlines(
    mainlines: list[MainlineItem],
    market: MarketSnapshot,
    et_today_iso: str,
) -> tuple[list[MainlineItem], list[str], list[str]]:
    """Deterministically evict <45 or 0-healthy zombie mainlines during REBALANCE_WINDOW and backfill from healthy ranked baskets."""
    from src.config import SYMBOL_NAME_MAP
    from src.research.rotation import ranked_baskets

    capped = apply_mainlines_breadth_cap(mainlines, market)
    survivors: list[MainlineItem] = []
    zombie_slots: list[tuple[int, MainlineItem]] = []
    for idx_m, m in enumerate(capped):
        br = evaluate_mainline_breadth(m, market)
        is_zombie = (br.total_count >= 1 and br.healthy_count == 0) or (
            int(m.score) < 45 and br.healthy_count < 2
        )
        if is_zombie:
            zombie_slots.append((idx_m, m))
        else:
            survivors.append(m)

    if not zombie_slots:
        return capped, [], []

    used_syms: set[str] = {
        s.upper()
        for m in survivors
        for s in (m.anchor_sym, *_extract_syms(m.stocks))
        if s
    }
    used_titles: set[str] = {m.title.strip() for m in survivors}
    spy_ser = market.series_map.get("SPY") or market.series_map.get("^GSPC")
    spy_r5 = _resolve_symbol_5d_return("SPY", market)
    if spy_r5 is None:
        spy_r5 = _resolve_symbol_5d_return("^GSPC", market)

    replacements: list[MainlineItem] = []
    for row in ranked_baskets(market):
        if len(replacements) >= len(zombie_slots):
            break
        name = str(row.get("name") or "").strip()
        raw_members = [str(s).strip().upper() for s in (row.get("members") or ()) if str(s).strip()]
        if not name or name in used_titles or len(raw_members) < 2:
            continue
        mem_set = set(raw_members)
        if len(mem_set & used_syms) / max(1, len(mem_set)) >= 0.5:
            continue

        healthy_ranked: list[tuple[float, str, float]] = []
        for sym in raw_members:
            q = market.get_quote(sym)
            px = float(q.price) if (q and q.price is not None and math.isfinite(q.price) and q.price > 0) else None
            if px is None or px < 5.0:
                continue
            ser = market.series_map.get(sym)
            prof = (
                compute_symbol_quant_profile(ser, now_utc=market.fetched_at_utc, bench_series=spy_ser)
                if ser is not None
                else None
            )
            sym_r5 = _resolve_symbol_5d_return(sym, market)
            ex5 = (sym_r5 - spy_r5) if (sym_r5 is not None and spy_r5 is not None) else None
            ice_veto = bool(prof.ice_veto) if prof is not None else False
            above_bbi = prof.above_bbi if prof is not None else None
            if not ice_veto and ((above_bbi is True) or (ex5 is not None and ex5 > 0.0)):
                rank_val = float(sym_r5) if sym_r5 is not None else (float(ex5) if ex5 is not None else 0.0)
                healthy_ranked.append((rank_val, sym, px))

        if len(healthy_ranked) < 2:
            continue
        healthy_ranked.sort(key=lambda x: -x[0])
        anchor_sym = healthy_ranked[0][1]
        ordered_members = [anchor_sym] + [s for s in raw_members if s != anchor_sym][:3]
        r5 = float(row.get("r5") or 0.0)
        r20 = float(row.get("r20") or 0.0)
        rs5 = float(row.get("rs5") or 0.0)
        new_score = int(max(55, min(78, round(62.0 + rs5 * 2.2 + r5 * 0.6))))
        is_strong = r5 >= 2.5 and r20 >= 0.0 and rs5 > 0.0
        action_tone: Literal["sage", "ochre"] = "sage" if is_strong else "ochre"
        action_txt = "轮动新晋 · 右侧共振跟踪" if is_strong else "轮动补位 · 观察放量承接"
        stocks_txt = ", ".join(f"{s}:{SYMBOL_NAME_MAP.get(s, s)}" for s in ordered_members)
        accel, flip, ruler_status, ruler_as_of, ruler_source = _resolve_ruler_levels(
            anchor_sym, None, None, market
        )
        chain_txt = (
            f"盘后调仓窗淘汰弱势僵尸线 | 19大标准主题「{name}」5日等权 {r5:+.2f}%（相对标普 {rs5:+.2f}pp） | "
            f"板块内 {len(healthy_ranked)}/{len(raw_members)} 只成员满足量价健康门槛 | "
            f"以 {anchor_sym} 为主锚跟踪结构突破与防守位"
        )
        thesis_id = _make_thesis_id(anchor_sym, name, chain_txt, version=1)
        body = f"盘后确定性递补新晋 · 5日 {r5:+.2f}%（相对标普 {rs5:+.2f}pp），健康宽度 {len(healthy_ranked)}/{len(raw_members)}"
        replacements.append(
            MainlineItem(
                id="M5",
                title=name,
                action=action_txt,
                action_tone=action_tone,
                first_seen=et_today_iso,
                score=new_score,
                status=_format_status(et_today_iso, new_score, body),
                chain=chain_txt,
                stocks=stocks_txt,
                anchor_sym=anchor_sym,
                accel=accel,
                flip=flip,
                ruler_status=ruler_status,
                ruler_as_of=ruler_as_of,
                ruler_source=ruler_source,
                spark=_refresh_spark(anchor_sym, [], market),
                plain=f"「{name}」在盘后调仓窗由定量轮动引擎自动递补，近5日等权 {r5:+.2f}%（相对标普 {rs5:+.2f}pp），板块健康宽度 {len(healthy_ranked)}/{len(raw_members)}。",
                summary=f"替换评分低于45分或零健康宽度的弱势旧主线；锚定流动性与相对强弱居前的 {anchor_sym}，待放量站稳结构位后跟踪延续性。",
                watch_points=f"盯紧 {anchor_sym} 加速位与防守位得失 | 板块健康宽度维持 >=2 成员",
                source_url=f"https://finance.yahoo.com/quote/{anchor_sym}",
                thesis_id=thesis_id,
                thesis_version=1,
                thesis_effective_at=et_today_iso,
                thesis_history=[],
                technicals=_refresh_technicals(anchor_sym, market),
            )
        )
        used_syms.update(mem_set)
        used_titles.add(name)

    if not replacements:
        return capped, [], []

    # Replace the lowest-scoring zombie slots in place so surviving/caller-promoted mainline positions stay intact
    zombies_by_score = sorted(zombie_slots, key=lambda pair: (int(pair[1].score), pair[0]))
    evicted_pairs = zombies_by_score[: len(replacements)]
    updated_list = list(capped)
    for (slot_idx, _), repl in zip(evicted_pairs, replacements):
        updated_list[slot_idx] = repl.model_copy(update={"id": f"M{slot_idx + 1}"})
    reindexed = [m.model_copy(update={"id": f"M{idx}"}) for idx, m in enumerate(updated_list[:5], start=1)]
    evicted_labels = [f"{z.title}({z.anchor_sym}/{z.score}分)" for _, z in evicted_pairs]
    added_labels = [f"{r.title}({r.anchor_sym})" for r in replacements]
    return reindexed, evicted_labels, added_labels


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
    theme_rrg_rows = _build_theme_rrg_rows(market, draft_state)

    meta = draft_state.meta.model_copy(
        update={
            "updated_at": updated_at_full,
            "updated_at_short": et_short,
            "updatedAt": updated_at_full,
        }
    )

    # Case 1: Cold start (no previous state)
    if prev_state is None:
        evolved_mainlines: list[MainlineItem] = []
        for idx, m in enumerate(draft_state.mainlines[:5], start=1):
            score = int(max(10, min(98, round(m.score))))
            accel, flip, ruler_status, ruler_as_of, ruler_source = _resolve_ruler_levels(
                m.anchor_sym, m.accel, m.flip, market
            )
            thesis_id = m.thesis_id or _make_thesis_id(m.anchor_sym, m.title, m.chain, version=1)
            evolved_mainlines.append(
                m.model_copy(
                    update={
                        "id": f"M{idx}",
                        "first_seen": et_today_iso,
                        "score": score,
                        "status": _format_status(et_today_iso, score, m.status),
                        "accel": accel,
                        "flip": flip,
                        "ruler_status": ruler_status,
                        "ruler_as_of": ruler_as_of,
                        "ruler_source": ruler_source,
                        "thesis_id": thesis_id,
                        "thesis_version": 1,
                        "thesis_effective_at": et_today_iso,
                        "thesis_history": list(m.thesis_history),
                        "spark": _refresh_spark(m.anchor_sym, m.spark, market),
                        "technicals": _refresh_technicals(m.anchor_sym, market) or m.technicals,
                    }
                )
            )

        evolved_candidates: list[CandidateItem] = []
        for idx, c in enumerate(draft_state.candidates[:6], start=1):
            is_buyout = _is_ma_buyout_candidate(c.name, c.stocks, c.plain)
            r5, r20 = _compute_basket_returns(c.stocks, market, c.r5, c.r20, is_buyout=is_buyout)
            tradable_syms = _extract_tradable_syms_for_returns(c.stocks)
            rrg_lagging = _resolve_candidate_rrg_quadrant(c.name, c.stocks, theme_rrg_rows) == "LAGGING"
            tier = c.tier
            oversold_bounce = False
            rrg_lagging_demoted = False
            if r5 <= -6.0 and r20 <= -12.0:
                tier = "demote"
            elif is_buyout and tier == "upgrade":
                tier = "watch"
            elif tier == "upgrade" and rrg_lagging:
                tier = "watch"
                rrg_lagging_demoted = True
            elif tier == "upgrade" and r20 < 0.0:
                tier = "watch"
                oversold_bounce = r5 >= 5.0
            elif tier == "upgrade" and (len(tradable_syms) < 2 or r5 < 2.5 or r20 < 6.0):
                tier = "watch"
            tier_label, default_tone = _TIER_LABELS[tier]
            keep_custom = (tier == c.tier and bool(c.tier_label.strip()))
            if is_buyout and tier == "watch" and (
                tier != c.tier or not c.tier_label.strip() or re.search(r"晋升|主攻", c.tier_label)
            ):
                final_label = "并购套利观察"
                final_tone = "ochre"
            elif rrg_lagging_demoted or (
                rrg_lagging and tier == "watch" and _CAND_LAGGING_FORBIDDEN_LABEL_RE.search(str(c.tier_label or ""))
            ):
                final_label = "底部初拐观察" if r5 >= 3.0 else "强化跟踪"
                final_tone = "ochre"
            elif oversold_bounce:
                final_label = "超跌反抽观察"
                final_tone = "ochre"
            else:
                final_label = c.tier_label.strip() if keep_custom else tier_label
                final_tone = c.tone if keep_custom else ("terra" if tier == "demote" else default_tone)
            final_label = sanitize_candidate_tier_label(final_label, c.name, tier)
            log_text = c.history_log.strip() or f"{et_today_iso} 初始纳入候补观察（5D {r5:+.2f}% / 20D {r20:+.2f}%）"
            if tier != c.tier:
                log_text = re.sub(r"纳入升级候选", "转入降级/防守观察", log_text)
                log_text = f"{log_text} -> {et_today_iso}:量化规则调整为{final_label}(5D {r5:+.1f}%/20D {r20:+.1f}%)"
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

    # Case 2: Locked governance window (anti-jitter lock preserves BOTH M1-M5 stock slots AND thesis identity)
    if not decision.allow_structural_rebalance:
        locked_mainlines: list[MainlineItem] = []
        blocked_thesis_swaps: list[str] = []
        for idx, prev_m in enumerate(prev_state.mainlines[:5], start=1):
            prev_thesis_id = prev_m.thesis_id or _make_thesis_id(
                prev_m.anchor_sym, prev_m.title, prev_m.chain, version=prev_m.thesis_version
            )
            prev_eff_at = prev_m.thesis_effective_at or prev_m.first_seen
            anchor_cand = _match_mainline_by_anchor(prev_m, draft_state.mainlines)
            same_thesis = False
            if anchor_cand is not None:
                same_thesis, _, _ = _assess_thesis_continuity(prev_m, anchor_cand)

            if anchor_cand is not None and same_thesis:
                raw_delta = anchor_cand.score - prev_m.score
                clamped_delta = max(-5, min(5, raw_delta))
                new_score = int(max(10, min(98, prev_m.score + clamped_delta)))
                new_action = anchor_cand.action
                new_action_tone = anchor_cand.action_tone
                new_chain = anchor_cand.chain
                new_plain = anchor_cand.plain
                new_summary = anchor_cand.summary
                new_watch = anchor_cand.watch_points
                new_url = anchor_cand.source_url or prev_m.source_url
                new_reasoning = anchor_cand.reasoning or prev_m.reasoning
                cand_accel = anchor_cand.accel
                cand_flip = anchor_cand.flip
                matched_syms = _extract_syms(anchor_cand.stocks)
                new_stocks = (
                    anchor_cand.stocks
                    if (
                        len(matched_syms) >= 2
                        and any(s.upper() == prev_m.anchor_sym.upper() for s in matched_syms)
                    )
                    else prev_m.stocks
                )
                _win_zh = {
                    "HOLIDAY_LOCK": "休市锁定",
                    "INTRADAY_LOCK": "盘中锁定",
                    "POST_CLOSE_SETTLE": "盘后结算",
                    "REBALANCE_WINDOW": "盘后调仓窗口",
                    "PRE_MARKET": "盘前",
                    "NIGHT_SESSION": "夜盘",
                    "OFF_HOURS": "闭市",
                }.get(decision.window, "锁定期")
                matched_status = _strip_status_prefix(anchor_cand.status)
                status_body = matched_status if matched_status else f"防抖锁定保持骨架（{_win_zh}）"
            else:
                # Either anchor not present OR same anchor proposed a materially different thesis during lock:
                # preserve prior thesis completely without silent replacement.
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
                _win_zh = {
                    "HOLIDAY_LOCK": "休市锁定",
                    "INTRADAY_LOCK": "盘中锁定",
                    "POST_CLOSE_SETTLE": "盘后结算",
                    "REBALANCE_WINDOW": "盘后调仓窗口",
                    "PRE_MARKET": "盘前",
                    "NIGHT_SESSION": "夜盘",
                    "OFF_HOURS": "闭市",
                }.get(decision.window, "锁定期")
                base_body = _strip_status_prefix(prev_m.status) or f"防抖锁定保持骨架（{_win_zh}）"
                if anchor_cand is not None and not same_thesis:
                    blocked_thesis_swaps.append(f"{prev_m.anchor_sym}({anchor_cand.title})")
                    lock_tag = "锁定期拦截同锚点新论点切换（待调仓窗口评估）"
                    status_body = base_body if lock_tag in base_body else f"{lock_tag} · {base_body}"
                else:
                    status_body = base_body

            accel, flip, ruler_status, ruler_as_of, ruler_source = _resolve_ruler_levels(
                prev_m.anchor_sym,
                cand_accel,
                cand_flip,
                market,
                prev_mainline=prev_m,
                prev_synced_at=prev_state.serverSyncedAt,
            )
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
                        "ruler_status": ruler_status,
                        "ruler_as_of": ruler_as_of,
                        "ruler_source": ruler_source,
                        "thesis_id": prev_thesis_id,
                        "thesis_version": prev_m.thesis_version,
                        "thesis_effective_at": prev_eff_at,
                        "thesis_history": list(prev_m.thesis_history),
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
                prev_syms = {s.upper() for s in _extract_syms(prev_c.stocks)}
                matched_c = next(
                    (
                        item for item in draft_state.candidates
                        if item.id == prev_c.id and prev_syms and (prev_syms & {s.upper() for s in _extract_syms(item.stocks)})
                    ),
                    None,
                )
            eff_stocks = (
                matched_c.stocks
                if (matched_c and _extract_syms(matched_c.stocks))
                else prev_c.stocks
            )
            new_plain = matched_c.plain if matched_c and matched_c.plain.strip() else prev_c.plain
            new_rule = matched_c.rule if matched_c and matched_c.rule.strip() else prev_c.rule
            if matched_c is None and _candidate_copy_is_stale(prev_c, market, decision.market_session):
                eff_stocks, new_plain = _refresh_stale_candidate_copy(prev_c, market, et_today_iso)

            is_buyout = _is_ma_buyout_candidate(prev_c.name, eff_stocks, new_plain)
            r5, r20 = _compute_basket_returns(eff_stocks, market, prev_c.r5, prev_c.r20, is_buyout=is_buyout)
            avg_1d = _compute_basket_1d_avg(eff_stocks, market)
            tradable_syms = _extract_tradable_syms_for_returns(eff_stocks)
            stale = prev_c.stale_days
            if day_advanced:
                stale = stale + 1 if abs(r5) < 1.5 else 0
            tier = prev_c.tier
            rrg_lagging = _resolve_candidate_rrg_quadrant(prev_c.name, eff_stocks, theme_rrg_rows) == "LAGGING"
            oversold_bounce = False
            rrg_lagging_demoted = False
            # Guardrails that apply even during locked window: buyout-capped targets, RRG LAGGING themes,
            # oversold bounces (r20 < 0), sub-threshold baskets, or negative-momentum baskets cannot retain 'upgrade'.
            if is_buyout and tier == "upgrade":
                tier = "watch"
            elif tier == "upgrade" and rrg_lagging:
                tier = "watch"
                rrg_lagging_demoted = True
            elif tier == "upgrade" and r20 < 0.0:
                tier = "watch"
                oversold_bounce = r5 >= 5.0
            elif tier == "upgrade" and (
                len(tradable_syms) < 2
                or r5 < 1.5
                or r20 < 2.0
                or (avg_1d is not None and avg_1d <= -3.0)
            ):
                tier = "watch"

            tier_label, default_tone = _TIER_LABELS[tier]
            if is_buyout and tier == "watch":
                final_c_label = "并购套利观察"
                final_c_tone: Literal["sage", "ochre", "terra", "slate"] = "ochre"
            elif rrg_lagging_demoted:
                final_c_label = "底部初拐观察" if r5 >= 3.0 else "强化跟踪"
                final_c_tone = "ochre"
            elif oversold_bounce:
                final_c_label = "超跌反抽观察"
                final_c_tone = "ochre"
            elif tier != prev_c.tier:
                final_c_label = tier_label
                final_c_tone = default_tone
            else:
                final_c_label = (
                    matched_c.tier_label.strip()
                    if (matched_c and matched_c.tier == tier and matched_c.tier_label.strip())
                    else (prev_c.tier_label or tier_label)
                )
                final_c_tone = (
                    matched_c.tone
                    if (matched_c and matched_c.tier == tier)
                    else prev_c.tone
                )
                if is_buyout and re.search(r"晋升|主攻", final_c_label):
                    final_c_label = "并购套利观察"
                    final_c_tone = "ochre"
                elif rrg_lagging and tier == "watch" and _CAND_LAGGING_FORBIDDEN_LABEL_RE.search(final_c_label):
                    final_c_label = "底部初拐观察" if r5 >= 3.0 else "强化跟踪"
                    final_c_tone = "ochre"
            final_c_label = sanitize_candidate_tier_label(final_c_label, prev_c.name, tier)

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
                        "as_of": et_today_iso,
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
        swap_note = (
            f"；已拦截同锚点新论点静默替换：{', '.join(blocked_thesis_swaps)}"
            if blocked_thesis_swaps
            else ""
        )
        if has_live_note and history_note is not None:
            session_type_map = {
                "NIGHT_SESSION": "夜盘实时巡检",
                "OFF_HOURS": "周末休市复盘" if is_us_weekend_closed(now_utc) else "亚盘/夜盘巡检",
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
                detail=history_note[1].strip() + swap_note,
                lesson=history_note[2].strip() or "按跨时区实盘催化剂动态校准关键观察位与风险边界。",
            )
        else:
            lock_entry = HistoryEntry(
                time=cn_ts,
                type="防抖锁定",
                tone="slate",
                title=f"{decision.badge_suffix} · 维持 M1-M5 主线骨架",
                detail=f"{decision.reason}。最新行情与跨市场动态已同步，主线排名与归属等待收盘后研究窗口统一复核{swap_note}。",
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
        prev_same_anchor = _match_mainline_by_anchor(m, prev_state.mainlines)
        same_thesis = False
        if prev_same_anchor is not None:
            same_thesis, _, _ = _assess_thesis_continuity(prev_same_anchor, m)
        anchor_upper = m.anchor_sym.upper()
        new_anchors.add(anchor_upper)

        if prev_same_anchor is not None and same_thesis:
            first_seen = prev_same_anchor.first_seen
            thesis_version = prev_same_anchor.thesis_version
            thesis_id = prev_same_anchor.thesis_id or _make_thesis_id(
                prev_same_anchor.anchor_sym,
                prev_same_anchor.title,
                prev_same_anchor.chain,
                version=thesis_version,
            )
            thesis_effective_at = prev_same_anchor.thesis_effective_at or prev_same_anchor.first_seen
            thesis_history = list(prev_same_anchor.thesis_history)
            status_body = _strip_status_prefix(m.status)
        elif prev_same_anchor is not None and not same_thesis:
            # Same stock identity, NEW thesis identity during allowed rebalance window:
            # Do NOT inherit prior first_seen; bump version, record effective date & lineage.
            first_seen = et_today_iso
            thesis_version = prev_same_anchor.thesis_version + 1
            thesis_id = _make_thesis_id(m.anchor_sym, m.title, m.chain, version=thesis_version)
            thesis_effective_at = et_today_iso
            prior_eff = prev_same_anchor.thesis_effective_at or prev_same_anchor.first_seen
            prior_entry = f"v{prev_same_anchor.thesis_version}({prior_eff}): {prev_same_anchor.title[:48]}"
            thesis_history = [*list(prev_same_anchor.thesis_history)[-9:], prior_entry]
            promoted_titles.append(f"{m.title}({m.anchor_sym} v{thesis_version})")
            status_body = (
                f"同锚点论点换代 v{thesis_version}({et_today_iso}生效) · {_strip_status_prefix(m.status)}"
            )
        else:
            first_seen = et_today_iso
            thesis_version = 1
            thesis_id = m.thesis_id or _make_thesis_id(m.anchor_sym, m.title, m.chain, version=1)
            thesis_effective_at = et_today_iso
            thesis_history = []
            promoted_titles.append(f"{m.title}({m.anchor_sym})")
            from_cand = prev_cand_anchors.get(anchor_upper)
            status_body = (
                f"由候补 {from_cand.id} 晋升主线 · {_strip_status_prefix(m.status)}"
                if from_cand
                else f"新晋主线 · {_strip_status_prefix(m.status)}"
            )

        score = int(max(10, min(98, round(m.score))))
        accel, flip, ruler_status, ruler_as_of, ruler_source = _resolve_ruler_levels(
            m.anchor_sym,
            m.accel,
            m.flip,
            market,
            prev_mainline=prev_same_anchor if same_thesis else None,
            prev_synced_at=prev_state.serverSyncedAt if same_thesis else None,
        )
        rebalanced_mainlines.append(
            m.model_copy(
                update={
                    "id": f"M{idx}",
                    "first_seen": first_seen,
                    "score": score,
                    "status": _format_status(first_seen, score, status_body),
                    "accel": accel,
                    "flip": flip,
                    "ruler_status": ruler_status,
                    "ruler_as_of": ruler_as_of,
                    "ruler_source": ruler_source,
                    "thesis_id": thesis_id,
                    "thesis_version": thesis_version,
                    "thesis_effective_at": thesis_effective_at,
                    "thesis_history": thesis_history,
                    "spark": _refresh_spark(m.anchor_sym, m.spark, market),
                    "technicals": _refresh_technicals(m.anchor_sym, market) or m.technicals,
                }
            )
        )

    rebalanced_mainlines, auto_evicted, auto_promoted = _evict_and_replace_zombie_mainlines(
        rebalanced_mainlines, market, et_today_iso
    )
    if auto_promoted:
        promoted_titles.extend(t for t in auto_promoted if t not in promoted_titles)
    new_anchors = {m.anchor_sym.upper() for m in rebalanced_mainlines}
    dropped_titles = [
        f"{pm.title}({pm.anchor_sym})"
        for anchor, pm in prev_anchors.items()
        if anchor not in new_anchors
    ]
    for ev_lbl in auto_evicted:
        if ev_lbl not in dropped_titles:
            dropped_titles.append(ev_lbl)

    ml_core_syms = {
        s.upper()
        for m in rebalanced_mainlines
        for s in (m.anchor_sym, *_extract_syms(m.stocks))
        if s
    }
    draft_cands = list(draft_state.candidates[:6])
    used_syms: set[str] = {
        s.upper() for c in draft_cands for s in _extract_syms(c.stocks)
    }
    used_names: set[str] = {c.name for c in draft_cands}
    replacement_pool = _build_rotation_replacement_pool(
        market, rebalanced_mainlines, used_syms, used_names, et_today_iso
    )
    rep_cursor = 0
    buyout_seen = 0
    demote_seen = 0

    rebalanced_candidates: list[CandidateItem] = []
    demoted_cands: list[str] = []
    for idx, c in enumerate(draft_cands, start=1):
        matched_prev_c = _match_candidate(c, prev_state.candidates)
        is_buyout = _is_ma_buyout_candidate(c.name, c.stocks, c.plain)
        tradable_syms = _extract_tradable_syms_for_returns(c.stocks)
        tradable_set = {s.upper() for s in tradable_syms}
        has_live_quote = any(
            (q := market.get_quote(sym)) is not None and q.price is not None and q.price > 0
            for sym in tradable_syms
        )
        overlap_with_ml = (
            len(tradable_set & ml_core_syms) / max(1, len(tradable_set))
            if tradable_set
            else 0.0
        )
        prev_demote_age = (
            _count_trading_days_between(matched_prev_c.first_seen, et_today)
            if (matched_prev_c is not None and matched_prev_c.tier == "demote")
            else 0
        )
        should_replace = False
        if replacement_pool and rep_cursor < len(replacement_pool):
            if is_buyout and buyout_seen >= 1:
                should_replace = True
            elif not is_buyout and tradable_syms and not has_live_quote:
                should_replace = True
            elif c.tier != "demote" and (
                (overlap_with_ml >= 0.5 and len(tradable_set) >= 1)
                or is_candidate_duplicate_of_mainline(c, rebalanced_mainlines)
            ):
                should_replace = True
            elif c.tier == "demote" and (prev_demote_age >= 3 or demote_seen >= 2):
                should_replace = True

        if should_replace:
            c = replacement_pool[rep_cursor]
            rep_cursor += 1
            matched_prev_c = _match_candidate(c, prev_state.candidates)
            is_buyout = _is_ma_buyout_candidate(c.name, c.stocks, c.plain)
            tradable_syms = _extract_tradable_syms_for_returns(c.stocks)

        r5, r20 = _compute_basket_returns(c.stocks, market, c.r5, c.r20, is_buyout=is_buyout)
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

        avg_1d = _compute_basket_1d_avg(c.stocks, market)
        rrg_lagging = _resolve_candidate_rrg_quadrant(c.name, c.stocks, theme_rrg_rows) == "LAGGING"
        was_prev_upgrade = matched_prev_c is not None and matched_prev_c.tier == "upgrade"
        oversold_bounce = False
        rrg_lagging_demoted = False

        tier = c.tier
        if stale >= 5 or (r5 <= -6.0 and r20 <= -12.0):
            tier = "demote"
            demoted_cands.append(c.name)
        elif is_buyout:
            # M&A buyout/merger-arb targets NEVER promote to 'upgrade'
            if tier == "upgrade":
                tier = "watch"
        elif tier == "upgrade":
            # Plan A RRG gate + split new-vs-retained thresholds:
            # RRG LAGGING never stays 'upgrade'; brand-new upgrades must clear r5>=2.5 & r20>=6.0;
            # retained upgrades get gentler pullback hysteresis (r5>=1.5 & r20>=2.0).
            if rrg_lagging:
                tier = "watch"
                rrg_lagging_demoted = True
            elif r20 < 0.0:
                tier = "watch"
                oversold_bounce = r5 >= 5.0
            elif was_prev_upgrade:
                if len(tradable_syms) < 2 or r5 < 1.5 or r20 < 2.0 or stale >= 2 or (avg_1d is not None and avg_1d <= -3.0):
                    tier = "watch"
            else:
                if len(tradable_syms) < 2 or r5 < 2.5 or r20 < 6.0 or stale >= 2 or (avg_1d is not None and avg_1d <= -2.5):
                    tier = "watch"
        elif (
            not rrg_lagging
            and r5 >= 2.5
            and r20 >= 6.0
            and stale == 0
            and len(tradable_syms) >= 2
            and (avg_1d is None or avg_1d > -2.5)
        ):
            tier = "upgrade"

        if is_buyout:
            buyout_seen += 1
        if tier == "demote":
            demote_seen += 1

        tier_label, default_tone = _TIER_LABELS[tier]
        keep_rebal_custom = (tier == c.tier and bool(c.tier_label.strip()))
        if is_buyout and tier == "watch":
            final_rebal_label = "并购套利观察"
            final_rebal_tone: Literal["sage", "ochre", "terra", "slate"] = "ochre"
        elif rrg_lagging_demoted or (
            rrg_lagging and tier == "watch" and _CAND_LAGGING_FORBIDDEN_LABEL_RE.search(str(c.tier_label or ""))
        ):
            final_rebal_label = "底部初拐观察" if r5 >= 3.0 else "强化跟踪"
            final_rebal_tone = "ochre"
        elif oversold_bounce:
            final_rebal_label = "超跌反抽观察"
            final_rebal_tone = "ochre"
        else:
            final_rebal_label = c.tier_label.strip() if keep_rebal_custom else tier_label
            final_rebal_tone = c.tone if keep_rebal_custom else ("terra" if tier == "demote" else default_tone)
            if is_buyout and re.search(r"晋升|主攻", final_rebal_label):
                final_rebal_label = "并购套利观察"
                final_rebal_tone = "ochre"
        final_rebal_label = sanitize_candidate_tier_label(final_rebal_label, c.name, tier)
        prev_log = (matched_prev_c.history_log if matched_prev_c else "").strip()
        step_note = f"{et_today_iso}:{final_rebal_label}(5D {r5:+.1f}%)"
        if prev_log:
            combined_log = f"{prev_log} -> {step_note}" if step_note not in prev_log else prev_log
        elif tier != c.tier and c.history_log.strip():
            base_log = c.history_log.strip()
            combined_log = f"{base_log} -> {step_note}" if step_note not in base_log else base_log
        else:
            combined_log = c.history_log.strip() or step_note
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
