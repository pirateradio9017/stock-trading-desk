"""Closed-loop Prediction Ledger, Causal Walk-Forward Calibration & Self-Evolution Engine.

Makes the trading desk progressively smarter as it runs:
1. Harvests prior accepted states & records live mainline/setup calls into `evolution_ledger.json`
   with batch-versioned revision chains (same-day revisions preserved without overwriting originals).
2. Automatically grades matured calls deterministically under fixed completed-session horizon rules
   (`EVOLUTION_RULES_VERSION = "2.0"`) against realized OHLCV & strictly matched benchmark series.
3. Runs a strictly bar-t causal (zero-lookahead) 20-trading-day walk-forward replay across the US universe
   using the exact same outcome thresholds as live grading while reporting each cohort separately.
4. Protects corrupted ledgers from silent overwrite (`EvolutionLedgerCorruptedError`) and sorts recent
   graded reviews globally by settlement date with deterministic tie-breakers.
"""

from __future__ import annotations

import json
import logging
import math
import re
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from src.config import (
    TZ_CN,
    TZ_ET,
    get_market_close,
    get_us_trade_date,
    is_bond_hedge_etf,
    is_cash_like_etf,
    is_us_trading_day,
)
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.models.schemas import (
    EvolutionCohortStats,
    EvolutionSummary,
    GradedCallItem,
    PlaybookCalibration,
    QuoteItem,
    StateResponse,
)
from src.research.quant_signals import is_clean_pivot_base, compute_symbol_quant_profile, is_crypto_observation_only
from src.storage import (
    atomic_write_json_file,
    canonical_ledger_sha256,
    resolve_committed_artifact_path,
)

logger = logging.getLogger(__name__)

EVOLUTION_RULES_VERSION = "2.3"
SCORING_BASIS = "first_published_per_day"
MAX_LEDGER_ENTRIES = 260  # Legacy alias; display pagination cap only (NEVER truncates durable ledger)
MAX_DISPLAY_LEDGER_ENTRIES = 260
EVAL_HORIZON_SESSIONS = 3
MAX_HOLD_SESSIONS = EVAL_HORIZON_SESSIONS  # Fixed horizon ensures schedule-invariant grading (H4)
MIN_CALIBRATION_SAMPLES = 5
MIN_LIVE_CALIBRATION_SAMPLES = 8
FULL_CALIBRATION_SAMPLES = 15
MAX_INTRADAY_REVISIONS_PER_SIGNAL = 4
MAX_OPEN_STALE_BENCHMARK_SESSIONS = 15

_DEFENSIVE_SYMS = frozenset({"XLE", "LMT", "XLP", "XLU", "TLT", "GLD"})
_HIGH_RISK_CATS = frozenset({"equity_cloud_power", "equity_crypto"})
_REPLAY_EXCLUDES = frozenset({"^GSPC", "^IXIC", "SPY", "HYG", "LQD"})
_CONTINUOUS_24H_CATS = frozenset({"crypto", "commodity", "futures", "fx", "index_futures", "metals", "energy"})

PLAYBOOK_META: tuple[tuple[str, str], ...] = (
    ("leader_momentum", "右侧残差主升"),
    ("vcp_breakout", "VCP/支点突破"),
    ("spring_reversal", "Spring扫损反转"),
    ("deep_value_dip", "错杀估值回撤"),
    ("defensive_hedge", "宏观防御对冲"),
    ("ice_veto_guard", "量价否决排雷"),
)
_PLAYBOOK_LABEL_MAP: dict[str, str] = dict(PLAYBOOK_META)
_ARCHETYPE_CAUTION_HINTS: dict[str, str] = {
    "leader_momentum": "收缩高位右侧追涨，须待缩量回踩均线或放量突破再跟",
    "vcp_breakout": "提高突破量比确认门槛（≥1.15x），严防窄幅假突破回落",
    "spring_reversal": "仅认带量收回关键支撑的二次确认，严防弱反弹诱多",
    "deep_value_dip": "严防无企稳信号的纯回撤早抄底",
    "defensive_hedge": "防御轮动持续性偏弱时仅作对冲观察，勿逆势追高防御板块",
}

BLENDED_RULE_NOTE = (
    "混合口径(v2.3)：实盘A/B级多头策略(2x权重，不含未入选主线/0%非A/B与否决股) + "
    "近20日3期严格Bar N+1 Open因果回放(1x权重，禁Bar N收盘偷看)；严格要求标的与基准起止交易日精确对齐（缺日超额置空），"
    "setup_long 3日触价结算按对称短周期第一止盈壁 horizon_target_price（保留远期波段 target_price 展示），"
    "触价退出按规则定价（普通触价按限价/止损价、跳空按真实开盘价、同日双触保守按止损计 STOP_FIRST_AMBIGUOUS_BAR）并独立记录实际持有日数与固定3日收盘收益；"
    "单战法混合样本<5门控归零、实盘样本<8时正加权封顶+1且负降权按实盘/8线性收缩；主线前2交易日重叠记录标为 continuation_overlap 仅作流水展示不重复计入胜负分母。"
)


class EvolutionLedgerCorruptedError(ValueError):
    """Raised when an existing evolution_ledger.json is unreadable, truncated, or malformed."""


def ledger_path_for(state_path: Path) -> Path:
    return state_path.parent / "evolution_ledger.json"


def extract_open_ledger_symbols(state_path: Path, *, limit: int = 12) -> list[str]:
    """Return unique US equity/ETF symbols with open calls in evolution_ledger.json so T+3 grading fetches them."""
    if limit <= 0:
        return []
    try:
        entries = _load_raw_ledger(ledger_path_for(state_path))
    except Exception:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for e in reversed(entries):
        if e.get("status") != "open":
            continue
        sym = str(e.get("symbol") or "").strip().upper()
        if sym and sym not in seen and re.fullmatch(r"[A-Z]{1,5}(?:[.-][A-Z]{1,2})?", sym):
            seen.add(sym)
            out.append(sym)
            if len(out) >= limit:
                break
    return out


def _is_pre_open_for_recorded_date(
    pub_et_dt: datetime,
    recorded_date: str,
    live_session: str,
) -> bool:
    """Return True when a signal is published strictly before `recorded_date` 09:30 ET regular open.

    Covers both:
    - Same-day 00:00-09:29 ET (`NIGHT_SESSION` post-midnight or `PRE_MARKET`), AND
    - Prior-evening 21:00-23:59 ET `NIGHT_SESSION` where `get_us_trade_date` assigned the upcoming `recorded_date`.
    """
    pub_day_iso = pub_et_dt.date().isoformat()
    if pub_day_iso == recorded_date and (pub_et_dt.hour * 60 + pub_et_dt.minute) < (9 * 60 + 30):
        return True
    if live_session == "NIGHT_SESSION" and pub_day_iso < recorded_date and pub_et_dt.hour >= 21:
        return True
    return False


def _is_excluded_setup_entry(entry: dict[str, Any]) -> bool:
    """Exclude crypto observation-only and cash-like ETF symbols from setup_* ledger entries consistently."""
    if not str(entry.get("kind") or "").startswith("setup_"):
        return False
    sym = str(entry.get("symbol") or "")
    return is_crypto_observation_only(sym) or is_cash_like_etf(sym)


def _filter_ledger_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [x for x in entries if isinstance(x, dict) and not _is_excluded_setup_entry(x)]


def _load_raw_ledger(path: Path) -> list[dict[str, Any]]:
    """Load durable prediction ledger.

    - Resolves active committed batch pointer when reading the canonical `evolution_ledger.json`.
    - Returns `[]` ONLY when `path` truly does not exist (first startup) or is a valid empty ledger.
    - Raises `EvolutionLedgerCorruptedError` without modifying original bytes when an existing file
      contains truncated JSON or an invalid root structure (H6).
    """
    resolved = resolve_committed_artifact_path(path, "ledger")
    if not resolved.exists():
        return []
    if not resolved.is_file():
        raise EvolutionLedgerCorruptedError(f"Evolution ledger path is not a regular file: {resolved}")
    try:
        raw_text = resolved.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except Exception as exc:
        logger.error("Corrupted evolution ledger %s (original bytes preserved): %s", resolved, exc)
        raise EvolutionLedgerCorruptedError(
            f"Evolution ledger corrupted (invalid JSON): {resolved}: {exc}"
        ) from exc

    raw_list: list[Any]
    if isinstance(data, dict):
        if "entries" not in data or not isinstance(data.get("entries"), list):
            raise EvolutionLedgerCorruptedError(
                f"Evolution ledger has invalid root object (missing list 'entries'): {path}"
            )
        raw_list = data["entries"]
    elif isinstance(data, list):
        raw_list = data
    else:
        raise EvolutionLedgerCorruptedError(
            f"Evolution ledger has invalid root type ({type(data).__name__}): {path}"
        )

    for idx, item in enumerate(raw_list):
        if not isinstance(item, dict):
            raise EvolutionLedgerCorruptedError(
                f"Evolution ledger entry #{idx} is not an object ({type(item).__name__}): {path}"
            )

    return _filter_ledger_entries(raw_list)


def build_ledger_payload(
    entries: list[dict[str, Any]],
    *,
    publish_batch_id: str = "",
) -> dict[str, Any]:
    """Build canonical serialized durable ledger payload WITHOUT truncating primary/revision history."""
    durable = _filter_ledger_entries(entries)
    digest = canonical_ledger_sha256(durable)
    return {
        "version": 2,
        "rules_version": EVOLUTION_RULES_VERSION,
        "scoring_basis": SCORING_BASIS,
        "publish_batch_id": publish_batch_id,
        "ledger_sha256": digest,
        "entry_count": len(durable),
        "entries": durable,
    }


def _save_raw_ledger(
    path: Path,
    entries: list[dict[str, Any]],
    *,
    publish_batch_id: str = "",
) -> dict[str, Any]:
    payload = build_ledger_payload(entries, publish_batch_id=publish_batch_id)
    atomic_write_json_file(path, payload)
    return payload


def _extract_state_et_date(state: StateResponse) -> str | None:
    raw_sync = state.serverSyncedAt.strip()
    if len(raw_sync) >= 16:
        try:
            norm = raw_sync[:19].replace("/", "-")
            if len(norm) >= 16 and norm[10] in (" ", "T"):
                parts = norm.split()
                ymd = [int(x) for x in parts[0].split("-")]
                hms = [int(x) for x in parts[1].split(":")]
                dt_cn = datetime(
                    ymd[0], ymd[1], ymd[2], hms[0], hms[1], hms[2] if len(hms) > 2 else 0, tzinfo=TZ_CN
                )
                return dt_cn.astimezone(TZ_ET).date().isoformat()
        except Exception:
            pass
    return None


def _make_publish_batch_id(state: StateResponse, fallback_utc: datetime | None = None) -> str:
    """Create a stable batch identifier for idempotent re-processing vs same-day revision tracking (M9)."""
    raw_sync = (state.serverSyncedAt or "").strip()
    m = re.match(r"^(\d{4})[-/](\d{2})[-/](\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?", raw_sync)
    if m:
        sec = m.group(6) or "00"
        return f"sync-{m.group(1)}{m.group(2)}{m.group(3)}T{m.group(4)}{m.group(5)}{sec}"
    if fallback_utc is not None:
        return f"utc-{fallback_utc.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    return "batch-unknown"


def _is_continuous_or_futures(series: SymbolSeries | None, sym: str = "") -> bool:
    s = (sym or (series.spec.sym if series else "")).upper()
    cat = (series.spec.category if series else "").lower()
    if "=" in s or s.endswith("-USD") or s.endswith(".NYB"):
        return True
    return cat in _CONTINUOUS_24H_CATS


def _is_bar_completed(bar_date_str: str, series: SymbolSeries | None, as_of_utc: datetime | None) -> bool:
    """Return True only when the daily OHLCV bar for `bar_date_str` has finalized its exchange close (H4)."""
    if as_of_utc is None:
        return True
    try:
        bar_day = date.fromisoformat(str(bar_date_str)[:10])
    except ValueError:
        return False
    utc_dt = as_of_utc if as_of_utc.tzinfo is not None else as_of_utc.replace(tzinfo=timezone.utc)
    et_now = utc_dt.astimezone(TZ_ET)
    today_et = et_now.date()

    if bar_day < today_et:
        return True
    if bar_day > today_et:
        return False

    # Same ET calendar day: require session settlement/close before allowing grading.
    if _is_continuous_or_futures(series):
        return et_now.time() >= time(17, 0)

    region = (series.spec.region if series else "US").upper()
    if region in ("APAC", "KR", "TW", "JP"):
        sym_u = (series.spec.sym if series else "").upper()
        if sym_u.endswith(".TW"):
            loc = utc_dt.astimezone(ZoneInfo("Asia/Taipei"))
            return loc.date() > bar_day or (loc.date() == bar_day and loc.time() >= time(13, 35))
        if sym_u.endswith(".KS"):
            loc = utc_dt.astimezone(ZoneInfo("Asia/Seoul"))
            return loc.date() > bar_day or (loc.date() == bar_day and loc.time() >= time(15, 35))
        loc = utc_dt.astimezone(ZoneInfo("Asia/Tokyo"))
        return loc.date() > bar_day or (loc.date() == bar_day and loc.time() >= time(15, 35))
    if region == "EU":
        loc = utc_dt.astimezone(ZoneInfo("Europe/Amsterdam"))
        return loc.date() > bar_day or (loc.date() == bar_day and loc.time() >= time(17, 40))

    if not is_us_trading_day(bar_day):
        return False
    return et_now.time() >= get_market_close(bar_day)


def _resolve_benchmark_close(
    market: MarketSnapshot,
    target_date: str,
    *,
    required_symbol: str | None = None,
    as_of_utc: datetime | None = None,
    exact_date: bool = False,
) -> tuple[str | None, str | None, float | None]:
    """Resolve benchmark (symbol, bar_date, close) strictly within one series (never mix SPY & ^GSPC) (H5).

    When `exact_date=True`, only matches a completed bar whose ISO date equals `target_date` exactly,
    preventing mismatched-date excess return subtraction.
    """
    smap = getattr(market, "series_map", None) or {}
    candidates = (required_symbol,) if required_symbol else ("SPY", "^GSPC")
    for bench_sym in candidates:
        if not bench_sym:
            continue
        ser = smap.get(bench_sym)
        if ser is None or not ser.dates:
            continue
        best_date: str | None = None
        best_px: float | None = None
        for d, c in zip(ser.dates, ser.closes):
            if exact_date and d != target_date:
                continue
            if (not exact_date) and d > target_date:
                continue
            if c is not None and math.isfinite(c) and c > 0:
                if _is_bar_completed(d, ser, as_of_utc):
                    best_date = d
                    best_px = float(c)
                    if exact_date:
                        break
        if best_px is not None and best_date is not None:
            return bench_sym, best_date, best_px
    return None, None, None


def _spy_close_on_or_before(market: MarketSnapshot, target_date: str) -> float | None:
    """Backward-compatible wrapper returning SPY (or ^GSPC if SPY absent) close price."""
    _, _, px = _resolve_benchmark_close(market, target_date, as_of_utc=market.fetched_at_utc)
    return px


def _symbol_close_on_or_before(
    series: SymbolSeries | None,
    target_date: str,
    *,
    as_of_utc: datetime | None = None,
) -> float | None:
    if series is None or not series.dates:
        return None
    best: float | None = None
    for d, c in zip(series.dates, series.closes):
        if d <= target_date and c is not None and math.isfinite(c) and c > 0:
            if as_of_utc is None or _is_bar_completed(d, series, as_of_utc):
                best = float(c)
    return best


def _classify_setup_playbook_key(
    category: str,
    ice_veto: bool,
    spring: bool,
    vcp_or_pivot: bool,
) -> str:
    if ice_veto or category == "avoid":
        return "ice_veto_guard"
    if category == "hedge":
        return "defensive_hedge"
    if spring:
        return "spring_reversal"
    if vcp_or_pivot:
        return "vcp_breakout"
    if category == "leader":
        return "leader_momentum"
    if category == "dip":
        return "deep_value_dip"
    return "leader_momentum"


def _classify_eval_outcome(
    kind: str,
    ret_pct: float,
    excess_pct: float | None,
    *,
    barrier_hit_type: Literal["stop", "target"] | None = None,
) -> tuple[Literal["WIN", "LOSS", "NEUTRAL", "VETO_SAVED", "VETO_MISSED"], str]:
    """Unified WIN/LOSS/VETO classification shared by both live grading and causal replay (M7)."""
    if kind == "setup_veto":
        if ret_pct <= -0.8 or (excess_pct is not None and excess_pct <= -0.8):
            return "VETO_SAVED", f"成功规避后续走弱（标的 {ret_pct:+.2f}%）"
        if ret_pct >= 2.5 and (excess_pct is None or excess_pct >= 1.2):
            return "VETO_MISSED", f"风控防守踏空右侧反弹（{ret_pct:+.2f}%）"
        return "NEUTRAL", "风控观望期内窄幅震荡"

    if barrier_hit_type == "stop" or (ret_pct <= -1.0 and (excess_pct is None or excess_pct < 0.0)):
        return "LOSS", f"阶段回撤 {ret_pct:+.2f}% 未达预期"
    if (
        barrier_hit_type == "target"
        or ret_pct >= 1.0
        or (excess_pct is not None and excess_pct >= 0.8 and ret_pct > 0.0)
    ):
        ex_bit = f"相对基准 {excess_pct:+.2f}pp" if excess_pct is not None else "基准缺失仅计绝对收益"
        return "WIN", f"顺势兑现（{ex_bit}）"
    return "NEUTRAL", "区间拉锯待突破"


_ENTRY_ZONE_RANGE_RE = re.compile(r"\$(\d+(?:\.\d+)?)\s*[–—\-~～至]\s*\$?(\d+(?:\.\d+)?)")
_ENTRY_ZONE_PRICE_RE = re.compile(r"\$(\d+(?:\.\d+)?)")
_WATCH_ONLY_ZONE_RE = re.compile(r"耐心等待|观望|禁手|回避|失效|暂停")


def _parse_explicit_buy_zone_range(entry_zone: str | None) -> tuple[float | None, float | None]:
    """Parse an explicit two-sided numeric buy zone range (low < high) from `entry_zone`.

    Strictly excludes single-point cues (e.g. '忌追高 · 待回踩 BBI $430.61') and avoid/wait zones ('禁手回避').
    """
    ez = (entry_zone or "").strip()
    if not ez or _WATCH_ONLY_ZONE_RE.search(ez):
        return None, None
    m_rng = _ENTRY_ZONE_RANGE_RE.search(ez)
    if not m_rng:
        return None, None
    try:
        a, b = float(m_rng.group(1)), float(m_rng.group(2))
    except ValueError:
        return None, None
    if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
        return None, None
    lo, hi = min(a, b), max(a, b)
    if hi <= lo:
        return None, None
    return round(lo, 4), round(hi, 4)


def _simulate_disciplined_limit_track(
    ser: SymbolSeries,
    window_idx: list[int],
    *,
    bzh: float,
    stop_px: float | None,
    tgt_px: float | None,
    has_op: bool,
    has_hl: bool,
) -> tuple[str, float | None, float | None, float | None, Literal["WIN", "LOSS", "NEUTRAL", "VETO_SAVED", "VETO_MISSED"] | None]:
    """Read-only simulation of Disciplined Limit Execution track (never alters main track or weights)."""
    if not window_idx or not math.isfinite(bzh) or bzh <= 0:
        return "NO_BUY_ZONE", None, None, None, None
    idx0 = window_idx[0]
    op0 = (
        float(ser.opens[idx0])
        if (has_op and ser.opens[idx0] is not None and math.isfinite(ser.opens[idx0]) and ser.opens[idx0] > 0)
        else None
    )
    lo0 = float(ser.lows[idx0]) if has_hl else float(ser.closes[idx0])
    disc_entry_px: float | None = None
    if op0 is not None and op0 <= bzh:
        disc_status = "FILLED_IN_ZONE"
        disc_entry_px = op0
    elif lo0 <= bzh:
        disc_status = "FILLED_IN_ZONE"
        disc_entry_px = bzh
    else:
        return "SKIPPED_ABOVE_ZONE", None, None, None, None

    d_hit: Literal["stop", "target"] | None = None
    d_exit: float | None = None
    for d_pos, d_idx in enumerate(window_idx):
        d_hi = float(ser.highs[d_idx]) if has_hl else float(ser.closes[d_idx])
        d_lo = float(ser.lows[d_idx]) if has_hl else float(ser.closes[d_idx])
        d_cl = float(ser.closes[d_idx])
        d_op = float(ser.opens[d_idx]) if (has_op and ser.opens[d_idx] is not None) else None
        if d_pos == 0 and (op0 is None or op0 > bzh):
            # Filled via intraday pullback to limit price bzh: do not count opening gap or pre-fill high as target hit
            d_op = disc_entry_px
            d_hi = max(disc_entry_px, d_cl)
        h_type, _, f_px, _, _ = _simulate_barrier_exit_on_bar(
            entry_px=disc_entry_px,
            stop_px=stop_px,
            tgt_px=tgt_px,
            bar_open=d_op,
            bar_high=d_hi,
            bar_low=d_lo,
            bar_close=d_cl,
            has_hl=has_hl,
        )
        if h_type is not None and f_px is not None:
            d_hit = h_type
            d_exit = f_px
            break
    if d_exit is None:
        d_exit = float(ser.closes[window_idx[-1]])
    disc_exit_px = round(d_exit, 4)
    disc_ret_pct = round((d_exit / disc_entry_px - 1.0) * 100.0, 2)
    disc_outcome, _ = _classify_eval_outcome("setup_long", disc_ret_pct, None, barrier_hit_type=d_hit)
    return disc_status, round(disc_entry_px, 4), disc_exit_px, disc_ret_pct, disc_outcome


def _parse_setup_buy_zone_bounds(
    entry_zone: str,
    *,
    above_bbi: bool | None = None,
) -> tuple[float | None, float | None]:
    """Deterministically parse (buy_zone_low, buy_zone_high) from ResearchSetup.entry_zone."""
    ez = (entry_zone or "").strip()
    if not ez or _WATCH_ONLY_ZONE_RE.search(ez):
        return None, None
    m_rng = _ENTRY_ZONE_RANGE_RE.search(ez)
    if m_rng:
        a, b = float(m_rng.group(1)), float(m_rng.group(2))
        return min(a, b), max(a, b)
    anchors = [float(x) for x in _ENTRY_ZONE_PRICE_RE.findall(ez)]
    if not anchors:
        return None, None
    if "待放量收复" in ez or above_bbi is False:
        return min(anchors), None
    return min(anchors), max(anchors)


def _compute_horizon_target_price(
    entry_price: float,
    full_target_price: float | None,
    stop_price: float | None = None,
    atr14: float | None = None,
) -> float | None:
    """Compute 3-session symmetric first profit-taking barrier for setup_long without mutating swing target_price."""
    if not isinstance(entry_price, (int, float)) or not math.isfinite(entry_price) or float(entry_price) <= 0:
        return None
    if (
        full_target_price is None
        or not isinstance(full_target_price, (int, float))
        or not math.isfinite(full_target_price)
    ):
        return None
    ep = float(entry_price)
    ft = float(full_target_price)
    if ft <= ep:
        return None
    risk_distance = (
        ep - float(stop_price)
        if (isinstance(stop_price, (int, float)) and math.isfinite(stop_price) and 0 < float(stop_price) < ep)
        else 0.0
    )
    if isinstance(atr14, (int, float)) and math.isfinite(atr14) and float(atr14) > 0:
        cap_target = ep + max(1.8 * float(atr14), 1.35 * risk_distance)
    else:
        cap_target = ep * 1.075
    eff = min(ft, cap_target)
    return round(eff, 4) if eff > ep else round(ft, 4)


def _resolve_causal_atr14(series: SymbolSeries | None, recorded_date: str) -> float | None:
    """Resolve strictly causal ATR(14) up to `recorded_date` (zero future bars)."""
    if series is None or not series.dates or not recorded_date:
        return None
    cut_indices = [i for i, d in enumerate(series.dates) if d <= recorded_date]
    if len(cut_indices) < 11:
        return None
    sub = _truncated_series(series, cut_indices[-1] + 1)
    prof = compute_symbol_quant_profile(sub)
    if prof.atr14 is not None and math.isfinite(prof.atr14) and prof.atr14 > 0:
        return float(prof.atr14)
    return None


def _us_trading_days_between(earlier_iso: str, later_iso: str) -> int | None:
    """Count US trading sessions strictly after `earlier_iso` up to and including `later_iso`."""
    try:
        d1 = date.fromisoformat(str(earlier_iso)[:10])
        d2 = date.fromisoformat(str(later_iso)[:10])
    except ValueError:
        return None
    if d2 < d1:
        return None
    if d2 == d1:
        return 0
    cal_days = (d2 - d1).days
    if cal_days > 14:
        return 99
    count = 0
    for offset in range(1, cal_days + 1):
        if is_us_trading_day(d1 + timedelta(days=offset)):
            count += 1
    return count


def _is_same_target_within_pct(t1: Any, t2: Any, tol: float = 0.01) -> bool:
    if not isinstance(t1, (int, float)) or not isinstance(t2, (int, float)):
        return False
    f1, f2 = float(t1), float(t2)
    if not (math.isfinite(f1) and math.isfinite(f2) and f1 > 0 and f2 > 0):
        return False
    return abs(f2 - f1) / f1 < tol


def _detect_mainline_overlap_indices(entries: list[dict[str, Any]]) -> set[int]:
    """Identify autocorrelated consecutive-day mainline entries within 2 US trading days of an active/same-target call."""
    indexed = sorted(
        enumerate(entries),
        key=lambda pair: (str(pair[1].get("recorded_date") or ""), pair[0]),
    )
    active_primary_by_sym: dict[str, list[dict[str, Any]]] = {}
    overlap_indices: set[int] = set()
    for orig_idx, entry in indexed:
        if entry.get("kind") != "mainline":
            continue
        role = str(entry.get("scoring_role") or "primary_first_call")
        if role == "intraday_revision":
            continue
        if role == "continuation_overlap":
            overlap_indices.add(orig_idx)
            continue
        sym = str(entry.get("symbol") or "").upper()
        rec_date = str(entry.get("recorded_date") or "")
        if not sym or not rec_date:
            continue
        prior_list = active_primary_by_sym.get(sym, [])
        is_overlap = False
        for prev in prior_list:
            td = _us_trading_days_between(str(prev.get("recorded_date") or ""), rec_date)
            if td is None or not (1 <= td <= 2):
                continue
            prev_status = str(prev.get("status") or "open")
            prev_eval = str(prev.get("evaluated_date") or "")
            prev_in_flight = (prev_status == "open") or (bool(prev_eval) and prev_eval >= rec_date)
            same_target = _is_same_target_within_pct(prev.get("target_price"), entry.get("target_price"), tol=0.01)
            if prev_in_flight or same_target:
                is_overlap = True
                break
        if is_overlap:
            overlap_indices.add(orig_idx)
        else:
            active_primary_by_sym.setdefault(sym, []).append(entry)
    return overlap_indices


def _annotate_mainline_continuation_overlaps(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return copy of entries with overlapping consecutive-day mainline records tagged `continuation_overlap`."""
    overlap_idx = _detect_mainline_overlap_indices(entries)
    if not overlap_idx:
        return [dict(e) for e in entries]
    out: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        rec = dict(entry)
        if idx in overlap_idx and str(rec.get("scoring_role") or "primary_first_call") != "intraday_revision":
            rec["scoring_role"] = "continuation_overlap"
        out.append(rec)
    return out


def _resolve_pre_open_benchmark_anchor(
    market: MarketSnapshot,
    recorded_date: str,
    *,
    required_symbol: str | None = None,
    as_of_utc: datetime | None = None,
    prefer_bar1_open: bool = False,
) -> tuple[str | None, str | None, float | None, str]:
    """Resolve causal pre-Bar-1 benchmark anchor for PRE_MARKET / NIGHT_SESSION calls (`first_tradable_date == recorded_date`)."""
    smap = getattr(market, "series_map", None) or {}
    cand_syms = (required_symbol,) if required_symbol else ("SPY", "^GSPC")
    for cand_sym in cand_syms:
        if not cand_sym:
            continue
        b_ser = smap.get(cand_sym)
        if b_ser is None or not b_ser.dates:
            continue
        if prefer_bar1_open and len(b_ser.opens) == len(b_ser.closes):
            for d, op_val in zip(b_ser.dates, b_ser.opens):
                if d == recorded_date and op_val is not None and math.isfinite(op_val) and float(op_val) > 0:
                    if as_of_utc is None or _is_bar_completed(d, b_ser, as_of_utc):
                        return cand_sym, recorded_date, float(op_val), "bar1_open"
        prior_best_d: str | None = None
        prior_best_px: float | None = None
        for d, cl_val in zip(b_ser.dates, b_ser.closes):
            if d < recorded_date and cl_val is not None and math.isfinite(cl_val) and float(cl_val) > 0:
                if as_of_utc is None or _is_bar_completed(d, b_ser, as_of_utc):
                    prior_best_d = d
                    prior_best_px = float(cl_val)
        if prior_best_d is not None and prior_best_px is not None:
            return cand_sym, prior_best_d, prior_best_px, "prior_close"
        if not prefer_bar1_open and len(b_ser.opens) == len(b_ser.closes):
            for d, op_val in zip(b_ser.dates, b_ser.opens):
                if d == recorded_date and op_val is not None and math.isfinite(op_val) and float(op_val) > 0:
                    if as_of_utc is None or _is_bar_completed(d, b_ser, as_of_utc):
                        return cand_sym, recorded_date, float(op_val), "bar1_open"
    return required_symbol, None, None, "missing"


def _extract_entries_from_state(
    state: StateResponse,
    market: MarketSnapshot,
    recorded_date: str,
    *,
    publish_batch_id: str | None = None,
) -> list[dict[str, Any]]:
    """Build batch-tagged ledger entries from an accepted StateResponse (H5, M7, M9)."""
    smap = getattr(market, "series_map", None) or {}
    batch_id = publish_batch_id or _make_publish_batch_id(state, market.fetched_at_utc)

    bench_sym, bench_date, bench_px = _resolve_benchmark_close(
        market, recorded_date, as_of_utc=None, exact_date=True
    )
    if bench_px is None:
        for cand_sym in ("SPY", "^GSPC"):
            q_b = market.get_quote(cand_sym)
            if q_b and q_b.price and q_b.price > 0 and (q_b.tsUtc or "")[:10] == recorded_date:
                bench_sym = cand_sym
                bench_date = recorded_date
                bench_px = float(q_b.price)
                break
        if bench_px is None:
            # Preserve benchmark symbol identity without fabricating an off-date entry price;
            # exact_date lookup will resolve recorded_date once finalized bars arrive.
            smap_keys = getattr(market, "series_map", None) or {}
            bench_sym = "SPY" if "SPY" in smap_keys else ("^GSPC" if "^GSPC" in smap_keys else "SPY")
            bench_date = None
            bench_px = None

    out: list[dict[str, Any]] = []

    allocated_non_veto_syms: set[str] = {
        s.symbol.upper()
        for s in (state.setups or [])
        if float(s.position_pct or 0.0) > 0.0
        and not bool(s.technicals and s.technicals.ice_veto)
    }

    # 1. Offensive ("sage") and defensive/caution ("terra") Mainline anchor calls
    for m in state.mainlines[:5]:
        sym = m.anchor_sym.upper()
        ser = smap.get(sym)
        px = _symbol_close_on_or_before(ser, recorded_date)
        if px is None:
            q = market.get_quote(sym)
            px = q.price if (q and q.price and q.price > 0) else None
        if px is None or px <= 0:
            continue
        if m.action_tone not in ("sage", "terra"):
            continue

        has_ml_ice_veto = bool(m.technicals and m.technicals.ice_veto)
        if m.action_tone == "terra" and not has_ml_ice_veto and sym in allocated_non_veto_syms:
            continue

        is_veto = m.action_tone == "terra" or has_ml_ice_veto
        ml_spec_cat = ser.spec.category if ser is not None else ""
        if is_crypto_observation_only(sym, ml_spec_cat) or is_cash_like_etf(sym, ml_spec_cat):
            continue
        pb_key = (
            "ice_veto_guard"
            if is_veto
            else (
                "defensive_hedge"
                if (sym in _DEFENSIVE_SYMS or is_bond_hedge_etf(sym, ml_spec_cat))
                else "leader_momentum"
            )
        )
        signal_key = f"{recorded_date}:mainline:{sym}"
        ml_pub_utc = market.fetched_at_utc.astimezone(timezone.utc)
        ml_pub_et = ml_pub_utc.astimezone(TZ_ET)
        ml_live_sess = str(getattr(market.live, "marketSession", "") or "")
        ml_is_same_day_pre = (
            ml_pub_et.date().isoformat() == recorded_date
            and (ml_pub_et.hour * 60 + ml_pub_et.minute) < (9 * 60 + 30)
        )
        ml_is_premarket = _is_pre_open_for_recorded_date(ml_pub_et, recorded_date, ml_live_sess)
        ml_sig_sess = (
            "NIGHT_SESSION"
            if ml_live_sess == "NIGHT_SESSION"
            else ("PRE_MARKET" if ml_is_same_day_pre else (ml_live_sess or "REGULAR"))
        )
        ml_entry_bench_px = bench_px
        ml_entry_bench_date = bench_date
        ml_bench_basis = "regular_close"
        if ml_is_premarket:
            _, pre_bd, pre_bpx, pre_basis = _resolve_pre_open_benchmark_anchor(
                market, recorded_date, required_symbol=bench_sym
            )
            if pre_bpx is not None and pre_bpx > 0:
                ml_entry_bench_px = pre_bpx
                ml_entry_bench_date = pre_bd
                ml_bench_basis = pre_basis
        ml_stop_px = (
            round(float(m.flip), 4)
            if (m.ruler_status == "anchored" and m.flip is not None and m.flip > 0)
            else None
        )
        ml_target_px = (
            round(float(m.accel), 4)
            if (m.ruler_status == "anchored" and m.accel is not None and m.accel > 0)
            else None
        )
        if ml_is_premarket or ml_live_sess in {"PRE_MARKET", "NIGHT_SESSION"}:
            q_ml_ext = market.get_quote(sym)
            ml_ext_px = (
                float(q_ml_ext.ahPrice)
                if (
                    q_ml_ext is not None
                    and q_ml_ext.ahPrice is not None
                    and math.isfinite(q_ml_ext.ahPrice)
                    and q_ml_ext.ahPrice > 0
                )
                else None
            )
            if ml_ext_px is not None:
                if not is_veto:
                    if ml_target_px is not None and ml_ext_px >= ml_target_px:
                        continue
                    if ml_stop_px is not None and ml_ext_px <= ml_stop_px:
                        continue
                px = ml_ext_px
                q_ml_bench = market.get_quote(bench_sym) if bench_sym else None
                if (
                    q_ml_bench is not None
                    and q_ml_bench.ahPrice is not None
                    and math.isfinite(q_ml_bench.ahPrice)
                    and q_ml_bench.ahPrice > 0
                ):
                    ml_entry_bench_px = float(q_ml_bench.ahPrice)
                    if ml_is_premarket:
                        ml_entry_bench_date = recorded_date
                        ml_bench_basis = "extended_pre_open"
        out.append(
            {
                "call_id": signal_key,
                "signal_key": signal_key,
                "publish_batch_id": batch_id,
                "signal_version": 1,
                "scoring_role": "primary_first_call",
                "rules_version": EVOLUTION_RULES_VERSION,
                "recorded_date": recorded_date,
                "published_at_utc": ml_pub_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "signal_session": ml_sig_sess,
                "first_tradable_date": recorded_date if ml_is_premarket else None,
                "kind": "setup_veto" if is_veto else "mainline",
                "playbook_key": pb_key,
                "symbol": sym,
                "label": f"{m.id} {m.title[:10]}",
                "stance": m.action,
                "tone": m.action_tone,
                "position_pct": None,
                "conviction_tier": None,
                "is_allocated_setup": False,
                "entry_price": round(float(px), 4),
                "benchmark_symbol": bench_sym,
                "benchmark_entry_date": ml_entry_bench_date,
                "benchmark_entry_basis": ml_bench_basis,
                "benchmark_entry_price": round(float(ml_entry_bench_px), 4) if ml_entry_bench_px else None,
                "spy_entry_price": round(float(ml_entry_bench_px), 4) if (ml_entry_bench_px and bench_sym == "SPY") else None,
                "stop_price": ml_stop_px,
                "target_price": ml_target_px,
                "status": "open",
            }
        )

    # 2. Ranked A/B actionable setups & explicit D/veto risk guards
    for s in state.setups:
        sym = s.symbol.upper()
        ser_s = smap.get(sym)
        spec_cat = ser_s.spec.category if ser_s is not None else ""
        px = s.last_price
        if px is None or px <= 0 or is_crypto_observation_only(sym, spec_cat) or is_cash_like_etf(sym, spec_cat):
            continue
        ice_v = bool(s.technicals and s.technicals.ice_veto)
        spring = bool(s.technicals and s.technicals.liquidity_sweep_bull)
        vcp_piv = is_clean_pivot_base(s.technicals, s.drawdown_52w_pct)
        pos_pct = round(float(s.position_pct or 0.0), 2)

        if s.conviction_tier in ("A", "B") and s.risk_guide and s.risk_guide.eligible:
            effective_cat = "hedge" if is_bond_hedge_etf(sym, spec_cat) else s.category
            pb_key = _classify_setup_playbook_key(effective_cat, False, spring, vcp_piv)
            signal_key = f"{recorded_date}:setup:{sym}"
            pub_utc_dt = market.fetched_at_utc.astimezone(timezone.utc)
            pub_et_dt = pub_utc_dt.astimezone(TZ_ET)
            live_sess_now = str(getattr(market.live, "marketSession", "") or "")
            is_same_day_pre = (
                pub_et_dt.date().isoformat() == recorded_date
                and (pub_et_dt.hour * 60 + pub_et_dt.minute) < (9 * 60 + 30)
            )
            is_premarket_pub = _is_pre_open_for_recorded_date(pub_et_dt, recorded_date, live_sess_now)
            setup_sig_sess = (
                "NIGHT_SESSION"
                if live_sess_now == "NIGHT_SESSION"
                else ("PRE_MARKET" if is_same_day_pre else (live_sess_now or "REGULAR"))
            )
            # v4.0: In pre-market / night-session before 09:30 ET, anchor to real extended-hours quote if present
            # instead of yesterday's unreachable regular close, skip already-triggered post-gap phantom calls,
            # and keep benchmark entry aligned with extended quote when available.
            entry_bench_px = bench_px
            entry_bench_date = bench_date
            entry_bench_basis = "regular_close"
            if is_premarket_pub:
                _, pre_s_bd, pre_s_bpx, pre_s_basis = _resolve_pre_open_benchmark_anchor(
                    market, recorded_date, required_symbol=bench_sym
                )
                if pre_s_bpx is not None and pre_s_bpx > 0:
                    entry_bench_px = pre_s_bpx
                    entry_bench_date = pre_s_bd
                    entry_bench_basis = pre_s_basis
            if is_premarket_pub or live_sess_now in {"PRE_MARKET", "NIGHT_SESSION"}:
                q_ext = market.get_quote(sym)
                ext_px = (
                    float(s.ah_price)
                    if (s.ah_price is not None and math.isfinite(s.ah_price) and s.ah_price > 0)
                    else (
                        float(q_ext.ahPrice)
                        if (q_ext and q_ext.ahPrice is not None and math.isfinite(q_ext.ahPrice) and q_ext.ahPrice > 0)
                        else None
                    )
                )
                if ext_px is not None:
                    if s.target_price is not None and ext_px >= float(s.target_price):
                        continue
                    if s.invalidation_price is not None and ext_px <= float(s.invalidation_price):
                        continue
                    px = ext_px
                    q_bench = market.get_quote(bench_sym) if bench_sym else None
                    if (
                        q_bench is not None
                        and q_bench.ahPrice is not None
                        and math.isfinite(q_bench.ahPrice)
                        and q_bench.ahPrice > 0
                    ):
                        entry_bench_px = float(q_bench.ahPrice)
                        if is_premarket_pub:
                            entry_bench_date = recorded_date
                            entry_bench_basis = "extended_pre_open"
            bz_low, bz_high = _parse_setup_buy_zone_bounds(
                s.entry_zone,
                above_bbi=(s.technicals.above_bbi if s.technicals is not None else None),
            )
            setup_atr14: float | None = None
            if (
                s.technicals is not None
                and s.technicals.atr14 is not None
                and math.isfinite(s.technicals.atr14)
                and float(s.technicals.atr14) > 0
            ):
                setup_atr14 = float(s.technicals.atr14)
            else:
                setup_atr14 = _resolve_causal_atr14(ser_s, recorded_date)
            horizon_tgt_px = _compute_horizon_target_price(
                float(px),
                s.target_price,
                s.invalidation_price,
                atr14=setup_atr14,
            )
            out.append(
                {
                    "call_id": f"{recorded_date}:setup_long:{sym}",
                    "signal_key": signal_key,
                    "publish_batch_id": batch_id,
                    "signal_version": 1,
                    "scoring_role": "primary_first_call",
                    "rules_version": EVOLUTION_RULES_VERSION,
                    "recorded_date": recorded_date,
                    "published_at_utc": pub_utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "signal_session": setup_sig_sess,
                    "first_tradable_date": recorded_date if is_premarket_pub else None,
                    "kind": "setup_long",
                    "playbook_key": pb_key,
                    "symbol": sym,
                    "label": f"#{s.rank or '-'} {s.name or sym}",
                    "stance": s.conviction_label or s.category_label,
                    "tone": "sage",
                    "position_pct": pos_pct,
                    "conviction_tier": s.conviction_tier,
                    "is_allocated_setup": pos_pct > 0,
                    "entry_price": round(float(px), 4),
                    "benchmark_symbol": bench_sym,
                    "benchmark_entry_date": entry_bench_date,
                    "benchmark_entry_basis": entry_bench_basis,
                    "benchmark_entry_price": round(float(entry_bench_px), 4) if entry_bench_px else None,
                    "spy_entry_price": round(float(entry_bench_px), 4) if (entry_bench_px and bench_sym == "SPY") else None,
                    "stop_price": s.invalidation_price,
                    "target_price": s.target_price,
                    "horizon_target_price": horizon_tgt_px,
                    "atr14": round(setup_atr14, 4) if setup_atr14 is not None else None,
                    "buy_zone_low": bz_low,
                    "buy_zone_high": bz_high,
                    "entry_zone": s.entry_zone,
                    "status": "open",
                }
            )
        elif ice_v or s.category == "avoid" or s.conviction_tier == "D":
            signal_key = f"{recorded_date}:setup:{sym}"
            v_pub_utc = market.fetched_at_utc.astimezone(timezone.utc)
            v_pub_et = v_pub_utc.astimezone(TZ_ET)
            v_live_sess = str(getattr(market.live, "marketSession", "") or "")
            v_is_same_day_pre = (
                v_pub_et.date().isoformat() == recorded_date
                and (v_pub_et.hour * 60 + v_pub_et.minute) < (9 * 60 + 30)
            )
            v_is_premarket = _is_pre_open_for_recorded_date(v_pub_et, recorded_date, v_live_sess)
            v_sig_sess = (
                "NIGHT_SESSION"
                if v_live_sess == "NIGHT_SESSION"
                else ("PRE_MARKET" if v_is_same_day_pre else (v_live_sess or "REGULAR"))
            )
            v_bench_px = bench_px
            v_bench_date = bench_date
            v_bench_basis = "regular_close"
            if v_is_premarket:
                _, pre_v_bd, pre_v_bpx, pre_v_basis = _resolve_pre_open_benchmark_anchor(
                    market, recorded_date, required_symbol=bench_sym
                )
                if pre_v_bpx is not None and pre_v_bpx > 0:
                    v_bench_px = pre_v_bpx
                    v_bench_date = pre_v_bd
                    v_bench_basis = pre_v_basis
            if v_is_premarket or v_live_sess in {"PRE_MARKET", "NIGHT_SESSION"}:
                q_v_ext = market.get_quote(sym)
                v_ext_px = (
                    float(s.ah_price)
                    if (s.ah_price is not None and math.isfinite(s.ah_price) and s.ah_price > 0)
                    else (
                        float(q_v_ext.ahPrice)
                        if (q_v_ext and q_v_ext.ahPrice is not None and math.isfinite(q_v_ext.ahPrice) and q_v_ext.ahPrice > 0)
                        else None
                    )
                )
                if v_ext_px is not None:
                    px = v_ext_px
                    q_v_bench = market.get_quote(bench_sym) if bench_sym else None
                    if (
                        q_v_bench is not None
                        and q_v_bench.ahPrice is not None
                        and math.isfinite(q_v_bench.ahPrice)
                        and q_v_bench.ahPrice > 0
                    ):
                        v_bench_px = float(q_v_bench.ahPrice)
                        if v_is_premarket:
                            v_bench_date = recorded_date
                            v_bench_basis = "extended_pre_open"
            out.append(
                {
                    "call_id": f"{recorded_date}:setup_veto:{sym}",
                    "signal_key": signal_key,
                    "publish_batch_id": batch_id,
                    "signal_version": 1,
                    "scoring_role": "primary_first_call",
                    "rules_version": EVOLUTION_RULES_VERSION,
                    "recorded_date": recorded_date,
                    "published_at_utc": v_pub_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "signal_session": v_sig_sess,
                    "first_tradable_date": recorded_date if v_is_premarket else None,
                    "kind": "setup_veto",
                    "playbook_key": "ice_veto_guard",
                    "symbol": sym,
                    "label": f"{s.name or sym} 风险排雷",
                    "stance": "量价否决" if ice_v else "风险警示",
                    "tone": "terra",
                    "position_pct": 0.0,
                    "conviction_tier": s.conviction_tier or "D",
                    "is_allocated_setup": False,
                    "entry_price": round(float(px), 4),
                    "benchmark_symbol": bench_sym,
                    "benchmark_entry_date": v_bench_date,
                    "benchmark_entry_basis": v_bench_basis,
                    "benchmark_entry_price": round(float(v_bench_px), 4) if v_bench_px else None,
                    "spy_entry_price": round(float(v_bench_px), 4) if (v_bench_px and bench_sym == "SPY") else None,
                    "stop_price": None,
                    "target_price": None,
                    "status": "open",
                }
            )
    return out


def _signal_key_for_entry(entry: dict[str, Any]) -> str:
    if entry.get("signal_key"):
        return str(entry["signal_key"])
    rec_date = str(entry.get("recorded_date") or "")
    sym = str(entry.get("symbol") or "").upper()
    kind = str(entry.get("kind") or "")
    cid = str(entry.get("call_id") or "")
    if ":mainline:" in cid or kind == "mainline":
        return f"{rec_date}:mainline:{sym}"
    if ":setup" in cid or kind.startswith("setup_"):
        return f"{rec_date}:setup:{sym}"
    return cid or f"{rec_date}:{kind}:{sym}"


def _entry_materially_changed(old: dict[str, Any], new: dict[str, Any]) -> bool:
    """Detect substantive call changes (stance/kind/tone/levels/allocation) while debouncing sub-0.5% price ticks."""
    for field in ("kind", "tone", "stance", "playbook_key", "conviction_tier"):
        if old.get(field) != new.get(field):
            return True
    for num_field, rel_tol, abs_tol in (
        ("position_pct", 0.0, 1e-4),
        ("stop_price", 0.002, 1e-4),
        ("target_price", 0.002, 1e-4),
        ("entry_price", 0.005, 1e-4),
    ):
        a = old.get(num_field)
        b = new.get(num_field)
        if (a is None) != (b is None):
            return True
        if a is not None and b is not None and not math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol):
            return True
    return False


def _merge_cycle_calls(
    entries: list[dict[str, Any]],
    new_calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge new cycle calls into ledger: same batch is idempotent; same-day revisions form a bounded chain (M9)."""
    out = [dict(e) for e in entries]
    for item in new_calls:
        skey = _signal_key_for_entry(item)
        batch_id = str(item.get("publish_batch_id") or "")
        chain_indices = [idx for idx, e in enumerate(out) if _signal_key_for_entry(e) == skey]

        if not chain_indices:
            rec = dict(item)
            rec["signal_key"] = skey
            rec["signal_version"] = 1
            rec["scoring_role"] = "primary_first_call"
            out.append(rec)
            continue

        # Exact same batch already recorded -> strictly idempotent!
        if batch_id and any(str(out[idx].get("publish_batch_id") or "") == batch_id for idx in chain_indices):
            continue

        latest_idx = chain_indices[-1]
        latest = out[latest_idx]
        if not _entry_materially_changed(latest, item):
            # Repeated unchanged observation on a later batch -> track last_seen_batch_id without duplicating
            if batch_id:
                latest["last_seen_batch_id"] = batch_id
            continue

        # Bound intermediate intraday_revision hops per signal_key while preserving primary_first_call untouched
        rev_indices = [
            idx for idx in chain_indices if str(out[idx].get("scoring_role") or "") == "intraday_revision"
        ]
        if len(rev_indices) >= MAX_INTRADAY_REVISIONS_PER_SIGNAL:
            drop_idx = rev_indices[0]
            dropped = out.pop(drop_idx)
            parent_cid = dropped.get("supersedes_call_id")
            child_cid = dropped.get("superseded_by")
            if parent_cid and child_cid:
                for node in out:
                    if node.get("call_id") == parent_cid:
                        node["superseded_by"] = child_cid
                    elif node.get("call_id") == child_cid:
                        node["supersedes_call_id"] = parent_cid
            elif parent_cid:
                for node in out:
                    if node.get("call_id") == parent_cid:
                        node.pop("superseded_by", None)
            chain_indices = [idx for idx, e in enumerate(out) if _signal_key_for_entry(e) == skey]
            latest = out[chain_indices[-1]]

        # Substantive same-day revision: preserve original untouched and append linked revision entry
        next_version = max(int(out[idx].get("signal_version") or 1) for idx in chain_indices) + 1
        batch_suffix = re.sub(r"[^A-Za-z0-9_-]", "", batch_id)[-16:] or f"r{next_version}"
        rev_call_id = f"{skey}:v{next_version}@{batch_suffix}"
        latest["superseded_by"] = rev_call_id

        rev = dict(item)
        rev["call_id"] = rev_call_id
        rev["signal_key"] = skey
        rev["signal_version"] = next_version
        rev["supersedes_call_id"] = latest.get("call_id")
        rev["scoring_role"] = "intraday_revision"
        out.append(rev)
    return _annotate_mainline_continuation_overlaps(out)


def _resolve_barrier_resolution_code(
    barrier_outcome: str | None,
    exit_price_rule: str,
) -> str:
    """Map deterministic barrier outcome + pricing rule to explicit causal adjudication code."""
    if exit_price_rule == "gap_stop_open":
        return "GAP_STOP_OPEN"
    if exit_price_rule == "gap_target_open":
        return "GAP_TARGET_OPEN"
    if barrier_outcome == "both_hit_stop_first":
        return "STOP_FIRST_AMBIGUOUS_BAR"
    if barrier_outcome == "stop_hit":
        return "STOP_HIT"
    if barrier_outcome == "target_hit":
        return "TARGET_HIT"
    return "TIME_EXIT"


def _simulate_barrier_exit_on_bar(
    *,
    entry_px: float,
    stop_px: float | None,
    tgt_px: float | None,
    bar_open: float | None,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    has_hl: bool,
) -> tuple[
    Literal["stop", "target"] | None,
    Literal["target_hit", "stop_hit", "both_hit_stop_first"] | None,
    float | None,
    str,
    str,
]:
    """Deterministic exit pricing rules for normal barrier touch, opening gaps, and same-day dual touch.

    Rules (v2.1):
    - Gap past stop (open <= stop): fill at actual open (`gap_stop_open`).
    - Gap past target (open >= target): fill at actual open (`gap_target_open`).
    - Same-day dual touch (low <= stop and high >= target, no opening gap): conservative stop fill
      at `stop_px` (`same_day_both_conservative_stop`, `barrier_outcome="both_hit_stop_first"`).
    - Normal stop touch: fill at `stop_px` (never post-hoc min(close, stop)).
    - Normal target touch: fill at `tgt_px` (never post-hoc max(close, target)).
    """
    valid_stop = isinstance(stop_px, (int, float)) and math.isfinite(stop_px) and 0 < float(stop_px) < entry_px
    valid_tgt = isinstance(tgt_px, (int, float)) and math.isfinite(tgt_px) and float(tgt_px) > entry_px
    stop_val = float(stop_px) if valid_stop else None
    tgt_val = float(tgt_px) if valid_tgt else None

    hit_stop = stop_val is not None and bar_low <= stop_val
    hit_tgt = tgt_val is not None and bar_high >= tgt_val
    if not hit_stop and not hit_tgt:
        return None, None, None, "", ""

    has_op = bar_open is not None and math.isfinite(bar_open) and bar_open > 0

    if hit_stop and hit_tgt:
        assert stop_val is not None and tgt_val is not None
        if has_op and float(bar_open) <= stop_val:
            return (
                "stop",
                "both_hit_stop_first",
                float(bar_open),
                "gap_stop_open",
                f"向下跳空击穿防守位 ${stop_val:.2f}（开盘 ${float(bar_open):.2f}，同日亦触目标）",
            )
        if has_op and float(bar_open) >= tgt_val:
            return (
                "target",
                "target_hit",
                float(bar_open),
                "gap_target_open",
                f"向上跳空越过目标位 ${tgt_val:.2f}（开盘 ${float(bar_open):.2f}）",
            )
        return (
            "stop",
            "both_hit_stop_first",
            stop_val if has_hl else bar_close,
            "same_day_both_conservative_stop" if has_hl else "close_stop",
            f"同日双触防守/目标位，保守按防守位 ${stop_val:.2f} 退出 [STOP_FIRST_AMBIGUOUS_BAR]",
        )

    if hit_stop:
        assert stop_val is not None
        if has_op and float(bar_open) <= stop_val:
            return (
                "stop",
                "stop_hit",
                float(bar_open),
                "gap_stop_open",
                f"向下跳空击穿防守位 ${stop_val:.2f}（按开盘 ${float(bar_open):.2f} 退出）",
            )
        return (
            "stop",
            "stop_hit",
            stop_val if has_hl else bar_close,
            "stop_limit" if has_hl else "close_stop",
            f"触及防守证伪位 ${stop_val:.2f}",
        )

    assert tgt_val is not None
    if has_op and float(bar_open) >= tgt_val:
        return (
            "target",
            "target_hit",
            float(bar_open),
            "gap_target_open",
            f"向上跳空越过目标位 ${tgt_val:.2f}（按开盘 ${float(bar_open):.2f} 退出）",
        )
    return (
        "target",
        "target_hit",
        tgt_val if has_hl else bar_close,
        "target_limit" if has_hl else "close_target",
        f"触及向上确认/目标位 ${tgt_val:.2f}",
    )


def enrich_fixed_horizon_returns(
    entries: list[dict[str, Any]],
    market: MarketSnapshot,
) -> list[dict[str, Any]]:
    """Backfill fixed 3-completed-session close return independently from early barrier exits."""
    smap = getattr(market, "series_map", None) or {}
    out: list[dict[str, Any]] = []
    for raw in entries:
        item = dict(raw)
        if item.get("status") != "graded" or item.get("fixed_horizon_return_pct") is not None:
            out.append(item)
            continue
        sym = str(item.get("symbol") or "").upper()
        rec_date = str(item.get("recorded_date") or "")
        entry_px = item.get("entry_price")
        ser = smap.get(sym)
        if ser is None or not ser.dates or not isinstance(entry_px, (int, float)) or entry_px <= 0:
            out.append(item)
            continue
        first_tradable = str(item.get("first_tradable_date") or "").strip()
        completed = [
            i
            for i, d in enumerate(ser.dates)
            if ((d >= first_tradable) if first_tradable else (d > rec_date))
            and ser.closes[i] is not None
            and math.isfinite(ser.closes[i])
            and ser.closes[i] > 0
            and _is_bar_completed(d, ser, market.fetched_at_utc)
        ]
        if len(completed) >= EVAL_HORIZON_SESSIONS:
            h_idx = completed[EVAL_HORIZON_SESSIONS - 1]
            h_close = float(ser.closes[h_idx])
            item["fixed_horizon_date"] = ser.dates[h_idx]
            item["fixed_horizon_close"] = round(h_close, 4)
            item["fixed_horizon_return_pct"] = round((h_close / float(entry_px) - 1.0) * 100.0, 2)
        out.append(item)
    return out


def enrich_disciplined_limit_backfill(
    entries: list[dict[str, Any]],
    market: MarketSnapshot,
) -> list[dict[str, Any]]:
    """Idempotently backfill read-only Disciplined Limit track on settled setup_long entries with explicit entry_zone ranges.

    Strictly read-only with respect to main-track fields (`outcome`, `return_pct`, `exit_price`, `excess_vs_spy_pct`)
    and playbook calibration weights.
    """
    smap = getattr(market, "series_map", None) or {}
    out: list[dict[str, Any]] = []
    for raw in entries:
        item = dict(raw)
        if item.get("status") != "graded" or item.get("kind") != "setup_long":
            out.append(item)
            continue

        raw_bzh = item.get("buy_zone_high")
        has_valid_bzh = isinstance(raw_bzh, (int, float)) and math.isfinite(raw_bzh) and float(raw_bzh) > 0
        cur_disc_status = str(item.get("disciplined_execution_status") or "")
        if has_valid_bzh and cur_disc_status in ("FILLED_IN_ZONE", "SKIPPED_ABOVE_ZONE"):
            out.append(item)
            continue

        bzl: float | None = item.get("buy_zone_low") if isinstance(item.get("buy_zone_low"), (int, float)) else None
        bzh: float | None = float(raw_bzh) if has_valid_bzh else None
        if bzh is None:
            parsed_lo, parsed_hi = _parse_explicit_buy_zone_range(item.get("entry_zone"))
            if parsed_hi is None:
                out.append(item)
                continue
            bzh = parsed_hi
            if bzl is None:
                bzl = parsed_lo

        sym = str(item.get("symbol") or "").upper()
        ser = smap.get(sym)
        if ser is None or not ser.dates:
            out.append(item)
            continue
        completed = _completed_future_indices(item, ser, market.fetched_at_utc)
        if not completed:
            out.append(item)
            continue

        window_idx = completed[:EVAL_HORIZON_SESSIONS]
        has_hl = len(ser.highs) == len(ser.closes) and len(ser.lows) == len(ser.closes)
        has_op = len(ser.opens) == len(ser.closes)
        stop_px = item.get("stop_price")
        tgt_px = item.get("horizon_target_price") if item.get("horizon_target_price") is not None else item.get("target_price")
        disc_status, disc_entry_px, disc_exit_px, disc_ret_pct, disc_outcome = _simulate_disciplined_limit_track(
            ser,
            window_idx,
            bzh=bzh,
            stop_px=stop_px,
            tgt_px=tgt_px,
            has_op=has_op,
            has_hl=has_hl,
        )
        if not has_valid_bzh:
            item["buy_zone_high"] = bzh
        if item.get("buy_zone_low") is None and bzl is not None:
            item["buy_zone_low"] = bzl
        item["disciplined_execution_status"] = disc_status
        item["disciplined_entry_price"] = disc_entry_px
        item["disciplined_exit_price"] = disc_exit_px
        item["disciplined_return_pct"] = disc_ret_pct
        item["disciplined_outcome"] = disc_outcome
        out.append(item)
    return out


def _completed_future_indices(
    entry: dict[str, Any],
    series: SymbolSeries | None,
    as_of_utc: datetime | None,
) -> list[int]:
    """Return indices of completed OHLCV bars after recorded_date (or >= first_tradable_date for pre-market)."""
    if series is None or not series.dates:
        return []
    rec_date = str(entry.get("recorded_date") or "")
    first_tradable = str(entry.get("first_tradable_date") or "").strip()
    if not rec_date and not first_tradable:
        return []
    return [
        i
        for i, d in enumerate(series.dates)
        if ((d >= first_tradable) if first_tradable else (d > rec_date))
        and series.closes[i] is not None
        and math.isfinite(series.closes[i])
        and series.closes[i] > 0
        and _is_bar_completed(d, series, as_of_utc)
    ]


def _is_legacy_v23_horizon_candidate(entry: dict[str, Any]) -> bool:
    if (
        entry.get("status") != "graded"
        or entry.get("kind") != "setup_long"
        or entry.get("horizon_target_price") is not None
        or entry.get("recalc_status") == "unrecalculable"
    ):
        return False
    # Fresh v2.3-graded setup_long entries with no valid target_price legitimately have horizon_target_price=None.
    if entry.get("rules_version") == EVOLUTION_RULES_VERSION and not _has_valid_v23_horizon_target_inputs(entry):
        return False
    return True


def _has_valid_v23_horizon_target_inputs(entry: dict[str, Any]) -> bool:
    ep = entry.get("entry_price")
    tp = entry.get("target_price")
    return (
        isinstance(ep, (int, float))
        and isinstance(tp, (int, float))
        and math.isfinite(ep)
        and math.isfinite(tp)
        and float(tp) > float(ep) > 0
    )


def _needs_v23_horizon_backfill(entry: dict[str, Any], market: MarketSnapshot) -> bool:
    """Return True iff a legacy graded setup_long lacks horizon_target_price and has valid inputs + >=3 completed bars."""
    if not _is_legacy_v23_horizon_candidate(entry):
        return False
    if not _has_valid_v23_horizon_target_inputs(entry):
        return False
    sym = str(entry.get("symbol") or "").upper()
    rec_date = str(entry.get("recorded_date") or "")
    if not sym or not rec_date:
        return False
    smap = getattr(market, "series_map", None) or {}
    ser = smap.get(sym)
    return len(_completed_future_indices(entry, ser, market.fetched_at_utc)) >= EVAL_HORIZON_SESSIONS


def _mark_unrecalculable_preserve_graded(entry: dict[str, Any], note: str) -> dict[str, Any]:
    """Preserve settled status/return/outcome untouched while tagging recalc_status='unrecalculable'."""
    upd = dict(entry)
    upd["recalc_status"] = "unrecalculable"
    if not upd.get("recalc_note"):
        upd["recalc_note"] = note
    return upd


def _expire_if_delisted_or_stale_open(entry: dict[str, Any], market: MarketSnapshot) -> dict[str, Any]:
    """Expire zombie 'open' calls whose symbol lacks 3 completed bars after SPY completed >=15 US sessions."""
    if entry.get("status") != "open":
        return entry
    smap = getattr(market, "series_map", None) or {}
    bench_ser = smap.get("SPY") or smap.get("^GSPC")
    if bench_ser is None or not bench_ser.dates:
        return entry
    bench_completed = _completed_future_indices(entry, bench_ser, market.fetched_at_utc)
    if len(bench_completed) < MAX_OPEN_STALE_BENCHMARK_SESSIONS:
        return entry
    expired = dict(entry)
    expired["status"] = "expired_ungradable"
    expired["recalc_status"] = "unrecalculable"
    expired["note"] = (
        f"标的停牌/退市或超{MAX_OPEN_STALE_BENCHMARK_SESSIONS}个美股交易日缺失完整K线，"
        "移出在途统计且不计入胜率分母"
    )
    return expired


def _grade_single_entry(
    entry: dict[str, Any],
    market: MarketSnapshot,
    *,
    force_regrade: bool = False,
) -> dict[str, Any]:
    """Deterministically grade an open ledger entry over a fixed 3-completed-session window (v2.3)."""
    if entry.get("status") == "expired_ungradable" and not force_regrade:
        return entry
    if entry.get("status") == "graded" and not force_regrade:
        if _is_legacy_v23_horizon_candidate(entry):
            if _needs_v23_horizon_backfill(entry, market):
                force_regrade = True
            else:
                upd = _mark_unrecalculable_preserve_graded(
                    entry,
                    "缺少有效目标位或标的满3期历史K线，保留原已结算结果不变",
                )
                if upd.get("excess_vs_spy_pct") is not None or not upd.get("benchmark_missing_dates"):
                    return upd
                return _backfill_graded_benchmark(upd, market)
        else:
            if entry.get("excess_vs_spy_pct") is not None or not entry.get("benchmark_missing_dates"):
                return entry
            return _backfill_graded_benchmark(entry, market)

    sym = str(entry.get("symbol") or "").upper()
    rec_date = str(entry.get("recorded_date") or "")
    entry_px = entry.get("entry_price")
    if not sym or not rec_date or not isinstance(entry_px, (int, float)) or not math.isfinite(entry_px) or entry_px <= 0:
        return entry

    smap = getattr(market, "series_map", None) or {}
    ser = smap.get(sym)
    if ser is None or not ser.dates:
        return _expire_if_delisted_or_stale_open(entry, market)

    has_hl = len(ser.highs) == len(ser.closes) and len(ser.lows) == len(ser.closes)
    has_op = len(ser.opens) == len(ser.closes)
    # For pre-market signals (first_tradable_date == recorded_date), include that day's completed bar (d >= first_tradable_date)
    # so intraday stop/target hits on signal day are never skipped; otherwise strictly after recorded_date (H4).
    completed_future_indices = _completed_future_indices(entry, ser, market.fetched_at_utc)
    if not completed_future_indices:
        return _expire_if_delisted_or_stale_open(entry, market)

    kind = str(entry.get("kind") or "setup_long")
    stop_px = entry.get("stop_price")
    full_tgt_px = entry.get("target_price")
    horizon_tgt_px: float | None = None
    if kind == "setup_long":
        raw_htgt = entry.get("horizon_target_price")
        if (
            not force_regrade
            and isinstance(raw_htgt, (int, float))
            and math.isfinite(raw_htgt)
            and float(raw_htgt) > float(entry_px)
        ):
            horizon_tgt_px = round(float(raw_htgt), 4)
        else:
            raw_atr = entry.get("atr14")
            atr_val = (
                float(raw_atr)
                if (isinstance(raw_atr, (int, float)) and math.isfinite(raw_atr) and float(raw_atr) > 0)
                else _resolve_causal_atr14(ser, rec_date)
            )
            horizon_tgt_px = _compute_horizon_target_price(
                float(entry_px),
                full_tgt_px,
                stop_px,
                atr14=atr_val,
            )
        tgt_px = horizon_tgt_px if horizon_tgt_px is not None else full_tgt_px
    else:
        tgt_px = full_tgt_px
    # Strictly cap window to EVAL_HORIZON_SESSIONS (=3) so catch-up runs NEVER inspect bar 4+ (H4)
    window_idx = completed_future_indices[:EVAL_HORIZON_SESSIONS]

    barrier_hit_type: Literal["stop", "target"] | None = None
    barrier_outcome: Literal["target_hit", "stop_hit", "both_hit_stop_first", "time_exit"] = "time_exit"
    exit_price_rule = "horizon_close"
    first_hit_date: str | None = None
    actual_hold_sessions = EVAL_HORIZON_SESSIONS
    eval_idx: int | None = None
    exit_px: float | None = None
    eval_date: str | None = None
    barrier_note = ""

    if kind in ("mainline", "setup_long"):
        for step_num, idx in enumerate(window_idx, start=1):
            hi = float(ser.highs[idx]) if has_hl else float(ser.closes[idx])
            lo = float(ser.lows[idx]) if has_hl else float(ser.closes[idx])
            cl = float(ser.closes[idx])
            op = float(ser.opens[idx]) if (has_op and ser.opens[idx] is not None) else None
            hit_type, b_out, fill_px, fill_rule, fill_note = _simulate_barrier_exit_on_bar(
                entry_px=float(entry_px),
                stop_px=stop_px,
                tgt_px=tgt_px,
                bar_open=op,
                bar_high=hi,
                bar_low=lo,
                bar_close=cl,
                has_hl=has_hl,
            )
            if hit_type is not None and b_out is not None and fill_px is not None:
                barrier_hit_type = hit_type
                barrier_outcome = b_out
                exit_price_rule = fill_rule
                eval_idx = idx
                eval_date = ser.dates[idx]
                first_hit_date = eval_date
                actual_hold_sessions = step_num
                exit_px = fill_px
                barrier_note = fill_note
                break

    if barrier_hit_type is None:
        # Never settle early at 2 bars; wait until exact EVAL_HORIZON_SESSIONS (=3) completed bars exist (H4)
        if len(completed_future_indices) < EVAL_HORIZON_SESSIONS:
            if force_regrade:
                reopened = dict(entry)
                reopened["status"] = "open"
                for k in (
                    "evaluated_date",
                    "exit_price",
                    "return_pct",
                    "excess_vs_spy_pct",
                    "outcome",
                    "note",
                    "first_hit_date",
                    "barrier_outcome",
                    "exit_price_rule",
                    "holding_sessions",
                    "actual_hold_sessions",
                    "fixed_horizon_date",
                    "fixed_horizon_close",
                    "fixed_horizon_return_pct",
                    "next_open_entry_price",
                    "next_open_return_pct",
                    "benchmark_missing_dates",
                ):
                    reopened.pop(k, None)
                reopened["rules_version"] = EVOLUTION_RULES_VERSION
                return reopened
            return _expire_if_delisted_or_stale_open(entry, market)
        eval_idx = window_idx[EVAL_HORIZON_SESSIONS - 1]
        exit_px = float(ser.closes[eval_idx])
        eval_date = ser.dates[eval_idx]
        actual_hold_sessions = EVAL_HORIZON_SESSIONS
        barrier_outcome = "time_exit"
        exit_price_rule = "horizon_close"

    assert exit_px is not None and eval_date is not None and eval_idx is not None
    ret_pct = round((exit_px / float(entry_px) - 1.0) * 100.0, 2)
    first_bar_idx = window_idx[0]
    live_next_open_px: float | None = None
    live_next_open_ret: float | None = None
    if (
        has_op
        and ser.opens[first_bar_idx] is not None
        and math.isfinite(ser.opens[first_bar_idx])
        and ser.opens[first_bar_idx] > 0
    ):
        live_next_open_px = round(float(ser.opens[first_bar_idx]), 4)
        live_next_open_ret = round((exit_px / live_next_open_px - 1.0) * 100.0, 2)

    # Record fixed 3-day close return immediately if eval_idx is bar 3 (preserves H4 schedule-invariance;
    # for early barrier exits < 3 sessions, `enrich_fixed_horizon_returns` backfills once bar 3 finalizes).
    fixed_horizon_date: str | None = None
    fixed_horizon_close: float | None = None
    fixed_horizon_return_pct: float | None = None
    if actual_hold_sessions == EVAL_HORIZON_SESSIONS:
        fh_close = float(ser.closes[eval_idx])
        fixed_horizon_date = eval_date
        fixed_horizon_close = round(fh_close, 4)
        fixed_horizon_return_pct = round((fh_close / float(entry_px) - 1.0) * 100.0, 2)

    # Strict same-series AND causal horizon-matched benchmark lookup (H5 + v2.4 pre-open 3-session parity)
    bench_sym: str | None = entry.get("benchmark_symbol")
    bench_entry_px: float | None = entry.get("benchmark_entry_price")
    bench_entry_date: str | None = entry.get("benchmark_entry_date")
    bench_entry_basis: str = str(entry.get("benchmark_entry_basis") or "")
    is_pre_open_call = str(entry.get("first_tradable_date") or "") == rec_date
    benchmark_missing_dates: list[str] = []

    if is_pre_open_call:
        pre_anchor_preserved = (
            bench_sym is not None
            and bench_entry_px is not None
            and bench_entry_px > 0
            and (
                bench_entry_basis in {"extended_pre_open", "prior_close", "bar1_open"}
                or (bench_entry_date is not None and bench_entry_date < rec_date)
            )
        )
        if pre_anchor_preserved:
            if bench_entry_date is None:
                bench_entry_date = rec_date
        else:
            b_sym_pre, pre_ed, pre_epx, pre_basis = _resolve_pre_open_benchmark_anchor(
                market,
                rec_date,
                required_symbol=bench_sym,
                as_of_utc=market.fetched_at_utc,
                prefer_bar1_open=True,
            )
            if pre_epx is not None and pre_epx > 0 and pre_ed is not None:
                bench_sym = b_sym_pre or bench_sym
                bench_entry_date = pre_ed
                bench_entry_px = pre_epx
                bench_entry_basis = pre_basis
            elif bench_entry_px is not None and bench_entry_px > 0 and bench_sym:
                # Legacy pre-open entry carrying extended benchmark quote without basis tag: preserve if different from Bar-1 close
                _, exact_ed, exact_epx = _resolve_benchmark_close(
                    market, rec_date, required_symbol=bench_sym, as_of_utc=market.fetched_at_utc, exact_date=True
                )
                bench_entry_date = rec_date
                bench_entry_basis = "extended_pre_open" if (exact_epx is None or abs(float(bench_entry_px) - exact_epx) > 1e-6) else "regular_close"
            else:
                b_sym_fb, exact_ed, exact_epx = _resolve_benchmark_close(
                    market, rec_date, required_symbol=bench_sym, as_of_utc=market.fetched_at_utc, exact_date=True
                )
                bench_sym = b_sym_fb or bench_sym
                bench_entry_date = exact_ed
                bench_entry_px = exact_epx
                bench_entry_basis = "regular_close"
    elif bench_sym:
        if bench_entry_px is None or bench_entry_px <= 0 or (bench_entry_date is not None and bench_entry_date != rec_date):
            _, exact_ed, exact_epx = _resolve_benchmark_close(
                market, rec_date, required_symbol=bench_sym, as_of_utc=market.fetched_at_utc, exact_date=True
            )
            bench_entry_date = exact_ed
            bench_entry_px = exact_epx
        elif bench_entry_date is None:
            # Legacy entry provided benchmark_entry_price without benchmark_entry_date: verify or assume rec_date
            _, exact_ed, exact_epx = _resolve_benchmark_close(
                market, rec_date, required_symbol=bench_sym, as_of_utc=market.fetched_at_utc, exact_date=True
            )
            if exact_ed == rec_date and exact_epx is not None:
                bench_entry_date = exact_ed
                bench_entry_px = exact_epx
            else:
                bench_entry_date = rec_date
    elif entry.get("spy_entry_price") is not None and float(entry["spy_entry_price"]) > 0:
        # Legacy v1 entries recorded SPY; lock required_symbol to "SPY" so ^GSPC can never be substituted
        bench_sym = "SPY"
        bench_entry_px = float(entry["spy_entry_price"])
        bench_entry_date = rec_date
    else:
        bench_sym, bench_entry_date, bench_entry_px = _resolve_benchmark_close(
            market, rec_date, as_of_utc=market.fetched_at_utc, exact_date=True
        )

    bench_entry_date_ok = (
        bool(bench_entry_date and bench_entry_date <= rec_date)
        if is_pre_open_call
        else (bench_entry_date == rec_date)
    )
    if not bench_entry_date_ok or bench_entry_px is None or bench_entry_px <= 0:
        benchmark_missing_dates.append(rec_date)
        bench_entry_date = None
        bench_entry_px = None

    bench_exit_date: str | None = None
    bench_exit_px: float | None = None
    excess_pct: float | None = None
    if bench_sym:
        _, exact_xd, exact_xpx = _resolve_benchmark_close(
            market, eval_date, required_symbol=bench_sym, as_of_utc=market.fetched_at_utc, exact_date=True
        )
        if exact_xd == eval_date and exact_xpx is not None and exact_xpx > 0:
            bench_exit_date = exact_xd
            bench_exit_px = exact_xpx
        else:
            if eval_date not in benchmark_missing_dates:
                benchmark_missing_dates.append(eval_date)

    if (
        bench_sym
        and bench_entry_date is not None
        and bench_entry_date_ok
        and bench_exit_date == eval_date
        and bench_entry_px is not None
        and bench_entry_px > 0
        and bench_exit_px is not None
        and bench_exit_px > 0
    ):
        bench_ret = (bench_exit_px / float(bench_entry_px) - 1.0) * 100.0
        excess_pct = round(ret_pct - bench_ret, 2)

    outcome, default_note = _classify_eval_outcome(
        kind, ret_pct, excess_pct, barrier_hit_type=barrier_hit_type
    )
    note = barrier_note or default_note
    if benchmark_missing_dates:
        miss_txt = ",".join(benchmark_missing_dates)
        if "基准缺日" not in note:
            note = f"{note}（基准缺日 {miss_txt}，超额置空）"

    # Parallel read-only Disciplined Limit Execution track (never alters main track or calibration weights):
    # Only executes when bar 1 opens <= buy_zone_high (fill at open) or pulls back intraday to low <= buy_zone_high
    # (limit fill at buy_zone_high); otherwise records SKIPPED_ABOVE_ZONE (honoring "偏离买区·勿追").
    disc_status: str = "NO_BUY_ZONE"
    disc_entry_px: float | None = None
    disc_exit_px: float | None = None
    disc_ret_pct: float | None = None
    disc_outcome: str | None = None
    raw_bzh = entry.get("buy_zone_high")
    resolved_bzl: float | None = entry.get("buy_zone_low") if isinstance(entry.get("buy_zone_low"), (int, float)) else None
    resolved_bzh: float | None = (
        float(raw_bzh)
        if (isinstance(raw_bzh, (int, float)) and math.isfinite(raw_bzh) and float(raw_bzh) > 0)
        else None
    )
    if kind == "setup_long" and resolved_bzh is None:
        parsed_lo, parsed_hi = _parse_explicit_buy_zone_range(entry.get("entry_zone"))
        if parsed_hi is not None:
            resolved_bzh = parsed_hi
            if resolved_bzl is None:
                resolved_bzl = parsed_lo
    disc_excess_pct: float | None = None
    if kind == "setup_long" and resolved_bzh is not None and resolved_bzh > 0 and window_idx:
        disc_status, disc_entry_px, disc_exit_px, disc_ret_pct, disc_outcome = _simulate_disciplined_limit_track(
            ser,
            window_idx,
            bzh=resolved_bzh,
            stop_px=stop_px,
            tgt_px=tgt_px,
            has_op=has_op,
            has_hl=has_hl,
        )
        if (
            disc_status == "FILLED_IN_ZONE"
            and disc_ret_pct is not None
            and bench_entry_px is not None
            and bench_entry_px > 0
            and bench_exit_px is not None
            and bench_exit_px > 0
        ):
            disc_bench_ret = (bench_exit_px / float(bench_entry_px) - 1.0) * 100.0
            disc_excess_pct = round(disc_ret_pct - disc_bench_ret, 2)

    updated = dict(entry)
    if kind == "setup_long" and horizon_tgt_px is not None:
        updated["horizon_target_price"] = horizon_tgt_px
    if kind == "setup_long" and resolved_bzh is not None and updated.get("buy_zone_high") is None:
        updated["buy_zone_high"] = resolved_bzh
    if kind == "setup_long" and resolved_bzl is not None and updated.get("buy_zone_low") is None:
        updated["buy_zone_low"] = resolved_bzl
    updated.update(
        {
            "status": "graded",
            "rules_version": EVOLUTION_RULES_VERSION,
            "horizon_sessions": EVAL_HORIZON_SESSIONS,
            "holding_sessions": actual_hold_sessions,
            "actual_hold_sessions": actual_hold_sessions,
            "first_hit_date": first_hit_date,
            "barrier_outcome": barrier_outcome,
            "barrier_resolution": _resolve_barrier_resolution_code(barrier_outcome, exit_price_rule),
            "exit_price_rule": exit_price_rule,
            "entry_basis": str(entry.get("entry_basis") or "live_signal"),
            "evaluated_date": eval_date,
            "exit_price": round(exit_px, 4),
            "return_pct": ret_pct,
            "next_open_entry_price": live_next_open_px,
            "next_open_return_pct": live_next_open_ret,
            "disciplined_execution_status": disc_status,
            "disciplined_entry_price": round(disc_entry_px, 4) if disc_entry_px is not None else None,
            "disciplined_exit_price": disc_exit_px,
            "disciplined_return_pct": disc_ret_pct,
            "disciplined_excess_vs_spy_pct": disc_excess_pct,
            "disciplined_outcome": disc_outcome,
            "fixed_horizon_date": fixed_horizon_date,
            "fixed_horizon_close": fixed_horizon_close,
            "fixed_horizon_return_pct": fixed_horizon_return_pct,
            "excess_vs_spy_pct": excess_pct,
            "benchmark_missing_dates": benchmark_missing_dates,
            "benchmark_symbol": bench_sym,
            "benchmark_entry_date": bench_entry_date,
            "benchmark_entry_basis": bench_entry_basis or None,
            "benchmark_entry_price": round(float(bench_entry_px), 4) if bench_entry_px else None,
            "benchmark_exit_date": bench_exit_date,
            "benchmark_exit_price": round(float(bench_exit_px), 4) if bench_exit_px else None,
            "outcome": outcome,
            "recalc_status": "ok",
            "note": note,
        }
    )
    return updated


def _effective_benchmark_trade_date(raw_date: str, bench_series: SymbolSeries | None, as_of_utc: datetime | None) -> str:
    """Map legacy weekend/holiday recorded_date to last completed trading session; keep real trading days exact (H5)."""
    try:
        d_obj = date.fromisoformat(str(raw_date)[:10])
    except ValueError:
        return raw_date
    if is_us_trading_day(d_obj):
        return raw_date
    if bench_series is not None and bench_series.dates:
        prior = [
            d for d, c in zip(bench_series.dates, bench_series.closes)
            if d <= raw_date and c is not None and math.isfinite(c) and c > 0 and _is_bar_completed(d, bench_series, as_of_utc)
        ]
        if prior:
            return prior[-1]
    return raw_date


def _backfill_graded_benchmark(entry: dict[str, Any], market: MarketSnapshot) -> dict[str, Any]:
    """Backfill excess_vs_spy_pct on already-graded entries when benchmark bars arrive or rec_date was weekend."""
    rec_date = str(entry.get("recorded_date") or "")
    eval_date = str(entry.get("evaluated_date") or "")
    ret_pct = entry.get("return_pct")
    if not rec_date or not eval_date or not isinstance(ret_pct, (int, float)):
        return entry
    smap = getattr(market, "series_map", None) or {}
    req_sym = entry.get("benchmark_symbol") or ("SPY" if "SPY" in smap else None)
    b_ser = smap.get(req_sym) if req_sym else None
    eff_rec = _effective_benchmark_trade_date(rec_date, b_ser, market.fetched_at_utc)
    eff_eval = _effective_benchmark_trade_date(eval_date, b_ser, market.fetched_at_utc)
    b_sym, d0, p0 = _resolve_benchmark_close(
        market, eff_rec, required_symbol=req_sym, as_of_utc=market.fetched_at_utc, exact_date=True
    )
    _, d1, p1 = _resolve_benchmark_close(
        market, eff_eval, required_symbol=b_sym or req_sym, as_of_utc=market.fetched_at_utc, exact_date=True
    )
    if not (b_sym and d0 == eff_rec and d1 == eff_eval and p0 and p0 > 0 and p1 and p1 > 0):
        return entry
    excess_pct = round(float(ret_pct) - ((p1 / p0 - 1.0) * 100.0), 2)
    b_out = entry.get("barrier_outcome")
    hit_type: Literal["stop", "target"] | None = (
        "stop" if b_out in ("stop_hit", "both_hit_stop_first") else ("target" if b_out == "target_hit" else None)
    )
    outcome, _ = _classify_eval_outcome(str(entry.get("kind") or "setup_long"), float(ret_pct), excess_pct, barrier_hit_type=hit_type)
    upd = dict(entry)
    upd["benchmark_symbol"] = b_sym
    upd["benchmark_entry_date"] = d0
    upd["benchmark_entry_price"] = round(float(p0), 4)
    upd["benchmark_exit_date"] = d1
    upd["benchmark_exit_price"] = round(float(p1), 4)
    upd["excess_vs_spy_pct"] = excess_pct
    upd["benchmark_missing_dates"] = []
    upd["outcome"] = outcome
    upd["note"] = re.sub(r"（基准缺日[^）]*）", "", str(upd.get("note") or ""))
    return upd


def recalculate_ledger_entries(
    entries: list[dict[str, Any]],
    market: MarketSnapshot,
    *,
    force_all: bool = True,
) -> list[dict[str, Any]]:
    """Grade/re-evaluate ledger entries under v2.3 rules with strict safety guards against reopening settled history.

    - `force_all=False` (production cycle path): grades open calls, auto-backfills legacy graded `setup_long`
      missing `horizon_target_price` via `_needs_v23_horizon_backfill`, and safely preserves un-backfillable
      settled history as `status="graded"` with `recalc_status="unrecalculable"`.
    - `force_all=True` (explicit bulk recalculation): forces re-evaluation of every entry passing the same
      completed-bar and target-input safety guard; un-recalculable graded entries stay `graded` untouched.
    """
    smap = getattr(market, "series_map", None) or {}
    filtered = _filter_ledger_entries(entries)
    recalculated: list[dict[str, Any]] = []
    for raw in filtered:
        item = dict(raw)
        if not force_all:
            recalculated.append(_grade_single_entry(item, market, force_regrade=False))
            continue

        sym = str(item.get("symbol") or "").upper()
        rec_date = str(item.get("recorded_date") or "")
        entry_px = item.get("entry_price")
        ser = smap.get(sym)
        has_signal = bool(
            sym and rec_date and isinstance(entry_px, (int, float)) and math.isfinite(entry_px) and float(entry_px) > 0
        )
        completed = _completed_future_indices(item, ser, market.fetched_at_utc) if has_signal else []
        if item.get("status") == "graded":
            if not has_signal or len(completed) < EVAL_HORIZON_SESSIONS:
                recalculated.append(
                    _mark_unrecalculable_preserve_graded(
                        item,
                        "缺少原始信号要素或标的满3期历史K线，保留原已结算结果不变",
                    )
                )
                continue
            if (
                item.get("kind") == "setup_long"
                and item.get("horizon_target_price") is None
                and not _has_valid_v23_horizon_target_inputs(item)
            ):
                recalculated.append(
                    _mark_unrecalculable_preserve_graded(
                        item,
                        "缺少有效目标位（target_price > entry_price），保留原已结算结果不变",
                    )
                )
                continue
        elif not has_signal or not completed:
            item["recalc_status"] = "unrecalculable"
            item["recalc_note"] = "缺少原始信号要素或标的完整历史行情，保留无法重算标记"
            recalculated.append(item)
            continue

        graded = _grade_single_entry(item, market, force_regrade=True)
        if graded.get("status") == "graded" and graded.get("excess_vs_spy_pct") is None:
            miss = graded.get("benchmark_missing_dates") or []
            miss_txt = f"（缺日 {','.join(miss)}）" if miss else ""
            graded["recalc_note"] = f"已按v{EVOLUTION_RULES_VERSION}重算绝对收益与胜负；缺少日期匹配的同序列基准{miss_txt}，超额收益置空"
        elif graded.get("status") == "open":
            graded["recalc_note"] = f"按v{EVOLUTION_RULES_VERSION}已完成3期规则尚未满期"
        else:
            graded["recalc_note"] = f"已按v{EVOLUTION_RULES_VERSION}规则完整重算"
        recalculated.append(graded)
    return _annotate_mainline_continuation_overlaps(
        enrich_disciplined_limit_backfill(
            enrich_fixed_horizon_returns(recalculated, market),
            market,
        )
    )


def _truncated_series(series: SymbolSeries, end_exclusive: int) -> SymbolSeries:
    """Slice SymbolSeries strictly up to `end_exclusive` bars so zero future data can leak."""
    closes = list(series.closes[:end_exclusive])
    dates = list(series.dates[:end_exclusive])
    last_c = closes[-1]
    r1 = round((last_c / closes[-2] - 1.0) * 100.0, 2) if len(closes) >= 2 and closes[-2] > 0 else 0.0
    r5 = round((last_c / closes[-6] - 1.0) * 100.0, 2) if len(closes) >= 6 and closes[-6] > 0 else 0.0
    r20 = round((last_c / closes[-21] - 1.0) * 100.0, 2) if len(closes) >= 21 and closes[-21] > 0 else 0.0
    q = QuoteItem(
        sym=series.spec.sym,
        name=series.spec.name,
        price=last_c,
        chg=r1,
        r5=r5,
        r20=r20,
        source="causal_replay",
        tsUtc=f"{dates[-1]}T21:00:00Z",
    )
    has_hl = len(series.highs) == len(series.closes) and len(series.lows) == len(series.closes)
    has_op = len(series.opens) == len(series.closes)
    has_vol = len(series.volumes) == len(series.closes)
    hi_slice = list(series.highs[:end_exclusive]) if has_hl else []
    hi_52 = max(hi_slice) if hi_slice else max(closes)
    return SymbolSeries(
        spec=series.spec,
        dates=dates,
        closes=closes,
        quote=q,
        high_52w=hi_52,
        opens=list(series.opens[:end_exclusive]) if has_op else [],
        highs=hi_slice,
        lows=list(series.lows[:end_exclusive]) if has_hl else [],
        volumes=list(series.volumes[:end_exclusive]) if has_vol else [],
    )


def _run_causal_walkforward_replay(
    market: MarketSnapshot,
    *,
    window_days: int = 20,
    horizon: int = EVAL_HORIZON_SESSIONS,
) -> list[dict[str, Any]]:
    """Run strictly bar-t causal non-overlapping 3-day walk-forward checks using unified v2.0 thresholds."""
    smap = getattr(market, "series_map", None) or {}
    bench_sym: str | None = None
    spy: SymbolSeries | None = None
    for cand in ("SPY", "^GSPC"):
        s_cand = smap.get(cand)
        if s_cand is not None and len(s_cand.closes) >= 32:
            bench_sym = cand
            spy = s_cand
            break
    if spy is None or bench_sym is None:
        return []

    spy_by_date = {
        d: float(c)
        for d, c in zip(spy.dates, spy.closes)
        if c is not None and math.isfinite(c) and c > 0 and _is_bar_completed(d, spy, market.fetched_at_utc)
    }
    spy_open_by_date = (
        {
            d: float(o)
            for d, o in zip(spy.dates, spy.opens)
            if o is not None and math.isfinite(o) and o > 0 and _is_bar_completed(d, spy, market.fetched_at_utc)
        }
        if len(spy.opens) == len(spy.dates)
        else {}
    )
    records: list[dict[str, Any]] = []

    for sym in sorted(smap):
        series = smap[sym]
        if sym in _REPLAY_EXCLUDES:
            continue
        if series.spec.region != "US" and sym != "ASML":
            continue
        cat = series.spec.category
        if not (cat.startswith("equity_") or cat.endswith("etf")):
            continue
        if is_crypto_observation_only(sym, cat) or is_cash_like_etf(sym, cat):
            continue

        n_raw = len(series.closes)
        if n_raw < 32 or len(series.dates) != n_raw:
            continue

        # Exclude in-progress intraday bar at the tail (H4)
        valid_end = n_raw
        while valid_end > 0 and not _is_bar_completed(series.dates[valid_end - 1], series, market.fetched_at_utc):
            valid_end -= 1
        if valid_end < 32:
            continue

        start_idx = max(25, valid_end - window_days - horizon)
        end_idx = valid_end - horizon
        if start_idx >= end_idx:
            continue

        for t in range(start_idx, end_idx, horizon):
            rec_date = series.dates[t]
            entry_idx = t + 1
            entry_date = series.dates[entry_idx]
            eval_date = series.dates[t + horizon]
            signal_close = series.closes[t]
            raw_exit_close = series.closes[t + horizon]
            if not (
                signal_close
                and raw_exit_close
                and math.isfinite(signal_close)
                and math.isfinite(raw_exit_close)
                and signal_close > 0
                and raw_exit_close > 0
            ):
                continue

            # Strict Bar N+1 Open causal entry: NEVER use Bar N close (`closes[t]`) as entry price.
            rep_has_op = len(series.opens) == len(series.closes)
            cand_next_open = series.opens[entry_idx] if (rep_has_op and entry_idx < len(series.opens)) else None
            if cand_next_open is not None and math.isfinite(cand_next_open) and cand_next_open > 0:
                entry_px = float(cand_next_open)
                entry_basis = "next_open"
            else:
                fb_close = series.closes[entry_idx]
                if fb_close is None or not math.isfinite(fb_close) or fb_close <= 0:
                    continue
                entry_px = float(fb_close)
                entry_basis = "close_fallback"
            exit_px = float(raw_exit_close)

            sub_ser = _truncated_series(series, t + 1)
            spy_cut = [i for i, d in enumerate(spy.dates) if d <= rec_date]
            sub_spy = _truncated_series(spy, spy_cut[-1] + 1) if len(spy_cut) >= 25 else None
            prof = compute_symbol_quant_profile(sub_ser, bench_series=sub_spy)

            r20_t = sub_ser.quote.r20 if sub_ser.quote else None
            pb_key: str | None = None
            kind: Literal["setup_long", "setup_veto"] = "setup_long"
            stance = ""

            is_bond_hedge = is_bond_hedge_etf(sym, cat)
            if prof.ice_veto:
                pb_key = "ice_veto_guard"
                kind = "setup_veto"
                stance = "量价否决"
            elif is_bond_hedge:
                if prof.above_bbi is True:
                    pb_key = "defensive_hedge"
                    stance = "防御顺势"
            elif prof.liquidity_sweep_bull:
                pb_key = "spring_reversal"
                stance = "Spring扫损"
            elif is_clean_pivot_base(
                prof,
                (1.0 - float(signal_close) / float(sub_ser.high_52w)) * 100.0
                if (sub_ser.high_52w is not None and float(sub_ser.high_52w) > 0)
                else None,
            ):
                pb_key = "vcp_breakout"
                stance = "支点反转" if (prof.resid_ir60 is not None and prof.resid_ir60 < 0.0) else "VCP/支点"
            elif sym in _DEFENSIVE_SYMS and prof.above_bbi is True:
                pb_key = "defensive_hedge"
                stance = "防御顺势"
            elif (
                prof.above_bbi is True
                and prof.bbi_slope_up is not False
                and not prof.fly_overheat
                and not prof.fly_cmf_div
                and not prof.fly_chase_wait
                and (prof.zscore35 is None or prof.zscore35 >= 0.0)
                and not (prof.smc_structure or "").startswith("BEAR_")
                and (prof.overhead_supply_pct is None or prof.overhead_supply_pct <= 45.0)
                and (
                    (prof.resid_ir60 >= 0.60)
                    if prof.resid_ir60 is not None
                    else (prof.macd_state == "bull")
                )
            ):
                pb_key = "leader_momentum"
                stance = "右侧主升"
            elif cat not in _HIGH_RISK_CATS and r20_t is not None and r20_t <= -12.0:
                pb_key = "deep_value_dip"
                stance = "深度回撤抄底"

            if pb_key is None:
                continue

            # v2.2: Strictly causal Bar N+1 Open barrier simulation (never inspects Bar N, never idealizes gaps)
            rep_has_hl = len(series.highs) == len(series.closes) and len(series.lows) == len(series.closes)
            rep_hit_type: Literal["stop", "target"] | None = None
            rep_b_outcome: str = "time_exit"
            rep_exit_rule: str = "horizon_close"
            rep_actual_hold = horizon
            fixed_h_date = eval_date
            fixed_h_ret = round((float(series.closes[t + horizon]) / float(entry_px) - 1.0) * 100.0, 2)
            rep_stop: float | None = None
            rep_full_tgt: float | None = None
            rep_horizon_tgt: float | None = None
            if kind == "setup_long" and rep_has_hl and prof.atr14 and prof.atr14 > 0:
                atr_v = float(prof.atr14)
                plan_atr_mult = 1.75 if (atr_v / float(signal_close)) >= 0.032 else 1.50
                plan_stop = round(
                    float(signal_close)
                    - max(float(signal_close) * 0.032, min(float(signal_close) * 0.105, plan_atr_mult * atr_v)),
                    4,
                )
                # If Bar N+1 gaps down directly below Bar N's stop invalidation before entry, skip untriggered long setup
                # consistently with live pre-market gap-below-stop filtering (never beautify at ideal stop).
                if entry_basis == "next_open" and entry_px <= plan_stop:
                    continue

                rep_atr_mult = 1.75 if (atr_v / float(entry_px)) >= 0.032 else 1.50
                rep_stop = round(
                    float(entry_px) - max(float(entry_px) * 0.032, min(float(entry_px) * 0.105, rep_atr_mult * atr_v)),
                    4,
                )
                rep_full_tgt = round(float(entry_px) + max(float(entry_px) * 0.052, 2.5 * atr_v), 4)
                rep_horizon_tgt = _compute_horizon_target_price(
                    float(entry_px),
                    rep_full_tgt,
                    rep_stop,
                    atr14=atr_v,
                )
                first_check_step = 1 if entry_basis == "next_open" else 2
                for step_i in range(first_check_step, horizon + 1):
                    b_idx = t + step_i
                    b_hi = float(series.highs[b_idx])
                    b_lo = float(series.lows[b_idx])
                    b_cl = float(series.closes[b_idx])
                    b_op = float(series.opens[b_idx]) if (rep_has_op and series.opens[b_idx] is not None) else None
                    ht, bo, fpx, frule, _ = _simulate_barrier_exit_on_bar(
                        entry_px=float(entry_px),
                        stop_px=rep_stop,
                        tgt_px=rep_horizon_tgt or rep_full_tgt,
                        bar_open=b_op,
                        bar_high=b_hi,
                        bar_low=b_lo,
                        bar_close=b_cl,
                        has_hl=True,
                    )
                    if ht is not None and bo is not None and fpx is not None:
                        rep_hit_type = ht
                        rep_b_outcome = bo
                        rep_exit_rule = frule
                        rep_actual_hold = step_i
                        exit_px = fpx
                        eval_date = series.dates[b_idx]
                        break

            rep_barrier_resolution = _resolve_barrier_resolution_code(rep_b_outcome, rep_exit_rule)
            ret_pct = round((exit_px / entry_px - 1.0) * 100.0, 2)
            # Align benchmark entry to Bar N+1 Open when entry_basis=='next_open' (or Bar N+1 Close on fallback)
            s0 = (
                spy_open_by_date.get(entry_date)
                if entry_basis == "next_open" and entry_date in spy_open_by_date
                else spy_by_date.get(entry_date)
            )
            s1 = spy_by_date.get(eval_date)
            excess = round(ret_pct - ((s1 / s0 - 1.0) * 100.0), 2) if (s0 and s1 and s0 > 0) else None
            bench_missing = [d for d, v in ((entry_date, s0), (eval_date, s1)) if not (v and v > 0)]

            next_open_px: float | None = round(entry_px, 4) if entry_basis == "next_open" else None
            next_open_ret: float | None = ret_pct if entry_basis == "next_open" else None
            next_open_excess: float | None = excess if entry_basis == "next_open" else None

            outcome, _ = _classify_eval_outcome(kind, ret_pct, excess, barrier_hit_type=rep_hit_type)
            entry_tag = "次日开盘" if entry_basis == "next_open" else "次日收盘回退"
            if rep_hit_type == "target":
                rep_basis_note = f"因果回放({entry_tag}→第{rep_actual_hold}日触达止盈) {ret_pct:+.2f}%"
            elif rep_hit_type == "stop":
                amb_tag = " [STOP_FIRST_AMBIGUOUS_BAR]" if rep_barrier_resolution == "STOP_FIRST_AMBIGUOUS_BAR" else ""
                rep_basis_note = f"因果回放({entry_tag}→第{rep_actual_hold}日触达止损{amb_tag}) {ret_pct:+.2f}%"
            else:
                rep_basis_note = f"3日因果回放({entry_tag}→t+3收) {ret_pct:+.2f}%"

            records.append(
                {
                    "recorded_date": rec_date,
                    "entry_date": entry_date,
                    "entry_basis": entry_basis,
                    "signal_close_price": round(float(signal_close), 4),
                    "evaluated_date": eval_date,
                    "holding_sessions": horizon,
                    "actual_hold_sessions": rep_actual_hold,
                    "barrier_outcome": rep_b_outcome,
                    "barrier_resolution": rep_barrier_resolution,
                    "exit_price_rule": rep_exit_rule,
                    "fixed_horizon_date": fixed_h_date,
                    "fixed_horizon_return_pct": fixed_h_ret,
                    "kind": kind,
                    "playbook_key": pb_key,
                    "symbol": sym,
                    "label": f"{series.spec.name} ({stance})",
                    "stance": stance,
                    "entry_price": round(float(entry_px), 4),
                    "exit_price": round(float(exit_px), 4),
                    "stop_price": rep_stop,
                    "target_price": rep_full_tgt,
                    "horizon_target_price": rep_horizon_tgt,
                    "return_pct": ret_pct,
                    "next_open_entry_price": next_open_px,
                    "next_open_return_pct": next_open_ret,
                    "next_open_excess_pct": next_open_excess,
                    "excess_vs_spy_pct": excess,
                    "benchmark_missing_dates": bench_missing,
                    "benchmark_symbol": bench_sym if excess is not None else None,
                    "outcome": outcome,
                    "source_mode": "causal_replay",
                    "rules_version": EVOLUTION_RULES_VERSION,
                    "note": (
                        rep_basis_note
                        + (f" (超额 {excess:+.2f}pp/{bench_sym})" if excess is not None else " (基准缺失)")
                    ),
                }
            )
    return records


def _build_cohort_stats(
    label: str,
    entries: list[dict[str, Any]],
    *,
    holding_sessions: int = EVAL_HORIZON_SESSIONS,
) -> EvolutionCohortStats:
    wins = sum(1 for e in entries if e.get("outcome") == "WIN")
    losses = sum(1 for e in entries if e.get("outcome") == "LOSS")
    neutral = sum(1 for e in entries if e.get("outcome") == "NEUTRAL")
    decided = wins + losses
    wr = round(100.0 * wins / decided, 1) if decided > 0 else None
    rets = [float(e["return_pct"]) for e in entries if e.get("return_pct") is not None]
    avg_ret = round(sum(rets) / len(rets), 2) if rets else None
    exs = [float(e["excess_vs_spy_pct"]) for e in entries if e.get("excess_vs_spy_pct") is not None]
    avg_ex = round(sum(exs) / len(exs), 2) if exs else None
    next_opens = [float(e["next_open_return_pct"]) for e in entries if e.get("next_open_return_pct") is not None]
    avg_next_open = round(sum(next_opens) / len(next_opens), 2) if next_opens else None
    return EvolutionCohortStats(
        label=label,
        holding_sessions=holding_sessions,
        total=len(entries),
        wins=wins,
        losses=losses,
        neutral=neutral,
        decided=decided,
        win_rate_pct=wr,
        avg_return_pct=avg_ret,
        avg_excess_pct=avg_ex,
        benchmark_matched_samples=len(exs),
        avg_next_open_return_pct=avg_next_open,
        next_open_samples=len(next_opens),
    )


def _is_primary_scored(entry: dict[str, Any]) -> bool:
    return str(entry.get("scoring_role") or "primary_first_call") not in (
        "intraday_revision",
        "continuation_overlap",
    )


def _is_allocated_ab_setup(entry: dict[str, Any]) -> bool:
    if entry.get("kind") != "setup_long":
        return False
    pos = entry.get("position_pct")
    if pos is None or float(pos) <= 0:
        return False
    tier = entry.get("conviction_tier")
    return tier in ("A", "B")


def _is_conviction_ab_live(entry: dict[str, Any]) -> bool:
    """Strictly check whether a live entry belongs to A/B conviction setups (excludes non-selected mainlines) (M7)."""
    if entry.get("kind") != "setup_long":
        return False
    tier = entry.get("conviction_tier")
    if tier is not None:
        return tier in ("A", "B")
    return True


def _recent_sort_key(raw: dict[str, Any]) -> tuple[str, str, str, str, str]:
    """Deterministic global sort key: newest evaluated_date first, then recorded_date, then symbol/playbook (L5)."""
    eval_d = str(raw.get("evaluated_date") or "")
    rec_d = str(raw.get("recorded_date") or "")
    sym = str(raw.get("symbol") or "")
    pb = str(raw.get("playbook_key") or "")
    cid = str(raw.get("call_id") or raw.get("kind") or "")
    return (eval_d, rec_d, sym, pb, cid)


def _sort_recent_entries(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Primary: evaluated_date DESC, recorded_date DESC; tie-breakers: symbol ASC, playbook ASC, call_id ASC
    return sorted(
        items,
        key=lambda r: (
            str(r.get("symbol") or ""),
            str(r.get("playbook_key") or ""),
            str(r.get("call_id") or r.get("kind") or ""),
        ),
    )


def _sort_recent_desc(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Python sort is Timsort (stable): sort ASC on tie-breakers first, then DESC on (evaluated_date, recorded_date).
    base = _sort_recent_entries(items)
    return sorted(
        base,
        key=lambda r: (str(r.get("evaluated_date") or ""), str(r.get("recorded_date") or "")),
        reverse=True,
    )


def _compute_calibrations_and_summary(
    *,
    now_utc: datetime,
    live_entries: list[dict[str, Any]],
    replay_entries: list[dict[str, Any]],
    publish_batch_id: str = "",
) -> tuple[EvolutionSummary, dict[str, int]]:
    """Aggregate live + causal-replay performance with strict cohort separation & zero pseudo-excess (v2.1)."""
    cn_ts = now_utc.astimezone(TZ_CN).strftime("%Y-%m-%d %H:%M UTC+8")
    # Never truncate durable ledger for scoring/reconciliation; denominators must stay invariant to refresh count
    durable_live = _filter_ledger_entries(live_entries)
    ledger_sha = canonical_ledger_sha256(durable_live)

    overlap_indices = _detect_mainline_overlap_indices(durable_live)
    primary_live = [
        e for idx, e in enumerate(durable_live) if _is_primary_scored(e) and idx not in overlap_indices
    ]
    live_graded = [e for e in primary_live if e.get("status") == "graded"]
    live_pending = sum(1 for e in primary_live if e.get("status") == "open")
    display_live_graded: list[dict[str, Any]] = []
    for idx, e in enumerate(durable_live):
        if e.get("status") != "graded":
            continue
        role = str(e.get("scoring_role") or "primary_first_call")
        if role == "intraday_revision":
            continue
        if idx in overlap_indices and role != "continuation_overlap":
            display_live_graded.append({**e, "scoring_role": "continuation_overlap"})
        else:
            display_live_graded.append(e)

    live_long_graded = [e for e in live_graded if e.get("kind") in ("mainline", "setup_long")]
    live_setup_only = [e for e in live_graded if e.get("kind") == "setup_long"]
    live_mainline_only = [e for e in live_graded if e.get("kind") == "mainline"]
    live_allocated_graded = [e for e in live_graded if _is_allocated_ab_setup(e)]
    replay_long_entries = [e for e in replay_entries if e.get("kind") != "setup_veto"]

    live_published_stats = _build_cohort_stats("实盘发布信号", live_long_graded)
    live_setup_stats = _build_cohort_stats("实盘个股剧本", live_setup_only)
    live_mainline_stats = _build_cohort_stats("实盘主线锚点", live_mainline_only)
    live_allocated_stats = _build_cohort_stats("实盘非零建议仓位", live_allocated_graded)
    skipped_above_zone_count = sum(
        1 for e in live_setup_only if e.get("disciplined_execution_status") == "SKIPPED_ABOVE_ZONE"
    )
    def _resolve_disc_excess(e: dict[str, Any]) -> float | None:
        raw_dx = e.get("disciplined_excess_vs_spy_pct")
        if isinstance(raw_dx, (int, float)) and math.isfinite(raw_dx):
            return round(float(raw_dx), 2)
        d_ret = e.get("disciplined_return_pct")
        if not (isinstance(d_ret, (int, float)) and math.isfinite(d_ret)):
            return None
        b0 = e.get("benchmark_entry_price")
        b1 = e.get("benchmark_exit_price")
        if isinstance(b0, (int, float)) and isinstance(b1, (int, float)) and float(b0) > 0 and float(b1) > 0:
            return round(float(d_ret) - ((float(b1) / float(b0) - 1.0) * 100.0), 2)
        m_ret = e.get("return_pct")
        m_ex = e.get("excess_vs_spy_pct")
        if isinstance(m_ret, (int, float)) and isinstance(m_ex, (int, float)):
            return round(float(d_ret) - (float(m_ret) - float(m_ex)), 2)
        return None

    disc_filled_entries = [
        {
            **e,
            "outcome": e["disciplined_outcome"],
            "return_pct": e["disciplined_return_pct"],
            "excess_vs_spy_pct": _resolve_disc_excess(e),
            "next_open_return_pct": None,
        }
        for e in live_setup_only
        if e.get("disciplined_execution_status") == "FILLED_IN_ZONE"
        and e.get("disciplined_outcome") is not None
        and e.get("disciplined_return_pct") is not None
    ]
    live_disciplined_limit = _build_cohort_stats("实盘纪律限价买区", disc_filled_entries)
    replay_backtest_stats = _build_cohort_stats("历史因果模拟", replay_long_entries)
    live_win_rate = live_published_stats.win_rate_pct

    # P1-4: Align playbook calibration weighting strictly with BLENDED_RULE_NOTE:
    # - Long playbooks accept ONLY A/B conviction setups (excluding non-selected mainlines & 0% non-allocated setups).
    # - ice_veto_guard accepts live setup_veto entries.
    def _eligible_for_playbook_calibration(entry: dict[str, Any]) -> bool:
        if entry.get("kind") == "setup_veto":
            return True
        if not _is_conviction_ab_live(entry):
            return False
        pos = entry.get("position_pct")
        if pos is not None and float(pos) <= 0:
            return False
        return True

    all_samples: list[tuple[dict[str, Any], float, bool]] = [
        *((e, 2.0, True) for e in live_graded if _eligible_for_playbook_calibration(e)),
        *((e, 1.0, False) for e in replay_entries),
    ]

    calibrations: list[PlaybookCalibration] = []
    cal_map: dict[str, int] = {}

    for pb_key, pb_label in PLAYBOOK_META:
        bucket_tagged = [(e, w, is_live) for e, w, is_live in all_samples if e.get("playbook_key") == pb_key]
        bucket = [(e, w) for e, w, _ in bucket_tagged]
        n_live_pb = sum(1 for _, _, is_live in bucket_tagged if is_live)
        n_replay_pb = sum(1 for _, _, is_live in bucket_tagged if not is_live)
        n_raw = len(bucket)
        if n_raw == 0:
            calibrations.append(
                PlaybookCalibration(
                    key=pb_key,
                    label=pb_label,
                    samples=0,
                    live_samples=0,
                    replay_samples=0,
                    win_rate_pct=None,
                    avg_return_pct=None,
                    avg_excess_pct=None,
                    benchmark_matched_samples=0,
                    score_adj=0,
                    sample_gated=True,
                    effective_weight=0.0,
                    status_note="样本积累中（样本门控，保持基准权重）",
                )
            )
            cal_map[pb_key] = 0
            continue

        if pb_key == "ice_veto_guard":
            saved_w = sum(w for e, w in bucket if e.get("outcome") == "VETO_SAVED")
            missed_w = sum(w for e, w in bucket if e.get("outcome") == "VETO_MISSED")
            tot_w = saved_w + missed_w
            save_rate = (
                round(100.0 * saved_w / tot_w, 1)
                if tot_w > 0
                else round(100.0 * sum(1 for e, _ in bucket if (e.get("return_pct") or 0) <= 0) / n_raw, 1)
            )
            avg_ret = round(
                sum(float(e.get("return_pct") or 0.0) * w for e, w in bucket) / sum(w for _, w in bucket), 2
            )
            veto_ex_vals = [
                (-float(e["excess_vs_spy_pct"]), w)
                for e, w in bucket
                if e.get("excess_vs_spy_pct") is not None
            ]
            veto_avg_ex = (
                round(sum(v * w for v, w in veto_ex_vals) / sum(w for _, w in veto_ex_vals), 2)
                if veto_ex_vals
                else None
            )
            veto_gated = n_raw < MIN_CALIBRATION_SAMPLES
            veto_eff_w = 0.0 if veto_gated else round(min(1.0, n_raw / float(FULL_CALIBRATION_SAMPLES)), 4)
            if avg_ret <= 0:
                ret_clause = f"否决后标的平均 {avg_ret:+.2f}%（均规避回撤 {abs(avg_ret):.2f}%）"
            else:
                ex_clause = (
                    f"，相对基准仍规避跑输 +{veto_avg_ex:.2f}pp"
                    if (veto_avg_ex is not None and veto_avg_ex > 0)
                    else (f"，期间跑赢基准 {abs(veto_avg_ex):.2f}pp" if veto_avg_ex is not None else "")
                )
                ret_clause = f"否决后标的绝对均值 {avg_ret:+.2f}%（防守踏空 {avg_ret:.2f}%{ex_clause}）"
            note = (
                f"成功排雷率 {save_rate:.0f}%（实盘N={n_live_pb}/回放N={n_replay_pb}）· "
                f"{ret_clause}（维持一票否决硬门控）"
            )
            calibrations.append(
                PlaybookCalibration(
                    key=pb_key,
                    label=pb_label,
                    samples=n_raw,
                    live_samples=n_live_pb,
                    replay_samples=n_replay_pb,
                    win_rate_pct=save_rate,
                    avg_return_pct=avg_ret,
                    avg_excess_pct=veto_avg_ex,
                    benchmark_matched_samples=len(veto_ex_vals),
                    score_adj=0,
                    sample_gated=veto_gated,
                    effective_weight=veto_eff_w,
                    status_note=note,
                )
            )
            cal_map[pb_key] = 0
        else:
            win_w = sum(w for e, w in bucket if e.get("outcome") == "WIN")
            loss_w = sum(w for e, w in bucket if e.get("outcome") == "LOSS")
            dec_w = win_w + loss_w
            win_rate = round(100.0 * win_w / dec_w, 1) if dec_w > 0 else 50.0
            avg_ret = round(
                sum(float(e.get("return_pct") or 0.0) * w for e, w in bucket) / sum(w for _, w in bucket), 2
            )
            # H5: NEVER fall back to absolute return when benchmark excess is missing!
            ex_vals = [
                (float(e["excess_vs_spy_pct"]), w)
                for e, w in bucket
                if e.get("excess_vs_spy_pct") is not None
            ]
            avg_ex = (
                round(sum(v * w for v, w in ex_vals) / sum(w for _, w in ex_vals), 2)
                if ex_vals
                else None
            )

            # Phase 3 Sample Gate & Linear Shrinkage:
            # - N < 5: sample_gated=True, effective_weight=0.0, score_adj=0 (blocks 2-4 trade noise)
            # - 5 <= N < 15: linear shrinkage effective_weight = N / 15.0
            # - N >= 15: full effective_weight = 1.0 releasing full [-8, +8] adjustment range
            excess_edge = max(-4.0, min(4.0, avg_ex)) * 1.15 if avg_ex is not None else 0.0
            raw_edge = ((win_rate / 100.0) - 0.50) * 11.0 + excess_edge
            raw_clamped_adj = max(-8.0, min(8.0, raw_edge))

            live_wins_pb = sum(1 for e, _, is_live in bucket_tagged if is_live and e.get("outcome") == "WIN")
            live_losses_pb = sum(1 for e, _, is_live in bucket_tagged if is_live and e.get("outcome") == "LOSS")
            live_capped_note = ""
            live_guard_note = ""

            if n_raw < MIN_CALIBRATION_SAMPLES:
                sample_gated = True
                effective_weight = 0.0
                adj = 0
            else:
                sample_gated = False
                effective_weight = round(min(1.0, n_raw / float(FULL_CALIBRATION_SAMPLES)), 4)
                base_adj = max(-8.0, min(8.0, raw_clamped_adj * effective_weight))
                adj = int(round(base_adj))
                if n_live_pb >= 2 and live_losses_pb > live_wins_pb and adj > 0:
                    adj = 0
                    live_capped_note = "（实盘净亏压制正加分）"
                # v2.3: Live sample hard gate prevents replay samples from drowning sparse live evidence.
                if n_live_pb < MIN_LIVE_CALIBRATION_SAMPLES:
                    if adj > 1:
                        adj = 1
                    elif adj < 0:
                        live_shrink = min(1.0, n_live_pb / float(MIN_LIVE_CALIBRATION_SAMPLES))
                        adj = int(round(base_adj * live_shrink))
                    live_guard_note = f"（实盘样本保护: 实盘N={n_live_pb}<{MIN_LIVE_CALIBRATION_SAMPLES}）"
            cal_map[pb_key] = adj

            bench_clause = "（缺基准，超额项按0计）" if avg_ex is None else ""
            cohort_clause = f"[实盘N={n_live_pb}/回放N={n_replay_pb}]"
            if sample_gated:
                status_note = f"小样本门控{cohort_clause}（N={n_raw}<{MIN_CALIBRATION_SAMPLES}，保持基准权重0分）{bench_clause}"
            elif adj >= 2:
                shrink_clause = f"·收缩权重{effective_weight:.0%}" if effective_weight < 1.0 else ""
                status_note = f"近期正反馈验证{cohort_clause}{shrink_clause}，信任度自动 +{adj} 分{live_guard_note}{bench_clause}"
            elif adj <= -2:
                shrink_clause = f"·收缩权重{effective_weight:.0%}" if effective_weight < 1.0 else ""
                status_note = f"近期逆风失效偏多{cohort_clause}{shrink_clause}，信任度自动 {adj} 分降权{live_guard_note}{bench_clause}"
            else:
                status_note = f"表现中性{cohort_clause}，维持标准权重{live_capped_note}{live_guard_note}{bench_clause}"

            calibrations.append(
                PlaybookCalibration(
                    key=pb_key,
                    label=pb_label,
                    samples=n_raw,
                    live_samples=n_live_pb,
                    replay_samples=n_replay_pb,
                    win_rate_pct=win_rate,
                    avg_return_pct=avg_ret,
                    avg_excess_pct=avg_ex,
                    benchmark_matched_samples=len(ex_vals),
                    score_adj=adj,
                    sample_gated=sample_gated,
                    effective_weight=effective_weight,
                    status_note=status_note,
                )
            )

    # M7: Blended A/B long stats verify conviction_tier & exclude non-selected mainlines, while allowing A/B deep_value_dip
    ab_bucket: list[tuple[dict[str, Any], float]] = [
        *((e, 2.0) for e in live_graded if _is_conviction_ab_live(e)),
        *((e, 1.0) for e in replay_long_entries),
    ]
    ab_win_w = sum(w for e, w in ab_bucket if e.get("outcome") == "WIN")
    ab_loss_w = sum(w for e, w in ab_bucket if e.get("outcome") == "LOSS")
    ab_wr = round(100.0 * ab_win_w / (ab_win_w + ab_loss_w), 1) if (ab_win_w + ab_loss_w) > 0 else None
    ab_ex_vals = [
        (float(e["excess_vs_spy_pct"]), w)
        for e, w in ab_bucket
        if e.get("excess_vs_spy_pct") is not None
    ]
    ab_avg_ex = (
        round(sum(v * w for v, w in ab_ex_vals) / sum(w for _, w in ab_ex_vals), 2)
        if ab_ex_vals
        else None
    )

    veto_cal = next((c for c in calibrations if c.key == "ice_veto_guard"), None)
    veto_save_rate = veto_cal.win_rate_pct if veto_cal else None
    veto_avoided = (
        round(-float(veto_cal.avg_return_pct), 2)
        if (veto_cal and veto_cal.avg_return_pct is not None)
        else None
    )

    long_cals = [c for c in calibrations if c.key != "ice_veto_guard" and c.samples >= 2 and c.win_rate_pct is not None]
    long_cals_sorted = sorted(
        long_cals,
        key=lambda c: (
            c.score_adj,
            c.avg_excess_pct if c.avg_excess_pct is not None else -999.0,
            c.win_rate_pct or 0.0,
            c.samples,
        ),
        reverse=True,
    )

    adaptive_rules: list[str] = []
    if long_cals_sorted and long_cals_sorted[0].score_adj >= 1:
        top_c = long_cals_sorted[0]
        ex_str = f"3日超额 {top_c.avg_excess_pct:+.2f}pp" if top_c.avg_excess_pct is not None else "基准缺失"
        adaptive_rules.append(
            f"顺风加权战法：「{top_c.label}」近阶段胜率 {top_c.win_rate_pct:.0f}%（{ex_str}，样本 {top_c.samples}），信任度引擎自动 {top_c.score_adj:+d} 分。"
        )
    if long_cals_sorted and long_cals_sorted[-1].score_adj <= -1:
        bot_c = long_cals_sorted[-1]
        caution_hint = _ARCHETYPE_CAUTION_HINTS.get(bot_c.key, "收紧入场确认与风控门槛")
        ex_str = f"3日超额 {bot_c.avg_excess_pct:+.2f}pp" if bot_c.avg_excess_pct is not None else "基准缺失"
        adaptive_rules.append(
            f"逆风降权警示：「{bot_c.label}」近阶段胜率仅 {bot_c.win_rate_pct:.0f}%（{ex_str}），系统自动 {bot_c.score_adj:+d} 分，{caution_hint}。"
        )
    if veto_cal and veto_cal.samples >= 2 and veto_save_rate is not None:
        adaptive_rules.append(
            f"量价排雷实证：量价否决门触发样本 {veto_cal.samples} 次，排雷有效率 {veto_save_rate:.0f}%，持续锁定一票否决硬约束。"
        )

    live_graded_sorted = _sort_recent_desc(live_graded)
    display_live_graded_sorted = _sort_recent_desc(display_live_graded)
    replay_sorted = _sort_recent_desc(replay_entries)

    live_losses_recent = [e for e in live_graded_sorted if e.get("outcome") in ("LOSS", "VETO_MISSED")]
    if live_losses_recent:
        err = live_losses_recent[0]
        stance_txt = str(err.get("stance") or "观察")
        if err.get("outcome") == "VETO_MISSED":
            adaptive_rules.append(
                f"实盘踏空复盘：{err['recorded_date']} {err['symbol']}（{stance_txt}）后续结算 {err['return_pct']:+.2f}%（{err.get('note', '')}），高波标的触发否决后若放量收复 BBI 可重新纳入观察。"
            )
        else:
            adaptive_rules.append(
                f"实盘错题纠偏：{err['recorded_date']} {err['symbol']}（{stance_txt}）结算 {err['return_pct']:+.2f}%（{err.get('note', '')}），同类形态收紧量价与结构确认门槛。"
            )
    elif live_graded_sorted:
        ok_item = live_graded_sorted[0]
        stance_txt = str(ok_item.get("stance") or "观察")
        adaptive_rules.append(
            f"实盘兑现复核：{ok_item['recorded_date']} {ok_item['symbol']}（{stance_txt}）结算 {ok_item['return_pct']:+.2f}%（{ok_item.get('note', '')}）。"
        )

    if not adaptive_rules:
        adaptive_rules.append("预测账本已启动持续追踪，随每日收盘自动迭代战法因子加减分与错题约束。")

    # L5: Global deterministic settlement-date sort (independent of symbol iteration order)
    recent_items: list[GradedCallItem] = []
    for raw in display_live_graded_sorted[:8] + replay_sorted[:8]:
        if len(recent_items) >= 10:
            break
        try:
            recent_items.append(
                GradedCallItem(
                    call_id=str(raw["call_id"]) if raw.get("call_id") else None,
                    recorded_date=str(raw["recorded_date"]),
                    evaluated_date=str(raw["evaluated_date"]),
                    holding_sessions=(
                        int(raw["actual_hold_sessions"])
                        if raw.get("actual_hold_sessions") is not None
                        else (int(raw["holding_sessions"]) if raw.get("holding_sessions") is not None else None)
                    ),
                    first_hit_date=raw.get("first_hit_date"),
                    barrier_outcome=raw.get("barrier_outcome"),
                    barrier_resolution=str(raw.get("barrier_resolution") or ""),
                    exit_price_rule=str(raw.get("exit_price_rule") or ""),
                    entry_basis=str(raw.get("entry_basis") or ""),
                    entry_date=raw.get("entry_date"),
                    fixed_horizon_date=raw.get("fixed_horizon_date"),
                    fixed_horizon_return_pct=raw.get("fixed_horizon_return_pct"),
                    benchmark_missing_dates=list(raw.get("benchmark_missing_dates") or []),
                    next_open_return_pct=raw.get("next_open_return_pct"),
                    kind=raw["kind"],
                    symbol=str(raw["symbol"]),
                    label=str(raw.get("label") or raw["symbol"]),
                    stance=str(raw.get("stance") or "观察"),
                    entry_price=float(raw["entry_price"]),
                    exit_price=float(raw["exit_price"]),
                    horizon_target_price=raw.get("horizon_target_price"),
                    return_pct=float(raw["return_pct"]),
                    excess_vs_spy_pct=raw.get("excess_vs_spy_pct"),
                    benchmark_symbol=raw.get("benchmark_symbol"),
                    position_pct=raw.get("position_pct"),
                    conviction_tier=raw.get("conviction_tier"),
                    signal_version=int(raw.get("signal_version") or 1),
                    scoring_role=raw.get("scoring_role") or "primary_first_call",
                    recalc_status=raw.get("recalc_status") or "ok",
                    outcome=raw["outcome"],
                    source_mode=raw.get("source_mode", "live_ledger"),
                    note=str(raw.get("note") or ""),
                )
            )
        except Exception:
            continue

    pub_frac = f"{live_published_stats.wins}/{live_published_stats.decided}"
    alloc_frac = f"{live_allocated_stats.wins}/{live_allocated_stats.decided}"
    rep_frac = f"{replay_backtest_stats.wins}/{replay_backtest_stats.decided}"
    live_part = (
        f"实盘已结 {len(live_graded)} 条（多头 {pub_frac} / 非零仓位 {alloc_frac}，在途 {live_pending}）"
        if (live_graded or live_pending)
        else "实盘账本建档首轮"
    )
    wr_part = f" · 混合A/B胜率 {ab_wr:.0f}%" if ab_wr is not None else ""
    veto_part = f" · 排雷率 {veto_save_rate:.0f}%" if veto_save_rate is not None else ""
    next_open_part = (
        f" · 次日开盘均值 {replay_backtest_stats.avg_next_open_return_pct:+.2f}%(N={replay_backtest_stats.next_open_samples})"
        if replay_backtest_stats.avg_next_open_return_pct is not None
        else ""
    )
    headline_summary = (
        f"[规则v{EVOLUTION_RULES_VERSION}] {live_part} · 历史3日回放 {rep_frac}(N={len(replay_entries)}){next_open_part}{wr_part}{veto_part}"
    )

    replay_exec_note = (
        f"历史回放(N={len(replay_entries)})与实盘已结算(N={len(live_graded)})分列统计；"
        "主口径严格按Bar N+1 Open次日开盘价因果入场（禁Bar N收盘偷看），"
        + (
            f"次日开盘可执行入场均值 {replay_backtest_stats.avg_next_open_return_pct:+.2f}%（样本 {replay_backtest_stats.next_open_samples}）。"
            if replay_backtest_stats.avg_next_open_return_pct is not None
            else "当前行情缺次日开盘价，已回退次日收盘入场。"
        )
    )

    summary = EvolutionSummary(
        rules_version=EVOLUTION_RULES_VERSION,
        scoring_basis=SCORING_BASIS,
        publish_batch_id=publish_batch_id,
        ledger_sha256=ledger_sha,
        ledger_entry_count=len(durable_live),
        reconciliation_status="matched",
        reconciliation_note=f"同批对账一致(batch={publish_batch_id or 'in-memory'}, sha256={ledger_sha[:12]})",
        replay_execution_note=replay_exec_note,
        updated_at=cn_ts,
        live_total_graded=len(live_graded),
        live_pending_calls=live_pending,
        live_win_rate_pct=live_win_rate,
        replay_window_days=20,
        replay_samples=len(replay_entries),
        live_published_stats=live_published_stats,
        live_setup_stats=live_setup_stats,
        live_mainline_stats=live_mainline_stats,
        live_allocated_stats=live_allocated_stats,
        live_disciplined_limit=live_disciplined_limit,
        skipped_above_zone_count=skipped_above_zone_count,
        replay_backtest_stats=replay_backtest_stats,
        conviction_ab_win_rate_pct=ab_wr,
        conviction_ab_avg_excess_pct=ab_avg_ex,
        blended_rule_note=BLENDED_RULE_NOTE,
        veto_save_rate_pct=veto_save_rate,
        veto_avg_avoided_loss_pct=veto_avoided,
        calibrations=calibrations,
        recent_graded=recent_items,
        adaptive_rules=adaptive_rules[:6],
        headline_summary=headline_summary,
    )
    return summary, cal_map


def reconcile_state_and_ledger(
    state: StateResponse | dict[str, Any],
    ledger_raw: dict[str, Any] | list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Deterministically reconcile state.evolution summary counts & hashes against evolution_ledger.json."""
    st_dict = state.model_dump(mode="json") if isinstance(state, StateResponse) else dict(state)
    evo = st_dict.get("evolution") or {}
    if isinstance(ledger_raw, dict):
        entries = list(ledger_raw.get("entries") or [])
        ledger_batch = str(ledger_raw.get("publish_batch_id") or "")
        ledger_rules = str(ledger_raw.get("rules_version") or "")
        recorded_sha = str(ledger_raw.get("ledger_sha256") or "")
    elif isinstance(ledger_raw, list):
        entries = list(ledger_raw)
        ledger_batch = ""
        ledger_rules = ""
        recorded_sha = ""
    else:
        entries = []
        ledger_batch = ""
        ledger_rules = ""
        recorded_sha = ""

    filtered_entries = _filter_ledger_entries(entries)
    computed_sha = canonical_ledger_sha256(filtered_entries)
    overlap_indices = _detect_mainline_overlap_indices(filtered_entries)
    primary = [
        e for idx, e in enumerate(filtered_entries) if _is_primary_scored(e) and idx not in overlap_indices
    ]
    graded_entries = [e for e in primary if e.get("status") == "graded"]
    open_entries = [e for e in primary if e.get("status") == "open"]
    long_graded = [e for e in graded_entries if e.get("kind") in ("mainline", "setup_long")]
    pub_stats = _build_cohort_stats("实盘发布信号", long_graded)

    state_batch = str(evo.get("publish_batch_id") or "")
    state_rules = str(evo.get("rules_version") or "")
    state_sha = str(evo.get("ledger_sha256") or "")
    state_graded = evo.get("live_total_graded")
    state_pending = evo.get("live_pending_calls")
    state_wr = evo.get("live_win_rate_pct")

    issues: list[str] = []
    if state_graded != len(graded_entries):
        issues.append(f"live_total_graded mismatch: state={state_graded}, ledger={len(graded_entries)}")
    if state_pending != len(open_entries):
        issues.append(f"live_pending_calls mismatch: state={state_pending}, ledger={len(open_entries)}")
    if state_wr != pub_stats.win_rate_pct:
        issues.append(f"live_win_rate_pct mismatch: state={state_wr}, ledger={pub_stats.win_rate_pct}")
    if state_batch and ledger_batch and state_batch != ledger_batch:
        issues.append(f"publish_batch_id mismatch: state={state_batch}, ledger={ledger_batch}")
    if not state_batch or not ledger_batch:
        issues.append("missing publish_batch_id on state or ledger")
    if state_rules and ledger_rules and state_rules != ledger_rules:
        issues.append(f"rules_version mismatch: state={state_rules}, ledger={ledger_rules}")
    if state_sha and state_sha != computed_sha:
        issues.append(f"state ledger_sha256 mismatch: state={state_sha[:12]}, computed={computed_sha[:12]}")
    if recorded_sha and recorded_sha != computed_sha:
        issues.append(f"ledger recorded_sha256 mismatch: recorded={recorded_sha[:12]}, computed={computed_sha[:12]}")

    # Surface concrete call_ids for any recent_graded live items missing from ledger or vice versa
    ledger_ids = {
        str(e.get("call_id") or _signal_key_for_entry(e))
        for e in filtered_entries
        if str(e.get("scoring_role") or "primary_first_call") != "intraday_revision"
    }
    graded_ids = [str(e.get("call_id") or _signal_key_for_entry(e)) for e in graded_entries]
    open_ids = [str(e.get("call_id") or _signal_key_for_entry(e)) for e in open_entries]
    state_recent_live_ids = [
        str(r.get("call_id") or f"{r.get('recorded_date')}:{r.get('kind')}:{r.get('symbol')}")
        for r in (evo.get("recent_graded") or [])
        if r.get("source_mode", "live_ledger") == "live_ledger"
    ]
    missing_in_ledger = [cid for cid in state_recent_live_ids if cid not in ledger_ids]

    matched = len(issues) == 0 and len(missing_in_ledger) == 0
    return {
        "matched": matched,
        "status": "matched" if matched else "mismatch",
        "publish_batch_id": {"state": state_batch, "ledger": ledger_batch},
        "rules_version": {"state": state_rules, "ledger": ledger_rules},
        "ledger_sha256": {"state": state_sha, "ledger_recorded": recorded_sha, "computed": computed_sha},
        "state_counts": {
            "live_total_graded": state_graded,
            "live_pending_calls": state_pending,
            "live_win_rate_pct": state_wr,
        },
        "recomputed_counts": {
            "total_entries": len(filtered_entries),
            "primary_entries": len(primary),
            "live_total_graded": len(graded_entries),
            "live_pending_calls": len(open_entries),
            "live_win_rate_pct": pub_stats.win_rate_pct,
        },
        "graded_call_ids": graded_ids,
        "open_call_ids": open_ids,
        "state_recent_missing_in_ledger": missing_in_ledger,
        "issues": issues,
    }


def evaluate_and_calibrate_evolution(
    market: MarketSnapshot,
    prev_state: StateResponse | None,
    *,
    state_path: Path,
    persist: bool = True,
    replay_entries: list[dict[str, Any]] | None = None,
) -> tuple[EvolutionSummary, dict[str, int]]:
    """Harvest prior state, grade matured predictions, run 20d causal replay, and emit adaptive calibration."""
    l_path = ledger_path_for(state_path)
    entries = _load_raw_ledger(l_path)

    # Harvest prev_state into ledger via immutable revision-chain merger ONLY when prev_et_date is an actual US trading day
    if prev_state is not None:
        prev_et_date = _extract_state_et_date(prev_state)
        if prev_et_date:
            try:
                prev_d_ok = is_us_trading_day(date.fromisoformat(prev_et_date))
            except ValueError:
                prev_d_ok = False
            if prev_d_ok:
                harvested = _extract_entries_from_state(prev_state, market, prev_et_date)
                entries = _merge_cycle_calls(entries, harvested)

    graded_entries = recalculate_ledger_entries(entries, market, force_all=False)
    if persist and graded_entries:
        _save_raw_ledger(l_path, graded_entries)

    resolved_replay = (
        replay_entries
        if replay_entries is not None
        else _run_causal_walkforward_replay(market, window_days=20, horizon=EVAL_HORIZON_SESSIONS)
    )
    return _compute_calibrations_and_summary(
        now_utc=market.fetched_at_utc,
        live_entries=graded_entries,
        replay_entries=resolved_replay,
    )


def prepare_cycle_predictions(
    state: StateResponse,
    market: MarketSnapshot,
    *,
    state_path: Path,
    prev_state: StateResponse | None = None,
    replay_entries: list[dict[str, Any]] | None = None,
    publish_batch_id: str | None = None,
) -> tuple[EvolutionSummary, dict[str, Any]]:
    """Compute final evolution summary and ledger payload in memory WITHOUT writing to disk yet.

    Caller validates the final `StateResponse` first, then atomically commits both `state.json`
    and `evolution_ledger.json` together via `commit_research_batch`.
    """
    l_path = ledger_path_for(state_path)
    entries = _load_raw_ledger(l_path)

    # Ensure prior state calls are harvested if not already persisted (ONLY on valid US trading days; zero weekend calls).
    if prev_state is not None:
        prev_et_date = _extract_state_et_date(prev_state)
        if prev_et_date:
            try:
                prev_d_ok = is_us_trading_day(date.fromisoformat(prev_et_date))
            except ValueError:
                prev_d_ok = False
            if prev_d_ok:
                harvested = _extract_entries_from_state(prev_state, market, prev_et_date)
                entries = _merge_cycle_calls(entries, harvested)

    batch_id = publish_batch_id or _make_publish_batch_id(state, market.fetched_at_utc)
    eff_trade_d = get_us_trade_date(market.fetched_at_utc)
    if is_us_trading_day(eff_trade_d):
        new_calls = _extract_entries_from_state(
            state,
            market,
            eff_trade_d.isoformat(),
            publish_batch_id=batch_id,
        )
        merged = _merge_cycle_calls(entries, new_calls)
    else:
        # Never pollute prediction ledger with duplicate calls on weekends or NYSE full-day holidays.
        merged = list(entries)

    graded_entries = recalculate_ledger_entries(merged, market, force_all=False)
    ledger_payload = build_ledger_payload(graded_entries, publish_batch_id=batch_id)

    resolved_replay = (
        replay_entries
        if replay_entries is not None
        else _run_causal_walkforward_replay(market, window_days=20, horizon=EVAL_HORIZON_SESSIONS)
    )
    summary, _ = _compute_calibrations_and_summary(
        now_utc=market.fetched_at_utc,
        live_entries=graded_entries,
        replay_entries=resolved_replay,
        publish_batch_id=batch_id,
    )
    return summary, ledger_payload


def record_cycle_predictions(
    state: StateResponse,
    market: MarketSnapshot,
    *,
    state_path: Path,
    persist: bool = True,
    replay_entries: list[dict[str, Any]] | None = None,
    publish_batch_id: str | None = None,
) -> EvolutionSummary:
    """Record current cycle's audited mainlines & ranked setups into durable ledger and refresh summary."""
    summary, ledger_payload = prepare_cycle_predictions(
        state,
        market,
        state_path=state_path,
        replay_entries=replay_entries,
        publish_batch_id=publish_batch_id,
    )
    if persist:
        atomic_write_json_file(ledger_path_for(state_path), ledger_payload)
    return summary


def format_evolution_briefing_lines(summary: EvolutionSummary | None) -> list[str]:
    """Format empirical self-evolution feedback & mistake rules for LLM / Verifier prompt injection."""
    if summary is None:
        return []
    lines: list[str] = [
        "\n=== 2b. 系统自我进化账本与战法胜率校准（必须据此规避近期重复错误） ===",
        f"  进化概览: {summary.headline_summary}",
    ]
    cal_parts: list[str] = []
    for c in summary.calibrations:
        if c.samples <= 0:
            continue
        wr = f"胜率{c.win_rate_pct:.0f}%" if c.win_rate_pct is not None else ""
        adj = f"权重{c.score_adj:+d}分" if c.score_adj != 0 else "基准权重"
        cal_parts.append(f"{c.label}({wr}/{adj}, N={c.samples})")
    if cal_parts:
        lines.append("  各战法近期实测校准: " + " | ".join(cal_parts))
    for rule in summary.adaptive_rules[:4]:
        lines.append(f"  - [进化沉淀纪律] {rule}")
    return lines
