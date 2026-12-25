"""Deterministic causal quant signals, macro canary, volume-price veto, RRG, and paper risk reference.

Ported and fused from the AI quant research team (`quant-research-desk` & `advisor/`):
- Strictly causal technicals: BBI, MACD(5,15,5), ATR(14), ATR ratio, Volume Ratio (with US U-curve intraday pacing), VR(26)
- Upgraded 4-rule Ice-God volume-price veto gate (高位放量大阴 / 放量滞涨 / 破位无量反抽 / 10日派发群)
- Institutional alpha & structure signals (all strictly bar-t causal, zero lookahead):
  - Clenow 90d regression momentum (slope & R^2)
  - 60d Beta-stripped Residual Momentum IR vs SPY (strictly lagged beta_{t-1})
  - Minervini VCP & TTM Squeeze (BB width 120d percentile + Keltner contraction)
  - O'Neil Pocket Pivot & 50d Up/Down Volume demand ratio
  - Fly-Line V2.0 Overheat Brake (35d Z-Score + 20d Chaikin Money Flow divergence)
  - SMC Market Structure (BOS/CHoCH/HH-HL/LH-LL) & Wyckoff Liquidity Sweep / Spring (highest calibrated US PF=1.68)
  - Anchored VWAP (60d swing low), 90d OHLCV Volume Profile (POC & overhead supply %), Chandelier Exit (22d)
- JdK RRG Sector Rotation quadrants across all 9 US themes vs SPY
- 3-light Macro Canary enriched with US universe Market Breadth (above BBI / MA50)
- Macro-budget-aware, ATR-vol-scaled, cost-adjusted non-AI paper sizing reference (never places live orders)
- Pairwise correlation cluster collision, volume-price veto, overheat, and bearish-structure conflict guards
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Literal

logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd

from src.config import (
    EARLY_CLOSE_DATES,
    ROTATION_THEMES,
    SYMBOL_SPEC_MAP,
    TZ_ET,
    get_market_close,
    get_market_session,
    is_cash_like_etf,
)
from src.ingestion.market_data import MarketSnapshot, ScreenerMover, SymbolSeries
from src.models.schemas import (
    QuantAlert,
    QuantTechnicals,
    ReferenceRiskGuide,
    StateResponse,
)

US_ROUNDTRIP_COST_BPS = 20.0
US_MIN_PRICE_FLOOR = 5.0
US_MIN_DOLLAR_VOL_20D = 5_000_000.0
DEFAULT_RISK_PER_TRADE_PCT = 0.005
DEFAULT_MAX_SINGLE_POS_PCT = 0.35
VOL_SCALE_THRESHOLD = 1.5
CLUSTER_CORR_THRESHOLD = 0.75

_CRYPTO_SYM_PATTERNS = (
    r"(^|[-_/])(BTC|ETH|SOL|DOGE|XRP|ADA|AVAX|BNB|LTC|PEPE|SHIB|TON|SUI)($|[-_/])",
    r"(USDT|USDC|BUSD|PERP)$",
)
_CRYPTO_OBSERVE_ONLY_CATEGORIES = frozenset({"crypto", "equity_crypto"})
_CONTINUOUS_24H_CATEGORIES = frozenset({"crypto", "commodity", "fx", "index_future"})

# Empirical NYSE/Nasdaq cumulative intraday volume fraction curve by session progress [0..1].
_US_INTRADAY_VOL_CURVE_X = np.array(
    [0.0, 0.077, 0.154, 0.308, 0.462, 0.615, 0.769, 0.923, 1.0], dtype=float
)
_US_INTRADAY_VOL_CURVE_Y = np.array(
    [0.0, 0.16, 0.26, 0.41, 0.53, 0.63, 0.74, 0.88, 1.0], dtype=float
)


@dataclass
class SymbolQuantProfile:
    """Computed causal quantitative diagnostics for a single symbol."""

    sym: str
    bbi: float | None = None
    above_bbi: bool | None = None
    bbi_slope_up: bool | None = None
    macd_dif: float | None = None
    macd_dea: float | None = None
    macd_hist: float | None = None
    macd_state: Literal["bull", "bear", "neutral"] | None = None
    macd_hist_improving: bool = False
    bottom_volume_ignition: bool = False
    atr14: float | None = None
    atr_pct: float | None = None
    atr_ratio: float | None = None
    vol_ratio: float | None = None
    vol_projected: bool = False
    avg_dollar_vol_20d: float | None = None
    vr26: float | None = None
    ice_veto: bool = False
    ice_veto_reasons: list[str] = field(default_factory=list)
    blacklist_flags: list[str] = field(default_factory=list)
    # Institutional quant signals fused from quant-research-desk/advisor/
    clenow_slope: float | None = None
    clenow_r2: float | None = None
    beta60: float | None = None
    resid_ir60: float | None = None
    cmf20: float | None = None
    zscore35: float | None = None
    ud_vol_ratio50: float | None = None
    bb_pct_120: float | None = None
    vcp_squeeze: bool = False
    pocket_pivot: bool = False
    fly_overheat: bool = False
    fly_cmf_div: bool = False
    fly_chase_wait: bool = False
    smc_structure: str | None = None
    liquidity_sweep_bull: bool = False
    bull_ob_zone: tuple[float, float] | None = None
    macd_platform_support: float | None = None
    avwap_low60: float | None = None
    poc_90d: float | None = None
    overhead_supply_pct: float | None = None
    chandelier_22: float | None = None
    playbook_tags: list[str] = field(default_factory=list)
    signal_action: str | None = None

    def to_schema(self) -> QuantTechnicals:
        return QuantTechnicals(
            bbi=self.bbi,
            above_bbi=self.above_bbi,
            macd_state=self.macd_state,
            atr14=self.atr14,
            atr_pct=self.atr_pct,
            atr_ratio=self.atr_ratio,
            vol_ratio=self.vol_ratio,
            vol_projected=self.vol_projected,
            ice_veto=self.ice_veto,
            ice_veto_reasons=list(self.ice_veto_reasons),
            resid_ir60=self.resid_ir60,
            clenow_r2=self.clenow_r2,
            cmf20=self.cmf20,
            zscore35=self.zscore35,
            ud_vol_ratio50=self.ud_vol_ratio50,
            bb_pct_120=self.bb_pct_120,
            vcp_squeeze=self.vcp_squeeze,
            pocket_pivot=self.pocket_pivot,
            fly_overheat=self.fly_overheat,
            fly_cmf_div=self.fly_cmf_div,
            fly_chase_wait=self.fly_chase_wait,
            smc_structure=self.smc_structure,
            liquidity_sweep_bull=self.liquidity_sweep_bull,
            avwap_low60=self.avwap_low60,
            poc_90d=self.poc_90d,
            overhead_supply_pct=self.overhead_supply_pct,
            chandelier_22=self.chandelier_22,
            playbook_tags=list(self.playbook_tags),
            signal_action=self.signal_action,
        )


def _finite(val: float | None) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def is_crypto_observation_only(sym: str, category: str = "") -> bool:
    """Return True for crypto spot/proxy assets observed for liquidity only (no sizing)."""
    cat = category.strip().lower()
    upper = sym.strip().upper()
    if not cat:
        spec = SYMBOL_SPEC_MAP.get(upper)
        if spec is not None:
            cat = spec.category.strip().lower()
    if cat in _CRYPTO_OBSERVE_ONLY_CATEGORIES:
        return True
    return any(re.search(pat, upper) for pat in _CRYPTO_SYM_PATTERNS)


def _compute_bbi_series(close: pd.Series) -> pd.Series:
    ma3 = close.rolling(3, min_periods=3).mean()
    ma6 = close.rolling(6, min_periods=6).mean()
    ma12 = close.rolling(12, min_periods=12).mean()
    ma24 = close.rolling(24, min_periods=24).mean()
    return (ma3 + ma6 + ma12 + ma24) / 4.0


def _compute_macd(close: pd.Series, fast: int = 5, slow: int = 15, signal: int = 5) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False, min_periods=signal).mean()
    hist = (dif - dea) * 2.0
    return dif, dea, hist


def _compute_macd_5_15_5(close: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    return _compute_macd(close, fast=5, slow=15, signal=5)


def _compute_vr26(close: pd.Series, volume: pd.Series, window: int = 26) -> pd.Series:
    prev_close = close.shift(1)
    up_vol = np.where(close > prev_close, volume, 0.0)
    dn_vol = np.where(close < prev_close, volume, 0.0)
    eq_vol = np.where(close == prev_close, volume, 0.0)
    av = pd.Series(up_vol, index=close.index).rolling(window, min_periods=window).sum()
    bv = pd.Series(dn_vol, index=close.index).rolling(window, min_periods=window).sum()
    fv = pd.Series(eq_vol, index=close.index).rolling(window, min_periods=window).sum()
    denom = (bv + 0.5 * fv).replace(0.0, np.nan)
    return 100.0 * (av + 0.5 * fv) / denom


def _is_us_equity_session_symbol(series: SymbolSeries) -> bool:
    cat = series.spec.category
    return (series.spec.region == "US" and (cat.startswith("equity_") or cat.endswith("etf"))) or series.spec.sym == "ASML"


def _volume_session_scale(bar_date_str: str, series: SymbolSeries) -> float:
    """Scale NYSE half-day (3.5h vs 6.5h) volume to full-session equivalent to prevent false low-vol vetoes."""
    if not _is_us_equity_session_symbol(series):
        return 1.0
    try:
        bar_day = date.fromisoformat(bar_date_str[:10])
    except ValueError:
        return 1.0
    return (390.0 / 210.0) if bar_day in EARLY_CLOSE_DATES else 1.0


def _us_intraday_volume_fraction(now_utc: datetime) -> tuple[float | None, float]:
    """Return (expected_cumulative_volume_fraction, elapsed_minutes) during US INTRADAY."""
    et = now_utc.astimezone(TZ_ET)
    open_min = 9 * 60 + 30
    close_t = get_market_close(et.date())
    close_min = close_t.hour * 60 + close_t.minute
    total_min = max(60, close_min - open_min)
    elapsed_min = (et.hour * 60 + et.minute + et.second / 60.0) - open_min
    if elapsed_min <= 0:
        return None, 0.0
    if elapsed_min >= total_min:
        return 1.0, float(total_min)
    progress = max(0.0, min(1.0, elapsed_min / float(total_min)))
    frac = float(np.interp(progress, _US_INTRADAY_VOL_CURVE_X, _US_INTRADAY_VOL_CURVE_Y))
    return max(0.05, min(1.0, frac)), float(elapsed_min)


def _compute_clenow_latest(close: pd.Series, window: int = 90) -> tuple[float | None, float | None]:
    """Causal Clenow log-linear regression over the trailing `window` bars (annualized slope, R^2)."""
    n = len(close)
    eff_win = min(window, n)
    if eff_win < 60:
        return None, None
    vals = np.log(close.iloc[-eff_win:].to_numpy(dtype=float))
    if not np.all(np.isfinite(vals)):
        return None, None
    x = np.arange(eff_win, dtype=float)
    x_c = x - x.mean()
    y_c = vals - vals.mean()
    x_var = float(np.sum(x_c * x_c))
    if x_var <= 1e-12:
        return None, None
    slope = float(np.sum(x_c * y_c) / x_var)
    ss_tot = float(np.sum(y_c * y_c))
    ss_reg = (slope ** 2) * x_var
    r2 = float(np.clip(ss_reg / ss_tot, 0.0, 1.0)) if ss_tot > 1e-12 else 0.0
    ann_slope = float(np.expm1(max(-5.0, min(5.0, slope * 252.0))))
    return round(ann_slope, 3), round(r2, 3)


def _compute_residual_momentum_latest(
    series: SymbolSeries,
    bench_series: SymbolSeries | None,
    window: int = 60,
) -> tuple[float | None, float | None]:
    """Causal 60d Beta-stripped Residual Information Ratio & rolling Beta vs benchmark (lagged beta_{t-1})."""
    if bench_series is None or len(series.dates) < 35 or len(bench_series.dates) < 35:
        return None, None
    if series.spec.sym == bench_series.spec.sym:
        return None, None
    s_close = pd.Series(series.closes, index=pd.to_datetime(series.dates), dtype="float64").sort_index()
    b_close = pd.Series(bench_series.closes, index=pd.to_datetime(bench_series.dates), dtype="float64").sort_index()
    df = pd.DataFrame({"s": s_close, "b": b_close})
    df["b"] = df["b"].ffill()
    df = df.dropna()
    if len(df) < 35:
        return None, None
    rs = df["s"].pct_change(fill_method=None)
    rb = df["b"].pct_change(fill_method=None)
    min_p = max(20, min(30, window // 2))
    cov = rs.rolling(window, min_periods=min_p).cov(rb)
    var = rb.rolling(window, min_periods=min_p).var().replace(0.0, np.nan)
    beta = (cov / var).clip(-1.0, 3.5)
    # Strictly causal residual using lagged rolling beta (beta_{t-1})
    resid = rs - beta.shift(1).fillna(1.0) * rb
    r_mean = resid.rolling(window, min_periods=min_p).mean()
    r_std = resid.rolling(window, min_periods=min_p).std().replace(0.0, np.nan)
    resid_ir = (r_mean / r_std) * math.sqrt(252.0)
    ir_val = _finite(resid_ir.iloc[-1])
    b_val = _finite(beta.iloc[-1])
    return (
        round(max(-10.0, min(10.0, ir_val)), 2) if ir_val is not None else None,
        round(b_val, 2) if b_val is not None else None,
    )


def _compute_cmf_series(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    vol: pd.Series,
    window: int = 20,
) -> pd.Series:
    hl = (high - low).replace(0.0, np.nan)
    mfm = (((close - low) - (high - close)) / hl).fillna(0.0)
    mfv = mfm * vol
    v_sum = vol.rolling(window, min_periods=window).sum().replace(0.0, np.nan)
    return (mfv.rolling(window, min_periods=window).sum() / v_sum).clip(-1.0, 1.0)


def _compute_avwap_low60(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    vol: pd.Series,
) -> float | None:
    n = len(close)
    if n < 20:
        return None
    lookback = min(60, n)
    low_arr = low.iloc[n - lookback :].to_numpy(dtype=float)
    anchor_pos = (n - lookback) + int(np.argmin(low_arr))
    tp = (
        high.iloc[anchor_pos:].to_numpy(dtype=float)
        + low.iloc[anchor_pos:].to_numpy(dtype=float)
        + close.iloc[anchor_pos:].to_numpy(dtype=float)
    ) / 3.0
    v = np.clip(vol.iloc[anchor_pos:].to_numpy(dtype=float), 0.0, None)
    v_sum = float(np.sum(v))
    if v_sum <= 0:
        return None
    val = float(np.sum(tp * v) / v_sum)
    return val if math.isfinite(val) and val > 0 else None


def _compute_volume_profile_90d(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    vol: pd.Series,
    lookback: int = 90,
    bins: int = 36,
) -> tuple[float | None, float | None]:
    """Approximate 90d OHLCV Volume Profile: (POC price, overhead trapped supply % [0..100])."""
    n = len(close)
    if n < 20:
        return None, None
    start = max(0, n - lookback)
    lo_arr = low.iloc[start:].to_numpy(dtype=float)
    hi_arr = high.iloc[start:].to_numpy(dtype=float)
    v_arr = vol.iloc[start:].to_numpy(dtype=float)
    last_close = float(close.iloc[-1])
    lo = float(np.min(lo_arr))
    hi = float(np.max(hi_arr))
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        return None, None
    edges = np.linspace(lo, hi, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist = np.zeros(bins, dtype=float)
    for b_lo, b_hi, b_vol in zip(lo_arr, hi_arr, v_arr):
        if not math.isfinite(b_vol) or b_vol <= 0:
            continue
        mask = (edges[1:] >= b_lo) & (edges[:-1] <= b_hi)
        cnt = int(mask.sum())
        if cnt > 0:
            hist[mask] += b_vol / cnt
    total_vol = float(hist.sum())
    if total_vol <= 0:
        return None, None
    poc = float(centers[int(np.argmax(hist))])
    overhead_pct = float(hist[centers > last_close * 1.01].sum() / total_vol) * 100.0
    if not (math.isfinite(poc) and poc > 0 and math.isfinite(overhead_pct)):
        return None, None
    return poc, round(max(0.0, min(100.0, overhead_pct)), 1)


def _compute_smc_latest(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    vol: pd.Series | None,
    atr14_s: pd.Series,
    *,
    sweep_end_offset: int = 0,
) -> dict[str, Any]:
    """Causal Smart Money Concepts structure (BOS/CHoCH/HH-HL/LH-LL), OB, MACD platform & Wyckoff Spring."""
    n = len(close)
    if n < 40:
        return {
            "structure": None,
            "bull_ob_zone": None,
            "macd_platform_support": None,
            "liquidity_sweep_bull": False,
        }

    hi = high.to_numpy(dtype=float)
    lo = low.to_numpy(dtype=float)
    cl = close.to_numpy(dtype=float)
    op = open_.to_numpy(dtype=float)
    atr_arr = atr14_s.to_numpy(dtype=float)

    # Strictly causal 3-bar fractal pivots (confirmed only up to n - 4)
    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []
    start_i = max(3, n - 120)
    for i in range(start_i, n - 3):
        if hi[i] == np.max(hi[i - 3 : i + 4]) and hi[i] > hi[i - 1] and hi[i] >= hi[i + 1]:
            swing_highs.append((i, float(hi[i])))
        if lo[i] == np.min(lo[i - 3 : i + 4]) and lo[i] < lo[i - 1] and lo[i] <= lo[i + 1]:
            swing_lows.append((i, float(lo[i])))

    last_sh = swing_highs[-1][1] if swing_highs else float(np.max(hi[-20:]))
    prev_sh = swing_highs[-2][1] if len(swing_highs) >= 2 else last_sh
    last_sl = swing_lows[-1][1] if swing_lows else float(np.min(lo[-20:]))
    prev_sl = swing_lows[-2][1] if len(swing_lows) >= 2 else last_sl

    curr_close = float(cl[-1])
    if curr_close > last_sh and last_sl >= prev_sl * 0.99:
        structure = "BULL_BOS"
    elif last_sh > prev_sh and last_sl > prev_sl:
        structure = "BULL_HH_HL"
    elif curr_close < last_sl and last_sh <= prev_sh * 1.01:
        structure = "BEAR_BOS"
    elif last_sh < prev_sh and last_sl < prev_sl:
        structure = "BEAR_LH_LL"
    elif curr_close > last_sh and last_sl < prev_sl:
        structure = "BULL_CHOCH"
    elif curr_close < last_sl and last_sh > prev_sh:
        structure = "BEAR_CHOCH"
    else:
        structure = "RANGE_CONSOLIDATION"

    # Most recent intact Bullish Order Block below current price
    bull_ob_zone: tuple[float, float] | None = None
    for i in range(n - 3, max(10, n - 65), -1):
        if cl[i] < op[i]:
            move_up = float(np.max(cl[i + 1 : min(n, i + 4)])) - cl[i]
            cur_atr = atr_arr[i] if (math.isfinite(atr_arr[i]) and atr_arr[i] > 0) else (hi[i] - lo[i])
            if cur_atr > 0 and move_up >= 1.5 * cur_atr and lo[i] < curr_close:
                if float(np.min(cl[i + 1 :])) >= lo[i] * 0.985:
                    prec = 4 if curr_close < 10 else 2
                    bull_ob_zone = (round(float(lo[i]), prec), round(float(op[i]), prec))
                    break

    # MACD(12,26,9) red-histogram bearish-bar max open platform support
    _, _, macd12_hist = _compute_macd(close, fast=12, slow=26, signal=9)
    h_arr = macd12_hist.to_numpy(dtype=float)
    red_opens: list[float] = []
    in_block = False
    for i in range(n - 1, max(0, n - 80), -1):
        if math.isfinite(h_arr[i]) and h_arr[i] > 0:
            in_block = True
            if cl[i] < op[i] and op[i] <= curr_close * 1.03:
                red_opens.append(float(op[i]))
        elif in_block:
            if red_opens:
                break
            in_block = False
    macd_platform = round(max(red_opens), 4 if curr_close < 10 else 2) if red_opens else None

    # Causal Wyckoff Spring / Liquidity Sweep in last 3 completed bars (highest US calibrated PF=1.68)
    liquidity_sweep_bull = False
    if vol is not None:
        v_arr = vol.to_numpy(dtype=float)
        end_n = n - sweep_end_offset
        for k in range(1, 4):
            idx = end_n - k
            if idx < 25:
                continue
            prior_lo20 = float(np.min(lo[idx - 20 : idx]))
            bar_rng = hi[idx] - lo[idx]
            close_pos = (cl[idx] - lo[idx]) / bar_rng if bar_rng > 0 else 0.5
            avg_v20 = float(np.mean(v_arr[idx - 20 : idx]))
            if (
                lo[idx] < prior_lo20 * 1.002
                and cl[idx] > prior_lo20 * 1.001
                and close_pos >= 0.55
                and avg_v20 > 0
                and v_arr[idx] >= 0.9 * avg_v20
            ):
                liquidity_sweep_bull = True
                break

    return {
        "structure": structure,
        "bull_ob_zone": bull_ob_zone,
        "macd_platform_support": macd_platform,
        "liquidity_sweep_bull": liquidity_sweep_bull,
    }


def compute_rrg_quadrant(sector_close: pd.Series, bench_close: pd.Series) -> dict[str, Any]:
    """Compute JdK-inspired RS-Ratio and RS-Momentum for relative sector rotation."""
    df = pd.DataFrame({"sec": sector_close.astype(float), "ben": bench_close.astype(float)}).dropna()
    if len(df) < 70:
        return {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "NEUTRAL"}

    rs = 100.0 * df["sec"] / df["ben"].replace(0.0, np.nan)
    rs_ema10 = rs.ewm(span=10, adjust=False).mean()
    rs_mean = rs_ema10.rolling(50, min_periods=30).mean()
    rs_std = rs_ema10.rolling(50, min_periods=30).std().replace(0.0, np.nan)
    rs_ratio = 100.0 + ((rs_ema10 - rs_mean) / rs_std) * 2.5

    roc = rs_ratio - rs_ratio.shift(10)
    roc_mean = roc.rolling(30, min_periods=15).mean()
    roc_std = roc.rolling(30, min_periods=15).std().replace(0.0, np.nan)
    rs_mom = 100.0 + ((roc - roc_mean) / roc_std) * 2.5

    r_val = _finite(rs_ratio.iloc[-1])
    m_val = _finite(rs_mom.iloc[-1])
    if r_val is None or m_val is None:
        return {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "NEUTRAL"}

    if r_val >= 100.0 and m_val >= 100.0:
        quad = "LEADING"
    elif r_val < 100.0 and m_val >= 100.0:
        quad = "IMPROVING"
    elif r_val >= 100.0 and m_val < 100.0:
        quad = "WEAKENING"
    else:
        quad = "LAGGING"

    return {"rs_ratio": round(r_val, 2), "rs_momentum": round(m_val, 2), "quadrant": quad}


def compute_theme_rrg_map(market: MarketSnapshot) -> dict[str, dict[str, Any]]:
    """Compute JdK RRG quadrants for all US rotation themes against SPY."""
    bench = market.series_map.get("SPY") or market.series_map.get("^GSPC")
    if bench is None or len(bench.dates) < 70:
        return {}
    bench_s = pd.Series(bench.closes, index=pd.to_datetime(bench.dates), dtype="float64").sort_index()
    out: dict[str, dict[str, Any]] = {}
    for theme_name, members in ROTATION_THEMES.items():
        min_req = min(2, len(members))
        member_series: list[pd.Series] = []
        for sym in members:
            s = market.series_map.get(sym)
            if s and len(s.dates) >= 70:
                ser = pd.Series(s.closes, index=pd.to_datetime(s.dates), dtype="float64").sort_index()
                if ser.iloc[0] > 0:
                    member_series.append(ser)
        if len(member_series) < min_req:
            continue
        frame = pd.concat(member_series, axis=1).dropna()
        if len(frame) < 70:
            continue
        # Equal-weight normalized basket price index
        norm = frame.div(frame.iloc[0]).mean(axis=1) * 100.0
        out[theme_name] = compute_rrg_quadrant(norm, bench_s)
    return out


def _clean_aligned_ohlcv(
    series: SymbolSeries,
    *,
    now_utc: datetime | None = None,
) -> tuple[list[str], list[float], list[float], list[float], list[float], list[float], bool, bool, bool]:
    """Jointly clean OHLCV rows by trading date and enforce strict historical replay cutoff (M3)."""
    n_raw = len(series.closes)
    has_dates = len(series.dates) == n_raw
    has_hl_src = len(series.highs) == n_raw and len(series.lows) == n_raw
    has_open_src = len(series.opens) == n_raw
    has_vol_src = len(series.volumes) == n_raw

    cutoff_date: str | None = None
    if now_utc is not None and has_dates:
        utc_dt = now_utc.astimezone(timezone.utc) if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
        today_et = utc_dt.astimezone(TZ_ET).date().isoformat()
        if series.spec.category in _CONTINUOUS_24H_CATEGORIES:
            cutoff_date = max(today_et, utc_dt.date().isoformat())
        else:
            cutoff_date = today_et

    rows: list[tuple[str, float, float, float, float, float]] = []
    seen_pos: dict[str, int] = {}
    for i in range(n_raw):
        d = str(series.dates[i]).strip() if has_dates else f"row-{i:06d}"
        if has_dates:
            if not d:
                continue
            if cutoff_date is not None and d > cutoff_date:
                continue
        c = _finite(series.closes[i])
        if c is None or c <= 0:
            continue

        if has_hl_src:
            h_raw = _finite(series.highs[i])
            l_raw = _finite(series.lows[i])
            h = max(h_raw, c) if (h_raw is not None and h_raw > 0) else c
            lo = min(l_raw, c) if (l_raw is not None and l_raw > 0) else c
        else:
            h = c
            lo = c

        if has_open_src:
            o_raw = _finite(series.opens[i])
            op = o_raw if (o_raw is not None and o_raw > 0) else c
        else:
            op = c

        if has_vol_src:
            v_raw = _finite(series.volumes[i])
            vol = max(0.0, v_raw) if v_raw is not None else 0.0
        else:
            vol = 0.0

        row = (d, op, h, lo, c, vol)
        if has_dates and d in seen_pos:
            rows[seen_pos[d]] = row
        else:
            if has_dates:
                seen_pos[d] = len(rows)
            rows.append(row)

    if has_dates and len(rows) > 1:
        rows.sort(key=lambda r: r[0])

    dates_c = [r[0] for r in rows] if has_dates else []
    opens_c = [r[1] for r in rows]
    highs_c = [r[2] for r in rows]
    lows_c = [r[3] for r in rows]
    closes_c = [r[4] for r in rows]
    vols_c = [r[5] for r in rows]
    has_vol = has_vol_src and sum(1 for v in vols_c[-20:] if v > 0) >= 10
    return dates_c, opens_c, highs_c, lows_c, closes_c, vols_c, has_hl_src, has_open_src, has_vol


def compute_symbol_quant_profile(
    series: SymbolSeries | None,
    *,
    now_utc: datetime | None = None,
    bench_series: SymbolSeries | None = None,
) -> SymbolQuantProfile:
    """Compute strictly causal BBI, MACD(5,15,5), ATR(14), paced volume, 4-rule Ice-God veto & institutional signals."""
    if series is None:
        return SymbolQuantProfile(sym="")

    sym = series.spec.sym
    profile = SymbolQuantProfile(sym=sym)
    (
        dates_clean,
        opens_clean,
        highs_clean,
        lows_clean,
        closes_raw,
        vols_clean,
        has_hl,
        has_open,
        has_vol,
    ) = _clean_aligned_ohlcv(series, now_utc=now_utc)
    n = len(closes_raw)
    if n < 5:
        return profile

    close = pd.Series(closes_raw, dtype="float64")
    last_close = float(close.iloc[-1])
    prec = 4 if last_close < 10 else 2

    high = pd.Series(highs_clean, dtype="float64") if has_hl else close.copy()
    low = pd.Series(lows_clean, dtype="float64") if has_hl else close.copy()
    open_ = pd.Series(opens_clean, dtype="float64") if has_open else close.copy()

    clean_series = SymbolSeries(
        spec=series.spec,
        dates=dates_clean,
        closes=closes_raw,
        quote=series.quote,
        high_52w=max(highs_clean) if highs_clean else series.high_52w,
        opens=opens_clean if has_open else [],
        highs=highs_clean if has_hl else [],
        lows=lows_clean if has_hl else [],
        volumes=vols_clean if has_vol else [],
    )

    # Detect whether the latest bar is an in-progress session (incomplete cumulative volume)
    is_incomplete_intraday = False
    is_us_intraday_bar = False
    if now_utc is not None and dates_clean:
        utc_norm = now_utc.astimezone(timezone.utc) if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
        today_et = utc_norm.astimezone(TZ_ET).date().isoformat()
        today_utc = utc_norm.date().isoformat()
        last_bar_date = dates_clean[-1]
        if _is_us_equity_session_symbol(series):
            if get_market_session(now_utc) == "INTRADAY" and last_bar_date == today_et:
                is_incomplete_intraday = True
                is_us_intraday_bar = True
        elif series.spec.category in _CONTINUOUS_24H_CATEGORIES:
            if last_bar_date in (today_et, today_utc):
                is_incomplete_intraday = True

    # 1. BBI (requires >= 24 bars)
    bbi_s = _compute_bbi_series(close)
    bbi_val = _finite(bbi_s.iloc[-1]) if len(bbi_s) else None
    if bbi_val is not None and bbi_val > 0:
        profile.bbi = round(bbi_val, 4 if bbi_val < 10 else 2)
        profile.above_bbi = last_close >= bbi_val
        if len(bbi_s) >= 4:
            prev_bbi = _finite(bbi_s.iloc[-4])
            if prev_bbi is not None:
                profile.bbi_slope_up = bbi_val >= prev_bbi

    # 2. MACD(5, 15, 5)
    if n >= 15:
        dif_s, dea_s, hist_s = _compute_macd_5_15_5(close)
        dif_v = _finite(dif_s.iloc[-1])
        dea_v = _finite(dea_s.iloc[-1])
        hist_v = _finite(hist_s.iloc[-1])
        if dif_v is not None and dea_v is not None and hist_v is not None:
            profile.macd_dif = round(dif_v, 4)
            profile.macd_dea = round(dea_v, 4)
            profile.macd_hist = round(hist_v, 4)
            if dif_v > dea_v and hist_v > 0:
                profile.macd_state = "bull"
            elif dif_v < dea_v and hist_v < 0:
                profile.macd_state = "bear"
            else:
                profile.macd_state = "neutral"
            prev_hist = _finite(hist_s.iloc[-2]) if len(hist_s) >= 2 else None
            if prev_hist is not None and hist_v > prev_hist:
                profile.macd_hist_improving = True

    # 3. ATR(14) & ATR ratio (short 14d vs baseline 40d or available >= 20d)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14_s = tr.rolling(14, min_periods=10).mean()
    atr14_val = _finite(atr14_s.iloc[-1]) if len(atr14_s) else None
    if atr14_val is not None and atr14_val >= 0 and last_close > 0:
        profile.atr14 = round(atr14_val, prec)
        profile.atr_pct = round((atr14_val / last_close) * 100.0, 2)
        long_window = min(40, max(20, n - 1))
        atr_long_s = tr.rolling(long_window, min_periods=18).mean()
        atr_long_val = _finite(atr_long_s.iloc[-1]) if len(atr_long_s) else None
        if atr_long_val is not None and atr_long_val > 0:
            profile.atr_ratio = round(atr14_val / atr_long_val, 2)

    # 4. Volume Ratio (prior-20d baseline + US intraday U-curve pacing), Dollar Vol, VR(26), and 4-rule Ice-God Veto
    vol_series: pd.Series | None = None
    if has_vol:
        raw_vols = [max(0.0, float(v)) for v in vols_clean]
        # Normalize NYSE early-close half-days (e.g. Black Friday 3.5h session) to full-day equivalent volume
        adj_vols = [
            raw_vols[i] * _volume_session_scale(dates_clean[i], clean_series)
            if i < len(dates_clean)
            else raw_vols[i]
            for i in range(len(raw_vols))
        ]
        vol_raw_s = pd.Series(raw_vols, dtype="float64")
        vol = pd.Series(adj_vols, dtype="float64")
        vol_series = vol

        # Strictly use prior 20 completed bars as baseline so today's bar never distorts its own denominator
        vol_ma20_prior = vol.shift(1).rolling(20, min_periods=15).mean()
        ma20_val = _finite(vol_ma20_prior.iloc[-1])
        if ma20_val is None or ma20_val <= 0:
            ma20_val = _finite(vol.rolling(20, min_periods=15).mean().iloc[-1])

        raw_last_vol = _finite(vol.iloc[-1])
        raw_vol_ratio = (raw_last_vol / ma20_val) if (raw_last_vol is not None and ma20_val and ma20_val > 0) else None
        elapsed_min = 0.0

        if ma20_val is not None and ma20_val > 0:
            if is_us_intraday_bar and now_utc is not None and raw_last_vol is not None:
                frac, elapsed_min = _us_intraday_volume_fraction(now_utc)
                if frac is not None and elapsed_min >= 20.0:
                    projected_vol = raw_last_vol / frac
                    profile.vol_ratio = round(projected_vol / ma20_val, 2)
                    profile.vol_projected = True
                elif n >= 2:
                    prev_v = _finite(vol.iloc[-2])
                    if prev_v is not None:
                        profile.vol_ratio = round(prev_v / ma20_val, 2)
            elif is_incomplete_intraday and n >= 2:
                # 24h continuous asset on unfinished UTC/ET bar: report last completed full-session bar
                prev_v = _finite(vol.iloc[-2])
                if prev_v is not None:
                    profile.vol_ratio = round(prev_v / ma20_val, 2)
            elif raw_vol_ratio is not None:
                profile.vol_ratio = round(raw_vol_ratio, 2)

        # Dollar volume computed on completed bars during live intraday so partial volume doesn't drag liquidity down
        dv_series = (close * vol_raw_s)
        dv_slice = dv_series.iloc[:-1] if (is_incomplete_intraday and n >= 16) else dv_series
        dv_val = _finite(dv_slice.rolling(20, min_periods=15).mean().iloc[-1])
        if dv_val is not None and dv_val > 0:
            profile.avg_dollar_vol_20d = round(dv_val, 2)

        completed_end = n - 1 if (is_incomplete_intraday and n >= 27) else n
        if completed_end >= 26:
            vr_s = _compute_vr26(close.iloc[:completed_end], vol.iloc[:completed_end], window=26)
            vr_val = _finite(vr_s.iloc[-1])
            if vr_val is not None:
                profile.vr26 = round(vr_val, 1)

        # 50d Up/Down Volume Demand Ratio (O'Neil institutional accumulation)
        if completed_end >= 25:
            c_comp = close.iloc[:completed_end]
            v_comp = vol.iloc[:completed_end]
            win_ud = min(50, len(c_comp) - 1)
            up_v = pd.Series(np.where(c_comp > c_comp.shift(1), v_comp, 0.0))
            dn_v = pd.Series(np.where(c_comp < c_comp.shift(1), v_comp, 0.0))
            dn_sum = float(dn_v.iloc[-win_ud:].sum())
            if dn_sum > 0:
                ud_val = float(up_v.iloc[-win_ud:].sum()) / dn_sum
                if math.isfinite(ud_val):
                    profile.ud_vol_ratio50 = round(min(20.0, ud_val), 2)

        # O'Neil Pocket Pivot (strictly completed bar so intraday partial bars never false-fire)
        if has_open and not is_incomplete_intraday and n >= 15 and profile.vol_ratio is not None:
            dn_only = pd.Series(np.where(close < close.shift(1), vol, 0.0))
            max_dn_10 = _finite(dn_only.shift(1).rolling(10, min_periods=5).max().iloc[-1])
            if (
                max_dn_10 is not None
                and raw_last_vol is not None
                and last_close > float(close.iloc[-2])
                and last_close > float(open_.iloc[-1])
                and raw_last_vol > max_dn_10
                and profile.vol_ratio >= 1.15
            ):
                profile.pocket_pivot = True

        # 4-Rule Ice-God Volume-Price Veto Gate (strictly requires genuine OHLCV volume)
        reasons: list[str] = []
        if profile.vol_ratio is not None and n >= 20:
            lookback = min(60, n)
            high_60 = float(high.iloc[-lookback:].max())
            low_60 = float(low.iloc[-lookback:].min())
            span_60 = high_60 - low_60
            pos_60 = (last_close - low_60) / span_60 if span_60 > 0 else 0.5
            ret_1d = (last_close / float(close.iloc[-2]) - 1.0) if float(close.iloc[-2]) > 0 else 0.0

            # Rule 1: 高位放量大阴 (intraday requires either raw vol >= 1.2x or >=90m elapsed & paced >= 1.8x)
            r1_vol_ok = (
                profile.vol_ratio >= 1.5
                if not is_incomplete_intraday
                else (
                    (raw_vol_ratio is not None and raw_vol_ratio >= 1.2)
                    or (elapsed_min >= 90.0 and profile.vol_ratio >= 1.8)
                )
            )
            if pos_60 >= 0.75 and ret_1d <= -0.025 and r1_vol_ok:
                reasons.append(f"高位放量大阴(日{ret_1d * 100:+.1f}%/量比{profile.vol_ratio:.1f}x)")

            # Rule 2: 放量滞涨长上影 (requires completed bar so intraday wick isn't unfinished)
            if has_hl and not is_incomplete_intraday:
                bar_hi = float(high.iloc[-1])
                bar_lo = float(low.iloc[-1])
                bar_op = float(open_.iloc[-1])
                bar_range = bar_hi - bar_lo
                if bar_range > 0:
                    upper_wick = (bar_hi - max(bar_op, last_close)) / bar_range
                    if profile.vol_ratio >= 1.6 and abs(ret_1d) < 0.008 and upper_wick >= 0.45:
                        reasons.append(f"放量滞涨长上影(量比{profile.vol_ratio:.1f}x/上影{upper_wick * 100:.0f}%)")

            # Rule 3: 破位无量反抽 (skip on incomplete intraday bar so morning volume never false-triggers)
            if (
                not is_incomplete_intraday
                and profile.above_bbi is False
                and profile.bbi_slope_up is False
                and profile.vol_ratio < 0.85
            ):
                reasons.append(f"破位下倾BBI无量反抽(量比{profile.vol_ratio:.2f}x)")

            # Rule 4: 10日放量派发群 (>=3 completed sessions in last 10 with ret <= -1.5% and vol_ratio >= 1.25)
            dist_end = n - 1 if is_incomplete_intraday else n
            if dist_end >= 25:
                c_d = close.iloc[:dist_end]
                v_d = vol.iloc[:dist_end]
                ret_d = c_d.pct_change(1)
                vr_d = v_d / v_d.shift(1).rolling(20, min_periods=15).mean().replace(0.0, np.nan)
                heavy_dn = (ret_d <= -0.015) & (vr_d >= 1.25)
                dist_days_10 = int(heavy_dn.iloc[-10:].sum())
                if dist_days_10 >= 3:
                    reasons.append(f"近10日放量派发群({dist_days_10}天放量大跌)")

        if reasons:
            profile.ice_veto = True
            profile.ice_veto_reasons = reasons

    # 5. Institutional Signals (Clenow 90d, Residual IR 60d, VCP/Squeeze, Fly-Line V2, SMC/Spring, AVWAP/POC, Chandelier)
    if n >= 60:
        profile.clenow_slope, profile.clenow_r2 = _compute_clenow_latest(close, window=90)

    if bench_series is not None:
        b_dates, b_opens, b_highs, b_lows, b_closes, b_vols, b_hl, b_op, b_vol = _clean_aligned_ohlcv(
            bench_series, now_utc=now_utc
        )
        clean_bench = SymbolSeries(
            spec=bench_series.spec,
            dates=b_dates,
            closes=b_closes,
            quote=bench_series.quote,
            high_52w=max(b_highs) if b_highs else bench_series.high_52w,
            opens=b_opens if b_op else [],
            highs=b_highs if b_hl else [],
            lows=b_lows if b_hl else [],
            volumes=b_vols if b_vol else [],
        )
        profile.resid_ir60, profile.beta60 = _compute_residual_momentum_latest(clean_series, clean_bench, window=60)

    # Minervini VCP & TTM Squeeze
    if has_hl and n >= 40 and atr14_val is not None:
        sma20 = close.rolling(20, min_periods=20).mean()
        std20 = close.rolling(20, min_periods=20).std()
        bb_width = (4.0 * std20) / sma20.replace(0.0, np.nan)
        kc_width = (3.0 * atr14_s) / sma20.replace(0.0, np.nan)
        bb_valid = bb_width.dropna()
        if len(bb_valid) >= 20:
            w_tail = bb_valid.iloc[-min(120, len(bb_valid)) :].to_numpy(dtype=float)
            bb_pct = float(np.mean(w_tail <= w_tail[-1]))
            profile.bb_pct_120 = round(max(0.0, min(1.0, bb_pct)), 3)
            ttm_sq = bool(_finite(bb_width.iloc[-1]) is not None and _finite(kc_width.iloc[-1]) is not None and float(bb_width.iloc[-1]) < float(kc_width.iloc[-1]))
            rng10 = (float(high.iloc[-10:].max()) - float(low.iloc[-10:].min())) / last_close
            rng60 = (float(high.iloc[-min(60, n):].max()) - float(low.iloc[-min(60, n):].min())) / last_close
            rng_ratio = (rng10 / rng60) if rng60 > 0 else 1.0
            atr10 = _finite(tr.rolling(10, min_periods=8).mean().iloc[-1])
            atr50 = _finite(tr.rolling(min(50, n), min_periods=25).mean().iloc[-1])
            atr_tight = (atr10 / atr50) <= 0.85 if (atr10 is not None and atr50 and atr50 > 0) else False
            if (ttm_sq or bb_pct <= 0.25) and (atr_tight or rng_ratio <= 0.50) and (profile.above_bbi is not False):
                profile.vcp_squeeze = True

    # Fly-Line V2.0 Brake (35d Z-Score + 20d CMF divergence)
    if n >= 35:
        ma35 = _finite(close.rolling(35, min_periods=25).mean().iloc[-1])
        std35 = _finite(close.rolling(35, min_periods=25).std().iloc[-1])
        if ma35 is not None and std35 is not None and std35 > 1e-9:
            z35 = (last_close - ma35) / std35
            profile.zscore35 = round(max(-8.0, min(8.0, z35)), 2)

            cmf_end = n - 1 if (is_incomplete_intraday and n >= 26) else n
            cmf_val: float | None = None
            cmf_prev5: float | None = None
            if has_hl and vol_series is not None and cmf_end >= 25:
                cmf_s = _compute_cmf_series(
                    high.iloc[:cmf_end],
                    low.iloc[:cmf_end],
                    close.iloc[:cmf_end],
                    vol_series.iloc[:cmf_end],
                    window=20,
                )
                cmf_val = _finite(cmf_s.iloc[-1])
                cmf_prev5 = _finite(cmf_s.iloc[-6]) if len(cmf_s) >= 6 else None
                if cmf_val is not None:
                    profile.cmf20 = round(cmf_val, 3)

            hi20 = float(high.iloc[-20:].max())
            near_hi20 = last_close >= hi20 * 0.97
            if z35 >= 2.2 or (z35 >= 1.7 and cmf_val is not None and cmf_val < 0.0 and near_hi20):
                profile.fly_overheat = True
            if (
                near_hi20
                and z35 >= 1.3
                and cmf_val is not None
                and cmf_prev5 is not None
                and cmf_val < cmf_prev5 - 0.06
                and cmf_val < 0.05
            ):
                profile.fly_cmf_div = True

    # SMC Structure, Order Block, MACD Platform & Wyckoff Spring
    if has_hl and n >= 40:
        smc = _compute_smc_latest(
            open_,
            high,
            low,
            close,
            vol_series,
            atr14_s,
            sweep_end_offset=1 if is_incomplete_intraday else 0,
        )
        profile.smc_structure = smc["structure"]
        profile.bull_ob_zone = smc["bull_ob_zone"]
        profile.macd_platform_support = smc["macd_platform_support"]
        profile.liquidity_sweep_bull = bool(smc["liquidity_sweep_bull"])

    # Anchored VWAP (60d low), 90d OHLCV Volume Profile (POC & overhead supply), Chandelier Exit (22d)
    if has_hl and vol_series is not None and n >= 25:
        avwap_val = _compute_avwap_low60(high, low, close, vol_series)
        if avwap_val is not None:
            profile.avwap_low60 = round(avwap_val, prec)
        poc_val, overhead_pct = _compute_volume_profile_90d(high, low, close, vol_series, lookback=90)
        if poc_val is not None:
            profile.poc_90d = round(poc_val, prec)
            profile.overhead_supply_pct = overhead_pct

    if has_hl and atr14_val is not None and n >= 22:
        chand = float(high.iloc[-22:].max()) - 2.8 * atr14_val
        if math.isfinite(chand) and chand > 0:
            profile.chandelier_22 = round(chand, prec)

    # v5.1: Close zscore35 (1.15, 2.20) chase blind spot for non-squeezed / non-Spring extensions
    if (
        not profile.fly_overheat
        and not profile.fly_cmf_div
        and not profile.vcp_squeeze
        and not profile.pocket_pivot
        and not profile.liquidity_sweep_bull
        and profile.zscore35 is not None
        and profile.zscore35 > 1.15
    ):
        profile.fly_chase_wait = True

    # ★美股底部强势放量 (investment-os Sec 4): low-base volume ignition reclaiming BBI with MACD(5,15,5) repair & 5D RS > SPY
    is_us_equity_or_etf = series.spec.category.startswith("equity_") or series.spec.category.endswith("etf")
    if (
        is_us_equity_or_etf
        and not is_cash_like_etf(sym, series.spec.category)
        and not is_crypto_observation_only(sym, series.spec.category)
        and not profile.ice_veto
        and profile.above_bbi is True
        and profile.vol_ratio is not None
        and profile.vol_ratio >= 1.45
        and (profile.macd_state == "bull" or profile.macd_hist_improving)
        and not profile.fly_overheat
        and not profile.fly_cmf_div
    ):
        hi_ref = (
            float(series.high_52w)
            if (series.high_52w is not None and math.isfinite(series.high_52w) and series.high_52w > 0)
            else float(close.iloc[-min(n, 120) :].max())
        )
        dd_pct = ((1.0 - last_close / hi_ref) * 100.0) if hi_ref > 0 else 0.0
        low_base_ok = dd_pct >= 18.0 or (
            dd_pct >= 15.0 and profile.bb_pct_120 is not None and profile.bb_pct_120 <= 0.45
        )
        r5_sym = ((last_close / float(close.iloc[-6]) - 1.0) * 100.0) if n >= 6 and float(close.iloc[-6]) > 0 else None
        r5_bench: float | None = None
        if bench_series is not None and len(bench_series.closes) >= 6:
            bc = [float(x) for x in bench_series.closes[-6:] if x is not None and math.isfinite(x) and x > 0]
            if len(bc) == 6:
                r5_bench = (bc[-1] / bc[0] - 1.0) * 100.0
        rs_5d_ok = (r5_sym > r5_bench) if (r5_sym is not None and r5_bench is not None) else bool(r5_sym is not None and r5_sym > 0.5)
        if low_base_ok and rs_5d_ok:
            profile.bottom_volume_ignition = True

    # Calibrated Playbook Tags & Institutional Action Summary
    tags: list[str] = []
    if profile.bottom_volume_ignition:
        tags.append("★底部强势放量")
    if profile.liquidity_sweep_bull and not profile.ice_veto:
        tags.append("P4:Spring扫损")
    if profile.vcp_squeeze and not profile.ice_veto:
        tags.append("P1:VCP挤压")
    if (
        profile.resid_ir60 is not None
        and profile.resid_ir60 >= 0.8
        and profile.above_bbi is True
        and not profile.fly_overheat
        and not profile.ice_veto
    ):
        tags.append("P2:残差强势")
    if profile.pocket_pivot and not profile.ice_veto:
        tags.append("口袋支点")
    if profile.fly_overheat or profile.fly_cmf_div:
        tags.append("放飞过热预警")
    profile.playbook_tags = tags

    if profile.ice_veto:
        profile.signal_action = "量价否决·回避"
    elif profile.fly_overheat or profile.fly_cmf_div:
        profile.signal_action = "放飞过热·防回撤"
    elif profile.liquidity_sweep_bull:
        profile.signal_action = "Spring扫损反转"
    elif profile.vcp_squeeze or profile.pocket_pivot:
        profile.signal_action = "VCP/支点观察"
    elif profile.resid_ir60 is not None and profile.resid_ir60 >= 0.8 and profile.above_bbi is True:
        profile.signal_action = "残差强势跟踪"
    elif profile.smc_structure in ("BEAR_BOS", "BEAR_LH_LL") and profile.above_bbi is False:
        profile.signal_action = "空头结构·待右侧"
    else:
        profile.signal_action = "中性跟踪"

    # Cash-like ultra-short Treasury ETFs (BIL/SGOV/SHV/USFR/TBIL) live on an isolated track:
    # disable all equity swing patterns, overheat flags, stock volume-price vetoes, and playbook tags.
    if is_cash_like_etf(sym, series.spec.category):
        profile.vcp_squeeze = False
        profile.pocket_pivot = False
        profile.liquidity_sweep_bull = False
        profile.fly_overheat = False
        profile.fly_cmf_div = False
        profile.fly_chase_wait = False
        profile.ice_veto = False
        profile.ice_veto_reasons = []
        profile.playbook_tags = []
        profile.signal_action = "现金流动性压舱"
        return profile

    # 6. Blacklist & Liquidity Diagnostics (aligned with quant-research-desk risk_gate.py)
    cat = series.spec.category
    if is_crypto_observation_only(sym, cat):
        profile.blacklist_flags.append("CRYPTO_OBSERVE_ONLY")
    if cat.startswith("equity_") or cat.endswith("etf"):
        if last_close < US_MIN_PRICE_FLOOR:
            profile.blacklist_flags.append(f"PENNY_FLOOR(<${US_MIN_PRICE_FLOOR:.0f})")
        if profile.avg_dollar_vol_20d is not None and profile.avg_dollar_vol_20d < US_MIN_DOLLAR_VOL_20D:
            profile.blacklist_flags.append(f"LOW_LIQUIDITY(<${US_MIN_DOLLAR_VOL_20D / 1e6:.0f}M)")

    return profile


def compute_atr_ruler(
    price: float | None,
    atr14: float | None = None,
    r5: float | None = None,
) -> tuple[float | None, float | None]:
    """Compute ATR(14)-adaptive accel/flip directional levels, or (None, None) when live price is unavailable."""
    if price is None or not math.isfinite(price) or price <= 0:
        return None, None

    precision = 4 if price < 10 else 2
    if atr14 is not None and math.isfinite(atr14) and 0 < atr14 < price * 0.25:
        band = max(price * 0.015, min(price * 0.13, 1.30 * atr14))
        accel = round(price + band, precision)
        flip = round(max(0.01, price - band), precision)
    else:
        up_pct = 0.045 if (r5 is not None and r5 < -5.0) else 0.035
        dn_pct = 0.045 if (r5 is not None and r5 < -5.0) else 0.038
        accel = round(price * (1.0 + up_pct), precision)
        flip = round(max(0.01, price * (1.0 - dn_pct)), precision)

    if accel == flip:
        step = 0.05 if price < 10 else 0.5
        accel = round(price + step, precision)
        flip = round(max(0.01, price - step), precision)
    return accel, flip


def tactical_ruler_max_up_pct(atr_pct: float) -> float:
    """Return max tactical upside deviation (decimal ratio) allowed for accel relative to live price."""
    eff_pct = float(atr_pct) if (not isinstance(atr_pct, bool) and math.isfinite(atr_pct) and atr_pct > 0) else 0.04
    return min(0.135, max(0.105, 1.40 * eff_pct))


def resolve_tactical_ruler(
    price: float | None,
    raw_accel: float | None,
    raw_flip: float | None,
    *,
    atr14: float | None = None,
    r5: float | None = None,
    series: Any = None,
    quant_profile: Any = None,
) -> tuple[float | None, float | None, bool]:
    """Validate and per-side repair tactical accel/flip levels without wiping valid BBI/AVWAP supports."""
    if price is None or isinstance(price, bool) or not math.isfinite(price) or price <= 0:
        return None, None, False
    px = float(price)
    prec = 4 if px < 10 else 2

    # Single-Source-of-Truth scale sanity check: ensure series/quant_profile share the same price scale as `px`
    eff_series = series
    eff_profile = quant_profile
    eff_atr = atr14
    if series is not None:
        raw_closes = getattr(series, "closes", None) or []
        last_finite_close: float | None = None
        for v in reversed(raw_closes):
            if v is not None and not isinstance(v, bool) and math.isfinite(v) and float(v) > 0:
                last_finite_close = float(v)
                break
        if last_finite_close is not None and abs(last_finite_close - px) / px > 0.25:
            logger.warning(
                "resolve_tactical_ruler: price/series scale mismatch (px=%.4f vs last_close=%.4f); "
                "discarding mismatched series/profile and falling back to same-scale ATR ruler",
                px,
                last_finite_close,
            )
            eff_series = None
            eff_profile = None
            eff_atr = None
    if eff_atr is None and eff_profile is not None:
        eff_atr = getattr(eff_profile, "atr14", None)
    valid_atr = (
        eff_atr is not None
        and not isinstance(eff_atr, bool)
        and math.isfinite(eff_atr)
        and 0 < float(eff_atr) < px * 0.25
    )
    atr_val = float(eff_atr) if (valid_atr and eff_atr is not None) else None
    atr_pct = (atr_val / px) if atr_val is not None else 0.04
    fb_a, fb_f = compute_atr_ruler(px, atr14=atr_val, r5=r5)
    if fb_a is None or fb_f is None:
        return None, None, False

    max_up = tactical_ruler_max_up_pct(atr_pct)
    max_dn = min(0.150, max(0.110, 1.60 * atr_pct))
    max_sp = min(0.220, max(0.205, 2.20 * atr_pct))
    up_ceil, dn_floor = px * (1.0 + max_up), max(0.01, px * (1.0 - max_dn))
    ra = float(raw_accel) if (raw_accel is not None and not isinstance(raw_accel, bool) and math.isfinite(raw_accel)) else None
    rf = float(raw_flip) if (raw_flip is not None and not isinstance(raw_flip, bool) and math.isfinite(raw_flip)) else None
    a_ok = ra is not None and (px < ra <= up_ceil)
    f_ok = rf is not None and (dn_floor <= rf < px)
    if ra is not None and rf is not None and rf >= ra:
        a_ok = False
        f_ok = False

    if a_ok and ra is not None:
        ca = round(ra, prec)
    else:
        w_lo = px * 1.015
        pa: float | None = None
        poc = getattr(eff_profile, "poc_90d", None) if eff_profile is not None else None
        if poc is not None and math.isfinite(poc) and w_lo <= float(poc) <= up_ceil:
            pa = float(poc)
        if pa is None and eff_series is not None:
            cs = [
                float(v)
                for v in (getattr(eff_series, "closes", None) or [])[-20:]
                if v is not None and math.isfinite(v) and w_lo <= float(v) <= up_ceil
            ]
            hs = [
                float(v)
                for v in (getattr(eff_series, "highs", None) or [])[-15:]
                if v is not None and math.isfinite(v) and w_lo <= float(v) <= up_ceil
            ]
            pa = max(cs) if cs else (max(hs) if hs else None)
        ca = round(pa if pa is not None else min(up_ceil, float(fb_a)), prec)

    if f_ok and rf is not None:
        cf = round(rf, prec)
    else:
        w_hi = min(px * 0.990, px - max(px * 0.015, (0.45 * atr_val) if atr_val is not None else px * 0.015))
        sups = [
            float(v)
            for v in (getattr(eff_profile, "bbi", None), getattr(eff_profile, "avwap_low60", None))
            if eff_profile is not None and v is not None and math.isfinite(v) and dn_floor <= float(v) <= w_hi
        ]
        cf = round(max(sups) if sups else max(dn_floor, float(fb_f)), prec)

    if (ca - cf) > px * max_sp + 1e-6:
        if (ca - px) >= (px - cf):
            ca = round(min(ca, float(fb_a), max(px * 1.015, cf + px * max_sp)), prec)
        else:
            cf = round(max(cf, float(fb_f), min(px * 0.985, ca - px * max_sp)), prec)
    max_dev_up = max(px * max_up, (3.0 * atr_val) if atr_val is not None else px * max_up)
    max_dev_dn = max(px * max_dn, (3.0 * atr_val) if atr_val is not None else px * max_dn)
    if (
        not (0 < cf < px < ca)
        or (ca - cf) < max(0.01, px * 0.004)
        or (ca - px) > max_dev_up + 1e-6
        or (px - cf) > max_dev_dn + 1e-6
    ):
        logger.warning(
            "resolve_tactical_ruler: sanity guard triggered (px=%.4f ca=%.4f cf=%.4f atr=%s); "
            "reverting to same-scale ATR ruler (%.4f / %.4f)",
            px,
            ca,
            cf,
            f"{atr_val:.4f}" if atr_val is not None else "None",
            fb_a,
            fb_f,
        )
        ca, cf = round(float(fb_a), prec), round(float(fb_f), prec)
    tol = 0.0005 if px < 10 else 0.01
    rep_flag = ra is None or rf is None or abs(ca - round(ra, prec)) >= tol or abs(cf - round(rf, prec)) >= tol
    return ca, cf, rep_flag


def _ruler_suffix_ref(suffix: str, quant_profile: Any) -> float | None:
    if not suffix or quant_profile is None:
        return None
    tag = suffix.upper()
    ref: float | None = None
    if "POC" in tag or "筹码峰" in suffix:
        ref = getattr(quant_profile, "poc_90d", None)
    elif "BBI" in tag:
        ref = getattr(quant_profile, "bbi", None)
    elif "AVWAP" in tag:
        ref = getattr(quant_profile, "avwap_low60", None)
    if ref is None or isinstance(ref, bool) or not math.isfinite(ref) or float(ref) <= 0:
        return None
    return float(ref)


def _ruler_suffix_matches_profile(suffix: str, new_val: float, quant_profile: Any) -> bool:
    if not suffix or quant_profile is None or not math.isfinite(new_val) or new_val <= 0:
        return False
    ref = _ruler_suffix_ref(suffix, quant_profile)
    if ref is None:
        return False
    return abs(float(new_val) - ref) / max(ref, 1e-6) <= 0.0035


_INDICATOR_PRICE_TAG_RE = re.compile(
    r"(\$\d+(?:\.\d+)?|(?<![A-Za-z0-9.\-])\d+(?:\.\d+)?)"
    r"(\s*(?:90日|60日)?\s*(?:POC|筹码峰|BBI|AVWAP(?:60)?))"
    r"(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)

_PREFIX_INDICATOR_PRICE_TAG_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:90日|60日)?\s*(?:POC|筹码峰|BBI|AVWAP(?:60)?))"
    r"(\s*[:：=]?\s*)(\$?\d+(?:\.\d+)?)(?!\d)",
    flags=re.IGNORECASE,
)


def strip_mismatched_indicator_price_tags(
    text: str,
    quant_profile: Any,
    *,
    peer_profiles: dict[str, Any] | None = None,
) -> str:
    """Strip POC/BBI/AVWAP suffixes or prefixes attached to prices disagreeing with measured quant_profile levels."""
    out = str(text or "")
    profiles = [
        p
        for p in (quant_profile, *(peer_profiles.values() if peer_profiles else ()))
        if p is not None
    ]
    if not out or not profiles:
        return out

    def _clean_suffix(m: re.Match[str]) -> str:
        price_tok = m.group(1)
        suf = m.group(2)
        try:
            val = float(price_tok.lstrip("$"))
        except ValueError:
            return m.group(0)
        if not any(_ruler_suffix_ref(suf, p) is not None for p in profiles):
            return m.group(0)
        if any(_ruler_suffix_matches_profile(suf, val, p) for p in profiles):
            return m.group(0)
        return price_tok

    def _clean_prefix(m: re.Match[str]) -> str:
        pref = m.group(1)
        price_tok = m.group(3)
        try:
            val = float(price_tok.lstrip("$"))
        except ValueError:
            return m.group(0)
        if not any(_ruler_suffix_ref(pref, p) is not None for p in profiles):
            return m.group(0)
        if any(_ruler_suffix_matches_profile(pref, val, p) for p in profiles):
            return m.group(0)
        return price_tok

    out = _INDICATOR_PRICE_TAG_RE.sub(_clean_suffix, out)
    return _PREFIX_INDICATOR_PRICE_TAG_RE.sub(_clean_prefix, out)


def sync_directional_ruler_text(
    text: str,
    old_a: float | None,
    old_f: float | None,
    new_a: float | None,
    new_f: float | None,
    *,
    quant_profile: Any = None,
    peer_profiles: dict[str, Any] | None = None,
) -> str:
    """Sync directional trigger prices in narrative copy while stripping mismatched POC/BBI/AVWAP tags."""
    out = str(text or "")
    suffix_pat = r"(\s*(?:90日|60日)?\s*(?:POC|筹码峰|BBI|AVWAP(?:60)?))?"
    if old_a is not None and new_a is not None and math.isfinite(old_a) and math.isfinite(new_a) and abs(float(old_a) - float(new_a)) >= 0.05:
        os_a, ns_a = f"{float(old_a):.2f}", f"{float(new_a):.2f}"
        pat_a = "|".join(re.escape(x) for x in sorted({os_a, os_a.rstrip("0").rstrip(".")}, key=len, reverse=True) if x)

        def _rep_a(m: re.Match[str]) -> str:
            suf = m.group(3) or ""
            keep = suf if (suf and _ruler_suffix_matches_profile(suf, float(new_a), quant_profile)) else ""
            return f"{m.group(1)}{m.group(2)}{ns_a}{keep}"

        out = re.sub(
            rf"(突破|站上|站稳|上破|攻|破|冲击|观察|锚定)(\s*\$?)(?:{pat_a})(?!\d){suffix_pat}",
            _rep_a,
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            rf"(?<!POC\s)(?<!POC)(?<!AVWAP\s)(?<!AVWAP)(?<!BBI\s)(?<!BBI)(\$)(\s*)(?:{pat_a})(?!\d){suffix_pat}",
            _rep_a,
            out,
        )
    if old_f is not None and new_f is not None and math.isfinite(old_f) and math.isfinite(new_f) and abs(float(old_f) - float(new_f)) >= 0.05:
        os_f, ns_f = f"{float(old_f):.2f}", f"{float(new_f):.2f}"
        pat_f = "|".join(re.escape(x) for x in sorted({os_f, os_f.rstrip("0").rstrip(".")}, key=len, reverse=True) if x)

        def _rep_f(m: re.Match[str]) -> str:
            suf = m.group(3) or ""
            keep = suf if (suf and _ruler_suffix_matches_profile(suf, float(new_f), quant_profile)) else ""
            return f"{m.group(1)}{m.group(2)}{ns_f}{keep}"

        out = re.sub(
            rf"(守住?|跌破|失守|防守|死守)(\s*\$?)(?:{pat_f})(?!\d){suffix_pat}",
            _rep_f,
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            rf"(?<!POC\s)(?<!POC)(?<!AVWAP\s)(?<!AVWAP)(?<!BBI\s)(?<!BBI)(\$)(\s*)(?:{pat_f})(?!\d){suffix_pat}",
            _rep_f,
            out,
        )
    if quant_profile is not None or peer_profiles:
        out = strip_mismatched_indicator_price_tags(out, quant_profile, peer_profiles=peer_profiles)
    return out


def compute_net_reward_risk(
    price: float | None,
    stop: float | None,
    target: float | None,
    *,
    roundtrip_cost_bps: float = US_ROUNDTRIP_COST_BPS,
) -> float | None:
    """Compute cost-adjusted net reward/risk ratio deducting realistic roundtrip friction."""
    if (
        price is None
        or stop is None
        or target is None
        or not (0 < stop < price < target)
    ):
        return None
    friction = price * (roundtrip_cost_bps / 10_000.0)
    net_reward = (target - price) - friction
    net_risk = (price - stop) + friction
    if net_risk <= 0:
        return None
    return round(max(0.0, net_reward / net_risk), 2)


def compute_reference_risk_guide(
    series: SymbolSeries,
    profile: SymbolQuantProfile,
    *,
    price: float | None,
    stop: float | None,
    target: float | None,
    category: str | None = None,
    macro_budget_pct: int = 100,
    risk_per_trade_pct: float = DEFAULT_RISK_PER_TRADE_PCT,
    max_single_pos_pct: float = DEFAULT_MAX_SINGLE_POS_PCT,
    roundtrip_cost_bps: float = US_ROUNDTRIP_COST_BPS,
) -> ReferenceRiskGuide:
    """Compute deterministic non-AI research discipline sizing reference (macro-budget + ATR scaled)."""
    net_rr = compute_net_reward_risk(price, stop, target, roundtrip_cost_bps=roundtrip_cost_bps)

    if is_cash_like_etf(series.spec.sym, series.spec.category):
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=0.0,
            risk_cap_notional_pct=0.0,
            allocated_notional_pct=0.0,
            suggested_notional_pct=0.0,
            implied_risk_pct=0.0,
            net_reward_risk=None,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=False,
            note="超短债现金流动性压舱工具（1–3M T-Bills），不占用股票波段风险预算，亦不测算股票止盈止损。",
        )

    if "CRYPTO_OBSERVE_ONLY" in profile.blacklist_flags:
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=0.0,
            risk_cap_notional_pct=0.0,
            allocated_notional_pct=0.0,
            suggested_notional_pct=0.0,
            implied_risk_pct=0.0,
            net_reward_risk=net_rr,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=False,
            note="加密联动标的仅作美元流动性温度计观测，按风控红线不生成仓位试算。",
        )

    hard_blocks = [f for f in profile.blacklist_flags if f != "CRYPTO_OBSERVE_ONLY"]
    if hard_blocks:
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=0.0,
            risk_cap_notional_pct=0.0,
            allocated_notional_pct=0.0,
            suggested_notional_pct=0.0,
            implied_risk_pct=0.0,
            net_reward_risk=net_rr,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=False,
            note=f"触发流动性/低价红线（{'、'.join(hard_blocks)}），参考仓位为 0%。",
        )

    budget_clamped = max(0, min(100, int(macro_budget_pct)))
    effective_risk = risk_per_trade_pct * (budget_clamped / 100.0)
    vol_scaled = False
    if profile.atr_ratio is not None and profile.atr_ratio > VOL_SCALE_THRESHOLD:
        effective_risk = effective_risk / profile.atr_ratio
        vol_scaled = True

    if profile.ice_veto:
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=round(effective_risk * 100.0, 2),
            risk_cap_notional_pct=0.0,
            allocated_notional_pct=0.0,
            suggested_notional_pct=0.0,
            implied_risk_pct=0.0,
            net_reward_risk=net_rr,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=vol_scaled,
            note=f"触发量价否决（{'；'.join(profile.ice_veto_reasons)}），纪律试算暂观望(0%)。",
        )

    if category == "avoid":
        rr_clause = f"（扣费净盈亏比 {net_rr:.2f}:1）" if net_rr is not None else ""
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=round(effective_risk * 100.0, 2),
            risk_cap_notional_pct=0.0,
            allocated_notional_pct=0.0,
            suggested_notional_pct=0.0,
            implied_risk_pct=0.0,
            net_reward_risk=net_rr,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=vol_scaled,
            note=f"标的处于「风险警示」评级{rr_clause}，纪律试算暂观望(0%)。",
        )

    budget_tag = f" · 宏观预算{budget_clamped}%" if budget_clamped < 100 else ""
    if price is None or stop is None or not (0 < stop < price):
        scale_clause = f"高波降权(ATR {profile.atr_ratio:.2f}x)" if vol_scaled and profile.atr_ratio else "标准风险预算"
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=round(effective_risk * 100.0, 2),
            risk_cap_notional_pct=None,
            allocated_notional_pct=0.0,
            suggested_notional_pct=None,
            stop_distance_pct=None,
            implied_risk_pct=0.0,
            net_reward_risk=net_rr,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=vol_scaled,
            note=f"缺少有效止损区间锚点，暂不测算观察仓位（{scale_clause}{budget_tag}，单笔 {effective_risk * 100:.2f}%）。",
        )

    stop_dist_pct = (price - stop) / price
    stop_dist_disp = round(stop_dist_pct * 100.0, 2)
    if stop_dist_pct <= 0.002:
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=round(effective_risk * 100.0, 2),
            risk_cap_notional_pct=0.0,
            allocated_notional_pct=0.0,
            suggested_notional_pct=0.0,
            stop_distance_pct=stop_dist_disp,
            implied_risk_pct=0.0,
            net_reward_risk=net_rr,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=vol_scaled,
            note="止损距离过窄(<0.2%)，易被盘中噪音击穿，不作仓位试算。",
        )

    raw_pos_pct = min(max_single_pos_pct, effective_risk / stop_dist_pct) * 100.0
    overheat_tag = ""
    if profile.fly_overheat or profile.fly_cmf_div:
        raw_pos_pct *= 0.5
        overheat_tag = " · 放飞线过热减半/严禁追高"
    pos_pct = round(raw_pos_pct, 1)
    risk_pct_disp = round(effective_risk * 100.0, 2)
    scale_tag = f" · ATR {profile.atr_ratio:.2f}x高波降权" if vol_scaled and profile.atr_ratio else ""
    rr_tag = f" · 扣费净盈亏比 {net_rr:.2f}:1" if net_rr is not None else ""
    eligible = net_rr is None or net_rr >= 1.0
    if not eligible:
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=risk_pct_disp,
            risk_cap_notional_pct=0.0,
            allocated_notional_pct=0.0,
            suggested_notional_pct=0.0,
            stop_distance_pct=stop_dist_disp,
            implied_risk_pct=0.0,
            net_reward_risk=net_rr,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=vol_scaled,
            note=f"扣 {roundtrip_cost_bps:.0f}bps 成本后净盈亏比仅 {net_rr:.2f}:1 (<1.0)，纪律试算不建议追高。",
        )

    return ReferenceRiskGuide(
        eligible=True,
        effective_risk_pct=risk_pct_disp,
        risk_cap_notional_pct=pos_pct,
        allocated_notional_pct=None,
        suggested_notional_pct=pos_pct,
        stop_distance_pct=stop_dist_disp,
        implied_risk_pct=None,
        net_reward_risk=net_rr,
        est_cost_bps=roundtrip_cost_bps,
        vol_scaled=vol_scaled,
        note=(
            f"仅作纪律试算：单笔 {risk_pct_disp:.2f}% 风险 / 止损 {stop_dist_pct * 100:.1f}% "
            f"→ 参考仓位上限 {pos_pct:.1f}%{budget_tag}{scale_tag}{overheat_tag}{rr_tag}。"
        ),
    )


def _compute_us_universe_breadth(market: MarketSnapshot) -> tuple[float | None, float | None, int]:
    """Compute % of tracked US stocks & sector ETFs above BBI and above MA50."""
    bbi_ok, bbi_tot = 0, 0
    ma50_ok, ma50_tot = 0, 0
    for sym, s in market.series_map.items():
        cat = s.spec.category
        if s.spec.region != "US":
            continue
        if not (cat.startswith("equity_") or cat in ("sector_etf", "etf")):
            continue
        if is_crypto_observation_only(sym, cat):
            continue
        n = len(s.closes)
        if n >= 24:
            bbi_tot += 1
            bbi_val = (
                sum(s.closes[-3:]) / 3.0
                + sum(s.closes[-6:]) / 6.0
                + sum(s.closes[-12:]) / 12.0
                + sum(s.closes[-24:]) / 24.0
            ) / 4.0
            if s.closes[-1] >= bbi_val:
                bbi_ok += 1
        if n >= 50:
            ma50_tot += 1
            if s.closes[-1] >= sum(s.closes[-50:]) / 50.0:
                ma50_ok += 1
    bbi_pct = round((bbi_ok / bbi_tot) * 100.0, 1) if bbi_tot >= 6 else None
    ma50_pct = round((ma50_ok / ma50_tot) * 100.0, 1) if ma50_tot >= 6 else None
    return bbi_pct, ma50_pct, bbi_tot


@dataclass(frozen=True)
class MacroEnvironment:
    """Internal deterministic macro-risk & US breadth context (credit, vol term, rate, SPY/breadth)."""

    status: Literal["risk_on", "cautious", "defensive"]
    label: str
    risk_budget_pct: int
    vix_term_ratio: float | None
    rate_spread_10y_3m: float | None
    breadth_above_bbi_pct: float | None
    breadth_above_ma50_pct: float | None
    breadth_count: int
    details: tuple[str, ...]


def evaluate_macro_environment(
    market: MarketSnapshot,
    fred_metrics: dict[str, tuple[str, float]] | None = None,
) -> MacroEnvironment:
    """Evaluate internal macro risk environment (HYG/OAS credit + VIX/VIX3M + SPY/TNX/breadth)."""
    fred = fred_metrics or {}
    q_vix = market.get_quote("^VIX")
    q_vix3m = market.get_quote("^VIX3M")
    q_tnx = market.get_quote("^TNX")
    q_irx = market.get_quote("^IRX")
    q_hyg = market.get_quote("HYG")
    q_lqd = market.get_quote("LQD")
    q_spy = market.get_quote("SPY") or market.get_quote("^GSPC")

    vix_p = q_vix.price if q_vix else None
    vix3m_p = q_vix3m.price if q_vix3m else None
    tnx_p = q_tnx.price if q_tnx else None
    tnx_r5 = q_tnx.r5 if q_tnx else None
    irx_p = q_irx.price if q_irx else None

    vix_term_ratio = (
        round(vix_p / vix3m_p, 3)
        if (vix_p is not None and vix3m_p is not None and vix3m_p > 0)
        else None
    )
    spread_10y_3m = round(tnx_p - irx_p, 2) if (tnx_p is not None and irx_p is not None) else None
    breadth_bbi, breadth_ma50, breadth_n = _compute_us_universe_breadth(market)

    # 1. Credit spread stress (HYG vs LQD & FRED HY OAS)
    fred_oas = fred.get("BAMLH0A0HYM2")
    hyg_lqd_5d = (
        (q_hyg.r5 - q_lqd.r5)
        if (q_hyg and q_lqd and q_hyg.r5 is not None and q_lqd.r5 is not None)
        else None
    )
    hyg_series = market.series_map.get("HYG")
    hyg_above_ma20 = None
    if hyg_series and len(hyg_series.closes) >= 20:
        ma20 = sum(hyg_series.closes[-20:]) / 20.0
        hyg_above_ma20 = hyg_series.closes[-1] >= ma20

    credit_bad = (
        (fred_oas is not None and fred_oas[1] >= 4.5)
        or (hyg_lqd_5d is not None and hyg_lqd_5d <= -0.8)
        or (hyg_above_ma20 is False and q_hyg is not None and (q_hyg.r5 or 0.0) < -0.5)
    )
    credit_ok = not credit_bad
    credit_detail = (
        f"信用{'健康' if credit_ok else '承压'}："
        + (f"FRED OAS {fred_oas[1]:.2f}% · " if fred_oas else "")
        + (f"HYG-LQD 5日 {hyg_lqd_5d:+.2f}%" if hyg_lqd_5d is not None else "HYG 信用代理待补")
    )

    # 2. Volatility term structure stress (VIX / VIX3M + absolute VIX)
    if vix_term_ratio is not None:
        vol_ok = vix_term_ratio < 1.0 and (vix_p is None or vix_p < 25.0)
        vol_detail = f"期权期限{'正常' if vol_ok else '倒挂/高压'}：VIX {vix_p:.2f} / VIX3M {vix3m_p:.2f} = {vix_term_ratio:.2f}"
    elif vix_p is not None:
        vol_ok = vix_p < 22.0
        vol_detail = f"波动率{'正常' if vol_ok else '偏高'}：VIX {vix_p:.2f}（VIX3M 暂缺，回退绝对阈值 22）"
    else:
        vol_ok = True
        vol_detail = "波动率中性：VIX 数据待更新"

    # 3. Broad equity trend, rate pressure & US universe breadth
    spy_series = market.series_map.get("SPY") or market.series_map.get("^GSPC")
    spy_above_ma20 = None
    if spy_series and len(spy_series.closes) >= 20:
        spy_ma20 = sum(spy_series.closes[-20:]) / 20.0
        spy_above_ma20 = spy_series.closes[-1] >= spy_ma20
    spy_r20 = q_spy.r20 if q_spy else None
    rate_spike = tnx_r5 is not None and tnx_r5 > 4.0 and (tnx_p or 0.0) >= 4.5
    rate_extreme = tnx_p is not None and tnx_p >= 4.85
    breadth_weak = (
        (breadth_bbi is not None and breadth_bbi <= 35.0)
        or (
            breadth_ma50 is not None
            and breadth_ma50 <= 40.0
            and (spy_r20 is None or spy_r20 < 0.0)
        )
    )
    trend_bad = (
        (spy_r20 is not None and spy_r20 <= -5.0)
        or (spy_above_ma20 is False and (spy_r20 or 0.0) < -2.0)
        or rate_spike
        or rate_extreme
        or breadth_weak
    )
    trend_ok = not trend_bad
    stress_tags: list[str] = []
    if rate_extreme:
        stress_tags.append("长端高利率压制")
    elif rate_spike:
        stress_tags.append("利率急升")
    if breadth_weak:
        stress_tags.append("中期广度偏弱")
    stress_note = f"（{' / '.join(stress_tags)}）" if stress_tags else ""
    trend_detail = (
        f"大盘与利率{'顺风' if trend_ok else '逆风'}："
        + (f"基准近20日 {spy_r20:+.2f}%" if spy_r20 is not None else "基准趋势待补")
        + (f" · 10Y美债 {tnx_p:.2f}%" if tnx_p is not None else "")
        + (f" · 10Y-3M {spread_10y_3m:+.2f}%" if spread_10y_3m is not None else "")
        + stress_note
    )

    details = [credit_detail, vol_detail, trend_detail]
    if breadth_bbi is not None:
        ma50_part = f" / MA50 {breadth_ma50:.0f}%" if breadth_ma50 is not None else ""
        if breadth_bbi <= 35.0:
            b_tag = "偏弱"
        elif breadth_bbi >= 55.0 and breadth_ma50 is not None and breadth_ma50 <= 40.0:
            b_tag = "短强中弱"
        elif breadth_bbi >= 55.0:
            b_tag = "偏强"
        else:
            b_tag = "中性"
        details.append(f"美股跟踪广度({breadth_n}只) {b_tag}：站上BBI {breadth_bbi:.0f}%{ma50_part}")

    healthy_count = int(credit_ok) + int(vol_ok) + int(trend_ok)
    if healthy_count == 3:
        status: Literal["risk_on", "cautious", "defensive"] = "risk_on"
        label = "宏观环境偏顺风"
        risk_budget_pct = 100
    elif healthy_count == 2:
        status = "cautious"
        label = "宏观局部逆风 · 降波精选"
        risk_budget_pct = 60
    else:
        status = "defensive"
        label = "宏观高压防守"
        risk_budget_pct = 25

    return MacroEnvironment(
        status=status,
        label=label,
        risk_budget_pct=risk_budget_pct,
        vix_term_ratio=vix_term_ratio,
        rate_spread_10y_3m=spread_10y_3m,
        breadth_above_bbi_pct=breadth_bbi,
        breadth_above_ma50_pct=breadth_ma50,
        breadth_count=breadth_n,
        details=tuple(details),
    )


def _pairwise_return_corr(s_a: SymbolSeries, s_b: SymbolSeries) -> tuple[float | None, int]:
    from src.ingestion.market_data import compute_aligned_pairwise_corr

    return compute_aligned_pairwise_corr(s_a, s_b, window=20, min_samples=10)


def evaluate_quant_guard(
    state: StateResponse,
    market: MarketSnapshot,
    fred_metrics: dict[str, tuple[str, float]] | None = None,
) -> list[QuantAlert]:
    """Run deterministic post-synthesis quant guardrails (cluster overlap, volume-price, overheat, structure, vol)."""
    alerts: list[QuantAlert] = []
    mainlines = state.mainlines[:5]
    bench_series = market.series_map.get("SPY")

    # 1. Pairwise correlation cluster collision across M1-M5 anchors (Verifier Batch 04-11 lesson)
    seen_pairs: set[tuple[str, str]] = set()
    for i in range(len(mainlines)):
        for j in range(i + 1, len(mainlines)):
            m_a, m_b = mainlines[i], mainlines[j]
            sym_a, sym_b = m_a.anchor_sym.upper(), m_b.anchor_sym.upper()
            if sym_a == sym_b:
                continue
            pair_key = (min(sym_a, sym_b), max(sym_a, sym_b))
            if pair_key in seen_pairs:
                continue
            s_a = market.series_map.get(sym_a)
            s_b = market.series_map.get(sym_b)
            if not s_a or not s_b:
                continue
            corr_val, n_obs = _pairwise_return_corr(s_a, s_b)
            if corr_val is not None and corr_val >= CLUSTER_CORR_THRESHOLD:
                seen_pairs.add(pair_key)
                alerts.append(
                    QuantAlert(
                        kind="cluster_overlap",
                        severity="warn",
                        title=f"主线同源相关性碰撞：{m_a.id}({sym_a}) × {m_b.id}({sym_b})",
                        detail=(
                            f"{sym_a} 与 {sym_b} 近 {n_obs} 日收益相关系数达 {corr_val:+.2f}（>= {CLUSTER_CORR_THRESHOLD:.2f}），"
                            "属同一相关性风险簇，人工观察时应共享单笔风险预算，切勿当成独立分散机会叠加仓位。"
                        ),
                        symbols=[sym_a, sym_b],
                    )
                )

    # 2. Macro defensive vs multi-offensive stance check
    macro_env = evaluate_macro_environment(market, fred_metrics=fred_metrics)
    if macro_env.status == "defensive":
        sage_mls = [m for m in mainlines if m.action_tone == "sage"]
        if len(sage_mls) >= 3:
            alerts.append(
                QuantAlert(
                    kind="structure_conflict",
                    severity="high",
                    title=f"宏观高压防守与 {len(sage_mls)} 条进攻主线冲突",
                    detail=(
                        f"当前宏观环境处于高压防守（{'；'.join(macro_env.details[:3])}），"
                        f"但仍有 {', '.join(m.id for m in sage_mls)} 处于偏进攻定调，注意压缩高 Beta 敞口。"
                    ),
                    symbols=[m.anchor_sym.upper() for m in sage_mls],
                )
            )

    # 3. Volume-price veto, Fly-Line overheat, bearish SMC structure, and High-vol alerts
    for m in mainlines:
        sym = m.anchor_sym.upper()
        s = market.series_map.get(sym)
        if not s:
            continue
        prof = compute_symbol_quant_profile(s, now_utc=market.fetched_at_utc, bench_series=bench_series)
        if prof.ice_veto and m.action_tone == "sage":
            alerts.append(
                QuantAlert(
                    kind="volume_price_conflict",
                    severity="high",
                    title=f"量价否决冲突：{m.id} 锚定标的 {sym}",
                    detail=(
                        f"{m.id} 定调偏进攻（{m.action}），但 {sym} 实测触发量价否决"
                        f"（{'；'.join(prof.ice_veto_reasons)}），须等待放量企稳确认后再看。"
                    ),
                    symbols=[sym],
                )
            )
        if (prof.fly_overheat or prof.fly_cmf_div) and m.action_tone == "sage":
            reason_parts = []
            if prof.zscore35 is not None and prof.zscore35 >= 1.7:
                reason_parts.append(f"35日Z值={prof.zscore35:+.2f}")
            if prof.fly_cmf_div and prof.cmf20 is not None:
                reason_parts.append(f"CMF20={prof.cmf20:+.2f}高位资金背离")
            alerts.append(
                QuantAlert(
                    kind="overheat_conflict",
                    severity="warn",
                    title=f"放飞线过热提示：{m.id}({sym})",
                    detail=(
                        f"{m.id} 处于偏进攻定调，但 {sym} 触发放飞线过热刹车"
                        f"（{' · '.join(reason_parts) or '短线偏离过大'}），严禁追高，等待回踩均线或分批止盈。"
                    ),
                    symbols=[sym],
                )
            )
        if (
            prof.smc_structure in ("BEAR_BOS", "BEAR_LH_LL")
            and not prof.liquidity_sweep_bull
            and m.action_tone == "sage"
        ):
            smc_zh = "向下破位结构" if prof.smc_structure == "BEAR_BOS" else "空头低低结构"
            alerts.append(
                QuantAlert(
                    kind="structure_conflict",
                    severity="warn",
                    title=f"SMC空头结构冲突：{m.id}({sym}) {smc_zh}",
                    detail=(
                        f"{m.id} 定调偏进攻，但 {sym} 日线结构仍为{smc_zh}（未现扫损反转信号），"
                        "谨防下跌中继反抽诱多。"
                    ),
                    symbols=[sym],
                )
            )
        if prof.atr_ratio is not None and prof.atr_ratio > VOL_SCALE_THRESHOLD:
            alerts.append(
                QuantAlert(
                    kind="high_volatility",
                    severity="info",
                    title=f"高波动降权提示：{m.id}({sym}) ATR {prof.atr_ratio:.2f}x",
                    detail=(
                        f"{sym} 当前 14 日 ATR({prof.atr_pct or 0:.1f}%) 为中长期均值的 {prof.atr_ratio:.2f} 倍（>1.5x），"
                        f"按风控纪律单笔风险预算应等比下调至约 {100.0 / prof.atr_ratio:.0f}%。"
                    ),
                    symbols=[sym],
                )
            )

    # 4. Correlation matrix sample-gap transparency (no silent zero masquerading)
    if market.corr_samples and len(market.corr_samples) == len(market.corr_labels):
        gap_pairs: list[str] = []
        labels = market.corr_labels
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                if market.corr_samples[i][j] < 8:
                    gap_pairs.append(f"{labels[i]}/{labels[j]}({market.corr_samples[i][j]}日)")
        if gap_pairs:
            alerts.append(
                QuantAlert(
                    kind="data_gap",
                    severity="info",
                    title="跨资产相关矩阵存在样本不足配对",
                    detail=f"以下配对共同交易日不足 8 日，矩阵中 0.00 仅作占位而非无相关：{'、'.join(gap_pairs[:4])}。",
                    symbols=[],
                )
            )

    return alerts[:8]


def filter_quality_movers(movers: list[ScreenerMover]) -> list[ScreenerMover]:
    """Filter Yahoo screener movers using quant-research-desk penny/crypto blacklist rules."""
    out: list[ScreenerMover] = []
    for m in movers:
        if is_crypto_observation_only(m.sym):
            continue
        if m.price is None or m.price < US_MIN_PRICE_FLOOR:
            continue
        if m.volume is not None and m.price * m.volume < US_MIN_DOLLAR_VOL_20D:
            continue
        out.append(m)
    return out


_RRG_ZH_MAP = {
    "LEADING": "领涨",
    "IMPROVING": "改善",
    "WEAKENING": "走弱",
    "LAGGING": "落后",
    "NEUTRAL": "中性",
}


def _settled_daily_series(s: Any, today_et_iso: str) -> Any:
    """Return a settled prior-close view of `SymbolSeries` excluding today's in-progress intraday bar."""
    dates = list(getattr(s, "dates", None) or ())
    closes = list(getattr(s, "closes", None) or ())
    n = len(closes)
    from dataclasses import replace as _dc_replace

    if n >= 26 and len(dates) == n and str(dates[-1])[:10] == today_et_iso:
        def _trim(seq: list[float]) -> list[float]:
            return seq[:-1] if len(seq) == n else seq

        rem_closes = closes[:-1]
        rem_dates = dates[:-1]
    else:
        rem_closes = closes
        rem_dates = dates

    m_len = len(rem_closes)
    q_orig = getattr(s, "quote", None)
    if q_orig is not None and m_len >= 1:
        c_last = float(rem_closes[-1])
        c_prev = float(rem_closes[-2]) if m_len >= 2 else None
        c_r5 = float(rem_closes[-6]) if m_len >= 6 else None
        c_r20 = float(rem_closes[-21]) if m_len >= 21 else None
        chg_1d = round(((c_last / c_prev) - 1.0) * 100.0, 2) if (c_prev and c_prev > 0) else q_orig.chg
        r5_v = round(((c_last / c_r5) - 1.0) * 100.0, 2) if (c_r5 and c_r5 > 0) else q_orig.r5
        r20_v = round(((c_last / c_r20) - 1.0) * 100.0, 2) if (c_r20 and c_r20 > 0) else q_orig.r20
        settled_d = str(rem_dates[-1])[:10] if rem_dates else q_orig.tsUtc
        q_settled = q_orig.model_copy(
            update={
                "price": c_last,
                "chg": chg_1d,
                "r5": r5_v,
                "r20": r20_v,
                "ahPrice": None,
                "ahChg": None,
                "ahSession": None,
                "ahTradeDate": None,
                "ahSource": None,
                "ahTsUtc": None,
                "tsUtc": settled_d,
            }
        )
    elif q_orig is not None:
        q_settled = q_orig.model_copy(
            update={
                "ahPrice": None,
                "ahChg": None,
                "ahSession": None,
                "ahTradeDate": None,
                "ahSource": None,
                "ahTsUtc": None,
            }
        )
    else:
        q_settled = None

    if m_len != n:
        def _trim_bar(seq: list[float]) -> list[float]:
            return seq[:-1] if len(seq) == n else seq

        return _dc_replace(
            s,
            dates=rem_dates,
            closes=rem_closes,
            opens=_trim_bar(list(getattr(s, "opens", None) or ())),
            highs=_trim_bar(list(getattr(s, "highs", None) or ())),
            lows=_trim_bar(list(getattr(s, "lows", None) or ())),
            volumes=_trim_bar(list(getattr(s, "volumes", None) or ())),
            adj_closes=_trim_bar(list(getattr(s, "adj_closes", None) or ())),
            quote=q_settled,
        )
    if q_settled is not q_orig:
        return _dc_replace(s, quote=q_settled)
    return s


def _unsettled_intraday_trim_date(market: MarketSnapshot) -> str:
    """Return today's ET ISO date ONLY while today's regular cash bar is still in progress;
    once the regular US close has passed (e.g. 16:00-21:00 ET AFTER_HOURS / REBALANCE_WINDOW
    or non-trading days), return '__NO_TRIM__' so completed daily close bars are NEVER trimmed."""
    from src.config import get_market_close, is_us_trading_day

    sess_now = str(getattr(getattr(market, "live", None), "marketSession", "") or "").strip().upper()
    et_now = market.fetched_at_utc.astimezone(TZ_ET)
    today_et = et_now.date()
    if sess_now == "INTRADAY":
        return today_et.isoformat()
    if is_us_trading_day(today_et) and et_now.time() < get_market_close(today_et):
        return today_et.isoformat()
    return "__NO_TRIM__"


def build_settled_daily_market_snapshot(market: MarketSnapshot) -> MarketSnapshot:
    """Build a settled prior-close MarketSnapshot view so daily prompt sections stay 100% prefix-cached all day."""
    from dataclasses import replace as _dc_replace
    from src.ingestion.market_data import _build_corr_matrix_with_samples, _build_linkage_trend

    trim_iso = _unsettled_intraday_trim_date(market)

    settled_smap: dict[str, Any] = {}
    any_trimmed = False
    for sym, ser in (market.series_map or {}).items():
        s_set = _settled_daily_series(ser, trim_iso)
        if len(getattr(s_set, "closes", ()) or ()) != len(getattr(ser, "closes", ()) or ()):
            any_trimmed = True
        settled_smap[sym] = s_set

    settled_quotes = []
    for q in market.live.quotes:
        s_set = settled_smap.get(q.sym)
        if s_set is not None and getattr(s_set, "quote", None) is not None:
            settled_quotes.append(s_set.quote)
        else:
            settled_quotes.append(
                q.model_copy(
                    update={
                        "ahPrice": None,
                        "ahChg": None,
                        "ahSession": None,
                        "ahTradeDate": None,
                        "ahSource": None,
                        "ahTsUtc": None,
                    }
                )
            )
    settled_live = market.live.model_copy(
        update={
            "marketSession": "OFF_HOURS",
            "session_rotation": None,
            "quotes": settled_quotes,
            "count": len(settled_quotes),
        }
    )
    corr_mat = market.corr_matrix
    corr_smp = market.corr_samples
    link_tr = market.linkage_trend
    if any_trimmed and settled_smap:
        corr_mat, corr_smp = _build_corr_matrix_with_samples(settled_smap)
        link_tr = _build_linkage_trend(settled_smap, market.fetched_at_utc)

    snap = _dc_replace(
        market,
        live=settled_live,
        series_map=settled_smap,
        corr_matrix=corr_mat,
        corr_samples=corr_smp,
        linkage_trend=link_tr,
    )
    if hasattr(snap, "_quote_index"):
        object.__setattr__(snap, "_quote_index", {q.sym: q for q in settled_quotes})
    return snap


def format_intraday_quant_overlay_lines(
    market: MarketSnapshot,
    symbols: tuple[str, ...],
) -> list[str]:
    """Emit compact live intraday/extended gate deltas for Section 4d so Section 4b stays 100% prefix-cached all day."""
    sess_now = str(getattr(market.live, "marketSession", "") or "").upper()
    is_intraday = sess_now == "INTRADAY"
    trim_iso = _unsettled_intraday_trim_date(market) if is_intraday else "__NO_TRIM__"
    bench_live = market.series_map.get("SPY")
    bench_settled = _settled_daily_series(bench_live, trim_iso) if bench_live is not None else None
    gate_lbl = "盘中实时门控" if is_intraday else "实时量价门控"
    out: list[str] = []
    for sym in symbols:
        s = market.series_map.get(sym)
        if not s or not s.quote or s.quote.price is None:
            continue
        p_live = compute_symbol_quant_profile(s, now_utc=market.fetched_at_utc if is_intraday else None, bench_series=bench_live)
        s_settled = _settled_daily_series(s, trim_iso)
        p_settled = compute_symbol_quant_profile(s_settled, now_utc=None, bench_series=bench_settled)
        bits: list[str] = []
        if s.quote.chg is not None and math.isfinite(s.quote.chg):
            chg_v = float(s.quote.chg)
            if chg_v <= -3.5:
                bits.append(f"1D={chg_v:+.2f}%[单日急跌·禁写逆市/抗跌]")
            elif chg_v <= -2.0:
                bits.append(f"1D={chg_v:+.2f}%[当日走弱·禁写逆市]")
            elif chg_v >= 6.5:
                bits.append(f"1D={chg_v:+.2f}%[单日急涨·防追高]")
        if (
            not is_intraday
            and sess_now in {"NIGHT_SESSION", "PRE_MARKET", "AFTER_HOURS"}
            and str(getattr(s.quote, "ahSession", "") or "").upper() == sess_now
            and s.quote.ahChg is not None
            and math.isfinite(s.quote.ahChg)
        ):
            ah_c = float(s.quote.ahChg)
            ext_cn = {"NIGHT_SESSION": "23H夜盘", "PRE_MARKET": "盘前", "AFTER_HOURS": "盘后"}[sess_now]
            if ah_c <= -3.0:
                bits.append(f"{ext_cn}={ah_c:+.2f}%[扩展盘急挫·防跳空破位]")
            elif ah_c >= 5.0:
                bits.append(f"{ext_cn}={ah_c:+.2f}%[扩展盘急拉·忌盲追]")
        if is_intraday:
            if (
                p_live.above_bbi is not None
                and p_settled.above_bbi is not None
                and p_live.above_bbi != p_settled.above_bbi
                and p_live.bbi is not None
            ):
                bits.append(f"盘中BBI翻转={'站上' if p_live.above_bbi else '跌破'}{p_live.bbi}")
            if p_live.vol_ratio is not None and (p_live.vol_ratio >= 1.25 or p_live.vol_ratio <= 0.65):
                v_suf = "(推算)" if p_live.vol_projected else ""
                bits.append(f"盘中量比{p_live.vol_ratio:.2f}x{v_suf}")
            if p_live.ice_veto:
                bits.append(f"【盘中量价否决: {'；'.join(p_live.ice_veto_reasons)}】")
            if (p_live.fly_overheat or p_live.fly_cmf_div) and not (p_settled.fly_overheat or p_settled.fly_cmf_div):
                bits.append(f"盘中放飞过热(Z{p_live.zscore35 or 0:+.1f}/CMF{p_live.cmf20 or 0:+.2f})")
        if bits:
            out.append(f"  {sym}({gate_lbl}): {' '.join(bits)}")
    return out


def format_quant_briefing_lines(
    market: MarketSnapshot,
    fred_metrics: dict[str, tuple[str, float]] | None = None,
    symbols: tuple[str, ...] | None = None,
    sec_fundamentals: dict[str, dict[str, Any]] | None = None,
    fred_history: dict[str, list[tuple[str, float]]] | None = None,
    *,
    settled_daily_only: bool = False,
) -> list[str]:
    """Format compact, deterministic quant signals split into static daily profiles (4b) and live macro/RRG (4c)."""
    trim_iso = _unsettled_intraday_trim_date(market)
    raw_bench = market.series_map.get("SPY")
    bench_series = _settled_daily_series(raw_bench, trim_iso) if (settled_daily_only and raw_bench is not None) else raw_bench
    sec_f = sec_fundamentals or {}
    target_syms = symbols or (
        "SPY", "QQQ", "TLT", "ITB", "XLP", "XLE", "XLU",
        "NVDA", "AVGO", "TSM", "ASML", "AMD", "LITE", "SOXX", "SMH",
        "IREN", "NBIS", "CRWV", "LMT", "COIN", "MSTR",
    )
    lines: list[str] = [
        "\n=== 4b. 量化团队确定性风控与量价门控（严格因果 · 实测计算） ===",
        "  核心标的量化诊断(默认量价通过，仅标否决):",
    ]
    for sym in target_syms:
        s = market.series_map.get(sym)
        if not s or not s.quote or s.quote.price is None:
            continue
        s_use = _settled_daily_series(s, trim_iso) if settled_daily_only else s
        p = compute_symbol_quant_profile(
            s_use,
            now_utc=None if settled_daily_only else market.fetched_at_utc,
            bench_series=bench_series,
        )
        parts: list[str] = []
        if not settled_daily_only and s.quote.chg is not None and math.isfinite(s.quote.chg):
            chg_v = float(s.quote.chg)
            chg_tag = ""
            if chg_v <= -3.5:
                chg_tag = "[单日急跌·禁写逆市/抗跌]"
            elif chg_v <= -2.0:
                chg_tag = "[当日走弱·禁写逆市]"
            elif chg_v >= 6.5:
                chg_tag = "[单日急涨·防追高]"
            if chg_tag:
                parts.append(f"1D={chg_v:+.2f}%{chg_tag}")
        if p.bbi is not None and p.above_bbi is not None:
            parts.append(f"BBI={p.bbi}({'上方' if p.above_bbi else '下方'})")
        if p.macd_state is not None:
            m_cn = {"bull": "多", "bear": "空", "neutral": "中"}[p.macd_state]
            parts.append(f"M:{m_cn}")
        if p.atr14 is not None and p.atr_pct is not None:
            ratio_txt = f"/{p.atr_ratio:.1f}x" if p.atr_ratio is not None else ""
            parts.append(f"ATR{p.atr14}({p.atr_pct:.1f}%{ratio_txt})")
        if p.vol_ratio is not None:
            v_suf = "(推算)" if p.vol_projected else ""
            parts.append(f"量比{p.vol_ratio:.2f}x{v_suf}")
        if p.resid_ir60 is not None:
            parts.append(f"IR{p.resid_ir60:+.2f}")
        if p.clenow_r2 is not None and p.clenow_r2 >= 0.5:
            parts.append(f"R2={p.clenow_r2:.2f}")
        if p.smc_structure:
            smc_tag = f"SMC:{p.smc_structure}" + ("+Spring" if p.liquidity_sweep_bull else "")
            parts.append(smc_tag)
        if p.vcp_squeeze:
            parts.append("VCP")
        if p.pocket_pivot:
            parts.append("口袋支点")
        if p.bottom_volume_ignition:
            parts.append("★底部强势放量")
        if p.fly_overheat or p.fly_cmf_div:
            parts.append(f"放飞过热(Z{p.zscore35 or 0:+.1f}/CMF{p.cmf20 or 0:+.2f})")
        if p.avwap_low60 is not None or p.poc_90d is not None:
            cost_bits = []
            if p.avwap_low60 is not None:
                cost_bits.append(f"AVWAP{p.avwap_low60}")
            if p.poc_90d is not None:
                ov = f"/套{p.overhead_supply_pct:.0f}%" if p.overhead_supply_pct is not None else ""
                price_now = (
                    float(s_use.closes[-1])
                    if (settled_daily_only and s_use.closes)
                    else float(s.quote.price)
                )
                atr_pct_dec = (
                    float(p.atr14) / price_now
                    if (price_now > 0 and p.atr14 is not None and math.isfinite(p.atr14) and 0 < float(p.atr14) < price_now * 0.25)
                    else (
                        float(p.atr_pct) / 100.0
                        if (p.atr_pct is not None and math.isfinite(p.atr_pct) and p.atr_pct > 0)
                        else 0.04
                    )
                )
                if price_now > 0 and p.poc_90d > price_now * (1.0 + tactical_ruler_max_up_pct(atr_pct_dec)):
                    cost_bits.append(f"远端POC{p.poc_90d}{ov}[中期阻力·禁填accel]")
                else:
                    cost_bits.append(f"POC{p.poc_90d}{ov}")
            parts.append(" ".join(cost_bits))
        if p.ice_veto:
            parts.append(f"【量价否决: {'；'.join(p.ice_veto_reasons)}】")
        fund = sec_f.get(sym)
        if fund and fund.get("quality_grade"):
            f_bits = [f"SEC={fund['quality_grade']}"]
            if fund.get("roe_pct") is not None:
                f_bits.append(f"ROE{fund['roe_pct']:.0f}%")
            if fund.get("rev_yoy_pct") is not None:
                f_bits.append(f"Rev{fund['rev_yoy_pct']:+.0f}%")
            parts.append("(" + "/".join(f_bits) + ")")
        if parts:
            lines.append(f"  {sym}: {' '.join(parts)}")

    eff_macro_market = build_settled_daily_market_snapshot(market) if settled_daily_only else market
    macro_env = evaluate_macro_environment(eff_macro_market, fred_metrics=fred_metrics)
    lines.extend([
        "\n=== 4c. 量化宏观风控环境与JdK RRG板块轮动 ===",
        f"  宏观风控环境: {macro_env.label}",
        f"  利率/信用/广度明细: {' | '.join(macro_env.details)}",
    ])
    if macro_env.vix_term_ratio is not None:
        lines.append(
            f"  波动率期限结构: VIX/VIX3M = {macro_env.vix_term_ratio:.3f} "
            f"({'现货倒挂·急性对冲压力' if macro_env.vix_term_ratio >= 1.0 else '正斜率·未倒挂'})"
        )
    if macro_env.rate_spread_10y_3m is not None:
        lines.append(f"  短长端利差: 10Y-3M (^TNX-^IRX) = {macro_env.rate_spread_10y_3m:+.2f}%")

    try:
        from src.research.macro_regime_signals import (
            build_macro_regime_signals,
            format_macro_regime_prompt_lines,
        )

        m_reg = build_macro_regime_signals(eff_macro_market, fred_metrics=fred_metrics, fred_history=fred_history)
        lines.extend(format_macro_regime_prompt_lines(m_reg))
    except Exception:
        pass

    # Sector RRG relative rotation summary
    rrg_map = compute_theme_rrg_map(eff_macro_market)
    if rrg_map:
        rrg_parts = [
            f"{name}:{_RRG_ZH_MAP.get(info['quadrant'], info['quadrant'])}(RS={info['rs_ratio']:.1f}/Mom={info['rs_momentum']:.1f})"
            for name, info in rrg_map.items()
        ]
        lines.append(f"  JdK RRG 板块轮动象限(vs SPY): {' | '.join(rrg_parts)}")

    return lines


def is_clean_pivot_base(
    profile: Any,
    drawdown_52w_pct: float | None = None,
) -> bool:
    """v5.2 Conditional Clean-Pivot Gate for VCP / Pocket-Pivot exemptions.

    - Requires `(vcp_squeeze or pocket_pivot)`, `above_bbi is True`, and `not ice_veto`.
    - Non-negative 60d residual (`resid_ir60 is None or resid_ir60 >= 0.0`) passes directly.
    - Negative 60d residual (`resid_ir60 < 0.0`) ONLY qualifies when the pivot base is structurally clean:
      1) Shallow/moderate drawdown (`< 25.0%`), blocking brief pauses in deep fallen knives;
      2) Non-BEAR SMC structure (`not BEAR_LH_LL` / `BEAR_BOS`);
      3) Holding at/above MA35 (`zscore35 is None or zscore35 >= 0.0`);
      4) Controlled overhead trapped supply (`<= 45.0%`) OR confirmed Spring reclaim (`liquidity_sweep_bull`).
    """
    if profile is None:
        return False
    if bool(getattr(profile, "ice_veto", False)):
        return False
    if getattr(profile, "above_bbi", None) is not True:
        return False
    if not (bool(getattr(profile, "vcp_squeeze", False)) or bool(getattr(profile, "pocket_pivot", False))):
        return False
    ir60 = getattr(profile, "resid_ir60", None)
    if ir60 is None or ir60 >= 0.0:
        return True
    if drawdown_52w_pct is not None and drawdown_52w_pct >= 25.0:
        return False
    smc = str(getattr(profile, "smc_structure", "") or "")
    if smc.startswith("BEAR_"):
        return False
    z35 = getattr(profile, "zscore35", None)
    if z35 is not None and z35 < 0.0:
        return False
    supply = getattr(profile, "overhead_supply_pct", None)
    spring = bool(getattr(profile, "liquidity_sweep_bull", False))
    if supply is not None and supply > 45.0 and not spring:
        return False
    return True

