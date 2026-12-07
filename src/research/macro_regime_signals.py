"""Wave 2 Deterministic Macro Water-Temperature & Cross-Asset Regime Signals.

Implements strictly causal, zero-execution macro regime modules for 《美股交易台》
and read-only disk bridging to 《筛选台》:
- #74 VIX/VIX3M Term Structure (Signal-Only 3-tier: normal <1.00 / amber 1.00-1.05 / red >=1.05 or VIX>=28)
- #73* Treasury Yield Curve Slope (2Y-10Y & 3M-10Y) + 4-Quadrant State Machine + Recession Steepening Alert
- #46 Dual Momentum GEM (2022 inflation-safe with BIL/GLD fallback) + #50 60D Stock-Bond Correlation
- #29 Cross-Asset Composite TSMOM (1M/3M/12M excess over T-Bill) + #27 Wilder ADX(14) trend strength tag

HARD SAFETY BOUNDARY: Research & macro observation only — NEVER contains any short-VIX,
inverse volatility ETP, or live order execution logic.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.config import SYMBOL_NAME_MAP, format_utc_iso
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.models.schemas import (
    GemRotationSignal,
    MacroRegimeSignals,
    TsmomAssetSignal,
    VixTermSignal,
    YieldCurveRegime,
)

# Strictly 12 non-crypto macro cross-asset proxies for #29 TSMOM & #27 ADX
TSMOM_MACRO_PROXIES: tuple[str, ...] = (
    "^GSPC",
    "QQQ",
    "VXUS",
    "TLT",
    "AGG",
    "HYG",
    "GLD",
    "SI=F",
    "HG=F",
    "BZ=F",
    "JPY=X",
    "XLE",
)

QUADRANT_LABELS_CN: dict[str, str] = {
    "bull_steepener": "牛陡（短端急降·衰退/降息定价）",
    "bear_steepener": "熊陡（长端急升·通胀/财政溢价）",
    "bull_flattener": "牛平（长端下行·增长放缓避险）",
    "bear_flattener": "熊平（短端上行·紧缩加息压制）",
    "neutral": "曲线平稳（20日变动 < 5bps）",
    "pending": "数据待补",
}


def _finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def compute_wilder_adx_latest(
    series: SymbolSeries | None,
    period: int = 14,
) -> tuple[float | None, float | None, float | None, str]:
    """#27 Strictly causal Wilder-smoothed ADX(14), +DI(14), -DI(14) & Chinese trend label."""
    if series is None or len(series.closes) < period * 2 + 2:
        return None, None, None, ""
    close = np.asarray(series.closes, dtype=float)
    high = np.asarray(series.highs, dtype=float) if len(series.highs) == len(close) else close.copy()
    low = np.asarray(series.lows, dtype=float) if len(series.lows) == len(close) else close.copy()
    if not (np.all(np.isfinite(close)) and np.all(np.isfinite(high)) and np.all(np.isfinite(low))):
        return None, None, None, ""

    n = len(close)
    tr = np.zeros(n, dtype=float)
    plus_dm = np.zeros(n, dtype=float)
    minus_dm = np.zeros(n, dtype=float)
    for i in range(1, n):
        up_move = high[i] - high[i - 1]
        dn_move = low[i - 1] - low[i]
        plus_dm[i] = up_move if (up_move > dn_move and up_move > 0.0) else 0.0
        minus_dm[i] = dn_move if (dn_move > up_move and dn_move > 0.0) else 0.0
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )

    # Exact Wilder RMA smoothing
    atr_w = float(np.sum(tr[1 : period + 1]))
    pdm_w = float(np.sum(plus_dm[1 : period + 1]))
    mdm_w = float(np.sum(minus_dm[1 : period + 1]))

    dx_vals: list[float] = []
    last_pdi = 0.0
    last_mdi = 0.0
    for i in range(period + 1, n):
        atr_w = atr_w - (atr_w / period) + tr[i]
        pdm_w = pdm_w - (pdm_w / period) + plus_dm[i]
        mdm_w = mdm_w - (mdm_w / period) + minus_dm[i]
        if atr_w > 1e-12:
            pdi = 100.0 * (pdm_w / atr_w)
            mdi = 100.0 * (mdm_w / atr_w)
            last_pdi, last_mdi = pdi, mdi
            di_sum = pdi + mdi
            dx = 100.0 * abs(pdi - mdi) / di_sum if di_sum > 1e-12 else 0.0
            dx_vals.append(dx)

    if len(dx_vals) < period:
        return None, None, None, ""

    adx = float(np.mean(dx_vals[:period]))
    for dx in dx_vals[period:]:
        adx = ((adx * (period - 1)) + dx) / period

    if not math.isfinite(adx):
        return None, None, None, ""
    adx_r = round(adx, 1)
    pdi_r = round(last_pdi, 1)
    mdi_r = round(last_mdi, 1)
    if adx_r < 20.0:
        lbl = "弱震荡"
    else:
        dir_cn = "上行" if pdi_r > mdi_r else ("下行" if mdi_r > pdi_r else "")
        if adx_r >= 35.0:
            lbl = f"强{dir_cn}趋势" if dir_cn else "强趋势"
        else:
            lbl = f"{dir_cn}趋势确立" if dir_cn else "趋势确立"
    return adx_r, pdi_r, mdi_r, lbl


def evaluate_vix_term_signal(market: MarketSnapshot) -> VixTermSignal:
    """#74 Unified 3-tier VIX/VIX3M signal leg (strictly observation-only, zero short-VIX)."""
    q_vix = market.get_quote("^VIX")
    q_vix3m = market.get_quote("^VIX3M")
    vix = _finite(q_vix.price) if q_vix else None
    vix3m = _finite(q_vix3m.price) if q_vix3m else None
    ratio = round(vix / vix3m, 3) if (vix is not None and vix3m is not None and vix3m > 0) else None

    if ratio is None and vix is None:
        return VixTermSignal()

    if (ratio is not None and ratio >= 1.05) or (vix is not None and vix >= 28.0):
        return VixTermSignal(
            vix=round(vix, 2) if vix is not None else None,
            vix3m=round(vix3m, 2) if vix3m is not None else None,
            ratio=ratio,
            status="red_crisis",
            label="红灯 · 期限深度倒挂/恐慌熔断",
            budget_cap_pct=30,
        )
    if (ratio is not None and ratio >= 1.00) or (vix is not None and vix >= 22.0):
        return VixTermSignal(
            vix=round(vix, 2) if vix is not None else None,
            vix3m=round(vix3m, 2) if vix3m is not None else None,
            ratio=ratio,
            status="amber_inverted",
            label="橙灯 · 期限倒挂/波动升温",
            budget_cap_pct=50,
        )
    return VixTermSignal(
        vix=round(vix, 2) if vix is not None else None,
        vix3m=round(vix3m, 2) if vix3m is not None else None,
        ratio=ratio,
        status="normal",
        label="绿灯 · 正斜率正常",
        budget_cap_pct=100,
    )


def evaluate_yield_curve_regime(
    market: MarketSnapshot,
    fred_metrics: dict[str, tuple[str, float]] | None = None,
    fred_history: dict[str, list[tuple[str, float]]] | None = None,
) -> YieldCurveRegime:
    """#73* Yield Curve 2Y-10Y / 3M-10Y Slope & 4-Quadrant State Machine (Signal-Only Strip)."""
    fred = fred_metrics or {}
    fhist = fred_history or {}

    q_tnx = market.get_quote("^TNX")
    q_irx = market.get_quote("^IRX")
    y10_fred = _finite(fred["DGS10"][1]) if "DGS10" in fred else None
    y2_fred = _finite(fred["DGS2"][1]) if "DGS2" in fred else None
    y3m_fred = _finite(fred["DGS3MO"][1]) if "DGS3MO" in fred else None
    t10y2y_fred = _finite(fred["T10Y2Y"][1]) if "T10Y2Y" in fred else None
    t10y3m_fred = _finite(fred["T10Y3M"][1]) if "T10Y3M" in fred else None

    y10 = y10_fred if y10_fred is not None else (_finite(q_tnx.price) if q_tnx else None)
    y2 = y2_fred

    # Keep y10, y3m, and spread_10_3m strictly source-consistent (avoid mixing FRED DGS10 with Yahoo ^IRX).
    if y10_fred is not None and t10y3m_fred is not None:
        spread_10_3m = round(t10y3m_fred, 2)
        y3m = round(y3m_fred, 2) if (y3m_fred is not None and abs((y10_fred - y3m_fred) - t10y3m_fred) <= 0.03) else round(y10_fred - t10y3m_fred, 2)
    elif y10_fred is not None and y3m_fred is not None:
        y3m = round(y3m_fred, 2)
        spread_10_3m = round(y10_fred - y3m_fred, 2)
    else:
        y3m = _finite(q_irx.price) if q_irx else None
        if t10y3m_fred is not None and y10_fred is None and y3m is None:
            spread_10_3m = round(t10y3m_fred, 2)
        else:
            y10_yahoo = _finite(q_tnx.price) if q_tnx else y10
            spread_10_3m = round(y10_yahoo - y3m, 2) if (y10_yahoo is not None and y3m is not None) else (round(t10y3m_fred, 2) if t10y3m_fred is not None else None)

    spread_10_2 = (
        round(t10y2y_fred, 2)
        if t10y2y_fred is not None
        else (round(y10 - y2, 2) if (y10 is not None and y2 is not None) else None)
    )

    # Determine 20D spread & 10Y yield deltas + 120D min spread
    delta_spread_20d: float | None = None
    delta_y10_20d: float | None = None
    min_spread_120d: float | None = None
    source = "FRED" if ("T10Y2Y" in fred or "DGS2" in fred) else "Yahoo(^TNX/^IRX)"

    # Clean & sort FRED history strictly ascending with finite values only
    def _clean_hist(raw: list[tuple[str, float]]) -> list[float]:
        valid = [(str(d), float(v)) for d, v in raw if _finite(v) is not None]
        valid.sort(key=lambda x: x[0])
        return [v for _, v in valid]

    sp_vals = _clean_hist(fhist.get("T10Y2Y") or fhist.get("T10Y3M") or [])
    y10_vals = _clean_hist(fhist.get("DGS10") or [])
    if len(sp_vals) >= 21:
        delta_spread_20d = round(sp_vals[-1] - sp_vals[-21], 2)
        min_spread_120d = round(min(sp_vals[-min(120, len(sp_vals)) :]), 2)
    if len(y10_vals) >= 21:
        delta_y10_20d = round(y10_vals[-1] - y10_vals[-21], 2)

    # Graceful fallback to Yahoo ^TNX & ^IRX daily closes (strictly finite filtered!)
    if delta_spread_20d is None or delta_y10_20d is None:
        s_tnx = market.series_map.get("^TNX")
        s_irx = market.series_map.get("^IRX")
        if s_tnx:
            tnx_clean = [float(v) for v in s_tnx.closes if _finite(v) is not None]
            if len(tnx_clean) >= 21 and delta_y10_20d is None:
                delta_y10_20d = round(tnx_clean[-1] - tnx_clean[-21], 2)
            if s_irx and len(s_tnx.dates) == len(s_tnx.closes) and len(s_irx.dates) == len(s_irx.closes):
                df_y = pd.DataFrame(
                    {
                        "y10": pd.Series(pd.to_numeric(s_tnx.closes, errors="coerce"), index=s_tnx.dates, dtype=float),
                        "y3m": pd.Series(pd.to_numeric(s_irx.closes, errors="coerce"), index=s_irx.dates, dtype=float),
                    }
                ).replace([np.inf, -np.inf], np.nan).dropna()
                if len(df_y) >= 21:
                    sp_s = df_y["y10"] - df_y["y3m"]
                    if delta_spread_20d is None:
                        delta_spread_20d = round(float(sp_s.iloc[-1] - sp_s.iloc[-21]), 2)
                    if min_spread_120d is None:
                        min_spread_120d = round(float(sp_s.iloc[-min(120, len(sp_s)) :].min()), 2)

    active_spread = spread_10_2 if spread_10_2 is not None else spread_10_3m
    if active_spread is None:
        return YieldCurveRegime(source="DATA_PENDING", summary="收益率曲线数据暂缺（DATA_PENDING）")

    quadrant: str = "neutral"
    if delta_spread_20d is not None and delta_y10_20d is not None:
        if abs(delta_spread_20d) < 0.05:
            quadrant = "neutral"
        elif delta_spread_20d > 0 and delta_y10_20d < 0:
            quadrant = "bull_steepener"
        elif delta_spread_20d > 0 and delta_y10_20d >= 0:
            quadrant = "bear_steepener"
        elif delta_spread_20d < 0 and delta_y10_20d < 0:
            quadrant = "bull_flattener"
        else:
            quadrant = "bear_flattener"

    recession_alert = bool(
        quadrant == "bull_steepener"
        and min_spread_120d is not None
        and min_spread_120d <= -0.10
        and delta_spread_20d is not None
        and delta_spread_20d >= 0.25
    )

    bits: list[str] = []
    if spread_10_2 is not None:
        bits.append(f"10Y-2Y={spread_10_2:+.2f}%")
    if spread_10_3m is not None:
        bits.append(f"10Y-3M={spread_10_3m:+.2f}%")
    if delta_spread_20d is not None:
        bits.append(f"20D斜率变化{delta_spread_20d:+.2f}%")
    if recession_alert:
        bits.append("触发【深度倒挂后急速牛陡】衰退先导警报")

    return YieldCurveRegime(
        y10=round(y10, 2) if y10 is not None else None,
        y2=round(y2, 2) if y2 is not None else None,
        y3m=round(y3m, 2) if y3m is not None else None,
        spread_10y_2y=round(spread_10_2, 2) if spread_10_2 is not None else None,
        spread_10y_3m=round(spread_10_3m, 2) if spread_10_3m is not None else None,
        delta_spread_20d=delta_spread_20d,
        delta_y10_20d=delta_y10_20d,
        min_spread_120d=min_spread_120d,
        quadrant=quadrant,  # type: ignore[arg-type]
        quadrant_cn=QUADRANT_LABELS_CN.get(quadrant, "曲线平稳"),
        recession_steepening_alert=recession_alert,
        source=source,
        summary=" · ".join(bits),
    )


def _trailing_return_pct(series: SymbolSeries | None, lookback: int) -> tuple[float | None, int]:
    """Return (pct_return, actual_lookback_bars) strictly using closed bars."""
    if series is None or len(series.closes) < 22:
        return None, 0
    closes = [c for c in series.closes if c is not None and math.isfinite(c) and c > 0]
    if len(closes) < 22:
        return None, 0
    eff = min(lookback, len(closes) - 1)
    base = closes[-1 - eff]
    if base <= 0:
        return None, 0
    return round(((closes[-1] / base) - 1.0) * 100.0, 2), eff


def _compute_stock_bond_corr_60d(market: MarketSnapshot) -> tuple[float | None, bool]:
    """#50 60D SPY-TLT correlation & inflation/rate-shock regime detector."""
    s_spy = market.series_map.get("SPY") or market.series_map.get("^GSPC")
    s_tlt = market.series_map.get("TLT")
    if not s_spy or not s_tlt or len(s_spy.dates) < 35 or len(s_tlt.dates) < 35:
        return None, False
    df = pd.DataFrame(
        {
            "spy": pd.Series(s_spy.closes, index=s_spy.dates, dtype=float),
            "tlt": pd.Series(s_tlt.closes, index=s_tlt.dates, dtype=float),
        }
    ).dropna()
    if len(df) < 35:
        return None, False
    rets = df.pct_change().dropna().tail(60)
    if len(rets) < 25:
        return None, False
    corr = _finite(rets["spy"].corr(rets["tlt"]))
    if corr is None:
        return None, False
    corr_r = round(corr, 3)

    tnx_above_ma20 = False
    s_tnx = market.series_map.get("^TNX")
    if s_tnx:
        tnx_fin = [float(v) for v in s_tnx.closes if _finite(v) is not None]
        if len(tnx_fin) >= 20:
            tnx_above_ma20 = tnx_fin[-1] >= (sum(tnx_fin[-20:]) / 20.0)
    shock = bool(corr_r > 0.25 and tnx_above_ma20)
    return corr_r, shock


def evaluate_dual_momentum_gem(market: MarketSnapshot) -> GemRotationSignal:
    """#46 Dual Momentum GEM (2022 Inflation-Safe: BIL/GLD fallback when both stocks & bonds lag cash)."""
    s_spy = market.series_map.get("SPY") or market.series_map.get("^GSPC")
    s_intl = market.series_map.get("VXUS") or market.series_map.get("EFA")
    s_agg = market.series_map.get("AGG") or market.series_map.get("TLT")
    s_gld = market.series_map.get("GLD") or market.series_map.get("GC=F")
    s_bil = market.series_map.get("BIL")

    q_irx = market.get_quote("^IRX")
    rf_ann = _finite(q_irx.price) if q_irx else None  # percentage e.g. 4.15

    spy_r, spy_lb = _trailing_return_pct(s_spy, 252)
    intl_r, intl_lb = _trailing_return_pct(s_intl, 252)
    agg_r, agg_lb = _trailing_return_pct(s_agg, 252)
    gld_r, gld_lb = _trailing_return_pct(s_gld, 252)
    bil_r, bil_lb = _trailing_return_pct(s_bil, 252)

    sb_corr, inf_shock = _compute_stock_bond_corr_60d(market)

    if spy_r is None:
        return GemRotationSignal(
            stock_bond_corr_60d=sb_corr,
            inflation_rate_shock=inf_shock,
            summary="SPY 序列不足，GEM 待补",
        )

    horizon = spy_lb
    min_matched_lb = max(21, int(horizon * 0.80))
    # Enforce matched lookback horizon across all GEM legs (never compare 25D vs 252D!)
    if intl_lb < min_matched_lb:
        intl_r = None
    if agg_lb < min_matched_lb:
        agg_r = None
    if gld_lb < min_matched_lb:
        gld_r = None
    # Risk-free return over matched horizon
    if bil_r is not None and bil_lb >= min_matched_lb:
        rf_horizon_pct = bil_r
    elif rf_ann is not None:
        rf_horizon_pct = round(rf_ann * (horizon / 252.0), 2)
    else:
        rf_horizon_pct = 0.0

    best_eq_ret = spy_r if (intl_r is None or spy_r >= intl_r) else intl_r
    if best_eq_ret > rf_horizon_pct:
        if intl_r is not None and intl_r > spy_r:
            state = "INTL_EQUITY"
            label = "轮动海外（VXUS 相对+绝对动量占优）"
            def_pick = "NONE"
        else:
            state = "US_EQUITY"
            label = "进攻美股（SPY 相对+绝对动量占优）"
            def_pick = "NONE"
    else:
        # Equities below cash hurdle -> 2022 inflation-safe bond/gold vs cash check
        agg_ok = agg_r is not None and agg_r > rf_horizon_pct and not inf_shock
        gld_ok = gld_r is not None and gld_r > rf_horizon_pct
        if agg_ok and (not gld_ok or (agg_r or -999) >= (gld_r or -999)):
            state = "DEFENSIVE_BOND_GOLD"
            label = "防守债金（权益转弱·债市占优）"
            def_pick = "AGG"
        elif gld_ok:
            state = "DEFENSIVE_BOND_GOLD"
            label = "防守黄金（防股债双杀·切换 GLD）"
            def_pick = "GLD"
        else:
            state = "CASH_BIL"
            label = "现金避险（股债双杀·切换短债 BIL）"
            def_pick = "BIL"

    parts = [f"窗口{horizon}日(现金门槛{rf_horizon_pct:+.1f}%)", f"SPY {spy_r:+.1f}%"]
    if intl_r is not None:
        parts.append(f"VXUS {intl_r:+.1f}%")
    if agg_r is not None:
        parts.append(f"AGG {agg_r:+.1f}%")
    if gld_r is not None:
        parts.append(f"GLD {gld_r:+.1f}%")
    if sb_corr is not None:
        parts.append(f"60D股债相关{sb_corr:+.2f}" + ("(通胀同杀警戒)" if inf_shock else ""))

    return GemRotationSignal(
        state=state,  # type: ignore[arg-type]
        label=label,
        horizon_days=horizon,
        rf_ann_pct=round(rf_ann, 2) if rf_ann is not None else None,
        spy_ret_pct=spy_r,
        vxus_ret_pct=intl_r,
        agg_ret_pct=agg_r,
        gld_ret_pct=gld_r,
        defensive_pick=def_pick,  # type: ignore[arg-type]
        stock_bond_corr_60d=sb_corr,
        inflation_rate_shock=inf_shock,
        summary=" · ".join(parts),
    )


def evaluate_cross_asset_tsmom(market: MarketSnapshot) -> list[TsmomAssetSignal]:
    """#29 Cross-asset 1M/3M/12M excess TSMOM + #27 Wilder ADX(14) across 12 macro proxies."""
    q_irx = market.get_quote("^IRX")
    rf_ann = _finite(q_irx.price) if q_irx else 0.0
    rf_ann = max(0.0, rf_ann or 0.0)

    out: list[TsmomAssetSignal] = []
    for sym in TSMOM_MACRO_PROXIES:
        s = market.series_map.get(sym)
        if s is None or len(s.closes) < 22:
            continue
        r1m, lb1 = _trailing_return_pct(s, 21)
        r3m, lb3 = _trailing_return_pct(s, 63) if len(s.closes) >= 64 else (None, 0)
        r12m, lb12 = _trailing_return_pct(s, 252) if len(s.closes) >= 126 else (None, 0)

        excess_signs: list[float] = []
        for r_val, lb in ((r1m, lb1), (r3m, lb3), (r12m, lb12)):
            if r_val is not None and lb > 0:
                rf_h = rf_ann * (lb / 252.0)
                ex = r_val - rf_h
                if ex > 1.0:
                    excess_signs.append(1.0)
                elif ex < -1.0:
                    excess_signs.append(-1.0)
                else:
                    excess_signs.append(0.0)

        comp = round(sum(excess_signs) / len(excess_signs), 2) if excess_signs else 0.0
        state = "BULL" if comp >= 0.34 else ("BEAR" if comp <= -0.34 else "NEUTRAL")
        adx14, _, _, adx_lbl = compute_wilder_adx_latest(s, period=14)
        out.append(
            TsmomAssetSignal(
                sym=sym,
                name=SYMBOL_NAME_MAP.get(sym, sym),
                ret_1m_pct=r1m,
                ret_3m_pct=r3m,
                ret_12m_pct=r12m,
                composite_score=comp,
                trend_state=state,  # type: ignore[arg-type]
                adx14=adx14,
                adx_label=adx_lbl,
            )
        )
    return out


def build_macro_regime_signals(
    market: MarketSnapshot,
    fred_metrics: dict[str, tuple[str, float]] | None = None,
    fred_history: dict[str, list[tuple[str, float]]] | None = None,
) -> MacroRegimeSignals:
    """Assemble full Wave 2 deterministic macro regime bundle for persistence & cross-desk bridging."""
    vix_sig = evaluate_vix_term_signal(market)
    yc_sig = evaluate_yield_curve_regime(market, fred_metrics=fred_metrics, fred_history=fred_history)
    gem_sig = evaluate_dual_momentum_gem(market)
    tsmom_list = evaluate_cross_asset_tsmom(market)
    bull_cnt = sum(1 for item in tsmom_list if item.trend_state == "BULL")
    return MacroRegimeSignals(
        vix_term=vix_sig,
        yield_curve=yc_sig,
        gem=gem_sig,
        tsmom=tsmom_list,
        tsmom_bull_count=bull_cnt,
        tsmom_total_count=len(tsmom_list),
        as_of_utc=format_utc_iso(market.fetched_at_utc),
    )


def format_macro_regime_prompt_lines(signals: MacroRegimeSignals) -> list[str]:
    """Format Wave 2 deterministic macro signals cleanly for DeepSeek causal synthesis context."""
    lines = [
        f"  #74 VIX期限结构(仅信号腿): {signals.vix_term.label}"
        + (f" (VIX={signals.vix_term.vix}, VIX3M={signals.vix_term.vix3m}, 比值={signals.vix_term.ratio})" if signals.vix_term.ratio is not None else ""),
        f"  #73* 美债收益率曲线四象限: {signals.yield_curve.quadrant_cn}"
        + (f" ({signals.yield_curve.summary})" if signals.yield_curve.summary else ""),
        f"  #46 GEM双动量轮动灯: {signals.gem.label}"
        + (f" ({signals.gem.summary})" if signals.gem.summary else ""),
    ]
    if signals.tsmom:
        bulls = [f"{t.sym}({t.adx14 or '-'})" for t in signals.tsmom if t.trend_state == "BULL"]
        bears = [f"{t.sym}({t.adx14 or '-'})" for t in signals.tsmom if t.trend_state == "BEAR"]
        lines.append(
            f"  #29 跨资产TSMOM({signals.tsmom_bull_count}/{signals.tsmom_total_count}偏多): "
            f"多头[{', '.join(bulls[:6]) or '无'}] | 空头[{', '.join(bears[:6]) or '无'}]"
        )
    return lines
