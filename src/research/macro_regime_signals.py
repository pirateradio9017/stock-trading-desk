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
    if ratio is not None and ratio >= 1.00:
        return VixTermSignal(
            vix=round(vix, 2) if vix is not None else None,
            vix3m=round(vix3m, 2) if vix3m is not None else None,
            ratio=ratio,
            status="amber_inverted",
            label="橙灯 · 期限倒挂/波动升温",
            budget_cap_pct=50,
        )
    if vix is not None and vix >= 22.0:
        return VixTermSignal(
            vix=round(vix, 2) if vix is not None else None,
            vix3m=round(vix3m, 2) if vix3m is not None else None,
            ratio=ratio,
            status="amber_elevated",
            label="橙灯 · 波动升温（正斜率未倒挂）",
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

    def _fred_pair(key: str) -> tuple[str | None, float | None]:
        raw = fred.get(key)
        if not raw:
            return None, None
        dt_s = str(raw[0])[:10] if raw[0] else None
        return dt_s, _finite(raw[1])

    y10_fdt, y10_fred = _fred_pair("DGS10")
    y2_fdt, y2_fred = _fred_pair("DGS2")
    y3m_fdt, y3m_fred = _fred_pair("DGS3MO")
    t10y2y_fdt, t10y2y_fred = _fred_pair("T10Y2Y")
    t10y3m_fdt, t10y3m_fred = _fred_pair("T10Y3M")

    q_tnx_dt = (q_tnx.tsUtc or "")[:10] if (q_tnx and q_tnx.tsUtc) else ""
    q_irx_dt = (q_irx.tsUtc or "")[:10] if (q_irx and q_irx.tsUtc) else ""

    leg_dates: dict[str, str] = {}
    leg_sources: dict[str, str] = {}
    spread_derivation = ""
    consistency_status: str = "CLOSED"

    if y10_fred is not None:
        y10 = y10_fred
        leg_sources["y10"] = "FRED:DGS10"
        if y10_fdt:
            leg_dates["y10"] = y10_fdt
    elif q_tnx and _finite(q_tnx.price) is not None:
        y10 = _finite(q_tnx.price)
        leg_sources["y10"] = "Yahoo:^TNX"
        if q_tnx_dt:
            leg_dates["y10"] = q_tnx_dt
    else:
        y10 = None

    y2 = y2_fred
    if y2_fred is not None:
        leg_sources["y2"] = "FRED:DGS2"
        if y2_fdt:
            leg_dates["y2"] = y2_fdt

    # Enforce strict date + arithmetic identity closure for (y10, y3m, spread_10_3m)
    y3m: float | None = None
    spread_10_3m: float | None = None
    if y10_fred is not None and y3m_fred is not None and (not y10_fdt or not y3m_fdt or y10_fdt == y3m_fdt):
        y3m = round(y3m_fred, 2)
        leg_sources["y3m"] = "FRED:DGS3MO"
        if y3m_fdt:
            leg_dates["y3m"] = y3m_fdt
        derived = round(y10_fred - y3m_fred, 2)
        if t10y3m_fred is not None and (not t10y3m_fdt or not y10_fdt or t10y3m_fdt == y10_fdt):
            if abs(derived - t10y3m_fred) <= 0.03:
                spread_10_3m = round(t10y3m_fred, 2)
                leg_sources["spread_10y_3m"] = "FRED:T10Y3M"
                if t10y3m_fdt:
                    leg_dates["spread_10y_3m"] = t10y3m_fdt
                spread_derivation = "FRED_DIRECT_CLOSED"
            else:
                # Reported FRED spread disagrees with DGS10-DGS3MO by > 3bps -> degrade cleanly
                consistency_status = "DEGRADED_UNCLOSED"
                spread_10_3m = None
                spread_derivation = f"MISMATCH_UNCLOSED(dgs_diff={derived:+.2f},t10y3m={t10y3m_fred:+.2f})"
        else:
            spread_10_3m = derived
            leg_sources["spread_10y_3m"] = "DERIVED:FRED(DGS10-DGS3MO)"
            if y10_fdt:
                leg_dates["spread_10y_3m"] = y10_fdt
            spread_derivation = "DERIVED_FROM_MATCHED_FRED_LEGS"
    elif y10_fred is not None and t10y3m_fred is not None and (not y10_fdt or not t10y3m_fdt or y10_fdt == t10y3m_fdt):
        spread_10_3m = round(t10y3m_fred, 2)
        y3m = round(y10_fred - t10y3m_fred, 2)
        leg_sources["y3m"] = "DERIVED:FRED(DGS10-T10Y3M)"
        leg_sources["spread_10y_3m"] = "FRED:T10Y3M"
        if y10_fdt:
            leg_dates["y3m"] = y10_fdt
            leg_dates["spread_10y_3m"] = t10y3m_fdt or y10_fdt
        spread_derivation = "IMPLIED_Y3M_FROM_MATCHED_FRED"
    elif y10_fred is not None and (y3m_fred is not None or t10y3m_fred is not None):
        # FRED legs present on mismatched observation dates -> never publish unclosed cross-date spread
        consistency_status = "DEGRADED_UNCLOSED"
        if y3m_fred is not None:
            y3m = round(y3m_fred, 2)
            leg_sources["y3m"] = "FRED:DGS3MO"
            if y3m_fdt:
                leg_dates["y3m"] = y3m_fdt
        spread_10_3m = None
        spread_derivation = "DATE_MISMATCH_UNCLOSED"
    else:
        y10_yahoo = _finite(q_tnx.price) if q_tnx else None
        y3m_yahoo = _finite(q_irx.price) if q_irx else None
        if y10_yahoo is not None and y3m_yahoo is not None:
            y10 = y10_yahoo
            y3m = round(y3m_yahoo, 2)
            spread_10_3m = round(y10_yahoo - y3m_yahoo, 2)
            leg_sources["y10"] = "Yahoo:^TNX"
            leg_sources["y3m"] = "Yahoo:^IRX"
            leg_sources["spread_10y_3m"] = "DERIVED:Yahoo(^TNX-^IRX)"
            if q_tnx_dt:
                leg_dates["y10"] = q_tnx_dt
            if q_irx_dt:
                leg_dates["y3m"] = q_irx_dt
            spread_derivation = "DERIVED_FROM_YAHOO_LEGS"
        elif t10y3m_fred is not None and y10 is None and y3m_yahoo is None:
            spread_10_3m = round(t10y3m_fred, 2)
            leg_sources["spread_10y_3m"] = "FRED:T10Y3M"
            if t10y3m_fdt:
                leg_dates["spread_10y_3m"] = t10y3m_fdt
            spread_derivation = "FRED_SPREAD_ONLY"
        else:
            y3m = round(y3m_yahoo, 2) if y3m_yahoo is not None else None
            spread_10_3m = None
            consistency_status = "PENDING"

    # v4.0: Enforce symmetric same-date + <=3bps arithmetic closure on (DGS10, DGS2, T10Y2Y)
    # without clobbering an already-closed 10Y-3M spread or its derivation diagnostics.
    if y10_fred is not None and y2_fred is not None and (not y10_fdt or not y2_fdt or y10_fdt == y2_fdt):
        derived_10_2 = round(y10_fred - y2_fred, 2)
        if t10y2y_fred is not None and (not t10y2y_fdt or not y10_fdt or t10y2y_fdt == y10_fdt):
            if abs(derived_10_2 - t10y2y_fred) <= 0.03:
                spread_10_2 = round(t10y2y_fred, 2)
                leg_sources["spread_10y_2y"] = "FRED:T10Y2Y"
                if t10y2y_fdt:
                    leg_dates["spread_10y_2y"] = t10y2y_fdt
            else:
                consistency_status = "DEGRADED_UNCLOSED"
                spread_10_2 = None
                err_10_2 = f"MISMATCH_10Y2Y_UNCLOSED(dgs_diff={derived_10_2:+.2f},t10y2y={t10y2y_fred:+.2f})"
                spread_derivation = f"{spread_derivation}; {err_10_2}" if spread_derivation else err_10_2
        else:
            # T10Y2Y missing or rolled to a different observation date -> derive cleanly from matched-date DGS10-DGS2
            spread_10_2 = derived_10_2
            leg_sources["spread_10y_2y"] = "DERIVED:FRED(DGS10-DGS2)"
            if y10_fdt:
                leg_dates["spread_10y_2y"] = y10_fdt
    elif t10y2y_fred is not None and (y10_fred is None or not y10_fdt or not t10y2y_fdt or t10y2y_fdt == y10_fdt):
        spread_10_2 = round(t10y2y_fred, 2)
        leg_sources["spread_10y_2y"] = "FRED:T10Y2Y"
        if t10y2y_fdt:
            leg_dates["spread_10y_2y"] = t10y2y_fdt
    elif t10y2y_fred is not None and y10_fred is not None:
        consistency_status = "DEGRADED_UNCLOSED"
        spread_10_2 = None
        err_10_2 = "DATE_MISMATCH_10Y2Y_UNCLOSED"
        spread_derivation = f"{spread_derivation}; {err_10_2}" if spread_derivation else err_10_2
    else:
        spread_10_2 = None

    # Determine 20D spread & 10Y yield deltas + 120D min spread
    delta_spread_20d: float | None = None
    delta_y10_20d: float | None = None
    min_spread_120d: float | None = None
    used_fred = any("FRED" in s for s in leg_sources.values()) or ("T10Y2Y" in fred or "DGS2" in fred)
    used_yahoo = any("Yahoo" in s for s in leg_sources.values())
    if used_fred and not used_yahoo:
        source = "FRED"
    elif used_yahoo and not used_fred:
        source = "Yahoo(^TNX/^IRX)"
    elif used_fred and used_yahoo:
        source = "FRED+Yahoo"
    else:
        source = "DATA_PENDING"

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
                tnx_by_d = {
                    d: float(v)
                    for d, v in zip(s_tnx.dates, s_tnx.closes)
                    if _finite(v) is not None
                }
                irx_by_d = {
                    d: float(v)
                    for d, v in zip(s_irx.dates, s_irx.closes)
                    if _finite(v) is not None
                }
                common_d = sorted(tnx_by_d.keys() & irx_by_d.keys())
                if len(common_d) >= 21:
                    sp_vals_y = [tnx_by_d[d] - irx_by_d[d] for d in common_d]
                    if delta_spread_20d is None:
                        delta_spread_20d = round(sp_vals_y[-1] - sp_vals_y[-21], 2)
                    if min_spread_120d is None:
                        min_spread_120d = round(min(sp_vals_y[-min(120, len(sp_vals_y)) :]), 2)

    active_spread = spread_10_2 if spread_10_2 is not None else spread_10_3m
    if consistency_status == "DEGRADED_UNCLOSED":
        return YieldCurveRegime(
            y10=round(y10, 2) if y10 is not None else None,
            y2=round(y2, 2) if y2 is not None else None,
            y3m=round(y3m, 2) if y3m is not None else None,
            spread_10y_2y=round(spread_10_2, 2) if spread_10_2 is not None else None,
            spread_10y_3m=round(spread_10_3m, 2) if spread_10_3m is not None else None,
            delta_spread_20d=delta_spread_20d,
            delta_y10_20d=delta_y10_20d,
            min_spread_120d=min_spread_120d,
            quadrant="pending",
            quadrant_cn="曲线数据未闭合(已降级)",
            recession_steepening_alert=False,
            source=source,
            consistency_status="DEGRADED_UNCLOSED",
            leg_dates=leg_dates,
            leg_sources=leg_sources,
            spread_derivation=spread_derivation,
            summary=f"收益率曲线利差未闭合，已降级展示（{spread_derivation}）",
        )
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

    if consistency_status == "DEGRADED_UNCLOSED":
        quadrant = "pending"
        bits.append(f"利差未闭合降级({spread_derivation})")
    elif spread_10_3m is None and spread_10_2 is None:
        consistency_status = "PENDING"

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
        quadrant_cn="曲线数据未闭合(已降级)" if consistency_status == "DEGRADED_UNCLOSED" else QUADRANT_LABELS_CN.get(quadrant, "曲线平稳"),
        recession_steepening_alert=recession_alert if consistency_status == "CLOSED" else False,
        source=source,
        consistency_status=consistency_status,  # type: ignore[arg-type]
        leg_dates=leg_dates,
        leg_sources=leg_sources,
        spread_derivation=spread_derivation,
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
    """#50 60D SPY-TLT correlation & inflation/rate-shock regime detector (zero-DataFrame footprint)."""
    s_spy = market.series_map.get("SPY") or market.series_map.get("^GSPC")
    s_tlt = market.series_map.get("TLT")
    if not s_spy or not s_tlt or len(s_spy.dates) < 35 or len(s_tlt.dates) < 35:
        return None, False
    spy_by_d = {
        d: float(c)
        for d, c in zip(s_spy.dates, s_spy.closes)
        if _finite(c) is not None and float(c) > 0
    }
    tlt_by_d = {
        d: float(c)
        for d, c in zip(s_tlt.dates, s_tlt.closes)
        if _finite(c) is not None and float(c) > 0
    }
    common_d = sorted(spy_by_d.keys() & tlt_by_d.keys())
    if len(common_d) < 35:
        return None, False
    tail_d = common_d[-61:]
    spy_r = [(spy_by_d[d1] / spy_by_d[d0]) - 1.0 for d0, d1 in zip(tail_d, tail_d[1:])]
    tlt_r = [(tlt_by_d[d1] / tlt_by_d[d0]) - 1.0 for d0, d1 in zip(tail_d, tail_d[1:])]
    n_obs = len(spy_r)
    if n_obs < 25:
        return None, False
    mean_s = math.fsum(spy_r) / n_obs
    mean_t = math.fsum(tlt_r) / n_obs
    cov = math.fsum((x - mean_s) * (y - mean_t) for x, y in zip(spy_r, tlt_r))
    var_s = math.fsum((x - mean_s) ** 2 for x in spy_r)
    var_t = math.fsum((y - mean_t) ** 2 for y in tlt_r)
    if var_s <= 0.0 or var_t <= 0.0:
        return None, False
    corr = _finite(cov / math.sqrt(var_s * var_t))
    if corr is None:
        return None, False
    corr_r = round(max(-1.0, min(1.0, corr)), 3)

    tnx_above_ma20 = False
    s_tnx = market.series_map.get("^TNX")
    if s_tnx:
        tnx_fin = [float(v) for v in s_tnx.closes if _finite(v) is not None]
        if len(tnx_fin) >= 20:
            tnx_above_ma20 = tnx_fin[-1] >= (sum(tnx_fin[-20:]) / 20.0)
    shock = bool(corr_r > 0.25 and tnx_above_ma20)
    return corr_r, shock


def _series_total_return_map(series: SymbolSeries | None, *, require_adj: bool = False) -> tuple[dict[str, float], bool]:
    """Return ({date: price}, used_adj_close) preferring total-return adjusted close (with distributions)."""
    if series is None or not series.dates:
        return {}, False
    adj = getattr(series, "adj_closes", None) or []
    if len(adj) == len(series.dates) and len(adj) >= 22:
        mp = {d: float(v) for d, v in zip(series.dates, adj) if v is not None and math.isfinite(v) and v > 0}
        if len(mp) >= 22:
            return mp, True
    if require_adj:
        return {}, False
    if len(series.closes) == len(series.dates):
        mp = {d: float(v) for d, v in zip(series.dates, series.closes) if v is not None and math.isfinite(v) and v > 0}
        return mp, False
    return {}, False


def _aligned_window_return_pct(
    price_map: dict[str, float],
    start_date: str,
    end_date: str,
) -> float | None:
    p0 = price_map.get(start_date)
    p1 = price_map.get(end_date)
    if p0 is None or p1 is None or p0 <= 0 or p1 <= 0:
        return None
    return round(((p1 / p0) - 1.0) * 100.0, 2)


def evaluate_dual_momentum_gem(market: MarketSnapshot) -> GemRotationSignal:
    """#46 Dual Momentum GEM (2022 Inflation-Safe: aligned total-return window incl. distributions)."""
    s_spy = market.series_map.get("SPY") or market.series_map.get("^GSPC")
    s_intl = market.series_map.get("VXUS") or market.series_map.get("EFA")
    s_agg = market.series_map.get("AGG") or market.series_map.get("TLT")
    s_gld = market.series_map.get("GLD") or market.series_map.get("GC=F")
    s_bil = market.series_map.get("BIL")

    q_irx = market.get_quote("^IRX")
    rf_ann = _finite(q_irx.price) if q_irx else None  # percentage e.g. 4.15

    spy_mp, spy_adj = _series_total_return_map(s_spy, require_adj=False)
    intl_mp, intl_adj = _series_total_return_map(s_intl, require_adj=False)
    agg_mp, agg_adj = _series_total_return_map(s_agg, require_adj=False)
    gld_mp, gld_adj = _series_total_return_map(s_gld, require_adj=False)
    # CRITICAL: BIL distributes monthly T-bill income; NEVER use unadjusted BIL close as cash hurdle!
    bil_mp, bil_adj = _series_total_return_map(s_bil, require_adj=True)

    sb_corr, inf_shock = _compute_stock_bond_corr_60d(market)

    if len(spy_mp) < 22:
        return GemRotationSignal(
            stock_bond_corr_60d=sb_corr,
            inflation_rate_shock=inf_shock,
            summary="SPY 序列不足，GEM 待补",
        )

    # Align common window dates starting from SPY dates (and intersection with available core legs)
    spy_dates = sorted(spy_mp.keys())
    end_date = spy_dates[-1]
    horizon = min(252, len(spy_dates) - 1)
    start_date = spy_dates[-1 - horizon]

    spy_r = _aligned_window_return_pct(spy_mp, start_date, end_date)
    intl_r = _aligned_window_return_pct(intl_mp, start_date, end_date)
    agg_r = _aligned_window_return_pct(agg_mp, start_date, end_date)
    gld_r = _aligned_window_return_pct(gld_mp, start_date, end_date)
    bil_r = _aligned_window_return_pct(bil_mp, start_date, end_date) if bil_adj else None

    if spy_r is None:
        return GemRotationSignal(
            stock_bond_corr_60d=sb_corr,
            inflation_rate_shock=inf_shock,
            summary="SPY 序列不足，GEM 待补",
        )

    # Risk-free cash hurdle over exact matched horizon:
    # Prefer total-return (distribution-adjusted) BIL; otherwise compound ^IRX annual yield over horizon.
    if bil_r is not None:
        rf_horizon_pct = bil_r
        price_basis = "TOTAL_RETURN_ADJ_CLOSE" if spy_adj else "PRICE_WITH_ADJ_BIL_TOTAL_RETURN"
    elif rf_ann is not None:
        rf_horizon_pct = round((((1.0 + rf_ann / 100.0) ** (horizon / 252.0)) - 1.0) * 100.0, 2)
        price_basis = "TOTAL_RETURN_WITH_IRX_CASH_FALLBACK" if spy_adj else "CLOSE_WITH_IRX_CASH_FALLBACK"
    else:
        rf_horizon_pct = 0.0
        price_basis = "UNAVAILABLE_CASH_HURDLE"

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
        window_start_date=start_date,
        window_end_date=end_date,
        price_basis=price_basis,
        rf_ann_pct=round(rf_ann, 2) if rf_ann is not None else None,
        bil_ret_pct=bil_r,
        cash_hurdle_pct=rf_horizon_pct,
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
    # Cross-check 252D GEM long-tail equity call against short/medium-term TSMOM to flag lagging reversals
    tsmom_by_sym = {t.sym.upper(): t for t in tsmom_list}
    gem_target_sym = (
        "VXUS" if gem_sig.state == "INTL_EQUITY" else ("^GSPC" if gem_sig.state == "US_EQUITY" else None)
    )
    if gem_target_sym and gem_target_sym in tsmom_by_sym:
        t_sig = tsmom_by_sym[gem_target_sym]
        short_mid_breakdown = (
            t_sig.ret_1m_pct is not None
            and t_sig.ret_1m_pct <= -3.0
            and t_sig.ret_3m_pct is not None
            and t_sig.ret_3m_pct <= -5.0
        )
        if t_sig.trend_state == "BEAR" or short_mid_breakdown:
            r1m_s = f"{t_sig.ret_1m_pct:+.1f}%" if t_sig.ret_1m_pct is not None else "—"
            r3m_s = f"{t_sig.ret_3m_pct:+.1f}%" if t_sig.ret_3m_pct is not None else "—"
            warn_lbl = f"{gem_sig.label} · ⚠短中期TSMOM转空(防长尾滞后)"
            warn_sum = f"{gem_sig.summary} · ⚠{gem_target_sym}短中期TSMOM={t_sig.trend_state}(1M {r1m_s}/3M {r3m_s})"
            gem_sig = gem_sig.model_copy(update={"label": warn_lbl, "summary": warn_sum})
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
