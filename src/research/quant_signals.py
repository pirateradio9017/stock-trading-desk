"""Deterministic causal quant signals, macro canary, volume-price veto, and paper risk reference.

Ported and adapted from the AI quant research team (`quant-research-desk`):
- Strictly causal technicals: BBI, MACD(5,15,5), ATR(14), ATR ratio, Volume Ratio, VR(26)
- Ice-God volume-price veto gate (高位放量大阴 / 放量滞涨 / 破位无量反抽)
- 3-light Macro Canary (HYG credit trend + VIX/VIX3M term structure + SPY trend & TNX spike guard)
- ATR-adaptive directional ruler & cost-adjusted net reward/risk (>=20 bps US roundtrip)
- Non-AI research-only reference position sizing & blacklist/liquidity checks (never places live orders)
- Pairwise mainline correlation cluster overlap & volume-price vs stance conflict guard
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal

import numpy as np
import pandas as pd

from src.config import EARLY_CLOSE_DATES, TZ_ET, get_market_session
from src.ingestion.market_data import MarketSnapshot, ScreenerMover, SymbolSeries
from src.models.schemas import (
    MacroCanary,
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
    atr14: float | None = None
    atr_pct: float | None = None
    atr_ratio: float | None = None
    vol_ratio: float | None = None
    avg_dollar_vol_20d: float | None = None
    vr26: float | None = None
    ice_veto: bool = False
    ice_veto_reasons: list[str] = field(default_factory=list)
    blacklist_flags: list[str] = field(default_factory=list)

    def to_schema(self) -> QuantTechnicals:
        return QuantTechnicals(
            bbi=self.bbi,
            above_bbi=self.above_bbi,
            macd_state=self.macd_state,
            atr14=self.atr14,
            atr_pct=self.atr_pct,
            atr_ratio=self.atr_ratio,
            vol_ratio=self.vol_ratio,
            ice_veto=self.ice_veto,
            ice_veto_reasons=list(self.ice_veto_reasons),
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
    if category.strip().lower() in _CRYPTO_OBSERVE_ONLY_CATEGORIES:
        return True
    upper = sym.strip().upper()
    return any(re.search(pat, upper) for pat in _CRYPTO_SYM_PATTERNS)


def _compute_bbi_series(close: pd.Series) -> pd.Series:
    ma3 = close.rolling(3, min_periods=3).mean()
    ma6 = close.rolling(6, min_periods=6).mean()
    ma12 = close.rolling(12, min_periods=12).mean()
    ma24 = close.rolling(24, min_periods=24).mean()
    return (ma3 + ma6 + ma12 + ma24) / 4.0


def _compute_macd_5_15_5(close: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = close.ewm(span=5, adjust=False, min_periods=5).mean()
    ema_slow = close.ewm(span=15, adjust=False, min_periods=15).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=5, adjust=False, min_periods=5).mean()
    hist = (dif - dea) * 2.0
    return dif, dea, hist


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


def compute_symbol_quant_profile(
    series: SymbolSeries | None,
    *,
    now_utc: datetime | None = None,
) -> SymbolQuantProfile:
    """Compute strictly causal BBI, MACD(5,15,5), ATR(14), volume ratio, and Ice-God veto."""
    if series is None:
        return SymbolQuantProfile(sym="")

    sym = series.spec.sym
    profile = SymbolQuantProfile(sym=sym)
    closes_raw = [c for c in series.closes if _finite(c) is not None and c > 0]
    n = len(closes_raw)
    if n < 5:
        return profile

    close = pd.Series(closes_raw, dtype="float64")
    last_close = float(close.iloc[-1])

    has_hl = len(series.highs) == len(series.closes) and len(series.lows) == len(series.closes)
    has_open = len(series.opens) == len(series.closes)
    has_vol = (
        len(series.volumes) == len(series.closes)
        and sum(1 for v in series.volumes[-20:] if v is not None and v > 0) >= 10
    )

    if has_hl:
        high = pd.Series(series.highs, dtype="float64")
        low = pd.Series(series.lows, dtype="float64")
    else:
        high = close.copy()
        low = close.copy()
    open_ = pd.Series(series.opens, dtype="float64") if has_open else close.copy()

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
        profile.atr14 = round(atr14_val, 4 if last_close < 10 else 2)
        profile.atr_pct = round((atr14_val / last_close) * 100.0, 2)
        long_window = min(40, max(20, n - 1))
        atr_long_s = tr.rolling(long_window, min_periods=18).mean()
        atr_long_val = _finite(atr_long_s.iloc[-1]) if len(atr_long_s) else None
        if atr_long_val is not None and atr_long_val > 0:
            profile.atr_ratio = round(atr14_val / atr_long_val, 2)

    # 4. Volume Ratio, 20D Dollar Volume, VR(26), and Ice-God Volume-Price Veto Gate
    if has_vol:
        raw_vols = [max(0.0, float(v)) for v in series.volumes]
        # Normalize NYSE early-close half-days (e.g. Black Friday 3.5h session) to full-day equivalent volume
        adj_vols = [
            raw_vols[i] * _volume_session_scale(series.dates[i], series)
            if i < len(series.dates)
            else raw_vols[i]
            for i in range(len(raw_vols))
        ]
        vol_raw_s = pd.Series(raw_vols, dtype="float64")
        vol = pd.Series(adj_vols, dtype="float64")
        vol_ma20 = vol.rolling(20, min_periods=15).mean()
        last_vol = _finite(vol.iloc[-1])
        ma20_val = _finite(vol_ma20.iloc[-1])
        if last_vol is not None and ma20_val is not None and ma20_val > 0:
            profile.vol_ratio = round(last_vol / ma20_val, 2)

        dollar_vol_20 = (close * vol_raw_s).rolling(20, min_periods=15).mean()
        dv_val = _finite(dollar_vol_20.iloc[-1])
        if dv_val is not None and dv_val > 0:
            profile.avg_dollar_vol_20d = round(dv_val, 2)

        if n >= 26:
            vr_s = _compute_vr26(close, vol, window=26)
            vr_val = _finite(vr_s.iloc[-1])
            if vr_val is not None:
                profile.vr26 = round(vr_val, 1)

        # Detect whether the latest bar is an in-progress session (incomplete volume)
        is_incomplete_intraday = False
        if now_utc is not None and series.dates:
            today_et = now_utc.astimezone(TZ_ET).date().isoformat()
            today_utc = now_utc.date().isoformat()
            last_bar_date = series.dates[-1]
            if _is_us_equity_session_symbol(series):
                if get_market_session(now_utc) == "INTRADAY" and last_bar_date == today_et:
                    is_incomplete_intraday = True
            elif series.spec.category in _CONTINUOUS_24H_CATEGORIES:
                if last_bar_date in (today_et, today_utc):
                    is_incomplete_intraday = True

        # Ice-God Volume-Price Veto (strictly requires genuine OHLCV volume)
        reasons: list[str] = []
        if profile.vol_ratio is not None and n >= 20:
            lookback = min(60, n)
            high_60 = float(high.iloc[-lookback:].max())
            low_60 = float(low.iloc[-lookback:].min())
            span_60 = high_60 - low_60
            pos_60 = (last_close - low_60) / span_60 if span_60 > 0 else 0.5
            ret_1d = (last_close / float(close.iloc[-2]) - 1.0) if float(close.iloc[-2]) > 0 else 0.0

            # Rule 1: 高位放量大阴
            if pos_60 >= 0.75 and ret_1d <= -0.025 and profile.vol_ratio >= 1.5:
                reasons.append(f"高位放量大阴(日{ret_1d * 100:+.1f}%/量比{profile.vol_ratio:.1f}x)")

            # Rule 2: 放量滞涨 (requires real H/L bar range)
            if has_hl:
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

        if reasons:
            profile.ice_veto = True
            profile.ice_veto_reasons = reasons

    # 5. Blacklist & Liquidity Diagnostics (aligned with quant-research-desk risk_gate.py)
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
) -> tuple[float, float]:
    """Compute ATR(14)-adaptive accel/flip directional levels with safe percentage fallback."""
    if price is None or not math.isfinite(price) or price <= 0:
        return 105.0, 95.0

    precision = 4 if price < 10 else 2
    if atr14 is not None and math.isfinite(atr14) and 0 < atr14 < price * 0.25:
        band = max(price * 0.015, min(price * 0.18, 1.5 * atr14))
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
    risk_per_trade_pct: float = DEFAULT_RISK_PER_TRADE_PCT,
    max_single_pos_pct: float = DEFAULT_MAX_SINGLE_POS_PCT,
    roundtrip_cost_bps: float = US_ROUNDTRIP_COST_BPS,
) -> ReferenceRiskGuide:
    """Compute deterministic non-AI research discipline sizing reference (never executes trades)."""
    net_rr = compute_net_reward_risk(price, stop, target, roundtrip_cost_bps=roundtrip_cost_bps)

    if "CRYPTO_OBSERVE_ONLY" in profile.blacklist_flags:
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=0.0,
            suggested_notional_pct=0.0,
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
            suggested_notional_pct=0.0,
            net_reward_risk=net_rr,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=False,
            note=f"触发流动性/低价红线（{'、'.join(hard_blocks)}），参考仓位为 0%。",
        )

    effective_risk = risk_per_trade_pct
    vol_scaled = False
    if profile.atr_ratio is not None and profile.atr_ratio > VOL_SCALE_THRESHOLD:
        effective_risk = risk_per_trade_pct / profile.atr_ratio
        vol_scaled = True

    if profile.ice_veto:
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=round(effective_risk * 100.0, 2),
            suggested_notional_pct=0.0,
            net_reward_risk=net_rr,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=vol_scaled,
            note=f"触发冰神量价否决（{'；'.join(profile.ice_veto_reasons)}），纪律试算暂观望(0%)。",
        )

    if category == "avoid":
        rr_clause = f"（扣费净盈亏比 {net_rr:.2f}:1）" if net_rr is not None else ""
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=round(effective_risk * 100.0, 2),
            suggested_notional_pct=0.0,
            net_reward_risk=net_rr,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=vol_scaled,
            note=f"标的处于「风险警示」评级{rr_clause}，纪律试算暂观望(0%)。",
        )

    if price is None or stop is None or not (0 < stop < price):
        scale_clause = f"高波降权(ATR {profile.atr_ratio:.2f}x)" if vol_scaled and profile.atr_ratio else "标准风险预算"
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=round(effective_risk * 100.0, 2),
            suggested_notional_pct=None,
            net_reward_risk=net_rr,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=vol_scaled,
            note=f"缺少有效止损区间锚点，暂不测算观察仓位（{scale_clause}，单笔 {effective_risk * 100:.2f}%）。",
        )

    stop_dist_pct = (price - stop) / price
    if stop_dist_pct <= 0.002:
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=round(effective_risk * 100.0, 2),
            suggested_notional_pct=0.0,
            net_reward_risk=net_rr,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=vol_scaled,
            note="止损距离过窄(<0.2%)，易被盘中噪音击穿，不作仓位试算。",
        )

    raw_pos_pct = min(max_single_pos_pct, effective_risk / stop_dist_pct) * 100.0
    pos_pct = round(raw_pos_pct, 1)
    risk_pct_disp = round(effective_risk * 100.0, 2)
    scale_tag = f" · ATR {profile.atr_ratio:.2f}x高波降权" if vol_scaled and profile.atr_ratio else ""
    rr_tag = f" · 扣费净盈亏比 {net_rr:.2f}:1" if net_rr is not None else ""
    eligible = net_rr is None or net_rr >= 1.0
    if not eligible:
        return ReferenceRiskGuide(
            eligible=False,
            effective_risk_pct=risk_pct_disp,
            suggested_notional_pct=0.0,
            net_reward_risk=net_rr,
            est_cost_bps=roundtrip_cost_bps,
            vol_scaled=vol_scaled,
            note=f"扣 {roundtrip_cost_bps:.0f}bps 成本后净盈亏比仅 {net_rr:.2f}:1 (<1.0)，纪律试算不建议追高。",
        )

    return ReferenceRiskGuide(
        eligible=True,
        effective_risk_pct=risk_pct_disp,
        suggested_notional_pct=pos_pct,
        net_reward_risk=net_rr,
        est_cost_bps=roundtrip_cost_bps,
        vol_scaled=vol_scaled,
        note=(
            f"仅作纪律试算：单笔 {risk_pct_disp:.2f}% 风险 / 止损 {stop_dist_pct * 100:.1f}% "
            f"→ 参考仓位上限 {pos_pct:.1f}%{scale_tag}{rr_tag}。"
        ),
    )


def evaluate_macro_canary(
    market: MarketSnapshot,
    fred_metrics: dict[str, tuple[str, float]] | None = None,
) -> MacroCanary:
    """Evaluate 3-light deterministic Macro Canary (HYG credit + VIX term + SPY/TNX trend)."""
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

    # Light 1: Credit Canary (HYG vs LQD & FRED HY OAS)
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
        f"信用灯 {'绿' if credit_ok else '红'}："
        + (f"FRED OAS {fred_oas[1]:.2f}% · " if fred_oas else "")
        + (f"HYG-LQD 5日 {hyg_lqd_5d:+.2f}%" if hyg_lqd_5d is not None else "HYG 信用代理待补")
    )

    # Light 2: Volatility Term Structure Canary (VIX / VIX3M + absolute VIX)
    if vix_term_ratio is not None:
        vol_ok = vix_term_ratio < 1.0 and (vix_p is None or vix_p < 25.0)
        vol_detail = f"期权期限灯 {'绿' if vol_ok else '红'}：VIX {vix_p:.2f} / VIX3M {vix3m_p:.2f} = {vix_term_ratio:.2f}"
    elif vix_p is not None:
        vol_ok = vix_p < 22.0
        vol_detail = f"波动率灯 {'绿' if vol_ok else '红'}：VIX {vix_p:.2f}（VIX3M 暂缺，回退绝对阈值 22）"
    else:
        vol_ok = True
        vol_detail = "波动率灯 中性：VIX 数据待更新"

    # Light 3: Broad Equity Trend & Rate Spike Guard (SPY/SPX trend + ^TNX 5D spike)
    spy_series = market.series_map.get("SPY") or market.series_map.get("^GSPC")
    spy_above_ma20 = None
    if spy_series and len(spy_series.closes) >= 20:
        spy_ma20 = sum(spy_series.closes[-20:]) / 20.0
        spy_above_ma20 = spy_series.closes[-1] >= spy_ma20
    spy_r20 = q_spy.r20 if q_spy else None
    rate_spike = tnx_r5 is not None and tnx_r5 > 4.0 and (tnx_p or 0.0) >= 4.5
    trend_bad = (
        (spy_r20 is not None and spy_r20 <= -5.0)
        or (spy_above_ma20 is False and (spy_r20 or 0.0) < -2.0)
        or rate_spike
    )
    trend_ok = not trend_bad
    trend_detail = (
        f"大盘与利率灯 {'绿' if trend_ok else '红'}："
        + (f"基准近20日 {spy_r20:+.2f}%" if spy_r20 is not None else "基准趋势待补")
        + (f" · 10Y美债 {tnx_p:.2f}%" if tnx_p is not None else "")
        + (f" · 10Y-3M {spread_10y_3m:+.2f}%" if spread_10y_3m is not None else "")
    )

    lights_on = int(credit_ok) + int(vol_ok) + int(trend_ok)
    if lights_on == 3:
        status: Literal["risk_on", "cautious", "defensive"] = "risk_on"
        label = "金丝雀三灯全亮 · 偏顺风"
        tone: Literal["sage", "ochre", "terra", "slate"] = "sage"
        risk_budget_pct = 100
        summary = "信用、波动率期限与大盘趋势三灯同步健康，允许按既定单笔风险预算正常跟踪核心主线。"
    elif lights_on == 2:
        status = "cautious"
        label = "金丝雀黄灯警戒 · 降波精选"
        tone = "ochre"
        risk_budget_pct = 60
        summary = "宏观三灯出现 1 盏熄灭信号，建议将总体观察风险预算收缩至 60%，精选低波或强催化龙头。"
    else:
        status = "defensive"
        label = f"金丝雀红灯防守 · {lights_on}/3 亮"
        tone = "terra"
        risk_budget_pct = 25
        summary = "两盏及以上宏观金丝雀灯熄灭，收缩高 Beta 进攻敞口至 25% 以下，优先防御对照与等待右侧确认。"

    return MacroCanary(
        lights_on=lights_on,
        status=status,
        label=label,
        tone=tone,
        risk_budget_pct=risk_budget_pct,
        vix_term_ratio=vix_term_ratio,
        rate_spread_10y_3m=spread_10y_3m,
        summary=summary,
        details=[credit_detail, vol_detail, trend_detail],
    )


def _pairwise_return_corr(s_a: SymbolSeries, s_b: SymbolSeries) -> tuple[float | None, int]:
    if len(s_a.dates) < 11 or len(s_b.dates) < 11:
        return None, 0
    sa = pd.Series(s_a.closes, index=pd.to_datetime(s_a.dates)).sort_index()
    sb = pd.Series(s_b.closes, index=pd.to_datetime(s_b.dates)).sort_index()
    common = sa.index.intersection(sb.index)
    if len(common) < 11:
        return None, max(0, len(common) - 1)
    window = common[-21:]
    ra = sa.loc[window].pct_change(fill_method=None).dropna()
    rb = sb.loc[window].pct_change(fill_method=None).dropna()
    aligned = ra.index.intersection(rb.index)
    n_obs = len(aligned)
    if n_obs < 10:
        return None, n_obs
    xa = ra.loc[aligned]
    xb = rb.loc[aligned]
    if xa.std() == 0 or xb.std() == 0:
        return None, n_obs
    val = _finite(xa.corr(xb))
    return (round(val, 2) if val is not None else None), n_obs


def evaluate_quant_guard(state: StateResponse, market: MarketSnapshot) -> list[QuantAlert]:
    """Run deterministic post-synthesis quant guardrails (cluster overlap, volume-price conflict, high vol)."""
    alerts: list[QuantAlert] = []
    mainlines = state.mainlines[:5]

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

    # 2. Volume-price vs bullish stance conflict + High-volatility scale-down warning
    for m in mainlines:
        sym = m.anchor_sym.upper()
        s = market.series_map.get(sym)
        if not s:
            continue
        prof = compute_symbol_quant_profile(s, now_utc=market.fetched_at_utc)
        if prof.ice_veto and m.action_tone == "sage":
            alerts.append(
                QuantAlert(
                    kind="volume_price_conflict",
                    severity="high",
                    title=f"量价否决冲突：{m.id} 锚定标的 {sym}",
                    detail=(
                        f"{m.id} 定调偏进攻（{m.action}），但 {sym} 实测触发冰神量价否决"
                        f"（{'；'.join(prof.ice_veto_reasons)}），须等待放量企稳确认后再看。"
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

    # 3. Correlation matrix sample-gap transparency (no silent zero masquerading)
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


def format_quant_briefing_lines(
    market: MarketSnapshot,
    fred_metrics: dict[str, tuple[str, float]] | None = None,
    symbols: tuple[str, ...] | None = None,
) -> list[str]:
    """Format compact, deterministic quant signals for injection into the LLM research briefing."""
    canary = evaluate_macro_canary(market, fred_metrics=fred_metrics)
    lines: list[str] = [
        "\n=== 4b. 量化团队确定性风控与量价门控（严格因果 · 实测计算） ===",
        f"  宏观金丝雀灯: {canary.label} ({canary.lights_on}/3 亮) | 建议参考风险预算={canary.risk_budget_pct}%",
        f"  三灯明细: {' | '.join(canary.details)}",
    ]
    if canary.vix_term_ratio is not None:
        lines.append(
            f"  波动率期限结构: VIX/VIX3M = {canary.vix_term_ratio:.3f} "
            f"({'现货倒挂·急性对冲压力' if canary.vix_term_ratio >= 1.0 else '正斜率·未倒挂'})"
        )
    if canary.rate_spread_10y_3m is not None:
        lines.append(f"  短长端利差: 10Y-3M (^TNX-^IRX) = {canary.rate_spread_10y_3m:+.2f}%")

    target_syms = symbols or (
        "SPY", "QQQ", "TLT", "ITB", "XLP", "XLE", "XLU",
        "NVDA", "AVGO", "TSM", "ASML", "AMD", "LITE", "SOXX", "SMH",
        "IREN", "NBIS", "CRWV", "LMT", "COIN", "MSTR",
    )
    lines.append("  核心标的因果技术与冰神量价门（BBI / MACD(5,15,5) / ATR14 / 量比 / 冰神门）:")
    for sym in target_syms:
        s = market.series_map.get(sym)
        if not s or not s.quote or s.quote.price is None:
            continue
        p = compute_symbol_quant_profile(s, now_utc=market.fetched_at_utc)
        parts: list[str] = []
        if p.bbi is not None and p.above_bbi is not None:
            parts.append(f"BBI={p.bbi}({'上方' if p.above_bbi else '下方'})")
        if p.macd_state is not None:
            m_cn = {"bull": "多头", "bear": "空头", "neutral": "中性"}[p.macd_state]
            parts.append(f"MACD(5,15,5)={m_cn}")
        if p.atr14 is not None and p.atr_pct is not None:
            ratio_txt = f"/均值{p.atr_ratio:.2f}x" if p.atr_ratio is not None else ""
            parts.append(f"ATR14={p.atr14}({p.atr_pct:.1f}%{ratio_txt})")
        if p.vol_ratio is not None:
            parts.append(f"量比={p.vol_ratio:.2f}x")
        if p.ice_veto:
            parts.append(f"【冰神量价否决: {'；'.join(p.ice_veto_reasons)}】")
        elif p.vol_ratio is not None:
            parts.append("冰神门=通过")
        if parts:
            lines.append(f"    {sym:6s}: {' | '.join(parts)}")

    return lines
