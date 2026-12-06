"""Wave 2 unit tests for #74 VIX/VIX3M, #73* Yield Curve 4-Quadrant, #46 GEM (2022-safe),
#29 Cross-Asset TSMOM & #27 Wilder ADX(14) in automation/src/research/macro_regime_signals.py.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from src.config import SYMBOL_SPEC_MAP, SymbolSpec
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.models.schemas import LinkageTrend, LiveResponse, QuoteItem
from src.research.macro_regime_signals import (
    build_macro_regime_signals,
    compute_wilder_adx_latest,
    evaluate_dual_momentum_gem,
    evaluate_vix_term_signal,
    evaluate_yield_curve_regime,
)


def _make_series(sym: str, closes: list[float], *, vol_spread: float = 0.01) -> SymbolSeries:
    spec = SYMBOL_SPEC_MAP.get(sym) or SymbolSpec(sym, sym, "etf", "US")
    n = len(closes)
    start = datetime(2025, 1, 2, tzinfo=timezone.utc)
    dates = [(start + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(n)]
    highs = [c * (1.0 + vol_spread) for c in closes]
    lows = [c * (1.0 - vol_spread) for c in closes]
    q = QuoteItem(
        sym=sym,
        name=spec.name,
        price=round(closes[-1], 4),
        chg=0.5,
        source="yahoo_v8",
        tsUtc="2026-12-06T00:00:00Z",
    )
    return SymbolSeries(
        spec=spec,
        dates=dates,
        closes=closes,
        opens=closes,
        highs=highs,
        lows=lows,
        volumes=[1_000_000.0] * n,
        quote=q,
    )


def _make_snapshot(series_dict: dict[str, SymbolSeries]) -> MarketSnapshot:
    now = datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc)
    quotes = [s.quote for s in series_dict.values() if s.quote is not None]
    live = LiveResponse(
        updatedAt="2026-12-06 08:00:00 UTC+8",
        updatedAtEt="12-05 19:00 ET",
        marketSession="OFF_HOURS",
        count=len(quotes),
        quotes=quotes,
    )
    return MarketSnapshot(
        fetched_at_utc=now,
        live=live,
        series_map=series_dict,
        spark_labels=[],
        symbol_sparks={},
        corr_labels=[],
        corr_matrix=[],
        linkage_trend=LinkageTrend(labels=[], series=[]),
        rotation_assets=[],
    )


def test_vix_74_three_tiers_and_zero_short_vix_guard():
    # Normal contango
    m_ok = _make_snapshot({"^VIX": _make_series("^VIX", [15.0] * 30), "^VIX3M": _make_series("^VIX3M", [18.0] * 30)})
    s_ok = evaluate_vix_term_signal(m_ok)
    assert s_ok.status == "normal"
    assert s_ok.budget_cap_pct == 100
    assert s_ok.signal_only_no_short_vix is True

    # Amber inverted (1.02)
    m_amb = _make_snapshot({"^VIX": _make_series("^VIX", [20.4] * 30), "^VIX3M": _make_series("^VIX3M", [20.0] * 30)})
    s_amb = evaluate_vix_term_signal(m_amb)
    assert s_amb.status == "amber_inverted"
    assert s_amb.budget_cap_pct == 50

    # Red crisis (>= 1.05)
    m_red = _make_snapshot({"^VIX": _make_series("^VIX", [29.0] * 30), "^VIX3M": _make_series("^VIX3M", [25.0] * 30)})
    s_red = evaluate_vix_term_signal(m_red)
    assert s_red.status == "red_crisis"
    assert s_red.budget_cap_pct == 30

    # Static redline guard: module MUST contain zero short-VIX / inverse-ETP trading symbols
    src_text = Path(__file__).resolve().parents[1] / "src" / "research" / "macro_regime_signals.py"
    code = src_text.read_text(encoding="utf-8")
    for forbidden in ("SVXY", "SVIX", "XIV", "short_vix_order", "place_order"):
        assert forbidden not in code


def test_yield_curve_73_four_quadrants_and_recession_steepening_alert():
    m = _make_snapshot({"^TNX": _make_series("^TNX", [4.0] * 40), "^IRX": _make_series("^IRX", [4.2] * 40)})

    # Bull steepener after deep inversion (-0.50 -> +0.10 while 10Y drops 4.40 -> 3.90)
    sp_hist = [(f"2026-01-{i:02d}", -0.50) for i in range(1, 25)] + [(f"2026-02-{i:02d}", -0.50 + i * 0.03) for i in range(1, 22)]
    y10_hist = [(f"2026-01-{i:02d}", 4.40) for i in range(1, 25)] + [(f"2026-02-{i:02d}", 4.40 - i * 0.025) for i in range(1, 22)]
    yc_bull = evaluate_yield_curve_regime(
        m,
        fred_metrics={"DGS10": ("2026-02-21", 3.88), "DGS2": ("2026-02-21", 3.75), "T10Y2Y": ("2026-02-21", 0.13)},
        fred_history={"T10Y2Y": sp_hist, "DGS10": y10_hist},
    )
    assert yc_bull.quadrant == "bull_steepener"
    assert yc_bull.recession_steepening_alert is True

    # Bear steepener (10Y rising, spread rising)
    y10_up = [(f"2026-01-{i:02d}", 4.00) for i in range(1, 25)] + [(f"2026-02-{i:02d}", 4.00 + i * 0.02) for i in range(1, 22)]
    yc_bear = evaluate_yield_curve_regime(
        m,
        fred_metrics={"DGS10": ("2026-02-21", 4.42), "DGS2": ("2026-02-21", 4.10), "T10Y2Y": ("2026-02-21", 0.32)},
        fred_history={"T10Y2Y": sp_hist, "DGS10": y10_up},
    )
    assert yc_bear.quadrant == "bear_steepener"
    assert yc_bear.recession_steepening_alert is False

    # Graceful fallback when FRED completely unavailable (uses Yahoo ^TNX / ^IRX)
    tnx_down = list(np.linspace(4.5, 4.1, 40))
    irx_down = list(np.linspace(5.0, 4.2, 40))
    m_fb = _make_snapshot({"^TNX": _make_series("^TNX", tnx_down), "^IRX": _make_series("^IRX", irx_down)})
    yc_fb = evaluate_yield_curve_regime(m_fb, fred_metrics={}, fred_history={})
    assert yc_fb.quadrant == "bull_steepener"
    assert yc_fb.source == "Yahoo(^TNX/^IRX)"


def test_gem_46_four_states_including_2022_stock_bond_double_kill():
    n = 260
    up_strong = list(np.linspace(100, 125, n))
    up_mid = list(np.linspace(100, 112, n))
    down = list(np.linspace(100, 82, n))
    flat_cash = list(np.linspace(100, 104, n))
    irx = [4.0] * n

    # 1. US Equity wins
    m_us = _make_snapshot({
        "SPY": _make_series("SPY", up_strong),
        "VXUS": _make_series("VXUS", up_mid),
        "AGG": _make_series("AGG", flat_cash),
        "GLD": _make_series("GLD", up_mid),
        "BIL": _make_series("BIL", flat_cash),
        "^IRX": _make_series("^IRX", irx),
    })
    assert evaluate_dual_momentum_gem(m_us).state == "US_EQUITY"

    # 2. 2022 Double-Kill (SPY down, VXUS down, AGG down, GLD up -> switches to GLD!)
    m_gld = _make_snapshot({
        "SPY": _make_series("SPY", down),
        "VXUS": _make_series("VXUS", down),
        "AGG": _make_series("AGG", down),
        "GLD": _make_series("GLD", up_mid),
        "BIL": _make_series("BIL", flat_cash),
        "^IRX": _make_series("^IRX", irx),
    })
    g_gld = evaluate_dual_momentum_gem(m_gld)
    assert g_gld.state == "DEFENSIVE_BOND_GOLD"
    assert g_gld.defensive_pick == "GLD"

    # 3. Everything below cash -> CASH_BIL
    m_cash = _make_snapshot({
        "SPY": _make_series("SPY", down),
        "VXUS": _make_series("VXUS", down),
        "AGG": _make_series("AGG", down),
        "GLD": _make_series("GLD", down),
        "BIL": _make_series("BIL", flat_cash),
        "^IRX": _make_series("^IRX", irx),
    })
    g_cash = evaluate_dual_momentum_gem(m_cash)
    assert g_cash.state == "CASH_BIL"
    assert g_cash.defensive_pick == "BIL"


def test_tsmom_29_and_wilder_adx_27_full_bundle():
    n = 140
    uptrend = list(np.linspace(100, 145, n))
    downtrend = list(np.linspace(100, 72, n))
    m = _make_snapshot({
        "^GSPC": _make_series("^GSPC", uptrend, vol_spread=0.005),
        "QQQ": _make_series("QQQ", uptrend, vol_spread=0.006),
        "TLT": _make_series("TLT", downtrend, vol_spread=0.005),
        "GLD": _make_series("GLD", uptrend, vol_spread=0.004),
        "^VIX": _make_series("^VIX", [16.0] * n),
        "^VIX3M": _make_series("^VIX3M", [19.0] * n),
        "^TNX": _make_series("^TNX", [4.1] * n),
        "^IRX": _make_series("^IRX", [3.8] * n),
    })
    adx, pdi, mdi, lbl = compute_wilder_adx_latest(m.series_map["^GSPC"])
    assert adx is not None and adx >= 25.0
    assert pdi is not None and mdi is not None and pdi > mdi
    assert lbl in {"上行趋势确立", "强上行趋势"}

    adx_dn, pdi_dn, mdi_dn, lbl_dn = compute_wilder_adx_latest(m.series_map["TLT"])
    assert adx_dn is not None and adx_dn >= 25.0
    assert pdi_dn is not None and mdi_dn is not None and mdi_dn > pdi_dn
    assert lbl_dn in {"下行趋势确立", "强下行趋势"}

    flat_series = _make_series("FLAT", [100.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(n)], vol_spread=0.002)
    adx_fl, _, _, lbl_fl = compute_wilder_adx_latest(flat_series)
    assert adx_fl is not None and adx_fl < 20.0
    assert lbl_fl == "弱震荡"

    bundle = build_macro_regime_signals(m)
    assert bundle.tsmom_total_count == 4
    assert bundle.tsmom_bull_count == 3
    by_sym = {x.sym: x for x in bundle.tsmom}
    assert by_sym["^GSPC"].trend_state == "BULL"
    assert by_sym["^GSPC"].adx_label in {"上行趋势确立", "强上行趋势"}
    assert by_sym["TLT"].trend_state == "BEAR"
    assert by_sym["TLT"].adx_label in {"下行趋势确立", "强下行趋势"}


def test_wave2_adversarial_nan_tnx_and_gem_horizon_mismatch():
    """Regression suite for Verifier Blocking Defect #4: NaN Yahoo yields & short-history GEM leg."""
    # NaN inside ^TNX / ^IRX closes must NOT crash Pydantic validation or yield NaN floats
    tnx_with_nan = [4.1] * 25 + [float("nan"), 4.2, float("nan"), 4.3]
    irx_with_nan = [4.0] * 25 + [float("nan"), 3.9, 3.85, 3.8]
    m_nan = _make_snapshot({
        "^TNX": _make_series("^TNX", tnx_with_nan),
        "^IRX": _make_series("^IRX", irx_with_nan),
    })
    yc = evaluate_yield_curve_regime(m_nan, fred_metrics={}, fred_history={})
    assert yc.y10 is not None and np.isfinite(yc.y10)
    assert yc.spread_10y_3m is not None and np.isfinite(yc.spread_10y_3m)

    # Short-history VXUS (only 25 bars surging +30%) MUST NOT beat full-year SPY (260 bars +20%)
    n = 260
    m_mismatch = _make_snapshot({
        "SPY": _make_series("SPY", list(np.linspace(100, 120, n))),
        "VXUS": _make_series("VXUS", list(np.linspace(100, 130, 25))),
        "AGG": _make_series("AGG", list(np.linspace(100, 102, n))),
        "GLD": _make_series("GLD", list(np.linspace(100, 110, n))),
        "BIL": _make_series("BIL", list(np.linspace(100, 104, n))),
        "^IRX": _make_series("^IRX", [4.0] * n),
    })
    gem = evaluate_dual_momentum_gem(m_mismatch)
    assert gem.vxus_ret_pct is None
    assert gem.state == "US_EQUITY"
