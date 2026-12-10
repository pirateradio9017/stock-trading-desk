"""Regression tests for v5.1 Quant Entry-Timing, Stop-Width Floor & Ledger Cohort Tuning."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src.config import SymbolSpec
from src.ingestion.market_data import EquityValuation, MarketSnapshot, SymbolSeries
from src.models.schemas import LinkageTrend, LiveResponse, QuoteItem
from src.research.evolution import (
    _compute_calibrations_and_summary,
    _grade_single_entry,
    reconcile_state_and_ledger,
)
from src.research.quant_signals import SymbolQuantProfile, compute_symbol_quant_profile
from src.research.setups import (
    _compute_scenario_levels,
    _setup,
    _watch_category,
)


def _mk_market(now_utc: datetime, series_map: dict[str, SymbolSeries]) -> MarketSnapshot:
    quotes = [s.quote for s in series_map.values() if s.quote is not None]
    return MarketSnapshot(
        fetched_at_utc=now_utc,
        live=LiveResponse(
            updatedAt="2026/12/09 22:00:00 UTC+8",
            updatedAtEt="12-09 09:00 ET",
            marketSession="PRE_MARKET",
            count=len(quotes),
            quotes=quotes,
        ),
        series_map=series_map,
        spark_labels=[],
        symbol_sparks={},
        corr_labels=[],
        corr_matrix=[],
        linkage_trend=LinkageTrend(labels=[], series=[]),
        rotation_assets=[],
    )


def test_v5_1_fly_chase_wait_blocks_blind_spot_while_exempting_vcp_pivot() -> None:
    """1) zscore35 in (1.15, 2.20) without VCP/PocketPivot/Spring triggers fly_chase_wait and caps leader at Tier C."""
    now_utc = datetime(2026, 12, 9, 21, 30, tzinfo=timezone.utc)
    n = 75
    dates = pd.bdate_range("2026-08-25", periods=n).strftime("%Y-%m-%d").tolist()
    spy_c = [round(580.0 + i * 0.12, 2) for i in range(n)]
    spy_ser = SymbolSeries(
        spec=SymbolSpec("SPY", "SPY", "etf"),
        dates=dates,
        closes=spy_c,
        opens=spy_c,
        highs=[c + 1.0 for c in spy_c],
        lows=[c - 1.0 for c in spy_c],
        volumes=[30_000_000.0] * n,
        quote=QuoteItem(sym="SPY", name="SPY", price=spy_c[-1], chg=0.2, r5=0.8, r20=2.0, tsUtc="2026-12-09T21:00:00Z"),
    )

    ext_c: list[float] = []
    for i in range(n - 10):
        osc = (-0.9, 1.0, -0.7, 0.8)[i % 4]
        ext_c.append(round(100.0 + i * 0.18 + osc, 2))
    base_last = ext_c[-1]
    for step in (-2.2, 2.8, -1.9, 2.5, 0.8, 1.4, 1.9, 2.4, 2.8, 3.1):
        ext_c.append(round(base_last + step, 2))
    ext_h = [round(ext_c[i] + (0.45 if i < n - 12 else 2.6), 2) for i in range(n)]
    ext_l = [round(ext_c[i] - (0.45 if i < n - 12 else 2.6), 2) for i in range(n)]
    ext_ser = SymbolSeries(
        spec=SymbolSpec("ANET", "Arista", "equity_ai"),
        dates=dates,
        closes=ext_c,
        opens=[round(c - 0.25, 2) for c in ext_c],
        highs=ext_h,
        lows=ext_l,
        volumes=[8_000_000.0] * (n - 1) + [6_500_000.0],
        high_52w=round(ext_c[-1] * 1.08, 2),
        quote=QuoteItem(sym="ANET", name="Arista", price=ext_c[-1], chg=0.3, r5=2.0, r20=5.5, tsUtc="2026-12-09T21:00:00Z"),
    )
    prof = compute_symbol_quant_profile(ext_ser, now_utc=now_utc, bench_series=spy_ser)
    assert prof.zscore35 is not None and 1.15 < prof.zscore35 < 2.20
    assert prof.fly_overheat is False
    assert prof.vcp_squeeze is False and prof.pocket_pivot is False
    assert prof.fly_chase_wait is True

    mkt = _mk_market(now_utc, {"SPY": spy_ser, "ANET": ext_ser})
    mkt.valuations["ANET"] = EquityValuation(
        forward_pe=25.0,
        historical_forward_pe=(29.0, 30.0, 28.0),
        source_url="https://finance.yahoo.com/quote/ANET/key-statistics/",
    )
    st_ext = _setup(ext_ser, "M1", mkt, macro_budget_pct=100, mainline_score=80, rrg_quadrant="LEADING")
    assert st_ext.conviction_tier == "C"
    assert (st_ext.conviction_score or 0) <= 60
    assert "忌追高" in st_ext.entry_zone


def test_v5_1_watch_category_purifies_leader_against_below_ma35_bear_smc_weak_resid_and_ultra_vol() -> None:
    """2) Below-MA35 bounce (z35 < 0), BEAR_* SMC, weak residual IR (<0.60), and >45% supply cannot enter leader."""
    dummy_ser = SymbolSeries(
        spec=SymbolSpec("CRM", "Salesforce", "equity_software"),
        dates=["2026-12-09"],
        closes=[185.0],
        quote=QuoteItem(sym="CRM", name="Salesforce", price=185.0, r5=2.5, r20=4.0, tsUtc="2026-12-09T21:00:00Z"),
    )
    # Weak residual IR (0.32 < 0.60) despite positive r5/r20 & bull MACD -> watch
    qp_weak_ir = SymbolQuantProfile(
        sym="CRM", above_bbi=True, bbi_slope_up=True, macd_state="bull", resid_ir60=0.32, zscore35=0.45, smc_structure="BULL_HH_HL"
    )
    assert _watch_category(dummy_ser, 12.0, 2.5, 4.0, quant_profile=qp_weak_ir)[0] == "watch"

    # Below-MA35 dead-cat bounce (above short BBI, but zscore35 = -0.35 < 0) -> watch
    qp_below_ma35 = SymbolQuantProfile(
        sym="CRM", above_bbi=True, bbi_slope_up=True, resid_ir60=0.85, zscore35=-0.35, smc_structure="BULL_HH_HL"
    )
    assert _watch_category(dummy_ser, 12.0, 2.5, 4.0, quant_profile=qp_below_ma35)[0] == "watch"

    # Bearish SMC lower-high/lower-low bounce above BBI -> watch
    qp_bear_smc = SymbolQuantProfile(
        sym="CRM", above_bbi=True, bbi_slope_up=True, resid_ir60=0.95, zscore35=0.5, smc_structure="BEAR_LH_LL"
    )
    assert _watch_category(dummy_ser, 12.0, 2.5, 4.0, quant_profile=qp_bear_smc)[0] == "watch"

    # Ultra-high volatility ATR% > 6.5% without VCP/PocketPivot -> 'spec' high-vol control bucket
    qp_high_vol = SymbolQuantProfile(
        sym="IONQ", above_bbi=True, bbi_slope_up=True, resid_ir60=1.25, zscore35=0.6, atr_pct=7.2, smc_structure="BULL_BOS"
    )
    assert _watch_category(dummy_ser, 15.0, 3.2, 8.0, quant_profile=qp_high_vol)[0] == "spec"


def test_v5_1_scenario_levels_close_20d_box_sub_atr_stop_bypass_and_cap_t1_target() -> None:
    """3) MSFT-like price 1.72% (0.46x ATR) above 20d close low MUST NOT fall through to 0.46x ATR razor stop."""
    recent_20 = [450.00] + [475.0 + i * 2.5 for i in range(18)] + [533.16]
    ser = SymbolSeries(
        spec=SymbolSpec("MSFT", "Microsoft", "equity_tech"),
        dates=[f"2026-11-{d:02d}" for d in range(1, 22)],
        closes=recent_20 + [457.89],
        opens=recent_20 + [457.89],
        highs=[c + 8.0 for c in recent_20 + [457.89]],
        lows=[c - 8.0 for c in recent_20 + [457.89]],
        high_52w=550.0,
        quote=QuoteItem(sym="MSFT", name="Microsoft", price=457.89, tsUtc="2026-12-09T21:00:00Z"),
    )
    qp = SymbolQuantProfile(sym="MSFT", atr14=17.13, atr_pct=3.74, bbi=452.0, above_bbi=True, bbi_slope_up=True, resid_ir60=0.85)
    stop_px, tgt_px, rr, basis, _ = _compute_scenario_levels(
        price=457.89,
        recent_closes=recent_20,
        series=ser,
        quant_profile=qp,
        prelim_category="leader",
        has_quality_val_cushion=False,
    )
    assert stop_px is not None and tgt_px is not None and rr is not None
    assert basis != "20日收盘高低区间"
    assert (457.89 - stop_px) >= 1.35 * 17.13 - 0.05
    assert (tgt_px - 457.89) / 457.89 <= 0.181


def test_v5_1_macro_headwind_gate_requires_volume_for_pure_leader_momentum() -> None:
    """4) When macro_budget_pct <= 60 and SPY < MA20, low-volume leader_momentum waits in Tier C."""
    now_utc = datetime(2026, 12, 9, 21, 30, tzinfo=timezone.utc)
    n = 65
    dates = pd.bdate_range("2026-09-08", periods=n).strftime("%Y-%m-%d").tolist()
    spy_c = [round(610.0 - i * 0.35, 2) for i in range(n)]
    spy_ser = SymbolSeries(
        spec=SymbolSpec("SPY", "SPY", "etf"),
        dates=dates,
        closes=spy_c,
        opens=spy_c,
        highs=[c + 1.5 for c in spy_c],
        lows=[c - 1.5 for c in spy_c],
        volumes=[40_000_000.0] * n,
        quote=QuoteItem(sym="SPY", name="SPY", price=spy_c[-1], chg=-0.5, r5=-1.8, r20=-4.2, tsUtc="2026-12-09T21:00:00Z"),
    )
    stk_c = [round(100.0 + (i % 5 - 2) * 1.4 + i * 0.16, 2) for i in range(n - 1)] + [round(100.0 + (n - 1) * 0.16 + 0.9, 2)]
    stk_ser = SymbolSeries(
        spec=SymbolSpec("ORCL", "Oracle", "equity_software"),
        dates=dates,
        closes=stk_c,
        opens=[round(c - 0.2, 2) for c in stk_c],
        highs=[round(c + 2.2, 2) for c in stk_c],
        lows=[round(c - 2.2, 2) for c in stk_c],
        volumes=[10_000_000.0] * (n - 1) + [8_800_000.0],
        high_52w=round(stk_c[-1] * 1.12, 2),
        quote=QuoteItem(sym="ORCL", name="Oracle", price=stk_c[-1], chg=0.4, r5=1.5, r20=3.2, tsUtc="2026-12-09T21:00:00Z"),
    )
    mkt = _mk_market(now_utc, {"SPY": spy_ser, "ORCL": stk_ser})
    mkt.valuations["ORCL"] = EquityValuation(
        forward_pe=18.0,
        historical_forward_pe=(23.0, 24.0, 22.0),
        source_url="https://finance.yahoo.com/quote/ORCL/key-statistics/",
    )
    st_headwind = _setup(stk_ser, "M1", mkt, macro_budget_pct=50, mainline_score=78, rrg_quadrant="LEADING")
    assert st_headwind.category == "leader"
    assert st_headwind.conviction_tier == "C"


def test_v5_1_ledger_separated_cohorts_and_weekend_benchmark_backfill() -> None:
    """5) EvolutionSummary separates live_setup_stats vs live_mainline_stats and backfills weekend SPY benchmarks."""
    now_utc = datetime(2026, 12, 10, 21, 30, tzinfo=timezone.utc)
    spy_ser = SymbolSeries(
        spec=SymbolSpec("SPY", "SPY", "etf"),
        dates=["2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09"],
        closes=[600.0, 594.0, 591.0, 588.0],
        quote=QuoteItem(sym="SPY", name="SPY", price=588.0, tsUtc="2026-12-09T21:00:00Z"),
    )
    xlu_ser = SymbolSeries(
        spec=SymbolSpec("XLU", "XLU", "sector_etf"),
        dates=["2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09"],
        closes=[44.0, 43.8, 43.6, 43.5],
        quote=QuoteItem(sym="XLU", name="XLU", price=43.5, tsUtc="2026-12-09T21:00:00Z"),
    )
    mkt = _mk_market(now_utc, {"SPY": spy_ser, "XLU": xlu_ser})

    legacy_sunday_graded = {
        "call_id": "2026-12-06:setup_long:XLU",
        "recorded_date": "2026-12-06",
        "evaluated_date": "2026-12-09",
        "kind": "setup_long",
        "playbook_key": "defensive_hedge",
        "symbol": "XLU",
        "position_pct": 8.0,
        "conviction_tier": "B",
        "entry_price": 44.0,
        "exit_price": 43.5,
        "return_pct": -1.14,
        "barrier_outcome": "time_exit",
        "excess_vs_spy_pct": None,
        "benchmark_symbol": "SPY",
        "benchmark_missing_dates": ["2026-12-06"],
        "outcome": "LOSS",
        "status": "graded",
        "note": "阶段回撤 -1.14% 未达预期（基准缺日 2026-12-06，超额置空）",
    }
    backfilled = _grade_single_entry(legacy_sunday_graded, mkt)
    assert backfilled["benchmark_missing_dates"] == []
    assert backfilled["benchmark_entry_date"] == "2026-12-04"
    assert backfilled["excess_vs_spy_pct"] == 0.86
    assert backfilled["outcome"] == "NEUTRAL"

    entries = [
        backfilled,
        {
            "call_id": "2026-12-04:setup_long:SNPS",
            "recorded_date": "2026-12-04",
            "evaluated_date": "2026-12-09",
            "kind": "setup_long",
            "playbook_key": "leader_momentum",
            "symbol": "SNPS",
            "position_pct": 10.0,
            "conviction_tier": "A",
            "entry_price": 420.0,
            "exit_price": 450.0,
            "return_pct": 7.14,
            "excess_vs_spy_pct": 9.14,
            "outcome": "WIN",
            "status": "graded",
        },
        {
            "call_id": "2026-12-04:mainline:ITB",
            "recorded_date": "2026-12-04",
            "evaluated_date": "2026-12-09",
            "kind": "mainline",
            "playbook_key": "leader_momentum",
            "symbol": "ITB",
            "entry_price": 100.0,
            "exit_price": 95.0,
            "return_pct": -5.0,
            "excess_vs_spy_pct": -3.0,
            "outcome": "LOSS",
            "status": "graded",
        },
    ]
    summary, _ = _compute_calibrations_and_summary(
        now_utc=now_utc, live_entries=entries, replay_entries=[], publish_batch_id="batch-v51"
    )
    assert summary.live_setup_stats is not None
    assert summary.live_mainline_stats is not None
    assert summary.live_setup_stats.win_rate_pct == 100.0
    assert summary.live_mainline_stats.win_rate_pct == 0.0
    assert summary.live_published_stats is not None and summary.live_published_stats.win_rate_pct == 50.0
    rec = reconcile_state_and_ledger(
        {"evolution": summary.model_dump(mode="json")},
        {
            "publish_batch_id": "batch-v51",
            "rules_version": summary.rules_version,
            "ledger_sha256": summary.ledger_sha256,
            "entries": entries,
        },
    )
    assert rec["matched"] is True
