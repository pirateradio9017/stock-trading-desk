"""V3 Audit Package B regression tests (Trading Desk):
- GEM total return with distributions (flat BIL price + positive adj_close vs slight equity gain)
- Yield curve internal closure & mismatch degradation (19bps audit case)
- Domain-coherent mainline binding (IONQ!=cyber, XLP!=gold, LMT!=gold -> INDEPENDENT)
- Valuation premium zero-tolerance (LLY -4.3%, LMT -11%, FTNT -47%) & epistemic lint (MOD->VRT, NET->FTNT)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src.config import SymbolSpec
from src.ingestion.market_data import EquityValuation, MarketSnapshot, SymbolSeries
from src.models.schemas import (
    LinkageTrend,
    LiveResponse,
    MainlineItem,
    QuoteItem,
    SetupValuation,
)
from src.research.macro_regime_signals import evaluate_dual_momentum_gem, evaluate_yield_curve_regime
from src.research.setups import (
    _build_valuation_tag_and_score,
    _infer_mainline_for_symbol,
    _validate_setup_llm_copy_against_valuation,
)


def _dummy_snapshot(series_map: dict[str, SymbolSeries], quotes: list[QuoteItem] | None = None) -> MarketSnapshot:
    now = datetime(2026, 12, 7, 14, 30, tzinfo=timezone.utc)
    q_list = quotes or [s.quote for s in series_map.values() if s.quote is not None]
    live = LiveResponse(
        updatedAt="2026-12-07T14:30:00Z",
        updatedAtEt="2026-12-07 09:30 ET",
        marketSession="INTRADAY",
        count=len(q_list),
        quotes=q_list,
    )
    return MarketSnapshot(
        fetched_at_utc=now,
        live=live,
        series_map=series_map,
        spark_labels=[],
        symbol_sparks={},
        corr_labels=[],
        corr_matrix=[],
        linkage_trend=LinkageTrend(labels=["d1", "d2"], spy_tlt=[0.0, 0.0], nvda_tnx=[0.0, 0.0], btc_qqq=[0.0, 0.0]),
        rotation_assets=[],
    )


def test_gem_uses_total_return_for_cash_hurdle_with_distributions():
    n = 100
    base_d = datetime(2026, 7, 1, tzinfo=timezone.utc)
    dates = [(base_d + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(n)]
    # Equity SPY rises +1.5%, BIL price is flat (-0.1%) due to monthly distributions,
    # while BIL total-return adj_close rises +4.0% -> cash beats equity!
    spy_closes = [100.0 * (1.0 + 0.015 * i / (n - 1)) for i in range(n)]
    bil_closes = [91.50 * (1.0 - 0.001 * i / (n - 1)) for i in range(n)]
    bil_adj = [88.00 * (1.0 + 0.040 * i / (n - 1)) for i in range(n)]

    s_spy = SymbolSeries(
        spec=SymbolSpec("SPY", "SPY", "index"),
        dates=dates,
        closes=spy_closes,
        adj_closes=spy_closes,
        quote=QuoteItem(sym="SPY", name="SPY", price=spy_closes[-1], chg=0.1, tsUtc="2026-12-07T14:30:00Z"),
    )
    s_bil = SymbolSeries(
        spec=SymbolSpec("BIL", "BIL", "bond"),
        dates=dates,
        closes=bil_closes,
        adj_closes=bil_adj,
        quote=QuoteItem(sym="BIL", name="BIL", price=bil_closes[-1], chg=0.0, tsUtc="2026-12-07T14:30:00Z"),
    )
    snap = _dummy_snapshot({"SPY": s_spy, "BIL": s_bil})
    gem = evaluate_dual_momentum_gem(snap)
    assert gem.state == "CASH_BIL"
    assert gem.defensive_pick == "BIL"
    assert gem.cash_hurdle_pct is not None and gem.cash_hurdle_pct > 3.5
    assert gem.window_start_date == dates[0]
    assert gem.window_end_date == dates[-1]
    assert "TOTAL_RETURN" in gem.price_basis


def test_yield_curve_degrades_on_unclosed_19bps_mismatch():
    snap = _dummy_snapshot({})
    # Exact audited mismatch: 10Y=5.08, 3M=4.22 (diff=0.86) vs T10Y3M=0.67 (19bps error)
    fred = {
        "DGS10": ("2026-12-04", 5.08),
        "DGS3MO": ("2026-12-04", 4.22),
        "T10Y3M": ("2026-12-04", 0.67),
    }
    yc = evaluate_yield_curve_regime(snap, fred_metrics=fred)
    assert yc.consistency_status == "DEGRADED_UNCLOSED"
    assert yc.quadrant == "pending"
    assert yc.spread_10y_3m is None


def test_mainline_strict_binding_prevents_ionq_cyber_and_xlp_lmt_gold():
    def _ml(mid: str, title: str, anchor: str, stocks: str) -> MainlineItem:
        return MainlineItem(
            id=mid,
            title=title,
            action="持仓跟踪",
            action_tone="sage",
            first_seen="2026-12-01",
            score=78,
            status="主升",
            chain="chain",
            stocks=stocks,
            anchor_sym=anchor,
            accel=110.0,
            flip=95.0,
            spark=[100.0, 102.0, 105.0],
            plain="plain",
            summary="summary",
            watch_points="watch",
        )

    mainlines = [
        _ml("M1", "网络安全与零信任硬预算主升", "PANW", "PANW:帕洛阿尔托, FTNT:飞塔, NET:Cloudflare"),
        _ml("M2", "黄金避险与宏观利率缓和共振", "GLD", "GLD:黄金ETF, NEM:纽蒙特, XLE:能源ETF"),
    ]
    assert _infer_mainline_for_symbol("IONQ", "equity_quantum", mainlines, {}) == "INDEPENDENT"
    assert _infer_mainline_for_symbol("XLP", "etf", mainlines, {}) == "INDEPENDENT"
    assert _infer_mainline_for_symbol("LMT", "equity_defense", mainlines, {}) == "INDEPENDENT"
    # Genuine members still bind cleanly
    assert _infer_mainline_for_symbol("FTNT", "equity_cyber", mainlines, {}) == "M1"
    assert _infer_mainline_for_symbol("GLD", "commodity", mainlines, {}) == "M2"


def test_valuation_zero_tolerance_and_epistemic_guards_in_setups():
    # LLY: +4.3% premium (disc = -4.3)
    val_lly = SetupValuation(forward_pe=28.14, historical_median_pe=26.97, forward_pe_discount_pct=-4.3, quality_grade="A", note="LLY")
    ok_lly, _ = _validate_setup_llm_copy_against_valuation("低估安全垫 (28.14x 远期PE)", val_lly)
    assert not ok_lly

    # LMT: 18.6x PE but +11% premium -> deterministic builder MUST NOT label 低估安全垫
    val_lmt = SetupValuation(forward_pe=18.6, historical_median_pe=16.75, forward_pe_discount_pct=-11.0, quality_grade="A", note="LMT")
    ser_lmt = SymbolSeries(spec=SymbolSpec("LMT", "洛克希德马丁", "equity_defense"))
    tag_lmt, _ = _build_valuation_tag_and_score(ser_lmt, val_lmt, 5.0, "hedge", None, None, 4.5, llm_val_tag="低估安全垫 (18.6x 远期PE / 较中位溢价11%)")
    assert "低估" not in tag_lmt
    assert "安全垫" not in tag_lmt

    # FTNT: +47% premium + capital extraction
    val_ftnt = SetupValuation(forward_pe=44.51, historical_median_pe=30.30, forward_pe_discount_pct=-46.9, quality_grade="A", note="FTNT")
    ok_ftnt, _ = _validate_setup_llm_copy_against_valuation("低估价值腿，资金从 NET 194倍抽血后往飞塔挪", val_ftnt)
    assert not ok_ftnt

    # MOD->VRT unconfirmed M&A pricing
    ok_mod, _ = _validate_setup_llm_copy_against_valuation("这是产业资本给的报价，已近并购封顶价", SetupValuation(note="MOD"))
    assert not ok_mod
