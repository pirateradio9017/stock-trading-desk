"""Regression tests for v5.2 Conditional Clean-Pivot Gate & '支点反转' semantic relabeling."""

from __future__ import annotations

from src.ingestion.market_data import QuoteItem, SymbolSeries, SymbolSpec
from src.research.evolution import _classify_setup_playbook_key
from src.research.quant_signals import SymbolQuantProfile, is_clean_pivot_base
from src.research.setups import (
    _build_setup_action_plan,
    _playbook_key_for_setup,
    _resolve_category_label,
    _watch_category,
)


def _dummy_series(sym: str = "SCHW", price: float = 93.72, high_52w: float = 114.53) -> SymbolSeries:
    n = 65
    dates = [f"2026-09-{(i % 28) + 1:02d}" for i in range(n)]
    closes = [round(price - 4.0 + i * 0.06, 2) for i in range(n - 1)] + [price]
    return SymbolSeries(
        spec=SymbolSpec(sym, sym, "equity_financial"),
        dates=dates,
        closes=closes,
        opens=[round(c - 0.2, 2) for c in closes],
        highs=[round(c + 0.5, 2) for c in closes],
        lows=[round(c - 0.5, 2) for c in closes],
        volumes=[5_000_000.0] * n,
        high_52w=high_52w,
        quote=QuoteItem(sym=sym, name=sym, price=price, chg=0.4, r5=1.8, r20=3.2, tsUtc="2026-12-10T15:48:53Z"),
    )


def _base_profile(**overrides) -> SymbolQuantProfile:
    defaults = dict(
        sym="SCHW",
        bbi=92.82,
        above_bbi=True,
        bbi_slope_up=True,
        macd_state="bull",
        atr14=2.43,
        atr_pct=2.59,
        atr_ratio=1.07,
        vol_ratio=1.12,
        ice_veto=False,
        ice_veto_reasons=[],
        resid_ir60=-1.39,
        clenow_r2=0.796,
        clenow_slope=0.22,
        cmf20=0.04,
        zscore35=1.10,
        ud_vol_ratio50=1.08,
        bb_pct_120=0.067,
        vcp_squeeze=True,
        pocket_pivot=False,
        fly_overheat=False,
        fly_cmf_div=False,
        fly_chase_wait=False,
        smc_structure="BULL_HH_HL",
        liquidity_sweep_bull=False,
        avwap_low60=92.12,
        poc_90d=92.27,
        overhead_supply_pct=38.0,
        chandelier_22=88.30,
        blacklist_flags=[],
    )
    defaults.update(overrides)
    return SymbolQuantProfile(**defaults)


def test_v5_2_is_clean_pivot_base_filters_dirty_fallen_knives_while_keeping_clean_shallow_reversals() -> None:
    pos_ir = _base_profile(resid_ir60=0.75, overhead_supply_pct=62.0)
    assert is_clean_pivot_base(pos_ir, drawdown_52w_pct=28.0) is True

    clean_neg = _base_profile(resid_ir60=-1.10, overhead_supply_pct=38.0, zscore35=0.65, smc_structure="BULL_HH_HL")
    assert is_clean_pivot_base(clean_neg, drawdown_52w_pct=18.2) is True

    schw_live = _base_profile(resid_ir60=-1.39, overhead_supply_pct=51.2, liquidity_sweep_bull=True)
    assert is_clean_pivot_base(schw_live, drawdown_52w_pct=18.17) is True

    assert is_clean_pivot_base(clean_neg, drawdown_52w_pct=32.0) is False
    assert is_clean_pivot_base(_base_profile(resid_ir60=-0.8, smc_structure="BEAR_LH_LL"), drawdown_52w_pct=15.0) is False
    assert is_clean_pivot_base(_base_profile(resid_ir60=-1.2, zscore35=-0.45), drawdown_52w_pct=16.0) is False
    assert is_clean_pivot_base(
        _base_profile(resid_ir60=-1.2, overhead_supply_pct=60.7, liquidity_sweep_bull=False),
        drawdown_52w_pct=16.6,
    ) is False

    tech_dirty = _base_profile(resid_ir60=-0.98, zscore35=-0.34, overhead_supply_pct=74.6).to_schema()
    assert is_clean_pivot_base(tech_dirty, drawdown_52w_pct=51.4) is False


def test_v5_2_negative_residual_clean_pivot_routes_to_dip_with_pivot_reversal_label_and_pivot_entry_zone() -> None:
    ser = _dummy_series("SCHW", price=93.72, high_52w=114.53)
    dd = round((1.0 - 93.72 / 114.53) * 100.0, 2)

    qp_schw = _base_profile(resid_ir60=-1.39, overhead_supply_pct=51.2, liquidity_sweep_bull=True)
    cat, summary = _watch_category(ser, dd, 1.8, 3.2, quant_profile=qp_schw)
    assert cat == "dip"
    assert "支点反转" in summary
    assert _resolve_category_label(cat, dd, qp_schw) == "支点反转"

    entry_zone, plan = _build_setup_action_plan(
        sym="SCHW",
        spec_category="equity_financial",
        price=93.72,
        stop=90.08,
        target=109.01,
        category=cat,
        tier="B",
        quant_profile=qp_schw,
        suggested_pct=3.0,
        net_rr=3.95,
        drawdown_52w_pct=dd,
    )
    assert "右侧支点" in entry_zone
    assert "无条件离场" in plan

    qp_dirty = _base_profile(resid_ir60=-2.1, overhead_supply_pct=71.0, zscore35=-0.46, liquidity_sweep_bull=False)
    cat_dirty, _ = _watch_category(ser, dd, 0.5, -2.0, quant_profile=qp_dirty)
    assert cat_dirty == "watch"

    qp_leader = _base_profile(resid_ir60=0.35, overhead_supply_pct=30.0)
    cat_ldr, sum_ldr = _watch_category(ser, dd, 1.8, 3.2, quant_profile=qp_leader)
    assert cat_ldr == "leader"
    assert "右侧强势领跑" in sum_ldr
    assert _resolve_category_label(cat_ldr, dd, qp_leader) == "右侧主升"


def test_v5_2_playbook_routing_keeps_dirty_deep_dip_out_of_vcp_breakout() -> None:
    qp_mrvl = _base_profile(sym="MRVL", resid_ir60=-0.98, zscore35=-0.34, overhead_supply_pct=74.6, liquidity_sweep_bull=False)
    assert _playbook_key_for_setup("dip", qp_mrvl, drawdown_52w_pct=51.4) == "deep_value_dip"
    vcp_piv_live = is_clean_pivot_base(qp_mrvl.to_schema(), drawdown_52w_pct=51.4)
    assert _classify_setup_playbook_key("dip", False, False, vcp_piv_live) == "deep_value_dip"

    qp_clean_vcp = _base_profile(resid_ir60=-0.40, zscore35=0.55, overhead_supply_pct=35.0, liquidity_sweep_bull=False)
    assert _playbook_key_for_setup("dip", qp_clean_vcp, drawdown_52w_pct=15.0) == "vcp_breakout"
    assert _classify_setup_playbook_key("dip", False, False, is_clean_pivot_base(qp_clean_vcp.to_schema(), 15.0)) == "vcp_breakout"
