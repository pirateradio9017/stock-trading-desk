"""Integration tests for Real-Money Conviction Ranking, Operating Playbook, and Self-Evolution Ledger."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.config import SymbolSpec
from src.ingestion.market_data import EquityValuation, SymbolSeries
from src.models.schemas import QuantAlert, QuoteItem, SetupValuation
from src.research import run_research_cycle
from src.research.analyst import (
    _build_verifier_prompt,
    build_deterministic_draft,
    build_research_context,
    draft_to_state_response,
)
from src.research.evolution import (
    evaluate_and_calibrate_evolution,
    ledger_path_for,
    record_cycle_predictions,
)
from src.research.quant_signals import SymbolQuantProfile
from src.research.setups import _compute_conviction, _setup, build_setups
from src.research.state_machine import evaluate_governance_window
from test_research import _make_test_bundle


def test_breakout_leader_conviction_ranking_and_hard_veto_gates() -> None:
    now_utc = datetime(2026, 11, 30, 21, 35, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc, vix_price=16.5)

    n = 90
    dates = pd.bdate_range("2026-07-20", periods=n).strftime("%Y-%m-%d").tolist()
    dates[-1] = "2026-11-30"

    # SPY mild benchmark
    spy_c = [round(500.0 + i * 0.1, 2) for i in range(n)]
    bundle.market.series_map["SPY"] = SymbolSeries(
        spec=SymbolSpec("SPY", "标普500 ETF", "etf"),
        dates=dates,
        closes=spy_c,
        quote=QuoteItem(sym="SPY", name="SPY", price=spy_c[-1], chg=0.2, r5=0.6, r20=1.5, tsUtc="2026-11-30T21:00:00Z"),
        opens=spy_c,
        highs=[c + 1.2 for c in spy_c],
        lows=[c - 1.2 for c in spy_c],
        volumes=[40_000_000.0] * n,
    )

    # AAPL: 65d uptrend + 24d VCP base digestion [251..255] + Day-90 Pocket Pivot breakout above 20d high!
    aapl_c: list[float] = []
    aapl_v: list[float] = []
    for i in range(n):
        if i < 65:
            step = 0.72 if i % 4 != 2 else -0.22
            prev = 212.0 if i == 0 else aapl_c[-1]
            aapl_c.append(round(prev + step, 2))
            aapl_v.append(13_000_000.0 if step > 0 else 9_500_000.0)
        elif i < n - 1:
            # 24-session tight consolidation base around 252.5..254.6 (keeps z35 well below overheat)
            osc = (-1.1, 0.8, -0.6, 0.9, -0.4, 0.5)[(i - 65) % 6]
            aapl_c.append(round(253.4 + osc, 2))
            aapl_v.append(10_500_000.0 if osc > 0 else 8_800_000.0)
        else:
            # Fresh right-side breakout above prior 20-day high (254.3) on expanding volume
            aapl_c.append(256.80)
            aapl_v.append(18_500_000.0)

    aapl_o = [round(c - 0.35, 2) for c in aapl_c]
    aapl_h = [round(c + 0.55, 2) for c in aapl_c]
    aapl_l = [round(c - 0.75, 2) for c in aapl_c]
    aapl_o[-1] = aapl_c[-2]
    aapl_h[-1] = round(aapl_c[-1] + 0.3, 2)
    aapl_l[-1] = round(aapl_o[-1] - 0.2, 2)

    aapl_series = SymbolSeries(
        spec=SymbolSpec("AAPL", "苹果", "equity_tech"),
        dates=dates,
        closes=aapl_c,
        quote=QuoteItem(sym="AAPL", name="苹果", price=aapl_c[-1], chg=1.3, r5=2.4, r20=4.2, tsUtc="2026-11-30T21:00:00Z"),
        high_52w=round(aapl_c[-1] * 1.03, 2),
        opens=aapl_o,
        highs=aapl_h,
        lows=aapl_l,
        volumes=aapl_v,
    )
    bundle.market.series_map["AAPL"] = aapl_series
    bundle.market.valuations["AAPL"] = EquityValuation(
        forward_pe=24.0,
        historical_forward_pe=(28.0, 29.5, 30.0, 27.5),
        source_url="https://finance.yahoo.com/quote/AAPL/key-statistics/",
    )

    # Breakout setup MUST NOT lose stop/target levels even though price > prior 20d high!
    aapl_setup = _setup(
        aapl_series,
        "M1",
        bundle.market,
        macro_budget_pct=100,
        mainline_score=82,
        rrg_quadrant="LEADING",
        sec_fundamentals={"AAPL": {"quality_grade": "A", "roe_pct": 45.0, "filed_date": "2026-11-01"}},
        calibration_map={"vcp_breakout": 4, "leader_momentum": 3},
    )
    assert aapl_setup.category == "leader"
    assert aapl_setup.invalidation_price is not None
    assert aapl_setup.target_price is not None
    assert aapl_setup.invalidation_price < aapl_setup.last_price < aapl_setup.target_price
    assert aapl_setup.conviction_score is not None and aapl_setup.conviction_score >= 75
    assert aapl_setup.conviction_tier == "A"
    assert aapl_setup.pillars is not None and aapl_setup.pillars.evolution_adj > 0
    assert "无条件离场" in aapl_setup.action_plan

    # Overheated straight-line chase (z35 >= 2.2) MUST be capped <= 68 (anti-FOMO Fly-Line gate)
    chase_c = [round(220.0 + i * 0.45, 2) for i in range(n - 1)] + [265.80]
    chase_series = SymbolSeries(
        spec=SymbolSpec("AAPL", "苹果", "equity_tech"),
        dates=dates,
        closes=chase_c,
        quote=QuoteItem(sym="AAPL", name="苹果", price=chase_c[-1], chg=2.2, r5=4.8, r20=11.5, tsUtc="2026-11-30T21:00:00Z"),
        high_52w=270.0,
        opens=[round(c - 0.3, 2) for c in chase_c],
        highs=[round(c + 0.4, 2) for c in chase_c],
        lows=[round(c - 0.6, 2) for c in chase_c],
        volumes=[12_000_000.0] * n,
    )
    chase_setup = _setup(
        chase_series,
        "M1",
        bundle.market,
        macro_budget_pct=100,
        mainline_score=82,
        rrg_quadrant="LEADING",
        sec_fundamentals={"AAPL": {"quality_grade": "A", "roe_pct": 45.0, "filed_date": "2026-11-01"}},
    )
    assert (chase_setup.conviction_score or 0) <= 68
    assert "忌追高" in chase_setup.entry_zone

    # Inject heavy-volume bearish Ice-God Veto on NVDA -> must be hard-capped to Tier D (<= 39)
    nvda_c = [round(110.0 + i * 1.0, 2) for i in range(n)]
    nvda_o = [round(c - 0.2, 2) for c in nvda_c]
    nvda_o[-1] = nvda_c[-2]
    nvda_c[-1] = round(nvda_c[-2] * 0.965, 2)
    nvda_h = [max(o, c) + 0.6 for o, c in zip(nvda_o, nvda_c)]
    nvda_l = [min(o, c) - 0.8 for o, c in zip(nvda_o, nvda_c)]
    nvda_v = [15_000_000.0] * (n - 1) + [35_000_000.0]
    bundle.market.series_map["NVDA"] = SymbolSeries(
        spec=SymbolSpec("NVDA", "英伟达", "equity_ai"),
        dates=dates,
        closes=nvda_c,
        quote=QuoteItem(sym="NVDA", name="英伟达", price=nvda_c[-1], chg=-3.5, r5=0.5, r20=9.5, tsUtc="2026-11-30T21:00:00Z"),
        high_52w=205.0,
        opens=nvda_o,
        highs=nvda_h,
        lows=nvda_l,
        volumes=nvda_v,
    )

    dec = evaluate_governance_window(now_utc, has_prev_state=False)
    state = draft_to_state_response(build_deterministic_draft(bundle, None, dec), bundle, dec)
    ranked = build_setups(
        state.mainlines,
        bundle.market,
        macro_budget_pct=100,
        sec_fundamentals={"AAPL": {"quality_grade": "A", "roe_pct": 45.0, "filed_date": "2026-11-01"}},
        calibration_map={"vcp_breakout": 4, "leader_momentum": 3},
    )

    assert [s.rank for s in ranked] == list(range(1, len(ranked) + 1))
    scores = [s.conviction_score or 0 for s in ranked]
    assert scores == sorted(scores, reverse=True)
    assert ranked[0].symbol == "AAPL"

    nvda_ranked = next(s for s in ranked if s.symbol == "NVDA")
    assert nvda_ranked.conviction_tier == "D"
    assert (nvda_ranked.conviction_score or 0) <= 39


def test_closed_loop_evolution_ledger_grades_outcomes_and_injects_feedback(tmp_path: Path) -> None:
    # Cycle 1 on Day T0 (2026-11-25 post-close)
    t0 = datetime(2026, 11, 25, 21, 40, tzinfo=timezone.utc)
    b0 = _make_test_bundle(t0, nvda_price=150.0, itb_r5=5.5, itb_r20=10.0, vix_price=18.0)
    state_file = tmp_path / "state.json"

    res0 = asyncio.run(run_research_cycle(b0, state_path=state_file, use_llm=False))
    assert res0.state.evolution is not None
    assert ledger_path_for(state_file).is_file()
    assert res0.state.evolution.live_pending_calls >= 1

    # Cycle 2 on Day T+3 (3 trading days later: 2026-11-27, 2026-11-30, 2026-12-01)
    t1 = datetime(2026, 12, 1, 21, 40, tzinfo=timezone.utc)
    b1 = _make_test_bundle(t1, nvda_price=136.0, itb_r5=8.2, itb_r20=14.0, vix_price=17.5)
    extra_days = ["2026-11-27", "2026-11-30", "2026-12-01"]
    for sym, ser in list(b1.market.series_map.items()):
        c_last = ser.closes[-1]
        if sym == "ITB":
            # Bullish M1 anchor ITB hits accel and rallies +7% -> WIN!
            new_closes = ser.closes + [round(c_last * 1.03, 2), round(c_last * 1.05, 2), round(c_last * 1.07, 2)]
        elif sym in ("NVDA", "IREN"):
            # Caution/vetoed names fall another -8% -> VETO_SAVED!
            new_closes = ser.closes + [round(c_last * 0.96, 2), round(c_last * 0.94, 2), round(c_last * 0.92, 2)]
        else:
            new_closes = ser.closes + [c_last, round(c_last * 1.005, 2), round(c_last * 1.01, 2)]
        q_upd = ser.quote.model_copy(update={"price": new_closes[-1], "tsUtc": "2026-12-01T21:00:00Z"}) if ser.quote else None
        b1.market.series_map[sym] = SymbolSeries(
            spec=ser.spec,
            dates=ser.dates + extra_days,
            closes=new_closes,
            quote=q_upd,
        )

    res1 = asyncio.run(run_research_cycle(b1, state_path=state_file, use_llm=False))
    evo1 = res1.state.evolution
    assert evo1 is not None
    assert evo1.live_total_graded >= 2
    live_outcomes = {g.outcome for g in evo1.recent_graded if g.source_mode == "live_ledger"}
    assert "WIN" in live_outcomes or "VETO_SAVED" in live_outcomes

    # Verify evolution context is injected into both primary LLM briefing and Red-Team Verifier prompt
    dec1 = evaluate_governance_window(t1, has_prev_state=True)
    ctx_str = build_research_context(b1, res0.state, dec1, evolution_summary=evo1)
    assert "2b. 系统自我进化账本与战法胜率校准" in ctx_str
    ver_str = _build_verifier_prompt(res1.state, b1, dec1, evolution_summary=evo1)
    assert "系统进化错题约束:" in ver_str


def test_spa_bundle_synced_and_contains_layered_ui_sections() -> None:
    import json
    from scripts.deploy_worker import (
        CALENDAR_JSON,
        FRONTEND_HTML,
        WORKER_CALENDAR_JS,
        WORKER_SPA_JS,
    )

    html = FRONTEND_HTML.read_text(encoding="utf-8")
    spa_js = WORKER_SPA_JS.read_text(encoding="utf-8")
    expected_spa = f"const INDEX_HTML = {json.dumps(html, ensure_ascii=False)};\nexport default INDEX_HTML;\n"
    assert spa_js == expected_spa, "worker/src/spa_html.js is out of sync with frontend/index.html"

    cal_obj = json.loads(CALENDAR_JSON.read_text(encoding="utf-8"))
    cal_js = WORKER_CALENDAR_JS.read_text(encoding="utf-8")
    expected_cal = (
        f"// Auto-generated from src/us_market_calendar.json by scripts/deploy_worker.py\n"
        f"const US_MARKET_CALENDAR = {json.dumps(cal_obj, ensure_ascii=False, indent=2)};\n"
        f"export default US_MARKET_CALENDAR;\n"
    )
    assert cal_js == expected_cal, "worker/src/calendar_data.js is out of sync with src/us_market_calendar.json"

    for marker in (
        "真金白银信任度",
        "复盘核验与战法自适应进化",
        "researchCalPill",
    ):
        assert marker in html
        assert marker in spa_js
    for removed in (
        "btnColorScheme",
        "盘面风控与选股过滤",
        "judgment-kicker",
        "今日主线判断",
        "周末复盘判断",
        "休市复盘判断",
    ):
        assert removed not in html
        assert removed not in spa_js


def test_conviction_phase4_hard_caps_and_wait_pullback_label() -> None:
    """Guard Phase 4 hard caps in _compute_conviction: deep 52w drawdown, negative ROE, extreme PE/premium & wait label."""
    series = SymbolSeries(
        spec=SymbolSpec("TEST", "测试股", "equity_ai"),
        dates=["2026-11-30"],
        closes=[100.0],
        quote=QuoteItem(sym="TEST", name="测试股", price=100.0, chg=1.0, r5=3.0, r20=6.0, tsUtc="2026-11-30T21:00:00Z"),
        high_52w=220.0,
    )
    bull_profile = SymbolQuantProfile(
        sym="TEST",
        bbi=96.0,
        above_bbi=True,
        bbi_slope_up=True,
        macd_state="bull",
        atr14=2.5,
        atr_pct=2.5,
        atr_ratio=1.0,
        vol_ratio=1.3,
        ice_veto=False,
        ice_veto_reasons=[],
        resid_ir60=1.5,
        clenow_r2=0.80,
        clenow_slope=0.35,
        cmf20=0.10,
        zscore35=0.8,
        ud_vol_ratio50=1.35,
        bb_pct_120=0.25,
        vcp_squeeze=False,
        pocket_pivot=False,
        fly_overheat=False,
        fly_cmf_div=False,
        fly_chase_wait=False,
        smc_structure="BULL_HH_HL",
        liquidity_sweep_bull=False,
        avwap_low60=94.0,
        poc_90d=95.0,
        overhead_supply_pct=15.0,
        chandelier_22=92.0,
        blacklist_flags=[],
        signal_action="残差强势跟踪",
    )

    # 1) Deep 52w drawdown (>40%) caps trend_alpha at <= 15/25 (while <=40% stays uncapped at 25)
    healthy_val = SetupValuation(
        forward_pe=20.0,
        forward_pe_discount_pct=40.0,
        roe_pct=28.0,
        quality_grade="A",
        note="healthy",
    )
    _, _, label_ok, pillars_shallow = _compute_conviction(
        series=series,
        category="leader",
        valuation=healthy_val,
        quant_profile=bull_profile,
        risk_guide_eligible=True,
        net_rr=2.5,
        macro_budget_pct=100,
        mainline_score=80,
        rrg_quadrant="LEADING",
        drawdown_52w_pct=35.0,
    )
    assert pillars_shallow.trend_alpha == 25
    assert label_ok == "A级 · 真金白银击球"

    _, _, _, pillars_deep = _compute_conviction(
        series=series,
        category="dip",
        valuation=healthy_val,
        quant_profile=bull_profile,
        risk_guide_eligible=True,
        net_rr=2.5,
        macro_budget_pct=100,
        mainline_score=80,
        rrg_quadrant="LEADING",
        drawdown_52w_pct=55.9,
    )
    assert pillars_deep.trend_alpha <= 15

    # 2) Negative/zero ROE caps valuation_quality at <= 8/20 even with quality_grade='A' and steep discount
    neg_roe_val = SetupValuation(
        forward_pe=18.0,
        forward_pe_discount_pct=40.0,
        roe_pct=-3.2,
        quality_grade="A",
        note="neg roe",
    )
    _, _, _, pillars_neg_roe = _compute_conviction(
        series=series,
        category="leader",
        valuation=neg_roe_val,
        quant_profile=bull_profile,
        risk_guide_eligible=True,
        net_rr=2.5,
        macro_budget_pct=100,
        mainline_score=80,
        rrg_quadrant="LEADING",
        drawdown_52w_pct=10.0,
    )
    assert pillars_neg_roe.valuation_quality <= 8

    # 3) Extreme forward PE (>150x) or >200% premium (discount < -200%) caps valuation_quality at <= 9/20
    for extreme_val in (
        SetupValuation(forward_pe=220.0, forward_pe_discount_pct=10.0, roe_pct=25.0, quality_grade="A", note="high pe"),
        SetupValuation(forward_pe=40.0, forward_pe_discount_pct=-250.0, roe_pct=25.0, quality_grade="A", note="high prem"),
    ):
        _, _, _, pillars_ext = _compute_conviction(
            series=series,
            category="leader",
            valuation=extreme_val,
            quant_profile=bull_profile,
            risk_guide_eligible=True,
            net_rr=2.5,
            macro_budget_pct=100,
            mainline_score=80,
            rrg_quadrant="LEADING",
            drawdown_52w_pct=10.0,
        )
        assert pillars_ext.valuation_quality <= 9

    # 4) Tier A with WAIT_PULLBACK or fly_chase_wait must never show '真金白银击球'
    wait_profile = SymbolQuantProfile(**{**bull_profile.__dict__, "fly_chase_wait": True})
    _, tier_wait, label_wait, _ = _compute_conviction(
        series=series,
        category="dip",
        valuation=healthy_val,
        quant_profile=wait_profile,
        risk_guide_eligible=True,
        net_rr=2.5,
        macro_budget_pct=100,
        mainline_score=80,
        rrg_quadrant="LEADING",
        drawdown_52w_pct=10.0,
    )
    assert tier_wait == "A"
    assert label_wait == "A级 · 优质标的等回踩"
    assert "真金白银击球" not in label_wait
