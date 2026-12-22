"""Comprehensive tests for AI Quant Research Team integrations (P1 Data, P2 Logic, P3 Verifier Lite)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.config import ALL_SYMBOLS, QUANT_MACRO_SYMBOLS, SymbolSpec
from src.ingestion.market_data import (
    ScreenerMover,
    SymbolSeries,
    _build_corr_matrix_with_samples,
    _parse_yahoo_chart,
)
from src.ingestion.primary_sources import build_macro_proxies
from src.models.schemas import QuoteItem
from src.research import run_research_cycle
from src.research.analyst import (
    _DraftRedTeamReview,
    build_deterministic_draft,
    build_research_context,
    draft_to_state_response,
    run_red_team_verifier,
)
from src.research.auditor import audit_and_repair_state
from src.research.quant_signals import (
    compute_atr_ruler,
    compute_net_reward_risk,
    compute_reference_risk_guide,
    compute_symbol_quant_profile,
    evaluate_macro_environment,
    evaluate_quant_guard,
    filter_quality_movers,
)
from src.research.setups import build_setups
from src.research.state_machine import evaluate_governance_window
from test_research import _make_test_bundle


def _make_ohlcv_series(
    sym: str = "NVDA",
    category: str = "equity_ai",
    n: int = 50,
    *,
    base_price: float = 100.0,
    step: float = 0.6,
    last_bar: tuple[float, float, float, float, float] | None = None,
    base_vol: float = 2_000_000.0,
) -> SymbolSeries:
    dates = [f"2026-09-{d:02d}" for d in range(1, 31)] + [f"2026-10-{d:02d}" for d in range(1, n - 29)]
    dates = dates[:n]
    opens, highs, lows, closes, volumes = [], [], [], [], []
    for i in range(n):
        c = round(base_price + i * step, 2)
        o = round(c - 0.3, 2)
        h = round(c + 1.2, 2)
        lo = round(c - 1.2, 2)
        v = base_vol
        opens.append(o)
        highs.append(h)
        lows.append(lo)
        closes.append(c)
        volumes.append(v)
    if last_bar is not None:
        opens[-1], highs[-1], lows[-1], closes[-1], volumes[-1] = last_bar
    q = QuoteItem(
        sym=sym,
        name=sym,
        price=closes[-1],
        chg=round((closes[-1] / closes[-2] - 1.0) * 100.0, 2),
        r5=round((closes[-1] / closes[-6] - 1.0) * 100.0, 2),
        r20=round((closes[-1] / closes[-21] - 1.0) * 100.0, 2),
        source="yahoo_v8",
        tsUtc="2026-11-26T16:00:00Z",
    )
    return SymbolSeries(
        spec=SymbolSpec(sym, sym, category),
        dates=dates,
        closes=closes,
        quote=q,
        high_52w=max(highs) * 1.1,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=volumes,
    )


def test_p1_yahoo_ohlcv_parsing_and_quant_macro_symbols() -> None:
    assert {s.sym for s in QUANT_MACRO_SYMBOLS} == {"^VIX3M", "^IRX"}
    all_syms = {s.sym for s in ALL_SYMBOLS}
    assert "^VIX3M" in all_syms and "^IRX" in all_syms

    spec = SymbolSpec("NVDA", "英伟达", "equity_ai")
    base_ts = 1793000000
    n = 30
    timestamps = [base_ts + i * 86400 for i in range(n)]
    opens = [140.0 + i * 0.4 for i in range(n)]
    highs = [o + 2.0 for o in opens]
    lows = [o - 1.5 for o in opens]
    closes = [o + 0.5 for o in opens]
    volumes = [5_000_000.0 + i * 50_000.0 for i in range(n)]
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "regularMarketPrice": closes[-1],
                        "regularMarketChangePercent": 1.25,
                        "regularMarketTime": timestamps[-1],
                    },
                    "timestamp": timestamps,
                    "indicators": {
                        "quote": [
                            {
                                "open": opens,
                                "high": highs,
                                "low": lows,
                                "close": closes,
                                "volume": volumes,
                            }
                        ]
                    },
                }
            ]
        }
    }
    series = _parse_yahoo_chart(spec, payload, market_session="INTRADAY", now_utc=datetime(2026, 11, 26, 15, 0, tzinfo=timezone.utc))
    assert len(series.opens) == n
    assert len(series.highs) == n
    assert len(series.lows) == n
    assert len(series.volumes) == n

    prof = compute_symbol_quant_profile(series)
    assert prof.bbi is not None and prof.above_bbi is True
    assert prof.macd_state == "bull"
    assert prof.atr14 is not None and prof.atr14 > 0
    assert prof.vol_ratio is not None and prof.vol_ratio > 0
    assert prof.ice_veto is False


def test_p1_vix3m_term_inversion_and_irx_spread_in_macro_proxies_and_env() -> None:
    now_utc = datetime(2026, 11, 26, 15, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc, vix_price=20.5)

    # Inject ^VIX3M=18.5 (spot VIX inverted above VIX3M: ratio ~ 1.11) and ^IRX=4.18 (spread +0.50%)
    base_dates = bundle.market.series_map["^VIX"].dates
    for sym, name, cat, px in (
        ("^VIX3M", "3个月波动率 VIX3M", "volatility", 18.5),
        ("^IRX", "13周短端美债收益率", "rates", 4.18),
    ):
        q = QuoteItem(sym=sym, name=name, price=px, chg=0.1, r5=0.2, r20=0.4, source="yahoo_v8", tsUtc="2026-11-26T10:00:00Z")
        bundle.market.series_map[sym] = SymbolSeries(
            spec=SymbolSpec(sym, name, cat),
            dates=base_dates,
            closes=[px] * len(base_dates),
            quote=q,
        )

    macros = build_macro_proxies(bundle.market, now_utc)
    sent = next(m for m in macros if m.chain_id == "sentiment")
    rate = next(m for m in macros if m.chain_id == "rate")
    assert sent.wind == "逆风" and sent.state == "波动率期限倒挂"
    assert "VIX/VIX3M" in sent.m1_sub
    assert "10Y-3M" in rate.m1_sub

    env = evaluate_macro_environment(bundle.market)
    assert env.vix_term_ratio == pytest.approx(20.5 / 18.5, abs=0.002)
    assert env.rate_spread_10y_3m == pytest.approx(4.68 - 4.18, abs=0.01)
    assert env.status in ("cautious", "defensive")
    assert env.risk_budget_pct <= 60


def test_p2_ice_god_volume_price_veto_three_rules_and_risk_guide() -> None:
    # Rule 1: 高位放量大阴 (pos_60 >= 0.75, ret_1d <= -2.5%, vol_ratio >= 1.5)
    prev_c = 100.0 + 48 * 0.6  # 128.8
    s_heavy_bear = _make_ohlcv_series(
        "NVDA",
        last_bar=(prev_c, prev_c + 0.5, prev_c - 6.0, round(prev_c * 0.96, 2), 4_000_000.0),
    )
    p1 = compute_symbol_quant_profile(s_heavy_bear)
    assert p1.ice_veto is True
    assert any("高位放量大阴" in r for r in p1.ice_veto_reasons)

    # Rule 2: 放量滞涨 (vol_ratio >= 1.6, |ret_1d| < 0.8%, upper_wick >= 0.45)
    s_stagnation = _make_ohlcv_series(
        "AVGO",
        last_bar=(prev_c, prev_c + 5.0, prev_c - 0.5, prev_c + 0.2, 4_200_000.0),
    )
    p2 = compute_symbol_quant_profile(s_stagnation)
    assert p2.ice_veto is True
    assert any("放量滞涨" in r for r in p2.ice_veto_reasons)

    # Rule 3: 破位无量反抽 (below downward BBI with vol_ratio < 0.85)
    s_broken = _make_ohlcv_series(
        "AMD",
        base_price=180.0,
        step=-1.2,
        last_bar=(118.0, 121.0, 117.5, 119.0, 900_000.0),
    )
    p3 = compute_symbol_quant_profile(s_broken)
    assert p3.above_bbi is False and p3.bbi_slope_up is False
    assert p3.ice_veto is True
    assert any("破位下倾BBI无量反抽" in r for r in p3.ice_veto_reasons)

    # Reference Risk Guide: veto blocks sizing, crypto observe-only blocks sizing, healthy equity sizes cleanly
    rg_veto = compute_reference_risk_guide(s_heavy_bear, p1, price=123.6, stop=115.0, target=145.0)
    assert rg_veto.eligible is False and rg_veto.suggested_notional_pct == 0.0

    s_crypto = _make_ohlcv_series("COIN", category="equity_crypto")
    p_crypto = compute_symbol_quant_profile(s_crypto)
    rg_crypto = compute_reference_risk_guide(s_crypto, p_crypto, price=129.0, stop=115.0, target=160.0)
    assert rg_crypto.eligible is False and "流动性温度计" in rg_crypto.note

    s_clean = _make_ohlcv_series("TSM", category="equity_ai")
    p_clean = compute_symbol_quant_profile(s_clean)
    assert p_clean.ice_veto is False
    rg_clean = compute_reference_risk_guide(s_clean, p_clean, price=129.0, stop=120.0, target=150.0)
    assert rg_clean.eligible is True
    assert rg_clean.suggested_notional_pct is not None and 0 < rg_clean.suggested_notional_pct <= 35.0
    assert rg_clean.net_reward_risk == compute_net_reward_risk(129.0, 120.0, 150.0)

    # ATR ruler adapts wider for volatile asset vs tighter for low-vol asset
    a_low, f_low = compute_atr_ruler(100.0, atr14=1.2)
    a_hi, f_hi = compute_atr_ruler(100.0, atr14=6.0)
    assert (a_hi - f_hi) > (a_low - f_low) * 3.0

    # Screener penny & crypto filter
    filtered = filter_quality_movers(
        [
            ScreenerMover("day_gainers", "PENNY", "Junk Penny", 2.1, 45.0, 1_000_000),
            ScreenerMover("day_gainers", "BTC-USD", "Bitcoin", 65000.0, 5.0, 50_000),
            ScreenerMover("day_gainers", "NVDA", "NVIDIA", 150.0, 4.2, 40_000_000),
        ]
    )
    assert [m.sym for m in filtered] == ["NVDA"]


def test_p2_quant_guard_detects_cluster_overlap_and_volume_price_conflict() -> None:
    now_utc = datetime(2026, 11, 26, 14, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)

    # Make NVDA and IREN move in lockstep (+0.99 corr) and inject Ice-God veto on NVDA while M1 is offensive ("sage").
    base_dates = bundle.market.series_map["NVDA"].dates
    n = len(base_dates)
    osc = [((-1) ** i) * (0.8 + (i % 5) * 0.4) for i in range(n)]
    nvda_closes = [round(120.0 + i * 0.5 + osc[i], 2) for i in range(n)]
    iren_closes = [round(15.0 + (nvda_closes[i] - 120.0) * 0.2, 2) for i in range(n)]
    # Last bar on NVDA: high-position heavy-volume bearish drop
    nvda_closes[-1] = round(nvda_closes[-2] * 0.96, 2)
    nvda_opens = [c - 0.2 for c in nvda_closes]
    nvda_opens[-1] = nvda_closes[-2]
    nvda_highs = [max(o, c) + 0.8 for o, c in zip(nvda_opens, nvda_closes)]
    nvda_lows = [min(o, c) - 0.8 for o, c in zip(nvda_opens, nvda_closes)]
    nvda_vols = [2_000_000.0] * (n - 1) + [5_000_000.0]

    bundle.market.series_map["NVDA"] = SymbolSeries(
        spec=SymbolSpec("NVDA", "英伟达", "equity_ai"),
        dates=base_dates,
        closes=nvda_closes,
        quote=bundle.market.get_quote("NVDA").model_copy(update={"price": nvda_closes[-1]}),
        opens=nvda_opens,
        highs=nvda_highs,
        lows=nvda_lows,
        volumes=nvda_vols,
    )
    bundle.market.series_map["IREN"] = SymbolSeries(
        spec=SymbolSpec("IREN", "IREN", "equity_cloud_power"),
        dates=base_dates,
        closes=iren_closes,
        quote=bundle.market.get_quote("IREN").model_copy(update={"price": iren_closes[-1]}),
    )
    _, samples = _build_corr_matrix_with_samples(bundle.market.series_map)
    bundle.market.corr_samples = samples

    decision = evaluate_governance_window(now_utc, has_prev_state=False)
    draft = build_deterministic_draft(bundle, None, decision)
    state = draft_to_state_response(draft, bundle, decision)
    # Force NVDA mainline into offensive "sage" tone so auditor catches the conflict
    patched_mls = [
        m.model_copy(update={"action": "顺势进攻", "action_tone": "sage"}) if m.anchor_sym == "NVDA" else m
        for m in state.mainlines
    ]
    state = state.model_copy(update={"mainlines": patched_mls})

    alerts = evaluate_quant_guard(state, bundle.market)
    kinds = {a.kind for a in alerts}
    assert "cluster_overlap" in kinds
    assert "volume_price_conflict" in kinds

    audited, report = audit_and_repair_state(state, bundle, engine_mode="deepseek", model_used="deepseek-flash")
    assert report.passed is True
    assert len(report.checks) == 6
    assert "6维自审 6/6 通过" in audited.meta.self_review
    assert len(audited.quant_alerts) >= 2
    assert audited.analytics.corrSamples == samples

    # Briefing contains section 4b quant diagnostics
    ctx = build_research_context(bundle, None, decision)
    assert "4b. 量化团队确定性风控与量价门控" in ctx
    assert "量价否决" in ctx

    # Setups populate technicals and risk_guide
    setups = build_setups(audited.mainlines, bundle.market)
    nvda_setup = next((s for s in setups if s.symbol == "NVDA"), None)
    assert nvda_setup is not None
    assert nvda_setup.technicals is not None and nvda_setup.technicals.ice_veto is True
    assert nvda_setup.risk_guide is not None and nvda_setup.risk_guide.eligible is False


def test_p3_cross_provider_red_team_verifier_and_nonfatal_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import src.research.analyst as analyst

    # 2026-11-27 13:40 ET (18:40 UTC) is early-close REBALANCE_WINDOW
    now_utc = datetime(2026, 11, 27, 18, 40, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)
    dec = evaluate_governance_window(now_utc, has_prev_state=False)
    draft = build_deterministic_draft(bundle, None, dec)

    # Seed prior accepted state so this run is a real post-close rebalance (not cold start)
    state_path = tmp_path / "state.json"
    prev_state = draft_to_state_response(draft, bundle, dec)
    state_path.write_text(prev_state.model_dump_json(), encoding="utf-8")

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.delenv("DESK_ENABLE_RED_TEAM_VERIFIER", raising=False)
    monkeypatch.delenv("DESK_ENABLE_VERIFIER", raising=False)

    verifier_calls: list[str] = []

    def fake_deepseek(*args):
        return draft

    def fake_gemini_verifier(api_key, model_name, prompt, timeout_sec=25.0):
        verifier_calls.append(model_name)
        return _DraftRedTeamReview(
            verdict="WARN",
            summary="主线框架完整，但需留意算力与新云同源波动及高利率逆风。",
            challenges=["M1 与 M3 相关性偏高，建议合并控制风险预算。"],
        )

    monkeypatch.setattr(analyst, "_call_deepseek_sync", fake_deepseek)
    monkeypatch.setattr(analyst, "_call_gemini_verifier_sync", fake_gemini_verifier)

    # Default fail-safe: verifier stays OFF until explicitly enabled via env or enable_verifier=True
    res_off = asyncio.run(run_research_cycle(bundle, state_path=state_path, use_llm=True))
    assert res_off.engine_mode == "deepseek"
    assert len(verifier_calls) == 0
    assert res_off.state.red_team_review is None

    monkeypatch.setenv("DESK_ENABLE_RED_TEAM_VERIFIER", "1")
    res = asyncio.run(run_research_cycle(bundle, state_path=state_path, use_llm=True))
    assert res.engine_mode == "deepseek"
    assert len(verifier_calls) == 1
    assert res.state.red_team_review is not None
    assert res.state.red_team_review.reviewer_engine == "gemini"
    assert res.state.red_team_review.verdict == "WARN"
    assert "红队冷审: WARN" in res.state.meta.self_review

    # Error in verifier is strictly non-fatal and never blocks publication
    def broken_verifier(*args, **kwargs):
        raise RuntimeError("503 verifier timeout")

    monkeypatch.setattr(analyst, "_call_gemini_verifier_sync", broken_verifier)
    res_err = asyncio.run(run_research_cycle(bundle, state_path=state_path, use_llm=True))
    assert res_err.engine_mode == "deepseek"
    assert res_err.state.red_team_review is None
    assert res_err.audit.passed is True

    # Direct unit test: missing opposite key returns None cleanly
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    none_review = asyncio.run(
        run_red_team_verifier(prev_state, bundle, dec, primary_engine="deepseek")
    )
    assert none_review is None


def test_p2_early_close_half_day_volume_normalized_and_intraday_bar_guarded() -> None:
    # Simulate Black Friday 2026-11-27 half-day (3.5h session -> ~53% raw volume) below downward BBI
    s_half = _make_ohlcv_series(
        "NVDA",
        base_price=180.0,
        step=-1.2,
        last_bar=(118.0, 121.0, 117.5, 119.0, 1_050_000.0),  # 0.525x raw -> ~0.975x normalized!
    )
    s_half.dates[-1] = "2026-11-27"  # Known NYSE early-close half-day
    p_half = compute_symbol_quant_profile(s_half)
    assert p_half.vol_ratio is not None and p_half.vol_ratio >= 0.90
    assert p_half.ice_veto is False

    # During live US INTRADAY on the same date, an incomplete morning bar must not trigger low-vol Rule 3
    s_intra = _make_ohlcv_series(
        "NVDA",
        base_price=180.0,
        step=-1.2,
        last_bar=(118.0, 121.0, 117.5, 119.0, 600_000.0),  # early morning volume
    )
    s_intra.dates[-1] = "2026-11-30"
    p_intra = compute_symbol_quant_profile(
        s_intra,
        now_utc=datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc),  # 10:00 ET INTRADAY
    )
    assert p_intra.ice_veto is False

    # 24h continuous futures/crypto on current unfinished UTC/ET day must also skip low-vol Rule 3
    s_gold = _make_ohlcv_series(
        "GC=F",
        category="commodity",
        base_price=3800.0,
        step=-4.0,
        last_bar=(3610.0, 3625.0, 3600.0, 3615.0, 800_000.0),
    )
    s_gold.dates[-1] = "2026-11-30"
    p_gold = compute_symbol_quant_profile(
        s_gold,
        now_utc=datetime(2026, 11, 30, 14, 15, tzinfo=timezone.utc),
    )
    assert p_gold.ice_veto is False

    # Category='avoid' gates reference risk sizing to 0% even when stop distance looks wide
    s_iren = _make_ohlcv_series("IREN", category="equity_cloud_power")
    p_iren = compute_symbol_quant_profile(s_iren)
    rg_avoid = compute_reference_risk_guide(
        s_iren, p_iren, price=129.0, stop=120.0, target=155.0, category="avoid"
    )
    assert rg_avoid.eligible is False
    assert rg_avoid.suggested_notional_pct == 0.0
    assert "风险警示" in rg_avoid.note


def test_intraday_u_curve_volume_pacing_and_4th_distribution_veto() -> None:
    # 1. US INTRADAY at 11:47 ET (137/390m elapsed, ~44.4% expected cumulative vol)
    # A 0.44x raw cumulative volume should project to ~1.00x (vol_projected=True), NOT false 0.44x!
    s_midday = _make_ohlcv_series(
        "NVDA",
        n=60,
        last_bar=(135.0, 136.5, 134.0, 136.0, 888_000.0),  # 0.444 * 2_000_000
    )
    s_midday.dates[-1] = "2026-11-30"
    p_mid = compute_symbol_quant_profile(
        s_midday,
        now_utc=datetime(2026, 11, 30, 16, 47, tzinfo=timezone.utc),  # 11:47 ET
    )
    assert p_mid.vol_projected is True
    assert p_mid.vol_ratio is not None and 0.90 <= p_mid.vol_ratio <= 1.15
    assert p_mid.ice_veto is False

    # Very early morning (09:35 ET, elapsed < 20m): fall back to prior completed bar (vol_projected=False)
    p_early = compute_symbol_quant_profile(
        s_midday,
        now_utc=datetime(2026, 11, 30, 14, 35, tzinfo=timezone.utc),  # 09:35 ET
    )
    assert p_early.vol_projected is False
    assert p_early.vol_ratio == pytest.approx(1.0, abs=0.05)

    # 2. 4th Ice-God rule: >= 3 heavy-volume down sessions in last 10 completed bars (派发群)
    s_dist = _make_ohlcv_series("AVGO", n=55, base_price=140.0, step=0.2)
    for offset in (-8, -5, -2):
        prev_c = s_dist.closes[offset - 1]
        s_dist.closes[offset] = round(prev_c * 0.975, 2)
        s_dist.opens[offset] = prev_c
        s_dist.lows[offset] = round(prev_c * 0.97, 2)
        s_dist.highs[offset] = round(prev_c * 1.002, 2)
        s_dist.volumes[offset] = 3_200_000.0
    p_dist = compute_symbol_quant_profile(s_dist)
    assert p_dist.ice_veto is True
    assert any("派发群" in r for r in p_dist.ice_veto_reasons)


def test_institutional_signals_rrg_flyline_spring_and_macro_budget_scaling() -> None:
    import pandas as pd
    from src.research.quant_signals import compute_rrg_quadrant

    n = 130
    dates = pd.bdate_range("2026-04-01", periods=n).strftime("%Y-%m-%d").tolist()

    # Flat/mild benchmark SPY
    spy_closes = [round(500.0 + i * 0.12 + ((-1) ** i) * 0.6, 2) for i in range(n)]
    spy_s = SymbolSeries(
        spec=SymbolSpec("SPY", "标普500 ETF", "etf"),
        dates=dates,
        closes=spy_closes,
        quote=QuoteItem(sym="SPY", name="SPY", price=spy_closes[-1], chg=0.2, r5=0.5, r20=1.2, tsUtc="2026-11-30T21:00:00Z"),
        opens=spy_closes,
        highs=[c + 1.5 for c in spy_closes],
        lows=[c - 1.5 for c in spy_closes],
        volumes=[50_000_000.0] * n,
    )

    # Strong smooth institutional leader (high Clenow R2, positive Residual IR vs SPY, valid AVWAP/POC/Chandelier)
    lead_closes = [round(100.0 * (1.004 ** i) + ((-1) ** i) * 0.3, 2) for i in range(n)]
    lead_opens = [round(c - 0.5, 2) for c in lead_closes]
    lead_highs = [round(c + 0.3, 2) for c in lead_closes]
    lead_lows = [round(c - 0.9, 2) for c in lead_closes]
    # Clean strong pocket pivot on final bar (closes near high, +1.8% gain, 1.6x vol)
    lead_opens[-1] = lead_closes[-2]
    lead_closes[-1] = round(lead_closes[-2] * 1.018, 2)
    lead_highs[-1] = round(lead_closes[-1] + 0.2, 2)
    lead_lows[-1] = round(lead_opens[-1] - 0.3, 2)
    lead_vols = [3_000_000.0] * (n - 1) + [4_800_000.0]
    lead_s = SymbolSeries(
        spec=SymbolSpec("TSM", "台积电", "equity_ai"),
        dates=dates,
        closes=lead_closes,
        quote=QuoteItem(sym="TSM", name="TSM", price=lead_closes[-1], chg=0.8, r5=2.4, r20=8.5, tsUtc="2026-11-30T21:00:00Z"),
        opens=lead_opens,
        highs=lead_highs,
        lows=lead_lows,
        volumes=lead_vols,
    )
    prof = compute_symbol_quant_profile(lead_s, bench_series=spy_s)
    assert prof.clenow_r2 is not None and prof.clenow_r2 >= 0.90
    assert prof.resid_ir60 is not None and prof.resid_ir60 > 1.0
    assert prof.avwap_low60 is not None and prof.avwap_low60 > 0
    assert prof.poc_90d is not None and prof.poc_90d > 0
    assert prof.overhead_supply_pct is not None and 0.0 <= prof.overhead_supply_pct <= 100.0
    assert prof.chandelier_22 is not None and prof.chandelier_22 > 0
    assert prof.ud_vol_ratio50 is not None and prof.ud_vol_ratio50 > 1.0
    assert prof.pocket_pivot is True

    # RRG quadrant: accelerating leader should classify LEADING or IMPROVING; laggard should be LAGGING/WEAKENING
    sec_lead = pd.Series(lead_closes, index=pd.to_datetime(dates))
    ben_ser = pd.Series(spy_closes, index=pd.to_datetime(dates))
    rrg_lead = compute_rrg_quadrant(sec_lead, ben_ser)
    assert rrg_lead["quadrant"] in ("LEADING", "IMPROVING")
    assert rrg_lead["rs_ratio"] > 100.0

    # Wyckoff Spring / Liquidity Sweep on final bar (pierces prior 20d low and closes strong upper half on >=0.9x vol)
    spring_closes = [100.0 + (i % 5) * 0.4 for i in range(n)]
    spring_opens = [c - 0.1 for c in spring_closes]
    spring_highs = [c + 1.0 for c in spring_closes]
    spring_lows = [c - 1.0 for c in spring_closes]
    spring_vols = [2_000_000.0] * n
    prior_lo20 = min(spring_lows[-21:-1])
    spring_lows[-1] = round(prior_lo20 - 1.5, 2)
    spring_highs[-1] = round(prior_lo20 + 3.0, 2)
    spring_opens[-1] = round(prior_lo20 + 0.5, 2)
    spring_closes[-1] = round(prior_lo20 + 2.4, 2)  # close_pos > 0.55 and > prior_lo20
    spring_vols[-1] = 2_400_000.0
    s_spring = SymbolSeries(
        spec=SymbolSpec("NVDA", "英伟达", "equity_ai"),
        dates=dates,
        closes=spring_closes,
        quote=QuoteItem(sym="NVDA", name="NVDA", price=spring_closes[-1], chg=1.5, r5=1.0, r20=0.5, tsUtc="2026-11-30T21:00:00Z"),
        opens=spring_opens,
        highs=spring_highs,
        lows=spring_lows,
        volumes=spring_vols,
    )
    p_spring = compute_symbol_quant_profile(s_spring)
    assert p_spring.liquidity_sweep_bull is True
    assert "P4:Spring扫损" in p_spring.playbook_tags

    # Fly-Line V2 Overheat (parabolic spike with Z35 >= 2.2) halves reference notional
    over_closes = [100.0] * (n - 5) + [106.0, 112.0, 118.0, 125.0, 134.0]
    s_over = SymbolSeries(
        spec=SymbolSpec("LITE", "Lumentum", "equity_optical"),
        dates=dates,
        closes=over_closes,
        quote=QuoteItem(sym="LITE", name="LITE", price=over_closes[-1], chg=7.2, r5=34.0, r20=34.0, tsUtc="2026-11-30T21:00:00Z"),
        opens=[c - 0.5 for c in over_closes],
        highs=[c + 1.0 for c in over_closes],
        lows=[c - 1.0 for c in over_closes],
        volumes=[2_000_000.0] * n,
    )
    p_over = compute_symbol_quant_profile(s_over)
    assert p_over.fly_overheat is True
    assert p_over.zscore35 is not None and p_over.zscore35 >= 2.2

    # Macro budget scaling in compute_reference_risk_guide (60% budget scales 0.50% -> 0.30%)
    rg_full = compute_reference_risk_guide(lead_s, prof, price=lead_closes[-1], stop=lead_closes[-1] * 0.92, target=lead_closes[-1] * 1.20, macro_budget_pct=100)
    rg_caut = compute_reference_risk_guide(lead_s, prof, price=lead_closes[-1], stop=lead_closes[-1] * 0.92, target=lead_closes[-1] * 1.20, macro_budget_pct=60)
    assert rg_full.eligible is True and rg_caut.eligible is True
    assert rg_full.effective_risk_pct == pytest.approx(0.50, abs=0.01)
    assert rg_caut.effective_risk_pct == pytest.approx(0.30, abs=0.01)
    assert rg_caut.suggested_notional_pct < rg_full.suggested_notional_pct


def test_sec_xbrl_pit_parser_deadcat_macro_guard_intraday_audit_and_redteam_carry() -> None:
    from datetime import date
    from src.ingestion.primary_sources import parse_sec_companyfacts_quality
    from src.models.schemas import RedTeamReview

    # 1. SEC EDGAR XBRL CompanyFacts PIT parser (strictly enforces filed <= as_of_date)
    fake_xbrl = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "filed": "2025-02-20", "val": 100_000_000.0},
                            {"form": "10-K", "start": "2025-01-01", "end": "2025-12-31", "filed": "2026-02-20", "val": 135_000_000.0},
                            # Future filing after as_of_date must be ignored!
                            {"form": "10-K", "start": "2026-01-01", "end": "2026-12-31", "filed": "2027-02-20", "val": 999_000_000.0},
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2025-01-01", "end": "2025-12-31", "filed": "2026-02-20", "val": 40_000_000.0},
                        ]
                    }
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2025-01-01", "end": "2025-12-31", "filed": "2026-02-20", "val": 48_000_000.0},
                        ]
                    }
                },
                "PaymentsToAcquirePropertyPlantAndEquipment": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2025-01-01", "end": "2025-12-31", "filed": "2026-02-20", "val": 8_000_000.0},
                        ]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2025-12-31", "filed": "2026-02-20", "val": 200_000_000.0},
                        ]
                    }
                },
                "StockholdersEquity": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "end": "2025-12-31", "filed": "2026-02-20", "val": 100_000_000.0},
                        ]
                    }
                },
            }
        }
    }
    parsed = parse_sec_companyfacts_quality(fake_xbrl, cik="0001045810", as_of_date=date(2026, 11, 30))
    assert parsed is not None
    assert parsed["roe_pct"] == pytest.approx(40.0, abs=0.1)
    assert parsed["fcf_to_assets_pct"] == pytest.approx(20.0, abs=0.1)
    assert parsed["rev_yoy_pct"] == pytest.approx(35.0, abs=0.1)
    assert parsed["quality_grade"] == "A"
    assert parsed["filed_date"] == "2026-02-20"

    # 2. Dead-cat 5D bounce inside -22% 20D drawdown & below BBI must NOT score 95 顺风
    now_utc = datetime(2026, 11, 30, 16, 47, tzinfo=timezone.utc)  # 11:47 ET INTRADAY
    bundle = _make_test_bundle(now_utc)
    nvda_s = bundle.market.series_map["NVDA"]
    soxx_s = bundle.market.series_map["SOXX"]
    # Simulate big 5D dead-cat bounce (+8% avg) inside steep 20D drawdown (-18% avg) & below BBI
    drop_closes = [220.0 - i * 1.4 for i in range(len(nvda_s.closes))]
    nvda_q_bad = nvda_s.quote.model_copy(update={"price": drop_closes[-1], "r5": 8.5, "r20": -22.0})
    soxx_q_bad = soxx_s.quote.model_copy(update={"r5": 7.5, "r20": -14.0})
    bundle.market.series_map["NVDA"] = SymbolSeries(
        spec=nvda_s.spec, dates=nvda_s.dates, closes=drop_closes, quote=nvda_q_bad,
    )
    bundle.market.series_map["SOXX"] = SymbolSeries(
        spec=soxx_s.spec, dates=soxx_s.dates, closes=soxx_s.closes, quote=soxx_q_bad,
    )
    bundle.market.live = bundle.market.live.model_copy(
        update={
            "marketSession": "INTRADAY",
            "quotes": [
                nvda_q_bad if q.sym == "NVDA" else (soxx_q_bad if q.sym == "SOXX" else q)
                for q in bundle.market.live.quotes
            ],
        }
    )
    macros = build_macro_proxies(bundle.market, now_utc)
    semi = next(m for m in macros if m.chain_id == "semi_demand")
    assert semi.score <= 58
    assert semi.wind == "中性"
    assert "承压" in semi.state

    # 3. Intraday phrasing sanitizer repairs stale "今晚开盘看" during INTRADAY
    dec = evaluate_governance_window(now_utc, has_prev_state=False)
    draft = build_deterministic_draft(bundle, None, dec)
    state = draft_to_state_response(draft, bundle, dec)
    stale_meta = state.meta.model_copy(update={"next_gate": "今晚开盘看英伟达能否放量站上 160 美元"})
    audited, report = audit_and_repair_state(state.model_copy(update={"meta": stale_meta}), bundle)
    assert report.passed is True
    assert "今晚开盘看" not in audited.meta.next_gate
    assert "盘中至收盘看" in audited.meta.next_gate

    # 4. Carry-forward red_team_review across non-rebalance window (<24h)
    from src.research import _carry_forward_red_team_review

    prev_with_rt = audited.model_copy(
        update={
            "red_team_review": RedTeamReview(
                reviewer_engine="gemini",
                reviewer_model="gemini-3.8-flash",
                verdict="PASS",
                summary="盘后复核无硬伤。",
                challenges=[],
                as_of="2026-12-01 05:40 UTC+8",
            )
        }
    )
    # 5 hours later (still within 24h) -> preserved!
    kept = _carry_forward_red_team_review(prev_with_rt, datetime(2026, 12, 1, 2, 40, tzinfo=timezone.utc))
    assert kept is not None and kept.verdict == "PASS"
    # 30 hours later -> expired!
    expired = _carry_forward_red_team_review(prev_with_rt, datetime(2026, 12, 2, 4, 0, tzinfo=timezone.utc))
    assert expired is None


