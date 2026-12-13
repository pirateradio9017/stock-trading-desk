"""Phase 2 (P1 封顶透明度拆解 + 新闻/截面对齐 + Phase 1 微瑕收口) offline contract tests.

All tests run 100% offline with zero DeepSeek / external HTTP calls.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from src.config import TZ_ET, SymbolSpec
from src.ingestion.market_data import MarketSnapshot, SymbolSeries, discover_catalyst_symbols
from src.models.schemas import (
    LinkageTrend,
    LiveResponse,
    NewsResponse,
    QuoteItem,
    SetupValuation,
    StateResponse,
)
from src.research.analyst import text_matches_company
from src.research.quant_signals import SymbolQuantProfile
from src.research.setups import _compute_conviction, _setup, _validate_extended_quote_for_session

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_V39 = PROJECT_ROOT / "tests" / "fixtures" / "v39_state_snapshot.json"


def _trading_dates(n: int, end: date = date(2026, 12, 11)) -> list[str]:
    days: list[str] = []
    cur = end
    while len(days) < n:
        if cur.weekday() < 5:
            days.append(cur.isoformat())
        cur -= timedelta(days=1)
    days.reverse()
    return days


def _make_series(
    sym: str,
    name: str,
    category: str,
    closes: list[float],
    *,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    opens: list[float] | None = None,
    volumes: list[float] | None = None,
    end: date = date(2026, 12, 11),
    quote_override: dict[str, Any] | None = None,
) -> SymbolSeries:
    n = len(closes)
    dates = _trading_dates(n, end=end)
    hi = highs if highs is not None else [round(c * 1.01, 4) for c in closes]
    lo = lows if lows is not None else [round(c * 0.99, 4) for c in closes]
    op = opens if opens is not None else [round(c * 0.998, 4) for c in closes]
    vo = volumes if volumes is not None else [2_500_000.0] * n
    last = closes[-1]
    prev = closes[-2] if n >= 2 else last
    chg = round((last / prev - 1.0) * 100.0, 2) if prev else 0.0
    r5 = round((last / closes[-6] - 1.0) * 100.0, 2) if n >= 6 else 0.0
    r20 = round((last / closes[-21] - 1.0) * 100.0, 2) if n >= 21 else 0.0
    spec = SymbolSpec(sym, name, category, region="US")
    q_data: dict[str, Any] = {
        "sym": sym,
        "name": name,
        "price": last,
        "chg": chg,
        "r5": r5,
        "r20": r20,
        "source": "offline_fixture",
        "tsUtc": f"{dates[-1]}T21:00:00Z",
    }
    if quote_override:
        q_data.update(quote_override)
    quote = QuoteItem(**q_data)
    return SymbolSeries(
        spec=spec,
        dates=dates,
        closes=closes,
        quote=quote,
        high_52w=max(hi),
        opens=op,
        highs=hi,
        lows=lo,
        volumes=vo,
        adj_closes=list(closes),
    )


def _make_snapshot(
    series_map: dict[str, SymbolSeries],
    *,
    now_utc: datetime | None = None,
    market_session: str = "OFF_HOURS",
) -> MarketSnapshot:
    ts = now_utc or datetime(2026, 12, 13, 9, 30, tzinfo=timezone.utc)
    quotes = [s.quote for s in series_map.values() if s.quote is not None]
    live = LiveResponse(
        updatedAt="2026/12/13 17:30:00 UTC+8",
        updatedAtEt="12-13 04:30 ET",
        marketSession=market_session,
        count=len(quotes),
        quotes=quotes,
    )
    return MarketSnapshot(
        fetched_at_utc=ts,
        live=live,
        series_map=series_map,
        spark_labels=[],
        symbol_sparks={},
        corr_labels=[],
        corr_matrix=[],
        linkage_trend=LinkageTrend(labels=[], series=[]),
        rotation_assets=[],
        valuations={},
    )


def _make_strong_uptrend(sym: str, name: str, cat: str, start: float, end_px: float) -> SymbolSeries:
    n = 100
    pre_end = round(end_px / 1.015, 2)
    closes = [round(start + (pre_end - start) * (i / (n - 2)), 2) for i in range(n - 1)] + [round(end_px, 2)]
    highs = [round(c * 1.008, 2) for c in closes]
    lows = [round(c * 0.992, 2) for c in closes]
    opens = [round(c * 0.997, 2) for c in closes]
    vols = [3_000_000.0 if i < n - 1 else 4_200_000.0 for i in range(n)]
    return _make_series(sym, name, cat, closes, highs=highs, lows=lows, opens=opens, volumes=vols)


# ---------------------------------------------------------------------------
# Task 0: Phase 1 audit micro-fixes
# ---------------------------------------------------------------------------


def test_task0_v39_fixture_is_self_contained_inside_repo() -> None:
    """Phase 1 tests must load v3.9 snapshot from repo tests/fixtures/, never ../_backups."""
    assert FIXTURE_V39.is_file(), f"Missing in-repo v3.9 fixture: {FIXTURE_V39}"
    parsed = StateResponse.model_validate(json.loads(FIXTURE_V39.read_text(encoding="utf-8")))
    assert len(parsed.mainlines) == 5
    assert len(parsed.setups) >= 8

    import tests.test_phase1_p0_contracts as p1_mod

    p1_src = (PROJECT_ROOT / "tests" / "test_phase1_p0_contracts.py").read_text(encoding="utf-8")
    assert "_backups" not in p1_src
    assert Path(p1_mod.LIVE_STATE_V39).resolve() == FIXTURE_V39.resolve()


def test_task0_pipeline_writes_merged_live_quotes_directly_to_disk(tmp_path: Path) -> None:
    """run_pipeline must write updated_live (merged active symbols) even when bundle holds an independent live_response."""
    from src import pipeline
    from src.research.state_machine import evaluate_governance_window

    assert FIXTURE_V39.is_file(), "Requires in-repo v3.9 fixture for state stub"
    state_obj = StateResponse.model_validate(json.loads(FIXTURE_V39.read_text(encoding="utf-8")))
    now_utc = datetime(2026, 12, 13, 9, 30, tzinfo=timezone.utc)

    spy = _make_strong_uptrend("SPY", "标普500 ETF", "etf", 580.0, 600.0)
    cor = _make_strong_uptrend("COR", "Cencora森科拉", "equity_healthcare", 320.0, 361.72)

    # Initial live_response has ONLY SPY; COR is in series_map and in research.state.setups
    initial_live = LiveResponse(
        updatedAt="2026/12/13 17:30:00 UTC+8",
        updatedAtEt="12-13 04:30 ET",
        marketSession="OFF_HOURS",
        count=1,
        quotes=[spy.quote],
    )
    market = MarketSnapshot(
        fetched_at_utc=now_utc,
        live=initial_live,
        series_map={"SPY": spy, "COR": cor},
        spark_labels=[],
        symbol_sparks={},
        corr_labels=[],
        corr_matrix=[],
        linkage_trend=LinkageTrend(labels=[], series=[]),
        rotation_assets=[],
        valuations={},
    )
    # Stub bundle with an INDEPENDENT instance attribute `live_response` (not a @property)
    stub_bundle = SimpleNamespace(
        fetched_at_utc=now_utc,
        market=market,
        live_response=initial_live,
        news_response=NewsResponse(updatedAt="2026/12/13 17:30:00 UTC+8", count=0, items=[]),
        summary_dict=lambda: {"quotes_count": market.live.count},
    )
    fake_audit = SimpleNamespace(checks=[], repairs=[], summary="ok")
    fake_gov = evaluate_governance_window(now_utc, has_prev_state=True)
    fake_research = SimpleNamespace(
        state=state_obj,
        saved_path=tmp_path / "state.json",
        audit=fake_audit,
        governance=fake_gov,
        engine_mode="deterministic_fallback",
        model_used="offline-stub",
        fallback_reason="",
    )

    with (
        patch.object(pipeline, "run_ingestion", new=AsyncMock(return_value=stub_bundle)),
        patch.object(pipeline, "run_research_cycle", new=AsyncMock(return_value=fake_research)),
        patch.object(pipeline, "enrich_snapshot_with_catalysts", new=AsyncMock(return_value=market)),
        patch("src.research.load_scout_us_bridge", return_value=[]),
    ):
        summary = asyncio.run(
            pipeline.run_pipeline(
                data_dir=tmp_path,
                use_llm=False,
                publish_kv=False,
                include_screener=False,
                now_utc=now_utc,
            )
        )

    live_disk = json.loads((tmp_path / "live.json").read_text(encoding="utf-8"))
    disk_syms = {q["sym"] for q in live_disk["quotes"]}
    assert "COR" in disk_syms, f"Expected merged COR in live.json on disk, got {disk_syms}"
    assert live_disk["count"] == len(live_disk["quotes"]) == 2
    assert stub_bundle.market.live.count == 2
    assert stub_bundle.live_response.count == 2
    assert summary["quotes_count"] == 2


# ---------------------------------------------------------------------------
# Task 1: Raw conviction score vs capped final score transparency
# ---------------------------------------------------------------------------


def test_task1_conviction_raw_vs_capped_transparency_and_zero_drift() -> None:
    """High raw conviction capped by overheat/chase/veto/RR must expose raw_conviction_score & cap_reasons with zero score drift."""
    series = _make_strong_uptrend("AVGO", "博通", "equity_ai", 280.0, 350.0)
    rich_val = SetupValuation(
        forward_pe=22.0,
        reference_forward_pe=36.0,
        forward_pe_discount_pct=38.9,
        reference_observations=5,
        quality_grade="A",
        roe_pct=32.0,
        note="fixture",
    )

    # 1) Uncapped high-conviction setup: raw == final, cap_reasons == []
    qp_clean = SymbolQuantProfile(
        sym="AVGO",
        above_bbi=True,
        bbi_slope_up=True,
        macd_state="bull",
        resid_ir60=1.5,
        clenow_r2=0.80,
        clenow_slope=0.5,
        smc_structure="BULL_BOS",
        vol_ratio=1.35,
        vcp_squeeze=True,
        pocket_pivot=True,
        ud_vol_ratio50=1.4,
        overhead_supply_pct=10.0,
        avwap_low60=320.0,
    )
    score_clean, tier_clean, _, pillars_clean = _compute_conviction(
        series=series,
        category="leader",
        valuation=rich_val,
        quant_profile=qp_clean,
        risk_guide_eligible=True,
        net_rr=3.2,
        macro_budget_pct=100,
        mainline_score=85,
        rrg_quadrant="LEADING",
        drawdown_52w_pct=5.0,
    )
    expected_raw_clean = max(
        0,
        min(
            100,
            pillars_clean.macro_regime
            + pillars_clean.trend_alpha
            + pillars_clean.volume_pattern
            + pillars_clean.valuation_quality
            + pillars_clean.rr_structure
            + pillars_clean.evolution_adj,
        ),
    )
    assert pillars_clean.raw_conviction_score == expected_raw_clean
    assert tier_clean == "A"
    if expected_raw_clean <= 96:
        assert score_clean == expected_raw_clean
        assert pillars_clean.cap_reasons == []
    else:
        assert score_clean == 96
        assert any("96" in r for r in pillars_clean.cap_reasons)

    # 2) Overheat cap (<=68): raw > final == 68, non-empty cap_reasons
    qp_hot = SymbolQuantProfile(
        sym="AVGO",
        above_bbi=True,
        bbi_slope_up=True,
        macd_state="bull",
        resid_ir60=1.5,
        clenow_r2=0.80,
        clenow_slope=0.5,
        smc_structure="BULL_BOS",
        vol_ratio=1.35,
        ud_vol_ratio50=1.4,
        fly_overheat=True,
        overhead_supply_pct=10.0,
        avwap_low60=320.0,
    )
    score_hot, tier_hot, _, pillars_hot = _compute_conviction(
        series=series,
        category="leader",
        valuation=rich_val,
        quant_profile=qp_hot,
        risk_guide_eligible=True,
        net_rr=3.2,
        macro_budget_pct=100,
        mainline_score=85,
        rrg_quadrant="LEADING",
        drawdown_52w_pct=5.0,
    )
    assert score_hot == 68
    assert tier_hot == "B"
    assert pillars_hot.raw_conviction_score is not None
    assert pillars_hot.raw_conviction_score > score_hot
    assert pillars_hot.cap_reasons and any("68" in r for r in pillars_hot.cap_reasons)

    # 3) Leader chase-wait cap (<=60): raw > final == 60
    qp_chase = SymbolQuantProfile(
        sym="AVGO",
        above_bbi=True,
        bbi_slope_up=True,
        macd_state="bull",
        resid_ir60=1.5,
        clenow_r2=0.80,
        clenow_slope=0.5,
        smc_structure="BULL_BOS",
        vol_ratio=1.35,
        ud_vol_ratio50=1.4,
        fly_chase_wait=True,
        overhead_supply_pct=10.0,
        avwap_low60=320.0,
    )
    score_chase, tier_chase, _, pillars_chase = _compute_conviction(
        series=series,
        category="leader",
        valuation=rich_val,
        quant_profile=qp_chase,
        risk_guide_eligible=True,
        net_rr=3.2,
        macro_budget_pct=100,
        mainline_score=85,
        rrg_quadrant="LEADING",
        drawdown_52w_pct=5.0,
    )
    assert score_chase == 60
    assert tier_chase == "C"
    assert pillars_chase.raw_conviction_score is not None
    assert pillars_chase.raw_conviction_score > score_chase
    assert pillars_chase.cap_reasons and any("60" in r for r in pillars_chase.cap_reasons)

    # 4) Net R/R < 1.0 / ineligible cap (<=58): raw > final == 58
    score_rr, tier_rr, _, pillars_rr = _compute_conviction(
        series=series,
        category="dip",
        valuation=rich_val,
        quant_profile=qp_clean,
        risk_guide_eligible=False,
        net_rr=0.85,
        macro_budget_pct=100,
        mainline_score=85,
        rrg_quadrant="LEADING",
        drawdown_52w_pct=5.0,
    )
    assert score_rr == 58
    assert tier_rr == "C"
    assert pillars_rr.raw_conviction_score is not None
    assert pillars_rr.raw_conviction_score > score_rr
    assert pillars_rr.cap_reasons and any("58" in r and "盈亏比" in r for r in pillars_rr.cap_reasons)

    # 5) Ice-god veto cap (<=39): raw > final == 39, tier == "D"
    qp_ice = SymbolQuantProfile(
        sym="AVGO",
        above_bbi=True,
        bbi_slope_up=True,
        macd_state="bull",
        resid_ir60=1.5,
        clenow_r2=0.80,
        clenow_slope=0.5,
        smc_structure="BULL_BOS",
        ice_veto=True,
        ice_veto_reasons=["高位放量大阴(日-4.2%/量比2.1x)"],
        overhead_supply_pct=10.0,
        avwap_low60=320.0,
    )
    score_ice, tier_ice, _, pillars_ice = _compute_conviction(
        series=series,
        category="watch",
        valuation=rich_val,
        quant_profile=qp_ice,
        risk_guide_eligible=False,
        net_rr=2.5,
        macro_budget_pct=100,
        mainline_score=85,
        rrg_quadrant="LEADING",
        drawdown_52w_pct=5.0,
    )
    assert score_ice == 39
    assert tier_ice == "D"
    assert pillars_ice.raw_conviction_score is not None
    assert pillars_ice.raw_conviction_score > score_ice
    assert pillars_ice.cap_reasons and any("39" in r and "量价" in r for r in pillars_ice.cap_reasons)

    # 6) End-to-end _setup: ResearchSetup carries top-level raw_conviction_score & cap_reasons synced with pillars,
    #    including post-_compute_conviction caps (e.g. LLM risk veto <=35).
    spy = _make_strong_uptrend("SPY", "标普500 ETF", "etf", 580.0, 600.0)
    mkt = _make_snapshot({"SPY": spy, "AVGO": series})
    setup_veto = _setup(
        series,
        "M1",
        mkt,
        macro_budget_pct=90,
        mainline_score=85,
        llm_hint={"alloc_pct": 0, "role_label": "0% 规避 / 严禁接刀", "catalyst_thesis": "短期风险"},
    )
    assert setup_veto.conviction_score is not None and setup_veto.conviction_score <= 35
    assert setup_veto.raw_conviction_score is not None
    assert setup_veto.raw_conviction_score > setup_veto.conviction_score
    assert setup_veto.cap_reasons and any("35" in r for r in setup_veto.cap_reasons)
    assert setup_veto.pillars is not None
    assert setup_veto.pillars.raw_conviction_score == setup_veto.raw_conviction_score
    assert setup_veto.pillars.cap_reasons == setup_veto.cap_reasons


def test_task1_frontend_and_worker_spa_expose_cap_transparency() -> None:
    """Both frontend/index.html and synced worker/src/spa_html.js must render raw->capped transparency."""
    html_text = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    spa_js = (PROJECT_ROOT / "worker" / "src" / "spa_html.js").read_text(encoding="utf-8")
    for content in (html_text, spa_js):
        assert "raw_conviction_score" in content
        assert "cap_reasons" in content
        assert "原始锐度" in content
        assert "风控封顶" in content


# ---------------------------------------------------------------------------
# Task 2.1: News relevance word-boundary & catalog alias alignment
# ---------------------------------------------------------------------------


def test_task2_news_short_ticker_word_boundary_and_alias_alignment() -> None:
    """Short/common English words and substrings must not falsely attach unrelated news to tickers."""
    # Ambiguous short tickers: bare common words must NOT match
    assert text_matches_company("某大厂推出AI手机APP引发下载热潮", {"APP"}) is False
    assert text_matches_company("AppLovin ($APP) raises Q4 ad engine guidance", {"APP"}) is True
    assert text_matches_company("Armistice talks stall amid regional ARM conflict", {"ARM"}) is False
    assert text_matches_company("Arm Holdings (ARM) 芯片授权业务超预期", {"ARM"}) is True
    assert text_matches_company("Enterprise metadata pipeline upgrade cuts latency", {"META", "COR"}) is False
    assert text_matches_company("Cencora ($COR) lifts full-year EPS outlook", {"COR"}) is True
    assert text_matches_company("Meta Platforms 宣布上调资本开支预期", {"META"}) is True

    # ASCII alias word-boundary enforcement: prevent 'intel' in 'intelligence', 'dell' in 'modelled',
    # 'gold' in 'Goldman Sachs', 'iren' in 'siren'
    assert text_matches_company("Artificial intelligence spending surges across cloud providers", {"INTC"}) is False
    assert text_matches_company("Intel cuts foundry capex in Q4 update", {"INTC"}) is True
    assert text_matches_company("The siren sounded while risk models were modelled on new rates", {"IREN", "DELL"}) is False
    assert text_matches_company("Goldman Sachs lifts S&P 500 year-end target to 6800", {"GC=F"}) is False
    assert text_matches_company("Gold futures climb as real yields retreat", {"GC=F"}) is True

    # discover_catalyst_symbols must also obey ASCII word boundaries on _CATALYST_TICKER_CATALOG aliases
    noisy_wires = [
        "Artificial intelligence demand modelled by analysts lifts broad tech sentiment",
        "Wall Street weighs macro inflation path ahead of FOMC",
    ]
    specs_noise = discover_catalyst_symbols(set(), noisy_wires, [], max_count=10)
    discovered_noise = {s.sym for s in specs_noise}
    assert "INTC" not in discovered_noise
    assert "DELL" not in discovered_noise

    real_wires = ["Intel unveils new foundry roadmap; Dell AI server backlog hits record"]
    specs_real = discover_catalyst_symbols(set(), real_wires, [], max_count=10)
    discovered_real = {s.sym for s in specs_real}
    assert "INTC" in discovered_real
    assert "DELL" in discovered_real


# ---------------------------------------------------------------------------
# Task 2.2: Cross-sectional timestamp & extended quote session alignment
# ---------------------------------------------------------------------------


def test_task2_extended_quote_rejects_mislabeled_prior_after_hours_in_premarket_and_aligns_preview() -> None:
    """Never treat prior-day after-hours price as live pre-market; ext_risk_preview must carry explicit timestamps."""
    # Scenario A: Monday 2026-12-14 07:30 ET (PRE_MARKET), quote erroneously tags Friday 19:30 ET AH as PRE_MARKET
    now_pre_utc = datetime(2026, 12, 14, 12, 30, tzinfo=timezone.utc)  # 07:30 ET Mon
    stale_mislabeled_pre = QuoteItem(
        sym="NVDA",
        name="英伟达",
        price=140.0,
        chg=1.2,
        ahPrice=146.5,
        ahChg=4.64,
        ahSession="PRE_MARKET",
        ahTradeDate="2026-12-14",  # Bad upstream tag claiming Monday
        ahTsUtc="2026-12-12T00:30:00Z",  # Actually Friday 2026-12-11 19:30 ET (AFTER_HOURS!)
        source="yahoo_v8",
        tsUtc="2026-12-11T21:00:00Z",
    )
    nvda_ser = _make_strong_uptrend("NVDA", "英伟达", "equity_ai", 115.0, 140.0)
    nvda_bad = SymbolSeries(
        spec=nvda_ser.spec,
        dates=nvda_ser.dates,
        closes=nvda_ser.closes,
        quote=stale_mislabeled_pre,
        high_52w=nvda_ser.high_52w,
        opens=nvda_ser.opens,
        highs=nvda_ser.highs,
        lows=nvda_ser.lows,
        volumes=nvda_ser.volumes,
        adj_closes=nvda_ser.adj_closes,
    )
    mkt_pre = _make_snapshot({"NVDA": nvda_bad}, now_utc=now_pre_utc, market_session="PRE_MARKET")
    res_bad = _validate_extended_quote_for_session(
        stale_mislabeled_pre,
        mkt_pre,
        now_pre_utc.astimezone(TZ_ET).date(),
    )
    assert res_bad == (None, None, None, None, None, None), f"Mislabeled prior-AH slipped into PRE_MARKET: {res_bad}"

    setup_pre = _setup(nvda_bad, "M1", mkt_pre)
    assert setup_pre.ah_price is None
    assert setup_pre.ah_session is None
    assert setup_pre.extended_price_risk_preview is None

    # Scenario B: Monday 2026-12-14 01:30 ET (NIGHT_SESSION, trade_date=2026-12-14) with valid 23H night gap > +0.5%
    # Daily bar ended Friday 2026-12-11 while live 23H night quote timestamp is Monday 2026-12-14 01:25 ET.
    now_night_utc = datetime(2026, 12, 14, 6, 30, tzinfo=timezone.utc)  # 01:30 ET Mon
    valid_night_q = QuoteItem(
        sym="NVDA",
        name="英伟达",
        price=140.0,
        chg=1.2,
        ahPrice=143.5,
        ahChg=2.50,
        ahSession="NIGHT_SESSION",
        ahTradeDate="2026-12-14",
        ahTsUtc="2026-12-14T06:25:00Z",  # 01:25 ET Mon
        ahSource="yahoo_23h",
        source="yahoo_v8",
        tsUtc="2026-12-11T21:00:00Z",
    )
    nvda_night = SymbolSeries(
        spec=nvda_ser.spec,
        dates=nvda_ser.dates,
        closes=nvda_ser.closes,
        quote=valid_night_q,
        high_52w=nvda_ser.high_52w,
        opens=nvda_ser.opens,
        highs=nvda_ser.highs,
        lows=nvda_ser.lows,
        volumes=nvda_ser.volumes,
        adj_closes=nvda_ser.adj_closes,
    )
    mkt_night = _make_snapshot({"NVDA": nvda_night}, now_utc=now_night_utc, market_session="NIGHT_SESSION")
    setup_night = _setup(nvda_night, "M1", mkt_night)
    assert setup_night.ah_session == "NIGHT_SESSION"
    assert setup_night.ah_price == 143.5
    assert setup_night.extended_price_risk_preview is not None
    preview = setup_night.extended_price_risk_preview
    assert preview.get("quote_as_of") == "2026-12-14T06:25:00Z"
    assert preview.get("bar_date") == "2026-12-11"
    assert preview.get("ah_trade_date") == "2026-12-14"
    assert preview.get("session") == "NIGHT_SESSION"

    # Scenario C: NIGHT_SESSION rejects a quote whose ahTsUtc falls in AFTER_HOURS (18:30 ET) even if ahSession is mis-tagged
    bad_night_q = valid_night_q.model_copy(
        update={
            "ahTsUtc": "2026-12-11T23:30:00Z",  # 18:30 ET Friday (AFTER_HOURS)
            "ahSession": "NIGHT_SESSION",
            "ahTradeDate": "2026-12-14",
        }
    )
    res_bad_night = _validate_extended_quote_for_session(
        bad_night_q,
        mkt_night,
        now_night_utc.astimezone(TZ_ET).date(),
    )
    assert res_bad_night == (None, None, None, None, None, None)
