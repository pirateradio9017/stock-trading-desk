"""Phase 2 Trust Contract & Real-Path Regression Tests for Stock Trading Desk Backend (Pkg-A)."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from scripts import deploy_worker
from src.config import SymbolSpec
from src.ingestion.fast_live import fetch_fast_live
from src.ingestion.market_data import (
    MarketSnapshot,
    SymbolSeries,
    _enrich_intraday_15m_paths,
    _parse_yahoo_chart,
    enrich_snapshot_with_catalysts,
)
from src.ingestion.news_aggregator import (
    ALL_NEWS_TAGS,
    US_MATERIAL_WAKE_TAGS,
    _parse_dt_utc,
)
from src.models.schemas import (
    AnalyticsData,
    HistoryEntry,
    LinkageTrend,
    LiveResponse,
    MainlineItem,
    MetaInfo,
    NewsItem,
    NewsResponse,
    QuoteItem,
    ReferenceRiskGuide,
    ResearchSetup,
    SetupValuation,
    StateResponse,
)
from src.pipeline import _write_snapshot
from src.research import ResearchResult, _build_meta_watch_gates, analyst, run_research_cycle
from src.research.auditor import audit_and_repair_state
from src.research.evolution import (
    _compute_calibrations_and_summary,
    enrich_fixed_horizon_returns,
)
from src.research.quant_signals import SymbolQuantProfile, evaluate_quant_guard
from src.research.setups import (
    _allocate_portfolio_positions,
    _build_setup_action_plan,
    _setup,
    _validate_extended_quote_for_session,
)
from src.research.state_machine import _resolve_ruler_levels, evaluate_governance_window
from src.scheduler import (
    ResearchRuntimeStatus,
    SchedulerConfig,
    _is_transition_window_imminent,
    evaluate_research_due,
)
from src.server import app, reset_server_caches


def _make_market(
    now_utc: datetime,
    live: LiveResponse,
    series_map: dict[str, SymbolSeries],
) -> MarketSnapshot:
    return MarketSnapshot(
        fetched_at_utc=now_utc,
        live=live,
        series_map=series_map,
        spark_labels=[],
        symbol_sparks={},
        corr_labels=[],
        corr_matrix=[],
        linkage_trend=LinkageTrend(dates=[], series=[]),
        rotation_assets=[],
    )


def _make_series(
    sym: str,
    price: float,
    *,
    region: str = "US",
    category: str = "equity_ai",
    n_days: int = 80,
    ah_price: float | None = None,
    ah_chg: float | None = None,
    ah_session: str | None = None,
    ah_trade_date: str | None = None,
    ah_ts_utc: str | None = None,
    now_utc: datetime | None = None,
) -> SymbolSeries:
    ts = now_utc or datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    base_d = ts.date() - timedelta(days=n_days + 25)
    dates: list[str] = []
    cur = base_d
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += timedelta(days=1)
    closes = [round(price * (0.85 + 0.15 * i / (n_days - 1)), 2) for i in range(n_days)]
    closes[-1] = price
    highs = [round(c * 1.015, 2) for c in closes]
    lows = [round(c * 0.985, 2) for c in closes]
    opens = [round(c * 0.998, 2) for c in closes]
    vols = [2_000_000.0] * n_days
    adj_closes = [round(c * 0.995, 2) for c in closes]
    quote = QuoteItem(
        sym=sym,
        name=sym,
        price=price,
        chg=1.2,
        ahPrice=ah_price,
        ahChg=ah_chg,
        ahSession=ah_session,  # type: ignore[arg-type]
        ahTradeDate=ah_trade_date,
        ahSource="yahoo_v8" if ah_price is not None else None,
        ahTsUtc=ah_ts_utc,
        r5=4.5,
        r20=12.0,
        source="yahoo_v8",
        tsUtc=ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    return SymbolSeries(
        spec=SymbolSpec(sym, sym, category, region=region),
        dates=dates,
        closes=closes,
        quote=quote,
        high_52w=round(price * 1.05, 2),
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=vols,
        adj_closes=adj_closes,
    )


def test_p0_1_stop_breached_invalidated_receives_zero_allocation() -> None:
    """P0-1: STOP_BREACHED_INVALIDATED must NEVER receive positive portfolio weight."""
    breached = ResearchSetup(
        symbol="NVDA",
        name="英伟达",
        mainline="M1",
        mainline_title="算力主线",
        category="leader",
        category_label="主线领涨",
        summary="测试",
        valuation=SetupValuation(note="测试"),
        last_price=140.0,
        invalidation_price=135.0,
        target_price=160.0,
        reward_risk=4.0,
        source_url="https://finance.yahoo.com/quote/NVDA/history/",
        evidence_status="available",
        scenario_note="测试",
        conviction_score=88,
        conviction_tier="A",
        conviction_label="A级优先",
        ah_price=133.5,
        ah_chg=-4.64,
        ah_session="PRE_MARKET",
        execution_status="STOP_BREACHED_INVALIDATED",
        extended_price_risk_preview={"status": "STOP_BREACHED_INVALIDATED", "stop_loss": 135.0},
        risk_guide=ReferenceRiskGuide(
            eligible=True,
            effective_risk_pct=1.0,
            stop_distance_pct=3.57,
            risk_cap_notional_pct=18.0,
            suggested_notional_pct=18.0,
            note="单股风险上限 18.0%",
        ),
    )
    out = _allocate_portfolio_positions([breached], macro_budget_pct=80, target_portfolio_pct=60)
    assert out[0].position_pct == 0.0
    assert "破位失效" in out[0].position_label
    assert out[0].position_tone == "terra"

    # End-to-end _setup() path with pre-market drop below stop (not deep enough to hit -5.5% crash gate)
    now_utc = datetime(2026, 12, 8, 12, 30, tzinfo=timezone.utc)  # 07:30 ET PRE_MARKET
    s_nvda = _make_series(
        "NVDA",
        140.0,
        ah_price=133.0,
        ah_chg=-5.0,
        ah_session="PRE_MARKET",
        ah_trade_date="2026-12-08",
        ah_ts_utc="2026-12-08T12:25:00Z",
        now_utc=now_utc,
    )
    s_spy = _make_series("SPY", 600.0, category="etf", now_utc=now_utc)
    live = LiveResponse(
        updatedAt="2026/12/08 20:30:00 UTC+8",
        updatedAtEt="12-08 07:30 ET",
        marketSession="PRE_MARKET",
        count=2,
        quotes=[s_nvda.quote, s_spy.quote],  # type: ignore[list-item]
    )
    market = _make_market(now_utc, live, {"NVDA": s_nvda, "SPY": s_spy})
    setup_item = _setup(s_nvda, "M1", market, mainline_title="算力主线", macro_budget_pct=80, mainline_score=85)
    if setup_item.invalidation_price is not None and 133.0 <= setup_item.invalidation_price:
        assert setup_item.execution_status == "STOP_BREACHED_INVALIDATED"
        assert setup_item.conviction_tier not in ("A", "B")
        assert setup_item.risk_guide is not None and setup_item.risk_guide.eligible is False
        alloc = _allocate_portfolio_positions([setup_item], macro_budget_pct=80, target_portfolio_pct=60)
        assert alloc[0].position_pct == 0.0


def test_p0_2_directional_ruler_enforces_bracketing_and_order() -> None:
    """P0-2: Schema rejects accel == flip; state_machine & auditor enforce flip < price < accel."""
    with pytest.raises(ValueError, match="accel and flip must differ"):
        MainlineItem(
            id="M1",
            title="测试主线",
            action="顺势主攻",
            action_tone="sage",
            first_seen="2026-12-08",
            score=80,
            status="测试状态",
            chain="步骤一 | 步骤二 | 步骤三 | 步骤四",
            stocks="SNOW:云数仓",
            anchor_sym="SNOW",
            accel=304.0,
            flip=304.0,
            ruler_status="anchored",
            spark=[100.0] * 11,
            plain="测试简述",
            summary="测试摘要",
            watch_points="测试观察点",
        )

    now_utc = datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    s_snow = _make_series("SNOW", 298.75, now_utc=now_utc)
    live = LiveResponse(
        updatedAt="2026/12/09 00:00:00 UTC+8",
        updatedAtEt="12-08 11:00 ET",
        marketSession="INTRADAY",
        count=1,
        quotes=[s_snow.quote],  # type: ignore[list-item]
    )
    market = _make_market(now_utc, live, {"SNOW": s_snow})
    # Real SNOW anomaly: flip=304.0 > price=298.75, accel=334.0
    a, f, r_status, _, _ = _resolve_ruler_levels("SNOW", 334.0, 304.0, market)
    assert r_status == "anchored"
    assert f is not None and a is not None
    assert 0 < f < 298.75 < a
    # Inverted bullish ruler (flip > price > accel) must also be repaired into flip < price < accel
    a2, f2, r_status2, _, _ = _resolve_ruler_levels("SNOW", 280.0, 315.0, market)
    assert r_status2 == "anchored"
    assert f2 is not None and a2 is not None
    assert 0 < f2 < 298.75 < a2


def test_p0_3_quiet_wake_tags_ssot_and_m1_compute_wakes_after_hours() -> None:
    """P0-3: _QUIET_WAKE_TAGS is a strict subset of news_aggregator tags and wakes on M1 算力 news."""
    assert US_MATERIAL_WAKE_TAGS.issubset(ALL_NEWS_TAGS)
    assert "M1 算力" in US_MATERIAL_WAKE_TAGS
    for ghost in ("地缘政策", "美股财报", "算力芯片"):
        assert ghost not in US_MATERIAL_WAKE_TAGS

    now_utc = datetime(2026, 12, 9, 23, 0, tzinfo=timezone.utc)  # Wed 18:00 ET AFTER_HOURS
    cfg = SchedulerConfig(enabled=True)
    rebal_done_cn = datetime(2026, 12, 9, 21, 35, tzinfo=timezone.utc).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8")
    synced_utc = now_utc - timedelta(minutes=95)
    synced_cn = synced_utc.astimezone(timezone(timedelta(hours=8))).strftime("%Y/%m/%d %H:%M:%S UTC+8")
    st = StateResponse(
        meta=MetaInfo(
            updated_at="12-09 16:25 ET",
            updated_at_short="12-09 16:25 ET",
            badge="盘后",
            headline="盘后平稳",
            plain_guide="平稳",
            next_gate="夜盘",
        ),
        mainlines=[],
        candidates=[],
        linkage=[],
        macro=[],
        calendar=[],
        history=[HistoryEntry(time=rebal_done_cn, type="主线复盘", tone="sage", title="盘后复盘", detail="完成")],
        analytics=AnalyticsData(),
        serverSyncedAt=synced_cn,
    )
    ts_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    flat_live = LiveResponse(
        updatedAt=ts_iso,
        updatedAtEt="12-09 18:00 ET",
        marketSession="AFTER_HOURS",
        count=2,
        quotes=[
            QuoteItem(sym="NQ=F", price=21002.0, chg=0.01, tsUtc=ts_iso),
            QuoteItem(sym="ES=F", price=6001.0, chg=0.01, tsUtc=ts_iso),
        ],
    )
    m1_news = NewsResponse(
        updatedAt=rebal_done_cn,
        count=1,
        items=[
            NewsItem(
                event_id="m1-break-1",
                title="光刻机出口审批突发收紧影响晶圆代工排产",
                pubDate=(now_utc - timedelta(minutes=10)).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8"),
                source="华尔街见闻",
                tag="M1 算力",
                link="https://wallstreetcn.com/live/global",
                importance=2,
            )
        ],
    )
    status = ResearchRuntimeStatus(last_benchmarks={"NQ=F": 21000.0, "ES=F": 6000.0})
    dec = evaluate_research_due(st, status, now_utc, cfg, live=flat_live, news=m1_news)
    assert dec.should_run is True
    assert dec.reason == "after_hours_90m_due"

    # P2-4: Evening before Christmas holiday (Thu 2026-12-24 20:55 ET -> Fri 2026-12-25 is holiday) must NOT defer for night_session_open
    pre_holiday_utc = datetime(2026, 12, 25, 1, 55, tzinfo=timezone.utc)  # 2026-12-24 20:55 ET
    assert _is_transition_window_imminent(pre_holiday_utc) is None


def test_p0_4_compact_schema_preserves_anyof_and_system_prompt_covers_fields(caplog) -> None:
    """P0-4: Standard anyOf kept, critical field specs present in _SYSTEM_PROMPT, invalid JSON logs prefix."""
    compact = analyst._compact_json_schema(analyst.ResearchDraft)
    raw = json.dumps(analyst.ResearchDraft.model_json_schema(), ensure_ascii=False)
    assert len(compact) < len(raw) * 0.55
    assert '"anyOf"' in compact
    assert '["string","null"]' not in compact

    for key_field in (
        "market_brief",
        "plain_guide",
        "headline",
        "vix_note",
        "tnx_note",
        "btc_note",
        "hypothesis",
        "confirmation",
        "invalidation",
        "uncertainty",
        "macro_notes",
        "role_label",
    ):
        assert key_field in analyst._SYSTEM_PROMPT, f"Missing {key_field} spec in _SYSTEM_PROMPT"

    # Verify total system prompt still stays under 7000 chars budget
    total_sys = len(analyst._SYSTEM_PROMPT) + 100 + len("JSON Schema:\n") + len(compact)
    assert total_sys < 7000

    # Verify invalid JSON logs raw_prefix for VPS debugging
    sse_bad = [
        "data: " + json.dumps({"choices": [{"delta": {"content": '{"broken": '}, "finish_reason": "stop"}]}),
        "data: [DONE]",
    ]

    class _FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def raise_for_status(self): return None
        def iter_lines(self): return iter(sse_bad)

    class _FakeClient:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def stream(self, *a, **k): return _FakeResp()

    with patch.object(httpx, "Client", _FakeClient):
        with caplog.at_level(logging.WARNING, logger=analyst.logger.name):
            with pytest.raises(Exception):
                analyst._call_deepseek_sync("fake-key", "deepseek-flash", "prompt", timeout_sec=5.0)
    assert any("raw_prefix=" in r.message for r in caplog.records)


def test_p0_5_p1_3_p1_8_market_data_adj_closes_15m_session_and_apac_date() -> None:
    """P0-5/P1-3/P1-8: APAC daily bar dates use exchange TZ; 15m enrichment keeps adj_closes & ahSession."""
    # 2026-12-08 00:00 UTC = 2026-12-08 09:00 JST (Tokyo open) = 2026-12-07 19:00 ET!
    ts_tokyo_open = int(datetime(2026, 12, 8, 0, 0, tzinfo=timezone.utc).timestamp())
    payload_n225 = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "exchangeTimezoneName": "Asia/Tokyo",
                        "regularMarketPrice": 39500.0,
                        "regularMarketChangePercent": 1.5,
                        "regularMarketTime": ts_tokyo_open,
                    },
                    "timestamp": [ts_tokyo_open],
                    "indicators": {
                        "quote": [{"open": [39100.0], "high": [39600.0], "low": [39000.0], "close": [39500.0], "volume": [1000]}],
                        "adjclose": [{"adjclose": [39500.0]}],
                    },
                }
            ]
        }
    }
    n225_series = _parse_yahoo_chart(
        SymbolSpec("^N225", "日经225", "index", region="APAC"),
        payload_n225,
        market_session="OFF_HOURS",
        now_utc=datetime(2026, 12, 8, 6, 0, tzinfo=timezone.utc),
    )
    assert n225_series.dates == ["2026-12-08"]  # NOT 2026-12-07!

    # 15m enrichment preserves adj_closes AND sets ahSession/ahTradeDate/ahSource/ahTsUtc
    now_utc = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)  # 07:00 ET PRE_MARKET
    s_spy = _make_series("SPY", 600.0, category="etf", now_utc=now_utc)
    orig_adj = list(s_spy.adj_closes)
    assert len(orig_adj) == len(s_spy.closes)
    ts_pre = int(datetime(2026, 12, 8, 11, 45, tzinfo=timezone.utc).timestamp())  # 06:45 ET
    payload_15m = {
        "chart": {
            "result": [
                {
                    "timestamp": [ts_pre],
                    "indicators": {
                        "quote": [{"open": [602.0], "high": [604.0], "low": [601.0], "close": [603.5]}]
                    },
                }
            ]
        }
    }

    class _FakeAsyncResp:
        status_code = 200
        def json(self): return payload_15m

    class _FakeAsyncClient:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def get(self, *a, **k): return _FakeAsyncResp()

    smap = {"SPY": s_spy}
    with patch.object(httpx, "AsyncClient", _FakeAsyncClient):
        asyncio.run(
            _enrich_intraday_15m_paths(
                smap,
                market_session="PRE_MARKET",
                now_utc=now_utc,
                target_syms=["SPY"],
            )
        )
    updated_spy = smap["SPY"]
    assert updated_spy.adj_closes == orig_adj
    assert updated_spy.quote is not None
    assert updated_spy.quote.ahPrice == 603.5
    assert updated_spy.quote.ahSession == "PRE_MARKET"
    assert updated_spy.quote.ahTradeDate == "2026-12-08"
    assert updated_spy.quote.ahSource == "yahoo_15m"
    assert updated_spy.quote.ahTsUtc is not None

    # Validate that setups._validate_extended_quote_for_session ACCEPTS this 15m quote in PRE_MARKET
    live_pre = LiveResponse(
        updatedAt="2026/12/08 20:00:00 UTC+8",
        updatedAtEt="12-08 07:00 ET",
        batchUpdatedAt="2026/12/08 20:00:00 UTC+8",
        batchUpdatedAtEt="12-08 07:00 ET",
        marketSession="PRE_MARKET",
        count=1,
        quotes=[updated_spy.quote],
    )
    mkt_pre = _make_market(now_utc, live_pre, smap)
    ah_p, _, ah_s, _, _, _ = _validate_extended_quote_for_session(updated_spy.quote, mkt_pre, now_utc.date())
    assert ah_p == 603.5 and ah_s == "PRE_MARKET"


def test_p1_2_tier_c_entry_zone_never_below_stop() -> None:
    """P1-2: Tier C entry_zone must not cite BBI/AVWAP at or below invalidation_price."""
    qp = SymbolQuantProfile(sym="LITE", bbi=566.57, avwap_low60=543.01)
    entry_zone, action_plan = _build_setup_action_plan(
        sym="LITE",
        spec_category="equity_optical",
        price=612.64,
        stop=566.57,
        target=784.18,
        category="leader",
        tier="C",
        quant_profile=qp,
        suggested_pct=0.0,
        net_rr=3.5,
    )
    assert "543.01" not in entry_zone
    assert "BBI $566.57" not in entry_zone
    assert "防守位 $566.57 上方" in entry_zone
    assert "543.01" not in action_plan


def test_p1_4_evolution_calibration_excludes_mainline_and_zero_pos_and_honors_first_tradable() -> None:
    """P1-4: Only allocated A/B setups feed long calibration score_adj; fixed_horizon honors first_tradable_date."""
    as_of = datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    # 5 mainline losses + 5 0%-position losses should NOT drag down leader_momentum score_adj
    polluters = [
        {
            "call_id": f"2026-12-0{i}:mainline:NVDA",
            "recorded_date": f"2026-12-0{i}",
            "evaluated_date": "2026-12-08",
            "kind": "mainline",
            "playbook_key": "leader_momentum",
            "symbol": "NVDA",
            "position_pct": None,
            "conviction_tier": None,
            "entry_price": 100.0,
            "exit_price": 90.0,
            "return_pct": -10.0,
            "excess_vs_spy_pct": -10.0,
            "outcome": "LOSS",
            "status": "graded",
        }
        for i in range(1, 6)
    ] + [
        {
            "call_id": f"2026-12-0{i}:setup_long:AMD",
            "recorded_date": f"2026-12-0{i}",
            "evaluated_date": "2026-12-08",
            "kind": "setup_long",
            "playbook_key": "leader_momentum",
            "symbol": "AMD",
            "position_pct": 0.0,
            "conviction_tier": "A",
            "entry_price": 100.0,
            "exit_price": 90.0,
            "return_pct": -10.0,
            "excess_vs_spy_pct": -10.0,
            "outcome": "LOSS",
            "status": "graded",
        }
        for i in range(1, 6)
    ]
    _, cal_map = _compute_calibrations_and_summary(now_utc=as_of, live_entries=polluters, replay_entries=[])
    assert cal_map["leader_momentum"] == 0

    # Pre-market fixed horizon includes recorded_date bar (d >= first_tradable_date)
    ser = SymbolSeries(
        spec=SymbolSpec("NVDA", "NVDA", "equity_ai"),
        dates=["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"],
        closes=[100.0, 105.0, 110.0, 120.0],
        quote=QuoteItem(sym="NVDA", name="NVDA", price=120.0, tsUtc="2026-12-05T00:00:00Z"),
    )
    mkt = _make_market(
        datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
        LiveResponse(
            updatedAt="2026/12/05 20:00:00 UTC+8",
            updatedAtEt="12-05 07:00 ET",
            marketSession="OFF_HOURS",
            count=1,
            quotes=[ser.quote],  # type: ignore[list-item]
        ),
        {"NVDA": ser},
    )
    pre_entry = {
        "call_id": "2026-12-01:setup_long:NVDA",
        "recorded_date": "2026-12-01",
        "first_tradable_date": "2026-12-01",
        "symbol": "NVDA",
        "entry_price": 100.0,
        "status": "graded",
    }
    enriched = enrich_fixed_horizon_returns([pre_entry], mkt)
    # 3 sessions starting from 2026-12-01 -> 2026-12-01, 2026-12-02, 2026-12-03 (close 110.0 -> +10.0%)
    assert enriched[0]["fixed_horizon_date"] == "2026-12-03"
    assert enriched[0]["fixed_horizon_return_pct"] == 10.0


def test_p1_6_quant_alerts_localize_smc_enums() -> None:
    """P1-6: User-facing QuantAlert must NOT leak raw BEAR_LH_LL or BEAR_BOS."""
    now_utc = datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    s_mu = _make_series("MU", 90.0, now_utc=now_utc)
    live = LiveResponse(
        updatedAt="2026/12/09 00:00:00 UTC+8",
        updatedAtEt="12-08 11:00 ET",
        marketSession="INTRADAY",
        count=1,
        quotes=[s_mu.quote],  # type: ignore[list-item]
    )
    mkt = _make_market(now_utc, live, {"MU": s_mu})
    ml = MainlineItem(
        id="M1",
        title="存储主线",
        action="顺势主攻",
        action_tone="sage",
        first_seen="2026-12-08",
        score=80,
        status="盘中强势",
        chain="一 | 二 | 三 | 四",
        stocks="MU:美光",
        anchor_sym="MU",
        accel=100.0,
        flip=82.0,
        ruler_status="anchored",
        spark=[100.0] * 11,
        plain="简述",
        summary="摘要",
        watch_points="观察",
    )
    st = StateResponse(
        meta=MetaInfo(
            updated_at="12-08 11:00 ET",
            updated_at_short="12-08 11:00 ET",
            badge="盘中",
            headline="测试",
            plain_guide="测试",
            next_gate="收盘",
        ),
        mainlines=[ml],
        candidates=[],
        linkage=[],
        macro=[],
        calendar=[],
        history=[],
        analytics=AnalyticsData(),
        serverSyncedAt="2026/12/09 00:00:00 UTC+8",
    )
    fake_prof = SymbolQuantProfile(sym="MU", smc_structure="BEAR_LH_LL", liquidity_sweep_bull=False)
    with patch("src.research.quant_signals.compute_symbol_quant_profile", return_value=fake_prof):
        alerts = evaluate_quant_guard(st, mkt)
    struct_alerts = [a for a in alerts if a.kind == "structure_conflict"]
    assert len(struct_alerts) == 1
    assert "BEAR_LH_LL" not in struct_alerts[0].title
    assert "BEAR_LH_LL" not in struct_alerts[0].detail
    assert "空头低低结构" in struct_alerts[0].title


def test_c05_c06_watch_gates_health_and_live_slice_contracts(tmp_path: Path, monkeypatch) -> None:
    """Contracts C-05 & C-06: MetaInfo watch_gates/brief_session, /api/health fields, /api/live?sym metadata."""
    now_utc = datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    s_nvda = _make_series("NVDA", 140.0, now_utc=now_utc)
    live = LiveResponse(
        updatedAt="2026/12/09 00:00:00 UTC+8",
        updatedAtEt="12-08 11:00 ET",
        batchUpdatedAt="2026/12/09 00:00:00 UTC+8",
        batchUpdatedAtEt="12-08 11:00 ET",
        rotationUpdatedAt="2026/12/08 23:59:00 UTC+8",
        rotationUpdatedAtEt="12-08 10:59 ET",
        marketSession="INTRADAY",
        count=1,
        staleCount=0,
        quotes=[s_nvda.quote],  # type: ignore[list-item]
    )
    mkt = _make_market(now_utc, live, {"NVDA": s_nvda})
    ml = MainlineItem(
        id="M1",
        title="算力",
        action="主攻",
        action_tone="sage",
        first_seen="2026-12-08",
        score=85,
        status="强势",
        chain="一 | 二 | 三 | 四",
        stocks="NVDA:英伟达",
        anchor_sym="NVDA",
        accel=150.0,
        flip=132.0,
        ruler_status="anchored",
        spark=[100.0] * 11,
        plain="简述",
        summary="摘要",
        watch_points="观察",
    )
    gates = _build_meta_watch_gates([ml], mkt)
    assert len(gates) == 2
    assert {(g.symbol, g.op, g.level) for g in gates} == {
        ("NVDA", "hold_above", 132.0),
        ("NVDA", "break_above", 150.0),
    }

    # Test /api/health and /api/live?sym=NVDA contracts with fresh local live.json (zero network dependency)
    from src.config import format_cn_timestamp, format_et_short, get_market_session

    cur_now = datetime.now(timezone.utc)
    cur_cn = format_cn_timestamp(cur_now)
    cur_et = format_et_short(cur_now)
    fresh_live = live.model_copy(
        update={
            "marketSession": get_market_session(cur_now),
            "updatedAt": cur_cn,
            "updatedAtEt": cur_et,
            "batchUpdatedAt": cur_cn,
            "batchUpdatedAtEt": cur_et,
            "rotationUpdatedAt": cur_cn,
            "rotationUpdatedAtEt": cur_et,
        }
    )
    (tmp_path / "live.json").write_text(fresh_live.model_dump_json(), encoding="utf-8")
    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    reset_server_caches()
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert "quietSkipsCount" in h and isinstance(h["quietSkipsCount"], int)
    assert "build_sha" in h and isinstance(h["build_sha"], str) and len(h["build_sha"]) > 0
    assert "spa_sha256" in h and isinstance(h["spa_sha256"], str) and len(h["spa_sha256"]) == 16

    async def _stub_live_upstream(_cached):
        return fresh_live

    with patch("src.server._fetch_live_upstream", _stub_live_upstream):
        r_live = client.get("/api/live?sym=NVDA")
    assert r_live.status_code == 200
    lv = r_live.json()
    assert lv["count"] == 1
    assert lv["batchUpdatedAt"] == fresh_live.batchUpdatedAt
    assert lv["rotationUpdatedAt"] == fresh_live.rotationUpdatedAt
    assert lv["staleCount"] == 0


def test_p0_6_p0_7_p2_1_p2_2_deploy_default_stop_hook_snapshot_pruning_and_clock_skew(tmp_path: Path) -> None:
    """P0-6/P0-7/P2-1/P2-2: deploy_worker publish_data defaults False, stop hook checks HEAD+fingerprint, snapshots prune to 60, +30s news skew tolerated."""
    sig = inspect.signature(deploy_worker.deploy_worker_rest)
    assert sig.parameters["publish_data"].default is False

    # Stop receipt gate verifies head_sha + fingerprint even when dirty_files is empty
    import importlib.util

    gate_path = Path(__file__).resolve().parent.parent / ".agents" / "stop_receipt_gate.py"
    spec = importlib.util.spec_from_file_location("stop_receipt_gate", gate_path)
    assert spec and spec.loader
    gate_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate_mod)

    assert "deploy/" in gate_mod.CODE_PREFIXES
    assert ".github/" in gate_mod.CODE_PREFIXES
    assert "AGENTS.md" in gate_mod.CODE_FILES
    rcpt = tmp_path / "last_receipt.json"
    assert gate_mod._receipt_matches_current(rcpt, "abc123", "fp1") is False
    gate_mod._write_receipt(
        rcpt, status="pass", head_sha="abc123", fingerprint="fp1", changed_files=[], exit_code=0, output="ok"
    )
    assert gate_mod._receipt_matches_current(rcpt, "abc123", "fp1") is True
    assert gate_mod._receipt_matches_current(rcpt, "def456", "fp1") is False

    # News clock skew tolerance (+15s accepted & clamped, +60s rejected)
    now_utc = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    dt_15s = _parse_dt_utc(int((now_utc + timedelta(seconds=15)).timestamp()), now_utc)
    assert dt_15s == now_utc
    dt_60s = _parse_dt_utc(int((now_utc + timedelta(seconds=60)).timestamp()), now_utc)
    assert dt_60s is None

    # Snapshot rolling retention (keep latest 60)
    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    for i in range(65):
        (snap_dir / f"2026-11-{1 + (i // 24):02d}_{i % 24:02d}0000_et.json").write_text("{}", encoding="utf-8")
    from types import SimpleNamespace

    dummy_bundle = SimpleNamespace(summary_dict=lambda: {})
    dummy_state = StateResponse(
        meta=MetaInfo(
            updated_at="12-08 11:00 ET",
            updated_at_short="12-08 11:00 ET",
            badge="盘中",
            headline="测试",
            plain_guide="测试",
            next_gate="收盘",
        ),
        mainlines=[],
        candidates=[],
        linkage=[],
        macro=[],
        calendar=[],
        history=[],
        analytics=AnalyticsData(),
        serverSyncedAt="2026/12/09 00:00:00 UTC+8",
    )
    dummy_res = SimpleNamespace(
        state=dummy_state,
        audit=SimpleNamespace(checks=[], repairs=[], summary="ok"),
        governance=SimpleNamespace(window="INTRADAY_LOCK", market_session="INTRADAY", allow_structural_rebalance=False),
        engine_mode="deterministic_fallback",
        model_used="test",
        fallback_reason="",
    )
    _write_snapshot(tmp_path, now_utc, dummy_bundle, dummy_res)  # type: ignore[arg-type]
    remaining = list(snap_dir.glob("*_et.json"))
    assert len(remaining) == 60


def test_http_endpoints_exception_branches_and_mem_newer_than_disk_guard(tmp_path: Path, monkeypatch) -> None:
    """Verify all Trading Desk HTTP endpoints handle edge/error inputs cleanly & RAM live cache never regresses."""
    from src.config import format_cn_timestamp, format_et_short, get_market_session
    from src.server import _get_hot_or_disk, _store_hot

    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DESK_ADMIN_TOKEN", raising=False)
    reset_server_caches()
    client = TestClient(app)

    # 1. Cold-start /api/state missing -> structured JSON 503 (never unhandled 500)
    r_state = client.get("/api/state")
    assert r_state.status_code == 503
    assert r_state.json()["detail"]["ok"] is False

    # 2. /api/health?force=1 survives unexpected subtask RuntimeError without crashing
    async def _boom(*a, **k):
        raise RuntimeError("simulated upstream outage")

    with patch("src.server._get_or_refresh_live", _boom), patch("src.server._get_or_refresh_news", _boom):
        r_hf = client.get("/api/health?force=1")
    assert r_hf.status_code == 200
    assert r_hf.json()["ok"] is True

    # 3. /api/live?sym=NONEXISTENT & /api/news?limit=invalid return clean 200
    now_utc = datetime.now(timezone.utc)
    s_nvda = _make_series("NVDA", 140.0, now_utc=now_utc)
    live_cur = LiveResponse(
        updatedAt=format_cn_timestamp(now_utc),
        updatedAtEt=format_et_short(now_utc),
        batchUpdatedAt=format_cn_timestamp(now_utc),
        batchUpdatedAtEt=format_et_short(now_utc),
        marketSession=get_market_session(now_utc),
        count=1,
        staleCount=0,
        quotes=[s_nvda.quote],  # type: ignore[list-item]
    )
    news_cur = NewsResponse(
        updatedAt=format_cn_timestamp(now_utc),
        count=1,
        items=[
            NewsItem(
                event_id="ev-1",
                title="美联储利率决议观察",
                pubDate=now_utc.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8"),
                source="华尔街见闻",
                tag="宏观利率",
                link="https://wallstreetcn.com/live/global",
                importance=2,
            )
        ],
    )
    (tmp_path / "live.json").write_text(live_cur.model_dump_json(), encoding="utf-8")
    (tmp_path / "news.json").write_text(news_cur.model_dump_json(), encoding="utf-8")
    reset_server_caches()

    async def _stub_live(_cached):
        return live_cur

    with patch("src.server._fetch_live_upstream", _stub_live):
        r_miss_sym = client.get("/api/live?sym=DOESNOTEXIST")
    assert r_miss_sym.status_code == 200
    assert r_miss_sym.json()["count"] == 0 and r_miss_sym.json()["quotes"] == []

    r_bad_lim = client.get("/api/news?limit=notanint")
    assert r_bad_lim.status_code == 200 and r_bad_lim.json()["count"] == 1
    r_neg_lim = client.get("/api/news?limit=-5")
    assert r_neg_lim.status_code == 200 and r_neg_lim.json()["count"] == 1

    # 4. /api/admin/run-pipeline without token returns clean 403
    r_adm = client.post("/api/admin/run-pipeline")
    assert r_adm.status_code == 403 and r_adm.json()["ok"] is False

    # 5. _get_hot_or_disk(..., allow_mem_newer_than_disk=True) must NOT regress newer RAM cache with older disk live.json
    reset_server_caches()
    newer_dt = now_utc + timedelta(seconds=30)
    older_dt = now_utc - timedelta(seconds=30)
    live_newer = live_cur.model_copy(update={"updatedAt": format_cn_timestamp(newer_dt)})
    live_older = live_cur.model_copy(update={"updatedAt": format_cn_timestamp(older_dt)})
    live_path = tmp_path / "live.json"
    _store_hot("live", tmp_path, live_newer, file_sig=(1, 1))
    live_path.write_text(live_older.model_dump_json(), encoding="utf-8")
    got_entry, layer = _get_hot_or_disk("live", live_path, LiveResponse, allow_mem_newer_than_disk=True)
    assert got_entry is not None
    assert layer == "MEM-HIT"
    assert got_entry.model.updatedAt == live_newer.updatedAt


def test_pinned_mainline_catalyst_enrichment_and_zero_max_count_guard() -> None:
    """Pinned mainline symbols must be fetched even with max_count=0, while max_count=0 pulls zero extra movers."""
    from src.ingestion.market_data import ScreenerMover, discover_catalyst_symbols

    now_utc = datetime(2026, 12, 10, 1, 30, tzinfo=timezone.utc)
    movers = [ScreenerMover(category="day_gainers", sym="XYZ", name="XYZ Corp", price=50.0, chg=12.5)]
    assert discover_catalyst_symbols(set(), ["(XYZ) surges"], movers, max_count=0) == []

    s_spy = _make_series("SPY", 600.0, category="etf", now_utc=now_utc)
    live = LiveResponse(
        updatedAt="2026/12/10 09:30:00 UTC+8",
        updatedAtEt="12-09 20:30 ET",
        marketSession="NIGHT_SESSION",
        count=1,
        quotes=[s_spy.quote],  # type: ignore[list-item]
    )
    market = _make_market(now_utc, live, {"SPY": s_spy})
    market.movers = movers

    fetched_syms: list[str] = []

    async def _fake_fetch(_client, _sem, sp, **_kwargs):
        fetched_syms.append(sp.sym)
        return _make_series(sp.sym, 203.41, category="equity_software", now_utc=now_utc)

    async def _fake_15m(*_args, **_kwargs):
        return {}, {}

    with (
        patch("src.ingestion.market_data._fetch_single_symbol", side_effect=_fake_fetch),
        patch("src.ingestion.market_data._enrich_intraday_15m_paths", side_effect=_fake_15m),
    ):
        enriched = asyncio.run(
            enrich_snapshot_with_catalysts(
                market,
                ["(XYZ) surges"],
                now_utc=now_utc,
                max_count=0,
                pinned_symbols=("ADBE", "SPY", "ADBE"),
            )
        )

    assert fetched_syms == ["ADBE"]
    assert "ADBE" in enriched.series_map
    assert enriched.get_quote("ADBE") is not None
    assert enriched.live.count == 2

