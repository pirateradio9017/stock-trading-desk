"""Tests for event-driven macro/breaking-news acceleration, fast-path ingestion, and WSCN scoring."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.config import FEED_SOURCES, TZ_ET, format_cn_timestamp
from src.ingestion.news_aggregator import (
    _parse_wscn_payload,
    build_chinese_news_response,
    deduplicate_wire_items,
)
from src.ingestion.primary_sources import _PRIMARY_SIGNAL_CACHE, fetch_primary_signals
from src.models.schemas import (
    AnalyticsData,
    CalendarEvent,
    LinkageTrend,
    LiveResponse,
    MetaInfo,
    NewsItem,
    NewsResponse,
    QuoteItem,
    StateResponse,
)
from src.research import analyst
from src.scheduler import (
    ResearchRuntimeStatus,
    SchedulerConfig,
    evaluate_research_due,
    get_active_macro_event_window,
    parse_calendar_event_utc,
)
from src.server import app, reset_server_caches


def _et(y: int, m: int, d: int, hh: int, mm: int, ss: int = 0) -> datetime:
    return datetime(y, m, d, hh, mm, ss, tzinfo=TZ_ET).astimezone(timezone.utc)


def _make_state_with_cal(synced_utc: datetime, calendar: list[CalendarEvent] | None = None) -> StateResponse:
    return StateResponse(
        serverSyncedAt=format_cn_timestamp(synced_utc),
        meta=MetaInfo(
            updated_at="12-04 08:14 ET · 盘前防抖观察锁定",
            updated_at_short="12-04 08:14 ET",
            badge="盘前跟踪",
            headline="盘前等待非农数据公布",
            plain_guide="关注 08:30 ET 非农与美债反应。",
            next_gate="12-04 21:30 美国非农就业人口变动",
        ),
        calendar=calendar or [],
        analytics=AnalyticsData(
            sparkLabels=["D-1", "Now"],
            rotationAssets=[],
            corrLabels=[],
            corrMatrix=[],
            corrSamples=[],
            linkageTrend=LinkageTrend(labels=[], series=[]),
        ),
    )


def test_wscn_importance_macro_tags_and_stat_dedup_protection() -> None:
    now_utc = _et(2026, 12, 4, 10, 5)
    ts_nfp = int(_et(2026, 12, 4, 8, 30, 4).timestamp())
    ts_uom = int(_et(2026, 12, 4, 10, 0, 0).timestamp())
    payload = {
        "data": {
            "items": [
                {
                    "id": 1,
                    "display_time": ts_nfp,
                    "score": 3,
                    "title": "",
                    "content_text": "美国11月非农就业人口变动 -0.6万人，预期 9万人，前值 16.5万人。",
                    "uri": "https://wallstreetcn.com/livenews/1",
                },
                {
                    "id": 2,
                    "display_time": ts_nfp,
                    "score": 3,
                    "title": "",
                    "content_text": "美国11月失业率 4%，预期 4.1%，前值 4.1%。",
                    "uri": "https://wallstreetcn.com/livenews/2",
                },
                {
                    "id": 3,
                    "display_time": ts_nfp,
                    "score": 2,
                    "title": "",
                    "content_text": "美国11月平均每小时工资环比 0.2%，预期 0.3%，前值 0.4%。",
                    "uri": "https://wallstreetcn.com/livenews/3",
                },
                {
                    "id": 4,
                    "display_time": ts_nfp,
                    "score": 2,
                    "title": "",
                    "content_text": "美国11月平均每小时工资同比 3%，预期 3%，前值 3.1%。",
                    "uri": "https://wallstreetcn.com/livenews/4",
                },
                {
                    "id": 5,
                    "display_time": ts_uom,
                    "score": 2,
                    "title": "",
                    "content_text": "美国12月密歇根大学消费者信心指数初值 55.7，预期 53.2，前值 51.5。",
                    "uri": "https://wallstreetcn.com/livenews/5",
                },
                {
                    "id": 6,
                    "display_time": ts_uom,
                    "score": 1,
                    "title": "",
                    "content_text": "美国12月密歇根大学1年通胀预期初值 3.5，预期 3.5，前值 3.7。",
                    "uri": "https://wallstreetcn.com/livenews/6",
                },
                {
                    "id": 7,
                    "display_time": ts_uom,
                    "score": 1,
                    "title": "",
                    "content_text": "美国12月密歇根大学5年通胀预期初值 3.2，预期 3.3，前值 3.3。",
                    "uri": "https://wallstreetcn.com/livenews/7",
                },
            ]
        }
    }
    parsed = _parse_wscn_payload(FEED_SOURCES["wscn_us_stock"], payload, now_utc)
    deduped = deduplicate_wire_items(parsed)
    resp = build_chinese_news_response(deduped, now_utc, limit=25)

    titles = [it.title for it in resp.items]
    assert len(titles) == 7
    assert all(it.tag == "宏观利率" for it in resp.items)
    by_title = {it.title: it for it in resp.items}
    assert by_title["美国11月非农就业人口变动 -0.6万人，预期 9万人，前值 16.5万人"].importance == 3
    assert by_title["美国11月平均每小时工资环比 0.2%，预期 0.3%，前值 0.4%"].importance == 2
    assert any("1年通胀预期" in t for t in titles) and any("5年通胀预期" in t for t in titles)


def test_macro_event_release_accelerates_past_45m_and_15m_cooldown() -> None:
    nfp_ev = CalendarEvent(
        day="2026-12-04",
        time="08:30 ET (北京时间 12-04 21:30)",
        title="美国非农就业人口变动 (NFP)（预期 92K）",
        tag="宏观就业",
        tone="terra",
        desc="Non-Farm Employment Change",
        source_url="https://www.bls.gov/schedule/news_release/empsit.htm",
    )
    ev_utc = parse_calendar_event_utc(nfp_ev)
    assert ev_utc == _et(2026, 12, 4, 8, 30, 0)

    cfg = SchedulerConfig(enabled=True)
    # State synced 16m before NFP (inside 45m active cadence!) and a routine run even started 3m before NFP.
    state = _make_state_with_cal(_et(2026, 12, 4, 8, 14, 0), calendar=[nfp_ev])
    status = ResearchRuntimeStatus(last_started_at=_et(2026, 12, 4, 8, 27, 0))

    # T-60s: pulse window is active (for 6s/12s fast live/news polling), but research not triggered yet.
    now_pre = _et(2026, 12, 4, 8, 29, 0)
    win_pre = get_active_macro_event_window(state, now_pre, synced_utc=_et(2026, 12, 4, 8, 14, 0))
    assert win_pre.in_pulse_window is True
    assert win_pre.released_at_utc is None
    assert evaluate_research_due(state, status, now_pre, cfg).should_run is False

    # T+35s with WSCN NFP actual wire -> triggers macro_event_release immediately, bypassing 45m & pre-event 15m cooldown!
    now_t35 = _et(2026, 12, 4, 8, 30, 35)
    nfp_news = NewsResponse(
        updatedAt=format_cn_timestamp(now_t35),
        count=1,
        items=[
            NewsItem(
                event_id="nfp-1",
                title="美国11月非农就业人口变动 -0.6万人，预期 9万人，前值 16.5万人",
                summary="美国11月非农就业人口变动 -0.6万人",
                tag="宏观利率",
                source="华尔街见闻",
                pubDate="2026-12-04 21:30 UTC+8",
                link="https://wallstreetcn.com/livenews/3210701",
                importance=3,
            )
        ],
    )
    dec = evaluate_research_due(state, status, now_t35, cfg, news=nfp_news)
    assert dec.should_run is True
    assert dec.reason == "macro_event_release"
    assert dec.fast_event_mode is True
    assert "NFP" in dec.event_context

    # T+75s even WITHOUT news -> fallback triggers automatically so we never miss a release.
    dec_fb = evaluate_research_due(state, status, _et(2026, 12, 4, 8, 31, 15), cfg, news=None)
    assert dec_fb.should_run is True
    assert dec_fb.reason == "macro_event_release"
    assert dec_fb.fast_event_mode is True

    # Once a post-NFP run started at T+35s, do NOT re-trigger inside event cooldown.
    post_status = ResearchRuntimeStatus(last_started_at=now_t35)
    assert evaluate_research_due(state, post_status, _et(2026, 12, 4, 8, 32, 0), cfg, news=nfp_news).should_run is False


def test_breaking_wire_trigger_catches_black_swan_and_ignores_noise() -> None:
    cfg = SchedulerConfig(enabled=True)
    synced = _et(2026, 12, 4, 8, 45, 0)  # 21:45 UTC+8
    state = _make_state_with_cal(synced)
    status = ResearchRuntimeStatus(last_started_at=synced)

    # 1) Reminders, daily digests, and domestic non-US news must NEVER trigger LLM runs.
    now_noise = _et(2026, 12, 4, 8, 52, 0)  # 21:52 UTC+8 (7m after sync, inside 15m cadence)
    noise_news = NewsResponse(
        updatedAt=format_cn_timestamp(now_noise),
        count=3,
        items=[
            NewsItem(
                event_id="rem-1",
                title="提醒：北京时间22:30，美股将开盘",
                summary="提醒",
                tag="宏观利率",
                source="华尔街见闻",
                pubDate="2026-12-04 21:50 UTC+8",
                link="https://wallstreetcn.com/livenews/10",
                importance=2,
            ),
            NewsItem(
                event_id="dig-1",
                title="周五美股盘前你需要了解的全球要闻",
                summary="要闻汇总",
                tag="美股快讯",
                source="华尔街见闻",
                pubDate="2026-12-04 21:51 UTC+8",
                link="https://wallstreetcn.com/livenews/11",
                importance=3,
            ),
            NewsItem(
                event_id="cn-1",
                title="腾讯向员工致歉：取消对外部模型额度比例限制",
                summary="内部通知",
                tag="美股快讯",
                source="华尔街见闻",
                pubDate="2026-12-04 21:51 UTC+8",
                link="https://wallstreetcn.com/livenews/12",
                importance=2,
            ),
        ],
    )
    assert evaluate_research_due(state, status, now_noise, cfg, news=noise_news).should_run is False

    # 2) Unplanned NVDA 10-Q delay shock (imp=2) DOES trigger breaking_wire_trigger immediately!
    now_shock = _et(2026, 12, 4, 8, 57, 0)  # 21:57 UTC+8 (12m after sync, inside 15m cadence & >=5m breaking cooldown)
    shock_news = NewsResponse(
        updatedAt=format_cn_timestamp(now_shock),
        count=1,
        items=[
            NewsItem(
                event_id="nvda-10q",
                title="英伟达美股盘前跌幅扩大至7%，纳斯达克100股指期货跌超2%",
                summary="美国媒体Semafor称，该公司料将推迟提交10-Q报告",
                tag="M1 算力",
                source="华尔街见闻",
                pubDate="2026-12-04 21:56 UTC+8",
                link="https://wallstreetcn.com/livenews/3210722",
                importance=2,
            )
        ],
    )
    dec = evaluate_research_due(state, status, now_shock, cfg, news=shock_news)
    assert dec.should_run is True
    assert dec.reason == "breaking_wire_trigger"
    assert dec.fast_event_mode is True

    # 3) Once handled_breaking_ids includes nvda-10q, it will not re-trigger.
    handled_status = ResearchRuntimeStatus(last_started_at=synced, handled_breaking_ids=["nvda-10q"])
    assert evaluate_research_due(state, handled_status, now_shock, cfg, news=shock_news).should_run is False


def test_cross_asset_delta_shock_triggers_on_10y_yield_and_futures_delta() -> None:
    cfg = SchedulerConfig(enabled=True)
    synced = _et(2026, 12, 4, 8, 22, 0)
    now_t = _et(2026, 12, 4, 8, 31, 0)  # 9m after sync (below 20m legacy shock and 45m routine)
    state = _make_state_with_cal(synced)
    status = ResearchRuntimeStatus(
        last_started_at=synced,
        last_benchmarks={"^TNX": 5.09, "NQ=F": 27200.0, "TLT": 79.80},
    )

    mild_live = LiveResponse(
        updatedAt=format_cn_timestamp(now_t),
        updatedAtEt="12-04 08:31 ET",
        marketSession="PRE_MARKET",
        count=2,
        quotes=[
            QuoteItem(sym="^TNX", name="10Y", price=5.07, chg=-0.4, source="yahoo_v8", tsUtc="2026-12-04T13:31:00Z"),
            QuoteItem(sym="NQ=F", name="纳指期货", price=27100.0, chg=-0.37, source="yahoo_v8", tsUtc="2026-12-04T13:31:00Z"),
        ],
    )
    assert evaluate_research_due(state, status, now_t, cfg, live=mild_live).should_run is False

    # 10Y yield plunges 7bp (5.09 -> 5.02) on NFP surprise -> triggers macro_shock_delta!
    shock_live = LiveResponse(
        updatedAt=format_cn_timestamp(now_t),
        updatedAtEt="12-04 08:31 ET",
        marketSession="PRE_MARKET",
        count=2,
        quotes=[
            QuoteItem(sym="^TNX", name="10Y", price=5.02, chg=-1.38, source="yahoo_v8", tsUtc="2026-12-04T13:31:00Z"),
            QuoteItem(sym="NQ=F", name="纳指期货", price=27020.0, chg=-0.66, source="yahoo_v8", tsUtc="2026-12-04T13:31:00Z"),
        ],
    )
    dec = evaluate_research_due(state, status, now_t, cfg, live=shock_live)
    assert dec.should_run is True
    assert dec.reason == "macro_shock_delta"
    assert dec.fast_event_mode is True
    assert "^TNX" in dec.event_context


def test_fast_event_mode_reuses_primary_cache_and_sets_fast_deepseek_thinking(monkeypatch) -> None:
    now_utc = _et(2026, 12, 4, 8, 31, 0)
    _PRIMARY_SIGNAL_CACHE.clear()
    _PRIMARY_SIGNAL_CACHE.update(
        {
            "fetched_at_utc": now_utc - timedelta(minutes=25),
            "today_et": now_utc.astimezone(TZ_ET).date(),
            "sec_filings": [],
            "edgar_stream": [],
            "fred_metrics": {"DGS10": ("2026-12-03", 5.05)},
            "live_macro_events": [],
            "sec_fundamentals": {"NVDA": {"quality_grade": "A"}},
        }
    )
    fake_market = SimpleNamespace(
        get_quote=lambda sym: None,
    )
    # If fast_event_mode made any network call via httpx.AsyncClient, this patch would fail the test.
    with patch("src.ingestion.primary_sources.httpx.AsyncClient", side_effect=AssertionError("Should not call network on warm fast cache")):
        sig = asyncio.run(fetch_primary_signals(market=fake_market, now_utc=now_utc, fast_event_mode=True))
    assert sig.fred_metrics == {"DGS10": ("2026-12-03", 5.05)}
    assert sig.sec_fundamentals == {"NVDA": {"quality_grade": "A"}}

    # Verify _call_deepseek_sync disables long thinking in fast_event_mode by default.
    captured_body: dict = {}

    class _DummyStream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self):
            return iter(["data: [DONE]"])

    class _DummyClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def stream(self, method, url, headers=None, json=None):
            captured_body.update(json or {})
            return _DummyStream()

    monkeypatch.delenv("DEEPSEEK_EVENT_THINKING", raising=False)
    with patch("src.research.analyst.httpx.Client", _DummyClient):
        try:
            analyst._call_deepseek_sync("fake-key", "deepseek-flash", "prompt", 30.0, fast_event_mode=True)
        except ValueError:
            pass  # Expected because dummy stream has no finish_reason='stop'
    assert captured_body.get("thinking") == {"type": "disabled"}
    assert captured_body.get("max_tokens") == 10000


def test_server_health_exposes_event_pulse_fields(tmp_path, monkeypatch) -> None:
    reset_server_caches()
    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    now_utc = datetime.now(timezone.utc)
    state = _make_state_with_cal(now_utc - timedelta(minutes=5))
    (tmp_path / "state.json").write_text(state.model_dump_json(), encoding="utf-8")

    resp = TestClient(app).get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert "eventPulseActive" in body
    assert "fastEventMode" in body
    assert "eventPulseLabel" in body
