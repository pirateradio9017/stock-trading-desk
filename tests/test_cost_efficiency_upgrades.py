"""Regression tests for Trading Desk cost-efficiency upgrades (2026-12-08)."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import httpx

from src.config import FEED_SOURCES
from src.ingestion.news_aggregator import _fetch_feed, reset_feed_cooldowns
from src.models.schemas import (
    AnalyticsData,
    LiveResponse,
    MetaInfo,
    NewsItem,
    NewsResponse,
    QuoteItem,
    StateResponse,
)
from src.research import analyst
from src.research.analyst import ResearchDraft
from src.scheduler import ResearchRuntimeStatus, SchedulerConfig, evaluate_research_due


def _minimal_state(synced_utc: datetime) -> StateResponse:
    synced_cn_dash = synced_utc.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8")
    synced_cn_slash = synced_utc.astimezone(timezone(timedelta(hours=8))).strftime("%Y/%m/%d %H:%M:%S UTC+8")
    return StateResponse(
        meta=MetaInfo(
            updated_at=synced_cn_dash,
            updated_at_short=synced_cn_dash[5:16],
            badge="测试",
            headline="测试",
            plain_guide="测试",
            next_gate="测试",
            regime="震荡",
            stance="控仓",
            vix="16.0",
            vix_note="平稳",
            tnx="4.20%",
            tnx_note="平稳",
            btc="$90,000",
            btc_note="平稳",
        ),
        mainlines=[],
        candidates=[],
        linkage=[],
        macro_dim=[],
        calendar=[],
        history=[],
        analytics=AnalyticsData(),
        serverSyncedAt=synced_cn_slash,
    )


def test_compact_schema_and_json_repair() -> None:
    raw_len = len(json.dumps(ResearchDraft.model_json_schema(), ensure_ascii=False))
    compact = analyst._compact_json_schema(ResearchDraft)
    assert len(compact) < raw_len * 0.55  # >=45% smaller than raw Pydantic JSON schema
    parsed = json.loads(compact)
    assert "properties" in parsed and "mainlines" in parsed["properties"]

    messy = 'Here is JSON:\n```json\n{"a": 1, "b": [1, 2,],}\n```\nextra text'
    repaired = analyst._extract_and_repair_json_text(messy)
    assert json.loads(repaired) == {"a": 1, "b": [1, 2]}


def test_deepseek_requests_stream_usage_and_logs_accounting(caplog) -> None:
    captured_body: dict = {}
    sse_lines = [
        "data: " + json.dumps({"choices": [{"delta": {"content": "{}"}, "finish_reason": "length"}]}),
        "data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 3500, "prompt_cache_hit_tokens": 2800, "completion_tokens": 900, "total_tokens": 4400}}),
        "data: [DONE]",
    ]

    class _FakeStreamResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self):
            return iter(sse_lines)

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def stream(self, method, url, headers=None, json=None):
            captured_body.update(json or {})
            return _FakeStreamResp()

    with patch.object(httpx, "Client", _FakeClient):
        with caplog.at_level(logging.INFO, logger=analyst.logger.name):
            try:
                analyst._call_deepseek_sync("fake-key", "deepseek-flash", "briefing", timeout_sec=10.0)
            except ValueError:
                pass

    assert captured_body.get("stream_options") == {"include_usage": True}
    assert len(captured_body["messages"][0]["content"]) < 7000  # Down from ~16,000 chars
    assert any("LLM usage engine=deepseek" in rec.message and "cache_hit=2800" in rec.message for rec in caplog.records)


def test_after_hours_90m_cadence_quiet_skip_and_non_us_noise_filter() -> None:
    # Wed 2026-12-09 18:00 ET = 23:00 UTC (AFTER_HOURS, after post-close rebalance done)
    now_utc = datetime(2026, 12, 9, 23, 0, tzinfo=timezone.utc)
    cfg = SchedulerConfig(enabled=True)
    assert cfg.research_after_hours_min == 90

    rebal_done_cn = datetime(2026, 12, 9, 21, 35, tzinfo=timezone.utc).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8")
    from src.models.schemas import HistoryEntry

    done_hist = [HistoryEntry(time=rebal_done_cn, type="主线复盘", tone="sage", title="盘后复盘", detail="完成")]
    # 55m old in AFTER_HOURS (< 90m) -> fresh (was 45m active before!)
    st_55m = _minimal_state(now_utc - timedelta(minutes=55)).model_copy(update={"history": done_hist})
    dec_55 = evaluate_research_due(st_55m, ResearchRuntimeStatus(), now_utc, cfg)
    assert dec_55.should_run is False and dec_55.reason == "fresh"

    # 95m old in AFTER_HOURS with flat benchmarks + A-share routine importance=2 wire -> quiet skip!
    st_95m = _minimal_state(now_utc - timedelta(minutes=95)).model_copy(update={"history": done_hist})
    status = ResearchRuntimeStatus(last_benchmarks={"NQ=F": 21000.0, "ES=F": 6000.0, "^TNX": 4.20, "^VIX": 16.0})
    ts_iso = now_utc.isoformat()
    flat_live = LiveResponse(
        updatedAt=ts_iso,
        updatedAtEt="12-09 18:00 ET",
        marketSession="AFTER_HOURS",
        count=4,
        quotes=[
            QuoteItem(sym="NQ=F", price=21005.0, chg=0.02, tsUtc=ts_iso),
            QuoteItem(sym="ES=F", price=6001.0, chg=0.01, tsUtc=ts_iso),
            QuoteItem(sym="^TNX", price=4.20, chg=0.0, tsUtc=ts_iso),
            QuoteItem(sym="^VIX", price=16.0, chg=0.0, tsUtc=ts_iso),
        ],
    )
    a_share_noise = NewsResponse(
        updatedAt=rebal_done_cn,
        count=1,
        items=[
            NewsItem(
                event_id="cn-noise-1",
                title="A股沪指午后震荡，某地方国企发布例行公告",
                pubDate=(now_utc - timedelta(minutes=10)).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8"),
                source="华尔街见闻",
                tag="美股快讯",
                link="https://wallstreetcn.com/live/global",
                importance=2,
            )
        ],
    )
    dec_skip = evaluate_research_due(st_95m, status, now_utc, cfg, live=flat_live, news=a_share_noise)
    assert dec_skip.should_run is False and dec_skip.reason == "idle_no_material_delta"

    # Without live benchmarks (cannot evaluate quiet skip), 95m in AFTER_HOURS runs with after_hours_90m_due
    dec_run = evaluate_research_due(st_95m, ResearchRuntimeStatus(), now_utc, cfg)
    assert dec_run.should_run is True and dec_run.reason == "after_hours_90m_due"


def test_routine_run_defers_for_imminent_night_session_open() -> None:
    # Tue 2026-12-08 21:00 ET = 2026-12-09 02:00 UTC (5 min before 21:05 ET night_session_open!)
    now_utc = datetime(2026, 12, 9, 2, 0, tzinfo=timezone.utc)
    from src.models.schemas import HistoryEntry

    rebal_done_cn = datetime(2026, 12, 8, 21, 35, tzinfo=timezone.utc).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8")
    done_hist = [HistoryEntry(time=rebal_done_cn, type="主线复盘", tone="sage", title="盘后复盘", detail="完成")]
    stale_state = _minimal_state(now_utc - timedelta(minutes=130)).model_copy(update={"history": done_hist})
    dec = evaluate_research_due(stale_state, ResearchRuntimeStatus(), now_utc, SchedulerConfig(enabled=True))
    assert dec.should_run is False
    assert dec.reason == "defer_for_night_session_open"


def test_news_feed_403_and_429_cooldown_stops_hammering() -> None:
    reset_feed_cooldowns()
    spec = FEED_SOURCES["finviz_news"]
    now_utc = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    calls = {"count": 0}

    class _FakeAsyncClient:
        async def get(self, url, headers=None):
            calls["count"] += 1
            resp = MagicMock()
            resp.status_code = 403
            resp.text = "Forbidden"
            return resp

    async def _run():
        client = _FakeAsyncClient()
        sem = asyncio.Semaphore(2)
        await _fetch_feed(client, sem, spec, now_utc)
        await _fetch_feed(client, sem, spec, now_utc)
        await _fetch_feed(client, sem, spec, now_utc)

    asyncio.run(_run())
    assert calls["count"] == 1  # Tripped 403 cooldown on first call; 2nd & 3rd skipped cleanly
    reset_feed_cooldowns()


def test_collect_briefing_urls_caps_valuation_bloat_while_reconcile_keeps_full_set() -> None:
    from types import SimpleNamespace

    vals = {
        f"SYM{i}": SimpleNamespace(forward_pe=20.0 + i, source_url=f"https://finance.yahoo.com/quote/SYM{i}")
        for i in range(65)
    }
    news_items = [
        SimpleNamespace(
            tag="宏观利率",
            title=f"快讯标题{i}",
            link=f"https://wallstreetcn.com/live/{i}",
            pub_dt_utc=datetime(2026, 12, 8, 7, 0, tzinfo=timezone.utc) - timedelta(minutes=i),
            importance=2,
        )
        for i in range(25)
    ]
    bundle = SimpleNamespace(
        fetched_at_utc=datetime(2026, 12, 8, 7, 30, tzinfo=timezone.utc),
        market=SimpleNamespace(valuations=vals, live=SimpleNamespace(session_rotation=None)),
        primary=SimpleNamespace(sec_filings=[], macro_proxies=[], calendar_events=[]),
        news=SimpleNamespace(research_items=news_items),
    )
    full_urls = analyst._collect_context_urls(bundle)
    brief_urls = analyst._collect_briefing_urls(bundle, priority_syms=("SYM0", "SYM1", "SYM2"))
    assert len(full_urls) >= 80
    assert len(brief_urls) <= 25  # Curated subset instead of dumping 80+ URLs into Sec 11
    assert any("SYM0" in u for _, u in brief_urls)
