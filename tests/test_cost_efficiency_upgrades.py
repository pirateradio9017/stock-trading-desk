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


def test_after_hours_60m_cadence_quiet_skip_and_non_us_noise_filter() -> None:
    # Wed 2026-12-09 18:00 ET = 23:00 UTC (AFTER_HOURS, after post-close rebalance done)
    now_utc = datetime(2026, 12, 9, 23, 0, tzinfo=timezone.utc)
    cfg = SchedulerConfig(enabled=True)
    assert cfg.research_after_hours_min == 60

    rebal_done_cn = datetime(2026, 12, 9, 21, 35, tzinfo=timezone.utc).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8")
    from src.models.schemas import HistoryEntry

    done_hist = [HistoryEntry(time=rebal_done_cn, type="主线复盘", tone="sage", title="盘后复盘", detail="完成")]
    # 45m old in AFTER_HOURS (< 60m) -> fresh
    st_45m = _minimal_state(now_utc - timedelta(minutes=45)).model_copy(update={"history": done_hist})
    dec_45 = evaluate_research_due(st_45m, ResearchRuntimeStatus(), now_utc, cfg)
    assert dec_45.should_run is False and dec_45.reason == "fresh"

    # 65m old in AFTER_HOURS with flat benchmarks + A-share routine importance=2 wire -> quiet skip!
    st_65m = _minimal_state(now_utc - timedelta(minutes=65)).model_copy(update={"history": done_hist})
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
    dec_skip = evaluate_research_due(st_65m, status, now_utc, cfg, live=flat_live, news=a_share_noise)
    assert dec_skip.should_run is False and dec_skip.reason == "idle_no_material_delta"

    # Without live benchmarks (cannot evaluate quiet skip), 65m in AFTER_HOURS runs with after_hours_60m_due
    dec_run = evaluate_research_due(st_65m, ResearchRuntimeStatus(), now_utc, cfg)
    assert dec_run.should_run is True and dec_run.reason == "after_hours_60m_due"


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


def test_early_premarket_15m_cadence_and_prefix_cache_ordering() -> None:
    """Verify full PRE_MARKET (04:00-09:30 ET) runs 15m deterministic quant refresh (LLM spend gated by fingerprint)."""
    # 1) Early pre-market 05:30 ET (10:30 UTC) with 20m old state and flat quotes -> still runs active_15m_due!
    now_early_pm = datetime(2026, 12, 9, 10, 30, tzinfo=timezone.utc)
    cfg = SchedulerConfig(enabled=True)
    assert cfg.research_active_min == 15
    st_20m = _minimal_state(now_early_pm - timedelta(minutes=20))
    status = ResearchRuntimeStatus(last_benchmarks={"NQ=F": 21000.0, "ES=F": 6000.0, "^TNX": 4.20, "^VIX": 16.0})
    flat_live = LiveResponse(
        updatedAt=now_early_pm.isoformat(),
        updatedAtEt="12-09 05:30 ET",
        marketSession="PRE_MARKET",
        count=4,
        quotes=[
            QuoteItem(sym="NQ=F", price=21004.0, chg=0.02, tsUtc=now_early_pm.isoformat()),
            QuoteItem(sym="ES=F", price=6001.0, chg=0.02, tsUtc=now_early_pm.isoformat()),
            QuoteItem(sym="^TNX", price=4.20, chg=0.0, tsUtc=now_early_pm.isoformat()),
            QuoteItem(sym="^VIX", price=16.0, chg=0.0, tsUtc=now_early_pm.isoformat()),
        ],
    )
    empty_news = NewsResponse(updatedAt="2026-12-09 18:30 UTC+8", count=0, items=[])
    dec_early_flat = evaluate_research_due(st_20m, status, now_early_pm, cfg, live=flat_live, news=empty_news)
    assert dec_early_flat.should_run is True and dec_early_flat.reason == "active_15m_due"

    # Early pre-market with >=0.35% NQ futures delta also triggers active_15m_due
    moved_live = flat_live.model_copy(
        update={
            "quotes": [
                QuoteItem(sym="NQ=F", price=21120.0, chg=0.57, tsUtc=now_early_pm.isoformat()),
                *flat_live.quotes[1:],
            ]
        }
    )
    dec_early_move = evaluate_research_due(st_20m, status, now_early_pm, cfg, live=moved_live, news=empty_news)
    assert dec_early_move.should_run is True and dec_early_move.reason == "active_15m_due"

    # Late pre-market 08:45 ET (13:45 UTC) runs active 15m cadence unconditionally even if benchmarks are flat
    now_late_pm = datetime(2026, 12, 9, 13, 45, tzinfo=timezone.utc)
    st_late_20m = _minimal_state(now_late_pm - timedelta(minutes=20))
    dec_late_flat = evaluate_research_due(st_late_20m, status, now_late_pm, cfg, live=flat_live, news=empty_news)
    assert dec_late_flat.should_run is True and dec_late_flat.reason == "active_15m_due"

    # 2) Prefix cache ordering: static sections precede dynamic Section 1 timestamp across consecutive ticks
    from test_research import _make_test_bundle
    from src.research.state_machine import evaluate_governance_window

    t1 = datetime(2026, 12, 9, 15, 5, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 9, 15, 55, tzinfo=timezone.utc)
    b1 = _make_test_bundle(t1)
    b2 = _make_test_bundle(t2)
    for sym in ("SPY", "NVDA"):
        if sym in b2.market.series_map and b2.market.series_map[sym].quote is not None:
            q_old = b2.market.series_map[sym].quote
            b2.market.series_map[sym].quote = q_old.model_copy(update={"price": (q_old.price or 100.0) * 1.012, "chg": 1.45})
    d1 = evaluate_governance_window(t1, has_prev_state=True)
    d2 = evaluate_governance_window(t2, has_prev_state=True)
    prev_st = analyst.draft_to_state_response(analyst.build_deterministic_draft(b1, None, d1), b1, d1)

    ctx1 = analyst.build_research_context(b1, prev_st, d1)
    ctx2 = analyst.build_research_context(b2, prev_st, d2)

    assert ctx1.index("=== 7.") < ctx1.index("=== 1.")
    assert ctx1.index("=== 2.") < ctx1.index("=== 1.")
    assert "常规锁定刷新输出精简纪律" in ctx1

    common_len = 0
    for c_a, c_b in zip(ctx1, ctx2):
        if c_a != c_b:
            break
        common_len += 1
    assert common_len >= 1200, f"Expected >=1200 static prefix chars, got {common_len}"


def test_high_cost_toggles_default_fail_safe_off_until_explicit_opt_in(monkeypatch, tmp_path) -> None:
    """Unset Pro/Strong/Verifier env toggles default to fail-safe OFF; explicit opt-in re-enables them."""
    from src.research import run_research_cycle
    from src.research.state_machine import GovernanceDecision, evaluate_governance_window
    from test_research import _make_test_bundle

    for var in (
        "DEEPSEEK_MODEL",
        "DEEPSEEK_PRO_MODEL",
        "DEEPSEEK_USE_PRO_FOR_REBALANCE",
        "DESK_STRONG_MODEL_ON_SHARP_SHIFT",
        "DESK_ENABLE_RED_TEAM_VERIFIER",
        "DESK_ENABLE_VERIFIER",
    ):
        monkeypatch.delenv(var, raising=False)

    rebal_dec = GovernanceDecision(
        window="REBALANCE_WINDOW",
        market_session="AFTER_HOURS",
        allow_structural_rebalance=True,
        is_holiday=False,
        holiday_name=None,
        reason="rebalance",
        badge_suffix="盘后调仓",
    )
    intraday_dec = GovernanceDecision(
        window="INTRADAY_LOCK",
        market_session="INTRADAY",
        allow_structural_rebalance=False,
        is_holiday=False,
        holiday_name=None,
        reason="intraday",
        badge_suffix="盘中",
    )

    # 1) DeepSeek Pro on rebalance & sharp shift both default OFF
    assert [m for m, _ in analyst._resolve_deepseek_attempt_plan(rebal_dec, sharp_shift=True)] == [
        "deepseek-flash",
        "deepseek-flash",
    ]
    # 2) Gemini Strong on sharp shift defaults OFF (intraday non-rebalance stays on routine flash-lite)
    assert analyst._resolve_gemini_attempt_plan(intraday_dec, sharp_shift=True)[0][0] == "gemini-3.5-flash-lite"

    # 3) Direct run_red_team_verifier defaults OFF when env vars unset even if both provider keys exist
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-ds")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gm")
    now_utc = datetime(2026, 11, 27, 18, 40, tzinfo=timezone.utc)  # early-close REBALANCE_WINDOW
    bundle = _make_test_bundle(now_utc)
    dec0 = evaluate_governance_window(now_utc, has_prev_state=False)
    draft0 = analyst.build_deterministic_draft(bundle, None, dec0)
    prev_state = analyst.draft_to_state_response(draft0, bundle, dec0)
    state_path = tmp_path / "state.json"
    state_path.write_text(prev_state.model_dump_json(), encoding="utf-8")

    verifier_calls = {"n": 0}

    def _fake_verifier(*args, **kwargs):
        verifier_calls["n"] += 1
        return analyst._DraftRedTeamReview(
            verdict="PASS",
            summary="这是一条用于测试显式开启红队复核的冷审结论。",
            challenges=[],
        )

    monkeypatch.setattr(analyst, "_call_deepseek_sync", lambda *a, **kw: draft0)
    monkeypatch.setattr(analyst, "_call_gemini_verifier_sync", _fake_verifier)

    direct_default = asyncio.run(
        analyst.run_red_team_verifier(prev_state, bundle, rebal_dec, primary_engine="deepseek")
    )
    assert direct_default is None and verifier_calls["n"] == 0

    # 4) run_research_cycle in REBALANCE_WINDOW skips verifier by default when env unset
    res_default = asyncio.run(run_research_cycle(bundle, state_path=state_path, use_llm=True))
    assert verifier_calls["n"] == 0
    assert res_default.state.red_team_review is None
    assert res_default.state.red_team_status is not None
    assert res_default.state.red_team_status["status"] == "DISABLED_BY_CONFIG"

    # 5) Explicit opt-in via DESK_ENABLE_VERIFIER="on" or enable_verifier=True invokes verifier
    monkeypatch.setenv("DESK_ENABLE_VERIFIER", "on")
    res_env_on = asyncio.run(run_research_cycle(bundle, state_path=state_path, use_llm=True))
    assert verifier_calls["n"] == 1
    assert res_env_on.state.red_team_review is not None

    monkeypatch.delenv("DESK_ENABLE_VERIFIER", raising=False)
    res_explicit = asyncio.run(
        run_research_cycle(bundle, state_path=state_path, use_llm=True, enable_verifier=True)
    )
    assert verifier_calls["n"] == 2
    assert res_explicit.state.red_team_review is not None
