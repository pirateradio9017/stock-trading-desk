"""Regression tests for 2026-12-07 trading desk grounding & zero-delta cost-saving controls."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src.models.schemas import (
    AnalyticsData,
    LiveResponse,
    MetaInfo,
    NewsItem,
    NewsResponse,
    QuoteItem,
    SetupValuation,
    StateResponse,
)
from src.research.setups import _validate_setup_llm_copy_against_valuation
from src.scheduler import ResearchRuntimeStatus, SchedulerConfig, evaluate_research_due


def _minimal_state(synced_cn: str) -> StateResponse:
    return StateResponse(
        meta=MetaInfo(
            updated_at="2026-12-06 10:00 UTC+8",
            updated_at_short="12-06 10:00",
            badge="周末休市",
            headline="测试",
            plain_guide="测试",
            next_gate="周一开盘",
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
        serverSyncedAt=synced_cn,
    )


def test_setup_llm_copy_rejects_fabricated_pe_and_direction_inversion() -> None:
    """LLM setup copy must be rejected if P/E is fabricated (>25% off) or premium is called discount."""
    val_premium = SetupValuation(
        forward_pe=38.0,
        reference_forward_pe=28.0,
        forward_pe_discount_pct=-35.7,
        note="test",
    )
    ok_inv, reason_inv = _validate_setup_llm_copy_against_valuation("深度低估安全垫 (较中位折价20%)", val_premium)
    assert ok_inv is False
    assert "direction_inverted" in reason_inv

    ok_pe, reason_pe = _validate_setup_llm_copy_against_valuation("高景气龙头 (18.5x 远期PE)", val_premium)
    assert ok_pe is False
    assert "pe_mismatch" in reason_pe

    ok_good, _ = _validate_setup_llm_copy_against_valuation("高景气成长溢价 (37.5x 远期PE)", val_premium)
    assert ok_good is True

    val_missing_pe = SetupValuation(forward_pe=None, reference_forward_pe=None, forward_pe_discount_pct=None, note="test")
    ok_fab, reason_fab = _validate_setup_llm_copy_against_valuation("15.2x 远期PE 低估", val_missing_pe)
    assert ok_fab is False
    assert reason_fab == "fabricated_pe_when_missing"


def test_scheduler_skips_llm_on_flat_weekend_and_wakes_on_delta_or_heartbeat() -> None:
    """Flat weekend/night periods skip redundant LLM calls until benchmark moves, news lands, or 12h heartbeat."""
    # Sunday 2026-12-06 18:00 UTC (13:00 ET, OFF_HOURS weekend)
    now_utc = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)
    # Last sync 7 hours ago (> idle_360m = 6h, < quiet_max_age_min = 12h)
    synced_utc = now_utc - timedelta(hours=7)
    synced_cn = synced_utc.astimezone(timezone(timedelta(hours=8))).strftime("%Y/%m/%d %H:%M:%S UTC+8")
    state = _minimal_state(synced_cn)
    status = ResearchRuntimeStatus(
        last_benchmarks={"NQ=F": 21000.0, "ES=F": 6000.0, "^TNX": 4.20, "^VIX": 16.0, "GC=F": 2650.0, "BTC-USD": 95000.0}
    )
    ts_iso = now_utc.isoformat()
    now_cn_str = now_utc.astimezone(timezone(timedelta(hours=8))).strftime("%Y/%m/%d %H:%M:%S UTC+8")
    flat_live = LiveResponse(
        updatedAt=ts_iso,
        updatedAtEt="12-06 13:00 ET",
        marketSession="OFF_HOURS",
        count=6,
        quotes=[
            QuoteItem(sym="NQ=F", price=21010.0, chg=0.05, tsUtc=ts_iso),
            QuoteItem(sym="ES=F", price=6002.0, chg=0.03, tsUtc=ts_iso),
            QuoteItem(sym="^TNX", price=4.20, chg=0.0, tsUtc=ts_iso),
            QuoteItem(sym="^VIX", price=16.05, chg=0.3, tsUtc=ts_iso),
            QuoteItem(sym="GC=F", price=2652.0, chg=0.08, tsUtc=ts_iso),
            QuoteItem(sym="BTC-USD", price=95200.0, chg=0.21, tsUtc=ts_iso),
        ],
    )
    empty_news = NewsResponse(updatedAt=now_cn_str, count=0, items=[])
    cfg = SchedulerConfig(research_idle_min=360, research_quiet_max_age_min=720)

    # 1) Flat market + no new important news -> SKIP LLM
    dec_skip = evaluate_research_due(state, status, now_utc, cfg, live=flat_live, news=empty_news)
    assert dec_skip.should_run is False
    assert dec_skip.reason == "idle_no_material_delta"

    # 2) Material BTC move (>=1.2%) -> WAKE UP
    moved_live = flat_live.model_copy(
        update={
            "count": 2,
            "quotes": [
                QuoteItem(sym="NQ=F", price=21010.0, chg=0.05, tsUtc=ts_iso),
                QuoteItem(sym="BTC-USD", price=97000.0, chg=2.1, tsUtc=ts_iso),
            ],
        }
    )
    dec_move = evaluate_research_due(state, status, now_utc, cfg, live=moved_live, news=empty_news)
    assert dec_move.should_run is True
    assert dec_move.reason == "idle_360m_due"

    # 3) Important news arrives after last sync -> WAKE UP
    fresh_news_cn = (now_utc - timedelta(minutes=25)).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8")
    imp_news = NewsResponse(
        updatedAt=now_cn_str,
        count=1,
        items=[
            NewsItem(
                event_id="evt-test-1",
                title="美联储官员意外释放鹰派信号",
                pubDate=fresh_news_cn,
                source="华尔街见闻",
                tag="宏观利率",
                link="https://wallstreetcn.com/live/global",
                importance=2,
            )
        ],
    )
    dec_news = evaluate_research_due(state, status, now_utc, cfg, live=flat_live, news=imp_news)
    assert dec_news.should_run is True

    # 4) Exceeds 12h heartbeat even when completely flat -> WAKE UP
    old_sync_cn = (now_utc - timedelta(hours=13)).astimezone(timezone(timedelta(hours=8))).strftime("%Y/%m/%d %H:%M:%S UTC+8")
    dec_hb = evaluate_research_due(_minimal_state(old_sync_cn), status, now_utc, cfg, live=flat_live, news=empty_news)
    assert dec_hb.should_run is True
    assert dec_hb.reason == "idle_360m_due"
