"""Regression tests covering all nine items (H1-L2) from the 2026-12-03 audit handoff."""

from __future__ import annotations

import asyncio
import json
import subprocess
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from src.config import (
    EARLY_CLOSE_DATES,
    MARKET_CALENDAR_VERIFIED_END,
    MARKET_CALENDAR_VERIFIED_START,
    PROJECT_ROOT,
    SymbolSpec,
    TZ_ET,
    get_calendar_coverage_info,
    get_market_close,
    get_market_session,
    get_research_window,
    is_date_within_verified_calendar,
)
from src.ingestion.fast_live import fetch_fast_live, parse_cnbc_live_quote
from src.ingestion.market_data import (
    SymbolSeries,
    _build_corr_matrix_with_samples,
    compute_aligned_pairwise_corr,
)
from src.ingestion.news_aggregator import RawWireItem
from src.ingestion.primary_sources import SecFilingSignal
from src.ingestion.session_rotation import MAX_ALIGNMENT_SPREAD, select_aligned_members
from src.models.schemas import (
    LiveResponse,
    MainlineItem,
    NewsResponse,
    QuoteItem,
    SessionPrint,
    SessionRotation,
    SessionTheme,
    StateResponse,
)
from src.pipeline import (
    RELEASE_MANIFEST_KEY,
    publish_to_cloudflare_kv,
    read_committed_kv_bundle,
)
from src.research.analyst import (
    _mainline_evidence,
    build_deterministic_draft,
    draft_to_state_response,
    text_matches_company,
)
from src.research.auditor import audit_and_repair_state
from src.research.quant_signals import _pairwise_return_corr, compute_atr_ruler
from src.research.state_machine import (
    evaluate_governance_window,
    evolve_state,
    load_previous_state,
)
from src.scheduler import _is_post_close_rebalance_due
from test_research import _make_test_bundle


# ---------------------------------------------------------------------------
# H1: Separate batch quote, partial rotation, and per-quote timestamps
# ---------------------------------------------------------------------------


def test_h1_legacy_live_cache_readable_and_date_only_quote_preserved() -> None:
    legacy_payload = {
        "updatedAt": "2026/12/03 15:05:05 UTC+8",
        "updatedAtEt": "12-03 02:05 ET",
        "marketSession": "OFF_HOURS",
        "count": 2,
        "quotes": [
            {
                "sym": "^GSPC",
                "name": "标普500",
                "price": 7401.26,
                "chg": -0.04,
                "ahPrice": None,
                "ahChg": None,
                "r5": 2.78,
                "r20": -2.22,
                "source": "cnbc_batch",
                "tsUtc": "2026-12-02",
            },
            {
                "sym": "BTC-USD",
                "name": "比特币",
                "price": 56821.0,
                "chg": -5.0,
                "ahPrice": None,
                "ahChg": None,
                "r5": 1.2,
                "r20": -10.5,
                "source": "cnbc_batch",
                "tsUtc": "2026-12-03T07:04:00Z",
            },
        ],
    }
    parsed = LiveResponse.model_validate(legacy_payload)
    assert parsed.batchUpdatedAt is None
    assert parsed.rotationUpdatedAt is None
    assert parsed.quotes[0].tsUtc == "2026-12-02"
    assert parsed.quotes[0].ahTsUtc is None

    # Validate current repo snapshots (if present) still deserialize cleanly under updated schemas.
    for fname, model_cls in (("live.json", LiveResponse), ("state.json", StateResponse), ("news.json", NewsResponse)):
        fp = PROJECT_ROOT / "data" / fname
        if fp.is_file():
            model_cls.model_validate_json(fp.read_text(encoding="utf-8"))

    # Date-only CNBC quote stays date-only (no fabricated time component).
    q = parse_cnbc_live_quote(
        {"symbol": "SPY", "code": 0, "last": "700.00", "change_pct": "+0.25%", "last_time": "2026-12-02"},
        "SPY",
        "标普500 ETF",
        "2026-12-03T11:30:00Z",
        is_premarket=False,
    )
    assert q is not None and q.tsUtc == "2026-12-02"


def test_h1_rotation_only_update_preserves_batch_timestamps(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.ingestion.fast_live as fast_live

    cached = LiveResponse(
        updatedAt="2026/12/03 19:00:00 UTC+8",
        updatedAtEt="12-03 06:00 ET",
        marketSession="PRE_MARKET",
        count=3,
        quotes=[
            QuoteItem(sym="SPY", name="标普500 ETF", price=700.0, chg=0.2, source="cnbc_batch", tsUtc="2026-12-02"),
            QuoteItem(sym="LITE", name="Lumentum", price=500.0, chg=1.0, source="cnbc_batch", tsUtc="2026-12-02"),
            QuoteItem(sym="NVDA", name="英伟达", price=150.0, chg=-0.5, source="cnbc_batch", tsUtc="2026-12-02"),
        ],
    )
    now = datetime(2026, 12, 3, 11, 20, 0, tzinfo=timezone.utc)  # 06:20 ET PRE_MARKET
    spy_p = SessionPrint(sym="SPY", price=703.0, change=0.43, trade_utc="2026-12-03T11:19:30Z")
    lite_p = SessionPrint(sym="LITE", price=520.0, change=4.0, trade_utc="2026-12-03T11:19:45Z")
    cohr_p = SessionPrint(sym="COHR", price=210.0, change=3.5, trade_utc="2026-12-03T11:19:50Z")
    rot = SessionRotation(
        session="PRE_MARKET",
        sampled_utc="2026-12-03T11:19:55Z",
        benchmark=spy_p,
        themes=[
            SessionTheme(name="光模块与高速互联", change=3.75, excess=3.32, outperformers=2, members=[lite_p, cohr_p])
        ],
        universe=19,
    )

    async def empty_list(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    async def none_gap(*args: Any, **kwargs: Any) -> None:
        return None

    async def fake_session_snapshot(*args: Any, **kwargs: Any) -> tuple[SessionRotation, dict[str, SessionPrint]]:
        return rot, {"SPY": spy_p, "LITE": lite_p, "COHR": cohr_p}

    monkeypatch.setattr(fast_live, "_fetch_cnbc_batch", empty_list)
    monkeypatch.setattr(fast_live, "_fetch_nasdaq_batch", empty_list)
    monkeypatch.setattr(fast_live, "_fetch_yahoo_batch", empty_list)
    monkeypatch.setattr(fast_live, "_fetch_yahoo_gap_symbol", none_gap)
    monkeypatch.setattr(fast_live, "fetch_session_snapshot", fake_session_snapshot)

    res = asyncio.run(fetch_fast_live(cached=cached, now_utc=now, timeout_sec=2.0))
    assert res.updatedAt == cached.updatedAt
    assert res.updatedAtEt == cached.updatedAtEt
    assert res.batchUpdatedAt == cached.updatedAt
    assert res.batchUpdatedAtEt == cached.updatedAtEt
    assert res.rotationUpdatedAt is not None and res.rotationUpdatedAt != res.batchUpdatedAt
    q_by_sym = {q.sym: q for q in res.quotes}
    assert q_by_sym["LITE"].ahPrice == 520.0
    assert q_by_sym["LITE"].ahTsUtc == "2026-12-03T11:19:45Z"
    assert q_by_sym["LITE"].tsUtc == "2026-12-02"
    assert q_by_sym["NVDA"].ahPrice is None
    assert q_by_sym["NVDA"].ahTsUtc is None
    assert q_by_sym["NVDA"].tsUtc == "2026-12-02"


# ---------------------------------------------------------------------------
# H2: Explicit unverifiable price ruler status across producer/schema/auditor
# ---------------------------------------------------------------------------


def test_h2_compute_atr_ruler_and_three_auditor_scenarios() -> None:
    # Producer never returns fake 105.0 / 95.0 constants when price is absent or non-positive.
    assert compute_atr_ruler(None) == (None, None)
    assert compute_atr_ruler(0.0) == (None, None)
    assert compute_atr_ruler(-5.0) == (None, None)

    now_utc = datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)
    dec = evaluate_governance_window(now_utc, has_prev_state=False)
    base_state = draft_to_state_response(build_deterministic_draft(bundle, None, dec), bundle, dec)
    anchor = base_state.mainlines[0].anchor_sym

    # Schema enforcement: missing accel/flip requires ruler_status='unverifiable', and unverifiable forbids numbers.
    with pytest.raises(ValidationError):
        MainlineItem.model_validate({**base_state.mainlines[0].model_dump(), "accel": None, "flip": None, "ruler_status": "anchored"})
    with pytest.raises(ValidationError):
        MainlineItem.model_validate({**base_state.mainlines[0].model_dump(), "accel": 105.0, "flip": 95.0, "ruler_status": "unverifiable"})
    unverifiable_item = MainlineItem.model_validate(
        {**base_state.mainlines[0].model_dump(), "accel": None, "flip": None, "ruler_status": "unverifiable"}
    )
    assert unverifiable_item.accel is None and unverifiable_item.flip is None

    # Scenario 3: Valid live quote -> Dim 4 passes and marks all anchored.
    repaired_ok, report_ok = audit_and_repair_state(base_state, bundle)
    dim4_ok = next(c for c in report_ok.checks if c.dim == "方向性价位标尺")
    assert dim4_ok.passed is True
    assert "锚定本轮实测现价" in dim4_ok.detail
    assert all(m.ruler_status == "anchored" and m.ruler_as_of for m in repaired_ok.mainlines)

    # Remove live quote for M1 anchor.
    bundle_no_px = _make_test_bundle(now_utc)
    missing_q = QuoteItem(sym=anchor, name=anchor, price=None, chg=None, source="unavailable", tsUtc="2026-12-03T15:00:00Z")
    bundle_no_px.market.series_map[anchor] = SymbolSeries(
        spec=bundle_no_px.market.series_map[anchor].spec, dates=[], closes=[], quote=missing_q
    )
    bundle_no_px.market.live.quotes = [
        missing_q if q.sym == anchor else q for q in bundle_no_px.market.live.quotes
    ]

    # Scenario 1: Missing quote AND no valid historical ruler -> explicit unverifiable, NO 105/95, Dim 4 fails.
    broken_m1 = base_state.mainlines[0].model_copy(
        update={"accel": None, "flip": None, "ruler_status": "unverifiable", "ruler_as_of": None, "ruler_source": ""}
    )
    state_no_old = base_state.model_copy(update={"mainlines": [broken_m1, *base_state.mainlines[1:]]})
    rep_s1, rpt_s1 = audit_and_repair_state(state_no_old, bundle_no_px, prev_state=None)
    m1_s1 = rep_s1.mainlines[0]
    dim4_s1 = next(c for c in rpt_s1.checks if c.dim == "方向性价位标尺")
    assert m1_s1.accel is None and m1_s1.flip is None
    assert m1_s1.ruler_status == "unverifiable"
    assert dim4_s1.passed is False
    assert "全部" not in dim4_s1.detail and "不可验证" in dim4_s1.detail

    # Scenario 2: Missing quote BUT valid historical ruler -> historical_unverified with original timestamp & source, Dim 4 fails.
    prev_m1 = base_state.mainlines[0].model_copy(
        update={
            "accel": 344.0,
            "flip": 326.0,
            "ruler_status": "anchored",
            "ruler_as_of": "2026-12-02T21:00:00Z",
            "ruler_source": "yahoo_v8 实测现价 335.00",
        }
    )
    prev_state = base_state.model_copy(update={"mainlines": [prev_m1, *base_state.mainlines[1:]]})
    rep_s2, rpt_s2 = audit_and_repair_state(state_no_old, bundle_no_px, prev_state=prev_state)
    m1_s2 = rep_s2.mainlines[0]
    dim4_s2 = next(c for c in rpt_s2.checks if c.dim == "方向性价位标尺")
    assert m1_s2.accel == 344.0 and m1_s2.flip == 326.0
    assert m1_s2.ruler_status == "historical_unverified"
    assert m1_s2.ruler_as_of == "2026-12-02T21:00:00Z"
    assert "yahoo_v8" in m1_s2.ruler_source
    assert dim4_s2.passed is False
    assert "全部" not in dim4_s2.detail and "历史标尺未按本轮现价验证" in dim4_s2.detail


# ---------------------------------------------------------------------------
# M1: Three-tier citation verification (syntax / traceability / claim support)
# ---------------------------------------------------------------------------


def test_m1_three_tier_citation_and_no_lowercase_ticker_false_positive() -> None:
    now_utc = datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)

    # Lowercase "net" in "89 million net new jobs" must NOT match Cloudflare ticker NET.
    unrelated_news = RawWireItem(
        event_id="cnbc-jobs-1",
        title="Global economy to add 89 million net new jobs by 2032 — but worker skills gap looms",
        summary="Global labor forecast highlights skills gap across industries.",
        tag="美股快讯",
        source="CNBC Economy",
        tier="L2_WIRE_EN",
        lang="en",
        pub_dt_utc=now_utc,
        pub_date_cn="2026-12-03 10:44 UTC+8",
        link="https://www.cnbc.com/2026/12/03/global-economy-jobs-skills-gap.html",
        score=60,
    )
    macro_rates_news = RawWireItem(
        event_id="cnbc-fed-1",
        title="Treasury yields jump as Fed signals higher-for-longer mortgage and inflation path",
        summary="10Y Treasury yields climbed after hawkish inflation commentary.",
        tag="宏观利率",
        source="CNBC Economy",
        tier="L2_WIRE_EN",
        lang="en",
        pub_dt_utc=now_utc,
        pub_date_cn="2026-12-03 11:00 UTC+8",
        link="https://www.cnbc.com/2026/12/03/treasury-yields-fed-inflation.html",
        score=80,
    )
    snow_filing = SecFilingSignal(
        sym="SNOW",
        company="Snowflake Inc.",
        cik="0001640147",
        form="8-K",
        filing_date="2026-12-02",
        accession_number="0001628280-26-076732",
        items="5.02",
        url="https://www.sec.gov/Archives/edgar/data/1640147/000162828026076732/0001628280-26-076732-index.htm",
        excerpt="Brian Robins notified Snowflake Inc. that he would step down as CFO.",
    )
    bundle.news.research_items = [unrelated_news, macro_rates_news, *bundle.news.research_items]
    bundle.primary.sec_filings = [snow_filing, *bundle.primary.sec_filings]

    assert text_matches_company(unrelated_news.title, {"SNOW", "NET", "NBIS", "CRWV"}) is False
    assert text_matches_company("Cloudflare ($NET) raises guidance on edge security demand", {"SNOW", "NET"}) is True

    # _mainline_evidence must NOT attach the unrelated "net new jobs" article to SNOW/NET.
    snow_ev = _mainline_evidence("SNOW", snow_filing.url, bundle, "SNOW:Snowflake, NET:Cloudflare, NBIS:Nebius")
    assert not any("89 million net new jobs" in e.text for e in snow_ev)

    dec = evaluate_governance_window(now_utc, has_prev_state=False)
    state = draft_to_state_response(build_deterministic_draft(bundle, None, dec), bundle, dec)

    # Prior-cycle carried URL (not present in current bundle)
    prior_url = "https://www.cnbc.com/2026/11/30/prior-cycle-article.html"
    prev_state = state.model_copy(
        update={"mainlines": [state.mainlines[0].model_copy(update={"source_url": prior_url}), *state.mainlines[1:]]}
    )

    # Construct 5 mainlines testing all citation tiers:
    # M1: same-domain unrelated article in current news (SNOW + jobs skills gap, no verified catalyst evidence)
    m1 = state.mainlines[0].model_copy(
        update={
            "anchor_sym": "SNOW" if bundle.market.get_quote("SNOW") else state.mainlines[0].anchor_sym,
            "title": "数据云财报与CFO变更跟踪",
            "chain": "数据云消费计费增长 | 传统软件预算迁移 | CFO变更带来治理噪音",
            "source_url": unrelated_news.link,
            "reasoning": None,
        }
    )
    # M2: prior-cycle carried URL
    m2 = state.mainlines[1].model_copy(update={"source_url": prior_url})
    # M3: generic quote page
    m3 = state.mainlines[2].model_copy(
        update={"source_url": f"https://finance.yahoo.com/quote/{state.mainlines[2].anchor_sym}"}
    )
    # M4: cross-sector macro evidence (rates/inflation news) -> retained as macro_inferred with inference_link
    m4 = state.mainlines[3].model_copy(
        update={
            "title": "高利率与美债收益率压制地产周期",
            "chain": "美债收益率上行与通胀粘性 | 30年按揭利率维持高位 | 压制建商估值",
            "source_url": macro_rates_news.link,
        }
    )
    # M5: current-cycle SEC filing with excerpt matching company
    m5_sym = "SNOW" if bundle.market.get_quote("SNOW") else bundle.primary.sec_filings[-1].sym
    m5_filing = snow_filing if m5_sym == "SNOW" else bundle.primary.sec_filings[-1]
    m5 = state.mainlines[4].model_copy(
        update={
            "anchor_sym": m5_sym,
            "stocks": f"{m5_sym}:{m5_sym}, QQQ:纳指100 ETF",
            "source_url": m5_filing.url,
        }
    )
    test_state = state.model_copy(update={"mainlines": [m1, m2, m3, m4, m5]})
    repaired, report = audit_and_repair_state(test_state, bundle, prev_state=prev_state)

    c1, c2, c3, c4, c5 = [m.citation_audit for m in repaired.mainlines]
    assert c1 is not None and c1.url_syntax_valid is True and c1.source_traceability == "current_cycle_verified"
    assert c1.claim_support == "unverified_relevance"  # Unrelated CNBC article cannot be marked catalyst-supported

    assert c2 is not None and c2.url_syntax_valid is True and c2.source_traceability == "prior_cycle_carried"
    assert c2.claim_support == "unverified_relevance"  # Prior-cycle URL cannot be marked current catalyst-supported

    assert c3 is not None and c3.url_syntax_valid is True and c3.source_traceability == "generic_quote_page"
    assert c3.claim_support == "market_reference_only"  # Generic quote page cannot prove company catalyst

    assert c4 is not None and c4.url_syntax_valid is True and c4.source_traceability == "current_cycle_verified"
    assert c4.claim_support == "macro_inferred" and bool(c4.inference_link)  # Macro evidence retained with inference bridge

    assert c5 is not None and c5.url_syntax_valid is True and c5.source_traceability == "current_cycle_verified"
    if m5_filing.excerpt:
        assert c5.claim_support == "company_catalyst_supported"

    dim5 = next(c for c in report.checks if "来源" in c.dim)
    assert "本轮可追溯" in dim5.detail and "正文支持论点" in dim5.detail


# ---------------------------------------------------------------------------
# M2: Separate stock identity from research thesis identity
# ---------------------------------------------------------------------------


def test_m2_lock_blocks_silent_thesis_swap_and_rebalance_versions_new_thesis() -> None:
    day1 = datetime(2026, 12, 1, 21, 40, tzinfo=timezone.utc)  # 16:40 ET
    b1 = _make_test_bundle(day1)
    cold_dec = evaluate_governance_window(day1, has_prev_state=False)
    draft1 = draft_to_state_response(build_deterministic_draft(b1, None, cold_dec), b1, cold_dec)

    orig_m1 = draft1.mainlines[0].model_copy(
        update={
            "anchor_sym": "NVDA",
            "title": "AI数据中心GPU资本开支与CoWoS算力扩张",
            "action": "顺势核心跟踪",
            "action_tone": "sage",
            "chain": "云厂商AI训练集群资本开支大幅上修 | HBM与CoWoS晶圆产能满载 | 算力供应链订单能见度延续 | 突破加速位主升",
            "plain": "云巨头资本开支指引上调印证GPU与HBM高景气。",
            "summary": "AI训练与推理算力订单维持满载，产业链毛利率扩张。",
            "stocks": "NVDA:英伟达, AVGO:博通, TSM:台积电",
        }
    )
    prev_state = evolve_state(
        draft1.model_copy(update={"mainlines": [orig_m1, *draft1.mainlines[1:]]}),
        None,
        cold_dec,
        day1,
        b1.market,
    )
    assert prev_state.mainlines[0].first_seen == "2026-12-01"
    assert prev_state.mainlines[0].thesis_version == 1
    assert prev_state.mainlines[0].thesis_id is not None

    # Next day INTRADAY_LOCK (locked window): same anchor NVDA, materially DIFFERENT catalyst & chain.
    day2_lock = datetime(2026, 12, 3, 15, 30, tzinfo=timezone.utc)  # 10:30 ET INTRADAY_LOCK
    b2 = _make_test_bundle(day2_lock)
    lock_dec = evaluate_governance_window(day2_lock, has_prev_state=True)
    assert lock_dec.allow_structural_rebalance is False

    swapped_m1 = orig_m1.model_copy(
        update={
            "title": "反垄断司法拆分诉讼与出口禁令危机回避",
            "action": "坚决规避",
            "action_tone": "terra",
            "score": 32,
            "chain": "司法部发起反垄断强制拆分诉讼 | 商务部全面收紧全球出口许可审查 | 法律合规赔偿与海外营收冻结触发估值重定价 | 跌破防守位坚决离场",
            "plain": "司法反垄断调查叠加出口禁令引发机构恐慌抛售。",
            "summary": "监管处罚与诉讼周期不确定性极高，短期回避接飞刀。",
            "watch_points": "盯紧司法听证裁决与禁令豁免条款。",
            "thesis_id": None,
        }
    )
    draft_swap = draft1.model_copy(update={"mainlines": [swapped_m1, *draft1.mainlines[1:]]})
    locked_after_swap = evolve_state(draft_swap, prev_state, lock_dec, day2_lock, b2.market)
    lm1 = locked_after_swap.mainlines[0]
    assert lm1.title == prev_state.mainlines[0].title
    assert lm1.chain == prev_state.mainlines[0].chain
    assert lm1.summary == prev_state.mainlines[0].summary
    assert lm1.thesis_id == prev_state.mainlines[0].thesis_id
    assert lm1.thesis_version == 1
    assert lm1.first_seen == "2026-12-01"
    assert "拦截同锚点新论点切换" in lm1.status

    # Normal update of SAME thesis (minor wording refinement) during lock window MUST be accepted cleanly.
    refined_m1 = orig_m1.model_copy(
        update={
            "title": "AI数据中心GPU资本开支与CoWoS算力主线",
            "score": prev_state.mainlines[0].score + 3,
            "chain": "云厂商AI训练集群资本开支维持上修 | HBM与CoWoS产能继续满载 | 算力供应链订单可见度巩固 | 观察放量突破",
            "plain": "最新财报继续印证云巨头资本开支扩张与HBM高景气。",
            "summary": "AI训练推理订单满载，台积电与博通同向印证算力景气。",
            "thesis_id": None,
        }
    )
    draft_refined = draft1.model_copy(update={"mainlines": [refined_m1, *draft1.mainlines[1:]]})
    locked_after_refine = evolve_state(draft_refined, prev_state, lock_dec, day2_lock, b2.market)
    rm1 = locked_after_refine.mainlines[0]
    assert rm1.chain == refined_m1.chain
    assert rm1.plain == refined_m1.plain
    assert rm1.thesis_id == prev_state.mainlines[0].thesis_id
    assert rm1.thesis_version == 1
    assert rm1.first_seen == "2026-12-01"

    # Rebalance window: same anchor with distinct thesis IS allowed, bumps version & effective date, does NOT inherit first_seen.
    day2_rebal = datetime(2026, 12, 3, 21, 40, tzinfo=timezone.utc)  # 16:40 ET REBALANCE_WINDOW
    rebal_dec = evaluate_governance_window(day2_rebal, has_prev_state=True)
    assert rebal_dec.allow_structural_rebalance is True
    rebalanced = evolve_state(draft_swap, prev_state, rebal_dec, day2_rebal, b2.market)
    nm1 = rebalanced.mainlines[0]
    assert nm1.anchor_sym == "NVDA"
    assert nm1.title == swapped_m1.title
    assert nm1.thesis_version == 2
    assert nm1.thesis_id != prev_state.mainlines[0].thesis_id
    assert nm1.thesis_effective_at == "2026-12-03"
    assert nm1.first_seen == "2026-12-03"
    assert any("v1(2026-12-01)" in h for h in nm1.thesis_history)


# ---------------------------------------------------------------------------
# M3: Single-period aligned returns exclude multi-day cumulative gaps
# ---------------------------------------------------------------------------


def test_m3_pairwise_corr_excludes_multi_day_gaps_and_preserves_weekends() -> None:
    # Build 14 consecutive US trading days spanning two normal weekends (Mon 2026-11-02 .. Thu 2026-11-19).
    trading_days: list[str] = []
    d = date(2026, 11, 2)
    while len(trading_days) < 14:
        if d.weekday() < 5:
            trading_days.append(d.isoformat())
        d += timedelta(days=1)

    # Normal sequence across weekends: 14 dates -> 13 valid single-period returns (weekends NOT dropped).
    closes_a = [100.0 * (1.01 ** i) * (1.02 if i % 2 else 0.99) for i in range(14)]
    closes_b = [50.0 * (1.01 ** i) * (1.02 if i % 2 else 0.99) for i in range(14)]
    sa = SymbolSeries(spec=SymbolSpec("AAA", "AAA", "equity_ai"), dates=list(trading_days), closes=list(closes_a))
    sb = SymbolSeries(spec=SymbolSpec("BBB", "BBB", "equity_ai"), dates=list(trading_days), closes=list(closes_b))

    corr_full, n_full = _pairwise_return_corr(sa, sb)
    assert n_full == 13
    assert corr_full == 1.0

    # Remove 2 intermediate trading days (e.g. indices 3 and 7) from series B:
    # Removing an interior day eliminates TWO single-period intervals (prev->missing and missing->next),
    # because (prev->next) is a 2-trading-day cumulative return and MUST be excluded!
    # 13 - 2*2 = 9 valid single-period returns (< 10 threshold for _pairwise_return_corr -> None!).
    keep_idx = [i for i in range(14) if i not in (3, 7)]
    sb_gapped = SymbolSeries(
        spec=sb.spec,
        dates=[trading_days[i] for i in keep_idx],
        closes=[closes_b[i] for i in keep_idx],
    )
    corr_gap, n_gap = _pairwise_return_corr(sa, sb_gapped)
    assert n_gap == 9
    assert corr_gap is None

    # Same alignment check through _build_corr_matrix_with_samples (min_samples=8):
    # Dropping 3 interior trading days leaves 13 - 6 = 7 valid single-period returns (< 8 -> matrix stays 0.0).
    keep_idx_3 = [i for i in range(14) if i not in (2, 6, 10)]
    spy_s = SymbolSeries(spec=SymbolSpec("SPY", "SPY", "etf"), dates=list(trading_days), closes=list(closes_a))
    qqq_s = SymbolSeries(
        spec=SymbolSpec("QQQ", "QQQ", "etf"),
        dates=[trading_days[i] for i in keep_idx_3],
        closes=[closes_b[i] for i in keep_idx_3],
    )
    mat, samples = _build_corr_matrix_with_samples({"SPY": spy_s, "QQQ": qqq_s})
    assert samples[0][1] == 7 and samples[1][0] == 7
    assert mat[0][1] == 0.0 and mat[1][0] == 0.0

    # Verify Thanksgiving holiday gap (Wed 2026-11-25 -> Fri 2026-11-27) is NOT falsely excluded.
    hol_days = [
        "2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20",
        "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-27",
        "2026-11-30", "2026-12-01",
    ]
    h_closes = [100.0 + i * 1.5 + (2.0 if i % 2 else -1.0) for i in range(len(hol_days))]
    sh1 = SymbolSeries(spec=SymbolSpec("SPY", "SPY", "etf"), dates=hol_days, closes=h_closes)
    sh2 = SymbolSeries(spec=SymbolSpec("QQQ", "QQQ", "etf"), dates=hol_days, closes=[x * 2 for x in h_closes])
    hc, hn = compute_aligned_pairwise_corr(sh1, sh2, window=20, min_samples=10)
    assert hn == 10 and hc == 1.0


# ---------------------------------------------------------------------------
# M4: Unified calendar source, verified bounds, and Python/Worker parity
# ---------------------------------------------------------------------------


def test_m4_unified_calendar_python_worker_parity_and_alignment_preserved() -> None:
    cov = get_calendar_coverage_info()
    assert cov["verified_start"] == "2026-01-01"
    assert cov["verified_end"] == "2028-12-31"
    assert date(2028, 7, 3) in EARLY_CLOSE_DATES
    assert is_date_within_verified_calendar(MARKET_CALENDAR_VERIFIED_START) is True
    assert is_date_within_verified_calendar(MARKET_CALENDAR_VERIFIED_END) is True
    assert is_date_within_verified_calendar(date(2025, 11, 28)) is False
    assert is_date_within_verified_calendar(date(2029, 11, 23)) is False
    assert get_market_close(date(2029, 11, 23)).hour == 16

    # Cross-runtime parity across DST summer, EST winter, early-close half-days, holiday, and out-of-coverage dates.
    test_instants = [
        "2026-07-15T12:00:00Z",  # EDT summer PRE_MARKET (08:00 EDT)
        "2026-07-15T18:00:00Z",  # EDT summer INTRADAY (14:00 EDT)
        "2026-07-15T20:35:00Z",  # EDT summer AFTER_HOURS + rebalance due (16:35 EDT)
        "2026-11-26T15:00:00Z",  # Thanksgiving HOLIDAY (10:00 EST)
        "2026-11-27T17:30:00Z",  # Early-close 12:30 EST INTRADAY
        "2026-11-27T18:05:00Z",  # Early-close 13:05 EST AFTER_HOURS
        "2026-11-27T18:35:00Z",  # Early-close 13:35 EST AFTER_HOURS + rebalance due
        "2026-11-27T22:05:00Z",  # Early-close 17:05 EST OFF_HOURS
        "2026-12-24T18:35:00Z",  # Christmas Eve early-close 13:35 EST rebalance due
        "2028-07-03T17:35:00Z",  # EDT early-close 13:35 EDT rebalance due
        "2029-11-23T18:35:00Z",  # Out-of-coverage date (unverified -> regular close 16:00 EST -> INTRADAY, not due)
        "2029-11-23T21:35:00Z",  # Out-of-coverage date 16:35 EST -> AFTER_HOURS, rebalance due
        "2025-11-28T18:35:00Z",  # Pre-coverage date (unverified -> regular close 16:00 EST -> INTRADAY)
    ]

    node_script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const root = process.argv[1];
const timestamps = JSON.parse(process.argv[2]);
let src = fs.readFileSync(path.join(root, 'worker/src/index.js'), 'utf8');
const cal = JSON.parse(fs.readFileSync(path.join(root, 'src/us_market_calendar.json'), 'utf8'));
src = src
  .replace(/^import INDEX_HTML from "\.\/spa_html\.js";\s*$/m, 'const INDEX_HTML = "";')
  .replace(/^import US_MARKET_CALENDAR from "\.\/calendar_data\.js";\s*$/m, `const US_MARKET_CALENDAR = ${JSON.stringify(cal)};`)
  .replace(/^export class /gm, 'class ')
  .replace('export default {', 'globalThis.worker = {');
const ctx = vm.createContext({ console, URL, Response, Request, Headers, Date, Intl, setTimeout, clearTimeout, AbortController, AbortSignal });
vm.runInContext(src, ctx);
const out = timestamps.map((iso) => {
  const dt = new Date(iso);
  const s = ctx.detectMarketSession(dt);
  const r = ctx.isPostCloseRebalanceDue({ history: [] }, dt);
  return { iso, session: s.marketSession, verified: s.calendarVerified, rebalanceDue: r.due };
});
console.log(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "-e", node_script, str(PROJECT_ROOT), json.dumps(test_instants)],
        capture_output=True,
        text=True,
        check=True,
    )
    worker_rows = json.loads(proc.stdout)
    assert len(worker_rows) == len(test_instants)

    for row in worker_rows:
        dt = datetime.fromisoformat(row["iso"].replace("Z", "+00:00"))
        py_session = get_market_session(dt)
        py_verified = is_date_within_verified_calendar(dt.astimezone(TZ_ET).date())
        py_due, _ = _is_post_close_rebalance_due(None, dt)
        assert row["session"] == py_session, f"Session mismatch at {row['iso']}: worker={row['session']} py={py_session}"
        assert row["verified"] == py_verified, f"Verified flag mismatch at {row['iso']}"
        assert row["rebalanceDue"] == py_due, f"Rebalance due mismatch at {row['iso']}: worker={row['rebalanceDue']} py={py_due}"
        if row["iso"] == "2028-07-03T17:35:00Z":
            assert get_research_window(dt) == "REBALANCE_WINDOW"

    # Verify session_rotation 10-minute alignment constraint remains intact.
    assert MAX_ALIGNMENT_SPREAD == timedelta(minutes=10)
    base = SessionPrint(sym="SPY", change=0.2, price=700.0, trade_utc="2026-12-03T10:22:00Z")
    near1 = SessionPrint(sym="CRWD", change=5.0, price=300.0, trade_utc="2026-12-03T10:21:00Z")
    near2 = SessionPrint(sym="PANW", change=4.0, price=200.0, trade_utc="2026-12-03T10:22:30Z")
    stale = SessionPrint(sym="ZS", change=6.0, price=180.0, trade_utc="2026-12-03T10:09:00Z")
    aligned = select_aligned_members(base, [near1, near2, stale], min_required=2)
    assert [p.sym for p in aligned] == ["CRWD", "PANW"]


# ---------------------------------------------------------------------------
# M5: Versioned KV publish with atomic commit pointer
# ---------------------------------------------------------------------------


def test_m5_partial_kv_failure_preserves_prior_committed_release(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.pipeline as pipeline

    t1 = datetime(2026, 12, 3, 14, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc)
    b1 = _make_test_bundle(t1)
    b2 = _make_test_bundle(t2)
    g1 = evaluate_governance_window(t1, has_prev_state=False)
    s1 = draft_to_state_response(build_deterministic_draft(b1, None, g1), b1, g1)
    s2 = s1.model_copy(
        update={
            "serverSyncedAt": "2026/12/03 23:00:00 UTC+8",
            "meta": s1.meta.model_copy(update={"headline": "V2_UNCOMMITTED_HEADLINE"}),
        }
    )

    kv_store: dict[str, bytes] = {}
    fail_key_suffix: str | None = None

    class StatefulMockKvClient:
        async def __aenter__(self) -> StatefulMockKvClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        async def put(self, url: str, content: bytes = b"", **kwargs: Any) -> httpx.Response:
            raw_key = url.rsplit("/", 1)[-1]
            if fail_key_suffix and raw_key.endswith(fail_key_suffix):
                return httpx.Response(503, text="simulated_kv_outage", request=httpx.Request("PUT", url))
            kv_store[raw_key] = content
            return httpx.Response(200, json={"success": True}, request=httpx.Request("PUT", url))

        async def get(self, url: str, **kwargs: Any) -> httpx.Response:
            raw_key = url.rsplit("/", 1)[-1]
            if raw_key not in kv_store:
                return httpx.Response(404, text="not found", request=httpx.Request("GET", url))
            return httpx.Response(200, content=kv_store[raw_key], request=httpx.Request("GET", url))

    monkeypatch.setattr(pipeline.httpx, "AsyncClient", lambda **kwargs: StatefulMockKvClient())

    # 1) Commit v1 completely
    rep1: dict[str, Any] = {}
    res1 = asyncio.run(
        publish_to_cloudflare_kv(
            state=s1,
            live=b1.live_response,
            news=b1.news_response,
            account_id="acct",
            api_token="tok",
            retry_delays=(0.01,),
            release_id="rel-v1",
            publish_report=rep1,
        )
    )
    assert res1 == {"state": True, "live": True, "news": True}
    assert rep1["committed"] is True and rep1["releaseId"] == "rel-v1"
    assert RELEASE_MANIFEST_KEY in kv_store

    # 2) Attempt v2 where `news` fails -> MUST abort before flipping `release_manifest`!
    fail_key_suffix = ":news"
    rep2: dict[str, Any] = {}
    with pytest.raises(RuntimeError, match="failed"):
        asyncio.run(
            publish_to_cloudflare_kv(
                state=s2,
                live=b2.live_response,
                news=b2.news_response,
                account_id="acct",
                api_token="tok",
                retry_delays=(0.01,),
                release_id="rel-v2",
                publish_report=rep2,
            )
        )
    assert rep2["committed"] is False
    assert rep2["channels"]["state"]["ok"] is True
    assert rep2["channels"]["news"]["ok"] is False

    # Reader MUST still receive the complete, coherent v1 release (NOT v2 state mixed with v1 news)!
    async def _read() -> dict[str, Any]:
        async with StatefulMockKvClient() as client:
            return await read_committed_kv_bundle(client, account_id="acct", api_token="tok", retry_delays=(0.01,))

    committed = asyncio.run(_read())
    assert committed["releaseId"] == "rel-v1"
    assert committed["state"]["meta"]["headline"] == s1.meta.headline
    assert committed["live"]["updatedAt"] == b1.live_response.updatedAt
    assert committed["news"]["updatedAt"] == b1.news_response.updatedAt


# ---------------------------------------------------------------------------
# L1 & L2: Runnable audit bundle layout + honest load_previous_state docstring
# ---------------------------------------------------------------------------


def test_l1_export_audit_bundle_contains_required_artifacts(tmp_path: Path) -> None:
    from scripts.export_audit_bundle import build_audit_bundle

    out_zip = tmp_path / "audit_test.zip"
    info = build_audit_bundle(out_zip, include_snapshots=1)
    assert info["has_spa_html_js"] is True
    assert info["has_calendar_data_js"] is True
    assert info["has_workflow_in_code"] is True

    with zipfile.ZipFile(out_zip) as zf:
        names = set(zf.namelist())
        assert "code/worker/src/spa_html.js" in names
        assert "code/worker/src/calendar_data.js" in names
        assert "code/.github/workflows/pipeline.yml" in names
        assert "code/src/us_market_calendar.json" in names


def test_l2_load_previous_state_docstring_and_paths(tmp_path: Path) -> None:
    doc = load_previous_state.__doc__ or ""
    assert "None" in doc and "ValueError" in doc
    assert "or corruption" not in doc.lower()

    # Path 1: missing file -> None
    assert load_previous_state(tmp_path / "does_not_exist.json") is None

    # Path 2: corrupt JSON -> raises ValueError (no cold-start downgrade)
    corrupt_json = tmp_path / "corrupt.json"
    corrupt_json.write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid previous research state"):
        load_previous_state(corrupt_json)

    # Path 3: syntactically valid JSON failing Pydantic schema -> raises ValueError
    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text('{"serverSyncedAt": "bad", "mainlines": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid previous research state"):
        load_previous_state(bad_schema)
