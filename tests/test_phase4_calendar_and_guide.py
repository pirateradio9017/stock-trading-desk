"""Phase 4 polish offline contract tests (Fail-First):
1. 7-day tracked earnings calendar via Nasdaq mock + timeout fallback + cache + auditor whitelist pass.
2. Dynamic M1-M5 mainline tag alignment for SEC filings and earnings (zero hardcoded M1/M4/M5 drift).
3. Deterministic meta.plain_guide holding-hallucination guard in _sync_stance_with_setups.
4. Frontend title v4.0 upgrade and byte-level sync with worker/src/spa_html.js.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.config import TZ_ET
from src.ingestion.primary_sources import (
    _PRIMARY_SIGNAL_CACHE,
    SecFilingSignal,
    build_holiday_safe_calendar,
    fetch_primary_signals,
)
from src.models.schemas import (
    CalendarEvent,
    MainlineItem,
    MetaInfo,
    ReferenceRiskGuide,
    ResearchSetup,
    SetupValuation,
)
from src.research import _sync_stance_with_setups, run_research_cycle
from src.research.analyst import SynthesisOutput, build_deterministic_draft, draft_to_state_response
from src.research.auditor import audit_and_repair_state
from src.research.state_machine import evaluate_governance_window
from tests.test_research import _make_test_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent


def _et(year: int, month: int, day: int, hour: int = 10, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=TZ_ET).astimezone(timezone.utc)


def _make_setup(sym: str, mainline: str, pct: float, *, tier: str = "A") -> ResearchSetup:
    return ResearchSetup(
        symbol=sym,
        name=sym,
        mainline=mainline,
        mainline_binding_status="UNBOUND_STANDALONE" if mainline == "INDEPENDENT" else "BOUND",
        mainline_title=mainline,
        category="leader" if pct > 0 else "dip",
        category_label="右侧主升" if pct > 0 else "回踩观察",
        summary="测试逻辑",
        valuation=SetupValuation(forward_pe=20.0, note="ok"),
        last_price=100.0,
        invalidation_price=95.0,
        target_price=115.0,
        reward_risk=3.0,
        source_url="https://finance.yahoo.com/quote/SPY/history/",
        evidence_status="available",
        scenario_note="ok",
        conviction_score=78 if pct > 0 else 55,
        conviction_tier=tier,  # type: ignore[arg-type]
        position_pct=pct,
        risk_guide=ReferenceRiskGuide(
            eligible=True,
            effective_risk_pct=0.45,
            risk_cap_notional_pct=15.0,
            suggested_notional_pct=pct,
            allocated_notional_pct=pct,
            stop_distance_pct=3.0,
            implied_risk_pct=round(pct * 0.03, 3),
            net_reward_risk=2.8,
            est_cost_bps=20.0,
        ),
    )


def _make_mainline(mid: str, anchor: str, stocks: str, title: str = "主线测试") -> MainlineItem:
    return MainlineItem(
        id=mid,  # type: ignore[arg-type]
        title=title,
        action="逢回踩关注",
        action_tone="sage",
        first_seen="2026-12-13",
        score=75,
        status="ok",
        chain="催化驱动 | 订单兑现 | 量价共振",
        stocks=stocks,
        anchor_sym=anchor,
        accel=110.0,
        flip=90.0,
        ruler_status="anchored",
        spark=[100.0] * 11,
        plain="测试主线解读",
        summary="测试主线摘要",
        watch_points="盯紧量价承接",
        source_url="https://www.sec.gov/edgar/searchedgar/companysearch",
    )


# ---------------------------------------------------------------------------
# Task 1a: 7-day tracked earnings collection, filtering, fallback, cache & audit
# ---------------------------------------------------------------------------


def test_phase4_upcoming_tracked_earnings_filters_maps_dedups_and_passes_auditor() -> None:
    from src.ingestion.primary_sources import _fetch_upcoming_tracked_earnings

    today_et = date(2026, 12, 13)  # Sunday; next 7 days include Mon 12-14 .. Fri 12-18 (trading days)
    requested_dates: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.nasdaq.com"
        assert request.url.path == "/api/calendar/earnings"
        d_param = request.url.params.get("date", "")
        requested_dates.append(d_param)
        if d_param == "2026-12-17":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "rows": [
                            {
                                "symbol": "MU",
                                "name": "Micron Technology, Inc.",
                                "time": "time-after-hours",
                                "epsForecast": "$1.82",
                                "fiscalQuarterEnding": "Nov/2026",
                            },
                            # Duplicate (day, sym) entry should be deduplicated
                            {
                                "symbol": "MU",
                                "name": "Micron Technology, Inc.",
                                "time": "time-after-hours",
                                "epsForecast": "$1.82",
                            },
                            # Pre-market tracked equity
                            {
                                "symbol": "LMT",
                                "name": "Lockheed Martin Corp.",
                                "time": "time-pre-market",
                                "epsForecast": "$6.50",
                            },
                            # Unspecified release time tracked equity
                            {
                                "symbol": "ORCL",
                                "name": "Oracle Corp.",
                                "time": "time-not-supplied",
                                "epsForecast": "$1.48",
                            },
                            # Untracked noise stock must be excluded
                            {
                                "symbol": "ZZZZ",
                                "name": "Noise Microcap Inc.",
                                "time": "time-after-hours",
                                "epsForecast": "$0.01",
                            },
                            # ETFs & indices must be excluded even if passed in tracked_syms
                            {
                                "symbol": "SPY",
                                "name": "SPDR S&P 500 ETF Trust",
                                "time": "time-pre-market",
                            },
                            {
                                "symbol": "TLT",
                                "name": "iShares 20+ Year Treasury Bond ETF",
                                "time": "time-after-hours",
                            },
                        ]
                    },
                    "status": {"rCode": 200},
                },
            )
        return httpx.Response(200, json={"data": {"rows": []}, "status": {"rCode": 200}})

    async def _run() -> list[CalendarEvent]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await _fetch_upcoming_tracked_earnings(
                client,
                today_et,
                {"MU", "LMT", "ORCL", "SPY", "TLT", "^GSPC"},
            )

    events = asyncio.run(_run())

    # Only trading days inside [2026-12-13, 2026-12-20] should be queried (Mon 12-14 .. Fri 12-18)
    assert sorted(requested_dates) == [
        "2026-12-14",
        "2026-12-15",
        "2026-12-16",
        "2026-12-17",
        "2026-12-18",
    ]

    # Exactly 3 tracked equities: MU, LMT, ORCL (no ZZZZ, no SPY, no TLT, no duplicate MU)
    assert len(events) == 3
    by_sym: dict[str, CalendarEvent] = {}
    for ev in events:
        for sym in ("MU", "LMT", "ORCL"):
            if sym in ev.title:
                by_sym[sym] = ev
    assert set(by_sym.keys()) == {"MU", "LMT", "ORCL"}

    mu_ev = by_sym["MU"]
    assert mu_ev.day == "2026-12-17"
    assert mu_ev.time == "盘后 (16:00–20:00 ET)"
    assert mu_ev.tone == "ochre"
    assert mu_ev.tag == "核心财报催化"
    assert mu_ev.source_url == "https://www.sec.gov/edgar/searchedgar/companysearch"

    assert by_sym["LMT"].time == "盘前 (04:00–09:30 ET)"
    assert "待定" in by_sym["ORCL"].time

    # Must mount into calendar and pass audit_and_repair_state whitelist cleanly
    now_utc = _et(2026, 12, 13, 8, 0)
    bundle = _make_test_bundle(now_utc)
    mounted_cal = build_holiday_safe_calendar(
        now_utc,
        bundle.primary.sec_filings,
        live_macro_events=[],
        earnings_events=events,
    )
    assert any(ev.day == "2026-12-17" and "MU" in ev.title for ev in mounted_cal)
    bundle.primary.calendar_events = mounted_cal

    gov = evaluate_governance_window(now_utc, has_prev_state=False)
    draft = build_deterministic_draft(bundle, None, gov)
    state = draft_to_state_response(draft, bundle, gov)
    audited, report = audit_and_repair_state(state, bundle, engine_mode="deepseek", model_used="mock")
    assert report.passed is True
    audited_mu = next(ev for ev in audited.calendar if ev.day == "2026-12-17" and "MU" in ev.title)
    assert audited_mu.url_audit_status == "verified"
    assert audited_mu.source_url == "https://www.sec.gov/edgar/searchedgar/companysearch"


def test_phase4_upcoming_earnings_graceful_fallback_on_timeout_and_error() -> None:
    from src.ingestion.primary_sources import _fetch_upcoming_tracked_earnings

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout", request=request)

    async def _run() -> list[CalendarEvent]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
            return await _fetch_upcoming_tracked_earnings(
                client,
                date(2026, 12, 14),
                {"MU", "NVDA"},
            )

    assert asyncio.run(_run()) == []


def test_phase4_fetch_primary_signals_caches_upcoming_earnings(monkeypatch: pytest.MonkeyPatch) -> None:
    now_utc = _et(2026, 12, 14, 10, 0)
    bundle = _make_test_bundle(now_utc)
    _PRIMARY_SIGNAL_CACHE.clear()

    mu_ev = CalendarEvent(
        day="2026-12-17",
        time="盘后 (16:00–20:00 ET)",
        title="财报发布：MU（美光科技）",
        tag="核心财报催化",
        tone="ochre",
        desc="Micron Technology (MU) 拟于 2026-12-17 盘后披露财报。",
        source_url="https://www.sec.gov/edgar/searchedgar/companysearch",
    )

    async def _fake_noop_list(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    async def _fake_noop_dict(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}

    async def _fake_fred(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        return {}, {}

    async def _fake_earnings(*args: Any, **kwargs: Any) -> list[CalendarEvent]:
        return [mu_ev]

    import src.ingestion.primary_sources as ps

    monkeypatch.setattr(ps, "_fetch_cik_submissions", _fake_noop_list)
    monkeypatch.setattr(ps, "_fetch_edgar_current_atom", _fake_noop_list)
    monkeypatch.setattr(ps, "_fetch_fred_metrics_with_history", _fake_fred)
    monkeypatch.setattr(ps, "_fetch_live_usd_macro_calendar", _fake_noop_list)
    monkeypatch.setattr(ps, "fetch_sec_quality_fundamentals", _fake_noop_dict)
    monkeypatch.setattr(ps, "_fetch_upcoming_tracked_earnings", _fake_earnings)

    res_full = asyncio.run(fetch_primary_signals(market=bundle.market, now_utc=now_utc, fast_event_mode=False))
    assert any(ev.day == "2026-12-17" and "MU" in ev.title for ev in res_full.calendar_events)
    assert "upcoming_earnings" in _PRIMARY_SIGNAL_CACHE
    assert len(_PRIMARY_SIGNAL_CACHE["upcoming_earnings"]) == 1

    # Fast event mode with warm cache reuses cached upcoming_earnings without refetching
    async def _fail_if_called(*args: Any, **kwargs: Any) -> list[CalendarEvent]:
        raise AssertionError("warm cache should not re-fetch upcoming earnings")

    monkeypatch.setattr(ps, "_fetch_upcoming_tracked_earnings", _fail_if_called)
    res_fast = asyncio.run(fetch_primary_signals(market=bundle.market, now_utc=now_utc, fast_event_mode=True))
    assert any(ev.day == "2026-12-17" and "MU" in ev.title for ev in res_fast.calendar_events)
    _PRIMARY_SIGNAL_CACHE.clear()


def test_phase4_upcoming_earnings_isolated_client_when_none_avoids_pool_contention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.ingestion.primary_sources as ps
    from src.config import HTTP_USER_AGENT
    from src.ingestion.primary_sources import _fetch_upcoming_tracked_earnings

    real_async_client = httpx.AsyncClient
    created_client_kwargs: list[dict[str, Any]] = []
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        if request.url.params.get("date") == "2026-12-17":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "rows": [
                            {
                                "symbol": "MU",
                                "name": "Micron Technology, Inc.",
                                "time": "time-after-hours",
                                "epsForecast": "$1.82",
                                "fiscalQuarterEnding": "Nov/2026",
                            }
                        ]
                    },
                    "status": {"rCode": 200},
                },
            )
        return httpx.Response(200, json={"data": {"rows": []}, "status": {"rCode": 200}})

    def _mock_async_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        created_client_kwargs.append(dict(kwargs))
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(ps.httpx, "AsyncClient", _mock_async_client)

    events = asyncio.run(_fetch_upcoming_tracked_earnings(None, date(2026, 12, 13), {"MU"}))
    assert len(created_client_kwargs) == 1
    limits = created_client_kwargs[0].get("limits")
    assert isinstance(limits, httpx.Limits)
    assert limits.max_connections == 8
    assert limits.max_keepalive_connections == 4
    assert created_client_kwargs[0].get("follow_redirects") is True

    assert len(seen_headers) == 5
    for hdr in seen_headers:
        lower_hdr = {k.lower(): v for k, v in hdr.items()}
        assert lower_hdr.get("user-agent") == HTTP_USER_AGENT
        assert lower_hdr.get("accept") == "application/json, text/plain, */*"
        assert "origin" not in lower_hdr
        assert "referer" not in lower_hdr

    assert len(events) == 1
    assert events[0].day == "2026-12-17"
    assert "MU" in events[0].title
    assert events[0].time == "盘后 (16:00–20:00 ET)"

    # Verify fetch_primary_signals passes None (never shared client) in both full & cold fast_event paths.
    monkeypatch.setattr(ps.httpx, "AsyncClient", real_async_client)
    now_utc = _et(2026, 12, 13, 10, 0)
    bundle = _make_test_bundle(now_utc)
    _PRIMARY_SIGNAL_CACHE.clear()

    captured_clients: list[Any] = []

    async def _fake_noop_list(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    async def _fake_noop_dict(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}

    async def _fake_fred(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        return {}, {}

    async def _capture_earnings(
        client_arg: httpx.AsyncClient | None,
        *args: Any,
        **kwargs: Any,
    ) -> list[CalendarEvent]:
        captured_clients.append(client_arg)
        return events

    monkeypatch.setattr(ps, "_fetch_cik_submissions", _fake_noop_list)
    monkeypatch.setattr(ps, "_fetch_edgar_current_atom", _fake_noop_list)
    monkeypatch.setattr(ps, "_fetch_fred_metrics_with_history", _fake_fred)
    monkeypatch.setattr(ps, "_fetch_live_usd_macro_calendar", _fake_noop_list)
    monkeypatch.setattr(ps, "fetch_sec_quality_fundamentals", _fake_noop_dict)
    monkeypatch.setattr(ps, "_fetch_upcoming_tracked_earnings", _capture_earnings)

    res_full = asyncio.run(fetch_primary_signals(market=bundle.market, now_utc=now_utc, fast_event_mode=False))
    assert any(ev.day == "2026-12-17" and "MU" in ev.title for ev in res_full.calendar_events)

    _PRIMARY_SIGNAL_CACHE.clear()
    res_fast_cold = asyncio.run(fetch_primary_signals(market=bundle.market, now_utc=now_utc, fast_event_mode=True))
    assert any(ev.day == "2026-12-17" and "MU" in ev.title for ev in res_fast_cold.calendar_events)

    assert captured_clients == [None, None]
    _PRIMARY_SIGNAL_CACHE.clear()


# ---------------------------------------------------------------------------
# Task 1b: Dynamic M1-M5 calendar tag alignment (eliminate hardcoded M1/M4/M5)
# ---------------------------------------------------------------------------


def test_phase4_sec_calendar_uses_generic_tag_and_aligns_dynamically_with_active_mainlines() -> None:
    from src.research import _align_calendar_tags_with_mainlines

    now_utc = _et(2026, 12, 14, 10, 0)
    coin_filing = SecFilingSignal(
        sym="COIN",
        company="Coinbase Global Inc.",
        cik="0001679788",
        form="8-K",
        filing_date="2026-12-14",
        accession_number="0001679788-26-000010",
        items="Item 8.01",
        url="https://www.sec.gov/Archives/edgar/data/1679788/000167978826000010/index.htm",
    )
    raw_cal = build_holiday_safe_calendar(now_utc, [coin_filing], live_macro_events=[])
    sec_ev = next(ev for ev in raw_cal if "COIN 8-K" in ev.title)
    # Must NOT hardcode "M4 一手公告核验" without mainline context
    assert sec_ev.tag == "SEC 一手公告核验"

    mu_earn = CalendarEvent(
        day="2026-12-17",
        time="盘后 (16:00–20:00 ET)",
        title="财报发布：MU（美光科技）",
        tag="核心财报催化",
        tone="ochre",
        desc="Micron Technology (MU) 盘后财报",
        source_url="https://www.sec.gov/edgar/searchedgar/companysearch",
    )
    lmt_sec = CalendarEvent(
        day="2026-12-15",
        time="开盘前后（研究待办）",
        title="SEC 披露跟踪：LMT 8-K（2026-12-14）",
        tag="SEC 一手公告核验",
        tone="sage",
        desc="Lockheed Martin (LMT) 8-K 披露",
        source_url="https://www.sec.gov/edgar/searchedgar/companysearch",
    )
    orcl_earn = CalendarEvent(
        day="2026-12-16",
        time="盘后 (16:00–20:00 ET)",
        title="财报发布：ORCL（甲骨文）",
        tag="核心财报催化",
        tone="ochre",
        desc="Oracle (ORCL) 盘后财报",
        source_url="https://www.sec.gov/edgar/searchedgar/companysearch",
    )
    unmatched_earn = CalendarEvent(
        day="2026-12-18",
        time="盘前 (04:00–09:30 ET)",
        title="财报发布：JPM（摩根大通）",
        tag="核心财报催化",
        tone="ochre",
        desc="JPMorgan Chase (JPM) 盘前财报",
        source_url="https://www.sec.gov/edgar/searchedgar/companysearch",
    )

    # Current cycle M1-M5: M2 is storage (MU), M3 is defense (LMT), M4 is software (CRM/NOW, NOT COIN!)
    mainlines = [
        _make_mainline("M1", "AVGO", "AVGO:博通, NVDA:英伟达"),
        _make_mainline("M2", "MU", "MU:美光科技, WDC:西部数据"),
        _make_mainline("M3", "LMT", "LMT:洛克希德·马丁, RTX:雷神技术"),
        _make_mainline("M4", "CRM", "CRM:Salesforce, NOW:ServiceNow"),
        _make_mainline("M5", "CEG", "CEG:核电, GEV:电网"),
    ]
    # ORCL binds to M4 via setups
    setups = [
        _make_setup("LMT", "M3", 4.0),
        _make_setup("ORCL", "M4", 0.0),
    ]

    aligned = _align_calendar_tags_with_mainlines(
        [sec_ev, mu_earn, lmt_sec, orcl_earn, unmatched_earn],
        mainlines,
        setups,
    )
    tags_by_title = {ev.title: ev.tag for ev in aligned}

    assert tags_by_title[mu_earn.title] == "M2 财报催化"
    assert tags_by_title[lmt_sec.title] == "M3 一手公告核验"
    assert tags_by_title[orcl_earn.title] == "M4 财报催化"
    # COIN & JPM are NOT in current M1-M5 -> must stay generic, never misassigned
    assert tags_by_title[sec_ev.title] == "SEC 一手公告核验"
    assert tags_by_title[unmatched_earn.title] == "核心财报催化"


def test_phase4_run_research_cycle_e2e_aligns_calendar_and_reconciles_plain_guide(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Entrypoint-only E2E proof via run_research_cycle with mocked LLM synthesis (zero real API calls)."""
    import src.research as research_mod

    now_utc = _et(2026, 12, 14, 11, 0)
    bundle = _make_test_bundle(now_utc)
    mu_ev = CalendarEvent(
        day="2026-12-17",
        time="盘后 (16:00–20:00 ET)",
        title="财报发布：MU（美光科技）",
        tag="核心财报催化",
        tone="ochre",
        desc="Micron Technology (MU) 拟于 2026-12-17 盘后披露财报。",
        source_url="https://www.sec.gov/edgar/searchedgar/companysearch",
    )
    bundle.primary.calendar_events = build_holiday_safe_calendar(
        now_utc,
        bundle.primary.sec_filings,
        live_macro_events=[],
        earnings_events=[mu_ev],
    )
    gov = evaluate_governance_window(now_utc, has_prev_state=False)
    det_draft = build_deterministic_draft(bundle, None, gov)
    det_state = draft_to_state_response(det_draft, bundle, gov)

    # Put MU in M2 stocks and inject the exact buggy plain_guide contradiction
    mls = list(det_state.mainlines)
    mls[1] = mls[1].model_copy(update={"stocks": f"MU:美光科技, {mls[1].stocks}"})
    buggy_state = det_state.model_copy(
        update={
            "mainlines": mls,
            "meta": det_state.meta.model_copy(
                update={
                    "plain_guide": "美债利率压制成长估值，仅TLT+META不足5%仓位，主线等待右侧放量突破。",
                    "stance": "5% 仓位 · 仅TLT+META轻仓",
                }
            ),
        }
    )

    fake_setups = [
        _make_setup("LMT", "M5", 4.0),
        _make_setup("TLT", "INDEPENDENT", 3.0),
        _make_setup("META", "M1", 1.0),
        _make_setup("AVGO", "M1", 0.0),
    ]

    async def _fake_synth(*args: Any, **kwargs: Any) -> SynthesisOutput:
        return SynthesisOutput(
            draft_state=buggy_state,
            engine_mode="deepseek",
            model_used="mock-offline",
            history_note=("Mock", "Mock", "Mock"),
            portfolio_pct=8,
        )

    monkeypatch.setattr(research_mod, "synthesize_research_state", _fake_synth)
    monkeypatch.setattr(research_mod, "build_setups", lambda *a, **kw: fake_setups)

    res = asyncio.run(
        run_research_cycle(
            bundle,
            state_path=tmp_path / "state.json",
            persist=False,
            use_llm=True,
            enable_verifier=False,
        )
    )
    assert res.audit.passed is True
    mu_cal = next(ev for ev in res.state.calendar if ev.day == "2026-12-17" and "MU" in ev.title)
    assert mu_cal.tag == "M2 财报催化"
    assert mu_cal.url_audit_status == "verified"
    assert "不足5%仓位" not in res.state.meta.plain_guide
    assert "当前仅配置 8% 仓位（LMT 4% + TLT 3% + META 1%）" in res.state.meta.plain_guide
    assert "主线等待右侧放量突破。" in res.state.meta.plain_guide


# ---------------------------------------------------------------------------
# Task 2: meta.plain_guide deterministic holding hallucination guard
# ---------------------------------------------------------------------------


def test_phase4_plain_guide_reconciles_v39_v40_contradiction_without_corrupting_context() -> None:
    from src.research import _reconcile_plain_guide_holdings

    setups = [
        _make_setup("LMT", "M3", 4.0),
        _make_setup("TLT", "INDEPENDENT", 3.0),
        _make_setup("META", "M1", 1.0),
        _make_setup("AVGO", "M1", 0.0),
        _make_setup("MU", "M2", 0.0),
    ]

    # Real production failure case: setups sum to 8% (LMT 4% + TLT 3% + META 1%),
    # while plain_guide residual clause says "仅TLT+META不足5%仓位"
    raw_guide = (
        "夜盘科技成长股跟随10Y美债上行承压，仅TLT+META不足5%仓位，进攻端继续盯紧AVGO与MU量价承接。"
    )
    fixed = _reconcile_plain_guide_holdings(raw_guide, setups)
    assert "不足5%仓位" not in fixed
    assert "当前仅配置 8% 仓位（LMT 4% + TLT 3% + META 1%）" in fixed
    # Surrounding market interpretation must remain verbatim
    assert fixed.startswith("夜盘科技成长股跟随10Y美债上行承压，")
    assert fixed.endswith("，进攻端继续盯紧AVGO与MU量价承接。")

    # Idempotency: already accurate guide is untouched
    assert _reconcile_plain_guide_holdings(fixed, setups) == fixed

    # 0% watch ticker falsely claimed as active holding gets repaired
    false_watch_guide = "盘面震荡加剧，目前重仓持有AVGO与MU，留意美债利率拐点。"
    fixed_watch = _reconcile_plain_guide_holdings(false_watch_guide, setups)
    assert "重仓持有AVGO" not in fixed_watch
    assert "当前仅配置 8% 仓位（LMT 4% + TLT 3% + META 1%）" in fixed_watch
    assert "留意美债利率拐点。" in fixed_watch

    # total_alloc == 0 repairs overstated holding clause to "当前 0% 空仓观望"
    zero_setups = [_make_setup("AVGO", "M1", 0.0), _make_setup("MU", "M2", 0.0)]
    zero_guide = "大盘跌破BBI支撑，维持12%仓位持有AVGO，耐心等待缩量止跌。"
    fixed_zero = _reconcile_plain_guide_holdings(zero_guide, zero_setups)
    assert "维持12%仓位" not in fixed_zero
    assert "当前 0% 空仓观望" in fixed_zero
    assert fixed_zero.startswith("大盘跌破BBI支撑，")
    assert fixed_zero.endswith("，耐心等待缩量止跌。")

    # Full _sync_stance_with_setups integration reconciles BOTH stance and plain_guide
    meta = MetaInfo(
        updated_at="12-13 21:00 ET",
        updated_at_short="12-13 21:00 ET",
        badge="周末复盘",
        headline="测试导语",
        plain_guide=raw_guide,
        next_gate="12-14 09:30 ET 开盘",
        regime="防御偏谨慎",
        stance="5% 仓位 · 仅TLT+META轻仓防御",
        vix_note="ok",
        tnx_note="ok",
        btc_note="ok",
        self_review="ok",
        market_brief="1) 测试一\n2) 测试二",
    )
    synced = _sync_stance_with_setups(meta, setups, engine_mode="deepseek", portfolio_pct=8)
    assert "8%" in synced.stance
    assert "LMT" in synced.stance
    assert "不足5%仓位" not in synced.plain_guide
    assert "当前仅配置 8% 仓位（LMT 4% + TLT 3% + META 1%）" in synced.plain_guide


# ---------------------------------------------------------------------------
# Task 3: Frontend title v4.0 + Worker SPA byte-level parity
# ---------------------------------------------------------------------------


def test_phase4_frontend_and_worker_spa_upgraded_to_v40_and_synced() -> None:
    frontend_html_path = REPO_ROOT / "frontend" / "index.html"
    worker_spa_path = REPO_ROOT / "worker" / "src" / "spa_html.js"

    html = frontend_html_path.read_text(encoding="utf-8")
    assert "<title>美股交易链观察 · v4.0 真金白银进化版</title>" in html
    assert "<title>美股交易链观察 · v3.9 真金白银进化版</title>" not in html

    expected_js = f"const INDEX_HTML = {json.dumps(html, ensure_ascii=False)};\nexport default INDEX_HTML;\n"
    actual_js = worker_spa_path.read_text(encoding="utf-8")
    assert actual_js == expected_js
    assert "v4.0 真金白银进化版" in actual_js
    assert ".stance-card" not in html and "buildHeroStanceHtml" not in html
    assert ".stance-card" not in actual_js and "buildHeroStanceHtml" not in actual_js


# ---------------------------------------------------------------------------
# v4.0.3: Yahoo earnings VPS fallback, UTC-midnight guard & stance dedup
# ---------------------------------------------------------------------------


def test_v403_yahoo_earnings_parser_handles_ssr_and_utc_midnight_guard() -> None:
    from src.ingestion.market_data import _parse_equity_valuation

    # 1) Escaped SvelteKit JSON with 16:00 ET (21:00 UTC) timestamp -> 2026-12-17 盘后
    mu_html = (
        '<script type="application/json">'
        r'{"body":"{\"calendarEvents\":{\"earnings\":{\"earningsDate\":[{\"raw\":1797541200,\"fmt\":\"2026-12-17\"}],\"isEarningsDateEstimate\":false}}}"}'
        "</script>"
        "<table><thead><tr><th>Metric</th><th>Current</th><th>9/30/2026</th></tr></thead>"
        "<tbody><tr><td>Forward P/E</td><td>14.5</td><td>16.0</td></tr></tbody></table>"
    )
    mu_val = _parse_equity_valuation(mu_html, "https://finance.yahoo.com/quote/MU/key-statistics/", date(2026, 12, 13))
    assert mu_val is not None
    assert mu_val.forward_pe == 14.5
    assert mu_val.earnings_day == "2026-12-17"
    assert mu_val.earnings_session == "盘后 (16:00–20:00 ET)"
    assert mu_val.is_earnings_estimate is False

    # 2) Pure UTC midnight timestamp (2026-12-17T00:00:00Z -> ts=1797465600, ts % 86400 == 0)
    # Must NOT shift backward to 2026-12-16 19:00 ET; session must be 待定; works even without Forward P/E table.
    utc_midnight_ts = int(datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc).timestamp())
    assert utc_midnight_ts % 86400 == 0
    midnight_html = (
        '{"earningsDate":[{"raw":'
        f"{utc_midnight_ts}"
        ',"fmt":"2026-12-17"}],"isEarningsDateEstimate":true}'
    )
    midnight_val = _parse_equity_valuation(
        midnight_html,
        "https://finance.yahoo.com/quote/LEN/key-statistics/",
        date(2026, 12, 13),
    )
    assert midnight_val is not None
    assert midnight_val.forward_pe is None
    assert midnight_val.earnings_day == "2026-12-17"
    assert midnight_val.earnings_session == "待定（以官方公告为准）"
    assert midnight_val.is_earnings_estimate is True

    # 3) Pre-market ET timestamp (07:30 ET -> 12:30 UTC in EST)
    pre_ts = int(datetime(2026, 12, 16, 7, 30, tzinfo=TZ_ET).astimezone(timezone.utc).timestamp())
    pre_html = f'{{"earningsTimestampStart":{pre_ts},"isEarningsDateEstimate":false}}'
    pre_val = _parse_equity_valuation(pre_html, "https://finance.yahoo.com/quote/LMT/key-statistics/", date(2026, 12, 13))
    assert pre_val is not None
    assert pre_val.earnings_day == "2026-12-16"
    assert pre_val.earnings_session == "盘前 (04:00–09:30 ET)"


def test_v403_yahoo_fallback_populates_calendar_and_m2_tag_when_nasdaq_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.ingestion.primary_sources as ps
    import src.research as research_mod
    from src.ingestion.market_data import EquityValuation

    now_utc = _et(2026, 12, 13, 10, 0)
    bundle = _make_test_bundle(now_utc)
    bundle.market.valuations["MU"] = EquityValuation(
        forward_pe=14.5,
        historical_forward_pe=(16.0,),
        source_url="https://finance.yahoo.com/quote/MU/key-statistics/",
        earnings_day="2026-12-17",
        earnings_session="盘后 (16:00–20:00 ET)",
        is_earnings_estimate=False,
    )
    bundle.market.valuations["LEN"] = EquityValuation(
        forward_pe=12.0,
        historical_forward_pe=(13.0,),
        source_url="https://finance.yahoo.com/quote/LEN/key-statistics/",
        earnings_day="2026-12-16",
        earnings_session="待定（以官方公告为准）",
        is_earnings_estimate=True,
    )
    # Out-of-window earnings (>7d) must be excluded
    bundle.market.valuations["NVDA"] = EquityValuation(
        forward_pe=30.0,
        historical_forward_pe=(32.0,),
        source_url="https://finance.yahoo.com/quote/NVDA/key-statistics/",
        earnings_day="2027-02-24",
        earnings_session="盘后 (16:00–20:00 ET)",
        is_earnings_estimate=True,
    )
    _PRIMARY_SIGNAL_CACHE.clear()

    async def _fake_noop_list(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    async def _fake_noop_dict(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}

    async def _fake_fred(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        return {}, {}

    monkeypatch.setattr(ps, "_fetch_cik_submissions", _fake_noop_list)
    monkeypatch.setattr(ps, "_fetch_edgar_current_atom", _fake_noop_list)
    monkeypatch.setattr(ps, "_fetch_fred_metrics_with_history", _fake_fred)
    monkeypatch.setattr(ps, "_fetch_live_usd_macro_calendar", _fake_noop_list)
    monkeypatch.setattr(ps, "fetch_sec_quality_fundamentals", _fake_noop_dict)
    # Simulate Akamai block on VPS: Nasdaq returns []
    monkeypatch.setattr(ps, "_fetch_upcoming_tracked_earnings", _fake_noop_list)

    primary = asyncio.run(fetch_primary_signals(market=bundle.market, now_utc=now_utc, fast_event_mode=False))
    mu_evs = [ev for ev in primary.calendar_events if ev.day == "2026-12-17" and "MU" in ev.title]
    len_evs = [ev for ev in primary.calendar_events if ev.day == "2026-12-16" and "LEN" in ev.title]
    assert len(mu_evs) == 1
    assert mu_evs[0].time == "盘后 (16:00–20:00 ET)"
    assert mu_evs[0].tag == "核心财报催化"
    assert len(len_evs) == 1
    assert "预计披露窗口，以公司官方公告为准" in len_evs[0].desc
    assert not any("NVDA" in ev.title for ev in primary.calendar_events)
    assert len(_PRIMARY_SIGNAL_CACHE.get("upcoming_earnings") or []) == 2

    # End-to-end research cycle mounts Yahoo-fallback MU earnings and aligns tag -> M2 财报催化
    bundle.primary = primary
    gov = evaluate_governance_window(now_utc, has_prev_state=False)
    det_draft = build_deterministic_draft(bundle, None, gov)
    det_state = draft_to_state_response(det_draft, bundle, gov)
    mls = list(det_state.mainlines)
    mls[1] = mls[1].model_copy(update={"stocks": f"MU:美光科技, {mls[1].stocks}"})
    patched_state = det_state.model_copy(update={"mainlines": mls})

    async def _fake_synth(*args: Any, **kwargs: Any) -> SynthesisOutput:
        return SynthesisOutput(
            draft_state=patched_state,
            engine_mode="deepseek",
            model_used="mock-offline",
            history_note=("Mock", "Mock", "Mock"),
            portfolio_pct=0,
        )

    monkeypatch.setattr(research_mod, "synthesize_research_state", _fake_synth)
    res = asyncio.run(
        run_research_cycle(
            bundle,
            state_path=tmp_path / "state.json",
            persist=False,
            use_llm=True,
            enable_verifier=False,
        )
    )
    assert res.audit.passed is True
    mu_cal = next(ev for ev in res.state.calendar if ev.day == "2026-12-17" and "MU" in ev.title)
    assert mu_cal.tag == "M2 财报催化"
    assert mu_cal.url_audit_status == "verified"
    _PRIMARY_SIGNAL_CACHE.clear()


def test_v403_sync_stance_deduplicates_leading_alloc_prefix_and_normalizes_zero_watch() -> None:
    setups = [
        _make_setup("TLT", "INDEPENDENT", 3.0),
        _make_setup("LMT", "M4", 4.0),
        _make_setup("META", "INDEPENDENT", 1.0),
        _make_setup("AVGO", "M1", 0.0),
    ]
    meta = MetaInfo(
        updated_at="12-13 21:00 ET",
        updated_at_short="12-13 21:00 ET",
        badge="周末复盘",
        headline="测试导语",
        plain_guide="当前仅配置 8% 仓位（LMT 4% + TLT 3% + META 1%），耐心盯盘。",
        next_gate="12-14 09:30 ET 开盘",
        regime="防御偏谨慎",
        stance="实际持仓8%：TLT 3% + LMT 4% + META 1% · M4(4%)/独立(4%)，防御对冲为骨架；M1–M3硬核半导体/光模块0%仓仅作进攻盯盘焦点",
        vix_note="ok",
        tnx_note="ok",
        btc_note="ok",
        self_review="ok",
        market_brief="1) 测试一\n2) 测试二",
    )
    synced = _sync_stance_with_setups(meta, setups, engine_mode="deepseek", portfolio_pct=8)
    assert synced.stance.startswith("8% 仓位 · TLT 3% + LMT 4% + META 1%")
    assert "8% 仓位 · 实际持仓8%" not in synced.stance
    assert "实际持仓8%" not in synced.stance
    assert "0%仓仅作" not in synced.stance
    assert "0% 仅作进攻盯盘焦点" in synced.stance

    # Idempotency check: passing already-prefixed or doubly-prefixed stance strips cleanly to a single prefix
    doubled = meta.model_copy(update={"stance": f"8% 仓位 · 实际持仓8%：{meta.stance}"})
    synced_twice = _sync_stance_with_setups(doubled, setups, engine_mode="deepseek", portfolio_pct=8)
    assert synced_twice.stance == synced.stance


# ---------------------------------------------------------------------------
# v4.0.5: Tactical ruler SSOT, MU per-side repair, zero false-positive & retirement gate
# ---------------------------------------------------------------------------


def test_v405_mu_tactical_ruler_per_side_repair_and_full_copy_gate_sync() -> None:
    from src.config import SYMBOL_SPEC_MAP
    from src.ingestion.market_data import QuoteItem, SymbolSeries
    from src.models.schemas import WatchGate
    from src.research.quant_signals import (
        SymbolQuantProfile,
        format_quant_briefing_lines,
        resolve_tactical_ruler,
        sync_directional_ruler_text,
        tactical_ruler_max_up_pct,
    )

    # 1) Direct SSOT per-side repair on live MU case
    # price=756.75, atr14=65.56, bbi=714.94, avwap_low60=694.59, poc_90d=929.64, recent 20d closes include 778.31
    mu_dates = [f"2026-09-{d:02d}" for d in range(1, 31)] + [f"2026-10-{d:02d}" for d in range(1, 31)] + [f"2026-11-{d:02d}" for d in range(1, 31)]
    # First 70 bars cluster around 929.64 with heavy volume so 90d POC sits near 929.64; last 20 bars peak at 778.31 & close at 756.75
    mu_closes = [929.64] * 70 + [742.0, 748.5, 755.0, 761.0, 768.5, 774.2, 778.31, 772.0, 766.5, 760.0, 752.0, 746.0, 749.5, 753.0, 758.0, 762.5, 764.0, 760.2, 758.1, 756.75]
    mu_highs = [940.0] * 70 + [c + 20.0 for c in mu_closes[70:]]
    mu_lows = [920.0] * 70 + [c - 20.0 for c in mu_closes[70:]]
    mu_opens = [929.0] * 70 + list(mu_closes[70:])
    mu_vols = [50_000_000.0] * 70 + [12_000_000.0] * 20

    now_utc = _et(2026, 12, 14, 11, 0)
    mu_quote = QuoteItem(
        sym="MU",
        name="美光科技",
        price=756.75,
        chg=1.25,
        r5=2.4,
        r20=-12.0,
        source="yahoo_v8",
        tsUtc=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    mu_series = SymbolSeries(
        spec=SYMBOL_SPEC_MAP["MU"],
        dates=mu_dates,
        closes=mu_closes,
        quote=mu_quote,
        high_52w=940.0,
        opens=mu_opens,
        highs=mu_highs,
        lows=mu_lows,
        volumes=mu_vols,
    )
    mu_profile = SymbolQuantProfile(
        sym="MU",
        atr14=65.56,
        atr_pct=round((65.56 / 756.75) * 100.0, 2),
        bbi=714.94,
        above_bbi=True,
        avwap_low60=694.59,
        poc_90d=929.64,
        overhead_supply_pct=62.0,
    )

    ca, cf, repaired = resolve_tactical_ruler(
        756.75,
        929.64,
        714.94,
        series=mu_series,
        quant_profile=mu_profile,
    )
    assert repaired is True
    assert cf == 714.94  # Valid BBI flip must NEVER be wiped out
    assert ca == 778.31  # Remote 929.64 repaired to near-term 20d high 778.31
    assert (ca - cf) / 756.75 <= 0.10

    # Verify tactical_ruler_max_up_pct & briefing remote POC warning tag
    assert abs(tactical_ruler_max_up_pct(65.56 / 756.75) - min(0.135, max(0.105, 1.40 * (65.56 / 756.75)))) < 1e-9

    # 2) sync_directional_ruler_text replaces trigger price while preserving factual 90d POC mention
    raw_copy = "突破929.64加仓，防守714.94；上方90日POC $929.64 仅作中期阻力参考"
    synced_copy = sync_directional_ruler_text(raw_copy, 929.64, 714.94, 778.31, 714.94)
    assert "突破778.31加仓" in synced_copy
    assert "突破929.64加仓" not in synced_copy
    assert "90日POC $929.64" in synced_copy
    assert "防守714.94" in synced_copy

    # 3) Full audit_and_repair_state + _sync_stance_with_setups clears stale 929.64 across stance/action/chain/watch_gates
    bundle = _make_test_bundle(now_utc)
    bundle.market.series_map["MU"] = mu_series
    bundle.market.live.quotes = [q for q in bundle.market.live.quotes if q.sym != "MU"] + [mu_quote]

    brief_lines = format_quant_briefing_lines(bundle.market, symbols=("MU",))
    mu_brief = next(line for line in brief_lines if line.strip().startswith("MU:"))
    assert "远端POC" in mu_brief and "[中期阻力·禁填accel]" in mu_brief

    gov = evaluate_governance_window(now_utc, has_prev_state=False)
    det_state = draft_to_state_response(build_deterministic_draft(bundle, None, gov), bundle, gov)
    mls = list(det_state.mainlines)
    mls[1] = mls[1].model_copy(
        update={
            "id": "M2",
            "anchor_sym": "MU",
            "stocks": "MU:美光科技, NVDA:英伟达",
            "accel": 929.64,
            "flip": 714.94,
            "ruler_status": "anchored",
            "action": "突破929.64加仓 · 守住714.94防守",
            "chain": "HBM需求高增 | 韩台存储共振 | 突破$929.64确认加速并防守$714.94",
            "watch_points": "盯紧突破929.64放量与守住714.94承接",
        }
    )
    stale_state = det_state.model_copy(
        update={
            "mainlines": mls,
            "meta": det_state.meta.model_copy(
                update={
                    "stance": "8% 仓位 · LMT 4% + TLT 3% + META 1% · 主线进攻盯盘（M1 NVDA 破$150.00/守$130.00 / M2 MU 破$929.64/守$714.94 / M3 TSM 破$200.00/守$180.00）",
                    "watch_gates": [
                        WatchGate(symbol="MU", op="hold_above", level=714.94),
                        WatchGate(symbol="MU", op="break_above", level=929.64),
                    ],
                }
            ),
        }
    )

    audited, report = audit_and_repair_state(stale_state, bundle, engine_mode="deepseek", model_used="mock")
    assert report.passed is True
    m2_audited = audited.mainlines[1]
    assert m2_audited.accel == 778.31
    assert m2_audited.flip == 714.94
    assert "929.64" not in m2_audited.action and "778.31" in m2_audited.action and "714.94" in m2_audited.action
    assert "929.64" not in m2_audited.chain and "778.31" in m2_audited.chain and "714.94" in m2_audited.chain

    mu_gates = [g for g in audited.meta.watch_gates if g.symbol == "MU"]
    assert all(abs(g.level - 929.64) > 1e-6 for g in audited.meta.watch_gates)
    assert any(g.op == "break_above" and g.level == 778.31 for g in mu_gates)
    assert any(g.op == "hold_above" and g.level == 714.94 for g in mu_gates)

    setups = [
        _make_setup("LMT", "M4", 4.0),
        _make_setup("TLT", "INDEPENDENT", 3.0),
        _make_setup("META", "M1", 1.0),
        _make_setup("MU", "M2", 0.0),
    ]
    synced_meta = _sync_stance_with_setups(
        audited.meta,
        setups,
        mainlines=audited.mainlines,
        engine_mode="deepseek",
        portfolio_pct=8,
    )
    assert "929.64" not in synced_meta.stance
    assert "M2 MU 破$778.31/守$714.94" in synced_meta.stance
    assert all(abs(g.level - 929.64) > 1e-6 for g in synced_meta.watch_gates)


def test_v405_tactical_ruler_zero_false_positives_on_avgo_and_cohr() -> None:
    from src.research.quant_signals import resolve_tactical_ruler

    avgo_a, avgo_f, avgo_rep = resolve_tactical_ruler(350.80, 357.51, 326.23)
    assert avgo_rep is False
    assert (avgo_a, avgo_f) == (357.51, 326.23)

    cohr_a, cohr_f, cohr_rep = resolve_tactical_ruler(255.83, 269.06, 239.34)
    assert cohr_rep is False
    assert (cohr_a, cohr_f) == (269.06, 239.34)


def test_v405_legacy_scattered_ruler_paths_retired_and_wired_to_ssot() -> None:
    for rel_path in (
        "src/research/analyst.py",
        "src/research/state_machine.py",
        "src/research/auditor.py",
    ):
        src_text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "* 1.45" not in src_text, f"Legacy '* 1.45' remains in {rel_path}"
        assert "* 0.55" not in src_text, f"Legacy '* 0.55' remains in {rel_path}"
        assert "a > price * 1.4" not in src_text, f"Legacy 'a > price * 1.4' remains in {rel_path}"
        assert "f < price * 0.6" not in src_text, f"Legacy 'f < price * 0.6' remains in {rel_path}"
        assert "resolve_tactical_ruler" in src_text, f"SSOT resolve_tactical_ruler not wired in {rel_path}"

    init_text = (REPO_ROOT / "src/research/__init__.py").read_text(encoding="utf-8")
    assert "def resolve_tactical_ruler(" not in init_text
    assert "def _sync_directional_ruler_text(" not in init_text
    assert "from src.research.quant_signals import" in init_text


# ---------------------------------------------------------------------------
# v4.0.6: Stance dropped ghost holdings, total drift & M1-M3 trigger price guard
# ---------------------------------------------------------------------------


def test_v406_stance_blocks_dropped_ghost_holdings_total_drift_and_guarantees_watch_triggers() -> None:
    from src.models.schemas import MainlineItem

    def _make_ml(ml_id: str, title: str, anchor: str, accel: float, flip: float) -> MainlineItem:
        return MainlineItem(
            id=ml_id,
            title=title,
            action=f"破${accel:.2f}加仓 / 守${flip:.2f}防守",
            action_tone="ochre",
            first_seen="2026-12-01",
            score=82,
            status="核心观察",
            chain=f"{anchor}核心主线链条",
            stocks=f"{anchor}:{title}",
            anchor_sym=anchor,
            accel=accel,
            flip=flip,
            ruler_status="anchored",
            spark=[flip, accel],
            plain=f"{anchor}处于观察区间，等突破确认。",
            summary=f"{anchor}为{ml_id}锚点标的。",
            watch_points=f"盯紧{anchor}破${accel:.2f}放量",
        )

    mainlines = [
        _make_ml("M1", "AI算力定制", "AVGO", 357.51, 326.23),
        _make_ml("M2", "AI存储HBM", "MU", 778.31, 714.94),
        _make_ml("M3", "光模块互联", "COHR", 269.06, 239.34),
    ]
    # Live 2026-12-14T04:18:22Z snapshot: LMT 4% + TLT 3% + META 1% = 8%; AVGO/MU/COHR = 0%; APP dropped from setups
    setups = [
        _make_setup("LMT", "M4", 4.0),
        _make_setup("TLT", "INDEPENDENT", 3.0),
        _make_setup("META", "INDEPENDENT", 1.0),
        _make_setup("AVGO", "M1", 0.0),
        _make_setup("MU", "M2", 0.0),
        _make_setup("COHR", "M3", 0.0),
    ]
    base_meta = MetaInfo(
        updated_at="12-14 04:18 UTC",
        updated_at_short="12-14 04:18 UTC",
        badge="盘前推演",
        headline="测试导语",
        plain_guide="当前仅配置 8% 仓位（LMT 4% + TLT 3% + META 1%），耐心盯盘。",
        next_gate="12-14 09:30 ET 开盘",
        regime="防御偏谨慎",
        stance="实际非零仅9%：TLT 3%、LMT 4%、APP 1%、META 1%；M1-M3半导体主线仍为0%观察盯盘焦点，不视为已建仓骨架。",
        vix_note="ok",
        tnx_note="ok",
        btc_note="ok",
        self_review="ok",
        market_brief="1) 测试一\n2) 测试二",
    )

    # 1) Live 04:18:22Z ghost holding (APP 1%) + total drift (9% vs 8%) + missing M1-M3 trigger prices
    synced = _sync_stance_with_setups(
        base_meta,
        setups,
        mainlines=mainlines,
        engine_mode="deepseek",
        portfolio_pct=8,
    )
    for forbidden in ("实际非零仅9%", "9%", "APP", "不视为已建仓骨架"):
        assert forbidden not in synced.stance, f"Unexpected stale fragment {forbidden!r} in {synced.stance!r}"
    for required in (
        "8%",
        "LMT 4%",
        "TLT 3%",
        "META 1%",
        "主线进攻盯盘（M1 AVGO 破$357.51/守$326.23 / M2 MU 破$778.31/守$714.94 / M3 COHR 破$269.06/守$239.34）",
    ):
        assert required in synced.stance, f"Missing {required!r} in {synced.stance!r}"

    # 2) Clean holdings (8%, no APP) but narrative-only M1-M3 copy lacking 破$/守$ triggers -> SSOT restores triggers
    no_trigger_meta = base_meta.model_copy(
        update={"stance": "实际非零仅8%：TLT 3%、LMT 4%、META 1%；M1-M3半导体主线仍为0%观察盯盘焦点，不视为已建仓骨架。"}
    )
    synced_no_trigger = _sync_stance_with_setups(
        no_trigger_meta,
        setups,
        mainlines=mainlines,
        engine_mode="deepseek",
        portfolio_pct=8,
    )
    assert "不视为已建仓骨架" not in synced_no_trigger.stance
    assert "主线进攻盯盘（M1 AVGO 破$357.51/守$326.23 / M2 MU 破$778.31/守$714.94 / M3 COHR 破$269.06/守$239.34）" in synced_no_trigger.stance

    # 3) Single-stock weight drift (LMT 5% + TLT 3% vs real LMT 4% + TLT 3%) -> SSOT overwrite
    drift_setups = [
        _make_setup("LMT", "M4", 4.0),
        _make_setup("TLT", "INDEPENDENT", 3.0),
        _make_setup("AVGO", "M1", 0.0),
    ]
    drift_meta = base_meta.model_copy(
        update={"stance": "当前非零7% · LMT 5% + TLT 3% · 主线进攻盯盘（M1 AVGO 破$357.51/守$326.23）"}
    )
    synced_drift = _sync_stance_with_setups(
        drift_meta,
        drift_setups,
        mainlines=mainlines,
        engine_mode="deepseek",
        portfolio_pct=7,
    )
    assert "LMT 5%" not in synced_drift.stance
    assert "7%" in synced_drift.stance and "LMT 4%" in synced_drift.stance and "TLT 3%" in synced_drift.stance

    # 4) 0% full-cash state with dropped ghost holding APP 1% -> SSOT overwrite (no total_alloc==0 blind spot)
    cash_setups = [
        _make_setup("AVGO", "M1", 0.0),
        _make_setup("MU", "M2", 0.0),
        _make_setup("COHR", "M3", 0.0),
    ]
    cash_ghost_meta = base_meta.model_copy(
        update={"stance": "0% 仓位 · APP 1% 轻仓试错 · M1 AVGO 破$357.51/守$326.23"}
    )
    synced_cash = _sync_stance_with_setups(
        cash_ghost_meta,
        cash_setups,
        mainlines=mainlines,
        engine_mode="deepseek",
        portfolio_pct=0,
    )
    assert "APP" not in synced_cash.stance
    assert "当前配置 0%（全现金观望）" in synced_cash.stance
    assert "主线进攻盯盘（M1 AVGO 破$357.51/守$326.23 / M2 MU 破$778.31/守$714.94 / M3 COHR 破$269.06/守$239.34）" in synced_cash.stance

    # 5) Verb-less leading prefixes with mainlines=None strip cleanly without SSOT overwrite or stripping ticker-led items
    for prefix in (
        "实际非零仅8%：",
        "当前非零8% · ",
        "非零持仓仅8%：",
        "仅配置8%：",
        "合计8%仓位：",
        "",
    ):
        verbless_meta = base_meta.model_copy(
            update={"stance": f"{prefix}TLT 3% + LMT 4% + META 1% · M4(4%)/独立(4%)"}
        )
        synced_verbless = _sync_stance_with_setups(
            verbless_meta,
            setups,
            mainlines=None,
            engine_mode="deepseek",
            portfolio_pct=8,
        )
        assert synced_verbless.stance == "8% 仓位 · TLT 3% + LMT 4% + META 1% · M4(4%)/独立(4%)", f"Failed for prefix {prefix!r}: {synced_verbless.stance!r}"

    # 6) Real holding misstated as 0% and system prompt echo ("禁误写为") both trigger SSOT overwrite; SSOT re-sync is idempotent
    zeroed_holding_meta = base_meta.model_copy(
        update={"stance": "8% 仓位 · LMT 0% + TLT 3% + META 1% · M1 AVGO 破$357.51/守$326.23"}
    )
    synced_zeroed = _sync_stance_with_setups(
        zeroed_holding_meta,
        setups,
        mainlines=mainlines,
        engine_mode="deepseek",
        portfolio_pct=8,
    )
    assert "LMT 0%" not in synced_zeroed.stance and "LMT 4%" in synced_zeroed.stance

    echo_meta = base_meta.model_copy(
        update={"stance": "8% 仓位 · LMT 4% + TLT 3% + META 1%（禁误写为9%）· M1 AVGO 破$357.51/守$326.23"}
    )
    synced_echo = _sync_stance_with_setups(
        echo_meta,
        setups,
        mainlines=mainlines,
        engine_mode="deepseek",
        portfolio_pct=8,
    )
    assert "禁误写为" not in synced_echo.stance
    assert "主线进攻盯盘（M1 AVGO 破$357.51/守$326.23 / M2 MU 破$778.31/守$714.94 / M3 COHR 破$269.06/守$239.34）" in synced_echo.stance

    resynced = _sync_stance_with_setups(
        synced,
        setups,
        mainlines=mainlines,
        engine_mode="deepseek",
        portfolio_pct=8,
    )
    assert resynced.stance == synced.stance


