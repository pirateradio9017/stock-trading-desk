"""Targeted regressions for DeepSeek fp-cache loop prevention, expired calendar pruning,
post-earnings blindbox release awareness, downside extended-hours risk preview, cross-desk labels,
M4/M5 score ordering consistency, and RRG-aligned candidate backfills.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from types import SimpleNamespace

from src.config import CORR_LABELS, SYMBOL_SPEC_MAP, TZ_ET
from src.ingestion import IngestionBundle
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.ingestion.primary_sources import (
    PrimarySignals,
    build_holiday_safe_calendar,
    filter_upcoming_calendar_events,
    is_calendar_event_expired,
)
from src.models.schemas import (
    CalendarEvent,
    CandidateItem,
    LinkageTrend,
    LiveResponse,
    MainlineItem,
    QuoteItem,
    ResearchSetup,
    SetupValuation,
)
from src.research import (
    _deduplicate_candidates_against_mainlines,
    _normalize_mainlines_rank_order,
    _sync_stance_with_setups,
)
from src.research.analyst import (
    _PREFIX_CACHE_SECTION_RANK,
    _llm_heartbeat_minutes,
    _save_llm_gate_record,
    build_research_context,
    should_reuse_prev_llm_synthesis,
)
from src.research.auditor import audit_and_repair_state
from src.research.rotation import RULE as ROTATION_RULE
from src.research.setups import (
    EARNINGS_BLINDBOX_CAP_REASON,
    _allocate_portfolio_positions,
    _setup,
    extract_earnings_blindbox_map,
)
from src.research.state_machine import evaluate_governance_window


def _make_series(sym: str, prices: list[float], *, quote: QuoteItem, dates: list[str] | None = None) -> SymbolSeries:
    n = len(prices)
    if dates is None:
        base = date(2026, 3, 19)
        dates = []
        d = base
        while len(dates) < n:
            if d.weekday() < 5:
                dates.append(d.isoformat())
            d -= timedelta(days=1)
        dates.reverse()
    spec = SYMBOL_SPEC_MAP.get(sym)
    if spec is None:
        from src.config import SymbolSpec

        spec = SymbolSpec(sym=sym, name=sym, category="equity_ai")
    return SymbolSeries(
        spec=spec,
        dates=dates,
        closes=prices,
        opens=[p * 0.995 for p in prices],
        highs=[p * 1.015 for p in prices],
        lows=[p * 0.985 for p in prices],
        volumes=[2_000_000.0] * n,
        adj_closes=prices,
        quote=quote,
        high_52w=max(prices) * 1.15,
    )


def _make_snapshot(
    series_map: dict[str, SymbolSeries],
    *,
    now_utc: datetime,
    market_session: str = "NIGHT_SESSION",
    valuations: dict[str, object] | None = None,
) -> MarketSnapshot:
    quotes = [ser.quote for ser in series_map.values() if ser.quote is not None]
    live = LiveResponse(
        updatedAt=now_utc.strftime("%Y-%m-%d %H:%M"),
        updatedAtEt=now_utc.astimezone(TZ_ET).strftime("%Y-%m-%d %H:%M ET"),
        updatedAtUtc=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        marketSession=market_session,
        quotes=quotes,
        count=len(quotes),
    )
    eye6 = [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)]
    return MarketSnapshot(
        fetched_at_utc=now_utc,
        live=live,
        series_map=series_map,
        spark_labels=[],
        symbol_sparks={},
        corr_labels=list(CORR_LABELS),
        corr_matrix=eye6,
        linkage_trend=LinkageTrend(dates=[], series=[]),
        rotation_assets=[],
        valuations=valuations or {},  # type: ignore[arg-type]
    )


def _make_setup(
    symbol: str,
    name: str,
    mainline: str,
    *,
    category: str = "leader",
    category_label: str = "领涨主攻",
    mainline_binding_status: str = "BOUND",
    position_pct: float = 0.0,
    conviction_score: int | None = 70,
    conviction_tier: str | None = "B",
    cap_reasons: list[str] | None = None,
    summary: str = "摘要",
    catalyst_note: str = "",
) -> ResearchSetup:
    return ResearchSetup(
        symbol=symbol,
        name=name,
        mainline=mainline,
        mainline_binding_status=mainline_binding_status,  # type: ignore[arg-type]
        category=category,  # type: ignore[arg-type]
        category_label=category_label,
        position_pct=position_pct,
        conviction_score=conviction_score,
        conviction_tier=conviction_tier,  # type: ignore[arg-type]
        cap_reasons=cap_reasons or [],
        summary=summary,
        valuation=SetupValuation(note="估值摘要"),
        source_url=f"https://finance.yahoo.com/quote/{symbol}/history/",
        evidence_status="available",
        scenario_note="测试场景",
        catalyst_note=catalyst_note,
    )


def _replace_bundle_quote(bundle: IngestionBundle, sym: str, new_q: QuoteItem) -> None:
    replaced = False
    for idx, q in enumerate(bundle.market.live.quotes):
        if q.sym == sym:
            bundle.market.live.quotes[idx] = new_q
            replaced = True
            break
    if not replaced:
        bundle.market.live.quotes.append(new_q)
    if sym in bundle.market.series_map:
        bundle.market.series_map[sym].quote = new_q
    if hasattr(bundle.market, "_quote_index"):
        bundle.market._quote_index[sym] = new_q


def test_prefix_cache_rank_places_static_sections_before_live_ticks() -> None:
    static_secs = ("4b", "7", "8", "10", "4c")
    dynamic_secs = ("6", "4", "5", "3", "3b", "4d", "9", "11", "2", "2b", "1", "0", "12")
    max_static = max(_PREFIX_CACHE_SECTION_RANK[s] for s in static_secs)
    min_dynamic = min(_PREFIX_CACHE_SECTION_RANK[s] for s in dynamic_secs)
    assert max_static < min_dynamic
    assert (
        _PREFIX_CACHE_SECTION_RANK["4b"]
        < _PREFIX_CACHE_SECTION_RANK["7"]
        < _PREFIX_CACHE_SECTION_RANK["8"]
        < _PREFIX_CACHE_SECTION_RANK["10"]
        < _PREFIX_CACHE_SECTION_RANK["4c"]
        < _PREFIX_CACHE_SECTION_RANK["6"]
        < _PREFIX_CACHE_SECTION_RANK["4"]
    )
    assert _PREFIX_CACHE_SECTION_RANK["3b"] < _PREFIX_CACHE_SECTION_RANK["4d"] < _PREFIX_CACHE_SECTION_RANK["9"]
    assert (
        _PREFIX_CACHE_SECTION_RANK["11"]
        < _PREFIX_CACHE_SECTION_RANK["2"]
        < _PREFIX_CACHE_SECTION_RANK["2b"]
        < _PREFIX_CACHE_SECTION_RANK["1"]
    )


def test_extended_hours_edge_triggered_fp_cache_prevents_infinite_loop(tmp_path: Path, monkeypatch) -> None:
    from test_llm_fingerprint_gate import (
        _make_calm_intraday_bundle,
        _seed_initial_cycle,
    )

    monkeypatch.delenv("DESK_LLM_HEARTBEAT_ACTIVE_MIN", raising=False)
    monkeypatch.delenv("DESK_LLM_HEARTBEAT_NIGHT_MIN", raising=False)
    assert _llm_heartbeat_minutes("INTRADAY") == 75
    assert _llm_heartbeat_minutes("NIGHT_SESSION") == 180

    # Night session t0 = 2026-12-09 22:00 ET = 2026-12-10 03:00 UTC
    t0 = datetime(2026, 12, 10, 3, 0, tzinfo=timezone.utc)
    _, res0, _ = _seed_initial_cycle(tmp_path, monkeypatch, t0)
    gate_path = tmp_path / "llm_synthesis_gate.json"
    prev_state = res0.state.model_copy(
        update={"meta": res0.state.meta.model_copy(update={"brief_session": "NIGHT_SESSION"})}
    )

    # Pick M1 anchor and set accel below extended-hours price (simulating PANW night 468.96 >= accel 468.00)
    target_ml = prev_state.mainlines[0]
    anchor = target_ml.anchor_sym
    bundle_t0 = _make_calm_intraday_bundle(t0)
    bundle_t0.market.live.marketSession = "NIGHT_SESSION"
    q_orig = bundle_t0.market.get_quote(anchor)
    assert q_orig is not None and q_orig.price is not None
    reg_px = float(q_orig.price)
    accel_px = round(reg_px * 1.01, 2)
    flip_px = round(reg_px * 0.94, 2)
    updated_mls = list(prev_state.mainlines)
    updated_mls[0] = target_ml.model_copy(update={"accel": accel_px, "flip": flip_px, "ruler_status": "anchored"})
    prev_state = prev_state.model_copy(update={"mainlines": updated_mls})

    # Seed gate record BEFORE crossing: prev anchor price is reg_px (< accel_px)
    q_before = q_orig.model_copy(
        update={"ahPrice": round(reg_px * 1.002, 2), "ahSession": "NIGHT_SESSION", "ahTsUtc": t0.strftime("%Y-%m-%dT%H:%M:%SZ")}
    )
    _replace_bundle_quote(bundle_t0, anchor, q_before)
    _save_llm_gate_record(
        bundle_t0,
        engine_mode="deepseek",
        model_used="deepseek-flash",
        portfolio_pct=20,
        setup_hints=None,
        mainlines=prev_state.mainlines,
        setups=prev_state.setups,
        gate_path=gate_path,
    )

    # Tick 1 (+15m): night price crosses above accel for the first time -> edge-triggered wakeup
    t1 = t0 + timedelta(minutes=15)
    dec1 = evaluate_governance_window(t1, has_prev_state=True)
    bundle_t1 = _make_calm_intraday_bundle(t1)
    bundle_t1.market.live.marketSession = "NIGHT_SESSION"
    crossed_px = round(accel_px * 1.003, 2)
    q_cross = q_orig.model_copy(
        update={"ahPrice": crossed_px, "ahSession": "NIGHT_SESSION", "ahTsUtc": t1.strftime("%Y-%m-%dT%H:%M:%SZ")}
    )
    _replace_bundle_quote(bundle_t1, anchor, q_cross)
    ok1, reason1 = should_reuse_prev_llm_synthesis(bundle_t1, prev_state, dec1, gate_path=gate_path)
    assert ok1 is False and reason1.startswith(f"anchor_accel_crossed:{anchor}")

    # Persist gate record after that real LLM call (now gate_record records anchor_prices[anchor] == crossed_px >= accel_px)
    _save_llm_gate_record(
        bundle_t1,
        engine_mode="deepseek",
        model_used="deepseek-flash",
        portfolio_pct=20,
        setup_hints=None,
        mainlines=prev_state.mainlines,
        setups=prev_state.setups,
        gate_path=gate_path,
    )
    saved_gate = json.loads(gate_path.read_text(encoding="utf-8"))
    assert abs(float(saved_gate["anchor_prices"][anchor]) - crossed_px) < 1e-4

    # Tick 2 (+15m): night price still above accel (+0.2% drift) -> MUST reuse fp-cache, NO infinite loop
    t2 = t1 + timedelta(minutes=15)
    dec2 = evaluate_governance_window(t2, has_prev_state=True)
    bundle_t2 = _make_calm_intraday_bundle(t2)
    bundle_t2.market.live.marketSession = "NIGHT_SESSION"
    still_above_px = round(crossed_px * 1.002, 2)
    q_still = q_orig.model_copy(
        update={"ahPrice": still_above_px, "ahSession": "NIGHT_SESSION", "ahTsUtc": t2.strftime("%Y-%m-%dT%H:%M:%SZ")}
    )
    _replace_bundle_quote(bundle_t2, anchor, q_still)
    ok2, reason2 = should_reuse_prev_llm_synthesis(bundle_t2, prev_state, dec2, gate_path=gate_path)
    assert ok2 is True and reason2.startswith("fp_cache_reuse:"), f"Unexpected cache bust: {ok2}, {reason2}"

    # Tick 3 (+15m): further +3.0% surge still wakes via (g0d) anchor_move
    t3 = t2 + timedelta(minutes=15)
    dec3 = evaluate_governance_window(t3, has_prev_state=True)
    bundle_t3 = _make_calm_intraday_bundle(t3)
    bundle_t3.market.live.marketSession = "NIGHT_SESSION"
    surge_px = round(crossed_px * 1.03, 2)
    q_surge = q_orig.model_copy(
        update={"ahPrice": surge_px, "ahSession": "NIGHT_SESSION", "ahTsUtc": t3.strftime("%Y-%m-%dT%H:%M:%SZ")}
    )
    _replace_bundle_quote(bundle_t3, anchor, q_surge)
    ok3, reason3 = should_reuse_prev_llm_synthesis(bundle_t3, prev_state, dec3, gate_path=gate_path)
    assert ok3 is False and reason3 == f"anchor_move:{anchor}"


def test_expired_same_day_calendar_events_are_pruned_at_night() -> None:
    # Thursday 2026-03-19 22:00 ET (EDT, UTC-4 -> 2026-03-20 02:00 UTC)
    now_utc = datetime(2026, 3, 19, 22, 0, tzinfo=TZ_ET).astimezone(timezone.utc)
    ev_expired_macro = CalendarEvent(
        day="2026-03-19",
        time="08:30 ET (20:30 UTC+8)",
        title="美国初请失业金人数",
        tag="官方宏观",
        tone="ochre",
        desc="周四 08:30 ET 已公布数据",
        source_url="https://www.dol.gov/",
    )
    ev_expired_amc = CalendarEvent(
        day="2026-03-19",
        time="盘后",
        title="财报发布：MU（美光科技）",
        tag="核心财报催化",
        tone="ochre",
        desc="周四盘后财报",
        source_url="https://www.nasdaq.com/",
    )
    ev_future_fri = CalendarEvent(
        day="2026-03-20",
        time="08:30 ET (20:30 UTC+8)",
        title="周五宏观数据发布",
        tag="官方宏观",
        tone="ochre",
        desc="次日待公布",
        source_url="https://www.bea.gov/",
    )

    assert is_calendar_event_expired(ev_expired_macro, now_utc) is True
    assert is_calendar_event_expired(ev_expired_amc, now_utc) is True
    assert is_calendar_event_expired(ev_future_fri, now_utc) is False

    filtered = filter_upcoming_calendar_events([ev_expired_macro, ev_expired_amc, ev_future_fri], now_utc)
    assert [e.title for e in filtered] == ["周五宏观数据发布"]

    cal = build_holiday_safe_calendar(
        now_utc,
        [],
        live_macro_events=[ev_expired_macro, ev_future_fri],
        earnings_events=[ev_expired_amc],
    )
    titles = [e.title for e in cal]
    assert "美国初请失业金人数" not in titles
    assert "财报发布：MU（美光科技）" not in titles
    assert "周五宏观数据发布" in titles


def test_post_earnings_night_clears_t0_blindbox_and_defensive_stance_label() -> None:
    # Thursday 2026-03-19 22:00 ET (6 hours after MU AMC earnings)
    now_night_utc = datetime(2026, 3, 19, 22, 0, tzinfo=TZ_ET).astimezone(timezone.utc)
    q_mu = QuoteItem(sym="MU", name="美光科技", price=110.0, chg=2.5, tsUtc=now_night_utc.strftime("%Y-%m-%dT%H:%M:%SZ"))
    mkt_night = _make_snapshot(
        {"MU": _make_series("MU", [100.0 + i * 0.4 for i in range(30)], quote=q_mu)},
        now_utc=now_night_utc,
        market_session="NIGHT_SESSION",
        valuations={
            "MU": SimpleNamespace(
                sym="MU",
                earnings_day="2026-03-19",
                earnings_session="",  # Missing session on valuation; calendar carries '盘后'
            )
        },
    )
    cal_mu_amc = [
        CalendarEvent(
            day="2026-03-19",
            time="盘后",
            title="财报发布：MU（美光科技）",
            tag="核心财报催化",
            tone="ochre",
            desc="美光盘后财报",
            source_url="https://www.nasdaq.com/",
        )
    ]
    # At 22:00 ET (>= 20:00 ET), MU AMC earnings already released -> NO T-0 blindbox
    bb_night = extract_earnings_blindbox_map(mkt_night, cal_mu_amc)
    assert "MU" not in bb_night

    # Earlier same day at 14:00 ET (before 16:00 close / 20:00 ET), MU AMC IS still in T-0 blindbox
    now_intraday_utc = datetime(2026, 3, 19, 14, 0, tzinfo=TZ_ET).astimezone(timezone.utc)
    mkt_intraday = _make_snapshot(
        {"MU": _make_series("MU", [100.0 + i * 0.4 for i in range(30)], quote=q_mu)},
        now_utc=now_intraday_utc,
        market_session="INTRADAY",
    )
    bb_intraday = extract_earnings_blindbox_map(mkt_intraday, cal_mu_amc)
    assert "MU" in bb_intraday and bb_intraday["MU"][0] == "T-0"

    # Pre-market earnings at 10:00 ET (>= 09:35 ET) is already released -> NO T-0 blindbox
    now_after_bmo_utc = datetime(2026, 3, 19, 10, 0, tzinfo=TZ_ET).astimezone(timezone.utc)
    mkt_bmo = _make_snapshot(
        {"MU": _make_series("MU", [100.0 + i * 0.4 for i in range(30)], quote=q_mu)},
        now_utc=now_after_bmo_utc,
        market_session="INTRADAY",
    )
    cal_mu_bmo = [cal_mu_amc[0].model_copy(update={"time": "盘前"})]
    assert "MU" not in extract_earnings_blindbox_map(mkt_bmo, cal_mu_bmo)

    # Stance consistency: when M1 anchor MU has active EARNINGS_BLINDBOX_CAP_REASON, stance must NOT label MU under 主线进攻盯盘
    from src.models.schemas import MetaInfo

    ml_mu = MainlineItem(
        id="M1",
        title="HBM存储周期",
        score=78,
        tone="sage",
        action_tone="ochre",
        status="财报前观望",
        action="0% 财报前观望",
        stocks="MU:美光科技, WDC:西部数据",
        anchor_sym="MU",
        flip=102.0,
        accel=115.0,
        spark=[102.0, 105.0, 108.0, 110.0],
        chain="①需求 | ②验证 | ③资金 | ④估值",
        plain="财报前等待落地。",
        summary="存储需求韧性。",
        watch_points="看财报指引。",
        source_url="https://www.sec.gov/",
        first_seen="2026-03-19",
    )
    st_mu = _make_setup(
        "MU",
        "美光科技",
        "M1",
        position_pct=0.0,
        conviction_score=58,
        conviction_tier="C",
        cap_reasons=[EARNINGS_BLINDBOX_CAP_REASON],
        summary="财报前封顶",
    )
    meta_raw = MetaInfo(
        updated_at="2026-03-19 22:00 UTC+8",
        updated_at_short="03-19 22:00",
        next_gate="次日盘前",
        badge="盘中",
        headline="测试",
        plain_guide="观望。",
        regime="震荡",
        stance="0% 仓位 · 主线进攻盯盘（M1 MU 破$115.00/守$102.00）",
        vix_val="18",
        vix_note="稳",
        tnx_val="4.2%",
        tnx_note="稳",
        btc_val="$90000",
        btc_note="稳",
        self_review="ok",
    )
    synced = _sync_stance_with_setups(
        meta_raw,
        [st_mu],
        mainlines=[ml_mu],
        engine_mode="deepseek",
        portfolio_pct=0,
    )
    assert "事件/防守观察" in synced.stance
    assert "主线进攻盯盘" not in synced.stance

    # Briefing Section 10 prunes expired events & Section 12 marks blindbox anchor under 事件/防守观察
    from src.models.schemas import AnalyticsData, StateResponse

    ev_expired = CalendarEvent(
        day="2026-03-19",
        time="08:30 ET (20:30 UTC+8)",
        title="周四已公布旧宏观数据",
        tag="官方宏观",
        tone="ochre",
        desc="已过发布时间",
        source_url="https://www.bea.gov/",
    )
    ev_upcoming = CalendarEvent(
        day="2026-03-20",
        time="08:30 ET (20:30 UTC+8)",
        title="周五待公布官方数据",
        tag="官方宏观",
        tone="ochre",
        desc="次日待公布",
        source_url="https://www.bea.gov/",
    )
    bundle_brief = IngestionBundle(
        fetched_at_utc=now_intraday_utc,
        market=mkt_intraday,
        news=SimpleNamespace(research_items=[], items=[], response=SimpleNamespace(count=0, items=[])),  # type: ignore[arg-type]
        primary=PrimarySignals(
            fetched_at_utc=now_intraday_utc,
            sec_filings=[],
            macro_proxies=[],
            calendar_events=[ev_expired, ev_upcoming, cal_mu_amc[0]],
        ),
    )
    prev_brief_state = StateResponse(
        serverSyncedAt="2026-03-19T18:00:00Z",
        meta=meta_raw,
        mainlines=[ml_mu],
        candidates=[],
        macro=[],
        linkage=[],
        history=[],
        calendar=[],
        setups=[st_mu],
        analytics=AnalyticsData(),
    )
    dec_locked = evaluate_governance_window(now_intraday_utc, has_prev_state=True)
    briefing_txt = build_research_context(bundle_brief, prev_brief_state, dec_locked)
    assert "周四已公布旧宏观数据" not in briefing_txt
    assert "周五待公布官方数据" in briefing_txt
    assert "0%事件/防守观察主线" in briefing_txt
    assert "0%观察主线进攻盯盘焦点" not in briefing_txt


def test_downside_extended_hours_risk_preview_and_cross_desk_observation_label() -> None:
    # Monday 2026-12-14 01:30 ET (NIGHT_SESSION, trade_date=2026-12-14)
    now_night_utc = datetime(2026, 12, 14, 6, 30, tzinfo=timezone.utc)
    # Regular close 100.0 (inside buy zone), night quote drops -2.8% to 97.2 (below buy zone, above stop)
    prices = [92.0 + i * 0.28 for i in range(29)] + [100.0]
    dates = []
    d = date(2026, 12, 11)
    while len(dates) < len(prices):
        if d.weekday() < 5:
            dates.append(d.isoformat())
        d -= timedelta(days=1)
    dates.reverse()

    q_asml = QuoteItem(
        sym="ASML",
        name="阿斯麦",
        price=100.0,
        chg=0.5,
        ahPrice=97.2,
        ahChg=-2.80,
        ahSession="NIGHT_SESSION",
        ahTradeDate="2026-12-14",
        ahTsUtc="2026-12-14T06:25:00Z",
        ahSource="yahoo_23h",
        source="yahoo_v8",
        tsUtc="2026-12-11T21:00:00Z",
    )
    ser_asml = _make_series("ASML", prices, quote=q_asml, dates=dates)
    mkt = _make_snapshot({"ASML": ser_asml}, now_utc=now_night_utc, market_session="NIGHT_SESSION")
    st_asml = _setup(ser_asml, "M1", mkt)

    assert st_asml.extended_price_risk_preview is not None
    preview = st_asml.extended_price_risk_preview
    assert preview["ext_gap_pct"] == -2.8
    assert preview["price"] == 97.2
    assert preview["session"] == "NIGHT_SESSION"
    assert st_asml.execution_status != "IN_ENTRY_ZONE"

    # Cross-desk observation_only bridge stock gets explicit 跨台观察 (0%·不占仓位) label & catalyst note
    obs_item = _make_setup(
        "GEV",
        "GE Vernova",
        "INDEPENDENT",
        mainline_binding_status="UNBOUND_STANDALONE",
        conviction_score=90,
        conviction_tier="A",
        position_pct=0.0,
        summary="电网设备高景气",
        catalyst_note="筛选台共振放量突破。",
    )
    allocated = _allocate_portfolio_positions(
        [obs_item],
        macro_budget_pct=40,
        llm_setup_hints={"GEV": {"observation_only": True, "role_label": "跨台共振"}},
    )
    assert len(allocated) == 1
    assert allocated[0].position_pct == 0.0
    assert allocated[0].position_label == "跨台观察 (0%·不占仓位)"
    assert "跨台观察" in allocated[0].catalyst_note


def test_m4_m5_score_order_consistency_and_candidate_rrg_alignment() -> None:
    def _ml(mid: str, sym: str, score: int) -> MainlineItem:
        return MainlineItem(
            id=mid,
            title=f"主线{mid}",
            score=score,
            tone="sage" if score >= 60 else "ochre",
            action_tone="ochre",
            status="跟踪",
            action="0% 观察",
            stocks=f"{sym}:{sym}, QQQ:纳指100",
            anchor_sym=sym,
            flip=90.0,
            accel=110.0,
            spark=[95.0, 96.0, 98.0, 100.0],
            chain="①a | ②b | ③c | ④d",
            plain="摘要",
            summary="补充",
            watch_points="观察",
            source_url="https://www.sec.gov/",
            first_seen="2026-03-19",
        )

    mls = [
        _ml("M1", "NVDA", 82),
        _ml("M2", "AVGO", 76),
        _ml("M3", "TSM", 70),
        _ml("M4", "PLTR", 46),
        _ml("M5", "PANW", 49),  # Inverted by 3 pts (< hysteresis 5) in locked window
    ]
    cands = [
        CandidateItem(
            id="C1",
            tier="watch",
            tier_label="继续观察",
            tone="ochre",
            name="网络安全替补",
            linked_to="M5",
            stocks="CRWD:CrowdStrike, FTNT:飞塔",
            r5=2.1,
            r20=5.4,
            plain="跟随观察",
            rule=ROTATION_RULE,
            first_seen="2026-03-19",
            history_log="2026-03-19 观察",
        )
    ]
    setups = [
        _make_setup("PLTR", "Palantir", "M4", summary="s"),
        _make_setup("PANW", "Palo Alto", "M5", summary="s"),
    ]

    norm_mls, norm_cands = _normalize_mainlines_rank_order(
        mls,
        cands,
        allow_structural_rebalance=False,
        hysteresis_margin=5,
        setups=setups,
    )
    assert [m.id for m in norm_mls] == ["M1", "M2", "M3", "M4", "M5"]
    assert norm_mls[3].anchor_sym == "PANW" and norm_mls[3].score == 49
    assert norm_mls[4].anchor_sym == "PLTR" and norm_mls[4].score == 46
    assert norm_cands[0].linked_to == "M4"
    setup_ml_by_sym = {s.symbol: s.mainline for s in setups}
    assert setup_ml_by_sym["PANW"] == "M4"
    assert setup_ml_by_sym["PLTR"] == "M5"

    # audit_and_repair_state also repairs M4/M5 score inversion and remaps candidate/setup bindings
    from src.models.schemas import AnalyticsData, MetaInfo, StateResponse

    now_utc = datetime(2026, 3, 19, 15, 0, tzinfo=TZ_ET).astimezone(timezone.utc)
    s_map = {}
    for sym in ("NVDA", "AVGO", "TSM", "PLTR", "PANW", "QQQ", "SPY", "CRWD", "FTNT"):
        q = QuoteItem(sym=sym, name=sym, price=100.0, chg=0.5, tsUtc=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"))
        s_map[sym] = _make_series(sym, [98.0 + i * 0.1 for i in range(30)], quote=q)
    mkt_aud = _make_snapshot(s_map, now_utc=now_utc, market_session="INTRADAY")
    bundle_aud = IngestionBundle(
        fetched_at_utc=now_utc,
        market=mkt_aud,
        news=SimpleNamespace(research_items=[], items=[], response=SimpleNamespace(count=0, items=[])),  # type: ignore[arg-type]
        primary=PrimarySignals(fetched_at_utc=now_utc, sec_filings=[], macro_proxies=[], calendar_events=[]),
    )
    raw_aud_state = StateResponse(
        serverSyncedAt="2026-03-19T19:00:00Z",
        meta=MetaInfo(
            updated_at="2026-03-19 22:00 UTC+8",
            updated_at_short="03-19 22:00",
            next_gate="次日盘前",
            badge="盘中",
            headline="测试",
            plain_guide="观望。",
            regime="震荡",
            stance="0% 仓位",
            vix_val="18",
            vix_note="稳",
            tnx_val="4.2%",
            tnx_note="稳",
            btc_val="$90000",
            btc_note="稳",
            self_review="ok",
        ),
        mainlines=mls,
        candidates=cands,
        macro=[],
        linkage=[],
        history=[],
        calendar=[],
        setups=[
            _make_setup("PLTR", "Palantir", "M4", summary="s"),
            _make_setup("PANW", "Palo Alto", "M5", summary="s"),
        ],
        analytics=AnalyticsData(),
    )
    repaired_aud_state, _ = audit_and_repair_state(raw_aud_state, bundle_aud)
    assert repaired_aud_state.mainlines[3].anchor_sym == "PANW"
    assert repaired_aud_state.mainlines[3].score >= repaired_aud_state.mainlines[4].score
    repaired_setup_ml = {s.symbol: s.mainline for s in repaired_aud_state.setups}
    assert repaired_setup_ml["PANW"] == "M4"
    assert repaired_setup_ml["PLTR"] == "M5"

    # RRG alignment in RULE and LLM-first candidate deduplication
    assert "RRG" in ROTATION_RULE
    llm_cands = [
        CandidateItem(
            id=f"C{i}",
            tier="watch",
            tier_label="继续观察",
            tone="ochre",
            name=f"LLM原生主题{i}",
            linked_to="独立观察",
            stocks=f"SYM{i}A:甲{i}, SYM{i}B:乙{i}",
            r5=1.5,
            r20=4.0,
            plain="LLM原生产业链",
            rule="LLM原规则",
            first_seen="2026-03-19",
            history_log="2026-03-19 跟踪",
        )
        for i in range(1, 5)
    ]
    quant_fallback = [
        CandidateItem(
            id=f"C{i}",
            tier="watch",
            tier_label="继续观察",
            tone="ochre",
            name=f"定量补位主题{i}",
            linked_to="独立观察",
            stocks=f"QNT{i}A:量{i}, QNT{i}B:化{i}",
            r5=1.0,
            r20=3.0,
            plain="定量补位",
            rule=ROTATION_RULE,
            first_seen="2026-03-19",
            history_log="2026-03-19 跟踪",
        )
        for i in range(1, 7)
    ]
    deduped = _deduplicate_candidates_against_mainlines(llm_cands, norm_mls, quant_fallback)
    assert len(deduped) == 6
    assert [c.name for c in deduped[:4]] == [f"LLM原生主题{i}" for i in range(1, 5)]
    assert [c.name for c in deduped[4:]] == ["定量补位主题1", "定量补位主题2"]
    assert all("RRG" in c.rule for c in deduped[4:])
