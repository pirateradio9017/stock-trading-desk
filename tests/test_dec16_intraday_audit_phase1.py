"""Phase 1 regression tests for Dec 16 intraday audit fixes (data cleanroom & classification stop-bleed)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from src.config import SYMBOL_NAME_MAP, SymbolSpec
from src.ingestion import IngestionBundle, annotate_live_quote_freshness, classify_quote_freshness
from src.ingestion.fast_live import fetch_fast_live
from src.ingestion.market_data import EquityValuation, MarketSnapshot, SymbolSeries
from src.ingestion.news_aggregator import (
    ALL_NEWS_TAGS,
    US_MATERIAL_WAKE_TAGS,
    RawWireItem,
    _classify_tag,
    _classify_wire_tag,
    build_chinese_news_response,
    deduplicate_wire_items,
)
from src.ingestion.primary_sources import PrimarySignals, _translate_usd_macro_event
from src.models.schemas import (
    AnalyticsData,
    CalendarEvent,
    CandidateItem,
    HistoryEntry,
    LinkageStory,
    LinkageTrend,
    LiveResponse,
    MacroDimItem,
    MainlineItem,
    MetaInfo,
    NewsItem,
    NewsResponse,
    QuoteItem,
    StateResponse,
)
from src.research import load_scout_us_bridge
from src.research.analyst import (
    ResearchDraft,
    _DraftCandidate,
    _DraftHistoryNote,
    _DraftLinkage,
    _DraftMacroNote,
    _DraftMainline,
    _DraftMeta,
    _DraftSetupPick,
    _sanitize_draft_display_texts,
)
from src.research.auditor import (
    _TRUSTED_SOURCE_DOMAINS,
    _match_official_calendar_url,
    _sanitize_assumed_holding_phrasing,
    audit_and_repair_state,
)
from src.research.setups import _CORE_MUST_CONSIDER, _infer_mainline_for_symbol, _setup, build_setups
from src.scheduler import _is_breaking_wire_item


def _make_series(
    sym: str,
    name: str,
    category: str,
    *,
    region: str = "US",
    price: float = 100.0,
    prev_price: float = 98.0,
    n_days: int = 80,
    uptrend: bool = True,
    now_utc: datetime | None = None,
) -> SymbolSeries:
    ts_now = now_utc or datetime(2026, 12, 16, 18, 0, 0, tzinfo=timezone.utc)
    dates: list[str] = []
    closes: list[float] = []
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    volumes: list[float] = []
    base_day = ts_now.date() - timedelta(days=n_days + 40)
    cur = base_day
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += timedelta(days=1)
    # Force last bar to today's ET date
    dates[-1] = "2026-12-16"
    for idx in range(n_days):
        frac = idx / max(1, n_days - 1)
        if uptrend:
            px = round(price * (0.78 + 0.22 * frac), 2)
        else:
            px = round(price * (1.02 - 0.02 * frac), 2)
        if idx == n_days - 2:
            px = prev_price
        elif idx == n_days - 1:
            px = price
        closes.append(px)
        opens.append(round(px * 0.996, 2))
        highs.append(round(px * 1.008, 2))
        lows.append(round(px * 0.992, 2))
        volumes.append(5_000_000.0 + idx * 15_000.0)
    chg_pct = round((price / prev_price - 1.0) * 100.0, 2) if prev_price > 0 else 0.0
    r5 = round((price / closes[-6] - 1.0) * 100.0, 2)
    r20 = round((price / closes[-21] - 1.0) * 100.0, 2)
    q = QuoteItem(
        sym=sym,
        name=name,
        price=price,
        chg=chg_pct,
        r5=r5,
        r20=r20,
        source="yahoo_v8",
        tsUtc="2026-12-16T17:55:00Z",
    )
    return SymbolSeries(
        spec=SymbolSpec(sym, name, category, region=region),
        dates=dates,
        closes=closes,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=volumes,
        adj_closes=list(closes),
        quote=q,
        high_52w=round(max(highs) * 1.02, 2),
    )


def _make_market(
    series_list: list[SymbolSeries],
    *,
    valuations: dict[str, EquityValuation] | None = None,
    now_utc: datetime | None = None,
    market_session: str = "INTRADAY",
) -> MarketSnapshot:
    ts_now = now_utc or datetime(2026, 12, 16, 18, 0, 0, tzinfo=timezone.utc)
    smap = {s.spec.sym: s for s in series_list}
    if "SPY" not in smap:
        smap["SPY"] = _make_series("SPY", "标普500 ETF", "etf", price=600.0, prev_price=598.0, now_utc=ts_now)
    quotes = [s.quote for s in smap.values() if s.quote is not None]
    live = LiveResponse(
        updatedAt="2026/12/17 02:00:00 UTC+8",
        updatedAtEt="12-16 13:00 ET",
        marketSession=market_session,  # type: ignore[arg-type]
        count=len(quotes),
        quotes=quotes,
    )
    return MarketSnapshot(
        fetched_at_utc=ts_now,
        live=live,
        series_map=smap,
        spark_labels=[f"D{i}" for i in range(11)],
        symbol_sparks={sym: [100.0 + i * 0.5 for i in range(11)] for sym in smap},
        corr_labels=["SPY", "QQQ", "TLT", "GLD", "NVDA", "BTC"],
        corr_matrix=[[1.0 if i == j else 0.2 for j in range(6)] for i in range(6)],
        linkage_trend=LinkageTrend(labels=["D1", "D2", "D3", "D4", "D5"], series=[]),
        rotation_assets=[],
        valuations=valuations or {},
    )


# ---------------------------------------------------------------------------
# 1. /api/live zombie GC & APAC/EU closed freshness alignment
# ---------------------------------------------------------------------------


def test_fast_live_garbage_collects_zombie_symbols_outside_active_specs() -> None:
    now_utc = datetime(2026, 12, 16, 18, 0, 0, tzinfo=timezone.utc)  # Wed 13:00 ET INTRADAY
    zombies = ["GME", "ULCC", "ORKA", "XE", "NC", "IQMX"]
    cached_quotes = [
        QuoteItem(sym="NVDA", name="英伟达", price=135.0, chg=1.2, r5=3.0, r20=8.0, source="cnbc_batch", tsUtc="2026-12-16T17:58:00Z"),
        QuoteItem(sym="SPY", name="标普500 ETF", price=605.0, chg=0.5, r5=1.1, r20=2.5, source="cnbc_batch", tsUtc="2026-12-16T17:58:00Z"),
        *[
            QuoteItem(sym=z, name=z, price=12.5, chg=-1.0, source="yahoo_v8", tsUtc="2026-12-11T21:00:00Z")
            for z in zombies
        ],
    ]
    cached = LiveResponse(
        updatedAt="2026/12/17 01:58:00 UTC+8",
        updatedAtEt="12-16 12:58 ET",
        marketSession="INTRADAY",
        count=len(cached_quotes),
        quotes=cached_quotes,
    )

    async def fake_cnbc_batch(_client, syms, timeout_sec=4.5):
        return [
            {
                "symbol": sym,
                "code": 0,
                "curmktstatus": "REG_MKT",
                "last": "136.00" if sym == "NVDA" else "606.00",
                "change_pct": "+1.50%",
                "last_time": "2026-12-16T12:59:00.000-0500",
            }
            for sym in syms
            if sym in ("NVDA", "SPY")
        ]

    with (
        patch("src.ingestion.fast_live._fetch_cnbc_batch", side_effect=fake_cnbc_batch),
        patch("src.ingestion.fast_live._fetch_nasdaq_batch", return_value=[]),
        patch("src.ingestion.fast_live._fetch_yahoo_batch", return_value=[]),
        patch("src.ingestion.fast_live._fetch_yahoo_gap_symbol", return_value=None),
    ):
        live = asyncio.run(fetch_fast_live(cached=cached, now_utc=now_utc, timeout_sec=2.0))

    live_syms = {q.sym for q in live.quotes}
    for z in zombies:
        assert z not in live_syms, f"Zombie symbol {z} must be garbage-collected from /api/live"
    assert live.count == len(live.quotes)


def test_intraday_freshness_exempts_closed_apac_and_eu_symbols_but_keeps_us_strict() -> None:
    # Wed 2026-12-16 18:00 UTC = 13:00 ET (US INTRADAY; APAC closed ~10h ago, EU closed at 16:30 UTC)
    now_utc = datetime(2026, 12, 16, 18, 0, 0, tzinfo=timezone.utc)
    apac_close_ts = "2026-12-16T06:00:00Z"
    eu_close_ts = "2026-12-16T16:30:00Z"
    stale_us_ts = "2026-12-16T15:30:00Z"  # 2.5h stale during US INTRADAY

    quotes = [
        QuoteItem(sym="^N225", name="日经225", price=39200.0, chg=0.4, source="yahoo_v8", tsUtc=apac_close_ts),
        QuoteItem(sym="^KS11", name="韩国 KOSPI", price=2510.0, chg=0.8, source="yahoo_v8", tsUtc=apac_close_ts),
        QuoteItem(sym="^TWII", name="台湾加权", price=23100.0, chg=0.6, source="yahoo_v8", tsUtc=apac_close_ts),
        QuoteItem(sym="^HSI", name="恒生指数", price=20100.0, chg=-0.2, source="yahoo_v8", tsUtc=apac_close_ts),
        QuoteItem(sym="000001.SS", name="上证指数", price=3410.0, chg=0.1, source="yahoo_v8", tsUtc=apac_close_ts),
        QuoteItem(sym="2330.TW", name="台积电台股(TWD)", price=1080.0, chg=1.4, source="yahoo_v8", tsUtc=apac_close_ts),
        QuoteItem(sym="000660.KS", name="SK海力士(KRW)", price=185000.0, chg=2.1, source="yahoo_v8", tsUtc=apac_close_ts),
        QuoteItem(sym="ASML.AS", name="阿斯麦欧股(EUR)", price=710.0, chg=0.9, source="yahoo_v8", tsUtc=eu_close_ts),
        QuoteItem(sym="^GDAXI", name="德国 DAX", price=20400.0, chg=0.3, source="yahoo_v8", tsUtc=eu_close_ts),
        # US-listed equities (including ASML Nasdaq ADR) MUST remain strictly checked in US INTRADAY
        QuoteItem(sym="NVDA", name="英伟达", price=136.0, chg=1.0, source="yahoo_v8", tsUtc=stale_us_ts),
        QuoteItem(sym="ASML", name="阿斯麦", price=745.0, chg=0.7, source="yahoo_v8", tsUtc=stale_us_ts),
    ]
    live = LiveResponse(
        updatedAt="2026/12/17 02:00:00 UTC+8",
        updatedAtEt="12-16 13:00 ET",
        marketSession="INTRADAY",
        count=len(quotes),
        quotes=quotes,
    )
    annotated = annotate_live_quote_freshness(live, now_utc)
    by_sym = {q.sym: q for q in annotated.quotes}

    for closed_sym in ("^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "2330.TW", "000660.KS", "ASML.AS", "^GDAXI"):
        assert by_sym[closed_sym].isStale is False, f"{closed_sym} should not be stale when regional exchange is closed"
        assert by_sym[closed_sym].freshnessNote == "休市沿用收盘报价"

    assert by_sym["NVDA"].isStale is True
    assert by_sym["ASML"].isStale is True
    assert annotated.staleCount == 2

    # Date-only APAC quote from prior day during US INTRADAY should also be closed carryover
    is_fresh, _, reason = classify_quote_freshness(
        QuoteItem(sym="2330.TW", name="台积电台股", price=1080.0, chg=1.4, source="cnbc_batch", tsUtc="2026-12-16"),
        now_utc=now_utc,
        market_session="INTRADAY",
    )
    assert is_fresh is True
    assert reason == "休市沿用收盘报价"


# ---------------------------------------------------------------------------
# 2. Valuation peer-median misattribution sanitization & >40% jump guard
# ---------------------------------------------------------------------------


def test_valuation_sanitizes_peer_median_claim_and_auditor_cleans_chain() -> None:
    now_utc = datetime(2026, 12, 16, 18, 0, 0, tzinfo=timezone.utc)
    mu_series = _make_series("MU", "美光科技", "equity_ai", price=110.0, prev_price=106.0, now_utc=now_utc)
    val_mu = EquityValuation(
        forward_pe=18.0,
        historical_forward_pe=(25.0, 26.0, 24.5, 25.5, 24.0),
        source_url="https://finance.yahoo.com/quote/MU/key-statistics/",
    )
    market = _make_market([mu_series], valuations={"MU": val_mu}, now_utc=now_utc)
    setup = _setup(
        mu_series,
        "M1",
        market,
        llm_hint={
            "valuation_tag": "深度低估安全垫 (18.0x 远期PE / 对同业中位折价28%)",
            "catalyst_thesis": "估值较同业中位折半，HBM需求景气。",
        },
    )
    assert "同业中位" not in setup.valuation_tag
    assert "较近5期中位" in setup.valuation_tag
    assert "同业中位" not in setup.summary

    # Also test auditor cleaning mainlines[].chain & setups[].valuation_tag
    ml = MainlineItem(
        id="M1",
        score=82,
        title="存储与HBM景气",
        status="盘中领涨",
        action="顺势跟踪",
        action_tone="sage",
        chain="MU盘中走强至$110 | 亚太SK海力士跟涨 | AI服务器资本开支扩张 | 当前18x远期PE对同业中位折半形成安全垫",
        stocks="MU:存储核心, WDC:硬盘龙头",
        anchor_sym="MU",
        accel=118.0,
        flip=102.0,
        plain="存储主线延续强势。",
        summary="MU估值较同业中位折价明显。",
        watch_points="紧盯$102防守位。",
        source_url="https://finance.yahoo.com/quote/MU/key-statistics/",
        spark=[100.0 + i for i in range(11)],
        first_seen="2026-12-10",
    )
    dummy_mls = [
        ml,
        *[
            ml.model_copy(update={"id": f"M{i}", "score": 70 - i * 5})
            for i in range(2, 6)
        ],
    ]
    cands = [
        CandidateItem(
            id=f"C{i}",
            tier="watch",
            tier_label="强化跟踪",
            tone="ochre",
            name=f"候补{i}",
            linked_to="M1",
            stocks="SPY:标普500 ETF, MU:美光科技",
            r5=1.0,
            r20=2.0,
            plain="观察承接。",
            rule="突破确认。",
            first_seen="2026-12-10",
            history_log="纳入跟踪",
        )
        for i in range(1, 7)
    ]
    macro = [
        MacroDimItem(
            chain_id=cid,
            title=cid,
            state="中性",
            wind="中性",
            score=55,
            feature="f",
            concern="c",
            plain="p",
            m1_label="m1",
            m1_val="1",
            m1_date="2026-12-16",
            m1_sub="s",
            m2_label="m2",
            m2_val="2",
            m2_date="2026-12-16",
            m2_sub="s",
            source_url="https://fred.stlouisfed.org/",
        )
        for cid in ("rate", "credit", "sentiment", "compute", "semi_demand")
    ]
    state = StateResponse(
        meta=MetaInfo(
            updated_at="12-16 13:00 ET",
            updated_at_short="12-16 13:00 ET",
            badge="盘中",
            headline="存储主线盘中走强",
            plain_guide="关注存储主线。",
            next_gate="16:00 ET 收盘",
        ),
        mainlines=dummy_mls,
        candidates=cands,
        linkage=[
            LinkageStory(pair=f"A/B{i}", corr="0.5", why="w", signal="s", tone="sage")
            for i in range(4)
        ],
        macro=macro,
        calendar=[
            CalendarEvent(
                day="2026-12-17",
                time="08:30 ET",
                title="美国零售销售环比",
                tag="消费韧性",
                tone="terra",
                desc="Retail Sales m/m",
                source_url="https://www.bea.gov/news/schedule",
            )
        ],
        history=[
            HistoryEntry(time="2026-12-16 23:00 UTC+8", type="复盘", tone="sage", title="t", detail="d", lesson="l")
        ],
        analytics=AnalyticsData(
            sparkLabels=market.spark_labels,
            rotationAssets=[],
            corrLabels=market.corr_labels,
            corrMatrix=market.corr_matrix,
            linkageTrend=market.linkage_trend,
        ),
        setups=[setup.model_copy(update={"valuation_tag": "深度低估 (18.0x 远期PE / 对同业中位折半)"})],
        serverSyncedAt="2026/12/17 02:00:00 UTC+8",
    )
    bundle = IngestionBundle(
        fetched_at_utc=now_utc,
        market=market,
        primary=PrimarySignals(fetched_at_utc=now_utc),
        news=type("N", (), {"response": NewsResponse(updatedAt="2026/12/17 02:00:00 UTC+8", count=0, items=[]), "raw_items": [], "research_items": []})(),  # type: ignore[arg-type]
    )
    audited, _ = audit_and_repair_state(state, bundle, engine_mode="gemini", model_used="test")
    assert "同业中位" not in audited.mainlines[0].chain
    assert "较近5期中位" in audited.mainlines[0].chain
    assert "同业中位" not in audited.mainlines[0].summary
    assert "同业中位" not in audited.setups[0].valuation_tag
    assert "较近5期中位" in audited.setups[0].valuation_tag
    # Also verify auditor corrected misassigned Retail Sales URL from bea.gov -> census.gov
    assert audited.calendar[0].source_url == "https://www.census.gov/retail/index.html"


def test_valuation_snapshot_jump_guard_blocks_full_undervaluation_bonus() -> None:
    now_utc = datetime(2026, 12, 16, 18, 0, 0, tzinfo=timezone.utc)
    s_no_event = _make_series("AVGO", "博通", "equity_ai", price=210.0, prev_price=206.0, now_utc=now_utc)
    # Single-step PE drop from 30.0 -> 14.0 (-53.3% > 40%) with NO recent earnings/split event
    val_jump = EquityValuation(
        forward_pe=14.0,
        historical_forward_pe=(30.0, 29.5, 31.0, 28.5, 30.5),
        source_url="https://finance.yahoo.com/quote/AVGO/key-statistics/",
        earnings_day="2026-09-05",
    )
    market_jump = _make_market([s_no_event], valuations={"AVGO": val_jump}, now_utc=now_utc)
    setup_jump = _setup(s_no_event, "M1", market_jump)

    assert "口径波动" in setup_jump.valuation.note
    assert setup_jump.valuation_score is not None
    assert setup_jump.valuation_score <= 82, f"Jump anomaly should block full undervaluation bonus, got {setup_jump.valuation_score}"
    assert "深度低估安全垫" not in setup_jump.valuation_tag

    # Control: WITH recent earnings event (within 7 days), jump guard must NOT block the valuation score
    val_with_earnings = EquityValuation(
        forward_pe=14.0,
        historical_forward_pe=(30.0, 29.5, 31.0, 28.5, 30.5),
        source_url="https://finance.yahoo.com/quote/AVGO/key-statistics/",
        earnings_day="2026-12-14",
    )
    market_earn = _make_market([s_no_event], valuations={"AVGO": val_with_earnings}, now_utc=now_utc)
    setup_earn = _setup(s_no_event, "M1", market_earn)
    assert "口径波动" not in setup_earn.valuation.note
    assert setup_earn.valuation_score is not None and setup_earn.valuation_score >= 90
    assert setup_jump.valuation_score < setup_earn.valuation_score - 8


# ---------------------------------------------------------------------------
# 3. GEV mainline misbinding, SHY/IEF hedge category, bridge names, holding words
# ---------------------------------------------------------------------------


def test_gev_in_candidates_not_misbound_to_weak_m4_infra_mainline() -> None:
    assert ("GEV", "M4") not in _CORE_MUST_CONSIDER

    m1 = MainlineItem(
        id="M1", score=86, title="光模块与高速互联", status="领跑", action="跟踪", action_tone="sage",
        chain="a | b | c | d", stocks="LITE:光模块, COHR:高意", anchor_sym="LITE",
        accel=110.0, flip=95.0, plain="p", summary="s", watch_points="w",
        source_url="https://finance.yahoo.com/quote/LITE/", spark=[100.0] * 11, first_seen="2026-12-10",
    )
    m4 = MainlineItem(
        id="M4", score=36, title="云算力基础设施", status="走弱", action="回避", action_tone="terra",
        chain="a | b | c | d", stocks="NBIS:AI云, CRWV:算力云", anchor_sym="NBIS",
        accel=110.0, flip=95.0, plain="p", summary="s", watch_points="w",
        source_url="https://finance.yahoo.com/quote/NBIS/", spark=[100.0] * 11, first_seen="2026-12-10",
    )
    cand_power = CandidateItem(
        id="C2", tier="watch", tier_label="强化跟踪", tone="ochre",
        name="公用事业与发电", linked_to="M4",
        stocks="VST:Vistra 电力, GEV:GE Vernova, XLU:公用事业 ETF",
        r5=3.2, r20=7.5, plain="电力设备走强", rule="突破跟踪",
        first_seen="2026-12-10", history_log="纳入候补",
    )
    ownership = {"LITE": "M1", "NBIS": "M4"}

    # GEV is explicitly in candidates[].stocks and NOT in any mainlines[].stocks -> MUST be INDEPENDENT
    assert _infer_mainline_for_symbol("GEV", "equity_power", [m1, m4], ownership, candidates=[cand_power]) == "INDEPENDENT"
    # Even without candidates, "基建" keyword in M4 ("云算力基础设施") must NOT grab GEV
    assert _infer_mainline_for_symbol("GEV", "equity_power", [m1, m4], ownership) == "INDEPENDENT"
    # Explicit mainline stock COHR still binds to M1
    assert _infer_mainline_for_symbol("COHR", "equity_optical", [m1, m4], ownership, candidates=[cand_power]) == "M1"

    # Full build_setups path check
    now_utc = datetime(2026, 12, 16, 18, 0, 0, tzinfo=timezone.utc)
    market = _make_market(
        [
            _make_series("LITE", "Lumentum", "equity_optical", price=102.0, prev_price=99.0, now_utc=now_utc),
            _make_series("NBIS", "Nebius", "equity_cloud_power", price=98.0, prev_price=101.0, uptrend=False, now_utc=now_utc),
            _make_series("GEV", "GE Vernova", "equity_power", price=360.0, prev_price=352.0, now_utc=now_utc),
        ],
        now_utc=now_utc,
    )
    setups = build_setups([m1, m4], market, candidates=[cand_power], max_items=12)
    gev_setup = next(s for s in setups if s.symbol == "GEV")
    assert gev_setup.mainline == "INDEPENDENT"
    assert gev_setup.mainline_binding_status == "UNBOUND_STANDALONE"


def test_shy_and_ief_classified_as_hedge_and_bridge_names_resolved(tmp_path: Path, monkeypatch) -> None:
    assert SYMBOL_NAME_MAP.get("BIIB") == "百健"
    assert SYMBOL_NAME_MAP.get("SHY") == "1-3年美债 ETF"
    assert SYMBOL_NAME_MAP.get("IEF") == "7-10年美债 ETF"

    now_utc = datetime(2026, 12, 16, 18, 0, 0, tzinfo=timezone.utc)
    # Even if SHY / IEF arrive as dynamic catalyst symbols with strong uptrend & above-BBI, they MUST be hedge (never leader)
    shy_s = _make_series("SHY", "SHY", "equity_catalyst", price=82.5, prev_price=82.2, uptrend=True, now_utc=now_utc)
    ief_s = _make_series("IEF", "IEF", "rates_etf", price=95.0, prev_price=94.4, uptrend=True, now_utc=now_utc)
    biib_s = _make_series("BIIB", "BIIB", "equity_catalyst", price=165.0, prev_price=161.0, uptrend=True, now_utc=now_utc)
    market = _make_market([shy_s, ief_s, biib_s], now_utc=now_utc)

    shy_setup = _setup(shy_s, "INDEPENDENT", market)
    ief_setup = _setup(ief_s, "INDEPENDENT", market)
    assert shy_setup.category == "hedge"
    assert shy_setup.name == "1-3年美债 ETF"
    assert ief_setup.category == "hedge"
    assert ief_setup.name == "7-10年美债 ETF"

    # Scout bridge hint Chinese name priority over raw ticker, fallback to SYMBOL_NAME_MAP when pure code
    biib_with_hint = _setup(biib_s, "INDEPENDENT", market, llm_hint={"name": "百健生物"})
    assert biib_with_hint.name == "百健生物"
    biib_code_hint = _setup(biib_s, "INDEPENDENT", market, llm_hint={"name": "BIIB"})
    assert biib_code_hint.name == "百健"

    # load_scout_us_bridge preserves Chinese name from scout_us_bridge.json
    bridge_file = tmp_path / "scout_us_bridge.json"
    bridge_file.write_text(
        json.dumps(
            {
                "generated_at": now_utc.isoformat(),
                "picks": [
                    {"symbol": "BIIB", "name": "百健", "role_label": "筛选台·生科", "short_call": "低位放量"},
                    {"symbol": "SHY", "name_zh": "1-3年美债 ETF", "role_label": "筛选台·防御", "short_call": "避险短债"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DESK_SCOUT_BRIDGE_PATH", str(bridge_file))
    loaded = load_scout_us_bridge(now_utc=now_utc)
    by_s = {item["symbol"]: item for item in loaded}
    assert by_s["BIIB"].get("name") == "百健"
    assert by_s["SHY"].get("name") == "1-3年美债 ETF"


def test_assumed_holding_phrasing_sanitizes_intraday_hold_variants() -> None:
    assert _sanitize_assumed_holding_phrasing("光模块龙头盘中持有观察，防守位$240") == "光模块龙头盘中顺势观察，防守位$240"
    assert _sanitize_assumed_holding_phrasing("核心标的维持持有观察，勿追高") == "核心标的维持盘中顺势观察，勿追高"
    assert _sanitize_assumed_holding_phrasing("若未跌破防守位可继续持有") == "若未跌破防守位可盘中顺势观察"

    # Also verify analyst._sanitize_draft_display_texts cleans these phrases directly on drafts
    draft = ResearchDraft(
        meta=_DraftMeta(
            badge="盘中",
            headline="光模块走强，盘中持有观察",
            plain_guide="主线核心标的继续持有，等待量能确认。",
            market_brief=(
                "1) 光模块核心维持持有观察，量价延续偏强；2) 亚太芯片链条同步走高印证景气度；"
                "3) 美债利率平稳提供成长股估值缓冲；4) 盘中重点盯防关键防守位得失与尾盘换手节奏。"
            ),
            next_gate="16:00 ET 收盘",
            regime="震荡",
            stance="模型参考轻仓",
            portfolio_pct=30,
            vix_note="v",
            tnx_note="t",
            btc_note="b",
        ),
        mainlines=[
            _DraftMainline(
                id="M1", score=80, title="光模块", status="盘中持有观察", action="继续持有", action_tone="sage",
                chain="a | b | c | d", stocks="LITE:光模块, COHR:高意", anchor_sym="LITE",
                accel=110.0, flip=95.0, plain="持有观察", summary="继续持有", watch_points="盘中持有观察",
                source_url="https://finance.yahoo.com/quote/LITE/",
            )
        ],
        candidates=[
            _DraftCandidate(
                id="C1", tier="watch", tier_label="强化跟踪", tone="ochre", name="电力", linked_to="M1",
                stocks="GEV:电力, VST:发电", plain="持有观察", rule="继续持有", history_log="纳入",
            )
        ],
        linkage=[_DraftLinkage(pair="A/B", corr="0.5", why="w", signal="s", tone="sage")],
        macro_notes=[_DraftMacroNote(chain_id="rate", feature="f", concern="c", plain="p")],
        history_note=_DraftHistoryNote(title="t", detail="d", lesson="l"),
        setup_picks=[
            _DraftSetupPick(
                symbol="LITE", role_label="主线龙头", alloc_pct=15,
                valuation_tag="合理估值", catalyst_thesis="盘中持有观察，盯防守位",
            )
        ],
    )
    _sanitize_draft_display_texts(draft)
    assert "盘中顺势观察" in draft.meta.headline and "持有观察" not in draft.meta.headline
    assert "继续持有" not in draft.meta.plain_guide and "盘中顺势观察" in draft.meta.plain_guide
    assert "持有观察" not in draft.meta.market_brief
    assert draft.mainlines[0].status == "盘中顺势观察"
    assert draft.mainlines[0].action == "盘中顺势观察"
    assert "持有观察" not in draft.setup_picks[0].catalyst_thesis


# ---------------------------------------------------------------------------
# 4. News tag rename, defense false-positive fix, EIA folding, calendar URLs
# ---------------------------------------------------------------------------


def test_news_tag_renamed_and_defense_not_misclassified_as_ma_reg() -> None:
    assert "AI与算力" in ALL_NEWS_TAGS
    assert "AI与算力" in US_MATERIAL_WAKE_TAGS
    assert "M1 算力" not in ALL_NEWS_TAGS
    assert "M1 算力" not in US_MATERIAL_WAKE_TAGS

    assert _classify_tag("英伟达发布下一代AI算力芯片") == "AI与算力"
    assert _classify_tag("SK海力士大涨带动存储芯片走强") == "AI与算力"

    idf_title = "以色列国防军称在边境地区发动定点打击"
    idf_tag = _classify_wire_tag(idf_title, "以色列国防军发言人发布最新战况通报。")
    assert idf_tag != "并购监管"

    idf_news = NewsItem(
        event_id="idf001",
        title=idf_title,
        summary="以色列国防军发言人发布最新战况通报。",
        tag=idf_tag,
        source="华尔街见闻",
        pubDate="2026-12-16 23:30 UTC+8",
        link="https://wallstreetcn.com/livenews/999999",
        importance=3,
    )
    assert _is_breaking_wire_item(idf_news) is False


def test_same_minute_eia_macro_burst_folds_into_single_primary_item() -> None:
    ts_eia = datetime(2026, 12, 16, 15, 30, 12, tzinfo=timezone.utc)
    ts_other = datetime(2026, 12, 16, 15, 35, 0, tzinfo=timezone.utc)
    eia_titles = [
        "美国至12月11日当周EIA汽油库存 480.8万桶，预期200万桶，前值639.7万桶",
        "美国至12月11日当周EIA精炼油库存 171.2万桶，预期100万桶，前值250.2万桶",
        "美国至12月11日当周EIA原油库存 -127.4万桶，预期-200万桶，前值-181.2万桶",
        "美国至12月11日当周EIA俄克拉荷马州库欣原油库存 -74.2万桶，前值30.8万桶",
        "美国至12月11日当周EIA精炼厂设备利用率 94.8%，预期94.5%，前值94.5%",
        "美国至12月11日当周EIA战略石油储备库存 20万桶，前值20万桶",
    ]
    items = [
        RawWireItem(
            event_id="",
            title=t,
            summary=t,
            tag="能源大宗",
            source="华尔街见闻",
            tier="L1_WIRE_ZH",
            lang="zh",
            pub_dt_utc=ts_eia + timedelta(seconds=idx),
            pub_date_cn="2026-12-16 23:30 UTC+8",
            link=f"https://wallstreetcn.com/livenews/eia{idx}",
            score=115 if "EIA原油库存" in t else 100,
            importance=3 if "EIA原油库存" in t else 2,
        )
        for idx, t in enumerate(eia_titles)
    ]
    items.append(
        RawWireItem(
            event_id="",
            title="美股科技股盘中拉升，英伟达涨幅扩大至3%",
            summary="美股科技股盘中走强，英伟达领涨半导体板块。",
            tag="AI与算力",
            source="华尔街见闻",
            tier="L1_WIRE_ZH",
            lang="zh",
            pub_dt_utc=ts_other,
            pub_date_cn="2026-12-16 23:35 UTC+8",
            link="https://wallstreetcn.com/livenews/nvda1",
            score=115,
            importance=2,
        )
    )

    deduped = deduplicate_wire_items(items)
    resp = build_chinese_news_response(deduped, ts_other, limit=25)
    eia_out = [it for it in resp.items if "EIA" in it.title]
    assert len(eia_out) == 1, f"Expected 6 same-minute EIA items folded into 1, got {len(eia_out)}"
    assert "EIA原油库存" in eia_out[0].title
    assert "汽油库存" in eia_out[0].summary or "精炼油库存" in eia_out[0].summary
    assert len(resp.items) == 2


def test_macro_calendar_official_urls_retail_sales_and_philly_fed() -> None:
    _, _, url_core_retail = _translate_usd_macro_event("Core Retail Sales m/m")
    _, _, url_retail = _translate_usd_macro_event("Retail Sales m/m")
    cn_philly, _, url_philly = _translate_usd_macro_event("Philly Fed Manufacturing Index")

    assert url_core_retail == "https://www.census.gov/retail/index.html"
    assert url_retail == "https://www.census.gov/retail/index.html"
    assert "费城联储" in cn_philly
    assert url_philly == "https://www.philadelphiafed.org/surveys-and-data/regional-economic-analysis/manufacturing-business-outlook-survey"

    assert "census.gov" in _TRUSTED_SOURCE_DOMAINS
    assert "philadelphiafed.org" in _TRUSTED_SOURCE_DOMAINS

    ev_retail = CalendarEvent(
        day="2026-12-17", time="08:30 ET", title="美国零售销售环比",
        tag="消费韧性", tone="terra", desc="Retail Sales m/m", source_url="",
    )
    ev_philly = CalendarEvent(
        day="2026-12-17", time="08:30 ET", title="费城联储制造业指数",
        tag="制造业景气", tone="ochre", desc="Philly Fed Manufacturing Index", source_url="",
    )
    matched_retail, _ = _match_official_calendar_url(ev_retail)
    matched_philly, _ = _match_official_calendar_url(ev_philly)
    assert matched_retail == "https://www.census.gov/retail/index.html"
    assert matched_philly == "https://www.philadelphiafed.org/surveys-and-data/regional-economic-analysis/manufacturing-business-outlook-survey"
