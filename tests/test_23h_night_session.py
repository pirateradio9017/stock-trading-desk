"""Regression tests for US 23/5 Night Session, Yahoo overnight capture, and now-first reasoning."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import patch

from src.config import (
    SYMBOL_SPEC_MAP,
    TZ_ET,
    format_cn_timestamp,
    get_market_session,
    get_research_window,
    get_us_trade_date,
    is_23h_trading_active,
    is_daily_clearing_pause,
)
from src.ingestion import IngestionBundle, classify_quote_freshness
from src.ingestion.fast_live import fetch_fast_live, parse_cnbc_live_quote
from src.ingestion.market_data import (
    MarketSnapshot,
    SymbolSeries,
    _extract_15m_extended_and_path,
    _parse_yahoo_chart,
)
from src.ingestion.news_aggregator import AggregatedNews, RawWireItem
from src.ingestion.primary_sources import PrimarySignals
from src.ingestion.session_rotation import parse_cnbc_print
from src.models.schemas import (
    LinkageTrend,
    LiveResponse,
    NewsResponse,
    QuoteItem,
    SessionPrint,
    SessionRotation,
    SessionTheme,
)
from src.research.analyst import (
    _sanitize_internal_enums,
    build_deterministic_draft,
    build_research_context,
    draft_to_state_response,
)
from src.research.rotation import overseas_watch
from src.research.setups import _setup, _validate_extended_quote_for_session
from src.research.state_machine import evaluate_governance_window
from src.scheduler import ResearchRuntimeStatus, SchedulerConfig, evaluate_research_due


def _et(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=TZ_ET).astimezone(timezone.utc)


def test_23h_market_session_and_trade_date_boundaries() -> None:
    # Before effective launch (Sun Dec 6, 2026 20:30 ET)
    pre_launch = _et(2026, 12, 6, 20, 30)
    assert is_23h_trading_active(pre_launch) is False
    assert get_market_session(pre_launch) == "OFF_HOURS"
    assert get_us_trade_date(pre_launch).isoformat() == "2026-12-06"

    # Official 23/5 launch: Sun Dec 6, 2026 21:00 ET -> NIGHT_SESSION, trade date Mon Dec 7
    launch = _et(2026, 12, 6, 21, 0)
    assert is_23h_trading_active(launch) is True
    assert get_market_session(launch) == "NIGHT_SESSION"
    assert get_research_window(launch) == "NIGHT_SESSION"
    assert get_us_trade_date(launch).isoformat() == "2026-12-07"
    assert is_daily_clearing_pause(launch) is False

    # Cross-midnight continuation & 03:55-04:00 ET transition pause stay NIGHT_SESSION
    midnight_plus = _et(2026, 12, 7, 0, 15)
    assert get_market_session(midnight_plus) == "NIGHT_SESSION"
    assert get_us_trade_date(midnight_plus).isoformat() == "2026-12-07"
    transition = _et(2026, 12, 7, 3, 58)
    assert get_market_session(transition) == "NIGHT_SESSION"

    # Handoff to PRE_MARKET at 04:00 ET
    pre_open = _et(2026, 12, 7, 4, 0)
    assert get_market_session(pre_open) == "PRE_MARKET"
    assert get_research_window(pre_open) == "PRE_MARKET"

    # Daily clearing pause 20:00-21:00 ET on Mon -> OFF_HOURS
    pause = _et(2026, 12, 7, 20, 30)
    assert get_market_session(pause) == "OFF_HOURS"
    assert is_daily_clearing_pause(pause) is True

    # Mon 21:00 ET reopens NIGHT_SESSION for Tue Dec 8
    mon_night = _et(2026, 12, 7, 21, 0)
    assert get_market_session(mon_night) == "NIGHT_SESSION"
    assert get_us_trade_date(mon_night).isoformat() == "2026-12-08"

    # Friday 21:30 ET stays OFF_HOURS (weekend closed)
    fri_night = _et(2026, 12, 11, 21, 30)
    assert get_market_session(fri_night) == "OFF_HOURS"
    assert is_daily_clearing_pause(fri_night) is False

    # Christmas Eve Thu Dec 24 21:30 ET -> next day Dec 25 is NYSE holiday -> OFF_HOURS
    xmas_eve_night = _et(2026, 12, 24, 21, 30)
    assert get_market_session(xmas_eve_night) == "OFF_HOURS"

    # MLK Monday Holiday (2027-01-18): 02:00 ET is HOLIDAY, 21:30 ET opens NIGHT_SESSION for Tue Jan 19
    mlk_early = _et(2027, 1, 18, 2, 0)
    assert get_market_session(mlk_early) == "HOLIDAY"
    mlk_night = _et(2027, 1, 18, 21, 30)
    assert get_market_session(mlk_night) == "NIGHT_SESSION"
    assert get_us_trade_date(mlk_night).isoformat() == "2027-01-19"


def test_yahoo_overnight_ignores_broken_fullday_change_percent_and_isolates_sessions() -> None:
    now_utc = _et(2026, 12, 7, 2, 30)
    spec_mu = SYMBOL_SPEC_MAP["MU"]

    # Yahoo's fulldayChangePercent (+0.19) is measured vs T-2 close and MUST be ignored;
    # manual (720.87 / 761.10 - 1) * 100 = -5.29% must be used instead.
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "symbol": "MU",
                        "regularMarketPrice": 761.10,
                        "regularMarketChangePercent": 1.15,
                        "regularMarketTime": int(_et(2026, 12, 4, 16, 0).timestamp()),
                        "hasPrePostMarketData": True,
                        "fulldayPrice": 720.87,
                        "fulldayChangePercent": 0.19,
                        "postMarketPrice": 776.76,
                        "postMarketChangePercent": 2.06,
                        "preMarketPrice": 765.00,
                        "preMarketChangePercent": 0.51,
                    },
                    "timestamp": [
                        int(_et(2026, 12, 3, 16, 0).timestamp()),
                        int(_et(2026, 12, 4, 16, 0).timestamp()),
                    ],
                    "indicators": {"quote": [{"close": [752.45, 761.10]}]},
                }
            ]
        }
    }
    ser = _parse_yahoo_chart(spec_mu, payload, market_session="NIGHT_SESSION", now_utc=now_utc)
    assert ser.quote is not None
    assert ser.quote.price == 761.10
    assert ser.quote.ahPrice == 720.87
    assert ser.quote.ahChg == -5.29
    assert ser.quote.ahSession == "NIGHT_SESSION"
    assert ser.quote.ahTradeDate == "2026-12-07"
    assert ser.quote.ahSource == "yahoo_overnight"

    # Freshness classifier treats live NIGHT_SESSION ahTsUtc as fresh
    is_fresh, has_exact, reason = classify_quote_freshness(
        ser.quote, now_utc=now_utc, market_session="NIGHT_SESSION"
    )
    assert is_fresh is True and has_exact is True and "夜盘" in reason

    # Non-US & futures symbols never get US NIGHT_SESSION ahPrice
    fut_payload = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "symbol": "NQ=F",
                        "regularMarketPrice": 21200.0,
                        "regularMarketChangePercent": -2.10,
                        "regularMarketTime": int(now_utc.timestamp()),
                        "hasPrePostMarketData": True,
                        "fulldayPrice": 21100.0,
                    },
                    "timestamp": [int(now_utc.timestamp())],
                    "indicators": {"quote": [{"close": [21200.0]}]},
                }
            ]
        }
    }
    fut_ser = _parse_yahoo_chart(SYMBOL_SPEC_MAP["NQ=F"], fut_payload, market_session="NIGHT_SESSION", now_utc=now_utc)
    assert fut_ser.quote is not None and fut_ser.quote.ahPrice is None

    # M6 isolation: in NIGHT_SESSION without fulldayPrice/overnightMarketPrice, do NOT leak postMarketPrice
    no_night_payload = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "symbol": "MU",
                        "regularMarketPrice": 761.10,
                        "regularMarketChangePercent": 1.15,
                        "regularMarketTime": int(_et(2026, 12, 4, 16, 0).timestamp()),
                        "hasPrePostMarketData": True,
                        "postMarketPrice": 776.76,
                        "preMarketPrice": 765.00,
                    },
                    "timestamp": [int(_et(2026, 12, 4, 16, 0).timestamp())],
                    "indicators": {"quote": [{"close": [761.10]}]},
                }
            ]
        }
    }
    ser_no_night = _parse_yahoo_chart(spec_mu, no_night_payload, market_session="NIGHT_SESSION", now_utc=now_utc)
    assert ser_no_night.quote is not None and ser_no_night.quote.ahPrice is None

    # 15m extractor contrasts live NIGHT_SESSION price vs last 20:00 post-market close without overwriting ahPrice
    p15_payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [
                        int(_et(2026, 12, 4, 16, 15).timestamp()),
                        int(_et(2026, 12, 4, 19, 45).timestamp()),
                    ],
                    "indicators": {
                        "quote": [
                            {
                                "high": [770.0, 778.0],
                                "low": [762.0, 774.0],
                                "close": [768.0, 776.76],
                            }
                        ]
                    },
                }
            ]
        }
    }
    ah_px, ah_chg, note, _ = _extract_15m_extended_and_path(
        "MU", p15_payload, ser, market_session="NIGHT_SESSION", now_utc=now_utc
    )
    assert ah_px is None and ah_chg is None
    assert note is not None
    assert "夜盘实时 $720.87 (-5.29%" in note
    assert "$776.76" in note and "回落" in note


def test_cnbc_night_cross_midnight_and_fast_live_night_session() -> None:
    now_utc = _et(2026, 12, 7, 0, 5)
    # 23:55 ET on Dec 6 shares trade date 2026-12-07 with 00:05 ET on Dec 7
    cnbc_item = {
        "symbol": "MU",
        "code": 0,
        "curmktstatus": "NIGHT_MKT",
        "last": "761.10",
        "change_pct": "+1.15%",
        "last_time": "2026-12-04T16:00:00.000-0500",
        "ExtendedMktQuote": {
            "type": "NIGHT_MKT",
            "last": "720.87",
            "change_pct": "-5.29%",
            "last_time": "2026-12-06T23:55:00.000-0500",
        },
    }
    sp = parse_cnbc_print(cnbc_item, now_utc, "NIGHT_SESSION")
    assert sp is not None and sp.price == 720.87 and sp.change == -5.29

    q_cnbc = parse_cnbc_live_quote(
        cnbc_item, "MU", "美光科技", now_utc.isoformat().replace("+00:00", "Z"),
        is_premarket=False, market_session="NIGHT_SESSION",
    )
    assert q_cnbc is not None and q_cnbc.ahSession == "NIGHT_SESSION" and q_cnbc.ahTradeDate == "2026-12-07"

    # Reject stale POST_MKT during NIGHT_SESSION
    stale_post = {
        "symbol": "NVDA",
        "code": 0,
        "curmktstatus": "POST_MKT",
        "last": "143.00",
        "change_pct": "+0.50%",
        "last_time": "2026-12-04T16:00:00.000-0500",
        "ExtendedMktQuote": {"type": "POST_MKT", "last": "145.00", "change_pct": "+1.40%"},
    }
    q_nvda = parse_cnbc_live_quote(
        stale_post, "NVDA", "英伟达", now_utc.isoformat().replace("+00:00", "Z"),
        is_premarket=False, market_session="NIGHT_SESSION",
    )
    assert q_nvda is not None and q_nvda.ahPrice is None and q_nvda.ahSession is None

    # fast_live during NIGHT_SESSION merges Yahoo overnight batch, strips stale AFTER_HOURS, builds NIGHT_SESSION rotation
    cached_quotes = [
        QuoteItem(sym="SPY", name="标普500 ETF", price=731.0, chg=0.45, ahPrice=733.0, ahChg=0.27, ahSession="AFTER_HOURS", r5=1.1, r20=3.2, source="yahoo_v8", tsUtc="2026-12-04T21:00:00Z"),
        QuoteItem(sym="MU", name="美光科技", price=761.10, chg=1.15, ahPrice=776.76, ahChg=2.06, ahSession="AFTER_HOURS", r5=4.0, r20=12.0, source="yahoo_v8", tsUtc="2026-12-04T21:00:00Z"),
        QuoteItem(sym="WDC", name="西部数据", price=120.0, chg=0.80, ahPrice=121.0, ahChg=0.83, ahSession="AFTER_HOURS", r5=2.0, r20=5.0, source="yahoo_v8", tsUtc="2026-12-04T21:00:00Z"),
        QuoteItem(sym="NVDA", name="英伟达", price=143.0, chg=0.50, ahPrice=145.0, ahChg=1.40, ahSession="AFTER_HOURS", r5=1.0, r20=2.0, source="yahoo_v8", tsUtc="2026-12-04T21:00:00Z"),
        QuoteItem(sym="AVGO", name="博通", price=220.0, chg=0.60, r5=1.5, r20=4.0, source="yahoo_v8", tsUtc="2026-12-04T21:00:00Z"),
        QuoteItem(sym="TLT", name="20Y+美债 ETF", price=80.0, chg=-0.20, ahPrice=80.5, ahChg=0.62, ahSession="AFTER_HOURS", r5=0.1, r20=-1.0, source="yahoo_v8", tsUtc="2026-12-04T21:00:00Z"),
    ]
    cached = LiveResponse(
        updatedAt=format_cn_timestamp(_et(2026, 12, 4, 20, 0)),
        updatedAtEt="12-04 20:00 ET",
        marketSession="OFF_HOURS",
        count=len(cached_quotes),
        quotes=cached_quotes,
    )
    ts_iso = now_utc.isoformat().replace("+00:00", "Z")
    fake_night = {
        "SPY": SessionPrint(sym="SPY", price=725.0, change=-0.82, trade_utc=ts_iso),
        "MU": SessionPrint(sym="MU", price=720.87, change=-5.29, trade_utc=ts_iso),
        "WDC": SessionPrint(sym="WDC", price=114.60, change=-4.50, trade_utc=ts_iso),
        "NVDA": SessionPrint(sym="NVDA", price=140.14, change=-2.00, trade_utc=ts_iso),
        "AVGO": SessionPrint(sym="AVGO", price=215.60, change=-2.00, trade_utc=ts_iso),
    }

    async def fake_cnbc(_client, syms, timeout_sec=4.5):
        return [
            {"symbol": s, "code": 0, "curmktstatus": "POST_MKT", "last": "761.10", "change_pct": "UNCH", "last_time": "2026-12-04T21:00:00Z"}
            for s in syms if s == "MU"
        ]

    async def fake_yahoo_night(_client, _syms, _now):
        return fake_night

    with (
        patch("src.ingestion.fast_live._fetch_cnbc_batch", side_effect=fake_cnbc),
        patch("src.ingestion.fast_live._fetch_nasdaq_batch", return_value=[]),
        patch("src.ingestion.fast_live._fetch_yahoo_batch", return_value=[]),
        patch("src.ingestion.fast_live._fetch_yahoo_overnight_batch", side_effect=fake_yahoo_night),
        patch("src.ingestion.fast_live._fetch_yahoo_gap_symbol", return_value=None),
    ):
        live = asyncio.run(fetch_fast_live(cached=cached, now_utc=now_utc))

    assert live.marketSession == "NIGHT_SESSION"
    assert live.session_rotation is not None and live.session_rotation.session == "NIGHT_SESSION"
    assert len(live.session_rotation.themes) >= 2
    qmap = {q.sym: q for q in live.quotes}
    assert qmap["MU"].ahSession == "NIGHT_SESSION"
    assert qmap["MU"].ahPrice == 720.87
    assert qmap["MU"].ahChg == -5.29
    assert qmap["MU"].chg == 1.15  # Preserved regular close chg across CNBC rollover
    # TLT had no night print -> stale AFTER_HOURS must be stripped in NIGHT_SESSION
    assert qmap["TLT"].ahPrice is None and qmap["TLT"].ahSession is None


def test_scheduler_23h_transitions_and_shock_acceleration() -> None:
    from types import SimpleNamespace

    status = ResearchRuntimeStatus()
    cfg = SchedulerConfig()
    assert cfg.live_night_sec == 12.0
    assert cfg.research_night_min == 60
    assert cfg.research_shock_min == 20

    # 1) night_session_open window (Sun Dec 6 21:10 ET) triggers if state is from before 21:05 ET
    now_open = _et(2026, 12, 6, 21, 10)
    old_state = SimpleNamespace(serverSyncedAt=format_cn_timestamp(_et(2026, 12, 6, 20, 50)), history=[])
    dec_open = evaluate_research_due(old_state, status, now_open, cfg)
    assert dec_open.should_run is True and dec_open.reason == "night_session_open"

    # 2) premarket_open window (Mon Dec 7 04:10 ET) triggers if state is from before 04:05 ET
    now_pre = _et(2026, 12, 7, 4, 10)
    old_night_state = SimpleNamespace(serverSyncedAt=format_cn_timestamp(_et(2026, 12, 7, 3, 50)), history=[])
    dec_pre = evaluate_research_due(old_night_state, status, now_pre, cfg)
    assert dec_pre.should_run is True and dec_pre.reason == "premarket_open"

    # 3) Regular 60-min cadence during NIGHT_SESSION
    now_mid = _et(2026, 12, 7, 1, 30)
    fresh_45m = SimpleNamespace(serverSyncedAt=format_cn_timestamp(_et(2026, 12, 7, 0, 45)), history=[])
    stale_65m = SimpleNamespace(serverSyncedAt=format_cn_timestamp(_et(2026, 12, 7, 0, 25)), history=[])
    assert evaluate_research_due(fresh_45m, status, now_mid, cfg).should_run is False
    dec_65 = evaluate_research_due(stale_65m, status, now_mid, cfg)
    assert dec_65.should_run is True and dec_65.reason == "night_60m_due"

    # 4) Material live shock accelerates refresh at 25m (>= 20m shock threshold)
    fresh_25m = SimpleNamespace(serverSyncedAt=format_cn_timestamp(_et(2026, 12, 7, 1, 5)), history=[])
    shock_live = LiveResponse(
        updatedAt=format_cn_timestamp(now_mid),
        updatedAtEt="12-07 01:30 ET",
        marketSession="NIGHT_SESSION",
        count=2,
        quotes=[
            QuoteItem(sym="NQ=F", name="纳指100期货", price=21000.0, chg=-2.35, source="yahoo_v8", tsUtc=now_mid.isoformat().replace("+00:00", "Z")),
            QuoteItem(sym="QQQ", name="纳指100 ETF", price=672.0, chg=0.4, ahPrice=657.0, ahChg=-2.23, ahSession="NIGHT_SESSION", source="yahoo_overnight", tsUtc=now_mid.isoformat().replace("+00:00", "Z")),
        ],
    )
    dec_shock = evaluate_research_due(fresh_25m, status, now_mid, cfg, live=shock_live)
    assert dec_shock.should_run is True and dec_shock.reason == "shock_move_refresh"


def test_night_session_setup_breach_warning_and_now_first_context() -> None:
    now_utc = _et(2026, 12, 7, 2, 15)
    ts_iso = now_utc.isoformat().replace("+00:00", "Z")
    # Build synthetic 35-day series for MU and SPY so setups/quant run fully
    dates = [f"2026-10-{d:02d}" for d in range(1, 26)] + [f"2026-11-{d:02d}" for d in range(1, 26)]
    dates = dates[:34] + ["2026-12-04"]
    mu_closes = [700.0 + i * 1.8 for i in range(34)] + [761.10]
    spy_closes = [710.0 + i * 0.6 for i in range(34)] + [731.0]

    mu_q = QuoteItem(
        sym="MU", name="美光科技", price=761.10, chg=1.15,
        ahPrice=695.0, ahChg=-8.68, ahSession="NIGHT_SESSION",
        ahTradeDate="2026-12-07", ahSource="yahoo_overnight", ahTsUtc=ts_iso,
        r5=3.5, r20=8.0, source="yahoo_v8", tsUtc="2026-12-04T21:00:00Z",
    )
    mu_mild_q = mu_q.model_copy(update={"ahPrice": 720.87, "ahChg": -5.29})
    spy_q = QuoteItem(
        sym="SPY", name="标普500 ETF", price=731.0, chg=0.45,
        ahPrice=724.0, ahChg=-0.96, ahSession="NIGHT_SESSION",
        ahTradeDate="2026-12-07", ahSource="yahoo_overnight", ahTsUtc=ts_iso,
        r5=1.0, r20=2.5, source="yahoo_v8", tsUtc="2026-12-04T21:00:00Z",
    )
    hynix_q = QuoteItem(
        sym="000660.KS", name="SK海力士(KRW)", price=190000.0, chg=-6.28,
        r5=-3.0, r20=5.0, source="yahoo_v8", tsUtc=ts_iso,
    )
    nq_q = QuoteItem(
        sym="NQ=F", name="纳指100期货", price=21150.0, chg=-2.20,
        r5=-1.5, r20=1.2, source="yahoo_v8", tsUtc=ts_iso,
    )

    def _mk_market(q_mu: QuoteItem) -> MarketSnapshot:
        mu_ser = SymbolSeries(
            spec=SYMBOL_SPEC_MAP["MU"], dates=dates, closes=mu_closes, quote=q_mu,
            high_52w=800.0, opens=mu_closes, highs=[c * 1.01 for c in mu_closes],
            lows=[c * 0.99 for c in mu_closes], volumes=[1_000_000.0] * len(mu_closes),
        )
        spy_ser = SymbolSeries(
            spec=SYMBOL_SPEC_MAP["SPY"], dates=dates, closes=spy_closes, quote=spy_q,
            high_52w=745.0, opens=spy_closes, highs=[c * 1.005 for c in spy_closes],
            lows=[c * 0.995 for c in spy_closes], volumes=[5_000_000.0] * len(spy_closes),
        )
        hynix_ser = SymbolSeries(spec=SYMBOL_SPEC_MAP["000660.KS"], dates=["2026-12-07"], closes=[190000.0], quote=hynix_q)
        nq_ser = SymbolSeries(spec=SYMBOL_SPEC_MAP["NQ=F"], dates=["2026-12-07"], closes=[21150.0], quote=nq_q)
        rot = SessionRotation(
            session="NIGHT_SESSION",
            sampled_utc=ts_iso,
            benchmark=SessionPrint(sym="SPY", price=724.0, change=-0.96, trade_utc=ts_iso),
            themes=[
                SessionTheme(
                    name="存储与数据中心硬件",
                    change=-5.0,
                    excess=-4.04,
                    outperformers=0,
                    members=[
                        SessionPrint(sym="MU", price=q_mu.ahPrice, change=q_mu.ahChg or 0.0, trade_utc=ts_iso),
                        SessionPrint(sym="WDC", price=114.0, change=-4.71, trade_utc=ts_iso),
                    ],
                )
            ],
            universe=19,
        )
        live = LiveResponse(
            session_rotation=rot,
            updatedAt=format_cn_timestamp(now_utc),
            updatedAtEt="12-07 02:15 ET",
            marketSession="NIGHT_SESSION",
            count=4,
            quotes=[q_mu, spy_q, hynix_q, nq_q],
        )
        return MarketSnapshot(
            fetched_at_utc=now_utc,
            live=live,
            series_map={"MU": mu_ser, "SPY": spy_ser, "000660.KS": hynix_ser, "NQ=F": nq_ser},
            spark_labels=[f"11-{d:02d}" for d in range(1, 12)],
            symbol_sparks={"MU": [100.0] * 11, "SPY": [100.0] * 11},
            corr_labels=["SPY", "QQQ", "TLT", "GLD", "NVDA", "BTC"],
            corr_matrix=[[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)],
            linkage_trend=LinkageTrend(labels=["11-01", "12-04"], series=[]),
            rotation_assets=[],
            extended_notes={"MU": "夜盘实时 $720.87 (-5.29%，较上日20:00盘后 $776.76 回落 -7.19%)"},
            overnight_paths={"NQ=F": "夜盘一度跳水 -2.20%"},
        )

    # 1) Severe night crash (-8.68%) downgrades to avoid & flags 23H夜盘重挫
    mkt_crash = _mk_market(mu_q)
    setup_crash = _setup(mkt_crash.series_map["MU"], "M1", mkt_crash)
    assert setup_crash.category == "avoid"
    assert setup_crash.ah_session == "NIGHT_SESSION"
    assert "23H夜盘重挫" in setup_crash.summary

    # 2) Moderate night drop (-5.29%) breaching stop injects alert even if llm_hint omits it
    mkt_mild = _mk_market(mu_mild_q)
    setup_breach = _setup(
        mkt_mild.series_map["MU"], "M1", mkt_mild,
        llm_hint={"alloc_pct": 12, "role_label": "晋升主攻", "catalyst_thesis": "HBM需求景气"},
    )
    assert setup_breach.ah_session == "NIGHT_SESSION"
    assert "夜盘" in setup_breach.catalyst_note
    if setup_breach.invalidation_price and setup_breach.ah_price < setup_breach.invalidation_price:
        assert "跌破" in setup_breach.catalyst_note and "防守位" in setup_breach.catalyst_note

    # 3) M6 isolation: stale AFTER_HOURS quote rejected during NIGHT_SESSION
    stale_ah_mu = mu_q.model_copy(update={"ahSession": "AFTER_HOURS", "ahPrice": 776.76, "ahChg": 2.06})
    res_iso = _validate_extended_quote_for_session(stale_ah_mu, mkt_mild, now_utc.astimezone(TZ_ET).date())
    assert res_iso == (None, None, None, None, None, None)

    # 4) overseas_watch active in NIGHT_SESSION
    ow = overseas_watch(mkt_mild)
    assert "SK海力士 -6.28%" in ow and "23H 夜盘" in ow

    # 5) build_research_context in NIGHT_SESSION includes now-first lens, recency badges, and setup breach alerts
    news_recent = RawWireItem(
        event_id="wscn-test-1",
        title="SK海力士盘中重挫超6%拖累美股存储夜盘跳水",
        summary="亚太存储突发抛压",
        tag="M1 算力",
        source="华尔街见闻",
        tier="L2_WIRE_ZH",
        lang="zh",
        pub_dt_utc=_et(2026, 12, 7, 2, 0),
        pub_date_cn="2026-12-07 15:00 UTC+8",  # 15 min before 02:15 ET (15:15 UTC+8)
        link="https://wallstreetcn.com/live/test1",
    )
    bundle = IngestionBundle(
        fetched_at_utc=now_utc,
        market=mkt_mild,
        primary=PrimarySignals(fetched_at_utc=now_utc, sec_filings=[], macro_proxies=[], calendar_events=[]),
        news=AggregatedNews(
            fetched_at_utc=now_utc,
            response=NewsResponse(updatedAt=format_cn_timestamp(now_utc), count=0, items=[]),
            raw_items=[],
            research_items=[news_recent],
        ),
    )
    decision = evaluate_governance_window(now_utc, has_prev_state=True)
    assert decision.window == "NIGHT_SESSION"
    prev_draft = build_deterministic_draft(bundle, None, decision)
    prev_state = draft_to_state_response(prev_draft, bundle, decision).model_copy(
        update={"setups": [setup_breach.model_copy(update={"invalidation_price": 730.0})]}
    )
    ctx = build_research_context(bundle, prev_state, decision)
    assert "23/5 夜盘实时交易" in ctx
    assert "当下23H夜盘实时异动" in ctx
    assert "[防守位跌破告警]" in ctx
    assert "本时段突发" in ctx
    assert "23H夜盘实时" in prev_draft.meta.headline
    assert "当前时段: 夜盘" in ctx
    assert "当前时段: NIGHT_SESSION" not in ctx

    # 6) Internal session/window enum sanitizer replaces leaked NIGHT_SESSION with 夜盘 without breaking prose
    assert _sanitize_internal_enums("NIGHT_SESSION 深V反转 · AI算力链集体修复") == "夜盘 深V反转 · AI算力链集体修复"
    assert _sanitize_internal_enums("23H夜盘 NIGHT_SESSION 回落，PRE_MARKET 观察") == "23H夜盘 回落，盘前 观察"
    assert _sanitize_internal_enums("盘后(AFTER_HOURS)与(NIGHT_SESSION)波动") == "盘后与波动"
    dirty_draft = prev_draft.model_copy(deep=True)
    dirty_draft.meta.badge = "NIGHT_SESSION 深V反转 · AI算力链集体修复"
    dirty_draft.meta.headline = "NIGHT_SESSION 期指深V反弹"
    clean_state = draft_to_state_response(dirty_draft, bundle, decision)
    assert clean_state.meta.badge == "夜盘 深V反转 · AI算力链集体修复"
    assert clean_state.meta.headline == "夜盘 期指深V反弹"
