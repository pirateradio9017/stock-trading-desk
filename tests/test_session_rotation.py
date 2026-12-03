from datetime import datetime, timedelta, timezone

from src.config import resolve_research_schedule
from src.ingestion.session_rotation import compare_prints, parse_print

NOW = datetime(2026, 11, 27, 11, 15, tzinfo=timezone.utc)


def quote(sym, change, stamp="Nov 27, 2026 6:14 AM ET"):
    return parse_print(sym, {"marketStatus": "Pre-Market", "primaryData": {
        "lastSalePrice": "$100", "lastTradeTimestamp": stamp, "percentageChange": str(change)+"%"}},
        NOW, "PRE_MARKET")


def test_same_session_alignment_and_dynamic_leadership():
    prints = {s: quote(s, v) for s, v in (("SPY", 2), ("COHR", 7), ("LITE", 9), ("ITB", 1), ("XHB", 3))}
    ranks = compare_prints(prints, NOW, "PRE_MARKET").themes
    assert [(r.name, r.excess) for r in ranks] == [("光模块与高速互联", 6), ("住宅建筑与开发", 0)]
    prints["COHR"] = quote("COHR", -8)
    prints["LITE"] = quote("LITE", -7)
    assert compare_prints(prints, NOW, "PRE_MARKET").themes[0].name == "住宅建筑与开发"
    prints["LITE"] = quote("LITE", 9, "Nov 27, 2026 6:02 AM ET")
    assert len(compare_prints(prints, NOW, "PRE_MARKET").themes) == 1
    assert quote("XHB", 8, "Nov 25, 2026 7:59 PM ET") is None
    assert quote("ITB", 9, "Nov 27, 2026 4:01 AM ET") is None
    assert quote("ITB", 9, "Nov 27, 2026 6:18 AM ET") is None
    assert not compare_prints({}, NOW, "PRE_MARKET").themes


def test_extra_runs_respect_holidays_and_early_closes():
    from src.config import SCHEDULE_ACTIVE_HALF_HOUR_CRON, SCHEDULE_SESSION_20M_CRON
    assert resolve_research_schedule("schedule", "38 9 * * 1-5", NOW+timedelta(hours=3, minutes=23)).run
    assert resolve_research_schedule("schedule", SCHEDULE_SESSION_20M_CRON, NOW).run
    assert not resolve_research_schedule("schedule", SCHEDULE_SESSION_20M_CRON, NOW+timedelta(hours=8)).run
    assert resolve_research_schedule("schedule", SCHEDULE_ACTIVE_HALF_HOUR_CRON, NOW+timedelta(hours=8)).run  # early-close AFTER_HOURS
    assert not resolve_research_schedule("schedule", SCHEDULE_ACTIVE_HALF_HOUR_CRON, NOW-timedelta(days=1)).run
    assert not resolve_research_schedule("schedule", "43 4-8,10-15 * * 1-5", NOW+timedelta(hours=8)).run
    assert not resolve_research_schedule("schedule", "43 4-8,10-15 * * 1-5", NOW-timedelta(days=1)).run


def test_cnbc_batch_print_parsing_for_premarket_and_intraday():
    from src.ingestion.session_rotation import parse_cnbc_print
    pre_spy = parse_cnbc_print({
        "symbol": "SPY",
        "curmktstatus": "PRE_MKT",
        "ExtendedMktQuote": {"type": "PRE_MKT", "last": "728.40", "change_pct": "+1.63%", "last_time": "2026-11-27T06:14:50.419-0500"},
    }, NOW, "PRE_MARKET")
    assert pre_spy is not None and pre_spy.price == 728.4 and pre_spy.change == 1.63
    assert parse_cnbc_print({
        "symbol": "ITB",
        "curmktstatus": "PRE_MKT",
        "ExtendedMktQuote": {"type": "PRE_MKT", "last": "99.20", "change_pct": "+0.87%", "last_time": "2026-11-27T04:10:00.000-0500"},
    }, NOW, "PRE_MARKET") is None
    intra_now = datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc)
    assert parse_cnbc_print({
        "symbol": "SPY", "curmktstatus": "REG_MKT", "last": "716.70", "change_pct": "-0.29%", "last_time": "2026-11-25",
    }, intra_now, "INTRADAY") is None
    intra_spy = parse_cnbc_print({
        "symbol": "SPY", "curmktstatus": "REG_MKT", "last": "731.20", "change_pct": "+2.02%", "last_time": "2026-11-27T09:59:10.000-0500",
    }, intra_now, "INTRADAY")
    assert intra_spy is not None and intra_spy.price == 731.2 and intra_spy.change == 2.02


def test_session_print_preserves_price_and_setups_classify_quality_dips_and_rate_traps():
    from types import SimpleNamespace
    from src.config import SymbolSpec
    from src.ingestion.market_data import EquityValuation, SymbolSeries
    from src.models.schemas import LiveResponse, QuoteItem
    from src.research.setups import _setup

    p = quote("TSM", 3.12)
    assert p is not None and p.price == 100.0

    days = [f"2026-10-{d:02d}" for d in range(1, 22)]
    days[-1] = "2026-11-25"
    tsm_closes = [430.0] * 10 + [390.0] * 5 + [360.0] * 4 + [318.0, 342.34]
    tsm_q = QuoteItem(sym="TSM", name="台积电", price=342.34, chg=-1.96, r5=-5.59, r20=-22.11, tsUtc="2026-11-25T21:00:00Z")
    tsm_s = SymbolSeries(spec=SymbolSpec("TSM", "台积电", "equity_ai"), dates=days, closes=tsm_closes, quote=tsm_q, high_52w=487.47)

    mstr_closes = [145.0] * 10 + [110.0] * 5 + [90.0] * 4 + [78.0, 79.96]
    mstr_q = QuoteItem(sym="MSTR", name="Strategy", price=79.96, chg=3.1, r5=-11.47, r20=-44.92, tsUtc="2026-11-25T21:00:00Z")
    mstr_s = SymbolSeries(spec=SymbolSpec("MSTR", "Strategy", "equity_crypto"), dates=days, closes=mstr_closes, quote=mstr_q, high_52w=198.4)

    itb_closes = [89.0] * 10 + [92.0] * 5 + [95.0] * 4 + [100.3, 98.34]
    itb_q = QuoteItem(sym="ITB", name="房屋建筑 ETF", price=98.34, chg=2.91, r5=6.13, r20=10.51, tsUtc="2026-11-25T21:00:00Z")
    itb_s = SymbolSeries(spec=SymbolSpec("ITB", "房屋建筑 ETF", "sector_etf"), dates=days, closes=itb_closes, quote=itb_q, high_52w=115.26)

    tnx_q = QuoteItem(sym="^TNX", name="10Y 美债", price=4.85, chg=-1.14, r5=-4.3, r20=-3.9, tsUtc="2026-11-25T20:00:00Z")
    tw_q = QuoteItem(sym="2330.TW", name="台积电台股", price=2180.0, chg=1.63, r5=9.0, r20=-8.0, tsUtc="2026-11-27T05:30:00Z")

    rot = compare_prints({"SPY": quote("SPY", 1.78), "TSM": quote("TSM", 3.12), "ASML": quote("ASML", 2.82)}, NOW, "PRE_MARKET")
    quotes = {"TSM": tsm_q, "MSTR": mstr_q, "ITB": itb_q, "^TNX": tnx_q, "2330.TW": tw_q}
    live = LiveResponse(session_rotation=rot, updatedAt="2026/11/27 19:15:00 UTC+8", updatedAtEt="11-27 06:15 ET",
                        marketSession="PRE_MARKET", count=len(quotes), quotes=list(quotes.values()))
    market = SimpleNamespace(
        fetched_at_utc=NOW,
        live=live,
        valuations={
            "TSM": EquityValuation(forward_pe=15.4, historical_forward_pe=(24.0, 24.5, 25.0), source_url="https://finance.yahoo.com/quote/TSM/key-statistics/"),
            "MSTR": EquityValuation(forward_pe=1.67, historical_forward_pe=(2.4, 2.5, 2.6), source_url="https://finance.yahoo.com/quote/MSTR/key-statistics/"),
        },
        get_quote=lambda sym: quotes.get(sym),
    )

    tsm_setup = _setup(tsm_s, "M1", market)
    assert tsm_setup.category == "dip"
    assert "台积电台股 +1.63%" in tsm_setup.summary and "盘前 +3.12%" in tsm_setup.summary

    mstr_setup = _setup(mstr_s, "M4", market)
    assert mstr_setup.category == "avoid"
    assert mstr_setup.reward_risk is None  # Guard degenerate knife-edge 20D low denominator

    itb_setup = _setup(itb_s, "M2", market)
    assert itb_setup.category == "avoid"
    assert "4.85%" in itb_setup.summary


def test_cyber_quantum_themes_sliding_alignment_unch_and_bad_tick_guard():
    import re
    from pathlib import Path
    from src.config import PROJECT_ROOT, ROTATION_THEMES
    from src.ingestion.session_rotation import parse_cnbc_print

    # 1. Cyber + Quantum rank ahead when leading pre-market, even if 1 peer (ZS) lags >10m behind SPY
    prints = {
        "SPY": quote("SPY", -0.56, "Nov 27, 2026 6:14 AM ET"),
        "IONQ": quote("IONQ", 9.62, "Nov 27, 2026 6:14 AM ET"),
        "RGTI": quote("RGTI", 10.42, "Nov 27, 2026 6:14 AM ET"),
        "QBTS": quote("QBTS", 8.96, "Nov 27, 2026 6:13 AM ET"),
        "CRWD": quote("CRWD", 6.59, "Nov 27, 2026 6:14 AM ET"),
        "PANW": quote("PANW", 7.91, "Nov 27, 2026 6:14 AM ET"),
        "NET": quote("NET", 9.58, "Nov 27, 2026 6:13 AM ET"),
        "FTNT": quote("FTNT", 4.59, "Nov 27, 2026 6:13 AM ET"),
        "ZS": quote("ZS", 7.33, "Nov 27, 2026 6:00 AM ET"),  # 14m behind SPY -> trimmed cleanly, theme kept!
        "TSM": quote("TSM", 0.29, "Nov 27, 2026 6:14 AM ET"),
        "ASML": quote("ASML", 1.20, "Nov 27, 2026 6:13 AM ET"),
    }
    rot = compare_prints(prints, NOW, "PRE_MARKET")
    assert [t.name for t in rot.themes[:3]] == [
        "量子计算与加密安全",
        "网络安全与零信任",
        "晶圆制造与半导体设备",
    ]
    cyber_theme = rot.themes[1]
    assert [m.sym for m in cyber_theme.members] == ["CRWD", "PANW", "NET", "FTNT"]

    # 2. CNBC 'UNCH' parses as 0.0% in PRE_MARKET; extreme decimal-shift stub print (>3.5x reg close) is rejected
    unch_p = parse_cnbc_print(
        {
            "symbol": "FTNT",
            "last": "150.00",
            "curmktstatus": "PRE_MKT",
            "ExtendedMktQuote": {
                "type": "PRE_MKT",
                "last": "150.00",
                "change_pct": "UNCH",
                "last_time": "2026-11-27T06:14:20.000-0500",
            },
        },
        NOW,
        "PRE_MARKET",
    )
    assert unch_p is not None and unch_p.change == 0.0 and unch_p.price == 150.0

    bad_stub = parse_cnbc_print(
        {
            "symbol": "WDC",
            "last": "90.00",
            "curmktstatus": "PRE_MKT",
            "ExtendedMktQuote": {
                "type": "PRE_MKT",
                "last": "9,235.00",
                "change_pct": "+10,161.11%",
                "last_time": "2026-11-27T06:14:20.000-0500",
            },
        },
        NOW,
        "PRE_MARKET",
    )
    assert bad_stub is None

    # 3. Ensure Python ROTATION_THEMES and Cloudflare Worker ROTATION_THEMES_EDGE stay 100% synchronized
    worker_js = (PROJECT_ROOT / "worker" / "src" / "index.js").read_text(encoding="utf-8")
    m = re.search(r"const ROTATION_THEMES_EDGE = \[(.*?)\n\];", worker_js, re.DOTALL)
    assert m is not None
    edge_pairs = re.findall(r'\["([^"]+)",\s*\[([^\]]+)\]\]', m.group(1))
    edge_dict = {
        name: tuple(s.strip().strip('"') for s in syms_raw.split(",") if s.strip())
        for name, syms_raw in edge_pairs
    }
    assert edge_dict == ROTATION_THEMES


def test_mainline_full_site_integration_and_noise_control():
    from src.ingestion import IngestionBundle
    from src.research.analyst import _mainline_evidence, build_deterministic_draft, build_research_context
    from src.research.state_machine import evaluate_governance_window
    from tests.test_research import _make_test_bundle

    base_bundle = _make_test_bundle(NOW)
    market = base_bundle.market
    # Inject strong premarket Cyber + Quantum breakouts and a noisy <1.2pp flat theme
    prints = {
        "SPY": quote("SPY", -0.55, "Nov 27, 2026 6:14 AM ET"),
        "CRWD": quote("CRWD", 6.80, "Nov 27, 2026 6:14 AM ET"),
        "PANW": quote("PANW", 7.40, "Nov 27, 2026 6:14 AM ET"),
        "NET": quote("NET", 8.90, "Nov 27, 2026 6:14 AM ET"),
        "IONQ": quote("IONQ", 9.50, "Nov 27, 2026 6:14 AM ET"),
        "RGTI": quote("RGTI", 10.10, "Nov 27, 2026 6:14 AM ET"),
        "TSM": quote("TSM", -0.20, "Nov 27, 2026 6:14 AM ET"),
        "ASML": quote("ASML", -0.10, "Nov 27, 2026 6:14 AM ET"),
    }
    rot = compare_prints(prints, NOW, "PRE_MARKET")
    market.live = market.live.model_copy(update={"marketSession": "PRE_MARKET", "session_rotation": rot})
    bundle = IngestionBundle(
        fetched_at_utc=NOW,
        market=market,
        primary=base_bundle.primary,
        news=base_bundle.news,
    )
    gov = evaluate_governance_window(NOW, has_prev_state=False)
    ctx_txt = build_research_context(bundle, None, gov)
    assert "★ 量子计算与加密安全" in ctx_txt
    assert "★ 网络安全与零信任" in ctx_txt
    assert "其余窄幅波动主题（未超控噪阈值" in ctx_txt and "晶圆制造与半导体设备" in ctx_txt

    # Peer member NET inside an M2 mainline receives verified session evidence (>=1.2pp), while noisy TSM (<1.2pp) does not
    ev_cyber = _mainline_evidence("SNOW", "https://finance.yahoo.com/quote/SNOW", bundle, "SNOW:数据云, NET:边缘安全")
    assert any("网络安全与零信任" in e.text and "NET" in e.text for e in ev_cyber)
    ev_noisy = _mainline_evidence("NVDA", "https://finance.yahoo.com/quote/NVDA", bundle, "NVDA:GPU, TSM:代工")
    assert not any("晶圆制造与半导体设备" in e.text for e in ev_noisy)

    # Deterministic challenger gate: Cyber promotes into M1-M5 when liquid quotes + multi-day/session momentum confirm
    from src.config import SymbolSpec
    from src.ingestion.market_data import SymbolSeries
    from src.models.schemas import QuoteItem
    for sym, r5_v, r20_v in (("CRWD", 5.2, 8.4), ("PANW", 4.8, 7.6), ("NET", 6.5, 11.0), ("FTNT", 3.9, 6.1)):
        q_c = QuoteItem(sym=sym, name=sym, price=250.0, chg=2.1, r5=r5_v, r20=r20_v, source="yahoo_v8", tsUtc="2026-11-26T10:00:00Z")
        market.series_map[sym] = SymbolSeries(spec=SymbolSpec(sym, sym, "equity_cyber"), dates=["2026-11-20"] * 25, closes=[240.0] * 25, quote=q_c)
    draft = build_deterministic_draft(bundle, None, gov)
    assert len(draft.mainlines) == 5
    assert any(m.anchor_sym == "CRWD" for m in draft.mainlines)

