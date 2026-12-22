"""Targeted unit tests for stance mainline conservation, sec_4b/sec_8 cache order, and fake news ticker filtering."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from src.config import SYMBOL_SPEC_MAP, SymbolSpec
from src.ingestion.market_data import (
    _CATALYST_TICKER_CATALOG,
    _NON_EQUITY_STOPWORDS,
    _YF_QUIET_TLS,
    _YFinanceNotFoundDowngradeFilter,
    MarketSnapshot,
    SymbolSeries,
    _fetch_single_symbol,
    _install_yfinance_log_filter,
    discover_catalyst_symbols,
    enrich_snapshot_with_catalysts,
)
from src.models.schemas import MainlineItem, QuoteItem, ResearchSetup, SetupValuation
from src.research import (
    _sync_stance_with_setups,
    build_deterministic_draft,
    evaluate_governance_window,
)
from src.research.analyst import (
    _PREFIX_CACHE_SECTION_RANK,
    _order_briefing_for_prefix_cache,
    draft_to_state_response,
)
from src.research.auditor import audit_and_repair_state, audit_stance_allocation_conservation
from tests.test_research import _make_test_bundle


def _vps_33pct_setups() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(symbol="XLU", mainline="M5", position_pct=9.0, category="hedge", conviction_tier="B", execution_status="ACTIVE", cap_reasons=[]),
        SimpleNamespace(symbol="LMT", mainline="M5", position_pct=8.0, category="hedge", conviction_tier="B", execution_status="ACTIVE", cap_reasons=[]),
        SimpleNamespace(symbol="AMZN", mainline="INDEPENDENT", position_pct=7.0, category="core", conviction_tier="A", execution_status="ACTIVE", cap_reasons=[]),
        SimpleNamespace(symbol="CEG", mainline="M5", position_pct=4.0, category="core", conviction_tier="B", execution_status="ACTIVE", cap_reasons=[]),
        SimpleNamespace(symbol="PANW", mainline="M4", position_pct=3.0, category="core", conviction_tier="B", execution_status="ACTIVE", cap_reasons=[]),
        SimpleNamespace(symbol="ANET", mainline="M3", position_pct=1.0, category="core", conviction_tier="B", execution_status="ACTIVE", cap_reasons=[]),
        SimpleNamespace(symbol="AVGO", mainline="M2", position_pct=1.0, category="core", conviction_tier="B", execution_status="ACTIVE", cap_reasons=[]),
    ]


def _vps_mainlines(base_mainlines: list[MainlineItem]) -> list[MainlineItem]:
    specs = [
        ("M1", "ARQQ", 23.92, 19.26),
        ("M2", "AVGO", 404.0, 355.58),
        ("M3", "COHR", 300.0, 259.70),
        ("M4", "PANW", 200.0, 180.0),
        ("M5", "XLU", 85.0, 78.0),
    ]
    return [
        bm.model_copy(update={"id": mid, "anchor_sym": anc, "accel": acc, "flip": flp})
        for bm, (mid, anc, acc, flp) in zip(base_mainlines, specs)
    ]


def test_stance_conserves_all_mainlines_including_m3_and_auditor_blocks_missing() -> None:
    now_utc = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)
    decision = evaluate_governance_window(now_utc, has_prev_state=False)
    draft = build_deterministic_draft(bundle, None, decision)
    base_state = draft_to_state_response(draft, bundle, decision)

    setups = _vps_33pct_setups()
    mainlines = _vps_mainlines(base_state.mainlines)
    broken_stance = (
        "当前配置 33%（XLU 9% + LMT 8% + AMZN 7% + CEG 4% + PANW 3% + ANET 1% + AVGO 1% · "
        "M5(21%)/M4(3%)/M2(1%)/独立(7%)）· 主线进攻盯盘（M1 ARQQ 破$23.92/守$19.26 / "
        "M2 AVGO 破$404.00/守$355.58 / M3 COHR 破$300.00/守$259.70）"
    )
    meta = base_state.meta.model_copy(update={"stance": broken_stance})

    reconciled_meta = _sync_stance_with_setups(
        meta,
        setups,
        mainlines=mainlines,
        engine_mode="deepseek",
        portfolio_pct=33,
    )
    fixed_stance = reconciled_meta.stance
    assert "当前配置 33%" in fixed_stance
    for token in ("M5(21%)", "M4(3%)", "M2(1%)", "M3(1%)", "独立(7%)"):
        assert token in fixed_stance

    ok_fixed, errs_fixed = audit_stance_allocation_conservation(fixed_stance, setups)
    assert ok_fixed is True
    assert errs_fixed == []

    # Deleting M3(1%) must be caught deterministically by both helper and auditor.audit_and_repair_state
    ok_broken, errs_broken = audit_stance_allocation_conservation(broken_stance, setups)
    assert ok_broken is False
    assert any("M3(1%)" in e for e in errs_broken)
    assert any("32%" in e and "33%" in e for e in errs_broken)
    mapped_setups = [
        ResearchSetup(
            symbol=s.symbol,
            name=s.symbol,
            mainline=s.mainline,
            category="hedge" if s.category == "hedge" else "leader",
            category_label="防守" if s.category == "hedge" else "主线龙头",
            summary=f"{s.symbol} 测试配置",
            valuation=SetupValuation(note="离线回放测试"),
            source_url=f"https://finance.yahoo.com/quote/{s.symbol}",
            evidence_status="available",
            scenario_note="离线回放",
            position_pct=s.position_pct,
        )
        for s in setups
    ]
    good_state = base_state.model_copy(
        update={
            "meta": base_state.meta.model_copy(update={"stance": fixed_stance}),
            "setups": mapped_setups,
        }
    )
    _, good_report = audit_and_repair_state(good_state, bundle, engine_mode="deepseek", model_used="deepseek-flash")
    good_dim6 = next(c for c in good_report.checks if c.dim == "定量一致性与防幻觉")
    assert good_dim6.passed is True

    bad_state = base_state.model_copy(
        update={
            "meta": base_state.meta.model_copy(update={"stance": broken_stance}),
            "setups": mapped_setups,
        }
    )
    _, report = audit_and_repair_state(bad_state, bundle, engine_mode="deepseek", model_used="deepseek-flash")
    assert len(report.checks) == 6
    assert report.passed is False
    dim6 = next(c for c in report.checks if c.dim == "定量一致性与防幻觉")
    assert dim6.passed is False
    assert "M3" in dim6.detail or "32%" in dim6.detail


def test_prefix_cache_orders_sec_4b_before_sec_8_losslessly() -> None:
    assert (
        _PREFIX_CACHE_SECTION_RANK["4b"]
        < _PREFIX_CACHE_SECTION_RANK["7"]
        < _PREFIX_CACHE_SECTION_RANK["8"]
        < _PREFIX_CACHE_SECTION_RANK["10"]
        < _PREFIX_CACHE_SECTION_RANK["4c"]
        < _PREFIX_CACHE_SECTION_RANK["6"]
        < _PREFIX_CACHE_SECTION_RANK["4"]
    )
    raw_briefing = "\n\n".join(
        [
            "=== 1. 实时总览 ===\nSEC1_BODY",
            "=== 6. 6x6 跨资产相关性矩阵与30D剪刀差 ===\nSEC6_BODY_INTRADAY_TAIL",
            "=== 8. SEC 最新公告 ===\nSEC8_BODY_DYNAMIC",
            "=== 4c. 静态量化扩展 ===\nSEC4C_BODY_STATIC",
            "=== 7. 宏观基线 ===\nSEC7_BODY",
            "=== 4b. 全天静态量化画像 ===\nSEC4B_BODY_STATIC",
            "=== 10. 静态行业映射 ===\nSEC10_BODY",
        ]
    )
    ordered = _order_briefing_for_prefix_cache(raw_briefing, allow_structural_rebalance=True)
    i4b = ordered.index("=== 4b. 全天静态量化画像 ===")
    i7 = ordered.index("=== 7. 宏观基线 ===")
    i8 = ordered.index("=== 8. SEC 最新公告 ===")
    i10 = ordered.index("=== 10. 静态行业映射 ===")
    i4c = ordered.index("=== 4c. 静态量化扩展 ===")
    i6 = ordered.index("=== 6. 6x6 跨资产相关性矩阵与30D剪刀差 ===")
    i1 = ordered.index("=== 1. 实时总览 ===")
    assert 0 < i4b < i7 < i8 < i10 < i4c < i6 < i1
    for body in (
        "SEC10_BODY",
        "SEC4B_BODY_STATIC",
        "SEC4C_BODY_STATIC",
        "SEC6_BODY_INTRADAY_TAIL",
        "SEC8_BODY_DYNAMIC",
        "SEC7_BODY",
        "SEC1_BODY",
    ):
        assert body in ordered


def test_news_fake_tickers_filtered_and_404_logs_downgraded(caplog: pytest.LogCaptureFixture) -> None:
    wires = [
        "Regulators debate $NBBO execution quality, (NBBO) reforms, IMF $SDR basket (SDR), and $DRC cobalt rules (DRC).",
        "AI rally lifts $NVDA, optical play $COHR, and memory leader $MU after earnings.",
    ]
    found = discover_catalyst_symbols(set(), wires, [], max_count=10)
    syms = {sp.sym for sp in found}
    for fake in ("NBBO", "SDR", "DRC"):
        assert fake not in syms
    for real in ("NVDA", "COHR", "MU"):
        assert real in syms

    # Verify yfinance ERROR log filter downgrades 404/delisted only when quiet flag is enabled
    _install_yfinance_log_filter()
    yf_logger = logging.getLogger("yfinance")
    assert any(isinstance(f, _YFinanceNotFoundDowngradeFilter) for f in yf_logger.filters)
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        _YF_QUIET_TLS.quiet = True
        try:
            yf_logger.error("$NBBO: possibly delisted; no price data found (404)")
        finally:
            _YF_QUIET_TLS.quiet = False
    error_records = [r for r in caplog.records if r.levelno >= logging.ERROR and "NBBO" in r.getMessage()]
    assert error_records == []

    # Verify HTTP 404 on speculative news symbol skips redundant yfinance fallback and emits no ERROR/WARNING
    class _Client404:
        async def get(self, *_args, **_kwargs):
            return httpx.Response(404, request=httpx.Request("GET", "https://example.com"))

    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        patch("src.ingestion.market_data._yfinance_fallback_sync") as yf_mock,
    ):
        res = asyncio.run(
            _fetch_single_symbol(
                _Client404(),  # type: ignore[arg-type]
                asyncio.Semaphore(1),
                SymbolSpec("FAKEZZ", "FAKEZZ", "equity_catalyst", region="US"),
                market_session="REGULAR",
                now_utc=datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc),
                downgrade_not_found_log=True,
            )
        )
    assert res.quote is not None and res.quote.source == "unavailable"
    yf_mock.assert_not_called()
    bad_logs = [r for r in caplog.records if r.levelno >= logging.WARNING and "FAKEZZ" in r.getMessage()]
    assert bad_logs == []


def test_discover_catalyst_symbols_blocks_crypto_cashtags() -> None:
    crypto_stopwords = {
        "BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "AVAX", "LINK", "DOT",
        "QNT", "SUI", "TON", "PEPE", "SHIB", "HBAR", "LTC", "BCH", "UNI", "AAVE",
        "NEAR", "APT", "ARB", "XLM", "TRX", "ATOM", "ETC", "FIL",
    }
    assert crypto_stopwords.issubset(_NON_EQUITY_STOPWORDS)
    assert crypto_stopwords.isdisjoint(SYMBOL_SPEC_MAP.keys())
    assert crypto_stopwords.isdisjoint(_CATALYST_TICKER_CATALOG.keys())

    wires = ["Weekend rally in $BTC, $SOL and $QNT lifts sentiment"]
    found = discover_catalyst_symbols(set(), wires, [], max_count=10)
    syms = {sp.sym for sp in found}
    assert "BTC" not in syms
    assert "SOL" not in syms
    assert "QNT" not in syms


def test_enrich_snapshot_with_catalysts_blocks_illiquid_speculative_shells() -> None:
    now_utc = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
    market: MarketSnapshot = _make_test_bundle(now_utc).market
    for sym in ("SHLL", "NOVL", "LIQD"):
        assert sym not in market.series_map
        assert sym not in SYMBOL_SPEC_MAP
        assert sym not in _CATALYST_TICKER_CATALOG
        assert sym not in _NON_EQUITY_STOPWORDS

    dates = ["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]
    fixture_series = {
        "SHLL": SymbolSeries(
            spec=SymbolSpec("SHLL", "SHLL", "equity_catalyst", region="US"),
            dates=dates,
            closes=[10.0] * 5,
            volumes=[20_000.0] * 5,  # 5D avg dollar volume = $200,000 (< $5,000,000)
            quote=QuoteItem(sym="SHLL", name="SHLL", price=10.0, chg=1.2, source="yahoo_v8", tsUtc="2026-12-19T10:00:00Z"),
        ),
        "NOVL": SymbolSeries(
            spec=SymbolSpec("NOVL", "NOVL", "equity_catalyst", region="US"),
            dates=dates,
            closes=[25.0] * 5,
            volumes=[],  # missing volume series
            quote=QuoteItem(sym="NOVL", name="NOVL", price=25.0, chg=2.5, source="yahoo_v8", tsUtc="2026-12-19T10:00:00Z"),
        ),
        "LIQD": SymbolSeries(
            spec=SymbolSpec("LIQD", "LIQD", "equity_catalyst", region="US"),
            dates=dates,
            closes=[50.0] * 5,
            volumes=[100_000.0] * 5,  # 5D avg dollar volume = $5,000,000 (>= $5,000,000)
            quote=QuoteItem(sym="LIQD", name="LIQD", price=50.0, chg=3.1, source="yahoo_v8", tsUtc="2026-12-19T10:00:00Z"),
        ),
    }

    async def _fake_fetch(_client, _sem, sp: SymbolSpec, **_kwargs):
        return fixture_series[sp.sym]

    requested_val_syms: list[str] = []

    async def _fake_vals(_client, _market_date, *, target_specs=None):
        requested_val_syms.extend(sp.sym for sp in (target_specs or ()))
        return {}

    async def _fake_15m(*_args, **_kwargs):
        return {}, {}

    with (
        patch("src.ingestion.market_data._fetch_single_symbol", side_effect=_fake_fetch),
        patch("src.ingestion.market_data._fetch_equity_valuations", side_effect=_fake_vals),
        patch("src.ingestion.market_data._enrich_intraday_15m_paths", side_effect=_fake_15m),
    ):
        enriched = asyncio.run(
            enrich_snapshot_with_catalysts(
                market,
                ["Breaking movers: $SHLL, $NOVL and $LIQD react to news"],
                now_utc=now_utc,
                max_count=10,
            )
        )

    cat_syms = {q.sym for q in enriched.catalyst_quotes}
    live_syms = {q.sym for q in enriched.live.quotes}
    for blocked in ("SHLL", "NOVL"):
        assert blocked not in enriched.series_map
        assert blocked not in cat_syms
        assert blocked not in live_syms
        assert blocked not in requested_val_syms
    assert "LIQD" in enriched.series_map
    assert "LIQD" in cat_syms
    assert "LIQD" in live_syms
    assert "LIQD" in requested_val_syms
