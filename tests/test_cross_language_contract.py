"""Cross-language API contract gate between Python FastAPI backend and Cloudflare Worker.

Validates core invariants on /api/state, /api/live, and /api/health, proves each
invariant catches violations, and exports canonical deterministic contract fixtures to
tests/fixtures/contract_{state,live,health}.json consumed by tests/worker_regressions.cjs.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from src.config import ALL_SYMBOLS
from src.ingestion import IngestionBundle
from src.ingestion.fast_live import parse_cnbc_live_quote
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.ingestion.news_aggregator import AggregatedNews, RawWireItem
from src.ingestion.primary_sources import (
    PrimarySignals,
    build_holiday_safe_calendar,
    build_macro_proxies,
)
from src.models.schemas import (
    HealthResponse,
    LinkageTrend,
    LinkageTrendSeries,
    LiveResponse,
    NewsItem,
    NewsResponse,
    QuoteItem,
    RotationAsset,
    StateResponse,
    is_valid_positive_price,
)
from src.pipeline import run_pipeline
from src.research.auditor import _extract_syms_any_sep, audit_and_repair_state
from src.server import ServerHealthResponse, app, reset_server_caches

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
CONTRACT_STATE_PATH = FIXTURES_DIR / "contract_state.json"
CONTRACT_LIVE_PATH = FIXTURES_DIR / "contract_live.json"
CONTRACT_HEALTH_PATH = FIXTURES_DIR / "contract_health.json"

_PLACEHOLDER_BENCHMARKS = frozenset({"QQQ", "SPY"})
_TICKER_RE = re.compile(r"\b[A-Z]{1,5}\b")


def _extract_candidate_syms(stocks_text: str) -> list[str]:
    syms = _extract_syms_any_sep(stocks_text)
    if syms:
        return syms
    return [m.group(0) for m in _TICKER_RE.finditer(stocks_text or "")]


def assert_mainlines_members_in_fresh_quote_pool(state: StateResponse, live: LiveResponse) -> None:
    """Invariant 1: M1-M5 anchors and constituent stocks 100% exist in live quote pool & are fresh."""
    mainline_ids = [m.id for m in state.mainlines]
    assert mainline_ids == ["M1", "M2", "M3", "M4", "M5"], f"Expected M1-M5, got {mainline_ids}"
    quote_map = {q.sym.upper(): q for q in live.quotes}

    missing: list[str] = []
    stale_or_invalid: list[str] = []
    for m in state.mainlines:
        members = list(dict.fromkeys([m.anchor_sym.upper(), *_extract_syms_any_sep(m.stocks)]))
        assert members, f"{m.id} must declare anchor and constituent stocks"
        for sym in members:
            q = quote_map.get(sym)
            if q is None:
                missing.append(f"{m.id}:{sym}")
                continue
            if q.isStale is True or not is_valid_positive_price(q.price):
                stale_or_invalid.append(f"{m.id}:{sym}(isStale={q.isStale}, price={q.price})")

    assert not missing, f"Mainline symbols missing from live quote pool: {missing}"
    assert not stale_or_invalid, f"Mainline symbols stale or invalid in live quote pool: {stale_or_invalid}"


def assert_candidates_non_placeholder_and_diverse_coords(state: StateResponse) -> None:
    """Invariant 2: C1-C6 must not all fall back to QQQ/SPY and must have >=3 unique (r5, r20) coords."""
    assert len(state.candidates) == 6, f"Expected 6 candidates (C1-C6), got {len(state.candidates)}"
    assert [c.id for c in state.candidates] == [f"C{i}" for i in range(1, 7)]

    non_placeholder_cards = 0
    coords: set[tuple[float, float]] = set()
    for c in state.candidates:
        syms = set(_extract_candidate_syms(c.stocks))
        if syms and not syms.issubset(_PLACEHOLDER_BENCHMARKS):
            non_placeholder_cards += 1
        assert math.isfinite(c.r5) and math.isfinite(c.r20)
        coords.add((round(float(c.r5), 4), round(float(c.r20), 4)))

    assert non_placeholder_cards >= 1, (
        "All C1-C6 candidates fell back to QQQ/SPY placeholders; expected real thematic stocks"
    )
    assert len(coords) >= 3, (
        f"Expected >=3 distinct (r5, r20) coordinate pairs across C1-C6, got {len(coords)}: {sorted(coords)}"
    )


def assert_non_intraday_prefers_extended_quote(live: LiveResponse) -> None:
    """Invariant 3: Non-INTRADAY session with extended prints exposes live ahPrice & ahTradeDate."""
    assert live.marketSession != "INTRADAY", f"Contract snapshot expects non-INTRADAY session, got {live.marketSession}"
    ext_quotes = [q for q in live.quotes if q.ahPrice is not None]
    assert ext_quotes, f"Non-INTRADAY ({live.marketSession}) live payload must retain extended-session quotes"
    for q in ext_quotes:
        assert is_valid_positive_price(q.ahPrice), f"{q.sym} has invalid ahPrice={q.ahPrice}"
        assert q.ahTradeDate is not None and re.fullmatch(r"\d{4}-\d{2}-\d{2}", q.ahTradeDate), (
            f"{q.sym} missing valid ISO ahTradeDate: {q.ahTradeDate!r}"
        )
        assert q.ahSession in {"NIGHT_SESSION", "PRE_MARKET", "AFTER_HOURS"}, (
            f"{q.sym} invalid ahSession: {q.ahSession!r}"
        )


def assert_partial_audit_summary_includes_failed_dims(passed_count: int, summary_text: str, expected_dims: list[str]) -> None:
    """Invariant 4: When self-audit < 6/6, summary_text must explicitly list failed dimensions."""
    assert passed_count < 6
    assert f"{passed_count}/6" in summary_text, f"Expected '{passed_count}/6' in summary_text: {summary_text!r}"
    assert "未过维度:" in summary_text, f"Missing '未过维度:' breakdown in summary_text: {summary_text!r}"
    for dim in expected_dims:
        assert dim in summary_text, f"Failed dimension {dim!r} missing from summary_text: {summary_text!r}"


def _build_contract_bundle() -> IngestionBundle:
    """Deterministic PRE_MARKET bundle with diverse (r5, r20) coords and extended quotes."""
    now_utc = datetime(2026, 11, 27, 13, 15, 0, tzinfo=timezone.utc)  # 08:15 ET (PRE_MARKET)
    now_iso = "2026-11-27T13:15:00Z"
    quotes: list[QuoteItem] = []
    series_map: dict[str, SymbolSeries] = {}
    symbol_sparks: dict[str, list[float]] = {}

    seen_syms: set[str] = set()
    unique_specs = [s for s in ALL_SYMBOLS if not (s.sym in seen_syms or seen_syms.add(s.sym))]
    for idx, spec in enumerate(unique_specs):
        px = round(80.0 + idx * 7.5, 2)
        r5 = round(((idx * 17) % 29 - 11) * 0.45, 2)
        r20 = round(((idx * 23) % 41 - 15) * 0.6, 2)
        is_equity = not spec.sym.startswith("^") and not spec.sym.endswith(("=F", "-USD"))
        ah_px = round(px * (1.0 + (0.012 if idx % 2 == 0 else -0.008)), 2) if is_equity else None
        ah_chg = (1.2 if idx % 2 == 0 else -0.8) if is_equity else None
        q_item = QuoteItem(
            sym=spec.sym,
            name=spec.name,
            price=px,
            chg=round(((idx % 7) - 3) * 0.55, 2),
            ahPrice=ah_px,
            ahChg=ah_chg,
            ahSession="PRE_MARKET" if is_equity else None,
            ahTradeDate="2026-11-27" if is_equity else None,
            ahSource="cnbc_pre" if is_equity else None,
            ahTsUtc=now_iso if is_equity else None,
            r5=r5,
            r20=r20,
            source="yahoo_v8",
            tsUtc=now_iso,
            fetchedAtUtc=now_iso,
            isStale=False,
        )
        quotes.append(q_item)
        closes = [round(px * (0.90 + i * 0.0035 + (idx % 5) * 0.001), 2) for i in range(30)]
        series_map[spec.sym] = SymbolSeries(
            spec=spec,
            dates=[f"2026-10-{i + 1:02d}" for i in range(30)],
            closes=closes,
            quote=q_item,
        )
        symbol_sparks[spec.sym] = [round(px * (0.96 + i * 0.004), 2) for i in range(11)]

    live = LiveResponse(
        updatedAt="2026/11/27 21:15:00 UTC+8",
        updatedAtEt="11-27 08:15 ET",
        batchUpdatedAt="2026/11/27 21:15:00 UTC+8",
        batchUpdatedAtEt="11-27 08:15 ET",
        marketSession="PRE_MARKET",
        count=len(quotes),
        staleCount=0,
        quotes=quotes,
    )
    market = MarketSnapshot(
        fetched_at_utc=now_utc,
        live=live,
        series_map=series_map,
        spark_labels=[f"D-{10 - i}" for i in range(10)] + ["Now"],
        symbol_sparks=symbol_sparks,
        corr_labels=["SPY", "QQQ", "TLT", "GLD", "NVDA", "BTC"],
        corr_matrix=[[1.0 if i == j else 0.25 for j in range(6)] for i in range(6)],
        linkage_trend=LinkageTrend(
            labels=["11-21", "11-24", "11-25", "11-26", "11-27"],
            series=[
                LinkageTrendSeries(sym="XLP", label="防御消费 XLP", values=[0.0, 0.3, 0.7, 1.0, 1.2]),
                LinkageTrendSeries(sym="TLT", label="20Y美债 TLT", values=[0.0, 0.2, 0.5, 0.6, 0.8]),
                LinkageTrendSeries(sym="GC=F", label="黄金 GC=F", values=[0.0, 0.4, 0.9, 1.3, 1.7]),
                LinkageTrendSeries(sym="^GSPC", label="标普500", values=[0.0, 0.3, 0.6, 1.1, 1.4]),
                LinkageTrendSeries(sym="NVDA", label="英伟达 NVDA", values=[0.0, 1.1, 2.0, 2.4, 3.1]),
            ],
        ),
        rotation_assets=[
            RotationAsset(sym="NVDA", name="英伟达", group="M1", r5=4.2, r20=11.5),
            RotationAsset(sym="AVGO", name="博通", group="M1", r5=3.1, r20=8.4),
            RotationAsset(sym="TLT", name="20Y+美债 ETF", group="M3", r5=0.9, r20=2.0),
            RotationAsset(sym="XLP", name="必需消费 ETF", group="M4", r5=1.3, r20=3.1),
            RotationAsset(sym="BTC-USD", name="比特币", group="M5", r5=-1.2, r20=4.5),
        ],
    )
    primary = PrimarySignals(
        fetched_at_utc=now_utc,
        sec_filings=[],
        macro_proxies=build_macro_proxies(market, now_utc),
        calendar_events=build_holiday_safe_calendar(now_utc, []),
    )
    news_resp = NewsResponse(
        updatedAt="2026/11/27 21:15:00 UTC+8",
        count=1,
        items=[
            NewsItem(
                event_id="evt-contract-001",
                title="英伟达数据中心算力需求保持强劲",
                summary="对应 M1 算力主线：AI 服务器资本开支维持高位。",
                tag="M1 算力",
                source="华尔街见闻",
                pubDate="2026-11-27 21:05 UTC+8",
                link="https://wallstreetcn.com/articles/3700001",
            )
        ],
    )
    news = AggregatedNews(
        fetched_at_utc=now_utc,
        response=news_resp,
        raw_items=[
            RawWireItem(
                event_id="evt-contract-001",
                title="英伟达数据中心算力需求保持强劲",
                summary="对应 M1 算力主线：AI 服务器资本开支维持高位。",
                tag="M1 算力",
                source="华尔街见闻",
                tier="L1_WIRE_ZH",
                lang="zh",
                pub_dt_utc=now_utc,
                pub_date_cn="2026-11-27 21:05 UTC+8",
                link="https://wallstreetcn.com/articles/3700001",
                score=10,
            )
        ],
        feed_status={"wscn_us_stock": 1},
    )
    return IngestionBundle(
        fetched_at_utc=now_utc,
        market=market,
        primary=primary,
        news=news,
    )


def _write_deterministic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if path.is_file() and path.read_text(encoding="utf-8") == rendered:
        return
    path.write_text(rendered, encoding="utf-8", newline="\n")


def test_shared_api_contract_invariants_and_export_fixtures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DESK_SCHEDULER_ENABLED", "0")
    reset_server_caches()

    bundle = _build_contract_bundle()
    with patch("src.pipeline.run_ingestion", new=AsyncMock(return_value=bundle)):
        asyncio.run(
            run_pipeline(
                data_dir=tmp_path,
                use_llm=False,
                force_rebalance=False,
                publish_kv=False,
                include_screener=False,
                now_utc=bundle.fetched_at_utc,
            )
        )

    with patch("src.server.fetch_fast_live", new=AsyncMock(return_value=bundle.market.live)):
        with TestClient(app) as client:
            r_state = client.get("/api/state?force=1")
            r_live = client.get("/api/live")
            r_health = client.get("/api/health")

    assert r_state.status_code == 200
    assert r_live.status_code == 200
    assert r_health.status_code == 200

    state_payload = r_state.json()
    live_payload = r_live.json()
    health_payload = r_health.json()

    state = StateResponse.model_validate(state_payload)
    live = LiveResponse.model_validate(live_payload)
    health = ServerHealthResponse.model_validate(health_payload)
    HealthResponse.model_validate(health_payload)

    assert health.ok is True
    assert health.quotesCount == live.count == len(bundle.market.live.quotes)
    assert health.stateUpdatedAt is not None
    assert state_payload.get("build_meta", {}).get("build_sha") == health_payload.get("build_sha")
    assert state_payload.get("build_meta", {}).get("build_sha") != "local"

    # Enforce cross-endpoint contract invariants 1-3
    assert_mainlines_members_in_fresh_quote_pool(state, live)
    assert_candidates_non_placeholder_and_diverse_coords(state)
    assert_non_intraday_prefers_extended_quote(live)

    # Normalize wall-clock & git-sha fields in exported snapshots so re-runs are byte-stable
    stable_state = dict(state_payload)
    if isinstance(stable_state.get("build_meta"), dict):
        stable_state["build_meta"] = {**stable_state["build_meta"], "build_sha": "contract-fixture"}
    stable_health = dict(health_payload)
    stable_health["serverTimeUtc"] = "2026-11-27T13:15:05Z"
    stable_health["stateAgeMinutes"] = 0
    stable_health["liveAgeSeconds"] = 5
    stable_health["build_sha"] = "contract-fixture"
    ServerHealthResponse.model_validate(stable_health)

    _write_deterministic_json(CONTRACT_STATE_PATH, stable_state)
    _write_deterministic_json(CONTRACT_LIVE_PATH, live_payload)
    _write_deterministic_json(CONTRACT_HEALTH_PATH, stable_health)


def test_non_intraday_cnbc_parser_prefers_live_extended_price_and_date() -> None:
    """Invariant 3 unit check: non-INTRADAY CNBC quote keeps live extended price and trade date."""
    item = {
        "code": "0",
        "last": "140.00",
        "change_pct": "0.50%",
        "curmktstatus": "PRE_MKT",
        "last_time": "2026-11-26T16:00:00-0500",
        "ExtendedMktQuote": {
            "type": "PRE_MKT",
            "last": "143.25",
            "change_pct": "2.32%",
            "last_time": "2026-11-27T08:12:00-0500",
        },
    }
    q = parse_cnbc_live_quote(
        item,
        "NVDA",
        "英伟达",
        "2026-11-27T13:15:00+00:00",
        is_premarket=True,
        market_session="PRE_MARKET",
    )
    assert q is not None
    assert q.ahPrice == 143.25
    assert q.ahChg == 2.32
    assert q.ahSession == "PRE_MARKET"
    assert q.ahTradeDate == "2026-11-27"


def test_partial_self_audit_summary_lists_failed_dimensions() -> None:
    """Invariant 4: Self-audit < 6/6 must include specific failed dimension details in summary_text."""
    bundle = _build_contract_bundle()
    base_state = StateResponse.model_validate(json.loads(CONTRACT_STATE_PATH.read_text(encoding="utf-8")))
    # Break mainlines count (drop M5) and drop candidates so audit scores < 6/6
    broken = base_state.model_copy(
        update={
            "mainlines": base_state.mainlines[:4],
            "candidates": [],
        }
    )
    audited_state, report = audit_and_repair_state(broken, bundle, engine_mode="deterministic_fallback")
    passed_count = sum(1 for c in report.checks if c.passed)
    failed_dims = [c.dim for c in report.checks if not c.passed]
    assert failed_dims, "Expected at least one failed audit dimension for broken state"
    assert_partial_audit_summary_includes_failed_dims(
        passed_count,
        report.summary,
        expected_dims=failed_dims,
    )
    assert audited_state.meta.self_review == report.summary


def test_contract_invariants_reject_violations() -> None:
    """Prove invariants 1 & 2 actively reject stale/missing members and placeholder candidates."""
    state = StateResponse.model_validate(json.loads(CONTRACT_STATE_PATH.read_text(encoding="utf-8")))
    live = LiveResponse.model_validate(json.loads(CONTRACT_LIVE_PATH.read_text(encoding="utf-8")))

    # Violation 1: mark M1 anchor stale in live pool
    m1_anchor = state.mainlines[0].anchor_sym.upper()
    stale_live = live.model_copy(
        update={
            "quotes": [
                q.model_copy(update={"isStale": True}) if q.sym.upper() == m1_anchor else q
                for q in live.quotes
            ]
        }
    )
    with pytest.raises(AssertionError, match="stale or invalid"):
        assert_mainlines_members_in_fresh_quote_pool(state, stale_live)

    # Violation 2a: all C1-C6 collapse to QQQ/SPY placeholder
    placeholder_state = state.model_copy(
        update={
            "candidates": [
                c.model_copy(update={"stocks": "QQQ:占位, SPY:占位"})
                for c in state.candidates
            ]
        }
    )
    with pytest.raises(AssertionError, match="QQQ/SPY placeholders"):
        assert_candidates_non_placeholder_and_diverse_coords(placeholder_state)

    # Violation 2b: fewer than 3 distinct (r5, r20) coordinates across C1-C6
    collapsed_coords_state = state.model_copy(
        update={
            "candidates": [
                c.model_copy(update={"r5": 1.0 if i < 3 else 2.0, "r20": 3.0 if i < 3 else 4.0})
                for i, c in enumerate(state.candidates)
            ]
        }
    )
    with pytest.raises(AssertionError, match="distinct \\(r5, r20\\)"):
        assert_candidates_non_placeholder_and_diverse_coords(collapsed_coords_state)
