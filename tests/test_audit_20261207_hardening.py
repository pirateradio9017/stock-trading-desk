"""Regression tests for 2026-12-07 deep audit P0/P1/P2 fixes across Trading Desk."""

from __future__ import annotations

import asyncio
import json
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from src.config import TZ_CN, format_cn_timestamp
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.ingestion.primary_sources import _FRED_SERIES
from src.models.schemas import (
    AnalyticsData,
    CalendarEvent,
    CandidateItem,
    HistoryEntry,
    LinkageStory,
    LinkageTrend,
    LinkageTrendSeries,
    LiveResponse,
    MacroDimItem,
    MainlineItem,
    MetaInfo,
    NewsResponse,
    QuoteItem,
    RedTeamReview,
    RotationAsset,
    SetupValuation,
    StateResponse,
)
from src.research import analyst, auditor
from src.research.macro_regime_signals import evaluate_yield_curve_regime
from src.research.setups import (
    _build_valuation_tag_and_score,
    _validate_setup_llm_copy_against_valuation,
)
from src.scheduler import (
    DeskScheduler,
    ResearchRuntimeStatus,
    SchedulerConfig,
    evaluate_research_due,
    extract_benchmark_prices,
)
from src.server import _HotEntry, _news_entry_fresh, app
from scripts.export_audit_bundle import _should_skip, build_audit_bundle


def _make_minimal_quote(sym: str, price: float, *, chg: float = 0.0, ts_utc: str | None = None) -> QuoteItem:
    return QuoteItem(
        sym=sym,
        name=sym,
        price=price,
        chg=chg,
        tsUtc=ts_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def _make_minimal_series(sym: str, category: str, price: float = 100.0) -> SymbolSeries:
    spec = SimpleNamespace(sym=sym, name=sym, category=category, region="US")
    dates = [f"2026-11-{d:02d}" for d in range(1, 26)]
    closes = [price] * len(dates)
    return SymbolSeries(
        spec=spec,
        dates=dates,
        opens=closes,
        highs=[p * 1.01 for p in closes],
        lows=[p * 0.99 for p in closes],
        closes=closes,
        volumes=[1_000_000.0] * len(dates),
        high_52w=price * 1.15,
    )


# ---------------------------------------------------------------------------
# P0-1: auditor.py Dim 5 must not reject calendar events marked invalid_cleared
# ---------------------------------------------------------------------------


def test_auditor_allows_invalid_cleared_calendar_url() -> None:
    now_utc = datetime(2026, 12, 7, 13, 0, tzinfo=timezone.utc)
    ts_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    cn_ts = format_cn_timestamp(now_utc)
    quotes = [
        _make_minimal_quote("NVDA", 140.0, ts_utc=ts_utc),
        _make_minimal_quote("AVGO", 180.0, ts_utc=ts_utc),
        _make_minimal_quote("TSM", 200.0, ts_utc=ts_utc),
        _make_minimal_quote("VST", 150.0, ts_utc=ts_utc),
        _make_minimal_quote("XLE", 90.0, ts_utc=ts_utc),
        *[_make_minimal_quote(f"SYM{k}", 100.0 + k, ts_utc=ts_utc) for k in range(25)],
    ]
    live = LiveResponse(
        updatedAt=cn_ts,
        updatedAtEt="12-07 08:00 ET",
        marketSession="PRE_MARKET",
        count=len(quotes),
        quotes=quotes,
    )
    corr_m = [[1.0 if i == j else 0.2 for j in range(6)] for i in range(6)]
    corr_s = [[20 for _ in range(6)] for _ in range(6)]
    spark_lbls = [f"D{k}" for k in range(1, 12)]
    rot_assets = [
        RotationAsset(sym=sym, name=sym, group="AI", r5=1.0, r20=3.0)
        for sym in ("NVDA", "AVGO", "TSM", "VST", "XLE")
    ]
    lt = LinkageTrend(
        labels=["D1", "D2", "D3", "D4", "D5"],
        series=[
            LinkageTrendSeries(sym="SPY", label="SPY", values=[0.0, 0.5, 1.0, 1.2, 1.5]),
            LinkageTrendSeries(sym="TLT", label="TLT", values=[0.0, -0.2, -0.4, -0.3, -0.5]),
        ],
    )
    market = MarketSnapshot(
        fetched_at_utc=now_utc,
        live=live,
        series_map={},
        valuations={},
        movers=[],
        spark_labels=spark_lbls,
        symbol_sparks={},
        rotation_assets=rot_assets,
        corr_labels=["SPY", "QQQ", "TLT", "GLD", "NVDA", "BTC"],
        corr_matrix=corr_m,
        corr_samples=corr_s,
        linkage_trend=lt,
    )
    primary = SimpleNamespace(
        sec_filings=[],
        edgar_stream=[],
        macro_proxies=[],
        calendar_events=[],
        apac_eu_summary={},
        fred_metrics={},
        fred_history={},
        sec_fundamentals={},
    )
    bundle = SimpleNamespace(
        fetched_at_utc=now_utc,
        market=market,
        news=SimpleNamespace(research_items=[], response=NewsResponse(updatedAt=cn_ts, count=0, items=[])),
        primary=primary,
    )
    valid_url = "https://finance.yahoo.com/quote/NVDA"
    anchors = ["NVDA", "AVGO", "TSM", "VST", "XLE"]
    mainlines = [
        MainlineItem(
            id=f"M{i+1}",
            title=f"主线{i+1}",
            action="核心关注",
            action_tone="sage",
            score=75,
            status="稳健",
            chain="步骤一 | 步骤二 | 步骤三",
            stocks=f"{sym}:龙头, SPY:基准",
            anchor_sym=sym,
            accel=round(q.price * 1.05, 2),
            flip=round(q.price * 0.95, 2),
            spark=[1.0] * 11,
            plain="主线判断",
            summary="主线摘要",
            watch_points="盯盘节点",
            source_url=valid_url,
            ruler_status="anchored",
            first_seen="2026-12-07",
        )
        for i, (sym, q) in enumerate(zip(anchors, quotes))
    ]
    candidates = [
        CandidateItem(
            id=f"C{i+1}",
            tier="watch",
            tier_label="跟踪",
            tone="ochre",
            name=f"候选{i+1}",
            linked_to="M1",
            stocks="NVDA:英伟达",
            r5=1.0,
            r20=3.0,
            first_seen="2026-12-07",
            plain="观察中",
            rule="突破确认",
            history_log="初始",
        )
        for i in range(6)
    ]
    linkage = [
        LinkageStory(pair=f"P{i+1}", corr="+0.20", tone="slate", why="原因", signal="信号")
        for i in range(4)
    ]
    macro = [
        MacroDimItem(
            chain_id=cid,
            title=cid,
            score=50,
            state="中性",
            wind="中性",
            feature="实测",
            plain="宏观实测",
            source_url=valid_url,
        )
        for cid in ("rate", "credit", "sentiment", "compute", "semi_demand")
    ]
    # Unrecognized event with missing/invalid URL -> auditor marks invalid_cleared with source_url=""
    calendar = [
        CalendarEvent(
            day="2026-12-15",
            time="21:30 UTC+8",
            title="某行业闭门峰会",
            desc="行业会议观察",
            tag="行业",
            tone="slate",
            source_url="",
        )
    ]
    state = StateResponse(
        serverSyncedAt=cn_ts,
        meta=MetaInfo(
            updated_at="2026-12-07 21:00 UTC+8",
            updated_at_short="12-07 08:00 ET",
            badge="测试",
            headline="测试导语",
            plain_guide="一句话测试",
            next_gate="下个节点",
            regime="震荡",
            stance="稳健",
            vix_note="正常",
            tnx_note="正常",
            btc_note="正常",
        ),
        mainlines=mainlines,
        candidates=candidates,
        linkage=linkage,
        macro=macro,
        calendar=calendar,
        history=[
            HistoryEntry(
                time="2026-12-07 21:00 UTC+8",
                type="复盘",
                tone="slate",
                title="记录",
                detail="详情",
                lesson="经验",
            )
        ],
        analytics=AnalyticsData(
            sparkLabels=spark_lbls,
            rotationAssets=rot_assets,
            corrLabels=market.corr_labels,
            corrMatrix=corr_m,
            corrSamples=corr_s,
            linkageTrend=lt,
        ),
    )

    repaired, report = auditor.audit_and_repair_state(state, bundle)
    assert repaired.calendar[0].source_url == ""
    assert repaired.calendar[0].url_audit_status == "invalid_cleared"
    dim5 = next(c for c in report.checks if "来源地址" in c.dim)
    assert dim5.passed is True
    assert report.passed is True


# ---------------------------------------------------------------------------
# P0-2: Origin secret must enforce on proxied loopback (Caddy X-Forwarded-For)
# ---------------------------------------------------------------------------


def test_origin_secret_blocks_proxied_loopback_without_secret(monkeypatch) -> None:
    monkeypatch.setenv("DESK_ORIGIN_SECRET", "super-secret-xyz")
    monkeypatch.setenv("DESK_ENABLE_SCHEDULER", "0")

    client = TestClient(app)
    # Direct loopback (no forwarding headers) is allowed
    r_local = client.get("/api/health")
    assert r_local.status_code == 200

    # Proxied through Caddy/Cloudflare (loopback socket + X-Forwarded-For) MUST require secret
    r_proxied_no_secret = client.get("/api/health", headers={"X-Forwarded-For": "203.0.113.9"})
    assert r_proxied_no_secret.status_code == 403

    r_proxied_cf = client.get("/api/health", headers={"CF-Connecting-IP": "198.51.100.7"})
    assert r_proxied_cf.status_code == 403

    r_proxied_ok = client.get(
        "/api/health",
        headers={"X-Forwarded-For": "203.0.113.9", "X-Desk-Origin-Secret": "super-secret-xyz"},
    )
    assert r_proxied_ok.status_code == 200


def test_news_entry_fresh_uses_embedded_updated_at(tmp_path: Path) -> None:
    old_utc = datetime.now(timezone.utc) - timedelta(hours=3)
    old_model = NewsResponse(updatedAt=format_cn_timestamp(old_utc), count=0, items=[])
    fake_path = tmp_path / "news.json"
    fake_path.write_text("{}", encoding="utf-8")
    entry = _HotEntry(
        data_dir=tmp_path,
        model=old_model,
        body=b"{}",
        etag='W/"news-1"',
        file_sig=(1, 1),
        updated_mono=999999999.0,  # brand-new in-memory load
    )
    assert _news_entry_fresh(entry, fake_path, ttl_sec=60.0) is False

    fresh_utc = datetime.now(timezone.utc) - timedelta(seconds=10)
    fresh_model = NewsResponse(updatedAt=format_cn_timestamp(fresh_utc), count=0, items=[])
    entry_fresh = _HotEntry(
        data_dir=tmp_path,
        model=fresh_model,
        body=b"{}",
        etag='W/"news-2"',
        file_sig=(1, 1),
        updated_mono=0.0,
    )
    assert _news_entry_fresh(entry_fresh, fake_path, ttl_sec=60.0) is True


# ---------------------------------------------------------------------------
# P1-1: Scheduler BTC-USD benchmark tracking & restart seeded_only guard
# ---------------------------------------------------------------------------


def test_scheduler_tracks_btc_and_does_not_suppress_stale_state_on_restart() -> None:
    now_utc = datetime(2026, 12, 6, 15, 0, tzinfo=timezone.utc)  # Sunday OFF_HOURS
    stale_sync = format_cn_timestamp(now_utc - timedelta(hours=8))
    live = LiveResponse(
        updatedAt=format_cn_timestamp(now_utc),
        updatedAtEt="12-06 10:00 ET",
        marketSession="OFF_HOURS",
        count=2,
        quotes=[_make_minimal_quote("NQ=F", 21000.0), _make_minimal_quote("BTC-USD", 95000.0)],
    )
    snap = extract_benchmark_prices(live)
    assert "BTC-USD" in snap and snap["BTC-USD"] == 95000.0

    # Simulate process restart: _seed_benchmarks_if_empty seeds from current live.json
    sched = DeskScheduler(
        config=SchedulerConfig(enabled=False, research_idle_min=360, research_quiet_max_age_min=720),
        refresh_live_cb=lambda _p: asyncio.sleep(0),
        refresh_news_cb=lambda: asyncio.sleep(0),
        load_state_cb=lambda: None,
        load_live_cb=lambda: live,
        run_research_cb=lambda *a, **kw: asyncio.sleep(0),
    )
    sched._seed_benchmarks_if_empty()
    assert sched.status.benchmarks_seeded_only is True

    state = SimpleNamespace(serverSyncedAt=stale_sync, calendar=[])
    dec = evaluate_research_due(state, sched.status, now_utc, sched.config, live=live)
    # Must NOT skip stale 8h state with idle_no_material_delta just because restart seeded from live
    assert dec.should_run is True
    assert dec.reason != "idle_no_material_delta"

    # Once a real research cycle commits benchmarks (benchmarks_seeded_only=False), flat market skips
    committed_status = ResearchRuntimeStatus(last_benchmarks=dict(snap), benchmarks_seeded_only=False)
    dec_flat = evaluate_research_due(state, committed_status, now_utc, sched.config, live=live)
    assert dec_flat.should_run is False
    assert dec_flat.reason == "idle_no_material_delta"

    # When BTC-USD moves > 1.2%, quiet delta wakes research!
    live_btc_move = LiveResponse(
        updatedAt=format_cn_timestamp(now_utc),
        updatedAtEt="12-06 10:00 ET",
        marketSession="OFF_HOURS",
        count=2,
        quotes=[_make_minimal_quote("NQ=F", 21000.0), _make_minimal_quote("BTC-USD", 97000.0)],
    )
    dec_btc = evaluate_research_due(state, committed_status, now_utc, sched.config, live=live_btc_move)
    assert dec_btc.should_run is True


# ---------------------------------------------------------------------------
# P1-2: Setup valuation copy grounding across ALL early-return branches
# ---------------------------------------------------------------------------


def test_setup_valuation_grounding_blocks_hallucination_in_early_returns() -> None:
    # 1) Direct validator checks: PE=8.5, missing disc, ETF fabricated PE
    val_missing = SetupValuation(forward_pe=None, forward_pe_discount_pct=None, note="暂无估值")
    ok, reason = _validate_setup_llm_copy_against_valuation("PE=8.5 深度低估", val_missing)
    assert not ok and reason == "fabricated_pe_when_missing"

    ok2, reason2 = _validate_setup_llm_copy_against_valuation("较历史折价30%", val_missing)
    assert not ok2 and reason2 == "fabricated_historical_discount_when_missing"

    val_real = SetupValuation(forward_pe=28.0, forward_pe_discount_pct=-12.0, note="估值溢价")
    ok3, _ = _validate_setup_llm_copy_against_valuation("市盈率=10.0 估值折价", val_real)
    assert not ok3

    # 2) Early-return ETF branch (XLE) must NOT leak fabricated PE llm_val_tag
    xle_series = _make_minimal_series("XLE", "energy_etf", 92.0)
    tag_etf, _ = _build_valuation_tag_and_score(
        series=xle_series,
        valuation=val_missing,
        drawdown=5.0,
        category="hedge",
        quant_profile=None,
        ah_chg=None,
        tnx_yield=4.2,
        llm_val_tag="PE=9.5x 较中位折价25%",
    )
    assert "9.5" not in tag_etf and "折价25%" not in tag_etf

    # 3) Early-return avoid branch must NOT leak fabricated PE llm_val_tag
    nvda_series = _make_minimal_series("NVDA", "equity_ai", 130.0)
    tag_avoid, _ = _build_valuation_tag_and_score(
        series=nvda_series,
        valuation=val_real,
        drawdown=15.0,
        category="avoid",
        quant_profile=None,
        ah_chg=None,
        tnx_yield=4.5,
        llm_val_tag="12x 远期PE 深度低估",
    )
    assert "12x" not in tag_avoid and "深度低估" not in tag_avoid


# ---------------------------------------------------------------------------
# P1-3: Yield curve 3-source consistency (no 19bps contradiction)
# ---------------------------------------------------------------------------


def test_yield_curve_regime_reconciles_fred_y10_y3m_and_spread() -> None:
    assert "DGS3MO" in _FRED_SERIES
    now_utc = datetime(2026, 12, 7, 13, 0, tzinfo=timezone.utc)
    live = LiveResponse(
        updatedAt=format_cn_timestamp(now_utc),
        updatedAtEt="12-07 08:00 ET",
        marketSession="PRE_MARKET",
        count=2,
        quotes=[
            _make_minimal_quote("^TNX", 5.05),
            _make_minimal_quote("^IRX", 4.22),  # Yahoo 3M lags FRED by 19bps
        ],
    )
    market = MarketSnapshot(
        fetched_at_utc=now_utc,
        live=live,
        series_map={},
        valuations={},
        movers=[],
        spark_labels=[],
        symbol_sparks={},
        rotation_assets=[],
        corr_labels=[],
        corr_matrix=[],
        corr_samples=[],
        linkage_trend=AnalyticsData().linkageTrend,
    )
    yc = evaluate_yield_curve_regime(
        market,
        fred_metrics={
            "DGS10": ("2026-12-04", 5.08),
            "DGS2": ("2026-12-04", 4.49),
            "T10Y2Y": ("2026-12-04", 0.59),
            "T10Y3M": ("2026-12-04", 0.67),
        },
    )
    assert yc.y10 == 5.08
    assert yc.spread_10y_3m == 0.67
    assert yc.y3m == 4.41
    assert abs((yc.y10 - yc.y3m) - yc.spread_10y_3m) <= 0.02


# ---------------------------------------------------------------------------
# P1-4: Red-team verifier env unification & 429 prompt isolation
# ---------------------------------------------------------------------------


def test_red_team_verifier_respects_env_and_force_enable(monkeypatch) -> None:
    monkeypatch.setenv("DESK_ENABLE_RED_TEAM_VERIFIER", "0")
    monkeypatch.delenv("DESK_ENABLE_VERIFIER", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-ds")

    res = asyncio.run(
        analyst.run_red_team_verifier(
            SimpleNamespace(),
            SimpleNamespace(),
            SimpleNamespace(),
            primary_engine="deepseek",
            force_enable=False,
        )
    )
    assert res is None

    # With force_enable=True, it should attempt the verifier call instead of returning None immediately
    called = {"n": 0}

    def _fake_gem(*args, **kwargs):
        called["n"] += 1
        return analyst._DraftRedTeamReview(verdict="PASS", summary="这是一条足够长的红队冷审结论。", challenges=[])

    now_utc = datetime(2026, 12, 7, 13, 0, tzinfo=timezone.utc)
    fake_bundle = SimpleNamespace(
        fetched_at_utc=now_utc,
        market=SimpleNamespace(get_quote=lambda _s: None, series_map={}, live=SimpleNamespace(quotes=[], marketSession="PRE_MARKET")),
        primary=SimpleNamespace(fred_metrics={}),
    )
    fake_state = SimpleNamespace(
        meta=SimpleNamespace(headline="h", plain_guide="p", next_gate="n"),
        mainlines=[],
        quant_alerts=[],
    )
    fake_dec = SimpleNamespace(market_session="PRE_MARKET", window="ACTIVE")
    with patch.object(analyst, "_call_gemini_verifier_sync", side_effect=_fake_gem), patch.object(
        analyst, "evaluate_macro_environment", return_value=SimpleNamespace(label="中性", breadth_above_bbi_pct=None, breadth_above_ma50_pct=None)
    ):
        res_forced = asyncio.run(
            analyst.run_red_team_verifier(
                fake_state,
                fake_bundle,
                fake_dec,
                primary_engine="deepseek",
                force_enable=True,
            )
        )
    assert called["n"] == 1
    assert isinstance(res_forced, RedTeamReview)


def test_429_transport_error_does_not_pollute_fallback_prompt(monkeypatch) -> None:
    monkeypatch.setenv("DESK_LLM_PROVIDER", "gemini_first")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gem")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-ds")
    monkeypatch.setenv("DEEPSEEK_USE_PRO_FOR_REBALANCE", "0")

    prompts_seen: list[str] = []

    def _fail_429(*args, **kwargs):
        prompts_seen.append(args[2])
        req = httpx.Request("POST", "https://example.invalid")
        resp = httpx.Response(429, request=req)
        raise httpx.HTTPStatusError("429 Too Many Requests", request=req, response=resp)

    def _capture_ds(*args, **kwargs):
        prompts_seen.append(args[2])
        raise ValueError("stop_after_capture")

    fake_bundle = SimpleNamespace(
        fetched_at_utc=datetime(2026, 12, 7, 13, 0, tzinfo=timezone.utc),
        market=SimpleNamespace(live=SimpleNamespace(quotes=[], marketSession="PRE_MARKET", session_rotation=None)),
        primary=SimpleNamespace(sec_filings=[], macro_proxies=[], calendar_events=[]),
        news=SimpleNamespace(research_items=[]),
    )
    fake_dec = SimpleNamespace(market_session="PRE_MARKET", window="ACTIVE", allow_structural_rebalance=False)

    with patch.object(analyst, "build_research_context", return_value="CLEAN_BRIEFING"), patch.object(
        analyst, "_resolve_gemini_attempt_plan", return_value=[("gemini-test", 10.0)]
    ), patch.object(
        analyst, "_resolve_deepseek_attempt_plan", return_value=[("deepseek-flash", 10.0)]
    ), patch.object(
        analyst, "_call_gemini_sync", side_effect=_fail_429
    ), patch.object(
        analyst, "_call_deepseek_sync", side_effect=_capture_ds
    ), patch.object(
        analyst, "build_deterministic_draft", return_value=SimpleNamespace(history_note=SimpleNamespace(title="t", detail="d", lesson="l"))
    ), patch.object(
        analyst, "draft_to_state_response", return_value=SimpleNamespace()
    ), patch.object(asyncio, "sleep", return_value=None):
        asyncio.run(analyst.synthesize_research_state(fake_bundle, None, fake_dec, use_llm=True))

    assert len(prompts_seen) == 2
    assert "上一轮输出未通过校验" not in prompts_seen[1]
    assert "429" not in prompts_seen[1]


# ---------------------------------------------------------------------------
# P2: export_audit_bundle hardening (--data-dir, secret skip, active batch)
# ---------------------------------------------------------------------------


def test_export_audit_bundle_hardening(tmp_path: Path) -> None:
    assert _should_skip(Path(".env")) is True
    assert _should_skip(Path(".env.prod")) is True
    assert _should_skip(Path("deploy/.env.example")) is False
    assert _should_skip(Path("deploy/server.key")) is True
    assert _should_skip(Path("deploy/cert.pem")) is True

    # Build a synthetic alternate data dir with current_batch + active batch
    alt_data = tmp_path / "prod_data"
    (alt_data / "batches" / "sync-20261207T212407").mkdir(parents=True)
    (alt_data / "current_batch.json").write_text(
        json.dumps({"batch_id": "sync-20261207T212407"}), encoding="utf-8"
    )
    (alt_data / "batches" / "sync-20261207T212407" / "manifest.json").write_text(
        json.dumps({"batch_id": "sync-20261207T212407", "ok": True}), encoding="utf-8"
    )
    (alt_data / "live.json").write_text(json.dumps({"count": 1}), encoding="utf-8")

    out_zip = tmp_path / "bundle.zip"
    info = build_audit_bundle(out_zip, data_dir=alt_data, include_snapshots=0, sync_worker=False)
    assert info["entry_count"] > 0
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        assert "data/current_batch.json" in names
        assert "data/batches/sync-20261207T212407/manifest.json" in names
        assert "LIVE_VPS_DATA_SNAPSHOT_INCLUDED" in zf.read("env/environment_snapshot.txt").decode("utf-8")
