"""Tests for the Semantic Synthesis Fingerprint Gate (0-Token LLM reuse + full quant recalculation)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from src.config import SymbolSpec
from src.ingestion.market_data import SymbolSeries
from src.ingestion.news_aggregator import RawWireItem
from src.models.schemas import QuoteItem, SessionPrint, SessionRotation, SessionTheme
from src.research import (
    analyst,
    run_research_cycle,
    should_reuse_prev_llm_synthesis,
)
from src.research.state_machine import GovernanceDecision, evaluate_governance_window
from test_research import _make_test_bundle


def _set_quote_price(bundle: Any, sym: str, price: float, *, chg: float | None = None) -> None:
    """Update both series_map and live.quotes for a given symbol in test bundle."""
    ser = bundle.market.series_map.get(sym)
    if ser is not None and ser.quote is not None:
        upd: dict[str, Any] = {"price": price}
        if chg is not None:
            upd["chg"] = chg
        ser.quote = ser.quote.model_copy(update=upd)
        if ser.closes:
            ser.closes[-1] = price
    new_quotes = []
    for q in bundle.market.live.quotes:
        if q.sym == sym:
            upd = {"price": price}
            if chg is not None:
                upd["chg"] = chg
            new_quotes.append(q.model_copy(update=upd))
        else:
            new_quotes.append(q)
    bundle.market.live = bundle.market.live.model_copy(update={"quotes": new_quotes})


def _make_session_rotation(session: str, ts_iso: str, themes: list[tuple[str, float]]) -> SessionRotation:
    return SessionRotation(
        session=session,  # type: ignore[arg-type]
        sampled_utc=ts_iso,
        benchmark=SessionPrint(sym="SPY", change=0.2, trade_utc=ts_iso, price=600.0),
        themes=[
            SessionTheme(
                name=name,
                change=chg,
                excess=round(chg - 0.2, 2),
                outperformers=2,
                members=[
                    SessionPrint(sym="NVDA", change=chg, trade_utc=ts_iso, price=150.0),
                    SessionPrint(sym="AVGO", change=chg, trade_utc=ts_iso, price=180.0),
                ],
            )
            for name, chg in themes
        ],
        universe=19,
    )


def _make_calm_intraday_bundle(
    dt: datetime,
    *,
    session_themes: list[tuple[str, float]] | None = None,
) -> Any:
    """Create a calm INTRADAY test bundle without sharp-shift triggers."""
    b = _make_test_bundle(dt)
    ts_iso = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    # Normalize marketSession to INTRADAY and keep all daily chg calm (<1.0%) so sharp_shift is False.
    calm_quotes = []
    for q in b.market.live.quotes:
        calm_chg = max(-0.8, min(0.8, float(q.chg))) if q.chg is not None else 0.2
        q_new = q.model_copy(update={"chg": calm_chg})
        calm_quotes.append(q_new)
        ser = b.market.series_map.get(q.sym)
        if ser is not None and ser.quote is not None:
            ser.quote = ser.quote.model_copy(update={"chg": calm_chg})
    for ser in b.market.series_map.values():
        if ser.quote is not None and ser.quote.chg is not None:
            ser.quote = ser.quote.model_copy(update={"chg": max(-0.8, min(0.8, float(ser.quote.chg)))})
    # Ensure benchmark futures (NQ=F, ES=F, CL=F) exist in both series_map and live.quotes
    ref_dates = next(iter(b.market.series_map.values())).dates
    for fut_sym, fut_name, fut_px in (("NQ=F", "纳指100期货", 21000.0), ("ES=F", "标普500期货", 6000.0), ("CL=F", "WTI原油", 70.0)):
        if b.market.get_quote(fut_sym) is None:
            fq = QuoteItem(
                sym=fut_sym,
                name=fut_name,
                price=fut_px,
                chg=0.2,
                r5=0.5,
                r20=1.2,
                source="yahoo_v8",
                tsUtc=ts_iso,
            )
            calm_quotes.append(fq)
            b.market.series_map[fut_sym] = SymbolSeries(
                spec=SymbolSpec(fut_sym, fut_name, "index_future" if fut_sym != "CL=F" else "commodity"),
                dates=list(ref_dates),
                closes=[fut_px] * len(ref_dates),
                quote=fq,
            )
    upd: dict[str, Any] = {"marketSession": "INTRADAY", "quotes": calm_quotes, "count": len(calm_quotes)}
    if session_themes is not None:
        upd["session_rotation"] = _make_session_rotation("INTRADAY", ts_iso, session_themes)
    b.market.live = b.market.live.model_copy(update=upd)
    return b


def _seed_initial_cycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    t0: datetime,
    *,
    session_themes: list[tuple[str, float]] | None = None,
) -> tuple[Any, Any, dict[str, int]]:
    """Run a full initial run_research_cycle with mocked DeepSeek so state.json + gate file exist."""
    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-deepseek-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("DESK_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DESK_ENABLE_RED_TEAM_VERIFIER", "0")

    b0 = _make_calm_intraday_bundle(t0, session_themes=session_themes)
    dec0 = evaluate_governance_window(t0, has_prev_state=False)
    draft0 = analyst.build_deterministic_draft(b0, None, dec0)

    calls = {"deepseek": 0}

    def _fake_deepseek(api_key: str, model_name: str, prompt: str, timeout_sec: float = 35.0, **kwargs: Any):
        calls["deepseek"] += 1
        return draft0

    monkeypatch.setattr(analyst, "_call_deepseek_sync", _fake_deepseek)
    state_path = tmp_path / "state.json"
    res0 = asyncio.run(
        run_research_cycle(
            b0,
            state_path=state_path,
            persist=True,
            use_llm=True,
            enable_verifier=False,
        )
    )
    assert calls["deepseek"] == 1
    assert res0.engine_mode == "deepseek"
    assert (tmp_path / "llm_synthesis_gate.json").is_file()
    return b0, res0, calls


def test_calm_15m_refresh_reuses_llm_zero_tokens_and_recomputes_quant_rulers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 1: Calm 15m tick makes 0 LLM calls while refreshing state.json timestamps & tactical rulers."""
    # Wed 2026-12-09 10:00 ET = 15:00 UTC (INTRADAY)
    t0 = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
    _, res0, calls = _seed_initial_cycle(tmp_path, monkeypatch, t0)
    state_path = tmp_path / "state.json"

    # 15 minutes later: slight non-material price nudge on non-benchmark mainline anchor (verifies ruler/timestamp refresh)
    t1 = t0 + timedelta(minutes=15)
    b1 = _make_calm_intraday_bundle(t1)
    bench_syms = {"NQ=F", "ES=F", "^TNX", "^VIX", "GC=F", "CL=F", "BTC-USD"}
    target_idx, target_ml = next(
        ((i, m) for i, m in enumerate(res0.state.mainlines) if m.anchor_sym not in bench_syms),
        (0, res0.state.mainlines[0]),
    )
    m1_anchor = target_ml.anchor_sym
    q_m1 = b1.market.get_quote(m1_anchor)
    assert q_m1 is not None and q_m1.price is not None
    # Shift non-benchmark anchor price slightly (+2.0%, benchmarks untouched) so ruler recalculates
    _set_quote_price(b1, m1_anchor, round(q_m1.price * 1.02, 2))

    res1 = asyncio.run(
        run_research_cycle(
            b1,
            state_path=state_path,
            persist=True,
            use_llm=True,
            enable_verifier=False,
        )
    )

    assert calls["deepseek"] == 1, "Calm 15m refresh must consume 0 external LLM calls"
    assert res1.audit.passed is True
    assert res1.engine_mode == "deepseek"
    assert res1.model_used.endswith("+fp-cache")
    assert "+fp-cache" in res1.state.meta.self_review
    assert res1.state.serverSyncedAt != res0.state.serverSyncedAt
    assert res1.state.meta.updated_at_short != res0.state.meta.updated_at_short
    # Verify tactical ruler remained anchored around the updated live price
    new_m1 = res1.state.mainlines[target_idx]
    new_px = b1.market.get_quote(m1_anchor).price
    assert new_m1.ruler_status == "anchored"
    assert new_m1.flip is not None and new_m1.accel is not None
    assert new_m1.flip < new_px < new_m1.accel
    # Verify persisted state.json has refreshed serverSyncedAt
    disk_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert disk_state["serverSyncedAt"] == res1.state.serverSyncedAt


def test_fingerprint_gate_triggers_real_llm_on_benchmark_news_session_and_heartbeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 2: Benchmark threshold, US breaking news, session switch, leader flip, and 45m heartbeat all invoke real LLM."""
    t0 = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)  # Wed 10:00 ET (INTRADAY)
    _, res0, calls = _seed_initial_cycle(
        tmp_path,
        monkeypatch,
        t0,
        session_themes=[("芯片设计与计算", 1.2), ("核电与先进核能", 0.5)],
    )
    gate_path = tmp_path / "llm_synthesis_gate.json"
    state_path = tmp_path / "state.json"
    prev_state = res0.state

    # Helper to build calm t+15m bundle with matching session_rotation
    def _calm_bundle(dt: datetime, themes: list[tuple[str, float]] | None = None) -> Any:
        return _make_calm_intraday_bundle(
            dt,
            session_themes=themes if themes is not None else [("芯片设计与计算", 1.25), ("核电与先进核能", 0.55)],
        )

    t15 = t0 + timedelta(minutes=15)
    dec15 = evaluate_governance_window(t15, has_prev_state=True)

    # (0) Baseline calm bundle -> MUST reuse
    ok_calm, reason_calm = should_reuse_prev_llm_synthesis(
        _calm_bundle(t15), prev_state, dec15, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )
    assert ok_calm is True and reason_calm.startswith("fp_cache_reuse:")

    # (a) fast_event_mode / sharp_shift / REBALANCE_WINDOW / allow_rebalance -> MUST NOT reuse
    assert should_reuse_prev_llm_synthesis(
        _calm_bundle(t15), prev_state, dec15, sharp_shift=False, fast_event_mode=True, event_context="", gate_path=gate_path
    )[0] is False
    assert should_reuse_prev_llm_synthesis(
        _calm_bundle(t15), prev_state, dec15, sharp_shift=True, fast_event_mode=False, event_context="", gate_path=gate_path
    )[0] is False
    rebal_dec = GovernanceDecision(
        window="REBALANCE_WINDOW",
        market_session="AFTER_HOURS",
        allow_structural_rebalance=True,
        is_holiday=False,
        holiday_name=None,
        reason="rebal",
        badge_suffix="盘后调仓",
    )
    assert should_reuse_prev_llm_synthesis(
        _calm_bundle(t15), prev_state, rebal_dec, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )[0] is False

    # (b) Benchmark move crossing threshold: NQ=F +0.40% (>= 0.35%) -> MUST call real LLM
    b_nq = _calm_bundle(t15)
    q_nq = b_nq.market.get_quote("NQ=F")
    assert q_nq is not None and q_nq.price is not None
    _set_quote_price(b_nq, "NQ=F", round(q_nq.price * 1.004, 2))
    ok_nq, r_nq = should_reuse_prev_llm_synthesis(
        b_nq, prev_state, dec15, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )
    assert ok_nq is False and "benchmark_move:NQ=F" in r_nq

    # (c) Session rotation leader flip >= 0.8% -> MUST call real LLM; small <0.8% tie-flip -> REUSE
    b_small_flip = _calm_bundle(t15, themes=[("核电与先进核能", 1.3), ("芯片设计与计算", 1.0)])
    assert should_reuse_prev_llm_synthesis(
        b_small_flip, prev_state, dec15, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )[0] is True
    b_big_flip = _calm_bundle(t15, themes=[("核电与先进核能", 2.2), ("芯片设计与计算", 1.0)])
    ok_flip, r_flip = should_reuse_prev_llm_synthesis(
        b_big_flip, prev_state, dec15, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )
    assert ok_flip is False and "session_leader_flipped" in r_flip

    # (d) New importance >= 2 US-relevant breaking news -> MUST call real LLM; A-share noise -> REUSE
    b_ashare = _calm_bundle(t15)
    b_ashare.news.research_items.insert(
        0,
        RawWireItem(
            event_id="cn-noise-fp-1",
            title="A股沪指午后震荡，某地方国企发布例行公告",
            summary="常规跟踪",
            tag="美股快讯",
            source="华尔街见闻",
            tier="media",
            lang="zh",
            pub_date_cn=(t15 - timedelta(minutes=2)).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8"),
            pub_dt_utc=t15 - timedelta(minutes=2),
            link="https://wallstreetcn.com/live/ashare",
            importance=2,
        ),
    )
    assert should_reuse_prev_llm_synthesis(
        b_ashare, prev_state, dec15, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )[0] is True

    b_us_news = _calm_bundle(t15)
    b_us_news.news.research_items.insert(
        0,
        RawWireItem(
            event_id="us-fed-fp-1",
            title="美联储官员释放推迟降息信号，10Y美债收益率快速拉升",
            summary="美股科技股盘中承压",
            tag="宏观利率",
            source="华尔街见闻",
            tier="media",
            lang="zh",
            pub_date_cn=(t15 - timedelta(minutes=2)).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8"),
            pub_dt_utc=t15 - timedelta(minutes=2),
            link="https://wallstreetcn.com/live/us-fed",
            importance=2,
        ),
    )
    ok_news, r_news = should_reuse_prev_llm_synthesis(
        b_us_news, prev_state, dec15, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )
    assert ok_news is False and "new_material_news" in r_news

    # (e) Session phase switch (INTRADAY -> AFTER_HOURS) -> MUST call real LLM
    b_sess = _calm_bundle(t15)
    b_sess.market.live = b_sess.market.live.model_copy(update={"marketSession": "AFTER_HOURS"})
    ok_sess, r_sess = should_reuse_prev_llm_synthesis(
        b_sess, prev_state, dec15, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )
    assert ok_sess is False and "session_switched" in r_sess

    # (f) 45m active heartbeat expiry -> MUST invoke real LLM inside full run_research_cycle
    t46 = t0 + timedelta(minutes=46)
    b46 = _calm_bundle(t46)
    dec46 = evaluate_governance_window(t46, has_prev_state=True)
    ok_hb, r_hb = should_reuse_prev_llm_synthesis(
        b46, prev_state, dec46, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )
    assert ok_hb is False and "heartbeat_expired" in r_hb

    res_hb = asyncio.run(
        run_research_cycle(
            b46,
            state_path=state_path,
            persist=True,
            use_llm=True,
            enable_verifier=False,
        )
    )
    assert calls["deepseek"] == 2, "45m heartbeat expiry must execute a real LLM call"
    assert not res_hb.model_used.endswith("+fp-cache")
    # Gate timestamp updated to t46 so next calm 15m tick (t46+15m) reuses again!
    gate_after = json.loads(gate_path.read_text(encoding="utf-8"))
    assert gate_after["last_llm_utc"] == t46.strftime("%Y-%m-%dT%H:%M:%SZ")
