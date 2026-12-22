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
    """Scenario 2: Benchmark threshold, US breaking news, session switch, leader flip, and 75m heartbeat all invoke real LLM."""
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

    # (b) Benchmark move debounce & threshold: NQ=F +0.40% (< 0.65%) reuses; +0.70% (>= 0.65%) -> MUST call real LLM
    b_nq_small = _calm_bundle(t15)
    q_nq_small = b_nq_small.market.get_quote("NQ=F")
    assert q_nq_small is not None and q_nq_small.price is not None
    _set_quote_price(b_nq_small, "NQ=F", round(q_nq_small.price * 1.004, 2))
    ok_nq_small, r_nq_small = should_reuse_prev_llm_synthesis(
        b_nq_small, prev_state, dec15, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )
    assert ok_nq_small is True and r_nq_small.startswith("fp_cache_reuse:")

    b_nq = _calm_bundle(t15)
    q_nq = b_nq.market.get_quote("NQ=F")
    assert q_nq is not None and q_nq.price is not None
    _set_quote_price(b_nq, "NQ=F", round(q_nq.price * 1.007, 2))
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

    # (f) 75m active heartbeat: +46m still reuses fp-cache, +76m expires and invokes real LLM inside run_research_cycle
    t46 = t0 + timedelta(minutes=46)
    b46 = _calm_bundle(t46)
    dec46 = evaluate_governance_window(t46, has_prev_state=True)
    ok_46, r_46 = should_reuse_prev_llm_synthesis(
        b46, prev_state, dec46, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )
    assert ok_46 is True and r_46.startswith("fp_cache_reuse:")

    t76 = t0 + timedelta(minutes=76)
    b76 = _calm_bundle(t76)
    dec76 = evaluate_governance_window(t76, has_prev_state=True)
    ok_hb, r_hb = should_reuse_prev_llm_synthesis(
        b76, prev_state, dec76, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )
    assert ok_hb is False and "heartbeat_expired" in r_hb

    res_hb = asyncio.run(
        run_research_cycle(
            b76,
            state_path=state_path,
            persist=True,
            use_llm=True,
            enable_verifier=False,
        )
    )
    assert calls["deepseek"] == 2, "75m heartbeat expiry must execute a real LLM call"
    assert not res_hb.model_used.endswith("+fp-cache")
    # Gate timestamp updated to t76 so next calm 15m tick (t76+15m) reuses again!
    gate_after = json.loads(gate_path.read_text(encoding="utf-8"))
    assert gate_after["last_llm_utc"] == t76.strftime("%Y-%m-%dT%H:%M:%SZ")


def test_sharp_shift_edge_trigger_reuses_same_day_and_wakes_on_new_or_reversal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Edge-triggered sharp_shift persists number-free entity:direction keys + trade_date."""
    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-deepseek-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("DESK_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DESK_ENABLE_RED_TEAM_VERIFIER", "0")

    def _make_shift_bundle(
        dt: datetime,
        *,
        nq_chg: float,
        themes: list[tuple[str, float]],
    ) -> Any:
        # Keep underlying benchmark prices steady (only mutate day-cumulative chg / theme chg)
        # so downstream (g1) benchmark_move does not confound edge-trigger sharp_shift checks.
        b = _make_calm_intraday_bundle(dt, session_themes=themes)
        q_nq = b.market.get_quote("NQ=F")
        assert q_nq is not None and q_nq.price is not None
        _set_quote_price(b, "NQ=F", q_nq.price, chg=nq_chg)
        return b

    t0 = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)  # Wed 10:00 ET (INTRADAY)
    b0 = _make_shift_bundle(t0, nq_chg=1.8, themes=[("存储与数据中心硬件", 5.0)])
    dec0 = evaluate_governance_window(t0, has_prev_state=False)
    draft0 = analyst.build_deterministic_draft(b0, None, dec0)

    calls = {"deepseek": 0}

    def _fake_deepseek(api_key: str, model_name: str, prompt: str, timeout_sec: float = 35.0, **kwargs: Any):
        calls["deepseek"] += 1
        return draft0

    monkeypatch.setattr(analyst, "_call_deepseek_sync", _fake_deepseek)
    state_path = tmp_path / "state.json"
    gate_path = tmp_path / "llm_synthesis_gate.json"

    res0 = asyncio.run(
        run_research_cycle(b0, state_path=state_path, persist=True, use_llm=True, enable_verifier=False)
    )
    assert calls["deepseek"] == 1
    assert not res0.model_used.endswith("+fp-cache")

    gate0 = json.loads(gate_path.read_text(encoding="utf-8"))
    assert gate0["sharp_shift_trade_date"] == "2026-12-09"
    assert gate0["sharp_shift_keys"] == ["index:NQ=F:up", "theme:存储与数据中心硬件:up"]
    for key in gate0["sharp_shift_keys"]:
        assert "%" not in key
        assert not any(ch.isdigit() for ch in key), f"sharp_shift key must not contain numeric %: {key}"

    # +15m same trade day: numeric drift only (same entities & directions) -> MUST reuse 0-token fp-cache
    t15 = t0 + timedelta(minutes=15)
    b15 = _make_shift_bundle(t15, nq_chg=1.85, themes=[("存储与数据中心硬件", 5.2)])
    res15 = asyncio.run(
        run_research_cycle(b15, state_path=state_path, persist=True, use_llm=True, enable_verifier=False)
    )
    assert calls["deepseek"] == 1, "Same-day absorbed sharp_shift must reuse fp-cache"
    assert res15.model_used.endswith("+fp-cache")

    # +30m same trade day: NEW qualifying theme entity -> MUST penetrate immediately
    t30 = t0 + timedelta(minutes=30)
    b30 = _make_shift_bundle(
        t30,
        nq_chg=1.85,
        themes=[("存储与数据中心硬件", 5.2), ("光模块与高速互联", 4.2)],
    )
    dec30 = evaluate_governance_window(t30, has_prev_state=True)
    ok30, r30 = should_reuse_prev_llm_synthesis(
        b30, res15.state, dec30, sharp_shift=True, gate_path=gate_path
    )
    assert ok30 is False and r30 == "sharp_shift_edge:new:theme:光模块与高速互联:up"
    res30 = asyncio.run(
        run_research_cycle(b30, state_path=state_path, persist=True, use_llm=True, enable_verifier=False)
    )
    assert calls["deepseek"] == 2
    assert not res30.model_used.endswith("+fp-cache")
    gate30 = json.loads(gate_path.read_text(encoding="utf-8"))
    assert gate30["sharp_shift_keys"] == [
        "index:NQ=F:up",
        "theme:光模块与高速互联:up",
        "theme:存储与数据中心硬件:up",
    ]

    # +45m same trade day: existing theme REVERSES direction -> MUST penetrate immediately
    t45 = t0 + timedelta(minutes=45)
    b45 = _make_shift_bundle(
        t45,
        nq_chg=1.85,
        themes=[("存储与数据中心硬件", -4.1), ("光模块与高速互联", 4.2)],
    )
    dec45 = evaluate_governance_window(t45, has_prev_state=True)
    ok45, r45 = should_reuse_prev_llm_synthesis(
        b45, res30.state, dec45, sharp_shift=True, gate_path=gate_path
    )
    assert ok45 is False and r45 == "sharp_shift_edge:reversed:theme:存储与数据中心硬件:down"
    res45 = asyncio.run(
        run_research_cycle(b45, state_path=state_path, persist=True, use_llm=True, enable_verifier=False)
    )
    assert calls["deepseek"] == 3
    assert not res45.model_used.endswith("+fp-cache")
    gate45 = json.loads(gate_path.read_text(encoding="utf-8"))
    assert "theme:存储与数据中心硬件:down" in gate45["sharp_shift_keys"]
    assert "theme:存储与数据中心硬件:up" not in gate45["sharp_shift_keys"]

    # +60m same trade day: stays at reversed direction (-4.2%) -> MUST reuse 0-token fp-cache
    t60 = t0 + timedelta(minutes=60)
    b60 = _make_shift_bundle(
        t60,
        nq_chg=1.85,
        themes=[("存储与数据中心硬件", -4.2), ("光模块与高速互联", 4.2)],
    )
    res60 = asyncio.run(
        run_research_cycle(b60, state_path=state_path, persist=True, use_llm=True, enable_verifier=False)
    )
    assert calls["deepseek"] == 3, "Reversed sharp_shift once absorbed must reuse fp-cache"
    assert res60.model_used.endswith("+fp-cache")

    # Next trading day rollover (even with same theme & direction): trade_date changed -> MUST penetrate
    t_next = datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc)  # Thu 10:00 ET
    b_next = _make_shift_bundle(t_next, nq_chg=0.2, themes=[("存储与数据中心硬件", -4.2)])
    # Keep last_llm_utc fresh solely to isolate trade_date rollover from heartbeat expiry
    gate_next_seed = dict(gate45)
    gate_next_seed["last_llm_utc"] = (t_next - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
    gate_path.write_text(json.dumps(gate_next_seed, ensure_ascii=False), encoding="utf-8")
    dec_next = evaluate_governance_window(t_next, has_prev_state=True)
    ok_next, r_next = should_reuse_prev_llm_synthesis(
        b_next, res60.state, dec_next, sharp_shift=True, gate_path=gate_path
    )
    assert ok_next is False and r_next == "sharp_shift_edge:new:theme:存储与数据中心硬件:down"


def test_daily_llm_hard_cap_forces_zero_token_reuse_and_resets_next_trade_day(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Daily cap enforces 0-token reuse (even with fast_event_mode=True), falls back without prev_state, and resets next US trade date."""
    import logging

    t0 = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)  # Wed 10:00 ET (2026-12-09)
    monkeypatch.setenv("DESK_LLM_DAILY_MAX_CALLS", "2")
    _, res0, calls = _seed_initial_cycle(tmp_path, monkeypatch, t0)
    gate_path = tmp_path / "llm_synthesis_gate.json"
    state_path = tmp_path / "state.json"

    gate0 = json.loads(gate_path.read_text(encoding="utf-8"))
    assert gate0["daily_llm_trade_date"] == "2026-12-09"
    assert gate0["daily_llm_calls"] == 1

    # Call #2 on same US trade day (heartbeat expired -> real LLM call) brings count to 2/2
    t2 = t0 + timedelta(minutes=80)
    b2 = _make_calm_intraday_bundle(t2)
    res2 = asyncio.run(
        run_research_cycle(b2, state_path=state_path, persist=True, use_llm=True, enable_verifier=False)
    )
    assert calls["deepseek"] == 2
    assert not res2.model_used.endswith("+fp-cache")
    gate2 = json.loads(gate_path.read_text(encoding="utf-8"))
    assert gate2["daily_llm_trade_date"] == "2026-12-09"
    assert gate2["daily_llm_calls"] == 2

    # Call #3 on same trade day with fast_event_mode=True MUST NOT break hard cap -> 0-token reuse + warning log
    t3 = t2 + timedelta(minutes=15)
    b3 = _make_calm_intraday_bundle(t3)
    dec3 = evaluate_governance_window(t3, has_prev_state=True)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=analyst.logger.name):
        syn_capped = asyncio.run(
            analyst.synthesize_research_state(
                b3,
                res2.state,
                dec3,
                use_llm=True,
                fast_event_mode=True,
                event_context="突发事件尝试穿透",
                gate_path=gate_path,
                persist_gate=True,
            )
        )
    assert calls["deepseek"] == 2, "Daily hard cap must block external LLM calls even when fast_event_mode=True"
    assert syn_capped.model_used.endswith("+fp-cache")
    assert syn_capped.reuse_reason == "daily_llm_cap_reached"
    assert syn_capped.llm_usage is not None
    assert syn_capped.llm_usage.get("fp_cache_reused") is True
    assert syn_capped.llm_usage.get("reuse_reason") == "daily_llm_cap_reached"
    assert syn_capped.llm_usage.get("total_tokens") == 0
    assert any("daily_llm_cap_reached" in rec.message for rec in caplog.records)

    # Also verify end-to-end run_research_cycle with fast_event_mode=True stays at 2 calls & does not mutate gate count
    res3 = asyncio.run(
        run_research_cycle(
            b3,
            state_path=state_path,
            persist=True,
            use_llm=True,
            enable_verifier=False,
            fast_event_mode=True,
            event_context="突发事件尝试穿透",
        )
    )
    assert calls["deepseek"] == 2
    assert res3.model_used.endswith("+fp-cache")
    assert json.loads(gate_path.read_text(encoding="utf-8"))["daily_llm_calls"] == 2

    # Without reusable prev_state at cap -> deterministic_fallback with 0 external LLM calls
    syn_no_prev = asyncio.run(
        analyst.synthesize_research_state(
            b3,
            None,
            evaluate_governance_window(t3, has_prev_state=False),
            use_llm=True,
            fast_event_mode=True,
            gate_path=gate_path,
            persist_gate=True,
        )
    )
    assert calls["deepseek"] == 2
    assert syn_no_prev.engine_mode == "deterministic_fallback"
    assert "daily_llm_cap_reached" in syn_no_prev.fallback_reason

    # Next US trade day (2026-12-10): daily counter resets automatically and allows a real LLM call
    t_next = datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc)  # Thu 10:00 ET (2026-12-10)
    b_next = _make_calm_intraday_bundle(t_next)
    res_next = asyncio.run(
        run_research_cycle(b_next, state_path=state_path, persist=True, use_llm=True, enable_verifier=False)
    )
    assert calls["deepseek"] == 3, "Cross-trade-date rollover must reset daily LLM counter"
    assert not res_next.model_used.endswith("+fp-cache")
    gate_next = json.loads(gate_path.read_text(encoding="utf-8"))
    assert gate_next["daily_llm_trade_date"] == "2026-12-10"
    assert gate_next["daily_llm_calls"] == 1

    # DESK_LLM_DAILY_MAX_CALLS=0 disables the daily hard cap (unlimited)
    monkeypatch.setenv("DESK_LLM_DAILY_MAX_CALLS", "0")
    t_unlim = t_next + timedelta(minutes=80)
    b_unlim = _make_calm_intraday_bundle(t_unlim)
    res_unlim = asyncio.run(
        run_research_cycle(b_unlim, state_path=state_path, persist=True, use_llm=True, enable_verifier=False)
    )
    assert calls["deepseek"] == 4
    assert not res_unlim.model_used.endswith("+fp-cache")
    assert json.loads(gate_path.read_text(encoding="utf-8"))["daily_llm_calls"] == 2


def test_gate_persists_only_after_audit_and_commit_with_final_audited_setups(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit failure leaves llm_synthesis_gate.json untouched; successful commit persists final audited_state.setups into holding_prices."""
    import src.research as research_pkg

    t0 = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
    _, res0, calls = _seed_initial_cycle(tmp_path, monkeypatch, t0)
    gate_path = tmp_path / "llm_synthesis_gate.json"
    state_path = tmp_path / "state.json"

    # (1) Successful initial commit already populated holding_prices with ALL final audited_state.setups symbols
    gate0 = json.loads(gate_path.read_text(encoding="utf-8"))
    assert len(res0.state.setups) >= 1
    holding_prices0 = gate0.get("holding_prices") or {}
    for st in res0.state.setups:
        sym_u = st.symbol.strip().upper()
        assert sym_u in holding_prices0, f"Expected final audited setup {sym_u} in gate holding_prices"

    gate_before_bytes = gate_path.read_bytes()
    state_before_bytes = state_path.read_bytes()

    # (2) Next cycle invokes real LLM (heartbeat expired), then audit_and_repair_state raises -> gate & state MUST stay byte-identical
    t_fail = t0 + timedelta(minutes=80)
    b_fail = _make_calm_intraday_bundle(t_fail)

    def _boom_audit(*args: Any, **kwargs: Any):
        raise RuntimeError("injected audit failure")

    monkeypatch.setattr(research_pkg, "audit_and_repair_state", _boom_audit)
    with pytest.raises(RuntimeError, match="injected audit failure"):
        asyncio.run(
            run_research_cycle(
                b_fail,
                state_path=state_path,
                persist=True,
                use_llm=True,
                enable_verifier=False,
            )
        )
    assert calls["deepseek"] == 2, "LLM was called before audit failure"
    assert gate_path.read_bytes() == gate_before_bytes, "Failed audit must NOT overwrite llm_synthesis_gate.json"
    assert state_path.read_bytes() == state_before_bytes, "Failed audit must NOT overwrite state.json"

    # (3) Restore real auditor and inject a fresh setup ticker not in draft setup_picks -> must land in holding_prices
    from src.research.auditor import audit_and_repair_state as real_audit
    from src.research.setups import build_setups as real_build_setups

    monkeypatch.setattr(research_pkg, "audit_and_repair_state", real_audit)
    extra_sym = next(
        (
            q.sym
            for q in b_fail.market.live.quotes
            if q.sym.isalpha()
            and q.price is not None
            and q.price > 0
            and q.sym not in holding_prices0
        ),
        None,
    )
    assert extra_sym is not None

    def _build_setups_with_extra(*args: Any, **kwargs: Any):
        res_setups = list(real_build_setups(*args, **kwargs))
        if res_setups and all(s.symbol != extra_sym for s in res_setups):
            q_ex = b_fail.market.get_quote(extra_sym)
            px = float(q_ex.price)
            inv = round(px * 0.94, 2)
            tgt = round(px * 1.12, 2)
            res_setups.append(
                res_setups[0].model_copy(
                    update={
                        "symbol": extra_sym,
                        "name": extra_sym,
                        "position_pct": 0.0,
                        "last_price": px,
                        "invalidation_price": inv,
                        "target_price": tgt,
                        "reward_risk": round((tgt - px) / max(0.01, px - inv), 2),
                        "source_url": f"https://finance.yahoo.com/quote/{extra_sym}",
                    }
                )
            )
        return res_setups

    monkeypatch.setattr(research_pkg, "build_setups", _build_setups_with_extra)
    res_ok = asyncio.run(
        run_research_cycle(
            b_fail,
            state_path=state_path,
            persist=True,
            use_llm=True,
            enable_verifier=False,
        )
    )
    assert any(s.symbol == extra_sym for s in res_ok.state.setups)
    gate_after = json.loads(gate_path.read_text(encoding="utf-8"))
    assert extra_sym in (gate_after.get("holding_prices") or {})
    assert gate_after["daily_llm_calls"] == 2
