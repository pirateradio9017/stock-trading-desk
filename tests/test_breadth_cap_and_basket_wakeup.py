"""Tests for deterministic Mainline Breadth Cap and Basket Tear fp-cache Wakeup."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from src.config import SymbolSpec
from src.ingestion.market_data import SymbolSeries
from src.models.schemas import QuoteItem
from src.research import (
    analyst,
    apply_mainlines_breadth_cap,
    build_research_context,
    evaluate_mainline_breadth,
    run_research_cycle,
    should_reuse_prev_llm_synthesis,
)
from src.research.quant_signals import compute_symbol_quant_profile
from src.research.state_machine import evaluate_governance_window
from test_llm_fingerprint_gate import _make_calm_intraday_bundle, _set_quote_price


def _make_series(
    sym: str,
    name: str,
    dates: list[str],
    closes: list[float],
    *,
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    volumes: list[float] | None = None,
    r5: float = 0.0,
    r20: float = 0.0,
    chg: float = 0.2,
    ts_utc: str = "2026-12-09T15:00:00Z",
    category: str = "equity_semi",
) -> SymbolSeries:
    n = len(closes)
    op = opens if opens is not None else list(closes)
    hi = highs if highs is not None else [round(c * 1.01, 4) for c in closes]
    lo = lows if lows is not None else [round(c * 0.99, 4) for c in closes]
    vol = volumes if volumes is not None else [5_000_000.0] * n
    q = QuoteItem(
        sym=sym,
        name=name,
        price=closes[-1],
        chg=chg,
        r5=r5,
        r20=r20,
        source="yahoo_v8",
        tsUtc=ts_utc,
    )
    return SymbolSeries(
        spec=SymbolSpec(sym, name, category),
        dates=list(dates),
        closes=list(closes),
        opens=op,
        highs=hi,
        lows=lo,
        volumes=vol,
        quote=q,
        high_52w=max(hi),
    )


def _put_series(bundle: Any, ser: SymbolSeries) -> None:
    sym = ser.spec.sym
    bundle.market.series_map[sym] = ser
    new_quotes = [q for q in bundle.market.live.quotes if q.sym != sym]
    if ser.quote is not None:
        new_quotes.append(ser.quote)
    bundle.market.live = bundle.market.live.model_copy(
        update={"quotes": new_quotes, "count": len(new_quotes)}
    )


def _rising_closes(start: float, end: float, n: int) -> list[float]:
    return [round(start + (end - start) * (i / max(1, n - 1)), 2) for i in range(n)]


def _falling_closes(start: float, end: float, n: int) -> list[float]:
    return [round(start - (start - end) * (i / max(1, n - 1)), 2) for i in range(n)]


def _make_ice_veto_series(
    sym: str,
    name: str,
    dates: list[str],
    *,
    r5: float = 5.0,
    ts_utc: str = "2026-12-09T15:00:00Z",
) -> SymbolSeries:
    """Build genuine OHLCV bars that trigger Ice-God Rule 1 (high-level heavy-volume big red candle)."""
    n = len(dates)
    closes = _rising_closes(100.0, 148.0, n - 1) + [140.0]
    opens = list(closes)
    opens[-1] = 149.0
    highs = [round(max(o, c) * 1.005, 2) for o, c in zip(opens, closes)]
    lows = [round(min(o, c) * 0.995, 2) for o, c in zip(opens, closes)]
    highs[-1] = 150.0
    lows[-1] = 139.5
    vols = [2_000_000.0] * (n - 1) + [5_500_000.0]
    return _make_series(
        sym,
        name,
        dates,
        closes,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=vols,
        r5=r5,
        r20=12.0,
        chg=-5.4,
        ts_utc=ts_utc,
    )


def test_breadth_cap_solo_leader_1_of_4_e2e_caps_65_and_preserves_leader_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1/4 healthy (solo leader AVGO) caps mainline score <= 65, tags [宽度 1/4·仅龙头独撑], and preserves AVGO setup."""
    t0 = datetime(2026, 12, 9, 21, 40, tzinfo=timezone.utc)  # 16:40 ET REBALANCE_WINDOW
    ts_iso = t0.strftime("%Y-%m-%dT%H:%M:%SZ")
    b = _make_calm_intraday_bundle(t0)
    b.market.live = b.market.live.model_copy(update={"marketSession": "AFTER_HOURS"})
    dates = list(next(iter(b.market.series_map.values())).dates)
    n = len(dates)

    # SPY benchmark: r5 = +1.0%
    _put_series(
        b,
        _make_series("SPY", "标普500 ETF", dates, _rising_closes(580.0, 600.0, n), r5=1.0, r20=3.0, ts_utc=ts_iso, category="etf"),
    )
    # AVGO: healthy leader (above BBI, no ice_veto, 5D +4.5% > SPY +1.0%)
    _put_series(
        b,
        _make_series("AVGO", "博通", dates, _rising_closes(200.0, 240.0, n), r5=4.5, r20=14.0, ts_utc=ts_iso),
    )
    # ANET: unhealthy (below BBI, 5D -1.5% < SPY +1.0%)
    _put_series(
        b,
        _make_series("ANET", "Arista网络", dates, _falling_closes(120.0, 92.0, n), r5=-1.5, r20=-8.0, ts_utc=ts_iso),
    )
    # AMD: triggers genuine Ice-God volume-price veto even though above BBI and positive 5D excess!
    amd_ser = _make_ice_veto_series("AMD", "超威半导体", dates, r5=5.0, ts_utc=ts_iso)
    amd_prof = compute_symbol_quant_profile(amd_ser, now_utc=t0, bench_series=b.market.series_map["SPY"])
    assert amd_prof.ice_veto is True, "AMD fixture must genuinely trigger Ice-God volume-price veto"
    _put_series(b, amd_ser)
    # NVDA: unhealthy (below BBI, 5D -3.0% < SPY +1.0%)
    _put_series(
        b,
        _make_series("NVDA", "英伟达", dates, _falling_closes(180.0, 145.0, n), r5=-3.0, r20=-12.0, ts_utc=ts_iso),
    )

    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-deepseek-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("DESK_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DESK_ENABLE_RED_TEAM_VERIFIER", "0")

    dec = evaluate_governance_window(t0, has_prev_state=False)
    draft = analyst.build_deterministic_draft(b, None, dec)
    # Make M2 the AVGO/ANET/AMD/NVDA 4-stock mainline with inflated LLM score 74 & offensive sage tone
    m_list = list(draft.mainlines)
    m_list[1] = m_list[1].model_copy(
        update={
            "id": "M2",
            "title": "AI算力与定制ASIC链",
            "anchor_sym": "AVGO",
            "stocks": "AVGO:ASIC主攻锚, ANET:量价待补跟随腿, AMD:量价否决观察腿, NVDA:破位否决观察腿",
            "score": 74,
            "action": "核心主攻 · ASIC订单加速",
            "action_tone": "sage",
            "status": "博通站稳突破位领跑半导体",
            "accel": 252.0,
            "flip": 228.0,
        }
    )
    draft = draft.model_copy(update={"mainlines": m_list})

    monkeypatch.setattr(analyst, "_call_deepseek_sync", lambda *args, **kwargs: draft)

    res = asyncio.run(
        run_research_cycle(
            b,
            state_path=tmp_path / "state.json",
            persist=True,
            use_llm=True,
            enable_verifier=False,
        )
    )
    assert res.audit.passed is True

    avgo_ml = next(m for m in res.state.mainlines if m.anchor_sym == "AVGO")
    assert avgo_ml.score == 65
    assert "[宽度 1/4·仅龙头独撑]" in avgo_ml.status
    assert "Score: 65" in avgo_ml.status
    assert avgo_ml.action_tone == "ochre"
    assert "主攻" not in avgo_ml.action
    assert "分化观察" in avgo_ml.action

    # Verify idempotency (tag is never duplicated)
    again = apply_mainlines_breadth_cap([avgo_ml], b.market)
    assert again[0].status.count("[宽度 1/4·仅龙头独撑]") == 1

    # Verify AVGO's own single-stock setup is preserved (not force-avoided by breadth cap)
    avgo_setup = next((s for s in res.state.setups if s.symbol == "AVGO"), None)
    assert avgo_setup is not None
    assert avgo_setup.category != "avoid"

    # Verify 5D excess > 0 (without ice_veto) rescues a below-BBI peer -> 2/4 removes cap & strips stale tag
    _put_series(
        b,
        _make_series("ANET", "Arista网络", dates, _falling_closes(120.0, 92.0, n), r5=3.5, r20=-2.0, ts_utc=ts_iso),
    )
    br_recovered = evaluate_mainline_breadth(avgo_ml, b.market)
    assert br_recovered.healthy_count == 2 and br_recovered.total_count == 4
    assert br_recovered.cap_score is None
    recovered_ml = apply_mainlines_breadth_cap([avgo_ml.model_copy(update={"score": 76})], b.market)[0]
    assert recovered_ml.score == 76
    assert "[宽度 " not in recovered_ml.status


def test_breadth_cap_zero_healthy_caps_40_and_flags_rebalance_elimination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """0/4 healthy caps mainline score <= 40, downgrades to terra, and flags mandatory elimination in briefing."""
    t0 = datetime(2026, 12, 9, 21, 40, tzinfo=timezone.utc)
    ts_iso = t0.strftime("%Y-%m-%dT%H:%M:%SZ")
    b = _make_calm_intraday_bundle(t0)
    b.market.live = b.market.live.model_copy(update={"marketSession": "AFTER_HOURS"})
    dates = list(next(iter(b.market.series_map.values())).dates)
    n = len(dates)

    _put_series(
        b,
        _make_series("SPY", "标普500 ETF", dates, _rising_closes(580.0, 600.0, n), r5=1.5, r20=3.0, ts_utc=ts_iso, category="etf"),
    )
    for sym, cn in (("AVGO", "博通"), ("ANET", "Arista网络"), ("NVDA", "英伟达")):
        _put_series(
            b,
            _make_series(sym, cn, dates, _falling_closes(200.0, 150.0, n), r5=-2.5, r20=-10.0, ts_utc=ts_iso),
        )
    _put_series(b, _make_ice_veto_series("AMD", "超威半导体", dates, r5=4.0, ts_utc=ts_iso))

    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-deepseek-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("DESK_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DESK_ENABLE_RED_TEAM_VERIFIER", "0")

    dec = evaluate_governance_window(t0, has_prev_state=False)
    draft = analyst.build_deterministic_draft(b, None, dec)
    m_list = list(draft.mainlines)
    m_list[1] = m_list[1].model_copy(
        update={
            "id": "M2",
            "title": "半导体弱势板块",
            "anchor_sym": "AVGO",
            "stocks": "AVGO:博通, ANET:Arista网络, AMD:超威, NVDA:英伟达",
            "score": 72,
            "action": "核心主攻 · 半导体反弹",
            "action_tone": "sage",
            "status": "半导体跟踪中",
            "accel": 158.0,
            "flip": 142.0,
        }
    )
    draft = draft.model_copy(update={"mainlines": m_list})
    monkeypatch.setattr(analyst, "_call_deepseek_sync", lambda *args, **kwargs: draft)

    res = asyncio.run(
        run_research_cycle(
            b,
            state_path=tmp_path / "state.json",
            persist=True,
            use_llm=True,
            enable_verifier=False,
        )
    )
    assert res.audit.passed is True

    wiped_ml = next(m for m in res.state.mainlines if m.anchor_sym == "AVGO")
    assert wiped_ml.score == 40
    assert wiped_ml.action_tone == "terra"
    assert "[宽度 0/4·全线走弱待淘汰]" in wiped_ml.status
    assert "Score: 40" in wiped_ml.status

    # Briefing for the next rebalance window explicitly marks 0/4 as mandatory elimination
    rebal_dec = evaluate_governance_window(t0, has_prev_state=True, force_rebalance=True)
    briefing = build_research_context(b, res.state, rebal_dec)
    assert "实测宽度=0/4【全线走弱·下个调仓窗必淘汰】" in briefing


def test_fp_cache_basket_tear_wakeup_non_anchor_move_and_divergence_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-anchor equal-weight move >= 3.0% OR anchor-vs-peers divergence >= 4.0pp breaks fp-cache."""
    t0 = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)  # Wed 10:00 ET INTRADAY

    def _bundle_with_peers(dt: datetime) -> Any:
        b_loc = _make_calm_intraday_bundle(dt)
        dates = list(next(iter(b_loc.market.series_map.values())).dates)
        n = len(dates)
        ts_loc = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        # Add 3 dedicated non-anchor semiconductor peers not used as M2-M5 anchors or top-4 theme pivots
        for sym, cn, px in (("AMAT", "应用材料", 185.0), ("KLAC", "科磊", 780.0), ("LRCX", "泛林集团", 88.0)):
            _put_series(
                b_loc,
                _make_series(sym, cn, dates, _rising_closes(px * 0.94, px, n), r5=1.2, r20=4.0, ts_utc=ts_loc),
            )
        return b_loc

    b0 = _bundle_with_peers(t0)

    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-deepseek-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("DESK_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DESK_ENABLE_RED_TEAM_VERIFIER", "0")

    dec0 = evaluate_governance_window(t0, has_prev_state=False)
    draft0 = analyst.build_deterministic_draft(b0, None, dec0)
    # Use a non-benchmark mainline slot with AVGO anchor + 3 non-anchor peers
    m_list = list(draft0.mainlines)
    m_list[0] = m_list[0].model_copy(
        update={
            "id": "M1",
            "anchor_sym": "AVGO",
            "stocks": "AVGO:博通, AMAT:应用材料, KLAC:科磊, LRCX:泛林",
            "accel": 340.0,
            "flip": 260.0,
        }
    )
    draft0 = draft0.model_copy(update={"mainlines": m_list})

    calls = {"deepseek": 0}

    def _fake_deepseek(*args: Any, **kwargs: Any):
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
    gate_path = tmp_path / "llm_synthesis_gate.json"
    gate_data = json.loads(gate_path.read_text(encoding="utf-8"))
    member_prices = gate_data.get("member_prices")
    assert isinstance(member_prices, dict)
    for sym in ("AVGO", "AMAT", "KLAC", "LRCX"):
        assert sym in member_prices

    t15 = t0 + timedelta(minutes=15)
    dec15 = evaluate_governance_window(t15, has_prev_state=True)
    # Widen M1 tactical ruler so anchor move tests are never masked by ruler crossing
    avgo_base = float(member_prices["AVGO"])
    wide_mls = [
        m.model_copy(update={"accel": round(avgo_base * 1.15, 2), "flip": round(avgo_base * 0.85, 2)})
        if m.anchor_sym == "AVGO"
        else m
        for m in res0.state.mainlines
    ]
    wide_state = res0.state.model_copy(update={"mainlines": wide_mls, "setups": []})

    # (a) Mild non-anchor move (-2.2%) & anchor flat (0.0%) -> still reuses fp-cache (spread 2.2pp < 4.0pp)
    b_mild = _bundle_with_peers(t15)
    for psym in ("AMAT", "KLAC", "LRCX"):
        _set_quote_price(b_mild, psym, round(float(member_prices[psym]) * 0.978, 4))
    ok_mild, reason_mild = should_reuse_prev_llm_synthesis(b_mild, wide_state, dec15, gate_path=gate_path)
    assert ok_mild is True and reason_mild.startswith("fp_cache_reuse:"), f"unexpected wakeup: {reason_mild}"

    # (b) Non-anchor equal-weight dump -3.2% while anchor AVGO is flat (0.0%) -> wakes up LLM!
    b_peer_dump = _bundle_with_peers(t15)
    for psym in ("AMAT", "KLAC", "LRCX"):
        _set_quote_price(b_peer_dump, psym, round(float(member_prices[psym]) * 0.968, 4))
    ok_dump, reason_dump = should_reuse_prev_llm_synthesis(b_peer_dump, wide_state, dec15, gate_path=gate_path)
    assert ok_dump is False and reason_dump.startswith("basket_non_anchor_move:"), f"got: {reason_dump}"

    # (c) Anchor rallies +2.1% (< 2.5% anchor gate) while non-anchor peers dip -2.1% (< 3.0% peer gate):
    #     divergence = 4.2pp >= 4.0pp -> wakes up LLM!
    b_div = _bundle_with_peers(t15)
    _set_quote_price(b_div, "AVGO", round(avgo_base * 1.021, 4))
    for psym in ("AMAT", "KLAC", "LRCX"):
        _set_quote_price(b_div, psym, round(float(member_prices[psym]) * 0.979, 4))
    ok_div, reason_div = should_reuse_prev_llm_synthesis(b_div, wide_state, dec15, gate_path=gate_path)
    assert ok_div is False and reason_div.startswith("basket_divergence:"), f"got: {reason_div}"

    # (d) End-to-end run_research_cycle with divergence bundle actually breaks fp-cache and invokes LLM
    res_div = asyncio.run(
        run_research_cycle(
            b_div,
            state_path=state_path,
            persist=True,
            use_llm=True,
            enable_verifier=False,
        )
    )
    assert calls["deepseek"] == 2
    assert not res_div.model_used.endswith("+fp-cache")
