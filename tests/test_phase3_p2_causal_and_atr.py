"""Phase 3 (P2 因果进化账本 Bar N+1 Open 防偷看与样本门控 + 高弹性龙头 ATR 止损防洗盘 + 跨台只读契约) offline contract tests.

All tests run 100% offline with zero DeepSeek / external HTTP calls and zero writes outside tmp_path.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from src.config import SymbolSpec
from src.ingestion.market_data import EquityValuation, MarketSnapshot, SymbolSeries
from src.models.schemas import (
    LinkageTrend,
    LiveResponse,
    QuoteItem,
    StateResponse,
)
from src.research import run_research_cycle
from src.research.analyst import build_deterministic_draft, draft_to_state_response
from src.research.auditor import audit_and_repair_state
from src.research.evolution import (
    _compute_calibrations_and_summary,
    _grade_single_entry,
    _run_causal_walkforward_replay,
)
from src.research.quant_signals import SymbolQuantProfile, compute_net_reward_risk
from src.research.setups import _compute_scenario_levels, build_setups
from src.research.state_machine import evaluate_governance_window
from tests.test_research import _make_test_bundle

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_V39 = PROJECT_ROOT / "tests" / "fixtures" / "v39_state_snapshot.json"

_FORBIDDEN_INTERNAL_ENUMS: tuple[str, ...] = (
    "OFF_HOURS",
    "NIGHT_SESSION",
    "PRE_MARKET",
    "AFTER_HOURS",
    "amber_elevated",
    "amber_inverted",
    "red_crisis",
    "IN_ENTRY_ZONE",
    "ABOVE_ENTRY_ZONE_WAIT",
    "BELOW_BUY_ZONE_ABOVE_STOP",
    "CASH_PARK_ACTIVE",
    "VETO_AVOID",
    "STOP_BREACHED",
)


def _trading_dates(n: int, end: date = date(2026, 12, 11)) -> list[str]:
    days: list[str] = []
    cur = end
    while len(days) < n:
        if cur.weekday() < 5:
            days.append(cur.isoformat())
        cur -= timedelta(days=1)
    days.reverse()
    return days


def _make_snapshot(
    series_map: dict[str, SymbolSeries],
    *,
    now_utc: datetime | None = None,
    market_session: str = "OFF_HOURS",
) -> MarketSnapshot:
    ts = now_utc or datetime(2026, 12, 13, 9, 30, tzinfo=timezone.utc)
    quotes = [s.quote for s in series_map.values() if s.quote is not None]
    live = LiveResponse(
        updatedAt="2026/12/13 17:30:00 UTC+8",
        updatedAtEt="12-13 04:30 ET",
        marketSession=market_session,
        count=len(quotes),
        quotes=quotes,
    )
    return MarketSnapshot(
        fetched_at_utc=ts,
        live=live,
        series_map=series_map,
        spark_labels=[],
        symbol_sparks={},
        corr_labels=[],
        corr_matrix=[],
        linkage_trend=LinkageTrend(labels=[], series=[]),
        rotation_assets=[],
        valuations={},
    )


def _make_replay_uptrend(
    sym: str,
    dates: list[str],
    *,
    base_start: float = 100.0,
    step: float = 1.2,
    include_opens: bool = True,
) -> SymbolSeries:
    n = len(dates)
    closes = [round(base_start + i * step, 2) for i in range(n)]
    opens = [round(c - 0.3, 2) for c in closes] if include_opens else []
    highs = [round(c + 0.8, 2) for c in closes]
    lows = [round(c - 0.8, 2) for c in closes]
    vols = [3_000_000.0] * n
    return SymbolSeries(
        spec=SymbolSpec(sym, sym, "equity_ai", "US"),
        dates=dates,
        closes=closes,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=vols,
        high_52w=max(highs),
        quote=QuoteItem(sym=sym, name=sym, price=closes[-1], tsUtc=f"{dates[-1]}T21:00:00Z"),
    )


# ---------------------------------------------------------------------------
# Task 1A: Strictly Causal Bar N+1 Open Entry & Anti-Lookahead Adjudication
# ---------------------------------------------------------------------------


def test_task1_causal_replay_uses_bar_n_plus_1_open_and_rejects_bar_n_close_lookahead() -> None:
    """Signal at Bar N must enter at Bar N+1 Open (never Bar N Close); gap-up fade turns fake WIN into real LOSS."""
    n = 46
    dates = _trading_dates(n, end=date(2026, 12, 11))
    as_of = datetime(2026, 12, 13, 9, 30, tzinfo=timezone.utc)

    # Flat/mild SPY benchmark with opens
    spy_closes = [round(500.0 + i * 0.1, 2) for i in range(n)]
    spy_opens = [round(c - 0.05, 2) for c in spy_closes]
    spy_ser = SymbolSeries(
        spec=SymbolSpec("SPY", "SPY", "index_etf", "US"),
        dates=dates,
        closes=spy_closes,
        opens=spy_opens,
        highs=[round(c + 0.6, 2) for c in spy_closes],
        lows=[round(c - 0.6, 2) for c in spy_closes],
        volumes=[40_000_000.0] * n,
        quote=QuoteItem(sym="SPY", name="SPY", price=spy_closes[-1], tsUtc=f"{dates[-1]}T21:00:00Z"),
    )

    # Construct an uptrend where EVERY Bar t+1 gaps up +8% at open then fades back to +2% above Bar t close.
    # Lookahead (Bar N Close -> Bar N+3 Close) would falsely look like a profitable WIN;
    # Strictly causal Bar N+1 Open entry MUST show LOSS!
    closes = [round(100.0 + i * 1.1, 2) for i in range(n)]
    opens = [round(c - 0.2, 2) for c in closes]
    highs = [round(c + 0.7, 2) for c in closes]
    lows = [round(c - 0.7, 2) for c in closes]
    vols = [4_000_000.0] * n

    # With n=46, window_days=6, horizon=3 -> valid_end=46, start_idx=37, end_idx=43 -> t in [37, 40]
    t_target = 40
    bar_n_close = closes[t_target]  # 144.0
    # Bar N+1 opens sharply gapped up (+8.5% above Bar N close), then fades intraday and drifts down through N+3
    gap_open = round(bar_n_close * 1.085, 2)
    opens[t_target + 1] = gap_open
    highs[t_target + 1] = round(gap_open + 0.5, 2)
    closes[t_target + 1] = round(bar_n_close * 1.03, 2)
    lows[t_target + 1] = round(bar_n_close * 1.02, 2)
    for k in (t_target + 2, t_target + 3):
        opens[k] = round(bar_n_close * 1.025, 2)
        highs[k] = round(bar_n_close * 1.035, 2)
        lows[k] = round(bar_n_close * 1.015, 2)
        closes[k] = round(bar_n_close * 1.02, 2)

    nvda_ser = SymbolSeries(
        spec=SymbolSpec("NVDA", "英伟达", "equity_ai", "US"),
        dates=dates,
        closes=closes,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=vols,
        high_52w=max(highs),
        quote=QuoteItem(sym="NVDA", name="英伟达", price=closes[-1], tsUtc=f"{dates[-1]}T21:00:00Z"),
    )
    mkt = _make_snapshot({"SPY": spy_ser, "NVDA": nvda_ser}, now_utc=as_of)

    recs = _run_causal_walkforward_replay(mkt, window_days=6, horizon=3)
    rec_t = next((r for r in recs if r["recorded_date"] == dates[t_target]), None)
    assert rec_t is not None, f"Expected signal on {dates[t_target]}, got {[r['recorded_date'] for r in recs]}"
    assert rec_t["entry_basis"] == "next_open"
    assert rec_t["entry_date"] == dates[t_target + 1]
    assert rec_t["entry_price"] == pytest.approx(gap_open, abs=1e-2)
    assert rec_t["entry_price"] != pytest.approx(bar_n_close, abs=1e-2)
    # Entered at gap_open (~156.24), faded to ~146.88 -> MUST be LOSS (never fake Bar-N-close WIN!)
    assert rec_t["return_pct"] < -2.0
    assert rec_t["outcome"] == "LOSS"
    assert rec_t["evaluated_date"] >= dates[t_target + 1]

    # When historical opens are absent, must fall back to Bar N+1 Close (`entry_basis="close_fallback"`), NEVER Bar N Close
    nvda_no_open = SymbolSeries(
        spec=nvda_ser.spec,
        dates=dates,
        closes=closes,
        opens=[],
        highs=highs,
        lows=lows,
        volumes=vols,
        high_52w=max(highs),
        quote=nvda_ser.quote,
    )
    mkt_no_open = _make_snapshot({"SPY": spy_ser, "NVDA": nvda_no_open}, now_utc=as_of)
    recs_fb = _run_causal_walkforward_replay(mkt_no_open, window_days=6, horizon=3)
    rec_fb = next((r for r in recs_fb if r["recorded_date"] == dates[t_target]), None)
    assert rec_fb is not None
    assert rec_fb["entry_basis"] == "close_fallback"
    assert rec_fb["entry_date"] == dates[t_target + 1]
    assert rec_fb["entry_price"] == pytest.approx(closes[t_target + 1], abs=1e-2)
    assert rec_fb["entry_price"] != pytest.approx(bar_n_close, abs=1e-2)


def test_task1_same_bar_dual_touch_conservative_stop_first_and_gap_slippage() -> None:
    """Ambiguous same-bar dual touch (low<=stop & high>=target) resolves STOP_FIRST_AMBIGUOUS_BAR; gap-down uses real open."""
    as_of = datetime(2026, 12, 13, 9, 30, tzinfo=timezone.utc)
    dates = ["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"]
    spec_x = SymbolSpec("NVDA", "NVDA", "equity_ai", "US")
    spec_spy = SymbolSpec("SPY", "SPY", "index_etf", "US")
    spy_ser = SymbolSeries(
        spec=spec_spy,
        dates=dates,
        closes=[500.0, 500.0, 500.0, 500.0],
        opens=[500.0, 500.0, 500.0, 500.0],
        quote=QuoteItem(sym="SPY", name="SPY", price=500.0, tsUtc="2026-12-11T21:00:00Z"),
    )
    base_entry = {
        "call_id": "2026-12-08:setup_long:NVDA",
        "recorded_date": "2026-12-08",
        "kind": "setup_long",
        "playbook_key": "leader_momentum",
        "symbol": "NVDA",
        "stance": "右侧主升",
        "entry_price": 100.0,
        "stop_price": 95.0,
        "target_price": 108.0,
        "benchmark_symbol": "SPY",
        "benchmark_entry_date": "2026-12-08",
        "benchmark_entry_price": 500.0,
        "status": "open",
    }

    # 1) Ambiguous dual touch on Bar N+1 (open=101, low=93<=95, high=112>=108, close=110) -> STOP_FIRST_AMBIGUOUS_BAR
    ser_ambig = SymbolSeries(
        spec=spec_x,
        dates=dates,
        opens=[100.0, 101.0, 110.0, 112.0],
        highs=[100.5, 112.0, 113.0, 115.0],
        lows=[99.5, 93.0, 109.0, 111.0],
        closes=[100.0, 110.0, 112.0, 114.0],
        quote=QuoteItem(sym="NVDA", name="NVDA", price=114.0, tsUtc="2026-12-11T21:00:00Z"),
    )
    g_ambig = _grade_single_entry(base_entry, _make_snapshot({"SPY": spy_ser, "NVDA": ser_ambig}, now_utc=as_of))
    assert g_ambig["outcome"] == "LOSS"
    assert g_ambig["exit_price"] == 95.0
    assert g_ambig["barrier_outcome"] == "both_hit_stop_first"
    assert g_ambig["barrier_resolution"] == "STOP_FIRST_AMBIGUOUS_BAR"

    # 2) Gap down below stop on Bar N+1 (open=89 <= 95, even if high rebounds to 112) -> real slippage at 89.0, never 95.0
    ser_gap_dn = SymbolSeries(
        spec=spec_x,
        dates=dates,
        opens=[100.0, 89.0, 110.0, 112.0],
        highs=[100.5, 112.0, 113.0, 115.0],
        lows=[99.5, 88.0, 109.0, 111.0],
        closes=[100.0, 109.0, 112.0, 114.0],
        quote=QuoteItem(sym="NVDA", name="NVDA", price=114.0, tsUtc="2026-12-11T21:00:00Z"),
    )
    g_gap_dn = _grade_single_entry(base_entry, _make_snapshot({"SPY": spy_ser, "NVDA": ser_gap_dn}, now_utc=as_of))
    assert g_gap_dn["outcome"] == "LOSS"
    assert g_gap_dn["exit_price"] == 89.0
    assert g_gap_dn["return_pct"] == -11.0
    assert g_gap_dn["barrier_resolution"] == "GAP_STOP_OPEN"

    # 3) Walk-forward replay same-bar dual touch on Bar N+1 -> also resolves STOP_FIRST_AMBIGUOUS_BAR (LOSS)
    n = 46
    wf_dates = _trading_dates(n, end=date(2026, 12, 11))
    wf_spy = _make_replay_uptrend("SPY", wf_dates, base_start=500.0, step=0.1)
    wf_spy = SymbolSeries(
        spec=SymbolSpec("SPY", "SPY", "index_etf", "US"),
        dates=wf_dates,
        closes=wf_spy.closes,
        opens=wf_spy.opens,
        highs=wf_spy.highs,
        lows=wf_spy.lows,
        volumes=wf_spy.volumes,
        quote=wf_spy.quote,
    )
    wf_nvda = _make_replay_uptrend("NVDA", wf_dates, base_start=100.0, step=1.1)
    t_idx = 40
    # Bar N+1 opens smoothly, then sweeps BOTH +/-15% intraday and closes up +12% -> MUST resolve STOP_FIRST_AMBIGUOUS_BAR!
    wf_opens = list(wf_nvda.opens)
    wf_highs = list(wf_nvda.highs)
    wf_lows = list(wf_nvda.lows)
    wf_closes = list(wf_nvda.closes)
    op_next = wf_closes[t_idx]
    wf_opens[t_idx + 1] = op_next
    wf_lows[t_idx + 1] = round(op_next * 0.82, 2)
    wf_highs[t_idx + 1] = round(op_next * 1.18, 2)
    wf_closes[t_idx + 1] = round(op_next * 1.12, 2)
    wf_nvda_dual = SymbolSeries(
        spec=wf_nvda.spec,
        dates=wf_dates,
        closes=wf_closes,
        opens=wf_opens,
        highs=wf_highs,
        lows=wf_lows,
        volumes=wf_nvda.volumes,
        high_52w=max(wf_highs),
        quote=QuoteItem(sym="NVDA", name="NVDA", price=wf_closes[-1], tsUtc=f"{wf_dates[-1]}T21:00:00Z"),
    )
    wf_recs = _run_causal_walkforward_replay(
        _make_snapshot({"SPY": wf_spy, "NVDA": wf_nvda_dual}, now_utc=as_of),
        window_days=6,
        horizon=3,
    )
    wf_dual = next((r for r in wf_recs if r["recorded_date"] == wf_dates[t_idx]), None)
    assert wf_dual is not None
    assert wf_dual["barrier_outcome"] == "both_hit_stop_first"
    assert wf_dual["barrier_resolution"] == "STOP_FIRST_AMBIGUOUS_BAR"
    assert wf_dual["outcome"] == "LOSS"


# ---------------------------------------------------------------------------
# Task 1B: Sample Gate & Linear Shrinkage (PlaybookCalibration)
# ---------------------------------------------------------------------------


def test_task1_playbook_calibration_sample_gate_and_linear_shrinkage() -> None:
    """N < 5 -> score_adj == 0 & sample_gated=True; 5 <= N < 15 -> N/15 linear shrinkage; N >= 15 -> full [-8, +8]."""
    as_of = datetime(2026, 12, 13, 9, 30, tzinfo=timezone.utc)

    def _mk_live(count: int, *, outcome: str, ret: float, excess: float) -> list[dict[str, Any]]:
        return [
            {
                "call_id": f"2026-11-{i + 1:02d}:setup_long:NVDA",
                "recorded_date": f"2026-11-{(i % 28) + 1:02d}",
                "evaluated_date": "2026-12-10",
                "scoring_role": "primary_first_call",
                "kind": "setup_long",
                "playbook_key": "leader_momentum",
                "symbol": f"S{i}",
                "position_pct": 8.0,
                "conviction_tier": "A",
                "entry_price": 100.0,
                "exit_price": 100.0 + ret,
                "return_pct": ret,
                "excess_vs_spy_pct": excess,
                "outcome": outcome,
                "status": "graded",
            }
            for i in range(count)
        ]

    # 1) N=3 all WIN -> gated to 0
    s_win3, cal_win3 = _compute_calibrations_and_summary(
        now_utc=as_of, live_entries=_mk_live(3, outcome="WIN", ret=8.0, excess=6.0), replay_entries=[]
    )
    lm_w3 = next(c for c in s_win3.calibrations if c.key == "leader_momentum")
    assert lm_w3.score_adj == 0
    assert cal_win3["leader_momentum"] == 0
    assert lm_w3.sample_gated is True
    assert lm_w3.effective_weight == 0.0

    # 2) N=3 all LOSS -> gated to 0 (small sample noise never punishes core playbook!)
    s_loss3, cal_loss3 = _compute_calibrations_and_summary(
        now_utc=as_of, live_entries=_mk_live(3, outcome="LOSS", ret=-8.0, excess=-6.0), replay_entries=[]
    )
    lm_l3 = next(c for c in s_loss3.calibrations if c.key == "leader_momentum")
    assert lm_l3.score_adj == 0
    assert cal_loss3["leader_momentum"] == 0
    assert lm_l3.sample_gated is True
    assert lm_l3.effective_weight == 0.0

    # 3) N=8 all WIN (+4pp excess) -> linear shrinkage 8/15
    s_win8, cal_win8 = _compute_calibrations_and_summary(
        now_utc=as_of, live_entries=_mk_live(8, outcome="WIN", ret=6.0, excess=4.0), replay_entries=[]
    )
    lm_w8 = next(c for c in s_win8.calibrations if c.key == "leader_momentum")
    assert lm_w8.sample_gated is False
    assert lm_w8.effective_weight == pytest.approx(8.0 / 15.0, abs=1e-3)
    assert 0 < lm_w8.score_adj < 8
    assert cal_win8["leader_momentum"] == lm_w8.score_adj

    # 4) N=15 all WIN (+4pp excess) & N=15 all LOSS (-4pp excess) -> full +8 / -8 weight released
    s_win15, cal_win15 = _compute_calibrations_and_summary(
        now_utc=as_of, live_entries=_mk_live(15, outcome="WIN", ret=6.0, excess=4.0), replay_entries=[]
    )
    lm_w15 = next(c for c in s_win15.calibrations if c.key == "leader_momentum")
    assert lm_w15.sample_gated is False
    assert lm_w15.effective_weight == 1.0
    assert lm_w15.score_adj == 8
    assert cal_win15["leader_momentum"] == 8

    s_loss15, cal_loss15 = _compute_calibrations_and_summary(
        now_utc=as_of, live_entries=_mk_live(15, outcome="LOSS", ret=-6.0, excess=-4.0), replay_entries=[]
    )
    lm_l15 = next(c for c in s_loss15.calibrations if c.key == "leader_momentum")
    assert lm_l15.sample_gated is False
    assert lm_l15.effective_weight == 1.0
    assert lm_l15.score_adj == -8
    assert cal_loss15["leader_momentum"] == -8


# ---------------------------------------------------------------------------
# Task 2: High-Beta / High-ATR Semi & Optical Leader Stop & Target Sharpness
# ---------------------------------------------------------------------------


def test_task2_high_atr_leaders_preserve_anti_whipsaw_stop_and_target_expansion_rr() -> None:
    """High-ATR leaders (MU/COHR/LITE/AVGO) must never get <0.8x ATR whipsaw stops or +18% target cap R/R squeeze."""
    # Case A: High-ATR leader inside 20d box (COHR-like: price=255.83, ATR=24.16 / 9.44%)
    # With BBI=248 (only 0.32x ATR away -> whipsaw trap) and AVWAP=227.5 (1.17x ATR away -> valid structural anchor)
    recent_cohr = [215.0 + i * 2.4 for i in range(19)] + [270.0]
    cohr_ser = SymbolSeries(
        spec=SymbolSpec("COHR", "相干光电", "equity_optical", "US"),
        dates=_trading_dates(21),
        closes=recent_cohr + [255.83],
        opens=recent_cohr + [252.0],
        highs=[c * 1.045 for c in recent_cohr + [255.83]],
        lows=[c * 0.955 for c in recent_cohr + [255.83]],
        high_52w=330.0,
        quote=QuoteItem(sym="COHR", name="相干光电", price=255.83, chg=1.8, tsUtc="2026-12-11T21:00:00Z"),
    )
    qp_cohr = SymbolQuantProfile(
        sym="COHR",
        atr14=24.16,
        atr_pct=9.44,
        bbi=248.0,  # 0.32x ATR -> MUST NOT choke stop
        avwap_low60=227.5,  # 1.17x ATR -> valid structural anchor
        above_bbi=True,
        bbi_slope_up=True,
        resid_ir60=1.2,
    )
    stop_c, tgt_c, rr_c, _, _ = _compute_scenario_levels(
        price=255.83,
        recent_closes=recent_cohr,
        series=cohr_ser,
        quant_profile=qp_cohr,
        prelim_category="leader",
        has_quality_val_cushion=False,
    )
    assert stop_c is not None and tgt_c is not None and rr_c is not None
    stop_atr_mult = (255.83 - stop_c) / 24.16
    assert stop_atr_mult >= 1.0, f"High-ATR COHR stop too tight ({stop_atr_mult:.2f}x ATR < 1.0x)"
    # Target must expand beyond old hardcoded +18% cap (301.88) so R:R stays sharp (>= 1.85)
    assert tgt_c > 255.83 * 1.185, f"COHR target still choked by old 18% cap: {tgt_c}"
    net_rr_c = compute_net_reward_risk(255.83, stop_c, tgt_c)
    assert net_rr_c is not None and net_rr_c >= 1.80, f"COHR net_rr squeezed to {net_rr_c}"

    # Case B: Ultra-high-ATR (13% ATR) leader -> stop must NEVER compress below 0.8x ATR (old 10.5% cap gave 0.80x)
    recent_uv = [90.0 + i * 0.6 for i in range(19)] + [112.0]
    uv_ser = SymbolSeries(
        spec=SymbolSpec("LITE", "Lumentum", "equity_optical", "US"),
        dates=_trading_dates(21),
        closes=recent_uv + [100.0],
        opens=recent_uv + [99.0],
        highs=[c * 1.06 for c in recent_uv + [100.0]],
        lows=[c * 0.94 for c in recent_uv + [100.0]],
        high_52w=140.0,
        quote=QuoteItem(sym="LITE", name="Lumentum", price=100.0, chg=1.2, tsUtc="2026-12-11T21:00:00Z"),
    )
    qp_uv = SymbolQuantProfile(sym="LITE", atr14=13.0, atr_pct=13.0, bbi=96.0, above_bbi=True, resid_ir60=1.1)
    stop_uv, tgt_uv, rr_uv, _, _ = _compute_scenario_levels(
        price=100.0,
        recent_closes=recent_uv,
        series=uv_ser,
        quant_profile=qp_uv,
        prelim_category="leader",
        has_quality_val_cushion=False,
    )
    assert stop_uv is not None and tgt_uv is not None and rr_uv is not None
    assert (100.0 - stop_uv) / 13.0 >= 1.0, f"Ultra-vol stop compressed below 1.0x ATR: stop={stop_uv}"
    assert (compute_net_reward_risk(100.0, stop_uv, tgt_uv) or 0.0) >= 1.65

    # Case C: High-ATR Spring reversal at 20d low with close POC -> must NOT collapse to None or net_rr < 1.0
    recent_sp = [105.0 + i * 0.5 for i in range(20)]
    sp_ser = SymbolSeries(
        spec=SymbolSpec("MU", "美光", "equity_ai", "US"),
        dates=_trading_dates(21),
        closes=recent_sp + [100.0],
        opens=recent_sp + [101.0],
        highs=[c * 1.04 for c in recent_sp + [100.0]],
        lows=[c * 0.96 for c in recent_sp + [100.0]],
        high_52w=150.0,
        quote=QuoteItem(sym="MU", name="美光", price=100.0, chg=1.5, tsUtc="2026-12-11T21:00:00Z"),
    )
    qp_sp = SymbolQuantProfile(
        sym="MU",
        atr14=8.6,
        atr_pct=8.6,
        poc_90d=107.0,  # Only +7% away while ATR stop is ~12% -> old code returned (None, None, None)!
        liquidity_sweep_bull=True,
        above_bbi=True,
    )
    stop_sp, tgt_sp, rr_sp, _, _ = _compute_scenario_levels(
        price=100.0,
        recent_closes=recent_sp,
        series=sp_ser,
        quant_profile=qp_sp,
        prelim_category="dip",
        has_quality_val_cushion=False,
    )
    assert stop_sp is not None and tgt_sp is not None and rr_sp is not None
    assert (100.0 - stop_sp) / 8.6 >= 1.0
    assert (compute_net_reward_risk(100.0, stop_sp, tgt_sp) or 0.0) >= 1.50

    # Case D: High-ATR right-side 20d breakout (Case 2, price >= upper_bound) must symmetrically expand target cap
    # with atr_pct_ext (never choked by old +18%/+25% static caps, yet bounded at +35% on extreme ATR spikes).
    recent_bo = [165.0 + i * 1.5 for i in range(20)]  # upper_bound = 193.5
    bo_ser = SymbolSeries(
        spec=SymbolSpec("MU", "美光", "equity_ai", "US"),
        dates=_trading_dates(21),
        closes=recent_bo + [200.0],
        opens=recent_bo + [196.0],
        highs=[c * 1.035 for c in recent_bo + [200.0]],
        lows=[c * 0.965 for c in recent_bo + [200.0]],
        high_52w=240.0,
        quote=QuoteItem(sym="MU", name="美光", price=200.0, chg=3.2, tsUtc="2026-12-11T21:00:00Z"),
    )
    # 7% ATR breakout (atr14=14.0 on price=200.0): anti-whipsaw stop >= 1.0x ATR & unsqueezed R/R >= 1.80
    qp_bo_7 = SymbolQuantProfile(
        sym="MU",
        atr14=14.0,
        atr_pct=7.0,
        bbi=192.0,  # 0.57x ATR -> ignored by anti-whipsaw floor
        chandelier_22=177.0,  # 1.64x ATR -> valid structural anchor
        above_bbi=True,
        bbi_slope_up=True,
        resid_ir60=1.25,
    )
    stop_bo7, tgt_bo7, rr_bo7, label_bo7, _ = _compute_scenario_levels(
        price=200.0,
        recent_closes=recent_bo,
        series=bo_ser,
        quant_profile=qp_bo_7,
        prelim_category="leader",
        has_quality_val_cushion=False,
    )
    assert label_bo7 == "突破态ATR×趋势止损锚"
    assert stop_bo7 is not None and tgt_bo7 is not None and rr_bo7 is not None
    assert (200.0 - stop_bo7) / 14.0 >= 1.05
    assert tgt_bo7 > 200.0 * 1.185, f"7% ATR breakout target squeezed below +18.5%: {tgt_bo7}"
    assert tgt_bo7 <= 200.0 * 1.25 + 1e-6
    assert (compute_net_reward_risk(200.0, stop_bo7, tgt_bo7) or 0.0) >= 1.75

    # 12.5% ultra-high ATR breakout: stop expands toward 15% & target cap symmetrically expands beyond +25% up to +35%
    qp_bo_125 = SymbolQuantProfile(sym="COHR", atr14=25.0, atr_pct=12.5, bbi=190.0, above_bbi=True, resid_ir60=1.3)
    stop_bo125, tgt_bo125, rr_bo125, _, _ = _compute_scenario_levels(
        price=200.0,
        recent_closes=recent_bo,
        series=bo_ser,
        quant_profile=qp_bo_125,
        prelim_category="leader",
        has_quality_val_cushion=False,
    )
    assert stop_bo125 is not None and tgt_bo125 is not None and rr_bo125 is not None
    assert (200.0 - stop_bo125) / 25.0 >= 1.05
    assert tgt_bo125 > 200.0 * 1.25, f"12.5% ATR breakout target should expand symmetrically past +25%: {tgt_bo125}"
    assert tgt_bo125 <= 200.0 * 1.35 + 1e-6
    assert (compute_net_reward_risk(200.0, stop_bo125, tgt_bo125) or 0.0) >= 1.85

    # Extreme 20% ATR spike breakout: bounded cleanly at symmetric +35% ceiling (never runaway +48%)
    qp_bo_20 = SymbolQuantProfile(sym="COHR", atr14=40.0, atr_pct=20.0, bbi=190.0, above_bbi=True)
    stop_bo20, tgt_bo20, rr_bo20, _, _ = _compute_scenario_levels(
        price=200.0,
        recent_closes=recent_bo,
        series=bo_ser,
        quant_profile=qp_bo_20,
        prelim_category="leader",
        has_quality_val_cushion=False,
    )
    assert stop_bo20 is not None and tgt_bo20 is not None and rr_bo20 is not None
    assert tgt_bo20 == pytest.approx(270.0, abs=0.05)


def test_task2_v39_offline_replay_preserves_offensive_sharpness_on_core_leaders() -> None:
    """Replay v3.9 snapshot leaders (COR/META/AVGO/MU/COHR) offline: zero irrational tier/position degradation."""
    v39 = StateResponse.model_validate(json.loads(FIXTURE_V39.read_text(encoding="utf-8")))
    n = 100
    dates = _trading_dates(n, end=date(2026, 12, 11))

    def _mk_leader_ser(sym: str, name: str, cat: str, price: float, atr_pct: float) -> SymbolSeries:
        half_rng = max(0.008, atr_pct / 200.0)
        start = round(price * 0.78, 2)
        pre_end = round(price / 1.018, 2)
        closes = [round(start + (pre_end - start) * (i / (n - 2)), 2) for i in range(n - 1)] + [price]
        opens = [round(c * (1.0 - half_rng * 0.25), 2) for c in closes]
        highs = [round(c * (1.0 + half_rng), 2) for c in closes]
        lows = [round(c * (1.0 - half_rng), 2) for c in closes]
        vols = [4_000_000.0 if i < n - 1 else 5_600_000.0 for i in range(n)]
        return SymbolSeries(
            spec=SymbolSpec(sym, name, cat, "US"),
            dates=dates,
            closes=closes,
            opens=opens,
            highs=highs,
            lows=lows,
            volumes=vols,
            high_52w=round(max(highs) * 1.08, 2),
            quote=QuoteItem(
                sym=sym,
                name=name,
                price=price,
                chg=1.8,
                r5=4.5,
                r20=12.0,
                source="offline_v39_replay",
                tsUtc=f"{dates[-1]}T21:00:00Z",
            ),
        )

    smap = {
        "SPY": _mk_leader_ser("SPY", "SPY", "etf", 600.0, 1.1),
        "COR": _mk_leader_ser("COR", "Cencora森科拉", "equity_healthcare", 361.72, 2.25),
        "META": _mk_leader_ser("META", "Meta", "equity_tech", 687.34, 3.96),
        "AVGO": _mk_leader_ser("AVGO", "博通", "equity_ai", 350.80, 5.21),
        "MU": _mk_leader_ser("MU", "美光", "equity_ai", 756.75, 8.66),
        "COHR": _mk_leader_ser("COHR", "相干光电", "equity_optical", 255.83, 9.44),
    }
    mkt = _make_snapshot(smap)
    for sym, pe in (("COR", 18.0), ("META", 21.0), ("AVGO", 24.0), ("MU", 14.0), ("COHR", 22.0)):
        mkt.valuations[sym] = EquityValuation(
            forward_pe=pe,
            historical_forward_pe=(pe * 1.25, pe * 1.20, pe * 1.30),
            source_url=f"https://finance.yahoo.com/quote/{sym}/key-statistics/",
        )
    sec_funds = {
        sym: {"quality_grade": "A", "roe_pct": 28.0, "rev_yoy_pct": 24.0, "filed_date": "2026-11-15"}
        for sym in ("COR", "META", "AVGO", "MU", "COHR")
    }

    setups = build_setups(
        v39.mainlines,
        mkt,
        macro_budget_pct=100,
        sec_fundamentals=sec_funds,
        target_portfolio_pct=65,
    )
    by_sym = {s.symbol: s for s in setups}
    for sym in ("COR", "META", "AVGO", "MU", "COHR"):
        assert sym in by_sym, f"Missing core leader {sym} in setups"
        st = by_sym[sym]
        assert st.conviction_tier in ("A", "B"), f"{sym} degraded below A/B: tier={st.conviction_tier} score={st.conviction_score}"
        assert st.invalidation_price is not None and st.target_price is not None and st.last_price is not None
        atr14 = st.technicals.atr14 if (st.technicals and st.technicals.atr14) else None
        assert atr14 is not None and atr14 > 0
        assert (st.last_price - st.invalidation_price) / atr14 >= 0.95, f"{sym} stop too tight vs ATR"
        assert (st.risk_guide is not None and st.risk_guide.eligible)
        assert (st.risk_guide.net_reward_risk or 0.0) >= 1.50
        assert st.position_pct > 0, f"{sym} offensive allocation collapsed to 0%"


# ---------------------------------------------------------------------------
# Task 3: Cross-Desk Read-Only Bridge Contract (StateResponse.meta)
# ---------------------------------------------------------------------------


def test_task3_cross_desk_meta_readonly_bridge_contract_and_zero_internal_enum_leakage(tmp_path: Path) -> None:
    """Lock StateResponse.meta bridge fields (non-empty str) & zero internal enum leakage across snapshot + live cycle."""
    required_bridge_fields = ("plain_guide", "headline", "stance", "regime", "badge", "updatedAt")
    narrative_fields = ("plain_guide", "headline", "stance", "regime")
    enum_re = re.compile(
        r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(tok) for tok in _FORBIDDEN_INTERNAL_ENUMS) + r")(?![A-Za-z0-9_])"
    )

    def _assert_meta_bridge_clean(state_obj: StateResponse, label: str) -> None:
        dumped_meta = state_obj.model_dump(mode="json")["meta"]
        for field in required_bridge_fields:
            assert field in dumped_meta, f"[{label}] Missing required bridge field meta.{field}"
            val = dumped_meta[field]
            assert isinstance(val, str) and len(val.strip()) > 0, (
                f"[{label}] Bridge field meta.{field} must be non-empty str, got {val!r}"
            )
            attr_val = getattr(state_obj.meta, field)
            assert isinstance(attr_val, str) and len(attr_val.strip()) > 0
        for field in narrative_fields:
            txt = dumped_meta[field]
            leaked = enum_re.findall(txt)
            assert not leaked, f"[{label}] Internal enum token leaked in meta.{field}: {leaked} (text={txt!r})"

    # 1) Legacy v3.9 snapshot deserialization must populate meta.updatedAt seamlessly & pass all bridge invariants
    v39 = StateResponse.model_validate(json.loads(FIXTURE_V39.read_text(encoding="utf-8")))
    _assert_meta_bridge_clean(v39, "v39_snapshot")

    # 2) Full offline research cycle across multiple sessions must pass all bridge invariants
    for now_utc in (
        datetime(2026, 12, 13, 9, 30, tzinfo=timezone.utc),  # Weekend OFF_HOURS
        datetime(2026, 12, 10, 2, 30, tzinfo=timezone.utc),  # 23H NIGHT_SESSION
        datetime(2026, 12, 10, 12, 30, tzinfo=timezone.utc),  # PRE_MARKET
    ):
        bundle = _make_test_bundle(now_utc)
        res = asyncio.run(run_research_cycle(bundle, state_path=tmp_path / "state.json", use_llm=False, persist=False))
        _assert_meta_bridge_clean(res.state, f"cycle_{now_utc.isoformat()}")

    # 3) Auditor must actively scrub leaked internal enum tokens injected into meta narratives by an LLM
    now_utc = datetime(2026, 12, 10, 12, 30, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)
    dec = evaluate_governance_window(now_utc, has_prev_state=False)
    dirty_state = draft_to_state_response(build_deterministic_draft(bundle, None, dec), bundle, dec)
    dirty_meta = dirty_state.meta.model_copy(
        update={
            "plain_guide": "当前处于 PRE_MARKET 时段，波动率状态 amber_elevated，标的处于 IN_ENTRY_ZONE，规避 VETO_AVOID。",
            "headline": "NIGHT_SESSION 异动叠加 amber_inverted 警示，部分资产进入 ABOVE_ENTRY_ZONE_WAIT",
            "stance": "当前 CASH_PARK_ACTIVE 压舱，OFF_HOURS 保持耐心",
            "regime": "amber_elevated · 震荡防守",
        }
    )
    dirty_state = dirty_state.model_copy(update={"meta": dirty_meta})
    repaired, report = audit_and_repair_state(dirty_state, bundle, engine_mode="deepseek", model_used="deepseek-flash")
    assert report.passed is True
    _assert_meta_bridge_clean(repaired, "auditor_scrubbed")
