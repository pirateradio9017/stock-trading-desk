"""Closed-loop Prediction Ledger, Causal Walk-Forward Calibration & Self-Evolution Engine.

Makes the trading desk progressively smarter as it runs:
1. Harvests prior accepted states & records live mainline/setup calls into `evolution_ledger.json`.
2. Automatically grades matured calls against realized OHLCV & SPY benchmark returns (zero fabrication).
3. Runs a strictly bar-t causal (zero-lookahead) 20-trading-day walk-forward replay across the US universe
   so adaptive calibration works immediately even on Day 1 while clearly separating `live_ledger` vs `causal_replay`.
4. Computes Bayesian-shrunk score adjustments (`[-7, +7]` pts) per tactical archetype and feeds them directly
   into `build_setups()` conviction scoring + injects empirical mistake-prevention rules into LLM prompts.
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from src.config import TZ_CN, TZ_ET
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.models.schemas import (
    EvolutionSummary,
    GradedCallItem,
    PlaybookCalibration,
    QuoteItem,
    StateResponse,
)
from src.research.quant_signals import compute_symbol_quant_profile, is_crypto_observation_only

logger = logging.getLogger(__name__)

MAX_LEDGER_ENTRIES = 260
EVAL_HORIZON_SESSIONS = 3
MAX_HOLD_SESSIONS = 5

_DEFENSIVE_SYMS = frozenset({"XLE", "LMT", "XLP", "XLU", "TLT", "GLD"})
_HIGH_RISK_CATS = frozenset({"equity_cloud_power", "equity_crypto"})
_REPLAY_EXCLUDES = frozenset({"^GSPC", "^IXIC", "SPY", "HYG", "LQD"})

PLAYBOOK_META: tuple[tuple[str, str], ...] = (
    ("leader_momentum", "右侧残差主升"),
    ("vcp_breakout", "VCP/支点突破"),
    ("spring_reversal", "Spring扫损反转"),
    ("deep_value_dip", "错杀估值回撤"),
    ("defensive_hedge", "宏观防御对冲"),
    ("ice_veto_guard", "量价否决排雷"),
)
_PLAYBOOK_LABEL_MAP: dict[str, str] = dict(PLAYBOOK_META)
_ARCHETYPE_CAUTION_HINTS: dict[str, str] = {
    "leader_momentum": "收缩高位右侧追涨，须待缩量回踩均线或放量突破再跟",
    "vcp_breakout": "提高突破量比确认门槛（≥1.15x），严防窄幅假突破回落",
    "spring_reversal": "仅认带量收回关键支撑的二次确认，严防弱反弹诱多",
    "deep_value_dip": "严防无企稳信号的纯回撤早抄底",
    "defensive_hedge": "防御轮动持续性偏弱时仅作对冲观察，勿逆势追高防御板块",
}


def ledger_path_for(state_path: Path) -> Path:
    return state_path.parent / "evolution_ledger.json"


def _load_raw_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_list: list[Any] = []
        if isinstance(data, dict) and isinstance(data.get("entries"), list):
            raw_list = data["entries"]
        elif isinstance(data, list):
            raw_list = data
        return [
            x for x in raw_list
            if isinstance(x, dict)
            and not (
                str(x.get("kind") or "").startswith("setup_")
                and is_crypto_observation_only(str(x.get("symbol") or ""))
            )
        ]
    except Exception as exc:
        logger.warning("Failed to read evolution ledger %s: %s", path, exc)
    return []


def _save_raw_ledger(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    trimmed = entries[-MAX_LEDGER_ENTRIES:]
    payload = {"version": 1, "entries": trimmed}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _extract_state_et_date(state: StateResponse) -> str | None:
    raw_sync = state.serverSyncedAt.strip()
    if len(raw_sync) >= 16:
        try:
            norm = raw_sync[:19].replace("/", "-")
            if len(norm) >= 16 and norm[10] in (" ", "T"):
                parts = norm.split()
                ymd = [int(x) for x in parts[0].split("-")]
                hms = [int(x) for x in parts[1].split(":")]
                dt_cn = datetime(
                    ymd[0], ymd[1], ymd[2], hms[0], hms[1], hms[2] if len(hms) > 2 else 0, tzinfo=TZ_CN
                )
                return dt_cn.astimezone(TZ_ET).date().isoformat()
        except Exception:
            pass
    return None


def _spy_close_on_or_before(market: MarketSnapshot, target_date: str) -> float | None:
    smap = getattr(market, "series_map", None) or {}
    spy = smap.get("SPY") or smap.get("^GSPC")
    if spy is None or not spy.dates:
        return None
    best: float | None = None
    for d, c in zip(spy.dates, spy.closes):
        if d <= target_date and c and math.isfinite(c) and c > 0:
            best = float(c)
    return best


def _symbol_close_on_or_before(series: SymbolSeries | None, target_date: str) -> float | None:
    if series is None or not series.dates:
        return None
    best: float | None = None
    for d, c in zip(series.dates, series.closes):
        if d <= target_date and c and math.isfinite(c) and c > 0:
            best = float(c)
    return best


def _classify_setup_playbook_key(
    category: str,
    ice_veto: bool,
    spring: bool,
    vcp_or_pivot: bool,
) -> str:
    if ice_veto or category == "avoid":
        return "ice_veto_guard"
    if spring:
        return "spring_reversal"
    if vcp_or_pivot:
        return "vcp_breakout"
    if category == "leader":
        return "leader_momentum"
    if category == "dip":
        return "deep_value_dip"
    if category == "hedge":
        return "defensive_hedge"
    return "leader_momentum"


def _extract_entries_from_state(
    state: StateResponse,
    market: MarketSnapshot,
    recorded_date: str,
) -> list[dict[str, Any]]:
    """Build idempotent ledger entries from an accepted StateResponse."""
    smap = getattr(market, "series_map", None) or {}
    spy_px = _spy_close_on_or_before(market, recorded_date)
    if spy_px is None:
        q_spy = market.get_quote("SPY")
        spy_px = q_spy.price if (q_spy and q_spy.price) else None

    out: list[dict[str, Any]] = []

    # 1. Offensive ("sage") and defensive/caution ("terra") Mainline anchor calls
    for m in state.mainlines[:5]:
        sym = m.anchor_sym.upper()
        ser = smap.get(sym)
        px = _symbol_close_on_or_before(ser, recorded_date)
        if px is None:
            q = market.get_quote(sym)
            px = q.price if (q and q.price and q.price > 0) else None
        if px is None or px <= 0:
            continue
        if m.action_tone not in ("sage", "terra"):
            continue

        is_veto = m.action_tone == "terra" or bool(m.technicals and m.technicals.ice_veto)
        pb_key = (
            "ice_veto_guard"
            if is_veto
            else ("defensive_hedge" if sym in _DEFENSIVE_SYMS else "leader_momentum")
        )
        out.append(
            {
                "call_id": f"{recorded_date}:mainline:{sym}",
                "recorded_date": recorded_date,
                "kind": "setup_veto" if is_veto else "mainline",
                "playbook_key": pb_key,
                "symbol": sym,
                "label": f"{m.id} {m.title[:10]}",
                "stance": m.action,
                "tone": m.action_tone,
                "entry_price": round(float(px), 4),
                "spy_entry_price": round(float(spy_px), 4) if spy_px else None,
                "stop_price": round(float(m.flip), 4) if m.flip > 0 else None,
                "target_price": round(float(m.accel), 4) if m.accel > 0 else None,
                "status": "open",
            }
        )

    # 2. Ranked A/B actionable setups & explicit D/veto risk guards
    for s in state.setups:
        sym = s.symbol.upper()
        ser_s = smap.get(sym)
        spec_cat = ser_s.spec.category if ser_s is not None else ""
        px = s.last_price
        if px is None or px <= 0 or is_crypto_observation_only(sym, spec_cat):
            continue
        ice_v = bool(s.technicals and s.technicals.ice_veto)
        spring = bool(s.technicals and s.technicals.liquidity_sweep_bull)
        vcp_piv = bool(s.technicals and (s.technicals.vcp_squeeze or s.technicals.pocket_pivot))

        if s.conviction_tier in ("A", "B") and s.risk_guide and s.risk_guide.eligible:
            pb_key = _classify_setup_playbook_key(s.category, False, spring, vcp_piv)
            out.append(
                {
                    "call_id": f"{recorded_date}:setup_long:{sym}",
                    "recorded_date": recorded_date,
                    "kind": "setup_long",
                    "playbook_key": pb_key,
                    "symbol": sym,
                    "label": f"#{s.rank or '-'} {s.name or sym}",
                    "stance": s.conviction_label or s.category_label,
                    "tone": "sage",
                    "entry_price": round(float(px), 4),
                    "spy_entry_price": round(float(spy_px), 4) if spy_px else None,
                    "stop_price": s.invalidation_price,
                    "target_price": s.target_price,
                    "status": "open",
                }
            )
        elif ice_v or s.category == "avoid" or s.conviction_tier == "D":
            out.append(
                {
                    "call_id": f"{recorded_date}:setup_veto:{sym}",
                    "recorded_date": recorded_date,
                    "kind": "setup_veto",
                    "playbook_key": "ice_veto_guard",
                    "symbol": sym,
                    "label": f"{s.name or sym} 风险排雷",
                    "stance": "量价否决" if ice_v else "风险警示",
                    "tone": "terra",
                    "entry_price": round(float(px), 4),
                    "spy_entry_price": round(float(spy_px), 4) if spy_px else None,
                    "stop_price": None,
                    "target_price": None,
                    "status": "open",
                }
            )
    return out


def _grade_single_entry(entry: dict[str, Any], market: MarketSnapshot) -> dict[str, Any]:
    """Grade an open ledger entry if future bars or target/stop barriers have materialized."""
    if entry.get("status") == "graded":
        return entry

    sym = str(entry.get("symbol") or "").upper()
    rec_date = str(entry.get("recorded_date") or "")
    entry_px = entry.get("entry_price")
    if not sym or not rec_date or not isinstance(entry_px, (int, float)) or entry_px <= 0:
        return entry

    smap = getattr(market, "series_map", None) or {}
    ser = smap.get(sym)
    if ser is None or not ser.dates:
        return entry

    has_hl = len(ser.highs) == len(ser.closes) and len(ser.lows) == len(ser.closes)
    future_indices = [i for i, d in enumerate(ser.dates) if d > rec_date and ser.closes[i] > 0]
    if not future_indices:
        return entry

    kind = entry.get("kind", "setup_long")
    stop_px = entry.get("stop_price")
    tgt_px = entry.get("target_price")
    window_idx = future_indices[:MAX_HOLD_SESSIONS]

    barrier_hit = False
    eval_idx = window_idx[min(len(window_idx) - 1, EVAL_HORIZON_SESSIONS - 1)]
    exit_px = float(ser.closes[eval_idx])
    eval_date = ser.dates[eval_idx]
    note = ""

    if kind in ("mainline", "setup_long"):
        for idx in window_idx:
            hi = float(ser.highs[idx]) if has_hl else float(ser.closes[idx])
            lo = float(ser.lows[idx]) if has_hl else float(ser.closes[idx])
            cl = float(ser.closes[idx])
            if isinstance(stop_px, (int, float)) and 0 < stop_px < entry_px and lo <= stop_px:
                barrier_hit = True
                eval_idx = idx
                eval_date = ser.dates[idx]
                exit_px = float(cl if not has_hl else min(cl, stop_px))
                note = f"触及防守证伪位 ${stop_px:.2f}"
                break
            if isinstance(tgt_px, (int, float)) and tgt_px > entry_px and hi >= tgt_px:
                barrier_hit = True
                eval_idx = idx
                eval_date = ser.dates[idx]
                exit_px = float(cl if not has_hl else max(cl, tgt_px))
                note = f"触及向上确认/目标位 ${tgt_px:.2f}"
                break

    # Wait until at least 2 completed sessions unless a barrier was already hit
    if not barrier_hit and len(future_indices) < 2:
        return entry

    ret_pct = round((exit_px / float(entry_px) - 1.0) * 100.0, 2)
    spy_entry = entry.get("spy_entry_price") or _spy_close_on_or_before(market, rec_date)
    spy_exit = _spy_close_on_or_before(market, eval_date)
    excess_pct: float | None = None
    if spy_entry and spy_exit and spy_entry > 0:
        spy_ret = (spy_exit / float(spy_entry) - 1.0) * 100.0
        excess_pct = round(ret_pct - spy_ret, 2)

    if kind == "setup_veto":
        if ret_pct <= -0.8 or (excess_pct is not None and excess_pct <= -0.8):
            outcome = "VETO_SAVED"
            note = note or f"成功规避后续走弱（标的 {ret_pct:+.2f}%）"
        elif ret_pct >= 3.0 and (excess_pct is None or excess_pct >= 1.5):
            outcome = "VETO_MISSED"
            note = note or f"风控防守踏空右侧反弹（{ret_pct:+.2f}%）"
        else:
            outcome = "VETO_SAVED" if ret_pct <= 0.5 else "NEUTRAL"
            note = note or "风控观望期内窄幅震荡"
    else:
        if "防守证伪位" in note or (ret_pct <= -1.2 and (excess_pct is None or excess_pct < 0.0)):
            outcome = "LOSS"
            note = note or f"阶段回撤 {ret_pct:+.2f}% 未达预期"
        elif "目标位" in note or ret_pct >= 1.0 or (excess_pct is not None and excess_pct >= 0.8 and ret_pct > -0.3):
            outcome = "WIN"
            note = note or f"顺势兑现（相对SPY {excess_pct or 0:+.2f}pp）"
        else:
            outcome = "NEUTRAL"
            note = note or "区间拉锯待突破"

    updated = dict(entry)
    updated.update(
        {
            "status": "graded",
            "evaluated_date": eval_date,
            "exit_price": round(exit_px, 4),
            "return_pct": ret_pct,
            "excess_vs_spy_pct": excess_pct,
            "outcome": outcome,
            "note": note,
        }
    )
    return updated


def _truncated_series(series: SymbolSeries, end_exclusive: int) -> SymbolSeries:
    """Slice SymbolSeries strictly up to `end_exclusive` bars so zero future data can leak."""
    closes = list(series.closes[:end_exclusive])
    dates = list(series.dates[:end_exclusive])
    last_c = closes[-1]
    r1 = round((last_c / closes[-2] - 1.0) * 100.0, 2) if len(closes) >= 2 and closes[-2] > 0 else 0.0
    r5 = round((last_c / closes[-6] - 1.0) * 100.0, 2) if len(closes) >= 6 and closes[-6] > 0 else 0.0
    r20 = round((last_c / closes[-21] - 1.0) * 100.0, 2) if len(closes) >= 21 and closes[-21] > 0 else 0.0
    q = QuoteItem(
        sym=series.spec.sym,
        name=series.spec.name,
        price=last_c,
        chg=r1,
        r5=r5,
        r20=r20,
        source="causal_replay",
        tsUtc=f"{dates[-1]}T21:00:00Z",
    )
    has_hl = len(series.highs) == len(series.closes) and len(series.lows) == len(series.closes)
    has_op = len(series.opens) == len(series.closes)
    has_vol = len(series.volumes) == len(series.closes)
    hi_slice = list(series.highs[:end_exclusive]) if has_hl else []
    hi_52 = max(hi_slice) if hi_slice else max(closes)
    return SymbolSeries(
        spec=series.spec,
        dates=dates,
        closes=closes,
        quote=q,
        high_52w=hi_52,
        opens=list(series.opens[:end_exclusive]) if has_op else [],
        highs=hi_slice,
        lows=list(series.lows[:end_exclusive]) if has_hl else [],
        volumes=list(series.volumes[:end_exclusive]) if has_vol else [],
    )


def _run_causal_walkforward_replay(
    market: MarketSnapshot,
    *,
    window_days: int = 20,
    horizon: int = 3,
) -> list[dict[str, Any]]:
    """Run strictly bar-t causal non-overlapping 3-day walk-forward checks over last `window_days`."""
    smap = getattr(market, "series_map", None) or {}
    spy = smap.get("SPY") or smap.get("^GSPC")
    if spy is None or len(spy.closes) < 32:
        return []

    spy_by_date = {d: c for d, c in zip(spy.dates, spy.closes) if c and c > 0}
    records: list[dict[str, Any]] = []

    for sym, series in smap.items():
        if sym in _REPLAY_EXCLUDES:
            continue
        if series.spec.region != "US" and sym != "ASML":
            continue
        cat = series.spec.category
        if not (cat.startswith("equity_") or cat.endswith("etf")):
            continue
        if is_crypto_observation_only(sym, cat):
            continue

        n = len(series.closes)
        if n < 32 or len(series.dates) != n:
            continue

        start_idx = max(25, n - window_days - horizon)
        end_idx = n - horizon
        if start_idx >= end_idx:
            continue

        for t in range(start_idx, end_idx, horizon):
            rec_date = series.dates[t]
            eval_date = series.dates[t + horizon]
            entry_px = series.closes[t]
            exit_px = series.closes[t + horizon]
            if not (entry_px and exit_px and entry_px > 0 and exit_px > 0):
                continue

            sub_ser = _truncated_series(series, t + 1)
            spy_cut = [i for i, d in enumerate(spy.dates) if d <= rec_date]
            sub_spy = _truncated_series(spy, spy_cut[-1] + 1) if len(spy_cut) >= 25 else None
            prof = compute_symbol_quant_profile(sub_ser, bench_series=sub_spy)

            r20_t = sub_ser.quote.r20 if sub_ser.quote else None
            pb_key: str | None = None
            kind: Literal["setup_long", "setup_veto"] = "setup_long"
            stance = ""

            if prof.ice_veto:
                pb_key = "ice_veto_guard"
                kind = "setup_veto"
                stance = "量价否决"
            elif prof.liquidity_sweep_bull:
                pb_key = "spring_reversal"
                stance = "Spring扫损"
            elif (prof.vcp_squeeze or prof.pocket_pivot) and prof.above_bbi is True:
                pb_key = "vcp_breakout"
                stance = "VCP/支点"
            elif sym in _DEFENSIVE_SYMS and prof.above_bbi is True:
                pb_key = "defensive_hedge"
                stance = "防御顺势"
            elif (
                prof.above_bbi is True
                and not prof.fly_overheat
                and ((prof.resid_ir60 is not None and prof.resid_ir60 >= 0.5) or prof.macd_state == "bull")
            ):
                pb_key = "leader_momentum"
                stance = "右侧主升"
            elif cat not in _HIGH_RISK_CATS and r20_t is not None and r20_t <= -12.0:
                pb_key = "deep_value_dip"
                stance = "深度回撤抄底"

            if pb_key is None:
                continue

            ret_pct = round((exit_px / entry_px - 1.0) * 100.0, 2)
            s0 = spy_by_date.get(rec_date)
            s1 = spy_by_date.get(eval_date)
            excess = round(ret_pct - ((s1 / s0 - 1.0) * 100.0), 2) if (s0 and s1 and s0 > 0) else None

            if kind == "setup_veto":
                if ret_pct <= -0.5 or (excess is not None and excess <= -0.5):
                    outcome = "VETO_SAVED"
                elif ret_pct >= 2.5 and (excess is None or excess >= 1.2):
                    outcome = "VETO_MISSED"
                else:
                    outcome = "NEUTRAL"
            else:
                if ret_pct > 0.3 and (excess is None or excess >= 0.0):
                    outcome = "WIN"
                elif ret_pct <= -0.8 or (excess is not None and excess <= -0.8):
                    outcome = "LOSS"
                else:
                    outcome = "NEUTRAL"

            records.append(
                {
                    "recorded_date": rec_date,
                    "evaluated_date": eval_date,
                    "kind": kind,
                    "playbook_key": pb_key,
                    "symbol": sym,
                    "label": f"{series.spec.name} ({stance})",
                    "stance": stance,
                    "entry_price": round(float(entry_px), 2),
                    "exit_price": round(float(exit_px), 2),
                    "return_pct": ret_pct,
                    "excess_vs_spy_pct": excess,
                    "outcome": outcome,
                    "source_mode": "causal_replay",
                    "note": f"3日因果回放 {ret_pct:+.2f}%" + (f" (超额 {excess:+.2f}pp)" if excess is not None else ""),
                }
            )
    return records


def _compute_calibrations_and_summary(
    *,
    now_utc: datetime,
    live_entries: list[dict[str, Any]],
    replay_entries: list[dict[str, Any]],
) -> tuple[EvolutionSummary, dict[str, int]]:
    """Aggregate live + causal-replay performance, compute Bayesian score adjustments & adaptive rules."""
    cn_ts = now_utc.astimezone(TZ_CN).strftime("%Y-%m-%d %H:%M UTC+8")

    live_graded = [e for e in live_entries if e.get("status") == "graded"]
    live_pending = sum(1 for e in live_entries if e.get("status") == "open")

    live_long_graded = [e for e in live_graded if e.get("kind") in ("mainline", "setup_long")]
    live_wins = sum(1 for e in live_long_graded if e.get("outcome") == "WIN")
    live_losses = sum(1 for e in live_long_graded if e.get("outcome") == "LOSS")
    live_decided = live_wins + live_losses
    live_win_rate = round(100.0 * live_wins / live_decided, 1) if live_decided > 0 else None

    all_samples: list[tuple[dict[str, Any], float]] = [
        *((e, 2.0) for e in live_graded),
        *((e, 1.0) for e in replay_entries),
    ]

    calibrations: list[PlaybookCalibration] = []
    cal_map: dict[str, int] = {}

    for pb_key, pb_label in PLAYBOOK_META:
        bucket = [(e, w) for e, w in all_samples if e.get("playbook_key") == pb_key]
        n_raw = len(bucket)
        if n_raw == 0:
            calibrations.append(
                PlaybookCalibration(
                    key=pb_key,
                    label=pb_label,
                    samples=0,
                    win_rate_pct=None,
                    avg_excess_pct=None,
                    score_adj=0,
                    status_note="样本积累中（保持基准权重）",
                )
            )
            cal_map[pb_key] = 0
            continue

        if pb_key == "ice_veto_guard":
            saved_w = sum(w for e, w in bucket if e.get("outcome") == "VETO_SAVED")
            missed_w = sum(w for e, w in bucket if e.get("outcome") == "VETO_MISSED")
            tot_w = saved_w + missed_w
            save_rate = round(100.0 * saved_w / tot_w, 1) if tot_w > 0 else round(
                100.0 * sum(1 for e, _ in bucket if (e.get("return_pct") or 0) <= 0) / n_raw, 1
            )
            avg_ret = sum((e.get("return_pct") or 0.0) * w for e, w in bucket) / sum(w for _, w in bucket)
            # Negative return on vetoed stocks = avoided loss!
            avoided = round(-avg_ret, 2)
            note = (
                f"成功排雷率 {save_rate:.0f}% · 否决后标的平均 {avg_ret:+.2f}%（维持一票否决硬门控）"
            )
            calibrations.append(
                PlaybookCalibration(
                    key=pb_key,
                    label=pb_label,
                    samples=n_raw,
                    win_rate_pct=save_rate,
                    avg_excess_pct=avoided,
                    score_adj=0,
                    status_note=note,
                )
            )
            cal_map[pb_key] = 0
        else:
            win_w = sum(w for e, w in bucket if e.get("outcome") == "WIN")
            loss_w = sum(w for e, w in bucket if e.get("outcome") == "LOSS")
            dec_w = win_w + loss_w
            win_rate = round(100.0 * win_w / dec_w, 1) if dec_w > 0 else 50.0
            ex_vals = [(float(e["excess_vs_spy_pct"]), w) for e, w in bucket if e.get("excess_vs_spy_pct") is not None]
            avg_ex = (
                round(sum(v * w for v, w in ex_vals) / sum(w for _, w in ex_vals), 2)
                if ex_vals
                else round(sum(float(e.get("return_pct") or 0.0) * w for e, w in bucket) / sum(w for _, w in bucket), 2)
            )

            eff_n = sum(w for _, w in bucket)
            shrink = eff_n / (eff_n + 8.0)
            raw_edge = ((win_rate / 100.0) - 0.50) * 11.0 + max(-4.0, min(4.0, avg_ex)) * 1.15
            adj = int(round(max(-7.0, min(7.0, shrink * raw_edge))))
            cal_map[pb_key] = adj

            if adj >= 2:
                status_note = f"近期正反馈验证，信任度自动 +{adj} 分"
            elif adj <= -2:
                status_note = f"近期逆风失效偏多，信任度自动 {adj} 分降权"
            else:
                status_note = "表现中性，维持标准权重"

            calibrations.append(
                PlaybookCalibration(
                    key=pb_key,
                    label=pb_label,
                    samples=n_raw,
                    win_rate_pct=win_rate,
                    avg_excess_pct=avg_ex,
                    score_adj=adj,
                    status_note=status_note,
                )
            )

    # Aggregate top-conviction long stats vs veto stats
    long_keys = {"leader_momentum", "vcp_breakout", "spring_reversal", "defensive_hedge"}
    ab_bucket = [(e, w) for e, w in all_samples if e.get("playbook_key") in long_keys and e.get("kind") != "setup_veto"]
    ab_win_w = sum(w for e, w in ab_bucket if e.get("outcome") == "WIN")
    ab_loss_w = sum(w for e, w in ab_bucket if e.get("outcome") == "LOSS")
    ab_wr = round(100.0 * ab_win_w / (ab_win_w + ab_loss_w), 1) if (ab_win_w + ab_loss_w) > 0 else None
    ab_ex_vals = [(float(e["excess_vs_spy_pct"]), w) for e, w in ab_bucket if e.get("excess_vs_spy_pct") is not None]
    ab_avg_ex = round(sum(v * w for v, w in ab_ex_vals) / sum(w for _, w in ab_ex_vals), 2) if ab_ex_vals else None

    veto_cal = next((c for c in calibrations if c.key == "ice_veto_guard"), None)
    veto_save_rate = veto_cal.win_rate_pct if veto_cal else None
    veto_avoided = veto_cal.avg_excess_pct if veto_cal else None

    # Build adaptive self-evolution rules for human & LLM prompt consumption
    long_cals = [c for c in calibrations if c.key != "ice_veto_guard" and c.samples >= 2 and c.win_rate_pct is not None]
    long_cals_sorted = sorted(long_cals, key=lambda c: (c.score_adj, c.avg_excess_pct or 0.0), reverse=True)

    adaptive_rules: list[str] = []
    if long_cals_sorted and long_cals_sorted[0].score_adj >= 1:
        top_c = long_cals_sorted[0]
        adaptive_rules.append(
            f"顺风加权战法：「{top_c.label}」近阶段胜率 {top_c.win_rate_pct:.0f}%（3日超额 {top_c.avg_excess_pct or 0:+.2f}pp，样本 {top_c.samples}），信任度引擎自动 {top_c.score_adj:+d} 分。"
        )
    if long_cals_sorted and long_cals_sorted[-1].score_adj <= -1:
        bot_c = long_cals_sorted[-1]
        caution_hint = _ARCHETYPE_CAUTION_HINTS.get(bot_c.key, "收紧入场确认与风控门槛")
        adaptive_rules.append(
            f"逆风降权警示：「{bot_c.label}」近阶段胜率仅 {bot_c.win_rate_pct:.0f}%（3日超额 {bot_c.avg_excess_pct or 0:+.2f}pp），系统自动 {bot_c.score_adj:+d} 分，{caution_hint}。"
        )
    if veto_cal and veto_cal.samples >= 2 and veto_save_rate is not None:
        adaptive_rules.append(
            f"量价排雷实证：量价否决门触发样本 {veto_cal.samples} 次，排雷有效率 {veto_save_rate:.0f}%，持续锁定一票否决硬约束。"
        )

    # Surface concrete live mistake/success lessons when available
    live_losses_recent = [e for e in reversed(live_graded) if e.get("outcome") in ("LOSS", "VETO_MISSED")]
    if live_losses_recent:
        err = live_losses_recent[0]
        if err.get("outcome") == "VETO_MISSED":
            adaptive_rules.append(
                f"实盘踏空复盘：{err['recorded_date']} {err['symbol']}（{err['stance']}）后续结算 {err['return_pct']:+.2f}%（{err.get('note', '')}），高波标的触发否决后若放量收复 BBI 可重新纳入观察。"
            )
        else:
            adaptive_rules.append(
                f"实盘错题纠偏：{err['recorded_date']} {err['symbol']}（{err['stance']}）结算 {err['return_pct']:+.2f}%（{err.get('note', '')}），同类形态收紧量价与结构确认门槛。"
            )
    elif live_graded:
        ok_item = live_graded[-1]
        adaptive_rules.append(
            f"实盘兑现复核：{ok_item['recorded_date']} {ok_item['symbol']}（{ok_item['stance']}）结算 {ok_item['return_pct']:+.2f}%（{ok_item.get('note', '')}）。"
        )

    if not adaptive_rules:
        adaptive_rules.append("预测账本已启动持续追踪，随每日收盘自动迭代战法因子加减分与错题约束。")

    # Recent graded feed: prioritize real live_ledger records first, then latest causal_replay records
    recent_items: list[GradedCallItem] = []
    for raw in list(reversed(live_graded))[:8] + list(reversed(replay_entries))[:8]:
        if len(recent_items) >= 10:
            break
        try:
            recent_items.append(
                GradedCallItem(
                    recorded_date=str(raw["recorded_date"]),
                    evaluated_date=str(raw["evaluated_date"]),
                    kind=raw["kind"],
                    symbol=str(raw["symbol"]),
                    label=str(raw.get("label") or raw["symbol"]),
                    stance=str(raw.get("stance") or "观察"),
                    entry_price=float(raw["entry_price"]),
                    exit_price=float(raw["exit_price"]),
                    return_pct=float(raw["return_pct"]),
                    excess_vs_spy_pct=raw.get("excess_vs_spy_pct"),
                    outcome=raw["outcome"],
                    source_mode=raw.get("source_mode", "live_ledger"),
                    note=str(raw.get("note") or ""),
                )
            )
        except Exception:
            continue

    live_part = (
        f"实盘账本已核验 {len(live_graded)} 笔（待结算 {live_pending} 笔）"
        if (live_graded or live_pending)
        else "实盘账本建档首轮"
    )
    wr_part = f" · 右侧优选胜率 {ab_wr:.0f}%" if ab_wr is not None else ""
    veto_part = f" · 量价排雷率 {veto_save_rate:.0f}%" if veto_save_rate is not None else ""
    headline_summary = (
        f"{live_part} + 近20日因果回放 {len(replay_entries)} 笔{wr_part}{veto_part}"
    )

    summary = EvolutionSummary(
        updated_at=cn_ts,
        live_total_graded=len(live_graded),
        live_pending_calls=live_pending,
        live_win_rate_pct=live_win_rate,
        replay_window_days=20,
        replay_samples=len(replay_entries),
        conviction_ab_win_rate_pct=ab_wr,
        conviction_ab_avg_excess_pct=ab_avg_ex,
        veto_save_rate_pct=veto_save_rate,
        veto_avg_avoided_loss_pct=veto_avoided,
        calibrations=calibrations,
        recent_graded=recent_items,
        adaptive_rules=adaptive_rules[:6],
        headline_summary=headline_summary,
    )
    return summary, cal_map


def evaluate_and_calibrate_evolution(
    market: MarketSnapshot,
    prev_state: StateResponse | None,
    *,
    state_path: Path,
    persist: bool = True,
    replay_entries: list[dict[str, Any]] | None = None,
) -> tuple[EvolutionSummary, dict[str, int]]:
    """Harvest prior state, grade matured predictions, run 20d causal replay, and emit adaptive calibration."""
    l_path = ledger_path_for(state_path)
    entries = _load_raw_ledger(l_path)
    by_id: dict[str, dict[str, Any]] = {str(e.get("call_id")): e for e in entries if e.get("call_id")}

    # Harvest prev_state into ledger if not yet recorded so historical state transitions are never lost
    if prev_state is not None:
        prev_et_date = _extract_state_et_date(prev_state)
        if prev_et_date:
            harvested = _extract_entries_from_state(prev_state, market, prev_et_date)
            for h in harvested:
                cid = h["call_id"]
                if cid not in by_id:
                    by_id[cid] = h
                    entries.append(h)

    graded_entries = [_grade_single_entry(e, market) for e in entries]
    if persist and graded_entries:
        _save_raw_ledger(l_path, graded_entries)

    resolved_replay = (
        replay_entries
        if replay_entries is not None
        else _run_causal_walkforward_replay(market, window_days=20, horizon=EVAL_HORIZON_SESSIONS)
    )
    return _compute_calibrations_and_summary(
        now_utc=market.fetched_at_utc,
        live_entries=graded_entries,
        replay_entries=resolved_replay,
    )


def record_cycle_predictions(
    state: StateResponse,
    market: MarketSnapshot,
    *,
    state_path: Path,
    persist: bool = True,
    replay_entries: list[dict[str, Any]] | None = None,
) -> EvolutionSummary:
    """Record current cycle's audited mainlines & ranked setups into durable ledger and refresh summary."""
    l_path = ledger_path_for(state_path)
    entries = _load_raw_ledger(l_path)
    by_id: dict[str, int] = {
        str(e.get("call_id")): idx for idx, e in enumerate(entries) if e.get("call_id")
    }

    today_et = market.fetched_at_utc.astimezone(TZ_ET).date().isoformat()
    new_calls = _extract_entries_from_state(state, market, today_et)
    for item in new_calls:
        cid = item["call_id"]
        if cid in by_id:
            existing = entries[by_id[cid]]
            if existing.get("status") != "graded":
                entries[by_id[cid]] = item
        else:
            by_id[cid] = len(entries)
            entries.append(item)

    graded_entries = [_grade_single_entry(e, market) for e in entries]
    if persist:
        _save_raw_ledger(l_path, graded_entries)

    resolved_replay = (
        replay_entries
        if replay_entries is not None
        else _run_causal_walkforward_replay(market, window_days=20, horizon=EVAL_HORIZON_SESSIONS)
    )
    summary, _ = _compute_calibrations_and_summary(
        now_utc=market.fetched_at_utc,
        live_entries=graded_entries,
        replay_entries=resolved_replay,
    )
    return summary


def format_evolution_briefing_lines(summary: EvolutionSummary | None) -> list[str]:
    """Format empirical self-evolution feedback & mistake rules for LLM / Verifier prompt injection."""
    if summary is None:
        return []
    lines: list[str] = [
        "\n=== 2b. 系统自我进化账本与战法胜率校准（必须据此规避近期重复错误） ===",
        f"  进化概览: {summary.headline_summary}",
    ]
    cal_parts: list[str] = []
    for c in summary.calibrations:
        if c.samples <= 0:
            continue
        wr = f"胜率{c.win_rate_pct:.0f}%" if c.win_rate_pct is not None else ""
        adj = f"权重{c.score_adj:+d}分" if c.score_adj != 0 else "基准权重"
        cal_parts.append(f"{c.label}({wr}/{adj}, N={c.samples})")
    if cal_parts:
        lines.append("  各战法近期实测校准: " + " | ".join(cal_parts))
    for rule in summary.adaptive_rules[:4]:
        lines.append(f"  - [进化沉淀纪律] {rule}")
    return lines
