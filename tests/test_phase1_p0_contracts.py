"""Phase 1 (P0 修真保锐) offline contract tests grounded on the v3.9 live snapshot.

All tests run 100% offline with zero DeepSeek / external HTTP calls.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from src.config import SymbolSpec
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.models.schemas import (
    LinkageTrend,
    LiveResponse,
    QuoteItem,
    StateResponse,
)
from src.research import _sync_stance_with_setups
from src.research.macro_regime_signals import evaluate_vix_term_signal
from src.research.quant_signals import compute_symbol_quant_profile
from src.research.setups import build_setups

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKUP_DIR = PROJECT_ROOT.parent / "_backups" / "automation-v3.9-20261213"
LIVE_STATE_V39 = BACKUP_DIR / "live_state_v3.9.json"


def _load_v39_state() -> StateResponse:
    assert LIVE_STATE_V39.is_file(), f"Missing v3.9 golden snapshot: {LIVE_STATE_V39}"
    raw = json.loads(LIVE_STATE_V39.read_text(encoding="utf-8"))
    return StateResponse.model_validate(raw)


def _trading_dates(n: int, end: date = date(2026, 12, 11)) -> list[str]:
    days: list[str] = []
    cur = end
    while len(days) < n:
        if cur.weekday() < 5:
            days.append(cur.isoformat())
        cur -= timedelta(days=1)
    days.reverse()
    return days


def _make_series(
    sym: str,
    name: str,
    category: str,
    closes: list[float],
    *,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    opens: list[float] | None = None,
    volumes: list[float] | None = None,
    end: date = date(2026, 12, 11),
) -> SymbolSeries:
    n = len(closes)
    dates = _trading_dates(n, end=end)
    hi = highs if highs is not None else [round(c * 1.01, 4) for c in closes]
    lo = lows if lows is not None else [round(c * 0.99, 4) for c in closes]
    op = opens if opens is not None else [round(c * 0.998, 4) for c in closes]
    vo = volumes if volumes is not None else [2_000_000.0] * n
    last = closes[-1]
    prev = closes[-2] if n >= 2 else last
    chg = round((last / prev - 1.0) * 100.0, 2) if prev else 0.0
    r5 = round((last / closes[-6] - 1.0) * 100.0, 2) if n >= 6 else 0.0
    r20 = round((last / closes[-21] - 1.0) * 100.0, 2) if n >= 21 else 0.0
    spec = SymbolSpec(sym, name, category, region="US")
    quote = QuoteItem(
        sym=sym,
        name=name,
        price=last,
        chg=chg,
        r5=r5,
        r20=r20,
        source="offline_fixture",
        tsUtc=f"{dates[-1]}T21:00:00Z",
    )
    return SymbolSeries(
        spec=spec,
        dates=dates,
        closes=closes,
        quote=quote,
        high_52w=max(hi),
        opens=op,
        highs=hi,
        lows=lo,
        volumes=vo,
        adj_closes=list(closes),
    )


def _make_snapshot(series_map: dict[str, SymbolSeries]) -> MarketSnapshot:
    now_utc = datetime(2026, 12, 13, 9, 30, tzinfo=timezone.utc)
    quotes = [s.quote for s in series_map.values() if s.quote is not None]
    live = LiveResponse(
        updatedAt="2026/12/13 17:30:00 UTC+8",
        updatedAtEt="12-13 04:30 ET",
        marketSession="OFF_HOURS",
        count=len(quotes),
        quotes=quotes,
    )
    return MarketSnapshot(
        fetched_at_utc=now_utc,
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


def _make_bil_sawtooth_series() -> SymbolSeries:
    """Monthly ex-dividend sawtooth on 1-3M T-Bill ETF that falsely triggers Spring sweep."""
    n = 100
    closes: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    opens: list[float] = []
    vols: list[float] = []
    for i in range(n):
        cycle = i % 21
        base = 91.35 + cycle * 0.018
        if i == n - 1:
            # Ex-div dip wick below prior 20d low then close back near 91.51 with high vol
            o, h, l, c, v = 91.48, 91.53, 91.22, 91.51, 8_500_000.0
        else:
            o = round(base - 0.01, 4)
            h = round(base + 0.02, 4)
            l = round(base - 0.02, 4)
            c = round(base, 4)
            v = 4_500_000.0
        opens.append(o)
        highs.append(h)
        lows.append(l)
        closes.append(c)
        vols.append(v)
    return _make_series("BIL", "1-3月短债现金 ETF", "cash_etf", closes, highs=highs, lows=lows, opens=opens, volumes=vols)


def _make_uptrend_equity(sym: str, name: str, cat: str, start: float, end_px: float, *, vcp: bool = False) -> SymbolSeries:
    n = 100
    pre_end = round(end_px / 1.022, 2)
    closes = [round(start + (pre_end - start) * (i / (n - 2)), 2) for i in range(n - 1)] + [round(end_px, 2)]
    highs = [round(c * (1.005 if vcp and n - 14 <= i < n - 1 else 1.015), 2) for i, c in enumerate(closes)]
    lows = [round(c * (0.995 if vcp and n - 14 <= i < n - 1 else 0.985), 2) for i, c in enumerate(closes)]
    opens = [round(c * 0.996, 2) for c in closes]
    opens[-1] = round(pre_end * 1.001, 2)
    highs[-1] = round(end_px * 1.004, 2)
    lows[-1] = round(pre_end * 0.998, 2)
    vols = [3_000_000.0 if i < n - 1 else 4_100_000.0 for i in range(n)]
    return _make_series(sym, name, cat, closes, highs=highs, lows=lows, opens=opens, volumes=vols)


def _make_gld_below_bbi() -> SymbolSeries:
    n = 100
    closes = [round(320.0 + i * 0.35, 2) for i in range(90)] + [
        351.0, 350.0, 349.0, 347.5, 346.0, 344.5, 343.2, 342.0, 341.2, 340.79
    ]
    return _make_series("GLD", "黄金 ETF", "hedge_etf", closes)


def _make_panw_above_bbi_low_rr() -> SymbolSeries:
    n = 100
    # Strong rise up to 440 right near 20d high with wide downside so R/R is compressed, but price > BBI
    closes = [round(340.0 + i * 1.0, 2) for i in range(85)] + [
        422.0, 424.0, 425.0, 426.0, 427.0, 428.0, 430.0, 431.0, 433.0, 435.0,
        436.0, 437.0, 438.0, 439.0, 439.82,
    ]
    return _make_series("PANW", "派拓网络", "equity_cyber", closes)


# ---------------------------------------------------------------------------
# Contract 1: meta.stance ledger SSOT alignment + M1-M3 offensive focus
# ---------------------------------------------------------------------------


def test_p0_1_meta_stance_reconciles_v39_hallucinated_skeleton_and_keeps_m1_m3_focus() -> None:
    st = _load_v39_state()
    # v3.9 snapshot had 7% in COR(3%)+BIL(3%)+META(1%), while stance falsely locked AVGO/MU/COHR (all 0%)
    synced = _sync_stance_with_setups(
        st.meta,
        st.setups,
        mainlines=st.mainlines,
        engine_mode="deepseek",
        portfolio_pct=7,
    )
    assert synced.stance.startswith("当前配置 7%（"), f"Unexpected stance: {synced.stance}"
    for holding in ("COR", "BIL", "META"):
        assert holding in synced.stance, f"Missing actual holding {holding} in stance: {synced.stance}"
    assert "锁定AVGO/MU/COHR骨架" not in synced.stance
    assert "主线进攻盯盘" in synced.stance
    for anchor in ("AVGO", "MU", "COHR"):
        assert anchor in synced.stance, f"Lost M1-M3 offensive watch anchor {anchor}: {synced.stance}"

    # Verify DeepSeek prefix cache discipline: Section 12 dynamic ledger sits at the very tail of User Briefing
    from src.research.analyst import _PREFIX_CACHE_SECTION_RANK, _SYSTEM_PROMPT

    assert _PREFIX_CACHE_SECTION_RANK["12"] > _PREFIX_CACHE_SECTION_RANK["0"]
    assert "实际非零持仓明细" in _SYSTEM_PROMPT
    assert "2026-" not in _SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Contract 2: Cash-like ETF physical isolation + /api/live full symbol coverage
# ---------------------------------------------------------------------------


def test_p0_2_cash_etf_isolated_from_equity_patterns_and_covered_by_live_pool() -> None:
    from src.config import CASH_LIKE_ETFS
    from src.ingestion.fast_live import LIVE_SPECS, build_live_specs, extract_active_state_symbols

    assert CASH_LIKE_ETFS == frozenset({"BIL", "SGOV", "SHV", "USFR", "TBIL"})

    bil = _make_bil_sawtooth_series()
    spy = _make_uptrend_equity("SPY", "标普500 ETF", "etf", 580.0, 600.0)
    cor = _make_uptrend_equity("COR", "COR", "equity_catalyst", 320.0, 361.72, vcp=True)
    meta = _make_uptrend_equity("META", "Meta", "equity_tech", 600.0, 687.34)
    avgo = _make_uptrend_equity("AVGO", "博通", "equity_ai", 300.0, 350.80)

    prof = compute_symbol_quant_profile(bil, now_utc=datetime(2026, 12, 13, 9, 30, tzinfo=timezone.utc), bench_series=spy)
    assert prof.vcp_squeeze is False
    assert prof.pocket_pivot is False
    assert prof.liquidity_sweep_bull is False
    assert prof.fly_overheat is False
    assert prof.playbook_tags == []

    st = _load_v39_state()
    market = _make_snapshot({"SPY": spy, "BIL": bil, "COR": cor, "META": meta, "AVGO": avgo})
    setups = build_setups(
        st.mainlines,
        market,
        macro_budget_pct=50,
        calibration_map={"spring_reversal": 3, "defensive_hedge": 2},
        target_portfolio_pct=7,
    )
    by_sym = {s.symbol: s for s in setups}
    assert "BIL" in by_sym
    bil_setup = by_sym["BIL"]
    assert bil_setup.technicals is not None
    assert bil_setup.technicals.liquidity_sweep_bull is False
    assert bil_setup.technicals.vcp_squeeze is False
    assert bil_setup.technicals.pocket_pivot is False
    assert bil_setup.technicals.fly_overheat is False
    assert bil_setup.technicals.playbook_tags == []
    assert bil_setup.pillars is not None and bil_setup.pillars.evolution_adj == 0
    assert bil_setup.target_price is None
    assert bil_setup.invalidation_price is None
    assert bil_setup.reward_risk is None
    assert bil_setup.execution_status == "CASH_PARK_ACTIVE"

    # Cash ETF must NEVER outrank non-avoid real equity opportunities
    non_avoid_equities = [s for s in setups if s.symbol not in CASH_LIKE_ETFS and s.category != "avoid"]
    assert non_avoid_equities
    max_eq_rank = max(s.rank or 0 for s in non_avoid_equities)
    assert (bil_setup.rank or 0) > max_eq_rank, f"BIL rank={bil_setup.rank} outranked equity max_rank={max_eq_rank}"

    # /api/live pool coverage: BIL must be in LIVE_SPECS, and all state setups/mainlines/candidates in build_live_specs
    static_live_syms = {s.sym for s in LIVE_SPECS}
    assert "BIL" in static_live_syms
    active_syms = extract_active_state_symbols(st)
    dyn_specs = build_live_specs(extra_symbols=active_syms)
    dyn_syms = {s.sym for s in dyn_specs}
    setup_syms = {s.symbol for s in st.setups}
    assert setup_syms.issubset(dyn_syms), f"Missing from live pool: {setup_syms - dyn_syms}"


# ---------------------------------------------------------------------------
# Contract 3: Cross-desk COR backfill + PANW/GLD BBI & mainline_title consistency
# ---------------------------------------------------------------------------


def test_p0_3_cor_backfill_and_panw_gld_bbi_and_mainline_title_consistency() -> None:
    st = _load_v39_state()
    spy = _make_uptrend_equity("SPY", "标普500 ETF", "etf", 580.0, 600.0)
    cor = _make_uptrend_equity("COR", "COR", "equity_catalyst", 320.0, 361.72, vcp=True)
    gld = _make_gld_below_bbi()
    panw = _make_panw_above_bbi_low_rr()
    market = _make_snapshot({"SPY": spy, "COR": cor, "GLD": gld, "PANW": panw})

    hints: dict[str, dict[str, Any]] = {
        "COR": {
            "symbol": "COR",
            "role_label": "筛选台全池精选",
            "valuation_tag": "估值中枢偏上 (18.46x 预期PE / 较历史中位溢价14.0% / 财报质量B级)",
            "catalyst_thesis": "趋势尚稳但盈亏比1.77偏低且需等回踩，本批不占仓位；待回踩确认后再评估，避免在广度转弱时追高。",
            "alloc_pct": 0.0,
        },
        "GLD": {
            "symbol": "GLD",
            "role_label": "黄金对冲",
            "valuation_tag": "无PE，量比0.61x未确认",
            "catalyst_thesis": "守343.08 BBI为观察前提，量比不足不追，DXY回落105下方才考虑。",
            "alloc_pct": 0.0,
        },
        "PANW": {
            "symbol": "PANW",
            "role_label": "0% 规避",
            "valuation_tag": "PE103.1x vs 中位57.9x，高估值需量能确认",
            "catalyst_thesis": "站BBI 426.65上方，RRG领涨，放量站441.74则升级，量比0.84x待确认。",
            "alloc_pct": 0.0,
        },
    }

    setups = build_setups(
        st.mainlines,
        market,
        macro_budget_pct=50,
        llm_setup_hints=hints,
        target_portfolio_pct=7,
    )
    by_sym = {s.symbol: s for s in setups}

    # COR checks: Chinese name, valuation.forward_pe backfilled & consistent, no zero-pos contradiction when pos > 0
    cor_s = by_sym["COR"]
    assert cor_s.name != "COR" and any("\u4e00" <= ch <= "\u9fff" for ch in cor_s.name), f"COR missing CN name: {cor_s.name}"
    assert cor_s.valuation.forward_pe == pytest.approx(18.46, abs=0.05)
    assert cor_s.valuation_tag
    assert cor_s.position_pct > 0, f"Expected COR allocated >0%, got {cor_s.position_pct}"
    assert "不占仓位" not in cor_s.catalyst_note
    assert "盈亏比1.77偏低" not in cor_s.catalyst_note

    # GLD checks: mainline_title dynamically derived from M4, no "守...BBI" when above_bbi is False
    gld_s = by_sym["GLD"]
    assert gld_s.mainline == "M4"
    m4_title = next(m.title for m in st.mainlines if m.id == "M4")
    assert gld_s.mainline_title == f"M4 {m4_title}", f"Stale GLD mainline_title: {gld_s.mainline_title}"
    assert gld_s.technicals is not None and gld_s.technicals.above_bbi is False
    assert "守343.08 BBI" not in gld_s.catalyst_note
    assert "守 BBI" not in gld_s.catalyst_note
    assert "放量收复" in gld_s.action_plan and "待回踩 BBI" not in gld_s.action_plan

    # PANW checks: above_bbi is True while tier D -> MUST NOT say "放量收复关键均线"
    panw_s = by_sym["PANW"]
    assert panw_s.technicals is not None and panw_s.technicals.above_bbi is True
    assert panw_s.conviction_tier == "D"
    assert "放量收复关键均线" not in panw_s.action_plan


# ---------------------------------------------------------------------------
# Contract 4: Deterministic execution_status state machine with 1e-9 tolerance
# ---------------------------------------------------------------------------


def test_p0_4_deterministic_execution_status_classifier() -> None:
    from src.research.setups import classify_setup_execution_status

    # 1. VETO_AVOID
    assert classify_setup_execution_status(
        symbol="PANW", conviction_tier="D", category="avoid", ice_veto=False,
        price=439.82, invalidation_price=309.29, buy_zone_low=426.65, buy_zone_high=440.0,
    ) == "VETO_AVOID"
    assert classify_setup_execution_status(
        symbol="ADBE", conviction_tier="C", category="dip", ice_veto=True,
        price=207.89, invalidation_price=204.02, buy_zone_low=205.0, buy_zone_high=210.0,
    ) == "VETO_AVOID"

    # 2. CASH_PARK_ACTIVE
    assert classify_setup_execution_status(
        symbol="BIL", conviction_tier="C", category="hedge", ice_veto=False,
        price=91.51, invalidation_price=None, buy_zone_low=None, buy_zone_high=None,
    ) == "CASH_PARK_ACTIVE"

    # 3. STOP_BREACHED (with 1e-9 float tolerance)
    assert classify_setup_execution_status(
        symbol="AVGO", conviction_tier="B", category="leader", ice_veto=False,
        price=323.69 + 5e-10, invalidation_price=323.69, buy_zone_low=326.0, buy_zone_high=335.0,
    ) == "STOP_BREACHED"

    # 4. ABOVE_ENTRY_ZONE_WAIT (overheat / chase_wait / price > buy_zone_high + 1e-9)
    assert classify_setup_execution_status(
        symbol="META", conviction_tier="B", category="leader", ice_veto=False,
        price=687.34, invalidation_price=647.31, buy_zone_low=663.28, buy_zone_high=677.03,
        fly_overheat=True,
    ) == "ABOVE_ENTRY_ZONE_WAIT"
    assert classify_setup_execution_status(
        symbol="AVGO", conviction_tier="C", category="dip", ice_veto=False,
        price=350.80, invalidation_price=323.69, buy_zone_low=326.23, buy_zone_high=326.23,
    ) == "ABOVE_ENTRY_ZONE_WAIT"

    # 5. BELOW_BUY_ZONE_ABOVE_STOP (stop < price < buy_zone_low - 1e-9)
    assert classify_setup_execution_status(
        symbol="GLD", conviction_tier="C", category="dip", ice_veto=False,
        price=340.79, invalidation_price=328.30, buy_zone_low=343.08, buy_zone_high=None,
    ) == "BELOW_BUY_ZONE_ABOVE_STOP"

    # 6. IN_ENTRY_ZONE (exact boundary within 1e-9 tolerance)
    assert classify_setup_execution_status(
        symbol="COR", conviction_tier="A", category="leader", ice_veto=False,
        price=361.72, invalidation_price=349.54, buy_zone_low=358.10, buy_zone_high=367.15,
    ) == "IN_ENTRY_ZONE"


# ---------------------------------------------------------------------------
# Contract 5: VIX term enum decoupling + frontend/worker SSOT sync
# ---------------------------------------------------------------------------


def test_p0_5_vix_term_decouples_amber_elevated_without_tightening_budget() -> None:
    # VIX=23.25, VIX3M=24.22 -> ratio=0.96 (< 1.0, contango / not inverted!), budget_cap_pct stays 50!
    m_elev = _make_snapshot({
        "^VIX": _make_series("^VIX", "VIX", "volatility", [23.25] * 30),
        "^VIX3M": _make_series("^VIX3M", "VIX3M", "volatility", [24.22] * 30),
    })
    sig = evaluate_vix_term_signal(m_elev)
    assert sig.ratio == pytest.approx(0.96, abs=0.005)
    assert sig.status == "amber_elevated"
    assert sig.label == "橙灯 · 波动升温（正斜率未倒挂）"
    assert sig.budget_cap_pct == 50

    # True inversion (ratio >= 1.0, < 1.05) keeps amber_inverted and budget_cap_pct == 50
    m_inv = _make_snapshot({
        "^VIX": _make_series("^VIX", "VIX", "volatility", [24.50] * 30),
        "^VIX3M": _make_series("^VIX3M", "VIX3M", "volatility", [24.00] * 30),
    })
    sig_inv = evaluate_vix_term_signal(m_inv)
    assert sig_inv.status == "amber_inverted"
    assert sig_inv.budget_cap_pct == 50

    # Frontend index.html & synced worker/src/spa_html.js must both map amber_elevated -> ochre
    html_text = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert "amber_elevated" in html_text
    spa_js = (PROJECT_ROOT / "worker" / "src" / "spa_html.js").read_text(encoding="utf-8")
    assert "amber_elevated" in spa_js
