"""Phase-2 Deep-Water Audit regression tests across setups, state_machine, evolution, memory, storage, and prompt ROI."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
import time

import pytest

from src.config import CORR_LABELS, TZ_ET, SymbolSpec, get_us_trade_date
from src.ingestion import IngestionBundle
from src.ingestion.market_data import (
    MarketSnapshot,
    SymbolSeries,
    _parse_equity_valuation,
    compute_aligned_pairwise_corr,
)
from src.ingestion.news_aggregator import AggregatedNews
from src.ingestion.primary_sources import PrimarySignals
from src.models.schemas import (
    CandidateItem,
    LinkageTrend,
    LiveResponse,
    NewsResponse,
    QuoteItem,
    ThemeComparison,
)
from src.research.analyst import (
    build_deterministic_draft,
    build_research_context,
    draft_to_state_response,
    reconcile_candidate_with_theme_comparison,
)
from src.research.auditor import audit_and_repair_state
from src.research.evolution import (
    MAX_INTRADAY_REVISIONS_PER_SIGNAL,
    _compute_calibrations_and_summary,
    _extract_entries_from_state,
    _grade_single_entry,
    _merge_cycle_calls,
    _run_causal_walkforward_replay,
    build_ledger_payload,
    extract_open_ledger_symbols,
    format_evolution_briefing_lines,
    ledger_path_for,
    prepare_cycle_predictions,
    reconcile_state_and_ledger,
)
from src.research.macro_regime_signals import (
    _compute_stock_bond_corr_60d,
    evaluate_yield_curve_regime,
)
from src.research.quant_signals import SymbolQuantProfile
from src.research.setups import (
    _build_setup_action_plan,
    _compute_scenario_levels,
    _parse_buy_zone_bounds,
    _setup,
)
from src.research.state_machine import _compute_basket_returns, evaluate_governance_window
from src.storage import atomic_write_json_file, commit_research_batch


def _us_trading_dates(n: int, end_day: date) -> list[str]:
    from src.config import is_us_trading_day

    out: list[str] = []
    cur = end_day
    while len(out) < n:
        if is_us_trading_day(cur):
            out.append(cur.isoformat())
        cur -= timedelta(days=1)
    out.reverse()
    return out


def _make_series(
    sym: str,
    closes: list[float],
    *,
    dates: list[str],
    cat: str = "equity_ai",
    name: str | None = None,
    quote: QuoteItem | None = None,
) -> SymbolSeries:
    px = closes[-1]
    r5 = round((closes[-1] / closes[-6] - 1.0) * 100.0, 2) if len(closes) >= 6 else 0.0
    r20 = round((closes[-1] / closes[-21] - 1.0) * 100.0, 2) if len(closes) >= 21 else 0.0
    q = quote or QuoteItem(
        sym=sym,
        name=name or sym,
        price=px,
        chg=0.8,
        r5=r5,
        r20=r20,
        source="yahoo_v8",
        tsUtc=f"{dates[-1]}T21:00:00Z",
    )
    return SymbolSeries(
        spec=SymbolSpec(sym, name or sym, cat, "US"),
        dates=list(dates),
        opens=[round(c * 0.996, 4) for c in closes],
        highs=[round(c * 1.014, 4) for c in closes],
        lows=[round(c * 0.988, 4) for c in closes],
        closes=list(closes),
        volumes=[2_000_000.0 for _ in closes],
        high_52w=max(closes) * 1.05,
        quote=q,
    )


def _make_snapshot(
    series_map: dict[str, SymbolSeries],
    *,
    now_utc: datetime,
    market_session: str = "AFTER_HOURS",
    overnight_paths: dict[str, str] | None = None,
) -> MarketSnapshot:
    quotes = [s.quote for s in series_map.values() if s.quote is not None]
    n_corr = len(CORR_LABELS)
    return MarketSnapshot(
        fetched_at_utc=now_utc,
        live=LiveResponse(
            updatedAt="2026-12-19 06:00 UTC+8",
            updatedAtEt="12-18 17:00 ET",
            marketSession=market_session,  # type: ignore[arg-type]
            count=len(quotes),
            quotes=quotes,
        ),
        series_map=series_map,
        spark_labels=[d[5:] for d in next(iter(series_map.values())).dates[-11:]] if series_map else [],
        symbol_sparks={},
        corr_labels=list(CORR_LABELS),
        corr_matrix=[[1.0 if i == j else 0.0 for j in range(n_corr)] for i in range(n_corr)],
        corr_samples=[[20 for _ in range(n_corr)] for _ in range(n_corr)],
        linkage_trend=LinkageTrend(),
        rotation_assets=[],
        overnight_paths=overnight_paths or {},
    )


def test_setups_gap_past_target_preview_overheat_zone_clamp_and_nan_guards() -> None:
    """Gap-past-target flags target_exhausted/0 RR, tight-stop overheat buy_zone stays < price, and NaNs never crash."""
    now_pre_utc = datetime(2026, 12, 21, 13, 0, tzinfo=timezone.utc)  # Mon 08:00 ET PRE_MARKET
    dates = _us_trading_dates(40, date(2026, 12, 18))
    closes = [90.0 + i * 0.25 for i in range(39)] + [100.0]
    q_gap = QuoteItem(
        sym="NVDA",
        name="英伟达",
        price=100.0,
        chg=1.2,
        r5=3.5,
        r20=9.0,
        ahPrice=138.0,  # Gaps well above any swing target_price
        ahChg=38.0,
        ahSession="PRE_MARKET",
        ahTradeDate="2026-12-21",
        ahTsUtc="2026-12-21T12:55:00Z",
        ahSource="yahoo_v8",
        source="yahoo_v8",
        tsUtc="2026-12-18T21:00:00Z",
    )
    ser_nvda = _make_series("NVDA", closes, dates=dates, quote=q_gap)
    ser_spy = _make_series("SPY", [580.0 + i * 0.3 for i in range(40)], dates=dates, cat="etf")
    mkt = _make_snapshot({"NVDA": ser_nvda, "SPY": ser_spy}, now_utc=now_pre_utc, market_session="PRE_MARKET")

    st = _setup(ser_nvda, "M1", mkt)
    assert st.target_price is not None and 100.0 < st.target_price < 138.0
    assert st.execution_status == "ABOVE_ENTRY_ZONE_WAIT"
    assert st.extended_price_risk_preview is not None
    prev = st.extended_price_risk_preview
    assert prev["target_exhausted"] is True
    assert prev["chase_gross_rr"] == 0.0
    assert prev["max_safe_position_pct_at_ext_price"] == 0.0
    assert "已触及/越过波段目标位" in prev["note"]

    # Overheat pullback buy-zone clamp when stop is tight (stop = 99.2, price = 100.0)
    overheat_prof = SymbolQuantProfile(
        sym="NVDA",
        bbi=98.5,
        above_bbi=True,
        fly_overheat=True,
        zscore35=2.1,
    )
    ez, _plan = _build_setup_action_plan(
        sym="NVDA",
        spec_category="equity_ai",
        price=100.0,
        stop=99.2,
        target=112.0,
        category="leader",
        tier="B",
        quant_profile=overheat_prof,
        suggested_pct=8.0,
        net_rr=1.8,
    )
    bz_lo, bz_hi = _parse_buy_zone_bounds(ez, above_bbi=True)
    assert bz_lo is not None and bz_hi is not None
    assert 99.2 < bz_lo <= bz_hi < 100.0

    # NaN / Inf resilience in _compute_scenario_levels, _build_setup_action_plan, and _compute_basket_returns
    s_lo, s_hi, s_rr, _, _ = _compute_scenario_levels(
        price=float("nan"),
        recent_closes=closes[-20:],
        series=ser_nvda,
        quant_profile=None,
        prelim_category="leader",
        has_quality_val_cushion=False,
    )
    assert (s_lo, s_hi, s_rr) == (None, None, None)

    dirty_closes = [float("nan"), float("inf"), *closes[-19:]]
    s_lo2, s_hi2, s_rr2, _, _ = _compute_scenario_levels(
        price=100.0,
        recent_closes=dirty_closes,
        series=ser_nvda,
        quant_profile=None,
        prelim_category="leader",
        has_quality_val_cushion=False,
    )
    assert s_lo2 is not None and s_hi2 is not None and s_rr2 is not None

    ez_nan, _ = _build_setup_action_plan(
        sym="NVDA",
        price=float("nan"),
        stop=95.0,
        target=110.0,
        category="leader",
        tier="A",
        quant_profile=None,
        suggested_pct=10.0,
        net_rr=2.0,
    )
    assert ez_nan == "等待有效报价"
    assert _compute_basket_returns("", mkt, float("nan"), float("inf")) == (0.0, 0.0)


def test_auditor_candidate_upgrade_hysteresis_parity_with_state_machine() -> None:
    """Auditor preserves retained upgrade in hysteresis band, blocks brand-new sub-bar upgrade, and blocks r20<0 upgrade."""
    now_utc = datetime(2026, 12, 18, 21, 45, tzinfo=timezone.utc)
    dates = _us_trading_dates(35, date(2026, 12, 18))
    smap = {
        sym: _make_series(sym, [100.0 + i * 0.2 for i in range(35)], dates=dates, cat="etf" if sym == "SPY" else "equity_ai")
        for sym in ("SPY", "NVDA", "AVGO", "TSM", "PLTR", "DDOG", "CRWD", "PANW", "SNOW", "CRM")
    }
    mkt = _make_snapshot(smap, now_utc=now_utc)
    bundle = IngestionBundle(
        fetched_at_utc=now_utc,
        market=mkt,
        news=AggregatedNews(
            fetched_at_utc=now_utc,
            response=NewsResponse(updatedAt="2026-12-19 05:45 UTC+8", count=0, items=[]),
        ),
        primary=PrimarySignals(fetched_at_utc=now_utc),
    )
    gov = evaluate_governance_window(now_utc, has_prev_state=True)
    base_state = draft_to_state_response(build_deterministic_draft(bundle, None, gov), bundle, gov)

    themes = [
        ThemeComparison(
            name="企业软件与AI应用",
            members=["PLTR", "DDOG", "SNOW", "CRM"],
            as_of="2026-12-18",
            r5=3.20,
            r20=3.50,  # Inside retained hysteresis (>=2.0), below new-promotion bar (<6.0)
            excess5=1.80,
            rrg_quadrant="IMPROVING",
        ),
        ThemeComparison(
            name="网络安全与零信任",
            members=["CRWD", "PANW"],
            as_of="2026-12-18",
            r5=3.20,
            r20=3.50,  # Same stats, but NOT previously upgrade -> must downgrade to watch!
            excess5=1.80,
            rrg_quadrant="IMPROVING",
        ),
        ThemeComparison(
            name="存储与高带宽内存",
            members=["SNOW", "CRM"],
            as_of="2026-12-18",
            r5=0.20,
            r20=-3.40,  # Negative 20D & sub-0.5% 5D -> even retained upgrade MUST downgrade!
            excess5=-0.60,
            rrg_quadrant="WEAKENING",
        ),
    ]

    prev_state = base_state.model_copy(
        update={
            "candidates": [
                CandidateItem(
                    id="C1",
                    tier="upgrade",
                    tier_label="晋升预备",
                    tone="sage",
                    name="企业软件与AI应用",
                    linked_to="独立观察",
                    stocks="PLTR:Palantir, DDOG:Datadog",
                    r5=4.5,
                    r20=8.0,
                    first_seen="2026-12-15",
                    plain="前序已达晋升预备。",
                    rule="守住均线。",
                ),
                CandidateItem(
                    id="C2",
                    tier="watch",
                    tier_label="强化跟踪",
                    tone="ochre",
                    name="网络安全与零信任",
                    linked_to="独立观察",
                    stocks="CRWD:CrowdStrike, PANW:派拓网络",
                    r5=1.5,
                    r20=2.0,
                    first_seen="2026-12-16",
                    plain="前序为观察席。",
                    rule="放量突破。",
                ),
                CandidateItem(
                    id="C3",
                    tier="upgrade",
                    tier_label="晋升预备",
                    tone="sage",
                    name="存储与高带宽内存",
                    linked_to="独立观察",
                    stocks="SNOW:Snowflake, CRM:Salesforce",
                    r5=3.0,
                    r20=6.5,
                    first_seen="2026-12-14",
                    plain="前序晋升预备但本轮主题跌破20D零轴。",
                    rule="跌破降级。",
                ),
            ]
        }
    )

    cur_state = base_state.model_copy(
        update={
            "theme_comparison": themes,
            "candidates": [
                prev_state.candidates[0],
                prev_state.candidates[1].model_copy(update={"tier": "upgrade", "tier_label": "晋升预备", "tone": "sage"}),
                prev_state.candidates[2],
            ],
        }
    )

    repaired, _ = audit_and_repair_state(cur_state, bundle, engine_mode="deepseek", prev_state=prev_state)
    by_name = {c.name: c for c in repaired.candidates}
    assert by_name["企业软件与AI应用"].tier == "upgrade"
    assert by_name["企业软件与AI应用"].tier_label == "晋升预备"
    assert by_name["网络安全与零信任"].tier == "watch"
    assert by_name["网络安全与零信任"].tier_label == "强化跟踪"
    assert by_name["存储与高带宽内存"].tier == "watch"
    assert by_name["存储与高带宽内存"].r20 == -3.40
    assert "晋升" not in by_name["存储与高带宽内存"].tier_label

    # Direct unit check without prev_state: r20 < 0 still demotes upgrade -> watch
    upd, _ = reconcile_candidate_with_theme_comparison(prev_state.candidates[2], themes)
    assert upd["tier"] == "watch"


def test_evolution_2027_night_session_preopen_holiday_grading_delisted_expiry_and_determinism(tmp_path: Path) -> None:
    """21:00-23:59 ET NIGHT_SESSION sets first_tradable_date, 2026->2027 holiday grades 3 bars, delisted expires, Sec 2b deterministic."""
    # 1) Sunday 2027-01-03 22:15 ET (03:15 UTC Jan 4): NIGHT_SESSION ahead of Monday 2027-01-04
    sun_night_utc = datetime(2027, 1, 4, 3, 15, tzinfo=timezone.utc)
    assert sun_night_utc.astimezone(TZ_ET).date().isoformat() == "2027-01-03"
    trade_d = get_us_trade_date(sun_night_utc)
    assert trade_d.isoformat() == "2027-01-04"

    pre_2027_dates = _us_trading_dates(36, date(2026, 12, 31))
    q_nvda_night = QuoteItem(
        sym="NVDA",
        name="英伟达",
        price=140.0,
        chg=1.1,
        r5=3.2,
        r20=8.4,
        ahPrice=141.0,
        ahChg=0.71,
        ahSession="NIGHT_SESSION",
        ahTradeDate="2027-01-04",
        ahTsUtc="2027-01-04T03:10:00Z",
        ahSource="yahoo_overnight",
        source="yahoo_v8",
        tsUtc="2026-12-31T21:00:00Z",
    )
    ser_nvda = _make_series("NVDA", [125.0 + i * 0.43 for i in range(36)], dates=pre_2027_dates, quote=q_nvda_night)
    ser_spy = _make_series("SPY", [590.0 + i * 0.35 for i in range(36)], dates=pre_2027_dates, cat="etf")
    mkt_night = _make_snapshot({"NVDA": ser_nvda, "SPY": ser_spy}, now_utc=sun_night_utc, market_session="NIGHT_SESSION")
    bundle_night = IngestionBundle(
        fetched_at_utc=sun_night_utc,
        market=mkt_night,
        news=AggregatedNews(
            fetched_at_utc=sun_night_utc,
            response=NewsResponse(updatedAt="2027-01-04 11:15 UTC+8", count=0, items=[]),
        ),
        primary=PrimarySignals(fetched_at_utc=sun_night_utc),
    )
    gov_night = evaluate_governance_window(sun_night_utc, has_prev_state=False)
    st_night = draft_to_state_response(build_deterministic_draft(bundle_night, None, gov_night), bundle_night, gov_night)
    st_setup = _setup(ser_nvda, "M1", mkt_night)
    st_setup = st_setup.model_copy(
        update={
            "conviction_tier": "A",
            "conviction_label": "A级 · 真金白银击球",
            "position_pct": 12.0,
            "invalidation_price": 135.0,
            "target_price": 152.0,
            "risk_guide": st_setup.risk_guide.model_copy(update={"eligible": True}) if st_setup.risk_guide else None,
        }
    )
    st_night = st_night.model_copy(update={"setups": [st_setup], "serverSyncedAt": "2027-01-04 11:15 UTC+8"})

    night_calls = _extract_entries_from_state(st_night, mkt_night, "2027-01-04", publish_batch_id="b-night-1")
    nvda_setup_call = next(e for e in night_calls if e["kind"] == "setup_long" and e["symbol"] == "NVDA")
    assert nvda_setup_call["signal_session"] == "NIGHT_SESSION"
    assert nvda_setup_call["first_tradable_date"] == "2027-01-04"
    assert nvda_setup_call["entry_price"] == 141.0

    # When Monday 2027-01-04 dips intraday to 134.20 (breaching 135.0 stop!), grading after Monday close MUST catch it!
    jan4_dates = [*pre_2027_dates, "2027-01-04"]
    ser_nvda_jan4 = _make_series("NVDA", [*ser_nvda.closes, 136.5], dates=jan4_dates)
    ser_nvda_jan4.opens[-1] = 140.5
    ser_nvda_jan4.highs[-1] = 141.2
    ser_nvda_jan4.lows[-1] = 134.2  # Breaches 135.0 stop on Monday Jan 4!
    ser_spy_jan4 = _make_series("SPY", [*ser_spy.closes, 603.0], dates=jan4_dates, cat="etf")
    mkt_jan4_close = _make_snapshot(
        {"NVDA": ser_nvda_jan4, "SPY": ser_spy_jan4},
        now_utc=datetime(2027, 1, 4, 21, 30, tzinfo=timezone.utc),
        market_session="AFTER_HOURS",
    )
    graded_night = _grade_single_entry(nvda_setup_call, mkt_jan4_close)
    assert graded_night["status"] == "graded"
    assert graded_night["barrier_outcome"] == "stop_hit"
    assert graded_night["first_hit_date"] == "2027-01-04"

    # 2) Cross-year 2026-12-30 post-close call -> exact 3 trading sessions (2026-12-31, 2027-01-04, 2027-01-05; skips 2027-01-01 NYD)
    cross_dates = [*pre_2027_dates, "2027-01-04", "2027-01-05"]
    ser_nvda_jan5 = _make_series("NVDA", [*ser_nvda.closes, 142.0, 144.5], dates=cross_dates)
    ser_spy_jan5 = _make_series("SPY", [*ser_spy.closes, 603.0, 605.0], dates=cross_dates, cat="etf")
    mkt_jan5 = _make_snapshot(
        {"NVDA": ser_nvda_jan5, "SPY": ser_spy_jan5},
        now_utc=datetime(2027, 1, 5, 21, 30, tzinfo=timezone.utc),
    )
    dec30_call = {
        "call_id": "2026-12-30:setup_long:NVDA",
        "signal_key": "2026-12-30:setup:NVDA",
        "scoring_role": "primary_first_call",
        "recorded_date": "2026-12-30",
        "kind": "setup_long",
        "playbook_key": "leader_momentum",
        "symbol": "NVDA",
        "conviction_tier": "A",
        "position_pct": 10.0,
        "is_allocated_setup": True,
        "entry_price": float(ser_nvda.closes[-2]),
        "benchmark_symbol": "SPY",
        "benchmark_entry_date": "2026-12-30",
        "benchmark_entry_price": float(ser_spy.closes[-2]),
        "stop_price": 110.0,
        "target_price": 180.0,
        "status": "open",
    }
    graded_cross = _grade_single_entry(dec30_call, mkt_jan5)
    assert graded_cross["status"] == "graded"
    assert graded_cross["evaluated_date"] == "2027-01-05"
    assert graded_cross["actual_hold_sessions"] == 3

    # 3) Missing / delisted symbol expiry + open-ledger symbol extraction
    state_path = tmp_path / "state.json"
    delist_entry = {
        "call_id": "2026-12-01:setup_long:GONE",
        "signal_key": "2026-12-01:setup:GONE",
        "scoring_role": "primary_first_call",
        "recorded_date": "2026-12-01",
        "kind": "setup_long",
        "playbook_key": "leader_momentum",
        "symbol": "GONE",
        "entry_price": 50.0,
        "status": "open",
    }
    atomic_write_json_file(ledger_path_for(state_path), build_ledger_payload([delist_entry], publish_batch_id="b0"))
    assert extract_open_ledger_symbols(state_path) == ["GONE"]

    # On 2027-01-05 (>20 US sessions after 2026-12-01), GONE is absent from series_map -> expires cleanly without polluting win rate
    expired = _grade_single_entry(delist_entry, mkt_jan5)
    assert expired["status"] == "expired_ungradable"
    assert expired["recalc_status"] == "unrecalculable"
    evo_summary, ledger_p = prepare_cycle_predictions(
        st_night.model_copy(update={"setups": [], "mainlines": []}),
        mkt_jan5,
        state_path=state_path,
        publish_batch_id="b-jan5",
    )
    st_checked = st_night.model_copy(update={"evolution": evo_summary})
    rec_check = reconcile_state_and_ledger(st_checked, ledger_p)
    assert rec_check["matched"] is True
    assert evo_summary.live_pending_calls == 0
    assert evo_summary.live_total_graded == 0

    # 4) Micro-tick debounce & bounded intraday_revision chain (MAX_INTRADAY_REVISIONS_PER_SIGNAL = 4)
    base_call = {
        "call_id": "2027-01-05:setup_long:NVDA",
        "signal_key": "2027-01-05:setup:NVDA",
        "publish_batch_id": "b1",
        "recorded_date": "2027-01-05",
        "kind": "setup_long",
        "tone": "sage",
        "stance": "A级 · 真金白银击球",
        "playbook_key": "leader_momentum",
        "conviction_tier": "A",
        "entry_price": 140.00,
        "stop_price": 133.0,
        "target_price": 155.0,
        "position_pct": 12.0,
        "status": "open",
    }
    merged = _merge_cycle_calls([], [base_call])
    # 0.14% micro-tick ($140.00 -> $140.20) must NOT create a new intraday_revision
    micro_tick = {**base_call, "publish_batch_id": "b2", "entry_price": 140.20}
    merged = _merge_cycle_calls(merged, [micro_tick])
    assert len(merged) == 1
    assert merged[0]["last_seen_batch_id"] == "b2"

    # 6 genuine allocation revisions -> primary_first_call + at most MAX_INTRADAY_REVISIONS_PER_SIGNAL revisions
    for step in range(1, 7):
        rev_item = {
            **base_call,
            "publish_batch_id": f"brev-{step}",
            "position_pct": float(12 - step),
        }
        merged = _merge_cycle_calls(merged, [rev_item])
    assert len(merged) == 1 + MAX_INTRADAY_REVISIONS_PER_SIGNAL
    assert merged[0]["scoring_role"] == "primary_first_call"
    ids_present = {e["call_id"] for e in merged}
    for e in merged:
        if e.get("supersedes_call_id"):
            assert e["supersedes_call_id"] in ids_present

    # 5) Section 2b deterministic serialization invariant to series_map insertion order
    ser_avgo = _make_series("AVGO", [195.0 + (i % 5) * 2.1 + i * 0.6 for i in range(len(cross_dates))], dates=cross_dates)
    ser_tsm = _make_series("TSM", [180.0 + (i % 4) * 1.7 + i * 0.5 for i in range(len(cross_dates))], dates=cross_dates)
    mkt_fwd = _make_snapshot(
        {"SPY": ser_spy_jan5, "NVDA": ser_nvda_jan5, "AVGO": ser_avgo, "TSM": ser_tsm},
        now_utc=datetime(2027, 1, 5, 21, 30, tzinfo=timezone.utc),
    )
    mkt_rev = _make_snapshot(
        {"TSM": ser_tsm, "AVGO": ser_avgo, "NVDA": ser_nvda_jan5, "SPY": ser_spy_jan5},
        now_utc=datetime(2027, 1, 5, 21, 30, tzinfo=timezone.utc),
    )
    rep_fwd = _run_causal_walkforward_replay(mkt_fwd)
    rep_rev = _run_causal_walkforward_replay(mkt_rev)
    assert rep_fwd == rep_rev
    sum_fwd, _ = _compute_calibrations_and_summary(
        now_utc=mkt_fwd.fetched_at_utc, live_entries=[graded_cross], replay_entries=rep_fwd, publish_batch_id="b-det"
    )
    sum_rev, _ = _compute_calibrations_and_summary(
        now_utc=mkt_rev.fetched_at_utc, live_entries=[graded_cross], replay_entries=rep_rev, publish_batch_id="b-det"
    )
    assert format_evolution_briefing_lines(sum_fwd) == format_evolution_briefing_lines(sum_rev)


def test_memory_lean_correlations_valuation_decompose_storage_nan_guard_and_prompt_dedup(tmp_path: Path) -> None:
    """Zero-DataFrame corr/yield math, soup.decompose valuation parser, storage NaN/tmp safety, and Sec 3/5 prompt dedup."""
    now_utc = datetime(2026, 12, 18, 21, 30, tzinfo=timezone.utc)
    dates = _us_trading_dates(65, date(2026, 12, 18))
    spy_closes = [560.0 + i * 0.5 + ((i % 3) - 1) * 1.4 for i in range(65)]
    tlt_closes = [95.0 - i * 0.08 - ((i % 3) - 1) * 0.45 for i in range(65)]
    tnx_closes = [4.10 + i * 0.005 for i in range(65)]
    irx_closes = [4.35 - i * 0.004 for i in range(65)]

    s_spy = _make_series("SPY", spy_closes, dates=dates, cat="etf")
    s_tlt = _make_series("TLT", tlt_closes, dates=dates, cat="rates_etf")
    s_tnx = _make_series("^TNX", tnx_closes, dates=dates, cat="volatility")
    s_irx = _make_series("^IRX", irx_closes, dates=dates, cat="volatility")

    corr_val, n_obs = compute_aligned_pairwise_corr(s_spy, s_tlt, window=20)
    assert n_obs == 20 and corr_val is not None and -1.0 <= corr_val < 0.0

    mkt = _make_snapshot(
        {"SPY": s_spy, "TLT": s_tlt, "^TNX": s_tnx, "^IRX": s_irx},
        now_utc=now_utc,
        overnight_paths={
            "NQ=F": "夜盘一度跌至 21400.00(-0.80%)，随后深V翻红至 21650.00(+0.35%)",
            "ES=F": "夜盘窄幅整理报 6050.00(+0.20%)",
        },
    )
    sb_corr, _ = _compute_stock_bond_corr_60d(mkt)
    assert sb_corr is not None and -1.0 <= sb_corr < 0.0
    yc = evaluate_yield_curve_regime(mkt, fred_metrics={}, fred_history={})
    assert yc.source == "Yahoo(^TNX/^IRX)"
    assert yc.delta_spread_20d is not None and yc.min_spread_120d is not None

    # Valuation parser extracts Forward P/E & earnings date cleanly with soup.decompose()
    sample_html = """
    <html><body>
    <script>{"earningsDate":[{"raw":1769030400}],"isEarningsDateEstimate":false}</script>
    <table>
      <thead><tr><th>Metric</th><th>Current</th><th>9/30/2026</th><th>6/30/2026</th><th>3/31/2026</th></tr></thead>
      <tbody><tr><td>Forward P/E</td><td>24.50</td><td>28.10</td><td>30.20</td><td>29.00</td></tr></tbody>
    </table>
    </body></html>
    """
    val = _parse_equity_valuation(sample_html, "https://finance.yahoo.com/quote/NVDA/key-statistics/", date(2026, 12, 18))
    assert val is not None
    assert val.forward_pe == 24.50
    assert val.historical_forward_pe == (28.10, 30.20, 29.00)
    assert val.earnings_day is not None

    # storage.py: NaN payload rejected BEFORE creating batches/<id>, and stale .tmp files (>1h) pruned on valid commit
    with pytest.raises(ValueError):
        commit_research_batch(
            tmp_path,
            batch_id="bad-nan-batch",
            rules_version="2.3",
            state_payload={"bad": float("nan")},
            ledger_payload={"entries": []},
            ledger_sha256="0" * 64,
        )
    assert not (tmp_path / "batches" / "bad-nan-batch").exists()

    stale_tmp = tmp_path / ".state.json.9999.deadbeef.tmp"
    stale_tmp.write_text("orphan", encoding="utf-8")
    old_mtime = time.time() - 7200
    os.utime(stale_tmp, (old_mtime, old_mtime))
    fresh_tmp = tmp_path / ".state.json.9999.active.tmp"
    fresh_tmp.write_text("in-flight", encoding="utf-8")

    commit_research_batch(
        tmp_path,
        batch_id="good-batch-1",
        rules_version="2.3",
        state_payload={"serverSyncedAt": "2026-12-19 05:30 UTC+8"},
        ledger_payload={"entries": []},
        ledger_sha256="a" * 64,
    )
    assert not stale_tmp.exists()
    assert fresh_tmp.exists()

    # analyst.py prompt token efficiency: Sec 3 & Sec 5 factor dominant freshness tags; 15m path appears ONCE (not duplicated in 3b)
    for sym_f in ("ES=F", "NQ=F", "GC=F", "CL=F"):
        mkt.series_map[sym_f] = _make_series(sym_f, [100.0 + i for i in range(65)], dates=dates, cat="index_future")
    apac_summary = {
        sym_a: {"name": sym_a, "price": 100.0, "chg": 1.2, "r5": 2.5, "r20": 4.0, "tsUtc": "2026-12-18T07:00:00Z"}
        for sym_a in ("2330.TW", "000660.KS", "005930.KS", "^N225")
    }
    bundle = IngestionBundle(
        fetched_at_utc=now_utc,
        market=mkt,
        news=AggregatedNews(
            fetched_at_utc=now_utc,
            response=NewsResponse(updatedAt="2026-12-19 05:30 UTC+8", count=0, items=[]),
        ),
        primary=PrimarySignals(fetched_at_utc=now_utc, apac_eu_summary=apac_summary),
    )
    gov = evaluate_governance_window(now_utc, has_prev_state=True)
    ctx = build_research_context(bundle, None, gov)
    assert ctx.count("默认报价新鲜度:") >= 2  # Factored across Sec 3 and Sec 5 (and Sec 4 when >=3 equities)
    assert ctx.count("随后深V翻红至 21650.00") == 1  # Printed once in Sec 3, zero duplicate in Sec 3b
    assert "[期指/跨资产15m实时路径]" not in ctx


def test_entrypoint_e2e_run_pipeline_and_fastapi_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Entrypoint E2E proof: run_pipeline(--no-llm) -> commit_research_batch -> FastAPI /api/health & /api/state."""
    import asyncio
    from fastapi.testclient import TestClient
    import src.pipeline as pipeline_mod
    from src.server import app
    from tests.test_research import _make_test_bundle

    now_utc = datetime(2026, 11, 25, 21, 45, tzinfo=timezone.utc)
    fake_bundle = _make_test_bundle(now_utc)

    async def _fake_run_ingestion(**_kwargs: object) -> IngestionBundle:
        return fake_bundle

    monkeypatch.setattr(pipeline_mod, "run_ingestion", _fake_run_ingestion)
    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DESK_ORIGIN_SECRET", "")
    monkeypatch.setenv("DESK_REQUIRE_ORIGIN_SECRET", "0")

    summary = asyncio.run(
        pipeline_mod.run_pipeline(
            data_dir=tmp_path,
            use_llm=False,
            publish_kv=False,
            include_screener=False,
            now_utc=now_utc,
        )
    )
    assert summary["engine_mode"] == "deterministic_fallback"
    assert summary["audit_passed"] == summary["audit_total"] == 6
    assert (tmp_path / "state.json").is_file()
    assert (tmp_path / "evolution_ledger.json").is_file()
    assert (tmp_path / "current_batch.json").is_file()

    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h_json = r_health.json()
    assert h_json["ok"] is True
    assert "llmUsage" in h_json

    r_state = client.get("/api/state")
    assert r_state.status_code == 200
    st_json = r_state.json()
    assert len(st_json["mainlines"]) == 5
    assert "llm_usage" in st_json["build_meta"]

    r_live = client.get("/api/live")
    assert r_live.status_code == 200
    assert r_live.json()["count"] >= 20

    r_news = client.get("/api/news")
    assert r_news.status_code == 200

    import json as _json

    ledger_json = _json.loads((tmp_path / "evolution_ledger.json").read_text(encoding="utf-8"))
    rec = reconcile_state_and_ledger(st_json, ledger_json)
    assert rec["matched"] is True

