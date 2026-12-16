"""Regression tests for all Round-1 & Round-2 items in the v2 Audit Handoff (H1-H6, M1-M9, L1-L5)."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.export_audit_bundle import build_audit_bundle
from src.config import SymbolSpec
from src.ingestion import classify_quote_freshness
from src.ingestion.fast_live import parse_cnbc_live_quote
from src.ingestion.market_data import MarketSnapshot, SymbolSeries, _parse_yahoo_chart
from src.ingestion.primary_sources import SecFilingSignal
from src.models.schemas import (
    LinkageTrend,
    LiveResponse,
    MainlineReasoning,
    QuoteItem,
    ReferenceRiskGuide,
    ResearchEvidence,
    StateResponse,
)
from src.pipeline import _write_snapshot
from src.research.analyst import build_deterministic_draft, draft_to_state_response
from src.research.auditor import audit_and_repair_state
from src.research.evolution import (
    EVOLUTION_RULES_VERSION,
    EvolutionLedgerCorruptedError,
    _compute_calibrations_and_summary,
    _extract_entries_from_state,
    _grade_single_entry,
    _load_raw_ledger,
    _merge_cycle_calls,
    _save_raw_ledger,
    recalculate_ledger_entries,
)
from src.research.quant_signals import compute_symbol_quant_profile
from src.research.setups import _allocate_portfolio_positions, _setup
from src.research.state_machine import evaluate_governance_window
from test_research import _make_test_bundle

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_h1_h2_setups() -> list:
    for cand in (PROJECT_ROOT / "data" / "state.json", PROJECT_ROOT.parent / "data" / "state.json"):
        if cand.is_file():
            return StateResponse.model_validate_json(cand.read_bytes()).setups
    fixture = PROJECT_ROOT / "tests" / "fixtures" / "h1_h2_setups_snapshot.json"
    if fixture.is_file():
        from pydantic import TypeAdapter
        from src.models.schemas import ResearchSetup

        return TypeAdapter(list[ResearchSetup]).validate_json(fixture.read_bytes())
    raise FileNotFoundError("Could not locate data/state.json or tracked tests/fixtures/h1_h2_setups_snapshot.json")


def _make_minimal_market(
    series_map: dict[str, SymbolSeries],
    *,
    now_utc: datetime,
    market_session: str = "OFF_HOURS",
) -> MarketSnapshot:
    quotes = [s.quote for s in series_map.values() if s.quote is not None]
    live = LiveResponse(
        updatedAt="2026/12/04 06:00:00 UTC+8",
        updatedAtEt="12-03 17:00 ET",
        batchUpdatedAt="2026/12/04 06:00:00 UTC+8",
        batchUpdatedAtEt="12-03 17:00 ET",
        marketSession=market_session,
        count=len(quotes),
        quotes=quotes,
    )
    return MarketSnapshot(
        fetched_at_utc=now_utc,
        live=live,
        series_map=series_map,
        symbol_sparks={},
        spark_labels=[],
        corr_labels=[],
        corr_matrix=[],
        linkage_trend=LinkageTrend(),
        rotation_assets=[],
    )


def test_h1_tsm_risk_cap_not_overwritten_and_integer_rounding_never_exceeds_cap() -> None:
    """H1: Read TSM from data/state.json (or tracked fixture) and verify risk cap, allocation, implied risk, and note agree."""
    items = _allocate_portfolio_positions(_load_h1_h2_setups(), macro_budget_pct=60, target_portfolio_pct=70)

    tsm = next(s for s in items if s.symbol == "TSM")
    assert tsm.risk_guide is not None
    assert tsm.risk_guide.risk_cap_notional_pct == pytest.approx(5.8, abs=0.05)
    assert tsm.risk_guide.suggested_notional_pct == pytest.approx(5.8, abs=0.05)
    # Integer allocation MUST floor to 5% (never round up to 6% > 5.8%!)
    assert tsm.position_pct == 5.0
    assert tsm.risk_guide.allocated_notional_pct == 5.0
    assert tsm.risk_guide.implied_risk_pct is not None
    assert tsm.risk_guide.effective_risk_pct is not None
    assert tsm.risk_guide.implied_risk_pct <= tsm.risk_guide.effective_risk_pct + 1e-6
    assert "参考仓位上限 5.8%" in tsm.risk_guide.note
    assert "组合实际分配 5%" in tsm.risk_guide.note
    assert "(5%)" in tsm.position_label

    # Every allocated stock respects its individual single-stock risk cap; unallocated budget stays cash.
    for s in items:
        if s.position_pct > 0 and s.risk_guide and s.risk_guide.risk_cap_notional_pct is not None:
            assert s.position_pct <= s.risk_guide.risk_cap_notional_pct + 1e-9
            assert s.risk_guide.allocated_notional_pct == s.position_pct
    assert sum(s.position_pct for s in items) < 70.0

    # Schema enforces allocated_notional_pct <= risk_cap_notional_pct
    with pytest.raises(ValueError, match="exceeds"):
        ReferenceRiskGuide(eligible=True, risk_cap_notional_pct=5.8, allocated_notional_pct=6.0)


def test_h2_explicit_zero_and_small_portfolio_targets_with_residual_cash() -> None:
    """H2: Only None uses default budget; 0 -> 0, 1 -> <=1, 70 -> capped by H1 caps with residual cash."""
    setups = _load_h1_h2_setups()

    items_zero = _allocate_portfolio_positions(setups, macro_budget_pct=60, target_portfolio_pct=0)
    assert sum(i.position_pct for i in items_zero) == 0.0
    assert all(i.risk_guide is None or i.risk_guide.allocated_notional_pct == 0.0 for i in items_zero)

    items_one = _allocate_portfolio_positions(setups, macro_budget_pct=60, target_portfolio_pct=1)
    assert sum(i.position_pct for i in items_one) == 1.0

    items_none = _allocate_portfolio_positions(setups, macro_budget_pct=60, target_portfolio_pct=None)
    assert sum(i.position_pct for i in items_none) == 51.0

    items_70 = _allocate_portfolio_positions(setups, macro_budget_pct=60, target_portfolio_pct=70)
    assert 0 < sum(i.position_pct for i in items_70) <= 70.0
    for it in items_70:
        if it.risk_guide and it.risk_guide.risk_cap_notional_pct is not None:
            assert it.position_pct <= it.risk_guide.risk_cap_notional_pct + 1e-9

    # Insufficient eligible stocks -> remaining budget stays cash (never forced above per-stock caps)
    single_tsm = [next(s for s in setups if s.symbol == "TSM")]
    alloc_single = _allocate_portfolio_positions(single_tsm, macro_budget_pct=60, target_portfolio_pct=70)
    assert alloc_single[0].position_pct == 5.0


def test_h3_missing_stale_and_fresh_quotes_in_auditor_gate() -> None:
    """H3: Missing quote AND stale quote must fail '实测现价' gate; only fresh live quote passes."""
    now_utc = datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc)  # 10:00 ET INTRADAY
    bundle_fresh = _make_test_bundle(now_utc)
    bundle_fresh.market.live = bundle_fresh.market.live.model_copy(update={"marketSession": "INTRADAY"})
    dec = evaluate_governance_window(now_utc, has_prev_state=False)
    base_state = draft_to_state_response(build_deterministic_draft(bundle_fresh, None, dec), bundle_fresh, dec)
    anchor = base_state.mainlines[0].anchor_sym

    # 1. Fresh quote -> Dim 4 passes
    rep_ok, report_ok = audit_and_repair_state(base_state, bundle_fresh)
    d4_ok = next(c for c in report_ok.checks if c.dim == "方向性价位标尺")
    assert d4_ok.passed is True
    assert rep_ok.mainlines[0].ruler_status == "anchored"

    # 2. Stale quote (2 hours old during INTRADAY) -> MUST NOT pass as anchored/实测
    bundle_stale = _make_test_bundle(now_utc)
    stale_q = bundle_stale.market.series_map[anchor].quote.model_copy(update={"tsUtc": "2026-12-03T12:00:00Z"})
    old_ser = bundle_stale.market.series_map[anchor]
    bundle_stale.market.series_map[anchor] = SymbolSeries(
        spec=old_ser.spec, dates=old_ser.dates, closes=old_ser.closes, quote=stale_q
    )
    bundle_stale.market.live = bundle_stale.market.live.model_copy(
        update={
            "marketSession": "INTRADAY",
            "quotes": [
                stale_q if q.sym == anchor else q
                for q in bundle_stale.market.live.quotes
            ],
        }
    )
    rep_stale, report_stale = audit_and_repair_state(base_state, bundle_stale)
    d4_stale = next(c for c in report_stale.checks if c.dim == "方向性价位标尺")
    assert d4_stale.passed is False
    assert rep_stale.mainlines[0].ruler_status == "stale_unverified"
    assert "过时报价" in rep_stale.mainlines[0].ruler_source

    # 3. Missing quote -> unverifiable, Dim 4 fails
    bundle_miss = _make_test_bundle(now_utc)
    miss_q = bundle_miss.market.series_map[anchor].quote.model_copy(update={"price": None})
    old_ser_m = bundle_miss.market.series_map[anchor]
    bundle_miss.market.series_map[anchor] = SymbolSeries(
        spec=old_ser_m.spec, dates=old_ser_m.dates, closes=old_ser_m.closes, quote=miss_q
    )
    bundle_miss.market.live = bundle_miss.market.live.model_copy(
        update={
            "marketSession": "INTRADAY",
            "quotes": [
                miss_q if q.sym == anchor else q
                for q in bundle_miss.market.live.quotes
            ],
        }
    )
    ml_no_ruler = base_state.mainlines[0].model_copy(
        update={"accel": None, "flip": None, "ruler_status": "unverifiable"}
    )
    st_miss = base_state.model_copy(update={"mainlines": [ml_no_ruler, *base_state.mainlines[1:]]})
    rep_miss, report_miss = audit_and_repair_state(st_miss, bundle_miss)
    d4_miss = next(c for c in report_miss.checks if c.dim == "方向性价位标尺")
    assert d4_miss.passed is False
    assert rep_miss.mainlines[0].ruler_status == "unverifiable"
    assert rep_miss.mainlines[0].accel is None and rep_miss.mainlines[0].flip is None


def test_h4_schedule_invariant_grading_2d_3d_4d_barrier_and_incomplete_session() -> None:
    """H4: Daily run, catch-up run, and repeated run yield identical date/price/return/outcome."""
    spec_x = SymbolSpec("TESTX", "TestX", "equity_ai", "US")
    spec_spy = SymbolSpec("SPY", "SPY", "index_etf", "US")
    spec_gc = SymbolSpec("GC=F", "Gold", "commodity", "US")

    base_entry = {
        "call_id": "2026-12-01:setup_long:TESTX",
        "recorded_date": "2026-12-01",
        "kind": "setup_long",
        "playbook_key": "leader_momentum",
        "symbol": "TESTX",
        "stance": "多头",
        "entry_price": 100.0,
        "benchmark_symbol": "SPY",
        "benchmark_entry_date": "2026-12-01",
        "benchmark_entry_price": 100.0,
        "stop_price": None,
        "target_price": None,
        "status": "open",
    }

    def mkt_at(dates: list[str], closes: list[float], as_of: datetime, highs=None, lows=None) -> MarketSnapshot:
        return _make_minimal_market(
            {
                "TESTX": SymbolSeries(
                    spec=spec_x,
                    dates=dates,
                    closes=closes,
                    highs=highs or closes,
                    lows=lows or closes,
                    quote=QuoteItem(sym="TESTX", name="TestX", price=closes[-1], tsUtc=f"{dates[-1]}T21:00:00Z"),
                ),
                "SPY": SymbolSeries(
                    spec=spec_spy,
                    dates=dates,
                    closes=[100.0] * len(dates),
                    quote=QuoteItem(sym="SPY", name="SPY", price=100.0, tsUtc=f"{dates[-1]}T21:00:00Z"),
                ),
            },
            now_utc=as_of,
        )

    # Case A: 3-day time exit (100 -> 99, 97, 105)
    m_d2 = mkt_at(["2026-12-01", "2026-12-02", "2026-12-03"], [100.0, 99.0, 97.0], datetime(2026, 12, 3, 22, 0, tzinfo=timezone.utc))
    m_d3 = mkt_at(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"], [100.0, 99.0, 97.0, 105.0], datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc))
    daily = _grade_single_entry(_grade_single_entry(base_entry, m_d2), m_d3)
    catchup = _grade_single_entry(base_entry, m_d3)
    repeated = _grade_single_entry(catchup, m_d3)
    assert _grade_single_entry(base_entry, m_d2)["status"] == "open"
    assert daily == catchup == repeated
    assert daily["outcome"] == "WIN" and daily["return_pct"] == 5.0 and daily["evaluated_date"] == "2026-12-04"

    # Case B: 2-day barrier hit (stop=96 hit on Dec 3) -> daily, catch-up on day 4, and repeat all settle Dec 3
    entry_stop2 = dict(base_entry, stop_price=96.0)
    m_stop_d2 = mkt_at(["2026-12-01", "2026-12-02", "2026-12-03"], [100.0, 99.0, 95.5], datetime(2026, 12, 3, 22, 0, tzinfo=timezone.utc), lows=[100.0, 98.5, 95.0])
    m_stop_d4 = mkt_at(
        ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"],
        [100.0, 99.0, 95.5, 108.0, 110.0],
        datetime(2026, 12, 7, 22, 0, tzinfo=timezone.utc),
        lows=[100.0, 98.5, 95.0, 101.0, 106.0],
    )
    assert _grade_single_entry(entry_stop2, m_stop_d2) == _grade_single_entry(entry_stop2, m_stop_d4)
    assert _grade_single_entry(entry_stop2, m_stop_d4)["evaluated_date"] == "2026-12-03"

    # Case C: 4th-day barrier hit (no hit days 1-3, stop hit ONLY on day 4) -> settles day 3 time exit identically
    entry_stop4 = dict(base_entry, stop_price=92.0)
    m_b4_d3 = mkt_at(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"], [100.0, 99.0, 97.0, 105.0], datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc), lows=[100.0, 98.0, 96.0, 101.0])
    m_b4_d4 = mkt_at(
        ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"],
        [100.0, 99.0, 97.0, 105.0, 88.0],
        datetime(2026, 12, 7, 22, 0, tzinfo=timezone.utc),
        lows=[100.0, 98.0, 96.0, 101.0, 87.0],
    )
    assert _grade_single_entry(_grade_single_entry(entry_stop4, m_b4_d3), m_b4_d4) == _grade_single_entry(entry_stop4, m_b4_d4)
    assert _grade_single_entry(entry_stop4, m_b4_d4)["evaluated_date"] == "2026-12-04"

    # Case D: Incomplete GC=F bar at 2026-12-03 01:54 ET (06:54 UTC) MUST NOT settle prematurely
    gc_entry = dict(base_entry, symbol="GC=F", recorded_date="2026-12-01", entry_price=2600.0)
    m_gc = _make_minimal_market(
        {
            "GC=F": SymbolSeries(
                spec=spec_gc,
                dates=["2026-12-01", "2026-12-02", "2026-12-03"],
                closes=[2600.0, 2610.0, 2635.0],
                quote=QuoteItem(sym="GC=F", name="Gold", price=2635.0, tsUtc="2026-12-03T06:54:00Z"),
            )
        },
        now_utc=datetime(2026, 12, 3, 6, 54, tzinfo=timezone.utc),
    )
    assert _grade_single_entry(gc_entry, m_gc)["status"] == "open"

    # Recalculation helper marks entries missing original series/signal as unrecalculable
    recalc = recalculate_ledger_entries(
        [{"call_id": "old:missing", "symbol": "MISSING", "recorded_date": "2026-11-26", "entry_price": 50.0, "status": "graded"}],
        m_d3,
    )
    assert recalc[0]["recalc_status"] == "unrecalculable"


def test_h5_benchmark_series_locked_both_directions_and_zero_pseudo_excess() -> None:
    """H5: SPY <-> ^GSPC mismatch leaves excess_vs_spy_pct=None; missing benchmark adds 0 to calibration."""
    spec_x = SymbolSpec("TESTX", "TestX", "equity_ai", "US")
    spec_spy = SymbolSpec("SPY", "SPY", "index_etf", "US")
    spec_gspc = SymbolSpec("^GSPC", "SP500", "index", "US")
    dates = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
    as_of = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)

    # Direction 1: Entry SPY=100, exit only ^GSPC=1000 -> MUST be None (NOT -900pp!)
    e_spy = {
        "call_id": "sw1",
        "recorded_date": "2026-12-01",
        "kind": "setup_long",
        "playbook_key": "leader_momentum",
        "symbol": "TESTX",
        "stance": "多头",
        "entry_price": 100.0,
        "spy_entry_price": 100.0,
        "status": "open",
    }
    m_gspc_only = _make_minimal_market(
        {
            "TESTX": SymbolSeries(spec=spec_x, dates=dates, closes=[100.0] * 4, quote=QuoteItem(sym="TESTX", name="TestX", price=100.0, tsUtc="2026-12-04T21:00:00Z")),
            "^GSPC": SymbolSeries(spec=spec_gspc, dates=dates, closes=[1000.0] * 4, quote=QuoteItem(sym="^GSPC", name="SP500", price=1000.0, tsUtc="2026-12-04T21:00:00Z")),
        },
        now_utc=as_of,
    )
    g1 = _grade_single_entry(e_spy, m_gspc_only)
    assert g1["return_pct"] == 0.0
    assert g1["excess_vs_spy_pct"] is None

    # Direction 2: Entry ^GSPC=1000, exit only SPY=100 -> MUST be None (NOT +90pp!)
    e_gspc = dict(e_spy, call_id="sw2", benchmark_symbol="^GSPC", benchmark_entry_price=1000.0, spy_entry_price=None)
    m_spy_only = _make_minimal_market(
        {
            "TESTX": SymbolSeries(spec=spec_x, dates=dates, closes=[100.0, 100.0, 100.0, 103.0], quote=QuoteItem(sym="TESTX", name="TestX", price=103.0, tsUtc="2026-12-04T21:00:00Z")),
            "SPY": SymbolSeries(spec=spec_spy, dates=dates, closes=[100.0] * 4, quote=QuoteItem(sym="SPY", name="SPY", price=100.0, tsUtc="2026-12-04T21:00:00Z")),
        },
        now_utc=as_of,
    )
    g2 = _grade_single_entry(e_gspc, m_spy_only)
    assert g2["return_pct"] == 3.0 and g2["outcome"] == "WIN"
    assert g2["excess_vs_spy_pct"] is None

    # Missing benchmark on 10x +3% WIN live samples (>=8 live gate): avg_excess_pct=None, excess term contributes 0 to score_adj
    live_10 = [
        {
            "call_id": f"2026-12-01:setup_long:S{i}",
            "recorded_date": "2026-12-01",
            "evaluated_date": "2026-12-04",
            "scoring_role": "primary_first_call",
            "kind": "setup_long",
            "playbook_key": "leader_momentum",
            "symbol": f"S{i}",
            "stance": "多头",
            "position_pct": 8.0,
            "conviction_tier": "A",
            "entry_price": 100.0,
            "exit_price": 103.0,
            "return_pct": 3.0,
            "excess_vs_spy_pct": None,
            "outcome": "WIN",
            "status": "graded",
        }
        for i in range(10)
    ]
    summary_nb, cal_nb = _compute_calibrations_and_summary(now_utc=as_of, live_entries=live_10, replay_entries=[])
    lm = next(c for c in summary_nb.calibrations if c.key == "leader_momentum")
    assert lm.avg_excess_pct is None
    assert lm.avg_return_pct == 3.0
    # 10 live samples -> shrink=10/15, win_rate=100% -> raw_edge=5.5 + 0.0 -> round(3.667) == 4 (NOT 5!)
    assert lm.score_adj == 4 and cal_nb["leader_momentum"] == 4

    # Replay-only (live_samples=0 < 8) with missing benchmark is additionally capped <= +1 by v2.3 live-sample gate
    replay_10 = [
        {
            "recorded_date": "2026-12-01",
            "evaluated_date": "2026-12-04",
            "kind": "setup_long",
            "playbook_key": "leader_momentum",
            "symbol": f"R{i}",
            "stance": "多头",
            "entry_price": 100.0,
            "exit_price": 103.0,
            "return_pct": 3.0,
            "excess_vs_spy_pct": None,
            "outcome": "WIN",
            "source_mode": "causal_replay",
        }
        for i in range(10)
    ]
    summary_rep, cal_rep = _compute_calibrations_and_summary(now_utc=as_of, live_entries=[], replay_entries=replay_10)
    lm_rep = next(c for c in summary_rep.calibrations if c.key == "leader_momentum")
    assert lm_rep.avg_excess_pct is None
    assert lm_rep.score_adj == 1 and cal_rep["leader_momentum"] == 1


def test_h6_corrupted_ledger_preserves_original_bytes_and_only_creates_when_absent(tmp_path: Path) -> None:
    """H6: Truncated JSON & malformed root raise error without overwriting; empty & first-start work cleanly."""
    # 1. First startup (absent path) -> empty list without error
    absent = tmp_path / "absent_ledger.json"
    assert _load_raw_ledger(absent) == []
    _save_raw_ledger(absent, [])
    assert absent.is_file()

    # 2. Valid empty ledger -> []
    assert _load_raw_ledger(absent) == []
    list_empty = tmp_path / "list_empty.json"
    list_empty.write_text("[]", encoding="utf-8")
    assert _load_raw_ledger(list_empty) == []

    # 3. Truncated JSON -> raises EvolutionLedgerCorruptedError & preserves exact original bytes
    trunc = tmp_path / "trunc_ledger.json"
    raw_trunc = '{"version": 2, "entries": [{"call_id": "2026-12-01:mainline:NVDA"'
    trunc.write_text(raw_trunc, encoding="utf-8")
    with pytest.raises(EvolutionLedgerCorruptedError):
        _load_raw_ledger(trunc)
    assert trunc.read_text(encoding="utf-8") == raw_trunc

    # 4. Wrong root structures -> raise & preserve bytes
    for idx, bad_payload in enumerate(('{"foo": "bar"}', "12345", '["not-a-dict"]')):
        bad = tmp_path / f"bad_{idx}.json"
        bad.write_text(bad_payload, encoding="utf-8")
        with pytest.raises(EvolutionLedgerCorruptedError):
            _load_raw_ledger(bad)
        assert bad.read_text(encoding="utf-8") == bad_payload


def test_m1_citation_binds_symbol_event_date_and_catches_same_doc_wrong_numbers() -> None:
    """M1: Cross-company real URL, same-document wrong numbers, and quote homepage all fail verified mark."""
    now_utc = datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)
    bundle.primary.sec_filings = [
        SecFilingSignal(
            sym="NVDA",
            company="NVIDIA Corp",
            cik="0001045810",
            form="8-K",
            filing_date="2026-12-01",
            accession_number="0001045810-26-000123",
            items="2.02",
            url="https://www.sec.gov/Archives/edgar/data/1045810/000104581026000123/nvda-8k.htm",
            excerpt="NVDA Q3 revenue grew 18% YoY to $12.5 billion with strong Blackwell demand.",
        ),
        SecFilingSignal(
            sym="AAPL",
            company="Apple Inc",
            cik="0000320193",
            form="8-K",
            filing_date="2026-12-01",
            accession_number="0000320193-26-000456",
            items="8.01",
            url="https://www.sec.gov/Archives/edgar/data/320193/000032019326000456/aapl-8k.htm",
            excerpt="Apple announced iPhone supply expansion of 10%.",
        ),
    ]
    dec = evaluate_governance_window(now_utc, has_prev_state=False)
    base_state = draft_to_state_response(build_deterministic_draft(bundle, None, dec), bundle, dec)

    # Case 1: Cross-company real URL (AAPL 8-K attached to NVDA mainline)
    ml_cross = base_state.mainlines[0].model_copy(
        update={
            "anchor_sym": "NVDA",
            "stocks": "NVDA:英伟达, TSM:台积电",
            "source_url": "https://www.sec.gov/Archives/edgar/data/320193/000032019326000456/aapl-8k.htm",
            "summary": "NVDA 获订单催化。",
        }
    )
    # Case 2: Same-document wrong numbers (NVDA 8-K says 18% / $12.5B, claim says 85% / $50B!)
    ml_wrong_num = base_state.mainlines[1].model_copy(
        update={
            "anchor_sym": "NVDA",
            "stocks": "NVDA:英伟达, TSM:台积电",
            "source_url": "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000123/nvda-8k.htm",
            "summary": "NVDA Q3营收同比暴增85%至$50B，大超预期。",
            "reasoning": MainlineReasoning(
                evidence=[
                    ResearchEvidence(
                        kind="filing",
                        text="NVDA 8-K显示营收增长85%至$50B",
                        source="SEC 8-K",
                        as_of="2026-12-01",
                        source_url="https://www.sec.gov/Archives/edgar/data/1045810/000104581026000123/nvda-8k.htm",
                    )
                ]
            ),
        }
    )
    # Case 3: Generic quote homepage replacing specific filing (for TSM which has no SEC filing in this bundle)
    ml_homepage = base_state.mainlines[2].model_copy(
        update={
            "anchor_sym": "TSM",
            "stocks": "TSM:台积电, ASML:阿斯麦",
            "source_url": "https://finance.yahoo.com/quote/TSM",
        }
    )
    # Case 4: Positive control — accurate numbers & matching symbol/date
    ml_accurate = base_state.mainlines[3].model_copy(
        update={
            "anchor_sym": "NVDA",
            "stocks": "NVDA:英伟达, TSM:台积电",
            "source_url": "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000123/nvda-8k.htm",
            "plain": "NVDA Q3营收增长18%至$12.5B。",
            "summary": "2026-12-01 SEC 8-K证实营收增长18%至$12.5B。",
        }
    )
    test_state = base_state.model_copy(
        update={"mainlines": [ml_cross, ml_wrong_num, ml_homepage, ml_accurate, base_state.mainlines[4]]}
    )
    rep, _ = audit_and_repair_state(test_state, bundle)

    assert rep.mainlines[0].citation_audit.claim_support == "unverified_relevance"
    assert rep.mainlines[1].citation_audit.claim_support == "unverified_relevance"
    assert rep.mainlines[1].citation_audit.numeric_verified is False
    assert len(rep.mainlines[1].citation_audit.numeric_discrepancies) >= 1
    assert rep.mainlines[1].reasoning.evidence[0].claim_support == "unverified_relevance"
    assert rep.mainlines[1].reasoning.evidence[0].numeric_verified is False
    assert rep.mainlines[2].citation_audit.claim_support == "market_reference_only"
    assert rep.mainlines[3].citation_audit.claim_support == "company_catalyst_supported"
    assert rep.mainlines[3].citation_audit.numeric_verified is True
    assert rep.mainlines[3].citation_audit.matched_event_date == "2026-12-01"


def test_m3_ohlcv_aligned_cleaning_and_historical_cutoff_no_lookahead() -> None:
    """M3: Missing intermediate close drops aligned row without crash; future bars after now_utc are truncated."""
    spec = SymbolSpec("NVDA", "Nvidia", "equity_ai", "US")
    dates = [f"2026-11-{d:02d}" for d in range(1, 26)]
    closes = [100.0 + i for i in range(25)]
    highs = [102.0 + i for i in range(25)]
    lows = [98.0 + i for i in range(25)]
    opens = [100.0 + i for i in range(25)]
    vols = [10_000_000.0] * 25

    # Baseline up to Nov 20 with day 10 missing
    closes_base = list(closes[:20])
    closes_base[10] = float("nan")
    ser_base = SymbolSeries(
        spec=spec,
        dates=dates[:20],
        closes=closes_base,
        highs=highs[:20],
        lows=lows[:20],
        opens=opens[:20],
        volumes=vols[:20],
        quote=QuoteItem(sym="NVDA", name="Nvidia", price=119.0, tsUtc="2026-11-20T21:00:00Z"),
    )
    # Same series PLUS extreme future bars after Nov 20 (Nov 21..25 = 999.0)
    closes_future = list(closes_base) + [999.0, 1200.0, 50.0, 888.0, 1500.0]
    highs_future = list(highs[:20]) + [1010.0, 1250.0, 60.0, 900.0, 1550.0]
    lows_future = list(lows[:20]) + [980.0, 1150.0, 40.0, 850.0, 1450.0]
    opens_future = list(opens[:20]) + [990.0, 1190.0, 55.0, 870.0, 1490.0]
    ser_future = SymbolSeries(
        spec=spec,
        dates=dates,
        closes=closes_future,
        highs=highs_future,
        lows=lows_future,
        opens=opens_future,
        volumes=vols,
        quote=QuoteItem(sym="NVDA", name="Nvidia", price=1500.0, tsUtc="2026-11-25T21:00:00Z"),
    )

    cutoff = datetime(2026, 11, 20, 22, 0, tzinfo=timezone.utc)
    p_base = compute_symbol_quant_profile(ser_base, now_utc=cutoff)
    p_future = compute_symbol_quant_profile(ser_future, now_utc=cutoff)
    assert p_base.atr14 is not None and p_base.atr14 == p_future.atr14
    assert p_base.macd_dif == p_future.macd_dif
    assert p_base.vol_ratio == p_future.vol_ratio


def test_m4_ingestion_summary_distinguishes_priced_exact_date_only_and_fresh() -> None:
    """M4: IngestionBundle.summary_dict separates priced, exact timestamp, date-only, and session-fresh counts."""
    now_utc = datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc)  # 10:00 ET INTRADAY
    bundle = _make_test_bundle(now_utc)
    q_list = [
        QuoteItem(sym="NVDA", name="Nvidia", price=150.0, tsUtc="2026-12-03T14:59:00Z"),  # exact & fresh
        QuoteItem(sym="BRK.B", name="Berkshire", price=450.0, tsUtc="2026-12-03T13:30:00Z"),  # exact but stale (90m)
        QuoteItem(sym="TSM", name="TSMC", price=370.0, tsUtc="2026-12-02"),  # date-only prior day -> stale intraday
        QuoteItem(sym="AMD", name="AMD", price=None, tsUtc="2026-12-03T14:59:00Z"),  # missing price
    ]
    bundle.market.live = LiveResponse(
        updatedAt="2026/12/03 23:00:00 UTC+8",
        updatedAtEt="12-03 10:00 ET",
        marketSession="INTRADAY",
        count=len(q_list),
        quotes=q_list,
    )
    s = bundle.summary_dict()
    assert s["quotes_count"] == 4
    assert s["priced_quotes_count"] == 3
    assert s["exact_ts_quotes_count"] == 2
    assert s["date_only_quotes_count"] == 1
    assert s["fresh_session_quotes_count"] == 1
    assert s["stale_quotes_count"] == 2

    # In OFF_HOURS, date-only prior close is carried over cleanly (fresh=True, exact=False)
    is_fresh_off, has_exact_off, _ = classify_quote_freshness(
        q_list[2], now_utc=datetime(2026, 12, 3, 6, 0, tzinfo=timezone.utc), market_session="OFF_HOURS"
    )
    assert is_fresh_off is True and has_exact_off is False


def test_m6_extended_session_isolation_prevents_premarket_triggering_afterhours_veto() -> None:
    """M6: PRE_MKT in after-hours and prior-night POST_MKT in pre-market are isolated and cannot false-veto."""
    # 1. CNBC parser: PRE_MKT -10% while market is AFTER_HOURS MUST be ignored
    cnbc_item = {
        "code": "0",
        "symbol": "NVDA",
        "last": "100.00",
        "change_pct": "1.0",
        "curmktstatus": "POST_MKT",
        "last_time": "2026-12-03T16:00:00.000-0500",
        "ExtendedMktQuote": {
            "type": "PRE_MKT",
            "last": "90.00",
            "change_pct": "-10.0%",
            "last_time": "2026-12-03T08:00:00.000-0500",
        },
    }
    q_ah = parse_cnbc_live_quote(
        cnbc_item, "NVDA", "Nvidia", "2026-12-03T22:00:00+00:00", is_premarket=False, market_session="AFTER_HOURS"
    )
    assert q_ah is not None
    assert q_ah.ahPrice is None and q_ah.ahChg is None and q_ah.ahSession is None

    # 2. Yahoo parser: PRE_MARKET missing preMarketPrice MUST NOT fall back to postMarketPrice
    spec_nvda = SymbolSpec("NVDA", "Nvidia", "equity_ai", "US")
    yf_payload = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "regularMarketPrice": 100.0,
                        "regularMarketChangePercent": 1.0,
                        "regularMarketTime": int(datetime(2026, 12, 2, 21, 0, tzinfo=timezone.utc).timestamp()),
                        "postMarketPrice": 89.0,
                        "postMarketChangePercent": -11.0,
                        "postMarketTime": int(datetime(2026, 12, 3, 0, 30, tzinfo=timezone.utc).timestamp()),
                    },
                    "timestamp": [int(datetime(2026, 12, 2, 21, 0, tzinfo=timezone.utc).timestamp())],
                    "indicators": {"quote": [{"close": [100.0], "open": [99.0], "high": [101.0], "low": [98.0], "volume": [1000000]}]},
                }
            ]
        }
    }
    ser_pre = _parse_yahoo_chart(
        spec_nvda, yf_payload, market_session="PRE_MARKET", now_utc=datetime(2026, 12, 3, 12, 30, tzinfo=timezone.utc)
    )
    assert ser_pre is not None and ser_pre.quote is not None
    assert ser_pre.quote.ahPrice is None and ser_pre.quote.ahSession is None

    # 3. setups.py: Quote carrying ahSession='PRE_MARKET' -10% during AFTER_HOURS MUST NOT trigger '盘后重挫'
    now_ah = datetime(2026, 12, 3, 22, 30, tzinfo=timezone.utc)  # 17:30 ET AFTER_HOURS
    dates = [f"2026-11-{d:02d}" for d in range(1, 26)] + ["2026-12-01", "2026-12-02", "2026-12-03"]
    closes = [100.0 + i * 0.5 for i in range(len(dates))]
    q_wrong = QuoteItem(
        sym="NVDA",
        name="Nvidia",
        price=closes[-1],
        chg=1.2,
        ahPrice=round(closes[-1] * 0.90, 2),
        ahChg=-10.0,
        ahSession="PRE_MARKET",
        ahTradeDate="2026-12-03",
        ahTsUtc="2026-12-03T13:00:00Z",
        tsUtc="2026-12-03T21:00:00Z",
    )
    ser_wrong = SymbolSeries(spec=spec_nvda, dates=dates, closes=closes, quote=q_wrong, high_52w=closes[-1] * 1.05)
    mkt_ah = _make_minimal_market({"NVDA": ser_wrong}, now_utc=now_ah, market_session="AFTER_HOURS")
    setup_wrong = _setup(ser_wrong, "M1", mkt_ah)
    assert "盘后重挫" not in setup_wrong.summary
    assert setup_wrong.ah_price is None

    # Valid AFTER_HOURS crash DOES trigger '盘后重挫'
    q_right = q_wrong.model_copy(update={"ahSession": "AFTER_HOURS", "ahTsUtc": "2026-12-03T22:15:00Z"})
    ser_right = SymbolSeries(spec=spec_nvda, dates=dates, closes=closes, quote=q_right, high_52w=closes[-1] * 1.05)
    mkt_ah_ok = _make_minimal_market({"NVDA": ser_right}, now_utc=now_ah, market_session="AFTER_HOURS")
    setup_right = _setup(ser_right, "M1", mkt_ah_ok)
    assert setup_right.category == "avoid" and "盘后重挫" in setup_right.summary and setup_right.ah_session == "AFTER_HOURS"


def test_m7_cohort_separation_0pct_watchlist_mainline_and_ab_dip() -> None:
    """M7: Separate live published, live allocated (>0%), and replay stats with explicit rules."""
    as_of = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)
    live_entries = [
        # 1) 0% watchlist stock (Tier A setup_long with position_pct=0.0) -> in live_published, NOT in live_allocated
        {
            "call_id": "2026-12-01:setup_long:SNOW",
            "recorded_date": "2026-12-01",
            "evaluated_date": "2026-12-04",
            "kind": "setup_long",
            "playbook_key": "leader_momentum",
            "symbol": "SNOW",
            "stance": "观察",
            "position_pct": 0.0,
            "conviction_tier": "A",
            "entry_price": 100.0,
            "exit_price": 95.0,
            "return_pct": -5.0,
            "excess_vs_spy_pct": -5.0,
            "outcome": "LOSS",
            "status": "graded",
        },
        # 2) Non-selected mainline -> in live_published, EXCLUDED from live_allocated AND blended A/B setup win rate
        {
            "call_id": "2026-12-01:mainline:ITB",
            "recorded_date": "2026-12-01",
            "evaluated_date": "2026-12-04",
            "kind": "mainline",
            "playbook_key": "leader_momentum",
            "symbol": "ITB",
            "stance": "主线",
            "position_pct": None,
            "conviction_tier": None,
            "entry_price": 100.0,
            "exit_price": 96.0,
            "return_pct": -4.0,
            "excess_vs_spy_pct": -4.0,
            "outcome": "LOSS",
            "status": "graded",
        },
        # 3) A/B deep_value_dip with positive allocation (position_pct=6.0) -> INCLUDED in live_published, live_allocated, AND blended A/B!
        {
            "call_id": "2026-12-01:setup_long:AVGO",
            "recorded_date": "2026-12-01",
            "evaluated_date": "2026-12-04",
            "kind": "setup_long",
            "playbook_key": "deep_value_dip",
            "symbol": "AVGO",
            "stance": "回撤优选",
            "position_pct": 6.0,
            "conviction_tier": "B",
            "entry_price": 100.0,
            "exit_price": 106.0,
            "return_pct": 6.0,
            "excess_vs_spy_pct": 5.0,
            "outcome": "WIN",
            "status": "graded",
        },
    ]
    summary, _ = _compute_calibrations_and_summary(now_utc=as_of, live_entries=live_entries, replay_entries=[])
    assert summary.rules_version == EVOLUTION_RULES_VERSION
    assert summary.live_published_stats is not None
    assert (summary.live_published_stats.wins, summary.live_published_stats.decided) == (1, 3)
    assert summary.live_allocated_stats is not None
    assert (summary.live_allocated_stats.wins, summary.live_allocated_stats.decided) == (1, 1)
    assert summary.live_allocated_stats.win_rate_pct == 100.0
    # Blended A/B includes SNOW (setup_long A) + AVGO (setup_long B deep_value_dip), EXCLUDES ITB mainline -> 1/2 = 50.0%
    assert summary.conviction_ab_win_rate_pct == 50.0
    assert "2x权重" in summary.blended_rule_note and "1x权重" in summary.blended_rule_note


def test_m9_same_day_revision_chain_idempotency_and_full_snapshot(tmp_path: Path) -> None:
    """M9: Same-day bullish->cautious reversal preserves chain without overwrite; same batch is idempotent; snapshot is complete."""
    t_am = datetime(2026, 12, 3, 14, 0, tzinfo=timezone.utc)
    t_pm = datetime(2026, 12, 3, 19, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(t_am)
    dec = evaluate_governance_window(t_am, has_prev_state=False)
    st_bull = draft_to_state_response(build_deterministic_draft(bundle, None, dec), bundle, dec)
    ml0 = st_bull.mainlines[0].model_copy(update={"action": "顺势主攻", "action_tone": "sage"})
    st_bull = st_bull.model_copy(update={"serverSyncedAt": "2026/12/03 22:00:00 UTC+8", "mainlines": [ml0, *st_bull.mainlines[1:]]})

    c1 = _extract_entries_from_state(st_bull, bundle.market, "2026-12-03")
    merged1 = _merge_cycle_calls([], c1)
    # Re-running the EXACT same batch must be strictly idempotent
    merged1_repeat = _merge_cycle_calls(merged1, c1)
    assert len(merged1_repeat) == len(merged1)

    # Same-day reversal to cautious ("terra") in a new batch -> preserves v1 and appends v2 revision!
    ml0_rev = ml0.model_copy(update={"action": "风控规避", "action_tone": "terra"})
    st_bear = st_bull.model_copy(update={"serverSyncedAt": "2026/12/04 03:00:00 UTC+8", "mainlines": [ml0_rev, *st_bull.mainlines[1:]]})
    c2 = _extract_entries_from_state(st_bear, bundle.market, "2026-12-03")
    merged2 = _merge_cycle_calls(merged1, c2)

    sym0 = ml0.anchor_sym.upper()
    chain = [e for e in merged2 if e.get("signal_key") == f"2026-12-03:mainline:{sym0}"]
    assert len(chain) == 2
    assert chain[0]["signal_version"] == 1 and chain[0]["tone"] == "sage" and chain[0]["scoring_role"] == "primary_first_call"
    assert chain[1]["signal_version"] == 2 and chain[1]["tone"] == "terra" and chain[1]["scoring_role"] == "intraday_revision"
    assert chain[1]["supersedes_call_id"] == chain[0]["call_id"]
    assert chain[0]["superseded_by"] == chain[1]["call_id"]

    # Scoring ignores intraday_revision so flipping twice in one day cannot double-count sample weight
    for e in chain:
        e.update({"status": "graded", "evaluated_date": "2026-12-08", "exit_price": 105.0, "return_pct": 5.0, "outcome": "WIN"})
    evo_chk, _ = _compute_calibrations_and_summary(now_utc=t_pm, live_entries=chain, replay_entries=[])
    assert evo_chk.live_total_graded == 1

    # Full point-in-time snapshot under data/snapshots/ stores mainlines, candidates, and setups
    from src.research import ResearchResult
    audited, report = audit_and_repair_state(st_bull, bundle)
    res = ResearchResult(state=audited, audit=report, governance=dec, engine_mode="deterministic_fallback", model_used="test")
    snap_path = _write_snapshot(tmp_path, t_am, bundle, res)
    snap_data = json.loads(snap_path.read_text(encoding="utf-8"))
    assert "publishBatchId" in snap_data
    assert len(snap_data["mainlines"]) == 5
    assert "setups" in snap_data and "candidates" in snap_data


def test_l4_and_l5_bundle_env_metadata_and_order_invariant_recent_graded(tmp_path: Path) -> None:
    """L4: Bundle env snapshot includes commit, versions, sanitized deps & prod scope; L5: symbol-order invariance."""
    out_zip = tmp_path / "v2_audit.zip"
    build_audit_bundle(out_zip)
    with zipfile.ZipFile(out_zip, "r") as zf:
        env_txt = zf.read("env/environment_snapshot.txt").decode("utf-8")
    assert "git_commit:" in env_txt
    assert "export_host_python_version:" in env_txt
    assert "production_verification_scope:" in env_txt
    assert "[sanitized_pip_freeze_export_host]" in env_txt

    # L5: Swapping symbol order produces identical recent_graded ordering (sorted by evaluated_date DESC)
    as_of = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)
    rec_a = {
        "recorded_date": "2026-11-25",
        "evaluated_date": "2026-12-01",
        "kind": "setup_long",
        "playbook_key": "leader_momentum",
        "symbol": "SMMT",
        "stance": "主升",
        "entry_price": 20.0,
        "exit_price": 22.0,
        "return_pct": 10.0,
        "excess_vs_spy_pct": 8.0,
        "outcome": "WIN",
        "source_mode": "causal_replay",
    }
    rec_b = dict(rec_a, symbol="NVDA", recorded_date="2026-11-28", evaluated_date="2026-12-03")
    rec_c = dict(rec_a, symbol="AAPL", recorded_date="2026-11-28", evaluated_date="2026-12-03")
    s1, _ = _compute_calibrations_and_summary(now_utc=as_of, live_entries=[], replay_entries=[rec_a, rec_b, rec_c])
    s2, _ = _compute_calibrations_and_summary(now_utc=as_of, live_entries=[], replay_entries=[rec_c, rec_a, rec_b])
    assert [(x.symbol, x.evaluated_date) for x in s1.recent_graded] == [
        ("AAPL", "2026-12-03"),
        ("NVDA", "2026-12-03"),
        ("SMMT", "2026-12-01"),
    ]
    assert [(x.symbol, x.evaluated_date) for x in s1.recent_graded] == [
        (x.symbol, x.evaluated_date) for x in s2.recent_graded
    ]
