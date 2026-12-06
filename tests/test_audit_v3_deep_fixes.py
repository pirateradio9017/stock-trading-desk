"""Regression tests for Round-3 Deep Audit Optimizations.

Covers:
1. P1 Exact start/end benchmark date alignment (zero mismatched-date excess return + missing dates output).
2. P1 Barrier exit pricing (limit/gap/same-day dual touch), true holding sessions, and separate 3-day close return.
3. P1 State/ledger batch reconciliation (shared batch_id, rules_version, ledger_sha256, diff call_ids).
4. P1 Atomic co-commit of state + ledger (validate-before-persist, crash-after-ledger-stage rollback, unique temp files).
5. Auditor calendar URL preservation / event-matched agency mapping + structural vs causal evidence separation.
6. Walk-forward next-open executable return + explicit live vs replay sample counts.
7. Per-symbol quote freshness with exchange-calendar staleness detection (e.g., Dec 2 quote on Dec 5).
8. Reproducible locked dependencies, rollback-capable VPS update script, and non-root systemd service.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from src.config import SymbolSpec
from src.ingestion import annotate_live_quote_freshness, classify_quote_freshness
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.models.schemas import CalendarEvent, LinkageTrend, LiveResponse, QuoteItem, StateResponse
from src.research import run_research_cycle
from src.research.analyst import build_deterministic_draft, draft_to_state_response
from src.research.auditor import audit_and_repair_state
from src.research.evolution import (
    EVOLUTION_RULES_VERSION,
    _compute_calibrations_and_summary,
    _grade_single_entry,
    _load_raw_ledger,
    _run_causal_walkforward_replay,
    build_ledger_payload,
    enrich_fixed_horizon_returns,
    reconcile_state_and_ledger,
)
from src.research.state_machine import evaluate_governance_window, load_previous_state
from src.storage import canonical_ledger_sha256, commit_research_batch
from test_research import _make_test_bundle

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_market(series_map: dict[str, SymbolSeries], *, now_utc: datetime, session: str = "OFF_HOURS") -> MarketSnapshot:
    quotes = [s.quote for s in series_map.values() if s.quote is not None]
    live = LiveResponse(
        updatedAt="2026/12/05 06:00:00 UTC+8",
        updatedAtEt="12-04 17:00 ET",
        batchUpdatedAt="2026/12/05 06:00:00 UTC+8",
        batchUpdatedAtEt="12-04 17:00 ET",
        marketSession=session,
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


def test_p1_mismatched_benchmark_dates_set_excess_none_and_report_missing_dates() -> None:
    """Reproduced bug: asset settles on Dec 4 (+3% over 3d) while SPY stops on Dec 2 (-1% over 1d).

    Must retain +3.0% absolute return, set excess_vs_spy_pct=None (never +4.0pp), and emit missing date.
    """
    spec_x = SymbolSpec("NVDA", "英伟达", "equity_ai", "US")
    spec_spy = SymbolSpec("SPY", "标普500 ETF", "index_etf", "US")
    as_of = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)

    market = _make_market(
        {
            "NVDA": SymbolSeries(
                spec=spec_x,
                dates=["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"],
                closes=[100.0, 101.0, 102.0, 103.0],
                quote=QuoteItem(sym="NVDA", name="英伟达", price=103.0, tsUtc="2026-12-04T21:00:00Z"),
            ),
            "SPY": SymbolSeries(
                spec=spec_spy,
                dates=["2026-12-01", "2026-12-02"],
                closes=[500.0, 495.0],
                quote=QuoteItem(sym="SPY", name="标普500 ETF", price=495.0, tsUtc="2026-12-02T21:00:00Z"),
            ),
        },
        now_utc=as_of,
    )
    entry = {
        "call_id": "2026-12-01:setup_long:NVDA",
        "recorded_date": "2026-12-01",
        "kind": "setup_long",
        "playbook_key": "leader_momentum",
        "symbol": "NVDA",
        "stance": "多头",
        "entry_price": 100.0,
        "benchmark_symbol": "SPY",
        "benchmark_entry_date": "2026-12-01",
        "benchmark_entry_price": 500.0,
        "status": "open",
    }
    graded = _grade_single_entry(entry, market)
    assert graded["status"] == "graded"
    assert graded["return_pct"] == 3.0
    assert graded["excess_vs_spy_pct"] is None
    assert graded["benchmark_missing_dates"] == ["2026-12-04"]
    assert "2026-12-04" in graded["note"]

    # Also verify missing entry-date benchmark (entry recorded_date not in SPY series)
    entry_miss_start = dict(entry, benchmark_entry_date="2026-11-30", benchmark_entry_price=499.0)
    market_end_only = _make_market(
        {
            "NVDA": market.series_map["NVDA"],
            "SPY": SymbolSeries(
                spec=spec_spy,
                dates=["2026-11-30", "2026-12-04"],
                closes=[499.0, 505.0],
                quote=QuoteItem(sym="SPY", name="标普500 ETF", price=505.0, tsUtc="2026-12-04T21:00:00Z"),
            ),
        },
        now_utc=as_of,
    )
    graded_start = _grade_single_entry(entry_miss_start, market_end_only)
    assert graded_start["return_pct"] == 3.0
    assert graded_start["excess_vs_spy_pct"] is None
    assert graded_start["benchmark_missing_dates"] == ["2026-12-01"]


def test_p1_barrier_exit_pricing_holding_sessions_gap_dual_touch_and_fixed_horizon() -> None:
    """Reproduced bug: entry 100, target 105, day-1 hits target & closes 110.

    Must exit at rule price 105 (+5%), record holding_sessions=1 & first_hit_date=day1,
    and track fixed 3-day close return independently via enrich_fixed_horizon_returns.
    """
    spec_x = SymbolSpec("TESTX", "TestX", "equity_ai", "US")
    spec_spy = SymbolSpec("SPY", "SPY", "index_etf", "US")
    dates = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
    as_of = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)

    base = {
        "call_id": "2026-12-01:setup_long:TESTX",
        "recorded_date": "2026-12-01",
        "kind": "setup_long",
        "playbook_key": "leader_momentum",
        "symbol": "TESTX",
        "stance": "多头",
        "entry_price": 100.0,
        "stop_price": 95.0,
        "target_price": 105.0,
        "benchmark_symbol": "SPY",
        "benchmark_entry_date": "2026-12-01",
        "benchmark_entry_price": 100.0,
        "status": "open",
    }

    # 1. Normal day-1 target hit (open 101, high 112, low 100, close 110; day-3 close 118)
    mkt_norm = _make_market(
        {
            "TESTX": SymbolSeries(
                spec=spec_x,
                dates=dates,
                opens=[100.0, 101.0, 111.0, 115.0],
                highs=[100.5, 112.0, 114.0, 120.0],
                lows=[99.5, 100.0, 109.0, 114.0],
                closes=[100.0, 110.0, 113.0, 118.0],
                quote=QuoteItem(sym="TESTX", name="TestX", price=118.0, tsUtc="2026-12-04T21:00:00Z"),
            ),
            "SPY": SymbolSeries(
                spec=spec_spy,
                dates=dates,
                closes=[100.0, 100.5, 101.0, 101.5],
                quote=QuoteItem(sym="SPY", name="SPY", price=101.5, tsUtc="2026-12-04T21:00:00Z"),
            ),
        },
        now_utc=as_of,
    )
    g_norm = _grade_single_entry(base, mkt_norm)
    assert g_norm["exit_price"] == 105.0
    assert g_norm["return_pct"] == 5.0
    assert g_norm["holding_sessions"] == 1
    assert g_norm["actual_hold_sessions"] == 1
    assert g_norm["first_hit_date"] == "2026-12-02"
    assert g_norm["evaluated_date"] == "2026-12-02"
    assert g_norm["barrier_outcome"] == "target_hit"
    assert g_norm["exit_price_rule"] == "target_limit"
    # Excess uses exact Dec 2 SPY (100.5 -> +0.5%): 5.0 - 0.5 = +4.5pp
    assert g_norm["excess_vs_spy_pct"] == 4.5
    # Independent 3-day close return backfilled without mutating barrier exit return
    enriched = enrich_fixed_horizon_returns([g_norm], mkt_norm)[0]
    assert enriched["return_pct"] == 5.0
    assert enriched["fixed_horizon_date"] == "2026-12-04"
    assert enriched["fixed_horizon_return_pct"] == 18.0

    # 2. Gap above target (open=108 >= 105) -> fill at open 108
    mkt_gap_up = _make_market(
        {
            "TESTX": SymbolSeries(
                spec=spec_x,
                dates=dates[:2],
                opens=[100.0, 108.0],
                highs=[100.5, 111.0],
                lows=[99.5, 106.0],
                closes=[100.0, 109.0],
                quote=QuoteItem(sym="TESTX", name="TestX", price=109.0, tsUtc="2026-12-02T21:00:00Z"),
            ),
            "SPY": SymbolSeries(
                spec=spec_spy,
                dates=dates[:2],
                closes=[100.0, 100.0],
                quote=QuoteItem(sym="SPY", name="SPY", price=100.0, tsUtc="2026-12-02T21:00:00Z"),
            ),
        },
        now_utc=as_of,
    )
    g_gap = _grade_single_entry(base, mkt_gap_up)
    assert g_gap["exit_price"] == 108.0
    assert g_gap["exit_price_rule"] == "gap_target_open"
    assert g_gap["holding_sessions"] == 1

    # 3. Gap below stop (open=92 <= 95) -> fill at open 92
    mkt_gap_dn = _make_market(
        {
            "TESTX": SymbolSeries(
                spec=spec_x,
                dates=dates[:2],
                opens=[100.0, 92.0],
                highs=[100.5, 96.0],
                lows=[99.5, 91.0],
                closes=[100.0, 94.0],
                quote=QuoteItem(sym="TESTX", name="TestX", price=94.0, tsUtc="2026-12-02T21:00:00Z"),
            ),
            "SPY": mkt_gap_up.series_map["SPY"],
        },
        now_utc=as_of,
    )
    g_gap_dn = _grade_single_entry(base, mkt_gap_dn)
    assert g_gap_dn["exit_price"] == 92.0
    assert g_gap_dn["exit_price_rule"] == "gap_stop_open"
    assert g_gap_dn["outcome"] == "LOSS"

    # 4. Same-day dual touch (open=100, low=94 <= 95, high=107 >= 105) -> conservative stop fill at 95
    mkt_dual = _make_market(
        {
            "TESTX": SymbolSeries(
                spec=spec_x,
                dates=dates[:2],
                opens=[100.0, 100.0],
                highs=[100.5, 107.0],
                lows=[99.5, 94.0],
                closes=[100.0, 106.0],
                quote=QuoteItem(sym="TESTX", name="TestX", price=106.0, tsUtc="2026-12-02T21:00:00Z"),
            ),
            "SPY": mkt_gap_up.series_map["SPY"],
        },
        now_utc=as_of,
    )
    g_dual = _grade_single_entry(base, mkt_dual)
    assert g_dual["exit_price"] == 95.0
    assert g_dual["barrier_outcome"] == "both_hit_stop_first"
    assert g_dual["exit_price_rule"] == "same_day_both_conservative_stop"
    assert g_dual["outcome"] == "LOSS"


def test_p1_atomic_batch_commit_crash_recovery_and_reconciliation(tmp_path: Path) -> None:
    """Acceptance test: simulate crash after ledger stage before pointer flip; restart reads consistent prior batch."""
    now1 = datetime(2026, 12, 3, 22, 0, tzinfo=timezone.utc)
    bundle1 = _make_test_bundle(now1)
    state_path = tmp_path / "state.json"

    res1 = asyncio.run(run_research_cycle(bundle1, state_path=state_path, persist=True, use_llm=False))
    assert res1.state.evolution is not None
    batch1_id = res1.state.evolution.publish_batch_id
    assert batch1_id
    assert res1.state.evolution.rules_version == EVOLUTION_RULES_VERSION
    assert len(res1.state.evolution.ledger_sha256) == 64

    # Reconcile state vs committed ledger -> exact match
    entries1 = _load_raw_ledger(tmp_path / "evolution_ledger.json")
    ledger1_payload = build_ledger_payload(entries1, publish_batch_id=batch1_id)
    rec_ok = reconcile_state_and_ledger(res1.state, ledger1_payload)
    assert rec_ok["matched"] is True
    assert rec_ok["issues"] == []

    # Simulate crash during batch-2 commit right after staging evolution_ledger.json
    mutated_entries = [
        *entries1,
        {
            "call_id": "2026-12-04:setup_long:ORPHAN",
            "recorded_date": "2026-12-04",
            "evaluated_date": "2026-12-04",
            "kind": "setup_long",
            "playbook_key": "leader_momentum",
            "symbol": "ORPHAN",
            "stance": "多头",
            "entry_price": 100.0,
            "exit_price": 105.0,
            "return_pct": 5.0,
            "outcome": "WIN",
            "status": "graded",
            "scoring_role": "primary_first_call",
        },
    ]
    mutated_ledger_payload = build_ledger_payload(mutated_entries, publish_batch_id="batch-crash-2")
    mutated_state_dict = res1.state.model_dump(mode="json")
    mutated_state_dict["meta"]["headline"] = "UNCOMMITTED CRASH HEADLINE"

    def _simulate_crash(batch_dir: Path) -> None:
        assert (batch_dir / "evolution_ledger.json").is_file()
        raise RuntimeError("simulated process exit right after ledger stage")

    with pytest.raises(RuntimeError, match="simulated process exit"):
        commit_research_batch(
            tmp_path,
            batch_id="batch-crash-2",
            rules_version=EVOLUTION_RULES_VERSION,
            state_payload=mutated_state_dict,
            ledger_payload=mutated_ledger_payload,
            ledger_sha256=canonical_ledger_sha256(mutated_entries),
            _fail_after_stage_hook=_simulate_crash,
        )

    # After restart, BOTH state and ledger still resolve to batch-1 with zero orphan entries
    reloaded_state = load_previous_state(state_path)
    reloaded_entries = _load_raw_ledger(tmp_path / "evolution_ledger.json")
    assert reloaded_state is not None
    assert reloaded_state.meta.headline == res1.state.meta.headline
    assert reloaded_state.evolution is not None
    assert reloaded_state.evolution.publish_batch_id == batch1_id
    assert all(e.get("symbol") != "ORPHAN" for e in reloaded_entries)
    assert canonical_ledger_sha256(reloaded_entries) == res1.state.evolution.ledger_sha256

    # Verify reconciliation detects count/hash mismatch and lists concrete call_ids
    rec_bad = reconcile_state_and_ledger(res1.state, mutated_ledger_payload)
    assert rec_bad["matched"] is False
    assert "2026-12-04:setup_long:ORPHAN" in rec_bad["graded_call_ids"]
    assert any("mismatch" in issue for issue in rec_bad["issues"])


def test_p1_validation_failure_does_not_persist_orphan_ledger_entries(tmp_path: Path) -> None:
    """If final StateResponse validation fails, evolution_ledger.json must NOT be written beforehand."""
    now_utc = datetime(2026, 12, 3, 22, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)
    state_path = tmp_path / "state.json"

    with patch("src.research.StateResponse.model_validate", side_effect=ValueError("forced final validation failure")):
        with pytest.raises(ValueError, match="forced final validation failure"):
            asyncio.run(run_research_cycle(bundle, state_path=state_path, persist=True, use_llm=False))

    assert not state_path.exists()
    assert not (tmp_path / "evolution_ledger.json").exists()
    assert not (tmp_path / "current_batch.json").exists()


def test_auditor_preserves_unverified_calendar_url_and_separates_causal_grounding() -> None:
    """Non-FOMC calendar events must NOT be rewritten to FOMC; structural pass & causal grounding are separated."""
    now_utc = datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)
    dec = evaluate_governance_window(now_utc, has_prev_state=False)
    base_state = draft_to_state_response(build_deterministic_draft(bundle, None, dec), bundle, dec)

    custom_cal = [
        CalendarEvent(
            day="2026-12-10",
            time="13:30 UTC+8",
            title="台积电月度营收更新",
            tag="半导体催化",
            tone="ochre",
            desc="关注 AI 先进封装月度营收增速",
            source_url="https://investor.tsmc.com/english/monthly-revenue",
        ),
        CalendarEvent(
            day="2026-12-11",
            time="21:30 UTC+8",
            title="美国 CPI 通胀数据公布",
            tag="宏观通胀",
            tone="terra",
            desc="核验核心通胀环比回落节奏",
            source_url="https://unlisted-calendar.example/cpi",
        ),
    ]
    st_in = base_state.model_copy(
        update={
            "calendar": custom_cal,
            "meta": base_state.meta.model_copy(update={"headline": "韩国KOSPI大涨拉翻纳指期货，算力链共振"}),
        }
    )
    repaired, report = audit_and_repair_state(st_in, bundle)
    assert report.passed is True
    # 1. TSMC event keeps its original URL (NOT FOMC!) and records unverified_preserved status
    ev_tsmc = repaired.calendar[0]
    assert ev_tsmc.source_url == "https://investor.tsmc.com/english/monthly-revenue"
    assert "fomccalendars" not in ev_tsmc.source_url
    assert ev_tsmc.url_audit_status == "unverified_preserved"
    # 2. CPI event maps to BLS (NOT FOMC!)
    ev_cpi = repaired.calendar[1]
    assert "bls.gov" in ev_cpi.source_url
    assert ev_cpi.url_audit_status == "matched_official"
    # 3. Structural audit vs causal evidence separated; unverified strong causal verb softened
    assert "6维自审 6/6 通过(仅结构合规)" in repaired.meta.self_review
    assert "因果证据:" in repaired.meta.self_review
    assert "拉翻" not in repaired.meta.headline
    assert "因果待证" in repaired.meta.headline


def test_walkforward_emits_next_open_executable_return_and_separate_sample_counts() -> None:
    """Walk-forward records both bar-t close drift and bar t+1 open executable return, with live/replay counts split."""
    spec_nvda = SymbolSpec("NVDA", "英伟达", "equity_ai", "US")
    spec_spy = SymbolSpec("SPY", "SPY", "index_etf", "US")
    dates = [f"2026-10-{d:02d}" for d in range(1, 31)] + [f"2026-11-{d:02d}" for d in range(1, 21)]
    # Smooth uptrend so leader_momentum triggers cleanly
    closes = [100.0 + i * 1.5 for i in range(len(dates))]
    opens = [c - 0.5 for c in closes]
    highs = [c + 1.0 for c in closes]
    lows = [c - 1.0 for c in closes]
    vols = [2_000_000.0] * len(dates)
    spy_closes = [500.0 + i * 0.2 for i in range(len(dates))]
    spy_opens = [c - 0.1 for c in spy_closes]

    as_of = datetime(2026, 11, 22, 22, 0, tzinfo=timezone.utc)
    mkt = _make_market(
        {
            "NVDA": SymbolSeries(
                spec=spec_nvda,
                dates=dates,
                opens=opens,
                highs=highs,
                lows=lows,
                closes=closes,
                volumes=vols,
                quote=QuoteItem(sym="NVDA", name="英伟达", price=closes[-1], tsUtc="2026-11-20T21:00:00Z"),
            ),
            "SPY": SymbolSeries(
                spec=spec_spy,
                dates=dates,
                opens=spy_opens,
                closes=spy_closes,
                quote=QuoteItem(sym="SPY", name="SPY", price=spy_closes[-1], tsUtc="2026-11-20T21:00:00Z"),
            ),
        },
        now_utc=as_of,
    )
    replay = _run_causal_walkforward_replay(mkt, window_days=20, horizon=3)
    assert len(replay) >= 1
    assert all(r.get("next_open_return_pct") is not None for r in replay)
    summary, _ = _compute_calibrations_and_summary(now_utc=as_of, live_entries=[], replay_entries=replay)
    assert summary.replay_backtest_stats is not None
    assert summary.replay_backtest_stats.next_open_samples >= 1
    assert summary.replay_backtest_stats.avg_next_open_return_pct is not None
    assert "次日开盘可执行入场均值" in summary.replay_execution_note
    lm = next(c for c in summary.calibrations if c.key == "leader_momentum")
    assert lm.live_samples == 0
    assert lm.replay_samples == lm.samples and lm.replay_samples >= 1


def test_per_symbol_quote_freshness_detects_stale_dec2_quote_on_dec5() -> None:
    """Reproduced finding: batch fetched Dec 5 (Sat) but a quote's tsUtc is still Dec 2 -> must be marked stale."""
    now_utc = datetime(2026, 12, 5, 9, 21, 9, tzinfo=timezone.utc)  # 2026-12-05 17:21:09 UTC+8 (Sat)
    q_fresh = QuoteItem(sym="NVDA", name="英伟达", price=140.0, tsUtc="2026-12-04T21:00:00Z")
    q_stale = QuoteItem(sym="AAPL", name="苹果", price=230.0, tsUtc="2026-12-02T21:00:00Z")

    ok_f, _, _ = classify_quote_freshness(q_fresh, now_utc=now_utc, market_session="OFF_HOURS")
    ok_s, _, reason_s = classify_quote_freshness(q_stale, now_utc=now_utc, market_session="OFF_HOURS")
    assert ok_f is True
    assert ok_s is False
    assert "滞后" in reason_s

    live = LiveResponse(
        updatedAt="2026/12/05 17:21:09 UTC+8",
        updatedAtEt="12-05 04:21 ET",
        marketSession="OFF_HOURS",
        count=2,
        quotes=[q_fresh, q_stale],
    )
    annotated = annotate_live_quote_freshness(live, now_utc)
    assert annotated.staleCount == 1
    by_sym = {q.sym: q for q in annotated.quotes}
    assert by_sym["NVDA"].isStale is False
    assert by_sym["AAPL"].isStale is True
    assert by_sym["AAPL"].fetchedAtUtc == "2026-12-05T09:21:09Z"
    assert by_sym["AAPL"].tsUtc == "2026-12-02T21:00:00Z"


def test_deploy_hardening_non_root_locked_deps_and_rollback_hooks() -> None:
    """Verify systemd uses non-root least-privilege user, deps are locked, and update script supports rollback."""
    service_txt = (PROJECT_ROOT / "deploy" / "stock-trading-desk.service").read_text(encoding="utf-8")
    assert "User=root" not in service_txt
    assert "User=stockdesk" in service_txt
    assert "ProtectSystem=strict" in service_txt
    assert "ReadWritePaths=/opt/stock-trading-desk/data" in service_txt

    update_txt = (PROJECT_ROOT / "deploy" / "update_vps.sh").read_text(encoding="utf-8")
    assert "DESK_COMMIT" in update_txt
    assert "requirements.lock.txt" in update_txt
    assert "/api/state" in update_txt
    assert "自动回滚" in update_txt

    # Compile every inline `python -c '...'` snippet in update_vps.sh to catch syntax/escaping bugs pre-deploy.
    import re as _re

    inline_blocks = _re.findall(r'-c \'\n(.*?)\n\'', update_txt, flags=_re.S)
    assert len(inline_blocks) >= 2
    for idx, block in enumerate(inline_blocks):
        compile(block, f"update_vps.sh:inline_{idx}", "exec")

    lock_path = PROJECT_ROOT / "requirements.lock.txt"
    assert lock_path.is_file()
    pinned = [ln for ln in lock_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    assert len(pinned) >= 20
    assert all("==" in ln for ln in pinned)
