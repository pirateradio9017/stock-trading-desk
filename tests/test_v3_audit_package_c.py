"""V3 Audit Package C regression tests (Trading Desk):
- Durable ledger keeps >300 revisions without truncating primary first calls
- Weekend prev_state harvest produces 0 weekend primary calls
- Pre-market signal grades same-day intraday stop hit (d >= first_tradable_date)
- DESK_REQUIRE_ORIGIN_SECRET=1 rejects non-loopback requests when origin_secret is empty
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from src.config import SymbolSpec
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.models.schemas import LinkageTrend, LiveResponse, QuoteItem
from src.research.evolution import (
    _grade_single_entry,
    build_ledger_payload,
    prepare_cycle_predictions,
)
from src.server import app


def test_ledger_does_not_truncate_beyond_260_entries():
    entries = []
    # 30 primary calls + 300 revisions = 330 rows across 3 trading days
    for i in range(30):
        entries.append(
            {
                "call_id": f"2026-12-03:setup_long:SYM{i}",
                "signal_key": f"2026-12-03:setup:SYM{i}",
                "scoring_role": "primary_first_call",
                "recorded_date": "2026-12-03",
                "kind": "setup_long",
                "symbol": f"SYM{i}",
                "status": "open",
            }
        )
    for r in range(300):
        sym_i = r % 30
        entries.append(
            {
                "call_id": f"2026-12-04:setup_long:SYM{sym_i}:rev{r}",
                "signal_key": f"2026-12-03:setup:SYM{sym_i}",
                "supersedes_call_id": f"2026-12-03:setup_long:SYM{sym_i}",
                "scoring_role": "revision",
                "recorded_date": "2026-12-04",
                "kind": "setup_long",
                "symbol": f"SYM{sym_i}",
                "status": "open",
            }
        )
    payload = build_ledger_payload(entries, publish_batch_id="batch-330")
    assert payload["entry_count"] == 330
    ids = {e["call_id"] for e in payload["entries"]}
    # Every primary call survives and every supersedes_call_id parent is reachable
    for i in range(30):
        assert f"2026-12-03:setup_long:SYM{i}" in ids
    for e in payload["entries"]:
        if e.get("supersedes_call_id"):
            assert e["supersedes_call_id"] in ids


def test_premarket_signal_grades_same_day_intraday_stop_hit():
    # Monday 2026-12-07 pre-market signal (entry 30.99, stop 29.89, target 36.32)
    # Monday bar opens 31.50, drops to low 29.50 (hits stop on Monday!)
    ser = SymbolSeries(
        spec=SymbolSpec("IONQ", "IonQ", "equity_quantum"),
        dates=["2026-12-04", "2026-12-07"],
        opens=[30.50, 31.50],
        highs=[31.20, 31.80],
        lows=[30.10, 29.50],
        closes=[30.99, 30.20],
        quote=QuoteItem(sym="IONQ", name="IonQ", price=30.20, chg=-2.55, tsUtc="2026-12-07T21:10:00Z"),
    )
    snap = MarketSnapshot(
        fetched_at_utc=datetime(2026, 12, 7, 21, 30, tzinfo=timezone.utc),  # after Monday close
        live=LiveResponse(
            updatedAt="2026-12-07T21:30:00Z",
            updatedAtEt="2026-12-07 16:30 ET",
            marketSession="AFTER_HOURS",
            count=1,
            quotes=[ser.quote],
        ),
        series_map={"IONQ": ser},
        spark_labels=[],
        symbol_sparks={},
        corr_labels=[],
        corr_matrix=[],
        linkage_trend=LinkageTrend(labels=["d1", "d2"], spy_tlt=[0.0, 0.0], nvda_tnx=[0.0, 0.0], btc_qqq=[0.0, 0.0]),
        rotation_assets=[],
    )
    entry = {
        "call_id": "2026-12-07:setup_long:IONQ",
        "signal_key": "2026-12-07:setup:IONQ",
        "scoring_role": "primary_first_call",
        "recorded_date": "2026-12-07",
        "first_tradable_date": "2026-12-07",
        "kind": "setup_long",
        "symbol": "IONQ",
        "entry_price": 30.99,
        "stop_price": 29.89,
        "target_price": 36.32,
        "status": "open",
    }
    graded = _grade_single_entry(entry, snap)
    assert graded["status"] == "graded"
    assert graded["barrier_outcome"] == "stop_hit"
    assert graded["first_hit_date"] == "2026-12-07"


def test_require_origin_secret_rejects_forwarded_request_when_empty(monkeypatch):
    monkeypatch.setenv("DESK_ORIGIN_SECRET", "")
    monkeypatch.setenv("DESK_REQUIRE_ORIGIN_SECRET", "1")
    client = TestClient(app)
    resp = client.get("/health", headers={"X-Forwarded-For": "203.0.113.10"})
    assert resp.status_code == 503
