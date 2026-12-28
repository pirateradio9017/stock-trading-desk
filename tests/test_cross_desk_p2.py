"""Commit boundaries, event attribution and optional bidirectional sibling contract."""
import asyncio
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import scheduler as sched, storage
from src.research import load_scout_us_bridge


def sibling_bridge():
    path = Path(__file__).resolve().parents[2] / "stock-scout-desk/backend/trading_desk_bridge.py"
    if not path.is_file():
        pytest.skip("sibling desk not checked out")
    spec = importlib.util.spec_from_file_location("sibling_bridge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def commit(root, key, value):
    storage.commit_research_batch(
        root, batch_id=key, rules_version="1", ledger_sha256="test",
        state_payload={"build_meta": {"data_batch_id": key}, "value": value},
        ledger_payload={"entries": [], "value": value},
    )


@pytest.mark.parametrize("stage", range(1, 7))
def test_atomic_pair_at_each_interruption(stage, tmp_path, monkeypatch):
    commit(tmp_path, "old", 1)
    write = storage.atomic_write_text
    calls = []

    def inject(path, text):
        calls.append(path)
        if len(calls) == stage:
            raise OSError("interrupted commit")
        write(path, text)

    monkeypatch.setattr(storage, "atomic_write_text", inject)
    with pytest.raises(OSError):
        commit(tmp_path, "new", 2)
    expected = 2 if stage > 4 else 1
    for kind, filename in [("state", "state.json"), ("ledger", "evolution_ledger.json")]:
        path = storage.resolve_committed_artifact_path(tmp_path / filename, kind)
        assert json.loads(path.read_bytes())["value"] == expected
    assert sibling_bridge()._committed_state(tmp_path)[0]["value"] == expected


def test_same_batch_revision_is_immutable_and_broken_pointer_never_reads_mirror(tmp_path):
    commit(tmp_path, "same", 1)
    first = storage.resolve_committed_artifact_path(tmp_path / "state.json", "state")
    commit(tmp_path, "same", 2)
    assert json.loads(first.read_bytes())["value"] == 1
    assert json.loads(storage.resolve_committed_artifact_path(tmp_path / "state.json", "state").read_bytes())["value"] == 2
    bridge = sibling_bridge()
    assert bridge._committed_state(tmp_path)[0]["value"] == 2
    (tmp_path / "current_batch.json").write_text("{}", encoding="utf8")
    with pytest.raises(storage.InvalidBatchError):
        storage.resolve_committed_artifact_path(tmp_path / "state.json", "state")
    assert bridge.load_trading_desk_brief(data_dir=tmp_path)["freshness_tier"] == "BATCH_MISMATCH"


@pytest.mark.parametrize("veto", [{"veto": {"blacklist_veto": True}}, {"action_state": "STOP_BREACHED"},
                                   {"trade_plan": {"price": 95, "stop_loss": 95}}, {"hard_veto": True}])
def test_reverse_bridge_duplicate_veto_and_generation(veto, monkeypatch, tmp_path):
    bridge = sibling_bridge()
    now = datetime.now(timezone.utc).replace(microsecond=0)
    path = tmp_path / "out.json"
    monkeypatch.setenv("DESK_SCOUT_BRIDGE_PATH", str(path))
    monkeypatch.setenv("SCOUT_US_BRIDGE_OUT_PATH", str(path))
    pick = dict(symbol="TEST", conviction_tier="A", action="BUY_NOW", trade_plan=dict(price=101, stop_loss=95))
    snap = dict(market="US", generated_at=now.isoformat(), top_picks=[pick])
    assert bridge.export_scout_us_bridge(snap) == path
    rows = load_scout_us_bridge(now_utc=now)
    assert rows[0]["observation_only"] and rows[0]["alloc_pct"] == 0
    previous = path.read_bytes()
    for invalid in ("", "bad-date", "2026-02-30 12:00:00 UTC+8"):
        assert bridge.export_scout_us_bridge(dict(snap, generated_at=invalid)) is None
        assert path.read_bytes() == previous
    assert bridge.export_scout_us_bridge(dict(snap, tech_top_picks=[{**pick, **veto}])) == path
    assert not json.loads(path.read_bytes())["picks"]
    for bad in (dict(generated_at="bad", picks=[pick]),
                dict(generated_at=now.isoformat(), picks=[pick, {**pick, **veto}])):
        path.write_text(json.dumps(bad), encoding="utf8")
        assert load_scout_us_bridge(now_utc=now) == []


def test_lock_contention_and_failed_open(tmp_path, monkeypatch):
    monkeypatch.setenv("STOCK_VPS_DEPLOY_LOCK", str(tmp_path / "missing"))
    with pytest.raises(OSError), storage.cross_desk_heavy_scan_lock(tmp_path / "scan"):
        pytest.fail("scan entered without deployment lock")
    monkeypatch.delenv("STOCK_VPS_DEPLOY_LOCK")
    with storage.cross_desk_heavy_scan_lock(tmp_path / "scan"):
        with pytest.raises(TimeoutError), storage.cross_desk_heavy_scan_lock(tmp_path / "scan", timeout_sec=.02):
            pytest.fail("overlap")


@pytest.mark.parametrize("success", [True, False])
def test_wire_receipt_tracks_exact_dispatched_ids(success):
    now = datetime(2026, 12, 4, 13, 56, tzinfo=timezone.utc)
    item = SimpleNamespace(event_id="one", title="美国非农就业人口变动", summary="实值",
                           pubDate="2026-12-04 21:55 UTC+8", importance=3, tag="宏观利率")
    news = SimpleNamespace(items=[item])

    async def run(*args, **kwargs):
        assert desk.status.breaking_receipts == {"one": "running"}
        news.items.insert(0, SimpleNamespace(**{**vars(item), "event_id": "two"}))
        if not success:
            raise RuntimeError("failed")
        return {}

    desk = sched.DeskScheduler(config=sched.SchedulerConfig(), refresh_live_cb=run, refresh_news_cb=run,
                               load_state_cb=lambda: None, run_research_cb=run, load_news_cb=lambda: news)
    ids, _ = sched._detect_breaking_wire_trigger(news, None, desk.status, now)
    assert ids == ("one",)
    desk.status.last_started_at = now
    desk._observe_breaking(sched.ResearchScheduleDecision(False, "wait"), news, None, now)
    assert desk.status.breaking_receipts == {"one": "cooldown"}
    decision = sched.ResearchScheduleDecision(True, "breaking_wire_trigger", breaking_ids=ids)
    desk._observe_breaking(decision, news, None, now)
    assert desk.status.breaking_receipts == {"one": "queued"}
    assert asyncio.run(desk.execute_research_once(reason=decision.reason, breaking_ids=ids)) is success
    assert desk.status.handled_breaking_ids == (["one"] if success else [])
    assert desk.snapshot_telemetry()["breakingReceipts"] == {"one": "completed" if success else "failed"}


def test_internal_typeerror_is_not_redispatched():
    calls = []

    async def callback(*args, **kwargs):
        calls.append(kwargs)
        raise TypeError("inside research")

    desk = sched.DeskScheduler(config=sched.SchedulerConfig(), refresh_live_cb=callback, refresh_news_cb=callback,
                               load_state_cb=lambda: None, run_research_cb=callback)
    assert not asyncio.run(desk.execute_research_once(reason="wire", breaking_ids=("x",)))
    assert len(calls) == 1 and desk.status.breaking_receipts == {"x": "failed"}


def test_overnight_disk_refresh_and_transition(monkeypatch):
    from src.config import is_overnight_capture_window

    now = datetime(2026, 12, 28, 8, 54, tzinfo=timezone.utc)
    assert is_overnight_capture_window(now)
    assert not is_overnight_capture_window(now.replace(minute=55))
    monkeypatch.setattr(sched, "get_market_session", lambda dt: "NIGHT_SESSION")
    writes = []

    async def refresh(persist):
        writes.append(persist)

    async def stop(_delay):
        return len(writes) >= 2

    desk = sched.DeskScheduler(config=sched.SchedulerConfig(live_persist_sec=30, live_night_sec=60),
                               refresh_live_cb=refresh, refresh_news_cb=refresh, load_state_cb=lambda: None,
                               run_research_cb=refresh)
    monkeypatch.setattr(desk, "_sleep_or_stop", stop)
    asyncio.run(desk._live_loop())
    assert writes == [True, True]
    assert desk._live_sleep_seconds(now) <= 12
