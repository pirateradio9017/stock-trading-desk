from copy import deepcopy
import json

import pytest

from src.equity_plans import project_state, read_feed


def example():
    native = {"symbol": "APP", "conviction_score": 75, "conviction_tier": "A",
              "entry_zone": "回踩承接 $479.91–$483.52", "invalidation_price": 455.21, "target_price": 583.51,
              "position_pct": 3, "risk_guide": {"eligible": True}, "catalyst_note": "旧计划 $483.52"}
    p = {"symbol": "APP", "tier": "C", "score": 58, "id": "batch1", "source": "tech_pullback_watch",
         "ceiling_pct": 0, "pillars": {"trend_alpha": 20}, "levels": {"ideal_buy_low": 476.28,
         "ideal_buy_high": 486.98, "stop_loss": 434.26, "breakout_trigger": 510.70,
         "chase_limit": 532.92, "target_1": 509.68, "target_2": 533.03}}
    return ({"setups": [native], "serverSyncedAt": "batch"},
            {"schema": 1, "at": 20, "desk_at": "batch", "plans": {"APP": p}})


def test_only_existing_tickers_and_single_zone(tmp_path, monkeypatch):
    native, feed = example()
    feed["plans"]["EXTRA"] = {"symbol": "EXTRA"}
    monkeypatch.setenv("DESK_SCOUT_BRIDGE_PATH", str(tmp_path / "scout_us_bridge.json"))
    path = tmp_path / "us_equity_plans.json"
    path.write_text(json.dumps(feed), encoding="utf8")
    actual = project_state(deepcopy(native), read_feed(), now=30)
    row, = actual["setups"]
    assert row["conviction_score"] == 58 and row["conviction_tier"] == "C" and row["position_pct"] == 0
    assert row["entry_zone"] == "$476.28–$486.98" and row["invalidation_price"] == 434.26
    assert row["target_price"] == 509.68 and row["target_2"] == 533.03
    assert row["breakout_trigger"] == 510.70 and row["chase_limit"] == 532.92
    assert "$483.52" not in str(row) and not row["risk_guide"]["eligible"]
    feed["plans"]["APP"]["id"] = "batch2"
    assert project_state(native, feed, now=30)["plan_revision"] != actual["plan_revision"]
    path.write_text("{", encoding="utf8")
    assert read_feed() == {}


@pytest.mark.parametrize("fault", ["expired", "future", "mismatch", "missing", "wrong_sym", "invalid"])
def test_no_entry_during_sync_fault(fault):
    native, feed = example()
    if fault == "expired":
        feed["at"] = 0
    if fault == "future":
        feed["at"] = 200
    if fault == "mismatch":
        feed["desk_at"] = "next"
    if fault == "missing":
        feed["plans"].clear()
    if fault == "wrong_sym":
        feed["plans"]["APP"]["symbol"] = "ZZZZ"
    if fault == "invalid":
        feed["plans"]["APP"]["levels"]["stop_loss"] = float("nan")
    row = project_state(native, feed, now=80)["setups"][0]
    assert row["execution_status"] == "QUOTE_PENDING" and row["position_pct"] == 0
    assert row["conviction_score"] is None and row["invalidation_price"] is None
    assert row["target_price"] is None and not row["risk_guide"]["eligible"]
    assert row["entry_zone"] == "" and row["reward_risk"] is None


def test_reference_limit_cannot_increase_portfolio():
    native, feed = example()
    p = feed["plans"]["APP"]
    p.update(tier="A", score=81, ceiling_pct=15)
    for limit in (0, 3):
        native["setups"][0]["position_pct"] = limit
        r = project_state(deepcopy(native), feed, now=30)["setups"][0]
        assert r["position_pct"] == limit

def test_review_clock_cannot_be_renewed_by_republishing():
    native, feed = example()
    p = feed["plans"]["APP"]
    p.update(tier="A", score=81, source="top_picks", ceiling_pct=5,
             entry=dict(status="READY", checked_at=10, valid_until=100, kind="BUY_NOW"))
    ready = project_state(deepcopy(native), feed, now=30)
    assert ready["setups"][0]["position_pct"] == 3
    assert ready["setups"][0]["entry_until"] == 95
    feed["at"] = 98
    assert project_state(deepcopy(native), feed, now=99)["setups"][0]["position_pct"] == 3
    expired = project_state(deepcopy(native), feed, now=100)
    row = expired["setups"][0]
    assert row["position_pct"] == row["shared_plan"]["ceiling_pct"] == 0
    assert row["entry_zone"] == "$476.28–$486.98" and row["shared_plan"]["entry"]["status"] == "PENDING"
    assert p["entry"]["status"] == "READY"
    assert expired["plan_revision"] != ready["plan_revision"]
    for change in (dict(status="WAIT"), dict(status="BLOCKED"), dict(kind="NO_BUY"),
                   dict(checked_at=101), dict(valid_until=101), dict(valid_until="bad")):
        original = p["entry"]
        p["entry"] = dict(original, **change)
        blocked = project_state(deepcopy(native), feed, now=99)
        assert blocked["setups"][0]["position_pct"] == 0
        assert not blocked["setups"][0]["risk_guide"]["eligible"]
        p["entry"] = original
