"""Read the colocated plan publisher, never mutate the research state or its audit history."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time

DEFAULT_FEED = Path("/opt/stock-scout-desk/data/us_equity_plans.json")
LEVELS = ("ideal_buy_low", "ideal_buy_high", "stop_loss", "target_1", "target_2",
          "breakout_trigger", "chase_limit")


def read_feed():
    path = Path(os.environ.get("DESK_SCOUT_BRIDGE_PATH") or os.environ.get("SCOUT_US_BRIDGE_PATH")
                or DEFAULT_FEED).with_name(DEFAULT_FEED.name)
    try:
        packet = json.loads(path.read_text(encoding="utf8"))
        if isinstance(packet, dict) and packet.get("schema") == 1 and isinstance(packet.get("plans"), dict):
            return packet
    except (ValueError, OSError):
        pass
    # Only standalone development instances without the colocated data directory use native plans.
    return {} if path.parent.is_dir() else None


def valid_plan(p, symbol):
    if (not isinstance(p, dict) or p.get("symbol") != symbol or not p.get("id")
            or p.get("tier") not in ("A", "B", "C", "D") or type(p.get("score")) is not int
            or not 0 <= p["score"] <= 100 or not isinstance(p.get("levels"), dict)
            or not isinstance(p.get("pillars"), dict)):
        return False
    return all(v is None or (type(v) in (float, int) and math.isfinite(v) and v >= 0)
               for v in [p.get("ceiling_pct"), *(p["levels"].get(k) for k in LEVELS)])


def _money(v):
    return f"${v:.2f}" if v else "—"


def project_state(data, feed, now=None):
    """Overlay only existing public setups. Do not import the Scout universe, sizing or account inputs."""
    now = time.time() if now is None else now
    stamp = feed.get("at")
    fresh = (type(stamp) is int and -5 <= now - stamp <= 75
             and feed.get("desk_at") == data.get("serverSyncedAt"))
    ids = []
    for row in data.get("setups") or []:
        sym = row["symbol"]
        p = (feed.get("plans") or {}).get(sym)
        if not fresh or not valid_plan(p, sym):
            ids.append([sym, "pending"])
            row.update(plan_pending=True, position_pct=0, position_label="计划待核验 (0%)",
                       execution_status="QUOTE_PENDING", position_tone="ochre",
                       action_plan="等待双台同步", catalyst_note="等待双台同步",
                       entry_zone="", extended_price_risk_preview=None, shared_plan=None,
                       conviction_score=None, conviction_tier=None, raw_conviction_score=None,
                       pillars=None, cap_reasons=[], conviction_label="计划待核验",
                       target_price=None, target_2=None, invalidation_price=None, breakout_trigger=None,
                       chase_limit=None, reward_risk=None, scenario_note="", summary="等待双台同步")
            if row.get("risk_guide"):
                row["risk_guide"].update(eligible=False, allocated_notional_pct=0, suggested_notional_pct=0,
                                         net_reward_risk=None, note="等待双台同步")
            continue
        entry = p.get("entry")
        deadline = None
        if "entry" in p:
            entry = entry if isinstance(entry, dict) else {}
            start, end = entry.get("checked_at"), entry.get("valid_until")
            valid = (type(start) in (int, float) and type(end) in (int, float)
                     and start <= stamp + 1 and start <= now < end <= start + 90)
            deadline = min(end, stamp + 75) if valid else 0
        ids.append([sym, p["id"], p.get("ceiling_pct"), entry, deadline])
        lv = p["levels"]
        low, high, stop, first, second, trigger, limit = [lv.get(k) for k in LEVELS]
        zone = f"{_money(low)}–{_money(high)}" if low and high else ""
        cap = min(row.get("position_pct") or 0, p.get("ceiling_pct") or 0)
        if (not (low and high and stop and first and stop < low <= high < first)
                or p["tier"] not in ("A", "B") or p.get("veto")
                or (row.get("risk_guide") or {}).get("eligible") is False):
            cap = 0
        if deadline is not None:
            row["entry_until"] = deadline
            if (not deadline or entry.get("status") != "READY"
                    or entry.get("kind") not in ("BUY_NOW", "BUY_BREAKOUT")
                    or row.get("execution_status") in ("VETO_AVOID", "STOP_BREACHED", "STOP_BREACHED_INVALIDATED")
                    or row.get("category") == "avoid" or row.get("observation_only")
                    or (row.get("technicals") or {}).get("ice_veto")):
                cap = 0
                p = dict(p, ceiling_pct=0)
                if not deadline and entry.get("status") != "BLOCKED":
                    p["entry"] = dict(status="PENDING", valid_until=0, reason="盘中复核待更新")
        raw = p.get("raw_score")
        caps = ["统一计划风控限制"] if raw is not None and raw > p["score"] else []
        title = "统一计划" if cap else "统一计划 · 仅观察"
        summary = " · ".join(filter(None, (
            f"突破 {_money(trigger)}" if trigger else "",
            f"追高红线 {_money(limit)}" if limit else "",
            f"T2 {_money(second)}" if second else "",
        )))
        native = p.get("source") == "desk"
        if native:
            summary = row.get("action_plan") or "等待结构确认"
        row.update(shared_plan=p, conviction_tier=p["tier"], conviction_score=p["score"],
                   conviction_label=title, raw_conviction_score=raw, cap_reasons=caps,
                   pillars=p["pillars"] or None, entry_zone=zone or ("等待结构确认" if not native else row.get("entry_zone", "")),
                   invalidation_price=stop, target_price=first, target_2=second,
                   breakout_trigger=trigger, chase_limit=limit, scenario_basis="双台统一计划",
                   position_pct=cap, position_label=f"计划上限 {cap:g}%" if cap else "观察 (0%)",
                   position_tone="sage" if cap else "slate", reward_risk=p.get("rr"),
                   extended_price_risk_preview=None, action_plan=summary, catalyst_note=summary,
                   execution_status="VETO_AVOID" if p.get("veto") else "OBSERVE_IN_ZONE")
        if not native:
            row.update(scenario_note=title, summary=title)
        if p.get("valuation_score") is not None:
            row["valuation_score"] = p["valuation_score"]
        if row.get("risk_guide"):
            row["risk_guide"].update(eligible=bool(cap), allocated_notional_pct=cap,
                                     suggested_notional_pct=cap, net_reward_risk=None, note=title)
    data["plan_revision"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
    return data
