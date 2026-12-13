"""Regression tests for v5.0 Deep Cross-Desk Audit optimizations on Stock Trading Desk."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from src.models.schemas import MainlineItem, MetaInfo, ReferenceRiskGuide, ResearchSetup, SetupValuation
from src.research import _sync_stance_with_setups, load_scout_us_bridge
from src.research.setups import _allocate_portfolio_positions, _infer_mainline_for_symbol


def _make_ml(ml_id: str, title: str, anchor: str, stocks: str, *, tone: str = "sage", score: int = 72) -> MainlineItem:
    return MainlineItem(
        id=ml_id,  # type: ignore[arg-type]
        title=title,
        action="持有观察",
        action_tone=tone,  # type: ignore[arg-type]
        first_seen="2026-12-09",
        score=score,
        status="ok",
        chain="步骤一 | 步骤二 | 步骤三",
        stocks=stocks,
        anchor_sym=anchor,
        accel=110.0,
        flip=90.0,
        ruler_status="anchored",
        spark=[100.0] * 11,
        plain="测试主线",
        summary="测试摘要",
        watch_points="测试节点",
        source_url="https://finance.yahoo.com/quote/SPY",
    )


def _make_setup(sym: str, ml: str, *, tier: str = "A", score: int = 78, cat: str = "leader") -> ResearchSetup:
    return ResearchSetup(
        symbol=sym,
        name=sym,
        mainline=ml,
        mainline_binding_status="UNBOUND_STANDALONE" if ml == "INDEPENDENT" else "BOUND",
        mainline_title=ml,
        category=cat,  # type: ignore[arg-type]
        category_label="右侧主升",
        summary="测试",
        valuation=SetupValuation(forward_pe=20.0, note="ok"),
        last_price=100.0,
        invalidation_price=95.0,
        target_price=115.0,
        reward_risk=3.0,
        source_url="https://finance.yahoo.com/quote/SPY/history/",
        evidence_status="available",
        scenario_note="ok",
        risk_guide=ReferenceRiskGuide(
            eligible=True,
            effective_risk_pct=0.45,
            risk_cap_notional_pct=15.0,
            suggested_notional_pct=15.0,
            allocated_notional_pct=0.0,
            stop_distance_pct=3.0,
            implied_risk_pct=0.0,
            net_reward_risk=2.8,
            est_cost_bps=20.0,
            note="参考仓位上限 15.0%",
        ),
        conviction_score=score,
        conviction_tier=tier,  # type: ignore[arg-type]
        conviction_label="A级",
        position_pct=0.0,
        position_label="观察 (0%)",
        position_tone="slate",
    )


def test_v5_worker_package_json_enables_node_esm() -> None:
    pkg = Path(__file__).resolve().parent.parent / "worker" / "package.json"
    assert pkg.is_file()
    data = json.loads(pkg.read_text(encoding="utf-8"))
    assert data.get("type") == "module"


def test_v5_scout_bridge_prefers_event_timestamp_over_fresh_file_mtime(tmp_path: Path, monkeypatch: object) -> None:
    bridge_file = tmp_path / "scout_us_bridge.json"
    # Payload generated 30 hours ago, even though file was just touched on disk now!
    bridge_file.write_text(
        json.dumps(
            {
                "generated_at": "2026-12-08T22:00:00Z",
                "source": "stock-scout-desk",
                "market_date": "2026-12-08",
                "picks": [{"symbol": "ANET", "role_label": "筛选台·主升", "conviction_tier": "A", "conviction_score": 82}],
            }
        ),
        encoding="utf-8",
    )
    now_utc = datetime(2026, 12, 10, 5, 0, tzinfo=timezone.utc)
    os.utime(bridge_file, (now_utc.timestamp(), now_utc.timestamp()))
    monkeypatch.setenv("DESK_SCOUT_BRIDGE_PATH", str(bridge_file))  # type: ignore[attr-defined]
    assert load_scout_us_bridge(max_age_hours=18.0, now_utc=now_utc) == []

    # Fresh event timestamp within 18h is accepted; >5m future skew is rejected
    bridge_file.write_text(
        json.dumps(
            {
                "generated_at": "2026-12-10T04:15:00Z",
                "source": "stock-scout-desk",
                "market_date": "2026-12-09",
                "picks": [{"symbol": "ANET", "role_label": "筛选台·主升", "conviction_tier": "A", "conviction_score": 82}],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_scout_us_bridge(max_age_hours=18.0, now_utc=now_utc)
    assert [x["symbol"] for x in loaded] == ["ANET"]

    bridge_file.write_text(
        json.dumps(
            {
                "generated_at": "2026-12-10T05:30:00Z",
                "source": "stock-scout-desk",
                "market_date": "2026-12-10",
                "picks": [{"symbol": "ANET", "role_label": "筛选台·主升"}],
            }
        ),
        encoding="utf-8",
    )
    assert load_scout_us_bridge(max_age_hours=18.0, now_utc=now_utc) == []


def test_v5_aapl_equity_tech_does_not_leak_into_bearish_cloud_saas_mainline() -> None:
    mls = [
        _make_ml("M1", "定制ASIC算力与硬核半导体供应链", "AVGO", "AVGO:博通, MRVL:迈威尔"),
        _make_ml("M5", "云软件与AI应用贴现率承压", "ADBE", "ADBE:Adobe, CRM:Salesforce, NOW:ServiceNow", tone="terra", score=30),
    ]
    ownership = {"AVGO": "M1", "ADBE": "M5"}
    # AAPL (equity_tech) must NOT bind to M5 cloud software when no mega-cap platform mainline is active
    assert _infer_mainline_for_symbol("AAPL", "equity_tech", mls, ownership) == "INDEPENDENT"
    # Pure SaaS (APP / DDOG, equity_software) still binds to M5 software
    assert _infer_mainline_for_symbol("APP", "equity_software", mls, ownership) == "M5"


def test_v5_bearish_terra_mainline_caps_contrarian_weight_and_blocks_roster_b_tier() -> None:
    s_m1 = _make_setup("ANET", "M1", tier="A", score=80)
    s_m5_dip = _make_setup("APP", "M5", tier="A", score=77, cat="dip")
    s_m5_roster = _make_setup("NOW", "M5", tier="B", score=65, cat="leader")
    sized = _allocate_portfolio_positions(
        [s_m1, s_m5_dip, s_m5_roster],
        macro_budget_pct=60,
        target_portfolio_pct=30,
        bearish_terra_mainlines={"M5"},
        bearish_terra_rosters={"ADBE", "CRM", "NOW"},
    )
    by_sym = {s.symbol: s for s in sized}
    assert by_sym["NOW"].position_pct == 0.0
    assert by_sym["APP"].position_pct <= 4.0
    assert by_sym["ANET"].position_pct >= 10.0


def test_v5_stance_reconciles_narrative_conflict_against_real_setup_weights() -> None:
    meta = MetaInfo(
        updated_at="12-09 23:23 ET",
        updated_at_short="12-09 23:23 ET",
        badge="23H夜盘",
        headline="测试导语",
        plain_guide="测试读盘",
        next_gate="12-10 08:30 ET CPI",
        regime="震荡分化",
        stance="39% 仓位 · 夜盘薄量不追高·守BBI等CPI·M1/M2为进攻底仓、M5为减持对象",
        vix_note="ok",
        tnx_note="ok",
        btc_note="ok",
        self_review="ok",
        market_brief="1) 测试一\n2) 测试二",
    )
    setups = [
        _make_setup("LMT", "INDEPENDENT").model_copy(update={"position_pct": 9.0}),
        _make_setup("GLD", "M3").model_copy(update={"position_pct": 12.0}),
        _make_setup("ANET", "M1").model_copy(update={"position_pct": 14.0}),
        _make_setup("APP", "M5").model_copy(update={"position_pct": 4.0}),
    ]
    synced = _sync_stance_with_setups(meta, setups, engine_mode="deepseek", portfolio_pct=39)
    assert synced.stance.startswith("当前配置 39%（")
    assert "M1/M2为进攻底仓" not in synced.stance
    assert "ANET 14%" in synced.stance
    assert "M1(14%)" in synced.stance
    assert "M2暂0%观望" in synced.stance or "M2" in synced.stance
