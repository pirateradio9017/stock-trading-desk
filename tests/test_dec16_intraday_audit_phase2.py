"""Regression tests for Dec 16 Intraday Audit Phase 2:
1a. Symmetric 3-day horizon_target_price barrier + recalculate_ledger_entries + reconcile consistency (rules v2.3).
1b. Live sample hard gate (live_samples < 8 caps positive score_adj <= +1 and linearly shrinks negative penalties).
1c. Mainline overlapping continuation trials excluded from live_mainline_stats & live_published_stats denominators.
2.  Slow RRG lag guard & 100% theme_comparison -> CandidateItem (r5, r20, excess5) deterministic sync.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

from src.config import CORR_LABELS, SymbolSpec, is_us_trading_day
from src.ingestion import IngestionBundle
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.ingestion.news_aggregator import AggregatedNews
from src.ingestion.primary_sources import PrimarySignals
from src.models.schemas import (
    AnalyticsData,
    CalendarEvent,
    CandidateItem,
    LinkageStory,
    LinkageTrend,
    LiveResponse,
    MacroDimItem,
    MainlineItem,
    MetaInfo,
    NewsResponse,
    QuantTechnicals,
    QuoteItem,
    ReferenceRiskGuide,
    ResearchSetup,
    SetupValuation,
    StateResponse,
    ThemeComparison,
)
from src.research.auditor import audit_and_repair_state
from src.research.evolution import (
    EVOLUTION_RULES_VERSION,
    _compute_calibrations_and_summary,
    _extract_entries_from_state,
    _grade_single_entry,
    _merge_cycle_calls,
    _run_causal_walkforward_replay,
    build_ledger_payload,
    recalculate_ledger_entries,
    reconcile_state_and_ledger,
)


def _trading_dates(count: int, *, end: date) -> list[str]:
    out: list[str] = []
    cur = end
    while len(out) < count:
        if is_us_trading_day(cur):
            out.append(cur.isoformat())
        cur -= timedelta(days=1)
    out.reverse()
    return out


def _make_snapshot(
    series_map: dict[str, SymbolSeries],
    *,
    now_utc: datetime,
    session: str = "AFTER_HOURS",
) -> MarketSnapshot:
    quotes = [s.quote for s in series_map.values() if s.quote is not None]
    live = LiveResponse(
        updatedAt=now_utc.strftime("%Y-%m-%d %H:%M UTC+8"),
        updatedAtEt="12-16 17:00 ET",
        marketSession=session,  # type: ignore[arg-type]
        count=len(quotes),
        quotes=quotes,
    )
    n_corr = len(CORR_LABELS)
    return MarketSnapshot(
        fetched_at_utc=now_utc,
        live=live,
        series_map=series_map,
        spark_labels=[],
        symbol_sparks={},
        corr_labels=list(CORR_LABELS),
        corr_matrix=[[1.0 if i == j else 0.0 for j in range(n_corr)] for i in range(n_corr)],
        corr_samples=[[20 for _ in range(n_corr)] for _ in range(n_corr)],
        linkage_trend=LinkageTrend(),
        rotation_assets=[],
    )


def _make_minimal_state(
    *,
    setups: list[ResearchSetup] | None = None,
    candidates: list[CandidateItem] | None = None,
    theme_comparison: list[ThemeComparison] | None = None,
    mainlines: list[MainlineItem] | None = None,
) -> StateResponse:
    default_ml = mainlines or [
        MainlineItem(
            id="M1",
            title="芯片设计与计算",
            action="顺势主攻",
            action_tone="sage",
            first_seen="2026-12-10",
            score=82,
            status="稳步走强",
            chain="算力需求维持高景气 | 龙头站稳均线 | 资金回流头部芯片 | 观察量能延续性",
            stocks="NVDA:英伟达, AVGO:博通, TSM:台积电",
            anchor_sym="NVDA",
            accel=115.0,
            flip=95.0,
            spark=[98.0, 99.0, 100.0, 101.0],
            plain="算力主线维持强势结构，等待回踩均线承接。",
            summary="估值与业绩预期匹配度良好。",
            watch_points="关注 $95.00 防守位与 $115.00 突破位。",
            source_url="https://finance.yahoo.com/quote/NVDA/",
        )
    ]
    return StateResponse(
        serverSyncedAt="2026-12-16 22:00 UTC+8",
        meta=MetaInfo(
            updated_at="12-16 17:00 ET",
            updated_at_short="12-16 17:00 ET",
            badge="盘后复盘",
            headline="算力芯片延续强势，高波题材分化回撤",
            plain_guide="主线聚焦芯片龙头，高波落后主题严格防守。",
            next_gate="次日美股开盘 09:30 ET 观察量能承接。",
            regime="中性偏积极",
            stance="模型参考轻仓聚焦主线龙头，其余保持观察。",
            market_brief="1) 芯片主线维持强势；2) 高波题材回撤分化；3) 关注次日开盘承接。",
        ),
        mainlines=default_ml,
        candidates=candidates or [],
        linkage=[
            LinkageStory(
                pair="SPY / TLT",
                corr="20D相关 -0.20",
                tone="sage",
                why="股债维持负相关避险。",
                signal="债市保持平稳。",
            )
        ],
        macro=[
            MacroDimItem(
                chain_id="rate",
                title="利率与联储",
                state="平稳",
                wind="中性",
                score=60,
                feature="10Y美债窄幅震荡",
                concern="警惕通胀反复",
                plain="利率环境对成长股估值压力可控。",
                m1_label="10Y",
                m1_val="4.20%",
                m1_date="2026-12-16",
                m1_sub="持平",
                m2_label="2Y",
                m2_val="4.10%",
                m2_date="2026-12-16",
                m2_sub="持平",
                source_url="https://fred.stlouisfed.org/",
            ),
            MacroDimItem(
                chain_id="credit",
                title="信用利差",
                state="宽松",
                wind="顺风",
                score=68,
                feature="高收益债稳定",
                concern="观察利差走阔",
                plain="企业融资压力暂未升温。",
                m1_label="HY",
                m1_val="3.10%",
                m1_date="2026-12-16",
                m1_sub="平稳",
                m2_label="HYG/LQD",
                m2_val="0.72",
                m2_date="2026-12-16",
                m2_sub="稳健",
                source_url="https://fred.stlouisfed.org/",
            ),
            MacroDimItem(
                chain_id="sentiment",
                title="风险偏好",
                state="中性",
                wind="中性",
                score=58,
                feature="VIX受控",
                concern="防高位回撤",
                plain="恐慌情绪温和。",
                m1_label="VIX",
                m1_val="16.5",
                m1_date="2026-12-16",
                m1_sub="温和",
                m2_label="BTC",
                m2_val="95000",
                m2_date="2026-12-16",
                m2_sub="平稳",
                source_url="https://fred.stlouisfed.org/",
            ),
            MacroDimItem(
                chain_id="compute",
                title="算力资本开支",
                state="扩张",
                wind="顺风",
                score=78,
                feature="云厂投入稳健",
                concern="关注资本回报",
                plain="AI 硬件订单景气延续。",
                m1_label="SOXX",
                m1_val="240",
                m1_date="2026-12-16",
                m1_sub="走强",
                m2_label="NVDA",
                m2_val="100",
                m2_date="2026-12-16",
                m2_sub="站稳",
                source_url="https://fred.stlouisfed.org/",
            ),
            MacroDimItem(
                chain_id="semi_demand",
                title="半导体景气",
                state="稳健",
                wind="顺风",
                score=72,
                feature="晶圆设备景气",
                concern="留意库存周期",
                plain="晶圆与存储需求支撑板块。",
                m1_label="TSM",
                m1_val="200",
                m1_date="2026-12-16",
                m1_sub="稳步",
                m2_label="ASML",
                m2_val="850",
                m2_date="2026-12-16",
                m2_sub="稳定",
                source_url="https://fred.stlouisfed.org/",
            ),
        ],
        calendar=[
            CalendarEvent(
                day="2026-12-17",
                time="08:30 ET",
                title="常规宏观数据观察",
                tag="宏观观察",
                tone="slate",
                desc="跟踪美债收益率与数据反馈。",
                source_url="https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
            )
        ],
        history=[],
        analytics=AnalyticsData(),
        setups=setups or [],
        theme_comparison=theme_comparison or [],
    )


# ---------------------------------------------------------------------------
# 1a. Symmetric 3-day horizon_target_price + recalculation + reconciliation
# ---------------------------------------------------------------------------


def test_phase2_1a_horizon_target_barrier_recalc_and_reconciliation() -> None:
    """setup_long keeps swing target_price for UI, but 3-day ledger settles against symmetric horizon_target_price (v2.3)."""
    assert EVOLUTION_RULES_VERSION == "2.3"

    dates = _trading_dates(42, end=date(2026, 12, 16))
    rec_date = dates[-4]  # 3 completed future sessions exist: dates[-3], dates[-2], dates[-1]
    now_utc = datetime(2026, 12, 16, 22, 0, tzinfo=timezone.utc)

    # NVDA oscillates near 100 with ~3.0 daily range (ATR14 ~ 3.0), then after rec_date:
    # bar+1: high 103.5, low 98.5, close 102.0
    # bar+2: high 106.5 (hits 3-day horizon target ~105.4, far below swing target 125.0!), close 104.5
    # bar+3: pulls back to close 99.0 (would be NEUTRAL / non-win under old +25% uncapped target!)
    nvda_closes = [100.0 + ((i % 3) - 1) * 0.5 for i in range(38)] + [100.0, 102.0, 104.5, 99.0]
    nvda_opens = [c - 0.3 for c in nvda_closes]
    nvda_highs = [c + 1.5 for c in nvda_closes]
    nvda_lows = [c - 1.5 for c in nvda_closes]
    nvda_opens[-3], nvda_highs[-3], nvda_lows[-3] = 100.5, 103.5, 98.5
    nvda_opens[-2], nvda_highs[-2], nvda_lows[-2] = 102.0, 106.5, 101.5
    nvda_opens[-1], nvda_highs[-1], nvda_lows[-1] = 103.0, 103.5, 98.5

    spy_closes = [500.0] * 42
    spy_ser = SymbolSeries(
        spec=SymbolSpec("SPY", "标普500 ETF", "index_etf", "US"),
        dates=dates,
        opens=spy_closes,
        highs=[501.0] * 42,
        lows=[499.0] * 42,
        closes=spy_closes,
        volumes=[50_000_000.0] * 42,
        quote=QuoteItem(sym="SPY", name="标普500 ETF", price=500.0, tsUtc="2026-12-16T21:00:00Z"),
    )
    nvda_ser = SymbolSeries(
        spec=SymbolSpec("NVDA", "英伟达", "equity_ai", "US"),
        dates=dates,
        opens=nvda_opens,
        highs=nvda_highs,
        lows=nvda_lows,
        closes=nvda_closes,
        volumes=[40_000_000.0] * 42,
        quote=QuoteItem(sym="NVDA", name="英伟达", price=99.0, tsUtc="2026-12-16T21:00:00Z"),
    )
    market = _make_snapshot({"SPY": spy_ser, "NVDA": nvda_ser}, now_utc=now_utc)

    # SetupItem retains swing target_price=125.0 (+25%), stop=96.0 (risk=4.0), atr14=3.0
    # Expected horizon_target_price = min(125.0, 100.0 + max(1.8 * 3.0, 1.35 * 4.0)) = min(125.0, 105.4) = 105.4
    setup = ResearchSetup(
        symbol="NVDA",
        name="英伟达",
        mainline="M1",
        category="leader",
        category_label="右侧主升",
        summary="主线算力龙头",
        valuation=SetupValuation(note="估值合理"),
        last_price=100.0,
        invalidation_price=96.0,
        target_price=125.0,
        reward_risk=6.25,
        source_url="https://finance.yahoo.com/quote/NVDA/",
        evidence_status="available",
        scenario_note="顺势观察",
        technicals=QuantTechnicals(atr14=3.0, above_bbi=True, macd_state="bull"),
        risk_guide=ReferenceRiskGuide(eligible=True),
        rank=1,
        conviction_score=84,
        conviction_tier="A",
        conviction_label="A级 · 顺势主攻",
        position_pct=10.0,
    )
    state = _make_minimal_state(setups=[setup])
    extracted = _extract_entries_from_state(state, market, rec_date, publish_batch_id="batch-p2-1a")
    setup_entry = next(e for e in extracted if e["kind"] == "setup_long" and e["symbol"] == "NVDA")

    # UI swing target preserved; 3-day ledger target symmetrically capped
    assert setup.target_price == 125.0
    assert setup_entry["target_price"] == 125.0
    assert setup_entry["horizon_target_price"] == 105.4

    # Grading hits horizon_target_price=105.4 on bar+2 (TARGET_HIT -> WIN)
    graded = _grade_single_entry(setup_entry, market)
    assert graded["status"] == "graded"
    assert graded["barrier_outcome"] == "target_hit"
    assert graded["barrier_resolution"] == "TARGET_HIT"
    assert graded["exit_price"] == 105.4
    assert graded["outcome"] == "WIN"
    assert graded["rules_version"] == "2.3"

    # Without ATR, fallback cap is entry_price * 1.075 (= 107.5)
    no_atr_entry = {
        "call_id": f"{rec_date}:setup_long:NOATR",
        "recorded_date": rec_date,
        "kind": "setup_long",
        "playbook_key": "leader_momentum",
        "symbol": "NVDA",
        "stance": "右侧主升",
        "position_pct": 8.0,
        "conviction_tier": "A",
        "entry_price": 100.0,
        "stop_price": 96.0,
        "target_price": 125.0,
        "benchmark_symbol": "SPY",
        "benchmark_entry_date": rec_date,
        "benchmark_entry_price": 500.0,
        "status": "open",
    }
    # Force no-ATR path using a short 5-bar series (too short for ATR14)
    short_nvda = SymbolSeries(
        spec=SymbolSpec("NVDA", "英伟达", "equity_ai", "US"),
        dates=dates[-5:],
        opens=[100.0, 100.0, 101.0, 103.0, 102.0],
        highs=[101.0, 101.0, 104.0, 108.0, 103.0],
        lows=[99.0, 99.0, 99.5, 102.0, 98.5],
        closes=[100.0, 100.0, 103.0, 106.0, 99.0],
        quote=QuoteItem(sym="NVDA", name="英伟达", price=99.0, tsUtc="2026-12-16T21:00:00Z"),
    )
    short_market = _make_snapshot({"SPY": spy_ser, "NVDA": short_nvda}, now_utc=now_utc)
    graded_no_atr = _grade_single_entry(no_atr_entry, short_market)
    assert graded_no_atr["horizon_target_price"] == 107.5
    assert graded_no_atr["barrier_resolution"] == "TARGET_HIT"
    assert graded_no_atr["exit_price"] == 107.5
    assert graded_no_atr["outcome"] == "WIN"

    # Legacy v2.2 entry (previously time_exit NEUTRAL at 99.0 without horizon_target_price)
    # smoothly recalculates under v2.3 and reconciles with state.evolution!
    legacy_v22_entry = {
        "call_id": f"{rec_date}:setup_long:NVDA",
        "signal_key": f"{rec_date}:setup:NVDA",
        "publish_batch_id": "batch-p2-1a",
        "signal_version": 1,
        "scoring_role": "primary_first_call",
        "rules_version": "2.2",
        "recorded_date": rec_date,
        "evaluated_date": dates[-1],
        "kind": "setup_long",
        "playbook_key": "leader_momentum",
        "symbol": "NVDA",
        "label": "#1 英伟达",
        "stance": "A级 · 顺势主攻",
        "position_pct": 10.0,
        "conviction_tier": "A",
        "entry_price": 100.0,
        "stop_price": 96.0,
        "target_price": 125.0,
        "exit_price": 99.0,
        "return_pct": -1.0,
        "barrier_outcome": "time_exit",
        "outcome": "LOSS",
        "benchmark_symbol": "SPY",
        "benchmark_entry_date": rec_date,
        "benchmark_entry_price": 500.0,
        "status": "graded",
    }
    recalc_entries = recalculate_ledger_entries([legacy_v22_entry], market)
    assert len(recalc_entries) == 1
    rc = recalc_entries[0]
    assert rc["rules_version"] == "2.3"
    assert rc["horizon_target_price"] is not None and rc["horizon_target_price"] < 107.5
    assert rc["barrier_resolution"] == "TARGET_HIT"
    assert rc["outcome"] == "WIN"

    ledger_payload = build_ledger_payload(recalc_entries, publish_batch_id="batch-p2-recalc")
    summary, _ = _compute_calibrations_and_summary(
        now_utc=now_utc,
        live_entries=recalc_entries,
        replay_entries=[],
        publish_batch_id="batch-p2-recalc",
    )
    rec_check = reconcile_state_and_ledger({"evolution": summary.model_dump(mode="json")}, ledger_payload)
    assert rec_check["matched"] is True, rec_check["issues"]
    assert rec_check["rules_version"] == {"state": "2.3", "ledger": "2.3"}

    # Walk-forward replay also uses symmetric horizon_target_price for setup_long
    up_closes = [80.0 + i * 0.6 for i in range(42)]
    up_ser = SymbolSeries(
        spec=SymbolSpec("AVGO", "博通", "equity_ai", "US"),
        dates=dates,
        opens=[c - 0.2 for c in up_closes],
        highs=[c + 1.8 for c in up_closes],
        lows=[c - 1.2 for c in up_closes],
        closes=up_closes,
        volumes=[20_000_000.0] * 42,
        quote=QuoteItem(sym="AVGO", name="博通", price=up_closes[-1], tsUtc="2026-12-16T21:00:00Z"),
    )
    replay_recs = _run_causal_walkforward_replay(
        _make_snapshot({"SPY": spy_ser, "AVGO": up_ser}, now_utc=now_utc),
        window_days=15,
        horizon=3,
    )
    long_replays = [r for r in replay_recs if r.get("kind") == "setup_long"]
    assert long_replays, "Expected at least one setup_long walkforward replay record"
    for r in long_replays:
        assert r["rules_version"] == "2.3"
        assert r.get("horizon_target_price") is not None
        assert r["horizon_target_price"] <= r["target_price"]


# ---------------------------------------------------------------------------
# 1b. Live sample hard gate (live_samples < 8)
# ---------------------------------------------------------------------------


def test_phase2_1b_live_sample_hard_gate_caps_positive_and_shrinks_negative() -> None:
    """live_samples=2 + replay_samples=40 must cap positive score_adj <= +1 and shrink negative by live/8."""
    now_utc = datetime(2026, 12, 16, 22, 0, tzinfo=timezone.utc)

    def _mk_live(n: int, outcome: str, ret: float, ex: float) -> list[dict[str, Any]]:
        return [
            {
                "call_id": f"2026-12-{i + 1:02d}:setup_long:S{i}",
                "recorded_date": f"2026-12-{i + 1:02d}",
                "evaluated_date": "2026-12-15",
                "scoring_role": "primary_first_call",
                "kind": "setup_long",
                "playbook_key": "spring_reversal",
                "symbol": f"S{i}",
                "position_pct": 8.0,
                "conviction_tier": "A",
                "entry_price": 100.0,
                "exit_price": 100.0 + ret,
                "return_pct": ret,
                "excess_vs_spy_pct": ex,
                "outcome": outcome,
                "status": "graded",
            }
            for i in range(n)
        ]

    def _mk_replay(n: int, outcome: str, ret: float, ex: float) -> list[dict[str, Any]]:
        return [
            {
                "recorded_date": "2026-12-01",
                "evaluated_date": "2026-12-04",
                "kind": "setup_long",
                "playbook_key": "spring_reversal",
                "symbol": f"R{i}",
                "stance": "Spring扫损",
                "entry_price": 100.0,
                "exit_price": 100.0 + ret,
                "return_pct": ret,
                "excess_vs_spy_pct": ex,
                "outcome": outcome,
                "source_mode": "causal_replay",
            }
            for i in range(n)
        ]

    # Case 1: live_samples=2 (all WIN) + replay_samples=40 (all WIN) -> positive adj MUST be capped <= +1
    s_pos, cal_pos = _compute_calibrations_and_summary(
        now_utc=now_utc,
        live_entries=_mk_live(2, "WIN", 6.0, 5.0),
        replay_entries=_mk_replay(40, "WIN", 6.0, 5.0),
    )
    sp_pos = next(c for c in s_pos.calibrations if c.key == "spring_reversal")
    assert sp_pos.live_samples == 2 and sp_pos.replay_samples == 40
    assert sp_pos.score_adj <= 1 and cal_pos["spring_reversal"] <= 1
    assert "实盘样本保护" in sp_pos.status_note

    # Case 2: live_samples=2 (all LOSS) + replay_samples=40 (all LOSS) -> negative adj linearly shrunk by 2/8
    # Unshrunk raw_clamped_adj = -8.0 -> shrunk = round(-8.0 * 2 / 8) = -2
    s_neg, cal_neg = _compute_calibrations_and_summary(
        now_utc=now_utc,
        live_entries=_mk_live(2, "LOSS", -6.0, -5.0),
        replay_entries=_mk_replay(40, "LOSS", -6.0, -5.0),
    )
    sp_neg = next(c for c in s_neg.calibrations if c.key == "spring_reversal")
    assert sp_neg.score_adj == -2 and cal_neg["spring_reversal"] == -2
    assert "实盘样本保护" in sp_neg.status_note


# ---------------------------------------------------------------------------
# 1c. Consecutive overlapping mainline trials deduplication
# ---------------------------------------------------------------------------


def test_phase2_1c_overlapping_mainline_trials_not_double_counted() -> None:
    """Consecutive 2-day same-symbol same-target/in-flight mainlines mark continuation_overlap and do not inflate win rate."""
    now_utc = datetime(2026, 12, 16, 22, 0, tzinfo=timezone.utc)

    day1_call = {
        "call_id": "2026-12-07:mainline:NVDA",
        "signal_key": "2026-12-07:mainline:NVDA",
        "publish_batch_id": "batch-d1",
        "signal_version": 1,
        "scoring_role": "primary_first_call",
        "rules_version": EVOLUTION_RULES_VERSION,
        "recorded_date": "2026-12-07",
        "kind": "mainline",
        "playbook_key": "leader_momentum",
        "symbol": "NVDA",
        "label": "M1 芯片设计",
        "stance": "顺势主攻",
        "tone": "sage",
        "entry_price": 100.0,
        "stop_price": 95.0,
        "target_price": 106.0,
        "status": "open",
    }
    # Next trading day (2026-12-08): same symbol, same target (<1.0% diff) and Day 1 is still open
    day2_call = {
        **day1_call,
        "call_id": "2026-12-08:mainline:NVDA",
        "signal_key": "2026-12-08:mainline:NVDA",
        "publish_batch_id": "batch-d2",
        "recorded_date": "2026-12-08",
        "entry_price": 101.5,
        "target_price": 106.5,  # diff = 0.47% < 1.0%
    }
    # 3 trading days later (2026-12-10): after Day 1 settled on 2026-12-09 -> independent new trial
    day4_call = {
        **day1_call,
        "call_id": "2026-12-10:mainline:NVDA",
        "signal_key": "2026-12-10:mainline:NVDA",
        "publish_batch_id": "batch-d4",
        "recorded_date": "2026-12-10",
        "entry_price": 107.0,
        "target_price": 114.0,
    }

    merged = _merge_cycle_calls([], [day1_call])
    merged = _merge_cycle_calls(merged, [day2_call])
    by_cid = {e["call_id"]: e for e in merged}
    assert by_cid["2026-12-07:mainline:NVDA"]["scoring_role"] == "primary_first_call"
    assert by_cid["2026-12-08:mainline:NVDA"]["scoring_role"] == "continuation_overlap"

    # Settle Day 1 (WIN) and Day 2 (WIN), then merge Day 4 (LOSS) after Day 1 settled
    by_cid["2026-12-07:mainline:NVDA"].update(
        status="graded", evaluated_date="2026-12-09", exit_price=106.0, return_pct=6.0, excess_vs_spy_pct=5.0, outcome="WIN"
    )
    by_cid["2026-12-08:mainline:NVDA"].update(
        status="graded", evaluated_date="2026-12-09", exit_price=106.5, return_pct=4.93, excess_vs_spy_pct=4.0, outcome="WIN"
    )
    merged = _merge_cycle_calls(list(by_cid.values()), [day4_call])
    by_cid = {e["call_id"]: e for e in merged}
    assert by_cid["2026-12-10:mainline:NVDA"]["scoring_role"] == "primary_first_call"
    by_cid["2026-12-10:mainline:NVDA"].update(
        status="graded", evaluated_date="2026-12-14", exit_price=101.0, return_pct=-5.61, excess_vs_spy_pct=-5.0, outcome="LOSS"
    )

    entries = list(by_cid.values())
    ledger_payload = build_ledger_payload(entries, publish_batch_id="batch-p2-1c")
    summary, _ = _compute_calibrations_and_summary(
        now_utc=now_utc,
        live_entries=entries,
        replay_entries=[],
        publish_batch_id="batch-p2-1c",
    )

    # Only Day 1 (WIN) and Day 4 (LOSS) count in denominators -> 1 win / 2 decided = 50.0% (NOT 2/3 = 66.7%!)
    assert summary.live_mainline_stats is not None
    assert (summary.live_mainline_stats.wins, summary.live_mainline_stats.losses, summary.live_mainline_stats.decided) == (1, 1, 2)
    assert summary.live_mainline_stats.win_rate_pct == 50.0
    assert summary.live_published_stats is not None
    assert (summary.live_published_stats.wins, summary.live_published_stats.decided) == (1, 2)
    assert summary.live_published_stats.win_rate_pct == 50.0

    # Day 2 overlap record is preserved in recent_graded display with scoring_role == "continuation_overlap"
    recent_roles = {r.call_id: r.scoring_role for r in summary.recent_graded}
    assert recent_roles.get("2026-12-08:mainline:NVDA") == "continuation_overlap"

    # Reconciliation must stay 100% matched!
    rec = reconcile_state_and_ledger({"evolution": summary.model_dump(mode="json")}, ledger_payload)
    assert rec["matched"] is True, rec["issues"]


# ---------------------------------------------------------------------------
# 2. Slow RRG lag plunge guard + 100% theme_comparison metric sync
# ---------------------------------------------------------------------------


def test_phase2_2_slow_rrg_lag_candidate_sync_and_plunge_guard() -> None:
    """Plunging LEADING themes sync exact r5/r20/excess5 from theme_comparison and never show 正向替补/(领涨象限)."""
    now_utc = datetime(2026, 12, 16, 22, 0, tzinfo=timezone.utc)
    dates = _trading_dates(30, end=date(2026, 12, 16))
    sym_specs = [
        ("SPY", "标普500 ETF", "index_etf", 500.0),
        ("NVDA", "英伟达", "equity_ai", 100.0),
        ("AVGO", "博通", "equity_ai", 220.0),
        ("TSM", "台积电", "equity_ai", 200.0),
        ("LMT", "洛克希德马丁", "equity_defense", 450.0),
        ("RTX", "雷神", "equity_defense", 118.0),
        ("RKLB", "火箭实验室", "equity_defense", 22.0),
        ("ASTS", "AST空间", "equity_defense", 25.0),
        ("KTOS", "Kratos防务", "equity_defense", 28.0),
        ("GLD", "黄金ETF", "commodity_etf", 240.0),
        ("GDX", "金矿ETF", "commodity_etf", 38.0),
        ("NEM", "纽蒙特", "commodity_etf", 42.0),
    ]
    series_map = {
        sym: SymbolSeries(
            spec=SymbolSpec(sym, name, cat, "US"),
            dates=dates,
            closes=[px] * len(dates),
            quote=QuoteItem(sym=sym, name=name, price=px, tsUtc="2026-12-16T21:00:00Z"),
        )
        for sym, name, cat, px in sym_specs
    }
    market = _make_snapshot(series_map, now_utc=now_utc)
    bundle = IngestionBundle(
        fetched_at_utc=now_utc,
        market=market,
        news=AggregatedNews(
            fetched_at_utc=now_utc,
            response=NewsResponse(
                updatedAt=now_utc.strftime("%Y-%m-%d %H:%M UTC+8"),
                count=0,
                items=[],
            ),
        ),
        primary=PrimarySignals(fetched_at_utc=now_utc),
    )

    state = _make_minimal_state(
        theme_comparison=[
            ThemeComparison(
                name="商业航天与国防军工",
                members=["LMT", "RTX", "RKLB", "ASTS", "KTOS"],
                as_of="2026-12-16",
                r5=-8.98,
                r20=4.20,
                excess5=-4.19,
                rrg_quadrant="LEADING",
                rrg_rs_ratio=103.5,
                rrg_rs_momentum=100.8,
            ),
            ThemeComparison(
                name="黄金与贵金属矿企",
                members=["GLD", "GDX", "NEM"],
                as_of="2026-12-16",
                r5=-9.40,
                r20=-2.10,
                excess5=-4.60,
                rrg_quadrant="LEADING",
                rrg_rs_ratio=102.1,
                rrg_rs_momentum=100.2,
            ),
        ],
        candidates=[
            CandidateItem(
                id="C1",
                tier="upgrade",
                tier_label="正向替补·商业航天与国防军工(领涨象限)",
                tone="sage",
                name="商业航天与国防军工",
                linked_to="独立观察",
                stocks="LMT:洛克希德马丁, RTX:雷神, RKLB:火箭实验室",
                r5=2.10,
                r20=8.50,
                excess5=1.63,
                plain="全5只跑输标普，高位急跌持续清退观察。",
                rule="站稳5日线且超额转正再重评。",
                first_seen="2026-12-10",
            ),
            CandidateItem(
                id="C2",
                tier="watch",
                tier_label="正向替补·黄金与贵金属矿企(领涨象限)",
                tone="ochre",
                name="黄金与贵金属矿企",
                linked_to="独立观察",
                stocks="GLD:黄金ETF, GDX:金矿ETF, NEM:纽蒙特",
                r5=0.50,
                r20=3.00,
                excess5=None,
                plain="避险贵金属高位急撤，观察支撑。",
                rule="止跌缩量企稳后再评估。",
                first_seen="2026-12-10",
            ),
        ],
    )

    repaired, _report = audit_and_repair_state(state, bundle, engine_mode="llm")
    c_map = {c.name: c for c in repaired.candidates}

    c_aero = c_map["商业航天与国防军工"]
    assert c_aero.r5 == -8.98
    assert c_aero.r20 == 4.20
    assert c_aero.excess5 == -4.19
    assert c_aero.tier != "upgrade"
    assert "正向替补" not in c_aero.tier_label
    assert "领涨象限" not in c_aero.tier_label
    assert c_aero.tier_label in ("高位回撤观察", "转弱清退观察")

    c_gold = c_map["黄金与贵金属矿企"]
    assert c_gold.r5 == -9.40
    assert c_gold.r20 == -2.10
    assert c_gold.excess5 == -4.60
    assert c_gold.tier != "upgrade"
    assert "正向替补" not in c_gold.tier_label
    assert "领涨象限" not in c_gold.tier_label
    assert c_gold.tier_label in ("高位回撤观察", "转弱清退观察")
