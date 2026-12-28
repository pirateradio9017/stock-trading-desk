"""Track 5 US Trading Desk end-to-end audit regression suite.

Covers Phase 2 fixes across:
- P0.1 Evolution pre-open benchmark horizon parity, live_disciplined_limit SPY excess,
  and ice_veto_guard true benchmark excess vs avoided-loss separation.
- P0.2 Extended-session (PRE_MARKET / NIGHT_SESSION / OVERNIGHT) watch_gates & auditor
  earnings-blindbox conservation re-sync.
- P0.3 Routine 45m SEC cache reuse, holiday 600s scheduler backoff, and httpx logger hygiene.
- P1.1 CNBC ExtendedMktQuote last_time_msec ahTsUtc fallback and HOLIDAY stale POST_MKT clearing.
- P1.2 ★美股底部强势放量 (bottom_volume_ignition) recall, RRG LAGGING sector-ETF Tier-C 0% cap,
  and defensive macro_budget_pct<=25 budget ceiling.
- P1.3 Cross-desk Scout US bridge local fallback, trade-plan retention, and Section-12 read-only injection.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config import CORR_LABELS, SYMBOL_SPEC_MAP, TZ_ET
from src.ingestion import IngestionBundle, primary_sources
from src.ingestion.fast_live import parse_cnbc_live_quote
from src.ingestion.market_data import EquityValuation, MarketSnapshot, SymbolSeries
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
    MainlineReasoning,
    MetaInfo,
    QuantTechnicals,
    QuoteItem,
    ReferenceRiskGuide,
    ResearchSetup,
    WatchGate,
    SetupValuation,
    StateResponse,
)
from src.research import _build_meta_watch_gates, _sync_stance_with_setups, load_scout_us_bridge
from src.research.auditor import audit_and_repair_state, audit_stance_allocation_conservation
from src.research.evolution import (
    _save_raw_ledger,
    evaluate_and_calibrate_evolution,
    ledger_path_for,
    prepare_cycle_predictions,
)
from src.research.quant_signals import compute_symbol_quant_profile
from src.research.setups import EARNINGS_BLINDBOX_CAP_REASON, build_setups
from src.research.state_machine import evaluate_governance_window
from src.scheduler import DeskScheduler, SchedulerConfig


def _build_ohlcv_series(
    sym: str,
    dates: list[str],
    closes: list[float],
    *,
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    volumes: list[float] | None = None,
    quote: QuoteItem | None = None,
    high_52w: float | None = None,
) -> SymbolSeries:
    spec = SYMBOL_SPEC_MAP[sym]
    op = opens if opens is not None else [round(c * 0.996, 4) for c in closes]
    hi = highs if highs is not None else [round(c * 1.01, 4) for c in closes]
    lo = lows if lows is not None else [round(c * 0.99, 4) for c in closes]
    vol = volumes if volumes is not None else [2_000_000.0 for _ in closes]
    q = quote or QuoteItem(
        sym=sym,
        name=spec.name,
        price=closes[-1],
        chg=round((closes[-1] / closes[-2] - 1.0) * 100.0, 2) if len(closes) >= 2 else 0.0,
        r5=round((closes[-1] / closes[-6] - 1.0) * 100.0, 2) if len(closes) >= 6 else 0.0,
        r20=round((closes[-1] / closes[-21] - 1.0) * 100.0, 2) if len(closes) >= 21 else 0.0,
        tsUtc=f"{dates[-1]}T21:00:00Z",
    )
    return SymbolSeries(
        spec=spec,
        dates=dates,
        closes=closes,
        quote=q,
        high_52w=high_52w if high_52w is not None else max(hi),
        opens=op,
        highs=hi,
        lows=lo,
        volumes=vol,
        adj_closes=list(closes),
    )


def _make_snapshot(
    series_map: dict[str, SymbolSeries],
    *,
    now_utc: datetime,
    market_session: str = "INTRADAY",
    valuations: dict[str, EquityValuation] | None = None,
) -> MarketSnapshot:
    quotes = [s.quote for s in series_map.values() if s.quote is not None]
    eye6 = [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)]
    return MarketSnapshot(
        fetched_at_utc=now_utc,
        live=LiveResponse(
            updatedAt=now_utc.strftime("%Y-%m-%d %H:%M"),
            updatedAtEt=now_utc.astimezone(TZ_ET).strftime("%Y-%m-%d %H:%M ET"),
            marketSession=market_session,  # type: ignore[arg-type]
            count=len(quotes),
            quotes=quotes,
        ),
        series_map=series_map,
        spark_labels=[],
        symbol_sparks={},
        corr_labels=list(CORR_LABELS),
        corr_matrix=eye6,
        rotation_assets=[],
        linkage_trend=LinkageTrend(dates=[], series=[]),
        valuations=valuations or {},
    )


def _make_setup(
    symbol: str,
    name: str,
    mainline: str,
    *,
    rank: int = 1,
    category: str = "leader",
    category_label: str = "右侧主升",
    conviction_score: int = 82,
    conviction_tier: str = "A",
    position_pct: float = 15.0,
    last_price: float = 140.0,
    entry_zone: str = "$138.50~$141.00",
    invalidation_price: float = 133.0,
    target_price: float = 154.0,
    execution_status: str = "IN_ENTRY_ZONE",
    ice_veto: bool = False,
) -> ResearchSetup:
    rr = round((target_price - last_price) / (last_price - invalidation_price), 2)
    return ResearchSetup(
        rank=rank,
        symbol=symbol,
        name=name,
        mainline=mainline,
        mainline_binding_status="BOUND",
        category=category,  # type: ignore[arg-type]
        category_label=category_label,
        conviction_score=conviction_score,
        conviction_tier=conviction_tier,  # type: ignore[arg-type]
        position_pct=position_pct,
        position_label=f"核心配置 ({int(position_pct)}%)" if position_pct > 0 else "0% 观察/规避",
        position_tone="sage" if position_pct > 0 else "terra",
        last_price=last_price,
        entry_zone=entry_zone,
        invalidation_price=invalidation_price,
        target_price=target_price,
        reward_risk=rr,
        execution_status=execution_status,
        valuation=SetupValuation(forward_pe=28.5, note="估值合理"),
        technicals=QuantTechnicals(above_bbi=not ice_veto, macd_state="bear" if ice_veto else "bull", ice_veto=ice_veto),
        risk_guide=ReferenceRiskGuide(
            eligible=not ice_veto,
            net_reward_risk=1.8 if not ice_veto else 0.7,
            max_position_pct=position_pct,
            note="买区内限价承接" if not ice_veto else "量价否决",
        ),
        summary="战术剧本摘要。",
        action_plan="回踩买区介入。",
        source_url=f"https://finance.yahoo.com/quote/{symbol}",
        evidence_status="available",
        scenario_note="测试场景",
    )


def _minimal_state(
    *,
    mainlines: list[MainlineItem],
    setups: list[ResearchSetup],
    stance: str,
) -> StateResponse:
    cands = [
        CandidateItem(
            id=f"C{i}",
            tier="watch",
            tier_label="观察候补",
            tone="ochre",
            name=f"候补主题{i}",
            linked_to="M1",
            stocks="MSFT:微软, AAPL:苹果",
            plain="等待右侧放量突破确认。",
            rule="5D 跑赢 SPY >= 2.5% 且站稳 BBI 时晋升。",
            history_log="2026-12-18 维持观察。",
            r5=1.2,
            r20=3.4,
            first_seen="2026-12-14",
        )
        for i in range(1, 7)
    ]
    macros = [
        MacroDimItem(
            chain_id=cid,  # type: ignore[arg-type]
            title=f"宏观维度{idx}",
            score=60,
            state="中性",
            wind="中性",
            tone="slate",
            feature="实测利差平稳",
            concern="关注通胀黏性",
            plain="宏观分母维持中性区间。",
            source_url="https://fred.stlouisfed.org/series/DGS10",
        )
        for idx, cid in enumerate(("rate", "credit", "sentiment", "compute", "semi_demand"), start=1)
    ]
    links = [
        LinkageStory(
            pair=p,
            corr="+0.35",
            tone="slate",
            why="20D 跨资产相关性处于常态区间。",
            signal="股债未现极端双杀。",
        )
        for p in ("SPY-TLT", "SPY-GLD", "SPY-NVDA", "QQQ-TLT")
    ]
    return StateResponse(
        serverSyncedAt="2026-12-18 22:00",
        meta=MetaInfo(
            updated_at="2026-12-18 09:00 ET",
            updated_at_short="12-18 09:00 ET",
            next_gate="12-18 09:30 ET 美股常规开盘",
            badge="盘前校准 · 攻守平衡",
            headline="期指温和震荡，聚焦算力主线买区纪律。",
            plain_guide="维持买区限价纪律，财报盲盒前不开新仓。",
            market_brief="1) 期指窄幅波动。\n\n2) 关注开盘量能。",
            regime="结构轮动",
            stance=stance,
            vix_val="15.2",
            vix_note="波动可控",
            tnx_val="4.22%",
            tnx_note="利率平稳",
            btc_val="$98,000",
            btc_note="流动性稳定",
            self_review="pass",
        ),
        mainlines=mainlines,
        candidates=cands,
        setups=setups,
        linkage=links,
        macro=macros,
        analytics=AnalyticsData(),
        calendar=[],
        history=[],
    )


def test_p0_1_evolution_pre_open_benchmark_parity_and_disciplined_spy_excess(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    ledger_path = ledger_path_for(state_path)
    t_record = datetime(2026, 12, 14, 8, 15, tzinfo=TZ_ET).astimezone(timezone.utc)
    prior_dates = ["2026-12-09", "2026-12-10", "2026-12-11"]
    spy_pre_quote = QuoteItem(
        sym="SPY",
        name="标普500ETF",
        price=592.0,
        chg=0.2,
        ahPrice=595.0,
        ahChg=0.51,
        ahSession="PRE_MARKET",
        ahTradeDate="2026-12-14",
        tsUtc="2026-12-11T21:00:00Z",
        ahTsUtc="2026-12-14T13:10:00Z",
    )
    nvda_pre_quote = QuoteItem(
        sym="NVDA",
        name="英伟达",
        price=138.0,
        chg=0.5,
        ahPrice=140.0,
        ahChg=1.45,
        ahSession="PRE_MARKET",
        ahTradeDate="2026-12-14",
        tsUtc="2026-12-11T21:00:00Z",
        ahTsUtc="2026-12-14T13:10:00Z",
    )
    amd_pre_quote = QuoteItem(
        sym="AMD",
        name="超威半导体",
        price=250.0,
        chg=-1.2,
        ahPrice=248.0,
        ahChg=-0.8,
        ahSession="PRE_MARKET",
        ahTradeDate="2026-12-14",
        tsUtc="2026-12-11T21:00:00Z",
        ahTsUtc="2026-12-14T13:10:00Z",
    )
    mkt_record = _make_snapshot(
        {
            "SPY": _build_ohlcv_series("SPY", prior_dates, [588.0, 590.0, 592.0], quote=spy_pre_quote),
            "NVDA": _build_ohlcv_series("NVDA", prior_dates, [135.0, 136.5, 138.0], quote=nvda_pre_quote),
            "AMD": _build_ohlcv_series("AMD", prior_dates, [255.0, 252.0, 250.0], quote=amd_pre_quote),
        },
        now_utc=t_record,
        market_session="PRE_MARKET",
    )
    ml1 = MainlineItem(
        id="M1",
        title="AI 算力主线",
        score=86,
        tone="sage",
        action_tone="sage",
        status="顺势跟踪",
        action="顺势核心跟踪",
        stocks="NVDA:英伟达, AVGO:博通",
        anchor_sym="NVDA",
        accel=146.0,
        flip=133.0,
        spark=[135.0, 136.5, 138.0],
        chain="①需求 | ②印证 | ③资金 | ④防守",
        plain="算力主线维持强势。",
        summary="基本面强劲。",
        watch_points="守稳 $133.00。",
        source_url="https://www.sec.gov/",
        first_seen="2026-12-14",
        reasoning=MainlineReasoning(
            hypothesis="算力景气延续",
            confirmation="放量突破",
            invalidation="跌破防守",
            uncertainty="美债波动",
        ),
    )
    st_nvda = _make_setup(
        "NVDA",
        "英伟达",
        "M1",
        rank=1,
        position_pct=15.0,
        last_price=140.0,
        entry_zone="$138.50~$141.00",
        invalidation_price=133.0,
        target_price=154.0,
        execution_status="IN_ENTRY_ZONE",
    )
    st_veto = _make_setup(
        "AMD",
        "超威半导体",
        "M1",
        rank=2,
        category="avoid",
        category_label="风险警示",
        conviction_score=32,
        conviction_tier="D",
        position_pct=0.0,
        last_price=248.0,
        entry_zone="等待企稳",
        invalidation_price=235.0,
        target_price=275.0,
        execution_status="VETO_AVOID",
        ice_veto=True,
    )
    state_record = _minimal_state(
        mainlines=[ml1],
        setups=[st_nvda, st_veto],
        stance="15% 仓位 · NVDA(15%)",
    )
    _, ledger_payload = prepare_cycle_predictions(
        state_record,
        mkt_record,
        state_path=state_path,
        replay_entries=[],
    )
    _save_raw_ledger(ledger_path, ledger_payload["entries"])
    nvda_rec = next(c for c in ledger_payload["entries"] if c["kind"] == "setup_long" and c["symbol"] == "NVDA")
    assert nvda_rec["benchmark_entry_price"] == 595.0
    assert nvda_rec["benchmark_entry_basis"] == "extended_pre_open"

    t_settle = datetime(2026, 12, 16, 17, 0, tzinfo=TZ_ET).astimezone(timezone.utc)
    settle_dates = ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16"]
    mkt_settle = _make_snapshot(
        {
            "SPY": _build_ohlcv_series(
                "SPY",
                settle_dates,
                [588.0, 590.0, 592.0, 605.0, 606.0, 606.9],
                opens=[587.0, 589.0, 591.0, 595.5, 605.0, 606.0],
            ),
            "NVDA": _build_ohlcv_series(
                "NVDA",
                settle_dates,
                [135.0, 136.5, 138.0, 141.0, 141.5, 142.1],
                opens=[134.5, 135.8, 137.5, 139.8, 141.0, 141.6],
                lows=[134.0, 135.0, 137.0, 139.0, 140.2, 141.0],
                highs=[136.0, 137.5, 139.0, 142.0, 142.5, 143.0],
            ),
            "AMD": _build_ohlcv_series(
                "AMD",
                settle_dates,
                [255.0, 252.0, 250.0, 249.0, 249.5, 250.0],
                opens=[254.0, 253.0, 251.0, 248.2, 249.0, 249.5],
            ),
        },
        now_utc=t_settle,
        market_session="AFTER_HOURS",
    )
    summary, _ = evaluate_and_calibrate_evolution(
        mkt_settle,
        None,
        state_path=state_path,
        persist=True,
        replay_entries=[],
    )
    settled_ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    settled_entries = settled_ledger["entries"] if isinstance(settled_ledger, dict) else settled_ledger
    nvda_settled = next(c for c in settled_entries if c["kind"] == "setup_long" and c["symbol"] == "NVDA")
    assert nvda_settled["status"] == "graded"
    assert nvda_settled["benchmark_entry_price"] == 595.0
    assert nvda_settled["excess_vs_spy_pct"] == pytest.approx(-0.5, abs=0.06)
    assert nvda_settled["disciplined_execution_status"] == "FILLED_IN_ZONE"
    assert nvda_settled["disciplined_excess_vs_spy_pct"] is not None

    disc = summary.live_disciplined_limit
    assert disc is not None
    assert disc.benchmark_matched_samples >= 1
    assert disc.avg_excess_pct is not None

    veto_cal = next(c for c in summary.calibrations if c.key == "ice_veto_guard")
    # AMD rose +0.81% while SPY rose +2.00%: absolute avoided loss is -0.81%, while benchmark-relative veto alpha is +1.19%!
    assert summary.veto_avg_avoided_loss_pct == pytest.approx(-0.81, abs=0.05)
    assert veto_cal.avg_excess_pct == pytest.approx(1.19, abs=0.08)


def test_p0_2_watch_gates_and_auditor_use_extended_price_and_resync_blindbox_stance() -> None:
    now_pre = datetime(2026, 12, 18, 7, 30, tzinfo=TZ_ET).astimezone(timezone.utc)
    dates = [f"2026-11-{d:02d}" for d in range(1, 29)] + ["2026-12-17"]
    closes_avgo = [165.0 + i * 0.3 for i in range(len(dates))]
    q_avgo = QuoteItem(
        sym="AVGO",
        name="博通",
        price=closes_avgo[-1],
        chg=0.8,
        ahPrice=181.2,
        ahChg=4.32,
        ahSession="PRE_MARKET",
        ahTradeDate="2026-12-18",
        tsUtc="2026-12-17T21:00:00Z",
        ahTsUtc="2026-12-18T12:25:00Z",
    )
    # Verify non-standard "OVERNIGHT" ahSession in NIGHT_SESSION suppresses stale pre-gap bracket (181.2 > accel 178.0)
    q_avgo_overnight = QuoteItem.model_construct(
        # This alias test requires a live print. The original five-minute-old
        # sample is outside the now shared 18-second extended-session window.
        **{**q_avgo.model_dump(), "ahSession": "OVERNIGHT", "ahTsUtc": now_pre.isoformat()}
    )
    mkt_overnight = _make_snapshot(
        {"AVGO": _build_ohlcv_series("AVGO", dates, closes_avgo, quote=q_avgo_overnight)},
        now_utc=now_pre,
        market_session="NIGHT_SESSION",
    )
    ml_avgo = MainlineItem(
        id="M1",
        title="ASIC 定制芯片",
        score=85,
        tone="sage",
        action_tone="sage",
        status="强势",
        action="顺势跟踪",
        stocks="AVGO:博通, MRVL:迈威尔",
        anchor_sym="AVGO",
        accel=178.0,
        flip=168.0,
        spark=closes_avgo[-5:],
        chain="①增量 | ②印证 | ③资金 | ④防守",
        plain="博通领涨定制算力。",
        summary="订单饱满。",
        watch_points="看 $178.00 突破。",
        source_url="https://finance.yahoo.com/quote/AVGO",
        first_seen="2026-12-18",
        reasoning=MainlineReasoning(
            hypothesis="ASIC 放量",
            confirmation="突破 $178",
            invalidation="跌破 $168",
            uncertainty="估值消化",
        ),
    )
    # Verify non-standard "OVERNIGHT" ahSession in NIGHT_SESSION suppresses stale pre-gap bracket (181.2 > accel 178.0)
    # in BOTH _build_meta_watch_gates and audit_and_repair_state (whereas raw reg close 173.4 sits inside [168, 178]).
    assert _build_meta_watch_gates([ml_avgo], mkt_overnight) == []
    stale_overnight_gates = [
        WatchGate(symbol="AVGO", op="hold_above", level=168.0),
        WatchGate(symbol="AVGO", op="break_above", level=178.0),
    ]
    overnight_state = _minimal_state(
        mainlines=[ml_avgo],
        setups=[],
        stance="当前配置 0%（全仓现金机动观望，严守风控与财报盲盒纪律）",
    )
    overnight_state = overnight_state.model_copy(
        update={"meta": overnight_state.meta.model_copy(update={"watch_gates": stale_overnight_gates})}
    )
    overnight_bundle = IngestionBundle(
        fetched_at_utc=now_pre,
        market=mkt_overnight,
        news=SimpleNamespace(research_items=[], items=[], response=SimpleNamespace(count=0, items=[])),  # type: ignore[arg-type]
        primary=PrimarySignals(fetched_at_utc=now_pre, sec_filings=[], macro_proxies=[], calendar_events=[]),
    )
    overnight_refined, _ = audit_and_repair_state(
        overnight_state, overnight_bundle, engine_mode="deepseek", model_used="deepseek-chat"
    )
    assert overnight_refined.meta.watch_gates == []
    # Conversely, when night ahPrice (181.2) sits inside a recalibrated [175.0, 186.0] bracket while reg close (173.4) was < 175.0,
    # _build_meta_watch_gates uses ahPrice=181.2 and exports the active bracket!
    ml_avgo_recal = ml_avgo.model_copy(update={"flip": 175.0, "accel": 186.0})
    gates = _build_meta_watch_gates([ml_avgo_recal], mkt_overnight)
    assert [g.op for g in gates] == ["hold_above", "break_above"]
    assert [g.level for g in gates] == [175.0, 186.0]

    # Auditor earnings blindbox safety net: T-0 AMC earnings today forces AVGO from 15% -> 0% AND re-syncs meta.stance!
    mkt_clean = _make_snapshot(
        {"AVGO": _build_ohlcv_series("AVGO", dates, closes_avgo, quote=q_avgo)},
        now_utc=now_pre,
        market_session="PRE_MARKET",
    )
    cal_amc = [
        CalendarEvent(
            day="2026-12-18",
            time="16:05 ET 盘后",
            title="财报发布：AVGO（博通）",
            tag="核心财报催化",
            tone="terra",
            desc="博通盘后财报",
            source_url="https://finance.yahoo.com/quote/AVGO",
        )
    ]
    st_avgo = _make_setup(
        "AVGO",
        "博通",
        "M1",
        position_pct=15.0,
        last_price=181.2,
        entry_zone="$174.00~$178.00",
        invalidation_price=168.0,
        target_price=198.0,
    )
    mainlines_5 = [
        ml_avgo,
        *[
            ml_avgo.model_copy(
                update={
                    "id": f"M{i}",
                    "title": f"主线{i}",
                    "score": 85 - i * 4,
                    "stocks": "MSFT:微软, AAPL:苹果",
                    "anchor_sym": "MSFT",
                }
            )
            for i in range(2, 6)
        ],
    ]
    base_raw_state = _minimal_state(
        mainlines=mainlines_5,
        setups=[st_avgo],
        stance="均衡跟踪。",
    )
    synced_meta = _sync_stance_with_setups(
        base_raw_state.meta,
        [st_avgo],
        mainlines=mainlines_5,
        engine_mode="deepseek",
        portfolio_pct=15,
    )
    raw_state = base_raw_state.model_copy(update={"meta": synced_meta})
    bundle = IngestionBundle(
        fetched_at_utc=now_pre,
        market=mkt_clean,
        news=SimpleNamespace(research_items=[], items=[], response=SimpleNamespace(count=0, items=[])),  # type: ignore[arg-type]
        primary=PrimarySignals(
            fetched_at_utc=now_pre,
            sec_filings=[],
            macro_proxies=[],
            calendar_events=cal_amc,
        ),
    )
    refined, report = audit_and_repair_state(raw_state, bundle, engine_mode="deepseek", model_used="deepseek-chat")
    assert refined.setups[0].position_pct == 0.0
    assert EARNINGS_BLINDBOX_CAP_REASON in refined.setups[0].cap_reasons
    ok_stance, stance_err = audit_stance_allocation_conservation(refined.meta.stance, refined.setups)
    assert ok_stance is True, f"Expected auditor blindbox repair to re-sync meta.stance cleanly: {stance_err}"
    assert "15%" not in refined.meta.stance and "0%" in refined.meta.stance
    assert any("自动重同步主线/独立仓位守恒汇总" in r for r in report.repairs)


def test_p0_3_sec_45m_routine_cache_holiday_scheduler_backoff_and_httpx_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.pipeline
    import src.server

    assert src.pipeline.logger is not None and src.server.app is not None
    assert logging.getLogger("httpx").level >= logging.WARNING
    assert logging.getLogger("httpcore").level >= logging.WARNING

    async def _noop(*args, **kwargs):
        return None

    sched = DeskScheduler(
        config=SchedulerConfig(),
        refresh_live_cb=_noop,
        refresh_news_cb=_noop,
        load_state_cb=lambda: None,
        run_research_cb=_noop,
    )
    xmas_utc = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)
    assert sched._live_sleep_seconds(xmas_utc) == 600.0
    assert sched._news_sleep_seconds(xmas_utc) == 600.0

    primary_sources._PRIMARY_SIGNAL_CACHE.clear()
    sec_calls = {"cik": 0, "atom": 0, "fund": 0}

    async def _fake_cik(*args, **kwargs):
        sec_calls["cik"] += 1
        return []

    async def _fake_atom(*args, **kwargs):
        sec_calls["atom"] += 1
        return []

    async def _fake_fund(*args, **kwargs):
        sec_calls["fund"] += 1
        return {}

    async def _fake_fred(*args, **kwargs):
        return {}, {}

    async def _fake_empty_list(*args, **kwargs):
        return []

    monkeypatch.setattr(primary_sources, "_fetch_cik_submissions", _fake_cik)
    monkeypatch.setattr(primary_sources, "_fetch_edgar_current_atom", _fake_atom)
    monkeypatch.setattr(primary_sources, "fetch_sec_quality_fundamentals", _fake_fund)
    monkeypatch.setattr(primary_sources, "_fetch_fred_metrics_with_history", _fake_fred)
    monkeypatch.setattr(primary_sources, "_fetch_live_usd_macro_calendar", _fake_empty_list)
    monkeypatch.setattr(primary_sources, "_fetch_upcoming_tracked_earnings", _fake_empty_list)

    t1 = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 18, 15, 15, tzinfo=timezone.utc)
    t3 = datetime(2026, 12, 18, 15, 50, tzinfo=timezone.utc)
    t4 = datetime(2026, 12, 18, 16, 5, tzinfo=timezone.utc)
    mkt1 = _make_snapshot({}, now_utc=t1, market_session="INTRADAY")
    mkt2 = _make_snapshot({}, now_utc=t2, market_session="INTRADAY")
    mkt3 = _make_snapshot({}, now_utc=t3, market_session="INTRADAY")
    mkt4 = _make_snapshot({}, now_utc=t4, market_session="INTRADAY")

    async def _run_sequence() -> None:
        await primary_sources.fetch_primary_signals(market=mkt1, now_utc=t1)
        await primary_sources.fetch_primary_signals(market=mkt2, now_utc=t2)
        await primary_sources.fetch_primary_signals(market=mkt3, now_utc=t3)
        await primary_sources.fetch_primary_signals(market=mkt4, now_utc=t4)

    asyncio.run(_run_sequence())
    # t1: full fetch (atom=1, fund=1); t2 (+15m): cached; t3 (+50m): SEC refreshes while slow fund stays cached (atom=2, fund=1);
    # t4 (+65m, 15m after t3 SEC refresh): MUST reuse t3 SEC cache instead of thrashing every cycle until 120m!
    assert sec_calls["atom"] == 2
    assert sec_calls["fund"] == 1
    assert sec_calls["cik"] == 2 * (len(primary_sources.SEC_TRACKED_CIKS) + len(primary_sources._SEC_EXTRA_FILING_CIKS))


def test_p1_1_cnbc_last_time_msec_ahtsutc_and_holiday_post_mkt_hygiene() -> None:
    ah_ms = int(datetime(2026, 12, 24, 19, 10, tzinfo=timezone.utc).timestamp() * 1000)
    raw_item = {
        "symbol": "TSM",
        "code": 0,
        "last": "348.11",
        "change_pct": "-0.45%",
        "curmktstatus": "POST_MKT",
        "last_time": "2026-12-24",
        "ExtendedMktQuote": {
            "type": "POST_MKT",
            "last": "347.80",
            "change_pct": "-0.09%",
            "last_time": "2026-12-24",
            "last_time_msec": str(ah_ms),
        },
    }
    q_ah = parse_cnbc_live_quote(
        raw_item,
        "TSM",
        "台积电",
        "2026-12-24T19:15:00+00:00",
        is_premarket=False,
        market_session="AFTER_HOURS",
    )
    assert q_ah is not None
    assert q_ah.ahPrice == 347.8
    assert q_ah.ahTsUtc == "2026-12-24T19:10:00Z"

    q_holiday = parse_cnbc_live_quote(
        raw_item,
        "TSM",
        "台积电",
        "2026-12-25T15:00:00+00:00",
        is_premarket=False,
        market_session="HOLIDAY",
    )
    assert q_holiday is not None
    assert q_holiday.ahPrice is None
    assert q_holiday.ahSession is None


def test_p1_2_bottom_volume_ignition_rrg_lagging_etf_cap_and_defensive_budget_floor() -> None:
    now_utc = datetime(2026, 12, 18, 21, 5, tzinfo=timezone.utc)
    n = 130
    dates: list[str] = []
    d_cur = date(2026, 12, 18)
    while len(dates) < n:
        if d_cur.weekday() < 5:
            dates.append(d_cur.isoformat())
        d_cur -= timedelta(days=1)
    dates.reverse()
    base_cycle = [136.0, 139.0, 142.0, 138.0, 134.0, 137.0, 141.0]
    snow_closes = (
        [200.0 - i * 0.7 for i in range(90)]
        + [base_cycle[i % len(base_cycle)] for i in range(35)]
        + [136.2, 135.8, 137.0, 138.6, 141.8]
    )
    snow_highs = [round(c * 1.004, 4) for c in snow_closes]
    snow_lows = [round(c * 0.985, 4) for c in snow_closes]
    snow_vols = [1_500_000.0 for _ in range(125)] + [1_600_000.0, 1_700_000.0, 1_900_000.0, 2_200_000.0, 3_900_000.0]
    spy_closes = [560.0 + i * 0.3 for i in range(n)]
    xle_closes = [96.0 - i * 0.04 for i in range(n)]

    ser_spy = _build_ohlcv_series("SPY", dates, spy_closes)
    ser_snow = _build_ohlcv_series(
        "SNOW",
        dates,
        snow_closes,
        highs=snow_highs,
        lows=snow_lows,
        volumes=snow_vols,
        high_52w=205.0,
    )
    ser_xle = _build_ohlcv_series("XLE", dates, xle_closes, high_52w=98.0)

    prof_snow = compute_symbol_quant_profile(ser_snow, now_utc=now_utc, bench_series=ser_spy)
    assert prof_snow.bottom_volume_ignition is True
    assert "★底部强势放量" in prof_snow.playbook_tags

    mkt = _make_snapshot(
        {
            "SPY": ser_spy,
            "QQQ": _build_ohlcv_series("QQQ", dates, [480.0 + i * 0.35 for i in range(n)]),
            "TLT": _build_ohlcv_series("TLT", dates, [90.0 + i * 0.05 for i in range(n)]),
            "SNOW": ser_snow,
            "XLE": ser_xle,
            "XOM": _build_ohlcv_series("XOM", dates, [118.0 - i * 0.05 for i in range(n)]),
            "CVX": _build_ohlcv_series("CVX", dates, [155.0 - i * 0.06 for i in range(n)]),
            "^VIX": _build_ohlcv_series("^VIX", dates, [26.0 for _ in range(n)]),
        },
        now_utc=now_utc,
        market_session="AFTER_HOURS",
    )
    ml_energy = MainlineItem(
        id="M1",
        title="能源与通胀对冲",
        score=72,
        tone="ochre",
        action_tone="ochre",
        status="观察",
        action="观察",
        stocks="XLE:能源ETF, SNOW:Snowflake",
        anchor_sym="XLE",
        accel=94.0,
        flip=88.0,
        spark=xle_closes[-5:],
        chain="①油价 | ②传导 | ③对冲 | ④防守",
        plain="能源观察。",
        summary="观察。",
        watch_points="看支撑。",
        source_url="https://www.sec.gov/",
        first_seen="2026-12-18",
    )
    setups = build_setups(
        [ml_energy],
        mkt,
        macro_budget_pct=25,
    )
    total_alloc = sum(float(s.position_pct or 0.0) for s in setups)
    assert total_alloc <= 25.0, f"Defensive 25% budget ceiling violated: got {total_alloc}%"
    st_xle = next((s for s in setups if s.symbol == "XLE"), None)
    if st_xle is not None:
        assert st_xle.position_pct == 0.0
        assert st_xle.conviction_score <= 58
        assert st_xle.conviction_tier in ("C", "D")


def test_p1_3_cross_desk_scout_bridge_local_fallback_and_prompt_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.research as research_pkg
    from src.research import analyst

    now_utc = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
    bridge_file = tmp_path / "scout_us_bridge.json"
    bridge_file.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-18T14:30:00Z",
                "picks": [
                    {
                        "symbol": "SNOW",
                        "name": "Snowflake",
                        "conviction_tier": "Tier 1",
                        "conviction_score": 83.5,
                        "pod_id": "ai_software",
                        "quality_grade": "A",
                        "forward_pe": 41.2,
                        "price": 146.5,
                        "ideal_buy_low": 142.0,
                        "ideal_buy_high": 145.5,
                        "stop_loss": 135.0,
                        "target_1": 168.0,
                        "target_2": 182.0,
                        "cio_thesis": "底部放量重回BBI，企业数据云ARR加速",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(research_pkg, "DEFAULT_SCOUT_US_BRIDGE_PATH", tmp_path / "missing_primary.json")
    monkeypatch.setattr(research_pkg, "LOCAL_SCOUT_US_BRIDGE_FALLBACK_PATH", bridge_file)
    monkeypatch.delenv("DESK_SCOUT_BRIDGE_PATH", raising=False)
    monkeypatch.delenv("SCOUT_US_BRIDGE_PATH", raising=False)

    items = load_scout_us_bridge(now_utc=now_utc)
    assert len(items) == 1
    assert items[0]["symbol"] == "SNOW"
    assert items[0]["conviction_tier"] == "Tier 1"
    assert items[0]["pod_id"] == "ai_software"
    assert "price" not in items[0] and "ideal_buy_low" not in items[0]

    dates = [f"2026-11-{d:02d}" for d in range(1, 25)]
    ser_nvda = _build_ohlcv_series("NVDA", dates, [130.0 + i * 0.5 for i in range(len(dates))])
    mkt = _make_snapshot({"NVDA": ser_nvda}, now_utc=now_utc, market_session="INTRADAY")
    ml1 = MainlineItem(
        id="M1",
        title="AI 算力",
        score=85,
        tone="sage",
        action_tone="sage",
        status="强势",
        action="顺势跟踪",
        stocks="NVDA:英伟达",
        anchor_sym="NVDA",
        accel=148.0,
        flip=135.0,
        spark=[139.0, 140.0, 141.0],
        chain="① | ② | ③ | ④",
        plain="强势。",
        summary="强势。",
        watch_points="防守 $135。",
        source_url="https://www.sec.gov/",
        first_seen="2026-12-18",
    )
    prev_state = _minimal_state(
        mainlines=[ml1],
        setups=[_make_setup("NVDA", "英伟达", "M1", position_pct=15.0)],
        stance="15% 仓位 · NVDA(15%)",
    )
    bundle = IngestionBundle(
        fetched_at_utc=now_utc,
        market=mkt,
        news=SimpleNamespace(research_items=[], items=[], response=SimpleNamespace(count=0, items=[])),  # type: ignore[arg-type]
        primary=PrimarySignals(
            fetched_at_utc=now_utc,
            sec_filings=[],
            macro_proxies=[],
            calendar_events=[],
        ),
    )
    decision = evaluate_governance_window(now_utc, has_prev_state=True)
    ctx_str = analyst.build_research_context(bundle, prev_state, decision)
    assert "跨台筛选台(Scout Desk)美股高信念观察池" in ctx_str
    assert "SNOW(Tier 1·SEC=A·PE=41.2x)" in ctx_str
