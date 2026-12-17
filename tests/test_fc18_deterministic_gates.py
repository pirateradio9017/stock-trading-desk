"""先红后绿回归测试：针对线上 fc18ae3ac0bf1567 实测抓出的 5 类后端确定性门控缺陷。

覆盖：
1. 远期 PE 单次跳变脏数据不得污染估值徽章，且 avoid / ice_veto 严禁被正向 LLM valuation_tag 覆盖。
2. T-0 / T-1 财报盲盒确定性风控门控（build_setups + auditor 双重守门）。
3. 推理左右互搏与候选池漏网：
   - 首屏 meta.plain_guide / meta.headline 盯盘锚点与 VETO_AVOID / watch_gates 一致性；
   - 淘汰板块（demote）成分股与同主题独立票不得给 IN_ENTRY_ZONE 排在主线锚点之前；
   - 主线证据负向极性校验（辟谣/否认/取消/下调/遭调查/败诉禁评 company_catalyst_supported）；
   - C1-C6 关联主线去重与 tier_label == name 标签复读拦截；
   - 红队关闭（DISABLED_BY_CONFIG）输出 stale=False, basis_batch_id=None。
4. 历史已结 setup_long 台账记录缺失 buy_zone_high 时按明确区间 entry_zone 幂等回填只读纪律限价轨。
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config import SYMBOL_SPEC_MAP, SymbolSpec
from src.ingestion.market_data import EquityValuation, MarketSnapshot, SymbolSeries
from src.ingestion.news_aggregator import AggregatedNews, RawWireItem
from src.models.schemas import (
    AnalyticsData,
    CalendarEvent,
    CandidateItem,
    HistoryEntry,
    LinkageStory,
    LinkageTrend,
    LinkageTrendSeries,
    LiveResponse,
    MacroDimItem,
    MainlineItem,
    MainlineReasoning,
    MetaInfo,
    NewsItem,
    NewsResponse,
    QuoteItem,
    ResearchEvidence,
    RotationAsset,
    SetupValuation,
    StateResponse,
    WatchGate,
)
from src.research import (
    _deduplicate_candidates_against_mainlines,
    run_research_cycle,
)
from src.research.analyst import (
    ResearchDraft,
    _DraftCandidate,
    _DraftHistoryNote,
    _DraftLinkage,
    _DraftMacroNote,
    _DraftMainline,
    _DraftMeta,
    _mainline_evidence,
    draft_to_state_response,
)
from src.research.auditor import (
    _audit_evidence_items,
    _evaluate_mainline_citation,
    audit_and_repair_state,
)
from src.research.evolution import (
    _compute_calibrations_and_summary,
    recalculate_ledger_entries,
)
from src.research.quant_signals import compute_symbol_quant_profile
from src.research.setups import _build_valuation_tag_and_score, build_setups
from src.research.state_machine import GovernanceDecision, evolve_state


def _make_series(
    sym: str,
    closes: list[float],
    *,
    name: str | None = None,
    category: str = "equity_semi",
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    volumes: list[float] | None = None,
    quote: QuoteItem | None = None,
    end_date: date = date(2026, 12, 16),
) -> SymbolSeries:
    n = len(closes)
    dates: list[str] = []
    cur = end_date
    while len(dates) < n:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur -= timedelta(days=1)
    dates.reverse()
    base_spec = SYMBOL_SPEC_MAP.get(sym)
    spec = (
        base_spec
        if (base_spec is not None and name is None)
        else SymbolSpec(sym=sym, name=name or (base_spec.name if base_spec else sym), category=category)
    )
    return SymbolSeries(
        spec=spec,
        dates=dates,
        opens=opens if opens is not None else list(closes),
        highs=highs if highs is not None else [round(c * 1.015, 4) for c in closes],
        lows=lows if lows is not None else [round(c * 0.985, 4) for c in closes],
        closes=list(closes),
        adj_closes=list(closes),
        volumes=volumes if volumes is not None else [3_000_000.0] * n,
        quote=quote,
        high_52w=max(closes) * 1.05,
    )


def _make_quote(
    sym: str,
    price: float,
    *,
    chg: float = 0.8,
    r5: float = 3.5,
    r20: float = 8.0,
    category: str = "equity_semi",
    ts_utc: str = "2026-12-16T21:30:00Z",
) -> QuoteItem:
    spec = SYMBOL_SPEC_MAP.get(sym)
    return QuoteItem(
        sym=sym,
        name=spec.name if spec else sym,
        category=spec.category if spec else category,
        region="US",
        price=price,
        chg=chg,
        r5=r5,
        r20=r20,
        tsUtc=ts_utc,
        source="Yahoo",
    )


def _make_snapshot(
    series_map: dict[str, SymbolSeries],
    quotes: list[QuoteItem],
    *,
    valuations: dict[str, EquityValuation] | None = None,
    now_utc: datetime = datetime(2026, 12, 16, 21, 35, tzinfo=timezone.utc),
    session: str = "AFTER_HOURS",
) -> MarketSnapshot:
    live = LiveResponse(
        updatedAt="2026/12/16 21:35 UTC+8",
        updatedAtEt="12-16 16:35 ET",
        marketSession=session,  # type: ignore[arg-type]
        count=len(quotes),
        quotes=quotes,
    )
    return MarketSnapshot(
        fetched_at_utc=now_utc,
        live=live,
        series_map=series_map,
        spark_labels=[f"D{i}" for i in range(11)],
        symbol_sparks={s: [100.0 + i * 0.5 for i in range(11)] for s in series_map},
        rotation_assets=[
            RotationAsset(
                sym=q.sym,
                name=q.name,
                group=series_map[q.sym].spec.category if q.sym in series_map else "equity",
                r5=q.r5 or 0.0,
                r20=q.r20 or 0.0,
            )
            for q in quotes[:6]
        ],
        corr_labels=["SPY", "QQQ", "SOXX", "TLT", "GLD", "XLE"],
        corr_matrix=[[1.0 if i == j else 0.1 for j in range(6)] for i in range(6)],
        corr_samples=[[30 for _ in range(6)] for _ in range(6)],
        linkage_trend=LinkageTrend(
            labels=["D1", "D2", "D3", "D4", "D5"],
            series=[
                LinkageTrendSeries(sym="SPY", label="标普500", values=[0.0, 0.2, 0.4, 0.3, 0.5]),
                LinkageTrendSeries(sym="TLT", label="长久期美债", values=[0.0, -0.1, -0.2, 0.0, 0.1]),
            ],
        ),
        valuations=valuations or {},
    )


def _make_mainline(
    mid: str,
    title: str,
    anchor: str,
    stocks: str,
    *,
    score: int = 80,
    action: str = "核心主攻",
    action_tone: str = "sage",
    accel: float | None = 115.0,
    flip: float | None = 95.0,
    source_url: str = "https://finance.yahoo.com/quote/COHR",
    evidence: list[ResearchEvidence] | None = None,
) -> MainlineItem:
    return MainlineItem(
        id=mid,
        title=title,
        action=action,
        action_tone=action_tone,  # type: ignore[arg-type]
        first_seen="2026-12-10",
        score=score,
        status=f"[First_seen: 2026-12-10 | Score: {score}] 主线强势运行",
        chain="需求扩张 -> 订单放量 -> 业绩兑现",
        stocks=stocks,
        anchor_sym=anchor,
        accel=accel,
        flip=flip,
        ruler_status="anchored" if (accel and flip) else "unverifiable",
        spark=[100.0 + i for i in range(11)],
        plain=f"围绕 {anchor} 跟踪主线趋势。",
        summary=f"{title} 维持高景气。",
        watch_points=f"观察 {anchor} 放量承接。",
        source_url=source_url,
        reasoning=MainlineReasoning(evidence=evidence or []),
    )


def _make_candidate(
    cid: str,
    name: str,
    stocks: str,
    *,
    tier: str = "watch",
    tier_label: str = "突破观察席",
    tone: str = "ochre",
    linked_to: str = "独立观察",
    r5: float = 2.0,
    r20: float = 5.0,
) -> CandidateItem:
    return CandidateItem(
        id=cid,
        tier=tier,  # type: ignore[arg-type]
        tier_label=tier_label,
        tone=tone,  # type: ignore[arg-type]
        name=name,
        linked_to=linked_to,
        stocks=stocks,
        r5=r5,
        r20=r20,
        as_of="2026-12-16",
        plain=f"{name} 跟踪中。",
        rule="放量站稳再提升级别。",
        first_seen="2026-12-10",
        stale_days=0,
        history_log="2026-12-10 纳入观察",
    )


def _make_minimal_state(
    market: MarketSnapshot,
    *,
    meta: MetaInfo,
    mainlines: list[MainlineItem],
    candidates: list[CandidateItem],
    calendar: list[CalendarEvent] | None = None,
    setups: list | None = None,
) -> StateResponse:
    return StateResponse(
        serverSyncedAt="2026/12/16 21:35 UTC+8",
        meta=meta,
        mainlines=mainlines,
        candidates=candidates,
        linkage=[
            LinkageStory(pair="SPY/TLT", corr="0.1", tone="sage", why="利率平稳", signal="中性"),
        ],
        macro=[
            MacroDimItem(
                chain_id=cid,  # type: ignore[arg-type]
                title=cid,
                tag="宏观",
                tone="sage",
                state="中性",
                wind="平稳",
                score=60,
                feature="平稳",
                concern="通胀",
                plain="中性",
                m1_label="指标1",
                m1_val="4.1%",
                m1_date="2026-12-16",
                m1_sub="日频",
                m2_label="指标2",
                m2_val="4.0%",
                m2_date="2026-12-16",
                m2_sub="日频",
                source_url="https://fred.stlouisfed.org/",
            )
            for cid in ("rate", "credit", "sentiment", "compute", "semi_demand")
        ],
        calendar=calendar
        or [
            CalendarEvent(
                day="2026-12-16",
                time="盘后",
                title="财报发布：MU（美光科技）",
                tag="核心财报催化",
                tone="ochre",
                desc="美光科技 (MU) 拟于 2026-12-16 盘后披露财报。",
                source_url="https://www.nasdaq.com/market-activity/earnings",
            )
        ],
        history=[
            HistoryEntry(
                time="2026-12-16 21:35 UTC+8",
                type="主线复盘",
                tone="sage",
                title="日内复盘",
                detail="按规则复盘",
                lesson="遵守量价纪律",
            )
        ],
        analytics=AnalyticsData(
            sparkLabels=list(market.spark_labels),
            rotationAssets=list(market.rotation_assets),
            corrLabels=list(market.corr_labels),
            corrMatrix=[list(r) for r in market.corr_matrix],
            corrSamples=[list(r) for r in market.corr_samples],
            linkageTrend=market.linkage_trend,
        ),
        setups=setups or [],
    )


def _make_bundle(
    market: MarketSnapshot,
    *,
    research_items: list[RawWireItem] | None = None,
    calendar_events: list[CalendarEvent] | None = None,
):
    r_items = research_items or []
    news_items = [
        NewsItem(
            event_id=r.event_id,
            title=r.title,
            summary=r.summary,
            source=r.source,
            pubDate=r.pub_date_cn,
            link=r.link,
            tag=r.tag,
        )
        for r in r_items
    ]
    return SimpleNamespace(
        fetched_at_utc=market.fetched_at_utc,
        market=market,
        primary=SimpleNamespace(
            sec_filings=[],
            edgar_stream=[],
            calendar_events=calendar_events or [],
            macro_proxies=[],
            fred_metrics={},
            fred_history={},
            sec_fundamentals={},
        ),
        news=AggregatedNews(
            fetched_at_utc=market.fetched_at_utc,
            response=NewsResponse(
                updatedAt="2026-12-16 21:35 UTC+8",
                count=len(news_items),
                items=news_items,
            ),
            raw_items=list(r_items),
            research_items=list(r_items),
        ),
    )


# ---------------------------------------------------------------------------
# 1. 远期 PE 单次跳变脏数据污染估值徽章
# ---------------------------------------------------------------------------


def test_pe_jump_anomaly_blocks_llm_discount_tag_and_avoid_overwrite():
    # 下跌破位走势触发 ice_veto，模拟 NVDA 远期 PE 从 12.9x 异常跳变至 7.29x
    downtrend = [145.0 - i * 0.6 for i in range(60)]
    q_nvda = _make_quote("NVDA", downtrend[-1], chg=-2.4, r5=-6.0, r20=-11.0, category="equity_ai")
    ser_nvda = _make_series(
        "NVDA",
        downtrend,
        category="equity_ai",
        volumes=[5_000_000.0] * 59 + [12_000_000.0],
        quote=q_nvda,
    )
    val_jump = SetupValuation(
        forward_pe=7.29,
        reference_forward_pe=13.0,
        forward_pe_discount_pct=43.92,
        reference_observations=5,
        note="Yahoo Finance 同一公司最近 5 个有效历史快照中位数。 口径波动提示：当期远期PE(7.3x)较上一快照(12.9x)单次跳变 -43.5%（无近期财报/拆股事件），暂停低估满分加分。",
    )
    dirty_llm_tag = "极端折价 (7.3x 远期PE / 算力龙头)"

    # Case A: category == "avoid" + pe_jump_anomaly=True，严禁被 LLM 估值徽章覆盖
    tag_avoid, score_avoid = _build_valuation_tag_and_score(
        series=ser_nvda,
        valuation=val_jump,
        drawdown=18.0,
        category="avoid",
        quant_profile=compute_symbol_quant_profile(ser_nvda),
        ah_chg=None,
        tnx_yield=4.2,
        llm_val_tag=dirty_llm_tag,
        pe_jump_anomaly=True,
    )
    assert "极端折价" not in tag_avoid
    assert "低估" not in tag_avoid
    assert "7.3x" not in tag_avoid
    assert "风险回避警示" in tag_avoid
    assert score_avoid <= 35

    # Case B: 非 avoid 分支 + pe_jump_anomaly=True，丢弃含 PE/折价/低估措辞的 LLM 标签并输出确定性待核验标签
    uptrend = [100.0 + i * 0.4 for i in range(60)]
    ser_up = _make_series("NVDA", uptrend, category="equity_ai", quote=_make_quote("NVDA", uptrend[-1], category="equity_ai"))
    tag_non_avoid, _ = _build_valuation_tag_and_score(
        series=ser_up,
        valuation=val_jump,
        drawdown=4.0,
        category="leader",
        quant_profile=compute_symbol_quant_profile(ser_up),
        ah_chg=None,
        tnx_yield=4.2,
        llm_val_tag=dirty_llm_tag,
        pe_jump_anomaly=True,
    )
    assert "极端折价" not in tag_non_avoid
    assert "深度低估" not in tag_non_avoid
    assert "口径" in tag_non_avoid and "待核" in tag_non_avoid

    # Case C: category == "avoid" 即使 pe_jump_anomaly=False，也严禁被正向估值 safe_llm_val_tag 覆盖
    val_clean = SetupValuation(
        forward_pe=12.9,
        reference_forward_pe=18.0,
        forward_pe_discount_pct=28.3,
        reference_observations=5,
        note="Yahoo Finance 同一公司最近 5 个有效历史快照中位数。",
    )
    tag_avoid_clean, _ = _build_valuation_tag_and_score(
        series=ser_nvda,
        valuation=val_clean,
        drawdown=18.0,
        category="avoid",
        quant_profile=compute_symbol_quant_profile(ser_nvda),
        ah_chg=None,
        tnx_yield=4.2,
        llm_val_tag="深度低估安全垫 (12.9x 远期PE)",
        pe_jump_anomaly=False,
    )
    assert "深度低估" not in tag_avoid_clean
    assert "折价" not in tag_avoid_clean
    assert "风险回避警示" in tag_avoid_clean

    # Case D: 通过真实 build_setups 端到端验证 NVDA
    spy_closes = [580.0 + i * 0.2 for i in range(60)]
    q_spy = _make_quote("SPY", spy_closes[-1], chg=0.2, r5=1.0, r20=2.5, category="index_etf")
    ser_spy = _make_series("SPY", spy_closes, category="index_etf", quote=q_spy)
    market = _make_snapshot(
        {"NVDA": ser_nvda, "SPY": ser_spy},
        [q_nvda, q_spy],
        valuations={
            "NVDA": EquityValuation(
                forward_pe=7.29,
                historical_forward_pe=(12.9, 13.2, 13.5, 14.0),
                source_url="https://finance.yahoo.com/quote/NVDA/key-statistics/",
            )
        },
    )
    mls = [_make_mainline("M1", "AI算力芯片", "NVDA", "NVDA:英伟达", accel=130.0, flip=105.0)]
    setups = build_setups(
        mls,
        market,
        llm_setup_hints={"NVDA": {"valuation_tag": dirty_llm_tag, "alloc_pct": 0.0}},
    )
    nvda_setup = next(s for s in setups if s.symbol == "NVDA")
    assert "极端折价" not in nvda_setup.valuation_tag
    assert "深度低估" not in nvda_setup.valuation_tag


# ---------------------------------------------------------------------------
# 2. T-0 / T-1 财报盲盒确定性风控门控
# ---------------------------------------------------------------------------


def test_earnings_blindbox_t0_and_t1_gate_in_setups_and_auditor():
    # 强势多头走势（正常情况下会拿到 A/B 级与非零仓位）
    up_mu = [90.0 + i * 0.45 for i in range(60)]
    up_avgo = [180.0 + i * 0.8 for i in range(60)]
    up_cohr = [85.0 + i * 0.5 for i in range(60)]
    spy_c = [580.0 + i * 0.2 for i in range(60)]

    q_mu = _make_quote("MU", up_mu[-1], chg=1.2, r5=5.5, r20=14.0, category="equity_storage")
    q_avgo = _make_quote("AVGO", up_avgo[-1], chg=1.0, r5=5.0, r20=12.0, category="equity_ai")
    q_cohr = _make_quote("COHR", up_cohr[-1], chg=1.1, r5=5.2, r20=13.0, category="equity_optical")
    q_spy = _make_quote("SPY", spy_c[-1], chg=0.2, r5=1.0, r20=2.5, category="index_etf")

    smap = {
        "MU": _make_series("MU", up_mu, category="equity_storage", quote=q_mu),
        "AVGO": _make_series("AVGO", up_avgo, category="equity_ai", quote=q_avgo),
        "COHR": _make_series("COHR", up_cohr, category="equity_optical", quote=q_cohr),
        "SPY": _make_series("SPY", spy_c, category="index_etf", quote=q_spy),
    }
    # 基准日期 2026-12-16 (周三)：
    # - MU 通过 calendar 标记为 T-0 (2026-12-16 盘后)
    # - AVGO 通过 fund_data.earnings_day 标记为 T-1 (2026-12-17 次一交易日)
    # - COHR 标记为 2026-12-23 (T+5，不在 T-0/T-1 窗口)
    market = _make_snapshot(
        smap,
        [q_mu, q_avgo, q_cohr, q_spy],
        valuations={
            "MU": EquityValuation(
                forward_pe=14.0,
                historical_forward_pe=(16.0, 17.0, 18.0),
                source_url="https://finance.yahoo.com/quote/MU/key-statistics/",
            ),
            "AVGO": EquityValuation(
                forward_pe=24.0,
                historical_forward_pe=(28.0, 29.0, 30.0),
                source_url="https://finance.yahoo.com/quote/AVGO/key-statistics/",
                earnings_day="2026-12-17",
                earnings_session="盘后",
            ),
            "COHR": EquityValuation(
                forward_pe=20.0,
                historical_forward_pe=(25.0, 26.0, 27.0),
                source_url="https://finance.yahoo.com/quote/COHR/key-statistics/",
                earnings_day="2026-12-23",
                earnings_session="盘后",
            ),
        },
        now_utc=datetime(2026, 12, 16, 18, 0, tzinfo=timezone.utc),  # 13:00 ET 盘中
        session="INTRADAY",
    )
    cal = [
        CalendarEvent(
            day="2026-12-16",
            time="盘后",
            title="财报发布：MU（美光科技）",
            tag="M1 财报催化",
            tone="ochre",
            desc="美光科技 (MU) 拟于 2026-12-16 盘后披露财报。",
            source_url="https://www.nasdaq.com/market-activity/earnings",
        )
    ]
    mls = [
        _make_mainline("M1", "存储与HBM高景气", "MU", "MU:美光科技", score=86, accel=125.0, flip=108.0),
        _make_mainline("M2", "AI ASIC算力", "AVGO", "AVGO:博通", score=85, accel=240.0, flip=210.0),
        _make_mainline("M3", "高速光模块", "COHR", "COHR:相干", score=84, accel=125.0, flip=105.0),
    ]
    setups = build_setups(
        mls,
        market,
        calendar_events=cal,
        llm_setup_hints={
            "MU": {
                "alloc_pct": 14.0,
                "catalyst_thesis": "HBM需求爆表，财报预期强劲，可积极配置并大胆介入博弈业绩超预期。",
            },
            "AVGO": {
                "alloc_pct": 12.0,
                "catalyst_thesis": "ASIC订单饱满，重仓布局等待业绩催化。",
            },
            "COHR": {"alloc_pct": 12.0, "catalyst_thesis": "800G/1.6T光模块放量驱动趋势延续。"},
        },
    )
    by_sym = {s.symbol: s for s in setups}
    mu = by_sym["MU"]
    avgo = by_sym["AVGO"]
    cohr = by_sym["COHR"]

    # T-0 MU 确定性门控生效
    assert mu.conviction_score is not None and mu.conviction_score <= 58
    assert mu.conviction_tier == "C"
    assert mu.position_pct == 0.0
    assert "财报盲盒窗口封顶(≤58·防隔夜跳空)" in mu.cap_reasons
    for txt in (mu.catalyst_note, mu.action_plan, mu.summary):
        assert "积极配置" not in txt
        assert "大胆介入" not in txt
        assert "重仓" not in txt
    assert "跳空" in mu.catalyst_note or "财报盲盒" in mu.catalyst_note
    assert "跳空" in mu.action_plan or "财报盲盒" in mu.action_plan

    # T-1 AVGO 通过 fund_data.earnings_day 同样触发确定性门控
    assert avgo.conviction_score is not None and avgo.conviction_score <= 58
    assert avgo.conviction_tier == "C"
    assert avgo.position_pct == 0.0
    assert "财报盲盒窗口封顶(≤58·防隔夜跳空)" in avgo.cap_reasons
    assert "重仓" not in avgo.catalyst_note

    # T+5 COHR 不误伤
    assert "财报盲盒窗口封顶(≤58·防隔夜跳空)" not in cohr.cap_reasons

    # Auditor 兜底：即使上游绕过 build_setups 传进未封顶 MU，审计器也必须硬修补
    tampered_mu = mu.model_copy(
        update={
            "conviction_score": 82,
            "conviction_tier": "A",
            "position_pct": 14.0,
            "cap_reasons": [],
            "catalyst_note": "财报预期强劲，可积极配置重仓介入。",
        }
    )
    meta = MetaInfo(
        updated_at="12-16 13:00 ET",
        updated_at_short="12-16 13:00 ET",
        updatedAt="12-16 13:00 ET",
        badge="盘中跟踪",
        headline="光模块与芯片分化",
        plain_guide="盯紧 COHR 趋势锚点。",
        market_brief="1. 盘中平稳运行；2. 关注尾盘量能；3. 美债温和波动。",
        next_gate="16:00 ET 收盘确认",
        regime="结构轮动",
        stance="当前配置 12%（COHR 12%）",
        vix_note="平稳",
        tnx_note="平稳",
        btc_note="平稳",
        self_review="ok",
        watch_gates=[WatchGate(symbol="COHR", op="hold_above", level=105.0)],
    )
    cands = [_make_candidate(f"C{i}", f"独立板块{i}", "XLE:能源ETF, XOM:埃克森") for i in range(1, 7)]
    st = _make_minimal_state(
        market,
        meta=meta,
        mainlines=[
            *mls,
            _make_mainline("M4", "电力核电", "COHR", "COHR:相干", accel=125.0, flip=105.0),
            _make_mainline("M5", "能源防御", "SPY", "SPY:标普500", accel=620.0, flip=570.0),
        ],
        candidates=cands,
        calendar=cal,
        setups=[tampered_mu, cohr],
    )
    repaired, _ = audit_and_repair_state(st, _make_bundle(market, calendar_events=cal))
    rep_mu = next(s for s in repaired.setups if s.symbol == "MU")
    assert rep_mu.conviction_score is not None and rep_mu.conviction_score <= 58
    assert rep_mu.conviction_tier == "C"
    assert rep_mu.position_pct == 0.0
    assert "财报盲盒窗口封顶(≤58·防隔夜跳空)" in rep_mu.cap_reasons
    assert "积极配置" not in rep_mu.catalyst_note
    assert "重仓" not in rep_mu.catalyst_note


# ---------------------------------------------------------------------------
# 3a. 首屏盯盘一致性（VETO_AVOID 不得在 plain_guide/headline 写成进攻盯盘锚）
# ---------------------------------------------------------------------------


def test_auditor_blocks_veto_avoid_symbol_as_offensive_watch_in_meta():
    up_cohr = [85.0 + i * 0.5 for i in range(60)]
    down_nvda = [145.0 - i * 0.6 for i in range(60)]
    spy_c = [580.0 + i * 0.2 for i in range(60)]
    q_cohr = _make_quote("COHR", up_cohr[-1], category="equity_optical")
    q_nvda = _make_quote("NVDA", down_nvda[-1], chg=-2.5, r5=-6.0, r20=-10.0, category="equity_ai")
    q_spy = _make_quote("SPY", spy_c[-1], category="index_etf")
    market = _make_snapshot(
        {
            "COHR": _make_series("COHR", up_cohr, category="equity_optical", quote=q_cohr),
            "NVDA": _make_series("NVDA", down_nvda, category="equity_ai", quote=q_nvda),
            "SPY": _make_series("SPY", spy_c, category="index_etf", quote=q_spy),
        },
        [q_cohr, q_nvda, q_spy],
    )
    mls = [
        _make_mainline("M1", "高速光模块", "COHR", "COHR:相干", score=86, accel=125.0, flip=105.0),
        _make_mainline("M2", "标普基准", "SPY", "SPY:标普500", score=72, accel=615.0, flip=575.0),
        _make_mainline("M3", "光通信延伸", "COHR", "COHR:相干", score=70, accel=125.0, flip=105.0),
        _make_mainline("M4", "宏观宽基", "SPY", "SPY:标普500", score=65, accel=615.0, flip=575.0),
        _make_mainline("M5", "景气观察", "COHR", "COHR:相干", score=60, accel=125.0, flip=105.0),
    ]
    setups = build_setups(
        mls,
        market,
        llm_setup_hints={"NVDA": {"alloc_pct": 0.0, "role_label": "0% 规避 / 严禁接刀"}},
    )
    nvda_s = next(s for s in setups if s.symbol == "NVDA")
    assert nvda_s.category == "avoid" and nvda_s.execution_status == "VETO_AVOID"

    meta = MetaInfo(
        updated_at="12-16 16:35 ET",
        updated_at_short="12-16 16:35 ET",
        updatedAt="12-16 16:35 ET",
        badge="盘后复盘",
        headline="芯片波动加大，重点进攻盯盘 NVDA 防守位不破维持进攻",
        plain_guide="今天光模块领涨，NVDA 防守位不破维持进攻节奏，继续重点进攻盯盘 NVDA。",
        market_brief="1. 光模块强势；2. 芯片内部分化；3. 美债平稳。",
        next_gate="明日 09:30 ET 开盘确认",
        regime="结构分化",
        stance="当前配置 12%（COHR 12%）",
        vix_note="温和",
        tnx_note="平稳",
        btc_note="震荡",
        self_review="ok",
        watch_gates=[
            WatchGate(symbol="COHR", op="hold_above", level=105.0),
            WatchGate(symbol="COHR", op="break_above", level=125.0),
        ],
    )
    cands = [_make_candidate(f"C{i}", f"板块{i}", "XLE:能源, XOM:埃克森") for i in range(1, 7)]
    st = _make_minimal_state(market, meta=meta, mainlines=mls, candidates=cands, setups=setups)
    repaired, report = audit_and_repair_state(st, _make_bundle(market))

    assert "维持进攻" not in repaired.meta.plain_guide
    assert "重点进攻盯盘 NVDA" not in repaired.meta.plain_guide
    assert "维持进攻" not in repaired.meta.headline
    assert "重点进攻盯盘 NVDA" not in repaired.meta.headline
    assert "COHR" in repaired.meta.plain_guide
    assert any("watch_gates" in r or "VETO_AVOID" in r or "首屏盯盘" in r for r in report.repairs)


# ---------------------------------------------------------------------------
# 3b. 淘汰板块与前排剧本冲突治理
# ---------------------------------------------------------------------------


def test_demote_sector_caps_same_theme_independent_peer_and_blocks_in_entry_zone():
    # BIIB 与 COHR 同为上升趋势，正常情况下 BIIB 处于均线附近买区且高分
    up_cohr = [85.0 + i * 0.45 for i in range(60)]
    up_biib = [150.0 + i * 0.55 for i in range(60)]
    spy_c = [580.0 + i * 0.15 for i in range(60)]

    q_cohr = _make_quote("COHR", up_cohr[-1], chg=0.9, r5=4.0, r20=10.0, category="equity_optical")
    q_biib = _make_quote("BIIB", up_biib[-1], chg=0.8, r5=4.5, r20=12.0, category="equity_biotech")
    q_spy = _make_quote("SPY", spy_c[-1], chg=0.2, r5=1.0, r20=2.5, category="index_etf")

    market = _make_snapshot(
        {
            "COHR": _make_series("COHR", up_cohr, category="equity_optical", quote=q_cohr),
            "BIIB": _make_series("BIIB", up_biib, name="百健制药", category="equity_biotech", quote=q_biib),
            "SPY": _make_series("SPY", spy_c, category="index_etf", quote=q_spy),
        },
        [q_cohr, q_biib, q_spy],
        valuations={
            "COHR": EquityValuation(
                forward_pe=22.0,
                historical_forward_pe=(26.0, 27.0, 28.0),
                source_url="https://finance.yahoo.com/quote/COHR/key-statistics/",
            ),
            "BIIB": EquityValuation(
                forward_pe=12.0,
                historical_forward_pe=(16.0, 17.0, 18.0),
                source_url="https://finance.yahoo.com/quote/BIIB/key-statistics/",
            ),
        },
    )
    mls = [_make_mainline("M1", "高速光模块", "COHR", "COHR:相干", score=78, accel=120.0, flip=104.0)]
    cands = [
        _make_candidate(
            "C3",
            "生物医药",
            "XBI:生物科技ETF, MRNA:莫德纳, LLY:礼来",
            tier="demote",
            tier_label="降级淘汰席",
            tone="terra",
            r5=-6.8,
            r20=-13.2,
        )
    ]

    # 无独立催化豁免：BIIB 不得给 IN_ENTRY_ZONE，分数封顶 <= 65，且不得排在主线锚点 COHR 之前
    setups = build_setups(
        mls,
        market,
        candidates=cands,
        llm_setup_hints={"BIIB": {"alloc_pct": 10.0, "catalyst_thesis": "形态温和修复，跟踪均线承接。"}},
    )
    by_sym = {s.symbol: s for s in setups}
    biib = by_sym["BIIB"]
    cohr = by_sym["COHR"]
    assert biib.execution_status == "ABOVE_ENTRY_ZONE_WAIT"
    assert biib.conviction_score is not None and biib.conviction_score <= 65
    assert "所属板块列降级席·防补跌封顶(≤65)" in biib.cap_reasons
    assert (biib.rank or 99) > (cohr.rank or 0)

    # 对照组：存在明确 FDA/临床独立事件催化豁免时，不触发降级席封顶
    setups_exempt = build_setups(
        mls,
        market,
        candidates=cands,
        llm_setup_hints={
            "BIIB": {
                "alloc_pct": 10.0,
                "catalyst_thesis": "核心新药获FDA获批且临床三期达标，具备独立事件催化。",
            }
        },
    )
    biib_ex = next(s for s in setups_exempt if s.symbol == "BIIB")
    assert "所属板块列降级席·防补跌封顶(≤65)" not in biib_ex.cap_reasons


# ---------------------------------------------------------------------------
# 3c. 证据负向极性校验
# ---------------------------------------------------------------------------


def test_negative_evidence_polarity_blocks_bullish_catalyst_support():
    up_nvda = [120.0 + i * 0.4 for i in range(60)]
    q_nvda = _make_quote("NVDA", up_nvda[-1], category="equity_ai")
    market = _make_snapshot({"NVDA": _make_series("NVDA", up_nvda, category="equity_ai", quote=q_nvda)}, [q_nvda])

    neg_url = "https://www.reuters.com/technology/nvda-denies-rumor-2026-12-16/"
    pos_url = "https://www.reuters.com/technology/nvda-blackwell-orders-surge-2026-12-16/"

    neg_news = RawWireItem(
        event_id="ev-neg-1",
        title="NVDA 否认与大厂签署 200 亿美元采购协议，称市场传闻不实",
        summary="英伟达官方辟谣称相关订单传闻不实，并取消原定合作说明会。",
        source="Reuters",
        lang="zh",
        pub_dt_utc=datetime(2026, 12, 16, 20, 0, tzinfo=timezone.utc),
        pub_date_cn="2026-12-16",
        link=neg_url,
        tag="AI芯片",
        importance=3,
        tier="wire",
    )
    pos_news = RawWireItem(
        event_id="ev-pos-1",
        title="NVDA Blackwell 数据中心 GPU 订单超预期，云厂商上调全年资本开支",
        summary="英伟达数据中心算力订单持续放量。",
        source="Reuters",
        lang="zh",
        pub_dt_utc=datetime(2026, 12, 16, 20, 10, tzinfo=timezone.utc),
        pub_date_cn="2026-12-16",
        link=pos_url,
        tag="AI芯片",
        importance=2,
        tier="wire",
    )

    # 1) _mainline_evidence: 仅有负向辟谣新闻时，禁止评为 company_catalyst_supported
    evs_only_neg = _mainline_evidence(
        "NVDA",
        neg_url,
        _make_bundle(market, research_items=[neg_news]),
        "NVDA:英伟达",
        "AI算力芯片 主攻",
    )
    neg_ev_items = [e for e in evs_only_neg if e.source_url == neg_url]
    for e in neg_ev_items:
        assert e.claim_support != "company_catalyst_supported"

    # 2) _mainline_evidence: 同时有负向辟谣与真实正向新闻时，优先选中真实正向新闻作为主催化证据
    evs_mixed = _mainline_evidence(
        "NVDA",
        neg_url,
        _make_bundle(market, research_items=[neg_news, pos_news]),
        "NVDA:英伟达",
        "AI算力芯片 主攻",
    )
    report_evs = [e for e in evs_mixed if e.kind == "report"]
    assert report_evs and report_evs[0].source_url == pos_url
    assert report_evs[0].claim_support == "company_catalyst_supported"

    # 3) auditor: _evaluate_mainline_citation 与 _audit_evidence_items 拦截辟谣/负向词
    src_idx = {
        neg_url: {
            "kind": "news",
            "title": neg_news.title,
            "summary": neg_news.summary,
            "text": f"{neg_news.title} {neg_news.summary}",
            "tag": "AI芯片",
            "event_date": "2026-12-16",
        },
        pos_url: {
            "kind": "news",
            "title": pos_news.title,
            "summary": pos_news.summary,
            "text": f"{pos_news.title} {pos_news.summary}",
            "tag": "AI芯片",
            "event_date": "2026-12-16",
        },
    }
    m_bull = _make_mainline(
        "M1",
        "AI算力芯片",
        "NVDA",
        "NVDA:英伟达",
        action="核心主攻",
        action_tone="sage",
        source_url=neg_url,
        evidence=[
            ResearchEvidence(
                kind="report",
                text=neg_news.title,
                source="Reuters",
                as_of="2026-12-16",
                source_url=neg_url,
                claim_support="company_catalyst_supported",
            )
        ],
    )
    cite = _evaluate_mainline_citation(m_bull, src_idx, set(), now_et_date=date(2026, 12, 16))
    assert cite.claim_support != "company_catalyst_supported"
    audited_ev = _audit_evidence_items(m_bull, src_idx, set(), now_et_date=date(2026, 12, 16))
    assert audited_ev[0].claim_support != "company_catalyst_supported"

    # 4) audit_and_repair_state: 主线 source_url 为辟谣新闻且无其他正向证据时，回退至行情锚而非把辟谣当主证据
    meta = MetaInfo(
        updated_at="12-16 16:35 ET",
        updated_at_short="12-16 16:35 ET",
        updatedAt="12-16 16:35 ET",
        badge="盘后复盘",
        headline="AI 算力链条保持活跃",
        plain_guide="盯紧 NVDA 关键位。",
        market_brief="1. 芯片走势平稳；2. 美债温和；3. 关注量能。",
        next_gate="明日 09:30 ET 开盘确认",
        regime="震荡上行",
        stance="当前 0% 空仓观望",
        vix_note="平稳",
        tnx_note="平稳",
        btc_note="平稳",
        self_review="ok",
    )
    mls_5 = [m_bull] + [
        _make_mainline(f"M{i}", f"主线{i}", "NVDA", "NVDA:英伟达", accel=155.0, flip=130.0)
        for i in range(2, 6)
    ]
    cands = [_make_candidate(f"C{i}", f"独立板块{i}", "XLE:能源, XOM:埃克森") for i in range(1, 7)]
    st = _make_minimal_state(market, meta=meta, mainlines=mls_5, candidates=cands)
    repaired, _ = audit_and_repair_state(st, _make_bundle(market, research_items=[neg_news]))
    rep_m1 = repaired.mainlines[0]
    assert rep_m1.citation_audit is not None
    assert rep_m1.citation_audit.claim_support != "company_catalyst_supported"
    assert rep_m1.source_url != neg_url  # 已回退到行情锚


# ---------------------------------------------------------------------------
# 3d. C1-C6 去重与标签卫检
# ---------------------------------------------------------------------------


def test_c1_c6_dedup_linked_mainline_and_tier_label_repeat_guard():
    # M5: 云算力基础设施与电力设备超跌反抽 (含 CRWV, VRT, GEV)
    # C1: 云算力基础设施 (linked_to="M5", 含 CRWV, NBIS, IREN — 仅共享 1 只 CRWV 且前缀相同)
    m5 = _make_mainline(
        "M5",
        "云算力基础设施与电力设备超跌反抽",
        "VRT",
        "VRT:维谛技术, GEV:GE Vernova, CRWV:CoreWeave",
        score=72,
    )
    m1 = _make_mainline("M1", "高速光模块", "COHR", "COHR:相干, LITE:Lumentum", score=86)
    mls = [
        m1,
        _make_mainline("M2", "存储芯片", "MU", "MU:美光, WDC:西数", score=82),
        _make_mainline("M3", "国防军工", "LMT", "LMT:洛克希德, RTX:雷神", score=78),
        _make_mainline("M4", "黄金贵金属", "GLD", "GLD:黄金ETF, NEM:纽蒙特", score=75),
        m5,
    ]

    dup_c1 = _make_candidate(
        "C1",
        "云算力基础设施",
        "CRWV:CoreWeave, NBIS:Nebius, IREN:Iris Energy",
        tier="watch",
        tier_label="突破观察席",
        linked_to="M5 云算力基础设施与电力设备超跌反抽",
    )
    repeat_label_c4 = _make_candidate(
        "C4",
        "生物医药创新药",
        "XBI:生物科技ETF, MRNA:莫德纳",
        tier="demote",
        tier_label="生物医药创新药",  # 复读板块名！
        tone="terra",
        linked_to="独立观察",
    )
    other_cands = [
        _make_candidate("C2", "网络安全零信任", "PANW:帕洛阿尔托, CRWD:CrowdStrike"),
        _make_candidate("C3", "传统油气能源", "XLE:能源ETF, XOM:埃克森美孚"),
        _make_candidate("C5", "公用事业电力", "XLU:公用事业ETF, CEG:星座能源"),
        _make_candidate("C6", "消费必需品防御", "XLP:必需消费ETF, COST:开市客"),
    ]
    fallback_pool = [
        _make_candidate("C7", "量子计算前沿", "IONQ:IonQ, RGTI:Rigetti"),
        _make_candidate("C8", "银行与金融板块", "XLF:金融ETF, JPM:摩根大通"),
    ]

    deduped = _deduplicate_candidates_against_mainlines(
        [dup_c1, other_cands[0], other_cands[1], repeat_label_c4, other_cands[2], other_cands[3]],
        mls,
        fallback_pool,
    )
    deduped_names = [c.name for c in deduped]
    assert "云算力基础设施" not in deduped_names
    assert "量子计算前沿" in deduped_names
    assert len(deduped) == 6

    # 验证 analyst.draft_to_state_response 与 state_machine.evolve_state 拦截 tier_label == name
    up_line = [100.0 + i * 0.3 for i in range(30)]
    q_cohr = _make_quote("COHR", up_line[-1], category="equity_optical")
    q_xbi = _make_quote("XBI", 90.0, chg=-1.5, r5=-7.0, r20=-14.0, category="sector_etf")
    q_mrna = _make_quote("MRNA", 45.0, chg=-2.0, r5=-8.0, r20=-15.0, category="equity_biotech")
    q_panw = _make_quote("PANW", 180.0, category="equity_cyber")
    q_crwd = _make_quote("CRWD", 320.0, category="equity_cyber")
    q_xle = _make_quote("XLE", 92.0, category="sector_etf")
    q_xom = _make_quote("XOM", 118.0, category="equity_energy")
    q_xlu = _make_quote("XLU", 78.0, category="sector_etf")
    q_ceg = _make_quote("CEG", 230.0, category="equity_power")
    q_xlp = _make_quote("XLP", 80.0, category="sector_etf")
    q_cost = _make_quote("COST", 900.0, category="equity_tech")
    q_ionq = _make_quote("IONQ", 30.0, category="equity_quantum")
    q_rgti = _make_quote("RGTI", 12.0, category="equity_quantum")

    all_quotes = [q_cohr, q_xbi, q_mrna, q_panw, q_crwd, q_xle, q_xom, q_xlu, q_ceg, q_xlp, q_cost, q_ionq, q_rgti]
    smap = {q.sym: _make_series(q.sym, up_line, quote=q) for q in all_quotes}
    market = _make_snapshot(smap, all_quotes)
    bundle = _make_bundle(
        market,
        research_items=[
            RawWireItem(
                event_id=f"ev-rt-{k}",
                title=f"COHR 光模块订单放量#{k}，AI 数据中心高速互联需求维持高景气",
                summary="高速光模块出货量超预期，龙头业绩兑现。",
                source="Reuters",
                lang="zh",
                pub_dt_utc=datetime(2026, 12, 16, 20, k, tzinfo=timezone.utc),
                pub_date_cn="2026-12-16",
                link=f"https://www.reuters.com/technology/cohr-optical-orders-{k}-2026-12-16/",
                tag="光通信",
                importance=2,
                tier="wire",
            )
            for k in range(1, 7)
        ],
    )

    draft = ResearchDraft(
        meta=_DraftMeta(
            market_brief=(
                "1. 盘后高速光模块龙头 COHR 延续放量走强，带动算力互联方向成为场内资金共识；"
                "2. 生物医药与创新药板块连续走弱跑输大盘，资金向高景气硬件及防御资产切换；"
                "3. 10 年期美债收益率窄幅震荡，暂未对高景气科技估值构成显著压制，关注次日常规盘量能承接。"
            ),
            badge="盘后复盘",
            headline="光模块延续强势，生物医药转弱",
            plain_guide="盯紧 COHR 主线节奏，规避走弱板块。",
            next_gate="明日 09:30 ET 开盘确认",
            regime="科技领涨",
            stance="当前 0% 空仓观望",
            vix_note="平稳",
            tnx_note="平稳",
            btc_note="震荡",
        ),
        mainlines=[
            _DraftMainline(
                id=m.id,
                title=m.title,
                action=m.action,
                action_tone=m.action_tone,
                score=m.score,
                status="主线运行",
                chain="需求 -> 订单 -> 业绩",
                stocks=m.stocks,
                anchor_sym="COHR",
                accel=115.0,
                flip=98.0,
                plain="跟踪核心趋势",
                summary="维持高景气",
                watch_points="盯紧量价",
                source_url="https://finance.yahoo.com/quote/COHR",
            )
            for m in mls
        ],
        candidates=[
            _DraftCandidate(
                id=f"C{i}",
                tier="demote" if i == 4 else "watch",
                tier_label="生物医药创新药" if i == 4 else "突破观察席",
                tone="terra" if i == 4 else "ochre",
                name="生物医药创新药" if i == 4 else f"独立主题{i}",
                linked_to="独立观察",
                stocks="XBI:生物科技ETF, MRNA:莫德纳" if i == 4 else "PANW:帕洛阿尔托, CRWD:CrowdStrike",
                plain="板块跟踪",
                rule="放量站稳确认",
                history_log="初始纳入",
            )
            for i in range(1, 7)
        ],
        linkage=[_DraftLinkage(pair="SPY/TLT", corr="0.1", tone="sage", why="利率稳定", signal="中性")],
        macro_notes=[_DraftMacroNote(chain_id="rate", feature="平稳", concern="通胀", plain="中性")],
        history_note=_DraftHistoryNote(
            title="盘后复盘",
            detail="跟踪主线轮动与候补席位标签卫检。",
            lesson="严禁候选标签复读板块名称。",
        ),
    )
    decision = GovernanceDecision(
        window="REBALANCE_WINDOW",
        market_session="AFTER_HOURS",
        is_holiday=False,
        holiday_name=None,
        allow_structural_rebalance=True,
        badge_suffix="盘后研究窗口",
        reason="test",
    )
    st_from_draft = draft_to_state_response(draft, bundle, decision)
    c4_draft = st_from_draft.candidates[3]
    assert c4_draft.tier_label != c4_draft.name
    assert c4_draft.tier_label != ""

    # 同样验证 state_machine.evolve_state 拦截 tier_label == name
    st_tampered = st_from_draft.model_copy(
        update={
            "candidates": [
                c.model_copy(update={"tier_label": c.name}) if idx == 3 else c
                for idx, c in enumerate(st_from_draft.candidates)
            ]
        }
    )
    evolved = evolve_state(st_tampered, None, decision, market.fetched_at_utc, market)
    assert evolved.candidates[3].tier_label != evolved.candidates[3].name
    assert evolved.candidates[3].tier_label != ""


# ---------------------------------------------------------------------------
# 3e. 红队关闭状态清洁（DISABLED_BY_CONFIG -> stale=False, basis_batch_id=None）
# ---------------------------------------------------------------------------


def test_red_team_disabled_by_config_clean_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("DESK_ENABLE_RED_TEAM_VERIFIER", "0")
    up_line = [100.0 + i * 0.4 for i in range(60)]
    syms = (
        "SPY", "QQQ", "SOXX", "NVDA", "COHR", "MU", "AVGO", "LMT", "XLE", "XLU",
        "GLD", "TLT", "AAPL", "MSFT", "TSM", "ASML", "AMD", "LITE", "PANW", "XLP",
        "AMZN", "GOOGL", "META", "CRWD", "CEG", "VST", "XOM", "CVX", "RTX", "GD",
    )
    quotes = [_make_quote(s, up_line[-1], category="index_etf" if s in ("SPY", "QQQ") else "equity_semi") for s in syms]
    smap = {
        q.sym: _make_series(
            q.sym,
            up_line,
            category="index_etf" if q.sym in ("SPY", "QQQ") else "equity_semi",
            quote=q,
        )
        for q in quotes
    }
    market = _make_snapshot(smap, quotes)
    macro_proxies = [
        MacroDimItem(
            chain_id=cid,  # type: ignore[arg-type]
            title=cid,
            tag="宏观",
            tone="sage",
            state="中性",
            wind="平稳",
            score=60,
            feature="平稳",
            concern="通胀",
            plain="中性",
            m1_label="指标1",
            m1_val="4.1%",
            m1_date="2026-12-16",
            m1_sub="日频",
            m2_label="指标2",
            m2_val="4.0%",
            m2_date="2026-12-16",
            m2_sub="日频",
            source_url="https://fred.stlouisfed.org/",
        )
        for cid in ("rate", "credit", "sentiment", "compute", "semi_demand")
    ]
    bundle = _make_bundle(
        market,
        research_items=[
            RawWireItem(
                event_id=f"ev-rt-{k}",
                title=f"COHR 光模块订单放量#{k}，AI 数据中心高速互联需求维持高景气",
                summary="高速光模块出货量超预期，龙头业绩兑现。",
                source="Reuters",
                lang="zh",
                pub_dt_utc=datetime(2026, 12, 16, 20, k, tzinfo=timezone.utc),
                pub_date_cn="2026-12-16",
                link=f"https://www.reuters.com/technology/cohr-optical-orders-{k}-2026-12-16/",
                tag="光通信",
                importance=2,
                tier="wire",
            )
            for k in range(1, 7)
        ],
    )
    bundle.primary.macro_proxies = macro_proxies
    bundle.primary.calendar_events = [
        CalendarEvent(
            day="2026-12-18",
            time="08:30 ET",
            title="宏观数据发布",
            tag="宏观日历",
            tone="ochre",
            desc="关注宏观数据变化。",
            source_url="https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
        )
    ]

    # 模拟上期存在 publish_batch_id 但无 red_team_review（即触发 DISABLED_BY_CONFIG）
    prev_state = _make_minimal_state(
        market,
        meta=MetaInfo(
            updated_at="12-15 16:35 ET",
            updated_at_short="12-15 16:35 ET",
            updatedAt="12-15 16:35 ET",
            badge="盘后复盘",
            headline="前一日复盘",
            plain_guide="前一日读盘。",
            market_brief="1. 前一日盘面；2. 美债平稳；3. 量能温和。",
            next_gate="次日 09:30 ET 开盘",
            regime="震荡",
            stance="当前 0% 空仓观望",
            vix_note="平稳",
            tnx_note="平稳",
            btc_note="平稳",
            self_review="ok",
        ),
        mainlines=[
            _make_mainline(f"M{i}", f"主线{i}", s, f"{s}:{s}", accel=135.0, flip=110.0)
            for i, s in enumerate(("COHR", "MU", "AVGO", "LMT", "XLE"), start=1)
        ],
        candidates=[_make_candidate(f"C{i}", f"板块{i}", "XLU:电力, GLD:黄金") for i in range(1, 7)],
    )
    from src.models.schemas import EvolutionSummary

    prev_state = prev_state.model_copy(
        update={
            "red_team_review": None,
            "evolution": EvolutionSummary(
                rules_version="2.3",
                scoring_basis="first_published_per_day",
                publish_batch_id="sync-20261215T160000",
                ledger_sha256="a" * 64,
                updated_at="2026-12-15 21:35 UTC+8",
                headline_summary="prev",
            ),
        }
    )
    state_file = tmp_path / "state.json"
    state_file.write_text(prev_state.model_dump_json(), encoding="utf-8")
    result = asyncio.run(
        run_research_cycle(
            bundle,
            use_llm=False,
            persist=False,
            state_path=state_file,
        )
    )
    rt_status = result.state.red_team_status
    assert rt_status is not None
    assert rt_status["status"] == "DISABLED_BY_CONFIG"
    assert rt_status["stale"] is False
    assert rt_status["basis_batch_id"] is None


# ---------------------------------------------------------------------------
# 4. 激活历史已结剧本「实盘纪律限价买区」对照统计（只读幂等回填）
# ---------------------------------------------------------------------------


def test_historical_graded_setup_long_disciplined_limit_backfill_readonly_and_idempotent():
    # 构造 4 个交易日 K 线：recorded_date=2026-12-10，后续 3 期：12-11, 12-14, 12-15
    dates = ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"]

    # A: AAPL entry_zone="$340.11–$355.27"，bar 1 开 358、低 352（<= 355.27 限价成交），bar 2 冲高 372 触目标
    ser_aapl = SymbolSeries(
        spec=SYMBOL_SPEC_MAP["AAPL"],
        dates=dates,
        opens=[348.0, 354.0, 358.0, 360.0, 366.0],
        highs=[352.0, 356.0, 362.0, 375.0, 374.0],
        lows=[345.0, 350.0, 352.0, 358.0, 364.0],
        closes=[350.0, 355.0, 360.0, 372.0, 370.0],
        adj_closes=[350.0, 355.0, 360.0, 372.0, 370.0],
        volumes=[2_000_000.0] * 5,
        quote=_make_quote("AAPL", 370.0),
    )
    # B: MSFT entry_zone="回踩承接 $96.04–$96.19"，bar 1 开 99.0、低 98.0（高于 96.19 -> SKIPPED_ABOVE_ZONE）
    ser_msft = SymbolSeries(
        spec=SYMBOL_SPEC_MAP["MSFT"],
        dates=dates,
        opens=[95.0, 96.0, 99.0, 100.0, 101.0],
        highs=[97.0, 98.0, 101.0, 102.0, 103.0],
        lows=[94.5, 95.5, 98.0, 99.0, 100.0],
        closes=[96.0, 97.5, 100.0, 101.0, 102.0],
        adj_closes=[96.0, 97.5, 100.0, 101.0, 102.0],
        volumes=[2_000_000.0] * 5,
        quote=_make_quote("MSFT", 102.0),
    )
    # C: AVGO 单点无区间 "忌追高 · 待回踩 BBI $430.61" -> 必须排除
    ser_avgo = SymbolSeries(
        spec=SYMBOL_SPEC_MAP["AVGO"],
        dates=dates,
        opens=[435.0, 440.0, 432.0, 436.0, 442.0],
        highs=[442.0, 445.0, 438.0, 442.0, 448.0],
        lows=[430.0, 436.0, 428.0, 433.0, 439.0],
        closes=[438.0, 442.0, 435.0, 440.0, 445.0],
        adj_closes=[438.0, 442.0, 435.0, 440.0, 445.0],
        volumes=[2_000_000.0] * 5,
        quote=_make_quote("AVGO", 445.0),
    )
    # D: NVDA 禁手回避带区间 "禁手回避 · $50.00–$55.00" -> 必须排除
    ser_nvda = SymbolSeries(
        spec=SYMBOL_SPEC_MAP["NVDA"],
        dates=dates,
        opens=[52.0, 53.0, 52.0, 54.0, 55.0],
        highs=[54.0, 55.0, 54.0, 56.0, 57.0],
        lows=[51.0, 52.0, 51.0, 53.0, 54.0],
        closes=[53.0, 54.0, 53.0, 55.0, 56.0],
        adj_closes=[53.0, 54.0, 53.0, 55.0, 56.0],
        volumes=[2_000_000.0] * 5,
        quote=_make_quote("NVDA", 56.0),
    )
    ser_spy = SymbolSeries(
        spec=SYMBOL_SPEC_MAP["SPY"],
        dates=dates,
        opens=[580.0, 581.0, 582.0, 583.0, 584.0],
        highs=[582.0, 583.0, 584.0, 585.0, 586.0],
        lows=[579.0, 580.0, 581.0, 582.0, 583.0],
        closes=[581.0, 582.0, 583.0, 584.0, 585.0],
        adj_closes=[581.0, 582.0, 583.0, 584.0, 585.0],
        volumes=[5_000_000.0] * 5,
        quote=_make_quote("SPY", 585.0, category="index_etf"),
    )
    market = _make_snapshot(
        {"AAPL": ser_aapl, "MSFT": ser_msft, "AVGO": ser_avgo, "NVDA": ser_nvda, "SPY": ser_spy},
        [ser_aapl.quote, ser_msft.quote, ser_avgo.quote, ser_nvda.quote, ser_spy.quote],  # type: ignore[list-item]
        now_utc=datetime(2026, 12, 16, 22, 0, tzinfo=timezone.utc),
    )

    def _legacy_graded(sym: str, entry_px: float, stop_px: float, tgt_px: float, h_tgt: float, exit_px: float, ret: float, outcome: str, entry_zone: str):
        return {
            "call_id": f"2026-12-10:setup_long:{sym}",
            "signal_key": f"2026-12-10:setup:{sym}",
            "recorded_date": "2026-12-10",
            "evaluated_date": "2026-12-15",
            "kind": "setup_long",
            "playbook_key": "leader_momentum",
            "symbol": sym,
            "label": f"#1 {sym}",
            "stance": "B级 · 右侧试错观察",
            "tone": "sage",
            "position_pct": 10.0,
            "conviction_tier": "B",
            "entry_price": entry_px,
            "stop_price": stop_px,
            "target_price": tgt_px,
            "horizon_target_price": h_tgt,
            "exit_price": exit_px,
            "return_pct": ret,
            "excess_vs_spy_pct": round(ret - 0.52, 2),
            "outcome": outcome,
            "status": "graded",
            "rules_version": "2.3",
            "scoring_role": "primary_first_call",
            "entry_zone": entry_zone,
            # 历史台账缺失 buy_zone_high，且 disciplined_execution_status 为 NO_BUY_ZONE 或缺失
            "buy_zone_high": None,
            "disciplined_execution_status": "NO_BUY_ZONE",
            "fixed_horizon_return_pct": ret,
        }

    legacy_entries = [
        _legacy_graded("AAPL", 355.0, 335.0, 390.0, 370.0, 370.0, 4.23, "WIN", "$340.11–$355.27"),
        _legacy_graded("MSFT", 97.5, 92.0, 110.0, 105.0, 102.0, 4.62, "WIN", "回踩承接 $96.04–$96.19"),
        _legacy_graded("AVGO", 442.0, 420.0, 480.0, 465.0, 445.0, 0.68, "NEUTRAL", "忌追高 · 待回踩 BBI $430.61"),
        _legacy_graded("NVDA", 54.0, 49.0, 62.0, 59.0, 56.0, 3.70, "WIN", "禁手回避 · $50.00–$55.00"),
    ]

    summary_before, cal_before = _compute_calibrations_and_summary(
        now_utc=market.fetched_at_utc,
        live_entries=legacy_entries,
        replay_entries=[],
    )
    assert summary_before.live_disciplined_limit is not None
    assert summary_before.live_disciplined_limit.total == 0

    backfilled = recalculate_ledger_entries(legacy_entries, market, force_all=False)
    by_sym = {e["symbol"]: e for e in backfilled}

    # 1) AAPL 解析区间上沿 355.27，日内回踩 352 <= 355.27 -> FILLED_IN_ZONE，次日触及 370 -> WIN
    assert by_sym["AAPL"]["buy_zone_high"] == pytest.approx(355.27)
    assert by_sym["AAPL"]["disciplined_execution_status"] == "FILLED_IN_ZONE"
    assert by_sym["AAPL"]["disciplined_entry_price"] == pytest.approx(355.27)
    assert by_sym["AAPL"]["disciplined_outcome"] == "WIN"
    assert by_sym["AAPL"]["disciplined_return_pct"] is not None and by_sym["AAPL"]["disciplined_return_pct"] > 0

    # 2) MSFT 解析区间上沿 96.19，bar 1 low 98.0 > 96.19 -> SKIPPED_ABOVE_ZONE
    assert by_sym["MSFT"]["buy_zone_high"] == pytest.approx(96.19)
    assert by_sym["MSFT"]["disciplined_execution_status"] == "SKIPPED_ABOVE_ZONE"

    # 3) AVGO 单点无区间 & NVDA 禁手回避 -> 排除，保持 buy_zone_high=None
    assert by_sym["AVGO"]["buy_zone_high"] is None
    assert by_sym["AVGO"]["disciplined_execution_status"] == "NO_BUY_ZONE"
    assert by_sym["NVDA"]["buy_zone_high"] is None
    assert by_sym["NVDA"]["disciplined_execution_status"] == "NO_BUY_ZONE"

    # 4) 主轨胜率与战法校准权重绝对不变
    for orig, upd in zip(legacy_entries, backfilled):
        assert upd["outcome"] == orig["outcome"]
        assert upd["return_pct"] == orig["return_pct"]
        assert upd["exit_price"] == orig["exit_price"]
        assert upd["excess_vs_spy_pct"] == orig["excess_vs_spy_pct"]

    summary_after, cal_after = _compute_calibrations_and_summary(
        now_utc=market.fetched_at_utc,
        live_entries=backfilled,
        replay_entries=[],
    )
    assert summary_after.live_win_rate_pct == summary_before.live_win_rate_pct
    assert cal_after == cal_before
    assert summary_after.live_disciplined_limit is not None
    assert summary_after.live_disciplined_limit.total == 1
    assert summary_after.live_disciplined_limit.wins == 1
    assert summary_after.skipped_above_zone_count == 1

    # 5) 幂等性验证：二次调用输出完全一致
    backfilled_twice = recalculate_ledger_entries(backfilled, market, force_all=False)
    assert backfilled_twice == backfilled
