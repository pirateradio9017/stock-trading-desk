"""Regression tests for Batch 2: CoT-in-Schema, deterministic zombie eviction, SEC 8-K hygiene, dual-track ledger, and GEM/TSMOM cross-check."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from src.config import SYMBOL_SPEC_MAP, SymbolSpec
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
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
    StateResponse,
)
from src.research import load_scout_us_bridge
from src.research.analyst import ResearchDraft, _compact_json_schema
from src.research.auditor import (
    _evaluate_mainline_citation,
    _sort_same_day_next_gate_segments,
    audit_and_repair_state,
)
from src.research.evolution import _compute_calibrations_and_summary, _grade_single_entry
from src.research.macro_regime_signals import build_macro_regime_signals
from src.research.setups import build_setups
from src.research.state_machine import GovernanceDecision, evolve_state


def _make_series(
    sym: str,
    closes: list[float],
    *,
    category: str = "equity_semi",
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    volumes: list[float] | None = None,
    adj_closes: list[float] | None = None,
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
    spec = SYMBOL_SPEC_MAP.get(sym) or SymbolSpec(sym=sym, name=sym, category=category)
    return SymbolSeries(
        spec=spec,
        dates=dates,
        opens=opens if opens is not None else list(closes),
        highs=highs if highs is not None else [c * 1.015 for c in closes],
        lows=lows if lows is not None else [c * 0.985 for c in closes],
        closes=list(closes),
        adj_closes=adj_closes if adj_closes is not None else list(closes),
        volumes=volumes if volumes is not None else [2_000_000.0] * n,
        quote=quote,
    )


def _make_quote(
    sym: str,
    price: float,
    *,
    chg: float = 1.0,
    r5: float = 3.0,
    r20: float = 6.0,
    ah_price: float | None = None,
    ah_chg: float | None = None,
    ah_session: str | None = None,
    ts_utc: str = "2026-12-16T21:30:00Z",
) -> QuoteItem:
    spec = SYMBOL_SPEC_MAP.get(sym)
    return QuoteItem(
        sym=sym,
        name=spec.name if spec else sym,
        category=spec.category if spec else "equity_semi",
        region="US",
        price=price,
        chg=chg,
        r5=r5,
        r20=r20,
        ahPrice=ah_price,
        ahChg=ah_chg,
        ahSession=ah_session,
        tsUtc=ts_utc,
        source="Yahoo",
    )


def _make_snapshot(
    series_map: dict[str, SymbolSeries],
    quotes: list[QuoteItem],
    *,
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
        symbol_sparks={s: [100.0 + i * 0.5 for i in range(11)] for s in series_map},
        spark_labels=[f"D{i}" for i in range(11)],
        rotation_assets=[
            RotationAsset(sym=s, name=s, group="AI", r5=3.0, r20=6.0)
            for s in ("NVDA", "AVGO", "MU", "COHR", "SPY")
        ],
        corr_labels=["SPY", "QQQ", "TLT", "GLD", "VIX", "BTC"],
        corr_matrix=[[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)],
        corr_samples=[[20] * 6 for _ in range(6)],
        linkage_trend=LinkageTrend(
            labels=["D1", "D2", "D3", "D4", "D5"],
            series=[
                LinkageTrendSeries(sym="SPY", label="标普", values=[0.0, 0.5, 1.0, 1.2, 1.5]),
                LinkageTrendSeries(sym="TLT", label="长债", values=[0.0, -0.2, 0.1, 0.3, 0.4]),
            ],
        ),
        valuations={},
    )


def _make_mainline(
    mid: str,
    title: str,
    anchor: str,
    stocks: str,
    score: int,
    *,
    tone: str = "sage",
    url: str = "https://finance.yahoo.com/quote/NVDA",
    chain: str = "事件催化 | 板块映射 | 资金承接 | 关键位验证",
    plain: str = "测试主线判断。",
    summary: str = "测试主线补充。",
    reasoning: MainlineReasoning | None = None,
) -> MainlineItem:
    return MainlineItem(
        id=mid,
        title=title,
        action="核心主攻 · 跟踪" if tone == "sage" else ("全线走弱待淘汰" if tone == "terra" else "观察"),
        action_tone=tone,  # type: ignore[arg-type]
        first_seen="2026-12-10",
        score=score,
        status=f"[First_seen: 2026-12-10 | Score: {score}] 测试状态",
        chain=chain,
        stocks=stocks,
        anchor_sym=anchor,
        accel=120.0,
        flip=90.0,
        ruler_status="anchored",
        spark=[100.0 + i for i in range(11)],
        plain=plain,
        summary=summary,
        watch_points="盯紧量价配合",
        source_url=url,
        reasoning=reasoning,
    )


def _make_state(
    mainlines: list[MainlineItem],
    candidates: list[CandidateItem],
    *,
    next_gate: str = "08:30 ET 零售销售 → 09:30 ET 常规开盘 → 09:00 ET Bowman 讲话",
) -> StateResponse:
    macro = [
        MacroDimItem(
            chain_id=cid,  # type: ignore[arg-type]
            title=cid,
            state="正常",
            wind="中性",
            score=60,
            feature="f",
            concern="c",
            plain="p",
            m1_label="m1",
            m1_val="1",
            m1_date="2026-12-16",
            m1_sub="s",
            m2_label="m2",
            m2_val="2",
            m2_date="2026-12-16",
            m2_sub="s",
            source_url="https://fred.stlouisfed.org/series/DGS10",
        )
        for cid in ("rate", "credit", "sentiment", "compute", "semi_demand")
    ]
    return StateResponse(
        serverSyncedAt="2026/12/16 21:35 UTC+8",
        meta=MetaInfo(
            updated_at="12-16 16:35 ET",
            updated_at_short="12-16 16:35 ET",
            updatedAt="12-16 16:35 ET",
            badge="测试",
            headline="测试头图",
            plain_guide="测试导读",
            next_gate=next_gate,
            regime="震荡",
            stance="聚焦主线",
            vix_note="v",
            tnx_note="t",
            btc_note="b",
            self_review="待审",
        ),
        mainlines=mainlines,
        candidates=candidates,
        linkage=[
            LinkageStory(pair=f"P{i}", corr="0.2", tone="slate", why="w", signal="s")
            for i in range(4)
        ],
        macro=macro,
        calendar=[
            CalendarEvent(
                day="2026-12-17",
                time="08:30 ET",
                title="初请失业金",
                tag="宏观",
                tone="ochre",
                desc="周度初请数据",
                source_url="https://www.bls.gov/schedule/news_release/",
            )
        ],
        history=[
            HistoryEntry(
                time="2026-12-16 21:35 UTC+8",
                type="主线复盘",
                tone="sage",
                title="初始化",
                detail="明细",
                lesson="纪律",
            )
        ],
        analytics=AnalyticsData(
            sparkLabels=[f"D{i}" for i in range(11)],
            rotationAssets=[
                RotationAsset(sym=s, name=s, group="AI", r5=3.0, r20=6.0)
                for s in ("NVDA", "AVGO", "MU", "COHR", "SPY")
            ],
            corrLabels=["SPY", "QQQ", "TLT", "GLD", "VIX", "BTC"],
            corrMatrix=[[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)],
            corrSamples=[[20] * 6 for _ in range(6)],
            linkageTrend=LinkageTrend(
                labels=["D1", "D2", "D3", "D4", "D5"],
                series=[
                    LinkageTrendSeries(sym="SPY", label="标普", values=[0.0, 0.5, 1.0, 1.2, 1.5]),
                    LinkageTrendSeries(sym="TLT", label="长债", values=[0.0, -0.2, 0.1, 0.3, 0.4]),
                ],
            ),
        ),
    )


# ---------------------------------------------------------------------------
# B2-1: CoT-in-Schema ordering for non-thinking deepseek-flash
# ---------------------------------------------------------------------------


def test_b2_1_cot_in_schema_orders_evidence_before_score_and_meta() -> None:
    schema_obj = json.loads(_compact_json_schema(ResearchDraft))
    top_keys = list(schema_obj["properties"].keys())
    assert top_keys.index("macro_notes") < top_keys.index("mainlines") < top_keys.index("meta")
    assert top_keys.index("setup_picks") < top_keys.index("meta")

    ml_props = list(schema_obj["$defs"]["_DraftMainline"]["properties"].keys())
    for evidence_field in ("anchor_sym", "stocks", "source_url", "chain", "reasoning"):
        assert ml_props.index(evidence_field) < ml_props.index("score"), f"{evidence_field} must precede score"
        assert ml_props.index(evidence_field) < ml_props.index("action"), f"{evidence_field} must precede action"


# ---------------------------------------------------------------------------
# B2-2: Deterministic <45 zombie eviction + 12-slot protection + linked_to + next_gate
# ---------------------------------------------------------------------------


def test_b2_2_rebalance_deterministically_evicts_zombie_mainline_and_backfills_healthy_basket() -> None:
    up_closes = [100.0 + i * 0.9 for i in range(40)]
    flat_closes = [100.0 + i * 0.05 for i in range(40)]
    down_closes = [130.0 - i * 1.1 for i in range(40)]

    smap = {
        "SPY": _make_series("SPY", flat_closes, category="index_etf"),
        "NVDA": _make_series("NVDA", up_closes),
        "AVGO": _make_series("AVGO", up_closes),
        "AMD": _make_series("AMD", up_closes),
        "MU": _make_series("MU", up_closes),
        "WDC": _make_series("WDC", up_closes),
        "STX": _make_series("STX", up_closes),
        "COHR": _make_series("COHR", up_closes),
        "LITE": _make_series("LITE", up_closes),
        "ANET": _make_series("ANET", up_closes),
        "CRWD": _make_series("CRWD", up_closes),
        "PANW": _make_series("PANW", up_closes),
        "FTNT": _make_series("FTNT", up_closes),
        # Zombie M5 gold basket: all down, below BBI
        "GLD": _make_series("GLD", down_closes, category="commodity_etf"),
        "GDX": _make_series("GDX", down_closes, category="commodity_etf"),
        "NEM": _make_series("NEM", down_closes, category="equity_metals"),
        # Healthy non-overlapping rotation theme: 晶圆制造与半导体设备 (TSM, ASML, AMAT, LRCX)
        "TSM": _make_series("TSM", [150.0 + i * 1.5 for i in range(40)]),
        "ASML": _make_series("ASML", [900.0 + i * 8.0 for i in range(40)]),
        "AMAT": _make_series("AMAT", [180.0 + i * 1.6 for i in range(40)]),
        "LRCX": _make_series("LRCX", [80.0 + i * 0.9 for i in range(40)]),
    }
    quotes = [
        _make_quote(sym, float(ser.closes[-1]), chg=1.5 if sym not in ("GLD", "GDX", "NEM") else -2.5, r5=6.0 if sym not in ("GLD", "GDX", "NEM", "SPY") else (-5.0 if sym in ("GLD", "GDX", "NEM") else 0.2), r20=12.0 if sym not in ("GLD", "GDX", "NEM", "SPY") else (-10.0 if sym in ("GLD", "GDX", "NEM") else 0.5))
        for sym, ser in smap.items()
    ]
    market = _make_snapshot(smap, quotes)

    mls = [
        _make_mainline("M1", "芯片计算", "NVDA", "NVDA:英伟达, AVGO:博通, AMD:超威", 88),
        _make_mainline("M2", "存储硬件", "MU", "MU:美光, WDC:西部数据, STX:希捷", 82),
        _make_mainline("M3", "光模块互联", "COHR", "COHR:高意, LITE:Lumentum, ANET:Arista", 76),
        _make_mainline("M4", "网络安全", "CRWD", "CRWD:CrowdStrike, PANW:派拓, FTNT:飞塔", 68),
        _make_mainline("M5", "黄金避险", "GDX", "GDX:金矿ETF, GLD:黄金ETF, NEM:纽蒙特", 22, tone="terra"),
    ]
    cands = [
        CandidateItem(
            id=f"C{i}",
            tier="watch",
            tier_label="强化跟踪",
            tone="ochre",
            name=f"候补{i}",
            linked_to="独立观察",
            stocks="XOM:埃克森, CVX:雪佛龙",
            r5=1.0,
            r20=2.0,
            plain="观察",
            rule="突破确认",
            first_seen="2026-12-10",
            history_log="init",
        )
        for i in range(1, 7)
    ]
    prev_state = _make_state(mls, cands)
    draft_state = _make_state(mls, cands)
    decision = GovernanceDecision(
        window="REBALANCE_WINDOW",
        market_session="AFTER_HOURS",
        allow_structural_rebalance=True,
        is_holiday=False,
        holiday_name=None,
        reason="盘后调仓窗测试",
        badge_suffix="盘后研究评估窗口",
    )
    evolved = evolve_state(draft_state, prev_state, decision, market.fetched_at_utc, market)
    anchors = [m.anchor_sym for m in evolved.mainlines]
    assert "GDX" not in anchors, f"Zombie GDX mainline should be evicted in REBALANCE_WINDOW, got {anchors}"
    assert any(a in {"TSM", "ASML", "AMAT", "LRCX"} for a in anchors), f"Expected fab/equip replacement, got {anchors}"
    assert all(m.score >= 45 for m in evolved.mainlines)


def test_b2_2_build_setups_does_not_reserve_slot_for_zombie_mainline() -> None:
    up = [100.0 + i * 0.8 for i in range(45)]
    dn = [140.0 - i * 1.4 for i in range(45)]
    strong_syms = ["NVDA", "AVGO", "MU", "WDC", "COHR", "ANET", "CRWD", "PANW", "TSM", "ASML", "AMAT", "LRCX", "AMD"]
    smap = {"SPY": _make_series("SPY", [100.0 + i * 0.2 for i in range(45)], category="index_etf")}
    for s in strong_syms:
        smap[s] = _make_series(s, up)
    smap["GDX"] = _make_series("GDX", dn, category="commodity_etf")
    smap["NEM"] = _make_series("NEM", dn, category="equity_metals")
    quotes = [
        _make_quote(s, float(ser.closes[-1]), chg=1.2 if s not in ("GDX", "NEM") else -3.0, r5=4.0 if s not in ("GDX", "NEM") else -6.0)
        for s, ser in smap.items()
    ]
    market = _make_snapshot(smap, quotes)
    mls = [
        _make_mainline("M1", "算力", "NVDA", "NVDA:英伟达, AVGO:博通, AMD:超威, TSM:台积电", 90),
        _make_mainline("M2", "存储", "MU", "MU:美光, WDC:西部数据", 84),
        _make_mainline("M3", "光模块", "COHR", "COHR:高意, ANET:Arista", 78),
        _make_mainline("M4", "设备与网安", "CRWD", "CRWD:CrowdStrike, PANW:派拓, ASML:阿斯麦, AMAT:应材, LRCX:泛林", 72),
        _make_mainline("M5", "黄金僵尸", "GDX", "GDX:金矿, NEM:纽蒙特", 18, tone="terra"),
    ]
    setups = build_setups(mls, market, macro_budget_pct=70, max_items=6)
    # Only 1 contrast avoid card max (step 3); zombie M5 must not consume an active-mainline guaranteed slot ahead of A/B leaders
    non_avoid = [s for s in setups if s.category != "avoid" and s.conviction_tier != "D"]
    assert len(non_avoid) >= 5
    assert all(s.symbol != "NEM" for s in setups)


def test_b2_2_next_gate_chronological_sort_and_candidate_linked_to_repair() -> None:
    fixed, changed = _sort_same_day_next_gate_segments(
        "08:30 ET 零售销售 → 09:30 ET 常规开盘 → 09:00 ET Bowman 讲话"
    )
    assert changed is True
    assert fixed == "08:30 ET 零售销售 → 09:00 ET Bowman 讲话 → 09:30 ET 常规开盘"

    # Cross-day should stay intact
    fixed2, changed2 = _sort_same_day_next_gate_segments(
        "12-16 16:00 ET 盘后LEN财报 → 12-17 08:30 ET 初请失业金"
    )
    assert changed2 is False
    assert fixed2 == "12-16 16:00 ET 盘后LEN财报 → 12-17 08:30 ET 初请失业金"


# ---------------------------------------------------------------------------
# B2-3: Routine / stale (>14d) 8-K demotion + M3 evidence promotion unlock
# ---------------------------------------------------------------------------


def test_b2_3_routine_and_stale_8k_demoted_while_real_catalysts_pass() -> None:
    now_d = date(2026, 12, 16)
    m_mu = _make_mainline("M1", "存储", "MU", "MU:美光, WDC:西部数据", 85, url="https://www.sec.gov/mu-old-8k")
    m_mrvl = _make_mainline("M2", "ASIC", "AVGO", "AVGO:博通, MRVL:迈威尔", 82, url="https://www.sec.gov/mrvl-div-8k")
    m_lite = _make_mainline("M3", "光模块", "COHR", "COHR:高意, LITE:Lumentum", 80, url="https://www.sec.gov/lite-425")
    m_nvda = _make_mainline("M4", "算力", "NVDA", "NVDA:英伟达, AMD:超威", 88, url="https://www.sec.gov/nvda-earn-8k")

    src_idx = {
        "https://www.sec.gov/mu-old-8k": {
            "kind": "sec_filing",
            "sym": "MU",
            "form": "8-K",
            "event_date": "2026-11-05",
            "title": "MU 8-K",
            "excerpt": "Item 5.02 appointed director to the Board of Directors.",
            "text": "MU 8-K 5.02 appointed director to the Board of Directors.",
        },
        "https://www.sec.gov/mrvl-div-8k": {
            "kind": "sec_filing",
            "sym": "MRVL",
            "form": "8-K",
            "event_date": "2026-12-10",
            "title": "MRVL 8-K",
            "excerpt": "Board of Directors declared the payment of its quarterly dividend of $0.06 per share.",
            "text": "MRVL 8-K 8.01 declared the payment of its quarterly dividend of $0.06 per share.",
        },
        "https://www.sec.gov/lite-425": {
            "kind": "sec_filing",
            "sym": "LITE",
            "form": "425",
            "event_date": "2026-12-14",
            "title": "LITE 425",
            "excerpt": "Filed by Lumentum Holdings Inc. Pursuant to Rule 425 merger communication.",
            "text": "LITE 425 Filed by Lumentum Holdings Inc. Pursuant to Rule 425 merger communication.",
        },
        "https://www.sec.gov/nvda-earn-8k": {
            "kind": "sec_filing",
            "sym": "NVDA",
            "form": "8-K",
            "event_date": "2026-12-12",
            "title": "NVDA 8-K",
            "excerpt": "Item 2.02 Results of Operations and Financial Condition quarterly earnings release.",
            "text": "NVDA 8-K 2.02 Results of Operations and Financial Condition quarterly earnings release.",
        },
    }

    assert _evaluate_mainline_citation(m_mu, src_idx, set(), now_et_date=now_d).claim_support == "market_reference_only"
    assert _evaluate_mainline_citation(m_mrvl, src_idx, set(), now_et_date=now_d).claim_support == "market_reference_only"
    assert _evaluate_mainline_citation(m_lite, src_idx, set(), now_et_date=now_d).claim_support == "company_catalyst_supported"
    assert _evaluate_mainline_citation(m_nvda, src_idx, set(), now_et_date=now_d).claim_support == "company_catalyst_supported"


def test_b2_3_auditor_unlocks_m3_promotion_over_numeric_conflict_flash_news_and_repairs_linked_to() -> None:
    now_utc = datetime(2026, 12, 16, 13, 15, tzinfo=timezone.utc)
    up = [100.0 + i * 0.5 for i in range(30)]
    syms = [
        "SPY", "QQQ", "TLT", "GLD", "NVDA", "AVGO", "MU", "WDC", "COHR", "LITE", "ANET",
        "ORCL", "CRWV", "GDX", "NEM", "VST", "GEV", "XOM", "CVX", "KTOS", "RKLB", "PANW",
        "CRWD", "DDOG", "SNOW", "IONQ", "RGTI",
    ]
    smap = {s: _make_series(s, up) for s in syms}
    quotes = [_make_quote(s, float(smap[s].closes[-1]), ts_utc="2026-12-16T13:10:00Z") for s in syms]
    market = _make_snapshot(smap, quotes, now_utc=now_utc, session="PRE_MARKET")

    flash_url = "https://wallstreetcn.com/livenews/3216253"
    lite_url = "https://www.sec.gov/Archives/edgar/data/1633978/lite-425.htm"
    m3 = _make_mainline(
        "M3",
        "光模块与高速互联领跑",
        "COHR",
        "COHR:高意, LITE:Lumentum, ANET:Arista",
        81,
        url=flash_url,
        plain="COHR营收增22%，ROE达152%，领跑光模块。",
        reasoning=MainlineReasoning(
            hypothesis="光模块需求高增",
            confirmation="放量突破",
            invalidation="跌破BBI",
            uncertainty="估值波动",
            evidence=[
                ResearchEvidence(
                    kind="filing",
                    text="LITE 提交 425 并购沟通申报。要点：Filed by Lumentum Holdings Inc. Pursuant to Rule 425.",
                    source="SEC EDGAR",
                    as_of="2026-12-14",
                    source_url=lite_url,
                    url_valid=True,
                    source_traceable="current_cycle",
                    claim_support="company_catalyst_supported",
                )
            ],
        ),
    )
    mls = [
        _make_mainline("M1", "存储硬件", "MU", "MU:美光, WDC:西部数据", 90, url="https://finance.yahoo.com/quote/MU"),
        _make_mainline("M2", "定制ASIC", "AVGO", "AVGO:博通, NVDA:英伟达", 85, url="https://finance.yahoo.com/quote/AVGO"),
        m3,
        _make_mainline("M4", "云算力", "ORCL", "ORCL:甲骨文, CRWV:CoreWeave", 48, url="https://finance.yahoo.com/quote/ORCL"),
        _make_mainline("M5", "黄金避险", "GDX", "GDX:金矿, NEM:纽蒙特", 18, tone="terra", url="https://finance.yahoo.com/quote/GDX"),
    ]
    cands = [
        CandidateItem(id="C1", tier="watch", tier_label="强化跟踪", tone="ochre", name="网络安全", linked_to="独立观察", stocks="PANW:派拓, CRWD:CrowdStrike", r5=1.0, r20=2.0, plain="p", rule="r", first_seen="2026-12-10", history_log="h"),
        CandidateItem(id="C2", tier="watch", tier_label="强化跟踪", tone="ochre", name="公用事业与发电", linked_to="M5", stocks="VST:Vistra, GEV:GE Vernova", r5=1.0, r20=2.0, plain="p", rule="r", first_seen="2026-12-10", history_log="h"),
        CandidateItem(id="C3", tier="watch", tier_label="强化跟踪", tone="ochre", name="量子计算", linked_to="独立观察", stocks="IONQ:IonQ, RGTI:Rigetti", r5=1.0, r20=2.0, plain="p", rule="r", first_seen="2026-12-10", history_log="h"),
        CandidateItem(id="C4", tier="watch", tier_label="强化跟踪", tone="ochre", name="能源油气", linked_to="M5", stocks="XOM:埃克森, CVX:雪佛龙", r5=1.0, r20=2.0, plain="p", rule="r", first_seen="2026-12-10", history_log="h"),
        CandidateItem(id="C5", tier="watch", tier_label="强化跟踪", tone="ochre", name="商业航天国防", linked_to="M5", stocks="KTOS:Kratos, RKLB:RocketLab", r5=1.0, r20=2.0, plain="p", rule="r", first_seen="2026-12-10", history_log="h"),
        CandidateItem(id="C6", tier="watch", tier_label="强化跟踪", tone="ochre", name="云软件", linked_to="独立观察", stocks="DDOG:Datadog, SNOW:Snowflake", r5=1.0, r20=2.0, plain="p", rule="r", first_seen="2026-12-10", history_log="h"),
    ]
    state = _make_state(mls, cands)

    sec_filing = SimpleNamespace(
        sym="LITE",
        form="425",
        filing_date="2026-12-14",
        items="",
        url=lite_url,
        excerpt="Filed by Lumentum Holdings Inc. Pursuant to Rule 425 merger communication.",
    )
    news_item = SimpleNamespace(
        title="美股半导体股盘前走高，COHR涨超5%，美光涨近5%，阿斯麦涨近4%",
        summary="半导体板块盘前集体走强",
        link=flash_url,
        tag="芯片",
        source="华尔街见闻",
        pub_dt_utc=now_utc,
    )
    bundle = SimpleNamespace(
        fetched_at_utc=now_utc,
        market=market,
        primary=SimpleNamespace(
            sec_filings=[sec_filing],
            edgar_stream=[],
            macro_proxies=state.macro,
            calendar_events=state.calendar,
            sec_fundamentals={},
            fred_metrics={},
        ),
        news=SimpleNamespace(
            research_items=[news_item],
            response=NewsResponse(
                updatedAt="2026/12/16 21:15 UTC+8",
                count=1,
                items=[
                    NewsItem(
                        event_id="n1",
                        title=news_item.title,
                        summary=news_item.summary,
                        tag="芯片",
                        source="华尔街见闻",
                        pubDate="2026-12-16 21:00 UTC+8",
                        link=flash_url,
                        importance=2,
                    )
                ],
            ),
        ),
    )

    repaired, report = audit_and_repair_state(state, bundle)  # type: ignore[arg-type]
    assert report.passed is True
    m3_rep = next(m for m in repaired.mainlines if m.id == "M3")
    assert m3_rep.source_url == lite_url
    assert m3_rep.citation_audit is not None
    assert m3_rep.citation_audit.claim_support == "company_catalyst_supported"
    # C2/C4/C5 had unrelated linked_to="M5" -> repaired to 独立观察
    c_by_id = {c.id: c for c in repaired.candidates}
    assert c_by_id["C2"].linked_to == "独立观察"
    assert c_by_id["C4"].linked_to == "独立观察"
    assert c_by_id["C5"].linked_to == "独立观察"
    # next_gate sorted chronologically
    assert repaired.meta.next_gate == "08:30 ET 零售销售 → 09:00 ET Bowman 讲话 → 09:30 ET 常规开盘"


# ---------------------------------------------------------------------------
# B2-4: Dual-track disciplined limit execution ledger
# ---------------------------------------------------------------------------


def test_b2_4_dual_track_disciplined_limit_skips_gap_chase_and_fills_pullback() -> None:
    now_utc = datetime(2026, 12, 16, 22, 0, tzinfo=timezone.utc)
    # 5 trading days: 12-10, 12-11, 12-14, 12-15, 12-16
    # GAP_SYM: recorded 12-10 with buy_zone_high=100; bar1 (12-11) opens 106, low 104 (never touches 100!) -> SKIPPED_ABOVE_ZONE
    ser_gap = SymbolSeries(
        spec=SymbolSpec(sym="AVGO", name="博通", category="equity_semi"),
        dates=["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16"],
        opens=[100.0, 106.0, 105.0, 99.0, 97.0],
        highs=[101.0, 107.0, 106.0, 100.0, 98.0],
        lows=[99.0, 104.0, 98.0, 94.0, 95.0],
        closes=[100.0, 105.0, 99.0, 95.0, 96.0],
        adj_closes=[100.0, 105.0, 99.0, 95.0, 96.0],
        volumes=[2_000_000.0] * 5,
    )
    # FILL_SYM: recorded 12-10 with buy_zone_high=100; bar1 (12-11) opens 102, low 99.5 (fills limit at 100.0), bar2 hits target 108 -> WIN
    ser_fill = SymbolSeries(
        spec=SymbolSpec(sym="MU", name="美光", category="equity_semi"),
        dates=["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16"],
        opens=[100.0, 102.0, 103.0, 106.0, 107.0],
        highs=[101.0, 103.0, 109.0, 108.0, 109.0],
        lows=[99.0, 99.5, 102.0, 105.0, 106.0],
        closes=[100.0, 101.5, 108.0, 107.0, 108.0],
        adj_closes=[100.0, 101.5, 108.0, 107.0, 108.0],
        volumes=[2_000_000.0] * 5,
    )
    ser_spy = SymbolSeries(
        spec=SymbolSpec(sym="SPY", name="标普500", category="index_etf"),
        dates=["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16"],
        opens=[500.0] * 5,
        highs=[501.0] * 5,
        lows=[499.0] * 5,
        closes=[500.0, 500.0, 500.0, 500.0, 500.0],
        adj_closes=[500.0] * 5,
        volumes=[5_000_000.0] * 5,
    )
    market = _make_snapshot(
        {"AVGO": ser_gap, "MU": ser_fill, "SPY": ser_spy},
        [_make_quote("AVGO", 96.0), _make_quote("MU", 108.0), _make_quote("SPY", 500.0)],
        now_utc=now_utc,
    )

    e_gap = {
        "call_id": "2026-12-10:setup_long:AVGO",
        "recorded_date": "2026-12-10",
        "kind": "setup_long",
        "playbook_key": "deep_value_dip",
        "symbol": "AVGO",
        "label": "#1 AVGO",
        "stance": "低吸",
        "conviction_tier": "A",
        "position_pct": 2.0,
        "entry_price": 100.0,
        "buy_zone_low": 96.0,
        "buy_zone_high": 100.0,
        "stop_price": 95.0,
        "target_price": 108.0,
        "benchmark_symbol": "SPY",
        "benchmark_entry_date": "2026-12-10",
        "benchmark_entry_price": 500.0,
        "status": "open",
    }
    e_fill = {
        **e_gap,
        "call_id": "2026-12-10:setup_long:MU",
        "symbol": "MU",
        "label": "#2 MU",
    }
    g_gap = _grade_single_entry(e_gap, market)
    g_fill = _grade_single_entry(e_fill, market)

    assert g_gap["disciplined_execution_status"] == "SKIPPED_ABOVE_ZONE"
    assert g_gap["disciplined_outcome"] is None
    assert g_fill["disciplined_execution_status"] == "FILLED_IN_ZONE"
    assert g_fill["disciplined_entry_price"] == 100.0
    assert g_fill["disciplined_outcome"] == "WIN"
    # v2.3 symmetric 3-day horizon target caps target=108.0 at entry*1.075=107.5 when ATR14 is unavailable
    assert g_fill["horizon_target_price"] == 107.5
    assert g_fill["disciplined_return_pct"] == 7.5

    summary, _ = _compute_calibrations_and_summary(
        now_utc=now_utc,
        live_entries=[g_gap, g_fill],
        replay_entries=[],
    )
    assert summary.skipped_above_zone_count == 1
    assert summary.live_disciplined_limit is not None
    assert summary.live_disciplined_limit.total == 1
    assert summary.live_disciplined_limit.wins == 1
    assert summary.live_disciplined_limit.win_rate_pct == 100.0
    # Main track unaffected: still contains both entries
    assert summary.live_setup_stats is not None
    assert summary.live_setup_stats.total == 2


# ---------------------------------------------------------------------------
# B2-5: GEM vs TSMOM conflict warning, bridge price key pruning, premarket BBI reclaim
# ---------------------------------------------------------------------------


def test_b2_5_gem_flags_short_term_tsmom_bear_divergence() -> None:
    n = 260
    # VXUS surged over first 195 bars (+25%), then fell -12% over the last 65 bars -> 252D positive (+10%), 1M & 3M negative (TSMOM=BEAR)
    vxus_closes = [100.0 + (i / 195.0) * 28.0 for i in range(195)] + [
        128.0 - ((i + 1) / 65.0) * 18.0 for i in range(65)
    ]
    spy_closes = [100.0 + (i / n) * 4.0 for i in range(n)]
    bil_closes = [100.0 + (i / n) * 3.5 for i in range(n)]
    smap = {
        "SPY": _make_series("SPY", spy_closes, category="index_etf"),
        "VXUS": _make_series("VXUS", vxus_closes, category="index_etf"),
        "BIL": _make_series("BIL", bil_closes, category="bond_etf"),
    }
    quotes = [
        _make_quote("SPY", spy_closes[-1]),
        _make_quote("VXUS", vxus_closes[-1]),
        _make_quote("BIL", bil_closes[-1]),
        _make_quote("^IRX", 3.5),
    ]
    market = _make_snapshot(smap, quotes)
    signals = build_macro_regime_signals(market)
    assert signals.gem.state == "INTL_EQUITY"
    assert "短中期TSMOM转空" in signals.gem.label
    assert "VXUS短中期TSMOM=" in signals.gem.summary


def test_b2_5_load_scout_us_bridge_prunes_unused_price_keys(tmp_path: Path, monkeypatch) -> None:
    bridge_file = tmp_path / "scout_us_bridge.json"
    bridge_file.write_text(
        json.dumps(
            {
                "generated_at": "2026-12-16T00:00:00Z",
                "picks": [
                    {
                        "symbol": "APP",
                        "role_label": "筛选台精选",
                        "quality_grade": "A",
                        "forward_pe": 25.0,
                        "roe_pct": 152.0,
                        "fcf_to_assets_pct": 57.1,
                        "rev_yoy_pct": 55.5,
                        "price": 430.0,
                        "ideal_buy_low": 420.0,
                        "ideal_buy_high": 432.0,
                        "stop_loss": 400.0,
                        "target_1": 480.0,
                        "target_2": 520.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DESK_SCOUT_BRIDGE_PATH", str(bridge_file))
    items = load_scout_us_bridge(now_utc=datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc))
    assert len(items) == 1
    row = items[0]
    assert row["quality_grade"] == "A"
    assert row["roe_pct"] == 152.0
    for pruned_key in ("price", "ideal_buy_low", "ideal_buy_high", "stop_loss", "target_1", "target_2"):
        assert pruned_key not in row


def test_b2_5_premarket_bbi_reclaim_on_ice_veto_scrubs_bullish_thesis_and_adds_neutral_cue() -> None:
    # 3 heavy-volume distribution days below BBI -> ice_veto=True; premarket ahPrice bounces above BBI
    closes = [1380.0 - i * 0.5 for i in range(55)]
    for _ in range(3):
        closes.append(round(closes[-1] * 0.97, 2))
    opens = [round(c + 0.5, 2) for c in closes]
    for idx in (-3, -2, -1):
        opens[idx] = closes[idx - 1]
    highs = [max(o, c) + 2.0 for o, c in zip(opens, closes)]
    lows = [min(o, c) - 2.0 for o, c in zip(opens, closes)]
    volumes = [2_000_000.0] * 55 + [6_500_000.0, 6_500_000.0, 6_500_000.0]
    last_close = closes[-1]
    q_spy = _make_quote("SPY", 500.0)
    q_asml = _make_quote("ASML", last_close, chg=-3.0, r5=-8.0, ah_price=1375.0, ah_chg=9.0, ah_session="PRE_MARKET")
    smap = {
        "SPY": _make_series("SPY", [500.0] * 58, category="index_etf", quote=q_spy),
        "ASML": _make_series("ASML", closes, opens=opens, highs=highs, lows=lows, volumes=volumes, quote=q_asml),
    }
    quotes = [q_spy, q_asml]
    market = _make_snapshot(smap, quotes, session="PRE_MARKET")
    mls = [
        _make_mainline("M1", "晶圆设备", "ASML", "ASML:阿斯麦, TSM:台积电", 65),
    ]
    setups = build_setups(
        mls,
        market,
        macro_budget_pct=50,
        llm_setup_hints={
            "ASML": {
                "alloc_pct": 0.0,
                "role_label": "0% 规避",
                "catalyst_thesis": "盘前大涨，设备复苏确认腿，积极抄底。",
            }
        },
    )
    asml = next(s for s in setups if s.symbol == "ASML")
    assert asml.technicals is not None and asml.technicals.ice_veto is True
    assert "复苏确认腿" not in (asml.catalyst_note or "")
    assert "盘前虽暂上穿日线BBI" in (asml.catalyst_note or "")
