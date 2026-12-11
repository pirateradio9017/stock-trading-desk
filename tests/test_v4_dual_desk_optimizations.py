"""Regression tests for v4.0 Dual-Desk Optimization & Hardening upgrades."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import SymbolSpec
from src.ingestion import IngestionBundle
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.ingestion.news_aggregator import AggregatedNews
from src.ingestion.primary_sources import PrimarySignals, build_macro_proxies
from src.models.schemas import (
    AnalyticsData,
    CalendarEvent,
    CandidateItem,
    HistoryEntry,
    LinkageStory,
    LinkageTrend,
    LinkageTrendSeries,
    LiveResponse,
    MainlineItem,
    MetaInfo,
    NewsResponse,
    QuantTechnicals,
    QuoteItem,
    ReferenceRiskGuide,
    ResearchSetup,
    RotationAsset,
    SetupValuation,
    StateResponse,
)
from src.research import (
    _deduplicate_candidates_against_mainlines,
    _parse_syms_from_stocks_field,
    load_scout_us_bridge,
)
from src.research.rotation import THEMES as ROTATION_THEMES, rotation_candidates
from src.research.analyst import build_research_context
from src.research.auditor import audit_and_repair_state
from src.research.evolution import (
    _compute_calibrations_and_summary,
    _extract_entries_from_state,
    _grade_single_entry,
    _run_causal_walkforward_replay,
)
from src.research.macro_regime_signals import evaluate_yield_curve_regime
from src.research.quant_signals import SymbolQuantProfile
from src.research.setups import _compute_scenario_levels
from src.research.state_machine import evaluate_governance_window
from src.storage import async_cross_desk_heavy_scan_lock, cross_desk_heavy_scan_lock


def _minimal_snapshot(
    quotes: list[QuoteItem],
    *,
    session: str = "NIGHT_SESSION",
    now_utc: datetime | None = None,
) -> MarketSnapshot:
    ts = now_utc or datetime(2026, 12, 10, 2, 3, tzinfo=timezone.utc)
    smap = {
        q.sym: SymbolSeries(
            spec=SymbolSpec(q.sym, q.name or q.sym, "equity_ai"),
            dates=[f"2026-11-{d:02d}" for d in range(1, 28)],
            closes=[100.0 + d * 0.5 for d in range(1, 28)],
            opens=[99.8 + d * 0.5 for d in range(1, 28)],
            highs=[101.0 + d * 0.5 for d in range(1, 28)],
            lows=[99.0 + d * 0.5 for d in range(1, 28)],
            quote=q,
        )
        for q in quotes
    }
    return MarketSnapshot(
        fetched_at_utc=ts,
        live=LiveResponse(
            updatedAt="2026/12/10 10:03:00 UTC+8",
            updatedAtEt="2026-12-09 21:03 ET",
            marketSession=session,  # type: ignore[arg-type]
            count=len(quotes),
            quotes=quotes,
        ),
        series_map=smap,
        spark_labels=[f"11-{d:02d}" for d in range(17, 28)],
        symbol_sparks={q.sym: [100.0] * 11 for q in quotes},
        corr_labels=["SPY", "QQQ", "TLT", "GLD", "NVDA", "BTC"],
        corr_matrix=[[1.0 if i == j else 0.2 for j in range(6)] for i in range(6)],
        linkage_trend=LinkageTrend(
            labels=[f"11-{d:02d}" for d in range(1, 10)],
            series=[
                LinkageTrendSeries(sym="SPY", label="SPY", values=[1.0] * 9),
                LinkageTrendSeries(sym="QQQ", label="QQQ", values=[1.2] * 9),
            ],
        ),
        rotation_assets=[RotationAsset(sym=f"RA{i}", name=f"资产{i}", group="指数", r5=1.0, r20=2.0) for i in range(6)],
    )


def test_v4_yield_curve_10y2y_closure_preserves_valid_10y3m() -> None:
    snap = _minimal_snapshot([])
    # Live 2026-12-09 reproduction: DGS10=5.01 & DGS2=4.83 on 12-08, while T10Y2Y rolled early to 0.14 on 12-09
    yc = evaluate_yield_curve_regime(
        snap,
        fred_metrics={
            "DGS10": ("2026-12-08", 5.01),
            "DGS2": ("2026-12-08", 4.83),
            "DGS3MO": ("2026-12-08", 4.37),
            "T10Y2Y": ("2026-12-09", 0.14),
        },
    )
    assert yc.consistency_status == "CLOSED"
    assert yc.spread_10y_2y == 0.18
    assert yc.spread_10y_3m == 0.64
    assert yc.leg_dates["spread_10y_2y"] == "2026-12-08"
    assert yc.leg_sources["spread_10y_2y"] == "DERIVED:FRED(DGS10-DGS2)"

    # Same-date >3bps contradiction on T10Y2Y degrades cleanly WITHOUT wiping closed 10Y-3M
    yc_bad = evaluate_yield_curve_regime(
        snap,
        fred_metrics={
            "DGS10": ("2026-12-08", 5.01),
            "DGS2": ("2026-12-08", 4.83),
            "DGS3MO": ("2026-12-08", 4.37),
            "T10Y2Y": ("2026-12-08", 0.05),
        },
    )
    assert yc_bad.consistency_status == "DEGRADED_UNCLOSED"
    assert yc_bad.spread_10y_2y is None
    assert yc_bad.spread_10y_3m == 0.64
    assert "MISMATCH_10Y2Y_UNCLOSED" in yc_bad.spread_derivation


def test_v4_auditor_extended_sessions_per_match_and_after_hours_crash() -> None:
    # AVGO fell -3.20% regular, rebounded +1.45% in night; MRVL rose +4.0% regular, plunged -4.74% in extended
    q_avgo = QuoteItem(
        sym="AVGO", name="博通", price=316.37, chg=-3.20, r5=1.2, r20=4.5,
        ahPrice=320.96, ahChg=1.45, ahSession="NIGHT_SESSION", tsUtc="2026-12-10T02:03:00Z",
    )
    q_mrvl = QuoteItem(
        sym="MRVL", name="迈威尔", price=95.0, chg=4.0, r5=2.0, r20=5.0,
        ahPrice=90.5, ahChg=-4.74, ahSession="NIGHT_SESSION", tsUtc="2026-12-10T02:03:00Z",
    )
    q_nvda = QuoteItem(
        sym="NVDA", name="英伟达", price=140.0, chg=1.5, r5=2.0, r20=4.0,
        ahPrice=139.0, ahChg=-0.71, ahSession="NIGHT_SESSION", tsUtc="2026-12-10T02:03:00Z",
    )
    extras = [
        QuoteItem(sym=f"S{i}", name=f"S{i}", price=100.0, chg=0.5, tsUtc="2026-12-09")
        for i in range(26)
    ]
    market = _minimal_snapshot([q_avgo, q_mrvl, q_nvda, *extras], session="NIGHT_SESSION")
    cpi_ev = CalendarEvent(
        day="2026-12-10", time="08:30 ET", title="美国 11 月核心 CPI 发布",
        tag="L1通胀", tone="terra", desc="CPI", source_url="https://www.bls.gov/",
    )
    primary = PrimarySignals(
        fetched_at_utc=market.fetched_at_utc,
        macro_proxies=build_macro_proxies(market, market.fetched_at_utc),
        sec_filings=[],
        calendar_events=[cpi_ev],
        fred_metrics={},
    )
    news = AggregatedNews(
        fetched_at_utc=market.fetched_at_utc,
        response=NewsResponse(updatedAt="2026/12/10 10:00:00 UTC+8", count=0, items=[]),
        research_items=[],
    )
    bundle = IngestionBundle(fetched_at_utc=market.fetched_at_utc, market=market, primary=primary, news=news)

    def _mk_ml(idx: int, sym: str, plain: str, tone: str = "ochre") -> MainlineItem:
        return MainlineItem(
            id=f"M{idx}", title=f"主线{idx}", action="核心主攻" if tone == "sage" else "观察等待",
            action_tone=tone,  # type: ignore[arg-type]
            first_seen="2026-12-09", status="稳固", summary="主线摘要",
            score=70, plain=plain, chain="步骤1 | 步骤2 | 步骤3",
            stocks=f"{sym}:核心腿, S1:辅助腿", anchor_sym=sym, accel=360.0 if sym == "AVGO" else 110.0,
            flip=290.0 if sym == "AVGO" else 85.0, ruler_status="anchored",
            watch_points="盯量价", source_url="https://finance.yahoo.com/quote/AVGO",
            spark=[100.0] * 11, technicals=QuantTechnicals(above_bbi=True, bbi=300.0 if sym == "AVGO" else 88.0),
        )

    cands = [
        CandidateItem(
            id=f"C{i}", name=f"替补{i}", tier="watch", tier_label="强化跟踪", tone="ochre",
            r5=1.0, r20=2.0, linked_to="M1", stocks=f"S{i}:腿1, S{i+1}:腿2",
            plain="观察", rule="规则", first_seen="2026-12-09",
        )
        for i in range(1, 7)
    ]

    state = StateResponse(
        serverSyncedAt="2026/12/10 10:03:00 UTC+8",
        meta=MetaInfo(
            updated_at="2026-12-09 21:03 ET", updated_at_short="2026-12-09 21:03 ET",
            badge="夜盘跟踪", headline="测试导语", plain_guide="测试读盘",
            next_gate="12-10 04:00 ET 美股盘前开启", regime="中性", stance="30% 仓位 · 观察",
            vix_note="VIX平稳", tnx_note="美债平稳", btc_note="BTC平稳", self_review="待审",
        ),
        mainlines=[
            # Two mentions of AVGO in same sentence: first is false regular claim, second is accurate night rebound
            _mk_ml(1, "AVGO", "AVGO当日抗跌领涨，且AVGO夜盘逆市领涨。", "ochre"),
            _mk_ml(2, "MRVL", "MRVL夜盘跳水承压。", "sage"),
            _mk_ml(3, "S2", "平稳观察。", "ochre"),
            _mk_ml(4, "S3", "平稳观察。", "ochre"),
            _mk_ml(5, "S4", "平稳观察。", "ochre"),
        ],
        candidates=cands,
        linkage=[LinkageStory(pair=f"P{i}", corr="+0.50", tone="sage", signal="共振", why="原因") for i in range(4)],
        macro=primary.macro_proxies,
        calendar=[cpi_ev],
        history=[HistoryEntry(time="2026-12-10 10:03 UTC+8", type="巡检", tone="slate", title="记录", detail="详情")],
        analytics=AnalyticsData(
            sparkLabels=market.spark_labels, corrLabels=market.corr_labels,
            corrMatrix=market.corr_matrix, linkageTrend=market.linkage_trend,
            rotationAssets=market.rotation_assets,
        ),
    )

    gov = evaluate_governance_window(market.fetched_at_utc)
    ctx_txt = build_research_context(bundle, state, gov)
    assert "临近L1宏观闸口:" in ctx_txt and "美国 11 月核心 CPI 发布" in ctx_txt

    repaired, rep = audit_and_repair_state(state, bundle, engine_mode="deepseek", model_used="deepseek-flash")
    assert rep.passed
    # First clause (false regular claim) is repaired while second clause (accurate night rebound) is preserved!
    assert "AVGO当日回落(-3.20%)" in repaired.mainlines[0].plain
    assert "AVGO夜盘逆市领涨" in repaired.mainlines[0].plain
    # MRVL's -4.74% night plunge downgrades 'sage' -> 'ochre'
    assert repaired.mainlines[1].action_tone == "ochre"
    # Macro card dates in 23H night session on 12-09 21:03 ET must not masquerade as plain tomorrow '2026-12-10'
    assert all(m.m1_date != "2026-12-10" and m.m2_date != "2026-12-10" for m in primary.macro_proxies)

    # Also verify AFTER_HOURS earnings plunge downgrades 'sage' -> 'ochre'
    q_mrvl_ah = q_mrvl.model_copy(update={"ahSession": "AFTER_HOURS", "ahChg": -6.2, "ahPrice": 89.1})
    market_ah = _minimal_snapshot([q_avgo, q_mrvl_ah, *extras], session="AFTER_HOURS")
    bundle_ah = IngestionBundle(fetched_at_utc=market_ah.fetched_at_utc, market=market_ah, primary=primary, news=news)
    repaired_ah, rep_ah = audit_and_repair_state(state, bundle_ah, engine_mode="deepseek", model_used="deepseek-flash")
    assert rep_ah.passed
    assert repaired_ah.mainlines[1].action_tone == "ochre"


def test_v4_high_vol_atr_stop_not_swallowed_by_tight_structural_support() -> None:
    # High-volatility stock: price=100, ATR=4.0 (4.0% >= 3.2%).
    # Tight BBI=97.0 (-3.0%, < 1.25*ATR = 5.0) must NOT choke stop via max(stop_cands)!
    closes = [102.0] * 10 + [97.0] * 5 + [100.0] * 5
    ser = SymbolSeries(
        spec=SymbolSpec("MU", "美光", "equity_ai"),
        dates=[f"2026-11-{d:02d}" for d in range(1, 21)],
        closes=closes,
        opens=closes,
        highs=[c + 2.0 for c in closes],
        lows=[c - 2.0 for c in closes],
        quote=QuoteItem(sym="MU", name="美光", price=100.0, chg=0.5, tsUtc="2026-12-09"),
    )
    qp = SymbolQuantProfile(
        sym="MU",
        atr14=4.0,
        bbi=97.0,
        avwap_low60=96.8,
        chandelier_22=96.5,
        above_bbi=True,
    )
    stop_px, tgt_px, rr, _, _ = _compute_scenario_levels(
        price=100.0,
        recent_closes=closes,
        series=ser,
        quant_profile=qp,
        prelim_category="leader",
        has_quality_val_cushion=False,
    )
    assert stop_px is not None and tgt_px is not None and rr is not None
    # Stop must leave at least 1.25*ATR (<= 95.0), proving tight 97.0 support did not swallow the 1.75x ATR buffer
    assert stop_px <= 95.0
    assert stop_px == 93.0  # 100 - 1.75 * 4.0


def test_v4_candidates_dedup_and_lightweight_scout_bridge_cap(tmp_path: Path, monkeypatch) -> None:
    mls = [
        MainlineItem(id="M4", title="网安", action="观察", action_tone="ochre", first_seen="2026-12-09", status="观察", summary="s", score=44, plain="p", chain="a|b|c", stocks="PANW:锚, CRWD:腿, NET:腿", anchor_sym="PANW", accel=460, flip=418, watch_points="w", source_url="https://x.com", spark=[100.0] * 11),
        MainlineItem(id="M5", title="云软件", action="规避", action_tone="terra", first_seen="2026-12-09", status="规避", summary="s", score=30, plain="p", chain="a|b|c", stocks="ADBE:锚, CRM:腿, NOW:腿", anchor_sym="ADBE", accel=210, flip=190, watch_points="w", source_url="https://x.com", spark=[100.0] * 11),
    ]
    llm_cands = [
        CandidateItem(id="C1", name="光模块", tier="watch", tier_label="跟踪", tone="ochre", r5=-4.5, r20=2.3, linked_to="M1", stocks="LITE:光模块, COHR:相干", plain="p", rule="r", first_seen="2026-12-09"),
        CandidateItem(id="C3", name="量子计算主题", tier="watch", tier_label="跟踪", tone="ochre", r5=3.0, r20=10.0, linked_to="M1", stocks="IONQ:量子锚, RGTI:超导, QUBT:弹性", plain="p", rule="r", first_seen="2026-12-09"),
        CandidateItem(id="C5", name="云软件克隆", tier="demote", tier_label="淘汰", tone="slate", r5=-8.0, r20=-16.0, linked_to="M5", stocks="ADBE:云, CRM:云, NOW:云", plain="p", rule="r", first_seen="2026-12-09"),
        CandidateItem(id="C6", name="网安克隆", tier="demote", tier_label="淘汰", tone="slate", r5=8.5, r20=21.5, linked_to="M4", stocks="PANW:网安, NET:网安, CRWD:网安", plain="p", rule="r", first_seen="2026-12-09"),
    ]
    det_cands = [
        # Superset of C3 quantum theme must NOT be re-added as a duplicate bench seat
        CandidateItem(id="C1", name="量子计算与加密安全", tier="watch", tier_label="跟踪", tone="ochre", r5=3.0, r20=10.0, linked_to="M1", stocks="IONQ:量子, RGTI:量子, QBTS:量子, QUBT:量子, ARQQ:量子", plain="p", rule="r", first_seen="2026-12-09"),
        *[
            CandidateItem(id=f"C{i}", name=f"独立替补{i}", tier="watch", tier_label="跟踪", tone="ochre", r5=1.0, r20=2.0, linked_to="M1", stocks=f"T{i}A:腿, T{i}B:腿", plain="p", rule="r", first_seen="2026-12-09")
            for i in range(2, 8)
        ],
    ]
    deduped = _deduplicate_candidates_against_mainlines(llm_cands, mls, det_cands)
    assert len(deduped) == 6
    names = [c.name for c in deduped]
    assert "云软件克隆" not in names and "网安克隆" not in names
    assert "量子计算与加密安全" not in names  # No internal C3/C5 subset duplication!
    assert [c.id for c in deduped] == ["C1", "C2", "C3", "C4", "C5", "C6"]

    # Lightweight Scout bridge caps at 5 unique symbols & strictly keeps alloc_pct=0.0
    bridge_file = tmp_path / "scout_us_bridge.json"
    bridge_file.write_text(
        json.dumps(
            {
                "generated_at": "2026-12-10T02:00:00Z",
                "picks": [
                    {"symbol": sym, "role_label": "筛选台右侧突破", "short_call": "1H多头共振"}
                    for sym in ("ANET", "ANET", "COHR", "LITE", "CEG", "VST", "RKLB", "GEV")
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DESK_SCOUT_BRIDGE_PATH", str(bridge_file))
    picks = load_scout_us_bridge(now_utc=datetime(2026, 12, 10, 4, 0, tzinfo=timezone.utc))
    assert [p["symbol"] for p in picks] == ["ANET", "COHR", "LITE", "CEG", "VST"]
    assert all(p["alloc_pct"] == 0.0 for p in picks)


def test_v4_rotation_full_pool_backfills_zero_mainline_overlap() -> None:
    """When top-4 ranked themes overlap M1-M5, full 19-theme pool must backfill C1-C6 from ranks 7-12+ with 0% overlap."""
    mls = [
        MainlineItem(id="M1", title="芯片计算", action="核心主攻", action_tone="sage", first_seen="2026-12-09", status="稳固", summary="s", score=82, plain="p", chain="a|b|c", stocks="NVDA:锚, AVGO:腿, AMD:腿", anchor_sym="NVDA", accel=160, flip=135, watch_points="w", source_url="https://x.com", spark=[100.0] * 11),
        MainlineItem(id="M2", title="存储硬件", action="观察", action_tone="ochre", first_seen="2026-12-09", status="稳固", summary="s", score=74, plain="p", chain="a|b|c", stocks="MU:锚, WDC:腿, STX:腿", anchor_sym="MU", accel=130, flip=105, watch_points="w", source_url="https://x.com", spark=[100.0] * 11),
        MainlineItem(id="M3", title="黄金矿企", action="观察", action_tone="ochre", first_seen="2026-12-09", status="观察", summary="s", score=66, plain="p", chain="a|b|c", stocks="GLD:锚, GDX:腿, NEM:腿", anchor_sym="GLD", accel=270, flip=245, watch_points="w", source_url="https://x.com", spark=[100.0] * 11),
        MainlineItem(id="M4", title="网络安全", action="观察", action_tone="ochre", first_seen="2026-12-09", status="观察", summary="s", score=58, plain="p", chain="a|b|c", stocks="PANW:锚, CRWD:腿, NET:腿", anchor_sym="PANW", accel=460, flip=418, watch_points="w", source_url="https://x.com", spark=[100.0] * 11),
        MainlineItem(id="M5", title="云软件", action="规避", action_tone="terra", first_seen="2026-12-09", status="规避", summary="s", score=32, plain="p", chain="a|b|c", stocks="ADBE:锚, CRM:腿, NOW:腿", anchor_sym="ADBE", accel=210, flip=190, watch_points="w", source_url="https://x.com", spark=[100.0] * 11),
    ]
    mainline_syms = {
        sym
        for m in mls
        for sym in ([m.anchor_sym.strip().upper()] + _parse_syms_from_stocks_field(m.stocks))
        if sym
    }

    # Order all 19 canonical themes so the top 5 directly collide with M1-M5 (forcing backfill from rank 6..12+)
    overlapping_first = [
        "芯片设计与计算",
        "存储与数据中心硬件",
        "黄金与贵金属矿企",
        "网络安全与零信任",
        "企业软件与AI应用",  # Shares CRM+NOW (2/3 of M5) even though M5 anchor ADBE is absent
    ]
    remaining_themes = [name for name in ROTATION_THEMES if name not in overlapping_first]
    ordered_names = overlapping_first + remaining_themes
    rows = [
        {
            "name": name,
            "members": ROTATION_THEMES[name],
            "r5": round(10.0 - idx * 0.4, 2),
            "r20": round(20.0 - idx * 0.8, 2),
            "tier": "upgrade" if idx < 8 else "watch",
            "score": 10.0 - idx * 0.5,
            "as_of": "2026-12-09",
            "rs5": round(5.0 - idx * 0.3, 2),
            "plain": f"主题 {name} 动量测试。",
        }
        for idx, name in enumerate(ordered_names)
    ]

    # Default limit=6 preserves backward compatibility; limit=None exposes all 19 themes
    assert len(rotation_candidates(rows, mls, [], "2026-12-10")) == 6
    det_pool = rotation_candidates(rows, mls, [], "2026-12-10", limit=None)
    assert len(det_pool) == len(ROTATION_THEMES) == 19

    # 1) Non-LLM fallback path (use_llm_candidates=False): must backfill from ranks 6..12+ with 0% mainline ticker overlap
    det_only = _deduplicate_candidates_against_mainlines([], mls, det_pool)
    assert len(det_only) == 6
    assert [c.id for c in det_only] == ["C1", "C2", "C3", "C4", "C5", "C6"]
    for c in det_only:
        c_syms = set(_parse_syms_from_stocks_field(c.stocks))
        assert c_syms, f"empty stocks in {c.name}"
        assert c_syms.isdisjoint(mainline_syms), f"{c.id} {c.name} overlapped mainlines: {c_syms & mainline_syms}"
        assert c.name not in overlapping_first

    # 2) LLM path where 2 LLM seats collide with M4/M3 and must be replaced from deeper ranks (7-12+)
    llm_cands = [
        CandidateItem(id="C1", name="光模块与高速互联", tier="upgrade", tier_label="晋升观察", tone="sage", r5=6.0, r20=14.0, linked_to="独立观察", stocks="COHR:相干, LITE:光模块", plain="p", rule="r", first_seen="2026-12-09"),
        CandidateItem(id="C2", name="核电与先进核能", tier="upgrade", tier_label="晋升观察", tone="sage", r5=5.0, r20=12.0, linked_to="独立观察", stocks="CEG:核电, OKLO:核能, SMR:核能, CCJ:铀矿", plain="p", rule="r", first_seen="2026-12-09"),
        CandidateItem(id="C3", name="量子计算与加密安全", tier="watch", tier_label="继续观察", tone="ochre", r5=4.0, r20=10.0, linked_to="独立观察", stocks="IONQ:量子, RGTI:量子, QBTS:量子", plain="p", rule="r", first_seen="2026-12-09"),
        CandidateItem(id="C4", name="住宅建筑与开发", tier="watch", tier_label="继续观察", tone="ochre", r5=3.0, r20=8.0, linked_to="独立观察", stocks="ITB:住宅, XHB:住宅, DHI:住宅, LEN:住宅", plain="p", rule="r", first_seen="2026-12-09"),
        CandidateItem(id="C5", name="网络安全与零信任", tier="watch", tier_label="继续观察", tone="ochre", r5=2.0, r20=6.0, linked_to="M4", stocks="CRWD:网安, PANW:网安, NET:网安", plain="p", rule="r", first_seen="2026-12-09"),
        CandidateItem(id="C6", name="黄金与贵金属矿企", tier="watch", tier_label="继续观察", tone="ochre", r5=1.0, r20=4.0, linked_to="M3", stocks="GLD:黄金, GDX:金矿, NEM:纽蒙特", plain="p", rule="r", first_seen="2026-12-09"),
    ]
    llm_deduped = _deduplicate_candidates_against_mainlines(llm_cands, mls, det_pool)
    assert len(llm_deduped) == 6
    assert [c.id for c in llm_deduped] == ["C1", "C2", "C3", "C4", "C5", "C6"]
    for c in llm_deduped:
        c_syms = set(_parse_syms_from_stocks_field(c.stocks))
        assert c_syms.isdisjoint(mainline_syms), f"{c.id} {c.name} overlapped mainlines: {c_syms & mainline_syms}"
        assert c.name not in overlapping_first


def test_v4_evolution_premarket_gap_benchmark_parity_and_losing_live_cap(tmp_path: Path) -> None:
    q_spy = QuoteItem(
        sym="SPY", name="SPY", price=600.0, chg=0.2,
        ahPrice=606.0, ahChg=1.0, ahSession="PRE_MARKET", tsUtc="2026-12-08",
    )
    q_snps = QuoteItem(
        sym="SNPS", name="Synopsys", price=419.81, chg=1.2,
        ahPrice=452.0, ahChg=7.67, ahSession="PRE_MARKET", tsUtc="2026-12-08",
    )
    q_anet = QuoteItem(
        sym="ANET", name="Arista", price=190.0, chg=0.8,
        ahPrice=193.5, ahChg=1.84, ahSession="PRE_MARKET", tsUtc="2026-12-08",
    )
    snap = _minimal_snapshot(
        [q_spy, q_snps, q_anet],
        session="PRE_MARKET",
        now_utc=datetime(2026, 12, 9, 11, 45, tzinfo=timezone.utc),
    )

    st = StateResponse(
        serverSyncedAt="2026/12/09 19:45:00 UTC+8",
        meta=MetaInfo(
            updated_at="2026-12-09 06:45 ET", updated_at_short="2026-12-09 06:45 ET",
            badge="盘前", headline="h", plain_guide="p", next_gate="g", regime="r", stance="s",
            vix_note="v", tnx_note="t", btc_note="b", self_review="sr",
        ),
        mainlines=[],
        candidates=[],
        linkage=[LinkageStory(pair="SPY/TLT", corr="-0.2", tone="slate", signal="s", why="w")],
        macro=[],
        calendar=[CalendarEvent(day="2026-12-09", time="09:30 ET", title="开盘", tag="常规", tone="slate", desc="d")],
        history=[HistoryEntry(time="2026-12-09 19:45 UTC+8", type="t", tone="slate", title="t", detail="d")],
        analytics=AnalyticsData(
            sparkLabels=snap.spark_labels, corrLabels=snap.corr_labels,
            corrMatrix=snap.corr_matrix, linkageTrend=snap.linkage_trend, rotationAssets=[],
        ),
        setups=[
            ResearchSetup(
                rank=1, symbol="SNPS", name="Synopsys", mainline="M1", category="leader", category_label="右侧",
                conviction_tier="B", conviction_score=68, position_pct=5.0,
                last_price=420.0, ah_price=452.0, invalidation_price=400.0, target_price=450.0, reward_risk=1.5,
                summary="s", valuation=SetupValuation(note="估值合理"),
                source_url="https://finance.yahoo.com/quote/SNPS", evidence_status="available", scenario_note="区间",
                risk_guide=ReferenceRiskGuide(eligible=True, note="ok"),
            ),
            ResearchSetup(
                rank=2, symbol="ANET", name="Arista", mainline="M1", category="leader", category_label="右侧",
                conviction_tier="A", conviction_score=76, position_pct=10.0,
                last_price=190.0, ah_price=193.5, invalidation_price=180.0, target_price=215.0, reward_risk=2.5,
                summary="s", valuation=SetupValuation(note="估值合理"),
                source_url="https://finance.yahoo.com/quote/ANET", evidence_status="available", scenario_note="区间",
                risk_guide=ReferenceRiskGuide(eligible=True, note="ok"),
            ),
        ],
    )
    entries = _extract_entries_from_state(st, snap, "2026-12-09")
    by_sym = {e["symbol"]: e for e in entries}
    assert "SNPS" not in by_sym  # Post-gap already-above-target phantom call skipped
    assert by_sym["ANET"]["entry_price"] == 193.5  # Anchored to live pre-market price
    assert by_sym["ANET"]["benchmark_entry_price"] == 606.0  # SPY benchmark aligned to pre-market too!

    # Live graded entries populate next_open_return_pct when OHLC opens exist
    graded_item = _grade_single_entry(
        {
            "call_id": "2026-11-10:setup_long:ANET",
            "recorded_date": "2026-11-10",
            "kind": "setup_long",
            "symbol": "ANET",
            "entry_price": 105.0,
            "status": "pending",
        },
        snap,
    )
    assert graded_item["status"] == "graded"
    assert graded_item.get("next_open_return_pct") is not None

    # Net-losing live allocated trades (>=2 samples, losses > wins) block positive replay boost
    live_losing = [
        {
            "call_id": f"2026-12-0{i}:setup_long:CRM",
            "recorded_date": f"2026-12-0{i}",
            "evaluated_date": "2026-12-08",
            "scoring_role": "primary_first_call",
            "kind": "setup_long",
            "playbook_key": "spring_reversal",
            "symbol": "CRM",
            "position_pct": 8.0,
            "conviction_tier": "B",
            "entry_price": 100.0,
            "exit_price": 96.0,
            "return_pct": -4.0,
            "excess_vs_spy_pct": -4.0,
            "outcome": "LOSS",
            "status": "graded",
        }
        for i in range(1, 4)
    ]
    replay_winning = [
        {
            "recorded_date": "2026-12-01",
            "evaluated_date": "2026-12-04",
            "kind": "setup_long",
            "playbook_key": "spring_reversal",
            "symbol": f"R{i}",
            "stance": "Spring",
            "entry_price": 100.0,
            "exit_price": 106.0,
            "return_pct": 6.0,
            "excess_vs_spy_pct": 5.0,
            "outcome": "WIN",
            "source_mode": "causal_replay",
        }
        for i in range(40)
    ]
    summary, cal_map = _compute_calibrations_and_summary(
        now_utc=datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc),
        live_entries=live_losing,
        replay_entries=replay_winning,
    )
    assert cal_map["spring_reversal"] <= 0
    pb_note = next(p.status_note for p in summary.calibrations if p.key == "spring_reversal")
    assert "压制正加分" in pb_note or cal_map["spring_reversal"] < 0

    # Causal replay barrier exit produces honest note when barrier triggers early
    replay_recs = _run_causal_walkforward_replay(snap, window_days=10, horizon=3)
    for rec in replay_recs:
        if rec.get("barrier_outcome") in {"target_hit", "stop_hit", "both_hit_stop_first"}:
            assert "t收→t+3收" not in str(rec.get("note") or "")

    # Sync & async cross-desk heavy scan locks work cleanly without blocking event loop
    lock_file = tmp_path / "heavy-scan.lock"
    with cross_desk_heavy_scan_lock(lock_file, timeout_sec=1.0) as ok_sync:
        assert isinstance(ok_sync, bool)

    async def _check_async() -> bool:
        async with async_cross_desk_heavy_scan_lock(lock_file, timeout_sec=1.0) as ok_async:
            return ok_async

    assert isinstance(asyncio.run(_check_async()), bool)
