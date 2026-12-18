"""Regression tests for Plan A RRG LAGGING candidate gate, new-vs-retained upgrade thresholds, and '晋升预备' label."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from src.config import CORR_LABELS, SymbolSpec
from src.ingestion import IngestionBundle
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.ingestion.news_aggregator import AggregatedNews
from src.ingestion.primary_sources import PrimarySignals
from src.models.schemas import (
    AnalyticsData,
    CandidateItem,
    LinkageTrend,
    LiveResponse,
    MacroDimItem,
    MainlineItem,
    MetaInfo,
    NewsResponse,
    QuoteItem,
    StateResponse,
    ThemeComparison,
)
from src.research.auditor import audit_and_repair_state
from src.research.state_machine import GovernanceDecision, evolve_state

REPO_ROOT = Path(__file__).resolve().parent.parent


def _trading_dates(n: int, end: date) -> list[str]:
    out: list[str] = []
    cur = end
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur -= timedelta(days=1)
    out.reverse()
    return out


def _make_series(
    sym: str,
    name: str,
    cat: str,
    dates: list[str],
    closes: list[float],
    *,
    chg: float = 0.0,
) -> SymbolSeries:
    px = closes[-1]
    r5 = round((closes[-1] / closes[-6] - 1.0) * 100.0, 2) if len(closes) >= 6 else 0.0
    r20 = round((closes[-1] / closes[-21] - 1.0) * 100.0, 2) if len(closes) >= 21 else 0.0
    return SymbolSeries(
        spec=SymbolSpec(sym, name, cat, "US"),
        dates=dates,
        closes=closes,
        quote=QuoteItem(
            sym=sym,
            name=name,
            price=px,
            chg=chg,
            r5=r5,
            r20=r20,
            tsUtc=f"{dates[-1]}T21:00:00Z",
        ),
    )


def _make_snapshot(series_map: dict[str, SymbolSeries], now_utc: datetime) -> MarketSnapshot:
    quotes = [s.quote for s in series_map.values() if s.quote is not None]
    live = LiveResponse(
        updatedAt=now_utc.strftime("%Y-%m-%d %H:%M UTC+8"),
        updatedAtEt="12-18 17:00 ET",
        marketSession="AFTER_HOURS",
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


def _make_bundle(market: MarketSnapshot) -> IngestionBundle:
    now_utc = market.fetched_at_utc
    return IngestionBundle(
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


def _make_state(
    candidates: list[CandidateItem],
    *,
    theme_comparison: list[ThemeComparison] | None = None,
) -> StateResponse:
    mainlines = [
        MainlineItem(
            id=f"M{i}",
            title=f"主线{i}",
            action="重点跟踪",
            action_tone="sage",
            first_seen="2026-12-10",
            score=80 - i * 3,
            status="强趋势延续",
            chain="事实 | 印证 | 机制 | 防守位",
            stocks="NVDA:英伟达, AVGO:博通, TSM:台积电",
            anchor_sym="NVDA",
            accel=120.0,
            flip=95.0,
            spark=[100.0, 102.0, 104.0],
            plain="主线延续。",
            summary="结构完整。",
            watch_points="盯紧防守位。",
            source_url="https://finance.yahoo.com/quote/NVDA",
        )
        for i in range(1, 6)
    ]
    macro = [
        MacroDimItem(
            chain_id="rate",
            title="利率",
            state="高位震荡",
            wind="中性",
            score=55,
            tone="ochre",
            m1_label="10Y",
            m1_val="4.30%",
            m1_date="2026-12-18",
            m1_sub="日变动",
            m2_label="2Y",
            m2_val="4.10%",
            m2_date="2026-12-18",
            m2_sub="短端",
            feature="震荡",
            concern="通胀黏性",
            plain="中性偏紧。",
            source_url="https://fred.stlouisfed.org/",
        )
    ]
    return StateResponse(
        serverSyncedAt="2026-12-18 20:00 UTC+8",
        meta=MetaInfo(
            updated_at="12-18 07:00 ET · 盘前观察",
            updated_at_short="12-18 07:00 ET",
            updatedAt="12-18 07:00 ET · 盘前观察",
            badge="盘前观察",
            headline="板块轮动分化",
            plain_guide="维持防守纪律。",
            market_brief="1) 盘前分化。",
            next_gate="美股常规盘开盘",
            regime="震荡轮动",
            stance="控制仓位",
            vix_note="平稳",
            tnx_note="震荡",
            btc_note="跟随风险偏好",
            self_review="校验通过",
            brief_session="PRE_MARKET",
        ),
        mainlines=mainlines,
        candidates=candidates,
        linkage=[],
        macro=macro,
        history=[],
        analytics=AnalyticsData(),
        theme_comparison=theme_comparison or [],
    )


def test_audit_demotes_rrg_lagging_upgrade_and_normalizes_legacy_label() -> None:
    """Exact C2 公用事业与发电 reproducer: RRG LAGGING cannot stay upgrade/主攻; valid upgrade normalizes to 晋升预备."""
    now_utc = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    dates = _trading_dates(30, end=date(2026, 12, 17))
    series_map = {
        "SPY": _make_series("SPY", "标普500 ETF", "etf", dates, [500.0] * 30),
        "NVDA": _make_series("NVDA", "英伟达", "equity_ai", dates, [100.0] * 30),
        "AVGO": _make_series("AVGO", "博通", "equity_ai", dates, [220.0] * 30),
        "TSM": _make_series("TSM", "台积电", "equity_ai", dates, [200.0] * 30),
        "XLU": _make_series("XLU", "公用事业 ETF", "sector_etf", dates, [75.0] * 30),
        "VST": _make_series("VST", "Vistra", "equity_power", dates, [134.10] * 30),
        "GEV": _make_series("GEV", "GE Vernova", "equity_power", dates, [792.13] * 30),
        "VRT": _make_series("VRT", "维谛技术", "equity_power", dates, [110.0] * 30),
        "XLE": _make_series("XLE", "能源 ETF", "sector_etf", dates, [90.0] * 30),
        "XOM": _make_series("XOM", "埃克森美孚", "equity_energy", dates, [115.0] * 30),
        "CVX": _make_series("CVX", "雪佛龙", "equity_energy", dates, [155.0] * 30),
        "PLTR": _make_series("PLTR", "Palantir", "equity_software", dates, [194.79] * 30),
        "DDOG": _make_series("DDOG", "Datadog", "equity_software", dates, [201.23] * 30),
        "CRM": _make_series("CRM", "Salesforce", "equity_software", dates, [159.75] * 30),
    }
    bundle = _make_bundle(_make_snapshot(series_map, now_utc))
    state = _make_state(
        candidates=[
            CandidateItem(
                id="C1",
                tier="upgrade",
                tier_label="已晋升主攻",
                tone="sage",
                name="公用事业与发电",
                linked_to="独立观察",
                stocks="VST:电力弹性腿, GEV:电网设备腿",
                r5=7.66,
                r20=2.03,
                plain="公用事业近20日偏弱且RRG落后，VST前日拉升后盘前回吐。",
                rule="站稳防守位且RRG脱离落后象限再评估。",
                first_seen="2026-12-17",
            ),
            CandidateItem(
                id="C2",
                tier="upgrade",
                tier_label="已晋升主攻",
                tone="sage",
                name="能源与油气生产",
                linked_to="独立观察",
                stocks="XLE:能源ETF, XOM:埃克森美孚",
                r5=1.20,
                r20=0.80,
                plain="能源短线小幅反弹但RRG仍处落后象限。",
                rule="RRG拐入改善再评估。",
                first_seen="2026-12-17",
            ),
            CandidateItem(
                id="C3",
                tier="upgrade",
                tier_label="已晋升主攻",
                tone="sage",
                name="企业软件与AI应用",
                linked_to="独立观察",
                stocks="PLTR:AI软件锚, DDOG:监控数据, CRM:企业应用",
                r5=6.50,
                r20=14.20,
                plain="软件板块放量改善且多股共振。",
                rule="跌破5日均线降级。",
                first_seen="2026-12-15",
            ),
        ],
        theme_comparison=[
            ThemeComparison(
                name="公用事业与发电",
                members=["XLU", "VST", "GEV", "VRT"],
                as_of="2026-12-17",
                r5=7.66,
                r20=2.03,
                excess5=3.20,
                rrg_quadrant="LAGGING",
                rrg_rs_ratio=98.2,
                rrg_rs_momentum=99.1,
            ),
            ThemeComparison(
                name="能源与油气生产",
                members=["XLE", "XOM", "CVX", "OXY"],
                as_of="2026-12-17",
                r5=1.20,
                r20=0.80,
                excess5=0.10,
                rrg_quadrant="LAGGING",
                rrg_rs_ratio=97.5,
                rrg_rs_momentum=98.4,
            ),
            ThemeComparison(
                name="企业软件与AI应用",
                members=["PLTR", "SNOW", "CRM", "NOW", "DDOG"],
                as_of="2026-12-17",
                r5=6.50,
                r20=14.20,
                excess5=4.10,
                rrg_quadrant="IMPROVING",
                rrg_rs_ratio=99.5,
                rrg_rs_momentum=102.4,
            ),
        ],
    )

    repaired, _report = audit_and_repair_state(state, bundle, engine_mode="llm")
    by_name = {c.name: c for c in repaired.candidates}

    c_util = by_name["公用事业与发电"]
    assert c_util.tier == "watch"
    assert c_util.tone == "ochre"
    assert c_util.tier_label == "底部初拐观察"

    c_energy = by_name["能源与油气生产"]
    assert c_energy.tier == "watch"
    assert c_energy.tone == "ochre"
    assert c_energy.tier_label == "强化跟踪"

    c_soft = by_name["企业软件与AI应用"]
    assert c_soft.tier == "upgrade"
    assert c_soft.tone == "sage"
    assert c_soft.tier_label == "晋升预备"


def test_evolve_state_splits_new_vs_retained_upgrade_and_enforces_rrg_lagging_gate() -> None:
    """evolve_state enforces Plan A RRG LAGGING block and r20>=6.0 new-promotion bar across init/locked/rebalance."""
    now_utc = datetime(2026, 12, 18, 22, 0, tzinfo=timezone.utc)
    dates = _trading_dates(30, end=date(2026, 12, 18))

    def _ramp(start_px: float, r20_pct: float, r5_pct: float) -> list[float]:
        # Build 30 daily closes matching exact r20 (closes[-1]/closes[-21]-1) and r5 (closes[-1]/closes[-6]-1)
        end_px = start_px * (1.0 + r20_pct / 100.0)
        d5_px = end_px / (1.0 + r5_pct / 100.0)
        closes = [start_px] * 10
        for i in range(1, 16):
            closes.append(start_px + (d5_px - start_px) * (i / 15.0))
        for i in range(1, 6):
            closes.append(d5_px + (end_px - d5_px) * (i / 5.0))
        assert len(closes) == 30
        return closes

    series_map = {
        "SPY": _make_series("SPY", "标普500 ETF", "etf", dates, [500.0] * 30),
        "NVDA": _make_series("NVDA", "英伟达", "equity_ai", dates, [100.0] * 30),
        "AVGO": _make_series("AVGO", "博通", "equity_ai", dates, [220.0] * 30),
        "TSM": _make_series("TSM", "台积电", "equity_ai", dates, [200.0] * 30),
        # Strong 5D/20D basket (+9% / +14%) whose theme RRG is LAGGING
        "VST": _make_series("VST", "Vistra", "equity_power", dates, _ramp(100.0, 14.0, 9.0)),
        "GEV": _make_series("GEV", "GE Vernova", "equity_power", dates, _ramp(100.0, 14.0, 9.0)),
        # Moderate basket (+4% / +3.5%) - clears retention (r20>=2.0) but fails new promotion (r20>=6.0)
        "PLTR": _make_series("PLTR", "Palantir", "equity_software", dates, _ramp(100.0, 3.5, 4.0)),
        "DDOG": _make_series("DDOG", "Datadog", "equity_software", dates, _ramp(100.0, 3.5, 4.0)),
        # Brand-new moderate basket (+4% / +3.5%)
        "CRWD": _make_series("CRWD", "CrowdStrike", "equity_cyber", dates, _ramp(100.0, 3.5, 4.0)),
        "PANW": _make_series("PANW", "派拓网络", "equity_cyber", dates, _ramp(100.0, 3.5, 4.0)),
    }
    market = _make_snapshot(series_map, now_utc)
    themes = [
        ThemeComparison(
            name="公用事业与发电",
            members=["XLU", "VST", "GEV", "VRT"],
            as_of="2026-12-18",
            r5=9.0,
            r20=14.0,
            excess5=6.0,
            rrg_quadrant="LAGGING",
            rrg_rs_ratio=98.0,
            rrg_rs_momentum=99.0,
        ),
        ThemeComparison(
            name="企业软件与AI应用",
            members=["PLTR", "SNOW", "CRM", "NOW", "DDOG"],
            as_of="2026-12-18",
            r5=4.0,
            r20=3.5,
            excess5=2.0,
            rrg_quadrant="IMPROVING",
            rrg_rs_ratio=99.2,
            rrg_rs_momentum=101.5,
        ),
        ThemeComparison(
            name="网络安全与零信任",
            members=["CRWD", "PANW", "NET", "FTNT", "ZS", "S"],
            as_of="2026-12-18",
            r5=4.0,
            r20=3.5,
            excess5=2.0,
            rrg_quadrant="IMPROVING",
            rrg_rs_ratio=99.4,
            rrg_rs_momentum=101.8,
        ),
    ]

    rebal_dec = GovernanceDecision(
        window="REBALANCE_WINDOW",
        market_session="AFTER_HOURS",
        allow_structural_rebalance=True,
        is_holiday=False,
        holiday_name=None,
        reason="盘后调仓",
        badge_suffix="盘后调仓",
    )
    lock_dec = GovernanceDecision(
        window="INTRADAY_LOCK",
        market_session="INTRADAY",
        allow_structural_rebalance=False,
        is_holiday=False,
        holiday_name=None,
        reason="盘中锁窗",
        badge_suffix="盘中锁定",
    )

    # 1) Cold-start init: RRG LAGGING + below-6%-r20 new upgrade must both demote to watch
    init_draft = _make_state(
        candidates=[
            CandidateItem(
                id="C1",
                tier="upgrade",
                tier_label="已晋升主攻",
                tone="sage",
                name="公用事业与发电",
                linked_to="独立观察",
                stocks="VST:Vistra, GEV:GE Vernova",
                r5=9.0,
                r20=14.0,
                plain="短线急拉但RRG落后。",
                rule="等待RRG脱离落后。",
                first_seen="2026-12-18",
            ),
            CandidateItem(
                id="C2",
                tier="upgrade",
                tier_label="已晋升主攻",
                tone="sage",
                name="网络安全与零信任",
                linked_to="独立观察",
                stocks="CRWD:CrowdStrike, PANW:派拓网络",
                r5=4.0,
                r20=3.5,
                plain="20日尚未达到6%新晋门槛。",
                rule="突破6%再升级。",
                first_seen="2026-12-18",
            ),
        ],
        theme_comparison=themes,
    )
    evolved_init = evolve_state(init_draft, None, rebal_dec, now_utc, market)
    assert evolved_init.candidates[0].tier == "watch"
    assert evolved_init.candidates[0].tier_label == "底部初拐观察"
    assert evolved_init.candidates[1].tier == "watch"
    assert evolved_init.candidates[1].tier_label == "强化跟踪"

    # 2) Rebalance window:
    # - Previous upgrade '企业软件与AI应用' (r5=4.0, r20=3.5, IMPROVING) RETAINS upgrade as '晋升预备'
    # - Brand-new '网络安全与零信任' (r5=4.0, r20=3.5, IMPROVING) FAILS r20>=6.0 new-promotion bar -> watch
    # - Watch card '公用事业与发电' (r5=9.0, r20=14.0, LAGGING) NEVER auto-promotes -> stays watch
    prev_state = _make_state(
        candidates=[
            CandidateItem(
                id="C1",
                tier="upgrade",
                tier_label="已晋升主攻",
                tone="sage",
                name="企业软件与AI应用",
                linked_to="独立观察",
                stocks="PLTR:Palantir, DDOG:Datadog",
                r5=5.0,
                r20=9.0,
                plain="延续强势。",
                rule="防守。",
                first_seen="2026-12-15",
            ),
            CandidateItem(
                id="C2",
                tier="upgrade",
                tier_label="已晋升主攻",
                tone="sage",
                name="公用事业与发电",
                linked_to="独立观察",
                stocks="VST:Vistra, GEV:GE Vernova",
                r5=9.0,
                r20=14.0,
                plain="短线急拉。",
                rule="防守。",
                first_seen="2026-12-15",
            ),
        ],
        theme_comparison=themes,
    )
    rebal_draft = _make_state(
        candidates=[
            prev_state.candidates[0],
            CandidateItem(
                id="C2",
                tier="watch",
                tier_label="强化跟踪",
                tone="ochre",
                name="公用事业与发电",
                linked_to="独立观察",
                stocks="VST:Vistra, GEV:GE Vernova",
                r5=9.0,
                r20=14.0,
                plain="短线急拉但RRG落后。",
                rule="等待RRG改善。",
                first_seen="2026-12-15",
            ),
            CandidateItem(
                id="C3",
                tier="upgrade",
                tier_label="已晋升主攻",
                tone="sage",
                name="网络安全与零信任",
                linked_to="独立观察",
                stocks="CRWD:CrowdStrike, PANW:派拓网络",
                r5=4.0,
                r20=3.5,
                plain="新起线尚未达6%。",
                rule="突破再升。",
                first_seen="2026-12-18",
            ),
        ],
        theme_comparison=themes,
    )
    evolved_rebal = evolve_state(rebal_draft, prev_state, rebal_dec, now_utc, market)
    rebal_map = {c.name: c for c in evolved_rebal.candidates}
    assert rebal_map["企业软件与AI应用"].tier == "upgrade"
    assert rebal_map["企业软件与AI应用"].tier_label == "晋升预备"
    assert rebal_map["公用事业与发电"].tier == "watch"
    assert "主攻" not in rebal_map["公用事业与发电"].tier_label
    assert "晋升" not in rebal_map["公用事业与发电"].history_log
    assert rebal_map["网络安全与零信任"].tier == "watch"

    # 3) Locked window: retained upgrade card whose RRG is LAGGING must still demote to watch ('底部初拐观察')
    evolved_lock = evolve_state(rebal_draft, prev_state, lock_dec, now_utc, market)
    lock_map = {c.name: c for c in evolved_lock.candidates}
    assert lock_map["企业软件与AI应用"].tier == "upgrade"
    assert lock_map["企业软件与AI应用"].tier_label == "晋升预备"
    assert lock_map["公用事业与发电"].tier == "watch"
    assert lock_map["公用事业与发电"].tone == "ochre"
    assert lock_map["公用事业与发电"].tier_label == "底部初拐观察"


def test_evolve_state_computes_live_rrg_lagging_directly_from_market_history() -> None:
    """When draft.theme_comparison is empty, evolve_state computes live RRG from market history and blocks LAGGING."""
    now_utc = datetime(2026, 12, 18, 22, 0, tzinfo=timezone.utc)
    dates = _trading_dates(90, end=date(2026, 12, 18))
    # Realistic 90-session history: first 80 sessions mild oscillation around baseline,
    # then over the last 10 sessions SPY surges while XLU/VRT break down hard (pushing the
    # 4-stock 公用事业与发电 basket into RRG LAGGING), even as VST/GEV bounce +8.5% in the last 5 sessions.
    spy_closes = [500.0 + i * 0.1 + ((i % 5) - 2) * 0.6 for i in range(80)] + [
        508.0 + i * 4.5 for i in range(1, 11)
    ]
    drag_closes = [100.0 + ((i % 4) - 1.5) * 0.5 for i in range(80)] + [
        100.0 - i * 3.5 for i in range(1, 11)
    ]
    bounce_closes = [100.0 + ((i % 4) - 1.5) * 0.4 for i in range(84)] + [
        100.0, 102.0, 104.0, 105.5, 107.0, 108.5
    ]
    assert len(spy_closes) == 90 and len(drag_closes) == 90 and len(bounce_closes) == 90

    series_map = {
        "SPY": _make_series("SPY", "标普500 ETF", "etf", dates, spy_closes),
        "NVDA": _make_series("NVDA", "英伟达", "equity_ai", dates, spy_closes),
        "AVGO": _make_series("AVGO", "博通", "equity_ai", dates, spy_closes),
        "TSM": _make_series("TSM", "台积电", "equity_ai", dates, spy_closes),
        "XLU": _make_series("XLU", "公用事业 ETF", "sector_etf", dates, drag_closes),
        "VST": _make_series("VST", "Vistra", "equity_power", dates, bounce_closes),
        "GEV": _make_series("GEV", "GE Vernova", "equity_power", dates, bounce_closes),
        "VRT": _make_series("VRT", "维谛技术", "equity_power", dates, drag_closes),
    }
    market = _make_snapshot(series_map, now_utc)
    from src.research.quant_signals import compute_theme_rrg_map

    rrg_map = compute_theme_rrg_map(market)
    assert rrg_map["公用事业与发电"]["quadrant"] == "LAGGING"

    rebal_dec = GovernanceDecision(
        window="REBALANCE_WINDOW",
        market_session="AFTER_HOURS",
        allow_structural_rebalance=True,
        is_holiday=False,
        holiday_name=None,
        reason="盘后调仓",
        badge_suffix="盘后调仓",
    )
    draft = _make_state(
        candidates=[
            CandidateItem(
                id="C1",
                tier="upgrade",
                tier_label="已晋升主攻",
                tone="sage",
                name="公用事业与发电",
                linked_to="独立观察",
                stocks="VST:Vistra, GEV:GE Vernova",
                r5=8.0,
                r20=6.5,
                plain="超跌急拉。",
                rule="等待RRG脱离落后。",
                first_seen="2026-12-18",
            )
        ],
        theme_comparison=[],
    )
    evolved = evolve_state(draft, None, rebal_dec, now_utc, market)
    assert evolved.candidates[0].tier == "watch"
    assert evolved.candidates[0].tone == "ochre"
    assert evolved.candidates[0].tier_label == "底部初拐观察"


def test_frontend_and_worker_spa_use_jin_sheng_yu_bei_label() -> None:
    """Candidate filter UI in frontend/index.html and synced worker/src/spa_html.js use '晋升预备'."""
    html = (REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    spa = (REPO_ROOT / "worker" / "src" / "spa_html.js").read_text(encoding="utf-8")
    assert "↑ 晋升预备" in html
    assert "↑ 晋升主攻" not in html
    assert "↑ 晋升预备" in spa
    assert "↑ 晋升主攻" not in spa


def test_non_upgrade_candidates_never_wear_jin_sheng_label() -> None:
    """Watch/demote candidates never keep '晋升预备' so card badges stay 1:1 aligned with '↑ 晋升预备 (N)' filter."""
    from src.research.state_machine import sanitize_candidate_tier_label

    assert sanitize_candidate_tier_label("晋升预备", "生物医药与创新药", "watch") == "强化跟踪"
    assert sanitize_candidate_tier_label("晋升预备", "能源与油气生产", "demote") == "弱化/淘汰"
    assert sanitize_candidate_tier_label("晋升预备", "企业软件与AI应用", "upgrade") == "晋升预备"
    assert sanitize_candidate_tier_label("已晋升主攻", "企业软件与AI应用", "upgrade") == "晋升预备"
