"""Regression tests for 2026-12-08 factual audit, sharp-shift model routing, setups anti-contamination, and C1-C6 rotation."""

from __future__ import annotations

from datetime import datetime, timezone

from src.config import SymbolSpec
from src.ingestion import IngestionBundle
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.ingestion.news_aggregator import AggregatedNews
from src.ingestion.primary_sources import PrimarySignals
from src.models.schemas import (
    AnalyticsData,
    CandidateItem,
    LinkageTrend,
    LiveResponse,
    MainlineItem,
    MetaInfo,
    NewsResponse,
    QuantTechnicals,
    QuoteItem,
    StateResponse,
)
from src.research.analyst import (
    _detect_sharp_market_regime_shift,
    _extract_syms as analyst_extract_syms,
    _resolve_deepseek_attempt_plan,
    _resolve_gemini_attempt_plan,
)
from src.research.auditor import audit_and_repair_state
from src.research.quant_signals import format_quant_briefing_lines
from src.research.setups import _setup, _validate_setup_llm_copy_against_valuation
from src.research.state_machine import (
    GovernanceDecision,
    _compute_basket_returns,
    _extract_syms,
    evolve_state,
)


def _make_series(
    sym: str,
    name: str,
    *,
    closes: list[float],
    chg_1d: float,
    r5: float,
    r20: float,
    category: str = "equity_cyber",
    last_high: float | None = None,
    last_low: float | None = None,
) -> SymbolSeries:
    n = len(closes)
    dates = [f"2026-10-{d:02d}" for d in range(1, min(31, n + 1))]
    if len(dates) < n:
        dates += [f"2026-11-{d:02d}" for d in range(1, n - len(dates) + 1)]
    # Ensure final date is recent (2026-12-07)
    dates[-1] = "2026-12-07"
    if n >= 2:
        dates[-2] = "2026-12-04"
    highs = [c * 1.015 for c in closes]
    lows = [c * 0.985 for c in closes]
    if last_high is not None:
        highs[-1] = last_high
    if last_low is not None:
        lows[-1] = last_low
    vols = [2_000_000.0] * n
    price = closes[-1]
    quote = QuoteItem(
        sym=sym,
        name=name,
        price=price,
        chg=chg_1d,
        r5=r5,
        r20=r20,
        tsUtc="2026-12-07T16:30:00Z",
        source="yahoo_chart",
    )
    return SymbolSeries(
        spec=SymbolSpec(sym=sym, name=name, category=category, region="US"),
        quote=quote,
        dates=dates,
        closes=closes,
        highs=highs,
        lows=lows,
        volumes=vols,
        high_52w=max(highs) * 1.04,
    )


def _make_bundle(series_list: list[SymbolSeries], *, session: str = "INTRADAY") -> IngestionBundle:
    now_utc = datetime(2026, 12, 7, 16, 35, tzinfo=timezone.utc)
    smap = {s.spec.sym: s for s in series_list}
    quotes = [s.quote for s in series_list if s.quote is not None]
    live = LiveResponse(
        updatedAt="2026-12-08 00:35 UTC+8",
        updatedAtEt="12-07 11:35 ET",
        marketSession=session,
        count=len(quotes),
        quotes=quotes,
    )
    market = MarketSnapshot(
        fetched_at_utc=now_utc,
        live=live,
        series_map=smap,
        corr_labels=["SPY", "QQQ", "TLT", "GLD", "NVDA", "BTC"],
        corr_matrix=[[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)],
        corr_samples=[[20] * 6 for _ in range(6)],
        spark_labels=[f"D-{10-i}" for i in range(10)] + ["Now"],
        symbol_sparks={},
        linkage_trend=LinkageTrend(labels=[], series=[]),
        rotation_assets=[],
    )
    return IngestionBundle(
        fetched_at_utc=now_utc,
        market=market,
        primary=PrimarySignals(fetched_at_utc=now_utc),
        news=AggregatedNews(
            fetched_at_utc=now_utc,
            response=NewsResponse(updatedAt="2026-12-08 00:35 UTC+8", count=0, items=[]),
            research_items=[],
        ),
    )


def _minimal_state(
    *,
    mainlines: list[MainlineItem] | None = None,
    candidates: list[CandidateItem] | None = None,
) -> StateResponse:
    base_ml = MainlineItem(
        id="M1",
        title="网络安全与零信任硬预算主升",
        anchor_sym="PANW",
        score=82,
        first_seen="2026-12-04",
        status="[First_seen: 2026-12-04 | Score: 82] 跟踪",
        action="核心主攻 · 板块内从高估值轮向低估值腿",
        action_tone="sage",
        stocks="PANW:零信任总锚, FTNT:低估值进攻腿, S:弹性网安逆势, NET:高倍数云安全",
        chain="当下增量是 S 和 FTNT 逆市扛 | 二阶印证说明资金在做「成长高波 → 订阅现金流」的迁徙 | 机制在于高利率下预算转向 | 落点到 PANW 现价 445.97 美元 (BBI 下方、距 52W 高点 -6.3%)",
        plain="网安今天不是主线涨，是主线「内部分化涨」——S 和 FTNT 逆市扛，龙头 CRWD、ZS 高位杀。",
        summary="PANW 处于 BBI 下方，观察 440 美元防守。",
        watch_points="盯住 S 与 FTNT 盘中表现。",
        source_url="https://finance.yahoo.com/quote/PANW",
        accel=462.0,
        flip=440.0,
        spark=[100.0] * 11,
        technicals=QuantTechnicals(bbi=410.97, above_bbi=True),
    )
    mls = list(mainlines or [base_ml])
    while len(mls) < 5:
        i = len(mls) + 1
        mls.append(base_ml.model_copy(update={"id": f"M{i}", "anchor_sym": "SPY", "stocks": "SPY:标普500, QQQ:纳指100", "action_tone": "ochre", "chain": "步骤一 | 步骤二 | 步骤三", "plain": "大盘震荡观察。"}))
    cands = list(candidates or [])
    while len(cands) < 6:
        i = len(cands) + 1
        cands.append(
            CandidateItem(
                id=f"C{i}",
                name=f"候补观察{i}",
                tier="watch",
                tier_label="强化跟踪",
                tone="ochre",
                linked_to="M1",
                stocks="QQQ:纳指100, SPY:标普500",
                r5=0.5,
                r20=1.2,
                first_seen="2026-12-04",
                plain="常规跟踪。",
                rule="站稳 BBI 观察。",
            )
        )
    return StateResponse(
        serverSyncedAt="2026-12-07 20:00 UTC+8",
        meta=MetaInfo(
            updated_at="12-07 11:35 ET · 盘中防抖动锁定",
            updated_at_short="12-07 11:35 ET",
            badge="盘中跟踪",
            headline="盘中观察",
            plain_guide="关注主线强弱。",
            next_gate="收盘定型",
            regime="震荡分化",
            stance="控仓观察",
            vix_note="VIX 中性",
            tnx_note="10Y 高位",
            btc_note="BTC 震荡",
        ),
        mainlines=mls,
        candidates=cands,
        analytics=AnalyticsData(
            sparkLabels=[f"D-{10-i}" for i in range(10)] + ["Now"],
            corrLabels=["SPY", "QQQ", "TLT", "GLD", "NVDA", "BTC"],
            corrMatrix=[[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)],
            corrSamples=[[20] * 6 for _ in range(6)],
        ),
    )


def test_auditor_fixes_m1_cyber_bbi_1d_contradiction_tone_and_inline_arrow() -> None:
    # Real 2026-12-07 intraday scenario: PANW -3.55% (ABOVE BBI 410.97), FTNT -4.84%, NET -4.66%, S +1.22%
    panw_closes = [395.0 + i * 2.0 for i in range(29)] + [450.02]
    ftnt_closes = [142.0 + i * 1.1 for i in range(29)] + [169.62]
    s_closes = [25.0 + i * 0.25 for i in range(29)] + [32.28]
    net_closes = [325.0 + i * 1.6 for i in range(29)] + [366.13]
    spy_closes = [700.0 + i * 0.8 for i in range(29)] + [720.90]
    qqq_closes = [630.0 + i * 0.6 for i in range(29)] + [643.25]

    bundle = _make_bundle([
        _make_series("PANW", "Palo Alto", closes=panw_closes, chg_1d=-3.55, r5=11.67, r20=15.0),
        _make_series("FTNT", "Fortinet", closes=ftnt_closes, chg_1d=-4.84, r5=18.47, r20=22.0),
        _make_series("S", "SentinelOne", closes=s_closes, chg_1d=1.22, r5=24.68, r20=30.0),
        _make_series("NET", "Cloudflare", closes=net_closes, chg_1d=-4.66, r5=10.36, r20=18.0),
        _make_series("SPY", "S&P 500", closes=spy_closes, chg_1d=-0.99, r5=0.5, r20=2.0, category="index_etf"),
        _make_series("QQQ", "Nasdaq 100", closes=qqq_closes, chg_1d=-1.71, r5=0.2, r20=1.5, category="index_etf"),
    ])
    state = _minimal_state()
    repaired, report = audit_and_repair_state(state, bundle)
    m1 = repaired.mainlines[0]

    assert "BBI 上方" in m1.chain
    assert "BBI 下方" not in m1.chain
    assert "BBI 上方" in m1.summary
    assert "S 和 FTNT 逆市扛" not in m1.plain
    assert "FTNT当日-4.84%未抗跌" in m1.plain
    assert m1.action_tone == "ochre"
    assert "高位回撤防守" in m1.action
    assert "→" not in m1.chain
    assert any("BBI 位置误判" in r for r in report.repairs)
    assert any("逆市/抗跌" in r for r in report.repairs)


def test_quant_briefing_lines_include_1d_and_dynamic_cyber_symbols() -> None:
    panw = _make_series("PANW", "Palo Alto", closes=[395.0 + i * 2.0 for i in range(29)] + [450.02], chg_1d=-3.55, r5=11.67, r20=15.0)
    ftnt = _make_series("FTNT", "Fortinet", closes=[142.0 + i * 1.1 for i in range(29)] + [169.62], chg_1d=-4.84, r5=18.47, r20=22.0)
    spy = _make_series("SPY", "S&P 500", closes=[700.0 + i * 0.8 for i in range(29)] + [720.90], chg_1d=-0.99, r5=0.5, r20=2.0, category="index_etf")
    bundle = _make_bundle([panw, ftnt, spy])

    lines = format_quant_briefing_lines(bundle.market, symbols=("PANW", "FTNT", "SPY"))
    joined = "\n".join(lines)
    assert "PANW" in joined and "1D=-3.55%[单日急跌·禁写逆市/抗跌]" in joined and "BBI=" in joined and "(上方)" in joined
    assert "FTNT" in joined and "1D=-4.84%[单日急跌·禁写逆市/抗跌]" in joined


def test_sharp_shift_upgrades_model_routing_even_during_intraday_lock(monkeypatch) -> None:
    monkeypatch.delenv("DESK_STRONG_MODEL_ON_SHARP_SHIFT", raising=False)
    monkeypatch.delenv("DEEPSEEK_USE_PRO_FOR_REBALANCE", raising=False)
    spy = _make_series("SPY", "S&P 500", closes=[720.0] * 30, chg_1d=-1.45, r5=-1.0, r20=1.0, category="index_etf")
    bundle = _make_bundle([spy])
    decision = GovernanceDecision(
        window="INTRADAY_LOCK",
        market_session="INTRADAY",
        allow_structural_rebalance=False,
        is_holiday=False,
        holiday_name=None,
        reason="盘中锁定",
        badge_suffix="盘中防抖动锁定",
    )
    shifted, reason = _detect_sharp_market_regime_shift(bundle, None, decision)
    assert shifted is True
    assert "SPY" in reason

    # Fail-safe default: unset DESK_STRONG_MODEL_ON_SHARP_SHIFT stays on routine flash/flash-lite
    assert _resolve_gemini_attempt_plan(decision, sharp_shift=True)[0][0] == "gemini-3.5-flash-lite"
    assert _resolve_deepseek_attempt_plan(decision, sharp_shift=True)[0][0] == "deepseek-flash"

    # Explicit opt-in upgrades both providers even during INTRADAY_LOCK
    monkeypatch.setenv("DESK_STRONG_MODEL_ON_SHARP_SHIFT", "1")
    gm_plan = _resolve_gemini_attempt_plan(decision, sharp_shift=True)
    ds_plan = _resolve_deepseek_attempt_plan(decision, sharp_shift=True)
    assert gm_plan[0][0] == "gemini-3.8-flash"
    assert "pro" in ds_plan[0][0].lower() or "reasoner" in ds_plan[0][0].lower()

    gm_calm = _resolve_gemini_attempt_plan(decision, sharp_shift=False)
    ds_calm = _resolve_deepseek_attempt_plan(decision, sharp_shift=False)
    assert gm_calm[0][0] == "gemini-3.5-flash-lite"
    assert ds_calm[0][0] == "deepseek-flash"

    # Also verify real Pydantic SessionRotation / SessionTheme schema (no .active / .member_count attrs)
    from src.models.schemas import SessionPrint, SessionRotation, SessionTheme

    spy_flat = _make_series("SPY", "S&P 500", closes=[720.0] * 30, chg_1d=-0.2, r5=0.1, r20=1.0, category="index_etf")
    b_rot = _make_bundle([spy_flat])
    b_rot.market.live.session_rotation = SessionRotation(
        session="INTRADAY",
        sampled_utc="2026-12-07T16:35:00Z",
        benchmark=SessionPrint(sym="SPY", change=-0.2, trade_utc="2026-12-07T16:35:00Z", price=720.0),
        themes=[
            SessionTheme(
                name="网络安全与零信任",
                members=[
                    SessionPrint(sym="PANW", change=-3.5, trade_utc="2026-12-07T16:35:00Z", price=450.0),
                    SessionPrint(sym="FTNT", change=-4.8, trade_utc="2026-12-07T16:35:00Z", price=169.6),
                ],
                change=-4.15,
                excess=-3.95,
                outperformers=0,
            )
        ],
        universe=19,
    )
    rot_shifted, rot_reason = _detect_sharp_market_regime_shift(b_rot, None, decision)
    assert rot_shifted is True
    assert "网络安全与零信任" in rot_reason


def test_setups_sharp_drop_chase_gates_and_no_llm_score_inflation() -> None:
    ftnt = _make_series(
        "FTNT", "Fortinet",
        closes=[142.0 + i * 1.1 for i in range(29)] + [169.62],
        chg_1d=-4.84, r5=18.47, r20=22.0,
        last_high=182.0, last_low=168.5,
    )
    mod = _make_series(
        "MOD", "Modexus",
        closes=[100.0 + i * 1.5 for i in range(29)] + [196.68],
        chg_1d=37.93, r5=37.39, r20=103.58,
        last_high=207.54, last_low=189.28,
        category="equity_power",
    )
    spy = _make_series("SPY", "S&P 500", closes=[700.0 + i * 0.5 for i in range(29)] + [720.90], chg_1d=-0.99, r5=0.5, r20=2.0, category="index_etf")
    bundle = _make_bundle([ftnt, mod, spy])

    ftnt_setup = _setup(
        ftnt, "M1", bundle.market,
        mainline_score=82,
        llm_hint={"alloc_pct": 14, "role_label": "低估值进攻腿", "catalyst_thesis": "FTNT 逆市扛，站稳低估值进攻主线。"},
    )
    assert ftnt_setup.conviction_tier == "C"
    assert ftnt_setup.conviction_score <= 58
    assert ftnt_setup.risk_guide is not None and ftnt_setup.risk_guide.eligible is False
    assert "逆市扛" not in ftnt_setup.catalyst_note

    mod_setup = _setup(
        mod, "M5", bundle.market,
        mainline_score=80,
        llm_hint={"alloc_pct": 12, "role_label": "已晋升事件主攻", "catalyst_thesis": "MOD 暴涨主攻。"},
    )
    assert mod_setup.conviction_tier == "C"
    assert mod_setup.risk_guide is not None and mod_setup.risk_guide.eligible is False

    ok_1d, reason_1d = _validate_setup_llm_copy_against_valuation("FTNT 逆市抗跌领跑", None, ret_1d_pct=-4.84, above_bbi=True)
    assert ok_1d is False and "price_direction_inverted" in reason_1d
    ok_bbi, reason_bbi = _validate_setup_llm_copy_against_valuation("PANW 位于 BBI 下方等待修复", None, ret_1d_pct=-1.0, above_bbi=True)
    assert ok_bbi is False and "bbi_position_inverted" in reason_bbi


def test_candidate_rotation_fixes_delimiters_buyout_isolation_stale_copy_and_bidirectional_demote() -> None:
    c1_stocks = "MOD:并购标的(盘后$237.50暴涨66.56%已近封顶) · VRT:同赛道龙头(盘后$193.57自-6.81%回升 · 盘后高$205.54)"
    c2_stocks = "LITE:Lumentum($555.52跌3.87% · 并购被收购方)、MRVL:迈威尔($147.26跌3.06% · 并购方)"
    assert _extract_syms(c1_stocks) == ["MOD", "VRT"]
    assert analyst_extract_syms(c1_stocks) == ["MOD", "VRT"]
    assert _extract_syms(c2_stocks) == ["LITE", "MRVL"]

    mod = _make_series("MOD", "Modexus", closes=[140.0] * 29 + [196.68], chg_1d=37.93, r5=37.39, r20=103.58)
    vrt = _make_series("VRT", "Vertiv", closes=[190.0] * 29 + [175.79], chg_1d=-8.22, r5=-6.37, r20=-3.87)
    lite = _make_series("LITE", "Lumentum", closes=[560.0] * 29 + [547.31], chg_1d=-5.29, r5=-0.62, r20=1.62)
    mrvl = _make_series("MRVL", "Marvell", closes=[150.0] * 29 + [145.04], chg_1d=-4.53, r5=0.07, r20=2.72)
    spy = _make_series("SPY", "S&P 500", closes=[720.0] * 30, chg_1d=-0.99, r5=0.5, r20=2.0, category="index_etf")
    bundle = _make_bundle([mod, vrt, lite, mrvl, spy])

    # Buyout target MOD must be excluded when tradable peer VRT exists
    r5_c1, r20_c1 = _compute_basket_returns(c1_stocks, bundle.market, 33.72, 98.15)
    assert r5_c1 == -6.37
    assert r20_c1 == -3.87

    prev_c1 = CandidateItem(
        id="C1",
        name="三星收购 Modexus 引爆数据中心电力基建",
        tier="upgrade",
        tier_label="已晋升事件主攻",
        tone="sage",
        linked_to="M5",
        stocks=c1_stocks,
        r5=33.72,
        r20=98.15,
        first_seen="2026-12-04",
        plain="MOD 盘后从 $142.59 直冲 $237.50，真正可交易的是外溢效应——维谛作为同赛道龙头盘后回升。",
        rule="等开盘确认。",
    )
    prev_c2 = CandidateItem(
        id="C2",
        name="光模块换股并购套利等待闭合",
        tier="upgrade",
        tier_label="准备升级",
        tone="sage",
        linked_to="M4",
        stocks=c2_stocks,
        r5=-0.43,
        r20=1.81,
        first_seen="2026-12-04",
        plain="LITE 与 MRVL 换股并购推进。",
        rule="等待并购闭合。",
    )
    prev_state = _minimal_state(candidates=[prev_c1, prev_c2])
    # Draft with completely unrelated candidates to test locked-window stale refresh + buyout demotion
    draft_state = _minimal_state()

    lock_decision = GovernanceDecision(
        window="INTRADAY_LOCK",
        market_session="INTRADAY",
        allow_structural_rebalance=False,
        is_holiday=False,
        holiday_name=None,
        reason="盘中锁窗",
        badge_suffix="盘中防抖动锁定",
    )
    evolved_lock = evolve_state(draft_state, prev_state, lock_decision, bundle.fetched_at_utc, bundle.market)
    ec1, ec2 = evolved_lock.candidates[0], evolved_lock.candidates[1]
    assert ec1.tier == "watch"
    assert ec1.tier_label == "并购套利观察"
    assert ec1.r5 == -6.37
    assert "盘后$237.50" not in ec1.stocks
    assert "196.68" in ec1.stocks and "175.79" in ec1.stocks
    assert ec2.tier == "watch"
    assert ec2.tier_label == "并购套利观察"

    # Rebalance window: non-buyout candidate with weak r5 must pull back from upgrade -> watch
    weak_upgrade = CandidateItem(
        id="C3",
        name="通用半导体观察",
        tier="upgrade",
        tier_label="准备升级",
        tone="sage",
        linked_to="M1",
        stocks="VRT:维谛, MRVL:迈威尔",
        r5=-2.0,
        r20=1.0,
        first_seen="2026-12-04",
        plain="跟踪动量。",
        rule="放量站稳。",
    )
    rebal_decision = GovernanceDecision(
        window="REBALANCE_WINDOW",
        market_session="AFTER_HOURS",
        allow_structural_rebalance=True,
        is_holiday=False,
        holiday_name=None,
        reason="收盘调仓",
        badge_suffix="盘后调仓",
    )
    evolved_rebal = evolve_state(
        _minimal_state(candidates=[prev_c1, prev_c2, weak_upgrade]),
        prev_state,
        rebal_decision,
        bundle.fetched_at_utc,
        bundle.market,
    )
    assert evolved_rebal.candidates[0].tier == "watch"
    assert evolved_rebal.candidates[1].tier == "watch"
    assert evolved_rebal.candidates[2].tier == "watch"


def test_forensic_fixes_role_label_cap_d_tier_copy_stale_rate_title_and_outlier_rotation() -> None:
    from src.ingestion.session_rotation import _robust_theme_change
    from src.research.setups import _allocate_portfolio_positions

    # 1) Single buyout outlier (+38%) must NOT turn a -5% dumping sector into a positive leader
    assert _robust_theme_change([38.0, -5.0, -6.0, -4.0]) == -5.0
    assert _robust_theme_change([2.0, 2.5, 3.0]) == 2.5

    # 2) Stale '利率缓和' title must be repaired when 10Y yield >= 4.5% and rising over 5D
    gld_closes = [335.0 + i * 0.3 for i in range(29)] + [344.33]
    tnx_closes = [4.70 + i * 0.01 for i in range(29)] + [5.00]
    spy_closes = [720.0] * 30
    bundle = _make_bundle([
        _make_series("GLD", "Gold ETF", closes=gld_closes, chg_1d=-0.74, r5=3.72, r20=5.0, category="hedge_etf"),
        _make_series("^TNX", "10Y Yield", closes=tnx_closes, chg_1d=0.5, r5=1.60, r20=4.0, category="macro_rate"),
        _make_series("SPY", "S&P 500", closes=spy_closes, chg_1d=-0.99, r5=0.5, r20=2.0, category="index_etf"),
    ])
    m2 = _minimal_state().mainlines[0].model_copy(
        update={
            "id": "M1",
            "title": "黄金避险与宏观利率缓和共振",
            "anchor_sym": "GLD",
            "action": "核心防守主攻 · 测试",
            "action_tone": "sage",
            "stocks": "GLD:黄金ETF, SPY:标普500",
            "chain": "步骤一 | 步骤二 | 步骤三",
            "plain": "高分母利率压制黄金。",
            "summary": "黄金高位震荡。",
            "accel": 350.0,
            "flip": 340.0,
            "technicals": QuantTechnicals(bbi=341.0, above_bbi=True),
        }
    )
    repaired, _ = audit_and_repair_state(_minimal_state(mainlines=[m2]), bundle)
    assert "利率缓和" not in repaired.mainlines[0].title
    assert "高利率博弈" in repaired.mainlines[0].title

    # 3) Setup role label consistency: 1%-4% weight never wears '核心重仓', hedge ETF never wears '晋升主攻'
    xlp = _make_series("XLP", "Staples ETF", closes=[89.0 + i * 0.12 for i in range(29)] + [92.71], chg_1d=0.09, r5=1.51, r20=2.78, category="defensive_etf")
    panw = _make_series("PANW", "Palo Alto", closes=[395.0 + i * 2.0 for i in range(29)] + [452.47], chg_1d=-3.03, r5=11.5, r20=15.0)
    b2 = _make_bundle([xlp, panw, _make_series("SPY", "S&P 500", closes=spy_closes, chg_1d=-0.99, r5=0.5, r20=2.0, category="index_etf")])
    s_xlp = _setup(xlp, "M5", b2.market, mainline_score=75)
    s_panw = _setup(panw, "M1", b2.market, mainline_score=80)
    sized = _allocate_portfolio_positions(
        [s_xlp, s_panw],
        macro_budget_pct=40,
        target_portfolio_pct=5,
        llm_setup_hints={
            "XLP": {"role_label": "晋升主攻", "alloc_pct": 4},
            "PANW": {"role_label": "核心重仓", "alloc_pct": 1},
        },
    )
    by_sym = {x.symbol: x for x in sized}
    assert "主攻" not in by_sym["XLP"].position_label
    assert "核心重仓" not in by_sym["PANW"].position_label

    # 4) Majority-down guard: 3/4 cyber names red + anchor <= -2.5% downgrades sage -> ochre even if 1 green outlier lifts avg > -2.5%
    b_maj = _make_bundle([
        _make_series("PANW", "Palo Alto", closes=[395.0 + i * 2.0 for i in range(29)] + [452.0], chg_1d=-2.95, r5=12.0, r20=15.0),
        _make_series("FTNT", "Fortinet", closes=[142.0 + i * 1.1 for i in range(29)] + [170.0], chg_1d=-4.37, r5=17.0, r20=20.0),
        _make_series("NET", "Cloudflare", closes=[325.0 + i * 1.6 for i in range(29)] + [366.0], chg_1d=-4.74, r5=10.0, r20=18.0),
        _make_series("S", "SentinelOne", closes=[25.0 + i * 0.25 for i in range(29)] + [32.8], chg_1d=3.04, r5=25.0, r20=30.0),
        _make_series("SPY", "S&P 500", closes=spy_closes, chg_1d=-1.04, r5=0.5, r20=2.0, category="index_etf"),
    ])
    m_maj = _minimal_state().mainlines[0].model_copy(
        update={
            "action": "核心主攻 · FOMC前高估值硬预算遭杀估值",
            "action_tone": "sage",
            "plain": "S 逆势涨 3%，高估值网安回落。",
            "chain": "步骤一 | 步骤二 | 步骤三",
            "summary": "PANW 在 BBI 上方。",
        }
    )
    rep_maj, _ = audit_and_repair_state(_minimal_state(mainlines=[m_maj]), b_maj)
    assert rep_maj.mainlines[0].action_tone == "ochre"
    assert "高位回撤防守" in rep_maj.mainlines[0].action


def test_c_series_rotation_hardening_oversold_bounce_dedup_vrt_and_frontend_bindings() -> None:
    from pathlib import Path
    from src.config import ROTATION_THEMES, SYMBOL_SPEC_MAP

    # 1) VRT is in live spec & power rotation theme so C1 never runs quote-blind
    assert "VRT" in SYMBOL_SPEC_MAP
    assert "VRT" in ROTATION_THEMES["公用事业与发电"]

    # 2) Oversold bounce (r5=+19.2%, r20=-7.7%) cannot stay green 'upgrade' in locked or rebalance windows
    ionq = _make_series("IONQ", "IonQ", closes=[33.0] * 24 + [26.0, 27.0, 28.0, 29.0, 30.0, 31.0], chg_1d=0.34, r5=18.41, r20=-4.68)
    rgti = _make_series("RGTI", "Rigetti", closes=[11.8] * 24 + [8.9, 9.2, 9.6, 10.0, 10.4, 10.76], chg_1d=0.75, r5=20.71, r20=-8.47)
    spy = _make_series("SPY", "SPY", closes=[720.0] * 30, chg_1d=-1.0, r5=-1.5, r20=1.0, category="index_etf")
    xle = _make_series("XLE", "Energy ETF", closes=[90.0 + i * 0.2 for i in range(30)], chg_1d=0.3, r5=2.8, r20=7.5, category="sector_etf")
    xom = _make_series("XOM", "Exxon", closes=[115.0 + i * 0.3 for i in range(30)], chg_1d=0.4, r5=3.1, r20=8.2)
    cvx = _make_series("CVX", "Chevron", closes=[155.0 + i * 0.3 for i in range(30)], chg_1d=0.3, r5=2.9, r20=6.8)
    oxy = _make_series("OXY", "Occidental", closes=[55.0 + i * 0.15 for i in range(30)], chg_1d=0.5, r5=3.4, r20=7.1)
    panw = _make_series("PANW", "Palo Alto", closes=[400.0 + i * 1.5 for i in range(30)], chg_1d=-3.0, r5=12.0, r20=18.0)
    ftnt = _make_series("FTNT", "Fortinet", closes=[145.0 + i * 0.8 for i in range(30)], chg_1d=-4.0, r5=10.0, r20=15.0)
    bundle = _make_bundle([ionq, rgti, spy, xle, xom, cvx, oxy, panw, ftnt])

    c_quantum = CandidateItem(
        id="C1",
        tier="upgrade",
        tier_label="高赔率备选",
        tone="sage",
        name="量子计算高波事件博弈",
        linked_to="M1",
        stocks="IONQ:IonQ(31.0), RGTI:Rigetti(10.76)",
        r5=19.22,
        r20=-7.68,
        first_seen="2026-12-04",
        plain="短线抗跌。",
        rule="防冲高回落。",
    )
    # Buyout with missing live quotes must not carry +101% stale fallback_r20
    c_blind_buyout = CandidateItem(
        id="C2",
        tier="watch",
        tier_label="并购套利观察",
        tone="ochre",
        name="某收购并购事件",
        linked_to="M5",
        stocks="ZZZ1:并购标的($200), ZZZ2:同业龙头",
        r5=35.87,
        r20=101.33,
        first_seen="2026-12-04",
        plain="并购跟踪。",
        rule="不追高。",
    )
    prev_state = _minimal_state(candidates=[c_quantum, c_blind_buyout])
    lock_dec = GovernanceDecision(
        window="INTRADAY_LOCK",
        market_session="INTRADAY",
        allow_structural_rebalance=False,
        is_holiday=False,
        holiday_name=None,
        reason="盘中锁定",
        badge_suffix="盘中防抖",
    )
    ev_lock = evolve_state(prev_state, prev_state, lock_dec, bundle.fetched_at_utc, bundle.market)
    assert ev_lock.candidates[0].tier == "watch"
    assert ev_lock.candidates[0].tier_label == "超跌反抽观察"
    assert ev_lock.candidates[1].r5 == 0.0
    assert ev_lock.candidates[1].r20 == 0.0

    # 3) Rebalance window replaces duplicate mainline overlap & 2nd buyout with fresh canonical rotation theme (能源与油气生产)
    c_dup_ml = CandidateItem(
        id="C3",
        tier="watch",
        tier_label="重复主线",
        tone="ochre",
        name="网安重复替补",
        linked_to="M1",
        stocks="PANW:派拓, FTNT:飞塔",
        r5=11.0,
        r20=16.5,
        first_seen="2026-12-04",
        plain="与主线M1重合。",
        rule="观察。",
    )
    c_buyout_2 = CandidateItem(
        id="C4",
        tier="watch",
        tier_label="并购套利观察",
        tone="ochre",
        name="第二起换股并购套利",
        linked_to="M4",
        stocks="ZZZ3:被收购方, ZZZ4:同业",
        r5=1.0,
        r20=2.0,
        first_seen="2026-12-04",
        plain="第二起并购。",
        rule="等闭合。",
    )
    rebal_dec = GovernanceDecision(
        window="REBALANCE_WINDOW",
        market_session="AFTER_HOURS",
        allow_structural_rebalance=True,
        is_holiday=False,
        holiday_name=None,
        reason="收盘调仓",
        badge_suffix="盘后调仓",
    )
    m_cyber = _minimal_state().mainlines[0].model_copy(
        update={"anchor_sym": "PANW", "stocks": "PANW:派拓, FTNT:飞塔"}
    )
    draft_rebal = _minimal_state(mainlines=[m_cyber], candidates=[c_quantum, c_blind_buyout, c_dup_ml, c_buyout_2])
    ev_rebal = evolve_state(draft_rebal, prev_state, rebal_dec, bundle.fetched_at_utc, bundle.market)
    assert ev_rebal.candidates[0].tier == "watch"
    assert ev_rebal.candidates[0].tier_label == "超跌反抽观察"
    names = [c.name for c in ev_rebal.candidates]
    assert "能源与油气生产" in names
    assert "网安重复替补" not in names

    # 4) Frontend SPA fixes: ticker-based theme matching, real sort order, theme_comparison[0] lead, outlier clamp
    html = (Path(__file__).resolve().parents[1] / "frontend" / "index.html").read_text(encoding="utf-8")
    assert "function matchCandidateTheme(" in html
    assert "hit >= 2 || (hit === 1 && candSyms.size === 1)" in html
    assert "a.as_of && b.as_of ? 0" not in html
    assert "(STORE.state?.theme_comparison || [])[0]" in html
    assert "const X_CAP = 55" in html

