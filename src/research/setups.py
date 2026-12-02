"""Derive multi-playbook setups, 0-100 real-money conviction rankings, and anchor reviews."""

from __future__ import annotations

from datetime import date, timedelta
from statistics import median
from typing import Any, Literal
from urllib.parse import quote as url_quote

from src.config import ROTATION_THEMES, TZ_ET
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.models.schemas import (
    AnchorReview,
    ConvictionPillars,
    MainlineItem,
    ResearchSetup,
    SetupValuation,
)
from src.research.quant_signals import (
    SymbolQuantProfile,
    compute_net_reward_risk,
    compute_reference_risk_guide,
    compute_symbol_quant_profile,
    compute_theme_rrg_map,
    is_crypto_observation_only,
)
from src.research.state_machine import GovernanceDecision

_DEFENSIVE_REFERENCES = {"XLE", "LMT", "XLP", "XLU", "TLT", "GLD"}
_HIGH_RISK_CATEGORIES = {"equity_cloud_power", "equity_crypto"}
_BROAD_BENCHMARK_EXCLUDES = {"^GSPC", "^IXIC", "SPY", "HYG", "LQD"}
_CATEGORY_LABELS = {
    "leader": "右侧主升",
    "dip": "错杀回撤",
    "hedge": "防御对冲",
    "spec": "高波观察",
    "avoid": "风险警示",
    "watch": "观察等待",
}
_CONVICTION_TIER_LABELS: dict[Literal["A", "B", "C", "D"], str] = {
    "A": "A级 · 真金白银击球",
    "B": "B级 · 右侧试错观察",
    "C": "C级 · 等待确认信号",
    "D": "D级 · 风控否决回避",
}


def _roster(mainline: MainlineItem) -> list[str]:
    pairs = (pair.partition(":")[0].strip().upper() for pair in mainline.stocks.split(",") if ":" in pair)
    return list(dict.fromkeys((mainline.anchor_sym.upper(), *pairs)))


_US_TRADED_EQUITY_OVERRIDES = {"ASML"}
_CORE_MUST_CONSIDER: tuple[tuple[str, str], ...] = (
    ("TSM", "M1"),
    ("AVGO", "M1"),
    ("NVDA", "M1"),
    ("ASML", "M1"),
    ("AAPL", "M1"),
    ("LITE", "M1"),
    ("VST", "M4"),
    ("LMT", "M5"),
    ("XLE", "M5"),
    ("XLP", "M1"),
    ("XLU", "M4"),
    ("ITB", "M2"),
    ("TLT", "M2"),
    ("CRWV", "M4"),
    ("COIN", "M5"),
)


def _security_series(market: MarketSnapshot, symbol: str) -> SymbolSeries | None:
    smap = getattr(market, "series_map", None) or {}
    series = smap.get(symbol)
    if series is None or (series.spec.region != "US" and series.spec.sym not in _US_TRADED_EQUITY_OVERRIDES):
        return None
    if series.spec.sym in _BROAD_BENCHMARK_EXCLUDES:
        return None
    category = series.spec.category
    return series if category.startswith("equity_") or category.endswith("etf") else None


def _same_market_kind(left: SymbolSeries, right: SymbolSeries) -> bool:
    return left.spec.category == right.spec.category or (
        left.spec.category.startswith("equity_") and right.spec.category.startswith("equity_")
    )


def _dates_and_closes(series: SymbolSeries, through: date) -> dict[str, float]:
    return {
        day: close
        for day, close in zip(series.dates, series.closes)
        if day <= through.isoformat() and close > 0
    }


def _recent_market_date(day: str, market_date: date) -> bool:
    return (market_date - timedelta(days=7)).isoformat() <= day <= market_date.isoformat()


_OVERSEAS_PEER_MAP: dict[str, tuple[str, str]] = {
    "TSM": ("2330.TW", "台积电台股"),
    "ASML": ("ASML.AS", "阿斯麦欧股"),
    "NVDA": ("000660.KS", "SK海力士"),
}


def _session_print_map(market: MarketSnapshot) -> dict[str, tuple[float, str]]:
    rot = market.live.session_rotation
    if rot is None:
        return {}
    out: dict[str, tuple[float, str]] = {}
    if rot.benchmark is not None:
        out[rot.benchmark.sym.upper()] = (rot.benchmark.change, rot.session)
    for theme in rot.themes:
        for member in theme.members:
            out[member.sym.upper()] = (member.change, rot.session)
    return out


def _symbol_rrg_quadrant(symbol: str, rrg_map: dict[str, dict[str, Any]]) -> str | None:
    sym_u = symbol.upper()
    for theme_name, members in ROTATION_THEMES.items():
        if sym_u in members and theme_name in rrg_map:
            return rrg_map[theme_name].get("quadrant")
    return None


def _infer_mainline_for_symbol(
    symbol: str,
    spec_category: str,
    mainlines: list[MainlineItem],
    ownership: dict[str, str],
) -> str:
    sym_u = symbol.upper()
    if sym_u in ownership:
        return ownership[sym_u]
    for ml in mainlines:
        if sym_u in _roster(ml):
            return ml.id

    # Match peer symbols sharing the same ROTATION_THEMES basket before falling back to title keywords.
    peer_syms: set[str] = set()
    for members in ROTATION_THEMES.values():
        if sym_u in members:
            peer_syms.update(m.upper() for m in members if m.upper() != sym_u)
    if peer_syms:
        for ml in mainlines:
            if any(p in _roster(ml) for p in peer_syms):
                return ml.id

    kw_map: list[tuple[tuple[str, ...], bool]] = [
        (("算力", "半导体", "芯片", "光"), spec_category in {"equity_ai", "equity_semi", "equity_optical", "equity_tech"} or sym_u in {"SOXX", "SMH", "QQQ"}),
        (("电力", "新云", "基建", "公用", "电网", "核电"), spec_category in {"equity_cloud_power", "equity_power"} or sym_u in {"XLU", "VST"}),
        (("利率", "防御", "消费", "债", "美债", "地产", "住房", "建筑", "银行", "金融"), sym_u in {"TLT", "ITB", "XHB", "XLP", "XLF", "KBE"}),
        (("能源", "油", "原油", "油气", "大宗", "黄金", "贵金属", "通胀", "地缘", "军工", "国防"), spec_category == "equity_defense" or sym_u in {"XLE", "XOP", "GLD", "LMT"}),
        (("加密", "流动性", "Beta", "比特币"), spec_category == "equity_crypto"),
    ]
    for kws, matched in kw_map:
        if matched:
            for ml in mainlines:
                if any(k in ml.title for k in kws):
                    return ml.id
    return mainlines[0].id if mainlines else "M1"


def _watch_category(
    series: SymbolSeries,
    drawdown: float | None,
    r5: float | None,
    r20: float | None,
    *,
    forward_pe: float | None = None,
    pe_discount_pct: float | None = None,
    reward_risk: float | None = None,
    tnx_yield: float | None = None,
    quant_profile: SymbolQuantProfile | None = None,
) -> tuple[str, str]:
    sym = series.spec.sym
    is_high_risk = series.spec.category in _HIGH_RISK_CATEGORIES
    ice_veto = bool(quant_profile and quant_profile.ice_veto)
    ice_reason = "；".join(quant_profile.ice_veto_reasons) if (quant_profile and quant_profile.ice_veto_reasons) else ""
    has_quality_val_cushion = (
        not is_high_risk
        and drawdown is not None
        and drawdown >= 25
        and forward_pe is not None
        and 4.0 <= forward_pe <= 40.0
        and pe_discount_pct is not None
        and pe_discount_pct >= 20.0
    )
    if is_high_risk:
        if r5 is not None and r20 is not None and r5 <= -5 and r20 <= -15:
            return "avoid", "高波动板块 5 日与 20 日均深度走弱，缺乏稳健估值安全垫，严控风险。"
        if ice_veto:
            return "avoid", f"高波动板块触发量价否决（{ice_reason}），严控回撤等待放量企稳。"
        return "spec", "所属板块对融资条件或加密波动较敏感，关注回撤和短期动量。"
    if ice_veto and not has_quality_val_cushion and (r5 is not None and r5 <= -2.0):
        return "avoid", f"触发量价否决（{ice_reason}），短线结构转弱，暂勿左侧抄底。"
    if has_quality_val_cushion:
        veto_suffix = f"；但触发量价否决（{ice_reason}），须等放量止跌确认" if ice_veto else ""
        if r5 is not None and r20 is not None and r5 <= -5 and r20 <= -15:
            return (
                "dip",
                f"距 52 周高点回撤 {drawdown:.1f}%，远期 PE {forward_pe:.1f}x（较历史中位折价 {pe_discount_pct:.0f}%）；美股多日仍弱，盯现货放量止跌{veto_suffix}。",
            )
        return (
            "dip",
            f"距 52 周高点回撤 {drawdown:.1f}%，远期 PE {forward_pe:.1f}x（较历史中位折价 {pe_discount_pct:.0f}%），具备估值安全垫，观察承接{veto_suffix}。",
        )
    if r5 is not None and r20 is not None and r5 <= -5 and r20 <= -15:
        return "avoid", "5 日和 20 日均显著走弱，且暂缺充分估值折价保护，观察短期跌势是否延续。"
    if sym in {"ITB", "XHB"} and tnx_yield is not None and tnx_yield >= 4.5 and reward_risk is not None and reward_risk < 0.5:
        return (
            "avoid",
            f"逼近近 20 日区间上沿（盈亏比仅 {reward_risk:.1f}:1），且 10Y 美债 {tnx_yield:.2f}% 高位压制按揭需求，不宜追高。",
        )
    if drawdown is not None and drawdown >= 25:
        if ice_veto:
            return "avoid", f"虽距 52 周高点回撤 {drawdown:.1f}%，但触发量价否决（{ice_reason}），暂不视作健康回撤。"
        if quant_profile and quant_profile.liquidity_sweep_bull:
            return "dip", f"距 52 周高点回撤 {drawdown:.1f}% 后出现 Spring 扫损放量收回，关注右侧底部反转延续。"
        if quant_profile and quant_profile.above_bbi is True:
            return "dip", "深幅回撤后重新站上 BBI 均线，关注底部换手承接与估值修复持续性。"
        return "dip", "处于深幅回撤区间，等待底部缩量企稳与右侧放量承接信号。"
    if sym in _DEFENSIVE_REFERENCES:
        if (
            quant_profile
            and not ice_veto
            and quant_profile.above_bbi is True
            and (r5 is not None and r5 >= 0.5)
        ):
            return "hedge", "站稳 BBI 上方且近期抗跌走强，作为高波期的有效防御对冲锚。"
        return "hedge", "作为防御或行业对照，跟踪它在大盘走弱时的相对表现。"

    # Right-side trend & institutional alpha leader classification (not merely deep drawdowns!)
    if quant_profile and not ice_veto and quant_profile.above_bbi is True:
        leader_signals: list[str] = []
        if quant_profile.vcp_squeeze:
            leader_signals.append("VCP 波动收缩挤压")
        if quant_profile.pocket_pivot:
            leader_signals.append("口袋支点放量")
        if quant_profile.resid_ir60 is not None and quant_profile.resid_ir60 >= 0.6:
            leader_signals.append(f"60日独立残差 IR {quant_profile.resid_ir60:+.1f}")
        if quant_profile.clenow_r2 is not None and quant_profile.clenow_r2 >= 0.55 and (quant_profile.clenow_slope or 0) > 0:
            leader_signals.append(f"趋势拟合 R²={quant_profile.clenow_r2:.2f}")
        if leader_signals or (r5 is not None and r20 is not None and r5 >= 1.0 and r20 >= 2.0):
            sig_txt = "、".join(leader_signals[:2]) if leader_signals else f"5日 {r5:+.1f}% / 20日 {r20:+.1f}%"
            overheat_warn = "；短线偏离偏高忌追涨，宜等均线回踩" if (quant_profile.fly_overheat or quant_profile.fly_cmf_div) else ""
            return "leader", f"站稳 BBI 多头结构（{sig_txt}），属右侧强势领跑标的{overheat_warn}。"

    if ice_veto:
        return "watch", f"触发量价否决（{ice_reason}），跟踪能否重新放量站稳关键均线。"
    return "watch", "跟踪主线内相对强弱和关键突破确认位。"


def _compute_scenario_levels(
    *,
    price: float | None,
    recent_closes: list[float],
    series: SymbolSeries,
    quant_profile: SymbolQuantProfile | None,
    prelim_category: str,
    has_quality_val_cushion: bool,
) -> tuple[float | None, float | None, float | None, str, str]:
    """Compute strictly causal stop/target/RR levels, repairing breakout & Spring edge cases."""
    if not price or price <= 0 or len(recent_closes) < 15:
        return (
            None,
            None,
            None,
            "",
            "需有足够历史收盘价，才计算结构化收益风险比。",
        )

    precision = 4 if price < 10 else 2
    lower_bound = round(min(recent_closes), precision)
    upper_bound = round(max(recent_closes), precision)

    # Case 1: Price sits strictly inside prior 20-session close range
    if len(recent_closes) == 20 and lower_bound < price < upper_bound:
        raw_ratio = (upper_bound - price) / (price - lower_bound)
        if (price - lower_bound) < price * 0.015 or raw_ratio > 12.0:
            return (
                None,
                None,
                None,
                "近20日低点临界",
                "现价紧贴近 20 日收盘低点，机械盈亏比失真（>12:1），先看企稳再评估。",
            )
        return (
            lower_bound,
            upper_bound,
            round(raw_ratio, 2),
            "20日收盘高低区间",
            "区间上下沿为本期之前 20 个交易日收盘价最高与最低值。比值以当前价计算，未计费用和滑点。",
        )

    # Never synthesize breakout/reversal levels for vetoed, avoid, or crypto observe-only names
    if (
        prelim_category == "avoid"
        or is_crypto_observation_only(series.spec.sym, series.spec.category)
        or (quant_profile and quant_profile.ice_veto)
    ):
        return (
            None,
            None,
            None,
            "",
            "现价脱离近 20 日常规区间且处于风控观察/否决态，暂不生成目标止损比。",
        )

    atr = quant_profile.atr14 if (quant_profile and quant_profile.atr14 and quant_profile.atr14 > 0) else price * 0.025

    # Case 2: Right-side breakout at or above prior 20d high -> anchor stop to Chandelier/BBI/AVWAP/ATR
    if price >= upper_bound:
        stop_candidates: list[float] = []
        if quant_profile:
            for anchor_val in (quant_profile.chandelier_22, quant_profile.bbi, quant_profile.avwap_low60):
                if anchor_val is not None and price * 0.84 <= anchor_val <= price * 0.985:
                    stop_candidates.append(anchor_val)
        atr_stop = price - max(price * 0.022, min(price * 0.12, 1.8 * atr))
        stop_candidates.append(atr_stop)
        chosen_stop = round(max(stop_candidates), precision)
        if chosen_stop >= price * 0.995:
            chosen_stop = round(price * 0.965, precision)
        risk_span = price - chosen_stop
        target_span = max(2.6 * atr, risk_span * 1.85)
        chosen_target = round(price + target_span, precision)
        if 0 < chosen_stop < price < chosen_target:
            rr = round((chosen_target - price) / (price - chosen_stop), 2)
            if 0.5 <= rr <= 10.0:
                return (
                    chosen_stop,
                    chosen_target,
                    rr,
                    "突破态ATR×趋势止损锚",
                    "现价突破近 20 日收盘上沿，防守位锚定吊灯/BBI/ATR 动态跟踪支撑，目标按趋势波动扩展测算。",
                )

    # Case 3: Confirmed Wyckoff Spring or deep quality cushion right at 20d low
    if price <= lower_bound and (
        has_quality_val_cushion or (quant_profile and quant_profile.liquidity_sweep_bull)
    ):
        chosen_stop = round(max(0.01, price - max(price * 0.035, min(price * 0.12, 1.6 * atr))), precision)
        poc_ref = quant_profile.poc_90d if (quant_profile and quant_profile.poc_90d and quant_profile.poc_90d > price * 1.03) else upper_bound
        chosen_target = round(max(price * 1.06, poc_ref), precision)
        if 0 < chosen_stop < price < chosen_target:
            rr = round((chosen_target - price) / (price - chosen_stop), 2)
            if 0.8 <= rr <= 10.0:
                return (
                    chosen_stop,
                    chosen_target,
                    rr,
                    "估值/Spring反转结构锚",
                    "现价回撤至近 20 日低位区但具备估值折价或 Spring 扫损信号，按 ATR 防守与上方筹码峰测算。",
                )

    return (
        None,
        None,
        None,
        "",
        "需有 20 个完整历史收盘价，且当前价处于可验证结构区间内，才计算区间收益风险比。",
    )


def _playbook_key_for_setup(
    category: str,
    quant_profile: SymbolQuantProfile | None,
) -> str:
    if quant_profile and quant_profile.ice_veto:
        return "ice_veto_guard"
    if quant_profile and quant_profile.liquidity_sweep_bull:
        return "spring_reversal"
    if quant_profile and (quant_profile.vcp_squeeze or quant_profile.pocket_pivot):
        return "vcp_breakout"
    if category == "leader":
        return "leader_momentum"
    if category == "dip":
        return "deep_value_dip"
    if category == "hedge":
        return "defensive_hedge"
    return "neutral_watch"


def _compute_conviction(
    *,
    series: SymbolSeries,
    category: str,
    valuation: SetupValuation,
    quant_profile: SymbolQuantProfile | None,
    risk_guide_eligible: bool,
    net_rr: float | None,
    macro_budget_pct: int,
    mainline_score: int,
    rrg_quadrant: str | None,
    calibration_map: dict[str, int] | None = None,
) -> tuple[int, Literal["A", "B", "C", "D"], str, ConvictionPillars]:
    """Compute transparent 0-100 Real-Money Conviction Score with hard safety gates."""
    is_equity = series.spec.category.startswith("equity_")
    is_crypto = is_crypto_observation_only(series.spec.sym, series.spec.category)

    # Pillar 1: Macro & Mainline Tailwind (0..15)
    if category == "hedge":
        macro_pts = 8 if macro_budget_pct <= 60 else 5
    else:
        macro_pts = 8 if macro_budget_pct >= 90 else (5 if macro_budget_pct >= 55 else 2)
    ml_pts = 4 if mainline_score >= 70 else (3 if mainline_score >= 55 else (2 if mainline_score >= 40 else 1))
    rrg_pts = {"LEADING": 3, "IMPROVING": 2, "NEUTRAL": 1, "WEAKENING": 1, "LAGGING": 0}.get(rrg_quadrant or "", 1)
    p1_macro = max(0, min(15, macro_pts + ml_pts + rrg_pts))

    # Pillar 2: Trend & Beta-Stripped Residual Alpha (0..25)
    t_pts = 0
    if quant_profile is not None:
        if quant_profile.above_bbi is True:
            t_pts += 9 if quant_profile.bbi_slope_up else 7
        elif quant_profile.above_bbi is False:
            t_pts += 2
        else:
            t_pts += 4
        if quant_profile.macd_state == "bull":
            t_pts += 4
        elif quant_profile.macd_state == "neutral":
            t_pts += 2
        ir = quant_profile.resid_ir60
        if ir is not None:
            if ir >= 1.2:
                t_pts += 6
            elif ir >= 0.5:
                t_pts += 4
            elif ir >= 0.0:
                t_pts += 2
            elif ir > -0.8:
                t_pts += 1
        else:
            t_pts += 2
        if quant_profile.clenow_r2 is not None and (quant_profile.clenow_slope or 0) > 0:
            if quant_profile.clenow_r2 >= 0.65:
                t_pts += 3
            elif quant_profile.clenow_r2 >= 0.40:
                t_pts += 2
        smc = quant_profile.smc_structure or ""
        if smc.startswith("BULL_"):
            t_pts += 3
        elif smc == "RANGE_CONSOLIDATION":
            t_pts += 1
    p2_trend = max(0, min(25, t_pts))

    # Pillar 3: Volume-Price Gate & Institutional Pivot Patterns (0..20)
    v_pts = 0
    if quant_profile is not None and not quant_profile.ice_veto:
        v_pts += 9 if (quant_profile.vol_ratio is not None and quant_profile.vol_ratio >= 1.05) else 7
        if quant_profile.liquidity_sweep_bull:
            v_pts += 5
        if quant_profile.vcp_squeeze:
            v_pts += 4
        if quant_profile.pocket_pivot:
            v_pts += 4
        if quant_profile.ud_vol_ratio50 is not None:
            if quant_profile.ud_vol_ratio50 >= 1.25:
                v_pts += 3
            elif quant_profile.ud_vol_ratio50 >= 1.05:
                v_pts += 1
        if quant_profile.fly_overheat or quant_profile.fly_cmf_div:
            v_pts -= 5
    p3_vol = max(0, min(20, v_pts))

    # Pillar 4: Valuation Cushion & SEC XBRL Quality (0..20)
    if not is_equity:
        p4_val = 14 if (category == "hedge" and macro_budget_pct <= 60) else 12
    else:
        val_pts = 4
        disc = valuation.forward_pe_discount_pct
        pe = valuation.forward_pe
        if disc is not None and pe is not None and 4.0 <= pe <= 45.0:
            if disc >= 25.0:
                val_pts = 10
            elif disc >= 12.0:
                val_pts = 8
            elif disc >= 0.0:
                val_pts = 6
            elif disc >= -15.0:
                val_pts = 4
            else:
                val_pts = 2
        elif pe is not None and 5.0 <= pe <= 28.0:
            val_pts = 6

        q_grade = valuation.quality_grade
        qual_pts = {"A": 10, "B": 7, "C": 3, "D": 0}.get(q_grade or "", 5)
        p4_val = max(0, min(20, val_pts + qual_pts))

    # Pillar 5: Net Reward/Risk & Volume-Profile Supply Structure (0..20)
    rr_pts = 1
    if net_rr is not None:
        if net_rr >= 2.2:
            rr_pts = 12
        elif net_rr >= 1.6:
            rr_pts = 10
        elif net_rr >= 1.2:
            rr_pts = 8
        elif net_rr >= 1.0:
            rr_pts = 5
        elif net_rr >= 0.7:
            rr_pts = 3

    sup_pts = 2
    if quant_profile is not None and quant_profile.overhead_supply_pct is not None:
        ov = quant_profile.overhead_supply_pct
        if ov <= 20.0:
            sup_pts = 5
        elif ov <= 45.0:
            sup_pts = 4
        elif ov <= 70.0:
            sup_pts = 2
        else:
            sup_pts = 0

    avwap_pts = 0
    if (
        quant_profile is not None
        and quant_profile.avwap_low60 is not None
        and series.quote is not None
        and series.quote.price is not None
        and series.quote.price >= quant_profile.avwap_low60
    ):
        avwap_pts = 3
    p5_rr = max(0, min(20, rr_pts + sup_pts + avwap_pts))

    pb_key = _playbook_key_for_setup(category, quant_profile)
    evo_adj = max(-8, min(8, int((calibration_map or {}).get(pb_key, 0))))

    pillars = ConvictionPillars(
        macro_regime=p1_macro,
        trend_alpha=p2_trend,
        volume_pattern=p3_vol,
        valuation_quality=p4_val,
        rr_structure=p5_rr,
        evolution_adj=evo_adj,
    )

    raw_total = p1_macro + p2_trend + p3_vol + p4_val + p5_rr + evo_adj
    hard_blocks = bool(quant_profile and any(f != "CRYPTO_OBSERVE_ONLY" for f in quant_profile.blacklist_flags))

    # Hard Real-Money Trust Gates (一票否决硬门控)
    if (quant_profile and quant_profile.ice_veto) or category == "avoid" or is_crypto or hard_blocks:
        final_score = max(8, min(39, raw_total))
        tier: Literal["A", "B", "C", "D"] = "D"
    elif not risk_guide_eligible or (net_rr is not None and net_rr < 1.0):
        final_score = max(35, min(58, raw_total))
        tier = "C"
    elif quant_profile and (quant_profile.fly_overheat or quant_profile.fly_cmf_div):
        final_score = max(50, min(68, raw_total))
        tier = "B" if final_score >= 62 else "C"
    else:
        final_score = max(20, min(96, raw_total))
        if final_score >= 75 and (net_rr is None or net_rr >= 1.35):
            tier = "A"
        elif final_score >= 62:
            tier = "B"
        elif final_score >= 42:
            tier = "C"
        else:
            tier = "D"

    return final_score, tier, _CONVICTION_TIER_LABELS[tier], pillars


def _build_setup_action_plan(
    *,
    sym: str,
    spec_category: str = "",
    price: float | None,
    stop: float | None,
    target: float | None,
    category: str,
    tier: Literal["A", "B", "C", "D"],
    quant_profile: SymbolQuantProfile | None,
    suggested_pct: float | None,
    net_rr: float | None,
) -> tuple[str, str]:
    """Generate concrete per-card entry zone and 3-step operating rule."""
    if price is None or price <= 0:
        return "等待有效报价", "暂无近期有效报价，等待行情恢复后再评估。"

    prec = 4 if price < 10 else 2
    fmt_p = lambda v: f"${v:.{prec}f}"

    if tier == "D":
        if is_crypto_observation_only(sym, spec_category):
            return (
                "仅作流动性风向标",
                "加密高波动标的仅作美元流动性与风险偏好温度计观测。",
            )
        bbi_ref = f"（BBI {fmt_p(quant_profile.bbi)}）" if (quant_profile and quant_profile.bbi) else ""
        veto_txt = (
            "；".join(quant_profile.ice_veto_reasons[:1])
            if (quant_profile and quant_profile.ice_veto and quant_profile.ice_veto_reasons)
            else "趋势或宏观盈亏比逆风"
        )
        return (
            "禁手回避 · 严禁左侧接刀",
            f"触发风控否决（{veto_txt}）；须待缩量止跌并放量收复关键均线{bbi_ref}后再重评。",
        )

    if tier == "C" or stop is None or target is None:
        anchor_refs: list[str] = []
        if quant_profile and quant_profile.bbi:
            anchor_refs.append(f"BBI {fmt_p(quant_profile.bbi)}")
        if quant_profile and quant_profile.avwap_low60:
            anchor_refs.append(f"AVWAP {fmt_p(quant_profile.avwap_low60)}")
        ref_str = " / ".join(anchor_refs) if anchor_refs else "近20日关键中枢"
        return (
            f"耐心等待 · 盯 {ref_str}",
            f"待回踩 {ref_str} 缩量企稳，或放量突破（量比≥1.15x）再关注。",
        )

    # Tier A or B actionable discipline plan (no redundant stop/target/RR/position-cap repetition)
    support_anchors = [
        v
        for v in (
            quant_profile.bbi if quant_profile else None,
            quant_profile.avwap_low60 if quant_profile else None,
        )
        if v is not None and stop < v <= price * 1.005
    ]
    if quant_profile and (quant_profile.fly_overheat or quant_profile.fly_cmf_div):
        anchor_lo = max(stop * 1.005, support_anchors[0] if support_anchors else price * 0.965)
        anchor_hi = max(stop * 1.012, price * 0.985)
        z_lo, z_hi = min(anchor_lo, anchor_hi), max(anchor_lo, anchor_hi)
        entry_zone = f"忌追高 · 等回踩 {fmt_p(z_lo)}–{fmt_p(z_hi)}"
    elif category == "leader" and (quant_profile and (quant_profile.vcp_squeeze or quant_profile.pocket_pivot)):
        entry_zone = f"右侧支点 {fmt_p(max(stop * 1.005, price * 0.99))}–{fmt_p(price * 1.015)}（勿追高超2%）"
    elif support_anchors:
        sup = max(stop * 1.005, max(support_anchors))
        z_lo, z_hi = min(sup, price), max(sup, price)
        entry_zone = f"回踩承接 {fmt_p(z_lo)}–{fmt_p(z_hi)}"
    else:
        z_lo = min(price * 0.995, max(stop * 1.01, price * 0.985))
        entry_zone = f"试错区间 {fmt_p(z_lo)}–{fmt_p(price)}"

    chand_clause = (
        f"，右侧以 22日吊灯 {fmt_p(quant_profile.chandelier_22)} 移动护利"
        if (quant_profile and quant_profile.chandelier_22 and stop < quant_profile.chandelier_22 < target)
        else ""
    )
    plan = f"{entry_zone}；有效跌破止损位无条件离场{chand_clause}。"
    return entry_zone, plan


def _setup(
    series: SymbolSeries,
    mainline_id: str,
    market: MarketSnapshot,
    *,
    macro_budget_pct: int = 100,
    mainline_score: int = 60,
    rrg_quadrant: str | None = None,
    sec_fundamentals: dict[str, dict[str, Any]] | None = None,
    calibration_map: dict[str, int] | None = None,
) -> ResearchSetup:
    sym = series.spec.sym
    market_date = market.fetched_at_utc.astimezone(TZ_ET).date()
    closes = _dates_and_closes(series, market_date)
    q = series.quote
    latest = max(closes, default="")
    has_price = bool(q and q.price and _recent_market_date(latest, market_date))
    price = q.price if q and has_price else None
    high = series.high_52w if has_price else None
    drawdown = round(100 * (1 - price / high), 2) if price and high and price <= high else None

    sec_f = (sec_fundamentals or {}).get(sym) or {}
    roe_pct = sec_f.get("roe_pct")
    fcf_assets_pct = sec_f.get("fcf_to_assets_pct")
    rev_yoy_pct = sec_f.get("rev_yoy_pct")
    quality_grade = sec_f.get("quality_grade")
    quality_as_of = sec_f.get("filed_date")
    sec_url = sec_f.get("source_url", "")
    sec_bits: list[str] = []
    if quality_grade:
        sec_bits.append(f"SEC L1质量 {quality_grade} 级")
    if roe_pct is not None:
        sec_bits.append(f"ROE {roe_pct:.1f}%")
    if fcf_assets_pct is not None:
        sec_bits.append(f"FCF/资产 {fcf_assets_pct:.1f}%")
    if rev_yoy_pct is not None:
        sec_bits.append(f"营收同比 {rev_yoy_pct:+.1f}%")
    sec_clause = (
        f" SEC 财报实测：{' · '.join(sec_bits)}（申报 {quality_as_of}）。"
        if (sec_bits and quality_as_of)
        else (f" SEC 财报实测：{' · '.join(sec_bits)}。" if sec_bits else "")
    )

    valuations_map = getattr(market, "valuations", None) or {}
    fund_data = valuations_map.get(sym)
    forward_pe: float | None = None
    discount: float | None = None
    if fund_data is not None:
        forward_pe = fund_data.forward_pe
        count = len(fund_data.historical_forward_pe)
        reference = round(median(fund_data.historical_forward_pe), 2) if count >= 3 else None
        discount = round(100 * (1 - forward_pe / reference), 2) if forward_pe and reference else None
        base_note = (
            f"Yahoo Finance 同一公司最近 {count} 个有效历史快照中位数。估值差随盈利预期变化。"
            if discount is not None
            else "缺少正值预期市盈率或足够的历史样本。"
        )
        valuation = SetupValuation(
            forward_pe=forward_pe,
            reference_forward_pe=reference,
            forward_pe_discount_pct=discount,
            reference_observations=count,
            note=base_note + sec_clause,
            source_url=fund_data.source_url,
            roe_pct=roe_pct,
            fcf_to_assets_pct=fcf_assets_pct,
            rev_yoy_pct=rev_yoy_pct,
            quality_grade=quality_grade,
            quality_as_of=quality_as_of,
        )
    else:
        base_note = (
            "暂未取得可用的预期市盈率。"
            if series.spec.category.startswith("equity_")
            else "ETF 用于价格与趋势结构观察，无单一公司预期市盈率。"
        )
        valuation = SetupValuation(
            note=base_note + sec_clause,
            source_url=sec_url if sec_bits else "",
            roe_pct=roe_pct,
            fcf_to_assets_pct=fcf_assets_pct,
            rev_yoy_pct=rev_yoy_pct,
            quality_grade=quality_grade,
            quality_as_of=quality_as_of,
        )

    smap = getattr(market, "series_map", None) or {}
    bench_series = smap.get("SPY")
    quant_profile = (
        compute_symbol_quant_profile(series, now_utc=market.fetched_at_utc, bench_series=bench_series)
        if has_price
        else None
    )

    recent_closes = [closes[day] for day in sorted(closes)[:-1][-20:]]
    # Preliminary range ratio check so rate-trap logic (e.g. ITB near 20d high with TNX>=4.5) runs first
    prelim_ratio: float | None = None
    if price and len(recent_closes) == 20:
        precision = 4 if price < 10 else 2
        lo_20 = round(min(recent_closes), precision)
        hi_20 = round(max(recent_closes), precision)
        if lo_20 < price < hi_20:
            raw_r = (hi_20 - price) / (price - lo_20)
            if (price - lo_20) >= price * 0.015 and raw_r <= 12.0:
                prelim_ratio = round(raw_r, 2)

    tnx_q = market.get_quote("^TNX")
    tnx_yield = tnx_q.price if (tnx_q and tnx_q.price is not None) else None
    category, summary = _watch_category(
        series,
        drawdown,
        q.r5 if has_price else None,
        q.r20 if has_price else None,
        forward_pe=forward_pe,
        pe_discount_pct=discount,
        reward_risk=prelim_ratio,
        tnx_yield=tnx_yield,
        quant_profile=quant_profile,
    )

    has_quality_val_cushion = (
        series.spec.category not in _HIGH_RISK_CATEGORIES
        and drawdown is not None
        and drawdown >= 25
        and forward_pe is not None
        and 4.0 <= forward_pe <= 40.0
        and discount is not None
        and discount >= 20.0
    )
    low, upper, ratio, scenario_basis, scenario_note = _compute_scenario_levels(
        price=price,
        recent_closes=recent_closes,
        series=series,
        quant_profile=quant_profile,
        prelim_category=category,
        has_quality_val_cushion=has_quality_val_cushion,
    )

    risk_guide = (
        compute_reference_risk_guide(
            series,
            quant_profile,
            price=price,
            stop=low,
            target=upper,
            category=category,
            macro_budget_pct=macro_budget_pct,
        )
        if quant_profile is not None
        else None
    )
    net_rr = (
        risk_guide.net_reward_risk
        if risk_guide is not None
        else compute_net_reward_risk(price, low, upper)
    )
    if risk_guide is not None and risk_guide.net_reward_risk is not None and scenario_basis:
        scenario_note = (
            f"基于{scenario_basis}测算；扣 {risk_guide.est_cost_bps:.0f}bps 双边摩擦后净盈亏比 "
            f"{risk_guide.net_reward_risk:.2f}:1。"
        )
    if quant_profile is not None:
        anchor_bits: list[str] = []
        if quant_profile.avwap_low60 is not None:
            anchor_bits.append(f"AVWAP60 ${quant_profile.avwap_low60:.2f}")
        if quant_profile.poc_90d is not None:
            ov = f"(套牢{quant_profile.overhead_supply_pct:.0f}%)" if quant_profile.overhead_supply_pct is not None else ""
            anchor_bits.append(f"90日POC ${quant_profile.poc_90d:.2f}{ov}")
        if quant_profile.chandelier_22 is not None:
            anchor_bits.append(f"吊灯参考 ${quant_profile.chandelier_22:.2f}")
        if anchor_bits:
            scenario_note = f"{scenario_note.rstrip('。')}；机构结构锚点：{' · '.join(anchor_bits)}。"

    if has_price:
        cues: list[str] = []
        if quant_profile is not None and not quant_profile.ice_veto:
            if quant_profile.fly_overheat or quant_profile.fly_cmf_div:
                cues.append("放飞线过热忌追高")
        session_prints = _session_print_map(market)
        if sym in session_prints:
            sp_chg, sp_sess = session_prints[sym]
            stage = "盘前" if sp_sess == "PRE_MARKET" else "盘中"
            cues.append(f"{stage} {sp_chg:+.2f}%")
        elif q and q.ahChg is not None and market.live.marketSession == "PRE_MARKET":
            cues.append(f"盘前 {q.ahChg:+.2f}%")
        peer = _OVERSEAS_PEER_MAP.get(sym)
        if peer and market.live.marketSession in ("PRE_MARKET", "OFF_HOURS", "HOLIDAY"):
            pq = market.get_quote(peer[0])
            if pq and pq.chg is not None and pq.tsUtc[:10] == market.fetched_at_utc.date().isoformat():
                cues.append(f"{peer[1]} {pq.chg:+.2f}%")
        if cues:
            summary = f"{summary.rstrip('。')}；最新映射：{'、'.join(cues)}。"

    conv_score, conv_tier, conv_label, pillars = _compute_conviction(
        series=series,
        category=category,
        valuation=valuation,
        quant_profile=quant_profile,
        risk_guide_eligible=bool(risk_guide and risk_guide.eligible),
        net_rr=net_rr,
        macro_budget_pct=macro_budget_pct,
        mainline_score=mainline_score,
        rrg_quadrant=rrg_quadrant,
        calibration_map=calibration_map,
    )
    entry_zone, action_plan = _build_setup_action_plan(
        sym=sym,
        spec_category=series.spec.category,
        price=price,
        stop=low,
        target=upper,
        category=category,
        tier=conv_tier,
        quant_profile=quant_profile,
        suggested_pct=risk_guide.suggested_notional_pct if risk_guide else None,
        net_rr=net_rr,
    )

    return ResearchSetup(
        symbol=sym,
        name=series.spec.name,
        mainline=mainline_id,
        category=category,
        category_label=_CATEGORY_LABELS[category],
        summary=summary if has_price else "缺少可用于本轮的近期报价，等待更新。",
        valuation=valuation,
        drawdown_52w_pct=drawdown,
        high_52w=high,
        last_price=price,
        invalidation_price=low,
        target_price=upper,
        reward_risk=ratio,
        as_of=q.tsUtc if q and has_price else None,
        source_url=f"https://finance.yahoo.com/quote/{url_quote(sym, safe='')}/history/",
        evidence_status=(
            "unavailable"
            if not has_price
            else "available"
            if drawdown is not None
            and ratio is not None
            and (valuation.forward_pe_discount_pct is not None or not series.spec.category.startswith("equity_"))
            else "partial"
        ),
        scenario_note=scenario_note,
        technicals=quant_profile.to_schema() if quant_profile is not None else None,
        risk_guide=risk_guide,
        conviction_score=conv_score if has_price else None,
        conviction_tier=conv_tier if has_price else None,
        conviction_label=conv_label if has_price else "数据待更新",
        pillars=pillars if has_price else None,
        scenario_basis=scenario_basis,
        entry_zone=entry_zone,
        action_plan=action_plan,
    )


def build_setups(
    mainlines: list[MainlineItem],
    market: MarketSnapshot,
    *,
    macro_budget_pct: int = 100,
    sec_fundamentals: dict[str, dict[str, Any]] | None = None,
    calibration_map: dict[str, int] | None = None,
    max_items: int = 12,
) -> list[ResearchSetup]:
    """Evaluate universe, ensure mainline + multi-archetype diversity, and sort by Real-Money Conviction."""
    smap = getattr(market, "series_map", None) or {}
    rrg_map = compute_theme_rrg_map(market) if smap else {}
    ml_scores = {line.id: line.score for line in mainlines}
    ownership = {line.anchor_sym.upper(): line.id for line in reversed(mainlines)}
    valid_mainline_ids = {line.id for line in mainlines}

    # Collect full US-traded security universe across mainlines, core watch, and tracked series
    candidate_symbols: list[tuple[str, str]] = []
    seen_cand: set[str] = set()

    for line in mainlines:
        for sym in _roster(line):
            if sym not in seen_cand and _security_series(market, sym) is not None:
                ml_id = ownership.get(sym, line.id)
                candidate_symbols.append((sym, ml_id))
                seen_cand.add(sym)

    for sym, default_ml in _CORE_MUST_CONSIDER:
        if sym not in seen_cand and _security_series(market, sym) is not None:
            fb_ml = default_ml if default_ml in valid_mainline_ids else (mainlines[0].id if mainlines else "M1")
            ml_id = _infer_mainline_for_symbol(sym, smap[sym].spec.category, mainlines, ownership) if sym in smap else fb_ml
            candidate_symbols.append((sym, ml_id))
            seen_cand.add(sym)

    for sym, series in smap.items():
        sym_u = sym.upper()
        if sym_u not in seen_cand and _security_series(market, sym_u) is not None:
            ml_id = _infer_mainline_for_symbol(sym_u, series.spec.category, mainlines, ownership)
            candidate_symbols.append((sym_u, ml_id))
            seen_cand.add(sym_u)

    all_evaluated: list[ResearchSetup] = []
    for sym, ml_id in candidate_symbols:
        series = _security_series(market, sym)
        if series is None:
            continue
        all_evaluated.append(
            _setup(
                series,
                ml_id,
                market,
                macro_budget_pct=macro_budget_pct,
                mainline_score=ml_scores.get(ml_id, 60),
                rrg_quadrant=_symbol_rrg_quadrant(sym, rrg_map),
                sec_fundamentals=sec_fundamentals,
                calibration_map=calibration_map,
            )
        )

    def _sort_key(item: ResearchSetup) -> tuple[int, int, float, str]:
        eligible_flag = 1 if (item.risk_guide and item.risk_guide.eligible) else 0
        score_val = item.conviction_score if item.conviction_score is not None else -1
        rr_val = item.reward_risk if item.reward_risk is not None else -1.0
        return (-score_val, -eligible_flag, -rr_val, item.symbol)

    all_evaluated.sort(key=_sort_key)

    selected: list[ResearchSetup] = []
    picked_syms: set[str] = set()

    def _pick(item: ResearchSetup) -> None:
        if item.symbol not in picked_syms and len(selected) < max_items:
            selected.append(item)
            picked_syms.add(item.symbol)

    by_sym = {s.symbol: s for s in all_evaluated}

    # 1. Guarantee every mainline has at least 1 representative (highest-conviction member or anchor)
    for line in mainlines:
        anchor_item = by_sym.get(line.anchor_sym.upper())
        if anchor_item is not None:
            _pick(anchor_item)
        else:
            ml_best = next((s for s in all_evaluated if s.mainline == line.id), None)
            if ml_best is not None:
                _pick(ml_best)

    # 2. Ensure top right-side leaders ("leader"), quality dips ("dip"), and hedges ("hedge") are represented
    for target_cat, quota in (("leader", 3), ("dip", 2), ("hedge", 2)):
        cnt = sum(1 for s in selected if s.category == target_cat)
        for s in all_evaluated:
            if cnt >= quota or len(selected) >= max_items - 1:
                break
            if s.category == target_cat and s.symbol not in picked_syms:
                _pick(s)
                cnt += 1

    # 3. Include at least 1 explicit risk-warning/veto trap if one exists in core watchlist (risk contrast)
    if not any(s.category == "avoid" for s in selected):
        avoid_item = next((s for s in all_evaluated if s.category == "avoid"), None)
        if avoid_item is not None and len(selected) < max_items:
            _pick(avoid_item)

    # 4. Fill remaining slots purely by highest Real-Money Conviction Score
    for s in all_evaluated:
        if len(selected) >= max_items:
            break
        _pick(s)

    # Final meritocratic ranking (#1 = highest conviction setup in the entire desk)
    selected.sort(key=_sort_key)
    return [
        item.model_copy(update={"rank": idx})
        for idx, item in enumerate(selected[:max_items], start=1)
    ]


def build_anchor_reviews(
    mainlines: list[MainlineItem],
    market: MarketSnapshot,
    governance: GovernanceDecision,
) -> list[AnchorReview]:
    """Flag sustained same-theme outperformance while leaving structural changes to governance."""
    market_date = market.fetched_at_utc.astimezone(TZ_ET).date()
    reviews: list[AnchorReview] = []
    for line in mainlines:
        anchor = _security_series(market, line.anchor_sym.upper())
        if anchor is None:
            continue
        anchor_closes = _dates_and_closes(anchor, market_date)
        anchor_days = sorted(anchor_closes)[-8:]
        if len(anchor_days) < 8 or not _recent_market_date(anchor_days[-1], market_date):
            continue
        best: AnchorReview | None = None
        for symbol in _roster(line)[1:]:
            alternative = _security_series(market, symbol)
            if alternative is None or not _same_market_kind(anchor, alternative):
                continue
            other_closes = _dates_and_closes(alternative, market_date)
            if sorted(other_closes)[-8:] != anchor_days:
                continue
            returns = [
                (
                    100 * (anchor_closes[day] / anchor_closes[base] - 1),
                    100 * (other_closes[day] / other_closes[base] - 1),
                )
                for base, day in zip(anchor_days, anchor_days[5:])
            ]
            anchor_r5, alternative_r5 = returns[-1]
            weak_anchor = anchor_r5 < 0 or (0 < line.flip < line.accel and anchor_closes[anchor_days[-1]] <= line.flip)
            alt_val = (getattr(market, "valuations", None) or {}).get(symbol)
            alt_has_cushion = bool(
                alt_val
                and alt_val.forward_pe
                and len(alt_val.historical_forward_pe) >= 3
                and alt_val.forward_pe <= median(alt_val.historical_forward_pe) * 0.85
            )
            alt_better_20d = (
                alternative.quote is not None
                and anchor.quote is not None
                and alternative.quote.r20 is not None
                and anchor.quote.r20 is not None
                and alternative.quote.r20 > anchor.quote.r20 + 5.0
            )
            sustained_lead = all(right - left >= 3 for left, right in returns)
            if not weak_anchor or not sustained_lead or (alternative_r5 <= 0 and not (alt_has_cushion and alt_better_20d)):
                continue
            if best is None or alternative_r5 > best.candidate_r5:
                best = AnchorReview(
                    mainline=line.id,
                    anchor_symbol=anchor.spec.sym,
                    candidate_symbol=symbol,
                    anchor_r5=round(anchor_r5, 2),
                    candidate_r5=round(alternative_r5, 2),
                    lead_sessions=len(returns),
                    governance_window=governance.window,
                    structural_change_allowed=governance.allow_structural_rebalance,
                    as_of=anchor_days[-1],
                )
        if best is not None:
            reviews.append(best)
    return reviews
