"""Deterministic, state-driven Operating Playbook (实盘操作手则) generator.

Strictly read-only research & risk-management discipline SOP — never places or routes orders.
"""

from __future__ import annotations

from datetime import time

from src.config import TZ_ET
from src.ingestion.market_data import MarketSnapshot
from src.models.schemas import (
    OperatingPlaybook,
    PlaybookStep,
    StateResponse,
    Tone,
)
from src.research.quant_signals import DEFAULT_RISK_PER_TRADE_PCT
from src.research.state_machine import GovernanceDecision


def build_operating_playbook(
    state: StateResponse,
    market: MarketSnapshot,
    governance: GovernanceDecision,
) -> OperatingPlaybook:
    """Synthesize concrete, session-aware trading & risk-budget SOP from audited state."""
    canary = state.macro_canary
    budget_pct = canary.risk_budget_pct if canary is not None else 60
    lights = canary.lights_on if canary is not None else 2

    if lights == 3 and budget_pct >= 90:
        stance_title = "绿灯顺风 · 右侧优选"
        tone: Tone = "sage"
    elif lights == 2 or budget_pct >= 50:
        stance_title = "黄灯精选 · 严控追高"
        tone = "ochre"
    else:
        stance_title = "红灯防守 · 多看少动"
        tone = "terra"

    single_risk_pct = 0.0

    tier_a = [
        s.symbol
        for s in state.setups
        if s.conviction_tier == "A" and s.risk_guide and s.risk_guide.eligible
    ]
    tier_b = [
        s.symbol
        for s in state.setups
        if s.conviction_tier == "B" and s.risk_guide and s.risk_guide.eligible
    ]
    actionable = tier_a + tier_b

    vetoed = list(
        dict.fromkeys(
            [
                s.symbol
                for s in state.setups
                if s.conviction_tier == "D" or (s.technicals and s.technicals.ice_veto)
            ]
            + [
                m.anchor_sym
                for m in state.mainlines
                if m.technicals and m.technicals.ice_veto
            ]
        )
    )

    if actionable:
        a_clause = f"A级重点（{'、'.join(tier_a[:4])}）" if tier_a else "暂无A级信号"
        b_clause = f"B级试错（{'、'.join(tier_b[:4])}）" if tier_b else "无B级候选"
        conviction_gate_rule = (
            f"准入过滤：仅跟踪量价通过且净盈亏比 ≥1.0:1 的 A/B 级标的（{a_clause}；{b_clause}），"
            "C/D 级一律观望。"
        )
    else:
        conviction_gate_rule = (
            "空仓/底仓等待铁律：当前全池无标的同时满足「量价通过 + 净盈亏比 ≥1.0:1 + 结构共振」，"
            "耐心等待右侧企稳信号，绝不勉强出手。"
        )

    overlap_alerts = [a for a in state.quant_alerts if a.kind == "cluster_overlap"]
    if overlap_alerts:
        pair_txt = "；".join("×".join(a.symbols[:2]) for a in overlap_alerts[:2] if len(a.symbols) >= 2)
        cluster_cap_note = (
            f"同源联动提示：{pair_txt} 近 20 日走势高度同源（ρ≥0.75），"
            "属同一底层风险暴露，避免当作独立机会重复关注。"
        )
    else:
        cluster_cap_note = ""

    et_now = market.fetched_at_utc.astimezone(TZ_ET)
    et_time = et_now.time()
    sess = governance.market_session
    is_pre = sess == "PRE_MARKET"
    is_open_30m = sess == "INTRADAY" and time(9, 30) <= et_time < time(10, 0)
    is_intraday_main = sess == "INTRADAY" and et_time >= time(10, 0)
    is_post = sess in ("AFTER_HOURS", "OFF_HOURS", "HOLIDAY")

    actionable_hint = f"重点盯 {'、'.join(actionable[:3])}" if actionable else "无达标新开仓标的，以观察主线锚点为主"
    session_sop = [
        PlaybookStep(
            phase="PRE_MARKET",
            title="1. 盘前跨市场核验（04:00–09:30 ET）",
            active=is_pre,
            rule=(
                "核对台股/韩股/欧股芯片龙头与美股期指是否同向共振；盘前流动性薄、点差大，"
                "只设关键位预警，严禁盘前盲目追高。"
            ),
        ),
        PlaybookStep(
            phase="OPEN_30M",
            title="2. 开盘首 30 分钟承接确认（09:30–10:00 ET）",
            active=is_open_30m,
            rule=(
                "避开前 15 分钟做市商扫损噪音；观察 U 型推算节奏量比是否 ≥1.15x 且站稳 AVWAP60 / BBI，"
                "高开低走破开盘低点则放弃追入。"
            ),
        ),
        PlaybookStep(
            phase="INTRADAY",
            title="3. 盘中计划执行与防抖纪律（10:00–15:30 ET）",
            active=is_intraday_main,
            rule=(
                f"仅按卡片「观察入场区」分批试错（{actionable_hint}），跌破防守证伪位无条件离场；"
                "盘中防抖锁定期不因单小时脉冲频繁换线。"
            ),
        ),
        PlaybookStep(
            phase="POST_CLOSE",
            title="4. 尾盘定型与进化复盘（15:30–17:00 ET）",
            active=is_post,
            rule=(
                "以日线收盘价判定突破与 BBI 得失；16:30 ET 调仓窗自动核验预测账本胜率、量价排雷率，"
                "并动态校准次日各战法信任度权重。"
            ),
        ),
    ]

    tnx_q = market.get_quote("^TNX")
    tnx_val = tnx_q.price if (tnx_q and tnx_q.price is not None) else None
    vix_q = market.get_quote("^VIX")
    vix_val = vix_q.price if (vix_q and vix_q.price is not None) else None

    hard_donts: list[str] = []
    if vetoed:
        hard_donts.append(
            f"量价一票否决：{'、'.join(vetoed[:5])} 处于量价否决或风险回避态，未出现放量止跌阳线前严禁左侧接飞刀或向下摊平。"
        )
    else:
        hard_donts.append(
            "量价一票否决：凡盘中或收盘触发高位放量大阴、放量滞涨长上影、破位无量反抽或 10 日派发群，无条件放弃买点。"
        )

    hard_donts.append(
        "过热不追高：触发放飞线过热（35日Z值≥2.2）或 CMF20 高位资金背离的标的，严禁在突破上沿满仓追涨，只等回踩均线。"
    )

    if tnx_val is not None and tnx_val >= 4.5:
        hard_donts.append(
            f"高利率防诱多：当前 10Y 美债高达 {tnx_val:.2f}%，严禁在近 20 日高位追涨低盈亏比的地产建筑与高负债算力租赁股。"
        )
    elif vix_val is not None and vix_val >= 22.0:
        hard_donts.append(
            f"高波降杠杆：当前 VIX 处于 {vix_val:.2f} 高波区，单笔风险预算须按 ATR 倍数等比下调，杜绝隔夜重仓赌财报/事件。"
        )
    else:
        hard_donts.append(
            "止损不移位：入场前先定证伪离场价，盘中触及有效止损位立即执行，绝不把短线试错单抗成被动长线套牢单。"
        )

    profit_taking_rule = (
        "止盈与护利法则：触及目标位附近或触发放飞线过热先兑现 1/2 锁定利润，"
        "余仓以 22 日吊灯线（Chandelier Exit）或日线 BBI 作为移动止盈底线，让右侧主升利润奔跑。"
    )

    return OperatingPlaybook(
        stance_title=stance_title,
        tone=tone,
        max_total_exposure_pct=budget_pct,
        single_trade_risk_pct=single_risk_pct,
        cluster_cap_note=cluster_cap_note,
        conviction_gate_rule=conviction_gate_rule,
        actionable_symbols=actionable[:6],
        vetoed_symbols=vetoed[:6],
        session_sop=session_sop,
        hard_donts=hard_donts,
        profit_taking_rule=profit_taking_rule,
    )
