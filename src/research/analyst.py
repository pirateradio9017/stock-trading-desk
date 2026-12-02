"""Gemini grounded causal-chain research analyst with deterministic quantitative fallback."""

from __future__ import annotations

import asyncio
import json
import httpx
import logging
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.config import (
    CORR_LABELS,
    SYMBOL_NAME_MAP,
    SYMBOL_SPEC_MAP,
    TZ_CN,
    TZ_ET,
    format_cn_timestamp,
    format_et_short,
    load_settings,
)
from src.ingestion import IngestionBundle
from src.ingestion.market_data import MarketSnapshot
from src.ingestion.primary_sources import format_sec_filing_evidence
from src.models.schemas import (
    AnalyticsData,
    CalendarEvent,
    CandidateItem,
    CandidateTier,
    EvolutionSummary,
    HistoryEntry,
    LinkageStory,
    MacroChainId,
    MacroDimItem,
    MainlineItem,
    MainlineReasoning,
    RedTeamReview,
    ResearchEvidence,
    MetaInfo,
    RotationAsset,
    StateResponse,
    Tone,
)
from src.research.evolution import format_evolution_briefing_lines
from src.research.quant_signals import (
    compute_atr_ruler,
    compute_symbol_quant_profile,
    evaluate_macro_canary,
    filter_quality_movers,
    format_quant_briefing_lines,
)
from src.research.rotation import ranked_baskets
from src.research.setups import build_anchor_reviews
from src.research.state_machine import GovernanceDecision

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)

_TIER_META: dict[CandidateTier, tuple[str, Tone]] = {
    "upgrade": ("准备升级", "sage"),
    "watch": ("强化跟踪", "ochre"),
    "demote": ("弱化/淘汰", "slate"),
}


# ---------------------------------------------------------------------------
# Structured LLM Output Schema (consumed by google-genai response_schema)
# ---------------------------------------------------------------------------


class _DraftMeta(BaseModel):
    market_brief: str = Field(..., min_length=80, max_length=2400, description="必填跨市场增量拆解（200-420字）：3-4条编号短讯，补充亚欧/利率商品/加密分项实测数据与传导细节，严禁复述 plain_guide 结论，不写仓位比例，严禁留空。")
    badge: str = Field(description="极简市场定调标签（8-12字），如'亚股反弹 · 美股待确认'")
    headline: str = Field(description="一句话人话补充导语（≤50字），只放2-3个最核心数字，禁用 NQ=F/GC=F/ASML.AS 等裸代码")
    plain_guide: str = Field(description="固定展开展示的『一句话读盘』（75-135字）：1-2句通顺因果，直给盘面本质分歧、关键验证位与防守底线，不重复 headline，不写仓位比例")
    next_gate: str = Field(description="下一关键时间节点与验证标准（≤70字），紧凑清晰")
    regime: str = Field(description="今日主线核心判断短标题（8-15字），如'亚欧芯片修复 · 高利率压制追高'")
    stance: str = Field(description="一句操作节奏定调（≤20字），仅写节奏纪律，不点具体标的/价位，不写仓位百分比")
    vix_note: str = Field(description="VIX 极简短评（≤22字），不重复主数字")
    tnx_note: str = Field(description="10Y 美债极简短评（≤22字），不重复主数字")
    btc_note: str = Field(description="比特币流动性极简短评（≤22字），不重复主数字")


class _DraftReasoning(BaseModel):
    hypothesis: str = Field(max_length=240, description="一句核心传导机制与边际买卖力量，不复述 chain")
    confirmation: str = Field(max_length=180, description="一句可观察的量价或基本面确认信号")
    invalidation: str = Field(max_length=180, description="一句逻辑证伪条件")
    uncertainty: str = Field(max_length=180, description="一句核心证据缺口或替代解释")


class _DraftMainline(BaseModel):
    id: Literal["M1", "M2", "M3", "M4", "M5"]
    title: str = Field(description="主线短标题，6-11字（严禁超过12字），一行可读、直白有力，如'算力芯片修复待确认'")
    action: str = Field(description="极简观察定调（4-6字），如'确认再跟'、'观察企稳'、'防御对冲'")
    action_tone: Tone
    score: int = Field(description="10-98 整数，主线资金共识与强度评分")
    status: str = Field(description="一句极简现状（≤18字）")
    chain: str = Field(description="3步精炼因果节点，每步14-28字人话，用 ' | ' 分隔，第1步标 [MM-DD] 本轮增量事实")
    stocks: str = Field(description="2-4组 SYM:中文名，逗号分隔，首位必须与 anchor_sym 一致")
    anchor_sym: str = Field(description="核心锚定标的代码，必须来自给定行情列表")
    accel: float = Field(description="加速确认位（正数，须在 anchor_sym 现价附近 0.80x-1.25x，且不等于 flip）")
    flip: float = Field(description="逻辑证伪/翻转位（正数，须在 anchor_sym 现价附近 0.80x-1.25x，且不等于 accel）")
    plain: str = Field(description="首屏一句核心判断（≤55字），点明为什么看及内部强弱分化，不复述 chain，不抄 accel/flip 数字")
    summary: str = Field(description="折叠层增量与分化证据（≤110字）：仅写本轮新增事实、较上期变化及同主题成员分化对比，严禁重复写假设与反证（假设/反证只放 reasoning）")
    watch_points: str = Field(description="2-3条编号盯盘条件（≤80字），补充量比/跨标的共振/失效条件，避免单纯复读锚点确认证伪价")
    source_url: str = Field(description="必须从 Briefing 的 VERIFIED_URLS 中原样选取一条最相关 URL")
    reasoning: _DraftReasoning | None = None


class _DraftCandidate(BaseModel):
    id: Literal["C1", "C2", "C3", "C4", "C5", "C6"]
    tier: CandidateTier
    name: str = Field(description="候补主题名称")
    linked_to: str = Field(description="关联主线编号，如 M1、M2")
    stocks: str = Field(description="2-3组 SYM:中文名，逗号分隔，必须来自给定行情列表")
    plain: str = Field(description="一句话大白话说明为何纳入候补")
    rule: str = Field(description="晋升或淘汰的具体量价/催化触发条件")
    history_log: str = Field(description="简洁演进记录")


class _DraftLinkage(BaseModel):
    pair: str = Field(description="跨资产联动对名称，如 '标普500 vs 20Y美债 (SPY/TLT)'")
    corr: str = Field(description="引用给定 6x6 相关系数或强弱读数，如 '20D相关 -0.28 · 股债跷跷板'")
    tone: Tone
    why: str = Field(description="跨资产因果传导机理")
    signal: str = Field(description="当前读数释放的实盘观察信号")


class _DraftMacroNote(BaseModel):
    chain_id: MacroChainId
    feature: str = Field(description="结合实测指标的一句话特征总结")
    concern: str = Field(description="核心风险点与反证条件")
    plain: str = Field(description="大白话说明该维度对美股估值/资金的影响")


class _DraftHistoryNote(BaseModel):
    title: str
    detail: str
    lesson: str


class ResearchDraft(BaseModel):
    """Structured research synthesis returned by Gemini or deterministic fallback."""

    meta: _DraftMeta
    mainlines: list[_DraftMainline] = Field(description="严格5条主线，顺序为 M1..M5")
    candidates: list[_DraftCandidate] = Field(description="严格6条候补，顺序为 C1..C6")
    linkage: list[_DraftLinkage] = Field(description="严格4条跨资产联动故事")
    macro_notes: list[_DraftMacroNote] = Field(description="严格5条宏观解读，覆盖 rate/credit/sentiment/compute/semi_demand")
    history_note: _DraftHistoryNote


@dataclass
class SynthesisOutput:
    """Result of analyst synthesis prior to state-machine evolution & audit."""

    draft_state: StateResponse
    history_note: tuple[str, str, str]
    engine_mode: Literal["gemini", "deepseek", "deterministic_fallback"]
    model_used: str
    fallback_reason: str = ""


# ---------------------------------------------------------------------------
# High Signal-to-Noise Context Builder
# ---------------------------------------------------------------------------


def _fmt_num(val: float | None, digits: int = 2, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "DATA_PENDING"
    return f"{val:.{digits}f}{suffix}"


def _fmt_pct(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "DATA_PENDING"
    return f"{val:+.2f}%"


_ALWAYS_LIVE_CATEGORIES = frozenset({"index_future", "commodity", "crypto", "fx", "volatility"})


def _parse_utc_iso(ts_str: str | None) -> datetime | None:
    s = (ts_str or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _quote_freshness_tag(
    sym: str,
    ts_utc_str: str | None,
    now_utc: datetime,
    decision: GovernanceDecision,
) -> str:
    """Explicitly tag each quote as live/recent vs stale closed session to prevent cross-day misreads."""
    q_dt = _parse_utc_iso(ts_utc_str)
    if q_dt is None:
        return "[报价时间缺失]"
    spec = SYMBOL_SPEC_MAP.get(sym)
    region = spec.region if spec else "US"
    category = spec.category if spec else "equity"
    is_us_cash_hours = (region == "US" and category not in _ALWAYS_LIVE_CATEGORIES) or sym == "ASML"
    age_hours = (now_utc - q_dt).total_seconds() / 3600.0

    if is_us_cash_hours:
        q_et = q_dt.astimezone(TZ_ET)
        now_et = now_utc.astimezone(TZ_ET)
        is_prior_session = q_et.date() < now_et.date() or age_hours >= 4.0
        if decision.market_session in ("OFF_HOURS", "HOLIDAY") and is_prior_session:
            return f"[停盘旧价 {q_et.strftime('%m-%d %H:%M ET')}｜美股未开盘，严禁当今日涨跌]"
        if decision.market_session == "PRE_MARKET" and is_prior_session:
            return f"[上日收盘 {q_et.strftime('%m-%d %H:%M ET')}｜常规盘未开]"
        return f"[美股最新 {q_et.strftime('%m-%d %H:%M ET')}]"

    q_cn = q_dt.astimezone(TZ_CN)
    now_cn = now_utc.astimezone(TZ_CN)
    if age_hours <= 12.0 or q_cn.date() == now_cn.date():
        return f"[今日最新 {q_cn.strftime('%m-%d %H:%M UTC+8')}]"
    return f"[较旧报价 {q_cn.strftime('%m-%d %H:%M UTC+8')}]"


def _format_ah_note(ah_price: float | None, ah_chg: float | None, decision: GovernanceDecision) -> str:
    if ah_price is None or not math.isfinite(ah_price):
        return ""
    label = "盘前" if decision.market_session == "PRE_MARKET" else "盘前/盘后"
    return f" | {label}={_fmt_num(ah_price)}({_fmt_pct(ah_chg)})"


def _collect_context_urls(bundle: IngestionBundle) -> list[tuple[str, str]]:
    """Collect deduplicated verified URLs with short labels for grounded citation."""
    seen: set[str] = set()
    items: list[tuple[str, str]] = []

    def _add(label: str, url: str) -> None:
        u = (url or "").strip()
        if u.startswith(("http://", "https://")) and u not in seen:
            seen.add(u)
            items.append((label, u))

    signal = bundle.market.live.session_rotation
    if signal:
        for theme in signal.themes[:3]:
            for trade in theme.members:
                kind = "etf" if "etf" in SYMBOL_SPEC_MAP[trade.sym].category else "stocks"
                _add(f"Nasdaq {trade.sym} 当场报价", f"https://www.nasdaq.com/market-activity/{kind}/{trade.sym.lower()}")
    for f in bundle.primary.sec_filings[:8]:
        _add(f"SEC {f.sym} {f.form} ({f.filing_date})", f.url)
    for m in bundle.primary.macro_proxies:
        _add(f"Macro {m.chain_id}", m.source_url)
    for symbol, valuation in bundle.market.valuations.items():
        if valuation.forward_pe is not None:
            _add(f"Yahoo {symbol} 预期市盈率", valuation.source_url)
    for n in bundle.news.research_items[:30]:
        _add(f"新闻[{n.tag}] {n.title[:28]}", n.link)
    return items


def build_research_context(
    bundle: IngestionBundle,
    prev_state: StateResponse | None,
    decision: GovernanceDecision,
    *,
    evolution_summary: EvolutionSummary | None = None,
) -> str:
    """Compress IngestionBundle into a dense, grounded briefing for Gemini synthesis."""
    market = bundle.market
    now_utc = bundle.fetched_at_utc
    et_str = format_et_short(now_utc)
    cn_str = format_cn_timestamp(now_utc)

    if decision.market_session in ("OFF_HOURS", "HOLIDAY"):
        cross_tz_note = (
            "美股现货当前未开盘（停盘旧价），严禁拿上一交易日美股现货涨跌幅与今日亚欧/期货/商品做同日背离对比；"
            "当前实时定价由美股期指(ES=F/NQ=F)、亚太与欧洲现货及芯片龙头(2330.TW/000660.KS/005930.KS/ASML.AS)、大宗期货与BTC主导。"
        )
    elif decision.market_session == "PRE_MARKET":
        cross_tz_note = (
            "美股处于盘前时段，常规盘现货尚未开盘；跨市场传导须优先参考实时期指(ES=F/NQ=F)、美股盘前报价与亚欧现货最新走势。"
        )
    elif decision.market_session == "INTRADAY":
        cross_tz_note = (
            "美股当前已正式开盘进入盘中实时交易（INTRADAY），严禁写「今晚开盘看」「待今晚开盘」「美股尚未开盘」等盘前措辞，"
            "须写「盘中承接/收盘确认」；盘中量比已按美股 U 型成交节奏推算，标有「(推算)」时切勿把半日累积成交误判为全天严重缩量。"
        )
    else:
        cross_tz_note = "美股处于盘后结算时段，美股现货与期货可与亚欧收盘共同验证传导。"

    et_dt = now_utc.astimezone(TZ_ET)
    et_offset_hours = int((et_dt.utcoffset() or timedelta(hours=-5)).total_seconds() // 3600)
    us_open_cn = "21:30" if et_offset_hours == -4 else "22:30"
    us_close_cn = "04:00" if et_offset_hours == -4 else "05:00"
    dst_label = "夏令时 EDT" if et_offset_hours == -4 else "冬令时 EST"

    lines: list[str] = [
        "=== 1. 时段与治理状态 ===",
        f"美东时间: {et_str} | 北京时间: {cn_str} | 美股常规盘({dst_label}): 开盘 09:30 ET = {us_open_cn} 北京时间 / 收盘 16:00 ET = 次日 {us_close_cn} 北京时间",
        f"交易时段: {decision.market_session} | 治理窗口: {decision.window} | 允许调仓换线: {decision.allow_structural_rebalance}",
        f"治理说明: {decision.reason}",
        f"跨时区实盘提醒: {cross_tz_note}",
    ]

    signal = market.live.session_rotation
    if signal:
        lines.append(f"纳斯达克当场成交：{signal.session}，相对上个美股收盘；有效篮子 {len(signal.themes)}/{signal.universe}。")
        for theme in signal.themes:
            trades = "、".join(
                f"{p.sym} " + (f"${p.price:.2f} " if p.price is not None else "") + f"{p.change:+.2f}% @ {p.trade_utc}"
                for p in theme.members
            )
            lines.append(f"{theme.name} 等权 {theme.change:+.2f}%，相对 SPY {theme.excess:+.2f} 个百分点；{trades}")
        if signal.benchmark:
            bp = f"${signal.benchmark.price:.2f} " if signal.benchmark.price is not None else ""
            lines.append(f"基准 SPY {bp}{signal.benchmark.change:+.2f}% @ {signal.benchmark.trade_utc}")
        lines.append("这些逐笔来源的最新成交优先于日线栏中的昨收。把当场领先主题和上一交易日动量榜首交叉核对，区分短线修复与持续轮动；盘前成交不能写成正式开盘确认。无覆盖的主题不得推断涨跌。")
    ranks = ranked_baskets(market)
    if ranks:
        if signal and signal.themes and signal.themes[0].name != ranks[0]["name"]:
            lines.append(
                f"【口径分歧提醒】今日当场领涨主题={signal.themes[0].name}({signal.themes[0].change:+.2f}%)，"
                f"而截至 {ranks[0]['as_of']} 的美股多日收盘动量首位={ranks[0]['name']}(5D {ranks[0]['r5']:+.2f}%)；"
                "请在研判中拆解该分歧（短线事件/跨时区修复 vs 中期防御轮动与高利率约束）。"
            )
        lines.append("本轮美股主题等权篮子，按相对标普动量排序。开放窗口逐一复核领先主题能否替代旧主线；盘前另述亚欧领先证据、对应主题和美国现货确认条件。")
        for row in ranks:
            rrg_q = row.get("rrg_quadrant")
            rrg_note = f" RRG={rrg_q}(RS={row.get('rrg_rs_ratio')}/Mom={row.get('rrg_rs_momentum')})。" if rrg_q else ""
            lines.append(f"{row['as_of']} {row['name']} {','.join(row['members'])}：{row['plain']} 20日 {row['r20']:+.2f}%。{rrg_note}")
    if prev_state is not None:
        lines.append("\n=== 2. 上一期主线骨架（防抖与连续叙事参考） ===")
        for m in prev_state.mainlines:
            lines.append(
                f"  {m.id} {m.title} | anchor={m.anchor_sym} | score={m.score} | first_seen={m.first_seen} | stocks={m.stocks}"
            )
            lines.append(f"    上期传导链: {m.chain[:240]}")
        for m in prev_state.mainlines:
            lines.append(f"  上期论点 {m.anchor_sym}: {m.summary[:500]} | 验证节点: {m.watch_points[:300]}")
        lines.append("  上一期候补: " + "; ".join(f"{c.id}:{c.name}({c.tier})" for c in prev_state.candidates))
        for review in build_anchor_reviews(prev_state.mainlines, market, decision):
            lines.append(
                f"  同主题换锚复核 {review.mainline}: {review.anchor_symbol} 5D {review.anchor_r5:+.2f}% | "
                f"{review.candidate_symbol} 5D {review.candidate_r5:+.2f}% | "
                f"连续 {review.lead_sessions} 个同日窗口领先≥3个百分点（截至 {review.as_of}）。"
            )

    if evolution_summary is not None:
        lines.extend(format_evolution_briefing_lines(evolution_summary))

    lines.append("\n=== 3. 核心跨资产与美股期指实测行情（禁止编造；严格区分今日最新 vs 停盘旧价） ===")
    macro_syms = [
        "ES=F", "NQ=F", "^GSPC", "^IXIC", "^VIX", "^MOVE", "^TNX", "DX-Y.NYB",
        "TLT", "HYG", "LQD", "GC=F", "SI=F", "HG=F", "BZ=F", "JPY=X", "BTC-USD",
    ]
    for sym in macro_syms:
        q = market.get_quote(sym)
        if q:
            fresh_tag = _quote_freshness_tag(sym, q.tsUtc, now_utc, decision)
            ah_note = _format_ah_note(q.ahPrice, q.ahChg, decision)
            lines.append(
                f"  {sym:8s} ({q.name}): 现价={_fmt_num(q.price)} | 日={_fmt_pct(q.chg)} | 5D={_fmt_pct(q.r5)} | 20D={_fmt_pct(q.r20)}{ah_note} | {fresh_tag}"
            )

    lines.append("\n=== 4. 行业板块与核心个股动量（按20D强弱排序；标注美股是否停盘旧价） ===")
    sector_syms = [
        "ITB", "XLP", "XLU", "AAPL", "QQQ", "SPY", "XLF", "XLE",
        "SOXX", "SMH", "ASML", "NVDA", "AVGO", "AMD", "LITE", "TSM", "LMT",
        "CRWV", "IREN", "NBIS", "COIN", "MSTR",
    ]
    sector_quotes = [market.get_quote(s) for s in sector_syms]
    sector_quotes_valid = [q for q in sector_quotes if q is not None]
    sector_quotes_valid.sort(key=lambda q: q.r20 if q.r20 is not None else -999.0, reverse=True)
    for q in sector_quotes_valid:
        valuation = market.valuations.get(q.sym)
        current_pe = valuation.forward_pe if valuation is not None else None
        samples = valuation.historical_forward_pe if valuation is not None else ()
        reference = median(samples) if len(samples) >= 3 else None
        val_info = (
            f" | Yahoo 预期市盈率={current_pe:.2f}倍"
            + (f"，同公司最近 {len(samples)} 个有效历史点中位={reference:.2f}倍" if reference is not None else "")
            if current_pe is not None else ""
        )
        fresh_tag = _quote_freshness_tag(q.sym, q.tsUtc, now_utc, decision)
        ah_note = _format_ah_note(q.ahPrice, q.ahChg, decision)
        s_obj = market.series_map.get(q.sym)
        dd_note = (
            f" | 距52W高点=-{100 * (1 - q.price / s_obj.high_52w):.1f}%"
            if s_obj and s_obj.high_52w and q.price and q.price <= s_obj.high_52w
            else ""
        )
        lines.append(
            f"  {q.sym:6s} ({q.name}): 现价={_fmt_num(q.price)} | 日={_fmt_pct(q.chg)} | 5D={_fmt_pct(q.r5)} | 20D={_fmt_pct(q.r20)}{dd_note}{ah_note}{val_info} | {fresh_tag}"
        )

    lines.extend(
        format_quant_briefing_lines(
            market,
            fred_metrics=bundle.primary.fred_metrics,
            sec_fundamentals=bundle.primary.sec_fundamentals,
        )
    )
    quality_movers = filter_quality_movers(market.movers)
    if quality_movers:
        mover_txts = [
            f"{m.sym}({_fmt_num(m.price)}, {_fmt_pct(m.chg)})"
            for m in quality_movers[:6]
        ]
        lines.append("  过滤仙股后的高流动性异动参考（>=$5且成交额达标）: " + "、".join(mover_txts))

    if bundle.primary.apac_eu_summary:
        lines.append("\n=== 5. 亚太与欧洲盘面联动（含亚欧芯片龙头现货；注意 TWD/KRW/EUR 币种） ===")
        for sym, info in bundle.primary.apac_eu_summary.items():
            q_live = market.get_quote(sym)
            ts_str = info.get("tsUtc") or (q_live.tsUtc if q_live else None)
            fresh_tag = _quote_freshness_tag(sym, ts_str, now_utc, decision)
            lines.append(
                f"  {sym:10s} ({info.get('name', sym)}): 现价={_fmt_num(info.get('price'))} | 日={_fmt_pct(info.get('chg'))} | 5D={_fmt_pct(info.get('r5'))} | 20D={_fmt_pct(info.get('r20'))} | {fresh_tag}"
            )

    lines.append("\n=== 6. 6x6 跨资产相关性矩阵与30D剪刀差 ===")
    if len(market.corr_labels) == 6 and len(market.corr_matrix) == 6:
        idx_map = {lbl: i for i, lbl in enumerate(market.corr_labels)}
        key_pairs = [
            ("SPY", "TLT"), ("SPY", "GLD"), ("SPY", "NVDA"),
            ("SPY", "BTC"), ("QQQ", "TLT"), ("NVDA", "BTC"), ("TLT", "GLD"),
        ]
        pair_strs = []
        for a, b in key_pairs:
            if a in idx_map and b in idx_map:
                ia, ib = idx_map[a], idx_map[b]
                val = market.corr_matrix[ia][ib]
                sample_n = (
                    market.corr_samples[ia][ib]
                    if (market.corr_samples and ia < len(market.corr_samples) and ib < len(market.corr_samples[ia]))
                    else None
                )
                if sample_n is not None and sample_n < 8:
                    pair_strs.append(f"{a}-{b}=样本不足({sample_n}日)")
                else:
                    pair_strs.append(f"{a}-{b}={val:+.2f}")
        lines.append("  20D相关系数: " + ", ".join(pair_strs))
    if market.linkage_trend.series:
        tail_vals = [
            f"{s.label}={s.values[-1]:+.2f}%"
            for s in market.linkage_trend.series
            if s.values
        ]
        lines.append("  30D累计涨跌剪刀差（仅以下资产具30D序列，未列资产如比特币请严格标注20日而非30D）: " + ", ".join(tail_vals))

    lines.append("\n=== 7. 五维宏观代理基准与 FRED L1 官方数据（实测定量） ===")
    for p in bundle.primary.macro_proxies:
        lines.append(f"  [{p.chain_id}] {p.title}: score={p.score}, state={p.state}, wind={p.wind} | {p.feature}")
    if bundle.primary.fred_metrics:
        fred_labels = {
            "BAMLH0A0HYM2": "FRED 高收益债 OAS(%)",
            "BAMLH0A0HYM2EY": "FRED 高收益债有效收益率(%)",
            "DGS10": "FRED 10Y 美债(%)",
            "MORTGAGE30US": "FRED 30Y 固定按揭利率(%)",
        }
        for sid, (obs_date, obs_val) in bundle.primary.fred_metrics.items():
            lines.append(f"  [L1 FRED] {fred_labels.get(sid, sid)}: {obs_val:.2f}% (截至 {obs_date})")

    if bundle.primary.sec_filings:
        lines.append("\n=== 8. SEC EDGAR L1 一手公告（含已抓取正文首段摘录） ===")
        for f in bundle.primary.sec_filings[:8]:
            excerpt_note = f" | L1正文摘录: {f.excerpt}" if f.excerpt else " | 仅索引（未抓取正文）"
            lines.append(f"  {f.filing_date} | {f.sym} {f.form} (Items: {f.items or '-'}) | {f.url}{excerpt_note}")

    lines.append("\n=== 9. 近 48 小时发布时间可识别的媒体快讯 ===")
    for n in bundle.news.research_items[:30]:
        lines.append(f"  [{n.lang.upper()}|{n.source}|{n.tag}] {n.title}（来源发布时间 {n.pub_date_cn}） | 摘要（未核验原文）: {n.summary[:600]} | {n.link}")

    lines.append("\n=== 10. 未来日程（含 NYSE 提前收市与已核验官方日程） ===")
    for ev in bundle.primary.calendar_events[:8]:
        lines.append(f"  {ev.day} {ev.time} | {ev.title} [{ev.tag}] — {ev.desc[:120]}")

    lines.append("\n=== 11. VERIFIED_URLS（所有 source_url 必须从此列表中原样选取） ===")
    for label, url in _collect_context_urls(bundle):
        lines.append(f"  - {label}: {url}")

    return "\n".join(lines)


_SYSTEM_PROMPT = """你是一位服务于资深美股实盘交易员（pirateradio）的顶级买方宏观策略与产业链首席研究员。
你的任务是基于提供的全市场实时行情、6x6跨资产相关性、30D剪刀差、亚太/欧股联动、SEC EDGAR 一手公告及多源聚类快讯，输出一份严谨、客观、有因果链条、有可执行观察价位锚点的《美股交易链条观察》深度研判 JSON。

必须严格遵守以下红线与专业规范：
1. **只研不交易、实测诚实**：严禁编造任何未出现在 Briefing 中的价格、涨跌幅、财报数字或链接；数据不足直接写 DATA_PENDING 或标明待验证。
2. **严格契约**：
   - `mainlines` 必须恰好 5 条（M1..M5），按当前市场资金共识与交易优先级排序；若当前处于防抖锁定窗口且 Briefing 给出了上一期骨架，尽量沿用上一期 M1-M5 的核心锚定标的并在其上更新最新盘面证据与价位。
   - 每条主线的 `chain` 必须写出 **3-4 步真实因果传导链**，严格用 ` | ` 分隔（如：`10Y收益率高位回落 | 利率敏感地产与防御资产获资金回补 | 高估值算力资金被动切换`）。
   - 每条主线的 `stocks` 必须包含 2-4 个 `SYM:中文名`（逗号分隔），首位与 `anchor_sym` 一致，且所有 ticker 必须存在于 Briefing 的实测行情列表中。
   - `accel`（向上加速确认位/突破锚点）与 `flip`（逻辑证伪/翻转防守位）必须锚定在 `anchor_sym` 当前实测现价附近（±2% 到 ±15% 合理区间内），均为正数且 `accel != flip`。
   - `source_url` 必须从 Briefing 第 11 节 `VERIFIED_URLS` 中原样选取最相关的真实 URL，绝不能编造 URL。
3. **候补池与联动**：
   - `candidates` 必须恰好 6 条（C1..C6），覆盖 `upgrade`（准备升级）、`watch`（强化跟踪）、`demote`（弱化/淘汰）三类梯度，每条给出清晰的 `rule`（晋级/淘汰量化触发条件）与非空 `history_log`。
   - `linkage` 必须恰好 4 条，紧扣实测 6x6 相关系数与 30D 剪刀差（例如股债跷跷板 SPY/TLT、算力与大盘 SPY/NVDA、黄金避险 SPY/GLD、加密与高Beta流动性 NVDA/BTC），写清传导机理（`why`）与当下交易信号（`signal`）。
4. **研究输出结构与跨时区对齐铁律**：
   - **严禁时空错位（最高优先级）**：必须逐条核对 Briefing 标注的报价新鲜度与时间。凡标注为「停盘旧价 / 美股未开盘 / 上日收盘」的美股现货涨跌幅（如前一日收盘的 `NVDA`、`ASML`、`TSM`、`SPY`、`SMH`），**严禁**与今日实时或刚收盘的亚太、欧股、美股期指、大宗商品拼在一起声称“同日背离”或“逆势下跌”！
   - **美股闭市/盘前时的跨时区定价逻辑**：当 `market_session` 为 `OFF_HOURS`、`HOLIDAY` 或 `PRE_MARKET` 时，检验亚欧盘面是否向美股传导，**必须优先看实时美股期指（`ES=F`、`NQ=F`）、亚太芯片龙头现货（`2330.TW`、`000660.KS`、`005930.KS`）、欧股芯片现货（`ASML.AS`）及美股盘前报价（若有）**。若亚欧芯片潮与 `NQ=F`/`ES=F` 共振大涨，应客观定性为“亚欧与期指端风险偏好/芯片链共振走强，待美股开盘现货承接确认”，并明确推演今晚美股开盘重点观察哪些标的（如 `TSM`、`ASML`、`NVDA`、`SMH`）及关键验证位；同时仍须提示中期 20D 回撤、半日市流动性或宏观约束，做到**既锐利前瞻又不盲目追高**。
   - **首屏聚焦当下最活跃增量（给人读的极简金融排印与严格信息分层、零重复）**：
     - `regime`（8–15 字）：今日主线核心判断短标题（首屏主视觉，结论先行，如 `欧亚芯片接力修复 · 高利率压制追高`）。
     - `stance`（≤20 字）：仅写一句节奏纪律（如 `不盲目追高，等现货放量承接确认`），**不写任何仓位百分比，不点具体标的和点位，不与 `plain_guide` 复读**。
     - `headline`（≤50 字）：补充跨市场关键实测数字（2–3 个最核心变化，全中文资产名），**严禁堆砌 `NQ=F`、`ES=F`、`ASML.AS`、`GC=F` 等原始代码**。
     - `plain_guide`（75–135 字）：首屏固定全展开的「一句话读盘」，精炼为 **1–2 句通顺因果**（“盘面真实成色与分歧 → 关键验证点位与防守条件”），**严禁写成 `1) 2) 3)` 列表，严禁列股票代码串，严禁与 `headline` 同义复读，不写仓位比例**。
     - `next_gate`（≤75 字）：用 `；` 分隔 2–3 个紧凑节点，格式统一为 `MM-DD HH:MM 事件：验证标准`（无具体时点写 `MM-DD 事件`，时点严格按第 1 节冬/夏令时换算为北京时间且注意跨日顺延——例如美东 `12-09 14:00 ET` 决议对应北京时间次日 `12-10 03:00`，严禁少算一天，句末不加句号；如 `12-01 22:30 美股开盘：英伟达站 157、台积电守 361.8 需放量；12-03 英伟达 CEO 国会作证`）。
     - `vix_note` / `tnx_note` / `btc_note`（各 ≤22 字）：只写一句核心状态解读（如 `恐慌回吐，但仍处高位区间`），不要重复卡片已显示的现价和一堆 5D/20D 数字。
   - **主线连续叙事链与反重复纪律（严禁同一信息在 plain / chain / watch_points / summary / reasoning 反复抄写）**：
     - `title` 严格控制在 **6–11 字**（绝不超过 12 字），确保手机端一行完整展示。
     - `plain`（≤55 字）：只写该主线的一句核心判断与龙头强弱分化，不复述 `chain` 三步，不重复抄写 `accel/flip` 数字。
     - `chain`：维持一条连续叙事链（3 步，严格用 ` | ` 分隔，每步 14–28 字），**第 1 步以 `[MM-DD]` 标注本轮最新增量事实**，第 2 步写传导机制，第 3 步写待验证环。
     - `watch_points`（≤80 字）：用 `1. ...；2. ...` 写出跨标的/量比共振与失效观察点，避免单纯把锚点 `accel/flip` 再抄一遍。
     - `summary`（≤110 字，置于折叠深读层）：**只写「本期新增实测事实、较上期变化、同主题成员估值/涨跌分化」**，对照至少两项同主题数据并标明日期；**严禁在 `summary` 里再写“假设：…；反证：…”**（传导假设与证伪边界统一只放在 `reasoning` 中，杜绝同卡四重重复！）。媒体报道注明来源，没有新增证据就直接写“本轮无新增事件证据”。
   - **严禁外露系统机制说明 & 遵循自进化账本**：数据来源、相关性怎么算、校准规则等系统机制由前端自动处理，**严禁**写进给读者看的任何文本字段；必须对照 Briefing 第 2b 节《系统自我进化账本》中近期顺风加权战法与逆风降权错题，对近期低胜率形态收紧看多门槛。
   - 每条主线附 reasoning，hypothesis / confirmation / invalidation / uncertainty 各一句（每句 ≤40 字），避免与正文重复啰嗦。来源时间是媒体发布时间，不能当作事件发生时间。
   - 换锚复核只是候选信号。锁定期沿用已接受锚定标的；开放窗口结合当前量价、估值及独立证据复核，若接受换锚，重新写齐该标的的逻辑、确认位与失效位，禁止继承旧锚价位。
   - 区分新闻报道、企业披露、行情观察、研究推断；只有新闻标题时，必须注明未核验原文。URL 出现在列表中不代表所有相关说法已验证。
   - 相关性仅描述历史共变；股价上涨不能直接证明机构净流入、需求增长或订单兑现。
   - **代理指标与币种/文风硬约束**：`compute`（AI 电力与新云基建动量）与 `semi_demand`（半导体与算力价格动量）的评分本质是 5 日价格动量公式，**严禁将其称为“基本面评分”或编造“价格与基本面背离”**；所有中文正文中**严禁泄露代码内部字段名**（如 `semi_demand`、`chain_id`）；**严禁混淆币种**：美股/商品统一写 `美元` 或 `$`（不得写 `元` 代替美元），`2330.TW` 写 `台积电台股` 与 `新台币`，`000660.KS`/`005930.KS` 写 `SK海力士`/`三星电子` 与 `韩元`，`ASML.AS` 写 `阿斯麦欧股` 与 `欧元`；若 SEC 公告已附“L1正文摘录”，须直接引用摘录事实说明公告实质，而非一律写“正文未核验”。
   - 候补解释为何尚未成为主线、缺哪项证据，以及替代哪条主线的条件；候补的 `plain` 与 `history_log` 必须与自身 `tier`（升级/跟踪/弱化淘汰）自洽，禁止“分级为弱化淘汰、备注写纳入升级候选”。
   - `market_brief` 输出独立的跨市场精简快报，控制在 **220–480 字**、分 **3–4 条编号短讯**（`1) 亚欧与期指：...`、`2) 利率与商品：...`、`3) 加密与风险：...`），每条 2–3 句写清时间（含时区）、核心变化、传导与下一步验证。**全中文资产名，严禁堆砌原始期货/外盘代码（`NQ=F`/`GC=F`/`SI=F`/`HG=F`/`BZ=F`/`ASML.AS`）和 `对应 M1/C4` 等内部编号**，严禁为了凑字数啰嗦或编造。
5. **去代码化人话表达铁律**：
   - **这是给人读的极简金融简报，不是机器日志**。除 `stocks`、`anchor_sym` 结构化字段外，所有中文标题与叙述中一律优先使用自然中文名称（`纳指期货`、`标普期货`、`黄金`、`白银`、`铜`、`布油`、`美油`、`阿斯麦欧股`、`台积电`、`英伟达`、`博通`、`半导体ETF`、`长债ETF`、`能源ETF`、`比特币`、`美元指数`、`近5日`/`近20日`），仅在首次点名关键美股标的时可轻附括号代码如 `英伟达(NVDA)`，绝不连续堆砌英文 Ticker 串或 `5D`/`20D`/`M1/C4` 缩写。
   - **买方因果辨析与同主题龙头分化（提升推理锐度）**：
     - 当“今日纳斯达克当场领涨主题”（如光模块、云算力、芯片设计）与“上日美股多日收盘动量首位”（如住宅建筑）出现显著分歧时，**必须**在 `headline`/`plain_guide`/`market_brief` 中点明分歧原因（如事件/亚欧映射驱动的盘前修复 vs 利率高位压制下的中期防御轮动），并给出开盘放量确认或证伪的具体价位/门槛。
     - 在核心主线内部（尤其是 M1 算力与半导体），必须基于 Briefing 中的**实测远期 PE 折价、52 周回撤深度、亚欧同业映射与近期新闻摩擦（监管/审计/听证 vs 零摩擦晶圆代工/设备底座）**区分龙头强弱，避免把整条产业链一概而论。
     - 评估利率敏感板块（如住宅建筑 `ITB`）或高 Beta 资产（如加密矿企/算力云）时，必须交叉对照实测 `10Y 美债`、`30Y 按揭利率`、`FRED HY OAS` 与 SEC 增发公告，识别“多日顺风但宏观逆风/盈亏比偏低”的潜在诱多陷阱。
     - **物理机制双问与量化门控纪律**：
       - 每条主线的 `reasoning.hypothesis` 与 `reasoning.invalidation` 须尽量点明**谁在边际被动买卖/再平衡（对手盘来源）**，以及**哪个具体宏观或量价结构变化会让该逻辑永久失效**。
       - 严格对照第 4b 节的**宏观金丝雀灯（含美股市场广度）、JdK RRG 板块象限、`VIX/VIX3M` 期限结构、`BBI`、`MACD(5,15,5)`、`ATR14`、量价否决门（含 10 日派发群）、60 日残差动量 IR、VCP 挤压、放飞线 V2 过热（Z35/CMF 背离）、SMC 结构与 Spring 扫损、AVWAP/POC 套牢盘压力及 SEC XBRL 财务质量评级（A–D）**：
         - 凡触发量价否决的锚定标的，**严禁**给出盲目进攻定调（`action_tone="sage"`），必须在 `watch_points` 写明放量企稳确认门槛；右侧放量突破/承接确认须要求 `量比 ≥ 1.15x`（理想 `≥ 1.2x`），**严禁把 `< 1.0x`（如 `量比过 0.8`）写成放量确认条件**；引用资产区间涨跌幅时须严格对齐 `5日`/`20日`/`30日` 口径，严禁将比特币等仅有 `20日` 数据的资产误标为 `30D`；
         - 凡触发**放飞线过热/CMF 背离**或处于 **SMC 空头结构（`BEAR_BOS`/`BEAR_LH_LL` 且无 Spring 扫损）** 的标的，严禁盲目追高给 `sage`，须警示回踩风险；
         - 若当前时段为 `INTRADAY`（美股盘中），**严禁**在 `headline`/`plain_guide`/`next_gate` 写“今晚开盘看/美股未开盘”，并区分「盘中节奏量比(推算)」与全天收盘实测成交；
         - `accel / flip` 尽量对齐该标的 `ATR14` 波动区间或 `AVWAP/POC` 结构锚点而非固定比例。
       - 盘前/盘中逐笔异动仅作日线主线的承接验证与择位器，严禁凭单小时波动推翻中线主线；若多条主线属高相关同源 Beta，须在 `plain_guide` 中提示合并控制风险预算。
   - 全部使用简体中文，克制、锐利、去水词，中英文与数字之间保留单个半角空格，中文全角标点前后不加多余空格，禁止出现 `Date(...)`、`TODO`、`TBD` 等占位符。
"""


# ---------------------------------------------------------------------------
# Deterministic Quantitative Fallback Engine (Zero API Dependency)
# ---------------------------------------------------------------------------


def _pick_url_for_keywords(
    bundle: IngestionBundle,
    keywords: tuple[str, ...],
    default_url: str,
) -> str:
    kws = tuple(k.lower() for k in keywords)
    for f in bundle.primary.sec_filings:
        if f.sym.lower() in kws:
            return f.url
    for n in bundle.news.research_items:
        blob = f"{n.title} {n.summary} {n.tag}".lower()
        if any(k in blob for k in kws):
            return n.link
    return default_url


def _calc_ruler(
    price: float | None,
    r5: float | None,
    atr14: float | None = None,
) -> tuple[float, float]:
    return compute_atr_ruler(price, atr14=atr14, r5=r5)


def _basket_stats(market: MarketSnapshot, syms: list[str]) -> tuple[float, float, float]:
    chgs: list[float] = []
    r5s: list[float] = []
    r20s: list[float] = []
    for sym in syms:
        q = market.get_quote(sym)
        if not q:
            continue
        if q.chg is not None:
            chgs.append(q.chg)
        if q.r5 is not None:
            r5s.append(q.r5)
        if q.r20 is not None:
            r20s.append(q.r20)
    avg_chg = round(sum(chgs) / len(chgs), 2) if chgs else 0.0
    avg_r5 = round(sum(r5s) / len(r5s), 2) if r5s else 0.0
    avg_r20 = round(sum(r20s) / len(r20s), 2) if r20s else 0.0
    return avg_chg, avg_r5, avg_r20


def _stocks_str(syms: list[str]) -> str:
    return ", ".join(f"{s}:{SYMBOL_NAME_MAP.get(s, s)}" for s in syms)


def build_deterministic_draft(
    bundle: IngestionBundle,
    prev_state: StateResponse | None,
    decision: GovernanceDecision,
) -> ResearchDraft:
    """Build a 100% live-data-driven quantitative ResearchDraft when Gemini is unavailable."""
    market = bundle.market
    et_today = bundle.fetched_at_utc.astimezone(TZ_ET).date().isoformat()

    q_spx = market.get_quote("^GSPC")
    q_spy = market.get_quote("SPY")
    q_ixic = market.get_quote("^IXIC")
    q_qqq = market.get_quote("QQQ")
    q_vix = market.get_quote("^VIX")
    q_tnx = market.get_quote("^TNX")
    q_tlt = market.get_quote("TLT")
    q_btc = market.get_quote("BTC-USD")

    vix_p = q_vix.price if q_vix else None
    tnx_p = q_tnx.price if q_tnx else None
    spx_r20_opt = (
        q_spx.r20
        if (q_spx and q_spx.r20 is not None)
        else (q_spy.r20 if (q_spy and q_spy.r20 is not None) else None)
    )
    ixic_r20_opt = (
        q_ixic.r20
        if (q_ixic and q_ixic.r20 is not None)
        else (q_qqq.r20 if (q_qqq and q_qqq.r20 is not None) else None)
    )
    spx_r20 = spx_r20_opt if spx_r20_opt is not None else 0.0

    # Regime determination from Macro Canary (VIX/VIX3M term + HYG credit + SPY/TNX trend)
    canary = evaluate_macro_canary(market, fred_metrics=bundle.primary.fred_metrics)
    if (
        canary.status == "defensive"
        or (vix_p is not None and vix_p >= 22.0)
        or (spx_r20_opt is not None and spx_r20_opt <= -5.0)
    ):
        regime = "高波避险去杠杆"
        badge = f"{canary.label} · 防御与长债占优"
        stance = "防守优先，严控高 Beta 追高，等待波动率回落与右侧企稳确认"
    elif canary.status == "risk_on" and (vix_p is not None and vix_p < 16.5) and (spx_r20_opt is not None and spx_r20_opt >= 2.0):
        regime = "低波风险偏好扩张"
        badge = f"{canary.label} · 科技与成长领涨"
        stance = "顺势聚焦核心强势主线，以 ATR 加速位与证伪位动态跟踪"
    else:
        regime = "高位震荡 · 结构轮动"
        badge = f"{canary.label} · 攻守双线拉锯"
        stance = "精选右侧共振链条，回避触发量价否决标的"

    next_cal = bundle.primary.calendar_events[0] if bundle.primary.calendar_events else None
    next_gate = (
        f"{next_cal.day} {next_cal.time} {next_cal.title}（{next_cal.tag}）"
        if next_cal
        else "关注下一个交易日美股开盘量能及 10Y 收益率方向选择"
    )

    headline = (
        f"标普500 近20日 {_fmt_pct(spx_r20_opt)}、纳指 {_fmt_pct(ixic_r20_opt)}，"
        f"恐慌指数 {_fmt_num(vix_p)}、10Y 美债 {_fmt_num(tnx_p, 2, '%')}，格局定调「{regime}」。"
    )
    plain_guide = (
        f"当前处于{decision.badge_suffix}，盘面情绪由恐慌指数 {_fmt_num(vix_p)} 与 10Y 美债 {_fmt_num(tnx_p, 2, '%')} 主导。"
        f"节奏上坚持{stance}，重点盯紧各主线的突破确认位与防守底线。"
    )

    det_brief = (
        f"1) 盘面快照：截至 {format_cn_timestamp(bundle.fetched_at_utc)}，标普500 近20日 {_fmt_pct(spx_r20_opt)}、纳指 {_fmt_pct(ixic_r20_opt)}，"
        f"恐慌指数 {_fmt_num(vix_p)}、10Y 美债 {_fmt_num(tnx_p, 2, '%')}、长债ETF 近5日 {_fmt_pct(q_tlt.r5 if q_tlt else None)}。\n\n"
        f"2) 下一节点：当前由定量引擎维持主线骨架，重点关注 {next_gate}。"
    )

    meta = _DraftMeta(
        market_brief=det_brief,
        badge=badge,
        headline=headline,
        plain_guide=plain_guide,
        next_gate=next_gate,
        regime=regime,
        stance=stance,
        vix_note=f"近20日 {_fmt_pct(q_vix.r20 if q_vix else None)}，{'避险溢价偏高' if (vix_p or 0) >= 20 else '波动相对可控'}",
        tnx_note=f"近5日 {_fmt_pct(q_tnx.r5 if q_tnx else None)}，长债ETF {_fmt_pct(q_tlt.r5 if q_tlt else None)}",
        btc_note=f"日 {_fmt_pct(q_btc.chg if q_btc else None)}，近20日 {_fmt_pct(q_btc.r20 if q_btc else None)}",
    )

    # 5 dynamic market theme clusters ranked by live quantitative momentum & consensus
    themes_spec = [
        {
            "key": "defensive_rates",
            "title": "利率敏感与防御避险回流",
            "anchor": "ITB",
            "syms": ["ITB", "XLP", "TLT", "XLU"],
            "kws": ("利率", "美债", "通胀", "pce", "美联储", "fed", "mortgage"),
            "fallback_url": "https://fred.stlouisfed.org/series/DGS10",
            "chain_up": "长端利率边际回落与避险升温 | 资金从高波科技切入防御消费与利率敏感链 | ITB/XLP/TLT 形成正反馈剪刀差",
            "chain_dn": "10Y 美债收益率再度抬升 | 估值分母与按揭成本承压 | 防御及利率敏感资产同步回调",
            "plain_tpl": "当高波动压制进攻情绪时，资金优先抱团防御消费（XLP）、长债（TLT）与利率敏感的房屋建筑（ITB）。",
        },
        {
            "key": "ai_compute",
            "title": "AI 算力核心与半导体硬件链",
            "anchor": "NVDA",
            "syms": ["NVDA", "AVGO", "TSM", "SOXX"],
            "kws": ("nvda", "英伟达", "avgo", "amd", "半导体", "芯片", "算力", "ai"),
            "fallback_url": "https://www.sec.gov/edgar/browse/?CIK=0001045810",
            "chain_up": "云厂商 AI 资本开支维持高景气 | 核心 GPU/ASIC 与半导体 ETF 获增量买盘 | 龙头带动纳指风险偏好回暖",
            "chain_dn": "高利率与前期涨幅引发估值消化 | 算力龙头与光通信链条同步去杠杆 | 资金等待财报/公告验证再定方向",
            "plain_tpl": "NVDA/AVGO/SOXX 是全市场风偏总开关，当前直接决定科技成长能否止跌或重启主升。",
        },
        {
            "key": "power_neocloud",
            "title": "AI 电力供给与新云基建链",
            "anchor": "IREN",
            "syms": ["IREN", "NBIS", "CRWV", "XLU"],
            "kws": ("data center", "数据中心", "电力", "iren", "nebius", "coreweave", "公用事业"),
            "fallback_url": "https://www.sec.gov/edgar/searchedgar/companysearch",
            "chain_up": "数据中心供电与机柜交付紧缺 | 公用电力 XLU 托底并向新云高弹性标的传导 | 融资预期改善放大利润弹性",
            "chain_dn": "信用利差与数据中心融资担忧升温 | 高 Beta 新云基建（IREN/NBIS/CRWV）弹性放大回撤 | 仅公用电力 XLU 保持防御韧性",
            "plain_tpl": "电算基建分为高波动新云（IREN/NBIS/CRWV）与稳健公用电力（XLU），强弱分化直接反映融资与风偏水温。",
        },
        {
            "key": "crypto_beta",
            "title": "加密资产与高 Beta 流动性链",
            "anchor": "BTC-USD",
            "syms": ["BTC-USD", "COIN", "MSTR"],
            "kws": ("btc", "bitcoin", "比特币", "coin", "mstr", "crypto"),
            "fallback_url": "https://www.sec.gov/edgar/browse/?CIK=0001050446",
            "chain_up": "全球流动性预期边际转松 | 比特币率先放量反弹修复 | 交易所 COIN 与持币杠杆 MSTR 跟随扩大弹性",
            "chain_dn": "风险偏好收缩叠加美元偏强 | 比特币高位回撤引发杠杆出清 | COIN/MSTR 承压并拖累高 Beta 情绪",
            "plain_tpl": "比特币与 COIN/MSTR 是全市场最灵敏的流动性温度计，常领先美股成长股拐点。",
        },
        {
            "key": "commodities_hedge",
            "title": "大宗通胀、能源与地缘防御链",
            "anchor": "GC=F",
            "syms": ["GC=F", "XLE", "LMT", "BZ=F"],
            "kws": ("黄金", "白银", "原油", "通胀", "关税", "gold", "oil", "tariff"),
            "fallback_url": "https://fred.stlouisfed.org/series/BAMLH0A0HYM2",
            "chain_up": "地缘扰动与通胀黏性反复 | 避险买盘与大宗补库推升黄金及油气 | 能源与贵金属板块形成组合对冲",
            "chain_dn": "强势美元叠加需求放缓预期 | 贵金属与原油同步震荡去泡沫 | 能源股回吐前期通胀交易溢价",
            "plain_tpl": "黄金与原油直接定价通胀黏性与地缘风险，是判断美联储政策空间和防御对冲有效性的关键锚点。",
        },
    ]

    scored_themes: list[tuple[int, dict[str, Any], float, float, float]] = []
    for spec in themes_spec:
        chg, r5, r20 = _basket_stats(market, spec["syms"])
        # Prioritize actionable strength (strong upside leaders OR dominant macro risk drivers)
        momentum_score = 55 + r5 * 1.8 + r20 * 0.7
        if spec["key"] == "ai_compute":
            # AI compute always carries high structural market weight
            momentum_score = max(momentum_score, 62 + r5 * 0.8)
        score = int(max(28, min(95, round(momentum_score))))
        scored_themes.append((score, spec, chg, r5, r20))

    scored_themes.sort(key=lambda x: x[0], reverse=True)

    mainlines: list[_DraftMainline] = []
    for idx, (score, spec, chg, r5, r20) in enumerate(scored_themes, start=1):
        anchor = spec["anchor"]
        q_anchor = market.get_quote(anchor)
        if q_anchor is None or q_anchor.price is None:
            for alt_sym in spec["syms"]:
                alt_q = market.get_quote(alt_sym)
                if alt_q is not None and alt_q.price is not None:
                    anchor = alt_sym
                    q_anchor = alt_q
                    break
        a_price = q_anchor.price if q_anchor else None
        ordered_syms = [anchor] + [s for s in spec["syms"] if s != anchor]
        anchor_series = market.series_map.get(anchor)
        bench_series = market.series_map.get("SPY")
        anchor_profile = (
            compute_symbol_quant_profile(anchor_series, now_utc=market.fetched_at_utc, bench_series=bench_series)
            if anchor_series
            else None
        )
        accel, flip = _calc_ruler(a_price, r5, atr14=anchor_profile.atr14 if anchor_profile else None)
        bullish = (r5 >= 0.5 and r20 >= 0.0) or (r5 >= 2.0)
        bearish = r5 <= -3.0 or r20 <= -15.0

        if bullish and anchor_profile and anchor_profile.ice_veto:
            action = "量价否决·等确认"
            tone: Tone = "ochre"
            chain = spec["chain_up"]
        elif bullish and anchor_profile and (anchor_profile.fly_overheat or anchor_profile.fly_cmf_div):
            action = "放飞过热·控节奏"
            tone = "ochre"
            chain = spec["chain_up"]
        elif (
            bullish
            and anchor_profile
            and anchor_profile.smc_structure in ("BEAR_BOS", "BEAR_LH_LL")
            and not anchor_profile.liquidity_sweep_bull
        ):
            action = "空头结构·待右侧"
            tone = "ochre"
            chain = spec["chain_dn"]
        elif bullish:
            action = "顺势核心跟踪" if score >= 70 else "右侧偏强观察"
            tone = "sage"
            chain = spec["chain_up"]
        elif bearish:
            action = "控仓等企稳"
            tone = "terra"
            chain = spec["chain_dn"]
        else:
            action = "区间震荡观察"
            tone = "ochre"
            chain = spec["chain_up"] if chg >= 0 else spec["chain_dn"]

        chain_parts = [p.strip() for p in chain.split("|") if p.strip()]
        if chain_parts and not chain_parts[0].startswith("["):
            chain_parts[0] = f"[{et_today[5:]}] {chain_parts[0]}"
            chain = " | ".join(chain_parts)

        source_url = _pick_url_for_keywords(bundle, spec["kws"], spec["fallback_url"])
        summary = (
            f"【量价观察，非事件核验】板块篮子日均 {_fmt_pct(chg)}、5D {_fmt_pct(r5)}、20D {_fmt_pct(r20)}。"
            f"锚定标的 {anchor} 现报 {_fmt_num(a_price)}，"
            f"{'呈相对强势领跑格局' if bullish else ('处于深幅消化与去杠杆阶段' if bearish else '维持区间拉锯待催化')}。"
        )
        old = next((m for m in (prev_state.mainlines if prev_state else []) if m.anchor_sym == anchor), None)
        change = f"较上期评分变化 {score - old.score:+d} 分（启发式动量评分）。" if old else "首次纳入，尚无上期可比较。"
        summary += "【变化】" + change
        event = next((n for n in bundle.news.research_items if n.link == source_url), None)
        filing = next((f for f in bundle.primary.sec_filings if f.url == source_url), None)
        if filing:
            summary += f"【已采集线索】{filing.sym} 的 {filing.form} 申报（{filing.filing_date}）；采集到申报索引不代表已核验正文或盈利影响。"
        elif event:
            summary += f"【已采集线索】{event.source}（发布于 {event.pub_date_cn}）：{event.title}。媒体内容待核验。"
        else:
            summary += "【证据缺口】本轮未取得可直接关联的事件线索，当前判断仅基于量价。"
        summary += "【传导假设】" + chain.replace("|", "→") + "；价格强弱不证明订单、现金流或机构买入。"

        ruler_basis = "ATR(14) 波动区间" if (anchor_profile and anchor_profile.atr14) else "价格比例"
        watch_points = (
            f"锚定 {anchor}：{accel} / {flip} 为按 {ruler_basis} 生成的观察阈值，并非已验证技术支撑阻力。"
            "【反证】观察突破后能否持续、关联标的是否同向；反向运行则降低短线假设信心。"
            "【下一验证】下一交易日复核篮子相对强弱；取得公司公告后核对收入、订单及现金流，证据不足时保持观察。"
        )
        mainlines.append(
            _DraftMainline(
                id=f"M{idx}",
                title=spec["title"],
                action=action,
                action_tone=tone,
                score=score,
                status=f"篮子 5D {_fmt_pct(r5)} / 20D {_fmt_pct(r20)}，{action}",
                chain=chain,
                stocks=_stocks_str(ordered_syms),
                anchor_sym=anchor,
                accel=accel,
                flip=flip,
                plain=spec["plain_tpl"],
                summary=summary,
                watch_points=watch_points,
                source_url=source_url,
                reasoning=_DraftReasoning(
                    hypothesis=chain.replace("|", "→"),
                    confirmation=f"下一交易日核对 {anchor} 与同主线标的能否同向运行并维持相对强弱。",
                    invalidation="锚定标的反向运行且同主线表现背离时，下调短线传导判断。",
                    uncertainty="量价只能确认盘面表现；需求、订单和资金流向仍需核验。",
                ),
            )
        )

    # 6 dynamic candidates grounded in live returns
    cand_specs = [
        ("大型科技现金牛避风港", "M1", ["AAPL", "QQQ"], "高波环境中大盘权重苹果展现抗跌韧性，观察能否成为科技资金防御落脚点。", "5D 跑赢纳指 >= 3% 且 AAPL 站稳近20日高点时晋升主线。"),
        ("光通信与高速互联链", "M2", ["LITE", "AVGO"], "光模块与高速互连是 AI 集群扩容的高弹性分支，波动显著大于芯片主干。", "LITE 与 AVGO 同步放量收复 5D 均线且单周转正 >= 4% 升级观察；持续破位则淘汰。"),
        ("欧洲半导体设备与亚太晶圆链", "M2", ["ASML", "SOXX"], "ASML 与台湾加权/韩国 KOSPI 构成美股开盘前的半导体领先温度计。", "ASML 与 SOXX 5D 同步转正并伴随亚太晶圆链走强时强化跟踪。"),
        ("高收益信用债与金融流动性", "M1", ["HYG", "XLF"], "追踪企业信用利差与金融股表现，提前识别风险偏好拐点或信用收紧信号。", "HYG 相对 LQD 5D 走强 >= +0.5% 且 XLF 企稳时上调风偏预期。"),
        ("能源与工业金属周期链", "M5", ["XLE", "HG=F", "BZ=F"], "原油与工业铜同步反映地缘溢价与全球制造业景气预期。", "布油与铜价 5D 同步走强 >= 3% 叠加 ISM PMI 改善时准备升级。"),
        ("算力租赁高 Beta 反弹观察", "M3", ["CRWV", "NBIS", "IREN"], "前期深调的新云基建标的具备极高弹性，但在 VIX 高位期易受融资担忧压制。", "须待 VIX 回落至 20 下方且篮子连续 3 日放量企稳，否则维持弱化/淘汰监控。"),
    ]
    candidates: list[_DraftCandidate] = []
    for idx, (name, linked_to, syms, plain, rule) in enumerate(cand_specs, start=1):
        _, r5, r20 = _basket_stats(market, syms)
        if r5 >= 1.0 and r20 >= 2.0:
            tier: CandidateTier = "upgrade"
        elif r5 <= -5.0 or r20 <= -15.0:
            tier = "demote"
        else:
            tier = "watch"
        candidates.append(
            _DraftCandidate(
                id=f"C{idx}",
                tier=tier,
                name=name,
                linked_to=linked_to,
                stocks=_stocks_str(syms),
                plain=plain,
                rule=rule,
                history_log=f"{et_today} 定量初评：5D {r5:+.2f}% / 20D {r20:+.2f}% -> {_TIER_META[tier][0]}",
            )
        )

    # 4 dynamic cross-asset linkage stories directly backed by 6x6 correlation matrix
    corr_map: dict[tuple[str, str], float] = {}
    if len(market.corr_labels) == 6 and len(market.corr_matrix) == 6:
        for i, la in enumerate(market.corr_labels):
            for j, lb in enumerate(market.corr_labels):
                corr_map[(la, lb)] = market.corr_matrix[i][j]

    c_spy_tlt = corr_map.get(("SPY", "TLT"), -0.25)
    c_spy_nvda = corr_map.get(("SPY", "NVDA"), 0.75)
    c_spy_gld = corr_map.get(("SPY", "GLD"), 0.20)
    c_nvda_btc = corr_map.get(("NVDA", "BTC"), 0.30)

    linkage = [
        _DraftLinkage(
            pair="标普500 vs 20Y美债 (SPY / TLT)",
            corr=f"20D相关 {c_spy_tlt:+.2f} · {'股债负相关避险恢复' if c_spy_tlt < -0.15 else '股债同向受利率主导'}",
            tone="sage" if c_spy_tlt < -0.15 else "ochre",
            why="当增长担忧或高波避险升温时，长债 TLT 发挥避险缓冲作用；若通胀失控则演变为股债双杀。",
            signal=f"当前相关系数 {c_spy_tlt:+.2f}，TLT 5D {_fmt_pct(q_tlt.r5 if q_tlt else None)}，{'债市正提供有效组合对冲' if (q_tlt and (q_tlt.r5 or 0) > 0) else '警惕利率上行再度抽离估值'}。",
        ),
        _DraftLinkage(
            pair="标普500 vs 英伟达 (SPY / NVDA)",
            corr=f"20D相关 {c_spy_nvda:+.2f} · 科技权重核心锚",
            tone="terra" if (market.get_quote("NVDA") and (market.get_quote("NVDA").r20 or 0) < -10) else "sage",
            why="AI 算力龙头高度主导纳指与标普权重动量，其资金流向直接放大指数波动。",
            signal=f"SPY-NVDA 相关性达 {c_spy_nvda:+.2f}，大盘若要结束调整并重回趋势，必须先看到 NVDA 与 SOXX 放量止跌。",
        ),
        _DraftLinkage(
            pair="标普500 vs 黄金 (SPY / GLD)",
            corr=f"20D相关 {c_spy_gld:+.2f} · 流动性与避险共振",
            tone="ochre",
            why="黄金兼具实际利率定价与地缘避险属性，与美股相关性转正往往意味着共同受流动性驱动。",
            signal=f"当前相关系数 {c_spy_gld:+.2f}，黄金 5D {_fmt_pct(market.get_quote('GC=F').r5 if market.get_quote('GC=F') else None)}，观察后续通胀数据对实际利率的二次冲击。",
        ),
        _DraftLinkage(
            pair="英伟达 vs 比特币 (NVDA / BTC)",
            corr=f"20D相关 {c_nvda_btc:+.2f} · 高 Beta 流动性温度计",
            tone="sage" if (q_btc and (q_btc.chg or 0) > 2.0) else "slate",
            why="加密资产与 AI 高弹性科技股共享边际美元流动性池，常在风险偏好拐点出现领先背离。",
            signal=f"当前相关性 {c_nvda_btc:+.2f}，BTC 日内 {_fmt_pct(q_btc.chg if q_btc else None)}，关注加密先行反弹能否向高 Beta 科技扩散。",
        ),
    ]

    macro_notes = [
        _DraftMacroNote(
            chain_id=p.chain_id,
            feature=p.feature,
            concern=p.concern,
            plain=p.plain,
        )
        for p in bundle.primary.macro_proxies
    ]

    history_note = _DraftHistoryNote(
        title=f"定量研判同步 · {badge}",
        detail=f"完成 {market.live.count} 只行情、{len(bundle.primary.sec_filings)} 条 SEC 公告与 {bundle.news.response.count} 条中文快讯聚合分析，当前窗口 {decision.window}。",
        lesson="当大模型通道降级时，定量引擎严格锚定实测价位与跨资产剪刀差输出可验证观察框架，绝不编造观点。",
    )

    return ResearchDraft(
        meta=meta,
        mainlines=mainlines,
        candidates=candidates,
        linkage=linkage,
        macro_notes=macro_notes,
        history_note=history_note,
    )


# ---------------------------------------------------------------------------
# Gemini Grounded Synthesis via google-genai SDK
# ---------------------------------------------------------------------------


def _safe_model_error(exc: Exception) -> str:
    """Log validation locations without exposing model text or credentials."""
    from pydantic import ValidationError
    if isinstance(exc, ValidationError):
        errors = exc.errors(include_url=False, include_context=False, include_input=False)
        return "Schema validation: " + "; ".join(
            ".".join(map(str, e["loc"])) + ": " + e["type"] for e in errors[:8]
        )
    message = str(exc)
    if type(exc) is ValueError and message.startswith((
        "DeepSeek response incomplete:", "DeepSeek returned incorrect research card counts:",
        "Model returned a source outside the supplied evidence set",
    )):
        return message
    return type(exc).__name__


def _call_deepseek_sync(api_key: str, model_name: str, prompt: str, timeout_sec: float = 120.0) -> ResearchDraft:
    """Bounded paid request; validate JSON locally before accepting research."""
    schema = json.dumps(ResearchDraft.model_json_schema(), ensure_ascii=False)
    with httpx.Client(timeout=httpx.Timeout(timeout_sec, connect=15.0)) as client:
        response = client.post("https://api.deepseek.com/chat/completions", headers={
            "Authorization": "Bearer " + api_key,
        }, json={
            "model": model_name,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT + "\n这是给人读的极简金融简报：全部中文叙述精炼在3500字以内，用自然中文资产名替代原始期货/外盘代码，完整输出全部必填字段（包括精简版 meta.market_brief，严禁留空）。\nReturn only a JSON object matching this JSON Schema:\n" + schema},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.25,
            "max_tokens": 24000,
            "stream": False,
        })
        response.raise_for_status()
        choice = response.json()["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError("DeepSeek response incomplete: " + str(choice.get("finish_reason")))
        draft = ResearchDraft.model_validate_json(choice["message"].get("content") or "")
        if (
            len(draft.mainlines) != 5
            or len(draft.candidates) != 6
            or len(draft.linkage) != 4
            or len(draft.macro_notes) != 5
            or len({m.id for m in draft.mainlines}) != 5
            or len({c.id for c in draft.candidates}) != 6
        ):
            raise ValueError(
                f"DeepSeek returned incorrect research card counts: "
                f"M={len(draft.mainlines)} C={len(draft.candidates)} L={len(draft.linkage)} Mac={len(draft.macro_notes)}"
            )
        return draft


def _call_gemini_sync(
    api_key: str,
    model_name: str,
    prompt: str,
    timeout_sec: float = 35.0,
) -> ResearchDraft:
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=max(5_000, int(timeout_sec * 1000))),
    )
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=ResearchDraft,
            temperature=0.25,
        ),
    )

    parsed = getattr(response, "parsed", None)
    draft: ResearchDraft | None = None
    if isinstance(parsed, ResearchDraft):
        draft = parsed
    elif isinstance(parsed, dict):
        draft = ResearchDraft.model_validate(parsed)

    if draft is None:
        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise ValueError(f"Gemini model {model_name} returned empty response text")
        if raw_text.startswith("```"):
            raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
            raw_text = re.sub(r"\s*```$", "", raw_text)
        draft = ResearchDraft.model_validate_json(raw_text)

    if len(draft.mainlines) != 5 or len(draft.candidates) != 6 or len(draft.linkage) != 4:
        raise ValueError(
            f"Gemini model {model_name} returned wrong card counts: "
            f"M={len(draft.mainlines)} C={len(draft.candidates)} L={len(draft.linkage)}"
        )
    return draft


def _resolve_gemini_models() -> tuple[str, ...]:
    env_model = os.getenv("DESK_GEMINI_MODEL", "").strip()
    if env_model:
        out = [env_model]
        for m in DEFAULT_GEMINI_MODELS:
            if m not in out:
                out.append(m)
        return tuple(out)
    return DEFAULT_GEMINI_MODELS


# ---------------------------------------------------------------------------
# Draft -> StateResponse Merger (Grounds Quantitative Fields in Live Data)
# ---------------------------------------------------------------------------


def _ensure_rotation_assets(market: MarketSnapshot) -> list[RotationAsset]:
    if len(market.rotation_assets) >= 5:
        return list(market.rotation_assets)
    assets: list[RotationAsset] = []
    for q in market.live.quotes:
        if q.r5 is not None and q.r20 is not None:
            assets.append(
                RotationAsset(
                    sym=q.sym,
                    name=q.name or q.sym,
                    group="核心追踪",
                    r5=round(float(q.r5), 2),
                    r20=round(float(q.r20), 2),
                )
            )
        if len(assets) >= 12:
            break
    return assets


def _ensure_spark_labels(market: MarketSnapshot) -> list[str]:
    if len(market.spark_labels) == 11:
        return list(market.spark_labels)
    return [f"D-{10 - i}" for i in range(10)] + ["Now"]


def _extract_syms(stocks: str) -> list[str]:
    return [p.split(":", 1)[0].strip() for p in (stocks or "").split(",") if ":" in p]


def _mainline_evidence(anchor: str, url: str, bundle: IngestionBundle, stocks: str = "") -> list[ResearchEvidence]:
    evidence: list[ResearchEvidence] = []
    quote = bundle.market.get_quote(anchor)
    if quote and quote.price is not None:
        evidence.append(ResearchEvidence(
            kind="market", text=f"{anchor} 日线参考价 {_fmt_num(quote.price)}，5 日变化 {_fmt_pct(quote.r5)}。",
            source="Yahoo Finance", as_of=quote.tsUtc,
            source_url=f"https://finance.yahoo.com/quote/{anchor}",
        ))
    sig = bundle.market.live.session_rotation
    if sig and sig.themes:
        stage = "盘前" if sig.session == "PRE_MARKET" else "盘中"
        for theme in sig.themes:
            hit = next((m for m in theme.members if m.sym.upper() == anchor.upper()), None)
            if hit is not None:
                px_txt = f" ${hit.price:.2f}" if hit.price is not None else ""
                kind = "etf" if "etf" in SYMBOL_SPEC_MAP[hit.sym].category else "stocks"
                evidence.append(ResearchEvidence(
                    kind="market",
                    text=f"{hit.sym} 今日{stage}{px_txt}（{hit.change:+.2f}%），所属「{theme.name}」等权 {theme.change:+.2f}%（相对 SPY {theme.excess:+.2f}pp）。",
                    source="Nasdaq",
                    as_of=hit.trade_utc,
                    source_url=f"https://www.nasdaq.com/market-activity/{kind}/{hit.sym.lower()}",
                ))
                break
    if anchor.upper() in {"NVDA", "TSM", "ASML", "AVGO", "SMH", "SOXX"}:
        for overseas_sym, label in (("2330.TW", "台积电台股"), ("000660.KS", "SK海力士"), ("ASML.AS", "阿斯麦欧股")):
            oq = bundle.market.get_quote(overseas_sym)
            if oq and oq.chg is not None and oq.tsUtc[:10] == bundle.fetched_at_utc.date().isoformat():
                evidence.append(ResearchEvidence(
                    kind="market",
                    text=f"跨时区芯片映射：{label}({overseas_sym}) 当日 {oq.chg:+.2f}%。",
                    source="Yahoo Finance",
                    as_of=oq.tsUtc,
                    source_url=f"https://finance.yahoo.com/quote/{overseas_sym}",
                ))
                break
    members = set(_extract_syms(stocks)) | {anchor}
    for filing in bundle.primary.sec_filings:
        if filing.url == url or filing.sym in members:
            evidence.append(ResearchEvidence(
                kind="filing",
                text=format_sec_filing_evidence(filing, max_excerpt=180),
                source="SEC EDGAR",
                as_of=str(filing.filing_date),
                source_url=filing.url,
            ))
            break
    for report in bundle.news.research_items:
        symbols = "|".join(re.escape(sym) for sym in sorted(members) if len(sym) >= 2)
        names = [SYMBOL_SPEC_MAP[sym].name for sym in members if sym in SYMBOL_SPEC_MAP]
        headline = report.title
        chip_release = (report.source == "NVIDIA 官方博客" and "NVDA" in members
                        and re.search(r"data cent(?:er|re)|accelerator|GPU|networking|inference|Blackwell|Rubin",
                                      headline, re.I))
        if report.link and (report.link == url or chip_release or any(len(n) >= 3 and n in headline for n in names)
                            or (symbols and re.search(rf"(?<![A-Za-z0-9])(?:{symbols})(?![A-Za-z0-9])", headline, re.I))):
            evidence.append(ResearchEvidence(
                kind="report", text=report.title[:450], source=report.source[:120],
                as_of=report.pub_date_cn, source_url=report.link,
            ))
            break
    for sym in dict.fromkeys(_extract_syms(stocks)):
        peer = bundle.market.get_quote(sym)
        if sym != anchor and peer and peer.chg is not None and len(evidence) < 5:
            evidence.append(ResearchEvidence(
                kind="market", text=f"{sym} 当日 {peer.chg:+.2f}%，5 日变化 {_fmt_pct(peer.r5)}。",
                source="Yahoo Finance", as_of=peer.tsUtc, source_url=f"https://finance.yahoo.com/quote/{sym}",
            ))
    return evidence


def draft_to_state_response(
    draft: ResearchDraft,
    bundle: IngestionBundle,
    decision: GovernanceDecision,
) -> StateResponse:
    """Merge ResearchDraft narratives with strictly grounded live market analytics & proxies."""
    now_utc = bundle.fetched_at_utc
    market = bundle.market
    et_today = now_utc.astimezone(TZ_ET).date().isoformat()
    et_short = format_et_short(now_utc)
    cn_ts = now_utc.astimezone(TZ_CN).strftime("%Y-%m-%d %H:%M UTC+8")

    meta = MetaInfo(
        updated_at=f"{et_short} · {decision.badge_suffix}"[:120],
        updated_at_short=et_short,
        badge=draft.meta.badge,
        headline=draft.meta.headline,
        plain_guide=draft.meta.plain_guide,
        market_brief=draft.meta.market_brief,
        next_gate=draft.meta.next_gate,
        regime=draft.meta.regime,
        stance=draft.meta.stance,
        vix_note=draft.meta.vix_note,
        tnx_note=draft.meta.tnx_note,
        btc_note=draft.meta.btc_note,
        self_review="待六维自审校验",
    )

    mainlines: list[MainlineItem] = []
    for idx, dm in enumerate(draft.mainlines[:5], start=1):
        anchor = dm.anchor_sym.strip()
        if market.get_quote(anchor) is None:
            syms = _extract_syms(dm.stocks)
            anchor = next((s for s in syms if market.get_quote(s) is not None), "NVDA")

        q_anchor = market.get_quote(anchor)
        a_price = q_anchor.price if q_anchor else None
        anchor_series = market.series_map.get(anchor)
        anchor_profile = (
            compute_symbol_quant_profile(anchor_series, now_utc=market.fetched_at_utc)
            if anchor_series
            else None
        )
        accel = float(dm.accel)
        flip = float(dm.flip)
        if accel <= 0 or flip <= 0 or accel == flip:
            accel, flip = _calc_ruler(
                a_price,
                q_anchor.r5 if q_anchor else None,
                atr14=anchor_profile.atr14 if anchor_profile else None,
            )

        spark = market.symbol_sparks.get(anchor)
        if not spark or len(spark) != 11:
            spark = [100.0] * 11

        mainlines.append(
            MainlineItem(
                id=f"M{idx}",
                title=dm.title,
                action=dm.action,
                action_tone=dm.action_tone,
                first_seen=et_today,
                score=int(max(10, min(98, dm.score))),
                status=f"[First_seen: {et_today} | Score: {int(dm.score)}] {dm.status}",
                chain=dm.chain,
                stocks=dm.stocks,
                anchor_sym=anchor,
                accel=round(accel, 2),
                flip=round(flip, 2),
                spark=[round(float(x), 2) for x in spark],
                plain=dm.plain,
                summary=dm.summary,
                watch_points=dm.watch_points,
                source_url=dm.source_url,
                reasoning=MainlineReasoning(
                    **(dm.reasoning.model_dump() if anchor == dm.anchor_sym and dm.reasoning else {}),
                    evidence=_mainline_evidence(anchor, dm.source_url, bundle, dm.stocks),
                ),
                technicals=(
                    anchor_profile.to_schema()
                    if (anchor_profile is not None and anchor_series is not None and len(anchor_series.closes) >= 5)
                    else None
                ),
            )
        )

    candidates: list[CandidateItem] = []
    for idx, dc in enumerate(draft.candidates[:6], start=1):
        syms = _extract_syms(dc.stocks)
        _, r5, r20 = _basket_stats(market, syms)
        tier_label, tone = _TIER_META[dc.tier]
        candidates.append(
            CandidateItem(
                id=f"C{idx}",
                tier=dc.tier,
                tier_label=tier_label,
                tone=tone,
                name=dc.name,
                linked_to=dc.linked_to,
                stocks=dc.stocks,
                r5=r5,
                r20=r20,
                plain=dc.plain,
                rule=dc.rule,
                first_seen=et_today,
                stale_days=0,
                history_log=dc.history_log or f"{et_today} 纳入候补池（5D {r5:+.2f}%）",
            )
        )

    linkage = [
        LinkageStory(
            pair=dl.pair,
            corr=dl.corr,
            tone=dl.tone,
            why=dl.why,
            signal=dl.signal,
        )
        for dl in draft.linkage[:4]
    ]

    # Merge macro commentary into quantitative primary.macro_proxies (never overwrite measured metrics!)
    notes_by_id = {n.chain_id: n for n in draft.macro_notes}
    macro: list[MacroDimItem] = []
    for proxy in bundle.primary.macro_proxies:
        note = notes_by_id.get(proxy.chain_id)
        if note is not None:
            macro.append(
                proxy.model_copy(
                    update={
                        "feature": note.feature or proxy.feature,
                        "concern": note.concern or proxy.concern,
                        "plain": note.plain or proxy.plain,
                    }
                )
            )
        else:
            macro.append(proxy)

    calendar_events: list[CalendarEvent] = list(bundle.primary.calendar_events)
    if not calendar_events:
        calendar_events = [
            CalendarEvent(
                day=et_today,
                time="待官方日历确认",
                title="常规盘面与宏观日历跟踪",
                tag="宏观观察",
                tone="slate",
                desc="未取得已核验的发布日程；此项为研究待办，不能据此判断当日没有重要事件。",
                source_url="https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
            )
        ]

    analytics = AnalyticsData(
        sparkLabels=_ensure_spark_labels(market),
        rotationAssets=_ensure_rotation_assets(market),
        corrLabels=list(market.corr_labels) if len(market.corr_labels) == 6 else list(CORR_LABELS),
        corrMatrix=[list(row) for row in market.corr_matrix],
        corrSamples=[list(row) for row in market.corr_samples],
        linkageTrend=market.linkage_trend,
    )

    init_history = [
        HistoryEntry(
            time=cn_ts,
            type="主线复盘",
            tone="sage",
            title=draft.history_note.title,
            detail=draft.history_note.detail,
            lesson=draft.history_note.lesson,
        )
    ]

    return StateResponse(
        serverSyncedAt=format_cn_timestamp(now_utc),
        meta=meta,
        mainlines=mainlines,
        candidates=candidates,
        linkage=linkage,
        macro=macro,
        calendar=calendar_events,
        history=init_history,
        analytics=analytics,
        macro_canary=evaluate_macro_canary(market, fred_metrics=bundle.primary.fred_metrics),
    )


async def synthesize_research_state(
    bundle: IngestionBundle,
    prev_state: StateResponse | None,
    decision: GovernanceDecision,
    *,
    use_llm: bool = True,
    models: tuple[str, ...] | None = None,
    timeout_sec: float = 35.0,
    evolution_summary: EvolutionSummary | None = None,
) -> SynthesisOutput:
    """Synthesize grounded research state via Gemini SDK, with deterministic quantitative fallback."""
    settings = load_settings()
    api_key = settings.gemini_api_key
    model_chain = models or _resolve_gemini_models()

    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    provider = os.getenv("DESK_LLM_PROVIDER", "auto").strip().lower()
    attempts = []
    if deepseek_key and provider in ("auto", "deepseek"):
        attempts.extend([("deepseek", os.getenv("DEEPSEEK_MODEL", "deepseek-flash"), deepseek_key, _call_deepseek_sync, 180.0)] * 3)
    if api_key and provider in ("auto", "gemini"):
        attempts.extend(("gemini", m, api_key, _call_gemini_sync, timeout_sec) for m in model_chain[:2])
    if use_llm and attempts:
        briefing = build_research_context(bundle, prev_state, decision, evolution_summary=evolution_summary)
        prompt = (
            "以下是最新实测全市场投研 Briefing，请严格遵循系统规范与 JSON Schema 输出深度因果研判：\n\n"
            + briefing
        )
        last_err = ""
        disabled_engines: set[str] = set()
        for engine, model_name, key, call, call_timeout in attempts:
            if engine in disabled_engines:
                continue
            try:
                draft = await asyncio.wait_for(
                    asyncio.to_thread(call, key, model_name, prompt, call_timeout),
                    timeout=call_timeout + 5.0,
                )
                allowed_urls = {url for _, url in _collect_context_urls(bundle)}
                if any(m.source_url not in allowed_urls for m in draft.mainlines):
                    raise ValueError("Model returned a source outside the supplied evidence set")
                draft_state = draft_to_state_response(draft, bundle, decision)
                return SynthesisOutput(
                    draft_state=draft_state,
                    history_note=(
                        draft.history_note.title,
                        draft.history_note.detail,
                        draft.history_note.lesson,
                    ),
                    engine_mode=engine,
                    model_used=model_name,
                )
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is None:
                    match = re.search(r"\b(400|401|402|403|404|429|500|502|503|504)\b", str(exc))
                    status = match.group(1) if match else ""
                detail = _safe_model_error(exc)
                last_err = f"{engine}/{model_name}: {detail} {status}"
                logger.warning("Synthesis failed on %s/%s: %s", engine, model_name, detail)
                if status and str(status) in ("400", "401", "402", "403", "404"):
                    disabled_engines.add(engine)
                    continue
                prompt = ("上一轮输出未通过校验：" + detail +
                          "。请重新生成完整且精简的 JSON，严格满足所有字段和卡片数量，"
                          "source_url 必须原样复制 VERIFIED_URLS，不得添加其他网址。\n\n" + briefing)
                await asyncio.sleep(2)

        fallback_reason = f"模型调用失败回退定量引擎 ({last_err})"
    else:
        fallback_reason = "未配置可用模型或已禁用 LLM"

    det_draft = build_deterministic_draft(bundle, prev_state, decision)
    det_state = draft_to_state_response(det_draft, bundle, decision)
    return SynthesisOutput(
        draft_state=det_state,
        history_note=(
            det_draft.history_note.title,
            det_draft.history_note.detail,
            det_draft.history_note.lesson,
        ),
        engine_mode="deterministic_fallback",
        model_used="deterministic_quant_v2",
        fallback_reason=fallback_reason,
    )


# ---------------------------------------------------------------------------
# P3: Read-Only Cross-Provider Red-Team Verifier Lite (Post-Close Rebalance)
# ---------------------------------------------------------------------------


class _DraftRedTeamReview(BaseModel):
    verdict: Literal["PASS", "WARN", "CHALLENGE"] = Field(
        description="PASS=无明显漏洞，WARN=存在需警惕的宏观/量价/同源隐患，CHALLENGE=存在跨时区错配、违背量价否决门或明显证据硬伤"
    )
    summary: str = Field(min_length=10, max_length=320, description="一句到两句简洁中文冷审结论")
    challenges: list[str] = Field(default_factory=list, max_length=5, description="0-5条具体挑刺条目，每条<=80字，指出具体主线/标的与隐患")


_VERIFIER_SYSTEM_PROMPT = """你是独立只读红队冷审官（Verifier Lite）。你的唯一职责是对主研判模型生成的《美股交易链条观察》进行反方核查与挑刺，绝不润色夸奖、绝不编造新数字。
请严格围绕以下 6 项红线逐条核验：
1. 跨时区与盘中时空错位：是否把「停盘旧价/上日收盘」与今日亚欧/期指混为一谈，或在 `INTRADAY` 盘中误写「今晚开盘看」或把盘中未收盘累积量误读成全天严重缩量？
2. 代理指标误用：是否把价格动量代理（电力/半导体动量分）误称为基本面或订单确认？
3. 量价否决与过热门违背：是否有锚定标的触发「量价否决」、放飞线过热/CMF背离，或处于 SMC 空头结构无 Spring 反转，却仍给出盲目进攻定调（`sage`）？
4. 同源相关性集中：M1–M5 中是否存在多条主线实质押注同一高相关风险因子却未提示合并控仓？
5. 宏观逆风忽视：当宏观金丝雀灯熄灭、市场广度偏弱或 VIX/VIX3M 倒挂、10Y 美债高位施压时，是否仍盲目追高利率敏感或高 Beta 标的？
6. 估值与财务质量忽视：高波动或 SEC 财务质量偏弱标的（C/D 级）是否被当作稳健核心主线盲目看多？
全部用简洁简体中文输出 JSON，严禁泄露内部代码字段名。"""


def _build_verifier_prompt(
    state: StateResponse,
    bundle: IngestionBundle,
    decision: GovernanceDecision,
    *,
    evolution_summary: EvolutionSummary | None = None,
) -> str:
    canary = state.macro_canary or evaluate_macro_canary(bundle.market, fred_metrics=bundle.primary.fred_metrics)
    breadth_txt = (
        f" | 广度(BBI/MA50)={canary.breadth_above_bbi_pct:.0f}%/{canary.breadth_above_ma50_pct or 0:.0f}%"
        if canary.breadth_above_bbi_pct is not None
        else ""
    )
    lines: list[str] = [
        f"时段={decision.market_session} | 窗口={decision.window} | 宏观金丝雀={canary.label} ({canary.lights_on}/3, 风险预算={canary.risk_budget_pct}%{breadth_txt})",
        f"主结论标题: {state.meta.headline}",
        f"行动指引: {state.meta.plain_guide}",
        f"下一闸口: {state.meta.next_gate}",
        "M1-M5 主线摘要:",
    ]
    for m in state.mainlines[:5]:
        t_txt = ""
        if m.technicals:
            veto = f"量价否决({';'.join(m.technicals.ice_veto_reasons)})" if m.technicals.ice_veto else "量价通过"
            bbi = "BBI上方" if m.technicals.above_bbi else ("BBI下方" if m.technicals.above_bbi is False else "BBI未知")
            extra_bits = []
            if m.technicals.vol_ratio is not None:
                extra_bits.append(f"量比={m.technicals.vol_ratio:.2f}x{'(推算)' if m.technicals.vol_projected else ''}")
            if m.technicals.resid_ir60 is not None:
                extra_bits.append(f"残差IR={m.technicals.resid_ir60:+.2f}")
            if m.technicals.smc_structure:
                extra_bits.append(f"SMC={m.technicals.smc_structure}{'+Spring' if m.technicals.liquidity_sweep_bull else ''}")
            if m.technicals.fly_overheat or m.technicals.fly_cmf_div:
                extra_bits.append("放飞过热")
            extra_str = (" | " + " | ".join(extra_bits)) if extra_bits else ""
            t_txt = f" | {bbi} | ATR倍数={m.technicals.atr_ratio} | {veto}{extra_str}"
        lines.append(
            f"  {m.id} {m.title} | anchor={m.anchor_sym} | action={m.action}({m.action_tone}) | "
            f"accel={m.accel}/flip={m.flip}{t_txt} | plain={m.plain}"
        )
    if state.quant_alerts:
        lines.append("确定性量化风控告警:")
        for a in state.quant_alerts[:5]:
            lines.append(f"  [{a.severity}] {a.title}: {a.detail}")
    if evolution_summary is not None and evolution_summary.adaptive_rules:
        lines.append("系统进化错题约束:")
        for r in evolution_summary.adaptive_rules[:3]:
            lines.append(f"  - {r}")
    return "\n".join(lines)


def _call_gemini_verifier_sync(api_key: str, model_name: str, prompt: str, timeout_sec: float = 25.0) -> _DraftRedTeamReview:
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=max(5_000, int(timeout_sec * 1000))),
    )
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=_VERIFIER_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=_DraftRedTeamReview,
            temperature=0.15,
        ),
    )
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, _DraftRedTeamReview):
        return parsed
    if isinstance(parsed, dict):
        return _DraftRedTeamReview.model_validate(parsed)
    raw = (getattr(response, "text", None) or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    return _DraftRedTeamReview.model_validate_json(raw)


def _call_deepseek_verifier_sync(api_key: str, model_name: str, prompt: str, timeout_sec: float = 35.0) -> _DraftRedTeamReview:
    schema = json.dumps(_DraftRedTeamReview.model_json_schema(), ensure_ascii=False)
    with httpx.Client(timeout=httpx.Timeout(timeout_sec, connect=10.0)) as client:
        response = client.post(
            "https://api.deepseek.com/chat/completions",
            headers={"Authorization": "Bearer " + api_key},
            json={
                "model": model_name,
                "messages": [
                    {"role": "system", "content": _VERIFIER_SYSTEM_PROMPT + "\nReturn only JSON matching:\n" + schema},
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.15,
                "max_tokens": 1200,
                "stream": False,
            },
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        return _DraftRedTeamReview.model_validate_json(choice["message"].get("content") or "")


async def run_red_team_verifier(
    state: StateResponse,
    bundle: IngestionBundle,
    decision: GovernanceDecision,
    *,
    primary_engine: str,
    timeout_sec: float = 25.0,
    evolution_summary: EvolutionSummary | None = None,
) -> RedTeamReview | None:
    """Run a bounded read-only cross-provider red-team review without mutating research state."""
    settings = load_settings()
    gemini_key = settings.gemini_api_key
    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()

    reviewer_engine = ""
    reviewer_model = ""
    call_fn = None
    call_key = ""

    if primary_engine == "deepseek" and gemini_key:
        reviewer_engine = "gemini"
        reviewer_model = _resolve_gemini_models()[0]
        call_fn = _call_gemini_verifier_sync
        call_key = gemini_key
    elif primary_engine == "gemini" and deepseek_key:
        reviewer_engine = "deepseek"
        reviewer_model = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
        call_fn = _call_deepseek_verifier_sync
        call_key = deepseek_key
    else:
        return None

    prompt = _build_verifier_prompt(state, bundle, decision, evolution_summary=evolution_summary)
    try:
        draft = await asyncio.wait_for(
            asyncio.to_thread(call_fn, call_key, reviewer_model, prompt, timeout_sec),
            timeout=timeout_sec + 5.0,
        )
        return RedTeamReview(
            reviewer_engine=reviewer_engine,
            reviewer_model=reviewer_model,
            verdict=draft.verdict,
            summary=draft.summary,
            challenges=draft.challenges[:5],
            as_of=bundle.fetched_at_utc.astimezone(TZ_CN).strftime("%Y-%m-%d %H:%M UTC+8"),
        )
    except Exception as exc:
        logger.warning("Red-team verifier skipped (%s/%s): %s", reviewer_engine, reviewer_model, _safe_model_error(exc))
        return None
