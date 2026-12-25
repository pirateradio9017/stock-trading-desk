"""Derive multi-playbook setups, 0-100 real-money conviction rankings, and anchor reviews."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from statistics import median
from typing import Any, Literal
from urllib.parse import quote as url_quote

from src.config import (
    CASH_LIKE_ETFS,
    ROTATION_THEMES,
    SYMBOL_NAME_MAP,
    TZ_ET,
    get_next_us_trading_day,
    get_us_trade_date,
    is_23h_trading_active,
    is_bond_hedge_etf,
    is_cash_like_etf,
    is_us_trading_day,
)
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.models.schemas import (
    AnchorReview,
    CalendarEvent,
    CandidateItem,
    ConvictionPillars,
    MainlineItem,
    ResearchSetup,
    SetupValuation,
    Tone,
)
from src.research.quant_signals import (
    SymbolQuantProfile,
    compute_net_reward_risk,
    compute_reference_risk_guide,
    compute_symbol_quant_profile,
    compute_theme_rrg_map,
    is_clean_pivot_base,
    is_crypto_observation_only,
    strip_mismatched_indicator_price_tags,
)
from src.research.state_machine import GovernanceDecision

_DEFENSIVE_REFERENCES = {"XLE", "LMT", "XLP", "XLU", "TLT", "GLD", "SHY", "IEF", "AGG"}
_PEER_MEDIAN_PREFIXED_RE = re.compile(r"(?:较|对|相对|比)\s*同业(?:估值|P/?E|市盈率)?中位数?")
_PEER_MEDIAN_BARE_RE = re.compile(r"同业(?:估值|P/?E|市盈率)?中位数?")
_PE_OR_DISCOUNT_TAG_RE = re.compile(
    r"P/?E|市盈率|折价|低估|便宜|安全垫|估值洼地|估值优势",
    flags=re.IGNORECASE,
)

EARNINGS_BLINDBOX_CAP_REASON = "财报盲盒窗口封顶(≤58·防隔夜跳空)"
DEMOTE_SECTOR_CAP_REASON = "所属板块列降级席·防补跌封顶(≤65)"

# SSOT thresholds for forward P/E single-step jump anomaly detection (shared across setups, analyst, auditor)
PE_JUMP_STEP_THRESHOLD = 0.40
PE_JUMP_EARNINGS_WINDOW_DAYS = 7
PE_JUMP_SPLIT_RATIO_THRESHOLD = 0.25
PE_JUMP_PROMPT_MASK = "远期PE口径跳变待核（禁引折价）"

_PE_COMPARE_AND_DISCOUNT_TAIL = (
    r"(?:[\s，,、/]*?"
    r"(?:(?:较|对|相对|比|vs\.?|对比|相比)\s*"
    r"(?:自身|历史|近\d+期|自身近\d+期)?(?:历史|中位|均值|均线)?\s*(?:\d+(?:\.\d+)?\s*(?:x|倍)?)?\s*)?"
    r"(?:(?:深度?|极端|显著|大幅|明显|严重|高位|低位|合理)?(?:折价|深折|低估)(?:\s*\d+(?:\.\d+)?%?)?|"
    r"(?:具备|拥有|提供|构成|带来|形成)?\s*(?:深度|明显|显著|强)?(?:低估|估值)?安全垫|"
    r"估值洼地|估值优势|便宜)"
    r")*"
)
_PE_STANDALONE_DISCOUNT_CLAIM_RE = re.compile(
    r"(?:(?:具备|拥有|提供|构成|带来|形成)\s*)?"
    r"(?:(?:较|对|相对|比)\s*(?:自身|历史|近\d+期|自身近\d+期)?(?:历史|中位|均值)?\s*(?:\d+(?:\.\d+)?\s*(?:x|倍)?)?\s*"
    r"(?:深度?|极端|显著|大幅|明显)?(?:深折|折价)(?:\s*\d+(?:\.\d+)?%?)?|"
    r"(?:深度|极端|显著|大幅)折价(?:\s*\d+(?:\.\d+)?%?)?|"
    r"深折(?:\s*\d+(?:\.\d+)?%?)?|"
    r"深度低估|"
    r"(?:低估|估值)安全垫|"
    r"估值洼地)"
)
_PE_PRE_TICKER_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{1,5}(?:\.[A-Z])?)(?![A-Za-z0-9])")


def is_bound_mainline_setup(mainline: str | None, binding_status: str | None = None) -> bool:
    """SSOT predicate: True iff a setup is bound to an active M1-M5 mainline (exempt from standalone demote cap)."""
    ml_u = str(mainline or "").strip().upper()
    if not ml_u or ml_u == "INDEPENDENT":
        return False
    if binding_status is not None and str(binding_status).strip().upper() != "BOUND":
        return False
    return True


@dataclass(frozen=True)
class PeJumpAnomalyInfo:
    """Single-source-of-truth result for single-step forward P/E jump anomaly detection."""

    is_anomaly: bool
    forward_pe: float | None = None
    prev_snapshot_pe: float | None = None
    reference_pe: float | None = None
    jump_pct: float | None = None
    note: str = ""


def detect_forward_pe_jump_anomaly(
    fund_data: Any | None,
    series: SymbolSeries | None,
    market_date: date,
) -> PeJumpAnomalyInfo:
    """Detect unexplained single-step forward P/E jump (>40% vs prior snapshot without recent earnings or split)."""
    if fund_data is None:
        return PeJumpAnomalyInfo(is_anomaly=False)
    forward_pe = getattr(fund_data, "forward_pe", None)
    hist_raw = getattr(fund_data, "historical_forward_pe", None) or ()
    hist = tuple(float(x) for x in hist_raw if x is not None and math.isfinite(float(x)) and float(x) > 0)
    reference = round(median(hist), 2) if len(hist) >= 3 else None
    if forward_pe is None or not math.isfinite(float(forward_pe)) or float(forward_pe) <= 0 or not hist:
        return PeJumpAnomalyInfo(
            is_anomaly=False,
            forward_pe=float(forward_pe) if (forward_pe is not None and math.isfinite(float(forward_pe))) else None,
            reference_pe=reference,
        )
    fpe = float(forward_pe)
    prev_snapshot_pe = hist[0]
    step_jump = abs(fpe - prev_snapshot_pe) / prev_snapshot_pe
    if step_jump <= PE_JUMP_STEP_THRESHOLD:
        return PeJumpAnomalyInfo(
            is_anomaly=False,
            forward_pe=fpe,
            prev_snapshot_pe=prev_snapshot_pe,
            reference_pe=reference,
        )

    has_recent_earnings = False
    earnings_day = getattr(fund_data, "earnings_day", None)
    if earnings_day:
        try:
            e_day = date.fromisoformat(str(earnings_day)[:10])
            has_recent_earnings = abs((market_date - e_day).days) <= PE_JUMP_EARNINGS_WINDOW_DAYS
        except ValueError:
            has_recent_earnings = False

    has_split_event = False
    if series is not None and len(series.closes) >= 2 and len(series.adj_closes) == len(series.closes):
        c_prev, c_cur = series.closes[-2], series.closes[-1]
        a_prev, a_cur = series.adj_closes[-2], series.adj_closes[-1]
        if c_prev > 0 and c_cur > 0 and a_prev > 0 and a_cur > 0:
            raw_ratio = c_cur / c_prev
            adj_ratio = a_cur / a_prev
            if adj_ratio > 0 and abs(raw_ratio / adj_ratio - 1.0) > PE_JUMP_SPLIT_RATIO_THRESHOLD:
                has_split_event = True

    if has_recent_earnings or has_split_event:
        return PeJumpAnomalyInfo(
            is_anomaly=False,
            forward_pe=fpe,
            prev_snapshot_pe=prev_snapshot_pe,
            reference_pe=reference,
        )

    jump_pct = ((fpe / prev_snapshot_pe) - 1.0) * 100.0
    note = (
        f" 口径波动提示：当期远期PE({fpe:.1f}x)较上一快照({prev_snapshot_pe:.1f}x)"
        f"单次跳变 {jump_pct:+.1f}%（无近期财报/拆股事件），暂停低估满分加分。"
    )
    return PeJumpAnomalyInfo(
        is_anomaly=True,
        forward_pe=fpe,
        prev_snapshot_pe=prev_snapshot_pe,
        reference_pe=reference,
        jump_pct=round(jump_pct, 2),
        note=note,
    )


def collect_pe_jump_anomalies(market: MarketSnapshot) -> dict[str, PeJumpAnomalyInfo]:
    """Return `{SYMBOL: PeJumpAnomalyInfo}` for all symbols hitting SSOT forward P/E jump anomaly."""
    valuations_map = getattr(market, "valuations", None) or {}
    if not valuations_map:
        return {}
    smap = getattr(market, "series_map", None) or {}
    market_date = market.fetched_at_utc.astimezone(TZ_ET).date()
    out: dict[str, PeJumpAnomalyInfo] = {}
    for raw_sym, val in valuations_map.items():
        sym_u = str(raw_sym or "").strip().upper()
        if not sym_u:
            continue
        ser = smap.get(raw_sym) or smap.get(sym_u)
        info = detect_forward_pe_jump_anomaly(val, ser, market_date)
        if info.is_anomaly:
            out[sym_u] = info
    return out


def _pe_number_matches_anomaly(num_val: float, target_pe: float) -> bool:
    return abs(num_val - target_pe) <= max(0.15, target_pe * 0.025)


def sanitize_pe_jump_anomaly_text(
    text: str,
    pe_anomalies: dict[str, PeJumpAnomalyInfo],
    *,
    context_symbols: set[str] | None = None,
) -> tuple[str, list[str]]:
    """Scrub anomalous forward P/E numbers and discount/cushion phrasing for pe_jump_anomaly symbols.

    Returns `(cleaned_text, hit_symbols)`. Idempotent and preserves non-anomalous peer valuations intact.
    """
    if not text or not pe_anomalies:
        return text, []

    cleaned = text
    hits: list[str] = []
    ctx_syms = {s.strip().upper() for s in (context_symbols or set()) if s and s.strip()}

    for sym, info in sorted(pe_anomalies.items()):
        target_pe = info.forward_pe
        if target_pe is None or not math.isfinite(target_pe) or target_pe <= 0:
            continue
        cn_name = str(SYMBOL_NAME_MAP.get(sym) or "").strip()
        alias_parts = [rf"(?<![A-Za-z0-9]){re.escape(sym)}(?![A-Za-z0-9])"]
        if cn_name and len(cn_name) >= 2 and cn_name.upper() != sym:
            alias_parts.append(re.escape(cn_name))
        alias_pat = "|".join(alias_parts)
        sym_hit = False

        # Pass 1: Explicit symbol/name + anomalous PE token (+ optional comparison & discount tail)
        sym_pe_re = re.compile(
            rf"(?P<prefix>(?:{alias_pat})[\s:：(\（的当前]*)"
            rf"(?P<pe_body>"
            rf"(?:(?:远期|预期|前瞻)?\s*(?:P/?E|市盈率)\s*[=:：]?\s*(?P<num1>\d+(?:\.\d+)?)\s*(?:x|倍)?)"
            rf"|(?:(?P<num2>\d+(?:\.\d+)?)\s*(?:x|倍)(?:\s*(?:远期|预期|前瞻)?\s*(?:P/?E|市盈率))?)"
            rf")"
            rf"(?P<tail>{_PE_COMPARE_AND_DISCOUNT_TAIL})",
            flags=re.IGNORECASE,
        )

        def _repl_sym_pe(m: re.Match[str], _tpe: float = target_pe) -> str:
            nonlocal sym_hit
            raw_num = m.group("num1") or m.group("num2")
            try:
                val = float(raw_num)
            except (TypeError, ValueError):
                return m.group(0)
            if not _pe_number_matches_anomaly(val, _tpe):
                return m.group(0)
            sym_hit = True
            return f"{m.group('prefix')}{PE_JUMP_PROMPT_MASK}"

        cleaned = sym_pe_re.sub(_repl_sym_pe, cleaned)

        # Pass 2: Anomalous PE (+ optional discount tail) immediately preceding symbol/name (e.g. '7.3x深折的NVDA')
        pre_sym_pe_re = re.compile(
            rf"(?P<pe_body>"
            rf"(?:(?:远期|预期|前瞻)?\s*(?:P/?E|市盈率)\s*[=:：]?\s*(?P<num1>\d+(?:\.\d+)?)\s*(?:x|倍)?)"
            rf"|(?:(?P<num2>\d+(?:\.\d+)?)\s*(?:x|倍)(?:\s*(?:远期|预期|前瞻)?\s*(?:P/?E|市盈率))?)"
            rf")"
            rf"(?P<tail>{_PE_COMPARE_AND_DISCOUNT_TAIL})"
            rf"(?P<suffix>\s*的?\s*(?:{alias_pat}))",
            flags=re.IGNORECASE,
        )

        def _repl_pre_sym_pe(m: re.Match[str], _tpe: float = target_pe) -> str:
            nonlocal sym_hit
            raw_num = m.group("num1") or m.group("num2")
            try:
                val = float(raw_num)
            except (TypeError, ValueError):
                return m.group(0)
            if not _pe_number_matches_anomaly(val, _tpe):
                return m.group(0)
            sym_hit = True
            return f"{PE_JUMP_PROMPT_MASK}{m.group('suffix')}"

        cleaned = pre_sym_pe_re.sub(_repl_pre_sym_pe, cleaned)

        # Pass 3: Explicit symbol/name followed within same clause by discount/undervaluation claim (without repeating PE)
        sym_disc_re = re.compile(
            rf"(?P<prefix>(?:{alias_pat})[^。；;|，,\n]{{0,24}}?)"
            rf"(?P<claim>{_PE_STANDALONE_DISCOUNT_CLAIM_RE.pattern})",
            flags=re.IGNORECASE,
        )

        def _repl_sym_disc(m: re.Match[str], _sym: str = sym) -> str:
            nonlocal sym_hit
            pref = m.group("prefix")
            # Do not cross another ticker in the same clause, and stay idempotent if already masked
            if PE_JUMP_PROMPT_MASK in pref or "禁引折价" in pref or "口径跳变待核" in pref:
                return m.group(0)
            other_tickers = [t.upper() for t in _PE_PRE_TICKER_RE.findall(pref) if t.upper() != _sym]
            if other_tickers:
                return m.group(0)
            sym_hit = True
            return f"{pref}{PE_JUMP_PROMPT_MASK}"

        cleaned = sym_disc_re.sub(_repl_sym_disc, cleaned)

        # Pass 4: Context-scoped anomalous PE token when `sym` is in mainline context OR mentioned elsewhere in text
        if sym in ctx_syms or re.search(alias_pat, cleaned, flags=re.IGNORECASE):
            ctx_pe_re = re.compile(
                rf"(?P<pe_body>"
                rf"(?:(?:远期|预期|前瞻)?\s*(?:P/?E|市盈率)\s*[=:：]?\s*(?P<num1>\d+(?:\.\d+)?)\s*(?:x|倍)?)"
                rf"|(?:(?P<num2>\d+(?:\.\d+)?)\s*(?:x|倍)(?:\s*(?:远期|预期|前瞻)?\s*(?:P/?E|市盈率))?)"
                rf")"
                rf"(?P<tail>{_PE_COMPARE_AND_DISCOUNT_TAIL})",
                flags=re.IGNORECASE,
            )

            def _repl_ctx_pe(m: re.Match[str], _tpe: float = target_pe, _sym: str = sym) -> str:
                nonlocal sym_hit
                raw_num = m.group("num1") or m.group("num2")
                try:
                    val = float(raw_num)
                except (TypeError, ValueError):
                    return m.group(0)
                if not _pe_number_matches_anomaly(val, _tpe):
                    return m.group(0)
                # Guard: if another non-anomalous ticker immediately precedes this PE in the same clause, leave it alone
                win_start = max(0, m.start() - 28)
                clause_prefix = m.string[win_start : m.start()].split("，")[-1].split(",")[-1].split("；")[-1].split("|")[-1]
                prev_tickers = [t.upper() for t in _PE_PRE_TICKER_RE.findall(clause_prefix)]
                if prev_tickers and prev_tickers[-1] != _sym and prev_tickers[-1] not in pe_anomalies:
                    return m.group(0)
                sym_hit = True
                return PE_JUMP_PROMPT_MASK

            cleaned = ctx_pe_re.sub(_repl_ctx_pe, cleaned)

        if sym_hit:
            hits.append(sym)

    # Collapse accidental consecutive duplicate masks from overlapping clauses
    if hits:
        cleaned = re.sub(
            rf"(?:{re.escape(PE_JUMP_PROMPT_MASK)}[\s，,、/]*){{2,}}",
            PE_JUMP_PROMPT_MASK,
            cleaned,
        )
    return cleaned, hits

_EARNINGS_CAL_NON_TICKERS = frozenset(
    {"SEC", "ET", "USD", "EPS", "FOMC", "CPI", "PCE", "GDP", "PMI", "NFP", "ISM", "ADP", "NYSE", "BLS", "BEA", "UTC"}
)
_EARNINGS_GAMBLE_RE = re.compile(
    r"(?:可|建议|宜|适合)?(?:"
    r"逢低积极(?:配置|布局|买入)|逢低重仓|满仓(?:博弈|配置)?|"
    r"积极(?:配置|介入|布局)|重仓(?:配置|布局|介入|买入|博弈|参与)?|"
    r"大胆(?:介入|买入|布局|配置)|押注财报|博弈财报|提前埋伏|先手重仓|直接开仓|加仓博弈"
    r")",
    flags=re.IGNORECASE,
)
_INDEPENDENT_CATALYST_EXEMPT_RE = re.compile(
    r"FDA\s*(?:获批|批准|突破)|临床(?:三期|3期|二期|2期)?(?:达标|成功|阳性)|获批上市|"
    r"业绩超预期|财报超预期|上调(?:全年|季度)?指引|重大合同|重磅大单|正式收购协议|并购协议",
    flags=re.IGNORECASE,
)

_SECTOR_DOMAIN_SPECS: tuple[tuple[tuple[str, ...], frozenset[str], frozenset[str]], ...] = (
    (("量子",), frozenset({"equity_quantum"}), frozenset({"IONQ", "RGTI", "QBTS", "QUBT", "ARQQ"})),
    (("网安", "网络安全", "零信任"), frozenset({"equity_cyber"}), frozenset({"PANW", "CRWD", "FTNT", "NET", "ZS", "S"})),
    (("晶圆", "代工", "光刻", "半导体设备"), frozenset({"equity_semi", "equity_eu_semi"}), frozenset({"TSM", "ASML", "ASML.AS", "AMAT", "LRCX", "KLAC"})),
    (("光模块", "光通信", "高速互联", "CPO"), frozenset({"equity_optical"}), frozenset({"COHR", "LITE", "MRVL", "AAOI", "FN"})),
    (("存储", "HBM", "内存", "闪存", "硬盘"), frozenset({"equity_storage"}), frozenset({"MU", "WDC", "STX", "SNDK"})),
    (("算力", "芯片", "GPU", "ASIC", "半导体"), frozenset({"equity_ai"}), frozenset({"SOXX", "SMH", "NVDA", "AVGO", "AMD", "ANET", "ARM", "QCOM"})),
    (("大型科技", "科技巨头", "硬件终端", "平台生态"), frozenset({"equity_tech"}), frozenset({"AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA"})),
    (("软件", "云计算", "SaaS", "AI应用"), frozenset({"equity_software"}), frozenset({"SNOW", "CRM", "NOW", "DDOG", "PLTR", "ADBE", "ORCL", "APP"})),
    (("电力", "电网", "核电", "公用事业", "发电", "燃气轮机"), frozenset({"equity_power"}), frozenset({"XLU", "VST", "CEG", "GEV", "VRT", "OKLO", "SMR", "CCJ"})),
    (("新云", "云算力", "AI云", "算力云"), frozenset({"equity_cloud_power"}), frozenset({"NBIS", "CRWV", "IREN"})),
    (("消费", "必需消费", "零售"), frozenset(), frozenset({"XLP", "WMT", "COST", "PG", "KO"})),
    (
        ("医药", "生物医药", "创新药", "生科", "生物科技", "医疗", "制药"),
        frozenset({"equity_biotech"}),
        frozenset(
            {
                "LLY", "IBB", "XBI", "MRNA", "UNH", "JNJ", "EW",
                "BIIB", "GILD", "AMGN", "VRTX", "REGN", "PFE", "BMY", "ABBV", "AZN", "NVO", "SMMT", "ALNY", "ARGX", "BNTX",
            }
        ),
    ),
    (("利率", "美债", "长债", "地产", "住房", "建筑", "银行", "金融"), frozenset({"equity_housing", "equity_financial"}), frozenset({"TLT", "ITB", "XHB", "XLF", "KBE", "DHI"})),
    (("黄金", "贵金属", "金矿", "稀土", "铜", "矿"), frozenset({"equity_materials"}), frozenset({"GLD", "GDX", "NEM", "SLV", "FCX", "MP"})),
    (("能源", "原油", "油气", "石油", "油价", "油股"), frozenset({"equity_energy"}), frozenset({"XLE", "XOP", "XOM", "CVX"})),
    (("军工", "国防", "防务", "航天", "航空"), frozenset({"equity_defense", "equity_space_defense"}), frozenset({"LMT", "RTX", "NOC", "GD", "ITA"})),
    (("加密", "比特币", "数字资产"), frozenset({"equity_crypto"}), frozenset({"COIN", "MSTR", "BTC-USD"})),
)


def _extract_earnings_symbol_from_calendar_event(ev: CalendarEvent) -> str | None:
    title = str(getattr(ev, "title", "") or "")
    tag = str(getattr(ev, "tag", "") or "")
    desc = str(getattr(ev, "desc", "") or "")
    is_earn = ("财报" in tag) or ("财报" in title) or ("季报" in title) or ("earnings" in title.lower())
    if not is_earn:
        return None
    m_earn = re.search(r"财报发布[：:]\s*([A-Z]{1,5}(?:\.[A-Z])?)\b", title)
    if m_earn:
        return m_earn.group(1).upper()
    for tok in re.findall(r"(?<![A-Z0-9])([A-Z]{1,5}(?:\.[A-Z])?)(?![A-Z0-9])", title):
        if tok not in _EARNINGS_CAL_NON_TICKERS and not re.fullmatch(r"M[1-5]", tok):
            return tok
    m_desc = re.search(r"\(([A-Z]{1,5}(?:\.[A-Z])?)\)", desc)
    if m_desc and m_desc.group(1) not in _EARNINGS_CAL_NON_TICKERS:
        return m_desc.group(1).upper()
    return None


_EARNINGS_EXPLICIT_ET_RE = re.compile(r"(\d{1,2}):(\d{2})\s*ET\b", re.IGNORECASE)


def _is_earnings_already_released(ev_day: date, session_str: str, et_now: datetime) -> bool:
    """Return True when a same-day (or past-day) earnings release window has already passed in ET."""
    et_today = et_now.date()
    if ev_day < et_today:
        return True
    if ev_day > et_today:
        return False

    sess = str(session_str or "").strip()
    if not sess:
        return False
    low_s = sess.lower()
    et_mins = et_now.hour * 60 + et_now.minute

    m_et = _EARNINGS_EXPLICIT_ET_RE.search(sess)
    if m_et:
        hh, mm = int(m_et.group(1)), int(m_et.group(2))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            ev_dt = datetime(ev_day.year, ev_day.month, ev_day.day, hh, mm, tzinfo=TZ_ET)
            if ev_dt + timedelta(minutes=30) <= et_now:
                return True

    has_pre = ("盘前" in sess) or any(tok in low_s for tok in ("bmo", "before market", "pre-market", "premarket"))
    has_post = ("盘后" in sess) or any(tok in low_s for tok in ("amc", "after market", "after-hours", "afterhours"))
    if has_pre and not has_post:
        return et_mins >= (9 * 60 + 35)
    if has_post and not has_pre:
        return et_mins >= (20 * 60)
    return False


def extract_earnings_blindbox_map(
    market: MarketSnapshot,
    calendar_events: list[CalendarEvent] | None = None,
) -> dict[str, tuple[str, str, str]]:
    """Map US symbols with upcoming earnings in T-0 (current trade day) or T-1 (next US trade day) window.

    Returns `{SYMBOL: (window_tag, earnings_day_iso, session_str)}` where `window_tag` is `"T-0"` or `"T-1"`.
    Same-day releases whose session window has already passed (盘前 >= 09:35 ET, 盘后 >= 20:00 ET) are excluded.
    """
    et_now = market.fetched_at_utc.astimezone(TZ_ET)
    et_today = et_now.date()
    trade_day = get_us_trade_date(market.fetched_at_utc)
    t0_day = trade_day if is_us_trading_day(trade_day) else get_next_us_trading_day(trade_day, strict=False)
    t1_day = get_next_us_trading_day(t0_day, strict=True)

    # Pre-collect known non-empty session labels per (symbol, day_iso) across calendar and valuations
    known_sessions: dict[tuple[str, str], str] = {}
    for ev in calendar_events or []:
        sym = _extract_earnings_symbol_from_calendar_event(ev)
        raw_d = str(getattr(ev, "day", "") or "").strip()[:10]
        sess = str(getattr(ev, "time", "") or "").strip()
        if sym and raw_d and sess and (sym, raw_d) not in known_sessions:
            known_sessions[(sym, raw_d)] = sess

    valuations_map = getattr(market, "valuations", None) or {}
    for raw_sym, val in valuations_map.items():
        sym = str(raw_sym or "").strip().upper()
        raw_d = str(getattr(val, "earnings_day", "") or "").strip()[:10]
        sess = str(getattr(val, "earnings_session", "") or "").strip()
        if sym and raw_d and sess and (sym, raw_d) not in known_sessions:
            known_sessions[(sym, raw_d)] = sess

    def _classify_day(raw_day: str | None, sym: str, sess: str) -> tuple[str | None, str | None, str]:
        if not raw_day:
            return None, None, sess
        try:
            ev_day = date.fromisoformat(str(raw_day)[:10])
        except ValueError:
            return None, None, sess
        day_iso = ev_day.isoformat()
        eff_sess = sess or known_sessions.get((sym, day_iso), "")
        if _is_earnings_already_released(ev_day, eff_sess, et_now):
            return None, None, eff_sess
        if ev_day == t0_day or (is_us_trading_day(et_today) and ev_day == et_today):
            return "T-0", day_iso, eff_sess
        if ev_day == t1_day:
            return "T-1", day_iso, eff_sess
        return None, None, eff_sess

    out: dict[str, tuple[str, str, str]] = {}
    for ev in calendar_events or []:
        sym = _extract_earnings_symbol_from_calendar_event(ev)
        if not sym:
            continue
        sess_raw = str(getattr(ev, "time", "") or "").strip()
        w_tag, day_iso, eff_sess = _classify_day(getattr(ev, "day", None), sym, sess_raw)
        if w_tag and day_iso:
            if sym not in out or (out[sym][0] == "T-1" and w_tag == "T-0"):
                out[sym] = (w_tag, day_iso, eff_sess)

    for raw_sym, val in valuations_map.items():
        sym = str(raw_sym or "").strip().upper()
        if not sym:
            continue
        sess_raw = str(getattr(val, "earnings_session", "") or "").strip()
        w_tag, day_iso, eff_sess = _classify_day(getattr(val, "earnings_day", None), sym, sess_raw)
        if w_tag and day_iso:
            if sym not in out or (out[sym][0] == "T-1" and w_tag == "T-0"):
                out[sym] = (w_tag, day_iso, eff_sess)
    return out


def sanitize_earnings_blindbox_copy(
    text: str,
    *,
    window_tag: str,
    earnings_day: str,
    session_str: str = "",
) -> str:
    """Scrub earnings-gambling phrasing and deterministically append overnight gap risk warning."""
    cleaned = (text or "").strip()
    if cleaned:
        cleaned = _EARNINGS_GAMBLE_RE.sub("暂禁开新仓观察", cleaned)
        cleaned = re.sub(r"并\s*暂禁开新仓观察", "，暂禁开新仓观察", cleaned)
        cleaned = re.sub(r"(?:暂禁开新仓观察[，,、\s]*){2,}", "暂禁开新仓观察", cleaned)
    sess_bit = f" {session_str}" if session_str and "待定" not in session_str else ""
    alert = (
        f"【{window_tag}财报盲盒警示({earnings_day}{sess_bit})】"
        "财报披露前禁赌方向/禁开新仓，严防隔夜业绩跳空缺口，待财报落地与次日量价确认后再重评。"
    )
    if "财报盲盒警示" in cleaned or ("跳空" in cleaned and "禁开新仓" in cleaned):
        return cleaned
    if not cleaned:
        return alert
    return f"{cleaned.rstrip('。；;')}。{alert}"


def has_independent_catalyst_exemption(
    text: str,
    *,
    in_earnings_blindbox: bool = False,
) -> bool:
    """Return True when a symbol has explicit independent event/earnings-beat catalyst exempting sector demote cap."""
    if in_earnings_blindbox:
        return False
    return bool(_INDEPENDENT_CATALYST_EXEMPT_RE.search(text or ""))


def build_demoted_sector_symbol_map(
    candidates: list[CandidateItem] | None,
    series_map: dict[str, SymbolSeries] | None = None,
) -> dict[str, str]:
    """Map symbols belonging to or sharing a theme with any `tier == 'demote'` candidate sector."""
    if not candidates:
        return {}
    demoted_cands = [c for c in candidates if getattr(c, "tier", None) == "demote"]
    if not demoted_cands:
        return {}

    smap = series_map or {}
    out: dict[str, str] = {}

    for cand in demoted_cands:
        label = f"{cand.id} {cand.name}".strip()
        cand_syms = {
            entry.partition(":")[0].strip().upper()
            for entry in _split_stock_entries(cand.stocks)
            if entry.partition(":")[0].strip()
        }
        cand_blob = f"{cand.name} {cand.stocks}"

        # 1) Direct members + overlapping ROTATION_THEMES baskets
        theme_members: set[str] = set(cand_syms)
        for theme_name, members in ROTATION_THEMES.items():
            mem_u = {m.upper() for m in members}
            if (cand.name and (cand.name in theme_name or theme_name in cand.name)) or bool(cand_syms & mem_u):
                theme_members.update(mem_u)

        # 2) Domain keyword / spec_category matches
        matched_cats: set[str] = set()
        matched_kws: set[str] = set()
        for kws, cats, domain_syms in _SECTOR_DOMAIN_SPECS:
            if any(k in cand_blob for k in kws) or bool(cand_syms & domain_syms):
                matched_cats.update(cats)
                matched_kws.update(kws)
                theme_members.update(domain_syms)

        for sym_u in theme_members:
            if sym_u and sym_u not in out:
                out[sym_u] = label

        for raw_sym, ser in smap.items():
            sym_u = raw_sym.upper()
            if sym_u in out:
                continue
            spec_cat = getattr(ser.spec, "category", "")
            spec_name = getattr(ser.spec, "name", "") or SYMBOL_NAME_MAP.get(sym_u, "")
            if (spec_cat and spec_cat in matched_cats) or (matched_kws and any(k in spec_name for k in matched_kws)):
                out[sym_u] = label

    return out


def sanitize_peer_median_misattribution(text: str) -> str:
    """Normalize misleading '同业中位' phrasing to '较近5期中位' when reference is own historical snapshots."""
    if not text or "同业" not in text:
        return text
    out = _PEER_MEDIAN_PREFIXED_RE.sub("较近5期中位", text)
    out = _PEER_MEDIAN_BARE_RE.sub("较近5期中位", out)
    return out


def _is_own_history_valuation(valuation: SetupValuation) -> bool:
    note = valuation.note or ""
    return ("同一公司" in note) or ("历史快照中位数" in note) or ("自身" in note and "中位" in note)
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


def _is_pivot_reversal_setup(
    category: str,
    drawdown: float | None,
    quant_profile: SymbolQuantProfile | None,
) -> bool:
    """Return True when a shallow-drawdown (<25%) dip setup is a clean VCP/Spring pivot reversal."""
    if category != "dip" or quant_profile is None or quant_profile.ice_veto:
        return False
    if drawdown is not None and drawdown >= 25.0:
        return False
    if quant_profile.above_bbi is not True:
        return False
    bear_smc = (quant_profile.smc_structure or "").startswith("BEAR_")
    below_ma35 = quant_profile.zscore35 is not None and quant_profile.zscore35 < 0.0
    clean_spring = bool(quant_profile.liquidity_sweep_bull and not bear_smc and not below_ma35)
    return is_clean_pivot_base(quant_profile, drawdown) or clean_spring


def _resolve_category_label(
    category: str,
    drawdown: float | None,
    quant_profile: SymbolQuantProfile | None,
) -> str:
    if _is_pivot_reversal_setup(category, drawdown, quant_profile):
        return "支点反转"
    return _CATEGORY_LABELS[category]


def _split_stock_entries(stocks_str: str) -> list[str]:
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", stocks_str or "")
    out: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in cleaned:
        if ch in ("(", "（"):
            depth += 1
        elif ch in (")", "）") and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            if "".join(buf).strip():
                out.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if "".join(buf).strip():
        out.append("".join(buf).strip())
    return out


def _roster(mainline: MainlineItem) -> list[str]:
    pairs = (pair.partition(":")[0].strip().upper() for pair in _split_stock_entries(mainline.stocks) if ":" in pair)
    return list(dict.fromkeys((mainline.anchor_sym.upper(), *pairs)))


_US_TRADED_EQUITY_OVERRIDES = {"ASML"}
_CORE_MUST_CONSIDER: tuple[tuple[str, str], ...] = (
    ("TSM", "M1"),
    ("AVGO", "M1"),
    ("MU", "M1"),
    ("NVDA", "M1"),
    ("MRVL", "M1"),
    ("ASML", "M1"),
    ("AAPL", "M1"),
    ("LITE", "M1"),
    ("CRWD", "M2"),
    ("PANW", "M2"),
    ("NET", "M2"),
    ("VST", "M4"),
    ("CEG", "M4"),
    ("SNOW", "M4"),
    ("NBIS", "M4"),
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
    "MU": ("000660.KS", "SK海力士"),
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
    candidates: list[CandidateItem] | None = None,
) -> str:
    sym_u = symbol.upper()
    if sym_u in ownership:
        return ownership[sym_u]
    for ml in mainlines:
        if sym_u in _roster(ml):
            return ml.id
    # Explicit candidate-pool symbol absent from every mainline roster MUST remain standalone (never misbound by keyword)
    if candidates:
        for cand in candidates:
            for entry in _split_stock_entries(cand.stocks):
                if entry.partition(":")[0].strip().upper() == sym_u:
                    return "INDEPENDENT"

    # Domain-coherent keyword mapping: NEVER merge unrelated sectors (e.g., quantum!=cyber, staples!=rates, defense!=gold)
    kw_map: list[tuple[tuple[str, ...], bool]] = [
        (("量子",), spec_category == "equity_quantum" or sym_u in {"IONQ", "RGTI", "QBTS", "QUBT", "ARQQ"}),
        (("网安", "网络安全", "零信任"), spec_category == "equity_cyber" or sym_u in {"PANW", "CRWD", "FTNT", "NET", "ZS", "S"}),
        (("晶圆", "代工", "光刻", "半导体设备", "设备"), spec_category in {"equity_semi", "equity_eu_semi"} or sym_u in {"TSM", "ASML", "ASML.AS", "AMAT", "LRCX", "KLAC"}),
        (("光模块", "光通信", "高速互联", "CPO"), spec_category == "equity_optical" or sym_u in {"COHR", "LITE", "MRVL", "AAOI", "FN"}),
        (("存储", "HBM", "内存", "闪存", "硬盘"), spec_category == "equity_storage" or sym_u in {"MU", "WDC", "STX", "SNDK"}),
        (("算力", "芯片", "GPU", "ASIC", "半导体"), (spec_category == "equity_ai" and sym_u not in {"MU", "WDC", "STX", "SNDK", "TSM", "MRVL"}) or sym_u in {"SOXX", "SMH", "NVDA", "AVGO", "AMD", "ANET", "ARM", "QCOM"}),
        (("大型科技", "科技巨头", "硬件终端", "平台生态", "苹果"), spec_category == "equity_tech" or sym_u in {"AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA"}),
        (("软件", "云计算", "SaaS", "AI应用"), spec_category == "equity_software" or sym_u in {"SNOW", "CRM", "NOW", "DDOG", "PLTR", "ADBE", "ORCL", "APP"}),
        (("电力", "电网", "核电", "公用事业", "发电", "燃气轮机"), spec_category == "equity_power" or sym_u in {"XLU", "VST", "CEG", "GEV", "VRT", "OKLO", "SMR", "CCJ"}),
        (("新云", "云算力", "AI云", "算力云"), spec_category == "equity_cloud_power" or sym_u in {"NBIS", "CRWV", "IREN"}),
        (("消费", "必需消费", "零售"), sym_u in {"XLP", "WMT", "COST", "PG", "KO"}),
        (("医药", "生物医药", "创新药", "生科", "医疗"), spec_category == "equity_biotech" or sym_u in {"LLY", "IBB", "XBI", "MRNA", "UNH", "JNJ", "EW"}),
        (("利率", "美债", "长债", "地产", "住房", "建筑", "银行", "金融"), spec_category in {"equity_housing", "equity_financial"} or sym_u in {"TLT", "ITB", "XHB", "XLF", "KBE"}),
        (("黄金", "贵金属", "金矿", "稀土", "铜", "矿"), spec_category == "equity_materials" or sym_u in {"GLD", "GDX", "NEM", "SLV", "FCX", "MP"}),
        (("能源", "原油", "油气", "石油", "油价", "油股"), spec_category == "equity_energy" or sym_u in {"XLE", "XOP", "XOM", "CVX"}),
        (("军工", "国防", "防务", "航天", "航空"), spec_category in {"equity_defense", "equity_space_defense"} or sym_u in {"LMT", "RTX", "NOC", "GD", "ITA"}),
        (("加密", "比特币", "数字资产"), spec_category == "equity_crypto" or sym_u in {"COIN", "MSTR", "BTC-USD"}),
    ]

    sym_matched_kws = [kws for kws, matched in kw_map if matched]
    other_domain_kws = [kws for kws, matched in kw_map if not matched]

    def _violates_domain_boundary(ml_title: str) -> bool:
        if not sym_matched_kws:
            return False
        if any(any(k in ml_title for k in kws) for kws in sym_matched_kws):
            return False
        return any(any(k in ml_title for k in kws) for kws in other_domain_kws)

    # Match peer symbols ONLY when the mainline's primary anchor is a peer AND title respects domain boundaries.
    peer_syms: set[str] = set()
    for members in ROTATION_THEMES.values():
        if sym_u in members:
            peer_syms.update(m.upper() for m in members if m.upper() != sym_u)
    if peer_syms:
        for ml in mainlines:
            anchor_u = str(ml.anchor_sym or "").strip().upper()
            if anchor_u in peer_syms and not _violates_domain_boundary(ml.title):
                return ml.id

    for kws, matched in kw_map:
        if matched:
            for ml in mainlines:
                if any(k in ml.title for k in kws):
                    return ml.id
    # Never force-attach an unrelated stock to M1; mark as standalone independent setup
    return "INDEPENDENT"


def _is_sharp_drop_gated(series: SymbolSeries, quote: QuoteItem | None) -> bool:
    """Block sharp single-day plunging candles (e.g. -3.5%+ without strong bullish close) from A/B active buys."""
    if quote is None or quote.chg is None or not math.isfinite(quote.chg):
        return False
    r1 = float(quote.chg)
    if r1 > -3.5:
        return False
    if series.highs and series.lows and series.closes:
        hi = float(series.highs[-1])
        lo = float(series.lows[-1])
        px = float(quote.price) if (quote.price is not None and math.isfinite(quote.price)) else float(series.closes[-1])
        if hi > lo > 0:
            clv = (px - lo) / (hi - lo)
            if clv >= 0.35:
                return False
    return True


def _is_single_day_chase_gated(series: SymbolSeries, quote: QuoteItem | None) -> bool:
    """Block already-extended single-day surges (US equity >= +6.5%, ETF >= +4.0%) from A/B chase entries."""
    if quote is None or quote.chg is None or not math.isfinite(quote.chg):
        return False
    r1 = float(quote.chg)
    is_etf = "etf" in (series.spec.category or "").lower()
    cap = 4.0 if is_etf else 6.5
    return r1 >= cap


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
    sharp_drop: bool = False,
    single_day_chase: bool = False,
) -> tuple[str, str]:
    sym = series.spec.sym
    if is_cash_like_etf(sym, series.spec.category):
        return (
            "hedge",
            "超短债现金流动性压舱工具（1–3M T-Bills），承担零回撤储备与机会成本管理，不套用股票波段形态。",
        )
    if sym in {"SHY", "IEF", "IEI", "VGSH", "SCHO", "TIP", "BND"} or (
        is_bond_hedge_etf(sym, series.spec.category) and sym != "TLT"
    ):
        return (
            "hedge",
            "美债利率对冲工具（短/中久期国债 ETF），承担组合低波缓冲与避险防御，不归入股票右侧主升。",
        )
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
    if sharp_drop:
        return "watch", "当日单日急跌未止跌（触发防接刀硬门控），暂不归入强势领跑，等待放量企稳确认。"
    if single_day_chase:
        return "watch", "单日急涨偏离过大（触发防追高硬门控），严禁追高站岗，等待回踩均线或缩量换手确认。"
    if quant_profile and not ice_veto and quant_profile.above_bbi is True:
        clean_pivot = is_clean_pivot_base(quant_profile, drawdown)
        bear_smc = (quant_profile.smc_structure or "").startswith("BEAR_")
        heavy_supply = quant_profile.overhead_supply_pct is not None and quant_profile.overhead_supply_pct > 45.0
        weak_resid = quant_profile.resid_ir60 is not None and quant_profile.resid_ir60 < 0.60
        neg_resid = quant_profile.resid_ir60 is not None and quant_profile.resid_ir60 < 0.0
        below_ma35 = quant_profile.zscore35 is not None and quant_profile.zscore35 < 0.0
        slope_down = quant_profile.bbi_slope_up is False
        clean_shallow_spring = bool(
            quant_profile.liquidity_sweep_bull
            and not bear_smc
            and not below_ma35
            and (drawdown is None or drawdown < 25.0)
        )
        overheat_warn = (
            "；短线偏离偏高忌追涨，宜等均线回踩"
            if (quant_profile.fly_overheat or quant_profile.fly_cmf_div or quant_profile.fly_chase_wait)
            else ""
        )
        if (neg_resid and (clean_pivot or clean_shallow_spring)) or (clean_shallow_spring and weak_resid):
            pivot_signals: list[str] = []
            if quant_profile.liquidity_sweep_bull:
                pivot_signals.append("Spring 扫损收回")
            if quant_profile.vcp_squeeze:
                pivot_signals.append("VCP 波动收缩挤压")
            if quant_profile.pocket_pivot:
                pivot_signals.append("口袋支点放量")
            if quant_profile.clenow_r2 is not None and quant_profile.clenow_r2 >= 0.55 and (quant_profile.clenow_slope or 0) > 0:
                pivot_signals.append(f"趋势拟合 R²={quant_profile.clenow_r2:.2f}")
            sig_txt = "、".join(pivot_signals[:2]) if pivot_signals else "右侧支点企稳"
            if not clean_pivot and quant_profile.atr_pct is not None and quant_profile.atr_pct > 6.5:
                return "spec", f"站上 BBI（{sig_txt}），但日均波幅 ATR {quant_profile.atr_pct:.1f}% 极高，归入高波观察档控仓。"
            return "dip", f"浅幅回撤后站稳 BBI（{sig_txt}），属右侧支点反转标的{overheat_warn}。"

        if not neg_resid and (
            clean_pivot or (not bear_smc and not heavy_supply and not weak_resid and not below_ma35 and not slope_down)
        ):
            leader_signals: list[str] = []
            if quant_profile.vcp_squeeze:
                leader_signals.append("VCP 波动收缩挤压")
            if quant_profile.pocket_pivot:
                leader_signals.append("口袋支点放量")
            if quant_profile.resid_ir60 is not None and quant_profile.resid_ir60 >= 0.60:
                leader_signals.append(f"60日独立残差 IR {quant_profile.resid_ir60:+.1f}")
            if quant_profile.clenow_r2 is not None and quant_profile.clenow_r2 >= 0.55 and (quant_profile.clenow_slope or 0) > 0:
                leader_signals.append(f"趋势拟合 R²={quant_profile.clenow_r2:.2f}")
            short_hist_ok = quant_profile.resid_ir60 is None and r5 is not None and r20 is not None and r5 >= 1.0 and r20 >= 2.0
            if leader_signals or short_hist_ok:
                sig_txt = "、".join(leader_signals[:2]) if leader_signals else f"5日 {r5:+.1f}% / 20日 {r20:+.1f}%"
                if not clean_pivot and quant_profile.atr_pct is not None and quant_profile.atr_pct > 6.5:
                    return "spec", f"站上 BBI（{sig_txt}），但日均波幅 ATR {quant_profile.atr_pct:.1f}% 极高，归入高波观察档控仓。"
                return "leader", f"站稳 BBI 多头结构（{sig_txt}），属右侧强势领跑标的{overheat_warn}。"

        if getattr(quant_profile, "bottom_volume_ignition", False) and (drawdown is not None and drawdown >= 15.0):
            return (
                "dip",
                "底部放量突破站上 BBI（MACD(5,15,5) 动能修复、量比显著放大且 5D 相对大盘转强），属 ★美股底部强势放量 右侧启动观察标的。",
            )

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
    if is_cash_like_etf(series.spec.sym, series.spec.category):
        return (
            None,
            None,
            None,
            "现金流动性压舱",
            "超短债现金替代工具（1–3M T-Bills），不套用股票波段止盈/止损与盈亏比模型，仅承担零回撤流动性储备。",
        )
    if price is None or not math.isfinite(price) or price <= 0:
        return (
            None,
            None,
            None,
            "",
            "需有足够历史收盘价，才计算结构化收益风险比。",
        )
    recent_closes = [float(c) for c in recent_closes if c is not None and math.isfinite(c) and c > 0]
    if len(recent_closes) < 15:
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
        atr = (
            quant_profile.atr14
            if (quant_profile and quant_profile.atr14 and quant_profile.atr14 > 0)
            else price * 0.028
        )
        is_vetoed_or_avoid = (
            prelim_category == "avoid"
            or is_crypto_observation_only(series.spec.sym, series.spec.category)
            or bool(quant_profile and quant_profile.ice_veto)
        )
        raw_box_ratio = (upper_bound - price) / (price - lower_bound)

        # For actionable non-vetoed setups where 20d ceiling compresses R:R (<1.6) or 20d low is overly wide,
        # anchor stop to nearest causal institutional support (BBI/AVWAP/10d swing/ATR) and target to 60d/90d/52w recovery structure.
        min_safe_stop_span = max(price * 0.030, 1.35 * atr)
        if not is_vetoed_or_avoid and (
            raw_box_ratio < 1.65
            or (price - lower_bound) > price * 0.10
            or (price - lower_bound) < min_safe_stop_span
        ):
            # Phase 3 high-ATR leader adaptation: preserve >=1.0x ATR anti-whipsaw floor & reachable structural anchors,
            # and expand target cap proportionally with ATR% so high-beta leaders (MU/COHR/AVGO/LITE) are not R/R-squeezed.
            atr_pct = atr / price
            atr_mult = 1.75 if atr_pct >= 0.032 else 1.50
            max_stop_pct = 0.105 if atr_pct < 0.06 else min(0.15, max(0.105, 1.15 * atr_pct))
            atr_stop = price - max(price * 0.032, min(price * max_stop_pct, atr_mult * atr))
            min_struct_atr_mult = 1.05 if atr_pct >= 0.06 else (1.15 if atr_pct >= 0.048 else 1.35)
            max_tight_stop = min(price * 0.970, price - min_struct_atr_mult * atr)
            struct_floor = price * (1.0 - max_stop_pct)
            stop_cands: list[float] = []
            lo_10 = min(recent_closes[-10:])
            if struct_floor <= lo_10 <= max_tight_stop:
                stop_cands.append(lo_10)
            if quant_profile is not None:
                for sup in (quant_profile.bbi, quant_profile.avwap_low60, quant_profile.chandelier_22):
                    if sup is not None and struct_floor <= sup <= max_tight_stop:
                        stop_cands.append(sup)
            stop_cands.append(atr_stop)
            chosen_stop = round(max(stop_cands), precision)
            if chosen_stop >= price * 0.985:
                chosen_stop = round(price * 0.955, precision)

            risk_span = max(price - chosen_stop, price * 0.015)
            fin_60 = [float(c) for c in series.closes[-60:] if c is not None and math.isfinite(c) and c > 0]
            fin_90 = [float(c) for c in series.closes[-90:] if c is not None and math.isfinite(c) and c > 0]
            hi_60 = max(fin_60) if len(fin_60) >= 30 else upper_bound
            hi_90 = max(fin_90) if len(fin_90) >= 60 else hi_60
            fib50 = (
                price + 0.50 * (series.high_52w - price)
                if (series.high_52w and series.high_52w > price * 1.15 and prelim_category in ("leader", "dip"))
                else 0.0
            )
            poc_up = (
                quant_profile.poc_90d
                if (quant_profile and quant_profile.poc_90d and quant_profile.poc_90d > price * 1.07)
                else 0.0
            )
            is_short_swing_leader = prelim_category == "leader" and not (
                quant_profile and (quant_profile.vcp_squeeze or quant_profile.pocket_pivot)
            )
            atr_tgt = price + (max(2.20 * atr, risk_span * 1.95) if is_short_swing_leader else max(2.5 * atr, risk_span * 2.25))
            struct_cands = [v for v in (upper_bound, hi_60, hi_90, fib50, poc_up, atr_tgt) if v > price * 1.050]
            raw_tgt = min(struct_cands) if (is_short_swing_leader and struct_cands) else (max(struct_cands) if struct_cands else (price + risk_span * 2.25))
            if is_short_swing_leader:
                raw_tgt = max(raw_tgt, atr_tgt)
                leader_tgt_cap_mult = 1.18 if atr_pct < 0.05 else min(1.32, max(1.18, 1.0 + 3.2 * atr_pct))
                chosen_target = round(min(raw_tgt, price + max(2.50 * atr, risk_span * 2.65), price * leader_tgt_cap_mult), precision)
            else:
                swing_tgt_cap_mult = 1.25 if atr_pct < 0.06 else min(1.35, max(1.25, 1.0 + 3.2 * atr_pct))
                chosen_target = round(min(raw_tgt, price + risk_span * 4.20, price * swing_tgt_cap_mult), precision)
            if chosen_target <= price * 1.03:
                chosen_target = round(price + min(max(2.2 * atr, risk_span * 2.2), risk_span * 4.5), precision)

            if 0 < chosen_stop < price < chosen_target:
                struct_rr = round((chosen_target - price) / (price - chosen_stop), 2)
                if 0.8 <= struct_rr <= 10.0:
                    return (
                        chosen_stop,
                        chosen_target,
                        struct_rr,
                        "机构均线支撑×中期结构目标",
                        "止损锚定 BBI/AVWAP/ATR 最近结构支撑位，目标结合 60/90 日前高与 52 周回撤中枢测算。",
                    )

        if (price - lower_bound) < price * 0.015 or raw_box_ratio > 12.0:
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
            round(raw_box_ratio, 2),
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
    atr_pct_ext = atr / price

    # Case 2: Right-side breakout at or above prior 20d high -> anchor stop to Chandelier/BBI/AVWAP/ATR
    if price >= upper_bound:
        stop_candidates: list[float] = []
        bo_min_atr_mult = 1.05 if atr_pct_ext >= 0.06 else 1.35
        bo_max_stop_pct = 0.12 if atr_pct_ext < 0.06 else min(0.15, max(0.12, 1.20 * atr_pct_ext))
        max_breakout_stop = min(price * 0.970, price - bo_min_atr_mult * atr)
        bo_struct_floor = price * (1.0 - bo_max_stop_pct - 0.02)
        if quant_profile:
            for anchor_val in (quant_profile.chandelier_22, quant_profile.bbi, quant_profile.avwap_low60):
                if anchor_val is not None and bo_struct_floor <= anchor_val <= max_breakout_stop:
                    stop_candidates.append(anchor_val)
        atr_stop = price - max(price * 0.030, min(price * bo_max_stop_pct, 1.75 * atr))
        stop_candidates.append(atr_stop)
        chosen_stop = round(max(stop_candidates), precision)
        if chosen_stop > max_breakout_stop:
            chosen_stop = round(max_breakout_stop, precision)
        risk_span = price - chosen_stop
        bo_tgt_cap_mult = 1.25 if atr_pct_ext < 0.055 else min(1.35, max(1.25, 1.0 + 3.2 * atr_pct_ext))
        target_span = max(2.40 * atr, risk_span * 1.85)
        chosen_target = round(min(price + target_span, price * bo_tgt_cap_mult), precision)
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
        c3_max_stop_pct = 0.12 if atr_pct_ext < 0.06 else min(0.15, max(0.12, 1.15 * atr_pct_ext))
        chosen_stop = round(max(0.01, price - max(price * 0.035, min(price * c3_max_stop_pct, 1.6 * atr))), precision)
        risk_span = price - chosen_stop
        poc_ref = quant_profile.poc_90d if (quant_profile and quant_profile.poc_90d and quant_profile.poc_90d > price * 1.03) else upper_bound
        atr_target_floor = min(price + max(2.20 * atr, risk_span * 1.65), price * 1.35)
        chosen_target = round(max(price * 1.06, poc_ref, atr_target_floor), precision)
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
    drawdown_52w_pct: float | None = None,
) -> str:
    if quant_profile and quant_profile.ice_veto:
        return "ice_veto_guard"
    if quant_profile and quant_profile.liquidity_sweep_bull:
        return "spring_reversal"
    if is_clean_pivot_base(quant_profile, drawdown_52w_pct):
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
    drawdown_52w_pct: float | None = None,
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
    # Shared Phase 4 Hard Cap: deep 52w drawdown (>40%) caps Trend Alpha at <= 15/25
    if drawdown_52w_pct is not None and drawdown_52w_pct > 40.0 and p2_trend > 15:
        p2_trend = 15

    # Pillar 3: Volume-Price Gate & Institutional Pivot Patterns (0..20)
    v_pts = 0
    if quant_profile is not None and not quant_profile.ice_veto:
        v_pts += 9 if (quant_profile.vol_ratio is not None and quant_profile.vol_ratio >= 1.05) else 7
        if quant_profile.liquidity_sweep_bull:
            v_pts += 5
        clean_piv_p3 = is_clean_pivot_base(quant_profile, drawdown_52w_pct)
        if quant_profile.vcp_squeeze and clean_piv_p3:
            v_pts += 4
        if quant_profile.pocket_pivot and clean_piv_p3:
            v_pts += 4
        if getattr(quant_profile, "bottom_volume_ignition", False):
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
            if disc >= 35.0 and pe <= 35.0:
                val_pts = 13
            elif disc >= 25.0:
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
        if q_grade == "A" and valuation.roe_pct is not None and valuation.roe_pct <= 0.0:
            q_grade = "B"
        qual_pts = {"A": 10, "B": 7, "C": 3, "D": 0}.get(q_grade or "", 5)
        p4_val = max(0, min(20, val_pts + qual_pts))
        # Shared Phase 4 Hard Caps: negative ROE <= 8/20; extreme PE (>150x) or >200% premium <= 9/20
        if valuation.roe_pct is not None and valuation.roe_pct <= 0.0:
            p4_val = min(p4_val, 8)
        if (pe is not None and pe > 150.0) or (disc is not None and disc < -200.0):
            p4_val = min(p4_val, 9)

    # Pillar 5: Net Reward/Risk & Volume-Profile Supply Structure (0..20)
    rr_pts = 1
    if net_rr is not None:
        if net_rr >= 3.0:
            rr_pts = 15
        elif net_rr >= 2.2:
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

    pb_key = _playbook_key_for_setup(category, quant_profile, drawdown_52w_pct=drawdown_52w_pct)
    evo_adj = (
        0
        if is_cash_like_etf(series.spec.sym, series.spec.category)
        else max(-8, min(8, int((calibration_map or {}).get(pb_key, 0))))
    )

    raw_total = p1_macro + p2_trend + p3_vol + p4_val + p5_rr + evo_adj
    raw_clamped = max(0, min(100, raw_total))
    hard_blocks = bool(quant_profile and any(f != "CRYPTO_OBSERVE_ONLY" for f in quant_profile.blacklist_flags))
    cap_reasons: list[str] = []

    # Hard Real-Money Trust Gates (一票否决硬门控)
    if (quant_profile and quant_profile.ice_veto) or category == "avoid" or is_crypto or hard_blocks:
        final_score = max(8, min(39, raw_total))
        tier: Literal["A", "B", "C", "D"] = "D"
        if final_score < raw_clamped:
            if quant_profile and quant_profile.ice_veto:
                cap_reasons.append("量价冰点否决封顶(≤39)")
            if is_crypto:
                cap_reasons.append("加密高波仅观测封顶(≤39)")
            if hard_blocks:
                cap_reasons.append("流动性/黑名单硬门控封顶(≤39)")
            if category == "avoid" and not cap_reasons:
                cap_reasons.append("风险警示/规避分类封顶(≤39)")
    elif not risk_guide_eligible or (net_rr is not None and net_rr < 1.0):
        final_score = max(35, min(58, raw_total))
        tier = "C"
        if final_score < raw_clamped:
            if net_rr is not None and net_rr < 1.0:
                cap_reasons.append("盈亏比<1.0封顶(≤58)")
            elif not risk_guide_eligible:
                cap_reasons.append("风控仓位资格未达标封顶(≤58)")
    elif category == "leader" and quant_profile and quant_profile.fly_chase_wait:
        final_score = max(45, min(60, raw_total))
        tier = "C"
        if final_score < raw_clamped:
            cap_reasons.append("右侧追高等待回踩封顶(≤60)")
    elif quant_profile and (quant_profile.fly_overheat or quant_profile.fly_cmf_div):
        final_score = max(50, min(68, raw_total))
        tier = "B" if final_score >= 62 else "C"
        if final_score < raw_clamped:
            if quant_profile.fly_overheat and quant_profile.fly_cmf_div:
                cap_reasons.append("放飞线过热/量价背离封顶(≤68)")
            elif quant_profile.fly_overheat:
                cap_reasons.append("放飞线过热等待回踩封顶(≤68)")
            else:
                cap_reasons.append("放飞线资金背离封顶(≤68)")
    else:
        final_score = max(20, min(96, raw_total))
        if final_score < raw_clamped:
            cap_reasons.append("信任分上限封顶(≤96)")
        if final_score >= 75 and (net_rr is None or net_rr >= 1.35):
            tier = "A"
        elif final_score >= 62:
            tier = "B"
        elif final_score >= 42:
            tier = "C"
        else:
            tier = "D"

    pillars = ConvictionPillars(
        macro_regime=p1_macro,
        trend_alpha=p2_trend,
        volume_pattern=p3_vol,
        valuation_quality=p4_val,
        rr_structure=p5_rr,
        evolution_adj=evo_adj,
        raw_conviction_score=raw_clamped,
        cap_reasons=cap_reasons,
    )

    tier_label = _CONVICTION_TIER_LABELS[tier]
    if tier == "A" and quant_profile and (
        quant_profile.signal_action == "WAIT_PULLBACK" or quant_profile.fly_chase_wait
    ):
        tier_label = "A级 · 优质标的等回踩"
    return final_score, tier, tier_label, pillars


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
    drawdown_52w_pct: float | None = None,
    mainline_accel: float | None = None,
    ref_price: float | None = None,
) -> tuple[str, str]:
    """Generate concrete per-card entry zone and 3-step operating rule."""
    if price is None or not math.isfinite(price) or price <= 0:
        return "等待有效报价", "暂无近期有效报价，等待行情恢复后再评估。"
    if stop is not None and (not math.isfinite(stop) or stop <= 0):
        stop = None
    if target is not None and (not math.isfinite(target) or target <= 0):
        target = None

    if is_cash_like_etf(sym, spec_category):
        return (
            "现金驻留 · 流动性压舱",
            "超短债现金替代工具（1–3M T-Bills），仅作未配置资金的流动性压舱与息差管理，不设股票波段止盈止损。",
        )

    prec = 4 if price < 10 else 2
    fmt_p = lambda v: f"${v:.{prec}f}"

    def _with_breakout_sync(ez: str, plan_txt: str) -> str:
        eff_px = ref_price if (ref_price is not None and math.isfinite(ref_price) and ref_price > 0) else price
        if (
            mainline_accel is not None
            and math.isfinite(mainline_accel)
            and mainline_accel > 0
            and eff_px is not None
            and (ez.startswith("忌追高") or ez.startswith("耐心等待"))
            and (mainline_accel * 0.965 <= eff_px <= mainline_accel * 1.005)
        ):
            clause = f"（若常规盘量比≥1.2x放量站稳 ${mainline_accel:.2f} 可右侧小仓跟进）"
            if clause not in plan_txt:
                return f"{plan_txt}{clause}"
        return plan_txt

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
        if quant_profile is not None and quant_profile.above_bbi is True:
            if net_rr is not None and net_rr < 1.0:
                return (
                    "禁手回避 · 盈亏比/估值逆风",
                    f"现价位于关键均线{bbi_ref}上方，但扣费净盈亏比仅 {net_rr:.2f}:1 且触发风控逆风（{veto_txt}）；须待回踩改善盈亏比（净R/R≥1.2）且估值/量能确认后再重评。",
                )
            return (
                "禁手回避 · 风控逆风未解除",
                f"现价虽位于关键均线{bbi_ref}上方，但触发风控/估值逆风（{veto_txt}）；须待逆风因子解除且量能与盈亏比改善后再重评。",
            )
        return (
            "禁手回避 · 严禁左侧接刀",
            f"触发风控否决（{veto_txt}）；须待缩量止跌并放量收复关键均线{bbi_ref}后再重评。",
        )

    if tier == "C" or stop is None or target is None:
        if quant_profile is not None and quant_profile.above_bbi is False and quant_profile.bbi:
            bbi_str = f"BBI {fmt_p(quant_profile.bbi)}"
            return (
                f"均线下观望 · 待放量收复 {bbi_str}",
                f"现价位于 {bbi_str} 下方，暂不左侧提前博弈；须待放量收复并站稳 {bbi_str}（量比≥1.15x）后再评估。",
            )
        anchor_refs: list[str] = []
        if quant_profile and quant_profile.bbi:
            if stop is None or quant_profile.bbi > stop * 1.005:
                anchor_refs.append(f"BBI {fmt_p(quant_profile.bbi)}")
        if quant_profile and quant_profile.avwap_low60:
            if stop is None or quant_profile.avwap_low60 > stop * 1.005:
                anchor_refs.append(f"AVWAP {fmt_p(quant_profile.avwap_low60)}")
        if anchor_refs:
            ref_str = " / ".join(anchor_refs)
        elif stop is not None:
            ref_str = f"防守位 {fmt_p(stop)} 上方关键支撑"
        else:
            ref_str = "近20日关键中枢"
        if quant_profile and (quant_profile.fly_overheat or quant_profile.fly_cmf_div or quant_profile.fly_chase_wait):
            ez_c = f"忌追高 · 待回踩 {ref_str}"
            plan_c = f"短线偏离偏高忌追涨；须待缩量回踩 {ref_str} 企稳确认后再评估。"
            return ez_c, _with_breakout_sync(ez_c, plan_c)
        ez_w = f"耐心等待 · 盯 {ref_str}"
        plan_w = f"待回踩 {ref_str} 缩量企稳，或放量突破（量比≥1.15x）再关注。"
        return ez_w, _with_breakout_sync(ez_w, plan_w)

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
        if price * 0.998 > stop * 1.002:
            z_hi = min(z_hi, price * 0.998)
            z_lo = min(z_lo, z_hi)
        entry_zone = f"忌追高 · 等回踩 {fmt_p(z_lo)}–{fmt_p(z_hi)}"
    elif (category == "leader" or _is_pivot_reversal_setup(category, drawdown_52w_pct, quant_profile)) and is_clean_pivot_base(quant_profile, drawdown_52w_pct):
        entry_zone = f"右侧支点 {fmt_p(max(stop * 1.005, price * 0.99))}–{fmt_p(price * 1.015)}（勿追高超2%）"
    elif support_anchors:
        sup = max(stop * 1.005, max(support_anchors))
        z_lo, z_hi = min(sup, price), max(sup, price)
        zone_prefix = "企稳承接" if sup > price else "回踩承接"
        entry_zone = f"{zone_prefix} {fmt_p(z_lo)}–{fmt_p(z_hi)}"
    else:
        z_lo = min(price * 0.995, max(stop * 1.01, price * 0.985))
        entry_zone = f"试错区间 {fmt_p(z_lo)}–{fmt_p(price)}"

    chand_clause = (
        f"，右侧以 22日吊灯 {fmt_p(quant_profile.chandelier_22)} 移动护利"
        if (quant_profile and quant_profile.chandelier_22 and stop < quant_profile.chandelier_22 < target)
        else ""
    )
    plan = _with_breakout_sync(entry_zone, f"{entry_zone}；有效跌破止损位无条件离场{chand_clause}。")
    return entry_zone, plan


_EXT_HOURS_CHG_CLAIM_RE = re.compile(
    r"(?:23H)?(?:盘前|盘后|夜盘|扩展盘)"
    r"(?:[^，,。；;\n%]{0,18}?)"
    r"(?:(大涨|暴涨|飙升|拉升|反弹|上涨|走高|涨|大跌|暴跌|重挫|跳水|下挫|下跌|回落|走弱|跌)\s*([+\-])?|([+\-]))"
    r"\s*(\d+(?:\.\d+)?)\s*%",
    flags=re.IGNORECASE,
)
_EXT_NEG_VERBS = frozenset({"大跌", "暴跌", "重挫", "跳水", "下挫", "下跌", "回落", "走弱", "跌"})
_HOLD_PRICE_CLAIM_RE = re.compile(
    r"(?:守住?|站稳)\s*(?:(?:BBI|POC|AVWAP\d*|支撑位?|防守位?|关键位?)\s*)?\$\s*(\d+(?:\.\d+)?)",
    flags=re.IGNORECASE,
)
_HOLD_CONDITIONAL_PREFIX_RE = re.compile(
    r"(?:待|需|须|若|如果|除非|等待|收复并?|重新|未能|未|难以?|不能|无法|只要|能否)\s*$"
)


def _validate_setup_llm_copy_against_valuation(
    text: str,
    valuation: SetupValuation | None,
    *,
    is_equity: bool = True,
    ret_1d_pct: float | None = None,
    above_bbi: bool | None = None,
    last_price: float | None = None,
    ah_price: float | None = None,
    ah_chg: float | None = None,
) -> tuple[bool, str]:
    """Reject LLM setup copy (valuation_tag / catalyst_thesis) that fabricates P/E, inverts discount, 1D/AH move, price level, or BBI."""
    s = (text or "").strip()
    if not s:
        return True, ""
    pe = valuation.forward_pe if valuation is not None else None
    disc = valuation.forward_pe_discount_pct if valuation is not None else None

    # 0) Live 1D price action, extended-hours %, explicit hold levels, & BBI factual consistency checks
    if ret_1d_pct is not None and math.isfinite(ret_1d_pct) and ret_1d_pct <= -2.0:
        if re.search(r"逆市扛|逆势扛|逆市抗跌|逆势抗跌|逆市领跑|逆势领跑|逆市走强|逆势走强|强势领涨|逆市", s):
            return False, f"price_direction_inverted(1d={ret_1d_pct:+.1f}%)"

    eff_ah_chg: float | None = None
    if ah_chg is not None and math.isfinite(ah_chg):
        eff_ah_chg = float(ah_chg)
    elif (
        ah_price is not None
        and last_price is not None
        and math.isfinite(ah_price)
        and math.isfinite(last_price)
        and ah_price > 0
        and last_price > 0
    ):
        eff_ah_chg = ((float(ah_price) / float(last_price)) - 1.0) * 100.0
    if eff_ah_chg is not None:
        for m_ext in _EXT_HOURS_CHG_CLAIM_RE.finditer(s):
            dir_verb = m_ext.group(1) or ""
            sign_tok = m_ext.group(2) or m_ext.group(3) or ""
            try:
                mag = float(m_ext.group(4))
            except ValueError:
                continue
            claimed_ext = -mag if (sign_tok == "-" or (not sign_tok and dir_verb in _EXT_NEG_VERBS)) else mag
            if abs(claimed_ext - eff_ah_chg) > 0.35:
                return False, f"ext_chg_mismatch(claimed={claimed_ext:+.2f}%,actual={eff_ah_chg:+.2f}%)"

    eff_live_px: float | None = (
        float(ah_price)
        if (ah_price is not None and math.isfinite(ah_price) and ah_price > 0)
        else (
            float(last_price)
            if (last_price is not None and math.isfinite(last_price) and last_price > 0)
            else None
        )
    )
    if eff_live_px is not None:
        for m_hold in _HOLD_PRICE_CLAIM_RE.finditer(s):
            prefix_ctx = s[max(0, m_hold.start() - 10) : m_hold.start()]
            if _HOLD_CONDITIONAL_PREFIX_RE.search(prefix_ctx):
                continue
            try:
                claimed_lvl = float(m_hold.group(1))
            except ValueError:
                continue
            if claimed_lvl > 0 and eff_live_px < claimed_lvl - 1e-6:
                return False, f"hold_level_breached(claimed=${claimed_lvl:.2f},live=${eff_live_px:.2f})"
    if above_bbi is True and re.search(r"BBI\s*下方|跌破\s*BBI|失守\s*BBI|位于\s*BBI\s*之下|放量收复关键均线", s, flags=re.IGNORECASE):
        return False, "bbi_position_inverted(actual=above)"
    if above_bbi is False and re.search(
        r"BBI\s*上方|站稳\s*(?:[\d.]+\s*)?BBI|站上\s*(?:[\d.]+\s*)?BBI|位于\s*BBI\s*之上|守(?:住|稳)?\s*(?:[\d.]+\s*)?BBI",
        s,
        flags=re.IGNORECASE,
    ):
        return False, "bbi_position_inverted(actual=below)"

    # 1) Direction / historical discount grounding check (zero-tolerance: ANY disc < 0.0 bans 低估/折价/安全垫)
    discount_terms = ("折价", "低估安全垫", "低估价值", "低估", "估值安全垫", "深度低估", "估值折价", "便宜")
    premium_terms = ("较中位溢价", "较历史溢价", "估值溢价")
    stripped_neg = re.sub(
        r"(?:并?非|未|无|不|并不|没有|不是)\s*(?:明显|显著|深度|严重|相对|估值)?\s*(?:估值)?(?:折价|低估安全垫|低估价值腿?|低估|安全垫|偏低|便宜)",
        "",
        s,
    )
    if disc is None:
        # Without historical forward-P/E discount reference, disallow fabricated historical discount/premium claims
        if any(k in s for k in ("较中位折价", "较历史折价", "历史折价", "估值折价", *premium_terms)):
            return False, "fabricated_historical_discount_when_missing"
    elif disc < 0.0:
        if any(k in stripped_neg for k in discount_terms):
            return False, f"valuation_direction_inverted(disc={disc:+.1f}%)"
    elif disc >= 12.0:
        if any(k in s for k in premium_terms):
            return False, f"valuation_direction_inverted(disc={disc:+.1f}%)"

    # 1b) Epistemic guard: reject unobservable capital extraction & unconfirmed M&A pricing claims
    if re.search(r"从\s*[A-Za-z0-9\u4e00-\u9fa5]{1,12}\s*(?:[\d.]+倍)?\s*抽血(?:后)?\s*往|资金从\s*[A-Za-z0-9\u4e00-\u9fa5]{1,12}\s*抽血", s):
        return False, "unobservable_capital_extraction_claim"
    if re.search(r"产业资本给的报价|并购封顶价|确定收购对价", s):
        return False, "unconfirmed_ma_pricing_claim"

    # 2) Numeric P/E grounding check: any explicit 'XX.Xx PE / PE=XX.X / 远期PE / 预期PE' claim must match measured forward_pe within ±25%
    pe_matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*(?:x|X|倍)\s*(?:预期\s*P/?E|远期\s*P/?E|动态\s*P/?E|前瞻\s*P/?E|P/?E|市盈率)",
        s,
        flags=re.IGNORECASE,
    )
    pe_matches += re.findall(
        r"(?:预期\s*P/?E|远期\s*P/?E|动态\s*P/?E|前瞻\s*P/?E|P/?E|市盈率)\s*(?:约|为|仅|达|:|：|=|≈|~)?\s*(\d+(?:\.\d+)?)\s*(?:x|X|倍)?",
        s,
        flags=re.IGNORECASE,
    )
    if pe_matches:
        if not is_equity or pe is None or pe <= 0:
            return False, "fabricated_pe_when_missing"
        for raw_m in pe_matches:
            try:
                claimed = float(raw_m)
            except ValueError:
                continue
            if claimed <= 0:
                continue
            rel_err = abs(claimed - pe) / max(pe, 1.0)
            if rel_err > 0.25 and abs(claimed - pe) > 2.0:
                return False, f"pe_mismatch(claimed={claimed:.1f}x,actual={pe:.1f}x)"
    return True, ""


def _build_valuation_tag_and_score(
    series: SymbolSeries,
    valuation: SetupValuation,
    drawdown: float | None,
    category: str,
    quant_profile: SymbolQuantProfile | None,
    ah_chg: float | None,
    tnx_yield: float | None,
    llm_val_tag: str = "",
    ah_session: str | None = None,
    pe_jump_anomaly: bool = False,
) -> tuple[str, int]:
    """Build grounded institutional valuation tag + 0-96 valuation/quality cushion score."""
    sym = series.spec.sym
    is_crypto = is_crypto_observation_only(sym, series.spec.category)
    is_bond_etf = is_bond_hedge_etf(sym, series.spec.category)
    is_equity = series.spec.category.startswith("equity_") and not is_crypto and not is_bond_etf
    pe = valuation.forward_pe
    disc = valuation.forward_pe_discount_pct
    q_grade = valuation.quality_grade
    roe = valuation.roe_pct
    rev = valuation.rev_yoy_pct
    ice_veto = bool(quant_profile and quant_profile.ice_veto)
    own_hist = _is_own_history_valuation(valuation)
    jump_flagged = bool(pe_jump_anomaly or ("口径波动" in (valuation.note or "")))

    # Gate LLM valuation_tag BEFORE all early-return branches (AH crash, crypto, avoid, ETFs, equities)
    safe_llm_val_tag = (llm_val_tag or "").strip()
    if safe_llm_val_tag:
        if own_hist:
            safe_llm_val_tag = sanitize_peer_median_misattribution(safe_llm_val_tag)
        if jump_flagged and _PE_OR_DISCOUNT_TAG_RE.search(safe_llm_val_tag):
            safe_llm_val_tag = ""
        else:
            ok_tag, _ = _validate_setup_llm_copy_against_valuation(
                safe_llm_val_tag, valuation, is_equity=is_equity
            )
            if not ok_tag:
                safe_llm_val_tag = ""

    if ah_chg is not None and ah_chg <= -5.5 and ah_session in ("AFTER_HOURS", "PRE_MARKET"):
        pe_bit = f"{pe:.1f}x 远期PE · " if (pe and not jump_flagged) else ""
        sess_cn = "盘前" if ah_session == "PRE_MARKET" else "盘后"
        return f"财报/{sess_cn}破位警示 ({pe_bit}{sess_cn}跌{abs(ah_chg):.1f}%)", 28
    if ah_chg is not None and ah_chg <= -6.0 and ah_session == "NIGHT_SESSION":
        pe_bit = f"{pe:.1f}x 远期PE · " if (pe and not jump_flagged) else ""
        return f"23H夜盘重挫警示 ({pe_bit}夜盘跌{abs(ah_chg):.1f}% · 待盘前量能确认)", 30

    if is_cash_like_etf(sym, series.spec.category):
        return "现金流动性压舱锚 (超短债 T-Bills · 无波段盈亏比)", 75

    if is_crypto:
        return safe_llm_val_tag or "加密高波观察锚 (美元流动性映射 · 不配股票仓位)", 26

    if category == "avoid" or ice_veto:
        if sym in {"ITB", "XHB", "DHI"} and tnx_yield is not None and tnx_yield >= 4.5:
            return f"高利率周期陷阱 (10Y美债{tnx_yield:.2f}%锁死需求)", 31
        reason = quant_profile.ice_veto_reasons[0] if (quant_profile and quant_profile.ice_veto_reasons) else "量价结构走弱"
        return f"风险回避警示 ({reason})", 32

    if not is_equity:
        score = 78 if category == "hedge" else 72
        if sym == "XLE":
            return safe_llm_val_tag or "抗通胀现金流对冲 (能源大宗配置锚 · 低估值高分红)", 79
        if sym == "XLU":
            return safe_llm_val_tag or "北美电力公用底仓 (数据中心用电防御锚)", 77
        if sym == "TLT":
            return safe_llm_val_tag or "长久期利率对冲锚 (20Y+美债波动工具)", 70
        if sym == "SHY":
            return safe_llm_val_tag or "短久期美债避险锚 (1-3Y美债 ETF · 低波现金替代)", 75
        if sym == "IEF":
            return safe_llm_val_tag or "中久期美债对冲锚 (7-10Y美债 ETF · 利率波动缓冲)", 73
        return safe_llm_val_tag or f"行业趋势配置工具 ({series.spec.name})", score

    score = 68
    if pe is not None:
        if 3.0 <= pe <= 16.0:
            score = 80 if jump_flagged else 86
        elif pe <= 24.0:
            score = 82
        elif pe <= 35.0:
            score = 76
        elif pe <= 55.0:
            score = 68
        else:
            score = 60
    if disc is not None:
        if disc >= 30.0 and not jump_flagged:
            score += 6
        elif disc >= 15.0 and not jump_flagged:
            score += 4
        elif disc < -15.0:
            score -= 6
    if q_grade == "A":
        score += 5
    elif q_grade == "B":
        score += 2
    elif q_grade == "C":
        score -= 3
    elif q_grade == "D":
        score -= 9
    if rev is not None and rev >= 25.0:
        score += 3
    score = max(35, min(82 if jump_flagged else 95, score))

    if safe_llm_val_tag and not jump_flagged:
        return safe_llm_val_tag, score

    bits: list[str] = []
    if pe is not None:
        bits.append(f"{pe:.1f}x 远期PE")
    if jump_flagged:
        bits.append("快照口径波动待核")
    elif disc is not None and abs(disc) >= 8.0:
        mid_lbl = "较近5期中位" if own_hist else "较中位"
        bits.append(f"{mid_lbl}{'折价' if disc > 0 else '溢价'}{abs(disc):.0f}%")
    if q_grade in ("A", "B"):
        bits.append(f"SEC质量{q_grade}级")
    elif rev is not None and rev >= 20.0:
        bits.append(f"营收同比+{rev:.0f}%")
    elif roe is not None and roe >= 15.0:
        bits.append(f"ROE {roe:.0f}%")
    elif drawdown is not None and drawdown >= 25.0:
        bits.append(f"距高点-{drawdown:.0f}%")

    if jump_flagged:
        head = "估值口径波动待核"
    elif pe is not None and pe <= 18.0 and disc is not None and disc >= 15.0:
        head = "深度低估安全垫"
    elif pe is not None and pe <= 26.0 and (disc is None or disc >= 0.0):
        head = "低估安全垫"
    elif disc is not None and disc <= -8.0:
        head = "高景气成长溢价" if (rev is not None and rev >= 25.0) else "估值中枢偏上"
    elif disc is not None and disc < 0.0:
        head = "接近历史中位"
    elif rev is not None and rev >= 25.0:
        head = "高景气成长溢价"
    else:
        head = "合理估值区间"
    detail = " / ".join(bits[:2]) if bits else series.spec.name
    return f"{head} ({detail})", score


def _validate_extended_quote_for_session(
    q: Any,
    market: MarketSnapshot,
    market_date: date,
) -> tuple[float | None, float | None, Literal["NIGHT_SESSION", "PRE_MARKET", "AFTER_HOURS"] | None, str | None, str | None, str | None]:
    """Validate extended-hours quote against current market session & trading date (M6).

    Strictly isolates NIGHT_SESSION, PRE_MARKET, and AFTER_HOURS so stale prints from a prior
    session never trigger cross-session false alarms or overwrite live overnight/premarket prices.
    """
    if q is None or q.ahPrice is None or q.ahPrice <= 0:
        return None, None, None, None, None, None

    mkt_session = market.live.marketSession
    if mkt_session == "INTRADAY":
        return None, None, None, None, None, None

    ah_session: Literal["NIGHT_SESSION", "PRE_MARKET", "AFTER_HOURS"] | None = getattr(q, "ahSession", None)
    ah_ts: str | None = getattr(q, "ahTsUtc", None)
    ah_trade_date: str | None = getattr(q, "ahTradeDate", None)
    ah_source: str | None = getattr(q, "ahSource", None) or getattr(q, "source", None)

    # Parse ahTsUtc once for both fallback inference and cross-session timestamp sanity checks
    dt_ext: Any = None
    et_ext: Any = None
    if ah_ts:
        try:
            from datetime import datetime, timezone

            dt_ext = datetime.fromisoformat(ah_ts.replace("Z", "+00:00"))
            if dt_ext.tzinfo is None:
                dt_ext = dt_ext.replace(tzinfo=timezone.utc)
            et_ext = dt_ext.astimezone(TZ_ET)
            if ah_session is None:
                if is_23h_trading_active(dt_ext) and (et_ext.hour >= 21 or et_ext.hour < 4):
                    ah_session = "NIGHT_SESSION"
                elif 4 <= et_ext.hour < 9 or (et_ext.hour == 9 and et_ext.minute < 30):
                    ah_session = "PRE_MARKET"
                elif et_ext.hour >= 16:
                    ah_session = "AFTER_HOURS"
            if ah_trade_date is None:
                ah_trade_date = (
                    get_us_trade_date(dt_ext).isoformat()
                    if ah_session == "NIGHT_SESSION"
                    else et_ext.date().isoformat()
                )
        except ValueError:
            dt_ext = None
            et_ext = None

    if ah_session is None:
        # Backward compatibility for minimal fixtures in OFF_HOURS/AFTER_HOURS lacking ahSession & ahTsUtc
        if mkt_session in ("AFTER_HOURS", "OFF_HOURS", "HOLIDAY"):
            ah_session = "AFTER_HOURS"
        else:
            return None, None, None, None, None, None

    if mkt_session == "NIGHT_SESSION":
        if ah_session != "NIGHT_SESSION":
            return None, None, None, None, None, None
        expected_trade_date = get_us_trade_date(market.fetched_at_utc).isoformat()
        if ah_trade_date is not None and ah_trade_date != expected_trade_date:
            return None, None, None, None, None, None
        if dt_ext is not None and et_ext is not None:
            if not (et_ext.hour >= 21 or et_ext.hour < 4):
                return None, None, None, None, None, None
            if get_us_trade_date(dt_ext).isoformat() != expected_trade_date:
                return None, None, None, None, None, None
    elif mkt_session == "PRE_MARKET":
        if ah_session != "PRE_MARKET":
            return None, None, None, None, None, None
        if ah_trade_date is not None and ah_trade_date != market_date.isoformat():
            return None, None, None, None, None, None
        if et_ext is not None:
            if et_ext.date().isoformat() != market_date.isoformat():
                return None, None, None, None, None, None
            if not (time(4, 0) <= et_ext.time() < time(9, 30)):
                return None, None, None, None, None, None
    else:
        # AFTER_HOURS / OFF_HOURS / HOLIDAY: only accept AFTER_HOURS from a recent trading day
        if ah_session != "AFTER_HOURS":
            return None, None, None, None, None, None
        if ah_trade_date is not None and not _recent_market_date(ah_trade_date, market_date):
            return None, None, None, None, None, None

    return q.ahPrice, q.ahChg, ah_session, ah_ts, ah_trade_date, ah_source


_ENTRY_ZONE_RANGE_RE = re.compile(r"\$(\d+(?:\.\d+)?)\s*[–—\-~～]\s*\$?(\d+(?:\.\d+)?)")
_ENTRY_ZONE_PRICE_RE = re.compile(r"\$(\d+(?:\.\d+)?)")
_HINT_PE_RE = re.compile(
    r"(?:(\d+(?:\.\d+)?)\s*[xX倍]\s*(?:预期|远期|动态|前瞻)?\s*P/?E|(?:预期|远期|动态|前瞻)?\s*P/?E\s*[:：=约]?\s*(\d+(?:\.\d+)?)\s*[xX倍]?)",
    flags=re.IGNORECASE,
)
_HINT_DISC_RE = re.compile(r"较(?:历史)?中位\s*(折价|溢价)\s*(\d+(?:\.\d+)?)%")
_HINT_QUAL_RE = re.compile(r"(?:财报|SEC(?:\s*L1)?)\s*质量\s*([A-D])\s*级")
_ZERO_POS_CATALYST_RE = re.compile(r"本批不占仓位|不占仓位|暂不配置|零仓位|0%\s*观望|严禁左侧|暂勿介入|暂不建仓")
_STALE_LOW_RR_RE = re.compile(r"盈亏比\s*(\d+(?:\.\d+)?)\s*(?:偏低|不足)")


def classify_setup_execution_status(
    *,
    symbol: str,
    conviction_tier: str | None,
    category: str | None,
    ice_veto: bool = False,
    price: float | None,
    invalidation_price: float | None = None,
    buy_zone_low: float | None = None,
    buy_zone_high: float | None = None,
    fly_overheat: bool = False,
    fly_chase_wait: bool = False,
    eps: float = 1e-9,
) -> str:
    """Deterministic setup execution-zone state machine with 1e-9 floating-point tolerance."""
    if conviction_tier == "D" or category == "avoid" or ice_veto:
        return "VETO_AVOID"
    if (symbol or "").strip().upper() in CASH_LIKE_ETFS:
        return "CASH_PARK_ACTIVE"
    if price is not None and invalidation_price is not None and price <= invalidation_price + eps:
        return "STOP_BREACHED"
    if fly_overheat:
        return "ABOVE_ENTRY_ZONE_WAIT"
    if (
        price is not None
        and buy_zone_low is not None
        and buy_zone_high is not None
        and buy_zone_low - eps <= price <= buy_zone_high + eps
    ):
        return "IN_ENTRY_ZONE"
    if fly_chase_wait:
        return "ABOVE_ENTRY_ZONE_WAIT"
    if price is not None and buy_zone_high is not None and price > buy_zone_high + eps:
        return "ABOVE_ENTRY_ZONE_WAIT"
    if (
        price is not None
        and buy_zone_low is not None
        and (invalidation_price is None or price > invalidation_price + eps)
        and price < buy_zone_low - eps
    ):
        return "BELOW_BUY_ZONE_ABOVE_STOP"
    return "IN_ENTRY_ZONE"


def _parse_buy_zone_bounds(
    entry_zone: str,
    *,
    above_bbi: bool | None = None,
) -> tuple[float | None, float | None]:
    """Derive deterministic (buy_zone_low, buy_zone_high) from the rendered entry_zone string."""
    ez = (entry_zone or "").strip()
    if not ez:
        return None, None
    m_rng = _ENTRY_ZONE_RANGE_RE.search(ez)
    if m_rng:
        a, b = float(m_rng.group(1)), float(m_rng.group(2))
        return min(a, b), max(a, b)
    anchors = [float(x) for x in _ENTRY_ZONE_PRICE_RE.findall(ez)]
    if not anchors:
        return None, None
    if "待放量收复" in ez or above_bbi is False:
        return min(anchors), None
    return min(anchors), max(anchors)


def _backfill_valuation_from_hint(
    valuation: SetupValuation,
    hint: dict[str, Any] | None,
    *,
    is_equity: bool,
    sec_clause: str = "",
) -> SetupValuation:
    """Backfill equity forward_pe / discount / quality from cross-desk bridge hints when Yahoo stats are absent."""
    if not is_equity or not hint:
        return valuation

    def _pos_float(raw: Any) -> float | None:
        try:
            v = float(raw)
            return round(v, 2) if (math.isfinite(v) and v > 0) else None
        except (TypeError, ValueError):
            return None

    def _any_float(raw: Any) -> float | None:
        try:
            v = float(raw)
            return round(v, 2) if math.isfinite(v) else None
        except (TypeError, ValueError):
            return None

    q_grade = str(hint.get("quality_grade") or "").strip().upper() or None
    if q_grade not in ("A", "B", "C", "D"):
        q_grade = None
    tag_str = str(hint.get("valuation_tag") or "").strip()
    if q_grade is None and tag_str:
        m_q = _HINT_QUAL_RE.search(tag_str)
        if m_q:
            q_grade = m_q.group(1)
    hint_roe = _any_float(hint.get("roe_pct"))
    hint_fcf = _any_float(hint.get("fcf_to_assets_pct"))
    hint_rev = _any_float(hint.get("rev_yoy_pct"))

    # Even when local forward_pe already exists, still backfill missing quality_grade / ROE / FCF / Rev YoY
    if valuation.forward_pe is not None:
        q_upd: dict[str, Any] = {}
        if valuation.quality_grade is None and q_grade is not None:
            q_upd["quality_grade"] = q_grade
        if valuation.roe_pct is None and hint_roe is not None:
            q_upd["roe_pct"] = hint_roe
        if valuation.fcf_to_assets_pct is None and hint_fcf is not None:
            q_upd["fcf_to_assets_pct"] = hint_fcf
        if valuation.rev_yoy_pct is None and hint_rev is not None:
            q_upd["rev_yoy_pct"] = hint_rev
        return valuation.model_copy(update=q_upd) if q_upd else valuation

    pe = _pos_float(hint.get("forward_pe"))
    ref_pe = _pos_float(hint.get("reference_forward_pe"))
    disc = _any_float(hint.get("forward_pe_discount_pct"))

    if pe is None and tag_str:
        m_pe = _HINT_PE_RE.search(tag_str)
        if m_pe:
            pe = _pos_float(m_pe.group(1) or m_pe.group(2))
    if disc is None and tag_str:
        m_disc = _HINT_DISC_RE.search(tag_str)
        if m_disc:
            mag = _pos_float(m_disc.group(2))
            if mag is not None:
                disc = -mag if m_disc.group(1) == "溢价" else mag
    if ref_pe is None and pe is not None and disc is not None:
        denom = 1.0 - (disc / 100.0)
        if denom > 0.05:
            ref_pe = round(pe / denom, 2)

    if pe is None:
        q_upd_no_pe: dict[str, Any] = {}
        if valuation.quality_grade is None and q_grade is not None:
            q_upd_no_pe["quality_grade"] = q_grade
        if valuation.roe_pct is None and hint_roe is not None:
            q_upd_no_pe["roe_pct"] = hint_roe
        if valuation.fcf_to_assets_pct is None and hint_fcf is not None:
            q_upd_no_pe["fcf_to_assets_pct"] = hint_fcf
        if valuation.rev_yoy_pct is None and hint_rev is not None:
            q_upd_no_pe["rev_yoy_pct"] = hint_rev
        return valuation.model_copy(update=q_upd_no_pe) if q_upd_no_pe else valuation

    base_note = "跨台/本地估值映射回填（与卡片估值标签同源）。"
    return valuation.model_copy(
        update={
            "forward_pe": pe,
            "reference_forward_pe": ref_pe,
            "forward_pe_discount_pct": disc,
            "reference_observations": max(valuation.reference_observations, 1 if ref_pe is not None else 0),
            "quality_grade": valuation.quality_grade or q_grade,
            "roe_pct": valuation.roe_pct if valuation.roe_pct is not None else hint_roe,
            "fcf_to_assets_pct": (
                valuation.fcf_to_assets_pct if valuation.fcf_to_assets_pct is not None else hint_fcf
            ),
            "rev_yoy_pct": valuation.rev_yoy_pct if valuation.rev_yoy_pct is not None else hint_rev,
            "note": base_note + sec_clause,
        }
    )


def _setup(
    series: SymbolSeries,
    mainline_id: str,
    market: MarketSnapshot,
    *,
    mainline_title: str = "",
    macro_budget_pct: int = 100,
    mainline_score: int = 60,
    rrg_quadrant: str | None = None,
    sec_fundamentals: dict[str, dict[str, Any]] | None = None,
    calibration_map: dict[str, int] | None = None,
    force_avoid_reason: str = "",
    llm_hint: dict[str, Any] | None = None,
    mainline_accel: float | None = None,
    earnings_blindbox: tuple[str, str, str] | None = None,
    demoted_sector_label: str = "",
) -> ResearchSetup:
    sym = series.spec.sym
    market_date = market.fetched_at_utc.astimezone(TZ_ET).date()
    closes = _dates_and_closes(series, market_date)
    q = series.quote
    latest = max(closes, default="")
    has_price = bool(q and q.price and _recent_market_date(latest, market_date))
    price = q.price if q and has_price else None
    if q and has_price:
        ah_price, ah_chg, ah_session, ah_ts_utc, ah_trade_date, ah_source = _validate_extended_quote_for_session(
            q, market, market_date
        )
    else:
        ah_price, ah_chg, ah_session, ah_ts_utc, ah_trade_date, ah_source = None, None, None, None, None, None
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
    jump_info = detect_forward_pe_jump_anomaly(fund_data, series, market_date)
    pe_jump_anomaly = jump_info.is_anomaly
    jump_note = jump_info.note
    if fund_data is not None:
        forward_pe = fund_data.forward_pe
        count = len(fund_data.historical_forward_pe)
        reference = jump_info.reference_pe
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
            note=base_note + jump_note + sec_clause,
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
            if series.spec.category.startswith("equity_") and not is_bond_hedge_etf(sym, series.spec.category)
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

    local_forward_pe = fund_data.forward_pe if (fund_data is not None and fund_data.forward_pe is not None) else None
    is_equity_for_val = (
        series.spec.category.startswith("equity_")
        and not is_crypto_observation_only(sym, series.spec.category)
        and not is_bond_hedge_etf(sym, series.spec.category)
    )
    valuation = _backfill_valuation_from_hint(
        valuation,
        llm_hint,
        is_equity=is_equity_for_val,
        sec_clause=sec_clause,
    )
    forward_pe = valuation.forward_pe
    discount = valuation.forward_pe_discount_pct

    smap = getattr(market, "series_map", None) or {}
    bench_series = smap.get("SPY")
    quant_profile = (
        compute_symbol_quant_profile(series, now_utc=market.fetched_at_utc, bench_series=bench_series)
        if has_price
        else None
    )

    recent_closes = [closes[day] for day in sorted(closes)[:-1][-20:]]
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
    sharp_drop_gated = _is_sharp_drop_gated(series, q) if has_price else False
    single_day_chase_gated = _is_single_day_chase_gated(series, q) if has_price else False
    category, summary = _watch_category(
        series,
        drawdown,
        q.r5 if has_price else None,
        q.r20 if has_price else None,
        forward_pe=forward_pe,
        pe_discount_pct=None if pe_jump_anomaly else discount,
        reward_risk=prelim_ratio,
        tnx_yield=tnx_yield,
        quant_profile=quant_profile,
        sharp_drop=sharp_drop_gated,
        single_day_chase=single_day_chase_gated,
    )

    # Hard extended-hours crash gate: ONLY matching-session valid quotes can trigger session-accurate veto (M6)
    night_severe_drop = bool(ah_chg is not None and ah_chg <= -7.5 and ah_session == "NIGHT_SESSION")
    night_sharp_drop = bool(ah_chg is not None and ah_chg <= -4.0 and ah_session == "NIGHT_SESSION")
    if ah_chg is not None and ah_chg <= -5.5 and ah_session in ("AFTER_HOURS", "PRE_MARKET"):
        category = "avoid"
        ah_px_str = f"${ah_price:.2f}" if ah_price else ""
        sess_cn = "盘前" if ah_session == "PRE_MARKET" else "盘后"
        summary = f"{sess_cn}重挫 {ah_chg:+.2f}%{' 至 ' + ah_px_str if ah_px_str else ''}，基本面催化向下破位，严禁左侧抄底接飞刀。"
    elif night_severe_drop:
        category = "avoid"
        ah_px_str = f"${ah_price:.2f}" if ah_price else ""
        summary = (
            f"23H夜盘重挫 {ah_chg:+.2f}%{' 至 ' + ah_px_str if ah_px_str else ''}（夜盘流动性较常规盘偏薄但卖压剧烈），"
            "严禁左侧接刀，须待盘前与常规盘放量企稳再评估。"
        )
    elif force_avoid_reason:
        category = "avoid"
        summary = force_avoid_reason

    has_quality_val_cushion = (
        category != "avoid"
        and not pe_jump_anomaly
        and series.spec.category not in _HIGH_RISK_CATEGORIES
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

    ext_notes_map = getattr(market, "extended_notes", None) or {}
    ext_note_str = ext_notes_map.get(sym, "")

    live_stop_breach_alert = ""
    if has_price:
        cues: list[str] = []
        if quant_profile is not None and not quant_profile.ice_veto:
            if quant_profile.fly_overheat or quant_profile.fly_cmf_div:
                cues.append("放飞线过热忌追高")
        session_prints = _session_print_map(market)
        if ext_note_str and market.live.marketSession == "NIGHT_SESSION":
            cues.append(ext_note_str)
        elif sym in session_prints:
            sp_chg, sp_sess = session_prints[sym]
            stage = "夜盘" if sp_sess == "NIGHT_SESSION" else ("盘前" if sp_sess == "PRE_MARKET" else "盘中")
            cues.append(f"{stage} {sp_chg:+.2f}%")
        elif ext_note_str:
            cues.append(ext_note_str)
        elif ah_chg is not None and ah_session in ("NIGHT_SESSION", "PRE_MARKET", "AFTER_HOURS"):
            lbl = "夜盘实时" if ah_session == "NIGHT_SESSION" else ("盘前" if ah_session == "PRE_MARKET" else "盘后")
            cues.append(f"{lbl} {ah_chg:+.2f}%")
        peer = _OVERSEAS_PEER_MAP.get(sym)
        if peer and market.live.marketSession in ("NIGHT_SESSION", "PRE_MARKET", "OFF_HOURS", "HOLIDAY"):
            from src.config import is_same_local_exchange_day

            pq = market.get_quote(peer[0])
            if pq and pq.chg is not None and is_same_local_exchange_day(pq.tsUtc, market.fetched_at_utc, peer[0]):
                cues.append(f"{peer[1]} {pq.chg:+.2f}%")
        if ah_price is not None and low is not None and ah_price < low and ah_session in ("NIGHT_SESSION", "PRE_MARKET"):
            sess_cn = "23H夜盘" if ah_session == "NIGHT_SESSION" else "盘前"
            prec_a = 4 if ah_price < 10 else 2
            live_stop_breach_alert = (
                f"实时异动警示：{sess_cn}价 ${ah_price:.{prec_a}f}"
                + (f" ({ah_chg:+.2f}%)" if ah_chg is not None else "")
                + f" 已跌破参考防守位 ${low:.{prec_a}f}，暂勿追多，盯盘前/开盘能否收回。"
            )
            cues.append(f"⚠{sess_cn}跌破防守位${low:.{prec_a}f}")
        elif night_sharp_drop and not night_severe_drop and ah_price is not None:
            prec_a = 4 if ah_price < 10 else 2
            live_stop_breach_alert = (
                f"23H夜盘显著回撤至 ${ah_price:.{prec_a}f} ({ah_chg:+.2f}%)，夜盘流动性偏薄须防盘前继续测试支撑。"
            )
        if (
            quant_profile is not None
            and quant_profile.ice_veto
            and quant_profile.bbi is not None
            and ah_price is not None
            and ah_price > quant_profile.bbi
            and ah_session in ("NIGHT_SESSION", "PRE_MARKET")
        ):
            sess_cn = "23H夜盘" if ah_session == "NIGHT_SESSION" else "盘前"
            prec_b = 4 if quant_profile.bbi < 10 else 2
            cues.append(
                f"{sess_cn}虽暂上穿日线BBI(${quant_profile.bbi:.{prec_b}f})，须待常规盘放量收盘站稳再解除量价否决"
            )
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
        drawdown_52w_pct=drawdown,
    )
    raw_conv_score = pillars.raw_conviction_score
    cap_reasons: list[str] = list(pillars.cap_reasons)

    # v5.1 Macro index headwind gate: when macro_budget_pct <= 60 and SPY < MA20, pure leader_momentum
    # without VCP/PocketPivot/Spring requires volume expansion (vol_ratio >= 1.15), else wait in Tier C.
    spy_below_ma20 = False
    if bench_series is not None and len(bench_series.closes) >= 20:
        spy_tail = [float(x) for x in bench_series.closes[-20:] if x is not None and math.isfinite(x)]
        if len(spy_tail) == 20:
            spy_ma20 = sum(spy_tail) / 20.0
            spy_below_ma20 = spy_tail[-1] < spy_ma20
    if (
        has_price
        and macro_budget_pct <= 60
        and spy_below_ma20
        and category == "leader"
        and conv_tier in ("A", "B")
        and quant_profile is not None
        and not (quant_profile.vcp_squeeze or quant_profile.pocket_pivot or quant_profile.liquidity_sweep_bull)
        and (quant_profile.vol_ratio is None or quant_profile.vol_ratio < 1.15)
    ):
        prev_score = conv_score
        conv_score = min(conv_score, 59)
        conv_tier = "C"
        conv_label = _CONVICTION_TIER_LABELS["C"]
        if conv_score < prev_score:
            cap_reasons.append("大盘弱势无放量/支点领跑封顶(≤59)")

    # RRG LAGGING rotation discipline: cap sector/thematic ETFs (e.g. XLE) and non-decoupled leaders
    # in LAGGING RRG quadrants to Tier C (0% watch), exempting pure bond/gold/cash tail-hedges and
    # individual equities showing strong idiosyncratic residual alpha (resid_ir60 >= 1.0 or bottom_volume_ignition).
    is_pure_tail_hedge = (
        is_cash_like_etf(sym, series.spec.category)
        or is_bond_hedge_etf(sym, series.spec.category)
        or sym in {"TLT", "GLD", "SHY", "IEF", "AGG"}
    )
    is_sector_etf_in_lagging = (not series.spec.category.startswith("equity_")) and not is_pure_tail_hedge
    has_idiosyncratic_decoupling = bool(
        quant_profile is not None
        and not quant_profile.ice_veto
        and quant_profile.above_bbi is True
        and (
            (quant_profile.resid_ir60 is not None and quant_profile.resid_ir60 >= 1.0)
            or getattr(quant_profile, "bottom_volume_ignition", False)
        )
    )
    if (
        has_price
        and rrg_quadrant == "LAGGING"
        and category != "avoid"
        and conv_tier in ("A", "B")
        and (is_sector_etf_in_lagging or (category == "leader" and not has_idiosyncratic_decoupling))
    ):
        prev_score = conv_score
        conv_score = min(conv_score, 58)
        conv_tier = "C"
        conv_label = _CONVICTION_TIER_LABELS["C"]
        if "RRG落后象限观察封顶(≤58)" not in cap_reasons and conv_score <= prev_score:
            cap_reasons.append("RRG落后象限观察封顶(≤58)")
        if risk_guide is not None and risk_guide.eligible:
            risk_guide = risk_guide.model_copy(
                update={
                    "eligible": False,
                    "risk_cap_notional_pct": 0.0,
                    "allocated_notional_pct": 0.0,
                    "suggested_notional_pct": 0.0,
                    "implied_risk_pct": 0.0,
                }
            )

    # Non-overridable single-day sharp-drop / chase hard gates (mirrors Stock Scout Desk safety rules)
    if has_price and (sharp_drop_gated or single_day_chase_gated) and (conv_tier in ("A", "B") or conv_score > 58):
        prev_score = conv_score
        conv_score = min(conv_score, 58)
        conv_tier = "C"
        conv_label = _CONVICTION_TIER_LABELS["C"]
        if conv_score < prev_score:
            if sharp_drop_gated:
                cap_reasons.append("单日急跌防接刀封顶(≤58)")
            if single_day_chase_gated:
                cap_reasons.append("单日急涨防追高封顶(≤58)")
        if risk_guide is not None and risk_guide.eligible:
            risk_guide = risk_guide.model_copy(
                update={
                    "eligible": False,
                    "risk_cap_notional_pct": 0.0,
                    "allocated_notional_pct": 0.0,
                    "suggested_notional_pct": 0.0,
                    "implied_risk_pct": 0.0,
                }
            )

    # Anti-contamination rule: LLM hints may VETO risk downward (0% 规避/淘汰), NEVER inflate quant conviction upward.
    hint = llm_hint or {}
    hint_alloc = float(hint.get("alloc_pct") or 0.0)
    hint_role = str(hint.get("role_label") or "").strip()
    hint_val_tag = str(hint.get("valuation_tag") or "").strip()
    if bool(hint.get("observation_only")) and local_forward_pe is not None:
        hint_val_tag = ""
    hint_thesis = str(hint.get("catalyst_thesis") or "").strip()

    if has_price and hint_alloc == 0.0 and ("规避" in hint_role or "淘汰" in hint_role or "禁" in hint_role):
        category = "avoid"
        conv_tier = "D"
        prev_score = conv_score
        conv_score = min(conv_score, 35)
        conv_label = _CONVICTION_TIER_LABELS["D"]
        if conv_score < prev_score:
            cap_reasons.append("AI风控否决规避封顶(≤35)")
        if risk_guide is not None and risk_guide.eligible:
            risk_guide = risk_guide.model_copy(
                update={
                    "eligible": False,
                    "risk_cap_notional_pct": 0.0,
                    "allocated_notional_pct": 0.0,
                    "suggested_notional_pct": 0.0,
                    "implied_risk_pct": 0.0,
                }
            )

    # Deterministic T-0 / T-1 earnings blindbox hard gate: block pre-earnings gambling & overnight gap exposure
    earnings_blindbox_active = bool(
        has_price
        and earnings_blindbox is not None
        and category != "avoid"
        and conv_tier != "D"
        and not is_cash_like_etf(sym, series.spec.category)
        and not is_crypto_observation_only(sym, series.spec.category)
    )
    if earnings_blindbox_active and earnings_blindbox is not None:
        eb_window, eb_day, eb_sess = earnings_blindbox
        conv_score = min(conv_score, 58)
        if conv_tier in ("A", "B"):
            conv_tier = "C"
            conv_label = _CONVICTION_TIER_LABELS["C"]
        if EARNINGS_BLINDBOX_CAP_REASON not in cap_reasons:
            cap_reasons.append(EARNINGS_BLINDBOX_CAP_REASON)
        if risk_guide is not None:
            eb_note_tail = f"{eb_window} 财报盲盒窗口({eb_day})禁开新仓，严防隔夜跳空缺口。"
            base_rg_note = (risk_guide.note or "").strip()
            new_rg_note = base_rg_note if "财报盲盒" in base_rg_note else (f"{base_rg_note.rstrip('。')}；{eb_note_tail}" if base_rg_note else eb_note_tail)
            risk_guide = risk_guide.model_copy(
                update={
                    "eligible": False,
                    "risk_cap_notional_pct": 0.0,
                    "allocated_notional_pct": 0.0,
                    "suggested_notional_pct": 0.0,
                    "implied_risk_pct": 0.0,
                    "note": new_rg_note,
                }
            )

    # Deterministic demoted-sector peer cap: applies ONLY to standalone (UNBOUND_STANDALONE) symbols.
    # Symbols explicitly bound to an active M1-M5 mainline (BOUND) are deterministically exempted from
    # cross-pool candidate demote caps and execution-status downgrades.
    is_independent = not is_bound_mainline_setup(mainline_id)
    demote_sector_capped = False
    if (
        has_price
        and is_independent
        and demoted_sector_label
        and not force_avoid_reason
        and category != "avoid"
        and conv_tier != "D"
        and not is_cash_like_etf(sym, series.spec.category)
        and not is_crypto_observation_only(sym, series.spec.category)
    ):
        exempt_blob = f"{hint_thesis} {summary}"
        if not has_independent_catalyst_exemption(exempt_blob, in_earnings_blindbox=earnings_blindbox_active):
            demote_sector_capped = True
            conv_score = min(conv_score, 65)
            if conv_tier == "A":
                conv_tier = "B"
                conv_label = _CONVICTION_TIER_LABELS["B"]
            if DEMOTE_SECTOR_CAP_REASON not in cap_reasons:
                cap_reasons.append(DEMOTE_SECTOR_CAP_REASON)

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
        drawdown_52w_pct=drawdown,
        mainline_accel=mainline_accel,
        ref_price=ah_price if (ah_price is not None and ah_price > 0) else price,
    )

    val_tag, val_score = _build_valuation_tag_and_score(
        series=series,
        valuation=valuation,
        drawdown=drawdown,
        category=category,
        quant_profile=quant_profile,
        ah_chg=ah_chg,
        tnx_yield=tnx_yield,
        llm_val_tag=hint_val_tag,
        ah_session=ah_session,
        pe_jump_anomaly=pe_jump_anomaly,
    )

    safe_hint_thesis = hint_thesis
    if safe_hint_thesis:
        if (conv_tier == "D" or category == "avoid") and re.search(
            r"维持卫星仓|可加仓|继续持有|相对抗跌|逆市|领跑|赔率最佳|低吸布局|复苏确认|确认腿|多头确认|突破确认|左侧抄底",
            safe_hint_thesis,
        ):
            safe_hint_thesis = ""
        else:
            ok_th, _ = _validate_setup_llm_copy_against_valuation(
                safe_hint_thesis,
                valuation,
                is_equity=is_equity_for_val,
                ret_1d_pct=q.chg if (has_price and q is not None) else None,
                above_bbi=quant_profile.above_bbi if quant_profile is not None else None,
                last_price=price,
                ah_price=ah_price,
                ah_chg=ah_chg,
            )
            if not ok_th:
                safe_hint_thesis = ""
    if _is_own_history_valuation(valuation):
        val_tag = sanitize_peer_median_misattribution(val_tag)
        summary = sanitize_peer_median_misattribution(summary)
        safe_hint_thesis = sanitize_peer_median_misattribution(safe_hint_thesis)
    catalyst_note = safe_hint_thesis or summary
    catalyst_note = strip_mismatched_indicator_price_tags(catalyst_note, quant_profile)
    if (
        quant_profile is not None
        and quant_profile.above_bbi is False
        and quant_profile.bbi is not None
        and re.search(r"守(?:住|稳)?\s*(?:[\d.]+\s*)?BBI", catalyst_note, flags=re.IGNORECASE)
    ):
        prec_b = 4 if quant_profile.bbi < 10 else 2
        catalyst_note = re.sub(
            r"守(?:住|稳)?\s*(?:[\d.]+\s*)?BBI(?:\s*为观察前提)?",
            f"待放量收复并站稳 BBI ${quant_profile.bbi:.{prec_b}f}",
            catalyst_note,
            flags=re.IGNORECASE,
        )
    if live_stop_breach_alert and live_stop_breach_alert not in catalyst_note and "跌破" not in catalyst_note:
        catalyst_note = f"{live_stop_breach_alert} {catalyst_note}".strip()
    elif (
        has_price
        and ah_session == "NIGHT_SESSION"
        and ah_chg is not None
        and abs(ah_chg) >= 3.0
        and "夜盘" not in catalyst_note
        and ah_price is not None
    ):
        prec_n = 4 if ah_price < 10 else 2
        catalyst_note = f"【23H夜盘实时 ${ah_price:.{prec_n}f} ({ah_chg:+.2f}%)】{catalyst_note}".strip()

    if earnings_blindbox_active and earnings_blindbox is not None:
        eb_window, eb_day, eb_sess = earnings_blindbox
        summary = sanitize_earnings_blindbox_copy(summary, window_tag=eb_window, earnings_day=eb_day, session_str=eb_sess)
        action_plan = sanitize_earnings_blindbox_copy(action_plan, window_tag=eb_window, earnings_day=eb_day, session_str=eb_sess)
        catalyst_note = sanitize_earnings_blindbox_copy(catalyst_note, window_tag=eb_window, earnings_day=eb_day, session_str=eb_sess)

    # Compute deterministic execution_status & extended-hours chase risk preview
    execution_status: str | None = None
    ext_risk_preview: dict[str, Any] | None = None
    buy_zone_low, buy_zone_high = _parse_buy_zone_bounds(
        entry_zone,
        above_bbi=quant_profile.above_bbi if quant_profile is not None else None,
    )
    is_cash_etf = is_cash_like_etf(sym, series.spec.category)
    if has_price and price is not None:
        if (
            not is_cash_etf
            and conv_tier != "D"
            and category != "avoid"
            and ah_price is not None
            and ah_price > 0
            and low is not None
            and ah_price <= low
        ):
            execution_status = "STOP_BREACHED_INVALIDATED"
            prec_s = 4 if price < 10 else 2
            ext_risk_preview = {
                "price": round(ah_price, 4),
                "session": ah_session,
                "status": execution_status,
                "stop_loss": low,
                "quote_as_of": ah_ts_utc or (q.tsUtc if q else None),
                "reg_quote_as_of": q.tsUtc if q else None,
                "bar_date": latest or None,
                "ah_trade_date": ah_trade_date,
                "ext_gap_pct": round(((ah_price / price) - 1.0) * 100.0, 2) if price > 0 else None,
                "note": f"扩展盘现价 ${ah_price:.{prec_s}f} 已跌破失效止损位 ${low:.{prec_s}f}，原多头计划失效。",
            }
            # P0-1: An invalidated setup MUST NEVER retain A/B conviction or receive positive portfolio weight.
            if conv_tier in ("A", "B"):
                prev_score = conv_score
                conv_tier = "C"
                conv_score = min(conv_score, 48)
                conv_label = _CONVICTION_TIER_LABELS["C"]
                if conv_score < prev_score:
                    cap_reasons.append("扩展盘跌破防守位失效封顶(≤48)")
            if risk_guide is not None and risk_guide.eligible:
                risk_guide = risk_guide.model_copy(
                    update={
                        "eligible": False,
                        "risk_cap_notional_pct": 0.0,
                        "allocated_notional_pct": 0.0,
                        "suggested_notional_pct": 0.0,
                        "implied_risk_pct": 0.0,
                    }
                )
            entry_zone = f"已破防守位 ${low:.{prec_s}f} · 计划失效暂停"
            action_plan = (
                f"扩展盘现价 ${ah_price:.{prec_s}f} 已跌破失效止损位 ${low:.{prec_s}f}，原多头计划失效；"
                f"严禁盲目接刀，须待常规盘重新站回 ${low:.{prec_s}f} 上方并缩量企稳后再重评。"
            )
        else:
            execution_status = classify_setup_execution_status(
                symbol=sym,
                conviction_tier=conv_tier,
                category=category,
                ice_veto=bool(quant_profile and quant_profile.ice_veto),
                price=price,
                invalidation_price=low,
                buy_zone_low=buy_zone_low,
                buy_zone_high=buy_zone_high,
                fly_overheat=bool(quant_profile and (quant_profile.fly_overheat or quant_profile.fly_cmf_div)),
                fly_chase_wait=bool(quant_profile and quant_profile.fly_chase_wait),
            )
            if (
                execution_status not in {"VETO_AVOID", "CASH_PARK_ACTIVE", "STOP_BREACHED", "STOP_BREACHED_INVALIDATED"}
                and ah_price is not None
                and math.isfinite(ah_price)
                and ah_price > 0
                and low is not None
                and upper is not None
                and ah_price > price * 1.005
            ):
                execution_status = "ABOVE_ENTRY_ZONE_WAIT"
                prec_s = 4 if price < 10 else 2
                target_exhausted = ah_price >= upper
                chase_stop_pct = round(((ah_price - low) / ah_price) * 100.0, 2) if ah_price > low else 0.0
                chase_rr = round((upper - ah_price) / (ah_price - low), 2) if (upper > ah_price and ah_price > low) else 0.0
                eff_r = float(risk_guide.effective_risk_pct) if (risk_guide and risk_guide.effective_risk_pct) else None
                max_safe_pos = (
                    0.0
                    if target_exhausted
                    else (round(eff_r / (chase_stop_pct / 100.0), 2) if (eff_r and chase_stop_pct > 0) else None)
                )
                up_note = (
                    f"扩展盘现价 ${ah_price:.{prec_s}f} 已触及/越过波段目标位 ${upper:.{prec_s}f}"
                    f"（追价盈亏比归零，止损距扩大至 {chase_stop_pct:.2f}%），严禁追高，待开盘换手重构支撑后再评。"
                    if target_exhausted
                    else (
                        f"扩展盘现价 ${ah_price:.{prec_s}f} 高于常规参考价 ${price:.{prec_s}f}，"
                        f"追价止损距扩大至 {chase_stop_pct:.2f}%，切勿直接沿用常规价仓位。"
                    )
                )
                ext_risk_preview = {
                    "price": round(ah_price, 4),
                    "session": ah_session,
                    "status": execution_status,
                    "target_price": upper,
                    "target_exhausted": target_exhausted,
                    "quote_as_of": ah_ts_utc or (q.tsUtc if q else None),
                    "reg_quote_as_of": q.tsUtc if q else None,
                    "bar_date": latest or None,
                    "ah_trade_date": ah_trade_date,
                    "ext_gap_pct": round(((ah_price / price) - 1.0) * 100.0, 2) if price > 0 else None,
                    "chase_stop_distance_pct": chase_stop_pct,
                    "chase_gross_rr": chase_rr,
                    "max_safe_position_pct_at_ext_price": max_safe_pos,
                    "note": up_note,
                }
            elif (
                execution_status not in {"VETO_AVOID", "CASH_PARK_ACTIVE", "STOP_BREACHED", "STOP_BREACHED_INVALIDATED"}
                and ah_price is not None
                and ah_price > 0
                and price > 0
                and ah_price < price * 0.99
            ):
                ext_gap_pct = round(((ah_price / price) - 1.0) * 100.0, 2)
                breached_stop = low is not None and ah_price <= low
                below_buy_zone = buy_zone_low is not None and ah_price < buy_zone_low
                sharp_drop = ext_gap_pct <= -2.0
                if breached_stop or below_buy_zone or sharp_drop:
                    prec_s = 4 if price < 10 else 2
                    stop_dist_pct = (
                        round(((ah_price - low) / ah_price) * 100.0, 2)
                        if (low is not None and ah_price > 0)
                        else None
                    )
                    eff_r = float(risk_guide.effective_risk_pct) if (risk_guide and risk_guide.effective_risk_pct) else None
                    max_safe_pos = (
                        round(eff_r / (stop_dist_pct / 100.0), 2)
                        if (eff_r and stop_dist_pct is not None and stop_dist_pct > 0)
                        else None
                    )
                    if breached_stop:
                        execution_status = "STOP_BREACHED_INVALIDATED"
                        down_note = (
                            f"扩展盘现价 ${ah_price:.{prec_s}f}（较常规收盘 {ext_gap_pct:+.2f}%）"
                            f"已跌破失效止损位 ${low:.{prec_s}f}，原多头计划破位失效，严禁盲目接刀。"
                        )
                    elif below_buy_zone:
                        if execution_status == "IN_ENTRY_ZONE":
                            execution_status = "BELOW_BUY_ZONE_ABOVE_STOP"
                        stop_hint = (
                            f"，距止损位 ${low:.{prec_s}f} 仅余 {stop_dist_pct:.2f}%"
                            if (low is not None and stop_dist_pct is not None)
                            else ""
                        )
                        down_note = (
                            f"扩展盘现价 ${ah_price:.{prec_s}f}（较常规收盘 {ext_gap_pct:+.2f}%）"
                            f"已跌穿买区下沿 ${buy_zone_low:.{prec_s}f}{stop_hint}，须待常规盘开盘验证承接后再定。"
                        )
                    else:
                        stop_hint = (
                            f"，距止损位 ${low:.{prec_s}f} 约 {stop_dist_pct:.2f}%"
                            if (low is not None and stop_dist_pct is not None)
                            else ""
                        )
                        down_note = (
                            f"扩展盘现价 ${ah_price:.{prec_s}f} 较常规收盘跳空回落 {ext_gap_pct:+.2f}%{stop_hint}，"
                            "扩展盘流动性偏薄，切勿直接按常规收盘价执行。"
                        )
                    ext_risk_preview = {
                        "price": round(ah_price, 4),
                        "session": ah_session,
                        "status": execution_status,
                        "stop_loss": low,
                        "quote_as_of": ah_ts_utc or (q.tsUtc if q else None),
                        "reg_quote_as_of": q.tsUtc if q else None,
                        "bar_date": latest or None,
                        "ah_trade_date": ah_trade_date,
                        "ext_gap_pct": ext_gap_pct,
                        "stop_distance_pct_at_ext_price": stop_dist_pct,
                        "max_safe_position_pct_at_ext_price": max_safe_pos,
                        "note": down_note,
                    }

        if demote_sector_capped and execution_status == "IN_ENTRY_ZONE":
            execution_status = "ABOVE_ENTRY_ZONE_WAIT"

    if has_price and pillars is not None and cap_reasons != pillars.cap_reasons:
        pillars = pillars.model_copy(update={"cap_reasons": list(cap_reasons)})

    resolved_ml_title = mainline_title if not is_independent else "独立相对强弱/防御标的（非M1–M5主线归属）"
    raw_hint_name = str(hint.get("name_zh") or hint.get("cn_name") or hint.get("name") or "").strip()
    hint_is_code_only = bool(
        not raw_hint_name
        or raw_hint_name.upper() == sym.upper()
        or re.fullmatch(r"[A-Z0-9.^=-]{1,10}", raw_hint_name)
    )
    if not hint_is_code_only:
        resolved_name = raw_hint_name
    elif series.spec.name.strip().upper() == sym.upper():
        resolved_name = SYMBOL_NAME_MAP.get(sym, series.spec.name)
    else:
        resolved_name = series.spec.name

    return ResearchSetup(
        symbol=sym,
        name=resolved_name,
        mainline=mainline_id,
        mainline_binding_status="UNBOUND_STANDALONE" if is_independent else "BOUND",
        mainline_title=resolved_ml_title,
        category=category,
        category_label=_resolve_category_label(category, drawdown, quant_profile),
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
        raw_conviction_score=raw_conv_score if has_price else None,
        cap_reasons=cap_reasons if has_price else [],
        conviction_tier=conv_tier if has_price else None,
        conviction_label=conv_label if has_price else "数据待更新",
        pillars=pillars if has_price else None,
        scenario_basis=scenario_basis,
        entry_zone=entry_zone,
        action_plan=action_plan,
        valuation_tag=val_tag if has_price else "",
        valuation_score=val_score if has_price else None,
        ah_price=ah_price,
        ah_chg=ah_chg,
        ah_session=ah_session,
        ah_ts_utc=ah_ts_utc,
        ah_trade_date=ah_trade_date,
        ah_source=ah_source,
        catalyst_note=catalyst_note if has_price else "",
        execution_status=execution_status,
        extended_price_risk_preview=ext_risk_preview,
    )


_RISK_CAP_NOTE_RE = re.compile(r"参考仓位上限\s*(\d+(?:\.\d+)?)%")
_ALLOC_CLAUSE_RE = re.compile(r"[；;]\s*组合实际分配[^。]*")


def _resolve_stock_risk_cap(it: ResearchSetup) -> tuple[float | None, float | None]:
    """Return (single_stock_risk_cap_pct, stop_distance_pct) without allowing legacy overwrites to lift the cap."""
    rg = it.risk_guide
    stop_dist_pct: float | None = None
    if rg is not None and rg.stop_distance_pct is not None and rg.stop_distance_pct > 0:
        stop_dist_pct = float(rg.stop_distance_pct)
    elif (
        it.last_price is not None
        and it.invalidation_price is not None
        and 0 < it.invalidation_price < it.last_price
    ):
        stop_dist_pct = round(((it.last_price - it.invalidation_price) / it.last_price) * 100.0, 2)

    if rg is None:
        return None, stop_dist_pct
    if not rg.eligible:
        return 0.0, stop_dist_pct
    if rg.risk_cap_notional_pct is not None:
        return float(rg.risk_cap_notional_pct), stop_dist_pct

    # Backward-compatible recovery for legacy snapshots where suggested_notional_pct was overwritten.
    candidates: list[float] = []
    m = _RISK_CAP_NOTE_RE.search(rg.note or "")
    if m:
        try:
            candidates.append(float(m.group(1)))
        except ValueError:
            pass
    if rg.effective_risk_pct is not None and rg.effective_risk_pct > 0 and stop_dist_pct and stop_dist_pct > 0:
        raw_cap = (float(rg.effective_risk_pct) / (stop_dist_pct / 100.0))
        if "放飞线过热减半" in (rg.note or ""):
            raw_cap *= 0.5
        candidates.append(round(raw_cap, 1))
    if candidates:
        return round(min(candidates), 1), stop_dist_pct
    if rg.suggested_notional_pct is not None:
        return float(rg.suggested_notional_pct), stop_dist_pct
    return None, stop_dist_pct


def _sync_risk_guide_note(
    note: str,
    *,
    risk_cap_pct: float | None,
    allocated_pct: int,
    implied_risk_pct: float | None,
    effective_risk_pct: float | None,
) -> str:
    """Keep risk_guide.note coherent with both single-stock risk cap and actual portfolio allocation."""
    base = _ALLOC_CLAUSE_RE.sub("", (note or "").strip()).rstrip("。；; ")
    if not base:
        if risk_cap_pct is not None:
            base = f"单股风险上限 {risk_cap_pct:.1f}%"
        else:
            base = "组合仓位纪律分配"
    if allocated_pct > 0:
        risk_bit = ""
        if implied_risk_pct is not None:
            if effective_risk_pct is not None:
                risk_bit = f"（对应单笔风险 {implied_risk_pct:.2f}% ≤ {effective_risk_pct:.2f}%）"
            else:
                risk_bit = f"（对应单笔风险 {implied_risk_pct:.2f}%）"
        return f"{base}；组合实际分配 {allocated_pct}%{risk_bit}。"
    return f"{base}；组合实际分配 0%（剩余预算留作现金/观察）。"


def _allocate_portfolio_positions(
    items: list[ResearchSetup],
    *,
    macro_budget_pct: int,
    target_portfolio_pct: int | None = None,
    llm_setup_hints: dict[str, dict[str, Any]] | None = None,
    bearish_terra_mainlines: set[str] | None = None,
    bearish_terra_rosters: set[str] | None = None,
) -> list[ResearchSetup]:
    """Allocate top-down integer portfolio weights capped by both target_portfolio_pct and per-stock risk caps.

    - Only `target_portfolio_pct is None` uses the macro-derived default budget.
    - Explicit `target_portfolio_pct` (including 0 or small positive integers like 1) is an exact upper bound.
    - Every eligible stock is capped individually by `floor(min(18.0, risk_cap_notional_pct))` so integer rounding
      can never push any position above its single-stock risk limit; unallocated budget remains cash.
    """
    hints = llm_setup_hints or {}
    if target_portfolio_pct is None:
        total_budget = (
            0
            if macro_budget_pct <= 0
            else min(int(macro_budget_pct), max(20, min(80, int(round(macro_budget_pct * 0.85)))))
        )
    else:
        total_budget = max(0, min(100, int(target_portfolio_pct)))

    risk_caps: dict[int, float | None] = {}
    stop_dists: dict[int, float | None] = {}
    int_caps: dict[int, int] = {}
    eligible_indices: list[int] = []
    raw_weights: dict[int, float] = {}

    for idx, it in enumerate(items):
        cap_pct, stop_pct = _resolve_stock_risk_cap(it)
        risk_caps[idx] = cap_pct
        stop_dists[idx] = stop_pct
        vetoed = bool(it.technicals and it.technicals.ice_veto)
        is_cryp = is_crypto_observation_only(it.symbol)
        rg_ok = it.risk_guide is None or it.risk_guide.eligible
        hard_cap = min(18.0, cap_pct) if cap_pct is not None else 18.0
        if bearish_terra_mainlines and it.mainline in bearish_terra_mainlines:
            # Severely bearish terra mainline (score <= 38): direct roster laggards get 0%, contrarian dips capped <= 4%
            if bearish_terra_rosters and it.symbol.upper() in bearish_terra_rosters and it.conviction_tier != "A":
                hard_cap = 0.0
            else:
                hard_cap = min(hard_cap, 4.0)
        h = hints.get(it.symbol.upper()) or {}
        is_obs_only_indep = bool(h.get("observation_only")) and str(it.mainline or "").upper() == "INDEPENDENT"
        int_cap = max(0, int(math.floor(hard_cap + 1e-9)))
        int_caps[idx] = int_cap
        if (
            it.conviction_tier in ("A", "B")
            and it.category != "avoid"
            and it.execution_status not in {"STOP_BREACHED", "STOP_BREACHED_INVALIDATED"}
            and not is_cash_like_etf(it.symbol)
            and not vetoed
            and not is_cryp
            and not is_obs_only_indep
            and rg_ok
            and int_cap >= 1
            and (it.reward_risk is None or it.reward_risk >= 1.0)
            and len(eligible_indices) < 7
        ):
            h_pct = float(h.get("alloc_pct") or 0.0)
            quant_w = 14.0 if it.conviction_tier == "A" else (6.0 if it.category == "hedge" else 9.0)
            if h_pct >= 1.0:
                # Bound LLM sizing nudge within ±25% of deterministic tier weight to prevent narrative over-concentration
                base_w = max(quant_w * 0.75, min(quant_w * 1.25, h_pct))
            else:
                base_w = quant_w
            if it.technicals and (it.technicals.fly_overheat or it.technicals.fly_cmf_div):
                base_w *= 0.6
            eligible_indices.append(idx)
            raw_weights[idx] = max(1.0, min(float(int_cap), base_w))

    alloc_map: dict[int, int] = {i: 0 for i in range(len(items))}
    if total_budget > 0 and eligible_indices:
        max_allocatable = sum(int_caps[idx] for idx in eligible_indices)
        eff_budget = min(total_budget, max_allocatable)
        if eff_budget > 0:
            # Capped water-filling: distribute eff_budget proportionally within [0, int_caps[idx]]
            exact: dict[int, float] = {idx: 0.0 for idx in eligible_indices}
            active = list(eligible_indices)
            remaining = float(eff_budget)
            while active and remaining > 1e-9:
                w_sum = sum(raw_weights[i] for i in active)
                if w_sum <= 0:
                    break
                locked: list[int] = []
                for i in active:
                    share = remaining * (raw_weights[i] / w_sum)
                    if share >= int_caps[i] - 1e-9:
                        exact[i] = float(int_caps[i])
                        locked.append(i)
                if locked:
                    for i in locked:
                        remaining -= exact[i]
                        active.remove(i)
                else:
                    for i in active:
                        exact[i] = remaining * (raw_weights[i] / w_sum)
                    remaining = 0.0

            floored = {idx: min(int_caps[idx], int(math.floor(exact[idx] + 1e-9))) for idx in eligible_indices}
            diff = eff_budget - sum(floored.values())
            order = sorted(
                eligible_indices,
                key=lambda idx: (exact[idx] - floored[idx], raw_weights[idx], -idx),
                reverse=True,
            )
            for target_i in order:
                if diff <= 0:
                    break
                if floored[target_i] + 1 <= int_caps[target_i]:
                    floored[target_i] += 1
                    diff -= 1
            for idx, pct_val in floored.items():
                alloc_map[idx] = pct_val

    out: list[ResearchSetup] = []
    for idx, it in enumerate(items):
        pct = alloc_map.get(idx, 0)
        cap_pct = risk_caps.get(idx)
        stop_pct = stop_dists.get(idx)
        implied_risk = (
            round(float(pct) * (stop_pct / 100.0), 2)
            if (stop_pct is not None and stop_pct > 0)
            else (0.0 if pct == 0 else None)
        )
        h = hints.get(it.symbol.upper()) or {}
        is_obs_only_indep = bool(h.get("observation_only")) and str(it.mainline or "").upper() == "INDEPENDENT"
        raw_role = re.sub(r"\s*[（(]\s*\d+%?\s*[)）]\s*$", "", str(h.get("role_label") or "").strip()).strip()
        overheat = bool(it.technicals and (it.technicals.fly_overheat or it.technicals.fly_cmf_div))

        if it.risk_guide is not None:
            upd_rg = it.risk_guide.model_copy(
                update={
                    "risk_cap_notional_pct": cap_pct if cap_pct is not None else it.risk_guide.risk_cap_notional_pct,
                    "suggested_notional_pct": cap_pct if cap_pct is not None else it.risk_guide.suggested_notional_pct,
                    "allocated_notional_pct": float(pct),
                    "stop_distance_pct": stop_pct if stop_pct is not None else it.risk_guide.stop_distance_pct,
                    "implied_risk_pct": implied_risk,
                    "note": (
                        _sync_risk_guide_note(
                            it.risk_guide.note,
                            risk_cap_pct=cap_pct,
                            allocated_pct=pct,
                            implied_risk_pct=implied_risk,
                            effective_risk_pct=it.risk_guide.effective_risk_pct,
                        )
                        if it.risk_guide.eligible
                        else it.risk_guide.note
                    ),
                }
            )
        else:
            upd_rg = None

        if pct > 0:
            if overheat:
                role = raw_role if ("止损" in raw_role or "回踩" in raw_role or "减" in raw_role) else "顺势上移止损"
                tone: Tone = "ochre"
            elif it.category == "hedge":
                # Hedge ETFs / defensive ballast NEVER wear offensive labels like '晋升主攻'
                role = raw_role if (raw_role and not re.search(r"主攻|进攻|重仓", raw_role)) else "底仓对冲"
                tone = "ochre"
            elif pct >= 13:
                role = raw_role or "核心重仓"
                tone = "sage"
            elif pct >= 10:
                role = raw_role or ("重仓首选" if it.category == "dip" else "晋升主攻")
                tone = "sage"
            elif pct >= 5:
                role = raw_role if (raw_role and not re.search(r"核心重仓|重仓首选", raw_role)) else "顺势跟踪"
                tone = "sage" if pct >= 7 else "ochre"
            else:
                # Small tactical weight (1%..4%) NEVER wears '核心重仓' or '晋升主攻'
                default_small_role = "支点反转" if it.category_label == "支点反转" else "轻仓试探"
                role = raw_role if (raw_role and not re.search(r"核心重仓|重仓首选|晋升主攻|核心主攻", raw_role)) else default_small_role
                tone = "ochre"
            pos_label = f"{role} ({pct}%)"
        else:
            if is_cash_like_etf(it.symbol):
                pos_label = "现金驻留 (不占风险预算)"
                tone = "slate"
            elif is_crypto_observation_only(it.symbol):
                pos_label = "0% 观察风向标"
                tone = "slate"
            elif it.execution_status in {"STOP_BREACHED", "STOP_BREACHED_INVALIDATED"}:
                pos_label = "0% 破位失效"
                tone = "terra"
            elif EARNINGS_BLINDBOX_CAP_REASON in (it.cap_reasons or []):
                pos_label = "0% 财报盲盒禁开新仓"
                tone = "ochre"
            elif it.category == "avoid" or it.conviction_tier == "D":
                clean_avoid = raw_role if (raw_role and ("0%" in raw_role or "规避" in raw_role)) else "0% 规避 / 严禁接刀"
                pos_label = clean_avoid if clean_avoid.startswith("0%") else f"0% {clean_avoid}"
                tone = "terra"
            elif is_obs_only_indep:
                pos_label = "跨台观察 (0%·不占仓位)"
                tone = "slate"
            else:
                watch_role = (
                    raw_role
                    if (raw_role and any(w in raw_role for w in ("观察", "观望", "等待", "套利")))
                    else ("支点观察" if it.category_label == "支点反转" else "突破观察")
                )
                pos_label = f"{watch_role} (0%)" if "0%" not in watch_role else watch_role
                tone = "slate"

        final_catalyst_note = it.catalyst_note
        if is_obs_only_indep and "跨台观察" not in (final_catalyst_note or ""):
            base_cat = (final_catalyst_note or "").strip()
            final_catalyst_note = (
                f"【跨台观察·不占仓位】{base_cat}"
                if base_cat
                else "【跨台观察·不占仓位】筛选台桥接引入的外部强势观察标的，仅作机会跟踪，不计入本台组合仓位预算。"
            )
        if pct > 0:
            eff_rr = (
                upd_rg.net_reward_risk
                if (upd_rg is not None and upd_rg.net_reward_risk is not None)
                else it.reward_risk
            )
            has_zero_pos_conflict = bool(_ZERO_POS_CATALYST_RE.search(final_catalyst_note or ""))
            rr_m = _STALE_LOW_RR_RE.search(final_catalyst_note or "")
            has_stale_rr_conflict = bool(
                rr_m and eff_rr is not None and abs(float(rr_m.group(1)) - float(eff_rr)) > 0.2
            )
            if has_zero_pos_conflict or has_stale_rr_conflict:
                rr_str = f"扣费净盈亏比 {eff_rr:.2f}:1" if eff_rr is not None else "结构满足风控纪律"
                clean_sum = (it.summary or "").strip().rstrip("。")
                if clean_sum:
                    final_catalyst_note = f"本批实配 {pct}%（{rr_str}），{clean_sum}。"
                else:
                    final_catalyst_note = f"本批实配 {pct}%（{rr_str}），按计划跟踪 {it.entry_zone}。"

        eff_cat = it.category
        eff_cat_label = it.category_label
        if pct > 0 and it.category == "watch":
            eff_cat = "dip" if (it.drawdown_52w_pct or 0.0) >= 12.0 else "leader"
            eff_cat_label = _resolve_category_label(eff_cat, it.drawdown_52w_pct, None)

        out.append(
            it.model_copy(
                update={
                    "category": eff_cat,
                    "category_label": eff_cat_label,
                    "position_pct": float(pct),
                    "position_label": pos_label,
                    "position_tone": tone,
                    "risk_guide": upd_rg,
                    "catalyst_note": final_catalyst_note,
                }
            )
        )
    return out


def build_setups(
    mainlines: list[MainlineItem],
    market: MarketSnapshot,
    *,
    macro_budget_pct: int = 100,
    sec_fundamentals: dict[str, dict[str, Any]] | None = None,
    calibration_map: dict[str, int] | None = None,
    candidates: list[CandidateItem] | None = None,
    llm_setup_hints: dict[str, dict[str, Any]] | None = None,
    target_portfolio_pct: int | None = None,
    calendar_events: list[CalendarEvent] | None = None,
    max_items: int = 12,
) -> list[ResearchSetup]:
    """Evaluate universe, ensure mainline + multi-archetype diversity, and sort by Real-Money Conviction."""
    smap = getattr(market, "series_map", None) or {}
    rrg_map = compute_theme_rrg_map(market) if smap else {}
    earnings_blindbox_map = extract_earnings_blindbox_map(market, calendar_events)
    demoted_sector_map = build_demoted_sector_symbol_map(candidates, smap)
    ml_scores = {line.id: line.score for line in mainlines}
    ml_titles = {line.id: f"{line.id} {line.title}" for line in mainlines}
    ownership = {line.anchor_sym.upper(): line.id for line in reversed(mainlines)}
    valid_mainline_ids = {line.id for line in mainlines}
    hints = {k.upper(): v for k, v in (llm_setup_hints or {}).items()}

    # Build demoted / explicitly avoided symbol maps from bearish terra mainlines vs C1-C6 demote candidates.
    # Candidate demote rows only force-avoid standalone symbols; symbols bound to active M1-M5 mainlines are exempt.
    terra_avoid_map: dict[str, str] = {}
    cand_demote_avoid_map: dict[str, str] = {}
    for line in mainlines:
        if line.action_tone == "terra" and line.score <= 38:
            terra_avoid_map[line.anchor_sym.upper()] = f"主线定性为「{line.action}」，受宏观/基本面逆风压制，维持 0% 规避。"
    for cand in candidates or []:
        if cand.tier == "demote":
            for entry in _split_stock_entries(cand.stocks):
                sym_c = entry.partition(":")[0].strip().upper()
                if sym_c and sym_c not in cand_demote_avoid_map:
                    cand_demote_avoid_map[sym_c] = f"列入 {cand.id}「{cand.tier_label or '降级淘汰席'}」：{cand.plain}"

    # Collect curated US-traded security universe (exclude unvetted random screener noise unless in mainlines/candidates/hints)
    candidate_symbols: list[tuple[str, str]] = []
    seen_cand: set[str] = set()

    for sym_h in hints:
        if sym_h not in seen_cand and _security_series(market, sym_h) is not None:
            ml_id = _infer_mainline_for_symbol(sym_h, smap[sym_h].spec.category, mainlines, ownership, candidates=candidates)
            candidate_symbols.append((sym_h, ml_id))
            seen_cand.add(sym_h)

    for line in mainlines:
        for sym in _roster(line):
            if sym not in seen_cand and _security_series(market, sym) is not None:
                ml_id = ownership.get(sym, line.id)
                candidate_symbols.append((sym, ml_id))
                seen_cand.add(sym)

    for cand in candidates or []:
        for entry in _split_stock_entries(cand.stocks):
            sym_c = entry.partition(":")[0].strip().upper()
            if sym_c and sym_c not in seen_cand and _security_series(market, sym_c) is not None:
                ml_id = _infer_mainline_for_symbol(sym_c, smap[sym_c].spec.category, mainlines, ownership, candidates=candidates)
                candidate_symbols.append((sym_c, ml_id))
                seen_cand.add(sym_c)

    for sym, default_ml in _CORE_MUST_CONSIDER:
        if sym not in seen_cand and _security_series(market, sym) is not None:
            fb_ml = default_ml if default_ml in valid_mainline_ids else (mainlines[0].id if mainlines else "M1")
            ml_id = (
                _infer_mainline_for_symbol(sym, smap[sym].spec.category, mainlines, ownership, candidates=candidates)
                if sym in smap
                else fb_ml
            )
            candidate_symbols.append((sym, ml_id))
            seen_cand.add(sym)

    for sym, series in smap.items():
        sym_u = sym.upper()
        if series.spec.category == "equity_catalyst":
            continue
        if sym_u not in seen_cand and _security_series(market, sym_u) is not None:
            ml_id = _infer_mainline_for_symbol(sym_u, series.spec.category, mainlines, ownership, candidates=candidates)
            candidate_symbols.append((sym_u, ml_id))
            seen_cand.add(sym_u)

    top_anchor_accel: dict[str, float] = {}
    for line in mainlines:
        if (
            line.id in {"M1", "M2", "M3"}
            and line.anchor_sym
            and line.accel is not None
            and math.isfinite(line.accel)
            and line.accel > 0
            and line.ruler_status not in ("stale_unverified", "historical_unverified", "unverifiable")
        ):
            top_anchor_accel[line.anchor_sym.strip().upper()] = float(line.accel)

    all_evaluated: list[ResearchSetup] = []
    for sym, ml_id in candidate_symbols:
        series = _security_series(market, sym)
        if series is None:
            continue
        ml_label = ml_titles.get(ml_id, "")
        eff_force_avoid = terra_avoid_map.get(sym, "") or (
            "" if is_bound_mainline_setup(ml_id) else cand_demote_avoid_map.get(sym, "")
        )
        all_evaluated.append(
            _setup(
                series,
                ml_id,
                market,
                mainline_title=ml_label,
                macro_budget_pct=macro_budget_pct,
                mainline_score=ml_scores.get(ml_id, 60),
                rrg_quadrant=_symbol_rrg_quadrant(sym, rrg_map),
                sec_fundamentals=sec_fundamentals,
                calibration_map=calibration_map,
                force_avoid_reason=eff_force_avoid,
                llm_hint=hints.get(sym),
                mainline_accel=top_anchor_accel.get(sym.upper()),
                earnings_blindbox=earnings_blindbox_map.get(sym.upper()),
                demoted_sector_label=demoted_sector_map.get(sym.upper(), ""),
            )
        )

    def _sort_key(item: ResearchSetup) -> tuple[int, int, int, int, float, str]:
        is_avoid = item.category == "avoid" or item.conviction_tier == "D"
        is_cash = is_cash_like_etf(item.symbol)
        # Track 0: non-avoid real stocks/sector ETFs; Track 1: cash-like ETF park; Track 2: avoid/veto cards
        track = 2 if is_avoid else (1 if is_cash else 0)
        demote_penalty = 1 if (DEMOTE_SECTOR_CAP_REASON in (item.cap_reasons or [])) else 0
        eligible_flag = 1 if (item.risk_guide and item.risk_guide.eligible) else 0
        score_val = item.conviction_score if item.conviction_score is not None else -1
        rr_val = item.reward_risk if item.reward_risk is not None else -1.0
        return (track, demote_penalty, -score_val, -eligible_flag, -rr_val, item.symbol)

    all_evaluated.sort(key=_sort_key)

    selected: list[ResearchSetup] = []
    picked_syms: set[str] = set()

    def _pick(item: ResearchSetup) -> None:
        if item.symbol not in picked_syms and len(selected) < max_items:
            selected.append(item)
            picked_syms.add(item.symbol)

    by_sym = {s.symbol: s for s in all_evaluated}

    # 0. Prioritize LLM-curated high-conviction setup picks first
    for sym_h, h_val in hints.items():
        if float(h_val.get("alloc_pct") or 0.0) > 0 and sym_h in by_sym:
            _pick(by_sym[sym_h])

    # 1. Guarantee every ACTIVE mainline (score >= 45) has at least 1 representative;
    #    zombie mainlines (<45) must NOT displace stronger setups with D-tier waste cards.
    for line in mainlines:
        if int(line.score) < 45:
            continue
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

    # 3. Include explicit risk-warning/veto contrast cards (1-2 negative examples like ITB / CRM)
    for sym_h, h_val in hints.items():
        if float(h_val.get("alloc_pct") or 0.0) == 0 and sym_h in by_sym and len(selected) < max_items:
            _pick(by_sym[sym_h])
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
    ranked = [
        item.model_copy(update={"rank": idx})
        for idx, item in enumerate(selected[:max_items], start=1)
    ]
    bearish_terra_mls = {line.id for line in mainlines if line.action_tone == "terra" and line.score <= 38}
    bearish_terra_syms = {
        sym
        for line in mainlines
        if line.id in bearish_terra_mls
        for sym in _roster(line)
    }
    return _allocate_portfolio_positions(
        ranked,
        macro_budget_pct=macro_budget_pct,
        target_portfolio_pct=target_portfolio_pct,
        llm_setup_hints=hints,
        bearish_terra_mainlines=bearish_terra_mls,
        bearish_terra_rosters=bearish_terra_syms,
    )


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
            weak_anchor = anchor_r5 < 0 or (
                line.ruler_status == "anchored"
                and line.flip is not None
                and line.accel is not None
                and 0 < line.flip < line.accel
                and anchor_closes[anchor_days[-1]] <= line.flip
            )
            alt_val = (getattr(market, "valuations", None) or {}).get(symbol)
            alt_jump = detect_forward_pe_jump_anomaly(alt_val, alternative, market_date)
            alt_has_cushion = bool(
                alt_val
                and not alt_jump.is_anomaly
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
