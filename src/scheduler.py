"""Always-on VPS background scheduler for live quotes, news, and precision research runs."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Awaitable, Callable

from src.config import (
    TZ_CN,
    TZ_ET,
    format_utc_iso,
    get_market_close,
    get_market_session,
    is_us_equity_and_futures_closed,
    is_us_trading_day,
)
from src.models.schemas import CalendarEvent, LiveResponse, NewsResponse, StateResponse
from src.pipeline import _already_rebalanced_after_close

logger = logging.getLogger(__name__)

_CN_TS_RE = re.compile(r"^(\d{4})[-/](\d{2})[-/](\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?")
_ET_HM_RE = re.compile(r"(\d{1,2}):(\d{2})\s*(?:ET|EST|EDT)\b", re.IGNORECASE)
_CN_MDHM_RE = re.compile(r"(?:北京时间\s*)?(?:(\d{1,2})-(\d{1,2})\s+)?(\d{1,2}):(\d{2})(?:\s*UTC\+8)?")

_HIGH_IMPACT_CAL_RE = re.compile(
    r"(非农|NFP|失业率|平均时薪|平均每小时工资|核心\s*CPI|CPI|核心\s*PCE|PCE|PPI|"
    r"FOMC|利率决议|点阵图|鲍威尔|ISM|GDP|零售销售|初请失业金|ADP|JOLTS|密歇根)",
    re.IGNORECASE,
)
_CAL_PLACEHOLDER_RE = re.compile(r"(待官方日历确认|研究待办|SEC\s*披露跟踪|半日市|提前收市|恢复开盘|休市)")

_BREAKING_EXCLUDE_RE = re.compile(
    r"(^提醒[：:]|将公布|你需要了解|早报|晚报|要闻汇总|市场速览|盘前必读|早间要闻|午间要闻|晚间要闻|"
    r"旧闻重刊|旧闻重发|回顾|复盘|预告|A股|沪指|深成指|创业板|北证50|港股|招商银行|腾讯向员工)",
    re.IGNORECASE,
)
_US_MACRO_ACTUAL_RE = re.compile(
    r"(?:美国|美联储).{0,24}(?:非农|失业率|平均每小时工资|时薪|CPI|PCE|PPI|ISM|PMI|GDP|零售销售|初请失业金|ADP|JOLTS|密歇根|消费者信心|通胀预期|利率决议)"
    r".{0,40}(?:预期|前值|基点|bp|降息|加息|维持利率)",
    re.IGNORECASE,
)
_US_SHOCK_VERB_RE = re.compile(
    r"(推迟提交|10-Q|SEC指控|调查|紧急降息|紧急加息|关税|出口管制|出口禁令|制裁|停摆|熔断|违约|破产|"
    r"收购|并购|换股|暴雷|下调指引|上调指引|跌幅扩大至(?:[5-9]|1\d)%|涨幅扩大至(?:[5-9]|1\d)%|"
    r"跌超[2-9](?:\.\d+)?%|涨超[2-9](?:\.\d+)?%|暴跌|跳水|飙升|闪崩)",
    re.IGNORECASE,
)
_US_SHOCK_SUBJECT_RE = re.compile(
    r"(美股|纳指|纳斯达克|标普|道指|美债|美联储|联储|鲍威尔|白宫|财政部|英伟达|NVDA|台积电|TSM|博通|AVGO|"
    r"美光|MU|AMD|ASML|苹果|AAPL|微软|MSFT|谷歌|GOOGL|亚马逊|AMZN|META|特斯拉|TSLA|OpenAI|甲骨文|ORCL|"
    r"黄金|原油|比特币|BTC)",
    re.IGNORECASE,
)
_NON_CRYPTO_US_SHOCK_SUBJECT_RE = re.compile(
    r"(美股|纳指|纳斯达克|标普|道指|美债|美联储|联储|鲍威尔|白宫|财政部|英伟达|NVDA|台积电|TSM|博通|AVGO|"
    r"美光|MU|AMD|ASML|苹果|AAPL|微软|MSFT|谷歌|GOOGL|亚马逊|AMZN|META|特斯拉|TSLA|OpenAI|甲骨文|ORCL|"
    r"黄金|原油)",
    re.IGNORECASE,
)
_BENCHMARK_DELTA_RULES: tuple[tuple[str, str, float, float], ...] = (
    # (symbol, mode: 'pct'|'abs'|'vix', threshold, min_abs)
    ("NQ=F", "pct", 1.10, 0.0),
    ("ES=F", "pct", 0.80, 0.0),
    ("^TNX", "abs", 0.06, 0.06),
    ("TLT", "pct", 1.00, 0.0),
    ("GC=F", "pct", 1.50, 0.0),
    ("DX-Y.NYB", "pct", 0.70, 0.0),
    ("^VIX", "vix", 8.0, 1.20),
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float, *, minimum: float = 1.0) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def parse_cn_timestamp_utc(raw: str | None) -> datetime | None:
    """Parse 'YYYY/MM/DD HH:MM:SS UTC+8' or 'YYYY-MM-DD HH:MM UTC+8' into UTC datetime."""
    if not raw:
        return None
    m = _CN_TS_RE.match(raw.strip())
    if not m:
        return None
    try:
        dt_cn = datetime(
            int(m.group(1)),
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
            int(m.group(6) or 0),
            tzinfo=TZ_CN,
        )
    except ValueError:
        return None
    return dt_cn.astimezone(timezone.utc)


@dataclass(frozen=True)
class SchedulerConfig:
    """Tuning knobs for the always-on VPS daemon loops (23/5 trading + event-pulse aware)."""

    enabled: bool = False
    live_active_sec: float = 6.0
    live_night_sec: float = 12.0
    live_idle_sec: float = 90.0
    live_holiday_sec: float = 600.0
    live_event_sec: float = 6.0
    live_persist_sec: float = 30.0
    news_active_sec: float = 30.0
    news_night_sec: float = 45.0
    news_idle_sec: float = 180.0
    news_holiday_sec: float = 600.0
    news_event_sec: float = 12.0
    research_active_min: int = 15
    research_after_hours_min: int = 60
    research_night_min: int = 60
    research_weekday_idle_min: int = 120
    research_idle_min: int = 360
    research_quiet_max_age_min: int = 720
    research_shock_min: int = 20
    research_cooldown_min: int = 8
    research_event_cooldown_min: int = 3
    research_breaking_cooldown_min: int = 5
    research_shock_delta_min: int = 4
    research_retry_base_sec: int = 180
    research_retry_max_sec: int = 900
    research_check_sec: float = 10.0
    publish_kv: bool = False
    use_llm: bool = True

    @classmethod
    def from_env(cls) -> SchedulerConfig:
        return cls(
            enabled=_env_bool("DESK_ENABLE_SCHEDULER", False),
            live_active_sec=_env_float("DESK_LIVE_ACTIVE_SEC", 6.0, minimum=5.0),
            live_night_sec=_env_float("DESK_LIVE_NIGHT_SEC", 12.0, minimum=8.0),
            live_idle_sec=_env_float("DESK_LIVE_IDLE_SEC", 90.0, minimum=15.0),
            live_holiday_sec=_env_float("DESK_LIVE_HOLIDAY_SEC", 600.0, minimum=60.0),
            live_event_sec=_env_float("DESK_LIVE_EVENT_SEC", 6.0, minimum=5.0),
            live_persist_sec=_env_float("DESK_LIVE_PERSIST_SEC", 30.0, minimum=10.0),
            news_active_sec=_env_float("DESK_NEWS_ACTIVE_SEC", 30.0, minimum=20.0),
            news_night_sec=_env_float("DESK_NEWS_NIGHT_SEC", 45.0, minimum=20.0),
            news_idle_sec=_env_float("DESK_NEWS_IDLE_SEC", 180.0, minimum=30.0),
            news_holiday_sec=_env_float("DESK_NEWS_HOLIDAY_SEC", 600.0, minimum=60.0),
            news_event_sec=_env_float("DESK_NEWS_EVENT_SEC", 12.0, minimum=8.0),
            research_active_min=_env_int("DESK_RESEARCH_ACTIVE_MIN", 15, minimum=5),
            research_after_hours_min=_env_int("DESK_RESEARCH_AFTER_HOURS_MIN", 60, minimum=15),
            research_night_min=_env_int("DESK_RESEARCH_NIGHT_MIN", 60, minimum=10),
            research_weekday_idle_min=_env_int("DESK_RESEARCH_WEEKDAY_IDLE_MIN", 120, minimum=15),
            research_idle_min=_env_int("DESK_RESEARCH_IDLE_MIN", 360, minimum=30),
            research_quiet_max_age_min=_env_int("DESK_RESEARCH_QUIET_MAX_AGE_MIN", 720, minimum=120),
            research_shock_min=_env_int("DESK_RESEARCH_SHOCK_MIN", 20, minimum=10),
            research_cooldown_min=_env_int("DESK_RESEARCH_COOLDOWN_MIN", 8, minimum=1),
            research_event_cooldown_min=_env_int("DESK_RESEARCH_EVENT_COOLDOWN_MIN", 3, minimum=2),
            research_breaking_cooldown_min=_env_int("DESK_RESEARCH_BREAKING_COOLDOWN_MIN", 5, minimum=3),
            research_shock_delta_min=_env_int("DESK_RESEARCH_SHOCK_DELTA_MIN", 4, minimum=3),
            research_retry_base_sec=_env_int("DESK_RESEARCH_RETRY_BASE_SEC", 180, minimum=30),
            research_retry_max_sec=_env_int("DESK_RESEARCH_RETRY_MAX_SEC", 900, minimum=60),
            research_check_sec=_env_float("DESK_RESEARCH_CHECK_SEC", 10.0, minimum=5.0),
            publish_kv=_env_bool("DESK_SCHEDULER_PUBLISH_KV", False),
            use_llm=_env_bool("DESK_SCHEDULER_USE_LLM", True),
        )


@dataclass
class ResearchRuntimeStatus:
    """Mutable runtime telemetry for background research pipeline executions."""

    running: bool = False
    last_started_at: datetime | None = None
    last_finished_at: datetime | None = None
    last_success_at: datetime | None = None
    last_status: str | None = None
    last_reason: str | None = None
    last_error: str | None = None
    consecutive_failures: int = 0
    next_retry_after: datetime | None = None
    fast_event_active: bool = False
    last_benchmarks: dict[str, float] = field(default_factory=dict)
    benchmarks_seeded_only: bool = False
    handled_breaking_ids: list[str] = field(default_factory=list)
    breaking_receipts: dict[str, str] = field(default_factory=dict)
    quiet_skips: int = 0
    last_quiet_skip_log_at: datetime | None = None


@dataclass(frozen=True)
class ResearchScheduleDecision:
    """Deterministic scheduling decision for whether a VPS research cycle should start now."""

    should_run: bool
    reason: str
    force_rebalance: bool = False
    catchup_rebalance: bool = False
    state_age_min: int | None = None
    fast_event_mode: bool = False
    event_context: str = ""
    breaking_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class MacroEventWindow:
    """Active high-impact scheduled macro release window state."""

    in_pulse_window: bool
    active_label: str = ""
    released_at_utc: datetime | None = None
    released_titles: tuple[str, ...] = ()


def _is_post_close_rebalance_due(
    state: StateResponse | None,
    now_utc: datetime,
) -> tuple[bool, bool]:
    """Return (due, catchup_rebalance) for the ET post-close governance window."""
    et = now_utc.astimezone(TZ_ET)
    if not is_us_trading_day(et.date()):
        return False, False
    close_h = get_market_close(et.date()).hour
    rebal_start = time(close_h, 30)
    rebal_native_end = time(close_h + 1, 0)
    rebal_catchup_end = time(close_h + 2, 30)
    if not (rebal_start <= et.time() < rebal_catchup_end):
        return False, False
    if _already_rebalanced_after_close(state, now_utc):
        return False, False
    return True, et.time() >= rebal_native_end


def _is_cross_market_window_due(
    state_synced_utc: datetime | None,
    now_utc: datetime,
) -> tuple[bool, str]:
    """Check weekday CST windows for APAC close (14:35) and EU open (16:05), skipping full global holidays."""
    cn = now_utc.astimezone(TZ_CN)
    if cn.weekday() >= 5 or is_us_equity_and_futures_closed(now_utc):
        return False, ""
    cn_min = cn.hour * 60 + cn.minute
    if 14 * 60 + 35 <= cn_min < 15 * 60 + 15:
        win_start = cn.replace(hour=14, minute=35, second=0, microsecond=0).astimezone(timezone.utc)
        win_reason = "cross_market_apac_close"
    elif 16 * 60 + 5 <= cn_min < 16 * 60 + 40:
        win_start = cn.replace(hour=16, minute=5, second=0, microsecond=0).astimezone(timezone.utc)
        win_reason = "cross_market_eu_open"
    else:
        return False, ""

    if state_synced_utc is None or state_synced_utc < win_start:
        return True, win_reason
    return False, ""


def _is_session_transition_window_due(
    state_synced_utc: datetime | None,
    now_utc: datetime,
    session: str,
) -> tuple[bool, str]:
    """Trigger immediate refresh right after 23/5 Night Session open (21:05 ET) or Pre-Market open (04:05 ET)."""
    et = now_utc.astimezone(TZ_ET)
    et_min = et.hour * 60 + et.minute
    if session == "NIGHT_SESSION" and 21 * 60 + 5 <= et_min < 21 * 60 + 40:
        win_start = et.replace(hour=21, minute=5, second=0, microsecond=0).astimezone(timezone.utc)
        win_reason = "night_session_open"
    elif session == "PRE_MARKET" and 4 * 60 + 5 <= et_min < 4 * 60 + 35:
        win_start = et.replace(hour=4, minute=5, second=0, microsecond=0).astimezone(timezone.utc)
        win_reason = "premarket_open"
    else:
        return False, ""
    if state_synced_utc is None or state_synced_utc < win_start:
        return True, win_reason
    return False, ""


def parse_calendar_event_utc(ev: CalendarEvent | Any) -> datetime | None:
    """Parse CalendarEvent (`day='YYYY-MM-DD'`, `time='08:30 ET (北京时间 12-04 21:30)'`) into UTC."""
    raw_day = str(getattr(ev, "day", "") or "").strip()
    raw_time = str(getattr(ev, "time", "") or "").strip()
    if not raw_day or not raw_time:
        return None
    try:
        ev_date = date.fromisoformat(raw_day[:10])
    except ValueError:
        return None

    m_et = _ET_HM_RE.search(raw_time)
    if m_et:
        hh, mm = int(m_et.group(1)), int(m_et.group(2))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return datetime(ev_date.year, ev_date.month, ev_date.day, hh, mm, tzinfo=TZ_ET).astimezone(timezone.utc)

    if "UTC+8" in raw_time or "北京时间" in raw_time:
        m_cn = _CN_MDHM_RE.search(raw_time)
        if m_cn:
            hh, mm = int(m_cn.group(3)), int(m_cn.group(4))
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                month = int(m_cn.group(1)) if m_cn.group(1) else ev_date.month
                day = int(m_cn.group(2)) if m_cn.group(2) else ev_date.day
                if month == 1 and ev_date.month == 12:
                    year = ev_date.year + 1
                elif month == 12 and ev_date.month == 1:
                    year = ev_date.year - 1
                else:
                    year = ev_date.year
                try:
                    return datetime(year, month, day, hh, mm, tzinfo=TZ_CN).astimezone(timezone.utc)
                except ValueError:
                    return None
    return None


def _is_high_impact_calendar_event(ev: CalendarEvent | Any) -> bool:
    title = str(getattr(ev, "title", "") or "")
    time_str = str(getattr(ev, "time", "") or "")
    tag = str(getattr(ev, "tag", "") or "")
    tone = str(getattr(ev, "tone", "") or "")
    combined = f"{title} {time_str} {tag}"
    if _CAL_PLACEHOLDER_RE.search(combined):
        return False
    return tone == "terra" or bool(_HIGH_IMPACT_CAL_RE.search(title))


def get_active_macro_event_window(
    state: StateResponse | None,
    now_utc: datetime,
    *,
    synced_utc: datetime | None = None,
) -> MacroEventWindow:
    """Detect whether `now_utc` falls inside a high-impact macro release pulse window (T-90s..T+10m)."""
    if state is None:
        return MacroEventWindow(in_pulse_window=False)
    cal = getattr(state, "calendar", None) or []
    if not cal:
        return MacroEventWindow(in_pulse_window=False)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    in_pulse = False
    pulse_labels: list[str] = []
    released_groups: dict[datetime, list[str]] = {}

    for ev in cal:
        if not _is_high_impact_calendar_event(ev):
            continue
        ev_utc = parse_calendar_event_utc(ev)
        if ev_utc is None:
            continue
        delta_sec = (now_utc - ev_utc).total_seconds()
        title = str(getattr(ev, "title", "") or "").strip()
        if -90.0 <= delta_sec <= 600.0:
            in_pulse = True
            if title and title not in pulse_labels:
                pulse_labels.append(title)
        if 30.0 <= delta_sec <= 900.0:
            if synced_utc is None or synced_utc < ev_utc + timedelta(seconds=15):
                released_groups.setdefault(ev_utc, []).append(title)

    if released_groups:
        earliest_ts = min(released_groups.keys())
        titles = tuple(dict.fromkeys(t for t in released_groups[earliest_ts] if t))
        return MacroEventWindow(
            in_pulse_window=True,
            active_label=" / ".join(pulse_labels[:2] or titles[:2]),
            released_at_utc=earliest_ts,
            released_titles=titles,
        )

    return MacroEventWindow(
        in_pulse_window=in_pulse,
        active_label=" / ".join(pulse_labels[:2]),
    )


def _has_post_release_news(news: NewsResponse | None, release_utc: datetime) -> bool:
    if news is None or not news.items:
        return False
    floor_utc = release_utc - timedelta(seconds=59)
    for it in news.items[:15]:
        if _BREAKING_EXCLUDE_RE.search(it.title or ""):
            continue
        pub_utc = parse_cn_timestamp_utc(it.pubDate)
        if pub_utc is None or pub_utc < floor_utc:
            continue
        if getattr(it, "importance", 1) >= 2 or it.tag == "宏观利率" or _US_MACRO_ACTUAL_RE.search(it.title):
            return True
    return False


def _is_breaking_wire_item(item: Any, *, us_markets_closed: bool = False) -> bool:
    title = str(getattr(item, "title", "") or "").strip()
    summary = str(getattr(item, "summary", "") or "").strip()
    tag = str(getattr(item, "tag", "") or "").strip()
    imp = int(getattr(item, "importance", 1) or 1)
    if not title or _BREAKING_EXCLUDE_RE.search(title):
        return False
    combined = f"{title} {summary}"
    if us_markets_closed:
        # While BOTH US equities and CME futures are shut (weekends / global holidays),
        # pure-crypto wiggles must not trigger fast_event_mode full-prompt DeepSeek runs.
        has_non_crypto = (
            bool(_NON_CRYPTO_US_SHOCK_SUBJECT_RE.search(combined))
            or bool(_US_MACRO_ACTUAL_RE.search(combined))
            or tag in {"宏观利率", "AI与算力", "电力基建", "能源大宗", "并购监管", "全市场宏观"}
        )
        if not has_non_crypto:
            return False
    if imp >= 3:
        allowed_tags = (
            {"宏观利率", "AI与算力", "电力基建", "能源大宗", "并购监管", "全市场宏观"}
            if us_markets_closed
            else {"宏观利率", "AI与算力", "电力基建", "能源大宗", "并购监管", "加密联动", "全市场宏观"}
        )
        subj_re = _NON_CRYPTO_US_SHOCK_SUBJECT_RE if us_markets_closed else _US_SHOCK_SUBJECT_RE
        return tag in allowed_tags or bool(subj_re.search(combined))
    if imp >= 2:
        if _US_MACRO_ACTUAL_RE.search(title):
            return True
        subj_re = _NON_CRYPTO_US_SHOCK_SUBJECT_RE if us_markets_closed else _US_SHOCK_SUBJECT_RE
        if _US_SHOCK_VERB_RE.search(combined) and subj_re.search(combined):
            return True
    return False


def _detect_breaking_wire_trigger(
    news: NewsResponse | None,
    synced_utc: datetime | None,
    status: ResearchRuntimeStatus,
    now_utc: datetime,
) -> tuple[tuple[str, ...], str]:
    """Detect unhandled high-impact breaking US/macro news published in the last 12 minutes."""
    if news is None or not news.items:
        return (), ""
    us_closed = is_us_equity_and_futures_closed(now_utc)
    handled = set(status.handled_breaking_ids)
    hits: list[str] = []
    ids: list[str] = []
    for item in news.items[:15]:
        if not item.event_id or item.event_id in handled or item.event_id in ids:
            continue
        if not _is_breaking_wire_item(item, us_markets_closed=us_closed):
            continue
        pub_utc = parse_cn_timestamp_utc(item.pubDate)
        if pub_utc is None:
            continue
        age_sec = (now_utc - pub_utc).total_seconds()
        if not (-60.0 <= age_sec <= 720.0):
            continue
        if synced_utc is not None and pub_utc < synced_utc - timedelta(seconds=59):
            continue
        ids.append(item.event_id)
        hits.append(item.title)
        if len(hits) >= 3:
            break
    if not hits:
        return (), ""
    return tuple(ids), "；".join(hits)


_QUIET_EXTRA_BENCHMARKS: frozenset[str] = frozenset({"BTC-USD"})


def extract_benchmark_prices(live: LiveResponse | None) -> dict[str, float]:
    """Snapshot key cross-asset benchmark prices for shock delta and quiet-skip detection."""
    if live is None or not live.quotes:
        return {}
    tracked = {sym for sym, _, _, _ in _BENCHMARK_DELTA_RULES} | _QUIET_EXTRA_BENCHMARKS
    out: dict[str, float] = {}
    for q in live.quotes:
        if q.sym in tracked and q.price is not None and q.price > 0:
            out[q.sym] = float(q.price)
    return out


def _detect_cross_asset_delta_shock(
    live: LiveResponse | None,
    prev_benchmarks: dict[str, float] | None,
    session: str,
) -> tuple[bool, str]:
    """Detect acute incremental moves across futures, 10Y yield, TLT, gold, DXY, and VIX since last cycle."""
    if live is None or not live.quotes or not prev_benchmarks:
        return False, ""
    if session not in {"NIGHT_SESSION", "PRE_MARKET", "INTRADAY", "AFTER_HOURS"}:
        return False, ""
    cur = extract_benchmark_prices(live)
    alerts: list[str] = []
    for sym, mode, thresh, min_abs in _BENCHMARK_DELTA_RULES:
        prev_px = prev_benchmarks.get(sym)
        cur_px = cur.get(sym)
        if prev_px is None or cur_px is None or prev_px <= 0:
            continue
        diff = cur_px - prev_px
        pct = (diff / prev_px) * 100.0
        if mode == "abs":
            if abs(diff) >= thresh:
                bps = int(round(diff * 100))
                alerts.append(f"{sym} {bps:+d}bp ({prev_px:.2f}→{cur_px:.2f})")
        elif mode == "vix":
            if abs(pct) >= thresh and abs(diff) >= min_abs:
                alerts.append(f"{sym} {pct:+.1f}% ({prev_px:.2f}→{cur_px:.2f})")
        else:
            if abs(pct) >= thresh:
                alerts.append(f"{sym} {pct:+.2f}%")
    if not alerts:
        return False, ""
    return True, "跨资产瞬时异动: " + ", ".join(alerts[:3])


def _is_transition_window_imminent(now_utc: datetime, lead_min: int = 20) -> str | None:
    """Return upcoming US session-open transition window if one starts within `lead_min` minutes (prevents 21:00+21:05 collision)."""
    et = now_utc.astimezone(TZ_ET)
    et_min = et.hour * 60 + et.minute
    # Before 21:05 ET night_session_open (only when the next calendar day is an actual US trading day)
    if (
        et.weekday() in (0, 1, 2, 3, 6)
        and is_us_trading_day(et.date() + timedelta(days=1))
        and (21 * 60 + 5 - lead_min) <= et_min < (21 * 60 + 5)
    ):
        return "night_session_open"
    # Before 04:05 ET premarket_open (US trading days)
    if is_us_trading_day(et.date()) and (4 * 60 + 5 - lead_min) <= et_min < (4 * 60 + 5):
        return "premarket_open"
    return None


def _has_material_quiet_delta(
    live: LiveResponse | None,
    news: NewsResponse | None,
    prev_benchmarks: dict[str, float] | None,
    synced_utc: datetime | None,
    *,
    now_utc: datetime | None = None,
) -> tuple[bool, bool]:
    """Check whether market benchmarks or US-relevant important news changed materially since last synthesis.

    Returns `(can_evaluate, has_material_change)`. When live/prev_benchmarks are absent (e.g. cold
    start or unit tests without live snapshot), returns `(False, True)` so routine cadence runs normally.
    """
    if live is None or not live.quotes or not prev_benchmarks:
        return False, True

    us_closed = is_us_equity_and_futures_closed(now_utc) if now_utc is not None else False
    qmap = {q.sym: q for q in live.quotes if q.price is not None and q.price > 0}
    compared = 0
    # Tighter quiet-skip thresholds than shock triggers: skip LLM ONLY when truly flat
    quiet_rules: tuple[tuple[str, str, float], ...] = (
        ("NQ=F", "pct", 0.35),
        ("ES=F", "pct", 0.30),
        ("^TNX", "abs", 0.03),
        ("^VIX", "abs", 0.45),
        ("GC=F", "pct", 0.50),
        ("BTC-USD", "pct", 1.20),
    )
    for sym, mode, thresh in quiet_rules:
        prev_px = prev_benchmarks.get(sym)
        q = qmap.get(sym)
        if prev_px is None or prev_px <= 0 or q is None or q.price is None:
            continue
        compared += 1
        diff = q.price - prev_px
        if mode == "abs":
            if abs(diff) >= thresh:
                return True, True
        else:
            pct = (diff / prev_px) * 100.0
            if abs(pct) >= thresh:
                return True, True

    if compared == 0:
        return False, True

    # Only wake on truly US-relevant high-importance wires (canonical tags imported from news_aggregator)
    from src.ingestion.news_aggregator import US_MATERIAL_WAKE_TAGS

    _QUIET_WAKE_TAGS = US_MATERIAL_WAKE_TAGS
    if news is not None and news.items and synced_utc is not None:
        for item in news.items[:40]:
            imp = int(getattr(item, "importance", 1) or 1)
            if imp < 2:
                continue
            title = str(getattr(item, "title", "") or "")
            summary = str(getattr(item, "summary", "") or "")
            combined = f"{title} {summary}"
            if _BREAKING_EXCLUDE_RE.search(title):
                continue
            tag = str(getattr(item, "tag", "") or "")
            if us_closed:
                has_non_crypto_us = (
                    (tag in _QUIET_WAKE_TAGS and tag != "加密联动")
                    or bool(_NON_CRYPTO_US_SHOCK_SUBJECT_RE.search(combined))
                    or bool(_US_MACRO_ACTUAL_RE.search(combined))
                )
                if not has_non_crypto_us:
                    continue
            is_us_relevant = (
                imp >= 3
                or tag in _QUIET_WAKE_TAGS
                or bool(_US_SHOCK_SUBJECT_RE.search(combined))
                or bool(_US_MACRO_ACTUAL_RE.search(combined))
            )
            if not is_us_relevant:
                continue
            pub_dt = parse_cn_timestamp_utc(getattr(item, "pubDate", None))
            if pub_dt is not None and pub_dt > synced_utc + timedelta(seconds=30):
                return True, True

    return True, False


def _has_material_live_shock(live: LiveResponse | None, session: str) -> bool:
    """Detect acute cross-market or overnight benchmark dislocations worthy of early research acceleration."""
    if live is None or not live.quotes:
        return False
    if session not in {"NIGHT_SESSION", "PRE_MARKET", "INTRADAY", "AFTER_HOURS"}:
        return False
    qmap = {q.sym: q for q in live.quotes}
    for sym, thresh in (("NQ=F", 2.0), ("ES=F", 1.4)):
        q = qmap.get(sym)
        if q and q.chg is not None and abs(q.chg) >= thresh:
            return True
    if session in {"NIGHT_SESSION", "PRE_MARKET"}:
        for sym, thresh in (("QQQ", 2.0), ("SPY", 1.5)):
            q = qmap.get(sym)
            if q and q.ahSession == session and q.ahChg is not None and abs(q.ahChg) >= thresh:
                return True
    return False


def evaluate_research_due(
    state: StateResponse | None,
    status: ResearchRuntimeStatus,
    now_utc: datetime,
    config: SchedulerConfig | None = None,
    *,
    live: LiveResponse | None = None,
    news: NewsResponse | None = None,
    prev_benchmarks: dict[str, float] | None = None,
) -> ResearchScheduleDecision:
    """Decide whether the background research pipeline should execute at `now_utc`."""
    cfg = config or SchedulerConfig()
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    synced_utc = parse_cn_timestamp_utc(state.serverSyncedAt) if state is not None else None
    age_sec = (now_utc - synced_utc).total_seconds() if synced_utc is not None else None
    state_age_min = max(0, int(round(age_sec / 60.0))) if age_sec is not None and age_sec >= 0 else None

    if status.running:
        return ResearchScheduleDecision(False, "already_running", state_age_min=state_age_min)

    if status.next_retry_after is not None and now_utc < status.next_retry_after:
        return ResearchScheduleDecision(False, "failure_backoff", state_age_min=state_age_min)

    since_start = (
        (now_utc - status.last_started_at).total_seconds()
        if (status.last_started_at is not None and status.consecutive_failures == 0)
        else None
    )

    if state is None:
        if since_start is not None and 0 <= since_start < cfg.research_cooldown_min * 60:
            return ResearchScheduleDecision(False, "cooldown", state_age_min=state_age_min)
        return ResearchScheduleDecision(True, "cold_start", state_age_min=None)

    session = get_market_session(now_utc)

    # Priority 1 (Event Pulse): Scheduled high-impact macro release landed (e.g. NFP/CPI/PCE/FOMC).
    ev_win = get_active_macro_event_window(state, now_utc, synced_utc=synced_utc)
    if ev_win.released_at_utc is not None:
        elapsed_since_ev = (now_utc - ev_win.released_at_utc).total_seconds()
        already_started_post_ev = (
            status.last_started_at is not None
            and status.consecutive_failures == 0
            and status.last_started_at >= ev_win.released_at_utc
            and since_start is not None
            and since_start < cfg.research_event_cooldown_min * 60
        )
        if not already_started_post_ev:
            if elapsed_since_ev >= 70.0 or (elapsed_since_ev >= 30.0 and _has_post_release_news(news, ev_win.released_at_utc)):
                ev_desc = "重大宏观数据公布: " + " / ".join(ev_win.released_titles[:3])
                return ResearchScheduleDecision(
                    True,
                    "macro_event_release",
                    state_age_min=state_age_min,
                    fast_event_mode=True,
                    event_context=ev_desc,
                )

    # Priority 2 (Event Pulse): High-impact unplanned breaking news wire (WSCN score=3 or US macro/black-swan score=2).
    breaking_ok, breaking_ctx = _detect_breaking_wire_trigger(news, synced_utc, status, now_utc)
    if breaking_ok:
        brk_cool_sec = cfg.research_breaking_cooldown_min * 60
        if since_start is None or since_start < 0 or since_start >= brk_cool_sec:
            if age_sec is None or age_sec < 0 or age_sec >= cfg.research_event_cooldown_min * 60:
                return ResearchScheduleDecision(
                    True,
                    "breaking_wire_trigger",
                    state_age_min=state_age_min,
                    fast_event_mode=True,
                    event_context="重磅突发快讯: " + breaking_ctx,
                    breaking_ids=breaking_ok,
                )

    # Priority 3 (Event Pulse): Incremental cross-asset delta shock (10Y yield >=6bp, NQ >=1.1%, VIX >=8%, etc.).
    eff_benchmarks = prev_benchmarks if prev_benchmarks is not None else status.last_benchmarks
    delta_shock_ok, delta_shock_ctx = _detect_cross_asset_delta_shock(live, eff_benchmarks, session)
    if delta_shock_ok:
        delta_cool_sec = cfg.research_shock_delta_min * 60
        if (since_start is None or since_start < 0 or since_start >= delta_cool_sec) and (
            age_sec is None or age_sec < 0 or age_sec >= delta_cool_sec
        ):
            return ResearchScheduleDecision(
                True,
                "macro_shock_delta",
                state_age_min=state_age_min,
                fast_event_mode=True,
                event_context=delta_shock_ctx,
            )

    # Routine guard against runaway loops if state timestamp parsing ever lags behind a recent successful finish.
    if since_start is not None and 0 <= since_start < cfg.research_cooldown_min * 60:
        return ResearchScheduleDecision(False, "cooldown", state_age_min=state_age_min)

    rebal_due, is_catchup = _is_post_close_rebalance_due(state, now_utc)
    if rebal_due:
        return ResearchScheduleDecision(
            True,
            "post_close_rebalance_catchup" if is_catchup else "post_close_rebalance",
            force_rebalance=False,
            catchup_rebalance=is_catchup,
            state_age_min=state_age_min,
        )

    cross_due, cross_reason = _is_cross_market_window_due(synced_utc, now_utc)
    if cross_due:
        if (
            session == "HOLIDAY"
            and (prev_benchmarks is not None or not status.benchmarks_seeded_only)
            and age_sec is not None
            and 0 <= age_sec < cfg.research_quiet_max_age_min * 60
        ):
            can_eval_hol, has_delta_hol = _has_material_quiet_delta(
                live, news, eff_benchmarks, synced_utc, now_utc=now_utc
            )
            if can_eval_hol and not has_delta_hol:
                return ResearchScheduleDecision(False, "idle_no_material_delta", state_age_min=state_age_min)
        return ResearchScheduleDecision(True, cross_reason, state_age_min=state_age_min)

    trans_due, trans_reason = _is_session_transition_window_due(synced_utc, now_utc, session)
    if trans_due:
        return ResearchScheduleDecision(True, trans_reason, state_age_min=state_age_min)

    if session in {"NIGHT_SESSION", "PRE_MARKET", "INTRADAY", "AFTER_HOURS"} and _has_material_live_shock(live, session):
        if age_sec is None or age_sec < 0 or age_sec >= max(cfg.research_cooldown_min, cfg.research_shock_min) * 60:
            return ResearchScheduleDecision(True, "shock_move_refresh", state_age_min=state_age_min)

    active = session in {"PRE_MARKET", "INTRADAY"}
    is_after_hours = session == "AFTER_HOURS"
    is_night = session == "NIGHT_SESSION"
    et = now_utc.astimezone(TZ_ET)
    is_workday = is_us_trading_day(et.date())
    max_age_min = (
        cfg.research_active_min
        if active
        else (
            cfg.research_after_hours_min
            if is_after_hours
            else (
                cfg.research_night_min
                if is_night
                else (cfg.research_weekday_idle_min if is_workday else cfg.research_idle_min)
            )
        )
    )
    if age_sec is None or age_sec < 0 or age_sec >= max_age_min * 60:
        # Avoid back-to-back duplicate LLM spend right before a scheduled transition window (e.g. 21:00 -> 21:05 ET).
        if not active:
            imminent_win = _is_transition_window_imminent(now_utc)
            if imminent_win is not None:
                return ResearchScheduleDecision(False, f"defer_for_{imminent_win}", state_age_min=state_age_min)

        # Zero-delta cost-saving gate for flat AFTER_HOURS / NIGHT_SESSION / OFF_HOURS / HOLIDAY periods:
        # If all major cross-asset benchmarks barely moved and no new US-relevant important news arrived,
        # skip redundant LLM spend up to `research_quiet_max_age_min` (default 12h heartbeat).
        # Never apply zero-delta skip when benchmarks were only seeded from current live.json on
        # process startup (would fabricate 0% delta and suppress stale state for up to 12h).
        quiet_benchmarks_valid = (
            prev_benchmarks is not None or not status.benchmarks_seeded_only
        )
        quiet_eligible = not active
        if quiet_eligible and quiet_benchmarks_valid and age_sec is not None and 0 <= age_sec < cfg.research_quiet_max_age_min * 60:
            can_eval, has_delta = _has_material_quiet_delta(
                live, news, eff_benchmarks, synced_utc, now_utc=now_utc
            )
            if can_eval and not has_delta:
                return ResearchScheduleDecision(False, "idle_no_material_delta", state_age_min=state_age_min)

        reason = (
            f"active_{cfg.research_active_min}m_due"
            if active
            else (
                f"after_hours_{cfg.research_after_hours_min}m_due"
                if is_after_hours
                else (
                    f"night_{cfg.research_night_min}m_due"
                    if is_night
                    else (f"weekday_{cfg.research_weekday_idle_min}m_due" if is_workday else f"idle_{cfg.research_idle_min}m_due")
                )
            )
        )
        return ResearchScheduleDecision(True, reason, state_age_min=state_age_min)

    return ResearchScheduleDecision(False, "fresh", state_age_min=state_age_min)


class DeskScheduler:
    """In-process asyncio scheduler keeping live quotes, news, and research fresh 24/7."""

    def __init__(
        self,
        *,
        config: SchedulerConfig,
        refresh_live_cb: Callable[[bool], Awaitable[None]],
        refresh_news_cb: Callable[[], Awaitable[None]],
        load_state_cb: Callable[[], StateResponse | None],
        run_research_cb: Callable[..., Awaitable[dict[str, object]]],
        load_live_cb: Callable[[], LiveResponse | None] | None = None,
        load_news_cb: Callable[[], NewsResponse | None] | None = None,
    ) -> None:
        self.config = config
        self._refresh_live_cb = refresh_live_cb
        self._refresh_news_cb = refresh_news_cb
        self._load_state_cb = load_state_cb
        self._load_live_cb = load_live_cb
        self._load_news_cb = load_news_cb
        self._run_research_cb = run_research_cb
        self.status = ResearchRuntimeStatus()
        self._tasks: list[asyncio.Task[None]] = []
        self._stop_event = asyncio.Event()
        self._research_wake_event = asyncio.Event()
        self._research_lock = asyncio.Lock()
        self._last_live_persist_mono: float = 0.0

    @property
    def is_running(self) -> bool:
        return any(not t.done() for t in self._tasks)

    def _seed_benchmarks_if_empty(self) -> None:
        if not self.status.last_benchmarks and self._load_live_cb is not None:
            live = self._load_live_cb()
            snap = extract_benchmark_prices(live)
            if snap:
                self.status.last_benchmarks = snap
                self.status.benchmarks_seeded_only = True

    def _record_breaking(self, ids: tuple[str, ...], phase: str) -> None:
        receipts = self.status.breaking_receipts
        for key in ids:
            receipts.pop(key, None)
            receipts[key] = phase
        while len(receipts) > 40:
            receipts.pop(next(iter(receipts)))
        if phase == "completed":
            self.status.handled_breaking_ids = list(dict.fromkeys(
                [*self.status.handled_breaking_ids, *ids]))[-200:]

    def _observe_breaking(self, decision, news, state, now_utc) -> None:
        # Only the exact events admitted by the scheduling decision can be queued.
        receipts = self.status.breaking_receipts
        for key in list(receipts):
            if receipts[key] in {"cooldown", "queued"}:
                del receipts[key]
        if decision.breaking_ids:
            self._record_breaking(decision.breaking_ids, "queued")
            return
        synced = parse_cn_timestamp_utc(state.serverSyncedAt) if state is not None else None
        ids, _ = _detect_breaking_wire_trigger(news, synced, self.status, now_utc)
        last = self.status.last_started_at
        if ids and (decision.reason == "failure_backoff"
                    or (last and 0 <= (now_utc - last).total_seconds() < self.config.research_breaking_cooldown_min * 60)
                    or (synced and 0 <= (now_utc - synced).total_seconds() < self.config.research_event_cooldown_min * 60)):
            self._record_breaking(ids, "cooldown")

    def _is_event_pulse_active(self, now_utc: datetime | None = None) -> MacroEventWindow:
        ts = now_utc or datetime.now(timezone.utc)
        state = self._load_state_cb()
        synced = parse_cn_timestamp_utc(state.serverSyncedAt) if state is not None else None
        return get_active_macro_event_window(state, ts, synced_utc=synced)

    def _wake_research_if_event_due(self) -> None:
        if self.status.running or self._research_lock.locked():
            return
        now_utc = datetime.now(timezone.utc)
        state = self._load_state_cb()
        live = self._load_live_cb() if self._load_live_cb is not None else None
        news = self._load_news_cb() if self._load_news_cb is not None else None
        decision = evaluate_research_due(
            state,
            self.status,
            now_utc,
            self.config,
            live=live,
            news=news,
        )
        self._observe_breaking(decision, news, state, now_utc)
        if decision.should_run and decision.fast_event_mode:
            self._research_wake_event.set()

    def start(self) -> None:
        if not self.config.enabled or self.is_running:
            return
        self._stop_event.clear()
        self._research_wake_event.clear()
        self._seed_benchmarks_if_empty()
        self._tasks = [
            asyncio.create_task(self._live_loop(), name="desk-live-loop"),
            asyncio.create_task(self._news_loop(), name="desk-news-loop"),
            asyncio.create_task(self._research_loop(), name="desk-research-loop"),
        ]
        logger.info(
            "VPS DeskScheduler started (live=%ss/%ss/%ss event=%ss, news=%ss/%ss/%ss event=%ss, research=%sm/%sm/%sm/%sm)",
            int(self.config.live_active_sec),
            int(self.config.live_night_sec),
            int(self.config.live_idle_sec),
            int(self.config.live_event_sec),
            int(self.config.news_active_sec),
            int(self.config.news_night_sec),
            int(self.config.news_idle_sec),
            int(self.config.news_event_sec),
            self.config.research_active_min,
            self.config.research_night_min,
            self.config.research_weekday_idle_min,
            self.config.research_idle_min,
        )

    async def stop(self) -> None:
        self._stop_event.set()
        self._research_wake_event.set()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []

    async def _sleep_or_stop(self, seconds: float) -> bool:
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=max(0.5, seconds))
            return True
        except asyncio.TimeoutError:
            return False

    async def _wait_research_tick(self, seconds: float) -> bool:
        """Wait up to `seconds`, returning early if woken by an event pulse or stop signal."""
        if self._stop_event.is_set():
            return True
        stop_task = asyncio.create_task(self._stop_event.wait())
        wake_task = asyncio.create_task(self._research_wake_event.wait())
        try:
            done, pending = await asyncio.wait(
                {stop_task, wake_task},
                timeout=max(0.5, seconds),
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            if wake_task in done:
                self._research_wake_event.clear()
            return self._stop_event.is_set()
        except asyncio.CancelledError:
            stop_task.cancel()
            wake_task.cancel()
            raise

    async def _live_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._stop_event.is_set():
            now_mono = loop.time()
            try:
                session = get_market_session(datetime.now(timezone.utc))
                should_persist = (
                    session in {"PRE_MARKET", "AFTER_HOURS", "NIGHT_SESSION", "TRANSITION_PAUSE"}
                    or self._last_live_persist_mono == 0.0
                    or (now_mono - self._last_live_persist_mono) >= self.config.live_persist_sec
                )
                await self._refresh_live_cb(should_persist)
                if should_persist:
                    self._last_live_persist_mono = now_mono
                self._seed_benchmarks_if_empty()
                self._wake_research_if_event_due()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Background live refresh error: %s", exc)

            ev_win = self._is_event_pulse_active()
            now_dt = datetime.now(timezone.utc)
            delay = self._live_sleep_seconds(now_dt, in_pulse_window=ev_win.in_pulse_window)
            if await self._sleep_or_stop(max(1.0, delay - (loop.time() - now_mono))):
                break

    def _live_sleep_seconds(self, now_dt: datetime, *, in_pulse_window: bool = False) -> float:
        session = get_market_session(now_dt)
        if in_pulse_window:
            return min(12.0, self.config.live_event_sec) if session in {
                "NIGHT_SESSION", "PRE_MARKET", "AFTER_HOURS", "TRANSITION_PAUSE"
            } else self.config.live_event_sec
        if session in {"PRE_MARKET", "INTRADAY", "AFTER_HOURS"}:
            return min(12.0, self.config.live_active_sec) if session != "INTRADAY" else self.config.live_active_sec
        if session in {"NIGHT_SESSION", "TRANSITION_PAUSE"}:
            return min(12.0, self.config.live_night_sec)
        if session == "HOLIDAY" or is_us_equity_and_futures_closed(now_dt):
            return self.config.live_holiday_sec
        return self.config.live_idle_sec

    def _news_sleep_seconds(self, now_dt: datetime, *, in_pulse_window: bool = False) -> float:
        session = get_market_session(now_dt)
        if in_pulse_window:
            return self.config.news_event_sec
        if session in {"PRE_MARKET", "INTRADAY", "AFTER_HOURS"}:
            return self.config.news_active_sec
        if session == "NIGHT_SESSION":
            return self.config.news_night_sec
        if session == "HOLIDAY" or is_us_equity_and_futures_closed(now_dt):
            return self.config.news_holiday_sec
        return self.config.news_idle_sec

    async def _news_loop(self) -> None:
        # Stagger slightly behind live warm-up on boot.
        if await self._sleep_or_stop(2.0):
            return
        while not self._stop_event.is_set():
            try:
                await self._refresh_news_cb()
                self._wake_research_if_event_due()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Background news refresh error: %s", exc)

            ev_win = self._is_event_pulse_active()
            now_dt = datetime.now(timezone.utc)
            delay = self._news_sleep_seconds(now_dt, in_pulse_window=ev_win.in_pulse_window)
            if await self._sleep_or_stop(delay):
                break

    async def execute_research_once(
        self,
        *,
        reason: str,
        force_rebalance: bool = False,
        catchup_rebalance: bool = False,
        fast_event_mode: bool = False,
        event_context: str = "",
        breaking_ids: tuple[str, ...] = (),
    ) -> bool:
        """Run one serialized research cycle and update runtime telemetry."""
        if self._research_lock.locked():
            return False
        async with self._research_lock:
            now_start = datetime.now(timezone.utc)
            self.status.running = True
            self._record_breaking(breaking_ids, "running")
            self.status.fast_event_active = bool(fast_event_mode)
            self.status.last_started_at = now_start
            self.status.last_reason = reason
            logger.info(
                "Starting background research pipeline (reason=%s, fast_event=%s, force_rebalance=%s, catchup=%s)",
                reason,
                fast_event_mode,
                force_rebalance,
                catchup_rebalance,
            )
            try:
                # Decide callback compatibility before execution. A TypeError raised inside
                # research must not cause a second paid request or an unrelated success receipt.
                args = (reason, force_rebalance, catchup_rebalance)
                options = {"fast_event_mode": fast_event_mode, "event_context": event_context}
                try:
                    inspect.signature(self._run_research_cb).bind(*args, **options)
                except TypeError:
                    options = {}
                summary = await self._run_research_cb(*args, **options)
                now_done = datetime.now(timezone.utc)
                self.status.last_finished_at = now_done
                self.status.last_success_at = now_done
                self.status.last_status = f"ok:{summary.get('engine_mode', 'unknown')}"
                self.status.last_error = None
                self.status.consecutive_failures = 0
                self.status.next_retry_after = None
                if self._load_live_cb is not None:
                    snap = extract_benchmark_prices(self._load_live_cb())
                    if snap:
                        self.status.last_benchmarks = snap
                        self.status.benchmarks_seeded_only = False
                self._record_breaking(breaking_ids, "completed")
                logger.info(
                    "Background research succeeded (reason=%s, fast_event=%s, mode=%s, model=%s, audit=%s/%s)",
                    reason,
                    fast_event_mode,
                    summary.get("engine_mode"),
                    summary.get("model_used"),
                    summary.get("audit_passed"),
                    summary.get("audit_total"),
                )
                return True
            except asyncio.CancelledError:
                self._record_breaking(breaking_ids, "failed")
                raise
            except Exception as exc:
                self._record_breaking(breaking_ids, "failed")
                now_fail = datetime.now(timezone.utc)
                self.status.last_finished_at = now_fail
                self.status.last_status = "error"
                self.status.last_error = f"{type(exc).__name__}: {str(exc)[:240]}"
                self.status.consecutive_failures += 1
                backoff = min(
                    self.config.research_retry_max_sec,
                    self.config.research_retry_base_sec * (2 ** (self.status.consecutive_failures - 1)),
                )
                self.status.next_retry_after = now_fail + timedelta(seconds=backoff)
                logger.exception(
                    "Background research failed (attempt=%d, retry in %ds): %s",
                    self.status.consecutive_failures,
                    backoff,
                    exc,
                )
                return False
            finally:
                self.status.running = False
                self.status.fast_event_active = False

    def trigger_research_background(
        self,
        *,
        reason: str = "manual_api",
        force_rebalance: bool = False,
        fast_event_mode: bool = False,
    ) -> bool:
        """Schedule an immediate background research cycle if none is currently running."""
        if self._research_lock.locked() or self.status.running:
            return False
        asyncio.create_task(
            self.execute_research_once(
                reason=reason,
                force_rebalance=force_rebalance,
                catchup_rebalance=False,
                fast_event_mode=fast_event_mode,
            ),
            name=f"desk-research-{reason}",
        )
        return True

    async def _research_loop(self) -> None:
        # Let live/news warm up first on cold boot.
        if await self._sleep_or_stop(5.0):
            return
        while not self._stop_event.is_set():
            try:
                now_utc = datetime.now(timezone.utc)
                state = self._load_state_cb()
                live = self._load_live_cb() if self._load_live_cb is not None else None
                news = self._load_news_cb() if self._load_news_cb is not None else None
                self._seed_benchmarks_if_empty()
                decision = evaluate_research_due(
                    state,
                    self.status,
                    now_utc,
                    self.config,
                    live=live,
                    news=news,
                )
                self._observe_breaking(decision, news, state, now_utc)
                if decision.should_run:
                    await self.execute_research_once(
                        reason=decision.reason,
                        force_rebalance=decision.force_rebalance,
                        catchup_rebalance=decision.catchup_rebalance,
                        fast_event_mode=decision.fast_event_mode,
                        event_context=decision.event_context,
                        breaking_ids=decision.breaking_ids,
                    )
                elif decision.reason == "idle_no_material_delta":
                    last_log = self.status.last_quiet_skip_log_at
                    if last_log is None or (now_utc - last_log).total_seconds() >= 900.0:
                        self.status.quiet_skips += 1
                        self.status.last_quiet_skip_log_at = now_utc
                        logger.info(
                            "Quiet-skip routine research (reason=idle_no_material_delta, age=%sm, quiet_skips=%d)",
                            decision.state_age_min,
                            self.status.quiet_skips,
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Research scheduler tick error: %s", exc)

            if await self._wait_research_tick(self.config.research_check_sec):
                break

    def snapshot_telemetry(self) -> dict[str, object]:
        st = self.status
        ev_win = self._is_event_pulse_active()
        return {
            "schedulerEnabled": bool(self.config.enabled),
            "pipelineRunning": bool(st.running),
            "breakingReceipts": dict(st.breaking_receipts),
            "fastEventMode": bool(st.fast_event_active),
            "eventPulseActive": bool(ev_win.in_pulse_window),
            "eventPulseLabel": ev_win.active_label or None,
            "lastPipelineAt": format_utc_iso(st.last_finished_at) if st.last_finished_at else None,
            "lastPipelineStatus": st.last_status,
            "lastPipelineReason": st.last_reason,
            "lastPipelineError": st.last_error,
            "quietSkipsCount": int(st.quiet_skips),
        }
