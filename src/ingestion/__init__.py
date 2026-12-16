"""M2 Data Ingestion Engine for Stock Trading Desk v2.0."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import math
import re
from typing import Any
from zoneinfo import ZoneInfo

from src.config import SYMBOL_SPEC_MAP, TZ_ET, format_utc_iso, get_market_close, is_us_trading_day
from src.ingestion.market_data import (
    MarketSnapshot,
    enrich_snapshot_with_catalysts,
    fetch_market_snapshot,
)
from src.ingestion.news_aggregator import AggregatedNews, fetch_aggregated_news
from src.ingestion.primary_sources import PrimarySignals, fetch_primary_signals
from src.models.schemas import LiveResponse, NewsResponse, QuoteItem

_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_APAC_SUFFIX_RE = re.compile(r"\.(?:TW|KS|KQ|SS|SZ|HK|T)$", re.IGNORECASE)
_EU_SUFFIX_RE = re.compile(r"\.(?:AS|DE|PA|L|SW|MI|MC)$", re.IGNORECASE)
_APAC_INDEX_SYMS = frozenset({"^N225", "^KS11", "^TWII", "^HSI"})
_EU_INDEX_SYMS = frozenset({"^GDAXI", "^STOXX50E"})
_TZ_TOKYO = ZoneInfo("Asia/Tokyo")
_TZ_SHANGHAI = ZoneInfo("Asia/Shanghai")
_TZ_BERLIN = ZoneInfo("Europe/Berlin")
_TZ_LONDON = ZoneInfo("Europe/London")


def _is_non_us_regional_closed(sym_u: str, region: str, now_utc: datetime) -> bool:
    """Return True when a non-US APAC/EU cash index or equity's home exchange is currently closed."""
    if sym_u == "ASML":
        # US-listed Nasdaq ADR trades on regular US cash hours.
        return False
    is_apac = region == "APAC" or sym_u in _APAC_INDEX_SYMS or bool(_APAC_SUFFIX_RE.search(sym_u))
    if is_apac:
        tz = (
            _TZ_TOKYO
            if (sym_u in {"^N225", "^KS11"} or sym_u.endswith((".T", ".KS", ".KQ")))
            else _TZ_SHANGHAI
        )
        local_dt = now_utc.astimezone(tz)
        if local_dt.weekday() >= 5:
            return True
        close_t = time(15, 35) if tz is _TZ_TOKYO else time(16, 5)
        return not (time(9, 0) <= local_dt.time() < close_t)

    is_eu = region == "EU" or sym_u in _EU_INDEX_SYMS or bool(_EU_SUFFIX_RE.search(sym_u))
    if is_eu:
        tz = _TZ_LONDON if sym_u.endswith(".L") else _TZ_BERLIN
        local_dt = now_utc.astimezone(tz)
        if local_dt.weekday() >= 5:
            return True
        open_t = time(8, 0) if tz is _TZ_LONDON else time(9, 0)
        close_t = time(16, 35) if tz is _TZ_LONDON else time(17, 35)
        return not (open_t <= local_dt.time() < close_t)

    return False


def _latest_expected_us_close_day(now_utc: datetime) -> date:
    """Return the most recent NYSE trading day expected to have a completed closing print."""
    et_now = now_utc.astimezone(TZ_ET)
    d = et_now.date()
    if is_us_trading_day(d) and et_now.time() >= get_market_close(d):
        return d
    d -= timedelta(days=1)
    while not is_us_trading_day(d):
        d -= timedelta(days=1)
    return d


def _us_trading_days_between(older_day: date, newer_day: date) -> int:
    """Count NYSE trading days strictly after `older_day` up to and including `newer_day`."""
    if older_day >= newer_day:
        return 0
    cnt = 0
    cur = older_day + timedelta(days=1)
    while cur <= newer_day:
        if is_us_trading_day(cur):
            cnt += 1
        cur += timedelta(days=1)
    return cnt


def classify_quote_freshness(
    q: QuoteItem | None,
    *,
    now_utc: datetime,
    market_session: str,
) -> tuple[bool, bool, str]:
    """Classify a quote into (is_fresh_for_session, has_exact_timestamp, reason) (H3, M4 + market calendar).

    Distinguishes:
    - priced vs missing
    - exact trade timestamp vs date-only trading day stamp
    - per-market calendar staleness (e.g., missing >=2 completed US trading sessions even on weekends)
    """
    if q is None or q.price is None or not math.isfinite(q.price) or q.price <= 0:
        return False, False, "缺失本轮有效报价"

    utc_now = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
    et_today = utc_now.astimezone(TZ_ET).date()
    stamp = (q.tsUtc or "").strip()
    sym_u = q.sym.upper()
    spec = SYMBOL_SPEC_MAP.get(sym_u)
    region = (spec.region if spec else "US").upper()
    expected_us_day = _latest_expected_us_close_day(utc_now)

    if _DATE_ONLY_RE.match(stamp):
        try:
            q_day = date.fromisoformat(stamp)
        except ValueError:
            return False, False, f"日期格式无效({stamp})"
        gap_days = (et_today - q_day).days
        if market_session == "INTRADAY":
            if _is_non_us_regional_closed(sym_u, region, utc_now):
                if -1 <= gap_days <= 4:
                    return True, False, "休市沿用收盘报价"
                return False, False, f"报价日期过时({stamp}，距今 {gap_days} 天)"
            if gap_days == 0:
                return True, False, f"当日交易日口径({stamp})"
            return False, False, f"盘中时段仅有前日日期级报价({stamp})"
        if region == "US":
            missed_sessions = _us_trading_days_between(q_day, expected_us_day)
            if missed_sessions >= 1:
                return False, False, f"美股报价滞后 {missed_sessions} 个交易日({stamp} vs 应最新 {expected_us_day.isoformat()})"
            return True, False, f"休市沿用所属交易日收盘({stamp})"
        if -1 <= gap_days <= 4:
            return True, False, f"休市沿用所属交易日收盘({stamp})"
        return False, False, f"报价日期过时({stamp}，距今 {gap_days} 天)"

    try:
        q_dt = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        if q_dt.tzinfo is None:
            q_dt = q_dt.replace(tzinfo=timezone.utc)
        else:
            q_dt = q_dt.astimezone(timezone.utc)
    except ValueError:
        return False, False, f"时间戳无法解析({stamp})"

    age_sec = (utc_now - q_dt).total_seconds()
    if age_sec < -300:
        return False, True, f"报价时间超前当前时刻({stamp})"

    # True 24/7 crypto assets (e.g. BTC-USD) trade continuously on weekends & holidays.
    if sym_u.endswith("-USD"):
        if age_sec <= 7200:
            return True, True, "24/7实时成交"
        return False, True, f"24/7加密报价陈旧({int(age_sec // 60)}分钟前)"

    if market_session == "INTRADAY":
        if age_sec <= 1800:
            return True, True, "盘中实时成交"
        if _is_non_us_regional_closed(sym_u, region, utc_now):
            if age_sec <= 4.5 * 86400:
                return True, True, "休市沿用收盘报价"
            return False, True, f"报价时间过时({stamp}，距今 {age_sec / 86400:.1f} 天)"
        return False, True, f"盘中报价陈旧({int(age_sec // 60)}分钟前)"

    if market_session == "NIGHT_SESSION":
        if q.ahSession == "NIGHT_SESSION" and q.ahPrice is not None and q.ahTsUtc:
            try:
                ah_dt = datetime.fromisoformat(q.ahTsUtc.replace("Z", "+00:00"))
                if ah_dt.tzinfo is None:
                    ah_dt = ah_dt.replace(tzinfo=timezone.utc)
                ah_age = (utc_now - ah_dt.astimezone(timezone.utc)).total_seconds()
                if -300 <= ah_age <= 1800:
                    return True, True, "23H夜盘实时成交"
            except ValueError:
                pass
        if region == "US":
            q_et_day = q_dt.astimezone(TZ_ET).date()
            missed = _us_trading_days_between(q_et_day, expected_us_day)
            if missed >= 2:
                return False, True, f"23H夜盘报价滞后 {missed} 个交易日({q_et_day.isoformat()} vs 应最新 {expected_us_day.isoformat()})"
        if age_sec <= 4.5 * 86400:
            return True, True, "23H夜盘沿用上日收盘基准"
        return False, True, f"报价时间过时({stamp}，距今 {age_sec / 86400:.1f} 天)"

    # Off-hours / pre-market / after-hours / holiday: check per-market missed trading sessions (e.g. Dec 2 quote on Dec 5).
    if region == "US" and not ("=" in sym_u or sym_u.endswith(".NYB")):
        q_et_day = q_dt.astimezone(TZ_ET).date()
        missed_sessions = _us_trading_days_between(q_et_day, expected_us_day)
        if missed_sessions >= 2:
            return (
                False,
                True,
                f"美股报价滞后 {missed_sessions} 个交易日({q_et_day.isoformat()} vs 应最新 {expected_us_day.isoformat()})",
            )
    if age_sec <= 4.5 * 86400:
        return True, True, "休市/盘前后有效最新报价"
    return False, True, f"报价时间过时({stamp}，距今 {age_sec / 86400:.1f} 天)"


def annotate_live_quote_freshness(live: LiveResponse, now_utc: datetime) -> LiveResponse:
    """Attach per-symbol `fetchedAtUtc`, `isStale`, `freshnessNote`, and `staleCount` to LiveResponse."""
    fetched_iso = format_utc_iso(now_utc)
    annotated: list[QuoteItem] = []
    stale_count = 0
    for q in live.quotes:
        is_fresh, _, reason = classify_quote_freshness(
            q,
            now_utc=now_utc,
            market_session=live.marketSession,
        )
        is_stale = not is_fresh
        if is_stale:
            stale_count += 1
        annotated.append(
            q.model_copy(
                update={
                    "fetchedAtUtc": fetched_iso,
                    "isStale": is_stale,
                    "freshnessNote": reason,
                }
            )
        )
    return live.model_copy(update={"quotes": annotated, "staleCount": stale_count})


@dataclass
class IngestionBundle:
    """Complete verified ingestion payload handed off to the M3 research engine."""

    fetched_at_utc: datetime
    market: MarketSnapshot
    primary: PrimarySignals
    news: AggregatedNews

    @property
    def live_response(self) -> LiveResponse:
        return self.market.live

    @property
    def news_response(self) -> NewsResponse:
        return self.news.response

    def summary_dict(self) -> dict[str, Any]:
        quotes = self.market.live.quotes
        session = self.market.live.marketSession
        priced = 0
        exact_ts = 0
        date_only = 0
        fresh_session = 0
        for q in quotes:
            if q.price is not None and math.isfinite(q.price) and q.price > 0:
                priced += 1
                is_fresh, has_exact, _ = classify_quote_freshness(
                    q, now_utc=self.fetched_at_utc, market_session=session
                )
                if has_exact:
                    exact_ts += 1
                elif _DATE_ONLY_RE.match((q.tsUtc or "").strip()):
                    date_only += 1
                if is_fresh:
                    fresh_session += 1
        return {
            "quotes_count": self.market.live.count,
            "live_quotes_ok": priced,
            "priced_quotes_count": priced,
            "exact_ts_quotes_count": exact_ts,
            "date_only_quotes_count": date_only,
            "fresh_session_quotes_count": fresh_session,
            "stale_quotes_count": max(0, priced - fresh_session),
            "sec_filings": len(self.primary.sec_filings),
            "macro_proxies": len(self.primary.macro_proxies),
            "calendar_events": len(self.primary.calendar_events),
            "news_zh_count": self.news.response.count,
            "raw_wire_count": len(self.news.raw_items),
        }


async def run_ingestion(
    *,
    now_utc: datetime | None = None,
    include_screener: bool = True,
    fast_event_mode: bool = False,
) -> IngestionBundle:
    """Run market data, primary L1/L2 signals, and news aggregation concurrently."""
    import asyncio

    eff_screener = False if fast_event_mode else include_screener
    news_timeout = 6.5 if fast_event_mode else 10.0

    market_task = asyncio.create_task(
        fetch_market_snapshot(now_utc=now_utc, include_screener=eff_screener)
    )
    news_task = asyncio.create_task(fetch_aggregated_news(now_utc=now_utc, timeout_sec=news_timeout))

    market, news = await asyncio.gather(market_task, news_task)
    wire_texts = [f"{w.title} {w.summary}" for w in news.research_items[:35]]
    market = await enrich_snapshot_with_catalysts(
        market,
        wire_texts,
        now_utc=now_utc,
        max_count=4 if fast_event_mode else 10,
        timeout_sec=4.0 if fast_event_mode else 7.0,
    )
    primary = await fetch_primary_signals(
        market=market,
        now_utc=now_utc,
        timeout_sec=6.0 if fast_event_mode else 12.0,
        fast_event_mode=fast_event_mode,
    )

    market.live = annotate_live_quote_freshness(market.live, market.fetched_at_utc)
    return IngestionBundle(
        fetched_at_utc=market.fetched_at_utc,
        market=market,
        primary=primary,
        news=news,
    )


__all__ = [
    "AggregatedNews",
    "IngestionBundle",
    "MarketSnapshot",
    "PrimarySignals",
    "annotate_live_quote_freshness",
    "classify_quote_freshness",
    "fetch_aggregated_news",
    "fetch_market_snapshot",
    "fetch_primary_signals",
    "run_ingestion",
]
