"""M2 Data Ingestion Engine for Stock Trading Desk v2.0."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import math
import re
from typing import Any

from src.config import TZ_ET
from src.ingestion.market_data import (
    MarketSnapshot,
    enrich_snapshot_with_catalysts,
    fetch_market_snapshot,
)
from src.ingestion.news_aggregator import AggregatedNews, fetch_aggregated_news
from src.ingestion.primary_sources import PrimarySignals, fetch_primary_signals
from src.models.schemas import LiveResponse, NewsResponse, QuoteItem

_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def classify_quote_freshness(
    q: QuoteItem | None,
    *,
    now_utc: datetime,
    market_session: str,
) -> tuple[bool, bool, str]:
    """Classify a quote into (is_fresh_for_session, has_exact_timestamp, reason) (H3, M4).

    Distinguishes:
    - priced vs missing
    - exact trade timestamp vs date-only trading day stamp
    - fresh within active/closed session vs stale
    """
    if q is None or q.price is None or not math.isfinite(q.price) or q.price <= 0:
        return False, False, "缺失本轮有效报价"

    utc_now = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
    et_today = utc_now.astimezone(TZ_ET).date()
    stamp = (q.tsUtc or "").strip()

    if _DATE_ONLY_RE.match(stamp):
        try:
            q_day = date.fromisoformat(stamp)
        except ValueError:
            return False, False, f"日期格式无效({stamp})"
        gap_days = (et_today - q_day).days
        if market_session == "INTRADAY":
            if gap_days == 0:
                return True, False, f"当日交易日口径({stamp})"
            return False, False, f"盘中时段仅有前日日期级报价({stamp})"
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
    if q.sym.upper().endswith("-USD"):
        if age_sec <= 7200:
            return True, True, "24/7实时成交"
        return False, True, f"24/7加密报价陈旧({int(age_sec // 60)}分钟前)"

    if market_session == "INTRADAY":
        if age_sec <= 1800:
            return True, True, "盘中实时成交"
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
        if age_sec <= 4.5 * 86400:
            return True, True, "23H夜盘沿用上日收盘基准"
        return False, True, f"报价时间过时({stamp}，距今 {age_sec / 86400:.1f} 天)"

    if age_sec <= 4.5 * 86400:
        return True, True, "休市/盘前后有效最新报价"
    return False, True, f"报价时间过时({stamp}，距今 {age_sec / 86400:.1f} 天)"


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
    "classify_quote_freshness",
    "fetch_aggregated_news",
    "fetch_market_snapshot",
    "fetch_primary_signals",
    "run_ingestion",
]
