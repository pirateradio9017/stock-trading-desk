"""Multi-region market quote, historical return, correlation, and scissor trend ingestion."""

from __future__ import annotations

import asyncio
import gc
import logging
import math
import re
import threading
import time as _time_mod
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Literal
from urllib.parse import quote as url_quote

import httpx
import pandas as pd
from bs4 import BeautifulSoup, SoupStrainer

from src.config import (
    ALL_SYMBOLS,
    AUXILIARY_BENCHMARK_SYMBOLS,
    BENCHMARK_SYMBOLS,
    CORE_SYMBOLS,
    CORR_LABELS,
    CORR_SYMBOLS,
    ECOSYSTEM_SYMBOLS,
    FEED_SOURCES,
    HTTP_USER_AGENT,
    MACRO_REGIME_EXTRA_SYMBOLS,
    QUANT_MACRO_SYMBOLS,
    SCISSOR_SERIES,
    SYMBOL_NAME_MAP,
    SYMBOL_SPEC_MAP,
    THEMATIC_BASKET_SYMBOLS,
    SymbolSpec,
    TZ_ET,
    format_cn_timestamp,
    format_et_short,
    format_utc_iso,
    get_market_close,
    get_market_session,
    get_us_trade_date,
    is_bond_hedge_etf,
    is_cash_like_etf,
    is_us_equity_and_futures_closed,
    is_us_trading_day,
)
from src.ingestion.session_rotation import (
    compare_prints,
    extract_yahoo_overnight_quote,
    fetch_session_snapshot,
    is_us_cash_overnight_symbol,
)
from src.models.schemas import (
    LinkageTrend,
    LinkageTrendSeries,
    LiveResponse,
    QuoteItem,
    RotationAsset,
    SessionPrint,
)

logger = logging.getLogger(__name__)
_RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


def _http_timeout(timeout_sec: float) -> httpx.Timeout:
    return httpx.Timeout(
        connect=min(4.0, timeout_sec),
        read=min(8.0, timeout_sec),
        write=min(5.0, timeout_sec),
        pool=min(5.0, timeout_sec),
    )

_ROTATION_GROUPS: dict[str, str] = {
    "NVDA": "AI算力",
    "TSM": "AI算力",
    "AVGO": "AI算力",
    "AMD": "AI算力",
    "MU": "存储硬件",
    "WDC": "存储硬件",
    "STX": "存储硬件",
    "MRVL": "光通信",
    "ANET": "高速网络",
    "LITE": "光通信",
    "COHR": "光通信",
    "SOXX": "半导体",
    "SMH": "半导体",
    "ASML": "半导体",
    "IONQ": "量子计算",
    "RGTI": "量子计算",
    "QBTS": "量子计算",
    "QUBT": "量子计算",
    "ARQQ": "量子安全",
    "CRWD": "网络安全",
    "PANW": "网络安全",
    "NET": "网络安全",
    "FTNT": "网络安全",
    "ZS": "网络安全",
    "S": "网络安全",
    "IREN": "电力算力",
    "VST": "公用电力",
    "GEV": "电网设备",
    "CEG": "核电基荷",
    "OKLO": "先进核电",
    "SMR": "先进核电",
    "CCJ": "核电铀矿",
    "NBIS": "新云基建",
    "CRWV": "新云基建",
    "SNOW": "企业软件",
    "CRM": "企业软件",
    "PLTR": "AI应用",
    "NOW": "企业软件",
    "DDOG": "企业软件",
    "AAPL": "大型科技",
    "MSFT": "大型科技",
    "AMZN": "大型科技",
    "GOOGL": "大型科技",
    "META": "大型科技",
    "TSLA": "大型科技",
    "QQQ": "宽基指数",
    "SPY": "宽基指数",
    "ITB": "地产链",
    "XHB": "地产链",
    "DHI": "地产链",
    "LEN": "地产链",
    "XLE": "能源",
    "XOM": "能源",
    "CVX": "能源",
    "OXY": "能源",
    "LMT": "国防航天",
    "RTX": "国防航天",
    "RKLB": "商业航天",
    "ASTS": "商业航天",
    "KTOS": "防务科技",
    "XLU": "公用电力",
    "XLP": "防御消费",
    "XLF": "银行金融",
    "JPM": "银行金融",
    "BAC": "银行金融",
    "MS": "银行金融",
    "LLY": "创新医药",
    "MRNA": "创新医药",
    "XBI": "生物科技",
    "IBB": "生物科技",
    "TLT": "长债",
    "GLD": "黄金矿企",
    "GDX": "黄金矿企",
    "NEM": "黄金矿企",
    "FCX": "战略矿产",
    "MP": "战略矿产",
    "HYG": "高收益债",
    "COIN": "加密链",
    "MSTR": "加密链",
    "BTC-USD": "加密链",
}


@dataclass
class SymbolSeries:
    """Daily OHLCV series and metadata for a single symbol."""

    spec: SymbolSpec
    dates: list[str] = field(default_factory=list)
    closes: list[float] = field(default_factory=list)
    quote: QuoteItem | None = None
    high_52w: float | None = None
    opens: list[float] = field(default_factory=list)
    highs: list[float] = field(default_factory=list)
    lows: list[float] = field(default_factory=list)
    volumes: list[float] = field(default_factory=list)
    adj_closes: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class EquityValuation:
    forward_pe: float | None
    historical_forward_pe: tuple[float, ...]
    source_url: str
    earnings_day: str | None = None
    earnings_session: str | None = None
    is_earnings_estimate: bool = False


@dataclass
class ScreenerMover:
    """Notable mover from Yahoo Finance predefined screeners."""

    category: str
    sym: str
    name: str
    price: float | None
    chg: float | None
    volume: int | None = None


@dataclass
class MarketSnapshot:
    """Aggregated market quotes, analytics series, and screener context."""

    fetched_at_utc: datetime
    live: LiveResponse
    series_map: dict[str, SymbolSeries]
    spark_labels: list[str]
    symbol_sparks: dict[str, list[float]]
    corr_labels: list[str]
    corr_matrix: list[list[float]]
    linkage_trend: LinkageTrend
    rotation_assets: list[RotationAsset]
    movers: list[ScreenerMover] = field(default_factory=list)
    valuations: dict[str, EquityValuation] = field(default_factory=dict)
    corr_samples: list[list[int]] = field(default_factory=list)
    extended_notes: dict[str, str] = field(default_factory=dict)
    overnight_paths: dict[str, str] = field(default_factory=dict)
    catalyst_quotes: list[QuoteItem] = field(default_factory=list)

    def get_quote(self, sym: str) -> QuoteItem | None:
        s = self.series_map.get(sym)
        if s and s.quote:
            return s.quote
        for q in self.live.quotes:
            if q.sym == sym:
                return q
        return None


def _finite_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _round_or_none(val: float | None, digits: int = 2) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(val, digits)


def _compute_return(closes: list[float], lookback: int, current_price: float | None) -> float | None:
    """Compute percentage return over `lookback` trading days."""
    if current_price is None or current_price <= 0 or len(closes) <= lookback:
        return None
    base = closes[-1 - lookback]
    if base is None or base <= 0:
        return None
    return round(((current_price / base) - 1.0) * 100.0, 2)


def _normalize_spark(closes: list[float], length: int = 11) -> list[float]:
    """Normalize the trailing `length` closes to base 100.0."""
    valid = [c for c in closes if c is not None and math.isfinite(c) and c > 0]
    if len(valid) < 2:
        return [100.0] * length
    tail = valid[-length:]
    if len(tail) < length:
        pad = [tail[0]] * (length - len(tail))
        tail = pad + tail
    base = tail[0]
    if base <= 0:
        return [100.0] * length
    return [round((v / base) * 100.0, 2) for v in tail]


def _parse_yahoo_chart(
    spec: SymbolSpec,
    payload: dict[str, Any],
    *,
    market_session: str,
    now_utc: datetime,
) -> SymbolSeries:
    """Parse Yahoo v8 chart JSON into SymbolSeries + QuoteItem."""
    result_list = (payload.get("chart") or {}).get("result") or []
    if not result_list:
        raise ValueError(f"Empty Yahoo chart result for {spec.sym}")

    result = result_list[0]
    meta = result.get("meta") or {}
    timestamps = result.get("timestamp") or []
    quote_block = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    adj_block = ((result.get("indicators") or {}).get("adjclose") or [{}])[0]
    raw_opens = quote_block.get("open") or []
    raw_highs = quote_block.get("high") or []
    raw_lows = quote_block.get("low") or []
    raw_closes = quote_block.get("close") or []
    raw_volumes = quote_block.get("volume") or []
    raw_adj_closes = adj_block.get("adjclose") or []

    dates: list[str] = []
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    adj_closes: list[float] = []
    volumes: list[float] = []
    seen_bars: dict[str, tuple[float, float, float, float, float, float | None]] = {}
    has_ohlv = bool(raw_opens or raw_highs or raw_lows or raw_volumes)
    has_adj = bool(raw_adj_closes)
    # Use exchange-local timezone for non-US daily bars so APAC 09:00 local opens never shift backward 1 day in ET.
    bar_tz: Any = TZ_ET
    if spec.region != "US":
        ex_tz_name = str(meta.get("exchangeTimezoneName") or "").strip()
        if ex_tz_name:
            try:
                from zoneinfo import ZoneInfo

                bar_tz = ZoneInfo(ex_tz_name)
            except Exception:
                bar_tz = None
        if bar_tz is None or bar_tz is TZ_ET:
            from zoneinfo import ZoneInfo

            up_sym = spec.sym.upper()
            if up_sym.endswith(".TW") or up_sym == "^TWII":
                bar_tz = ZoneInfo("Asia/Taipei")
            elif up_sym.endswith(".KS") or up_sym == "^KS11":
                bar_tz = ZoneInfo("Asia/Seoul")
            elif up_sym == "^N225" or up_sym.endswith(".T"):
                bar_tz = ZoneInfo("Asia/Tokyo")
            elif up_sym == "^HSI" or up_sym.endswith(".HK"):
                bar_tz = ZoneInfo("Asia/Hong_Kong")
            elif up_sym.endswith(".SS") or up_sym.endswith(".SZ"):
                bar_tz = ZoneInfo("Asia/Shanghai")
            elif up_sym.endswith((".AS", ".DE", ".PA")) or up_sym in ("^GDAXI", "^STOXX50E"):
                bar_tz = ZoneInfo("Europe/Berlin")
            else:
                bar_tz = timezone.utc
    rmp = _finite_or_none(meta.get("regularMarketPrice"))
    rmt = meta.get("regularMarketTime")
    rmt_date: str | None = None
    if isinstance(rmt, (int, float)) and rmt > 0:
        try:
            rmt_date = datetime.fromtimestamp(int(rmt), tz=timezone.utc).astimezone(bar_tz).strftime("%Y-%m-%d")
        except (OverflowError, OSError, ValueError):
            rmt_date = None
    for idx, (ts, close_val) in enumerate(zip(timestamps, raw_closes)):
        dt_local = datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone(bar_tz)
        d_str = dt_local.strftime("%Y-%m-%d")
        c = _finite_or_none(close_val)
        synthesized_tail = False
        if c is None or c <= 0:
            if (
                idx == len(timestamps) - 1
                and rmp is not None
                and rmp > 0
                and rmt_date is not None
                and rmt_date == d_str
            ):
                c = rmp
                synthesized_tail = True
            else:
                continue
        o = _finite_or_none(raw_opens[idx]) if idx < len(raw_opens) else None
        h = _finite_or_none(raw_highs[idx]) if idx < len(raw_highs) else None
        lo = _finite_or_none(raw_lows[idx]) if idx < len(raw_lows) else None
        v = _finite_or_none(raw_volumes[idx]) if idx < len(raw_volumes) else None
        if synthesized_tail:
            if o is None or o <= 0:
                o = _finite_or_none(meta.get("regularMarketOpen"))
            if h is None or h <= 0:
                h = _finite_or_none(meta.get("regularMarketDayHigh"))
            if lo is None or lo <= 0:
                lo = _finite_or_none(meta.get("regularMarketDayLow"))
            if v is None or v <= 0:
                v_meta = _finite_or_none(meta.get("regularMarketVolume"))
                if v_meta is not None and v_meta >= 0:
                    v = v_meta
        ac = _finite_or_none(raw_adj_closes[idx]) if idx < len(raw_adj_closes) else None
        ac_eff = ac if (ac is not None and ac > 0) else (c if (synthesized_tail and has_adj) else None)
        o_eff = o if (o is not None and o > 0) else c
        h_eff = max(h if (h is not None and h > 0) else c, o_eff, c)
        l_eff = min(lo if (lo is not None and lo > 0) else c, o_eff, c)
        v_eff = v if (v is not None and v >= 0) else 0.0
        seen_bars[d_str] = (o_eff, h_eff, l_eff, c, v_eff, ac_eff)

    all_adj_valid = has_adj and all(v[5] is not None for v in seen_bars.values())
    for d_str in sorted(seen_bars):
        o_eff, h_eff, l_eff, c, v_eff, ac_eff = seen_bars[d_str]
        dates.append(d_str)
        closes.append(c)
        if all_adj_valid and ac_eff is not None:
            adj_closes.append(ac_eff)
        if has_ohlv:
            opens.append(o_eff)
            highs.append(h_eff)
            lows.append(l_eff)
            volumes.append(v_eff)

    price = _finite_or_none(meta.get("regularMarketPrice"))
    if price is None and closes:
        price = closes[-1]

    # Prefer Yahoo's regularMarketChangePercent; avoid range-wide chartPreviousClose distortion.
    chg = _finite_or_none(meta.get("regularMarketChangePercent"))
    if chg is None and price is not None and len(closes) >= 2:
        prev_close = closes[-2]
        if prev_close > 0:
            chg = ((price / prev_close) - 1.0) * 100.0

    ah_price: float | None = None
    ah_chg: float | None = None
    ah_ts_utc: str | None = None
    ah_session: Literal["NIGHT_SESSION", "PRE_MARKET", "AFTER_HOURS"] | None = None
    ah_trade_date: str | None = None
    ah_source: str | None = None
    pre_price = _finite_or_none(meta.get("preMarketPrice"))
    pre_chg = _finite_or_none(meta.get("preMarketChangePercent"))
    pre_ts = meta.get("preMarketTime")
    post_price = _finite_or_none(meta.get("postMarketPrice"))
    post_chg = _finite_or_none(meta.get("postMarketChangePercent"))
    post_ts = meta.get("postMarketTime")
    now_et_date = now_utc.astimezone(TZ_ET).date().isoformat()

    # M6: Strict session isolation — never substitute postMarketPrice into PRE_MARKET/NIGHT_SESSION or preMarketPrice into AFTER_HOURS/NIGHT_SESSION.
    if market_session == "NIGHT_SESSION":
        if is_us_cash_overnight_symbol(spec.sym):
            extracted = extract_yahoo_overnight_quote(meta, price, now_utc=now_utc)
            if extracted is not None:
                ah_price, ah_chg, ah_ts_utc = extracted
                ah_session = "NIGHT_SESSION"
                ah_trade_date = get_us_trade_date(now_utc).isoformat()
                ah_source = "yahoo_overnight"
    elif market_session == "PRE_MARKET":
        if pre_price is not None and pre_price > 0:
            pre_dt = datetime.fromtimestamp(int(pre_ts), tz=timezone.utc) if (isinstance(pre_ts, (int, float)) and pre_ts > 0) else None
            pre_trade_date = pre_dt.astimezone(TZ_ET).date().isoformat() if pre_dt else None
            if pre_trade_date is None or pre_trade_date == now_et_date:
                ah_price = pre_price
                ah_chg = pre_chg
                ah_session = "PRE_MARKET"
                ah_trade_date = pre_trade_date
                ah_source = "yahoo_v8"
                if pre_dt is not None:
                    ah_ts_utc = format_utc_iso(pre_dt)
                if ah_chg is None and price and price > 0:
                    ah_chg = ((pre_price / price) - 1.0) * 100.0
    elif market_session in ("AFTER_HOURS", "OFF_HOURS", "HOLIDAY"):
        if post_price is not None and post_price > 0:
            post_dt = datetime.fromtimestamp(int(post_ts), tz=timezone.utc) if (isinstance(post_ts, (int, float)) and post_ts > 0) else None
            post_trade_date = post_dt.astimezone(TZ_ET).date().isoformat() if post_dt else None
            from src.config import get_last_us_trading_day

            last_td_str = get_last_us_trading_day(now_utc.astimezone(TZ_ET).date()).isoformat()
            post_age_sec = (now_utc - post_dt).total_seconds() if post_dt is not None else 0.0
            post_valid = (
                post_dt is None
                or (
                    post_trade_date in (now_et_date, last_td_str)
                    and -300 <= post_age_sec <= 4.5 * 86400
                )
            )
            if post_valid:
                ah_price = post_price
                ah_chg = post_chg
                ah_session = "AFTER_HOURS"
                ah_trade_date = post_trade_date
                ah_source = "yahoo_v8"
                if post_dt is not None:
                    ah_ts_utc = format_utc_iso(post_dt)
                if ah_chg is None and price and price > 0:
                    ah_chg = ((post_price / price) - 1.0) * 100.0

    reg_ts = meta.get("regularMarketTime")
    if isinstance(reg_ts, (int, float)) and reg_ts > 0:
        ts_dt = datetime.fromtimestamp(int(reg_ts), tz=timezone.utc)
        ts_str = format_utc_iso(ts_dt)
    elif dates:
        ts_str = dates[-1]
    else:
        ts_str = format_utc_iso(now_utc)

    r5 = _compute_return(closes, 5, price)
    r20 = _compute_return(closes, 20, price)

    quote = QuoteItem(
        sym=spec.sym,
        name=spec.name,
        price=_round_or_none(price, 4 if (price is not None and price < 10) else 2),
        chg=_round_or_none(chg, 2),
        ahPrice=_round_or_none(ah_price, 4 if (ah_price is not None and ah_price < 10) else 2),
        ahChg=_round_or_none(ah_chg, 2),
        ahSession=ah_session,
        ahTradeDate=ah_trade_date,
        ahSource=ah_source,
        r5=r5,
        r20=r20,
        source="yahoo_v8",
        tsUtc=ts_str,
        ahTsUtc=ah_ts_utc,
    )
    high_52w = _finite_or_none(meta.get("fiftyTwoWeekHigh"))
    if (high_52w is None or high_52w <= 0) and len(highs) >= 20:
        high_52w = max(highs[-252:])
    return SymbolSeries(
        spec=spec,
        dates=dates,
        closes=closes,
        quote=quote,
        high_52w=high_52w if high_52w is not None and high_52w > 0 else None,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=volumes,
        adj_closes=adj_closes,
    )


_YFINANCE_CACHE_CONFIGURED = False
_YFINANCE_FILTER_INSTALLED = False
_YF_QUIET_TLS = threading.local()
_YF_NOT_FOUND_MARKERS = ("404", "possibly delisted", "no price data", "quote not found", "no data found")


class _YFinanceNotFoundDowngradeFilter(logging.Filter):
    """Downgrade noisy yfinance 404/delisted ERROR logs to DEBUG for speculative news-discovered symbols."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(_YF_QUIET_TLS, "quiet", False):
            return True
        msg = record.getMessage()
        low = msg.lower()
        if record.levelno >= logging.ERROR or any(m in low for m in _YF_NOT_FOUND_MARKERS):
            logger.debug("[yfinance-downgraded] %s", msg)
            return False
        return True


def _install_yfinance_log_filter() -> None:
    global _YFINANCE_FILTER_INSTALLED
    if _YFINANCE_FILTER_INSTALLED:
        return
    yf_logger = logging.getLogger("yfinance")
    if not any(isinstance(f, _YFinanceNotFoundDowngradeFilter) for f in yf_logger.filters):
        yf_logger.addFilter(_YFinanceNotFoundDowngradeFilter())
    _YFINANCE_FILTER_INSTALLED = True


def _ensure_yfinance_cache_dir() -> str | None:
    """Point yfinance SQLite caches at a writable temp directory (safe under systemd ProtectHome=true)."""
    global _YFINANCE_CACHE_CONFIGURED
    import os
    import tempfile
    import yfinance as yf

    _install_yfinance_log_filter()
    cache_dir = os.path.join(tempfile.gettempdir(), "py-yfinance")
    if _YFINANCE_CACHE_CONFIGURED:
        return cache_dir
    try:
        os.makedirs(cache_dir, exist_ok=True)
        if hasattr(yf, "set_tz_cache_location"):
            yf.set_tz_cache_location(cache_dir)
        _YFINANCE_CACHE_CONFIGURED = True
        return cache_dir
    except Exception:
        return None


def _yfinance_fallback_sync(
    spec: SymbolSpec,
    *,
    timeout_sec: float = 6.0,
    quiet_not_found: bool = False,
) -> SymbolSeries:
    """Synchronous yfinance fallback when Yahoo v8 HTTP endpoint fails."""
    import yfinance as yf

    _ensure_yfinance_cache_dir()
    prev_quiet = getattr(_YF_QUIET_TLS, "quiet", False)
    if quiet_not_found:
        _YF_QUIET_TLS.quiet = True
    try:
        ticker = yf.Ticker(spec.sym)
        hist = ticker.history(period="1y", interval="1d", auto_adjust=False, timeout=timeout_sec)
    finally:
        if quiet_not_found:
            _YF_QUIET_TLS.quiet = prev_quiet
    if hist is None or hist.empty or "Close" not in hist:
        raise ValueError(f"Empty yfinance history for {spec.sym}")

    dates: list[str] = []
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    adj_closes: list[float] = []
    volumes: list[float] = []
    has_ohlv = any(col in hist for col in ("Open", "High", "Low", "Volume"))
    has_adj_col = "Adj Close" in hist
    for idx, row in hist.iterrows():
        c = _finite_or_none(row.get("Close"))
        if c is None or c <= 0:
            continue
        dates.append(pd.Timestamp(idx).strftime("%Y-%m-%d"))
        closes.append(c)
        if has_adj_col:
            ac = _finite_or_none(row.get("Adj Close"))
            if ac is not None and ac > 0:
                adj_closes.append(ac)
        if has_ohlv:
            o = _finite_or_none(row.get("Open"))
            h = _finite_or_none(row.get("High"))
            lo = _finite_or_none(row.get("Low"))
            v = _finite_or_none(row.get("Volume"))
            o_eff = o if (o is not None and o > 0) else c
            opens.append(o_eff)
            highs.append(max(h if (h is not None and h > 0) else c, o_eff, c))
            lows.append(min(lo if (lo is not None and lo > 0) else c, o_eff, c))
            volumes.append(v if (v is not None and v >= 0) else 0.0)

    if not closes:
        raise ValueError(f"No finite closes in yfinance history for {spec.sym}")

    price = closes[-1]
    chg = ((price / closes[-2]) - 1.0) * 100.0 if len(closes) >= 2 and closes[-2] > 0 else 0.0
    r5 = _compute_return(closes, 5, price)
    r20 = _compute_return(closes, 20, price)
    metadata = dict(ticker.history_metadata or {})
    del hist, ticker
    regular_market_time = _finite_or_none(metadata.get("regularMarketTime"))
    last_trade = (
        datetime.fromtimestamp(regular_market_time, tz=timezone.utc)
        if regular_market_time is not None and regular_market_time > 0
        else datetime.combine(date.fromisoformat(dates[-1]), datetime.min.time(), tzinfo=TZ_ET)
    )
    high_52w = _finite_or_none(metadata.get("fiftyTwoWeekHigh"))
    if (high_52w is None or high_52w <= 0) and len(highs) >= 20:
        high_52w = max(highs[-252:])
    quote = QuoteItem(
        sym=spec.sym,
        name=spec.name,
        price=_round_or_none(price, 4 if price < 10 else 2),
        chg=_round_or_none(chg, 2),
        r5=r5,
        r20=r20,
        source="yfinance",
        tsUtc=format_utc_iso(last_trade),
    )
    return SymbolSeries(
        spec=spec,
        dates=dates,
        closes=closes,
        quote=quote,
        high_52w=high_52w if high_52w is not None and high_52w > 0 else None,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=volumes,
        adj_closes=adj_closes,
    )


_YAHOO_EARNINGS_DATE_RAW_RE = re.compile(
    r'\\?"earningsDate\\?"\s*:\s*\[\s*\{\s*\\?"raw\\?"\s*:\s*(\d{9,11})\b'
)
_YAHOO_EARNINGS_TS_FALLBACK_RE = re.compile(
    r'\\?"(?:earningsTimestampStart|earningsTimestamp|earningsCallTimestampStart)\\?"'
    r'\s*:\s*(?:\{\s*\\?"raw\\?"\s*:\s*)?(\d{9,11})\b'
)
_YAHOO_EARNINGS_EST_RE = re.compile(
    r'\\?"isEarningsDateEstimate\\?"\s*:\s*(true|false)\b',
    re.IGNORECASE,
)


def _format_yahoo_earnings_timestamp(ts: int) -> tuple[str, str]:
    """Convert Unix timestamp to (YYYY-MM-DD, session label) with UTC-midnight back-shift guard."""
    if ts % 86400 == 0:
        # Pure UTC-midnight date stamp (e.g., YYYY-MM-DDT00:00:00Z): never shift to ET (would back-shift 1 day).
        ev_date = datetime.fromtimestamp(ts, tz=timezone.utc).date()
        return ev_date.isoformat(), "待定（以官方公告为准）"

    dt_et = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(TZ_ET)
    ev_day = dt_et.date().isoformat()
    if 4 <= dt_et.hour < 9 or (dt_et.hour == 9 and dt_et.minute < 30):
        session = "盘前 (04:00–09:30 ET)"
    elif 16 <= dt_et.hour <= 21:
        session = "盘后 (16:00–20:00 ET)"
    else:
        session = "待定（以官方公告为准）"
    return ev_day, session


def _extract_yahoo_earnings_from_html(html: str) -> tuple[str | None, str | None, bool]:
    """Extract upcoming earnings date, session, and estimate flag from Yahoo Finance SSR HTML."""
    if not html:
        return None, None, False

    m_ts = _YAHOO_EARNINGS_DATE_RAW_RE.search(html) or _YAHOO_EARNINGS_TS_FALLBACK_RE.search(html)
    if not m_ts:
        return None, None, False

    try:
        ts = int(m_ts.group(1))
    except (TypeError, ValueError):
        return None, None, False
    if ts < 1_000_000_000:
        return None, None, False

    earnings_day, earnings_session = _format_yahoo_earnings_timestamp(ts)

    window_start = max(0, m_ts.start() - 200)
    window_end = min(len(html), m_ts.end() + 500)
    m_est = _YAHOO_EARNINGS_EST_RE.search(html, window_start, window_end) or _YAHOO_EARNINGS_EST_RE.search(html)
    is_est = bool(m_est and m_est.group(1).lower() == "true")
    return earnings_day, earnings_session, is_est


def _parse_equity_valuation(html: str, source_url: str, market_date: date) -> EquityValuation | None:
    """Read the issuer's Current/historical Forward P/E columns and embedded Yahoo earnings date."""
    earnings_day, earnings_session, is_earnings_estimate = _extract_yahoo_earnings_from_html(html)
    soup = BeautifulSoup(html, "html.parser", parse_only=SoupStrainer("table"))
    try:
        for table in soup.find_all("table"):
            headers = [cell.get_text(strip=True) for cell in table.select("thead th")]
            if len(headers) < 2 or headers[1] != "Current":
                continue
            for row in table.select("tbody tr"):
                cells = [cell.get_text(strip=True) for cell in row.find_all("td", recursive=False)]
                if len(cells) != len(headers) or cells[0] != "Forward P/E":
                    continue

                current = _finite_or_none(cells[1].replace(",", ""))
                samples: dict[date, float] = {}
                for heading, raw_value in zip(headers[2:], cells[2:]):
                    try:
                        sample_date = datetime.strptime(heading, "%m/%d/%Y").date()
                    except ValueError:
                        continue
                    value = _finite_or_none(raw_value.replace(",", ""))
                    if date.resolution <= market_date - sample_date <= timedelta(days=550) and value is not None and value > 0:
                        samples[sample_date] = value
                valid_samples = tuple(samples[day] for day in sorted(samples, reverse=True)[:5])
                return EquityValuation(
                    current if current is not None and current > 0 else None,
                    valid_samples,
                    source_url,
                    earnings_day=earnings_day,
                    earnings_session=earnings_session,
                    is_earnings_estimate=is_earnings_estimate,
                )
    finally:
        soup.decompose()
    m_td_pe = re.search(
        r"<td[^>]*>\s*Forward\s+P/E(?:\s*<[^>]+>|\s*\([^)]*\))*\s*</td>\s*<td[^>]*>\s*([0-9,]+(?:\.[0-9]+)?)\s*</td>",
        html,
        flags=re.IGNORECASE,
    )
    if m_td_pe:
        td_cur = _finite_or_none(m_td_pe.group(1).replace(",", ""))
        if td_cur is not None and td_cur > 0:
            return EquityValuation(
                td_cur,
                (),
                source_url,
                earnings_day=earnings_day,
                earnings_session=earnings_session,
                is_earnings_estimate=is_earnings_estimate,
            )
    if earnings_day:
        return EquityValuation(
            None,
            (),
            source_url,
            earnings_day=earnings_day,
            earnings_session=earnings_session,
            is_earnings_estimate=is_earnings_estimate,
        )
    return None


_EQUITY_VALUATION_CACHE: dict[tuple[str, str], tuple[float, EquityValuation | None]] = {}
_EQUITY_VALUATION_ACTIVE_TTL_SEC = 4 * 3600.0
_EQUITY_VALUATION_CLOSED_TTL_SEC = 12 * 3600.0
_EQUITY_VALUATION_MISS_TTL_SEC = 900.0
_EQUITY_VALUATION_MAX_BYTES = 768 * 1024
_EQUITY_VALUATION_BREAKER_BASE_SEC = 900.0
_EQUITY_VALUATION_BREAKER_MULTS = (1.0, 4.0, 16.0)
_EQUITY_VALUATION_BREAKER_UNTIL_MONO = 0.0
_EQUITY_VALUATION_BREAKER_TRIPS = 0
_CLOSED_15M_EXT_CACHE: dict[tuple[str, str, float], tuple[float | None, float | None, str | None]] = {}


def _trip_equity_valuation_breaker(now_mono: float) -> None:
    global _EQUITY_VALUATION_BREAKER_UNTIL_MONO, _EQUITY_VALUATION_BREAKER_TRIPS
    was_active = _EQUITY_VALUATION_BREAKER_UNTIL_MONO > now_mono
    mult = _EQUITY_VALUATION_BREAKER_MULTS[
        min(_EQUITY_VALUATION_BREAKER_TRIPS, len(_EQUITY_VALUATION_BREAKER_MULTS) - 1)
    ]
    _EQUITY_VALUATION_BREAKER_UNTIL_MONO = max(
        _EQUITY_VALUATION_BREAKER_UNTIL_MONO,
        now_mono + _EQUITY_VALUATION_BREAKER_BASE_SEC * mult,
    )
    if not was_active:
        _EQUITY_VALUATION_BREAKER_TRIPS += 1


def reset_market_data_caches() -> None:
    """Clear in-memory valuation, circuit breaker, and closed-session 15m post-market caches (used by unit tests)."""
    global _EQUITY_VALUATION_BREAKER_UNTIL_MONO, _EQUITY_VALUATION_BREAKER_TRIPS
    _EQUITY_VALUATION_CACHE.clear()
    _CLOSED_15M_EXT_CACHE.clear()
    _EQUITY_VALUATION_BREAKER_UNTIL_MONO = 0.0
    _EQUITY_VALUATION_BREAKER_TRIPS = 0


async def _fetch_equity_valuations(
    client: httpx.AsyncClient,
    market_date: date,
    *,
    target_specs: Sequence[SymbolSpec] | None = None,
) -> dict[str, EquityValuation]:
    global _EQUITY_VALUATION_BREAKER_TRIPS
    sem = asyncio.Semaphore(6)
    val_timeout = httpx.Timeout(connect=3.0, read=5.0, write=4.0, pool=4.0)
    date_key = market_date.isoformat()
    hit_ttl = (
        _EQUITY_VALUATION_ACTIVE_TTL_SEC
        if is_us_trading_day(market_date)
        else _EQUITY_VALUATION_CLOSED_TTL_SEC
    )

    def _put_val_cache(ck: tuple[str, str], val: EquityValuation | None) -> None:
        _EQUITY_VALUATION_CACHE[ck] = (_time_mod.monotonic(), val)
        if len(_EQUITY_VALUATION_CACHE) > 256:
            oldest_key = next(iter(_EQUITY_VALUATION_CACHE))
            _EQUITY_VALUATION_CACHE.pop(oldest_key, None)

    async def fetch(spec: SymbolSpec) -> tuple[str, EquityValuation | None]:
        global _EQUITY_VALUATION_BREAKER_TRIPS
        cache_key = (date_key, spec.sym)
        now_mono = _time_mod.monotonic()
        cached = _EQUITY_VALUATION_CACHE.get(cache_key)
        if cached is not None:
            cached_at, cached_val = cached
            ttl = hit_ttl if cached_val is not None else _EQUITY_VALUATION_MISS_TTL_SEC
            if 0.0 <= (now_mono - cached_at) <= ttl:
                return spec.sym, cached_val

        if _EQUITY_VALUATION_BREAKER_UNTIL_MONO > now_mono:
            return spec.sym, None

        url = f"https://finance.yahoo.com/quote/{url_quote(spec.sym, safe='')}/key-statistics/"
        try:
            async with sem:
                if _EQUITY_VALUATION_BREAKER_UNTIL_MONO > _time_mod.monotonic():
                    return spec.sym, None

                async def _read_bounded() -> tuple[int, str, str, str]:
                    async with client.stream(
                        "GET",
                        url,
                        headers={"User-Agent": HTTP_USER_AGENT, "Accept": "text/html"},
                        timeout=val_timeout,
                    ) as resp:
                        st_code = resp.status_code
                        f_host = str(resp.url.host or "").lower()
                        f_path = resp.url.path.rstrip("/")
                        if st_code in {401, 403, 429, 999} or "consent.yahoo.com" in f_host:
                            return st_code, f_host, f_path, ""
                        if st_code >= 400:
                            return st_code, f_host, f_path, ""
                        chunks: list[bytes] = []
                        total_b = 0
                        async for chunk in resp.aiter_bytes(chunk_size=32768):
                            if not chunk:
                                continue
                            rem = _EQUITY_VALUATION_MAX_BYTES - total_b
                            if rem <= 0:
                                break
                            chunks.append(chunk[:rem])
                            total_b += min(len(chunk), rem)
                            if total_b >= _EQUITY_VALUATION_MAX_BYTES:
                                break
                        body_txt = b"".join(chunks).decode("utf-8", errors="ignore")
                        del chunks
                        return st_code, f_host, f_path, body_txt

                status_code, final_host, final_path, html_text = await asyncio.wait_for(
                    _read_bounded(),
                    timeout=7.0,
                )

            if status_code in {401, 403, 429, 999} or "consent.yahoo.com" in final_host:
                _trip_equity_valuation_breaker(_time_mod.monotonic())
                return spec.sym, None
            if status_code >= 400:
                _put_val_cache(cache_key, None)
                return spec.sym, None
            head_lc = html_text[:4096].lower()
            if "guce-consent" in head_lc or "consent.yahoo.com" in head_lc:
                _trip_equity_valuation_breaker(_time_mod.monotonic())
                return spec.sym, None
            if final_host != "finance.yahoo.com" or final_path != httpx.URL(url).path.rstrip("/"):
                _put_val_cache(cache_key, None)
                return spec.sym, None
            parsed = _parse_equity_valuation(html_text, url, market_date)
            del html_text
            if parsed is not None:
                _EQUITY_VALUATION_BREAKER_TRIPS = 0
            _put_val_cache(cache_key, parsed)
            return spec.sym, parsed
        except httpx.HTTPStatusError as exc:
            sc = exc.response.status_code if exc.response is not None else 0
            if sc in {401, 403, 429, 999}:
                _trip_equity_valuation_breaker(_time_mod.monotonic())
            else:
                _put_val_cache(cache_key, None)
            logger.debug("Forward P/E unavailable for %s: %s", spec.sym, exc)
            return spec.sym, None
        except Exception as exc:
            _put_val_cache(cache_key, None)
            logger.debug("Forward P/E unavailable for %s: %s", spec.sym, exc)
            return spec.sym, None

    pool = target_specs if target_specs is not None else ALL_SYMBOLS
    equities = [
        spec for spec in pool
        if spec.category.startswith("equity_") and (spec.region == "US" or spec.sym == "ASML")
    ]
    if not equities:
        return {}
    prior_cache_size = len(_EQUITY_VALUATION_CACHE)
    results = await asyncio.gather(*(fetch(spec) for spec in equities))
    if len(_EQUITY_VALUATION_CACHE) > prior_cache_size:
        gc.collect()
    return {sym: valuation for sym, valuation in results if valuation is not None}


async def _fetch_single_symbol(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    spec: SymbolSpec,
    *,
    market_session: str,
    now_utc: datetime,
    yf_sem: asyncio.Semaphore | None = None,
    req_timeout_sec: float = 8.5,
    yf_timeout_sec: float = 8.0,
    downgrade_not_found_log: bool = False,
) -> SymbolSeries:
    """Fetch a single symbol via Yahoo v8 with bounded retry and bounded yfinance fallback."""
    url_tpl = FEED_SOURCES["yahoo_v8"].url
    url = url_tpl.format(symbol=url_quote(spec.sym, safe=""))
    params = {"range": "1y", "interval": "1d", "includePrePost": "true"}

    last_exc: Exception | None = None
    last_status: int | None = None
    async with sem:
        for attempt in range(2):
            try:
                resp = await asyncio.wait_for(
                    client.get(
                        url,
                        params=params,
                        headers={"User-Agent": HTTP_USER_AGENT, "Accept": "application/json"},
                    ),
                    timeout=req_timeout_sec,
                )
                if resp.status_code == 200:
                    return _parse_yahoo_chart(
                        spec,
                        resp.json(),
                        market_session=market_session,
                        now_utc=now_utc,
                    )
                last_status = resp.status_code
                last_exc = RuntimeError(f"HTTP {resp.status_code} for {spec.sym}")
                if resp.status_code not in _RETRYABLE_HTTP_STATUSES:
                    break
            except Exception as exc:
                last_exc = exc
            if attempt == 0:
                await asyncio.sleep(0.35)

    # For speculative news-mentioned symbols, avoid noisy redundant yfinance 404 probes on HTTP 404
    if downgrade_not_found_log and last_status == 404:
        logger.debug("Skipping yfinance fallback for speculative symbol %s (%s)", spec.sym, last_exc)
        return SymbolSeries(
            spec=spec,
            dates=[],
            closes=[],
            quote=QuoteItem(
                sym=spec.sym,
                name=spec.name,
                price=None,
                chg=None,
                source="unavailable",
                tsUtc=format_utc_iso(now_utc),
            ),
        )

    try:
        yf_socket_timeout = min(6.0, yf_timeout_sec)
        if yf_sem is not None:
            async with yf_sem:
                return await asyncio.wait_for(
                    asyncio.to_thread(
                        _yfinance_fallback_sync,
                        spec,
                        timeout_sec=yf_socket_timeout,
                        quiet_not_found=downgrade_not_found_log,
                    ),
                    timeout=yf_timeout_sec,
                )
        return await asyncio.wait_for(
            asyncio.to_thread(
                _yfinance_fallback_sync,
                spec,
                timeout_sec=yf_socket_timeout,
                quiet_not_found=downgrade_not_found_log,
            ),
            timeout=yf_timeout_sec,
        )
    except Exception as yf_exc:
        yf_detail = str(yf_exc) or type(yf_exc).__name__
        low_detail = f"{last_exc} {yf_detail}".lower()
        is_not_found = (last_status == 404) or any(m in low_detail for m in _YF_NOT_FOUND_MARKERS) or "empty yfinance" in low_detail
        if downgrade_not_found_log and is_not_found:
            logger.debug("Speculative news symbol %s unavailable (%s; yf=%s)", spec.sym, last_exc, yf_detail)
        else:
            logger.warning("Failed fetching %s (%s; yf=%s)", spec.sym, last_exc, yf_detail)
        return SymbolSeries(
            spec=spec,
            dates=[],
            closes=[],
            quote=QuoteItem(
                sym=spec.sym,
                name=spec.name,
                price=None,
                chg=None,
                source="unavailable",
                tsUtc=format_utc_iso(now_utc),
            ),
        )


def _screener_request_url(base_url: str, count: int = 8) -> httpx.URL:
    """Append screener count without clobbering existing query params such as scrIds."""
    return httpx.URL(base_url).copy_merge_params({"count": str(count)})


async def _fetch_screeners(client: httpx.AsyncClient) -> list[ScreenerMover]:
    """Best-effort fetch of Yahoo day_gainers, day_losers, most_actives."""
    targets = (
        ("day_gainers", FEED_SOURCES["yahoo_screener_gainers"].url),
        ("day_losers", FEED_SOURCES["yahoo_screener_losers"].url),
        ("most_actives", FEED_SOURCES["yahoo_screener_actives"].url),
    )
    scr_timeout = httpx.Timeout(connect=3.0, read=5.0, write=4.0, pool=4.0)

    async def _one(category: str, url: str) -> list[ScreenerMover]:
        try:
            resp = await asyncio.wait_for(
                client.get(
                    _screener_request_url(url, count=8),
                    headers={"User-Agent": HTTP_USER_AGENT, "Accept": "application/json"},
                    timeout=scr_timeout,
                ),
                timeout=7.0,
            )
            if resp.status_code != 200:
                return []
            results = ((resp.json().get("finance") or {}).get("result") or [])
            if not results:
                return []
            quotes = results[0].get("quotes") or []
            out: list[ScreenerMover] = []
            for q in quotes[:8]:
                sym = str(q.get("symbol") or "").strip()
                if not sym:
                    continue
                out.append(
                    ScreenerMover(
                        category=category,
                        sym=sym,
                        name=str(q.get("shortName") or q.get("longName") or sym).strip(),
                        price=_round_or_none(_finite_or_none(q.get("regularMarketPrice")), 2),
                        chg=_round_or_none(_finite_or_none(q.get("regularMarketChangePercent")), 2),
                        volume=int(q["regularMarketVolume"]) if isinstance(q.get("regularMarketVolume"), (int, float)) else None,
                    )
                )
            return out
        except Exception as exc:
            logger.debug("Screener %s failed: %s", category, exc)
            return []

    batches = await asyncio.gather(*(_one(cat, url) for cat, url in targets))
    return [item for batch in batches for item in batch]


def _build_spark_labels(series_map: dict[str, SymbolSeries], now_utc: datetime) -> list[str]:
    """Extract 11 clean MM-DD labels anchored on ^GSPC or trading-day calendar."""
    ref = series_map.get("^GSPC") or series_map.get("SPY") or series_map.get("NVDA")
    if ref and len(ref.dates) >= 11:
        return [d[5:] for d in ref.dates[-11:]]
    base = now_utc.astimezone(TZ_ET).date()
    return [(base - timedelta(days=10 - i)).strftime("%m-%d") for i in range(11)]


def _is_valid_single_return_period(d_prev: date, d_curr: date) -> bool:
    """Return True iff (d_prev, d_curr) spans a single trading period without skipping any intermediate trading day."""
    if d_curr <= d_prev:
        return False
    if d_curr.weekday() >= 5:
        return (d_curr - d_prev).days == 1
    cursor = d_prev + timedelta(days=1)
    while cursor < d_curr:
        if is_us_trading_day(cursor):
            return False
        cursor += timedelta(days=1)
    return True


def compute_aligned_pairwise_corr(
    s_a: SymbolSeries,
    s_b: SymbolSeries,
    *,
    window: int = 20,
    min_samples: int = 8,
) -> tuple[float | None, int]:
    """Compute Pearson return correlation using only aligned single-period (start_date, end_date) returns.

    Excludes multi-day cumulative returns caused by missing intermediate trading days while
    preserving normal weekends and NYSE full-day holidays.
    """
    map_a: dict[date, float] = {}
    for d_str, c in zip(s_a.dates, s_a.closes):
        if c is None or not math.isfinite(c) or c <= 0:
            continue
        try:
            map_a[date.fromisoformat(d_str)] = float(c)
        except ValueError:
            continue

    map_b: dict[date, float] = {}
    for d_str, c in zip(s_b.dates, s_b.closes):
        if c is None or not math.isfinite(c) or c <= 0:
            continue
        try:
            map_b[date.fromisoformat(d_str)] = float(c)
        except ValueError:
            continue

    common_dates = sorted(set(map_a) & set(map_b))
    if len(common_dates) < 2:
        return None, 0

    ret_a: list[float] = []
    ret_b: list[float] = []
    for d_prev, d_curr in zip(common_dates, common_dates[1:]):
        if not _is_valid_single_return_period(d_prev, d_curr):
            continue
        pa0, pa1 = map_a[d_prev], map_a[d_curr]
        pb0, pb1 = map_b[d_prev], map_b[d_curr]
        if pa0 <= 0 or pb0 <= 0:
            continue
        ra = (pa1 / pa0) - 1.0
        rb = (pb1 / pb0) - 1.0
        if math.isfinite(ra) and math.isfinite(rb):
            ret_a.append(ra)
            ret_b.append(rb)

    if window > 0 and len(ret_a) > window:
        ret_a = ret_a[-window:]
        ret_b = ret_b[-window:]

    n_obs = len(ret_a)
    if n_obs < min_samples:
        return None, n_obs

    mean_a = math.fsum(ret_a) / n_obs
    mean_b = math.fsum(ret_b) / n_obs
    var_a = math.fsum((x - mean_a) ** 2 for x in ret_a)
    var_b = math.fsum((y - mean_b) ** 2 for y in ret_b)
    if var_a <= 0.0 or var_b <= 0.0:
        return None, n_obs
    cov = math.fsum((x - mean_a) * (y - mean_b) for x, y in zip(ret_a, ret_b))
    val = _finite_or_none(cov / math.sqrt(var_a * var_b))
    if val is None:
        return None, n_obs
    return round(max(-1.0, min(1.0, val)), 2), n_obs


def _build_corr_matrix_with_samples(
    series_map: dict[str, SymbolSeries],
) -> tuple[list[list[float]], list[list[int]]]:
    """Compute a 6x6 symmetric Pearson correlation matrix and aligned single-period sample counts."""
    n = len(CORR_SYMBOLS)
    matrix: list[list[float]] = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    samples: list[list[int]] = [[0 for _ in range(n)] for _ in range(n)]

    for i, sym_i in enumerate(CORR_SYMBOLS):
        si = series_map.get(sym_i)
        if si is not None and len(si.dates) >= 2:
            _, self_n = compute_aligned_pairwise_corr(si, si, window=20, min_samples=1)
            samples[i][i] = self_n

    for i in range(n):
        si = series_map.get(CORR_SYMBOLS[i])
        if si is None or len(si.dates) < 2:
            continue
        for j in range(i + 1, n):
            sj = series_map.get(CORR_SYMBOLS[j])
            if sj is None or len(sj.dates) < 2:
                continue
            val, n_obs = compute_aligned_pairwise_corr(si, sj, window=20, min_samples=8)
            samples[i][j] = n_obs
            samples[j][i] = n_obs
            if val is not None:
                matrix[i][j] = val
                matrix[j][i] = val
    return matrix, samples


def _build_corr_matrix(series_map: dict[str, SymbolSeries]) -> list[list[float]]:
    """Compute a 6x6 symmetric Pearson correlation matrix via pairwise common-date alignment."""
    matrix, _ = _build_corr_matrix_with_samples(series_map)
    return matrix


def _build_linkage_trend(series_map: dict[str, SymbolSeries], now_utc: datetime) -> LinkageTrend:
    """Build 30-trading-day cumulative % return scissor trend aligned on ^GSPC."""
    anchor = series_map.get("^GSPC") or series_map.get("SPY")
    if anchor and len(anchor.dates) >= 5:
        anchor_dates = anchor.dates[-30:]
    else:
        today_et = now_utc.astimezone(TZ_ET).date()
        anchor_dates = [
            (today_et - timedelta(days=29 - i)).strftime("%Y-%m-%d") for i in range(30)
        ]

    labels = [d[5:] for d in anchor_dates]
    anchor_index = pd.to_datetime(anchor_dates)

    series_out: list[LinkageTrendSeries] = []
    for sym, label in SCISSOR_SERIES:
        s = series_map.get(sym)
        if s and len(s.dates) >= 2:
            raw = pd.Series(s.closes, index=pd.to_datetime(s.dates))
            aligned = raw.reindex(raw.index.union(anchor_index)).sort_index().ffill()
            vals = aligned.reindex(anchor_index).tolist()
            base = _finite_or_none(vals[0]) if vals else None
            if base and base > 0:
                pct_vals = [
                    round(((v / base) - 1.0) * 100.0, 2)
                    if (_finite_or_none(v) is not None)
                    else 0.0
                    for v in vals
                ]
            else:
                continue  # No price at the common starting date; do not backfill future prices.
        else:
            continue  # Missing history is not a flat observed series.

        series_out.append(LinkageTrendSeries(sym=sym, label=label, values=pct_vals))

    return LinkageTrend(labels=labels, series=series_out)


def _build_rotation_assets(series_map: dict[str, SymbolSeries]) -> list[RotationAsset]:
    """Assemble 5d vs 20d rotation scatter points for core & sector tickers."""
    assets: list[RotationAsset] = []
    for sym, group in _ROTATION_GROUPS.items():
        s = series_map.get(sym)
        if not s or not s.quote:
            continue
        r5 = s.quote.r5
        r20 = s.quote.r20
        if r5 is None or r20 is None:
            continue
        assets.append(
            RotationAsset(
                sym=sym,
                name=SYMBOL_NAME_MAP.get(sym, s.quote.name or sym),
                group=group,
                r5=r5,
                r20=r20,
            )
        )
    return assets


async def fetch_market_snapshot(
    *,
    now_utc: datetime | None = None,
    include_screener: bool = True,
    timeout_sec: float = 12.0,
) -> MarketSnapshot:
    """Fetch multi-region live quotes, history, correlation matrix, and scissor trend."""
    ts_now = now_utc or datetime.now(timezone.utc)
    if ts_now.tzinfo is None:
        ts_now = ts_now.replace(tzinfo=timezone.utc)

    market_session = get_market_session(ts_now)
    sem = asyncio.Semaphore(12)
    yf_sem = asyncio.Semaphore(4)
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
    req_budget = min(timeout_sec, 8.5)

    async with httpx.AsyncClient(
        timeout=_http_timeout(timeout_sec),
        limits=limits,
        follow_redirects=True,
    ) as client:
        session_task = asyncio.create_task(fetch_session_snapshot(ts_now, market_session))
        valuations_task = asyncio.create_task(_fetch_equity_valuations(client, ts_now.astimezone(TZ_ET).date()))
        screener_task = (
            asyncio.create_task(_fetch_screeners(client))
            if (include_screener and not is_us_equity_and_futures_closed(ts_now))
            else None
        )
        tasks = [
            _fetch_single_symbol(
                client,
                sem,
                spec,
                market_session=market_session,
                now_utc=ts_now,
                yf_sem=yf_sem,
                req_timeout_sec=req_budget,
            )
            for spec in ALL_SYMBOLS
        ]
        results = await asyncio.gather(*tasks)
        session_rotation, session_prints = await session_task

        movers: list[ScreenerMover] = []
        if screener_task is not None:
            try:
                movers = await asyncio.wait_for(screener_task, timeout=8.0)
            except asyncio.TimeoutError:
                logger.debug("Screener fetch timed out; continuing without movers")
                movers = []

        try:
            valuations = await asyncio.wait_for(valuations_task, timeout=14.0)
        except asyncio.TimeoutError:
            logger.debug("Equity valuation fetch timed out; continuing without Forward P/E")
            valuations = {}

    series_map: dict[str, SymbolSeries] = {res.spec.sym: res for res in results}

    # Backfill verified same-session prints when Yahoo chart meta omits extended quotes,
    # and synthesize NIGHT_SESSION rotation from fetched Yahoo overnight quotes with zero extra calls.
    if market_session == "PRE_MARKET" and session_prints:
        for sym, sprint in session_prints.items():
            s = series_map.get(sym)
            if s and s.quote is not None and s.quote.ahPrice is None and sprint.price is not None:
                series_map[sym] = SymbolSeries(
                    spec=s.spec,
                    dates=s.dates,
                    closes=s.closes,
                    quote=s.quote.model_copy(
                        update={
                            "ahPrice": sprint.price,
                            "ahChg": sprint.change,
                            "ahSession": "PRE_MARKET",
                            "ahTradeDate": ts_now.astimezone(TZ_ET).date().isoformat(),
                            "ahSource": "session_rotation",
                            "ahTsUtc": sprint.trade_utc,
                        }
                    ),
                    high_52w=s.high_52w,
                    opens=s.opens,
                    highs=s.highs,
                    lows=s.lows,
                    volumes=s.volumes,
                    adj_closes=s.adj_closes,
                )
    elif market_session == "NIGHT_SESSION":
        night_prints: dict[str, SessionPrint] = dict(session_prints or {})
        for sym, s in series_map.items():
            q = s.quote
            if q is not None and q.ahSession == "NIGHT_SESSION" and q.ahPrice is not None and q.ahChg is not None:
                night_prints.setdefault(
                    sym,
                    SessionPrint(
                        sym=sym,
                        change=q.ahChg,
                        trade_utc=q.ahTsUtc or format_utc_iso(ts_now),
                        price=q.ahPrice,
                    ),
                )
        for sym, sprint in night_prints.items():
            s = series_map.get(sym)
            if s and s.quote is not None and s.quote.ahPrice is None and sprint.price is not None:
                series_map[sym] = SymbolSeries(
                    spec=s.spec,
                    dates=s.dates,
                    closes=s.closes,
                    quote=s.quote.model_copy(
                        update={
                            "ahPrice": sprint.price,
                            "ahChg": sprint.change,
                            "ahSession": "NIGHT_SESSION",
                            "ahTradeDate": get_us_trade_date(ts_now).isoformat(),
                            "ahSource": "session_rotation",
                            "ahTsUtc": sprint.trade_utc,
                        }
                    ),
                    high_52w=s.high_52w,
                    opens=s.opens,
                    highs=s.highs,
                    lows=s.lows,
                    volumes=s.volumes,
                    adj_closes=s.adj_closes,
                )
        if night_prints:
            synthesized = compare_prints(night_prints, ts_now, "NIGHT_SESSION")
            if session_rotation is None or len(synthesized.themes) >= len(session_rotation.themes):
                session_rotation = synthesized

    extended_notes, overnight_paths = await _enrich_intraday_15m_paths(
        series_map,
        market_session=market_session,
        now_utc=ts_now,
    )

    # Keep core symbols first, followed by benchmark + auxiliary + ecosystem + thematic symbols deduplicated.
    ordered_specs = list(
        dict.fromkeys(
            (
                *CORE_SYMBOLS,
                *BENCHMARK_SYMBOLS,
                *AUXILIARY_BENCHMARK_SYMBOLS,
                *ECOSYSTEM_SYMBOLS,
                *MACRO_REGIME_EXTRA_SYMBOLS,
                *QUANT_MACRO_SYMBOLS,
                *THEMATIC_BASKET_SYMBOLS,
            )
        )
    )
    quotes: list[QuoteItem] = []
    for spec in ordered_specs:
        s = series_map.get(spec.sym)
        if s and s.quote is not None:
            quotes.append(s.quote)
        else:
            quotes.append(
                QuoteItem(
                    sym=spec.sym,
                    name=spec.name,
                    price=None,
                    chg=None,
                    source="unavailable",
                    tsUtc=format_utc_iso(ts_now),
                )
            )

    batch_cn = format_cn_timestamp(ts_now)
    batch_et = format_et_short(ts_now)
    rot_cn: str | None = None
    rot_et: str | None = None
    if session_rotation is not None:
        rot_dt = ts_now
        try:
            rot_dt = datetime.fromisoformat(session_rotation.sampled_utc.replace("Z", "+00:00"))
        except ValueError:
            pass
        rot_cn = format_cn_timestamp(rot_dt)
        rot_et = format_et_short(rot_dt)

    live = LiveResponse(
        session_rotation=session_rotation,
        updatedAt=batch_cn,
        updatedAtEt=batch_et,
        batchUpdatedAt=batch_cn,
        batchUpdatedAtEt=batch_et,
        rotationUpdatedAt=rot_cn,
        rotationUpdatedAtEt=rot_et,
        marketSession=market_session,
        count=len(quotes),
        quotes=quotes,
    )

    spark_labels = _build_spark_labels(series_map, ts_now)
    symbol_sparks = {
        sym: _normalize_spark(s.closes, length=11)
        for sym, s in series_map.items()
    }
    corr_matrix, corr_samples = _build_corr_matrix_with_samples(series_map)
    linkage_trend = _build_linkage_trend(series_map, ts_now)
    rotation_assets = _build_rotation_assets(series_map)

    return MarketSnapshot(
        fetched_at_utc=ts_now,
        live=live,
        series_map=series_map,
        spark_labels=spark_labels,
        symbol_sparks=symbol_sparks,
        corr_labels=list(CORR_LABELS),
        corr_matrix=corr_matrix,
        linkage_trend=linkage_trend,
        rotation_assets=rotation_assets,
        movers=movers,
        valuations=valuations,
        corr_samples=corr_samples,
        extended_notes=extended_notes,
        overnight_paths=overnight_paths,
    )


_OVERNIGHT_PATH_SYMS: tuple[str, ...] = ("NQ=F", "ES=F", "CL=F", "BZ=F", "GC=F", "BTC-USD")
_EXTENDED_PRIORITY_SYMS: tuple[str, ...] = (
    "NVDA", "TSM", "AVGO", "AMD", "MU", "WDC", "STX", "MRVL", "ANET", "LITE", "COHR", "ASML",
    "IONQ", "RGTI", "QBTS", "QUBT", "ARQQ",
    "CRWD", "PANW", "NET", "FTNT", "ZS", "S",
    "VST", "GEV", "CEG", "OKLO", "SMR", "CCJ", "NBIS", "CRWV", "IREN",
    "SNOW", "CRM", "PLTR", "NOW", "DDOG",
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA",
    "LMT", "RTX", "RKLB", "ASTS", "KTOS",
    "GLD", "GDX", "NEM", "ITB", "DHI", "TLT", "XLE", "QQQ", "SMH", "SOXX",
)

# High-signal US catalyst aliases for open-universe breaking earnings / M&A / guidance discovery.
_CATALYST_TICKER_CATALOG: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "COR": ("Cencora森科拉", "equity_healthcare", ("cencora", "amerisourcebergen")),
    "AI": ("C3.ai", "equity_software", ("c3.ai", "c3 ai")),
    "NTSK": ("Netskope", "equity_cyber", ("netskope", "ntsk")),
    "ORCL": ("甲骨文", "equity_software", ("甲骨文", "oracle", "orcl")),
    "DELL": ("戴尔科技", "equity_ai", ("戴尔", "dell")),
    "SMCI": ("超微电脑", "equity_ai", ("超微电脑", "super micro", "supermicro", "smci")),
    "VRT": ("Vertiv维谛", "equity_power", ("vertiv", "维谛")),
    "ALAB": ("Astera Labs", "equity_ai", ("astera labs", "alab")),
    "ARM": ("Arm控股", "equity_ai", ("arm holdings", "arm芯片")),
    "INTC": ("英特尔", "equity_ai", ("英特尔", "intel", "intc")),
    "QCOM": ("高通", "equity_ai", ("高通", "qualcomm", "qcom")),
    "AMAT": ("应用材料", "equity_semi", ("应用材料", "applied materials", "amat")),
    "LRCX": ("泛林集团", "equity_semi", ("泛林", "lam research", "lrcx")),
    "KLAC": ("科磊", "equity_semi", ("科磊", "kla", "klac")),
    "MSFT": ("微软", "equity_tech", ("微软", "microsoft", "msft")),
    "GOOGL": ("谷歌", "equity_tech", ("谷歌", "alphabet", "googl")),
    "AMZN": ("亚马逊", "equity_tech", ("亚马逊", "amazon", "amzn")),
    "META": ("Meta", "equity_tech", ("meta platforms", "扎克伯格")),
    "TSLA": ("特斯拉", "equity_tech", ("特斯拉", "tesla", "tsla")),
    "CRWD": ("CrowdStrike", "equity_cyber", ("crowdstrike", "crwd")),
    "PANW": ("派拓网络", "equity_cyber", ("palo alto", "派拓", "panw")),
    "ZS": ("Zscaler", "equity_cyber", ("zscaler",)),
    "NET": ("Cloudflare", "equity_cyber", ("cloudflare",)),
    "FTNT": ("飞塔信息", "equity_cyber", ("fortinet", "ftnt", "飞塔")),
    "S": ("SentinelOne", "equity_cyber", ("sentinelone",)),
    "OKTA": ("Okta", "equity_cyber", ("okta",)),
    "RBRK": ("Rubrik", "equity_cyber", ("rubrik", "rbrk")),
    "IONQ": ("IonQ量子", "equity_quantum", ("ionq",)),
    "RGTI": ("Rigetti量子", "equity_quantum", ("rigetti", "rgti")),
    "QBTS": ("D-Wave量子", "equity_quantum", ("d-wave", "qbts")),
    "QUBT": ("Quantum Computing", "equity_quantum", ("quantum computing inc", "qubt")),
    "ARQQ": ("Arqit量子安全", "equity_quantum", ("arqit", "arqq")),
    "LAES": ("SEALSQ后量子", "equity_quantum", ("sealsq", "laes")),
    "WDC": ("西部数据", "equity_storage", ("western digital", "西部数据", "wdc")),
    "STX": ("希捷科技", "equity_storage", ("seagate", "希捷", "stx")),
    "MDB": ("MongoDB", "equity_software", ("mongodb", "mdb")),
    "DDOG": ("Datadog", "equity_software", ("datadog", "ddog")),
    "NOW": ("ServiceNow", "equity_software", ("servicenow",)),
    "WDAY": ("Workday", "equity_software", ("workday", "wday")),
    "ADBE": ("Adobe", "equity_software", ("adobe", "adbe")),
    "APP": ("AppLovin", "equity_software", ("applovin",)),
    "LEN": ("莱纳建筑", "equity_housing", ("莱纳建筑", "lennar")),
    "NOC": ("诺斯罗普", "equity_defense", ("诺斯罗普", "northrop")),
    "GD": ("通用动力", "equity_defense", ("通用动力", "general dynamics")),
    "RKLB": ("Rocket Lab", "equity_space_defense", ("rocket lab", "rklb")),
    "ASTS": ("AST太空移动", "equity_space_defense", ("ast spacemobile", "asts")),
    "LUNR": ("Intuitive Machines", "equity_space_defense", ("intuitive machines", "lunr")),
    "KTOS": ("Kratos防务", "equity_space_defense", ("kratos", "ktos")),
    "XOM": ("埃克森美孚", "equity_energy", ("埃克森美孚", "exxon")),
    "CVX": ("雪佛龙", "equity_energy", ("雪佛龙", "chevron")),
    "OKLO": ("Oklo核电", "equity_power", ("oklo",)),
    "SMR": ("NuScale核电", "equity_power", ("nuscale",)),
    "CCJ": ("Cameco铀业", "equity_power", ("cameco", "ccj")),
}
_EXPLICIT_TICKER_RE = re.compile(
    r"(?:(?:NASDAQ|NYSE)\s*[:：]\s*([A-Z]{2,5})\b|[（(]([A-Z]{2,5})(?:\.US|\.O|\.N)?[)）]|(?<![A-Za-z0-9_])\$([A-Z]{2,5})\b)"
)
_NON_EQUITY_STOPWORDS = frozenset({
    "AI", "CEO", "CFO", "COO", "CTO", "SEC", "FED", "FOMC", "ECB", "BOJ", "OPEC",
    "CPI", "PCE", "PPI", "GDP", "PMI", "ISM", "ADP", "NFP", "JOLTS", "ETF", "ADR",
    "USD", "EUR", "JPY", "CNY", "HKD", "TWD", "KRW", "GBP", "BTC", "ETH",
    "HBM", "GPU", "CPU", "NPU", "TPU", "ASIC", "SAAS", "PAAS", "IAAS", "ARR", "CSP", "LLM", "CPO",
    "YOY", "QOQ", "MOM", "EPS", "ROE", "FCF", "PE", "PEG", "IPO", "ATH", "API",
    "NDAA", "NATO", "DOJ", "FTC", "FDA", "EIA", "IEA", "IMF", "WTO", "VIX", "DXY",
    "NIST", "CISA", "FCC", "FAA", "EPA", "HHS", "DOD", "DOE", "DOC", "BIS", "PQC",
    # Market-structure, macro, regulatory & geopolitical acronyms (never real equity tickers)
    "NBBO", "SDR", "DRC",
    "FINRA", "CFTC", "FDIC", "CFPB", "OFAC", "FSOC", "DTCC", "NSCC", "FICC",
    "PCAOB", "FASB", "GAAP", "IFRS", "ESMA", "CSRC", "PBOC",
    "SOFR", "LIBOR", "EFFR", "IORB", "ONRRP", "ZIRP", "NIRP", "SAAR",
    "EBITDA", "EBIT", "ROIC", "WACC", "SPAC", "CAGR", "NFIB", "NAHB", "UMICH",
    "ASEAN", "BRICS", "OECD", "APEC", "DPRK", "UNSC", "USMCA", "ITAR",
    "FERC", "NERC", "ERCOT", "CAISO", "VWAP", "TWAP", "KYC", "AML", "SRO", "LBO",
    "UST", "RRP", "TGA", "YCC", "UAE", "KSA", "GCC", "PRC", "ROK", "USA", "UK", "EU", "UN", "WHO",
    "CHF", "AUD", "CAD", "NZD", "SGD", "INR", "BRL", "MXN", "ZAR", "TRY", "PLN", "SEK", "NOK", "DKK",
    "USDT", "USDC", "HUD", "OSHA", "USDA", "USPS", "TSA", "NSA", "CIA", "FBI", "DHS", "DOT", "OMB", "CBO", "GAO",
    # Major cryptocurrency tickers (prevent $TICKER regex from pulling crypto / shell collisions)
    "SOL", "XRP", "BNB", "DOGE", "ADA", "AVAX", "LINK", "QNT", "SUI", "TON", "PEPE", "SHIB",
    "HBAR", "LTC", "BCH", "UNI", "AAVE", "NEAR", "APT", "ARB", "XLM", "TRX", "ATOM", "ETC", "FIL",
})


def _extract_15m_extended_and_path(
    sym: str,
    payload: dict[str, Any],
    series: SymbolSeries,
    *,
    market_session: str,
    now_utc: datetime,
) -> tuple[float | None, float | None, str | None, str | None]:
    """Parse Yahoo 5d/15m chart (includePrePost=true) for post/pre-market close & overnight reversal path."""
    result_list = (payload.get("chart") or {}).get("result") or []
    if not result_list or series.quote is None or not series.quote.price:
        return None, None, None, None

    res = result_list[0]
    timestamps = res.get("timestamp") or []
    q_block = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    raw_hi = q_block.get("high") or []
    raw_lo = q_block.get("low") or []
    raw_cl = q_block.get("close") or []

    bars: list[tuple[datetime, float, float, float]] = []
    for idx, (ts, c_val) in enumerate(zip(timestamps, raw_cl)):
        c = _finite_or_none(c_val)
        if c is None or c <= 0:
            continue
        hi = _finite_or_none(raw_hi[idx]) if idx < len(raw_hi) else None
        lo = _finite_or_none(raw_lo[idx]) if idx < len(raw_lo) else None
        h_eff = max(hi if (hi is not None and hi > 0) else c, c)
        l_eff = min(lo if (lo is not None and lo > 0) else c, c)
        dt_et = datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone(TZ_ET)
        bars.append((dt_et, l_eff, h_eff, c))

    if not bars:
        return None, None, None, None

    reg_px = float(series.quote.price)
    prec = 4 if reg_px < 10 else 2

    # 1) Futures / 24h assets: compute overnight/session trough -> peak -> current reversal path
    if sym in _OVERNIGHT_PATH_SYMS:
        from src.config import is_cme_futures_open

        if not sym.upper().endswith("-USD") and not is_cme_futures_open(now_utc):
            # CME futures are closed on weekend/major holiday; do not emit prior-day 15m path as live action.
            return None, None, None, None
        recent = bars[-64:]
        cur_chg = series.quote.chg
        if cur_chg is None or (1.0 + cur_chg / 100.0) <= 0 or len(recent) < 4:
            return None, None, None, None
        prev_ref = reg_px / (1.0 + cur_chg / 100.0)
        lo_bar = min(recent, key=lambda b: b[1])
        hi_bar = max(recent, key=lambda b: b[2])
        lo_px, hi_px = lo_bar[1], hi_bar[2]
        lo_chg = ((lo_px / prev_ref) - 1.0) * 100.0
        hi_chg = ((hi_px / prev_ref) - 1.0) * 100.0
        if lo_bar[0] < hi_bar[0] and lo_chg <= -0.35 and (cur_chg - lo_chg) >= 0.65:
            flip_txt = "深V翻红" if cur_chg >= 0 else "探底显著回升"
            path_note = (
                f"盘后/夜盘一度跌至 {lo_px:.{prec}f}({lo_chg:+.2f}%)，随后{flip_txt}至 {reg_px:.{prec}f}({cur_chg:+.2f}%)，"
                f"自低点拉升 +{cur_chg - lo_chg:.2f} 个百分点"
            )
        elif hi_bar[0] < lo_bar[0] and hi_chg >= 0.35 and (hi_chg - cur_chg) >= 0.65:
            path_note = (
                f"夜盘/日内一度冲高至 {hi_px:.{prec}f}({hi_chg:+.2f}%) 后回吐至 {reg_px:.{prec}f}({cur_chg:+.2f}%)"
            )
        else:
            path_note = (
                f"近段波动区间 {lo_px:.{prec}f}({lo_chg:+.2f}%)–{hi_px:.{prec}f}({hi_chg:+.2f}%)，现报 {reg_px:.{prec}f}({cur_chg:+.2f}%)"
            )
        return None, None, None, path_note

    # 2) US cash equities/ETFs: recover exact 16:00-20:00 ET post-market terminal close & pre-market print
    now_et = now_utc.astimezone(TZ_ET)
    if market_session == "PRE_MARKET":
        today_str = now_et.date().isoformat()
        pre_bars = [b for b in bars if b[0].strftime("%Y-%m-%d") == today_str and time(4, 0) <= b[0].time() < time(9, 30)]
        if not pre_bars:
            return None, None, None, None
        last_px = pre_bars[-1][3]
        lo_px = min(b[1] for b in pre_bars)
        hi_px = max(b[2] for b in pre_bars)
        chg_pct = ((last_px / reg_px) - 1.0) * 100.0
        note = f"盘前最新 ${last_px:.{prec}f} ({chg_pct:+.2f}%，盘前区间 ${lo_px:.{prec}f}–${hi_px:.{prec}f})"
        return _round_or_none(last_px, prec), _round_or_none(chg_pct, 2), note, None

    if market_session == "NIGHT_SESSION":
        # Contrast live NIGHT_SESSION price against last session's 20:00 ET post-market terminal close
        # without overwriting the live NIGHT_SESSION ahPrice.
        post_px: float | None = None
        if series.dates:
            last_session_str = series.dates[-1]
            close_t = get_market_close(date.fromisoformat(last_session_str))
            ah_bars = [
                b for b in bars
                if b[0].strftime("%Y-%m-%d") == last_session_str and close_t <= b[0].time() <= time(20, 0)
            ]
            if ah_bars:
                post_px = ah_bars[-1][3]
        if series.quote.ahSession == "NIGHT_SESSION" and series.quote.ahPrice is not None:
            night_px = float(series.quote.ahPrice)
            night_chg = series.quote.ahChg if series.quote.ahChg is not None else ((night_px / reg_px) - 1.0) * 100.0
            if post_px is not None and post_px > 0:
                vs_post_pct = ((night_px / post_px) - 1.0) * 100.0
                if abs(vs_post_pct) >= 0.5:
                    dir_lbl = "拉升" if vs_post_pct > 0 else "回落"
                    note = (
                        f"夜盘实时 ${night_px:.{prec}f} ({night_chg:+.2f}%，"
                        f"较上日20:00盘后 ${post_px:.{prec}f} {dir_lbl} {vs_post_pct:+.2f}%)"
                    )
                else:
                    note = f"夜盘实时 ${night_px:.{prec}f} ({night_chg:+.2f}%，基本持平上日20:00盘后 ${post_px:.{prec}f})"
            else:
                note = f"夜盘实时 ${night_px:.{prec}f} (较上日收盘 {night_chg:+.2f}%)"
            return None, None, note, None
        return None, None, None, None

    if market_session in ("AFTER_HOURS", "OFF_HOURS", "HOLIDAY") and series.dates:
        from src.config import get_after_hours_close

        last_session_str = series.dates[-1]
        last_session_d = date.fromisoformat(last_session_str)
        close_t = get_market_close(last_session_d)
        ah_end_t = get_after_hours_close(last_session_d)
        ah_bars = [
            b for b in bars
            if b[0].strftime("%Y-%m-%d") == last_session_str and close_t <= b[0].time() <= ah_end_t
        ]
        if not ah_bars:
            return None, None, None, None
        last_dt, _, _, last_px = ah_bars[-1]
        lo_px = min(b[1] for b in ah_bars)
        hi_px = max(b[2] for b in ah_bars)
        chg_pct = ((last_px / reg_px) - 1.0) * 100.0
        end_hour = ah_end_t.hour
        is_terminal = (last_dt.hour == end_hour - 1 and last_dt.minute >= 45) or last_dt.hour == end_hour
        if is_terminal:
            end_lbl = "17:00半日市盘后终盘" if end_hour == 17 else "20:00盘后终盘"
        else:
            end_lbl = f"{last_dt.strftime('%H:%M')}盘后"
        date_prefix = f"{last_session_str[5:]} " if last_session_str != now_et.date().isoformat() else ""
        note = f"{date_prefix}{end_lbl} ${last_px:.{prec}f} ({chg_pct:+.2f}%，盘后低/高 ${lo_px:.{prec}f}/${hi_px:.{prec}f})"
        return _round_or_none(last_px, prec), _round_or_none(chg_pct, 2), note, None

    return None, None, None, None


async def _enrich_intraday_15m_paths(
    series_map: dict[str, SymbolSeries],
    *,
    market_session: str,
    now_utc: datetime,
    target_syms: list[str] | None = None,
    timeout_sec: float = 6.5,
) -> tuple[dict[str, str], dict[str, str]]:
    """Fetch 5d/15m (includePrePost=true) bars to preserve 20:00 ET post-market closes & futures paths."""
    if target_syms is None:
        from src.config import is_cme_futures_open

        eq_syms = (
            [s for s in _EXTENDED_PRIORITY_SYMS if s in series_map]
            if market_session in ("NIGHT_SESSION", "AFTER_HOURS", "OFF_HOURS", "PRE_MARKET", "HOLIDAY")
            else []
        )
        cme_open = is_cme_futures_open(now_utc)
        fut_syms = [
            s for s in _OVERNIGHT_PATH_SYMS
            if s in series_map and (s.upper().endswith("-USD") or cme_open)
        ]
        targets = list(dict.fromkeys((*fut_syms, *eq_syms)))
    else:
        targets = [s for s in target_syms if s in series_map]

    if not targets:
        return {}, {}

    sem = asyncio.Semaphore(12)
    url_tpl = FEED_SOURCES["yahoo_v8"].url
    ext_notes: dict[str, str] = {}
    ov_paths: dict[str, str] = {}
    is_closed_cash_session = market_session in ("OFF_HOURS", "HOLIDAY") and target_syms is None

    def _apply_ah_backfill(sym: str, s: SymbolSeries, ah_px: float | None, ah_chg: float | None) -> None:
        if ah_px is not None and s.quote is not None and s.quote.ahPrice is None and market_session != "NIGHT_SESSION":
            inferred_sess: Literal["PRE_MARKET", "AFTER_HOURS"] = (
                "PRE_MARKET" if market_session == "PRE_MARKET" else "AFTER_HOURS"
            )
            inferred_trade_date = (
                now_utc.astimezone(TZ_ET).date().isoformat()
                if inferred_sess == "PRE_MARKET"
                else (s.dates[-1] if s.dates else now_utc.astimezone(TZ_ET).date().isoformat())
            )
            series_map[sym] = SymbolSeries(
                spec=s.spec,
                dates=s.dates,
                closes=s.closes,
                quote=s.quote.model_copy(
                    update={
                        "ahPrice": ah_px,
                        "ahChg": ah_chg,
                        "ahSession": inferred_sess,
                        "ahTradeDate": inferred_trade_date,
                        "ahSource": "yahoo_15m",
                        "ahTsUtc": format_utc_iso(now_utc),
                    }
                ),
                high_52w=s.high_52w,
                opens=s.opens,
                highs=s.highs,
                lows=s.lows,
                volumes=s.volumes,
                adj_closes=s.adj_closes,
            )

    remaining_targets: list[str] = []
    for sym in targets:
        s = series_map.get(sym)
        if s is None or s.quote is None or s.quote.price is None:
            continue
        is_fut_or_crypto = sym.upper().endswith(("=F", "-USD"))
        if is_closed_cash_session and not is_fut_or_crypto and s.dates:
            ck = (sym, str(s.dates[-1])[:10], round(float(s.quote.price), 4))
            if ck in _CLOSED_15M_EXT_CACHE:
                c_px, c_chg, c_note = _CLOSED_15M_EXT_CACHE[ck]
                if c_note:
                    ext_notes[sym] = c_note
                _apply_ah_backfill(sym, s, c_px, c_chg)
                continue
        remaining_targets.append(sym)

    if not remaining_targets:
        return ext_notes, ov_paths

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(connect=3.0, read=5.0, write=4.0, pool=4.0),
        limits=httpx.Limits(max_connections=24, max_keepalive_connections=12),
        follow_redirects=True,
    ) as client:
        async def _one(sym: str) -> None:
            s = series_map.get(sym)
            if s is None or s.quote is None or s.quote.price is None:
                return
            url = url_tpl.format(symbol=url_quote(sym, safe=""))
            async with sem:
                try:
                    resp = await asyncio.wait_for(
                        client.get(
                            url,
                            params={"range": "5d", "interval": "15m", "includePrePost": "true"},
                            headers={"User-Agent": HTTP_USER_AGENT, "Accept": "application/json"},
                        ),
                        timeout=min(5.0, timeout_sec),
                    )
                    if resp.status_code != 200:
                        return
                    ah_px, ah_chg, ext_note, path_note = _extract_15m_extended_and_path(
                        sym,
                        resp.json(),
                        s,
                        market_session=market_session,
                        now_utc=now_utc,
                    )
                    if ext_note:
                        ext_notes[sym] = ext_note
                    if path_note:
                        ov_paths[sym] = path_note
                    if is_closed_cash_session and not sym.upper().endswith(("=F", "-USD")) and s.dates:
                        ck = (sym, str(s.dates[-1])[:10], round(float(s.quote.price), 4))
                        _CLOSED_15M_EXT_CACHE[ck] = (ah_px, ah_chg, ext_note)
                        if len(_CLOSED_15M_EXT_CACHE) > 256:
                            _CLOSED_15M_EXT_CACHE.pop(next(iter(_CLOSED_15M_EXT_CACHE)), None)
                    _apply_ah_backfill(sym, s, ah_px, ah_chg)
                except Exception as exc:
                    logger.debug("15m extended path fetch skipped for %s: %s", sym, exc)

        try:
            await asyncio.wait_for(asyncio.gather(*(_one(sym) for sym in remaining_targets)), timeout=timeout_sec + 1.5)
        except asyncio.TimeoutError:
            logger.debug("15m extended path batch timed out; keeping partial results")

    return ext_notes, ov_paths


def discover_catalyst_symbols(
    existing_syms: set[str],
    wire_texts: list[str],
    movers: list[ScreenerMover],
    *,
    max_count: int = 10,
) -> list[SymbolSpec]:
    """Identify breaking open-universe US catalyst tickers from news wires and top screeners."""
    if max_count <= 0:
        return []
    from src.ingestion.news_aggregator import keyword_matches_text

    found: list[SymbolSpec] = []
    seen: set[str] = set(s.upper() for s in existing_syms)
    blob = "\n".join(wire_texts)

    # 1) Curated high-signal company/ticker mentions in breaking news wires (e.g. C3.ai -> AI, Netskope -> NTSK)
    for sym, (cn_name, cat, aliases) in _CATALYST_TICKER_CATALOG.items():
        if sym in seen:
            continue
        if any(keyword_matches_text(blob, alias) for alias in aliases):
            seen.add(sym)
            found.append(SymbolSpec(sym, cn_name, cat, region="US"))
            if len(found) >= max_count:
                return found

    # 2) Explicit parenthesized, exchange-prefixed, or cashtag tickers in news wires: (TICKER) / NASDAQ:TICKER / $TICKER
    for text in wire_texts:
        for m in _EXPLICIT_TICKER_RE.finditer(text or ""):
            cand = (m.group(1) or m.group(2) or m.group(3) or "").strip().upper()
            if not cand or cand in seen or cand in _NON_EQUITY_STOPWORDS:
                continue
            seen.add(cand)
            found.append(SymbolSpec(cand, cand, "equity_catalyst", region="US"))
            if len(found) >= max_count:
                return found

    # 3) High-magnitude non-penny Yahoo Screener movers
    ranked_movers = sorted(
        [mv for mv in movers if mv.price and mv.price >= 8.0 and mv.chg is not None and abs(mv.chg) >= 6.0],
        key=lambda mv: abs(mv.chg or 0.0),
        reverse=True,
    )
    for mv in ranked_movers:
        sym = mv.sym.strip().upper()
        if not sym or not re.fullmatch(r"[A-Z]{1,5}", sym) or sym in seen or sym in _NON_EQUITY_STOPWORDS:
            continue
        seen.add(sym)
        found.append(SymbolSpec(sym, mv.name[:24] or sym, "equity_catalyst", region="US"))
        if len(found) >= max_count:
            return found

    return found


_SPECULATIVE_MIN_AVG_DOLLAR_VOL_5D = 5_000_000.0


def _passes_speculative_liquidity_gate(
    series: SymbolSeries,
    *,
    min_avg_dollar_vol: float = _SPECULATIVE_MIN_AVG_DOLLAR_VOL_5D,
    window: int = 5,
) -> bool:
    """Require valid price/volume and >=5M USD 5D average dollar volume for non-whitelisted speculative symbols."""
    if (
        series.quote is None
        or series.quote.price is None
        or not math.isfinite(series.quote.price)
        or series.quote.price <= 0
    ):
        return False
    if not series.closes or not series.volumes:
        return False
    k = min(len(series.closes), window)
    if k <= 0 or len(series.volumes) < k:
        return False
    recent_closes = series.closes[-k:]
    recent_vols = series.volumes[-k:]
    dollar_vols: list[float] = []
    positive_vol_days = 0
    for raw_c, raw_v in zip(recent_closes, recent_vols):
        c = _finite_or_none(raw_c)
        v = _finite_or_none(raw_v)
        if c is None or c <= 0 or v is None or v < 0:
            return False
        if v > 0:
            positive_vol_days += 1
        dollar_vols.append(c * v)
    if not dollar_vols or positive_vol_days == 0:
        return False
    if k >= window and positive_vol_days < 3:
        return False
    return (sum(dollar_vols) / len(dollar_vols)) >= min_avg_dollar_vol


async def enrich_snapshot_with_catalysts(
    market: MarketSnapshot,
    wire_texts: list[str],
    *,
    now_utc: datetime | None = None,
    max_count: int = 10,
    timeout_sec: float = 7.0,
    pinned_symbols: tuple[str, ...] = (),
) -> MarketSnapshot:
    """Dynamically fetch breaking news-catalyst US equities and attach regular + post-market quotes."""
    ts_now = now_utc or market.fetched_at_utc
    existing_syms = set(market.series_map.keys())
    pinned_specs: list[SymbolSpec] = []
    for raw_sym in pinned_symbols:
        sym_u = (raw_sym or "").strip().upper()
        if sym_u and sym_u not in existing_syms and all(sp.sym != sym_u for sp in pinned_specs):
            cat_meta = _CATALYST_TICKER_CATALOG.get(sym_u)
            cn_label = cat_meta[0] if cat_meta else SYMBOL_NAME_MAP.get(sym_u, sym_u)
            cat_label = (
                cat_meta[1]
                if cat_meta
                else ("cash_etf" if is_cash_like_etf(sym_u) else ("rates_etf" if is_bond_hedge_etf(sym_u) else "equity_catalyst"))
            )
            pinned_specs.append(SymbolSpec(sym_u, cn_label, cat_label, region="US"))
    discovered = (
        discover_catalyst_symbols(
            existing_syms | {sp.sym for sp in pinned_specs},
            wire_texts,
            market.movers,
            max_count=max_count,
        )
        if max_count > 0
        else []
    )
    specs = [*pinned_specs, *discovered]
    if not specs:
        return market
    pinned_sym_set = {sp.sym for sp in pinned_specs}

    market_session = market.live.marketSession
    sem = asyncio.Semaphore(8)
    yf_sem = asyncio.Semaphore(2)
    async with httpx.AsyncClient(
        timeout=_http_timeout(timeout_sec),
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        follow_redirects=True,
    ) as client:
        fetched = await asyncio.gather(
            *(
                _fetch_single_symbol(
                    client,
                    sem,
                    sp,
                    market_session=market_session,
                    now_utc=ts_now,
                    yf_sem=yf_sem,
                    req_timeout_sec=min(5.0, timeout_sec),
                    yf_timeout_sec=4.0,
                    downgrade_not_found_log=(sp.sym not in pinned_sym_set),
                )
                for sp in specs
            )
        )
        accepted_fetched: list[SymbolSeries] = []
        for res in fetched:
            if res.quote is None or res.quote.price is None or res.quote.price <= 0:
                continue
            sym_u = res.spec.sym.upper()
            is_whitelisted = (
                sym_u in pinned_sym_set
                or sym_u in SYMBOL_SPEC_MAP
                or sym_u in _CATALYST_TICKER_CATALOG
            )
            if not is_whitelisted and not _passes_speculative_liquidity_gate(res):
                logger.debug(
                    "Dropped illiquid speculative catalyst symbol %s (price=%s, bars=%d, vols=%d)",
                    res.spec.sym,
                    res.quote.price,
                    len(res.closes),
                    len(res.volumes),
                )
                continue
            accepted_fetched.append(res)
        added_eq_specs = [
            res.spec
            for res in accepted_fetched
            if res.quote is not None
            and res.quote.price is not None
            and res.quote.price > 0
            and res.spec.category.startswith("equity_")
            and res.spec.sym not in market.valuations
        ]
        if added_eq_specs:
            try:
                extra_vals = await asyncio.wait_for(
                    _fetch_equity_valuations(
                        client,
                        ts_now.astimezone(TZ_ET).date(),
                        target_specs=added_eq_specs,
                    ),
                    timeout=min(6.0, timeout_sec),
                )
                if extra_vals:
                    market.valuations.update(extra_vals)
            except Exception as exc:
                logger.debug("Catalyst equity valuation enrichment skipped: %s", exc)

    added_syms: list[str] = []
    for res in accepted_fetched:
        if res.quote is not None and res.quote.price is not None and res.quote.price > 0:
            market.series_map[res.spec.sym] = res
            market.symbol_sparks[res.spec.sym] = _normalize_spark(res.closes, length=11)
            added_syms.append(res.spec.sym)

    if not added_syms:
        return market

    extra_notes, _ = await _enrich_intraday_15m_paths(
        market.series_map,
        market_session=market_session,
        now_utc=ts_now,
        target_syms=added_syms,
        timeout_sec=5.0,
    )
    market.extended_notes.update(extra_notes)

    existing_quote_syms = {q.sym for q in market.live.quotes}
    new_quotes = list(market.live.quotes)
    cat_quotes: list[QuoteItem] = list(market.catalyst_quotes)
    for sym in added_syms:
        q = market.series_map[sym].quote
        if q is not None:
            cat_quotes.append(q)
            if sym not in existing_quote_syms:
                new_quotes.append(q)
                existing_quote_syms.add(sym)

    market.catalyst_quotes = cat_quotes
    market.live = LiveResponse(
        session_rotation=market.live.session_rotation,
        updatedAt=market.live.updatedAt,
        updatedAtEt=market.live.updatedAtEt,
        batchUpdatedAt=market.live.batchUpdatedAt,
        batchUpdatedAtEt=market.live.batchUpdatedAtEt,
        rotationUpdatedAt=market.live.rotationUpdatedAt,
        rotationUpdatedAtEt=market.live.rotationUpdatedAtEt,
        marketSession=market.live.marketSession,
        count=len(new_quotes),
        staleCount=market.live.staleCount,
        quotes=new_quotes,
    )
    return market
