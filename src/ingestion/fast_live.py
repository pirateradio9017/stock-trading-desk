"""Time-ranked regular-session quotes for the always-on VPS."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote as url_quote

import httpx

from src.config import (
    AUXILIARY_BENCHMARK_SYMBOLS,
    BENCHMARK_SYMBOLS,
    CORE_SYMBOLS,
    ECOSYSTEM_SYMBOLS,
    FEED_SOURCES,
    HTTP_USER_AGENT,
    MACRO_REGIME_EXTRA_SYMBOLS,
    QUANT_MACRO_SYMBOLS,
    ROTATION_THEMES,
    SYMBOL_NAME_MAP,
    SYMBOL_SPEC_MAP,
    THEMATIC_BASKET_SYMBOLS,
    SymbolSpec,
    TZ_ET,
    format_cn_timestamp,
    format_et_short,
    format_utc_iso,
    get_market_session,
    get_us_trade_date,
    is_bond_hedge_etf,
    is_cash_like_etf,
)
from src.ingestion.market_data import _parse_yahoo_chart
from src.ingestion.session_rotation import (
    CNBC_BATCH_URL,
    CNBC_NIGHT_MKT_TYPES,
    EXTRA_SESSION_SYMBOLS,
    _parse_iso_ts,
    compare_prints,
    extract_yahoo_overnight_quote,
    fetch_session_snapshot,
    is_us_cash_overnight_symbol,
    parse_cnbc_print,
)
from src.models.schemas import LiveResponse, QuoteItem, SessionPrint, SessionRotation

logger = logging.getLogger(__name__)

CNBC_MACRO_MAP: tuple[tuple[str, str], ...] = (
    ("^GSPC", ".SPX"),
    ("^IXIC", ".IXIC"),
    ("^VIX", ".VIX"),
    ("^VIX3M", ".VIX3M"),
    ("^MOVE", ".MOVE"),
    ("^TNX", "US10Y"),
    ("^FVX", "US5Y"),
    ("^IRX", "US3M"),
    ("BTC-USD", "BTC.CM="),
    ("GC=F", "@GC.1"),
    ("SI=F", "@SI.1"),
    ("HG=F", "@HG.1"),
    ("BZ=F", "@LCO.1"),
    ("CL=F", "@CL.1"),
    ("JPY=X", "JPY="),
    ("DX-Y.NYB", ".DXY"),
    ("ES=F", "@SP.1"),
    ("NQ=F", "@ND.1"),
    ("^N225", ".N225"),
    ("^KS11", ".KS11"),
    ("^TWII", ".TWII"),
    ("^HSI", ".HSI"),
    ("000001.SS", ".SSEC"),
    ("2330.TW", "2330-TW"),
    ("^GDAXI", ".GDAXI"),
    ("^STOXX50E", ".STOXX50E"),
    ("ASML.AS", "ASML-NL"),
)

_ROTATION_SYMBOLS: tuple[str, ...] = tuple(
    dict.fromkeys(("SPY", *(sym for syms in ROTATION_THEMES.values() for sym in syms)))
)
CNBC_EQUITY_SYMBOLS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *_ROTATION_SYMBOLS,
            *EXTRA_SESSION_SYMBOLS,
            *(s.sym for s in ECOSYSTEM_SYMBOLS),
            *(s.sym for s in THEMATIC_BASKET_SYMBOLS),
            *(s.sym for s in MACRO_REGIME_EXTRA_SYMBOLS if s.category.endswith("etf")),
        )
    )
)
CNBC_MACRO_SYMBOLS: tuple[str, ...] = tuple(cnbc for _, cnbc in CNBC_MACRO_MAP)
CNBC_TO_CANONICAL: dict[str, str] = {
    **{sym: sym for sym in CNBC_EQUITY_SYMBOLS},
    **{cnbc: canon for canon, cnbc in CNBC_MACRO_MAP},
    **{cnbc.upper(): canon for canon, cnbc in CNBC_MACRO_MAP},
}


def _ordered_live_specs() -> list[SymbolSpec]:
    seen: set[str] = set()
    out: list[SymbolSpec] = []
    for spec in (
        *CORE_SYMBOLS,
        *BENCHMARK_SYMBOLS,
        *AUXILIARY_BENCHMARK_SYMBOLS,
        *ECOSYSTEM_SYMBOLS,
        *MACRO_REGIME_EXTRA_SYMBOLS,
        *QUANT_MACRO_SYMBOLS,
        *THEMATIC_BASKET_SYMBOLS,
    ):
        if spec.sym not in seen:
            seen.add(spec.sym)
            out.append(spec)
    return out


LIVE_SPECS: tuple[SymbolSpec, ...] = tuple(_ordered_live_specs())

_LIVE_TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.^=-]{0,11}$")


def _extract_tickers_from_stocks_str(raw: str | None) -> list[str]:
    out: list[str] = []
    for chunk in re.split(r"[,，、;；|]", str(raw or "")):
        sym = chunk.partition(":")[0].strip().upper()
        if sym and _LIVE_TICKER_RE.fullmatch(sym) and sym not in out:
            out.append(sym)
    return out


def extract_active_state_symbols(state: Any | None) -> list[str]:
    """Extract all symbols appearing in setups, mainlines, and candidates so /api/live covers 100% of them."""
    if state is None:
        return []
    out: list[str] = []
    seen: set[str] = set()

    def _add(raw_sym: Any) -> None:
        sym = str(raw_sym or "").strip().upper()
        if sym and _LIVE_TICKER_RE.fullmatch(sym) and sym not in seen:
            seen.add(sym)
            out.append(sym)

    is_dict = isinstance(state, dict)
    setups = state.get("setups", []) if is_dict else (getattr(state, "setups", None) or [])
    for s in setups:
        _add(s.get("symbol") if isinstance(s, dict) else getattr(s, "symbol", None))

    def _add_known_only(raw_sym: Any) -> None:
        sym = str(raw_sym or "").strip().upper()
        if sym and (sym in SYMBOL_SPEC_MAP or is_cash_like_etf(sym) or is_bond_hedge_etf(sym)):
            _add(sym)

    mainlines = state.get("mainlines", []) if is_dict else (getattr(state, "mainlines", None) or [])
    for m in mainlines:
        anchor = m.get("anchor_sym") if isinstance(m, dict) else getattr(m, "anchor_sym", None)
        stocks = m.get("stocks") if isinstance(m, dict) else getattr(m, "stocks", None)
        _add_known_only(anchor)
        for tok in _extract_tickers_from_stocks_str(stocks):
            _add_known_only(tok)

    candidates = state.get("candidates", []) if is_dict else (getattr(state, "candidates", None) or [])
    for c in candidates:
        stocks = c.get("stocks") if isinstance(c, dict) else getattr(c, "stocks", None)
        for tok in _extract_tickers_from_stocks_str(stocks):
            _add_known_only(tok)

    return out


def build_live_specs(extra_symbols: Sequence[str] | None = None) -> tuple[SymbolSpec, ...]:
    """Return canonical LIVE_SPECS merged with any dynamic symbols from active state setups/mainlines/candidates."""
    out: list[SymbolSpec] = list(LIVE_SPECS)
    seen: set[str] = {s.sym for s in out}
    for raw in extra_symbols or ():
        sym = str(raw or "").strip().upper()
        if not sym or sym in seen or not _LIVE_TICKER_RE.fullmatch(sym):
            continue
        seen.add(sym)
        known = SYMBOL_SPEC_MAP.get(sym)
        if known is not None:
            out.append(known)
        else:
            cat = "cash_etf" if is_cash_like_etf(sym) else ("rates_etf" if is_bond_hedge_etf(sym) else "equity_catalyst")
            out.append(SymbolSpec(sym, SYMBOL_NAME_MAP.get(sym, sym), cat, region="US"))
    return tuple(out)


def _nasdaq_print(row: dict, now: datetime) -> SessionPrint | None:
    sym = row.get("symbol")
    if sym not in CNBC_EQUITY_SYMBOLS or str(row.get("marketStatus")).lower() not in {"open", "market open"}:
        return None
    price = _clean_float(row.get("lastSalePrice"))
    change = _clean_float(row.get("percentageChange"))
    if price is None or price <= 0 or change is None:
        return None
    raw = str(row.get("lastTradeTimestampDateTime") or "")
    stamp = _parse_iso_ts(raw)
    if stamp is None:
        # Nasdaq displays ET in its human-readable trade time. A date alone is a close.
        display = str(row.get("lastTradeTimestamp") or "").strip()
        for fmt in ("%b %d, %Y %I:%M:%S %p ET", "%b %d, %Y %I:%M %p ET"):
            try:
                stamp = datetime.strptime(display, fmt).replace(tzinfo=TZ_ET)
                break
            except ValueError:
                continue
        if stamp is None and "T" in raw:
            try:
                stamp = datetime.fromisoformat(raw).replace(tzinfo=TZ_ET)
            except ValueError:
                return None
    if (stamp is None or get_market_session(stamp) != "INTRADAY"
            or not -timedelta(seconds=30) <= now - stamp <= timedelta(minutes=20)):
        return None
    return SessionPrint(sym=sym, price=_round_px(price), change=round(change, 2), trade_utc=format_utc_iso(stamp))


async def _fetch_nasdaq_batch(client: httpx.AsyncClient, now: datetime, session: str) -> list[SessionPrint]:
    if session != "INTRADAY":
        return []
    params = [
        ("symbol", f"{sym}|{'etf' if ( (spec_s := SYMBOL_SPEC_MAP.get(sym)) is not None and 'etf' in spec_s.category ) else 'stocks'}")
        for sym in CNBC_EQUITY_SYMBOLS
    ]
    async def fetch_group(group: list[tuple[str, str]]) -> list[SessionPrint]:
        try:
            resp = await client.get("https://api.nasdaq.com/api/quote/watchlist", params=group,
                                    headers={"Accept": "application/json"}, timeout=3.0)
            resp.raise_for_status()
            rows = resp.json().get("data")
            if isinstance(rows, list):
                return [p for row in rows if isinstance(row, dict) and (p := _nasdaq_print(row, now))]
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            logger.debug("Nasdaq watchlist unavailable: %s", exc)
        return []

    # The watchlist endpoint silently drops symbols beyond the first twenty.
    groups = await asyncio.gather(*(fetch_group(params[i:i + 20]) for i in range(0, len(params), 20)))
    return [p for group in groups for p in group]


def _clean_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).replace("$", "").replace("%", "").replace(",", "").strip()
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _round_px(val: float | None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(val, 4 if val < 10 else 2)


def parse_cnbc_live_quote(
    item: dict[str, Any],
    canonical_sym: str,
    display_name: str,
    now_iso: str,
    *,
    is_premarket: bool,
    market_session: str | None = None,
) -> QuoteItem | None:
    """Parse one CNBC FormattedQuote dict into a validated QuoteItem with strict extended-session isolation (M6)."""
    if not isinstance(item, dict):
        return None
    try:
        if int(item.get("code", -1)) != 0:
            return None
    except (TypeError, ValueError):
        return None

    price = _clean_float(item.get("last"))
    if price is None or price <= 0:
        return None
    raw_chg = str(item.get("change_pct") or "").strip().upper()
    mkt_status = str(item.get("curmktstatus") or "").strip().upper()
    chg = _clean_float(raw_chg)
    if chg is None and raw_chg == "UNCH" and mkt_status == "REG_MKT":
        chg = 0.0

    now = datetime.fromisoformat(now_iso)
    now_et_date = now.astimezone(TZ_ET).date().isoformat()
    eff_session = (market_session or ("PRE_MARKET" if is_premarket else "AFTER_HOURS")).upper()

    ah_price: float | None = None
    ah_chg: float | None = None
    ah_ts_utc: str | None = None
    ah_session: str | None = None
    ah_trade_date: str | None = None
    ah_source: str | None = None
    ext = item.get("ExtendedMktQuote")
    if isinstance(ext, dict) and eff_session != "INTRADAY":
        ext_type = str(ext.get("type") or "").strip().upper()
        # Strict session matching (M6): isolate NIGHT_SESSION, PRE_MARKET, and same-day AFTER_HOURS (clear on HOLIDAY).
        if eff_session == "NIGHT_SESSION":
            ext_allowed = ext_type in CNBC_NIGHT_MKT_TYPES
            mapped_session = "NIGHT_SESSION"
        elif eff_session == "PRE_MARKET":
            ext_allowed = ext_type == "PRE_MKT"
            mapped_session = "PRE_MARKET"
        elif eff_session == "HOLIDAY":
            ext_allowed = False
            mapped_session = "AFTER_HOURS"
        else:
            ext_allowed = ext_type == "POST_MKT"
            mapped_session = "AFTER_HOURS"

        if ext_allowed:
            ep = _clean_float(ext.get("last"))
            raw_ec = str(ext.get("change_pct") or "").replace("%", "").replace(",", "").strip().upper()
            ec = 0.0 if raw_ec == "UNCH" else _clean_float(raw_ec)
            ext_dt = _parse_iso_ts(ext.get("last_time"))
            if ext_dt is None and ext.get("last_time_msec"):
                try:
                    ext_ms = float(ext["last_time_msec"])
                    if math.isfinite(ext_ms) and ext_ms > 1_000_000_000_000:
                        ext_dt = datetime.fromtimestamp(ext_ms / 1000.0, tz=timezone.utc)
                except (TypeError, ValueError, OSError, OverflowError):
                    ext_dt = None
            ext_trade_date: str | None = None
            if ext_dt is not None:
                if ext_dt > now + timedelta(seconds=30):
                    ext_dt = None
                else:
                    ext_trade_date = (
                        get_us_trade_date(ext_dt).isoformat()
                        if mapped_session == "NIGHT_SESSION"
                        else ext_dt.astimezone(TZ_ET).date().isoformat()
                    )
            else:
                raw_ext_ts = str(ext.get("last_time") or "").strip()
                if len(raw_ext_ts) == 10:
                    try:
                        ext_trade_date = date.fromisoformat(raw_ext_ts).isoformat()
                    except ValueError:
                        ext_trade_date = None

            # Reject stale prior-day extended quote during PRE_MARKET, NIGHT_SESSION, or multi-day OFF_HOURS/weekend
            date_ok = True
            if mapped_session == "PRE_MARKET" and ext_trade_date is not None and ext_trade_date != now_et_date:
                date_ok = False
            elif mapped_session == "NIGHT_SESSION" and ext_trade_date is not None and ext_trade_date != get_us_trade_date(now).isoformat():
                date_ok = False
            elif mapped_session == "AFTER_HOURS":
                if ext_dt is not None and (now - ext_dt) > timedelta(hours=16):
                    date_ok = False
                elif ext_dt is None and ext_trade_date is not None and ext_trade_date != now_et_date:
                    date_ok = False

            if date_ok and ep is not None and ep > 0 and 0.15 <= (ep / price) <= 3.5:
                cand_chg = ec if ec is not None else ((ep / price) - 1.0) * 100.0
                if abs(cand_chg) <= 250.0:
                    ah_price = ep
                    ah_chg = cand_chg
                    ah_session = mapped_session
                    ah_trade_date = ext_trade_date
                    ah_source = "cnbc_batch"
                    if ext_dt is not None:
                        ah_ts_utc = format_utc_iso(ext_dt)

    parsed_iso = _parse_iso_ts(item.get("last_time"))
    if parsed_iso is None and item.get("last_time_msec"):
        try:
            ms = float(item["last_time_msec"])
            if math.isfinite(ms) and ms > 1_000_000_000_000:
                parsed_iso = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
        except (TypeError, ValueError, OSError, OverflowError):
            pass
    if parsed_iso is not None:
        if parsed_iso > now + timedelta(seconds=30):
            return None
        ts_utc = format_utc_iso(parsed_iso)
    else:
        try:
            day = date.fromisoformat(str(item.get("last_time") or ""))
        except ValueError:
            return None
        # Allow +14h timezone lead for APAC exchanges (Tokyo/Seoul/Taipei date can be UTC+1 day).
        if day > (now + timedelta(hours=14)).date():
            return None
        ts_utc = day.isoformat()

    return QuoteItem(
        sym=canonical_sym,
        name=display_name,
        price=_round_px(price),
        chg=round(chg, 2) if chg is not None else None,
        ahPrice=_round_px(ah_price),
        ahChg=round(ah_chg, 2) if ah_chg is not None else None,
        ahSession=ah_session,
        ahTradeDate=ah_trade_date,
        ahSource=ah_source,
        r5=None,
        r20=None,
        source="cnbc_batch",
        tsUtc=ts_utc,
        ahTsUtc=ah_ts_utc,
    )


async def _fetch_cnbc_batch(
    client: httpx.AsyncClient,
    cnbc_symbols: tuple[str, ...],
    timeout_sec: float = 4.5,
) -> list[dict[str, Any]]:
    params = {
        "symbols": "|".join(cnbc_symbols),
        "requestMethod": "itv",
        "noform": "1",
        "partnerId": "2",
        "fund": "1",
        "exthrs": "1",
        "output": "json",
        "events": "1",
    }
    try:
        resp = await client.get(
            CNBC_BATCH_URL,
            params=params,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "application/json",
            },
            timeout=timeout_sec,
        )
        if resp.status_code >= 400:
            return []
        raw = (resp.json().get("FormattedQuoteResult") or {}).get("FormattedQuote")
        if isinstance(raw, list):
            return [x for x in raw if isinstance(x, dict)]
        if isinstance(raw, dict):
            return [raw]
        return []
    except Exception as exc:
        logger.debug("Fast CNBC batch failed: %s", exc)
        return []


YAHOO_SPARK_MAX_SYMBOLS = 20


async def _fetch_yahoo_overnight_batch(
    client: httpx.AsyncClient,
    symbols: tuple[str, ...] | list[str],
    now: datetime,
) -> dict[str, SessionPrint]:
    """Fetch live 23/5 Night Session quotes via Yahoo v7 spark (`fulldayPrice` vs `regularMarketPrice`)."""
    us_syms = [s for s in dict.fromkeys(symbols) if is_us_cash_overnight_symbol(s)]
    if not us_syms:
        return {}

    async def group(chunk: list[str]) -> dict[str, SessionPrint]:
        try:
            response = await client.get(
                "https://query2.finance.yahoo.com/v7/finance/spark",
                params={"symbols": ",".join(chunk), "range": "1d", "interval": "5m"},
                headers={"User-Agent": HTTP_USER_AGENT},
                timeout=3.5,
            )
            response.raise_for_status()
            rows = (response.json().get("spark") or {}).get("result") or []
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            return {}
        out: dict[str, SessionPrint] = {}
        for row in rows:
            try:
                meta = row["response"][0]["meta"]
                sym = str(meta.get("symbol") or "").strip().upper()
                if sym not in chunk:
                    continue
                reg_px = _clean_float(meta.get("regularMarketPrice"))
                extracted = extract_yahoo_overnight_quote(meta, reg_px, now_utc=now)
                if extracted is None:
                    continue
                night_px, night_chg, night_ts = extracted
                out[sym] = SessionPrint(sym=sym, price=night_px, change=night_chg, trade_utc=night_ts)
            except (KeyError, IndexError, TypeError, ValueError):
                continue
        return out

    batches = await asyncio.gather(
        *(group(us_syms[i:i + YAHOO_SPARK_MAX_SYMBOLS]) for i in range(0, len(us_syms), YAHOO_SPARK_MAX_SYMBOLS))
    )
    merged: dict[str, SessionPrint] = {}
    for batch in batches:
        merged.update(batch)
    return merged


async def _fetch_yahoo_batch(client: httpx.AsyncClient, specs: list[SymbolSpec], now: datetime) -> list[QuoteItem]:
    """Get regular-session trades and prior closes in groups when the first feeds lag."""
    requested = {spec.sym: spec for spec in specs}

    async def group(symbols: list[str]) -> list[QuoteItem]:
        try:
            response = await client.get(
                "https://query2.finance.yahoo.com/v7/finance/spark",
                params={"symbols": ",".join(symbols), "range": "1d", "interval": "15m"},
                headers={"User-Agent": HTTP_USER_AGENT},
                timeout=3.0,
            )
            response.raise_for_status()
            rows = response.json()["spark"]["result"]
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            return []
        quotes = []
        for row in rows or []:
            try:
                meta = row["response"][0]["meta"]
                if meta["symbol"] not in symbols:
                    continue
                spec = requested[meta["symbol"]]
                price = _clean_float(meta.get("regularMarketPrice"))
                previous = _clean_float(meta.get("previousClose") or meta.get("chartPreviousClose"))
                trade = datetime.fromtimestamp(meta["regularMarketTime"], tz=timezone.utc)
                if (not price or price <= 0 or not previous or previous <= 0 or trade > now + timedelta(seconds=30)
                        or trade.astimezone(TZ_ET).date() != now.astimezone(TZ_ET).date() or get_market_session(trade) != "INTRADAY"):
                    continue
                quotes.append(QuoteItem(sym=spec.sym, name=spec.name, price=_round_px(price),
                                        chg=round((price / previous - 1) * 100, 2),
                                        source="yahoo_spark", tsUtc=format_utc_iso(trade)))
            except (KeyError, IndexError, TypeError, ValueError, OverflowError, OSError):
                continue
        return quotes

    keys = list(requested)
    batches = await asyncio.gather(*(group(keys[i:i + 20]) for i in range(0, len(keys), 20)))
    return [q for batch in batches for q in batch]


async def _fetch_yahoo_gap_symbol(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    spec: SymbolSpec,
    *,
    market_session: str,
    now_utc: datetime,
    timeout_sec: float = 4.5,
) -> QuoteItem | None:
    url = FEED_SOURCES["yahoo_v8"].url.format(symbol=url_quote(spec.sym, safe=""))
    params = {"range": "3mo", "interval": "1d", "includePrePost": "true"}
    async with sem:
        try:
            resp = await client.get(
                url,
                params=params,
                headers={"User-Agent": HTTP_USER_AGENT},
                timeout=timeout_sec,
            )
            if resp.status_code >= 400:
                return None
            payload = resp.json()
            meta = payload["chart"]["result"][0]["meta"]
            stamp = _clean_float(meta.get("regularMarketTime"))
            if (meta.get("symbol") != spec.sym or stamp is None or stamp <= 0
                    or stamp > now_utc.timestamp() + 30 or not _clean_float(meta.get("regularMarketPrice"))):
                return None
            series = _parse_yahoo_chart(
                spec,
                payload,
                market_session=market_session,
                now_utc=now_utc,
            )
            return series.quote
        except Exception as exc:
            logger.debug("Yahoo gap fetch failed for %s: %s", spec.sym, exc)
            return None


async def fetch_fast_live(
    *,
    cached: LiveResponse | None = None,
    now_utc: datetime | None = None,
    timeout_sec: float = 6.0,
    extra_symbols: Sequence[str] | None = None,
) -> LiveResponse:
    """Fetch Nasdaq and CNBC concurrently, then spend the remaining budget on gaps."""
    active_specs = build_live_specs(extra_symbols=extra_symbols)
    active_spec_map = {spec.sym: spec for spec in active_specs}
    active_cnbc_equities = tuple(
        dict.fromkeys(
            (
                *CNBC_EQUITY_SYMBOLS,
                *(
                    spec.sym
                    for spec in active_specs
                    if not spec.sym.startswith("^")
                    and "=" not in spec.sym
                    and "." not in spec.sym
                    and "-" not in spec.sym
                ),
            )
        )
    )
    ts_now = now_utc or datetime.now(timezone.utc)
    if ts_now.tzinfo is None:
        ts_now = ts_now.replace(tzinfo=timezone.utc)

    now_iso = format_utc_iso(ts_now)
    market_session = get_market_session(ts_now)
    is_night = market_session == "NIGHT_SESSION"
    is_premarket = market_session == "PRE_MARKET"
    is_session_active = market_session in {"NIGHT_SESSION", "PRE_MARKET", "INTRADAY"}

    cached_rotation = cached.session_rotation if cached else None
    if cached_rotation:
        stamp = _parse_iso_ts(cached_rotation.sampled_utc)
        same_day = (
            stamp is not None and (
                get_us_trade_date(stamp) == get_us_trade_date(ts_now)
                if is_night
                else stamp.astimezone(TZ_ET).date() == ts_now.astimezone(TZ_ET).date()
            )
        )
        if cached_rotation.session != market_session or not same_day:
            cached_rotation = None

    cached_by_sym: dict[str, QuoteItem] = {}
    if cached is not None:
        for q in cached.quotes:
            cached_by_sym[q.sym] = q

    timeout = httpx.Timeout(
        connect=min(3.5, timeout_sec),
        read=timeout_sec,
        write=4.0,
        pool=4.0,
    )
    limits = httpx.Limits(max_connections=24, max_keepalive_connections=12)

    fetched_by_sym: dict[str, QuoteItem] = {}
    cnbc_status_by_sym: dict[str, str] = {}
    edge_prints: dict[str, SessionPrint] = {}

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_sec
    async with httpx.AsyncClient(timeout=timeout, limits=limits, follow_redirects=True) as client:
        async def bounded(coro):
            try:
                return await asyncio.wait_for(coro, timeout=max(0, deadline - loop.time()))
            except TimeoutError:
                return []

        async def bounded_dict(coro):
            try:
                return await asyncio.wait_for(coro, timeout=max(0, deadline - loop.time()))
            except TimeoutError:
                return {}

        night_coro = (
            bounded_dict(_fetch_yahoo_overnight_batch(client, active_cnbc_equities, ts_now))
            if is_night
            else asyncio.sleep(0, result={})
        )
        equity_items, macro_items, nasdaq_prints, yahoo_night_prints = await asyncio.gather(
            bounded(_fetch_cnbc_batch(client, active_cnbc_equities, timeout_sec=min(3.0, timeout_sec))),
            bounded(_fetch_cnbc_batch(client, CNBC_MACRO_SYMBOLS, timeout_sec=min(3.0, timeout_sec))),
            bounded(_fetch_nasdaq_batch(client, ts_now, market_session)),
            night_coro,
        )

        parsed_at = datetime.now(timezone.utc) if now_utc is None else ts_now
        if is_night and yahoo_night_prints:
            edge_prints.update(yahoo_night_prints)
        for item in equity_items:
            raw_sym = str(item.get("symbol") or "").strip().upper()
            canon = CNBC_TO_CANONICAL.get(raw_sym, raw_sym)
            if canon in active_spec_map:
                q = parse_cnbc_live_quote(
                    item,
                    canon,
                    active_spec_map[canon].name or SYMBOL_NAME_MAP.get(canon, canon),
                    now_iso,
                    is_premarket=is_premarket,
                    market_session=market_session,
                )
                if q is not None and q.price is not None:
                    fetched_by_sym[canon] = q
                    cnbc_status_by_sym[canon] = str(item.get("curmktstatus") or "").strip().upper()
            if is_session_active:
                sp = parse_cnbc_print(item, parsed_at, market_session)
                if sp is not None:
                    edge_prints[sp.sym] = sp

        for item in macro_items:
            raw_sym = str(item.get("symbol") or "").strip()
            canon = CNBC_TO_CANONICAL.get(raw_sym) or CNBC_TO_CANONICAL.get(raw_sym.upper())
            if not canon or canon in fetched_by_sym:
                continue
            q = parse_cnbc_live_quote(
                item,
                canon,
                SYMBOL_NAME_MAP.get(canon, canon),
                now_iso,
                is_premarket=is_premarket,
                market_session=market_session,
            )
            if q is not None and q.price is not None:
                fetched_by_sym[canon] = q
                cnbc_status_by_sym[canon] = str(item.get("curmktstatus") or "").strip().upper()

        for sp in nasdaq_prints:
            current = fetched_by_sym.get(sp.sym)
            if current is None or sp.trade_utc >= current.tsUtc:
                fetched_by_sym[sp.sym] = QuoteItem(sym=sp.sym, name=SYMBOL_NAME_MAP.get(sp.sym, sp.sym),
                    price=sp.price, chg=sp.change, source="nasdaq_watchlist", tsUtc=sp.trade_utc)
            if sp.sym not in edge_prints or sp.trade_utc >= edge_prints[sp.sym].trade_utc:
                edge_prints[sp.sym] = sp

        stale_before = format_utc_iso(ts_now - timedelta(seconds=30))
        def accept_yahoo(q: QuoteItem) -> None:
            current = fetched_by_sym.get(q.sym)
            if q.price is None or (current is not None and q.tsUtc <= current.tsUtc):
                return
            fetched_by_sym[q.sym] = q
            stamp = _parse_iso_ts(q.tsUtc)
            if (market_session == "INTRADAY" and q.sym in CNBC_EQUITY_SYMBOLS
                    and stamp and get_market_session(stamp) == market_session and q.chg is not None
                    and q.tsUtc >= stale_before):
                edge_prints[q.sym] = SessionPrint(sym=q.sym, price=q.price, change=q.chg, trade_utc=q.tsUtc)

        lagging = [active_spec_map[s] for s in active_cnbc_equities
                   if s in active_spec_map and (s not in fetched_by_sym or fetched_by_sym[s].tsUtc < stale_before)]
        if market_session == "INTRADAY" and lagging:
            for q in await bounded(_fetch_yahoo_batch(client, lagging, ts_now)):
                accept_yahoo(q)

        missing_specs = [spec for spec in active_specs if spec.sym not in fetched_by_sym]
        if missing_specs and loop.time() < deadline:
            sem = asyncio.Semaphore(8)
            async def fill_gap(spec: SymbolSpec) -> None:
                q = await _fetch_yahoo_gap_symbol(client, sem, spec, market_session=market_session,
                                                 now_utc=ts_now, timeout_sec=min(3.0, timeout_sec))
                if q is not None:
                    accept_yahoo(q)

            await bounded(asyncio.gather(*(fill_gap(spec) for spec in missing_specs)))

    built_rotation: SessionRotation | None = None
    if is_session_active:
        if edge_prints:
            cand = compare_prints(edge_prints, parsed_at, market_session)
            if len(cand.themes) >= 2 or cached_rotation is None:
                built_rotation = cand
        if built_rotation is None or len(built_rotation.themes) < 2:
            try:
                fb_rot, fb_prints = await asyncio.wait_for(
                    fetch_session_snapshot(ts_now, market_session),
                    timeout=max(0, deadline - loop.time()),
                )
                for sym, sp in fb_prints.items():
                    edge_prints.setdefault(sym, sp)
                if fb_rot is not None and (
                    len(fb_rot.themes) >= 2
                    or (built_rotation is None and len(fb_rot.themes) > 0)
                ):
                    built_rotation = fb_rot
            except Exception as exc:
                logger.debug("Fast session rotation fallback skipped: %s", exc)

    fresh_count = len(fetched_by_sym)
    has_fresh_rotation = built_rotation is not None and bool(built_rotation.themes)
    if fresh_count == 0 and not has_fresh_rotation and not edge_prints:
        if cached is not None and cached.quotes:
            from src.ingestion import annotate_live_quote_freshness

            pruned_quotes = [q for q in cached.quotes if q.sym in active_spec_map] or list(cached.quotes)
            pruned_cached = cached.model_copy(update={"quotes": pruned_quotes, "count": len(pruned_quotes)})
            return annotate_live_quote_freshness(pruned_cached, ts_now)
        raise RuntimeError("Fast live upstream returned 0 quotes")

    reusable_rotation: SessionRotation | None = None
    if is_session_active:
        if built_rotation is not None:
            reusable_rotation = built_rotation
        else:
            reusable_rotation = cached_rotation

    session_prints: dict[str, SessionPrint] = {}
    if reusable_rotation is not None:
        if reusable_rotation.benchmark is not None:
            session_prints[reusable_rotation.benchmark.sym] = reusable_rotation.benchmark
        for theme in reusable_rotation.themes:
            for m in theme.members:
                session_prints[m.sym] = m
    session_prints.update(edge_prints)

    def _apply_extended_session(q: QuoteItem) -> QuoteItem:
        if is_night:
            sp = session_prints.get(q.sym)
            if sp is not None and sp.price is not None:
                sp_dt = _parse_iso_ts(sp.trade_utc)
                sp_trade_date = get_us_trade_date(sp_dt).isoformat() if sp_dt else get_us_trade_date(ts_now).isoformat()
                return q.model_copy(
                    update={
                        "ahPrice": sp.price,
                        "ahChg": sp.change,
                        "ahSession": "NIGHT_SESSION",
                        "ahTradeDate": sp_trade_date,
                        "ahSource": "yahoo_overnight" if q.sym in yahoo_night_prints else "session_rotation",
                        "ahTsUtc": sp.trade_utc,
                    }
                )
            # In NIGHT_SESSION, never keep stale PRE_MARKET or AFTER_HOURS quotes attached from prior sessions.
            if q.ahSession in ("PRE_MARKET", "AFTER_HOURS"):
                return q.model_copy(
                    update={
                        "ahPrice": None,
                        "ahChg": None,
                        "ahSession": None,
                        "ahTradeDate": None,
                        "ahSource": None,
                        "ahTsUtc": None,
                    }
                )
            return q
        if not is_premarket:
            # Clear stale prior-session extended fields when transitioning out of NIGHT_SESSION/PRE_MARKET or onto HOLIDAY/multi-day OFF_HOURS.
            now_et_day_iso = ts_now.astimezone(TZ_ET).date().isoformat()
            clear_sessions = (
                ("PRE_MARKET", "NIGHT_SESSION", "AFTER_HOURS")
                if market_session in ("INTRADAY", "HOLIDAY")
                else ("PRE_MARKET", "NIGHT_SESSION")
            )
            stale_prior_ah = (
                q.ahSession == "AFTER_HOURS"
                and market_session == "OFF_HOURS"
                and bool(q.ahTradeDate and q.ahTradeDate != now_et_day_iso)
            )
            if q.ahSession in clear_sessions or stale_prior_ah:
                return q.model_copy(
                    update={
                        "ahPrice": None,
                        "ahChg": None,
                        "ahSession": None,
                        "ahTradeDate": None,
                        "ahSource": None,
                        "ahTsUtc": None,
                    }
                )
            return q
        sp = session_prints.get(q.sym)
        if sp is not None and sp.price is not None:
            sp_dt = _parse_iso_ts(sp.trade_utc)
            sp_trade_date = sp_dt.astimezone(TZ_ET).date().isoformat() if sp_dt else ts_now.astimezone(TZ_ET).date().isoformat()
            return q.model_copy(
                update={
                    "ahPrice": sp.price,
                    "ahChg": sp.change,
                    "ahSession": "PRE_MARKET",
                    "ahTradeDate": sp_trade_date,
                    "ahSource": "session_rotation",
                    "ahTsUtc": sp.trade_utc,
                }
            )
        # In PRE_MARKET, never keep stale AFTER_HOURS or NIGHT_SESSION extended quotes attached from prior session.
        if q.ahSession in ("AFTER_HOURS", "NIGHT_SESSION"):
            return q.model_copy(
                update={
                    "ahPrice": None,
                    "ahChg": None,
                    "ahSession": None,
                    "ahTradeDate": None,
                    "ahSource": None,
                    "ahTsUtc": None,
                }
            )
        return q

    quotes: list[QuoteItem] = []
    for spec in active_specs:
        fresh = fetched_by_sym.get(spec.sym)
        old = cached_by_sym.get(spec.sym)
        if (market_session == "INTRADAY" and fresh and old and old.price is not None
                and spec.sym in active_cnbc_equities and fresh.tsUtc < old.tsUtc <= now_iso):
            fresh = None
        if fresh is not None and fresh.price is not None:
            merged_chg = fresh.chg
            if old is not None and old.chg is not None and old.price is not None:
                same_close = abs(fresh.price - old.price) <= max(0.02, old.price * 0.002)
                exact_close = abs(fresh.price - old.price) <= max(0.01, old.price * 0.0005)
                cnbc_rolled_off_hours = (
                    fresh.source == "cnbc_batch"
                    and spec.sym in active_cnbc_equities
                    and market_session in ("NIGHT_SESSION", "OFF_HOURS", "HOLIDAY", "PRE_MARKET")
                    and cnbc_status_by_sym.get(spec.sym, "") != "REG_MKT"
                )
                if (merged_chg is None and same_close) or (cnbc_rolled_off_hours and exact_close):
                    merged_chg = old.chg
            merged = fresh.model_copy(
                update={
                    "chg": merged_chg,
                    "r5": fresh.r5 if fresh.r5 is not None else (old.r5 if old is not None else None),
                    "r20": fresh.r20 if fresh.r20 is not None else (old.r20 if old is not None else None),
                }
            )
            quotes.append(_apply_extended_session(merged))
        elif old is not None:
            quotes.append(_apply_extended_session(old))
        else:
            quotes.append(
                QuoteItem(
                    sym=spec.sym,
                    name=spec.name,
                    price=None,
                    chg=None,
                    source="unavailable",
                    tsUtc=now_iso,
                )
            )

    now_cn = format_cn_timestamp(ts_now)
    now_et = format_et_short(ts_now)
    if fresh_count > 0 or cached is None:
        batch_cn = now_cn
        batch_et = now_et
    else:
        batch_cn = cached.batchUpdatedAt or cached.updatedAt
        batch_et = cached.batchUpdatedAtEt or cached.updatedAtEt

    if has_fresh_rotation or edge_prints:
        rot_dt = (
            _parse_iso_ts(reusable_rotation.sampled_utc)
            if (reusable_rotation and reusable_rotation.sampled_utc)
            else None
        ) or ts_now
        rot_cn: str | None = format_cn_timestamp(rot_dt)
        rot_et: str | None = format_et_short(rot_dt)
    elif reusable_rotation is not None and cached is not None:
        rot_cn = cached.rotationUpdatedAt
        rot_et = cached.rotationUpdatedAtEt
    else:
        rot_cn = None
        rot_et = None

    live_resp = LiveResponse(
        session_rotation=reusable_rotation,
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
    from src.ingestion import annotate_live_quote_freshness

    return annotate_live_quote_freshness(live_resp, ts_now)
