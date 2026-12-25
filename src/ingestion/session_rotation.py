"""Compare timestamped real-time US session trades (CNBC NLS/CTA primary, Nasdaq fallback) with SPY."""
import asyncio
import math
from datetime import datetime, timedelta, timezone
from statistics import mean

import requests

from src.config import (
    ROTATION_THEMES,
    SYMBOL_SPEC_MAP,
    TZ_ET,
    format_utc_iso,
    get_market_session,
    get_us_trade_date,
)
from src.models.schemas import SessionPrint, SessionRotation, SessionTheme

CNBC_BATCH_URL = "https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol"
EXTRA_SESSION_SYMBOLS = ("QQQ", "TLT", "XLP", "SOXX", "SMH", "AAPL", "LMT", "HYG", "LQD", "GLD")
MAX_EXTENDED_ABS_CHG_PCT = 250.0
MAX_ALIGNMENT_SPREAD = timedelta(minutes=10)
CNBC_NIGHT_MKT_TYPES = frozenset({"NIGHT_MKT", "OVERNIGHT", "OVERNIGHT_MKT", "24HR"})


def is_us_cash_overnight_symbol(sym: str) -> bool:
    """Return True if symbol is a US cash equity/ETF eligible for 23/5 Night Session prints."""
    s = (sym or "").strip().upper()
    if not s or any(ch in s for ch in ("^", "=", ".")) or s.endswith("-USD"):
        return False
    spec = SYMBOL_SPEC_MAP.get(s)
    if spec is None:
        return True
    return spec.region == "US" or s in {"ASML", "TSM"}


def extract_yahoo_overnight_quote(
    meta: dict,
    reg_price: float | None,
    *,
    now_utc: datetime,
) -> tuple[float, float, str] | None:
    """Extract live US 23/5 Night Session price from Yahoo chart/spark meta.

    CRITICAL: Yahoo's `fulldayChangePercent` is unreliable (measures vs T-2 close before 03:55 ET
    and resets to 0.0 at 03:55 ET). Always compute change manually vs `regularMarketPrice`.
    Future-proofs for dedicated `overnightMarketPrice` / `overnightMarketTime` fields as well.
    """
    if not isinstance(meta, dict) or reg_price is None or reg_price <= 0:
        return None
    if not meta.get("hasPrePostMarketData"):
        return None
    ov_px = _clean_pos_price(meta.get("overnightMarketPrice"))
    ov_ts = meta.get("overnightMarketTime")
    if ov_px is not None:
        cand_px = ov_px
        if isinstance(ov_ts, (int, float)) and ov_ts > 0:
            ts_dt = datetime.fromtimestamp(int(ov_ts), tz=timezone.utc)
            if ts_dt > now_utc + timedelta(seconds=30):
                ts_dt = now_utc
        else:
            ts_dt = now_utc
    else:
        cand_px = _clean_pos_price(meta.get("fulldayPrice"))
        ts_dt = now_utc
    if cand_px is None:
        return None
    ratio = cand_px / reg_price
    if ratio < 0.15 or ratio > 3.5:
        return None
    chg = ((cand_px / reg_price) - 1.0) * 100.0
    if not math.isfinite(chg) or abs(chg) > MAX_EXTENDED_ABS_CHG_PCT:
        return None
    px_digits = 4 if cand_px < 10 else 2
    return round(cand_px, px_digits), round(chg, 2), format_utc_iso(ts_dt)


def _parse_iso_ts(raw):
    if not isinstance(raw, str) or "T" not in raw:
        return None
    text = raw.strip()
    if len(text) >= 5 and text[-5] in "+-" and text[-4:].isdigit():
        text = text[:-2] + ":" + text[-2:]
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else None


def _parse_pct_change(raw):
    if raw is None or isinstance(raw, bool):
        return None
    cleaned = str(raw).replace("%", "").replace(",", "").strip()
    if not cleaned:
        return None
    if cleaned.upper() == "UNCH":
        return 0.0
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _clean_pos_price(raw):
    if raw is None or isinstance(raw, bool):
        return None
    cleaned = str(raw).replace("$", "").replace(",", "").strip()
    if not cleaned:
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if (math.isfinite(val) and val > 0) else None


def parse_cnbc_print(item, now, session):
    if not isinstance(item, dict):
        return None
    sym = str(item.get("symbol") or "").strip().upper()
    if not sym:
        return None
    reg_px = _clean_pos_price(item.get("last"))
    if session == "NIGHT_SESSION":
        ext = item.get("ExtendedMktQuote")
        if not isinstance(ext, dict):
            return None
        ext_type = str(ext.get("type") or item.get("curmktstatus") or "").strip().upper()
        if ext_type not in CNBC_NIGHT_MKT_TYPES:
            return None
        price = _clean_pos_price(ext.get("last"))
        change = _parse_pct_change(ext.get("change_pct"))
        stamp = _parse_iso_ts(ext.get("last_time"))
        if stamp is None and ext.get("last_time_msec"):
            try:
                ms = float(ext["last_time_msec"])
                if math.isfinite(ms) and ms > 1_000_000_000_000:
                    stamp = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
            except (TypeError, ValueError, OSError, OverflowError):
                stamp = None
        if price is not None and reg_px is not None:
            if price / reg_px > 3.5 or price / reg_px < 0.15:
                return None
            if change is None:
                change = ((price / reg_px) - 1.0) * 100.0
    elif session == "PRE_MARKET":
        ext = item.get("ExtendedMktQuote")
        if not isinstance(ext, dict):
            return None
        ext_type = str(ext.get("type") or item.get("curmktstatus") or "").strip().upper()
        if ext_type != "PRE_MKT":
            return None
        price = _clean_pos_price(ext.get("last"))
        change = _parse_pct_change(ext.get("change_pct"))
        stamp = _parse_iso_ts(ext.get("last_time"))
        if stamp is None and ext.get("last_time_msec"):
            try:
                ms = float(ext["last_time_msec"])
                if math.isfinite(ms) and ms > 1_000_000_000_000:
                    stamp = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
            except (TypeError, ValueError, OSError, OverflowError):
                stamp = None
        if price is not None and reg_px is not None and (price / reg_px > 3.5 or price / reg_px < 0.15):
            return None
    elif session == "INTRADAY":
        if str(item.get("curmktstatus") or "").strip().upper() != "REG_MKT":
            return None
        price = reg_px
        change = _parse_pct_change(item.get("change_pct"))
        stamp = _parse_iso_ts(item.get("last_time"))
        if stamp is None and item.get("last_time_msec"):
            try:
                ms = float(item["last_time_msec"])
                if math.isfinite(ms) and ms > 1_000_000_000_000:
                    stamp = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
            except (TypeError, ValueError):
                stamp = None
    else:
        return None
    if price is None or change is None or stamp is None:
        return None
    if abs(change) > MAX_EXTENDED_ABS_CHG_PCT:
        return None
    same_trade_date = (
        get_us_trade_date(stamp) == get_us_trade_date(now)
        if session == "NIGHT_SESSION"
        else stamp.astimezone(TZ_ET).date() == now.astimezone(TZ_ET).date()
    )
    if (not same_trade_date or get_market_session(stamp) != session
            or not -timedelta(seconds=30) <= now - stamp <= timedelta(minutes=20)):
        return None
    px_digits = 4 if price < 10 else 2
    return SessionPrint(sym=sym, change=round(change, 2), trade_utc=format_utc_iso(stamp), price=round(price, px_digits))


def parse_print(sym, data, now, session):
    if not isinstance(data, dict):
        return None
    allowed = {"pre-market"} if session == "PRE_MARKET" else {"open", "market open"}
    if str(data.get("marketStatus")).lower() not in allowed:
        return None
    trade = data.get("primaryData") or {}
    try:
        stamp = datetime.strptime(trade["lastTradeTimestamp"], "%b %d, %Y %I:%M %p ET").replace(tzinfo=TZ_ET)
        change = _parse_pct_change(trade.get("percentageChange"))
        price = _clean_pos_price(trade.get("lastSalePrice"))
    except (TypeError, KeyError, ValueError, AttributeError):
        return None
    if change is None or price is None or abs(change) > MAX_EXTENDED_ABS_CHG_PCT:
        return None
    if (stamp.date() != now.astimezone(TZ_ET).date() or get_market_session(stamp) != session
            or not -timedelta(seconds=30) <= now - stamp <= timedelta(minutes=20)):
        return None
    px_digits = 4 if price < 10 else 2
    return SessionPrint(sym=sym, change=round(change, 2), trade_utc=format_utc_iso(stamp), price=round(price, px_digits))


def select_aligned_members(base, candidates, min_required=2, max_spread=MAX_ALIGNMENT_SPREAD):
    """Select the largest subset of theme prints within `max_spread` of `base` and each other."""
    if base is None:
        return []
    t_base = datetime.fromisoformat(base.trade_utc)
    near = []
    for p in candidates:
        if p is None:
            continue
        t = datetime.fromisoformat(p.trade_utc)
        if abs(t - t_base) <= max_spread:
            near.append((p, t))
    if len(near) < min_required:
        return []

    starts = {t_base - max_spread}
    for _, t in near:
        starts.add(max(t_base - max_spread, min(t_base, t)))

    best_subset = []
    best_span_sec = float("inf")
    for left in sorted(starts):
        right = left + max_spread
        subset = [(p, t) for p, t in near if left <= t <= right]
        if len(subset) < min_required:
            continue
        all_ts = [t_base, *(t for _, t in subset)]
        span_sec = (max(all_ts) - min(all_ts)).total_seconds()
        if len(subset) > len(best_subset) or (len(subset) == len(best_subset) and span_sec < best_span_sec):
            best_subset = subset
            best_span_sec = span_sec

    return [p for p, _ in best_subset]


def _robust_theme_change(changes: list[float]) -> float:
    """Guard theme equal-weight return against a single buyout/earnings outlier (>=15pp from median)."""
    if not changes:
        return 0.0
    if len(changes) >= 3:
        ordered = sorted(changes)
        med = ordered[len(ordered) // 2] if len(ordered) % 2 == 1 else (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]) / 2.0
        deviations = [abs(x - med) for x in changes]
        max_dev = max(deviations)
        if max_dev >= 15.0:
            drop_idx = deviations.index(max_dev)
            trimmed = [x for i, x in enumerate(changes) if i != drop_idx]
            if trimmed:
                return round(mean(trimmed), 2) or 0.0
    return round(mean(changes), 2) or 0.0


def compare_prints(prints, now, session):
    base = prints.get("SPY")
    rows = []
    for name, symbols in ROTATION_THEMES.items():
        min_req = min(2, len(symbols))
        candidates = [prints.get(s) for s in symbols]
        members = select_aligned_members(base, candidates, min_required=min_req)
        if len(members) < min_req:
            continue
        change = _robust_theme_change([p.change for p in members])
        excess = round(change - base.change, 2) or 0.0
        rows.append(SessionTheme(name=name, members=members, change=change,
                                 excess=excess,
                                 outperformers=sum(p.change > base.change for p in members)))
    rows.sort(key=lambda r: (-r.excess, r.name))
    return SessionRotation(session=session, sampled_utc=format_utc_iso(now),
                           benchmark=base, themes=rows, universe=len(ROTATION_THEMES))


def select_fallback_symbols(prints, rotation):
    """Prioritize SPY and missing symbols from themes that are 1 print short or when overall coverage is sparse."""
    resolved_names = {t.name for t in (rotation.themes if rotation else [])}
    urgent = []
    secondary = []
    if "SPY" not in prints:
        urgent.append("SPY")
    for name, symbols in ROTATION_THEMES.items():
        if name in resolved_names:
            continue
        have = [s for s in symbols if s in prints]
        missing = [s for s in symbols if s not in prints]
        if len(have) >= 1:
            urgent.extend(missing)
        else:
            secondary.extend(missing)

    ordered = list(dict.fromkeys(urgent))
    if not rotation or len(rotation.themes) < 6:
        ordered = list(dict.fromkeys([*ordered, *secondary]))
    return ordered[:18]


def _fetch_cnbc_batch_sync(symbols, now, session):
    params = {
        "symbols": "|".join(symbols),
        "requestMethod": "itv",
        "noform": "1",
        "partnerId": "2",
        "fund": "1",
        "exthrs": "1",
        "output": "json",
        "events": "1",
    }
    try:
        r = requests.get(
            CNBC_BATCH_URL,
            params=params,
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
            timeout=8,
        )
        r.raise_for_status()
        raw = (r.json().get("FormattedQuoteResult") or {}).get("FormattedQuote")
    except (requests.RequestException, ValueError, AttributeError):
        return {}
    items = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
    out = {}
    for item in items:
        p = parse_cnbc_print(item, now, session)
        if p is not None:
            out[p.sym] = p
    return out


YAHOO_SPARK_MAX_SYMBOLS = 20


def _fetch_yahoo_overnight_prints_sync(symbols, now):
    """Fetch live 23/5 Night Session prints via Yahoo v7 spark (`fulldayPrice` vs `regularMarketPrice`)."""
    out = {}
    us_syms = [s for s in symbols if is_us_cash_overnight_symbol(s)]
    for i in range(0, len(us_syms), YAHOO_SPARK_MAX_SYMBOLS):
        chunk = us_syms[i:i + YAHOO_SPARK_MAX_SYMBOLS]
        try:
            r = requests.get(
                "https://query2.finance.yahoo.com/v7/finance/spark",
                params={"symbols": ",".join(chunk), "range": "1d", "interval": "5m"},
                headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
                timeout=6,
            )
            r.raise_for_status()
            rows = (r.json().get("spark") or {}).get("result") or []
        except (requests.RequestException, ValueError, AttributeError):
            continue
        for row in rows:
            try:
                meta = row["response"][0]["meta"]
                sym = str(meta.get("symbol") or "").strip().upper()
                if sym not in chunk:
                    continue
                reg_px = _clean_pos_price(meta.get("regularMarketPrice"))
                extracted = extract_yahoo_overnight_quote(meta, reg_px, now_utc=now)
                if extracted is None:
                    continue
                night_px, night_chg, night_ts = extracted
                out[sym] = SessionPrint(sym=sym, change=night_chg, trade_utc=night_ts, price=night_px)
            except (KeyError, IndexError, TypeError, ValueError):
                continue
    return out


async def fetch_session_snapshot(now, session):
    """Fetch timestamped same-session prints (CNBC primary, Yahoo overnight for 23H Night, Nasdaq fallback)."""
    if session not in {"NIGHT_SESSION", "PRE_MARKET", "INTRADAY"}:
        return None, {}
    loop = asyncio.get_running_loop()
    start = loop.time()
    rotation_symbols = sorted({"SPY"}.union(*ROTATION_THEMES.values()))
    batch_symbols = sorted(set(rotation_symbols).union(EXTRA_SESSION_SYMBOLS))

    if session == "NIGHT_SESSION":
        cnbc_prints, yahoo_prints = await asyncio.gather(
            asyncio.to_thread(_fetch_cnbc_batch_sync, batch_symbols, now, session),
            asyncio.to_thread(_fetch_yahoo_overnight_prints_sync, batch_symbols, now),
        )
        prints = {**yahoo_prints, **cnbc_prints}
        rotation = compare_prints(prints, now + timedelta(seconds=loop.time() - start), session)
        return rotation, prints

    prints = await asyncio.to_thread(_fetch_cnbc_batch_sync, batch_symbols, now, session)
    rotation = compare_prints(prints, now + timedelta(seconds=loop.time() - start), session)
    missing = select_fallback_symbols(prints, rotation)
    if not missing:
        return rotation, prints

    # Surgical Nasdaq per-symbol fallback for SPY or near-complete / sparse themes.
    sem = asyncio.Semaphore(6)

    async def fetch(sym):
        spec_s = SYMBOL_SPEC_MAP.get(sym)
        asset = "etf" if (spec_s is not None and "etf" in spec_s.category) else "stocks"
        for attempt in range(2):
            try:
                async with sem:
                    r = await asyncio.to_thread(
                        requests.get, f"https://api.nasdaq.com/api/quote/{sym}/info",
                        params={"assetclass": asset}, headers={"User-Agent": "Mozilla/5.0",
                        "Accept": "application/json", "Referer": "https://www.nasdaq.com/"}, timeout=7)
                if r.status_code in (502, 503, 504) and not attempt:
                    continue
                r.raise_for_status()
                return parse_print(sym, r.json().get("data"), now + timedelta(seconds=loop.time()-start), session)
            except (requests.Timeout, requests.ConnectionError):
                continue
            except (requests.RequestException, ValueError, AttributeError):
                break
        return None

    results = await asyncio.gather(*(fetch(s) for s in missing))
    for p in results:
        if p is not None:
            prints[p.sym] = p
    return compare_prints(prints, now + timedelta(seconds=loop.time()-start), session), prints


async def fetch_session_rotation(now, session):
    rotation, _ = await fetch_session_snapshot(now, session)
    return rotation

