"""Compare timestamped real-time US session trades (CNBC NLS/CTA primary, Nasdaq fallback) with SPY."""
import asyncio
import math
from datetime import datetime, timedelta, timezone
from statistics import mean

import requests

from src.config import ROTATION_THEMES, SYMBOL_SPEC_MAP, TZ_ET, format_utc_iso, get_market_session
from src.models.schemas import SessionPrint, SessionRotation, SessionTheme

CNBC_BATCH_URL = "https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol"
EXTRA_SESSION_SYMBOLS = ("QQQ", "TLT", "XLP", "SOXX", "SMH", "AAPL", "LMT", "HYG", "LQD", "GLD")
MAX_EXTENDED_ABS_CHG_PCT = 250.0
MAX_ALIGNMENT_SPREAD = timedelta(minutes=10)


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
    if session == "PRE_MARKET":
        ext = item.get("ExtendedMktQuote")
        if not isinstance(ext, dict):
            return None
        ext_type = str(ext.get("type") or item.get("curmktstatus") or "").strip().upper()
        if ext_type != "PRE_MKT":
            return None
        price = _clean_pos_price(ext.get("last"))
        change = _parse_pct_change(ext.get("change_pct"))
        stamp = _parse_iso_ts(ext.get("last_time"))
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
    stamp_et = stamp.astimezone(TZ_ET)
    if (stamp_et.date() != now.astimezone(TZ_ET).date() or get_market_session(stamp) != session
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


def compare_prints(prints, now, session):
    base = prints.get("SPY")
    rows = []
    for name, symbols in ROTATION_THEMES.items():
        min_req = min(2, len(symbols))
        candidates = [prints.get(s) for s in symbols]
        members = select_aligned_members(base, candidates, min_required=min_req)
        if len(members) < min_req:
            continue
        change = round(mean(p.change for p in members), 2) or 0.0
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


async def fetch_session_snapshot(now, session):
    """Fetch timestamped same-session prints (CNBC batch primary, Nasdaq fallback) and aggregate rotation."""
    if session not in {"PRE_MARKET", "INTRADAY"}:
        return None, {}
    loop = asyncio.get_running_loop()
    start = loop.time()
    rotation_symbols = sorted({"SPY"}.union(*ROTATION_THEMES.values()))
    batch_symbols = sorted(set(rotation_symbols).union(EXTRA_SESSION_SYMBOLS))

    prints = await asyncio.to_thread(_fetch_cnbc_batch_sync, batch_symbols, now, session)
    rotation = compare_prints(prints, now + timedelta(seconds=loop.time() - start), session)
    missing = select_fallback_symbols(prints, rotation)
    if not missing:
        return rotation, prints

    # Surgical Nasdaq per-symbol fallback for SPY or near-complete / sparse themes.
    sem = asyncio.Semaphore(6)

    async def fetch(sym):
        asset = "etf" if "etf" in SYMBOL_SPEC_MAP[sym].category else "stocks"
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

