"""Rank comparable US sector baskets from aligned daily observations."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from math import isfinite
from statistics import mean

from src.config import SYMBOL_NAME_MAP, TZ_ET, is_us_trading_day
from src.models.schemas import CandidateItem
from src.research.quant_signals import compute_theme_rrg_map

from src.config import ROTATION_THEMES as THEMES

RULE = (
    "以标普500 ETF 为基准并结合 JdK RRG 象限过滤：1日、5日超额与5日涨幅均为正，过半成员5日跑赢且 RRG 非落后(LAGGING)象限，列入晋升观察；"
    "1日、5日超额均为负且5日下跌（或短周期急跌），列入转弱观察（慢速 RRG 领涨象限不豁免短周期转弱）。"
)
LABELS = {"upgrade": ("晋升观察", "sage"), "watch": ("继续观察", "ochre"), "demote": ("转弱观察", "slate")}


def ranked_baskets(market):
    et = market.fetched_at_utc.astimezone(TZ_ET)
    today = et.date()
    last = today - timedelta(days=1)
    while not is_us_trading_day(last):
        last -= timedelta(days=1)
    benchmark = market.series_map.get("SPY")
    if not benchmark:
        return []
    closes = dict(zip(benchmark.dates, benchmark.closes))
    end = today if is_us_trading_day(today) and et.hour * 60 + et.minute >= 570 and today.isoformat() in closes else last
    dates = []
    day = end
    while len(dates) < 21:
        if is_us_trading_day(day):
            dates.append(day.isoformat())
        day -= timedelta(days=1)

    def returns(symbol):
        series = market.series_map.get(symbol)
        if not series:
            return None
        prices = dict(zip(series.dates, series.closes))
        if not all(d in prices and isfinite(prices[d]) and prices[d] > 0 for d in dates):
            return None
        return [(prices[dates[0]] / prices[dates[i]] - 1) * 100 for i in (1, 5, 20)]

    base = returns("SPY")
    if base is None:
        return []
    rrg_map = compute_theme_rrg_map(market)
    rows = []
    for name, members in THEMES.items():
        min_req = min(2, len(members))
        valid_pairs = [(sym, obs) for sym in members if (obs := returns(sym)) is not None]
        if len(valid_pairs) < min_req:
            continue
        active_members = tuple(sym for sym, _ in valid_pairs)
        observations = [obs for _, obs in valid_pairs]
        r1, r5, r20 = map(mean, zip(*observations))
        rs1, rs5, rs20 = r1-base[0], r5-base[1], r20-base[2]
        breadth = sum(row[1] > base[1] for row in observations)
        rrg = rrg_map.get(name) or {}
        rrg_quad = str(rrg.get("quadrant") or "").upper()
        tier = "watch"
        if min(rs1, rs5, r5) > 0 and breadth * 2 > len(active_members) and rrg_quad != "LAGGING":
            tier = "upgrade"
        elif max(rs1, rs5, r5) < 0:
            tier = "demote"
        score = .4 * rs1 + .45 * rs5 + .15 * rs20
        rows.append(dict(name=name, members=active_members, r5=round(r5, 2), r20=round(r20, 2),
                         tier=tier, score=score, as_of=dates[0], rs5=round(rs5, 2),
                         rrg_quadrant=rrg.get("quadrant"),
                         rrg_rs_ratio=rrg.get("rs_ratio"),
                         rrg_rs_momentum=rrg.get("rs_momentum"),
                         plain=f"1日相对标普 {rs1:+.2f} 个百分点，5日 {rs5:+.2f} 个百分点。{len(active_members)} 个成员中有 {breadth} 个近5日跑赢。"))
    return sorted(rows, key=lambda row: (-row["score"], row["name"]))


def _session_stage_label(session: str | None) -> str:
    if session == "NIGHT_SESSION":
        return "夜盘"
    if session == "PRE_MARKET":
        return "盘前"
    return "盘中"


def rotation_candidates(rows, mainlines, previous, today, *, market=None, limit: int | None = 6):
    old = {c.name: c for c in previous}
    session_by_name = {}
    session_stage = ""
    tnx_price = None
    if market is not None:
        sig = getattr(getattr(market, "live", None), "session_rotation", None)
        if sig and sig.themes:
            session_stage = _session_stage_label(sig.session)
            session_by_name = {t.name: t for t in sig.themes}
        tnx_q = market.get_quote("^TNX") if hasattr(market, "get_quote") else None
        if tnx_q and tnx_q.price is not None:
            tnx_price = tnx_q.price

    result = []
    selected_rows = rows if limit is None else rows[:limit]
    for i, row in enumerate(selected_rows, 1):
        members = row["members"]
        matches = [(len(set(members) & {p.split(":")[0].strip() for p in m.stocks.split(",")}), m.id) for m in mainlines]
        overlap, linked = max(matches, default=(0, ""))
        label, tone = LABELS[row["tier"]]
        prior = old.get(row["name"])
        transition = f"{prior.tier_label} → {label}" if prior and prior.tier != row["tier"] else label
        plain = row["plain"]
        live_theme = session_by_name.get(row["name"])
        if live_theme is not None:
            plain += f" 今日{session_stage}等权 {live_theme.change:+.2f}%（相对标普 {live_theme.excess:+.2f} 个百分点）。"
        elif row["name"] == "住宅建筑与开发" and tnx_price is not None and tnx_price >= 4.5:
            plain += f" 注：10Y 美债仍处 {tnx_price:.2f}% 高位，利率敏感板块需防追高。"
        result.append(CandidateItem(id=f"C{i}", tier=row["tier"], tier_label=label, tone=tone,
            name=row["name"], stocks=", ".join(f"{s}:{SYMBOL_NAME_MAP.get(s, s)}" for s in members),
            linked_to=linked if overlap else "独立观察", first_seen=prior.first_seen if prior else today,
            r5=row["r5"], r20=row["r20"], plain=plain, rule=RULE,
            as_of=row["as_of"], excess5=row["rs5"], history_log=f"{row['as_of']} · {transition}"))
    return result

def overseas_watch(market):
    """Show same-local-day semiconductor quotes during US 23H Night Session and Pre-Market."""
    if market.live.marketSession not in ("NIGHT_SESSION", "PRE_MARKET"):
        return ""
    points = []
    for sym, label, zone in (("2330.TW", "台积电台股", "Asia/Taipei"),
                             ("000660.KS", "SK海力士", "Asia/Seoul"),
                             ("ASML.AS", "阿斯麦欧股", "Europe/Amsterdam")):
        quote = market.get_quote(sym)
        if quote is None or quote.chg is None:
            continue
        try:
            stamp = datetime.fromisoformat(quote.tsUtc.replace("Z", "+00:00"))
        except ValueError:
            continue
        if stamp.tzinfo is None:
            continue
        local = ZoneInfo(zone)
        age = market.fetched_at_utc - stamp
        if (timedelta(0) <= age <= timedelta(hours=15)
                and stamp.astimezone(local).date() == market.fetched_at_utc.astimezone(local).date()):
            points.append(f"{label} {quote.chg:+.2f}%")
    if not points:
        return ""
    if market.live.marketSession == "NIGHT_SESSION":
        return "、".join(points) + "。对照美股 23H 夜盘晶圆、存储与设备股是否同步承接，并关注盘前与常规盘量能确认。"
    return "、".join(points) + "。开盘后核对美国晶圆与设备股是否承接，光模块须另看自身报价。"
