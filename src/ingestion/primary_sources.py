"""Primary L1/L2 signal fetchers: SEC EDGAR filings, 5-dim macro proxies, and holiday-safe calendar."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import feedparser
import httpx
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from src.config import (
    CASH_LIKE_ETFS,
    EARLY_CLOSE_DATES,
    FEED_SOURCES,
    HTTP_USER_AGENT,
    SEC_TRACKED_CIKS,
    SEC_USER_AGENT,
    SYMBOL_NAME_MAP,
    SYMBOL_SPEC_MAP,
    SymbolSpec,
    TZ_ET,
    TZ_CN,
    get_market_close,
    get_us_holiday_name,
    is_us_equity_and_futures_closed,
    is_us_trading_day,
    load_settings,
)
from src.ingestion.market_data import MarketSnapshot
from src.models.schemas import CalendarEvent, MacroDimItem

logger = logging.getLogger(__name__)
_RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_SEC_EXCERPT_MAX_BYTES = 98_304


def _http_timeout(timeout_sec: float) -> httpx.Timeout:
    return httpx.Timeout(
        connect=min(4.0, timeout_sec),
        read=min(8.0, timeout_sec),
        write=min(5.0, timeout_sec),
        pool=min(5.0, timeout_sec),
    )

_HIGH_SIGNAL_FORMS = {"8-K", "10-Q", "10-K", "S-1", "425", "SC 13D", "SC 13G", "6-K"}
_FRED_SERIES: tuple[str, ...] = (
    "BAMLH0A0HYM2",
    "BAMLH0A0HYM2EY",
    "DGS10",
    "DGS2",
    "DGS3MO",
    "T10Y2Y",
    "T10Y3M",
    "MORTGAGE30US",
)
_FRED_HISTORY_SERIES = frozenset({"DGS10", "DGS2", "T10Y2Y", "T10Y3M"})
_SEC_ITEM_START_RE = re.compile(r"\bItem\s+([1-9]\.\d{2})\b", re.IGNORECASE)
_SEC_ITEM_CAPTION_RE = re.compile(
    r"^Item\s+[1-9]\.\d{2}[\s.\-–—:]+"
    r"(?:Entry into a Material Definitive Agreement|"
    r"Termination of a Material Definitive Agreement|"
    r"Bankruptcy or Receivership|"
    r"Completion of Acquisition or Disposition of Assets|"
    r"Results of Operations and Financial Condition|"
    r"Creation of a Direct Financial Obligation or an Obligation under an Off-Balance Sheet Arrangement of a Registrant|"
    r"Triggering Events That Accelerate or Increase a Direct Financial Obligation or an Obligation under an Off-Balance Sheet Arrangement|"
    r"Costs Associated with Exit or Disposal Activities|"
    r"Material Impairments|"
    r"Notice of Delisting or Failure to Satisfy a Continued Listing Rule or Standard(?:;\s*Transfer of Listing)?|"
    r"Unregistered Sales of Equity Securities|"
    r"Material Modification to Rights of Security Holders|"
    r"Changes in Registrant['’]s Certifying Accountant|"
    r"Non-Reliance on Previously Issued Financial Statements or a Related Audit Report or Completed Interim Review|"
    r"Changes in Control of Registrant|"
    r"Departure of Directors or Certain Officers(?:;\s*Election of Directors)?(?:;\s*Appointment of Certain Officers)?(?:;\s*Compensatory Arrangements of Certain Officers)?|"
    r"Amendments to Articles of Incorporation or Bylaws(?:;\s*Change in Fiscal Year)?|"
    r"Temporary Suspension of Trading Under Registrant['’]s Employee Benefit Plans|"
    r"Submission of Matters to a Vote of Security Holders|"
    r"Regulation FD Disclosure|"
    r"Other Events|"
    r"Financial Statements and Exhibits)\s*\.?\s*",
    re.IGNORECASE,
)
_SEC_COVER_END_RE = re.compile(
    r"(?:Indicate by check mark|Regulation S-T Rule 101|Form 20-F\s*[xX☐☑☒oO]|"
    r"Emerging growth company|Section 13\(a\) of the Exchange Act|"
    r"Address of Principal Executive Offices)",
    re.IGNORECASE,
)
_SEC_BOILERPLATE_BLOCK_RE = re.compile(
    r"(?:UNITED STATES SECURITIES AND EXCHANGE COMMISSION|SECURITIES AND EXCHANGE COMMISSION|"
    r"Washington,\s*D\.?C\.?\s*20549|1934 Act Registration No\.|Commission File Number|"
    r"REPORT OF FOREIGN PRIVATE ISSUER|PURSUANT TO RULE 13a-16|"
    r"PURSUANT TO SECTION 13 OR 15\(d\)|THE SECURITIES EXCHANGE ACT OF 1934|"
    r"For the month of\s+[A-Za-z]+\s+\d{4}|Translation of Registrant|"
    r"Exact name of registrant|State or other jurisdiction|Address of Principal Executive|"
    r"Indicate by check mark|Form 20-F|Regulation S-T|Emerging growth company|"
    r"Securities registered pursuant to Section 12|Check the appropriate box|"
    r"^(?:FORM\s+)?(?:6-K|8-K|10-Q|10-K)(?:\s+\d+\s+\S+\.htm.*)?$|"
    r"^Exhibits?$|^Exhibit Number\s+Exhibit Description$|^Table of Contents$)",
    re.IGNORECASE,
)
_SEC_SIGNATURE_START_RE = re.compile(
    r"(?:^SIGNATURES?$|^Pursuant to the requirements of the Securities Exchange Act)",
    re.IGNORECASE,
)
_SEC_SIGNER_LINE_RE = re.compile(
    r"(?:^Date\s*:|\bBy\s*:?\s*/s/|\b/s/\s*[A-Z]|"
    r"\b(?:Chief Financial Officer|Chief Executive Officer|Chief Operating Officer|"
    r"Chief Accounting Officer|Chief Legal Officer|Senior Vice President|"
    r"Executive Vice President|Vice President|General Counsel|Corporate Secretary|"
    r"Authorized Signatory|President|Treasurer|Controller|Director)\b|"
    r"^Name\s*:|^Title\s*:)",
    re.IGNORECASE,
)
_SEC_SIGNATURES_TAIL_RE = re.compile(
    r"\bSIGNATURES?\s+Pursuant to the requirements of the Securities Exchange Act\b.*",
    re.IGNORECASE,
)
_SEC_LEAKED_HEADER_RE = re.compile(
    r"(?:UNITED STATES SECURITIES AND EXCHANGE COMMISSION|"
    r"1934 Act Registration No\.|REPORT OF FOREIGN PRIVATE ISSUER|"
    r"Indicate by check mark|Document\s+1934\s+Act|\S+\.htm\b)",
    re.IGNORECASE,
)

_SEC_FORM_LABELS: dict[str, str] = {
    "8-K": "8-K 重大事项公告",
    "6-K": "6-K 临时公告",
    "10-Q": "10-Q 季报",
    "10-K": "10-K 年报",
    "SC 13D": "SC 13D 举牌/持股公告",
    "SC 13G": "SC 13G 持股变动公告",
    "S-1": "S-1 注册申报",
    "425": "425 并购沟通申报",
}

_SEC_8K_ITEM_LABELS: dict[str, str] = {
    "1.01": "重大协议签署",
    "1.02": "重大协议终止",
    "2.01": "资产收购或处置",
    "2.02": "业绩与财务披露",
    "2.03": "债务与表外融资安排",
    "2.05": "重组与退出成本",
    "2.06": "重大资产减值",
    "3.02": "未注册股权发行",
    "4.01": "审计机构变更",
    "4.02": "财报重述提示",
    "5.02": "高管/董事变动或薪酬",
    "5.03": "公司章程修订",
    "5.07": "股东大会表决结果",
    "7.01": "公平披露 FD",
    "8.01": "其他重大事项",
    "9.01": "财务报表与附件",
}

_SEC_TOPIC_HINTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"adjustment\s+to\s+cash\s+dividend|dividend\s*adjustment", re.I), "每股现金股息调整"),
    (re.compile(r"cash\s+dividend|quarterly\s+dividend|dividend\s+distribution", re.I), "现金股息披露"),
    (re.compile(r"monthly\s+revenue|net\s+revenue\s+for\s+[a-z]+\s+\d{4}", re.I), "月度营收公告"),
    (re.compile(r"consolidated\s+financial\s+statements", re.I), "合并财务报表"),
    (re.compile(r"changes\s+in\s+the\s+shareholdings|monthend", re.I), "月度持股与资产购置披露"),
    (re.compile(r"unauthorized\s+access|cybersecurity|personal\s+data", re.I), "信息安全事件声明"),
    (re.compile(r"share\s+repurchase|buyback", re.I), "股份回购公告"),
    (re.compile(r"at-the-market\s+offering|\batm\s+update\b", re.I), "ATM 增发进展"),
    (re.compile(r"floating\s+rate\s+notes|fixed\s+rate\s+notes|senior\s+notes|issuance\s+and\s+sale", re.I), "债券发行融资"),
    (re.compile(r"quarterly\s+results|financial\s+results|earnings\s+release", re.I), "季度业绩披露"),
    (re.compile(r"board\s+of\s+directors.*approv", re.I), "董事会决议"),
)

# Explicitly verified official upcoming events on valid US trading days (auto-gated by date window).
# Monthly CPI/PCE/NFP releases are never heuristic-guessed here; only official fixed calendars are listed.
_VERIFIED_OFFICIAL_EVENTS: tuple[tuple[date, str, str, str, str, str, str], ...] = (
    (
        date(2026, 11, 30),
        "09:05 UTC+8 / 周日 OPEC+ 落地",
        "OPEC+ 2027 产量会议落地 & 日央行行长植田和男名古屋演讲",
        "能源原油 / 日元套息",
        "ochre",
        "周日 11/29 OPEC+ 部长级会议决定 2027 产量基线（影响布油/XLE），周一 10:05 JST（09:05 UTC+8）日央行行长植田和男发表讲话，检验 12 月加息预期与日元套息传导。",
        "https://www.boj.or.jp/en/about/press/koen_2026/index.htm",
    ),
    (
        date(2026, 12, 9),
        "14:00 ET (北京时间 12-10 03:00)",
        "美联储 12 月 FOMC 利率决议与经济预测点阵图 (SEP)",
        "L1 央行议息",
        "terra",
        "美联储 12 月 8–9 日召开年度收官 FOMC 议息会议，14:00 ET 公布利率决议及季度 SEP 点阵图，14:30 ET 举行新闻发布会，直接重定价 10Y 美债与成长股估值分母。",
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    ),
    (
        date(2027, 1, 27),
        "14:00 ET (北京时间 01-28 03:00)",
        "美联储 2027 年 1 月 FOMC 利率决议与新闻发布会",
        "L1 央行议息",
        "terra",
        "美联储 1 月 26–27 日召开 2027 年度首次 FOMC 议息会议，14:00 ET 公布利率决议，14:30 ET 举行新闻发布会，校准开年美债期限利差与科技估值分母。",
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    ),
    (
        date(2027, 3, 17),
        "14:00 ET (北京时间 03-18 02:00)",
        "美联储 3 月 FOMC 利率决议与经济预测点阵图 (SEP)",
        "L1 央行议息",
        "terra",
        "美联储 3 月 16–17 日召开 FOMC 议息会议，14:00 ET（夏令时）公布利率决议及季度 SEP 点阵图，14:30 ET 举行新闻发布会。",
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    ),
    (
        date(2027, 4, 28),
        "14:00 ET (北京时间 04-29 02:00)",
        "美联储 4 月 FOMC 利率决议与新闻发布会",
        "L1 央行议息",
        "terra",
        "美联储 4 月 27–28 日召开 FOMC 议息会议，14:00 ET（夏令时）公布政策声明，14:30 ET 举行新闻发布会。",
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    ),
    (
        date(2027, 6, 9),
        "14:00 ET (北京时间 06-10 02:00)",
        "美联储 6 月 FOMC 利率决议与经济预测点阵图 (SEP)",
        "L1 央行议息",
        "terra",
        "美联储 6 月 8–9 日召开年中 FOMC 议息会议，14:00 ET（夏令时）公布利率决议及季度 SEP 点阵图，14:30 ET 举行新闻发布会。",
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    ),
    (
        date(2027, 7, 28),
        "14:00 ET (北京时间 07-29 02:00)",
        "美联储 7 月 FOMC 利率决议与新闻发布会",
        "L1 央行议息",
        "terra",
        "美联储 7 月 27–28 日召开 FOMC 议息会议，14:00 ET（夏令时）公布政策声明，14:30 ET 举行新闻发布会。",
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    ),
    (
        date(2027, 9, 15),
        "14:00 ET (北京时间 09-16 02:00)",
        "美联储 9 月 FOMC 利率决议与经济预测点阵图 (SEP)",
        "L1 央行议息",
        "terra",
        "美联储 9 月 14–15 日召开 FOMC 议息会议，14:00 ET（夏令时）公布利率决议及季度 SEP 点阵图，14:30 ET 举行新闻发布会。",
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    ),
    (
        date(2027, 10, 27),
        "14:00 ET (北京时间 10-28 02:00)",
        "美联储 10 月 FOMC 货币政策框架专题会议",
        "L1 央行框架",
        "ochre",
        "美联储 10 月 26–27 日召开官方日程所列货币政策战略专题会议（无例行利率调整决议），关注长期通胀目标与资产负债表框架纪要信号。",
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    ),
    (
        date(2027, 11, 17),
        "14:00 ET (北京时间 11-18 03:00)",
        "美联储 11 月 FOMC 年度收官利率决议与经济预测点阵图 (SEP)",
        "L1 央行议息",
        "terra",
        "美联储 11 月 16–17 日召开 2027 年度最后一次 FOMC 议息会议，14:00 ET（冬令时）公布利率决议及季度 SEP 点阵图，14:30 ET 举行新闻发布会。",
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    ),
    (
        date(2028, 1, 26),
        "14:00 ET (北京时间 01-27 03:00)",
        "美联储 2028 年 1 月 FOMC 利率决议与新闻发布会",
        "L1 央行议息",
        "terra",
        "美联储 1 月 25–26 日召开 2028 年度首次 FOMC 议息会议，14:00 ET 公布利率决议，14:30 ET 举行新闻发布会。",
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    ),
)


@dataclass
class SecFilingSignal:
    """Verified SEC EDGAR filing record."""

    sym: str
    company: str
    cik: str
    form: str
    filing_date: str
    accession_number: str
    items: str
    url: str
    excerpt: str = ""
    primary_doc: str = ""


@dataclass
class PrimarySignals:
    """L1/L2 primary signals bundle for the research engine."""

    fetched_at_utc: datetime
    sec_filings: list[SecFilingSignal] = field(default_factory=list)
    edgar_stream: list[dict[str, str]] = field(default_factory=list)
    macro_proxies: list[MacroDimItem] = field(default_factory=list)
    calendar_events: list[CalendarEvent] = field(default_factory=list)
    apac_eu_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    fred_metrics: dict[str, tuple[str, float]] = field(default_factory=dict)
    fred_history: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    sec_fundamentals: dict[str, dict[str, Any]] = field(default_factory=dict)


_SEC_FUNDAMENTAL_EXTRA_CIKS: dict[str, str] = {
    "ASML": "0000937966",
    "COHR": "0000820318",
    "VST": "0001692819",
    "MU": "0000723125",
    "MRVL": "0001835632",
    "ANET": "0001596532",
    "GEV": "0001996810",
    "CEG": "0001868275",
    "SNOW": "0001640147",
    "CRM": "0001108524",
    "PLTR": "0001321655",
    "NBIS": "0001513845",
    "CRWV": "0001769628",
    "IREN": "0001878848",
}
_SEC_EXTRA_FILING_CIKS: dict[str, str] = {
    "MU": "0000723125",
    "MRVL": "0001835632",
    "VST": "0001692819",
    "GEV": "0001996810",
    "CEG": "0001868275",
    "SNOW": "0001640147",
    "CRM": "0001108524",
    "NBIS": "0001513845",
    "CRWV": "0001769628",
}
_SEC_XBRL_VALID_FORMS = frozenset({"10-K", "10-Q", "20-F", "10-K/A", "10-Q/A"})
_SEC_FLOW_TAGS: dict[str, tuple[tuple[str, str], ...]] = {
    "revenue": (
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("us-gaap", "Revenues"),
        ("us-gaap", "SalesRevenueNet"),
        ("us-gaap", "SalesRevenueGoodsNet"),
        ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
        ("ifrs-full", "Revenue"),
    ),
    "net_income": (
        ("us-gaap", "NetIncomeLoss"),
        ("us-gaap", "ProfitLoss"),
        ("ifrs-full", "ProfitLoss"),
    ),
    "cfo": (
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
        ("ifrs-full", "CashFlowsFromUsedInOperatingActivities"),
    ),
    "capex": (
        ("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment"),
        ("us-gaap", "PaymentsToAcquireProductiveAssets"),
        ("us-gaap", "CapitalExpendituresIncurredButNotYetPaid"),
        ("ifrs-full", "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"),
    ),
}
_SEC_INSTANT_TAGS: dict[str, tuple[tuple[str, str], ...]] = {
    "assets": (
        ("us-gaap", "Assets"),
        ("ifrs-full", "Assets"),
    ),
    "equity": (
        ("us-gaap", "StockholdersEquity"),
        ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
        ("ifrs-full", "Equity"),
    ),
}
_SEC_FUNDAMENTALS_CACHE_TTL_SEC = 86_400


def _pick_xbrl_unit(units: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    for pref in ("USD", "EUR", "TWD", "GBP"):
        if pref in units and isinstance(units[pref], list) and units[pref]:
            return pref, units[pref]
    for unit_name, items in units.items():
        if isinstance(items, list) and items and "/" not in unit_name and unit_name.lower() != "shares":
            return str(unit_name), items
    return "", []


def _extract_xbrl_flow_series(
    facts: dict[str, Any],
    candidates: tuple[tuple[str, str], ...],
    as_of_date: date | None,
) -> tuple[str, list[tuple[date, date, float]], list[tuple[date, date, float]]]:
    """Return (unit, annual_records, quarterly_records) sorted ascending by period end date."""
    chosen_unit = ""
    annual_by_end: dict[date, tuple[int, date, float]] = {}
    qtr_by_end: dict[date, tuple[int, date, float]] = {}

    for prio, (ns, tag) in enumerate(candidates):
        node = (facts.get(ns) or {}).get(tag)
        if not isinstance(node, dict):
            continue
        unit_name, items = _pick_xbrl_unit(node.get("units") or {})
        if not unit_name:
            continue
        if not chosen_unit:
            chosen_unit = unit_name
        elif unit_name != chosen_unit:
            continue

        for it in items:
            form = str(it.get("form") or "").strip().upper()
            if form not in _SEC_XBRL_VALID_FORMS:
                continue
            start_s, end_s, filed_s = it.get("start"), it.get("end"), it.get("filed")
            val_raw = it.get("val")
            if not (start_s and end_s and filed_s) or val_raw is None:
                continue
            try:
                start_d = date.fromisoformat(str(start_s)[:10])
                end_d = date.fromisoformat(str(end_s)[:10])
                filed_d = date.fromisoformat(str(filed_s)[:10])
                val = float(val_raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(val):
                continue
            if as_of_date is not None and filed_d > as_of_date:
                continue
            dur = (end_d - start_d).days
            if 330 <= dur <= 390:
                prev = annual_by_end.get(end_d)
                if prev is None or (filed_d > prev[1]) or (filed_d == prev[1] and prio < prev[0]):
                    annual_by_end[end_d] = (prio, filed_d, val)
            elif 75 <= dur <= 105:
                prev = qtr_by_end.get(end_d)
                if prev is None or (filed_d > prev[1]) or (filed_d == prev[1] and prio < prev[0]):
                    qtr_by_end[end_d] = (prio, filed_d, val)

    annual = [(end_d, rec[1], rec[2]) for end_d, rec in sorted(annual_by_end.items())]
    quarterly = [(end_d, rec[1], rec[2]) for end_d, rec in sorted(qtr_by_end.items())]
    return chosen_unit, annual, quarterly


def _extract_xbrl_latest_instant(
    facts: dict[str, Any],
    candidates: tuple[tuple[str, str], ...],
    as_of_date: date | None,
    preferred_unit: str = "",
) -> tuple[str, date | None, date | None, float | None]:
    """Return (unit, end_date, filed_date, value) for the latest causal balance-sheet item."""
    best: tuple[date, date, int, str, float] | None = None
    for prio, (ns, tag) in enumerate(candidates):
        node = (facts.get(ns) or {}).get(tag)
        if not isinstance(node, dict):
            continue
        units = node.get("units") or {}
        if preferred_unit and preferred_unit in units and isinstance(units[preferred_unit], list):
            unit_name, items = preferred_unit, units[preferred_unit]
        else:
            unit_name, items = _pick_xbrl_unit(units)
        if not unit_name:
            continue
        for it in items:
            form = str(it.get("form") or "").strip().upper()
            if form not in _SEC_XBRL_VALID_FORMS:
                continue
            end_s, filed_s, val_raw = it.get("end"), it.get("filed"), it.get("val")
            if not (end_s and filed_s) or val_raw is None:
                continue
            try:
                end_d = date.fromisoformat(str(end_s)[:10])
                filed_d = date.fromisoformat(str(filed_s)[:10])
                val = float(val_raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(val):
                continue
            if as_of_date is not None and filed_d > as_of_date:
                continue
            cand = (end_d, filed_d, -prio, unit_name, val)
            if best is None or cand[:3] > best[:3]:
                best = cand
    if best is None:
        return "", None, None, None
    return best[3], best[0], best[1], best[4]


def _resolve_ttm_flow(
    annual: list[tuple[date, date, float]],
    quarterly: list[tuple[date, date, float]],
) -> tuple[float | None, date | None, date | None, bool]:
    """Return (ttm_value, end_date, latest_filed_date, used_quarterly_ttm)."""
    latest_annual = annual[-1] if annual else None
    if len(quarterly) >= 4:
        last4 = quarterly[-4:]
        gaps_ok = all(65 <= (last4[i + 1][0] - last4[i][0]).days <= 125 for i in range(3))
        if gaps_ok and (latest_annual is None or last4[-1][0] > latest_annual[0]):
            return (
                sum(x[2] for x in last4),
                last4[-1][0],
                max(x[1] for x in last4),
                True,
            )
    if latest_annual is not None:
        return latest_annual[2], latest_annual[0], latest_annual[1], False
    return None, None, None, False


def parse_sec_companyfacts_quality(
    payload: dict[str, Any],
    *,
    cik: str = "",
    as_of_date: date | None = None,
) -> dict[str, Any] | None:
    """Extract causal L1 SEC EDGAR XBRL quality metrics (ROE, FCF/Assets, Rev YoY, Grade A-D)."""
    facts = payload.get("facts")
    if not isinstance(facts, dict):
        return None

    rev_unit, rev_ann, rev_qtr = _extract_xbrl_flow_series(facts, _SEC_FLOW_TAGS["revenue"], as_of_date)
    ni_unit, ni_ann, ni_qtr = _extract_xbrl_flow_series(facts, _SEC_FLOW_TAGS["net_income"], as_of_date)
    cfo_unit, cfo_ann, cfo_qtr = _extract_xbrl_flow_series(facts, _SEC_FLOW_TAGS["cfo"], as_of_date)
    cap_unit, cap_ann, cap_qtr = _extract_xbrl_flow_series(facts, _SEC_FLOW_TAGS["capex"], as_of_date)

    base_unit = rev_unit or ni_unit or cfo_unit
    eq_unit, _, eq_filed, equity = _extract_xbrl_latest_instant(facts, _SEC_INSTANT_TAGS["equity"], as_of_date, base_unit)
    as_unit, _, as_filed, assets = _extract_xbrl_latest_instant(facts, _SEC_INSTANT_TAGS["assets"], as_of_date, base_unit)

    ni_ttm, _, ni_filed, _ = _resolve_ttm_flow(ni_ann, ni_qtr)
    cfo_ttm, _, cfo_filed, _ = _resolve_ttm_flow(cfo_ann, cfo_qtr)
    cap_ttm, _, cap_filed, _ = _resolve_ttm_flow(cap_ann, cap_qtr)
    rev_ttm, _, rev_filed, rev_is_qtr = _resolve_ttm_flow(rev_ann, rev_qtr)

    roe_pct: float | None = None
    if ni_ttm is not None and equity is not None and equity > 0 and (not ni_unit or not eq_unit or ni_unit == eq_unit):
        raw_roe = (ni_ttm / equity) * 100.0
        if math.isfinite(raw_roe):
            roe_pct = round(max(-300.0, min(300.0, raw_roe)), 1)

    fcf_to_assets_pct: float | None = None
    if cfo_ttm is not None and assets is not None and assets > 0 and (not cfo_unit or not as_unit or cfo_unit == as_unit):
        cap_val = abs(cap_ttm) if (cap_ttm is not None and (not cap_unit or cap_unit == cfo_unit)) else 0.0
        raw_fcf = ((cfo_ttm - cap_val) / assets) * 100.0
        if math.isfinite(raw_fcf):
            fcf_to_assets_pct = round(max(-150.0, min(150.0, raw_fcf)), 1)

    rev_yoy_pct: float | None = None
    if rev_is_qtr and len(rev_qtr) >= 8:
        prev4 = rev_qtr[-8:-4]
        gaps_ok = all(65 <= (prev4[i + 1][0] - prev4[i][0]).days <= 125 for i in range(3))
        prev_sum = sum(x[2] for x in prev4)
        if gaps_ok and prev_sum > 0 and rev_ttm is not None:
            rev_yoy_pct = round(max(-100.0, min(500.0, ((rev_ttm / prev_sum) - 1.0) * 100.0)), 1)
    elif len(rev_ann) >= 2 and rev_ann[-2][2] > 0:
        span = (rev_ann[-1][0] - rev_ann[-2][0]).days
        if 300 <= span <= 430:
            rev_yoy_pct = round(max(-100.0, min(500.0, ((rev_ann[-1][2] / rev_ann[-2][2]) - 1.0) * 100.0)), 1)
    elif len(rev_qtr) >= 5:
        latest_q = rev_qtr[-1]
        for cand in reversed(rev_qtr[:-1]):
            if 330 <= (latest_q[0] - cand[0]).days <= 400 and cand[2] > 0:
                rev_yoy_pct = round(max(-100.0, min(500.0, ((latest_q[2] / cand[2]) - 1.0) * 100.0)), 1)
                break

    if roe_pct is None and fcf_to_assets_pct is None and rev_yoy_pct is None:
        return None

    # Deterministic institutional quality tier (A/B/C/D)
    if (
        (roe_pct is not None and roe_pct >= 15.0)
        and (fcf_to_assets_pct is None or fcf_to_assets_pct >= 5.0)
        and (rev_yoy_pct is None or rev_yoy_pct >= 0.0)
    ):
        grade = "A"
    elif (
        (roe_pct is not None and roe_pct >= 8.0 and (fcf_to_assets_pct is None or fcf_to_assets_pct >= 0.0))
        or (roe_pct is None and fcf_to_assets_pct is not None and fcf_to_assets_pct >= 5.0)
    ):
        grade = "B"
    elif (roe_pct is not None and roe_pct >= 0.0) or (fcf_to_assets_pct is not None and fcf_to_assets_pct >= -2.0):
        grade = "C"
    else:
        grade = "D"

    filed_dates = [d for d in (ni_filed, cfo_filed, cap_filed, rev_filed, eq_filed, as_filed) if d is not None]
    latest_filed = max(filed_dates).isoformat() if filed_dates else None
    cik10 = str(cik).zfill(10) if cik else ""
    return {
        "roe_pct": roe_pct,
        "fcf_to_assets_pct": fcf_to_assets_pct,
        "rev_yoy_pct": rev_yoy_pct,
        "quality_grade": grade,
        "filed_date": latest_filed,
        "unit": base_unit or eq_unit or as_unit or "USD",
        "source_url": f"https://www.sec.gov/edgar/browse/?CIK={cik10}" if cik10 else "https://www.sec.gov/edgar/searchedgar/companysearch",
    }


async def fetch_sec_quality_fundamentals(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    *,
    as_of_date: date,
    cache_path: Path | None = None,
    req_timeout_sec: float = 8.5,
) -> dict[str, dict[str, Any]]:
    """Fetch 24h disk-cached L1 SEC EDGAR XBRL fundamental quality for tracked US equities."""
    target_ciks = {**SEC_TRACKED_CIKS, **_SEC_FUNDAMENTAL_EXTRA_CIKS}
    cpath = cache_path or (load_settings().data_dir / "sec_fundamentals_cache.json")
    now_ts = datetime.now(timezone.utc).timestamp()

    cached_entries: dict[str, dict[str, Any]] = {}
    if cpath.exists():
        try:
            raw = json.loads(cpath.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                items = raw.get("items") or {}
                if isinstance(items, dict):
                    for sym, entry in items.items():
                        if isinstance(entry, dict):
                            cached_entries[sym] = entry
        except Exception as exc:
            logger.debug("SEC fundamentals cache unreadable: %s", exc)

    results: dict[str, dict[str, Any]] = {}
    stale_targets: list[tuple[str, str]] = []
    for sym, cik in target_ciks.items():
        entry = cached_entries.get(sym)
        if (
            entry
            and isinstance(entry.get("data"), dict)
            and isinstance(entry.get("fetched_ts"), (int, float))
            and (now_ts - float(entry["fetched_ts"])) < _SEC_FUNDAMENTALS_CACHE_TTL_SEC
        ):
            results[sym] = entry["data"]
        else:
            stale_targets.append((sym, cik))

    if not stale_targets:
        return results

    # v4.0: Cap concurrent 15MB+ XBRL JSON parses to 2 to prevent peak RAM spikes on 1.6 GiB VPS
    xbrl_parse_sem = asyncio.Semaphore(2)

    async def _fetch_one(sym: str, cik: str) -> tuple[str, dict[str, Any] | None]:
        cik10 = str(cik).zfill(10)
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"
        async with xbrl_parse_sem, sem:
            try:
                resp = await asyncio.wait_for(
                    client.get(
                        url,
                        headers={"User-Agent": SEC_USER_AGENT, "Accept": "application/json"},
                    ),
                    timeout=req_timeout_sec,
                )
                if resp.status_code == 200:
                    raw_json = resp.json()
                    parsed = parse_sec_companyfacts_quality(raw_json, cik=cik10, as_of_date=as_of_date)
                    del raw_json
                    return sym, parsed
            except Exception as exc:
                logger.debug("SEC XBRL companyfacts fetch failed for %s: %s", sym, exc)
        return sym, None

    fetched = await asyncio.gather(*(_fetch_one(sym, cik) for sym, cik in stale_targets))
    dirty = False
    for sym, parsed in fetched:
        if parsed is not None:
            results[sym] = parsed
            cached_entries[sym] = {"fetched_ts": now_ts, "data": parsed}
            dirty = True
        elif sym in cached_entries and isinstance(cached_entries[sym].get("data"), dict):
            # Fall back to last known good SEC quality snapshot when SEC temporarily throttles.
            results[sym] = cached_entries[sym]["data"]

    if dirty:
        try:
            from src.storage import atomic_write_json_file

            atomic_write_json_file(cpath, {"updated_ts": now_ts, "items": cached_entries})
        except Exception as exc:
            logger.debug("SEC fundamentals cache write failed: %s", exc)

    return results


def _format_metric(val: float | None, suffix: str = "", digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "DATA_PENDING"
    if suffix == "$":
        if digits == 0 and abs(val) >= 1000:
            return f"${val:,.0f}"
        return f"${val:.{digits}f}"
    return f"{val:.{digits}f}{suffix}"


def _format_chg(val: float | None) -> str:
    if val is None:
        return "DATA_PENDING"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.2f}%"


def _clamp_score(val: float) -> int:
    return int(max(10, min(95, round(val))))


async def _fetch_cik_submissions(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    sym: str,
    cik: str,
    cutoff_date: date,
    *,
    req_timeout_sec: float = 8.5,
) -> list[SecFilingSignal]:
    """Fetch recent high-signal filings for one CIK from data.sec.gov."""
    url = FEED_SOURCES["sec_edgar_submissions"].url.format(cik10=cik)
    async with sem:
        for attempt in range(2):
            try:
                resp = await asyncio.wait_for(
                    client.get(
                        url,
                        headers={"User-Agent": SEC_USER_AGENT, "Accept": "application/json"},
                    ),
                    timeout=req_timeout_sec,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    company = str(data.get("name") or sym).strip()
                    recent = (data.get("filings") or {}).get("recent") or {}
                    forms = recent.get("form") or []
                    dates = recent.get("filingDate") or []
                    accs = recent.get("accessionNumber") or []
                    items_list = recent.get("items") or []
                    primary_docs = recent.get("primaryDocument") or [""] * len(forms)

                    out: list[SecFilingSignal] = []
                    for form, fdate, acc, items, pdoc in zip(forms, dates, accs, items_list, primary_docs):
                        form_str = str(form).strip()
                        if form_str not in _HIGH_SIGNAL_FORMS:
                            continue
                        try:
                            dt = date.fromisoformat(str(fdate)[:10])
                        except ValueError:
                            continue
                        if dt < cutoff_date:
                            continue
                        acc_str = str(acc).strip()
                        acc_nodash = acc_str.replace("-", "")
                        cik_int = str(int(cik))
                        filing_url = (
                            f"https://www.sec.gov/Archives/edgar/data/"
                            f"{cik_int}/{acc_nodash}/{acc_str}-index.htm"
                        )
                        items_str = (
                            ",".join(str(x) for x in items)
                            if isinstance(items, list)
                            else str(items or "")
                        )
                        excerpt = ""
                        pdoc_str = str(pdoc or "").strip()
                        if not out and pdoc_str and form_str in ("8-K", "6-K", "425") and pdoc_str.lower().endswith((".htm", ".html", ".txt")):
                            excerpt = await _fetch_sec_doc_excerpt(
                                client,
                                f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{pdoc_str}",
                                form=form_str,
                                company=company,
                            )
                        out.append(
                            SecFilingSignal(
                                sym=sym,
                                company=company,
                                cik=cik,
                                form=form_str,
                                filing_date=dt.isoformat(),
                                accession_number=acc_str,
                                items=items_str,
                                url=filing_url,
                                excerpt=excerpt,
                                primary_doc=pdoc_str,
                            )
                        )
                        if len(out) >= 3:
                            break
                    return out
                if resp.status_code not in _RETRYABLE_HTTP_STATUSES:
                    break
            except Exception as exc:
                logger.debug("SEC submissions %s attempt %d failed: %s", sym, attempt + 1, exc)
            if attempt == 0:
                await asyncio.sleep(0.35)
    return []


def _normalize_company_key(text: str) -> str:
    norm = re.sub(r"\b(?:company|corporation|incorporated|limited|holdings?|group|co|corp|inc|ltd|plc|nv|sa)\b", "", text.lower())
    return re.sub(r"[^a-z0-9]+", "", norm)


def extract_sec_doc_excerpt(
    raw_head: str,
    *,
    form: str = "",
    company: str = "",
    max_chars: int = 360,
) -> str:
    """Extract substantive filing body text from SEC 8-K/6-K HTML, stripping cover & signature boilerplate."""
    if not raw_head or not raw_head.strip():
        return ""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(raw_head, "lxml")

    for tag in soup.find_all(
        ["script", "style", "title", "head", "ix:header", "ix:hidden", "ix:references", "ix:resources"]
    ):
        tag.decompose()
    for tag in list(soup.find_all(style=True)):
        if re.search(r"display\s*:\s*none", str(tag.get("style") or ""), re.IGNORECASE):
            tag.decompose()

    clean_all = " ".join(soup.get_text(" ").split())
    if not clean_all:
        return ""

    # 1) 8-K (or filings with numbered SEC Items): jump straight to first Item X.XX.
    match = _SEC_ITEM_START_RE.search(clean_all)
    if match:
        snippet = clean_all[match.start():]
        snippet = _SEC_SIGNATURES_TAIL_RE.sub("", snippet)
        stripped_caption = _SEC_ITEM_CAPTION_RE.sub("", snippet, count=1).strip()
        if len(stripped_caption) >= 35:
            snippet = stripped_caption
        snippet = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s+", " ", snippet)).strip()
        if snippet and not _SEC_LEAKED_HEADER_RE.search(snippet[:140]):
            return snippet[:max_chars] + ("…" if len(snippet) > max_chars else "")

    # 2) 6-K and non-Item filings: walk leaf text blocks and strip cover sheet + leading SIGNATURES block.
    blocks = [
        " ".join(el.get_text(" ").split())
        for el in soup.find_all(["p", "div", "tr", "h1", "h2", "h3", "h4", "li"])
        if not el.find(["p", "div", "tr", "h1", "h2", "h3", "h4", "li"])
    ]
    if not blocks:
        blocks = [ln.strip() for ln in clean_all.splitlines() if ln.strip()]

    company_key = _normalize_company_key(company)
    cover_end_idx = -1
    for idx, blk in enumerate(blocks[:40]):
        if _SEC_COVER_END_RE.search(blk):
            cover_end_idx = idx

    scan_blocks = blocks[cover_end_idx + 1:] if cover_end_idx >= 0 else blocks
    kept: list[str] = []
    in_leading_sig = False
    signer_name_key = ""

    for idx, blk in enumerate(scan_blocks):
        if not blk or re.fullmatch(r"[_\-\s\d.,:;oOxX☐☑☒|/\\()]+", blk):
            continue
        if _SEC_BOILERPLATE_BLOCK_RE.search(blk):
            continue
        if _SEC_SIGNATURE_START_RE.search(blk):
            if kept:
                break
            in_leading_sig = True
            continue
        if in_leading_sig:
            by_match = re.search(r"/s/\s*([A-Za-z][A-Za-z .'-]{1,40})", blk)
            if by_match:
                signer_name_key = _normalize_company_key(by_match.group(1))
                continue
            blk_key = _normalize_company_key(blk)
            if _SEC_SIGNER_LINE_RE.search(blk):
                continue
            if company_key and blk_key and (blk_key == company_key or blk_key.startswith(company_key) or company_key.startswith(blk_key)):
                continue
            if signer_name_key and blk_key == signer_name_key:
                continue
            next_blk = scan_blocks[idx + 1] if idx + 1 < len(scan_blocks) else ""
            if len(blk) <= 80 and _SEC_SIGNER_LINE_RE.search(next_blk):
                continue
            in_leading_sig = False

        blk_key = _normalize_company_key(blk)
        if not kept:
            if company_key and blk_key and (blk_key == company_key or blk_key.startswith(company_key) or company_key.startswith(blk_key)):
                continue
            if re.fullmatch(r'\(\s*["\'“]?[A-Z]{2,6}["\'”]?\s*[;:,]\s*(?:NYSE|NASDAQ)\s*:\s*[A-Z]{1,6}\s*\)', blk):
                continue

        kept.append(blk)
        if sum(len(x) for x in kept) >= max_chars + 160:
            break

    if not kept:
        return ""

    if len(kept) >= 2 and len(kept[0]) <= 80 and not kept[0].endswith((".", "!", "?", "。")) and len(kept[1]) >= 40:
        snippet = f"{kept[0]} — {' '.join(kept[1:])}"
    else:
        snippet = " ".join(kept)
    snippet = _SEC_SIGNATURES_TAIL_RE.sub("", snippet)
    snippet = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s+", " ", snippet)).strip()
    if not snippet or _SEC_LEAKED_HEADER_RE.search(snippet[:140]):
        return ""
    return snippet[:max_chars] + ("…" if len(snippet) > max_chars else "")


def infer_sec_filing_topic(filing: SecFilingSignal) -> str:
    """Infer a concise Chinese topic label from verified SEC item codes, body excerpt, or document slug."""
    probe = f"{filing.excerpt} {filing.primary_doc}".strip()
    topic_from_body = ""
    if probe:
        for pat, label in _SEC_TOPIC_HINTS:
            if pat.search(probe):
                topic_from_body = label
                break

    if filing.items:
        raw_codes = [c.strip() for c in filing.items.split(",") if c.strip()]
        specific = [c for c in raw_codes if c != "9.01"] or raw_codes
        # For generic catch-all items (7.01/8.01), prefer a verified concrete topic found in the body.
        if topic_from_body and set(specific).issubset({"7.01", "8.01", "9.01"}):
            return topic_from_body
        labels = [_SEC_8K_ITEM_LABELS[c] for c in specific if c in _SEC_8K_ITEM_LABELS]
        if labels:
            return "、".join(dict.fromkeys(labels[:2]))

    return topic_from_body


def format_sec_filing_evidence(filing: SecFilingSignal, *, max_excerpt: int = 180) -> str:
    """Build a clean Chinese-first SEC evidence string without raw EDGAR cover-page noise."""
    form_cn = _SEC_FORM_LABELS.get(filing.form.upper(), f"{filing.form} 公告")
    topic = infer_sec_filing_topic(filing)
    head = f"{filing.sym} 提交 {form_cn}" + (f"（{topic}）" if topic else "") + "。"
    excerpt = (filing.excerpt or "").strip()
    if excerpt and not _SEC_LEAKED_HEADER_RE.search(excerpt[:140]):
        clipped = excerpt[:max_excerpt].rstrip() + ("…" if len(excerpt) > max_excerpt else "")
        return f"{head}要点：{clipped}"
    return f"{head}已取得申报索引，详情见 SEC 原文。"


async def _fetch_sec_doc_excerpt(
    client: httpx.AsyncClient,
    doc_url: str,
    *,
    form: str = "",
    company: str = "",
) -> str:
    """Fetch a byte-bounded first-hand text excerpt from a recent SEC 8-K/6-K primary document."""
    doc_timeout = httpx.Timeout(connect=3.0, read=5.0, write=4.0, pool=4.0)

    async def _read_head() -> str:
        async with client.stream(
            "GET",
            doc_url,
            headers={"User-Agent": SEC_USER_AGENT, "Accept": "text/html,text/plain,*/*"},
            timeout=doc_timeout,
        ) as resp:
            if resp.status_code != 200:
                return ""
            chunks: list[bytes] = []
            received = 0
            async for chunk in resp.aiter_bytes(chunk_size=8192):
                if not chunk:
                    continue
                remaining = _SEC_EXCERPT_MAX_BYTES - received
                if remaining <= 0:
                    break
                chunks.append(chunk[:remaining])
                received += min(len(chunk), remaining)
                if received >= _SEC_EXCERPT_MAX_BYTES:
                    break
            return b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")

    try:
        raw_head = await asyncio.wait_for(_read_head(), timeout=6.5)
        return extract_sec_doc_excerpt(raw_head, form=form, company=company)
    except Exception as exc:
        logger.debug("SEC document excerpt fetch failed (%s): %s", doc_url, exc)
        return ""


async def _fetch_fred_metrics_with_history(
    client: httpx.AsyncClient,
    *,
    as_of_date: date | None = None,
) -> tuple[dict[str, tuple[str, float]], dict[str, list[tuple[str, float]]]]:
    """Fetch official latest observations + trailing 130d history for yield-curve series from public FRED CSV."""
    sem = asyncio.Semaphore(4)
    fred_timeout = httpx.Timeout(connect=3.0, read=5.0, write=4.0, pool=4.0)
    cosd = (as_of_date - timedelta(days=220)).isoformat() if as_of_date is not None else None

    async def _one(series_id: str) -> tuple[str, tuple[str, float] | None, list[tuple[str, float]]]:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        if cosd:
            url = f"{url}&cosd={cosd}"
        try:
            async with sem:
                resp = await asyncio.wait_for(
                    client.get(url, headers={"User-Agent": SEC_USER_AGENT}, timeout=fred_timeout),
                    timeout=7.0,
                )
            if resp.status_code != 200:
                return series_id, None, []
            rows: list[tuple[str, float]] = []
            for line in resp.text.strip().splitlines():
                parts = line.split(",")
                if len(parts) != 2 or parts[0] == "observation_date":
                    continue
                obs_date, raw_val = parts[0].strip(), parts[1].strip()
                if not raw_val or raw_val == ".":
                    continue
                val = float(raw_val)
                if math.isfinite(val):
                    rows.append((obs_date, round(val, 2)))
            if not rows:
                return series_id, None, []
            hist = rows[-130:] if series_id in _FRED_HISTORY_SERIES else []
            return series_id, rows[-1], hist
        except Exception as exc:
            logger.debug("FRED %s fetch failed: %s", series_id, exc)
            return series_id, None, []

    triples = await asyncio.gather(*(_one(sid) for sid in _FRED_SERIES))
    latest = {sid: obs for sid, obs, _ in triples if obs is not None}
    history = {sid: hist for sid, _, hist in triples if hist}
    return latest, history


async def _fetch_fred_metrics(
    client: httpx.AsyncClient,
    *,
    as_of_date: date | None = None,
) -> dict[str, tuple[str, float]]:
    """Fetch official latest observations from public FRED CSV endpoints (no API key)."""
    latest, _ = await _fetch_fred_metrics_with_history(client, as_of_date=as_of_date)
    return latest


async def _fetch_edgar_current_atom(client: httpx.AsyncClient) -> list[dict[str, str]]:
    """Fetch recent market-wide 8-K / S-1 / 425 / 13D entries from SEC Atom feed."""
    url = FEED_SOURCES["sec_edgar_current_rss"].url
    atom_timeout = httpx.Timeout(connect=3.5, read=6.0, write=4.0, pool=4.0)
    try:
        resp = await asyncio.wait_for(
            client.get(url, headers={"User-Agent": SEC_USER_AGENT}, timeout=atom_timeout),
            timeout=8.0,
        )
        if resp.status_code != 200:
            return []
        parsed = feedparser.parse(resp.text)
        out: list[dict[str, str]] = []
        for entry in parsed.entries[:25]:
            title = str(getattr(entry, "title", "") or "").strip()
            link = str(getattr(entry, "link", "") or "").strip()
            updated = str(getattr(entry, "updated", "") or "").strip()
            if not title or not link.startswith("http"):
                continue
            if any(title.startswith(f"{f} ") or f"({f})" in title for f in ("8-K", "425", "S-1", "SC 13D")):
                out.append({"title": title, "link": link, "updated": updated[:10]})
            if len(out) >= 8:
                break
        return out
    except Exception as exc:
        logger.debug("SEC current Atom feed failed: %s", exc)
        return []


def build_macro_proxies(
    market: MarketSnapshot,
    now_utc: datetime,
    fred_metrics: dict[str, tuple[str, float]] | None = None,
) -> list[MacroDimItem]:
    """Derive 5 quantitative macro & sector chain dimensions from live market + FRED L1 data."""
    et_date = now_utc.astimezone(TZ_ET).date().isoformat()
    fred = fred_metrics or {}

    def _q(sym: str) -> tuple[float | None, float | None, float | None, float | None, str]:
        q = market.get_quote(sym)
        if not q:
            return None, None, None, None, et_date
        if market.live.marketSession != "INTRADAY" and q.ahPrice is not None and q.ahPrice > 0:
            ext_d = q.ahTradeDate or et_date
            if market.live.marketSession == "NIGHT_SESSION" and len(ext_d) == 10 and ext_d > et_date:
                ext_d = f"{et_date} 夜盘"
            return (
                q.ahPrice,
                q.ahChg if q.ahChg is not None else q.chg,
                q.r5,
                q.r20,
                ext_d,
            )
        raw_d = q.tsUtc[:10] if q.tsUtc else et_date
        if market.live.marketSession == "NIGHT_SESSION" and len(raw_d) == 10 and raw_d > et_date:
            raw_d = f"{et_date} 夜盘"
        return q.price, q.chg, q.r5, q.r20, raw_d

    tnx_p, tnx_chg, tnx_r5, _, tnx_d = _q("^TNX")
    irx_p, _, _, _, _ = _q("^IRX")
    tlt_p, tlt_chg, tlt_r5, _, tlt_d = _q("TLT")
    move_p, move_chg, _, _, move_d = _q("^MOVE")
    hyg_p, hyg_chg, hyg_r5, _, hyg_d = _q("HYG")
    lqd_p, lqd_chg, lqd_r5, _, _ = _q("LQD")
    vix_p, vix_chg, vix_r5, _, vix_d = _q("^VIX")
    vix3m_p, _, _, _, _ = _q("^VIX3M")
    btc_p, btc_chg, btc_r5, _, btc_d = _q("BTC-USD")
    iren_p, _, iren_r5, iren_r20, iren_d = _q("IREN")
    xlu_p, _, xlu_r5, xlu_r20, xlu_d = _q("XLU")
    nvda_p, nvda_chg, nvda_r5, nvda_r20, nvda_d = _q("NVDA")
    soxx_p, soxx_chg, soxx_r5, soxx_r20, soxx_d = _q("SOXX")

    fred_hy_oas = fred.get("BAMLH0A0HYM2")
    fred_hy_ey = fred.get("BAMLH0A0HYM2EY")
    fred_mort = fred.get("MORTGAGE30US")

    # 1) Rate & Bond Volatility (enriched with ^IRX 10Y-3M term spread when available)
    spread_10y_3m = round(tnx_p - irx_p, 2) if (tnx_p is not None and irx_p is not None) else None
    if tnx_p is None:
        rate_score, rate_state, rate_wind = 50, "DATA_PENDING", "中性"
    elif tnx_p < 4.25 and (tlt_r5 or 0.0) >= 0:
        rate_score, rate_state, rate_wind = _clamp_score(72 - (tnx_p - 4.0) * 15), "长端利率平稳", "顺风"
    elif tnx_p >= 4.55 or (tnx_r5 or 0.0) > 3.0:
        rate_score, rate_state, rate_wind = _clamp_score(42 - (tnx_p - 4.5) * 20), "利率上行压制估值", "逆风"
    else:
        rate_score, rate_state, rate_wind = _clamp_score(58 - (tnx_p - 4.2) * 12), "区间拉锯待催化", "中性"

    mort_clause = f"，FRED 30Y按揭 {fred_mort[1]:.2f}%（{fred_mort[0]}）" if fred_mort else ""
    spread_clause = f"，10Y-3M 利差 {spread_10y_3m:+.2f}%" if spread_10y_3m is not None else ""
    rate_item = MacroDimItem(
        chain_id="rate",
        title="利率与美债波动",
        state=rate_state,
        wind=rate_wind,
        score=rate_score,
        feature=f"10Y收益率 {_format_metric(tnx_p, '%')}（5D {_format_chg(tnx_r5)}）{spread_clause}，TLT 5D {_format_chg(tlt_r5)}{mort_clause}",
        concern="若10Y突破5.0%且MOVE走高，高估值成长股折现率将再度承压。" if tnx_p is not None else "DATA_PENDING：利率代理暂缺",
        plain=f"10Y美债当前报 {_format_metric(tnx_p, '%')}，对应长债ETF TLT 5日变化 {_format_chg(tlt_r5)}，决定科技股估值分母松紧。",
        m1_label="10Y 美债 (^TNX)",
        m1_val=_format_metric(tnx_p, "%"),
        m1_date=tnx_d,
        m1_sub=(
            f"日涨跌 {_format_chg(tnx_chg)} | 5D {_format_chg(tnx_r5)}"
            + (f" | 10Y-3M {spread_10y_3m:+.2f}%" if spread_10y_3m is not None else "")
            + (f" | 30Y按揭 {fred_mort[1]:.2f}%" if fred_mort else "")
        ),
        m2_label="债市波动 (^MOVE / TLT)",
        m2_val=_format_metric(move_p, "", 1) if move_p is not None else _format_metric(tlt_p, "$"),
        m2_date=move_d if move_p is not None else tlt_d,
        m2_sub=f"MOVE {_format_chg(move_chg)} | TLT {_format_chg(tlt_chg)}",
        source_url="https://fred.stlouisfed.org/series/DGS10",
    )

    # 2) Credit Spread & Dollar Liquidity (uses official FRED OAS when fetched, else HYG/LQD proxy)
    q_hyg_raw = market.get_quote("HYG")
    hyg_reg_chg = q_hyg_raw.chg if (q_hyg_raw is not None and q_hyg_raw.chg is not None) else hyg_chg
    hyg_lqd_spread_5d = (hyg_r5 - lqd_r5) if (hyg_r5 is not None and lqd_r5 is not None) else None
    if hyg_p is None and fred_hy_oas is None:
        credit_score, credit_state, credit_wind = 50, "DATA_PENDING", "中性"
    elif (hyg_lqd_spread_5d or 0.0) <= -0.8 or (fred_hy_oas is not None and fred_hy_oas[1] >= 4.5):
        base_pen = (hyg_lqd_spread_5d or 0.0) * 8
        oas_pen = max(0.0, (fred_hy_oas[1] - 4.0) * 10) if fred_hy_oas else 0.0
        credit_score, credit_state, credit_wind = _clamp_score(38 + base_pen - oas_pen), "高收益债相对走弱", "逆风"
    elif (hyg_lqd_spread_5d or 0.0) >= 0.3 and (hyg_reg_chg or 0.0) >= -0.3 and (fred_hy_oas is None or fred_hy_oas[1] < 4.0):
        credit_score, credit_state, credit_wind = _clamp_score(68 + (hyg_lqd_spread_5d or 0.0) * 8), "信用利差收敛", "顺风"
    else:
        credit_score, credit_state, credit_wind = 56, "信用环境温和", "中性"

    dxy_p, dxy_chg, dxy_r5, _, dxy_d = _q("DX-Y.NYB")
    if fred_hy_oas is not None:
        ey_note = f"有效收益率 {fred_hy_ey[1]:.2f}% | " if fred_hy_ey else ""
        credit_m1_label = "FRED 高收益债 OAS"
        credit_m1_val = f"{fred_hy_oas[1]:.2f}%"
        credit_m1_date = fred_hy_oas[0]
        credit_m1_sub = f"{ey_note}HYG-LQD 5D {_format_chg(hyg_lqd_spread_5d)}"
        credit_feature = (
            f"FRED 高收益 OAS {fred_hy_oas[1]:.2f}%（{fred_hy_oas[0]}）"
            + (f" / 有效收益率 {fred_hy_ey[1]:.2f}%" if fred_hy_ey else "")
            + f"，HYG 5D {_format_chg(hyg_r5)} vs LQD 5D {_format_chg(lqd_r5)}，DXY {_format_metric(dxy_p)}"
        )
    else:
        credit_m1_label = "高收益债 (HYG)"
        credit_m1_val = _format_metric(hyg_p, "$")
        credit_m1_date = hyg_d
        credit_m1_sub = f"5D {_format_chg(hyg_r5)} | HYG-LQD {_format_chg(hyg_lqd_spread_5d)}"
        credit_feature = f"HYG 5D {_format_chg(hyg_r5)} vs LQD 5D {_format_chg(lqd_r5)}，DXY {_format_metric(dxy_p)}"

    credit_item = MacroDimItem(
        chain_id="credit",
        title="信用利差与美元流动性",
        state=credit_state,
        wind=credit_wind,
        score=credit_score,
        feature=credit_feature,
        concern="高收益债若跑输投资级债且美元走强，往往领先风险资产去杠杆。",
        plain=f"结合高收益债利差与 HYG/LQD 强弱差（5D 差值 {_format_chg(hyg_lqd_spread_5d)}）观测企业融资信用是否健康。",
        m1_label=credit_m1_label,
        m1_val=credit_m1_val,
        m1_date=credit_m1_date,
        m1_sub=credit_m1_sub,
        m2_label="美元指数 (DXY)",
        m2_val=_format_metric(dxy_p),
        m2_date=dxy_d,
        m2_sub=f"日涨跌 {_format_chg(dxy_chg)} | 5D {_format_chg(dxy_r5)}",
        source_url="https://fred.stlouisfed.org/series/BAMLH0A0HYM2",
    )

    # 3) Risk Sentiment & VIX Term Structure (VIX / VIX3M) + Crypto Liquidity
    vix_term_ratio = (
        round(vix_p / vix3m_p, 3)
        if (vix_p is not None and vix3m_p is not None and vix3m_p > 0)
        else None
    )
    if vix_p is None:
        sent_score, sent_state, sent_wind = 50, "DATA_PENDING", "中性"
    elif vix_term_ratio is not None and vix_term_ratio >= 1.0:
        # Spot VIX inverted above 3M VIX3M signals acute hedging stress even if VIX is near 19-21.
        inv_pen = (vix_term_ratio - 1.0) * 60.0 + max(0.0, vix_p - 18.0) * 1.5
        sent_score, sent_state, sent_wind = _clamp_score(36 - inv_pen), "波动率期限倒挂", "逆风"
    elif vix_p < 16.5 and (vix_term_ratio is None or vix_term_ratio < 0.92):
        sent_score, sent_state, sent_wind = _clamp_score(78 - (vix_p - 12.0) * 3), "低波风险偏好", "顺风"
    elif vix_p >= 22.0:
        sent_score, sent_state, sent_wind = _clamp_score(36 - (vix_p - 22.0) * 2), "避险情绪升温", "逆风"
    else:
        sent_score, sent_state, sent_wind = _clamp_score(62 - (vix_p - 16.5) * 3), "情绪中性偏谨慎", "中性"

    term_clause = (
        f"，VIX/VIX3M={vix_term_ratio:.2f}（{'期限倒挂警戒' if vix_term_ratio >= 1.0 else '正斜率正常'}）"
        if vix_term_ratio is not None
        else ""
    )
    sent_item = MacroDimItem(
        chain_id="sentiment",
        title="恐慌情绪与风险偏好",
        state=sent_state,
        wind=sent_wind,
        score=sent_score,
        feature=f"VIX {_format_metric(vix_p)}（5D {_format_chg(vix_r5)}）{term_clause}，BTC {_format_metric(btc_p, '$', 0)}",
        concern="若 VIX/VIX3M 持续 >= 1.0 倒挂或 VIX 站上 22 配合加密资产回撤，需防范高波仓位被动降波。",
        plain=f"VIX报 {_format_metric(vix_p)}{term_clause}衡量美股隐含波动压力，比特币 5D {_format_chg(btc_r5)} 同步反映高风险流动性水温。",
        m1_label="恐慌指数 (VIX)",
        m1_val=_format_metric(vix_p),
        m1_date=vix_d,
        m1_sub=(
            f"日涨跌 {_format_chg(vix_chg)} | 5D {_format_chg(vix_r5)}"
            + (f" | VIX/VIX3M {vix_term_ratio:.2f}" if vix_term_ratio is not None else "")
        ),
        m2_label="比特币 (BTC-USD)",
        m2_val=_format_metric(btc_p, "$", 0),
        m2_date=btc_d,
        m2_sub=f"日涨跌 {_format_chg(btc_chg)} | 5D {_format_chg(btc_r5)}",
        source_url="https://www.cboe.com/tradable_products/vix/",
    )

    def _below_bbi(sym: str) -> bool | None:
        s = market.series_map.get(sym)
        if s is None or len(s.closes) < 24:
            return None
        closes = s.closes
        bbi = (
            sum(closes[-3:]) / 3.0
            + sum(closes[-6:]) / 6.0
            + sum(closes[-12:]) / 12.0
            + sum(closes[-24:]) / 24.0
        ) / 4.0
        return closes[-1] < bbi

    # 4) Compute Infrastructure & Power Chain (5D + 20D blended price-momentum proxy with drawdown guard)
    if iren_r5 is None and xlu_r5 is None:
        comp_score, comp_state, comp_wind = 50, "DATA_PENDING", "中性"
    else:
        avg_r5 = ((iren_r5 or 0.0) + (xlu_r5 or 0.0)) / 2.0
        has_r20 = iren_r20 is not None or xlu_r20 is not None
        avg_r20 = ((iren_r20 or 0.0) + (xlu_r20 or 0.0)) / 2.0 if has_r20 else 0.0
        eff_comp = (0.45 * avg_r5 + 0.55 * (avg_r20 / 2.0)) if has_r20 else avg_r5
        comp_score = _clamp_score(58 + eff_comp * 2.5)
        comp_wind = "顺风" if eff_comp > 1.2 else ("逆风" if eff_comp < -2.0 else "中性")
        comp_state = "电算动量扩张" if comp_wind == "顺风" else ("电算高波整固" if comp_wind == "逆风" else "电算分化轮动")
        # Guard against calling a short-term dead-cat bounce inside a steep 20D drawdown "顺风".
        if has_r20 and ((iren_r20 is not None and iren_r20 <= -10.0) or avg_r20 <= -8.0) and avg_r5 > 0:
            comp_score = min(comp_score, 58)
            comp_wind = "中性"
            comp_state = "超跌修复/中期承压"

    comp_item = MacroDimItem(
        chain_id="compute",
        title="AI 电力与新云基建动量",
        state=comp_state,
        wind=comp_wind,
        score=comp_score,
        feature=f"IREN 5D {_format_chg(iren_r5)} / 20D {_format_chg(iren_r20)}，XLU 公用电力 5D {_format_chg(xlu_r5)} / 20D {_format_chg(xlu_r20)}（5D/20D复合价格代理）",
        concern="高Beta矿场转算力标的对融资利率敏感，若中期20日仍处深回撤则短线反弹不可误判为趋势顺风。",
        plain="以 IREN 与公用电力 XLU 的 5 日与 20 日复合价格动量观测电算基建强弱分化（价格代理，非算力租金实测）。",
        m1_label="新云基建 (IREN)",
        m1_val=_format_metric(iren_p, "$"),
        m1_date=iren_d,
        m1_sub=f"5D {_format_chg(iren_r5)} | 20D {_format_chg(iren_r20)}",
        m2_label="公用电力 (XLU)",
        m2_val=_format_metric(xlu_p, "$"),
        m2_date=xlu_d,
        m2_sub=f"5D {_format_chg(xlu_r5)} | 20D {_format_chg(xlu_r20)}",
        source_url="https://www.sec.gov/edgar/searchedgar/companysearch",
    )

    # 5) Semiconductor & AI Hardware Price Momentum (5D + 20D blended with BBI & drawdown guard)
    if soxx_r5 is None and nvda_r5 is None:
        semi_score, semi_state, semi_wind = 50, "DATA_PENDING", "中性"
    else:
        semi_avg_r5 = ((soxx_r5 or 0.0) + (nvda_r5 or 0.0)) / 2.0
        has_semi_r20 = soxx_r20 is not None or nvda_r20 is not None
        semi_avg_r20 = ((soxx_r20 or 0.0) + (nvda_r20 or 0.0)) / 2.0 if has_semi_r20 else 0.0
        eff_semi = (0.45 * semi_avg_r5 + 0.55 * (semi_avg_r20 / 2.0)) if has_semi_r20 else semi_avg_r5
        semi_score = _clamp_score(60 + eff_semi * 2.5)
        semi_wind = "顺风" if eff_semi > 1.0 else ("逆风" if eff_semi < -2.0 else "中性")
        semi_state = "芯片动量领涨" if semi_wind == "顺风" else ("高位分歧整固" if semi_wind == "逆风" else "晶圆算力结构分化")
        nvda_below = _below_bbi("NVDA")
        if (nvda_below is True or (has_semi_r20 and (semi_avg_r20 <= -8.0 or (nvda_r20 is not None and nvda_r20 <= -10.0)))) and semi_avg_r5 > 0:
            semi_score = min(semi_score, 58)
            semi_wind = "中性"
            semi_state = "超跌反抽/中期承压"

    semi_item = MacroDimItem(
        chain_id="semi_demand",
        title="半导体与算力价格动量",
        state=semi_state,
        wind=semi_wind,
        score=semi_score,
        feature=f"NVDA 5D {_format_chg(nvda_r5)} / 20D {_format_chg(nvda_r20)}，SOXX 5D {_format_chg(soxx_r5)} / 20D {_format_chg(soxx_r20)}（5D/20D与BBI校验）",
        concern="若龙头仍处 BBI 下方或 20 日跌幅较深，短线反抽需等待放量站回关键均线与亚太晶圆链同步验证。",
        plain="结合 NVDA 与半导体 ETF SOXX 的 5 日/20 日动量及 BBI 均线位置衡量硬件链强弱（价格代理，不代表芯片订单评分）。",
        m1_label="算力核心 (NVDA)",
        m1_val=_format_metric(nvda_p, "$"),
        m1_date=nvda_d,
        m1_sub=f"5D {_format_chg(nvda_r5)} | 20D {_format_chg(nvda_r20)}",
        m2_label="半导体 (SOXX)",
        m2_val=_format_metric(soxx_p, "$"),
        m2_date=soxx_d,
        m2_sub=f"5D {_format_chg(soxx_r5)} | 20D {_format_chg(soxx_r20)}",
        source_url="https://www.sec.gov/edgar/browse/?CIK=0001045810",
    )

    return [rate_item, credit_item, sent_item, comp_item, semi_item]


def _next_valid_trading_day(start_day: date) -> date:
    d = start_day
    while not is_us_trading_day(d):
        d += timedelta(days=1)
    return d


_FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
_FF_NEXTWEEK_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_nextweek.json"
_USD_MACRO_NAME_MAP: tuple[tuple[str, str, str, str], ...] = (
    ("non-farm employment change", "美国非农就业人口变动 (NFP)", "宏观就业", "https://www.bls.gov/schedule/news_release/empsit.htm"),
    ("unemployment rate", "美国失业率", "宏观就业", "https://www.bls.gov/schedule/news_release/empsit.htm"),
    ("average hourly earnings", "美国平均时薪环比", "薪资通胀", "https://www.bls.gov/schedule/news_release/empsit.htm"),
    ("unemployment claims", "美国初请失业金人数", "高频就业", "https://www.bls.gov/schedule/news_release/"),
    ("adp non-farm", "美国 ADP 小非农就业变动", "高频就业", "https://www.bls.gov/schedule/news_release/"),
    ("jolts job openings", "美国 JOLTS 职位空缺", "宏观就业", "https://www.bls.gov/schedule/news_release/jolts.htm"),
    ("ism services pmi", "美国 ISM 服务业 PMI", "服务业景气/通胀", "https://www.ismworld.org/"),
    ("ism manufacturing pmi", "美国 ISM 制造业 PMI", "制造业景气", "https://www.ismworld.org/"),
    ("core pce price index", "美国核心 PCE 物价指数", "美联储通胀锚", "https://www.bea.gov/news/schedule"),
    ("core cpi", "美国核心 CPI 通胀", "核心通胀", "https://www.bls.gov/schedule/news_release/cpi.htm"),
    ("cpi m/m", "美国 CPI 环比", "核心通胀", "https://www.bls.gov/schedule/news_release/cpi.htm"),
    ("cpi y/y", "美国 CPI 同比", "核心通胀", "https://www.bls.gov/schedule/news_release/cpi.htm"),
    ("ppi m/m", "美国 PPI 生产者物价环比", "上游通胀", "https://www.bls.gov/schedule/news_release/ppi.htm"),
    ("core retail sales", "美国核心零售销售", "消费韧性", "https://www.census.gov/retail/index.html"),
    ("retail sales m/m", "美国零售销售环比", "消费韧性", "https://www.census.gov/retail/index.html"),
    ("retail sales", "美国零售销售", "消费韧性", "https://www.census.gov/retail/index.html"),
    ("philly fed manufacturing index", "费城联储制造业指数", "制造业景气", "https://www.philadelphiafed.org/surveys-and-data/regional-economic-analysis/manufacturing-business-outlook-survey"),
    ("philadelphia fed", "费城联储制造业指数", "制造业景气", "https://www.philadelphiafed.org/surveys-and-data/regional-economic-analysis/manufacturing-business-outlook-survey"),
    ("philly fed", "费城联储制造业指数", "制造业景气", "https://www.philadelphiafed.org/surveys-and-data/regional-economic-analysis/manufacturing-business-outlook-survey"),
    ("prelim gdp", "美国 GDP 修正值", "经济增长", "https://www.bea.gov/news/schedule"),
    ("advance gdp", "美国 GDP 初值", "经济增长", "https://www.bea.gov/news/schedule"),
    ("final gdp", "美国 GDP 终值", "经济增长", "https://www.bea.gov/news/schedule"),
    ("uom consumer sentiment", "密歇根大学消费者信心指数", "消费与通胀预期", "https://www.bea.gov/news/schedule"),
    ("uom inflation expectations", "密歇根大学通胀预期", "通胀预期", "https://www.bea.gov/news/schedule"),
    ("fomc", "美联储 FOMC 货币政策事件", "L1 央行议息", "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"),
    ("fed chair powell", "美联储主席鲍威尔讲话", "L1 央行表态", "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"),
)


def _translate_usd_macro_event(raw_title: str) -> tuple[str, str, str]:
    low = (raw_title or "").strip().lower()
    for needle, cn_title, tag, official_url in _USD_MACRO_NAME_MAP:
        if needle in low:
            return cn_title, tag, official_url
    return f"美国宏观数据：{raw_title.strip()}", "宏观数据", "https://www.bls.gov/schedule/news_release/"


async def _fetch_live_usd_macro_calendar(
    client: httpx.AsyncClient,
    today_et: date,
) -> list[CalendarEvent]:
    """Fetch verified current-week (and next-week on Fri/Sat/Sun) US High/Medium economic calendar releases."""
    urls = [_FF_CALENDAR_URL]
    if today_et.weekday() >= 4:
        # On Friday, Saturday, or Sunday, current-week Mon-Fri releases have mostly/all elapsed; fetch next week too.
        urls.append(_FF_NEXTWEEK_CALENDAR_URL)

    items: list[dict[str, Any]] = []
    hdrs = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "application/json"}
    for url in urls:
        try:
            resp = await client.get(url, headers=hdrs, timeout=6.0)
            if resp.status_code != 200:
                continue
            payload = resp.json()
            if isinstance(payload, list):
                items.extend(x for x in payload if isinstance(x, dict))
        except Exception as exc:
            logger.debug("Live USD macro calendar unavailable (%s): %s", url, exc)
    if not items:
        return []

    horizon = today_et + timedelta(days=7)
    out: list[CalendarEvent] = []
    seen_raw: set[tuple[str, str]] = set()
    for raw in items:
        if not isinstance(raw, dict) or str(raw.get("country") or "").upper() != "USD":
            continue
        impact = str(raw.get("impact") or "").strip()
        raw_title = str(raw.get("title") or "").strip()
        if not raw_title:
            continue
        low_title = raw_title.lower()
        is_key_release = any(k in low_title for k in ("unemployment claims", "adp", "ism", "cpi", "pce", "non-farm", "fomc", "jolts", "ppi", "retail sales"))
        if impact not in ("High", "Medium") and not is_key_release:
            continue
        raw_date = str(raw.get("date") or "").strip()
        try:
            dt_et = datetime.fromisoformat(raw_date).astimezone(TZ_ET)
        except ValueError:
            continue
        ev_day = dt_et.date()
        if not (today_et <= ev_day <= horizon) or not is_us_trading_day(ev_day):
            continue
        dedup_key = (ev_day.isoformat(), low_title)
        if dedup_key in seen_raw:
            continue
        seen_raw.add(dedup_key)

        cn_title, tag, official_url = _translate_usd_macro_event(raw_title)
        dt_cn = dt_et.astimezone(TZ_CN)
        time_str = f"{dt_et.strftime('%H:%M')} ET (北京时间 {dt_cn.strftime('%m-%d %H:%M')})"
        forecast = str(raw.get("forecast") or "").strip()
        previous = str(raw.get("previous") or "").strip()
        est_bits = []
        if forecast:
            est_bits.append(f"预期 {forecast}")
        if previous:
            est_bits.append(f"前值 {previous}")
        est_clause = f"（{'，'.join(est_bits)}）" if est_bits else ""
        if forecast:
            cn_title_with_est = f"{cn_title}（预期 {forecast}）"
        else:
            cn_title_with_est = cn_title
        tone = "terra" if impact == "High" or "ism" in low_title or "cpi" in low_title or "pce" in low_title else "ochre"
        desc = f"{raw_title}{est_clause}，直接影响 10Y 美债长端利率定价与成长/周期板块盘中波动。"
        out.append(
            CalendarEvent(
                day=ev_day.isoformat(),
                time=time_str,
                title=cn_title_with_est,
                tag=tag,
                tone=tone,  # type: ignore[arg-type]
                desc=desc,
                source_url=official_url,
            )
        )
    return out


_NASDAQ_EARNINGS_CALENDAR_URL = "https://api.nasdaq.com/api/calendar/earnings"
_EARNINGS_SOURCE_URL = "https://www.sec.gov/edgar/searchedgar/companysearch"
_US_EQUITY_SYM_RE = re.compile(r"^[A-Z]{1,5}(?:\.[A-Z])?$")
_NON_US_EQUITY_CATEGORIES = frozenset({"equity_apac_semi", "equity_eu_semi"})


def _is_trackable_us_equity(
    sym: str,
    spec: SymbolSpec | None = None,
    name: str = "",
) -> bool:
    """Return True only for US-listed individual equities (excluding indices, futures, FX, crypto, and ETFs)."""
    s = (sym or "").strip().upper()
    if not s or not _US_EQUITY_SYM_RE.fullmatch(s):
        return False
    if s in CASH_LIKE_ETFS:
        return False
    from src.config import is_bond_hedge_etf

    if is_bond_hedge_etf(s):
        return False
    resolved_spec = spec or SYMBOL_SPEC_MAP.get(s)
    if resolved_spec is not None:
        cat = (resolved_spec.category or "").lower()
        return cat.startswith("equity") and cat not in _NON_US_EQUITY_CATEGORIES
    if "ETF" in (name or "").upper():
        return False
    return True


def _collect_tracked_equity_symbols(market: MarketSnapshot) -> set[str]:
    """Collect tracked US equity tickers from current market snapshot (excluding indices and ETFs)."""
    syms: set[str] = set()
    series_map = getattr(market, "series_map", None) or {}
    for sym, series in series_map.items():
        spec = getattr(series, "spec", None)
        spec_name = getattr(spec, "name", "") if spec is not None else ""
        if _is_trackable_us_equity(sym, spec=spec, name=spec_name):
            syms.add(sym.strip().upper())
    live_obj = getattr(market, "live", None)
    live_quotes = list(getattr(live_obj, "quotes", None) or [])
    catalyst_quotes = list(getattr(market, "catalyst_quotes", None) or [])
    for q in live_quotes + catalyst_quotes:
        q_sym = getattr(q, "sym", "")
        q_name = getattr(q, "name", "")
        if _is_trackable_us_equity(q_sym, name=q_name):
            syms.add(q_sym.strip().upper())
    if not syms:
        for sym, spec in SYMBOL_SPEC_MAP.items():
            if _is_trackable_us_equity(sym, spec=spec, name=spec.name):
                syms.add(sym.strip().upper())
    return syms


def _format_earnings_session_time(raw_time: str) -> str:
    norm = (raw_time or "").strip().lower()
    if norm == "time-pre-market":
        return "盘前 (04:00–09:30 ET)"
    if norm == "time-after-hours":
        return "盘后 (16:00–20:00 ET)"
    return "待定（以官方公告为准）"


async def _fetch_upcoming_tracked_earnings(
    client: httpx.AsyncClient | None,
    today_et: date,
    tracked_syms: set[str] | list[str] | tuple[str, ...],
    *,
    req_timeout_sec: float = 3.0,
) -> list[CalendarEvent]:
    """Query Nasdaq earnings calendar over trading days in [today_et, today_et + 7d] for tracked US equities."""
    allowed_syms = {
        str(s).strip().upper()
        for s in tracked_syms
        if _is_trackable_us_equity(str(s).strip().upper())
    }
    if not allowed_syms:
        return []

    query_days = [
        today_et + timedelta(days=offset)
        for offset in range(0, 8)
        if is_us_trading_day(today_et + timedelta(days=offset))
    ]
    if not query_days:
        return []

    per_req_timeout = httpx.Timeout(
        connect=2.5,
        read=min(max(1.5, float(req_timeout_sec)), 3.0),
        write=3.0,
        pool=4.0,
    )
    hdrs = {
        "User-Agent": HTTP_USER_AGENT,
        "Accept": "application/json, text/plain, */*",
    }

    async def _fetch_one_day(
        http_client: httpx.AsyncClient,
        ev_day: date,
    ) -> list[tuple[str, str, CalendarEvent]]:
        day_iso = ev_day.isoformat()
        try:
            resp = await http_client.get(
                _NASDAQ_EARNINGS_CALENDAR_URL,
                params={"date": day_iso},
                headers=hdrs,
                timeout=per_req_timeout,
            )
            if resp.status_code != 200:
                return []
            payload = resp.json()
        except Exception as exc:
            logger.debug("Nasdaq earnings calendar unavailable (%s): %s", day_iso, exc)
            return []

        data_obj = payload.get("data") if isinstance(payload, dict) else None
        rows = data_obj.get("rows") if isinstance(data_obj, dict) else None
        if not isinstance(rows, list):
            return []

        day_out: list[tuple[str, str, CalendarEvent]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            sym = str(row.get("symbol") or "").strip().upper()
            if sym not in allowed_syms:
                continue
            raw_name = str(row.get("name") or "").strip()
            if "ETF" in raw_name.upper():
                continue
            session_str = _format_earnings_session_time(str(row.get("time") or ""))
            eps_est = str(row.get("epsForecast") or "").strip()
            fiscal_q = str(row.get("fiscalQuarterEnding") or "").strip()
            est_bits: list[str] = []
            if fiscal_q and fiscal_q.upper() != "N/A":
                est_bits.append(f"财季 {fiscal_q}")
            if eps_est and eps_est.upper() not in ("N/A", "$N/A", ""):
                est_bits.append(f"EPS 一致预期 {eps_est}")
            est_clause = f"（{'，'.join(est_bits)}）" if est_bits else ""
            cn_name = SYMBOL_NAME_MAP.get(sym) or raw_name or sym
            title = f"财报发布：{sym}（{cn_name}）"
            desc = (
                f"{raw_name or cn_name} ({sym}) 拟于 {day_iso} {session_str}披露财报{est_clause}，"
                "重点跟踪业绩指引、毛利率与盘后/次日量价承接。"
            )
            day_out.append(
                (
                    day_iso,
                    sym,
                    CalendarEvent(
                        day=day_iso,
                        time=session_str,
                        title=title,
                        tag="核心财报催化",
                        tone="ochre",
                        desc=desc,
                        source_url=_EARNINGS_SOURCE_URL,
                    ),
                )
            )
        return day_out

    try:
        if client is None:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(connect=2.5, read=3.0, write=3.0, pool=4.0),
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
                follow_redirects=True,
            ) as isolated_client:
                batches = await asyncio.gather(*(_fetch_one_day(isolated_client, d) for d in query_days))
        else:
            batches = await asyncio.gather(*(_fetch_one_day(client, d) for d in query_days))
    except Exception as exc:
        logger.debug("Nasdaq earnings calendar batch failed: %s", exc)
        return []

    events: list[CalendarEvent] = []
    seen_day_sym: set[tuple[str, str]] = set()
    for batch in batches:
        for day_iso, sym, ev in batch:
            key = (day_iso, sym)
            if key in seen_day_sym:
                continue
            seen_day_sym.add(key)
            events.append(ev)
    events.sort(key=lambda e: (e.day, e.time, e.title))
    return events


_EARNINGS_TITLE_SYM_RE = re.compile(r"财报发布[：:]\s*([A-Z]{1,5}(?:\.[A-Z])?)\b")


def _build_yahoo_fallback_earnings_events(
    market: MarketSnapshot,
    today_et: date,
) -> list[CalendarEvent]:
    """Build 7-day tracked US equity earnings events from already-fetched Yahoo key-statistics valuations."""
    valuations = getattr(market, "valuations", None) or {}
    if not valuations:
        return []

    horizon = today_et + timedelta(days=7)
    events: list[CalendarEvent] = []
    seen_day_sym: set[tuple[str, str]] = set()

    for raw_sym, val in valuations.items():
        sym = str(raw_sym or "").strip().upper()
        if not _is_trackable_us_equity(sym):
            continue
        raw_day = getattr(val, "earnings_day", None)
        if not raw_day:
            continue
        try:
            ev_day = date.fromisoformat(str(raw_day)[:10])
        except ValueError:
            continue
        if not (today_et <= ev_day <= horizon) or not is_us_trading_day(ev_day):
            continue

        day_iso = ev_day.isoformat()
        key = (day_iso, sym)
        if key in seen_day_sym:
            continue
        seen_day_sym.add(key)

        session_str = str(getattr(val, "earnings_session", None) or "").strip() or "待定（以官方公告为准）"
        is_est = bool(getattr(val, "is_earnings_estimate", False))
        cn_name = SYMBOL_NAME_MAP.get(sym) or sym
        title = f"财报发布：{sym}（{cn_name}）"
        if is_est:
            desc = (
                f"{cn_name} ({sym}) 预计披露窗口为 {day_iso} {session_str}"
                "（预计披露窗口，以公司官方公告为准），重点跟踪业绩指引、毛利率与盘后/次日量价承接。"
            )
        else:
            desc = (
                f"{cn_name} ({sym}) 拟于 {day_iso} {session_str}披露财报，"
                "重点跟踪业绩指引、毛利率与盘后/次日量价承接。"
            )
        events.append(
            CalendarEvent(
                day=day_iso,
                time=session_str,
                title=title,
                tag="核心财报催化",
                tone="ochre",
                desc=desc,
                source_url=_EARNINGS_SOURCE_URL,
            )
        )

    events.sort(key=lambda e: (e.day, e.time, e.title))
    return events


def _merge_earnings_events(
    nasdaq_events: list[CalendarEvent],
    yahoo_events: list[CalendarEvent],
) -> list[CalendarEvent]:
    """Merge Nasdaq (primary, with EPS consensus) and Yahoo (VPS fallback) earnings deduplicated by (day, sym)."""
    merged: list[CalendarEvent] = []
    seen_keys: set[tuple[str, str]] = set()
    for ev in (*nasdaq_events, *yahoo_events):
        m = _EARNINGS_TITLE_SYM_RE.search(ev.title)
        key = (ev.day, m.group(1).upper()) if m else (ev.day, ev.title)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        merged.append(ev)
    merged.sort(key=lambda e: (e.day, e.time, e.title))
    return merged


_CAL_TIME_RANGE_ET_RE = re.compile(r"(\d{1,2}):(\d{2})\s*[–\-~]\s*(\d{1,2}):(\d{2})\s*ET\b", re.IGNORECASE)
_CAL_TIME_SINGLE_ET_RE = re.compile(r"(\d{1,2}):(\d{2})\s*ET\b", re.IGNORECASE)


def is_calendar_event_expired(ev: CalendarEvent, now_utc: datetime) -> bool:
    """Return True when a calendar event's scheduled ET release window has already passed."""
    raw_day = str(getattr(ev, "day", "") or "").strip()[:10]
    try:
        ev_day = date.fromisoformat(raw_day)
    except ValueError:
        return False

    now_et = now_utc.astimezone(TZ_ET)
    today_et = now_et.date()
    if ev_day < today_et:
        return True
    if ev_day > today_et:
        return False

    time_str = str(getattr(ev, "time", "") or "").strip()
    if not time_str:
        return False

    # 1) Explicit ET time range (e.g. half-day '09:30–13:00 ET'): expires 30m after range end
    m_rng = _CAL_TIME_RANGE_ET_RE.search(time_str)
    if m_rng:
        end_h, end_m = int(m_rng.group(3)), int(m_rng.group(4))
        if 0 <= end_h <= 23 and 0 <= end_m <= 59:
            ev_end_utc = datetime(ev_day.year, ev_day.month, ev_day.day, end_h, end_m, tzinfo=TZ_ET).astimezone(timezone.utc)
            return ev_end_utc + timedelta(minutes=30) < now_utc.astimezone(timezone.utc)

    # 2) Explicit ET release timestamp (e.g. '08:30 ET', '14:00 ET', '21:00 ET'): expires after +30m
    m_single = _CAL_TIME_SINGLE_ET_RE.search(time_str)
    if m_single:
        hh, mm = int(m_single.group(1)), int(m_single.group(2))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            ev_utc = datetime(ev_day.year, ev_day.month, ev_day.day, hh, mm, tzinfo=TZ_ET).astimezone(timezone.utc)
            return ev_utc + timedelta(minutes=30) < now_utc.astimezone(timezone.utc)

    # 3) Session-tagged same-day releases (盘前 / 盘中 / 盘后)
    low_t = time_str.lower()
    et_mins = now_et.hour * 60 + now_et.minute
    has_pre = ("盘前" in time_str) or any(tok in low_t for tok in ("bmo", "before market", "pre-market", "premarket"))
    has_post = ("盘后" in time_str) or any(tok in low_t for tok in ("amc", "after market", "after-hours", "afterhours"))
    if has_pre and not has_post:
        return et_mins >= (9 * 60 + 35)
    if has_post and not has_pre:
        return et_mins >= (20 * 60)
    if ("盘中" in time_str) or ("during market" in low_t):
        return et_mins >= (16 * 60 + 30)
    return False


def filter_upcoming_calendar_events(
    events: list[CalendarEvent] | tuple[CalendarEvent, ...] | None,
    now_utc: datetime,
) -> list[CalendarEvent]:
    """Filter out past-date and same-day already-released calendar events."""
    return [ev for ev in (events or []) if not is_calendar_event_expired(ev, now_utc)]


def build_holiday_safe_calendar(
    now_utc: datetime,
    sec_filings: list[SecFilingSignal],
    live_macro_events: list[CalendarEvent] | None = None,
    earnings_events: list[CalendarEvent] | None = None,
) -> list[CalendarEvent]:
    """Build a trading-day-validated calendar with early closes and verified official events."""
    today_et = now_utc.astimezone(TZ_ET).date()
    events: list[CalendarEvent] = []
    seen_days_titles: set[tuple[str, str]] = set()

    def _push(ev: CalendarEvent) -> None:
        key = (ev.day, ev.title)
        if key not in seen_days_titles:
            seen_days_titles.add(key)
            events.append(ev)

    from src.config import (
        format_weekday_cn,
        get_next_us_market_milestone,
        is_us_weekend_closed,
    )

    holiday_name = get_us_holiday_name(today_et)
    reopen_early_day: date | None = None
    if holiday_name:
        reopen_day = _next_valid_trading_day(today_et + timedelta(days=1))
        open_cn = datetime(reopen_day.year, reopen_day.month, reopen_day.day, 9, 30, tzinfo=TZ_ET).astimezone(TZ_CN).strftime("%H:%M UTC+8")
        if reopen_day in EARLY_CLOSE_DATES:
            reopen_early_day = reopen_day
            close_t = get_market_close(reopen_day)
            close_cn = datetime(reopen_day.year, reopen_day.month, reopen_day.day, close_t.hour, close_t.minute, tzinfo=TZ_ET).astimezone(TZ_CN).strftime("%H:%M UTC+8")
            _push(
                CalendarEvent(
                    day=reopen_day.isoformat(),
                    time=f"{open_cn} 开盘 · {close_t.strftime('%H:%M')} ET 提前收市（{close_cn}）",
                    title=f"美股节后半日市恢复开盘（{holiday_name}次日 · 提前收市）",
                    tag="半日市 / 流动性恢复",
                    tone="ochre",
                    desc=f"今日（{today_et.isoformat()}）为 {holiday_name} 全日休市；下一交易日 {reopen_day.isoformat()} 为 NYSE 提前收市日（股票 09:30–{close_t.strftime('%H:%M')} ET，流动性偏薄），盘后研究复核提前至 {close_t.hour}:30 ET。",
                    source_url="https://www.nyse.com/trade/hours-calendars",
                )
            )
        else:
            _push(
                CalendarEvent(
                    day=reopen_day.isoformat(),
                    time=open_cn,
                    title=f"美股节后恢复开盘（{holiday_name}次日交易）",
                    tag="全市场流动性恢复",
                    tone="slate",
                    desc=f"今日（{today_et.isoformat()}）为 {holiday_name} 全日休市；下一合法交易日为 {reopen_day.isoformat()}，注意节后早盘流动性缺口再平衡。",
                    source_url="https://www.nyse.com/trade/hours-calendars",
                )
            )
    elif is_us_weekend_closed(now_utc):
        ms = get_next_us_market_milestone(now_utc)
        reopen_day = _next_valid_trading_day(today_et + timedelta(days=1))
        wd_today = format_weekday_cn(today_et)
        wd_reopen = format_weekday_cn(reopen_day)
        open_cn = datetime(reopen_day.year, reopen_day.month, reopen_day.day, 9, 30, tzinfo=TZ_ET).astimezone(TZ_CN).strftime("%H:%M UTC+8")
        if ms.get("kind") == "night_session_open":
            night_day = reopen_day - timedelta(days=1)
            _push(
                CalendarEvent(
                    day=night_day.isoformat(),
                    time=f"21:00 ET ({ms['cn_short']})",
                    title=f"美股23H夜盘恢复开盘（CME期指 18:00 ET 先行开盘）",
                    tag="周末休市结束",
                    tone="slate",
                    desc=f"当前（{today_et.isoformat()} {wd_today}）为美股周末双休闭市；CME股指期货于 {night_day.isoformat()} 18:00 ET 先行开盘，美股 23/5 夜盘于 21:00 ET 恢复交易，{reopen_day.isoformat()}（{wd_reopen}）09:30 ET（{open_cn}）常规盘开盘。",
                    source_url="https://www.nyse.com/trade/hours-calendars",
                )
            )
        else:
            _push(
                CalendarEvent(
                    day=reopen_day.isoformat(),
                    time=f"04:00 ET 盘前 · 09:30 ET 开盘（{open_cn}）",
                    title=f"美股下周恢复开盘（{wd_reopen}常规交易日）",
                    tag="周末休市结束",
                    tone="slate",
                    desc=f"当前（{today_et.isoformat()} {wd_today}）为美股周末双休闭市；下一合法美股交易日为 {reopen_day.isoformat()}（{wd_reopen}），04:00 ET 盘前开启、09:30 ET（{open_cn}）常规盘开盘。",
                    source_url="https://www.nyse.com/trade/hours-calendars",
                )
            )

    # Upcoming NYSE early-close half-days within the next 5 calendar days.
    for offset in range(0, 6):
        d = today_et + timedelta(days=offset)
        if d in EARLY_CLOSE_DATES and is_us_trading_day(d) and d != reopen_early_day:
            close_t = get_market_close(d)
            open_cn = datetime(d.year, d.month, d.day, 9, 30, tzinfo=TZ_ET).astimezone(TZ_CN).strftime("%H:%M UTC+8")
            _push(
                CalendarEvent(
                    day=d.isoformat(),
                    time=f"09:30–{close_t.strftime('%H:%M')} ET（{open_cn} 开盘）",
                    title="美股提前收市半日市（NYSE 官方交易时间）",
                    tag="半日市窗口",
                    tone="ochre",
                    desc=f"{d.isoformat()} 为 NYSE 提前收市日（股票 {close_t.strftime('%H:%M')} ET 收盘），交投偏薄，盘后研究复核提前至 {close_t.hour}:30 ET。",
                    source_url="https://www.nyse.com/trade/hours-calendars",
                )
            )

    # Verified current-week US macro releases with consensus estimates (when live feed succeeded).
    for live_ev in (live_macro_events or []):
        _push(live_ev)

    # Tracked US equity earnings within the upcoming 7-day window (deduplicated by day & ticker/title).
    seen_earn_day_sym: set[tuple[str, str]] = set()
    for earn_ev in (earnings_events or []):
        m_sym = re.search(r"财报发布[：:]\s*([A-Z]{1,5}(?:\.[A-Z])?)\b", earn_ev.title)
        if m_sym:
            ds_key = (earn_ev.day, m_sym.group(1).upper())
            if ds_key in seen_earn_day_sym:
                continue
            seen_earn_day_sym.add(ds_key)
        _push(earn_ev)

    # Explicitly verified official fixed-calendar macro/policy events (never month-guessed).
    horizon = today_et + timedelta(days=21)
    for ev_day, ev_time, title, tag, tone, desc, url in _VERIFIED_OFFICIAL_EVENTS:
        if today_et <= ev_day <= horizon and is_us_trading_day(ev_day):
            _push(
                CalendarEvent(
                    day=ev_day.isoformat(),
                    time=ev_time,
                    title=title,
                    tag=tag,
                    tone=tone,  # type: ignore[arg-type]
                    desc=desc,
                    source_url=url,
                )
            )

    # Never infer monthly CPI/PCE/NFP releases from calendar heuristics; keep explicit research task when live feed absent.
    check_day = _next_valid_trading_day(today_et + timedelta(days=1))
    if not live_macro_events:
        _push(
            CalendarEvent(
                day=check_day.isoformat(),
                time="待官方日历确认",
                title="宏观发布日程核验（研究待办，非数据公布）",
                tag="日程待核验",
                tone="slate",
                desc="核对 BEA/BLS 官方日历后再设置月度通胀与就业数据提醒；不按月份规律推算发布日。",
                source_url="https://www.bea.gov/news/schedule",
            )
        )

    # Include any near-term SEC filing review checkpoint on the next trading day if fresh.
    if sec_filings:
        latest_sec = sec_filings[0]
        topic_hint = infer_sec_filing_topic(latest_sec)
        form_fallback = _SEC_FORM_LABELS.get(latest_sec.form.upper(), "常规披露")
        topic_str = topic_hint or (f"Items: {latest_sec.items}" if latest_sec.items else form_fallback)
        excerpt_hint = f" 要点：{latest_sec.excerpt[:120]}" if latest_sec.excerpt else ""
        _push(
            CalendarEvent(
                day=check_day.isoformat(),
                time="开盘前后（研究待办）",
                title=f"SEC 披露跟踪：{latest_sec.sym} {latest_sec.form}（{latest_sec.filing_date}）",
                tag="SEC 一手公告核验",
                tone="sage",
                desc=f"最近抓取到 {latest_sec.company} ({latest_sec.sym}) 提交 {latest_sec.form}（{topic_str}），开盘前后跟踪机构解读与量价承接。{excerpt_hint}",
                source_url=latest_sec.url,
            )
        )

    events = filter_upcoming_calendar_events(events, now_utc)
    events.sort(key=lambda e: (e.day, e.time))
    return events


_PRIMARY_SIGNAL_CACHE: dict[str, Any] = {}
_PRIMARY_CACHE_MAX_AGE_SEC = 6 * 3600
_PRIMARY_SLOW_DATA_TTL_SEC = 2 * 3600
_PRIMARY_CLOSED_SEC_TTL_SEC = 2 * 3600
_PRIMARY_ROUTINE_SEC_TTL_SEC = 45 * 60


def reset_primary_signal_cache() -> None:
    """Clear in-memory L1 primary signals cache (used by unit tests)."""
    _PRIMARY_SIGNAL_CACHE.clear()


async def fetch_primary_signals(
    *,
    market: MarketSnapshot,
    now_utc: datetime | None = None,
    timeout_sec: float = 12.0,
    fast_event_mode: bool = False,
) -> PrimarySignals:
    """Fetch L1 SEC EDGAR filings + FRED CSV metrics, compute 5-dim macro cards, and build calendar."""
    ts_now = now_utc or datetime.now(timezone.utc)
    if ts_now.tzinfo is None:
        ts_now = ts_now.replace(tzinfo=timezone.utc)

    today_et = ts_now.astimezone(TZ_ET).date()
    cutoff_date = today_et - timedelta(days=45)
    sem = asyncio.Semaphore(4)
    limits = httpx.Limits(max_connections=24, max_keepalive_connections=12)
    req_budget = min(timeout_sec, 8.5)
    tracked_filing_ciks = {**SEC_TRACKED_CIKS, **_SEC_EXTRA_FILING_CIKS}
    tracked_equity_syms = _collect_tracked_equity_symbols(market)

    cache_ts = _PRIMARY_SIGNAL_CACHE.get("fetched_at_utc")
    cache_age_sec = (
        (ts_now - cache_ts).total_seconds()
        if isinstance(cache_ts, datetime)
        else float("inf")
    )
    sec_cache_ts = _PRIMARY_SIGNAL_CACHE.get("sec_fetched_at_utc") or cache_ts
    sec_cache_age_sec = (
        (ts_now - sec_cache_ts).total_seconds()
        if isinstance(sec_cache_ts, datetime)
        else float("inf")
    )
    cache_same_day = _PRIMARY_SIGNAL_CACHE.get("today_et") == today_et and cache_age_sec >= 0
    cache_warm = cache_same_day and cache_age_sec <= _PRIMARY_CACHE_MAX_AGE_SEC
    cached_tracked_syms = _PRIMARY_SIGNAL_CACHE.get("tracked_equity_syms")
    slow_data_warm = (
        cache_same_day
        and cache_age_sec <= _PRIMARY_SLOW_DATA_TTL_SEC
        and isinstance(cached_tracked_syms, set)
        and tracked_equity_syms.issubset(cached_tracked_syms)
    )
    closed_market_sec_warm = (
        cache_same_day
        and 0 <= sec_cache_age_sec <= _PRIMARY_CLOSED_SEC_TTL_SEC
        and is_us_equity_and_futures_closed(ts_now)
    )
    routine_sec_warm = (
        cache_same_day
        and 0 <= sec_cache_age_sec <= _PRIMARY_ROUTINE_SEC_TTL_SEC
        and isinstance(cached_tracked_syms, set)
        and tracked_equity_syms.issubset(cached_tracked_syms)
        and bool(_PRIMARY_SIGNAL_CACHE.get("sec_filings") is not None)
    )

    if (fast_event_mode and cache_warm) or (not fast_event_mode and slow_data_warm and (closed_market_sec_warm or routine_sec_warm)):
        sec_filings = list(_PRIMARY_SIGNAL_CACHE.get("sec_filings") or [])
        edgar_stream = list(_PRIMARY_SIGNAL_CACHE.get("edgar_stream") or [])
        fred_metrics = dict(_PRIMARY_SIGNAL_CACHE.get("fred_metrics") or {})
        fred_history = dict(_PRIMARY_SIGNAL_CACHE.get("fred_history") or {})
        live_macro_events = list(_PRIMARY_SIGNAL_CACHE.get("live_macro_events") or [])
        upcoming_earnings = list(_PRIMARY_SIGNAL_CACHE.get("upcoming_earnings") or [])
        sec_fundamentals = dict(_PRIMARY_SIGNAL_CACHE.get("sec_fundamentals") or {})
    elif fast_event_mode:
        # Cold fast-event path: skip slow 17-CIK SEC & FRED round trips; fetch only live calendar + disk-cached XBRL.
        sec_filings = []
        edgar_stream = []
        fred_metrics = {}
        fred_history = {}
        sec_fundamentals = {}
        cpath = load_settings().data_dir / "sec_fundamentals_cache.json"
        if cpath.exists():
            try:
                raw_cache = json.loads(cpath.read_text(encoding="utf-8"))
                items = raw_cache.get("items") if isinstance(raw_cache, dict) else None
                if isinstance(items, dict):
                    for sym, entry in items.items():
                        if isinstance(entry, dict) and isinstance(entry.get("data"), dict):
                            sec_fundamentals[sym] = entry["data"]
            except Exception:
                pass
        async with httpx.AsyncClient(
            timeout=_http_timeout(min(timeout_sec, 6.0)),
            limits=limits,
            follow_redirects=True,
        ) as client:
            cal_task = asyncio.create_task(_fetch_live_usd_macro_calendar(client, today_et))
            earn_task = asyncio.create_task(
                _fetch_upcoming_tracked_earnings(None, today_et, tracked_equity_syms)
            )
            try:
                live_macro_events = await asyncio.wait_for(cal_task, timeout=5.0)
            except Exception:
                live_macro_events = []
            try:
                nasdaq_earnings = await asyncio.wait_for(earn_task, timeout=3.5)
            except Exception:
                nasdaq_earnings = []
            yahoo_earnings = _build_yahoo_fallback_earnings_events(market, today_et)
            upcoming_earnings = _merge_earnings_events(nasdaq_earnings, yahoo_earnings)
    else:
        async with httpx.AsyncClient(
            timeout=_http_timeout(timeout_sec),
            limits=limits,
            follow_redirects=True,
        ) as client:
            sec_tasks = [
                _fetch_cik_submissions(client, sem, sym, cik, cutoff_date, req_timeout_sec=req_budget)
                for sym, cik in tracked_filing_ciks.items()
            ]
            atom_task = asyncio.create_task(_fetch_edgar_current_atom(client))
            if slow_data_warm:
                fred_metrics = dict(_PRIMARY_SIGNAL_CACHE.get("fred_metrics") or {})
                fred_history = dict(_PRIMARY_SIGNAL_CACHE.get("fred_history") or {})
                live_macro_events = list(_PRIMARY_SIGNAL_CACHE.get("live_macro_events") or [])
                upcoming_earnings = list(_PRIMARY_SIGNAL_CACHE.get("upcoming_earnings") or [])
                sec_fundamentals = dict(_PRIMARY_SIGNAL_CACHE.get("sec_fundamentals") or {})
                sec_batches = await asyncio.gather(*sec_tasks)
                try:
                    edgar_stream = await asyncio.wait_for(atom_task, timeout=10.0)
                except asyncio.TimeoutError:
                    logger.debug("SEC current Atom stream timed out; continuing with CIK filings")
                    edgar_stream = []
            else:
                fred_task = asyncio.create_task(_fetch_fred_metrics_with_history(client, as_of_date=today_et))
                cal_task = asyncio.create_task(_fetch_live_usd_macro_calendar(client, today_et))
                earn_task = asyncio.create_task(
                    _fetch_upcoming_tracked_earnings(None, today_et, tracked_equity_syms)
                )
                xbrl_task = asyncio.create_task(
                    fetch_sec_quality_fundamentals(
                        client,
                        sem,
                        as_of_date=today_et,
                        req_timeout_sec=req_budget,
                    )
                )
                sec_batches = await asyncio.gather(*sec_tasks)
                try:
                    edgar_stream = await asyncio.wait_for(atom_task, timeout=10.0)
                except asyncio.TimeoutError:
                    logger.debug("SEC current Atom stream timed out; continuing with CIK filings")
                    edgar_stream = []
                try:
                    fred_metrics, fred_history = await asyncio.wait_for(fred_task, timeout=10.0)
                except asyncio.TimeoutError:
                    logger.debug("FRED metrics timed out; falling back to market proxies")
                    fred_metrics = {}
                    fred_history = {}
                try:
                    live_macro_events = await asyncio.wait_for(cal_task, timeout=7.0)
                except asyncio.TimeoutError:
                    logger.debug("Live macro calendar timed out; falling back to static verified schedule")
                    live_macro_events = []
                try:
                    nasdaq_earnings = await asyncio.wait_for(earn_task, timeout=3.5)
                except Exception:
                    logger.debug("Upcoming tracked earnings calendar timed out; falling back to Yahoo SSR earnings")
                    nasdaq_earnings = []
                yahoo_earnings = _build_yahoo_fallback_earnings_events(market, today_et)
                upcoming_earnings = _merge_earnings_events(nasdaq_earnings, yahoo_earnings)
                try:
                    sec_fundamentals = await asyncio.wait_for(xbrl_task, timeout=12.0)
                except asyncio.TimeoutError:
                    logger.debug("SEC XBRL fundamentals timed out; continuing without L1 quality metrics")
                    sec_fundamentals = {}

        sec_filings = sorted(
            [f for batch in sec_batches for f in batch],
            key=lambda f: f.filing_date,
            reverse=True,
        )
        preserved_ts = cache_ts if (slow_data_warm and isinstance(cache_ts, datetime)) else ts_now
        _PRIMARY_SIGNAL_CACHE.clear()
        _PRIMARY_SIGNAL_CACHE.update(
            {
                "fetched_at_utc": preserved_ts,
                "sec_fetched_at_utc": ts_now,
                "today_et": today_et,
                "tracked_equity_syms": set(tracked_equity_syms),
                "sec_filings": list(sec_filings),
                "edgar_stream": list(edgar_stream),
                "fred_metrics": dict(fred_metrics),
                "fred_history": dict(fred_history),
                "live_macro_events": list(live_macro_events),
                "upcoming_earnings": list(upcoming_earnings),
                "sec_fundamentals": dict(sec_fundamentals),
            }
        )

    macro_proxies = build_macro_proxies(market, ts_now, fred_metrics=fred_metrics)
    calendar_events = build_holiday_safe_calendar(
        ts_now,
        sec_filings,
        live_macro_events=live_macro_events,
        earnings_events=upcoming_earnings,
    )

    apac_eu_summary: dict[str, dict[str, Any]] = {}
    for sym in (
        "^KS11", "^N225", "^TWII", "^HSI", "000001.SS",
        "2330.TW", "000660.KS", "005930.KS",
        "^GDAXI", "^STOXX50E", "ASML.AS", "ASML",
    ):
        q = market.get_quote(sym)
        if q:
            apac_eu_summary[sym] = {
                "name": q.name,
                "price": q.price,
                "chg": q.chg,
                "r5": q.r5,
                "r20": q.r20,
                "tsUtc": q.tsUtc,
            }

    return PrimarySignals(
        fetched_at_utc=ts_now,
        sec_filings=sec_filings,
        edgar_stream=edgar_stream,
        macro_proxies=macro_proxies,
        calendar_events=calendar_events,
        apac_eu_summary=apac_eu_summary,
        fred_metrics=fred_metrics,
        fred_history=fred_history,
        sec_fundamentals=sec_fundamentals,
    )
