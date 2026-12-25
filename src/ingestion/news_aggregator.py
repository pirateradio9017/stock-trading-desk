"""Multi-wire financial news aggregation, event clustering deduplication, and Chinese breaking feed."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse, urlunparse

import feedparser
import httpx
from bs4 import BeautifulSoup

from src.config import FEED_SOURCES, FeedSpec, HTTP_USER_AGENT, TZ_CN, format_cn_timestamp

from src.models.schemas import NewsItem, NewsResponse

logger = logging.getLogger(__name__)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")
_STRIP_SUFFIX_RE = re.compile(
    r"\s*[-–—|]\s*(华尔街见闻|Google\s*新闻|CNBC|MarketWatch|Investing\.com|Seeking Alpha|Nasdaq|Reuters|Bloomberg).*$",
    re.IGNORECASE,
)
_PUNCT_RE = re.compile(r"[^\w\u4e00-\u9fff]+")
_UNKNOWN_PUB_DATE = "发布时间未提供"
_EARLIEST_UTC = datetime.min.replace(tzinfo=timezone.utc)
_RESEARCH_MAX_AGE = timedelta(hours=48)
_REPRINT_RE = re.compile(r"^[【\[]?(?:旧闻重刊|旧闻重发|旧稿重刊|from the archives?)(?:[】\]:：\s]|$)", re.IGNORECASE)
_RECAP_DATE_RE = re.compile(
    r"^[【\[]?(?:回顾|复盘|重温|recap of|looking back at|revisiting)\s*[】\]:：]?\s*"
    r"(?:(?P<iso>\d{4}-\d{2}-\d{2})(?!\d)|(?:(?P<year>\d{4})年)?(?P<month>\d{1,2})月(?P<day>\d{1,2})日)",
    re.IGNORECASE,
)

def _compile_kw_regex(keywords: tuple[str, ...]) -> re.Pattern[str]:
    parts: list[str] = []
    for kw in keywords:
        esc = re.escape(kw)
        if kw.isascii():
            parts.append(rf"(?<![a-z0-9]){esc}(?![a-z0-9])")
        else:
            parts.append(esc)
    return re.compile("|".join(parts), re.IGNORECASE)


_KW_MATCH_CACHE: dict[tuple[str, bool], re.Pattern[str]] = {}


def keyword_matches_text(text: str, keyword: str, *, case_sensitive: bool = False) -> bool:
    """Match a keyword/alias with strict ASCII word boundaries to prevent substring collisions."""
    kw = (keyword or "").strip()
    if not text or not kw:
        return False
    if not kw.isascii():
        return kw in text if case_sensitive else kw.lower() in text.lower()
    cache_key = (kw if case_sensitive else kw.lower(), case_sensitive)
    pat = _KW_MATCH_CACHE.get(cache_key)
    if pat is None:
        flags = 0 if case_sensitive else re.IGNORECASE
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(kw)}(?![A-Za-z0-9])", flags)
        _KW_MATCH_CACHE[cache_key] = pat
    return bool(pat.search(text))


_TAG_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("加密联动", ("比特币", "bitcoin", "btc", "以太坊", "加密", "crypto", "coinbase", "mstr")),
    ("AI与算力", (
        "英伟达", "nvidia", "nvda", "博通", "avgo", "amd", "美光", "micron", "西部数据", "wdc", "希捷", "stx",
        "迈威尔", "marvell", "mrvl", "arista", "anet", "芯片", "半导体", "算力", "gpu", "asic",
        "量子计算", "量子概念", "后量子", "pqc", "ionq", "rigetti", "rgti", "d-wave", "qbts", "qubt", "arqit", "sealsq",
        "网络安全", "网安", "零信任", "crowdstrike", "crwd", "派拓", "palo alto", "panw", "cloudflare", "zscaler", "fortinet", "ftnt", "sentinelone",
        "ai", "openai", "anthropic", "c3.ai", "snowflake", "salesforce", "palantir", "netskope", "甲骨文", "oracle",
        "台积电", "tsm", "tsmc", "2330", "asml", "光模块", "lumentum", "coherent",
        "hbm", "dram", "nand", "存储芯片", "海力士", "sk海力士", "三星电子", "晶圆", "光刻机", "cowos",
    )),
    ("能源大宗", ("原油", "布伦特", "wti", "opec", "eia", "炼油", "裂解价差", "霍尔木兹", "天然气", "黄金", "金矿", "gdx", "白银", "铜矿", "铜价", "稀土", "大宗商品")),
    ("电力基建", ("电力", "核电", "小型模块化", "铀矿", "电网", "变压器", "数据中心", "vistra", "vst", "vernova", "gev", "constellation", "ceg", "oklo", "nuscale", "cameco", "iren", "nebius", "coreweave", "vertiv", "公用事业", "燃气轮机", "变电")),
    ("宏观利率", (
        "美联储", "fed", "fomc", "鲍威尔", "欧央行", "ecb", "日央行", "boj", "植田", "降息", "加息", "点阵图", "美联储纪要",
        "通胀", "通胀预期", "cpi", "核心cpi", "pce", "核心pce", "ppi", "核心ppi",
        "非农", "非农就业", "adp", "初请失业金", "失业率", "jolts", "私营部门就业", "制造业就业", "劳动力参与率", "劳动参与率",
        "平均每小时工资", "平均时薪", "时薪", "薪资", "ism", "pmi", "gdp", "零售销售", "耐用品订单",
        "密歇根", "消费者信心", "消费者预期", "消费者现况", "成屋销售", "新屋销售", "新屋开工",
        "美债", "国债收益率", "收益率", "日元", "美元指数", "按揭利率", "房贷利率",
    )),
    ("并购监管", ("sec", "8-k", "425", "反垄断", "关税", "制裁", "出口管制", "出口禁令", "商务部", "参议院", "众议院", "美国国会", "国会听证", "国会山", "质询", "禁令", "镓", "锗", "锑", "301调查", "并购", "收购", "换股", "摊薄", "裁决", "听证会", "商业航天", "rocket lab", "rklb", "asts")),
    ("全市场宏观", (
        "日经", "东证", "kospi", "韩股", "韩国股市", "韩国央行", "韩元", "台股", "台湾加权",
        "欧股", "欧洲股市", "欧元区", "德国dax", "法国cac", "英国富时", "英国央行",
        "港股", "恒生科技", "恒生", "恒指", "亚太股市", "亚太", "新兴市场",
        "标普期货", "标普500指数期货", "纳指期货", "纳斯达克期货", "纳斯达克100指数期货", "道指期货", "美股期货",
    )),
)
_COMPILED_TAG_RULES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (tag, _compile_kw_regex(kws)) for tag, kws in _TAG_RULES
)
ALL_NEWS_TAGS: frozenset[str] = frozenset({tag for tag, _ in _TAG_RULES} | {"美股快讯"})
# Canonical US-material tags shared with scheduler quiet-skip wake filter (must stay a strict subset of ALL_NEWS_TAGS).
US_MATERIAL_WAKE_TAGS: frozenset[str] = frozenset(
    {"宏观利率", "AI与算力", "电力基建", "能源大宗", "并购监管", "全市场宏观"}
)
_BOILERPLATE_TITLE_RE = re.compile(
    r"(^提醒[：:]\s*日内请重点关注|^华尔街见闻早餐|"
    r"^[【\[]?(?:早间|午间|晚间|盘前|盘后|隔夜)?(?:要闻|财经|市场)?(?:汇总|早报|晚报|速览)[】\]]?$|"
    r"^(?:北京|上海|深圳|广州|杭州|成都|重庆|江苏|浙江|广东|四川|工信部|国家发改委|证监会)[：:]|"
    r"^工信部(?:NVDB)?|^国家(?:外汇管理局|计算机病毒|算力互联互通)|^商务部[：:].*吸收外资|"
    r"^\*ST|^ST[A-Za-z\u4e00-\u9fff]|重整计划获法院裁定|港股IPO获中国证监会备案|境外发行上市及境内未上市股份|"
    r"马来西亚总理|日本新政党|解散国会|音乐(?:生成大)?模型|短剧.*配乐|豆包工作|"
    r"阿里云|华为昇腾|印发.*行动计划|商业遥感|太空算力|印度\d+年期国债|"
    r"网络视听.*版权|行业自律公约|"
    r"沪指|深成指|创业板指|北证50|两市成交额|A股三大股指|板块午后|涨停潮|"
    r"高考|作弊|相亲|婚恋|景区|赏秋|旅游客流|票房|春晚|明星|综艺|足球|篮球|奥运|世界杯|羽毛球|"
    r"象鼻|夹爪|宠物|气象台|天气预报|地震台网|台风预警|客服回应)",
    re.IGNORECASE,
)


@dataclass
class RawWireItem:
    """Normalized headline & context record prior to Chinese-feed filtering."""

    event_id: str
    title: str
    summary: str
    tag: str
    source: str
    tier: str
    lang: str
    pub_dt_utc: datetime | None
    pub_date_cn: str
    link: str
    score: int = 0
    importance: int = 1


@dataclass
class AggregatedNews:
    """Public Chinese feed, clustered wires, and separate recent research leads."""

    fetched_at_utc: datetime
    response: NewsResponse
    raw_items: list[RawWireItem] = field(default_factory=list)
    feed_status: dict[str, int] = field(default_factory=dict)
    research_items: list[RawWireItem] = field(default_factory=list)


def _strip_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    text = BeautifulSoup(raw_html, "lxml").get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def _clean_url(url: str) -> str:
    s = (url or "").strip()
    if not s:
        return ""
    parsed = urlparse(s)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    return urlunparse(parsed._replace(fragment=""))


def is_predominantly_chinese(text: str) -> bool:
    """Verify title meets >= 4 CJK chars and >= 30% CJK ratio."""
    cjk_count = len(_CJK_RE.findall(text))
    ascii_count = len(_ASCII_ALPHA_RE.findall(text))
    total = cjk_count + ascii_count
    return cjk_count >= 4 and total > 0 and (cjk_count / total) >= 0.30


def _classify_tag(text: str) -> str:
    for tag, pattern in _COMPILED_TAG_RULES:
        if pattern.search(text or ""):
            return tag
    return "美股快讯"


def _classify_wire_tag(title: str, summary: str = "") -> str:
    """Classify primarily from the headline so secondary summary mentions don't hijack the topic."""
    tag = _classify_tag(title)
    if tag != "美股快讯" or not summary:
        return tag
    return _classify_tag(f"{title} {summary}")


def _parse_dt_utc(raw_dt: Any, now_utc: datetime) -> datetime | None:
    """Accept a publication timestamp with an explicit time zone or Unix seconds."""
    parsed = None
    if isinstance(raw_dt, str) and re.fullmatch(r"[0-9]{10}", raw_dt.strip()):
        raw_dt = int(raw_dt)
    if isinstance(raw_dt, (int, float)) and 1_000_000_000 < raw_dt < 10_000_000_000:
        parsed = datetime.fromtimestamp(int(raw_dt), tz=timezone.utc)
    if isinstance(raw_dt, str) and raw_dt.strip():
        s = raw_dt.strip()
        try:
            parsed = parsedate_to_datetime(s)
        except (TypeError, ValueError):
            try:
                parsed = datetime.fromisoformat(s.replace("Z", "+00:00"))
            except ValueError:
                return None
    if parsed is None or parsed.utcoffset() is None or parsed > now_utc + timedelta(seconds=30):
        return None
    parsed_utc = parsed.astimezone(timezone.utc)
    return min(parsed_utc, now_utc)


def _format_pubdate_cn(dt_utc: datetime | None) -> str:
    if dt_utc is None:
        return _UNKNOWN_PUB_DATE
    return dt_utc.astimezone(TZ_CN).strftime("%Y-%m-%d %H:%M UTC+8")


def _normalize_title_for_cluster(title: str) -> str:
    cleaned = _STRIP_SUFFIX_RE.sub("", title or "").strip().lower()
    return _PUNCT_RE.sub("", cleaned)


def _shingles(norm_text: str) -> set[str]:
    if len(norm_text) <= 2:
        return {norm_text} if norm_text else set()
    return {norm_text[i : i + 2] for i in range(len(norm_text) - 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _split_wscn_title_and_summary(raw_title: str, raw_content: str) -> tuple[str, str]:
    """Handle WSCN live items where `title` is often empty and text sits in `content_text`."""
    t = _strip_html(raw_title)
    c = _strip_html(raw_content)

    # Strip leading 【...】 prefix duplication cleanly while preserving headline readability.
    if t and len(t) >= 6:
        summary = c if (c and len(c) >= 4) else f"{t}（华尔街见闻实时快讯）"
        return t[:110], summary[:260]

    if not c:
        return "", ""

    # Derive crisp title from first sentence or clause, keeping >= 4 chars.
    parts = re.split(r"[。！？\n]", c, maxsplit=1)
    first_clause = parts[0].strip()
    if len(first_clause) < 8:
        first_clause = c[:64].strip()
    title = first_clause[:80]
    summary = c[:260] if len(c) >= 6 else f"{title}（市场实时快讯）"
    return title, summary


def _parse_wscn_payload(spec: FeedSpec, payload: dict[str, Any], now_utc: datetime) -> list[RawWireItem]:
    items = ((payload.get("data") or {}).get("items")) or []
    out: list[RawWireItem] = []
    for entry in items:
        title, summary = _split_wscn_title_and_summary(
            str(entry.get("title") or ""),
            str(entry.get("content_text") or entry.get("content") or ""),
        )
        link = _clean_url(str(entry.get("uri") or entry.get("global_more_uri") or ""))
        if not title or not link:
            continue
        dt_utc = _parse_dt_utc(entry.get("display_time"), now_utc)
        tag = _classify_wire_tag(title, summary)
        raw_imp = entry.get("score")
        try:
            importance = max(1, min(3, int(raw_imp))) if raw_imp is not None else 1
        except (TypeError, ValueError):
            importance = 1
        out.append(
            RawWireItem(
                event_id="",
                title=title,
                summary=summary,
                tag=tag,
                source="华尔街见闻",
                tier=spec.tier,
                lang="zh",
                pub_dt_utc=dt_utc,
                pub_date_cn=_format_pubdate_cn(dt_utc),
                link=link,
                score=100 + (importance - 1) * 15,
                importance=importance,
            )
        )
    return out


def _parse_rss_payload(spec: FeedSpec, xml_text: str, now_utc: datetime) -> list[RawWireItem]:
    parsed = feedparser.parse(xml_text)
    out: list[RawWireItem] = []
    is_zh = spec.tier.endswith("_ZH")
    for entry in parsed.entries[:35]:
        raw_title = _strip_html(str(getattr(entry, "title", "") or ""))
        title = _STRIP_SUFFIX_RE.sub("", raw_title).strip()
        raw_summary = _strip_html(
            str(getattr(entry, "summary", "") or getattr(entry, "description", "") or "")
        )
        link = _clean_url(str(getattr(entry, "link", "") or ""))
        if not title or not link:
            continue

        dt_utc = _parse_dt_utc(getattr(entry, "published", None), now_utc)
        if is_zh:
            summary = raw_summary[:240] if len(raw_summary) >= 6 else f"{title}（来源：{spec.name}）"
            score = 80
        else:
            summary = raw_summary[:240] if raw_summary else title
            score = 60

        out.append(
            RawWireItem(
                event_id="",
                title=title[:130],
                summary=summary,
                tag=_classify_wire_tag(title, summary),
                source=spec.name,
                tier=spec.tier,
                lang="zh" if is_zh else "en",
                pub_dt_utc=dt_utc,
                pub_date_cn=_format_pubdate_cn(dt_utc),
                link=link,
                score=score,
            )
        )
    return out


def _parse_finviz_html(spec: FeedSpec, html_text: str) -> list[RawWireItem]:
    soup = BeautifulSoup(html_text, "lxml")
    out: list[RawWireItem] = []
    seen_links: set[str] = set()
    for a in soup.select("a.nn-tab-link, table.styled-table-new a"):
        href = str(a.get("href") or "").strip()
        if href.startswith("/"):
            href = f"https://finviz.com{href}"
        link = _clean_url(href)
        title = _strip_html(a.get_text(" ", strip=True))
        if not link or not title or len(title) < 12 or link in seen_links:
            continue
        seen_links.add(link)
        out.append(
            RawWireItem(
                event_id="",
                title=title[:130],
                summary=title[:220],
                tag=_classify_tag(title),
                source=spec.name,
                tier=spec.tier,
                lang="en",
                pub_dt_utc=None,
                pub_date_cn=_UNKNOWN_PUB_DATE,
                link=link,
                score=45,
            )
        )
        if len(out) >= 25:
            break
    return out


_STAT_RELEASE_RE = re.compile(r"(?:预期|前值)\s*[-+]?\d|(?:\d年通胀预期|平均每小时工资|消费者(?:信心|预期|现况)|非农就业|失业率|私营部门就业|制造业就业)")
_STAT_DISTINCT_TOKENS = (
    "1年", "5年", "一年", "五年", "同比", "环比", "初值", "终值", "修正值",
    "信心", "预期指数", "现况", "私营", "制造业", "非农", "失业率", "参与率", "工时",
)


def _is_macro_stat_release(title: str) -> bool:
    return bool(_STAT_RELEASE_RE.search(title or ""))


def _stat_sub_signature(title: str) -> tuple[str, ...]:
    t = title or ""
    return tuple(tok for tok in _STAT_DISTINCT_TOKENS if tok in t)


_EIA_BURST_RE = re.compile(
    r"(?:美国.*)?EIA(?:\s*(?:原油|汽油|精炼油|俄克拉荷马|库欣|精炼厂|战略石油|每周|当周|天然气|库存|产量|进口|出口))",
    re.IGNORECASE,
)
_API_BURST_RE = re.compile(
    r"(?:美国.*)?API(?:\s*(?:原油|汽油|精炼油|库欣|库存))",
    re.IGNORECASE,
)
_GENERIC_AGENCY_BURST_PREFIXES: tuple[str, ...] = (
    "费城联储",
    "纽约联储",
    "标普全球",
    "红皮书",
    "MBA",
    "CFTC",
    "贝克休斯",
)
_EIA_API_PREFIX_STRIP_RE = re.compile(
    r"^美国(?:至\d+月\d+日当周|当周|每周)?\s*(?:EIA|API)\s*",
    re.IGNORECASE,
)


def _same_minute_macro_agency(title: str) -> tuple[str, int] | None:
    """Return (agency_key, min_group_size_to_fold) if headline belongs to a bursty macro release family."""
    t = (title or "").strip()
    if not t:
        return None
    if _EIA_BURST_RE.search(t):
        return "EIA", 2
    if _API_BURST_RE.search(t):
        return "API", 2
    for agency in _GENERIC_AGENCY_BURST_PREFIXES:
        if agency in t:
            return agency, 4
    return None


def _macro_burst_primary_rank(item: RawWireItem, agency: str) -> tuple[int, int, int]:
    """Lower rank tuple means higher priority to act as the representative folded headline."""
    t = item.title or ""
    if agency in ("EIA", "API"):
        if "原油库存" in t and not any(k in t for k in ("库欣", "俄克拉荷马", "战略石油", "SPR")):
            prio = 0
        elif "汽油库存" in t or "精炼油库存" in t:
            prio = 1
        elif "库欣" in t or "俄克拉荷马" in t:
            prio = 2
        else:
            prio = 3
    else:
        prio = 0 if ("指数" in t or "总" in t or "主" in t) else 1
    return (prio, -int(item.importance), -int(item.score))


def _compact_burst_subclause(title: str, agency: str) -> str:
    s = (title or "").strip()
    if agency in ("EIA", "API"):
        s = _EIA_API_PREFIX_STRIP_RE.sub("", s).strip()
    # Keep concise figure clause before verbose expectations if long
    parts = re.split(r"[，,；;]", s, maxsplit=1)
    head = parts[0].strip() if parts else s
    return _truncate_text(head or s, 32)


def _fold_same_minute_macro_bursts(items: list[RawWireItem]) -> list[RawWireItem]:
    """Fold same-minute multi-line macro agency releases (e.g. EIA weekly inventory burst) into 1 primary wire."""
    if len(items) < 2:
        return items

    buckets: dict[tuple[str, str, str], tuple[int, list[int]]] = {}
    for idx, item in enumerate(items):
        if item.pub_dt_utc is None:
            continue
        agency_info = _same_minute_macro_agency(item.title)
        if agency_info is None:
            continue
        agency, min_size = agency_info
        minute_key = item.pub_dt_utc.strftime("%Y-%m-%d %H:%M")
        bkey = (minute_key, item.source, agency)
        if bkey not in buckets:
            buckets[bkey] = (min_size, [idx])
        else:
            buckets[bkey][1].append(idx)

    replaced_by_idx: dict[int, RawWireItem] = {}
    dropped_indices: set[int] = set()
    for (_, _, agency), (min_size, idxs) in buckets.items():
        if len(idxs) < min_size:
            continue
        group = [items[i] for i in idxs]
        primary = min(group, key=lambda it: _macro_burst_primary_rank(it, agency))
        primary_idx = next(i for i in idxs if items[i] is primary)
        siblings = [it for it in group if it is not primary]
        sub_clauses = [_compact_burst_subclause(it.title, agency) for it in siblings]
        sub_clauses = [c for c in sub_clauses if c]
        summary_base = (primary.summary or primary.title).strip().rstrip("。")
        if sub_clauses:
            folded_note = f"同分折叠共{len(group)}条{agency}分项：{'；'.join(sub_clauses[:4])}"
            merged_summary = _truncate_text(f"{summary_base}。{folded_note}", 250)
        else:
            merged_summary = _truncate_text(summary_base, 250)
        max_imp = max(it.importance for it in group)
        max_score = max(it.score for it in group)
        replaced_by_idx[primary_idx] = replace(
            primary,
            summary=merged_summary,
            importance=max_imp,
            score=max_score,
        )
        for i in idxs:
            if i != primary_idx:
                dropped_indices.add(i)

    if not dropped_indices:
        return items
    out: list[RawWireItem] = []
    for idx, item in enumerate(items):
        if idx in dropped_indices:
            continue
        out.append(replaced_by_idx.get(idx, item))
    return out


def deduplicate_wire_items(items: list[RawWireItem]) -> list[RawWireItem]:
    """Cluster near-duplicate stories across wires and assign deterministic `event_id`."""
    # Prefer dated Chinese wires, then higher importance/stronger source and later publication.
    ranked = sorted(
        items,
        key=lambda x: (x.lang == "zh", x.pub_dt_utc is not None, x.score, x.pub_dt_utc or _EARLIEST_UTC),
        reverse=True,
    )

    clusters: list[tuple[str, set[str], RawWireItem, bool, tuple[str, ...]]] = []
    seen_ids: set[str] = set()

    for item in ranked:
        norm = _normalize_title_for_cluster(item.title)
        if not norm:
            continue
        sh = _shingles(norm)
        is_stat = _is_macro_stat_release(item.title)
        stat_sig = _stat_sub_signature(item.title) if is_stat else ()

        matched = False
        for _, rep_sh, _, rep_is_stat, rep_sig in clusters:
            if is_stat and rep_is_stat:
                if stat_sig != rep_sig:
                    continue
                if _jaccard(sh, rep_sh) >= 0.85:
                    matched = True
                    break
            elif _jaccard(sh, rep_sh) >= 0.55:
                matched = True
                break
        if matched:
            continue

        base_hash = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]
        event_id = base_hash
        suffix = 1
        while event_id in seen_ids:
            event_id = f"{base_hash[:10]}{suffix:02x}"
            suffix += 1
        seen_ids.add(event_id)

        clusters.append((norm, sh, replace(item, event_id=event_id), is_stat, stat_sig))

    deduped = [entry[2] for entry in clusters]
    deduped = _fold_same_minute_macro_bursts(deduped)
    deduped.sort(key=lambda x: x.pub_dt_utc or _EARLIEST_UTC, reverse=True)
    return deduped


def _is_explicit_old_recap(title: str, publication_day: date) -> bool:
    if _REPRINT_RE.match(title):
        return True
    matched = _RECAP_DATE_RE.match(title)
    if not matched:
        return False
    try:
        if iso_day := matched["iso"]:
            event_day = date.fromisoformat(iso_day)
        else:
            month = int(matched["month"])
            year = int(matched["year"]) if matched["year"] else publication_day.year
            if not matched["year"] and publication_day.month == 1 and month == 12:
                year -= 1
            elif not matched["year"] and publication_day.month == 12 and month == 1:
                year += 1
            event_day = date(year, month, int(matched["day"]))
    except ValueError:
        return False
    return publication_day - event_day >= timedelta(days=2)


def _truncate_text(text: str, max_len: int) -> str:
    s = (text or "").strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 1].rstrip("，,、；;：: ") + "…"


_US_RELEVANCE_RE = _compile_kw_regex(
    (
        "美股", "纳指", "标普", "道指", "华尔街", "美股期货", "纳指期货", "标普期货", "盘后", "盘前",
        "美联储", "联储", "fed", "fomc", "鲍威尔", "欧央行", "ecb", "日央行", "boj", "植田",
        "东京", "美债", "美元", "日元", "黄金", "白银", "原油", "布伦特", "wti", "opec", "eia",
        "英伟达", "nvidia", "nvda", "苹果", "微软", "谷歌", "亚马逊", "meta", "特斯拉", "甲骨文", "oracle",
        "博通", "avgo", "amd", "美光", "micron", "迈威尔", "marvell", "mrvl", "arista",
        "snowflake", "salesforce", "c3.ai", "palantir", "netskope", "crowdstrike",
        "vistra", "vernova", "constellation", "nebius", "coreweave", "lumentum",
        "台积电", "tsm", "tsmc", "asml", "海力士", "三星电子",
        "kospi", "日经", "台股", "恒生科技", "欧股", "洛克希德", "lmt", "雷神", "光模块",
        "半导体", "芯片", "算力", "hbm", "dram", "ai", "比特币", "btc", "加密",
        "coinbase", "mstr", "关税", "出口管制", "出口禁令", "参议院", "国会", "听证", "商务部", "镓", "锗", "锑", "301调查",
        "通胀", "通胀预期", "cpi", "核心cpi", "pce", "核心pce", "ppi", "非农", "adp", "初请失业金", "失业率", "平均每小时工资", "时薪", "薪资", "私营部门就业", "劳动力参与率", "密歇根", "消费者信心", "零售销售", "耐用品", "ism", "pmi", "gdp", "降息", "加息", "高盛", "摩根", "美银", "富国",
        "sec", "财报", "并购", "科技股", "军工", "核电", "电网",
    )
)


_HARD_NOISE_TITLE_RE = re.compile(
    r"(个股掘金|概念热股|证券之星|\(NVDA\.US\)|-\s*Moomoo$|-\s*富途牛牛$|涨停[：:].*概念|"
    r"\$[^$\n]{1,48}\([A-Za-z0-9.\-]{1,12}\.(?:US|HK|SH|SZ|N|O)\)\$|"
    r"距离回本|冲啊|晒单|持仓盈亏|"
    r"stock\s+price,\s*news,\s*quote\s+and\s+history|"
    r"stock\s+price\s+and\s+data|"
    r"实时价格[、,，]?图表和市场数据|"
    r"\(derivatives\)\s*价格)",
    re.IGNORECASE,
)

_UGC_LINK_RE = re.compile(
    r"(/community/(?:feed|post)|guba\.eastmoney\.com|xueqiu\.com/u/|reddit\.com)",
    re.IGNORECASE,
)


_BOILERPLATE_KEEP_RE = _compile_kw_regex(
    (
        "美股", "纳指", "标普", "美联储", "英伟达", "台积电", "苹果", "特斯拉",
        "比特币", "原油", "黄金", "欧央行", "日央行", "东京", "芯片法案", "出口管制", "cpi", "pce", "fomc", "opec",
    )
)


def _is_boilerplate_noise(raw: RawWireItem) -> bool:
    if _HARD_NOISE_TITLE_RE.search(raw.title):
        return True
    if raw.link and _UGC_LINK_RE.search(raw.link):
        return True
    if not _BOILERPLATE_TITLE_RE.search(raw.title):
        return False
    # Keep if it explicitly mentions US/global core macro or US tickers.
    return not bool(_BOILERPLATE_KEEP_RE.search(raw.title))


def _is_relevant_to_us_desk(raw: RawWireItem) -> bool:
    """Filter out local/non-market boilerplate while retaining US & global macro market wires."""
    if _is_boilerplate_noise(raw):
        return False
    if raw.tag != "美股快讯":
        return True
    combined = f"{raw.title} {raw.summary}"
    return bool(_US_RELEVANCE_RE.search(combined))


def select_research_wires(items: list[RawWireItem], now_utc: datetime) -> list[RawWireItem]:
    """Screen for recent publication, US-desk relevance, and explicit archival headlines before clustering."""
    oldest = now_utc - _RESEARCH_MAX_AGE
    eligible = []
    for item in items:
        published = item.pub_dt_utc
        if published is None or not oldest <= published <= now_utc:
            continue
        if _is_boilerplate_noise(item):
            continue
        publication_day = published.astimezone(TZ_CN if item.lang == "zh" else timezone.utc).date()
        if not _is_explicit_old_recap(item.title, publication_day):
            eligible.append(item)
    clustered = deduplicate_wire_items(eligible)
    relevant = [x for x in clustered if _is_relevant_to_us_desk(x)]
    if len(relevant) >= 12:
        return relevant
    seen = {x.event_id for x in relevant}
    return relevant + [x for x in clustered if x.event_id not in seen]


_RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
# Per-feed HTTP 401/403 (30m) and 429 (10m) circuit breaker to stop hammering blocked/rate-limited hosts (e.g. Finviz/Google News).
_FEED_COOLDOWN_UNTIL: dict[str, float] = {}
_FEED_403_COOLDOWN_SEC = 1800.0
_FEED_429_COOLDOWN_SEC = 600.0


def reset_feed_cooldowns() -> None:
    """Clear per-feed HTTP cooldown state (used by unit tests)."""
    _FEED_COOLDOWN_UNTIL.clear()


def _http_timeout(timeout_sec: float) -> httpx.Timeout:
    return httpx.Timeout(
        connect=min(3.5, timeout_sec),
        read=min(6.5, timeout_sec),
        write=min(4.0, timeout_sec),
        pool=min(4.0, timeout_sec),
    )


async def _fetch_feed(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    spec: FeedSpec,
    now_utc: datetime,
    *,
    req_timeout_sec: float = 8.0,
) -> tuple[str, list[RawWireItem]]:
    now_mono = time.monotonic()
    cool_until = _FEED_COOLDOWN_UNTIL.get(spec.key, 0.0)
    if cool_until > now_mono:
        return spec.key, []
    max_attempts = 2 if spec.tier == "L1_WIRE_ZH" else 1
    async with sem:
        for attempt in range(max_attempts):
            try:
                resp = await asyncio.wait_for(
                    client.get(
                        spec.url,
                        headers={"User-Agent": HTTP_USER_AGENT},
                    ),
                    timeout=req_timeout_sec,
                )
                if resp.status_code != 200:
                    if resp.status_code in (401, 403):
                        _FEED_COOLDOWN_UNTIL[spec.key] = time.monotonic() + _FEED_403_COOLDOWN_SEC
                        logger.info(
                            "Feed %s returned HTTP %d; cooling down for %ds",
                            spec.key,
                            resp.status_code,
                            int(_FEED_403_COOLDOWN_SEC),
                        )
                        return spec.key, []
                    if resp.status_code == 429:
                        _FEED_COOLDOWN_UNTIL[spec.key] = time.monotonic() + _FEED_429_COOLDOWN_SEC
                        logger.info(
                            "Feed %s returned HTTP 429; cooling down for %ds",
                            spec.key,
                            int(_FEED_429_COOLDOWN_SEC),
                        )
                        return spec.key, []
                    logger.debug("Feed %s returned HTTP %d", spec.key, resp.status_code)
                    if resp.status_code in _RETRYABLE_HTTP_STATUSES and attempt < max_attempts - 1:
                        await asyncio.sleep(0.3)
                        continue
                    return spec.key, []
                _FEED_COOLDOWN_UNTIL.pop(spec.key, None)
                if spec.kind == "json":
                    return spec.key, _parse_wscn_payload(spec, resp.json(), now_utc)
                if spec.kind in ("rss", "atom"):
                    return spec.key, _parse_rss_payload(spec, resp.text, now_utc)
                if spec.kind == "html":
                    return spec.key, _parse_finviz_html(spec, resp.text)
                return spec.key, []
            except Exception as exc:
                logger.debug("Feed %s attempt %d failed: %s", spec.key, attempt + 1, exc)
                if attempt < max_attempts - 1:
                    await asyncio.sleep(0.3)
                    continue
                return spec.key, []
    return spec.key, []


def build_chinese_news_response(
    deduped_items: list[RawWireItem],
    now_utc: datetime,
    *,
    limit: int = 25,
) -> NewsResponse:
    """Select verified pure-Chinese deduped items relevant to the US trading desk for `/api/news`."""
    relevant_pool = [item for item in deduped_items if _is_relevant_to_us_desk(item) and is_predominantly_chinese(item.title)]
    irrelevant_pool = [
        item for item in deduped_items
        if not _is_relevant_to_us_desk(item) and not _is_boilerplate_noise(item) and is_predominantly_chinese(item.title)
    ]

    # Pass 1: US-desk relevant Chinese stories; Pass 2: backfill ONLY when < 10 relevant items.
    selected_raw: list[RawWireItem] = list(relevant_pool[:limit])
    if len(selected_raw) < min(10, limit):
        need = min(10, limit) - len(selected_raw)
        selected_raw.extend(irrelevant_pool[:need])

    # Keep global chronological order (newest dated first, undated at end).
    selected_raw.sort(key=lambda x: x.pub_dt_utc or _EARLIEST_UTC, reverse=True)

    zh_items: list[NewsItem] = []
    seen_event_ids: set[str] = set()
    for raw in selected_raw:
        if raw.event_id in seen_event_ids:
            continue
        summary = _truncate_text(raw.summary, 220)
        if len(summary) < 4:
            summary = f"{raw.title}（{raw.source}实时快讯）"
        try:
            news_item = NewsItem(
                event_id=raw.event_id,
                title=raw.title,
                summary=summary,
                tag=raw.tag,
                source=raw.source,
                pubDate=raw.pub_date_cn,
                link=raw.link,
                importance=raw.importance,
            )
        except Exception:
            continue
        seen_event_ids.add(raw.event_id)
        zh_items.append(news_item)
        if len(zh_items) >= limit:
            break

    return NewsResponse(
        updatedAt=format_cn_timestamp(now_utc),
        count=len(zh_items),
        items=zh_items,
    )


async def fetch_aggregated_news(
    *,
    now_utc: datetime | None = None,
    timeout_sec: float = 10.0,
) -> AggregatedNews:
    """Fetch all financial news wires, deduplicate events, and build `/api/news`."""
    ts_now = now_utc or datetime.now(timezone.utc)
    if ts_now.tzinfo is None:
        ts_now = ts_now.replace(tzinfo=timezone.utc)

    news_specs = [
        spec
        for spec in FEED_SOURCES.values()
        if spec.tier in ("L1_WIRE_ZH", "L2_WIRE_ZH", "L2_WIRE_EN", "L2_AGGREGATOR")
    ]
    sem = asyncio.Semaphore(12)
    limits = httpx.Limits(max_connections=24, max_keepalive_connections=12)
    req_budget = min(timeout_sec, 8.0)
    async with httpx.AsyncClient(
        timeout=_http_timeout(timeout_sec),
        limits=limits,
        follow_redirects=True,
    ) as client:
        results = await asyncio.gather(
            *(_fetch_feed(client, sem, spec, ts_now, req_timeout_sec=req_budget) for spec in news_specs)
        )

    feed_status: dict[str, int] = {}
    all_raw: list[RawWireItem] = []
    for key, batch in results:
        feed_status[key] = len(batch)
        all_raw.extend(batch)

    deduped = deduplicate_wire_items(all_raw)
    response = build_chinese_news_response(deduped, ts_now, limit=25)

    return AggregatedNews(
        fetched_at_utc=ts_now,
        response=response,
        raw_items=deduped,
        feed_status=feed_status,
        research_items=select_research_wires(all_raw, ts_now),
    )
