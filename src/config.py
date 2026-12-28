"""Core configuration, symbol universe, feed definitions, and market session rules."""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

APP_VERSION = "2.0.0"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

_BUILD_SHA_CACHE: str | None = None


def reset_build_sha_cache() -> None:
    """Reset cached build SHA (primarily for deterministic unit tests)."""
    global _BUILD_SHA_CACHE
    _BUILD_SHA_CACHE = None


def resolve_build_sha(project_root: Path | None = None, *, use_cache: bool = True) -> str:
    """Single source of truth for resolving build SHA across HTTP health and persisted state.

    Resolution order:
      1. `<project_root>/.release_commit` (written atomically by `deploy/update_vps.sh`)
      2. `DESK_BUILD_SHA` environment variable
      3. `git -C <project_root> rev-parse --short=12 HEAD`
      4. `"dev"` fallback (never `"local"`)
    """
    global _BUILD_SHA_CACHE
    env_sha = os.getenv("DESK_BUILD_SHA", "").strip()[:16]
    is_default_root = project_root is None
    root = project_root or PROJECT_ROOT

    if is_default_root and use_cache and not env_sha and _BUILD_SHA_CACHE is not None:
        return _BUILD_SHA_CACHE

    sha = ""
    rel_file = root / ".release_commit"
    try:
        if rel_file.is_file():
            lines = rel_file.read_text(encoding="utf-8").strip().splitlines()
            if lines and lines[0].strip():
                sha = lines[0].strip()[:16]
    except OSError:
        sha = ""

    if not sha and env_sha:
        sha = env_sha

    if not sha:
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                sha = proc.stdout.strip()[:16]
        except Exception:
            sha = ""

    if not sha:
        sha = "dev"

    if is_default_root and use_cache and not env_sha:
        _BUILD_SHA_CACHE = sha
    return sha

ENV_VAR_NAMES: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "CF_ACCOUNT_ID",
    "CF_API_TOKEN",
    "DESK_DATA_DIR",
    "DESK_HOST",
    "DESK_PORT",
    "DESK_LOG_LEVEL",
    "DESK_ENABLE_SCHEDULER",
    "DESK_ORIGIN_SECRET",
    "DESK_ADMIN_TOKEN",
)


@dataclass(frozen=True)
class DeskSettings:
    """Runtime settings loaded dynamically from environment variables."""

    gemini_api_key: str
    cf_account_id: str
    cf_api_token: str
    data_dir: Path
    port: int = 8787
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    enable_scheduler: bool = False
    origin_secret: str = ""
    admin_token: str = ""


def load_settings() -> DeskSettings:
    """Load runtime settings dynamically so tests and CLI overrides apply cleanly."""
    raw_dir = os.getenv("DESK_DATA_DIR", "").strip()
    raw_host = os.getenv("DESK_HOST", "").strip()
    raw_port = os.getenv("DESK_PORT", "").strip()
    raw_level = os.getenv("DESK_LOG_LEVEL", "").strip()
    raw_sched = os.getenv("DESK_ENABLE_SCHEDULER", "").strip().lower()
    return DeskSettings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        cf_account_id=os.getenv("CF_ACCOUNT_ID", "").strip(),
        cf_api_token=os.getenv("CF_API_TOKEN", "").strip(),
        data_dir=Path(raw_dir) if raw_dir else DEFAULT_DATA_DIR,
        port=int(raw_port) if raw_port else 8787,
        log_level=raw_level.upper() if raw_level else "INFO",
        host=raw_host or "0.0.0.0",
        enable_scheduler=raw_sched in {"1", "true", "yes", "on"},
        origin_secret=os.getenv("DESK_ORIGIN_SECRET", "").strip(),
        admin_token=os.getenv("DESK_ADMIN_TOKEN", "").strip(),
    )


@dataclass(frozen=True)
class SymbolSpec:
    """Market ticker definition."""

    sym: str
    name: str
    category: str
    region: str = "US"


CORE_SYMBOLS: tuple[SymbolSpec, ...] = (
    SymbolSpec("^GSPC", "标普500", "index"),
    SymbolSpec("^IXIC", "纳斯达克", "index"),
    SymbolSpec("^VIX", "恐慌指数 VIX", "volatility"),
    SymbolSpec("^MOVE", "美债波动率 MOVE", "volatility"),
    SymbolSpec("^TNX", "10Y 美债收益率", "rates"),
    SymbolSpec("BTC-USD", "比特币", "crypto"),
    SymbolSpec("GC=F", "黄金", "commodity"),
    SymbolSpec("SI=F", "白银", "commodity"),
    SymbolSpec("HG=F", "COMEX 铜", "commodity"),
    SymbolSpec("BZ=F", "布伦特原油", "commodity"),
    SymbolSpec("JPY=X", "美元/日元", "fx"),
    SymbolSpec("QQQ", "纳指100 ETF", "etf"),
    SymbolSpec("TLT", "20Y+美债 ETF", "rates_etf"),
    SymbolSpec("XLP", "必需消费 ETF", "sector_etf"),
    SymbolSpec("XLE", "能源 ETF", "sector_etf"),
    SymbolSpec("NVDA", "英伟达", "equity_ai"),
    SymbolSpec("AVGO", "博通", "equity_ai"),
    SymbolSpec("AMD", "超威半导体", "equity_ai"),
    SymbolSpec("LITE", "Lumentum", "equity_optical"),
    SymbolSpec("SOXX", "半导体 ETF", "sector_etf"),
    SymbolSpec("ITB", "房屋建筑 ETF", "sector_etf"),
    SymbolSpec("AAPL", "苹果", "equity_tech"),
    SymbolSpec("IREN", "IREN", "equity_cloud_power"),
    SymbolSpec("NBIS", "Nebius", "equity_cloud_power"),
    SymbolSpec("CRWV", "CoreWeave", "equity_cloud_power"),
    SymbolSpec("COIN", "Coinbase", "equity_crypto"),
    SymbolSpec("MSTR", "Strategy", "equity_crypto"),
    SymbolSpec("TSM", "台积电", "equity_ai"),
    SymbolSpec("LMT", "洛克希德·马丁", "equity_defense"),
)

US_FUTURES_SYMBOLS: tuple[SymbolSpec, ...] = (
    SymbolSpec("ES=F", "标普500期货", "index_future", region="US"),
    SymbolSpec("NQ=F", "纳指100期货", "index_future", region="US"),
)

APAC_SYMBOLS: tuple[SymbolSpec, ...] = (
    SymbolSpec("^N225", "日经225", "index", region="APAC"),
    SymbolSpec("^KS11", "韩国 KOSPI", "index", region="APAC"),
    SymbolSpec("^TWII", "台湾加权", "index", region="APAC"),
    SymbolSpec("^HSI", "恒生指数", "index", region="APAC"),
    SymbolSpec("000001.SS", "上证指数", "index", region="APAC"),
    SymbolSpec("2330.TW", "台积电台股(TWD)", "equity_apac_semi", region="APAC"),
    SymbolSpec("000660.KS", "SK海力士(KRW)", "equity_apac_semi", region="APAC"),
    SymbolSpec("005930.KS", "三星电子(KRW)", "equity_apac_semi", region="APAC"),
)

EU_SYMBOLS: tuple[SymbolSpec, ...] = (
    SymbolSpec("^GDAXI", "德国 DAX", "index", region="EU"),
    SymbolSpec("^STOXX50E", "欧洲斯托克50", "index", region="EU"),
    SymbolSpec("ASML.AS", "阿斯麦欧股(EUR)", "equity_eu_semi", region="EU"),
    SymbolSpec("ASML", "阿斯麦", "equity_semi", region="EU"),
)

CREDIT_MACRO_SYMBOLS: tuple[SymbolSpec, ...] = (
    SymbolSpec("HYG", "高收益债 ETF", "credit_etf", region="US"),
    SymbolSpec("LQD", "投资级债 ETF", "credit_etf", region="US"),
    SymbolSpec("DX-Y.NYB", "美元指数 DXY", "fx", region="US"),
    SymbolSpec("CL=F", "WTI 原油", "commodity", region="US"),
    SymbolSpec("XLU", "公用事业 ETF", "sector_etf", region="US"),
    SymbolSpec("XLF", "金融 ETF", "sector_etf", region="US"),
    SymbolSpec("SMH", "半导体龙头 ETF", "sector_etf", region="US"),
)

AUXILIARY_BENCHMARK_SYMBOLS: tuple[SymbolSpec, ...] = (
    SymbolSpec("SPY", "标普500 ETF", "etf", region="US"),
    SymbolSpec("GLD", "黄金 ETF", "commodity_etf", region="US"),
)

ECOSYSTEM_SYMBOLS: tuple[SymbolSpec, ...] = (
    SymbolSpec("MU", "美光科技", "equity_ai", region="US"),
    SymbolSpec("MRVL", "迈威尔科技", "equity_optical", region="US"),
    SymbolSpec("ANET", "Arista网络", "equity_ai", region="US"),
    SymbolSpec("GEV", "GE Vernova", "equity_power", region="US"),
    SymbolSpec("CEG", "Constellation核电", "equity_power", region="US"),
    SymbolSpec("VRT", "维谛技术", "equity_power", region="US"),
    SymbolSpec("SNOW", "Snowflake", "equity_software", region="US"),
    SymbolSpec("CRM", "Salesforce", "equity_software", region="US"),
    SymbolSpec("PLTR", "Palantir", "equity_software", region="US"),
    SymbolSpec("DHI", "霍顿房屋", "equity_housing", region="US"),
    SymbolSpec("RTX", "雷神技术", "equity_defense", region="US"),
)

QUANT_MACRO_SYMBOLS: tuple[SymbolSpec, ...] = (
    SymbolSpec("^VIX3M", "3个月波动率 VIX3M", "volatility", region="US"),
    SymbolSpec("^IRX", "13周短端美债收益率", "rates", region="US"),
)

MACRO_REGIME_EXTRA_SYMBOLS: tuple[SymbolSpec, ...] = (
    SymbolSpec("^FVX", "5Y 美债收益率", "rates", region="US"),
    SymbolSpec("VXUS", "全球除美股市 ETF", "intl_etf", region="US"),
    SymbolSpec("AGG", "美国综合债 ETF", "rates_etf", region="US"),
    SymbolSpec("BIL", "1-3月短债现金 ETF", "cash_etf", region="US"),
)

ROTATION_THEMES = {
    "量子计算与加密安全": ("IONQ", "RGTI", "QBTS", "QUBT", "ARQQ"),
    "网络安全与零信任": ("CRWD", "PANW", "NET", "FTNT", "ZS", "S"),
    "晶圆制造与半导体设备": ("TSM", "ASML"),
    "光模块与高速互联": ("COHR", "LITE", "MRVL"),
    "芯片设计与计算": ("AMD", "NVDA", "AVGO"),
    "存储与数据中心硬件": ("MU", "WDC", "STX"),
    "云算力基础设施": ("NBIS", "CRWV", "IREN"),
    "企业软件与AI应用": ("PLTR", "SNOW", "CRM", "NOW", "DDOG"),
    "大型科技平台": ("AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA"),
    "核电与先进核能": ("CEG", "OKLO", "SMR", "CCJ"),
    "公用事业与发电": ("XLU", "VST", "GEV", "VRT"),
    "商业航天与国防军工": ("LMT", "RTX", "RKLB", "ASTS", "KTOS"),
    "黄金与贵金属矿企": ("GLD", "GDX", "NEM"),
    "工业金属与战略矿产": ("FCX", "MP"),
    "生物医药与创新药": ("LLY", "MRNA", "XBI", "IBB"),
    "银行与资本市场": ("XLF", "JPM", "BAC", "MS"),
    "能源与油气生产": ("XLE", "XOM", "CVX", "OXY"),
    "住宅建筑与开发": ("ITB", "XHB", "DHI", "LEN"),
    "数字资产相关股票": ("COIN", "MSTR"),
}

THEMATIC_BASKET_SYMBOLS: tuple[SymbolSpec, ...] = (
    SymbolSpec("COHR", "高意", "equity_optical"),
    SymbolSpec("XHB", "住宅建筑 ETF", "sector_etf"),
    SymbolSpec("KBE", "银行 ETF", "sector_etf"),
    SymbolSpec("XOP", "油气勘探 ETF", "sector_etf"),
    SymbolSpec("VST", "Vistra 电力", "equity_power"),
    SymbolSpec("IONQ", "IonQ量子", "equity_quantum"),
    SymbolSpec("RGTI", "Rigetti量子", "equity_quantum"),
    SymbolSpec("QBTS", "D-Wave量子", "equity_quantum"),
    SymbolSpec("QUBT", "Quantum Computing", "equity_quantum"),
    SymbolSpec("ARQQ", "Arqit量子安全", "equity_quantum"),
    SymbolSpec("CRWD", "CrowdStrike", "equity_cyber"),
    SymbolSpec("PANW", "派拓网络", "equity_cyber"),
    SymbolSpec("NET", "Cloudflare", "equity_cyber"),
    SymbolSpec("FTNT", "飞塔信息", "equity_cyber"),
    SymbolSpec("ZS", "Zscaler", "equity_cyber"),
    SymbolSpec("S", "SentinelOne", "equity_cyber"),
    SymbolSpec("WDC", "西部数据", "equity_storage"),
    SymbolSpec("STX", "希捷科技", "equity_storage"),
    SymbolSpec("NOW", "ServiceNow", "equity_software"),
    SymbolSpec("DDOG", "Datadog", "equity_software"),
    SymbolSpec("MSFT", "微软", "equity_tech"),
    SymbolSpec("AMZN", "亚马逊", "equity_tech"),
    SymbolSpec("GOOGL", "谷歌", "equity_tech"),
    SymbolSpec("META", "Meta", "equity_tech"),
    SymbolSpec("TSLA", "特斯拉", "equity_tech"),
    SymbolSpec("OKLO", "Oklo核电", "equity_power"),
    SymbolSpec("SMR", "NuScale核电", "equity_power"),
    SymbolSpec("CCJ", "Cameco铀业", "equity_power"),
    SymbolSpec("RKLB", "Rocket Lab", "equity_space_defense"),
    SymbolSpec("ASTS", "AST太空移动", "equity_space_defense"),
    SymbolSpec("KTOS", "Kratos防务", "equity_space_defense"),
    SymbolSpec("GDX", "金矿商 ETF", "sector_etf"),
    SymbolSpec("NEM", "纽蒙特矿业", "equity_materials"),
    SymbolSpec("FCX", "自由港铜金", "equity_materials"),
    SymbolSpec("MP", "MP稀土材料", "equity_materials"),
    SymbolSpec("LLY", "礼来制药", "equity_biotech"),
    SymbolSpec("MRNA", "Moderna", "equity_biotech"),
    SymbolSpec("XBI", "生物科技 ETF", "sector_etf"),
    SymbolSpec("IBB", "纳指生科 ETF", "sector_etf"),
    SymbolSpec("JPM", "摩根大通", "equity_financial"),
    SymbolSpec("BAC", "美国银行", "equity_financial"),
    SymbolSpec("MS", "摩根士丹利", "equity_financial"),
    SymbolSpec("XOM", "埃克森美孚", "equity_energy"),
    SymbolSpec("CVX", "雪佛龙", "equity_energy"),
    SymbolSpec("OXY", "西方石油", "equity_energy"),
    SymbolSpec("LEN", "莱纳建筑", "equity_housing"),
    SymbolSpec("SNPS", "新思科技", "equity_software"),
    SymbolSpec("KMI", "金德摩根", "equity_energy"),
    SymbolSpec("APP", "AppLovin", "equity_software"),
    SymbolSpec("ADBE", "Adobe", "equity_software"),
    SymbolSpec("ORCL", "甲骨文", "equity_software"),
)

CASH_LIKE_ETFS: frozenset[str] = frozenset({"BIL", "SGOV", "SHV", "USFR", "TBIL"})
TREASURY_HEDGE_ETFS: frozenset[str] = frozenset({"SHY", "IEF", "TLT", "AGG", "IEI", "VGSH", "SCHO", "TIP", "BND"})

EXTRA_SYMBOL_NAMES: dict[str, str] = {
    "AMT": "美国电塔",
    "BIP": "布鲁克菲尔德基建",
    "COR": "Cencora森科拉",
    "BIIB": "百健",
    "SGOV": "0-3月短债现金 ETF",
    "SHV": "短债现金 ETF",
    "USFR": "浮息短债现金 ETF",
    "TBIL": "3月美债现金 ETF",
    "SHY": "1-3年美债 ETF",
    "IEF": "7-10年美债 ETF",
    "IEI": "3-7年美债 ETF",
    "VGSH": "1-3年短债 ETF",
    "SCHO": "短债 ETF",
    "TIP": "通胀保值债 ETF",
    "BND": "全债市 ETF",
    "UNH": "联合健康",
    "JNJ": "强生",
    "ABBV": "艾伯维",
    "AMGN": "安进",
    "GILD": "吉利德",
    "VRTX": "福泰制药",
    "REGN": "再生元",
    "BMY": "百时美施贵宝",
    "PFE": "辉瑞",
    "MRK": "默沙东",
    "TMO": "赛默飞",
    "ISRG": "直觉外科",
    "WMT": "沃尔玛",
    "COST": "开市客",
    "PG": "宝洁",
    "KO": "可口可乐",
    "PEP": "百事",
    "HD": "家得宝",
    "LOW": "劳氏",
    "V": "Visa",
    "MA": "万事达",
    "BRK.B": "伯克希尔B",
    "GS": "高盛",
    "WFC": "富国银行",
    "C": "花旗",
    "BLK": "贝莱德",
    "SCHW": "嘉信理财",
    "CAT": "卡特彼勒",
    "DE": "迪尔",
    "HON": "霍尼韦尔",
    "GE": "GE航空",
    "BA": "波音",
    "UNP": "联合太平洋",
    "NEE": "新纪元能源",
    "SO": "南方电力",
    "DUK": "杜克能源",
    "LIN": "林德",
    "SLV": "白银 ETF",
    "USO": "原油 ETF",
    "IWM": "罗素2000 ETF",
    "DIA": "道指 ETF",
    "VOO": "标普500 ETF",
    "VTI": "全美股市 ETF",
    "SCHD": "红利 ETF",
    "XLK": "科技 ETF",
    "XLV": "医疗保健 ETF",
    "XLI": "工业 ETF",
    "XLY": "可选消费 ETF",
    "XLB": "原材料 ETF",
    "XLRE": "房地产 ETF",
    "XLC": "通信服务 ETF",
    "KRE": "区域银行 ETF",
    "IGV": "软件 ETF",
    "HACK": "网安 ETF",
    "URA": "铀矿 ETF",
    "NLR": "核电 ETF",
    "ITA": "航空航天军工 ETF",
}


def is_cash_like_etf(symbol: str, category: str = "") -> bool:
    """Single source of truth for ultra-short Treasury cash-like ETFs."""
    return (symbol or "").strip().upper() in CASH_LIKE_ETFS or (category or "").strip().lower() == "cash_etf"


def is_bond_hedge_etf(symbol: str, category: str = "") -> bool:
    """Single source of truth for short/medium/long-duration Treasury & bond hedge ETFs."""
    return (symbol or "").strip().upper() in TREASURY_HEDGE_ETFS or (category or "").strip().lower() == "rates_etf"


CORE_SYMBOL_MAP: dict[str, SymbolSpec] = {s.sym: s for s in CORE_SYMBOLS}
BENCHMARK_SYMBOLS: tuple[SymbolSpec, ...] = (
    US_FUTURES_SYMBOLS + APAC_SYMBOLS + EU_SYMBOLS + CREDIT_MACRO_SYMBOLS
)
ALL_SYMBOLS: tuple[SymbolSpec, ...] = (
    CORE_SYMBOLS
    + BENCHMARK_SYMBOLS
    + AUXILIARY_BENCHMARK_SYMBOLS
    + ECOSYSTEM_SYMBOLS
    + QUANT_MACRO_SYMBOLS
    + MACRO_REGIME_EXTRA_SYMBOLS
    + THEMATIC_BASKET_SYMBOLS
)
SYMBOL_SPEC_MAP: dict[str, SymbolSpec] = {s.sym: s for s in ALL_SYMBOLS}
SYMBOL_NAME_MAP: dict[str, str] = {**EXTRA_SYMBOL_NAMES, **{s.sym: s.name for s in ALL_SYMBOLS}}

CORR_ASSETS: tuple[tuple[str, str], ...] = (
    ("SPY", "SPY"),
    ("QQQ", "QQQ"),
    ("TLT", "TLT"),
    ("GLD", "GLD"),
    ("NVDA", "NVDA"),
    ("BTC-USD", "BTC"),
)
CORR_SYMBOLS: tuple[str, ...] = tuple(sym for sym, _ in CORR_ASSETS)
CORR_LABELS: tuple[str, ...] = tuple(lbl for _, lbl in CORR_ASSETS)

SCISSOR_SERIES: tuple[tuple[str, str], ...] = (
    ("XLP", "防御消费 XLP"),
    ("TLT", "20Y美债 TLT"),
    ("GC=F", "黄金 GC=F"),
    ("^GSPC", "标普500"),
    ("NVDA", "英伟达 NVDA"),
)

SEC_USER_AGENT = "StockTradingDesk/2.0 (research@stock-trading-desk.local)"
HTTP_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) StockTradingDesk/2.0"

FeedTier = Literal[
    "L1_PRIMARY",
    "L1_MARKET",
    "L1_WIRE_ZH",
    "L2_MARKET",
    "L2_WIRE_EN",
    "L2_WIRE_ZH",
    "L2_AGGREGATOR",
]
FeedKind = Literal["json", "rss", "atom", "html"]


@dataclass(frozen=True)
class FeedSpec:
    """Upstream market, filing, or news wire feed specification."""

    key: str
    name: str
    tier: FeedTier
    url: str
    kind: FeedKind
    requires_sec_ua: bool = False


FEED_SOURCES: dict[str, FeedSpec] = {
    "yahoo_v8": FeedSpec(
        key="yahoo_v8",
        name="Yahoo Finance v8 Chart",
        tier="L1_MARKET",
        url="https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
        kind="json",
    ),
    "yahoo_screener_gainers": FeedSpec(
        key="yahoo_screener_gainers",
        name="Yahoo Screener Day Gainers",
        tier="L2_MARKET",
        url="https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds=day_gainers",
        kind="json",
    ),
    "yahoo_screener_losers": FeedSpec(
        key="yahoo_screener_losers",
        name="Yahoo Screener Day Losers",
        tier="L2_MARKET",
        url="https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds=day_losers",
        kind="json",
    ),
    "yahoo_screener_actives": FeedSpec(
        key="yahoo_screener_actives",
        name="Yahoo Screener Most Actives",
        tier="L2_MARKET",
        url="https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds=most_actives",
        kind="json",
    ),
    "sec_edgar_submissions": FeedSpec(
        key="sec_edgar_submissions",
        name="SEC EDGAR Submissions",
        tier="L1_PRIMARY",
        url="https://data.sec.gov/submissions/CIK{cik10}.json",
        kind="json",
        requires_sec_ua=True,
    ),
    "sec_edgar_current_rss": FeedSpec(
        key="sec_edgar_current_rss",
        name="SEC EDGAR Current Filings",
        tier="L1_PRIMARY",
        url="https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&CIK=&type=&company=&dateb=&owner=include&start=0&count=40&output=atom",
        kind="atom",
        requires_sec_ua=True,
    ),
    "wscn_us_stock": FeedSpec(
        key="wscn_us_stock",
        name="华尔街见闻美股快讯",
        tier="L1_WIRE_ZH",
        url="https://api-one-wscn.awtmt.com/apiv1/content/lives?channel=us-stock-channel&limit=60",
        kind="json",
    ),
    "wscn_global": FeedSpec(
        key="wscn_global",
        name="华尔街见闻全球快讯",
        tier="L1_WIRE_ZH",
        url="https://api-one-wscn.awtmt.com/apiv1/content/lives?channel=global-channel&limit=60",
        kind="json",
    ),
    "nvidia_blog": FeedSpec(
        key="nvidia_blog", name="NVIDIA 官方博客", tier="L2_WIRE_EN",
        url="https://blogs.nvidia.com/feed/", kind="rss",
    ),
    "cnbc_markets": FeedSpec(
        key="cnbc_markets",
        name="CNBC Markets",
        tier="L2_WIRE_EN",
        url="https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15839069",
        kind="rss",
    ),
    "cnbc_economy": FeedSpec(
        key="cnbc_economy",
        name="CNBC Economy",
        tier="L2_WIRE_EN",
        url="https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258",
        kind="rss",
    ),
    "cnbc_world": FeedSpec(
        key="cnbc_world",
        name="CNBC World Markets",
        tier="L2_WIRE_EN",
        url="https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100727362",
        kind="rss",
    ),
    "marketwatch_top": FeedSpec(
        key="marketwatch_top",
        name="MarketWatch Top Stories",
        tier="L2_WIRE_EN",
        url="https://feeds.content.dowjones.io/public/rss/mw_topstories",
        kind="rss",
    ),
    "investing_stocks": FeedSpec(
        key="investing_stocks",
        name="Investing.com Stocks",
        tier="L2_WIRE_EN",
        url="https://www.investing.com/rss/news_25.rss",
        kind="rss",
    ),
    "seekingalpha_currents": FeedSpec(
        key="seekingalpha_currents",
        name="Seeking Alpha Market Currents",
        tier="L2_WIRE_EN",
        url="https://seekingalpha.com/market_currents.xml",
        kind="rss",
    ),
    "nasdaq_markets": FeedSpec(
        key="nasdaq_markets",
        name="Nasdaq Markets",
        tier="L2_WIRE_EN",
        url="https://www.nasdaq.com/feed/rssoutbound?category=Markets",
        kind="rss",
    ),
    "google_news_us": FeedSpec(
        key="google_news_us",
        name="Google News US Markets",
        tier="L2_WIRE_EN",
        url="https://news.google.com/rss/search?q=(US+stock+market+OR+Federal+Reserve+OR+semiconductor+OR+optical+networking+OR+OPEC+oil+OR+export+controls)+when:2d&hl=en-US&gl=US&ceid=US:en",
        kind="rss",
    ),
    "google_news_zh": FeedSpec(
        key="google_news_zh",
        name="Google News 中文美股",
        tier="L2_WIRE_ZH",
        url="https://news.google.com/rss/search?q=(%E7%BE%8E%E8%82%A1+OR+%E8%8B%B1%E4%BC%9F%E8%BE%BE+OR+%E5%8F%B0%E7%A7%AF%E7%94%B5+OR+%E5%85%89%E6%A8%A1%E5%9D%97+OR+%E7%BE%8E%E8%81%94%E5%82%A8)+when:2d&hl=zh-CN&gl=CN&ceid=CN:zh-Hans",
        kind="rss",
    ),
    "finviz_news": FeedSpec(
        key="finviz_news",
        name="Finviz News",
        tier="L2_AGGREGATOR",
        url="https://finviz.com/news.ashx",
        kind="html",
    ),
}

SEC_TRACKED_CIKS: dict[str, str] = {
    "NVDA": "0001045810",
    "LITE": "0001633978",
    "TSM": "0001046179",
    "AAPL": "0000320193",
    "AVGO": "0001730168",
    "AMD": "0000002488",
    "LMT": "0000936468",
    "COIN": "0001679788",
    "MSTR": "0001050446",
}

TZ_ET = ZoneInfo("America/New_York")
TZ_CN = ZoneInfo("Asia/Shanghai")
TZ_UTC = timezone.utc

SESSION_WINDOWS_ET: dict[str, tuple[time, time] | time] = {
    "NIGHT_SESSION": (time(21, 0), time(3, 55)),
    "TRANSITION_PAUSE": (time(3, 55), time(4, 0)),
    "PRE_MARKET": (time(4, 0), time(9, 30)),
    "INTRADAY": (time(9, 30), time(15, 30)),
    "MARKET_CLOSE": time(16, 0),
    "REBALANCE_WINDOW": (time(16, 30), time(17, 0)),
    "AFTER_HOURS": (time(16, 0), time(20, 0)),
    "DAILY_PAUSE": (time(20, 0), time(21, 0)),
}

MARKET_CALENDAR_PATH = Path(__file__).resolve().parent / "us_market_calendar.json"


def _load_us_market_calendar() -> dict[str, Any]:
    raw = json.loads(MARKET_CALENDAR_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid market calendar payload in {MARKET_CALENDAR_PATH}")
    return raw


_US_MARKET_CALENDAR: dict[str, Any] = _load_us_market_calendar()
MARKET_CALENDAR_VERIFIED_START: date = date.fromisoformat(
    str(_US_MARKET_CALENDAR["verified_range"]["start"])
)
MARKET_CALENDAR_VERIFIED_END: date = date.fromisoformat(
    str(_US_MARKET_CALENDAR["verified_range"]["end"])
)
EXTRA_US_MARKET_HOLIDAYS: dict[date, str] = {
    date.fromisoformat(k): str(v)
    for k, v in (_US_MARKET_CALENDAR.get("extra_holidays") or {}).items()
}
EARLY_CLOSE_DATES: frozenset[date] = frozenset(
    date.fromisoformat(d_str)
    for d_str in (_US_MARKET_CALENDAR.get("early_close_dates") or [])
)
_NIGHT_23H_CFG: dict[str, Any] = _US_MARKET_CALENDAR.get("night_session_23h") or {}
NIGHT_SESSION_23H_EFFECTIVE_ET: datetime = datetime.fromisoformat(
    str(_NIGHT_23H_CFG.get("effective_start_et", "2026-12-06T21:00:00"))
).replace(tzinfo=TZ_ET)


def is_date_within_verified_calendar(d: date) -> bool:
    """Return True if date `d` lies inside the explicitly verified NYSE early-close coverage window."""
    return MARKET_CALENDAR_VERIFIED_START <= d <= MARKET_CALENDAR_VERIFIED_END


def get_calendar_coverage_info() -> dict[str, Any]:
    """Return canonical calendar source metadata and verified date bounds."""
    return {
        "source_path": str(MARKET_CALENDAR_PATH),
        "verified_start": MARKET_CALENDAR_VERIFIED_START.isoformat(),
        "verified_end": MARKET_CALENDAR_VERIFIED_END.isoformat(),
        "early_close_dates": sorted(d.isoformat() for d in EARLY_CLOSE_DATES),
        "out_of_range_policy": str(
            _US_MARKET_CALENDAR.get("out_of_range_policy", "regular_close_fallback_unverified")
        ),
    }


def _observed_holiday(d: date) -> date:
    """Shift weekend holidays to Friday (Sat) or Monday (Sun) per NYSE rules."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th occurrence (1-indexed) of weekday (Mon=0..Sun=6) in month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (n - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of weekday (Mon=0..Sun=6) in month."""
    if month == 12:
        last_day = date(year, 12, 31)
    else:
        last_day = date(year, month + 1, 1) - timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - timedelta(days=offset)


def _easter_sunday(year: int) -> date:
    """Compute Gregorian Easter Sunday via Meeus/Jones/Butcher algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def get_us_market_holidays(year: int) -> dict[date, str]:
    """Return NYSE observed full-day holidays falling within the given calendar year.

    Per NYSE Rule 7.2, when a holiday falls on a Saturday, the Exchange closes on the
    preceding Friday unless that Friday is the end of a monthly or yearly accounting
    period (specifically Dec 31 when Jan 1 of the following year falls on a Saturday,
    such as 2021-12-31 and 2027-12-31, on which NYSE remains open). Sunday holidays
    are observed on the following Monday (e.g., 2023-01-02).
    """
    holidays: dict[date, str] = {}

    nyd_obs = _observed_holiday(date(year, 1, 1))
    if nyd_obs.year == year:
        holidays[nyd_obs] = "New Year's Day"

    holidays[_nth_weekday(year, 1, 0, 3)] = "Martin Luther King Jr. Day"
    holidays[_nth_weekday(year, 2, 0, 3)] = "Washington's Birthday"
    holidays[_easter_sunday(year) - timedelta(days=2)] = "Good Friday"
    holidays[_last_weekday(year, 5, 0)] = "Memorial Day"

    if year >= 2022:
        holidays[_observed_holiday(date(year, 6, 19))] = "Juneteenth National Independence Day"

    holidays[_observed_holiday(date(year, 7, 4))] = "Independence Day"
    holidays[_nth_weekday(year, 9, 0, 1)] = "Labor Day"
    holidays[_nth_weekday(year, 11, 3, 4)] = "Thanksgiving Day"
    holidays[_observed_holiday(date(year, 12, 25))] = "Christmas Day"

    for extra_date, extra_name in EXTRA_US_MARKET_HOLIDAYS.items():
        if extra_date.year == year:
            holidays[extra_date] = extra_name

    return holidays


def get_us_holiday_name(d: date) -> str | None:
    """Return the NYSE holiday name if date d is a full-day US market holiday."""
    return get_us_market_holidays(d.year).get(d)


def is_us_market_holiday(d: date) -> bool:
    """Return True if date d is an observed NYSE full-day holiday."""
    return d in get_us_market_holidays(d.year)


def is_us_trading_day(d: date) -> bool:
    """Return True if date d is a weekday and not an NYSE full-day holiday."""
    return d.weekday() < 5 and not is_us_market_holiday(d)


def _to_utc(dt: datetime | None) -> datetime:
    """Normalize an instant to UTC; naive datetime objects are interpreted as UTC."""
    if dt is None:
        return datetime.now(TZ_UTC)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=TZ_UTC)
    return dt.astimezone(TZ_UTC)


def get_market_close(d: date) -> time:
    """Return NYSE cash close time in ET (13:00 on verified early-close dates, 16:00 otherwise).

    Dates outside [MARKET_CALENDAR_VERIFIED_START, MARKET_CALENDAR_VERIFIED_END] fall back to
    regular 16:00 ET close; callers can inspect `is_date_within_verified_calendar(d)` to flag
    unverified coverage years explicitly.
    """
    return time(13, 0) if d in EARLY_CLOSE_DATES else time(16, 0)


def is_23h_trading_active(dt: datetime | None = None) -> bool:
    """Return True once US 23/5 trading (effective 2026-12-06 21:00 ET) is in force.

    Naive ``datetime`` inputs are interpreted as UTC; ``None`` uses the current UTC time.
    """
    return _to_utc(dt).astimezone(TZ_ET) >= NIGHT_SESSION_23H_EFFECTIVE_ET


def get_us_trade_date(dt: datetime | None = None) -> date:
    """Return the exchange trade date in ET (under 23/5, 21:00-24:00 ET belongs to the next trading day).

    Naive ``datetime`` inputs are interpreted as UTC; ``None`` uses the current UTC time.
    """
    et = _to_utc(dt).astimezone(TZ_ET)
    d = et.date()
    if et >= NIGHT_SESSION_23H_EFFECTIVE_ET and et.time() >= time(21, 0):
        next_day = d + timedelta(days=1)
        if is_us_trading_day(next_day):
            return next_day
    return d


WEEKDAY_CN: tuple[str, ...] = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def format_weekday_cn(d: date) -> str:
    """Return short Chinese weekday label ('周一'..'周日')."""
    return WEEKDAY_CN[d.weekday()]


def get_last_us_trading_day(d: date) -> date:
    """Return `d` if it is a US trading day, otherwise walk backward to the latest NYSE trading day."""
    cur = d
    while not is_us_trading_day(cur):
        cur -= timedelta(days=1)
    return cur


def get_next_us_trading_day(d: date, *, strict: bool = False) -> date:
    """Return the next valid NYSE trading day on or after `d` (strictly after when `strict=True`)."""
    cur = d + timedelta(days=1) if strict else d
    while not is_us_trading_day(cur):
        cur += timedelta(days=1)
    return cur


def get_after_hours_close(d: date) -> time:
    """Return US post-market end time in ET (17:00 on early-close half-days, 20:00 otherwise)."""
    return time(17, 0) if get_market_close(d).hour == 13 else time(20, 0)


def is_us_weekend_closed(dt: datetime | None = None) -> bool:
    """Return True when US cash equities are closed specifically for the weekend (Fri post-close to Sun open)."""
    now_utc = _to_utc(dt)
    if get_market_session(now_utc) != "OFF_HOURS":
        return False
    et = now_utc.astimezone(TZ_ET)
    wd = et.weekday()
    if wd in (5, 6):
        return True
    if wd == 4 and et.time() >= get_after_hours_close(et.date()):
        return True
    return False


def is_cme_futures_open(dt: datetime | None = None) -> bool:
    """Return True when CME Globex US equity/commodity futures are open in America/New_York.

    CME Globex runs Sun 18:00 ET -> Fri 17:00 ET with a Mon-Thu 17:00-18:00 ET daily break.
    On Saturday full day, Fri >= 17:00 ET, and Sun < 18:00 ET, CME futures are closed.
    On major full-day holidays (New Year's, Good Friday, Christmas) CME is closed until 18:00 ET
    (or all day if next day is weekend/holiday).
    """
    et = _to_utc(dt).astimezone(TZ_ET)
    d = et.date()
    t = et.time()
    wd = et.weekday()
    if wd == 5:  # Saturday: always closed
        return False
    if wd == 6:  # Sunday: opens 18:00 ET unless Monday is Christmas/New Year's/full closed
        if t < time(18, 0):
            return False
        next_hol = get_us_holiday_name(d + timedelta(days=1))
        return next_hol not in {"New Year's Day", "Christmas Day"}
    if wd == 4 and t >= time(17, 0):  # Friday >= 17:00 ET: weekend closed
        return False
    if time(17, 0) <= t < time(18, 0):  # Mon-Thu daily maintenance break
        return False
    if t >= time(18, 0) and get_us_holiday_name(d + timedelta(days=1)) in {"New Year's Day", "Good Friday", "Christmas Day"}:
        # Evening before a full CME holiday closure (e.g. Thu 2026-12-31 >= 18:00 ET ahead of 2027-01-01 NYD)
        return False
    hol = get_us_holiday_name(d)
    if hol in {"New Year's Day", "Good Friday", "Christmas Day"}:
        if t < time(18, 0):
            return False
        return is_us_trading_day(d + timedelta(days=1))
    if hol is not None and t >= time(13, 0) and t < time(18, 0):
        # Other NYSE holidays (MLK, Presidents, Memorial, Juneteenth, July 4, Labor, Thanksgiving): CME halts 13:00-18:00 ET
        return False
    return True


def is_us_equity_and_futures_closed(dt: datetime | None = None) -> bool:
    """Return True when BOTH US cash equities and CME futures are closed (e.g. Fri 20:00 ET - Sun 18:00 ET)."""
    now_utc = _to_utc(dt)
    return get_market_session(now_utc) in ("OFF_HOURS", "HOLIDAY") and not is_cme_futures_open(now_utc)


def get_next_us_market_milestone(dt: datetime | None = None) -> dict[str, Any]:
    """Deterministically compute the next real US equity / futures open milestone (never a weekend/holiday)."""
    now_utc = _to_utc(dt)
    et = now_utc.astimezone(TZ_ET)
    d = et.date()
    t = et.time()
    sess = get_market_session(now_utc)

    def _fmt_pair(target_et: datetime) -> tuple[str, str, str]:
        wd_et = format_weekday_cn(target_et.date())
        target_cn = target_et.astimezone(TZ_CN)
        wd_cn = format_weekday_cn(target_cn.date())
        et_s = f"{target_et.strftime('%m-%d %H:%M')} ET"
        cn_s = f"北京{wd_cn} {target_cn.strftime('%m-%d %H:%M')}"
        return et_s, cn_s, wd_et

    if sess == "PRE_MARKET":
        open_et = datetime(d.year, d.month, d.day, 9, 30, tzinfo=TZ_ET)
        et_s, cn_s, wd_et = _fmt_pair(open_et)
        return {
            "kind": "cash_open",
            "trade_date": d.isoformat(),
            "et_iso": open_et.isoformat(),
            "et_short": et_s,
            "cn_short": cn_s,
            "weekday_cn": wd_et,
            "primary_gate_str": f"{et_s} 美股常规盘开盘（{wd_et}，{cn_s}）",
            "cash_open_str": f"{et_s} 美股常规盘开盘（{wd_et}，{cn_s}）",
        }

    if sess == "INTRADAY":
        close_t = get_market_close(d)
        close_et = datetime(d.year, d.month, d.day, close_t.hour, close_t.minute, tzinfo=TZ_ET)
        et_s, cn_s, wd_et = _fmt_pair(close_et)
        close_lbl = "美股半日市提前收盘" if close_t.hour == 13 else "美股常规盘收盘"
        return {
            "kind": "cash_close",
            "trade_date": d.isoformat(),
            "et_iso": close_et.isoformat(),
            "et_short": et_s,
            "cn_short": cn_s,
            "weekday_cn": wd_et,
            "primary_gate_str": f"{et_s} {close_lbl}（{wd_et}，{cn_s}）",
            "cash_open_str": f"{et_s} {close_lbl}（{wd_et}，{cn_s}）",
        }

    if sess == "NIGHT_SESSION":
        td = get_us_trade_date(now_utc)
        pre_et = datetime(td.year, td.month, td.day, 4, 0, tzinfo=TZ_ET)
        open_et = datetime(td.year, td.month, td.day, 9, 30, tzinfo=TZ_ET)
        et_s, cn_s, wd_et = _fmt_pair(pre_et)
        open_et_s, open_cn_s, _ = _fmt_pair(open_et)
        return {
            "kind": "premarket_open",
            "trade_date": td.isoformat(),
            "et_iso": pre_et.isoformat(),
            "et_short": et_s,
            "cn_short": cn_s,
            "weekday_cn": wd_et,
            "primary_gate_str": f"{et_s} 美股盘前开启（{wd_et}，{cn_s}）",
            "cash_open_str": f"{open_et_s} 美股常规盘开盘（{wd_et}，{open_cn_s}）",
        }

    # Early morning on a trading day (pre-23/5 00:00-03:59 ET) -> today's 04:00 ET pre-market
    if is_us_trading_day(d) and t < time(4, 0):
        next_td = d
    else:
        next_td = get_next_us_trading_day(d, strict=True)

    pre_et = datetime(next_td.year, next_td.month, next_td.day, 4, 0, tzinfo=TZ_ET)
    open_et = datetime(next_td.year, next_td.month, next_td.day, 9, 30, tzinfo=TZ_ET)
    open_et_s, open_cn_s, open_wd = _fmt_pair(open_et)
    pre_et_s, pre_cn_s, _ = _fmt_pair(pre_et)

    night_day = next_td - timedelta(days=1)
    night_et = datetime(night_day.year, night_day.month, night_day.day, 21, 0, tzinfo=TZ_ET)
    cme_note = ""
    if not is_cme_futures_open(now_utc):
        # Find CME reopen on night_day (e.g. Sun 18:00 ET) if strictly ahead of now
        cme_et = datetime(night_day.year, night_day.month, night_day.day, 18, 0, tzinfo=TZ_ET)
        if cme_et > et and is_cme_futures_open(cme_et.astimezone(TZ_UTC)):
            cme_et_s, cme_cn_s, cme_wd = _fmt_pair(cme_et)
            cme_note = f"；CME期指先于 {cme_et_s}（{cme_wd}，{cme_cn_s}）开盘"

    if night_et > et and night_et >= NIGHT_SESSION_23H_EFFECTIVE_ET:
        n_et_s, n_cn_s, n_wd = _fmt_pair(night_et)
        return {
            "kind": "night_session_open",
            "trade_date": next_td.isoformat(),
            "et_iso": night_et.isoformat(),
            "et_short": n_et_s,
            "cn_short": n_cn_s,
            "weekday_cn": n_wd,
            "premarket_str": f"{pre_et_s} 美股盘前开启（{open_wd}，{pre_cn_s}）",
            "primary_gate_str": f"{n_et_s} 美股23H夜盘开启（{n_wd}，{n_cn_s}{cme_note}）",
            "cash_open_str": f"{open_et_s} 美股常规盘开盘（{open_wd}，{open_cn_s}）",
        }

    return {
        "kind": "premarket_open",
        "trade_date": next_td.isoformat(),
        "et_iso": pre_et.isoformat(),
        "et_short": pre_et_s,
        "cn_short": pre_cn_s,
        "weekday_cn": open_wd,
        "premarket_str": f"{pre_et_s} 美股盘前开启（{open_wd}，{pre_cn_s}）",
        "primary_gate_str": f"{pre_et_s} 美股盘前开启（{open_wd}，{pre_cn_s}{cme_note}）",
        "cash_open_str": f"{open_et_s} 美股常规盘开盘（{open_wd}，{open_cn_s}）",
    }


def is_same_local_exchange_day(ts_utc_str: str | None, now_utc: datetime, sym: str) -> bool:
    """Return True if a quote timestamp falls on the same local exchange calendar day as `now_utc`."""
    s = (ts_utc_str or "").strip()
    if not s:
        return False
    up = sym.upper()
    if up.endswith(".TW"):
        tz = ZoneInfo("Asia/Taipei")
    elif up.endswith(".KS"):
        tz = ZoneInfo("Asia/Seoul")
    elif up in ("^N225",) or up.endswith(".T"):
        tz = ZoneInfo("Asia/Tokyo")
    elif up.endswith(".AS") or up.endswith(".DE") or up.endswith(".PA"):
        tz = ZoneInfo("Europe/Amsterdam")
    else:
        tz = TZ_ET
    now_local = _to_utc(now_utc).astimezone(tz)
    if now_local.weekday() >= 5:
        return False
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return s == now_local.date().isoformat()
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=TZ_UTC)
        return dt.astimezone(tz).date() == now_local.date()
    except ValueError:
        return False


def is_daily_clearing_pause(dt: datetime | None = None) -> bool:
    """Return True during the 23/5 workday 20:00-21:00 ET industry clearing/maintenance pause.

    Only applies after an actual US trading day when the next calendar day is also a US trading day
    (Mon-Thu trading evenings); Sunday or Monday-holiday 20:00-21:00 ET is weekend/holiday closure.
    Naive ``datetime`` inputs are interpreted as UTC; ``None`` uses the current UTC time.
    """
    et = _to_utc(dt).astimezone(TZ_ET)
    if et < NIGHT_SESSION_23H_EFFECTIVE_ET:
        return False
    t = et.time()
    d = et.date()
    return (
        time(20, 0) <= t < time(21, 0)
        and is_us_trading_day(d)
        and is_us_trading_day(d + timedelta(days=1))
    )


def is_overnight_capture_window(dt: datetime | None = None) -> bool:
    """Return True when live US overnight/24h equity pricing (23/5 Night Session or ATS overnight) is active.

    Naive ``datetime`` inputs are interpreted as UTC; ``None`` uses the current UTC time.
    """
    now_utc = _to_utc(dt)
    et = now_utc.astimezone(TZ_ET)
    d = et.date()
    t = et.time()
    if et >= NIGHT_SESSION_23H_EFFECTIVE_ET:
        return get_market_session(now_utc) == "NIGHT_SESSION"
    # Pre-23/5 ATS overnight window (Sun-Thu 20:00-04:00 ET ahead of a US trading day)
    if t >= time(20, 0) and is_us_trading_day(d + timedelta(days=1)):
        return True
    if t < time(4, 0) and is_us_trading_day(d):
        return True
    return False


def get_market_session(
    dt: datetime | None = None,
) -> Literal["NIGHT_SESSION", "TRANSITION_PAUSE", "PRE_MARKET", "INTRADAY", "AFTER_HOURS", "OFF_HOURS", "HOLIDAY"]:
    """Classify an instant into the live US market session in America/New_York (with 23/5 Night Session).

    Naive ``datetime`` inputs are interpreted as UTC; ``None`` uses the current UTC time.
    """
    et = _to_utc(dt).astimezone(TZ_ET)
    d = et.date()
    t = et.time()
    if et >= NIGHT_SESSION_23H_EFFECTIVE_ET:
        # 23/5 Night Session: 21:00-24:00 ET opens when the next calendar day is a US trading day
        # (including Sun 21:00 ET for Mon and Mon-holiday 21:00 ET for Tue).
        if t >= time(21, 0):
            return "NIGHT_SESSION" if is_us_trading_day(d + timedelta(days=1)) else "OFF_HOURS"
        # 00:00-04:00 ET continues the current trading day's Night Session (03:55-04:00 ET is transition pause).
        if t < time(4, 0):
            if is_us_market_holiday(d):
                return "HOLIDAY"
            if not is_us_trading_day(d):
                return "OFF_HOURS"
            return "TRANSITION_PAUSE" if t >= time(3, 55) else "NIGHT_SESSION"

    if is_us_market_holiday(d):
        return "HOLIDAY"
    if et.weekday() >= 5:
        return "OFF_HOURS"
    if time(4, 0) <= t < time(9, 30):
        return "PRE_MARKET"
    close = get_market_close(d)
    if time(9, 30) <= t < close:
        return "INTRADAY"
    if close <= t < (time(17, 0) if close.hour == 13 else time(20, 0)):
        return "AFTER_HOURS"
    return "OFF_HOURS"


def get_research_window(
    dt: datetime | None = None,
) -> Literal[
    "HOLIDAY_LOCK",
    "INTRADAY_LOCK",
    "POST_CLOSE_SETTLE",
    "REBALANCE_WINDOW",
    "PRE_MARKET",
    "NIGHT_SESSION",
    "OFF_HOURS",
]:
    """Classify an instant into the research state-machine governance window.

    Naive ``datetime`` inputs are interpreted as UTC; ``None`` uses the current UTC time.
    """
    now_utc = _to_utc(dt)
    et = now_utc.astimezone(TZ_ET)
    if get_market_session(now_utc) == "NIGHT_SESSION":
        return "NIGHT_SESSION"
    if is_us_market_holiday(et.date()):
        return "HOLIDAY_LOCK"
    if et.weekday() >= 5:
        return "OFF_HOURS"
    t = et.time()
    close_hour = get_market_close(et.date()).hour
    if time(9, 30) <= t < time(close_hour - 1, 30):
        return "INTRADAY_LOCK"
    if time(close_hour - 1, 30) <= t < time(close_hour, 30):
        return "POST_CLOSE_SETTLE"
    if time(close_hour, 30) <= t < time(close_hour + 1, 0):
        return "REBALANCE_WINDOW"
    if time(4, 0) <= t < time(9, 30):
        return "PRE_MARKET"
    return "OFF_HOURS"


def format_cn_timestamp(dt: datetime | None = None) -> str:
    """Format timestamp in Asia/Shanghai as 'YYYY/MM/DD HH:MM:SS UTC+8'.

    Naive ``datetime`` inputs are interpreted as UTC; ``None`` uses the current UTC time.
    """
    return _to_utc(dt).astimezone(TZ_CN).strftime("%Y/%m/%d %H:%M:%S UTC+8")


def format_et_short(dt: datetime | None = None) -> str:
    """Format timestamp in America/New_York as 'MM-DD HH:MM ET'.

    Naive ``datetime`` inputs are interpreted as UTC; ``None`` uses the current UTC time.
    """
    return _to_utc(dt).astimezone(TZ_ET).strftime("%m-%d %H:%M ET")


def format_utc_iso(dt: datetime | None = None) -> str:
    """Format timestamp in UTC as 'YYYY-MM-DDTHH:MM:SSZ'.

    Naive ``datetime`` inputs are interpreted as UTC; ``None`` uses the current UTC time.
    """
    return _to_utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


SCHEDULE_BASELINE_CRON = "13 */2 * * *"
SCHEDULE_ACTIVE_ODD_CRON = "13 1,3,5,7,9,11,13,15,17,19,21,23 * * *"
SCHEDULE_CROSS_MARKET_CRON = "40 6,8 * * 1-5"
SCHEDULE_SESSION_20M_CRON = "23 4-15 * * 1-5"
SCHEDULE_ACTIVE_HALF_HOUR_CRON = "43 4-8,10-19 * * 1-5"
SCHEDULE_REBALANCE_CRON = "32 13,16 * * 1-5"


@dataclass(frozen=True)
class ScheduleSlotDecision:
    """Resolved CI schedule trigger decision (stdlib-only for pre-install step)."""

    run: bool
    catchup_rebalance: bool
    session: Literal["NIGHT_SESSION", "TRANSITION_PAUSE", "PRE_MARKET", "INTRADAY", "AFTER_HOURS", "OFF_HOURS", "HOLIDAY"]
    window: Literal[
        "HOLIDAY_LOCK",
        "INTRADAY_LOCK",
        "POST_CLOSE_SETTLE",
        "REBALANCE_WINDOW",
        "PRE_MARKET",
        "NIGHT_SESSION",
        "OFF_HOURS",
    ]
    reason: str


def resolve_research_schedule(
    event_name: str,
    schedule: str,
    dt: datetime | None = None,
) -> ScheduleSlotDecision:
    """Resolve whether a CI trigger should execute and whether delayed rebalance catchup applies.

    Naive ``datetime`` inputs are interpreted as UTC; ``None`` uses the current UTC time.
    """
    now_utc = _to_utc(dt)
    et = now_utc.astimezone(TZ_ET)
    session = get_market_session(now_utc)
    window = get_research_window(now_utc)
    sched = (schedule or "").strip()

    if event_name == "workflow_dispatch":
        return ScheduleSlotDecision(True, False, session, window, "workflow_dispatch")

    if sched in {"43 4-8,10-15 * * 1-5", SCHEDULE_SESSION_20M_CRON, "38 9 * * 1-5"}:
        return ScheduleSlotDecision(session in {"PRE_MARKET", "INTRADAY"}, False, session, window, "session_rotation")

    if sched == SCHEDULE_ACTIVE_HALF_HOUR_CRON:
        return ScheduleSlotDecision(
            session in {"NIGHT_SESSION", "PRE_MARKET", "INTRADAY", "AFTER_HOURS"},
            False,
            session,
            window,
            "active_half_hour",
        )

    if sched == SCHEDULE_BASELINE_CRON:
        return ScheduleSlotDecision(True, False, session, window, "baseline_2h")

    if sched == SCHEDULE_CROSS_MARKET_CRON:
        if is_us_equity_and_futures_closed(now_utc):
            return ScheduleSlotDecision(False, False, session, window, "holiday_closed_skip")
        return ScheduleSlotDecision(True, False, session, window, "cross_market_close_open")

    if sched == SCHEDULE_REBALANCE_CRON:
        if not is_us_trading_day(et.date()):
            return ScheduleSlotDecision(False, False, session, window, "non_trading_day")
        if window == "REBALANCE_WINDOW":
            return ScheduleSlotDecision(True, False, session, window, "rebalance_window")
        close_h = get_market_close(et.date()).hour
        # Tolerate up to ~133 min of CI cron queue delay after close_h:32 ET,
        # while ending strictly before 16:32 ET on 13:00 ET early-close days.
        if time(close_h + 1, 0) <= et.time() < time(close_h + 2, 45):
            return ScheduleSlotDecision(True, True, session, window, "rebalance_catchup")
        return ScheduleSlotDecision(False, False, session, window, "outside_rebalance_window")

    if session in {"NIGHT_SESSION", "PRE_MARKET", "INTRADAY", "AFTER_HOURS"}:
        return ScheduleSlotDecision(True, False, session, window, "active_us_hourly")
    return ScheduleSlotDecision(False, False, session, window, "off_hours_skip")


_COHR_CORP_ALIAS_RE = re.compile(r"(?:相干公司|美国相干|相干集团|相干光电)")
_COHR_PAREN_AFTER_RE = re.compile(r"(\bCOHR\s*[（(]\s*)相干(\s*[）)])", re.IGNORECASE)
_COHR_PAREN_BEFORE_RE = re.compile(r"(?<![毫不互])相干(\s*[（(]\s*COHR\s*[）)])", re.IGNORECASE)
_COHR_BEFORE_ADJ_RE = re.compile(r"(?<![毫不互])相干([\s·/-]*COHR\b)", re.IGNORECASE)
_COHR_AFTER_ADJ_RE = re.compile(r"(\bCOHR(?:\s*[:：]\s*|\s*))相干(?![光模通激])", re.IGNORECASE)


def normalize_cohr_cn_name(text: str | None) -> str:
    """Normalize legacy COHR Chinese aliases to 高意 without touching idioms or optical terms."""
    if not text:
        return ""
    s = str(text)
    if "相干" not in s or s.startswith(("http://", "https://")):
        return s
    s = _COHR_CORP_ALIAS_RE.sub("高意", s)
    s = _COHR_PAREN_AFTER_RE.sub(r"\1高意\2", s)
    s = _COHR_PAREN_BEFORE_RE.sub(r"高意\1", s)
    s = _COHR_BEFORE_ADJ_RE.sub(r"高意\1", s)
    s = _COHR_AFTER_ADJ_RE.sub(r"\1高意", s)
    return s


def normalize_cohr_payload(obj: Any) -> Any:
    """Recursively normalize COHR Chinese aliases across JSON-serializable payloads."""
    if isinstance(obj, str):
        return normalize_cohr_cn_name(obj)
    if isinstance(obj, list):
        return [normalize_cohr_payload(item) for item in obj]
    if isinstance(obj, dict):
        return {k: normalize_cohr_payload(v) for k, v in obj.items()}
    return obj
