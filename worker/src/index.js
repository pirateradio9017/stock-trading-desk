import INDEX_HTML from "./spa_html.js";
import US_MARKET_CALENDAR from "./calendar_data.js";

const APP_VERSION = "2.0.0";
const RELEASE_MANIFEST_KEY = "release_manifest";
const CALENDAR_VERIFIED_START = String(US_MARKET_CALENDAR?.verified_range?.start || "2026-01-01");
const CALENDAR_VERIFIED_END = String(US_MARKET_CALENDAR?.verified_range?.end || "2028-12-31");
const EARLY_CLOSE_ET_DATES = new Set(
  Array.isArray(US_MARKET_CALENDAR?.early_close_dates) ? US_MARKET_CALENDAR.early_close_dates : []
);
const EXTRA_HOLIDAY_ET_DATES = new Set(Object.keys(US_MARKET_CALENDAR?.extra_holidays || {}));
const NIGHT_23H_EFFECTIVE_STR = String(
  US_MARKET_CALENDAR?.night_session_23h?.effective_start_et || "2026-12-06T21:00:00"
);
const NIGHT_23H_EFFECTIVE_WALL = (() => {
  const m = NIGHT_23H_EFFECTIVE_STR.match(/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/);
  if (!m) return Date.UTC(2026, 11, 6, 21, 0, 0);
  return Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]), Number(m[4]), Number(m[5]), 0);
})();
const CNBC_NIGHT_MKT_TYPES = new Set(["NIGHT_MKT", "OVERNIGHT", "OVERNIGHT_MKT", "24HR"]);
const CACHE_TTL_MS = 90_000;

const WORKER_CONFIG = {
  YAHOO_TIMEOUT_MS: 3500,
  WSCN_TIMEOUT_MS: 4000,
  YAHOO_CONCURRENCY: 8,
  MAX_YAHOO_FALLBACK_CALLS: 38,
  MAX_YAHOO_CRON_FALLBACK_CALLS: 32,
  LIVE_REFRESH_BUDGET_MS: 6500,
  LIVE_CRON_BUDGET_MS: 16_000,
  LIVE_FRESH_ACTIVE_MS: 12_000,
  LIVE_FRESH_NIGHT_MS: 20_000,
  LIVE_FRESH_IDLE_MS: CACHE_TTL_MS,
  LIVE_SWR_MAX_AGE_MS: 15 * 60_000,
  LIVE_STALE_WAIT_MS: 3500,
  LIVE_FORCE_WAIT_MS: 4500,
  LIVE_EDGE_MAX_SEC: 45,
  NEWS_FRESH_MS: 30_000,
  NEWS_SWR_MAX_AGE_MS: 15 * 60_000,
  NEWS_STALE_WAIT_MS: 2500,
  NEWS_FORCE_WAIT_MS: 4500,
  NEWS_EDGE_MAX_SEC: 120,
  STATE_FRESH_MS: 6_000,
  STATE_EDGE_MAX_SEC: 20,
  FALLBACK_COOLDOWN_SEC: 10,
  CRON_LIVE_ACTIVE_MS: 15 * 60_000,
  CRON_LIVE_IDLE_MS: 30 * 60_000,
  CRON_NEWS_ACTIVE_MS: 15 * 60_000,
  CRON_NEWS_IDLE_MS: 45 * 60_000,
  KV_LIVE_WRITE_MIN_MS: 210_000,
  KV_NEWS_WRITE_MIN_MS: 110_000,
  RESEARCH_ACTIVE_MAX_AGE_MS: 20 * 60_000,
  RESEARCH_NIGHT_MAX_AGE_MS: 30 * 60_000,
  RESEARCH_WEEKDAY_IDLE_MAX_AGE_MS: 55 * 60_000,
  RESEARCH_IDLE_MAX_AGE_MS: 115 * 60_000,
  DISPATCH_COOLDOWN_MS: 12 * 60_000,
  DISPATCH_TIMEOUT_MS: 8000,
  VPS_PROXY_TIMEOUT_MS: 12_000,
  GITHUB_REPO: "pirateradio9017/stock-trading-desk",
  GITHUB_WORKFLOW: "pipeline.yml",
  GITHUB_REF: "main",
  CNBC_TIMEOUT_MS: 3500,
  NASDAQ_TIMEOUT_MS: 4500,
  NASDAQ_BUDGET_MS: 8000,
  NASDAQ_CONCURRENCY: 6,
  SESSION_ROTATION_FRESH_MS: 15_000,
};

const ROTATION_THEMES_EDGE = [
  ["量子计算与加密安全", ["IONQ", "RGTI", "QBTS", "QUBT", "ARQQ"]],
  ["网络安全与零信任", ["CRWD", "PANW", "NET", "FTNT", "ZS", "S"]],
  ["晶圆制造与半导体设备", ["TSM", "ASML"]],
  ["光模块与高速互联", ["COHR", "LITE", "MRVL"]],
  ["芯片设计与计算", ["AMD", "NVDA", "AVGO"]],
  ["存储与数据中心硬件", ["MU", "WDC", "STX"]],
  ["云算力基础设施", ["NBIS", "CRWV", "IREN"]],
  ["企业软件与AI应用", ["PLTR", "SNOW", "CRM", "NOW", "DDOG"]],
  ["大型科技平台", ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA"]],
  ["核电与先进核能", ["CEG", "OKLO", "SMR", "CCJ"]],
  ["公用事业与发电", ["XLU", "VST", "GEV", "VRT"]],
  ["商业航天与国防军工", ["LMT", "RTX", "RKLB", "ASTS", "KTOS"]],
  ["黄金与贵金属矿企", ["GLD", "GDX", "NEM"]],
  ["工业金属与战略矿产", ["FCX", "MP"]],
  ["生物医药与创新药", ["LLY", "MRNA", "XBI", "IBB"]],
  ["银行与资本市场", ["XLF", "JPM", "BAC", "MS"]],
  ["能源与油气生产", ["XLE", "XOM", "CVX", "OXY"]],
  ["住宅建筑与开发", ["ITB", "XHB", "DHI", "LEN"]],
  ["数字资产相关股票", ["COIN", "MSTR"]],
];

const ROTATION_ETF_SYMS = new Set([
  "SPY", "ITB", "XHB", "XLF", "KBE", "XLE", "XOP", "XLU", "GLD", "GDX", "XBI", "IBB", "VXUS", "AGG", "BIL",
]);
const ROTATION_SYMBOLS_EDGE = Array.from(
  new Set(["SPY", "KBE", "XOP", ...ROTATION_THEMES_EDGE.flatMap(([, syms]) => syms)])
);
const CNBC_SESSION_SYMBOLS = Array.from(
  new Set([
    ...ROTATION_SYMBOLS_EDGE,
    "QQQ", "TLT", "XLP", "SOXX", "SMH", "AAPL", "LMT", "HYG", "LQD", "GLD",
    "MU", "ANET", "GEV", "CEG", "SNOW", "CRM", "PLTR", "DHI", "RTX",
    "SNPS", "KMI", "APP", "ADBE", "ORCL", "VXUS", "AGG", "BIL",
  ])
);
const CNBC_MACRO_MAP = [
  ["^GSPC", ".SPX"],
  ["^IXIC", ".IXIC"],
  ["^VIX", ".VIX"],
  ["^VIX3M", ".VIX3M"],
  ["^MOVE", ".MOVE"],
  ["^TNX", "US10Y"],
  ["^FVX", "US5Y"],
  ["^IRX", "US3M"],
  ["BTC-USD", "BTC.CM="],
  ["GC=F", "@GC.1"],
  ["SI=F", "@SI.1"],
  ["HG=F", "@HG.1"],
  ["BZ=F", "@LCO.1"],
  ["CL=F", "@CL.1"],
  ["JPY=X", "JPY="],
  ["DX-Y.NYB", ".DXY"],
  ["ES=F", "@SP.1"],
  ["NQ=F", "@ND.1"],
  ["^N225", ".N225"],
  ["^KS11", ".KS11"],
  ["^TWII", ".TWII"],
  ["^HSI", ".HSI"],
  ["000001.SS", ".SSEC"],
  ["2330.TW", "2330-TW"],
  ["^GDAXI", ".GDAXI"],
  ["^STOXX50E", ".STOXX50E"],
  ["ASML.AS", "ASML-NL"],
];
const CNBC_TO_CANONICAL = new Map([
  ...CNBC_SESSION_SYMBOLS.map((s) => [s, s]),
  ...CNBC_MACRO_MAP.map(([canon, cnbc]) => [cnbc, canon]),
]);
const LIVE_NAME_MAP = new Map();
const MONTHS_EN = {
  jan: 1, feb: 2, mar: 3, apr: 4, may: 5, jun: 6,
  jul: 7, aug: 8, sep: 9, oct: 10, nov: 11, dec: 12,
};

const LIVE_SYMBOLS = [
  ["^GSPC", "标普500"],
  ["^IXIC", "纳斯达克"],
  ["^VIX", "恐慌指数 VIX"],
  ["^MOVE", "美债波动率 MOVE"],
  ["^TNX", "10Y 美债收益率"],
  ["BTC-USD", "比特币"],
  ["GC=F", "黄金"],
  ["SI=F", "白银"],
  ["HG=F", "COMEX 铜"],
  ["BZ=F", "布伦特原油"],
  ["JPY=X", "美元/日元"],
  ["QQQ", "纳指100 ETF"],
  ["TLT", "20Y+美债 ETF"],
  ["XLP", "必需消费 ETF"],
  ["XLE", "能源 ETF"],
  ["XLU", "公用事业 ETF"],
  ["NVDA", "英伟达"],
  ["AVGO", "博通"],
  ["AMD", "超威半导体"],
  ["LITE", "Lumentum"],
  ["SOXX", "半导体 ETF"],
  ["SMH", "半导体龙头 ETF"],
  ["ASML", "阿斯麦"],
  ["ITB", "房屋建筑 ETF"],
  ["AAPL", "苹果"],
  ["IREN", "IREN"],
  ["NBIS", "Nebius"],
  ["CRWV", "CoreWeave"],
  ["COIN", "Coinbase"],
  ["MSTR", "Strategy"],
  ["HYG", "高收益债 ETF"],
  ["LQD", "投资级债 ETF"],
  ["DX-Y.NYB", "美元指数 DXY"],
  ["CL=F", "WTI 原油"],
  ["XLF", "金融 ETF"],
  ["SPY", "标普500 ETF"],
  ["GLD", "黄金 ETF"],
  ["TSM", "台积电"],
  ["LMT", "洛克希德·马丁"],
  ["VST", "Vistra Energy"],
  ["MU", "美光科技"],
  ["MRVL", "迈威尔科技"],
  ["ANET", "Arista Networks"],
  ["GEV", "GE Vernova"],
  ["CEG", "Constellation Energy"],
  ["SNOW", "Snowflake"],
  ["CRM", "Salesforce"],
  ["PLTR", "Palantir"],
  ["DHI", "霍顿房屋"],
  ["RTX", "雷神技术"],
  ["COHR", "高意"],
  ["XHB", "住宅建筑 ETF"],
  ["IONQ", "IonQ量子"],
  ["RGTI", "Rigetti量子"],
  ["QBTS", "D-Wave量子"],
  ["QUBT", "Quantum Computing"],
  ["ARQQ", "Arqit量子安全"],
  ["CRWD", "CrowdStrike"],
  ["PANW", "派拓网络"],
  ["NET", "Cloudflare"],
  ["FTNT", "飞塔信息"],
  ["ZS", "Zscaler"],
  ["S", "SentinelOne"],
  ["WDC", "西部数据"],
  ["STX", "希捷科技"],
  ["NOW", "ServiceNow"],
  ["DDOG", "Datadog"],
  ["MSFT", "微软"],
  ["AMZN", "亚马逊"],
  ["GOOGL", "谷歌"],
  ["META", "Meta"],
  ["TSLA", "特斯拉"],
  ["OKLO", "Oklo核电"],
  ["SMR", "NuScale核电"],
  ["CCJ", "Cameco铀业"],
  ["RKLB", "Rocket Lab"],
  ["ASTS", "AST太空移动"],
  ["KTOS", "Kratos防务"],
  ["GDX", "金矿商 ETF"],
  ["NEM", "纽蒙特矿业"],
  ["FCX", "自由港铜金"],
  ["MP", "MP稀土材料"],
  ["LLY", "礼来制药"],
  ["MRNA", "Moderna"],
  ["XBI", "生物科技 ETF"],
  ["IBB", "纳指生科 ETF"],
  ["JPM", "摩根大通"],
  ["BAC", "美国银行"],
  ["MS", "摩根士丹利"],
  ["XOM", "埃克森美孚"],
  ["CVX", "雪佛龙"],
  ["OXY", "西方石油"],
  ["LEN", "莱纳建筑"],
  ["VRT", "Vertiv液冷电源"],
  ["KBE", "银行 ETF"],
  ["XOP", "油气勘探 ETF"],
  ["SNPS", "新思科技"],
  ["KMI", "金德摩根"],
  ["APP", "AppLovin"],
  ["ADBE", "Adobe"],
  ["ORCL", "甲骨文"],
  ["^FVX", "5Y 美债收益率"],
  ["VXUS", "除美全球股票 ETF"],
  ["AGG", "美国综合债 ETF"],
  ["BIL", "1-3月短债现金 ETF"],
  ["^VIX3M", "3M 隐含波动率 VIX3M"],
  ["^IRX", "13周美债收益率"],
  ["ES=F", "标普500期货"],
  ["NQ=F", "纳指100期货"],
  ["^N225", "日经225"],
  ["^KS11", "韩国 KOSPI"],
  ["^TWII", "台湾加权"],
  ["^HSI", "恒生指数"],
  ["000001.SS", "上证指数"],
  ["2330.TW", "台积电台股(TWD)"],
  ["000660.KS", "SK海力士(KRW)"],
  ["005930.KS", "三星电子(KRW)"],
  ["^GDAXI", "德国 DAX"],
  ["^STOXX50E", "欧洲斯托克50"],
  ["ASML.AS", "阿斯麦欧股(EUR)"],
];

// Ribbon, hero KPI, and primary anchor tickers run in the first fetch waves.
const PRIORITY_LIVE_SYMBOLS = new Set([
  "ES=F",
  "NQ=F",
  "SPY",
  "QQQ",
  "^VIX",
  "^TNX",
  "BTC-USD",
  "^GSPC",
  "^IXIC",
  "NVDA",
  "AVGO",
  "TSM",
  "2330.TW",
  "ASML.AS",
  "^KS11",
  "^N225",
  "LMT",
  "XLE",
  "ITB",
  "ASML",
  "TLT",
  "GC=F",
  "CL=F",
  "XLU",
  "HYG",
  "LQD",
]);

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, If-None-Match",
  "Access-Control-Expose-Headers": "ETag, X-Desk-Cache, X-Edge-Cache, X-Spa-Etag, X-Worker-Build-Sha",
};

const VPS_EDGE_CACHE_TTL_SEC = {
  "/api/live": 4,
  "/api/state": 8,
  "/api/news": 15,
};

const SECURITY_HEADERS = {
  "X-Content-Type-Options": "nosniff",
  "Referrer-Policy": "strict-origin-when-cross-origin",
};

const CACHE_CONTROL_HTML = "public, max-age=0, must-revalidate, no-transform";
const CACHE_CONTROL_STATE = "no-cache, must-revalidate";
const CACHE_CONTROL_LIVE = "no-cache, must-revalidate";
const CACHE_CONTROL_NEWS = "no-cache, must-revalidate";

const ISOLATE_CACHE = new Map();
const IN_FLIGHT = new Map();
let cachedHtmlSha256 = null;
let cachedHtmlEtag = null;
let htmlEtagPromise = null;
let cachedHtmlGzip = null;
let htmlGzipPromise = null;

const ET_PARTS_FMT = new Intl.DateTimeFormat("en-US", {
  timeZone: "America/New_York",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  weekday: "short",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});

const ET_DATE_FMT = new Intl.DateTimeFormat("en-CA", {
  timeZone: "America/New_York",
});

function resetWorkerCaches() {
  ISOLATE_CACHE.clear();
  IN_FLIGHT.clear();
  ISOLATE_WATERMARK.clear();
  cachedHtmlSha256 = null;
  cachedHtmlEtag = null;
  htmlEtagPromise = null;
  cachedHtmlGzip = null;
  htmlGzipPromise = null;
}

function fnv1aHex(str) {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < str.length; i++) {
    const c = str.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= (c + i) & 0xffff;
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return `${str.length.toString(16)}-${(h1 >>> 0).toString(16).padStart(8, "0")}${(h2 >>> 0).toString(16).padStart(8, "0")}`;
}

function makeWeakEtag(prefix, body) {
  return `W/"${prefix}-${fnv1aHex(body)}"`;
}

async function computeSha256Hex16(text) {
  const bytes = new TextEncoder().encode(String(text || ""));
  const digestBuf = await crypto.subtle.digest("SHA-256", bytes);
  const arr = new Uint8Array(digestBuf);
  let hex = "";
  for (let i = 0; i < 8; i++) {
    hex += arr[i].toString(16).padStart(2, "0");
  }
  return hex;
}

async function ensureHtmlEtag() {
  if (cachedHtmlEtag) return cachedHtmlEtag;
  if (!htmlEtagPromise) {
    htmlEtagPromise = computeSha256Hex16(String(INDEX_HTML || ""))
      .then((sha16) => {
        cachedHtmlSha256 = sha16;
        cachedHtmlEtag = `W/"${sha16}"`;
        return cachedHtmlEtag;
      })
      .catch(() => {
        cachedHtmlSha256 = fnv1aHex(String(INDEX_HTML || "")).slice(0, 16);
        cachedHtmlEtag = `W/"${cachedHtmlSha256}"`;
        return cachedHtmlEtag;
      })
      .finally(() => {
        htmlEtagPromise = null;
      });
  }
  return htmlEtagPromise;
}

function getHtmlEtag() {
  if (cachedHtmlEtag) return cachedHtmlEtag;
  return makeWeakEtag("html", String(INDEX_HTML || ""));
}

function getHtmlSha256() {
  return cachedHtmlSha256 || "";
}

async function ensureHtmlGzip() {
  if (cachedHtmlGzip) return cachedHtmlGzip;
  if (typeof CompressionStream === "undefined") return null;
  if (!htmlGzipPromise) {
    htmlGzipPromise = (async () => {
      const rawBytes = new TextEncoder().encode(String(INDEX_HTML || ""));
      const stream = new Response(rawBytes).body.pipeThrough(new CompressionStream("gzip"));
      const buf = await new Response(stream).arrayBuffer();
      cachedHtmlGzip = new Uint8Array(buf);
      return cachedHtmlGzip;
    })()
      .catch(() => null)
      .finally(() => {
        htmlGzipPromise = null;
      });
  }
  return htmlGzipPromise;
}

function acceptsGzip(request) {
  const ae = String(request?.headers?.get("Accept-Encoding") || "").toLowerCase();
  if (!ae) return false;
  return ae.split(",").some((part) => {
    const [encRaw, ...params] = part.trim().split(";");
    if (encRaw.trim() !== "gzip") return false;
    for (const p of params) {
      const m = p.trim().match(/^q\s*=\s*([0-9.]+)$/);
      if (m && Number(m[1]) === 0) return false;
    }
    return true;
  });
}

function normalizeEtagValue(tag) {
  const trimmed = String(tag || "").trim();
  return trimmed.startsWith("W/") || trimmed.startsWith("w/")
    ? trimmed.slice(2).trim()
    : trimmed;
}

function etagMatches(ifNoneMatchHeader, etag) {
  if (!ifNoneMatchHeader || !etag) return false;
  const raw = String(ifNoneMatchHeader).trim();
  if (raw === "*") return true;
  const target = normalizeEtagValue(etag);
  return raw.split(",").some((part) => normalizeEtagValue(part) === target);
}

function getDefaultCache() {
  try {
    return typeof caches !== "undefined" && caches && caches.default ? caches.default : null;
  } catch (_) {
    return null;
  }
}

function buildCacheKey(requestUrl, canonicalPath) {
  const base = requestUrl ? new URL(requestUrl) : new URL("https://desk.local");
  base.pathname = canonicalPath;
  base.search = "";
  base.hash = "";
  return new Request(base.toString(), { method: "GET" });
}

function scheduleBackground(ctx, promise) {
  const safe = Promise.resolve(promise).catch(() => {});
  if (ctx && typeof ctx.waitUntil === "function") {
    ctx.waitUntil(safe);
  }
  return safe;
}

function singleFlight(key, taskFn) {
  const existing = IN_FLIGHT.get(key);
  if (existing) return existing;
  const promise = Promise.resolve()
    .then(taskFn)
    .finally(() => {
      if (IN_FLIGHT.get(key) === promise) {
        IN_FLIGHT.delete(key);
      }
    });
  IN_FLIGHT.set(key, promise);
  return promise;
}

async function raceWithDeadline(promise, timeoutMs, fallbackValue) {
  let timer = null;
  const timeoutPromise = new Promise((resolve) => {
    timer = setTimeout(() => resolve({ timedOut: true, value: fallbackValue }), timeoutMs);
  });
  try {
    return await Promise.race([
      promise.then(
        (value) => ({ timedOut: false, value }),
        () => ({ timedOut: true, value: fallbackValue })
      ),
      timeoutPromise,
    ]);
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

async function getCachedPayload(cacheKey, keyName) {
  const nowMs = Date.now();
  const mem = ISOLATE_CACHE.get(keyName);
  if (mem) {
    if (nowMs <= mem.expiresAt) {
      return { ...mem, layer: "MEM" };
    }
    ISOLATE_CACHE.delete(keyName);
  }

  const cache = getDefaultCache();
  if (!cache || !cacheKey) return null;
  try {
    const hit = await cache.match(cacheKey);
    if (!hit) return null;
    const body = await hit.text();
    const data = JSON.parse(body);
    const cachedAt = Number(hit.headers.get("X-Desk-Cached-At")) || nowMs;
    const ttlSec = Number(hit.headers.get("X-Desk-Edge-Ttl")) || 60;
    const isFallback = hit.headers.get("X-Desk-Fallback") === "1";
    const etag = hit.headers.get("ETag") || makeWeakEtag(keyName, body);
    const expiresAt = cachedAt + ttlSec * 1000;
    if (nowMs > expiresAt) return null;
    const entry = { data, body, etag, cachedAt, expiresAt, isFallback };
    ISOLATE_CACHE.set(keyName, entry);
    return { ...entry, layer: "EDGE" };
  } catch (_) {
    return null;
  }
}

async function putCachedPayload(cacheKey, keyName, data, maxEdgeSec, ctx, isFallback = false) {
  // M5: Never allow a delayed older refresh to regress an already-newer cached payload in isolate/edge cache.
  const prevMem = ISOLATE_CACHE.get(keyName);
  if (
    prevMem &&
    prevMem.data &&
    (keyName === "live" || keyName === "news") &&
    comparePayloadOrder(keyName, data, prevMem.data) < 0
  ) {
    return prevMem;
  }
  const cachedAt = Date.now();
  const body = JSON.stringify(data);
  const etag = makeWeakEtag(keyName, body);
  const ttlSec = Math.max(1, Number(maxEdgeSec) || 60);
  const entry = {
    data,
    body,
    etag,
    cachedAt,
    expiresAt: cachedAt + ttlSec * 1000,
    isFallback: Boolean(isFallback),
  };
  ISOLATE_CACHE.set(keyName, entry);

  const cache = getDefaultCache();
  if (cache && cacheKey) {
    try {
      const headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": `public, max-age=${ttlSec}`,
        "ETag": etag,
        "X-Desk-Cached-At": String(cachedAt),
        "X-Desk-Edge-Ttl": String(ttlSec),
      };
      if (isFallback) headers["X-Desk-Fallback"] = "1";
      const resp = new Response(body, { status: 200, headers });
      const putPromise = cache.put(cacheKey, resp);
      if (ctx && typeof ctx.waitUntil === "function") {
        ctx.waitUntil(Promise.resolve(putPromise).catch(() => {}));
      } else {
        await Promise.resolve(putPromise).catch(() => {});
      }
    } catch (_) {
      // Cache API errors must never fail responses.
    }
  }
  return entry;
}

function jsonResponse(data, statusOrOpts = 200) {
  const opts = typeof statusOrOpts === "number" ? { status: statusOrOpts } : (statusOrOpts || {});
  const status = opts.status ?? 200;
  const cacheControl = opts.cacheControl || "no-store";
  const request = opts.request || null;
  const method = opts.method || (request ? request.method : "GET");
  let payloadData = data;
  if (status >= 400 && opts.preSerializedBody === undefined && data && typeof data === "object" && !Array.isArray(data)) {
    if (data.detail && !data.error) payloadData = { ...data, error: data.detail };
    else if (data.error && !data.detail) payloadData = { ...data, detail: data.error };
  }
  const body = opts.preSerializedBody !== undefined ? opts.preSerializedBody : JSON.stringify(payloadData);
  const etag = opts.etag || (status === 200 && cacheControl !== "no-store" ? makeWeakEtag(opts.etagPrefix || "json", body) : null);

  const headers = {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": cacheControl,
    "X-Spa-Etag": getHtmlEtag(),
    "X-Worker-Build-Sha": String(opts.workerBuildSha || APP_VERSION),
    ...SECURITY_HEADERS,
    ...CORS_HEADERS,
  };
  if (etag) headers["ETag"] = etag;
  if (opts.cacheStatus) headers["X-Desk-Cache"] = opts.cacheStatus;
  if (opts.proxyStatus) headers["X-Desk-Proxy"] = opts.proxyStatus;

  if (
    status === 200 &&
    etag &&
    cacheControl !== "no-store" &&
    request &&
    etagMatches(request.headers.get("If-None-Match"), etag)
  ) {
    headers["X-Desk-Cache"] = opts.cacheStatus ? `${opts.cacheStatus}-304` : "304";
    return new Response(null, { status: 304, headers });
  }

  return new Response(method === "HEAD" ? null : body, { status, headers });
}

function isForce(url) {
  const f = (url.searchParams.get("force") || "").trim().toLowerCase();
  return f === "1" || f === "true" || f === "yes" || f === "on";
}

function formatUtcIso(date = new Date()) {
  return date.toISOString().replace(/\.\d{3}Z$/, "Z");
}

function formatCnTimestamp(date = new Date()) {
  const cn = new Date(date.getTime() + 8 * 3600_000);
  const y = cn.getUTCFullYear();
  const m = String(cn.getUTCMonth() + 1).padStart(2, "0");
  const d = String(cn.getUTCDate()).padStart(2, "0");
  const hh = String(cn.getUTCHours()).padStart(2, "0");
  const mm = String(cn.getUTCMinutes()).padStart(2, "0");
  const ss = String(cn.getUTCSeconds()).padStart(2, "0");
  return `${y}/${m}/${d} ${hh}:${mm}:${ss} UTC+8`;
}

function formatCnNewsDate(date = new Date()) {
  const cn = new Date(date.getTime() + 8 * 3600_000);
  const y = cn.getUTCFullYear();
  const m = String(cn.getUTCMonth() + 1).padStart(2, "0");
  const d = String(cn.getUTCDate()).padStart(2, "0");
  const hh = String(cn.getUTCHours()).padStart(2, "0");
  const mm = String(cn.getUTCMinutes()).padStart(2, "0");
  return `${y}-${m}-${d} ${hh}:${mm} UTC+8`;
}

function getEtParts(date = new Date()) {
  const map = {};
  for (const part of ET_PARTS_FMT.formatToParts(date)) {
    map[part.type] = part.value;
  }
  return {
    year: Number(map.year),
    month: Number(map.month),
    day: Number(map.day),
    weekday: map.weekday,
    hour: Number(map.hour === "24" ? "0" : map.hour),
    minute: Number(map.minute),
    mm: map.month,
    dd: map.day,
    hh: map.hour === "24" ? "00" : map.hour,
    min: map.minute,
  };
}

function easterSundayUtc(year) {
  const a = year % 19;
  const b = Math.floor(year / 100);
  const c = year % 100;
  const d = Math.floor(b / 4);
  const e = b % 4;
  const f = Math.floor((b + 8) / 25);
  const g = Math.floor((b - f + 1) / 3);
  const h = (19 * a + b - d - g + 15) % 30;
  const i = Math.floor(c / 4);
  const k = c % 4;
  const ell = (32 + 2 * e + 2 * i - h - k) % 7;
  const m = Math.floor((a + 11 * h + 22 * ell) / 451);
  const month = Math.floor((h + ell - 7 * m + 114) / 31);
  const day = ((h + ell - 7 * m + 114) % 31) + 1;
  return new Date(Date.UTC(year, month - 1, day));
}

function formatEtIsoDate(year, month, day) {
  return `${year}-${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
}

function isDateInVerifiedCalendarRange(year, month, day) {
  const iso = formatEtIsoDate(year, month, day);
  return iso >= CALENDAR_VERIFIED_START && iso <= CALENDAR_VERIFIED_END;
}

function getMarketCloseMinutesEt(year, month, day) {
  return EARLY_CLOSE_ET_DATES.has(formatEtIsoDate(year, month, day)) ? 13 * 60 : 16 * 60;
}

function getNyseHolidayNameEt(year, month, day) {
  const d = new Date(Date.UTC(year, month - 1, day));
  const wd = d.getUTCDay();
  if (wd === 0 || wd === 6) return null;
  const iso = formatEtIsoDate(year, month, day);
  if (EXTRA_HOLIDAY_ET_DATES.has(iso)) {
    return String(US_MARKET_CALENDAR?.extra_holidays?.[iso] || "NYSE Special Holiday");
  }
  const observed = (m, dy) => {
    const dt = new Date(Date.UTC(year, m - 1, dy));
    if (dt.getUTCDay() === 6) dt.setUTCDate(dt.getUTCDate() - 1);
    else if (dt.getUTCDay() === 0) dt.setUTCDate(dt.getUTCDate() + 1);
    return `${dt.getUTCFullYear()}-${dt.getUTCMonth() + 1}-${dt.getUTCDate()}`;
  };
  const nthWeekday = (m, targetWd, n) => {
    const first = new Date(Date.UTC(year, m - 1, 1));
    const off = (targetWd - first.getUTCDay() + 7) % 7;
    const dy = 1 + off + (n - 1) * 7;
    return `${year}-${m}-${dy}`;
  };
  const lastWeekday = (m, targetWd) => {
    const last = new Date(Date.UTC(year, m, 0));
    const off = (last.getUTCDay() - targetWd + 7) % 7;
    return `${year}-${m}-${last.getUTCDate() - off}`;
  };
  const goodFriday = easterSundayUtc(year);
  goodFriday.setUTCDate(goodFriday.getUTCDate() - 2);
  const gfKey = `${goodFriday.getUTCFullYear()}-${goodFriday.getUTCMonth() + 1}-${goodFriday.getUTCDate()}`;

  const key = `${year}-${month}-${day}`;
  const map = new Map([
    [observed(1, 1), "New Year's Day"],
    [nthWeekday(1, 1, 3), "Martin Luther King Jr. Day"],
    [nthWeekday(2, 1, 3), "Washington's Birthday"],
    [gfKey, "Good Friday"],
    [lastWeekday(5, 1), "Memorial Day"],
    [observed(7, 4), "Independence Day"],
    [nthWeekday(9, 1, 1), "Labor Day"],
    [nthWeekday(11, 4, 4), "Thanksgiving Day"],
    [observed(12, 25), "Christmas Day"],
  ]);
  if (year >= 2022) {
    map.set(observed(6, 19), "Juneteenth National Independence Day");
  }
  return map.get(key) || null;
}

function isNyseHolidayEt(year, month, day) {
  return getNyseHolidayNameEt(year, month, day) !== null;
}

function is23hTradingActiveEt(etParts) {
  const wall = Date.UTC(etParts.year, etParts.month - 1, etParts.day, etParts.hour, etParts.minute, 0);
  return wall >= NIGHT_23H_EFFECTIVE_WALL;
}

function addCalendarDaysEt(year, month, day, delta) {
  const dt = new Date(Date.UTC(year, month - 1, day + delta));
  return {
    year: dt.getUTCFullYear(),
    month: dt.getUTCMonth() + 1,
    day: dt.getUTCDate(),
    weekdayNum: dt.getUTCDay(),
  };
}

function isUsTradingDayEt(year, month, day) {
  const dt = new Date(Date.UTC(year, month - 1, day));
  const wd = dt.getUTCDay();
  if (wd === 0 || wd === 6) return false;
  return !isNyseHolidayEt(year, month, day);
}

function getLastUsTradingDayEt(year, month, day) {
  let cur = { year, month, day };
  for (let i = 0; i < 10; i++) {
    if (isUsTradingDayEt(cur.year, cur.month, cur.day)) {
      return formatEtIsoDate(cur.year, cur.month, cur.day);
    }
    cur = addCalendarDaysEt(cur.year, cur.month, cur.day, -1);
  }
  return formatEtIsoDate(year, month, day);
}

function getUsTradeDateEt(date = new Date()) {
  const et = getEtParts(date);
  if (is23hTradingActiveEt(et) && et.hour >= 21) {
    const next = addCalendarDaysEt(et.year, et.month, et.day, 1);
    if (isUsTradingDayEt(next.year, next.month, next.day)) {
      return formatEtIsoDate(next.year, next.month, next.day);
    }
  }
  return formatEtIsoDate(et.year, et.month, et.day);
}

function detectMarketSession(date = new Date()) {
  const et = getEtParts(date);
  const etShort = `${et.mm}-${et.dd} ${et.hh}:${et.min} ET`;
  const calendarVerified = isDateInVerifiedCalendarRange(et.year, et.month, et.day);
  const mins = et.hour * 60 + et.minute;
  if (is23hTradingActiveEt(et)) {
    if (mins >= 21 * 60) {
      const next = addCalendarDaysEt(et.year, et.month, et.day, 1);
      return {
        marketSession: isUsTradingDayEt(next.year, next.month, next.day) ? "NIGHT_SESSION" : "OFF_HOURS",
        updatedAtEt: etShort,
        calendarVerified,
      };
    }
    if (mins < 4 * 60) {
      if (isNyseHolidayEt(et.year, et.month, et.day)) {
        return { marketSession: "HOLIDAY", updatedAtEt: etShort, calendarVerified };
      }
      return {
        marketSession: isUsTradingDayEt(et.year, et.month, et.day) ? (mins >= 235 ? "TRANSITION_PAUSE" : "NIGHT_SESSION") : "OFF_HOURS",
        updatedAtEt: etShort,
        calendarVerified,
      };
    }
  }
  if (isNyseHolidayEt(et.year, et.month, et.day)) {
    return { marketSession: "HOLIDAY", updatedAtEt: etShort, calendarVerified };
  }
  if (et.weekday === "Sat" || et.weekday === "Sun") {
    return { marketSession: "OFF_HOURS", updatedAtEt: etShort, calendarVerified };
  }
  if (mins >= 240 && mins < 570) return { marketSession: "PRE_MARKET", updatedAtEt: etShort, calendarVerified };
  const close = getMarketCloseMinutesEt(et.year, et.month, et.day);
  if (mins >= 570 && mins < close) return { marketSession: "INTRADAY", updatedAtEt: etShort, calendarVerified };
  if (mins >= close && mins < (close === 780 ? 1020 : 1200)) return { marketSession: "AFTER_HOURS", updatedAtEt: etShort, calendarVerified };
  return { marketSession: "OFF_HOURS", updatedAtEt: etShort, calendarVerified };
}

function isActiveMarketSession(date = new Date()) {
  const s = detectMarketSession(date).marketSession;
  return s === "PRE_MARKET" || s === "INTRADAY" || s === "AFTER_HOURS";
}

function isUsCashOvernightSymbol(sym) {
  const s = String(sym || "").trim().toUpperCase();
  if (!s || /[\^=.]/.test(s) || s.endsWith("-USD")) return false;
  return true;
}

function extractYahooOvernightQuote(meta, regPrice, nowIso) {
  if (!meta || typeof meta !== "object" || regPrice === null || regPrice <= 0) return null;
  if (!meta.hasPrePostMarketData) return null;
  const ovPx = finiteOrNull(meta.overnightMarketPrice);
  const ovTs = Number(meta.overnightMarketTime);
  let candPx = null;
  let tsUtc = nowIso;
  if (ovPx !== null && ovPx > 0) {
    candPx = ovPx;
    if (Number.isFinite(ovTs) && ovTs > 0) {
      const ovDt = new Date(ovTs * 1000);
      const nowMs = Date.parse(nowIso);
      if (Number.isFinite(ovDt.getTime()) && (!Number.isFinite(nowMs) || ovDt.getTime() <= nowMs + 30_000)) {
        tsUtc = formatUtcIso(ovDt);
      }
    }
  } else {
    const fdPx = finiteOrNull(meta.fulldayPrice);
    if (fdPx !== null && fdPx > 0) candPx = fdPx;
  }
  if (candPx === null) return null;
  const ratio = candPx / regPrice;
  if (ratio < 0.15 || ratio > 3.5) return null;
  // CRITICAL: Never trust Yahoo fulldayChangePercent (measures vs T-2 close before 03:55 ET and resets at 03:55 ET).
  const chg = ((candPx / regPrice) - 1) * 100;
  if (!Number.isFinite(chg) || Math.abs(chg) > MAX_EXTENDED_ABS_CHG_PCT) return null;
  const digits = candPx < 10 ? 4 : 2;
  return {
    price: roundOrNull(candPx, digits),
    chg: roundOrNull(chg, 2),
    tsUtc,
  };
}

function finiteOrNull(v) {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function roundOrNull(v, digits = 2) {
  const n = finiteOrNull(v);
  if (n === null) return null;
  const f = 10 ** digits;
  return Math.round(n * f) / f;
}

async function fetchJsonWithTimeout(url, options, timeoutMs) {
  let controller = null;
  let timer = null;
  let signal = null;
  if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
    signal = AbortSignal.timeout(timeoutMs);
  } else if (typeof AbortController !== "undefined") {
    controller = new AbortController();
    signal = controller.signal;
    timer = setTimeout(() => controller.abort(), timeoutMs);
  }
  try {
    const fetchOpts = signal ? { ...options, signal } : { ...options };
    const resp = await fetch(url, fetchOpts);
    if (!resp || !resp.ok) return null;
    return await resp.json();
  } catch (_) {
    return null;
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

async function mapWithConcurrency(items, concurrency, deadlineMs, workerFn) {
  const results = new Array(items.length).fill(null);
  let cursor = 0;
  const workerCount = Math.max(1, Math.min(concurrency, items.length));
  async function runWorker() {
    while (cursor < items.length) {
      if (deadlineMs && Date.now() >= deadlineMs) break;
      const idx = cursor++;
      try {
        results[idx] = await workerFn(items[idx], idx);
      } catch (_) {
        results[idx] = null;
      }
    }
  }
  await Promise.all(Array.from({ length: workerCount }, runWorker));
  return results;
}

async function fetchYahooSymbol(sym, name, nowIso, isPreMarketOverride) {
  const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(sym)}?range=3mo&interval=1d&includePrePost=true`;
  try {
    const payload = await fetchJsonWithTimeout(
      url,
      { headers: { "User-Agent": "Mozilla/5.0 StockTradingDesk/2.0" } },
      WORKER_CONFIG.YAHOO_TIMEOUT_MS
    );
    const res = payload?.chart?.result?.[0];
    if (!res) return null;
    const meta = res.meta || {};
    const timestamps = res.timestamp || [];
    const rawCloses = res.indicators?.quote?.[0]?.close || [];
    const seenDates = new Map();
    for (let i = 0; i < Math.min(timestamps.length, rawCloses.length); i++) {
      const c = finiteOrNull(rawCloses[i]);
      const ts = Number(timestamps[i]);
      if (c === null || c <= 0 || !Number.isFinite(ts)) continue;
      seenDates.set(ET_DATE_FMT.format(new Date(ts * 1000)), c);
    }
    const closes = Array.from(seenDates.entries())
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map((entry) => entry[1]);

    const price = finiteOrNull(meta.regularMarketPrice) ?? (closes.length ? closes[closes.length - 1] : null);
    // Prefer regularMarketChangePercent or closes[-2]; never rely on range-wide previous close.
    let chg = finiteOrNull(meta.regularMarketChangePercent);
    if (chg === null && price !== null) {
      const prevClose = closes.length >= 2
        ? closes[closes.length - 2]
        : (finiteOrNull(meta.regularMarketPreviousClose) ?? finiteOrNull(meta.previousClose));
      if (prevClose !== null && prevClose > 0) {
        chg = ((price / prevClose) - 1) * 100;
      }
    }
    const effSession = typeof isPreMarketOverride === "string"
      ? isPreMarketOverride.toUpperCase()
      : (typeof isPreMarketOverride === "boolean"
        ? (isPreMarketOverride ? "PRE_MARKET" : detectMarketSession(new Date(nowIso)).marketSession)
        : detectMarketSession(new Date(nowIso)).marketSession);
    const nowEtParts = getEtParts(new Date(nowIso));
    const nowEtDateStr = `${nowEtParts.year}-${nowEtParts.mm}-${nowEtParts.dd}`;

    // M6: Strict extended-hours session isolation (never fall back NIGHT / PRE / POST across sessions).
    let ahPrice = null;
    let ahChg = null;
    let ahTsUtc = null;
    let ahSession = null;
    let ahTradeDate = null;
    let ahSource = null;
    if (effSession === "NIGHT_SESSION") {
      if (isUsCashOvernightSymbol(sym)) {
        const extracted = extractYahooOvernightQuote(meta, price, nowIso);
        if (extracted) {
          ahPrice = extracted.price;
          ahChg = extracted.chg;
          ahTsUtc = extracted.tsUtc;
          ahSession = "NIGHT_SESSION";
          ahTradeDate = getUsTradeDateEt(new Date(nowIso));
          ahSource = "yahoo_overnight";
        }
      }
    } else if (effSession === "PRE_MARKET") {
      const prePx = finiteOrNull(meta.preMarketPrice);
      const preRawTs = Number(meta.preMarketTime);
      const preDt = Number.isFinite(preRawTs) && preRawTs > 0 ? new Date(preRawTs * 1000) : null;
      const preEt = preDt ? getEtParts(preDt) : null;
      const preDateStr = preEt ? `${preEt.year}-${preEt.mm}-${preEt.dd}` : null;
      if (prePx !== null && prePx > 0 && (!preDateStr || preDateStr === nowEtDateStr)) {
        ahPrice = prePx;
        ahChg = finiteOrNull(meta.preMarketChangePercent);
        ahTsUtc = preDt ? formatUtcIso(preDt) : null;
        ahSession = "PRE_MARKET";
        ahTradeDate = preDateStr;
        ahSource = "yahoo_v8";
      }
    } else if (effSession === "AFTER_HOURS" || effSession === "OFF_HOURS" || effSession === "HOLIDAY") {
      const postPx = finiteOrNull(meta.postMarketPrice);
      const postRawTs = Number(meta.postMarketTime);
      const postDt = Number.isFinite(postRawTs) && postRawTs > 0 ? new Date(postRawTs * 1000) : null;
      const postEt = postDt ? getEtParts(postDt) : null;
      const postDateStr = postEt ? `${postEt.year}-${postEt.mm}-${postEt.dd}` : null;
      const lastTdStr = getLastUsTradingDayEt(nowEtParts.year, nowEtParts.month, nowEtParts.day);
      const postAgeMs = postDt ? (new Date(nowIso).getTime() - postDt.getTime()) : 0;
      const postValid = !postDt || (
        (postDateStr === nowEtDateStr || postDateStr === lastTdStr)
        && postAgeMs >= -300_000
        && postAgeMs <= 4.5 * 86_400_000
      );
      if (postPx !== null && postPx > 0 && postValid) {
        ahPrice = postPx;
        ahChg = finiteOrNull(meta.postMarketChangePercent);
        ahTsUtc = postDt ? formatUtcIso(postDt) : null;
        ahSession = "AFTER_HOURS";
        ahTradeDate = postDateStr;
        ahSource = "yahoo_v8";
      }
    }
    if (ahChg === null && ahPrice !== null && price !== null && price > 0) {
      ahChg = ((ahPrice / price) - 1) * 100;
    }
    let r5 = null;
    if (closes.length >= 6 && closes[closes.length - 6] > 0) {
      const base = price !== null ? price : closes[closes.length - 1];
      r5 = ((base - closes[closes.length - 6]) / closes[closes.length - 6]) * 100;
    }
    let r20 = null;
    if (closes.length >= 21) {
      const idx20 = closes.length - 21;
      if (closes[idx20] > 0) {
        const base = price !== null ? price : closes[closes.length - 1];
        r20 = ((base - closes[idx20]) / closes[idx20]) * 100;
      }
    }
    const regTs = Number(meta.regularMarketTime);
    const sortedDates = Array.from(seenDates.keys()).sort();
    const quoteTs = Number.isFinite(regTs) && regTs > 0
      ? formatUtcIso(new Date(regTs * 1000))
      : (sortedDates.length ? sortedDates[sortedDates.length - 1] : nowIso);
    const priceDigits = price !== null && price < 10 ? 4 : 2;
    const ahDigits = ahPrice !== null && ahPrice < 10 ? 4 : 2;
    return {
      sym,
      name,
      price: roundOrNull(price, priceDigits),
      chg: roundOrNull(chg, 2),
      ahPrice: roundOrNull(ahPrice, ahDigits),
      ahChg: roundOrNull(ahChg, 2),
      ahSession,
      ahTradeDate,
      ahSource,
      r5: roundOrNull(r5, 2),
      r20: roundOrNull(r20, 2),
      source: "yahoo_v8",
      tsUtc: quoteTs,
      ahTsUtc,
    };
  } catch (_) {
    return null;
  }
}

function parseNasdaqEtTimestamp(raw) {
  const m = String(raw || "").trim().match(/^([A-Za-z]{3})\s+(\d{1,2}),\s+(\d{4})\s+(\d{1,2}):(\d{2})\s+(AM|PM)\s+ET$/i);
  if (!m) return null;
  const month = MONTHS_EN[m[1].toLowerCase()];
  const day = Number(m[2]);
  const year = Number(m[3]);
  let hour = Number(m[4]);
  const minute = Number(m[5]);
  const ampm = m[6].toUpperCase();
  if (!month || !day || !year || hour < 1 || hour > 12 || minute > 59) return null;
  if (ampm === "AM") {
    if (hour === 12) hour = 0;
  } else if (hour !== 12) {
    hour += 12;
  }
  let utcMs = Date.UTC(year, month - 1, day, hour + 5, minute, 0);
  const etCheck = getEtParts(new Date(utcMs));
  const desiredWall = Date.UTC(year, month - 1, day, hour, minute, 0);
  const actualWall = Date.UTC(etCheck.year, etCheck.month - 1, etCheck.day, etCheck.hour, etCheck.minute, 0);
  utcMs += desiredWall - actualWall;
  return new Date(utcMs);
}

function parseIsoTimestamp(raw) {
  const s = String(raw || "").trim();
  if (!s || !s.includes("T")) return null;
  const norm = s.replace(/([+-]\d{2})(\d{2})$/, "$1:$2");
  const ms = Date.parse(norm);
  return Number.isFinite(ms) ? new Date(ms) : null;
}

const MAX_EXTENDED_ABS_CHG_PCT = 250;
const MAX_ALIGNMENT_SPREAD_MS = 10 * 60_000;

function parsePctChangeVal(raw) {
  if (raw === null || raw === undefined || typeof raw === "boolean") return null;
  const cleaned = String(raw).replace(/[%,\s]/g, "").trim();
  if (!cleaned) return null;
  if (cleaned.toUpperCase() === "UNCH") return 0;
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : null;
}

function parsePosPriceVal(raw) {
  if (raw === null || raw === undefined || typeof raw === "boolean") return null;
  const cleaned = String(raw).replace(/[$,\s]/g, "").trim();
  if (!cleaned) return null;
  const n = Number(cleaned);
  return Number.isFinite(n) && n > 0 ? n : null;
}

function parseCnbcPrint(item, nowDate, session) {
  if (!item || typeof item !== "object") return null;
  const sym = String(item.symbol || "").trim().toUpperCase();
  if (!sym) return null;
  const regPx = parsePosPriceVal(item.last);
  let price = null;
  let change = null;
  let stamp = null;
  if (session === "NIGHT_SESSION") {
    const ext = item.ExtendedMktQuote;
    if (!ext || typeof ext !== "object") return null;
    const extType = String(ext.type || item.curmktstatus || "").trim().toUpperCase();
    if (!CNBC_NIGHT_MKT_TYPES.has(extType)) return null;
    price = parsePosPriceVal(ext.last);
    change = parsePctChangeVal(ext.change_pct);
    stamp = parseIsoTimestamp(ext.last_time);
    if (!stamp && ext.last_time_msec) {
      const ms = Number(ext.last_time_msec);
      if (Number.isFinite(ms) && ms > 1_000_000_000_000) stamp = new Date(ms);
    }
    if (price !== null && regPx !== null) {
      if (price / regPx > 3.5 || price / regPx < 0.15) return null;
      if (change === null) change = ((price / regPx) - 1) * 100;
    }
  } else if (session === "PRE_MARKET") {
    const ext = item.ExtendedMktQuote;
    if (!ext || typeof ext !== "object") return null;
    const extType = String(ext.type || item.curmktstatus || "").trim().toUpperCase();
    if (extType !== "PRE_MKT") return null;
    price = parsePosPriceVal(ext.last);
    change = parsePctChangeVal(ext.change_pct);
    stamp = parseIsoTimestamp(ext.last_time);
    if (!stamp && ext.last_time_msec) {
      const ms = Number(ext.last_time_msec);
      if (Number.isFinite(ms) && ms > 1_000_000_000_000) stamp = new Date(ms);
    }
    if (price !== null && regPx !== null && (price / regPx > 3.5 || price / regPx < 0.15)) return null;
  } else if (session === "INTRADAY") {
    const mktStatus = String(item.curmktstatus || "").trim().toUpperCase();
    if (mktStatus !== "REG_MKT") return null;
    price = regPx;
    change = parsePctChangeVal(item.change_pct);
    stamp = parseIsoTimestamp(item.last_time);
    if (!stamp && item.last_time_msec) {
      const ms = Number(item.last_time_msec);
      if (Number.isFinite(ms) && ms > 1_000_000_000_000) stamp = new Date(ms);
    }
  } else {
    return null;
  }
  if (price === null || change === null || !stamp || !Number.isFinite(stamp.getTime())) return null;
  if (Math.abs(change) > MAX_EXTENDED_ABS_CHG_PCT) return null;
  const sameTradeDate = session === "NIGHT_SESSION"
    ? getUsTradeDateEt(stamp) === getUsTradeDateEt(nowDate)
    : (() => {
        const nowEt = getEtParts(nowDate);
        const stampEt = getEtParts(stamp);
        return stampEt.year === nowEt.year && stampEt.month === nowEt.month && stampEt.day === nowEt.day;
      })();
  if (!sameTradeDate) return null;
  if (detectMarketSession(stamp).marketSession !== session) return null;
  const ageMs = nowDate.getTime() - stamp.getTime();
  if (ageMs < -30_000 || ageMs > 20 * 60_000) return null;
  return {
    sym,
    change: roundOrNull(change, 2),
    trade_utc: formatUtcIso(stamp),
    price: roundOrNull(price, price < 10 ? 4 : 2),
  };
}

function parseNasdaqPrint(sym, data, nowDate, session) {
  if (!data || typeof data !== "object") return null;
  const status = String(data.marketStatus || "").toLowerCase();
  const allowed = session === "PRE_MARKET" ? new Set(["pre-market"]) : new Set(["open", "market open"]);
  if (!allowed.has(status)) return null;
  const trade = data.primaryData;
  if (!trade || typeof trade !== "object") return null;
  const stamp = parseNasdaqEtTimestamp(trade.lastTradeTimestamp);
  if (!stamp || !Number.isFinite(stamp.getTime())) return null;
  const change = parsePctChangeVal(trade.percentageChange);
  const price = parsePosPriceVal(trade.lastSalePrice);
  if (change === null || price === null || Math.abs(change) > MAX_EXTENDED_ABS_CHG_PCT) return null;
  const nowEt = getEtParts(nowDate);
  const stampEt = getEtParts(stamp);
  if (stampEt.year !== nowEt.year || stampEt.month !== nowEt.month || stampEt.day !== nowEt.day) return null;
  if (detectMarketSession(stamp).marketSession !== session) return null;
  const ageMs = nowDate.getTime() - stamp.getTime();
  if (ageMs < -30_000 || ageMs > 20 * 60_000) return null;
  return {
    sym,
    change: roundOrNull(change, 2),
    trade_utc: formatUtcIso(stamp),
    price: roundOrNull(price, price < 10 ? 4 : 2),
  };
}

function selectEdgeAlignedMembers(base, candidates, minRequired = 2, maxSpreadMs = MAX_ALIGNMENT_SPREAD_MS) {
  if (!base) return [];
  const tBase = Date.parse(base.trade_utc);
  if (!Number.isFinite(tBase)) return [];
  const near = [];
  for (const p of candidates) {
    if (!p) continue;
    const t = Date.parse(p.trade_utc);
    if (Number.isFinite(t) && Math.abs(t - tBase) <= maxSpreadMs) {
      near.push([p, t]);
    }
  }
  if (near.length < minRequired) return [];

  const starts = new Set([tBase - maxSpreadMs]);
  for (const [, t] of near) {
    starts.add(Math.max(tBase - maxSpreadMs, Math.min(tBase, t)));
  }
  const sortedStarts = Array.from(starts).sort((a, b) => a - b);
  let bestSubset = [];
  let bestSpanMs = Infinity;
  for (const left of sortedStarts) {
    const right = left + maxSpreadMs;
    const subset = near.filter(([, t]) => t >= left && t <= right);
    if (subset.length < minRequired) continue;
    const allTs = [tBase, ...subset.map(([, t]) => t)];
    const spanMs = Math.max(...allTs) - Math.min(...allTs);
    if (subset.length > bestSubset.length || (subset.length === bestSubset.length && spanMs < bestSpanMs)) {
      bestSubset = subset;
      bestSpanMs = spanMs;
    }
  }
  return bestSubset.map(([p]) => p);
}

function robustThemeChange(changes) {
  const nums = (changes || []).filter((v) => typeof v === "number" && Number.isFinite(v));
  if (!nums.length) return 0;
  if (nums.length >= 3) {
    const sorted = [...nums].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    const median = sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
    const deviations = nums.map((v) => Math.abs(v - median));
    const maxDev = Math.max(...deviations);
    if (maxDev >= 15.0) {
      const dropIdx = deviations.indexOf(maxDev);
      const trimmed = nums.filter((_, idx) => idx !== dropIdx);
      if (trimmed.length > 0) {
        return trimmed.reduce((acc, v) => acc + v, 0) / trimmed.length;
      }
    }
  }
  return nums.reduce((acc, v) => acc + v, 0) / nums.length;
}

function compareEdgeSessionPrints(printsMap, nowDate, session) {
  const base = printsMap.get("SPY") || null;
  const themes = [];
  for (const [name, syms] of ROTATION_THEMES_EDGE) {
    const minReq = Math.min(2, syms.length);
    const candidates = syms.map((s) => printsMap.get(s) || null);
    const members = selectEdgeAlignedMembers(base, candidates, minReq);
    if (members.length < minReq) continue;
    const rawChange = robustThemeChange(members.map((p) => p.change));
    const change = roundOrNull(rawChange, 2) || 0;
    const excess = roundOrNull(rawChange - base.change, 2) || 0;
    const outperformers = members.filter((p) => p.change > base.change).length;
    themes.push({
      name,
      change,
      excess,
      outperformers,
      members,
    });
  }
  themes.sort((a, b) => (b.excess - a.excess) || a.name.localeCompare(b.name));
  return {
    session,
    sampled_utc: formatUtcIso(nowDate),
    benchmark: base,
    themes,
    universe: ROTATION_THEMES_EDGE.length,
  };
}

function selectEdgeFallbackSymbols(printsMap, rotation) {
  const resolved = new Set((rotation?.themes || []).map((t) => t.name));
  const urgent = [];
  const secondary = [];
  if (!printsMap.has("SPY")) urgent.push("SPY");
  for (const [name, syms] of ROTATION_THEMES_EDGE) {
    if (resolved.has(name)) continue;
    const have = syms.filter((s) => printsMap.has(s));
    const missing = syms.filter((s) => !printsMap.has(s));
    if (have.length >= 1) urgent.push(...missing);
    else secondary.push(...missing);
  }
  const dedupUrgent = Array.from(new Set(urgent));
  const merged = !rotation || rotation.themes.length < 6
    ? Array.from(new Set([...dedupUrgent, ...secondary]))
    : dedupUrgent;
  return merged.slice(0, 18);
}

function parseCnbcLiveQuote(item, canonicalSym, displayName, nowIso, isPreMarket) {
  if (!item || typeof item !== "object" || Number(item.code) !== 0) return null;
  const pxRaw = String(item.last || "").replace(/[$,%\s]/g, "");
  if (!pxRaw) return null;
  const price = Number(pxRaw);
  if (!Number.isFinite(price) || price <= 0) return null;
  const chgRawOrig = String(item.change_pct || "").trim().toUpperCase();
  const mktStatus = String(item.curmktstatus || "").trim().toUpperCase();
  const chgRaw = chgRawOrig.replace(/[%,\s]/g, "");
  const chgNum = chgRaw ? Number(chgRaw) : NaN;
  const chg = Number.isFinite(chgNum)
    ? chgNum
    : (chgRawOrig === "UNCH" && mktStatus === "REG_MKT" ? 0 : null);

  const effSession = typeof isPreMarket === "string"
    ? isPreMarket.toUpperCase()
    : (isPreMarket ? "PRE_MARKET" : detectMarketSession(new Date(nowIso)).marketSession);
  const nowEtParts = getEtParts(new Date(nowIso));
  const nowEtDateStr = `${nowEtParts.year}-${nowEtParts.mm}-${nowEtParts.dd}`;

  let ahPrice = null;
  let ahChg = null;
  let ahTsUtc = null;
  let ahSession = null;
  let ahTradeDate = null;
  let ahSource = null;
  const ext = item.ExtendedMktQuote;
  if (ext && typeof ext === "object" && effSession !== "INTRADAY") {
    const extType = String(ext.type || "").trim().toUpperCase();
    // M6: Strict session isolation — NIGHT_SESSION, PRE_MARKET, and same-day AFTER_HOURS never mix (clear on HOLIDAY).
    const extAllowed = effSession === "NIGHT_SESSION"
      ? CNBC_NIGHT_MKT_TYPES.has(extType)
      : (effSession === "PRE_MARKET" ? extType === "PRE_MKT" : (effSession === "HOLIDAY" ? false : extType === "POST_MKT"));
    const mappedSession = effSession === "NIGHT_SESSION"
      ? "NIGHT_SESSION"
      : (effSession === "PRE_MARKET" ? "PRE_MARKET" : "AFTER_HOURS");
    if (extAllowed) {
      const ep = parsePosPriceVal(ext.last);
      const ec = parsePctChangeVal(ext.change_pct);
      let extStamp = parseIsoTimestamp(ext.last_time);
      if (!extStamp && ext.last_time_msec && Number.isFinite(Number(ext.last_time_msec)) && Number(ext.last_time_msec) > 1_000_000_000_000) {
        extStamp = new Date(Number(ext.last_time_msec));
      }
      let extDateStr = null;
      if (extStamp) {
        extDateStr = mappedSession === "NIGHT_SESSION"
          ? getUsTradeDateEt(extStamp)
          : (() => {
              const etP = getEtParts(extStamp);
              return `${etP.year}-${etP.mm}-${etP.dd}`;
            })();
      } else if (/^\d{4}-\d{2}-\d{2}$/.test(String(ext.last_time || "").trim())) {
        extDateStr = String(ext.last_time).trim();
      }
      const nowMsVal = new Date(nowIso).getTime();
      const dateOk = mappedSession === "PRE_MARKET"
        ? !(extDateStr && extDateStr !== nowEtDateStr)
        : (mappedSession === "NIGHT_SESSION"
          ? !(extDateStr && extDateStr !== getUsTradeDateEt(new Date(nowIso)))
          : (extStamp
              ? (nowMsVal - extStamp.getTime()) <= 16 * 3600_000
              : !(extDateStr && extDateStr !== nowEtDateStr)));
      if (dateOk && ep !== null && ep / price >= 0.15 && ep / price <= 3.5) {
        const candChg = ec !== null ? ec : ((ep / price - 1) * 100);
        if (Math.abs(candChg) <= MAX_EXTENDED_ABS_CHG_PCT) {
          ahPrice = ep;
          ahChg = candChg;
          ahSession = mappedSession;
          ahTradeDate = extDateStr;
          ahSource = "cnbc_batch";
          if (extStamp) ahTsUtc = formatUtcIso(extStamp);
        }
      }
    }
  }

  let tsUtc = nowIso;
  const parsedIso = parseIsoTimestamp(item.last_time);
  if (parsedIso) {
    tsUtc = formatUtcIso(parsedIso);
  } else if (item.last_time_msec && Number.isFinite(Number(item.last_time_msec)) && Number(item.last_time_msec) > 1_000_000_000_000) {
    tsUtc = formatUtcIso(new Date(Number(item.last_time_msec)));
  } else if (/^\d{4}-\d{2}-\d{2}$/.test(String(item.last_time || "").trim())) {
    tsUtc = String(item.last_time).trim();
  }

  const priceDigits = price < 10 ? 4 : 2;
  const ahDigits = ahPrice !== null && ahPrice < 10 ? 4 : 2;
  return {
    sym: canonicalSym,
    name: displayName,
    price: roundOrNull(price, priceDigits),
    chg: roundOrNull(chg, 2),
    ahPrice: roundOrNull(ahPrice, ahDigits),
    ahChg: roundOrNull(ahChg, 2),
    ahSession,
    ahTradeDate,
    ahSource,
    r5: null,
    r20: null,
    source: "cnbc_batch",
    tsUtc,
    ahTsUtc,
  };
}

async function fetchCnbcBatchRaw(cnbcSymbols) {
  const symbolsParam = encodeURIComponent(cnbcSymbols.join("|"));
  const url = `https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol?symbols=${symbolsParam}&requestMethod=itv&noform=1&partnerId=2&fund=1&exthrs=1&output=json&events=1`;
  const payload = await fetchJsonWithTimeout(
    url,
    {
      headers: {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json",
      },
    },
    WORKER_CONFIG.CNBC_TIMEOUT_MS
  );
  const rawList = payload?.FormattedQuoteResult?.FormattedQuote;
  return Array.isArray(rawList) ? rawList : rawList ? [rawList] : [];
}

async function fetchCnbcSessionPrints(nowDate, marketSession) {
  const items = await fetchCnbcBatchRaw(CNBC_SESSION_SYMBOLS);
  const prints = new Map();
  const parsedAt = new Date();
  for (const item of items) {
    const p = parseCnbcPrint(item, parsedAt, marketSession);
    if (p && p.sym) prints.set(p.sym, p);
  }
  return prints;
}

const YAHOO_SPARK_CHUNK_SIZE = 20;

async function fetchYahooOvernightBatch(symbols, nowIso) {
  const usSyms = Array.from(new Set(symbols)).filter(isUsCashOvernightSymbol);
  const prints = new Map();
  if (usSyms.length === 0) return prints;
  const chunks = [];
  for (let i = 0; i < usSyms.length; i += YAHOO_SPARK_CHUNK_SIZE) {
    chunks.push(usSyms.slice(i, i + YAHOO_SPARK_CHUNK_SIZE));
  }
  const results = await Promise.all(
    chunks.map(async (chunk) => {
      const url = `https://query2.finance.yahoo.com/v7/finance/spark?symbols=${encodeURIComponent(chunk.join(","))}&range=1d&interval=5m`;
      const payload = await fetchJsonWithTimeout(
        url,
        { headers: { "User-Agent": "Mozilla/5.0 StockTradingDesk/2.0", "Accept": "application/json" } },
        WORKER_CONFIG.YAHOO_TIMEOUT_MS
      );
      const rows = payload?.spark?.result;
      return Array.isArray(rows) ? { chunk: new Set(chunk), rows } : { chunk: new Set(chunk), rows: [] };
    })
  );
  for (const { chunk, rows } of results) {
    for (const row of rows) {
      const meta = row?.response?.[0]?.meta;
      const sym = String(meta?.symbol || "").trim().toUpperCase();
      if (!sym || !chunk.has(sym)) continue;
      const regPx = finiteOrNull(meta?.regularMarketPrice);
      const extracted = extractYahooOvernightQuote(meta, regPx, nowIso);
      if (!extracted) continue;
      prints.set(sym, {
        sym,
        price: extracted.price,
        change: extracted.chg,
        trade_utc: extracted.tsUtc,
      });
    }
  }
  return prints;
}

async function fetchEdgeSessionRotation(nowDate, marketSession, cachedRotation, opts = {}) {
  if (marketSession !== "NIGHT_SESSION" && marketSession !== "PRE_MARKET" && marketSession !== "INTRADAY") {
    return { rotation: null, prints: new Map() };
  }
  const force = Boolean(opts && opts.force);
  const allowNasdaqFallback = !opts || opts.allowNasdaqFallback !== false;
  const reusableCached =
    cachedRotation && cachedRotation.session === marketSession ? cachedRotation : null;
  const cachedAgeMs = reusableCached?.sampled_utc
    ? nowDate.getTime() - Date.parse(reusableCached.sampled_utc)
    : Infinity;
  const printsFromCached = new Map();
  if (reusableCached) {
    if (reusableCached.benchmark?.sym) printsFromCached.set(reusableCached.benchmark.sym, reusableCached.benchmark);
    for (const t of reusableCached.themes || []) {
      for (const m of t.members || []) {
        if (m?.sym) printsFromCached.set(m.sym, m);
      }
    }
  }
  if (!force && reusableCached && Number.isFinite(cachedAgeMs) && cachedAgeMs >= 0 && cachedAgeMs < WORKER_CONFIG.SESSION_ROTATION_FRESH_MS) {
    return { rotation: reusableCached, prints: printsFromCached };
  }

  if (marketSession === "NIGHT_SESSION") {
    const nowIso = formatUtcIso(nowDate);
    const [cnbcPrints, yahooPrints] = await Promise.all([
      fetchCnbcSessionPrints(nowDate, marketSession).catch(() => new Map()),
      fetchYahooOvernightBatch(CNBC_SESSION_SYMBOLS, nowIso).catch(() => new Map()),
    ]);
    const livePrints = new Map([...yahooPrints.entries(), ...cnbcPrints.entries()]);
    const built = livePrints.size > 0 ? compareEdgeSessionPrints(livePrints, new Date(), marketSession) : null;
    if (built && (built.themes.length >= 2 || !reusableCached)) {
      return { rotation: built, prints: livePrints };
    }
    return { rotation: reusableCached, prints: livePrints.size > 0 ? livePrints : printsFromCached };
  }

  // Primary: single-request CNBC NLS/CTA batch covers all rotation tickers + core US equities.
  const livePrints = await fetchCnbcSessionPrints(nowDate, marketSession);
  let built = livePrints.size > 0 ? compareEdgeSessionPrints(livePrints, new Date(), marketSession) : null;
  const targetSyms = allowNasdaqFallback ? selectEdgeFallbackSymbols(livePrints, built) : [];
  if (targetSyms.length === 0 && built && built.themes.length >= 2) {
    return { rotation: built, prints: livePrints };
  }

  // Surgical fallback: per-symbol Nasdaq quote API for SPY or near-complete / sparse themes.
  if (allowNasdaqFallback && targetSyms.length > 0) {
    const deadlineMs = Date.now() + WORKER_CONFIG.NASDAQ_BUDGET_MS;
    const fetched = await mapWithConcurrency(
      targetSyms,
      WORKER_CONFIG.NASDAQ_CONCURRENCY,
      deadlineMs,
      async (sym) => {
        const asset = ROTATION_ETF_SYMS.has(sym) ? "etf" : "stocks";
        const url = `https://api.nasdaq.com/api/quote/${encodeURIComponent(sym)}/info?assetclass=${asset}`;
        const payload = await fetchJsonWithTimeout(
          url,
          {
            headers: {
              "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
              "Accept": "application/json",
              "Referer": "https://www.nasdaq.com/",
            },
          },
          WORKER_CONFIG.NASDAQ_TIMEOUT_MS
        );
        return parseNasdaqPrint(sym, payload?.data, new Date(), marketSession);
      }
    );
    for (const item of fetched) {
      if (item && item.sym) livePrints.set(item.sym, item);
    }
    if (livePrints.size > 0) {
      built = compareEdgeSessionPrints(livePrints, new Date(), marketSession);
    }
  }

  if (built && (built.themes.length >= 2 || !reusableCached)) {
    return { rotation: built, prints: livePrints };
  }
  return { rotation: reusableCached, prints: livePrints.size > 0 ? livePrints : printsFromCached };
}

async function safeKvJson(env, key) {
  try {
    if (!env || !env.DESK_STATE || typeof env.DESK_STATE.get !== "function") return null;
    return await env.DESK_STATE.get(key, "json");
  } catch (_) {
    return null;
  }
}

function parseCnTimestampUtcMs(tsStr) {
  if (!tsStr || typeof tsStr !== "string") return null;
  const m = tsStr.match(/^(\d{4})[-/](\d{2})[-/](\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?/);
  if (!m) return null;
  const utcMs = Date.UTC(
    Number(m[1]),
    Number(m[2]) - 1,
    Number(m[3]),
    Number(m[4]) - 8,
    Number(m[5]),
    Number(m[6] || 0)
  );
  return Number.isFinite(utcMs) ? utcMs : null;
}

function isValidReleaseManifest(obj) {
  return Boolean(
    obj &&
    typeof obj === "object" &&
    typeof obj.releaseId === "string" &&
    obj.releaseId.length > 0 &&
    obj.keys &&
    typeof obj.keys === "object"
  );
}

const MONOTONIC_MAX_MS = 9_999_999_999_999;
const MONOTONIC_KV_PREFIX = "kv_v:";
const MONOTONIC_KV_TTL_SEC = 7 * 86400;
const ISOLATE_WATERMARK = new Map();

function getPayloadOrderTuple(logicalKey, payload) {
  if (!payload || typeof payload !== "object") return [-Infinity, -Infinity];
  if (logicalKey === "live") {
    const batchMs = parseCnTimestampUtcMs(payload.batchUpdatedAt || payload.updatedAt) ?? -Infinity;
    const rotMs =
      parseCnTimestampUtcMs(payload.rotationUpdatedAt) ??
      (payload.session_rotation?.sampled_utc ? (parseIsoTimestamp(payload.session_rotation.sampled_utc)?.getTime() ?? -Infinity) : -Infinity);
    const sampledMs = payload.sampledAtUtc ? (parseIsoTimestamp(payload.sampledAtUtc)?.getTime() ?? -Infinity) : -Infinity;
    const primary = Math.max(batchMs, sampledMs);
    const secondary = Number.isFinite(rotMs) ? rotMs : primary;
    return [primary, secondary];
  }
  if (logicalKey === "news") {
    const ts = parseCnTimestampUtcMs(payload.updatedAt) ?? -Infinity;
    return [ts, ts];
  }
  const st = parseCnTimestampUtcMs(payload.serverSyncedAt) ?? -Infinity;
  return [st, st];
}

function compareOrderTuples(a, b) {
  if (a[0] !== b[0]) return a[0] > b[0] ? 1 : -1;
  if (a[1] !== b[1]) return a[1] > b[1] ? 1 : -1;
  return 0;
}

function comparePayloadOrder(logicalKey, a, b) {
  return compareOrderTuples(getPayloadOrderTuple(logicalKey, a), getPayloadOrderTuple(logicalKey, b));
}

function makeMonotonicVersionKey(logicalKey, payload, writerTag = "w") {
  const [pMs, sMs] = getPayloadOrderTuple(logicalKey, payload);
  const safeP = Number.isFinite(pMs) && pMs >= 0 ? Math.min(MONOTONIC_MAX_MS, Math.floor(pMs)) : 0;
  const safeS = Number.isFinite(sMs) && sMs >= 0 ? Math.min(MONOTONIC_MAX_MS, Math.floor(sMs)) : safeP;
  const invP = String(MONOTONIC_MAX_MS - safeP).padStart(13, "0");
  const invS = String(MONOTONIC_MAX_MS - safeS).padStart(13, "0");
  const cleanTag = String(writerTag || "w").replace(/[^A-Za-z0-9_-]/g, "").slice(0, 16) || "w";
  const rand = Math.random().toString(36).slice(2, 8);
  return `${MONOTONIC_KV_PREFIX}${logicalKey}:${invP}:${invS}:${cleanTag}_${rand}`;
}

async function readOrderedKvVersion(env, logicalKey) {
  if (!env || !env.DESK_STATE || typeof env.DESK_STATE.list !== "function") return null;
  try {
    const prefix = `${MONOTONIC_KV_PREFIX}${logicalKey}:`;
    const listed = await env.DESK_STATE.list({ prefix, limit: 3 });
    const keys = Array.isArray(listed?.keys) ? listed.keys : [];
    const isValid = logicalKey === "live" ? isValidLivePayload : logicalKey === "news" ? isValidNewsPayload : Boolean;
    for (const entry of keys) {
      const name = typeof entry === "string" ? entry : entry?.name;
      if (!name) continue;
      const val = await safeKvJson(env, name);
      if (isValid(val)) return val;
    }
  } catch (_) {
    return null;
  }
  return null;
}

async function readCoordinatorJson(env, logicalKey) {
  if (!env || !env.PUBLISH_COORDINATOR || typeof env.PUBLISH_COORDINATOR.idFromName !== "function") return null;
  try {
    const stub = env.PUBLISH_COORDINATOR.get(env.PUBLISH_COORDINATOR.idFromName(logicalKey));
    const req = new Request(`https://coordinator.internal/read?key=${encodeURIComponent(logicalKey)}`, { method: "GET" });
    const resp = await stub.fetch(req);
    if (!resp.ok) return null;
    const body = await resp.json();
    return body && body.found ? body.payload : null;
  } catch (_) {
    return null;
  }
}

async function commitCoordinatorJson(env, logicalKey, payload) {
  if (!env || !env.PUBLISH_COORDINATOR || typeof env.PUBLISH_COORDINATOR.idFromName !== "function") return null;
  try {
    const stub = env.PUBLISH_COORDINATOR.get(env.PUBLISH_COORDINATOR.idFromName(logicalKey));
    const orderTuple = getPayloadOrderTuple(logicalKey, payload);
    const req = new Request("https://coordinator.internal/commit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ key: logicalKey, orderTuple, payload }),
    });
    const resp = await stub.fetch(req);
    if (!resp.ok) return null;
    return await resp.json();
  } catch (_) {
    return null;
  }
}

async function readCommittedKvJson(env, logicalKey) {
  const isValid = logicalKey === "live" ? isValidLivePayload : logicalKey === "news" ? isValidNewsPayload : Boolean;

  // Path 1: Strongly-consistent Durable Object coordinator (if configured).
  const doVal = await readCoordinatorJson(env, logicalKey);
  if (logicalKey === "state" && doVal) return doVal;

  const manifest = await safeKvJson(env, RELEASE_MANIFEST_KEY);
  const versionedKey = isValidReleaseManifest(manifest) && typeof manifest.keys[logicalKey] === "string"
    ? manifest.keys[logicalKey]
    : null;

  if (logicalKey === "state") {
    if (versionedKey) {
      const versionedState = await safeKvJson(env, versionedKey);
      if (versionedState) return versionedState;
    }
    return await safeKvJson(env, "state");
  }

  // Path 2 (M5): Race-free resolution across immutable reverse-timestamp keys (`kv_v:`),
  // coordinated release manifest (`v:<rid>:<key>`), and legacy mutable mirror (`<key>`).
  const [orderedVal, versionedVal, directVal] = await Promise.all([
    readOrderedKvVersion(env, logicalKey),
    versionedKey ? safeKvJson(env, versionedKey) : Promise.resolve(null),
    safeKvJson(env, logicalKey),
  ]);

  const candidates = [doVal, orderedVal, versionedVal, directVal].filter((v) => isValid(v));
  if (candidates.length === 0) {
    return doVal || orderedVal || versionedVal || directVal || null;
  }
  candidates.sort((a, b) => comparePayloadOrder(logicalKey, b, a));
  return candidates[0];
}

function safeKvPut(env, key, value, ctx, options = undefined) {
  if (!env || !env.DESK_STATE || typeof env.DESK_STATE.put !== "function") return Promise.resolve(false);
  try {
    const serialized = typeof value === "string" ? value : JSON.stringify(value);
    const putPromise = options
      ? env.DESK_STATE.put(key, serialized, options)
      : env.DESK_STATE.put(key, serialized);
    const wrapped = Promise.resolve(putPromise).then(() => true, () => false);
    scheduleBackground(ctx, wrapped);
    return wrapped;
  } catch (_) {
    return Promise.resolve(false);
  }
}

/**
 * Publish a logical KV payload with monotonic ordering guarantees (M5).
 *
 * - If `env.PUBLISH_COORDINATOR` Durable Object is bound, commits linearly via single-threaded CAS.
 * - Otherwise writes an immutable reverse-timestamp key (`kv_v:<logicalKey>:<invP>:<invS>:<tag>`)
 *   so two concurrent async writers finishing out of order NEVER overwrite each other, and readers
 *   resolving via `KV.list({ prefix, limit: 1 })` always see the highest-timestamp sample.
 * - Also updates legacy top-level `<logicalKey>` mirror only when monotonic vs isolate watermark.
 */
function publishOrderedKvJson(env, logicalKey, payload, ctx, writerTag = "worker") {
  if (!env || (!env.DESK_STATE && !env.PUBLISH_COORDINATOR)) return Promise.resolve({ committed: false });
  const orderTuple = getPayloadOrderTuple(logicalKey, payload);
  const work = (async () => {
    const doRes = await commitCoordinatorJson(env, logicalKey, payload);
    if (doRes && typeof doRes.committed === "boolean") {
      if (doRes.committed && env.DESK_STATE && typeof env.DESK_STATE.put === "function") {
        const vKey = makeMonotonicVersionKey(logicalKey, payload, writerTag);
        const body = JSON.stringify(payload);
        await Promise.allSettled([
          env.DESK_STATE.put(vKey, body, { expirationTtl: MONOTONIC_KV_TTL_SEC }),
          env.DESK_STATE.put(logicalKey, body),
        ]);
      }
      return doRes;
    }

    if (!env.DESK_STATE || typeof env.DESK_STATE.put !== "function") {
      return { committed: false };
    }
    const body = JSON.stringify(payload);
    const vKey = makeMonotonicVersionKey(logicalKey, payload, writerTag);
    // Immutable key write: cannot overwrite any newer sample regardless of completion order.
    await env.DESK_STATE.put(vKey, body, { expirationTtl: MONOTONIC_KV_TTL_SEC });

    const prevWm = ISOLATE_WATERMARK.get(logicalKey);
    const isNewerLocal = !prevWm || compareOrderTuples(orderTuple, prevWm) >= 0;
    if (isNewerLocal) {
      ISOLATE_WATERMARK.set(logicalKey, orderTuple);
      await env.DESK_STATE.put(logicalKey, body);
    }
    return { committed: true, versionKey: vKey, updatedMirror: isNewerLocal };
  })().catch(() => ({ committed: false }));
  scheduleBackground(ctx, work);
  return work;
}

function parseCnTimestampAgeMs(tsStr, nowMs = Date.now()) {
  if (!tsStr || typeof tsStr !== "string") return null;
  const m = tsStr.match(/^(\d{4})\/(\d{2})\/(\d{2}) (\d{2}):(\d{2}):(\d{2})/);
  if (!m) return null;
  const utcMs = Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]), Number(m[4]) - 8, Number(m[5]), Number(m[6]));
  const age = nowMs - utcMs;
  return Number.isFinite(age) ? age : null;
}

function isFreshTimestamp(tsStr, maxAgeMs) {
  const age = parseCnTimestampAgeMs(tsStr);
  return age !== null && age >= 0 && age <= maxAgeMs;
}

function shouldPersistToKv(prevPayload, minIntervalMs, nowMs = Date.now()) {
  if (!prevPayload || !prevPayload.updatedAt) return true;
  const age = parseCnTimestampAgeMs(prevPayload.updatedAt, nowMs);
  return age === null || age < 0 || age >= minIntervalMs;
}

function isValidLivePayload(payload) {
  return Boolean(payload && Array.isArray(payload.quotes) && payload.quotes.length >= 27);
}

function getLiveFreshWindowMs(now = new Date()) {
  const s = detectMarketSession(now).marketSession;
  if (s === "NIGHT_SESSION") return WORKER_CONFIG.LIVE_FRESH_NIGHT_MS;
  return isActiveMarketSession(now)
    ? WORKER_CONFIG.LIVE_FRESH_ACTIVE_MS
    : WORKER_CONFIG.LIVE_FRESH_IDLE_MS;
}

function buildPriorityFetchOrder() {
  const priority = [];
  const rest = [];
  for (let i = 0; i < LIVE_SYMBOLS.length; i++) {
    if (PRIORITY_LIVE_SYMBOLS.has(LIVE_SYMBOLS[i][0])) {
      priority.push(i);
    } else {
      rest.push(i);
    }
  }
  return [...priority, ...rest];
}

const LIVE_FETCH_ORDER = buildPriorityFetchOrder();

for (const [sym, name] of LIVE_SYMBOLS) {
  LIVE_NAME_MAP.set(sym, name);
}
const LIVE_INDEX_BY_SYM = new Map(LIVE_SYMBOLS.map(([sym], idx) => [sym, idx]));
const CNBC_MACRO_SYMS = CNBC_MACRO_MAP.map(([, cnbc]) => cnbc);

async function fetchAndStoreLive(env, ctx, cacheKey, cachedSeed, checkKvFirst = false, budgetMsOverride = null, force = false, maxYahooOverride = null) {
  let cached = cachedSeed || null;
  if (checkKvFirst) {
    const kvLatest = await readCommittedKvJson(env, "live");
    if (isValidLivePayload(kvLatest)) {
      cached = kvLatest;
      const freshMs = getLiveFreshWindowMs();
      if (!force && isFreshTimestamp(kvLatest.updatedAt, freshMs)) {
        await putCachedPayload(cacheKey, "live", kvLatest, WORKER_CONFIG.LIVE_EDGE_MAX_SEC, ctx);
        return kvLatest;
      }
    }
  }

  const now = new Date();
  const nowIso = formatUtcIso(now);
  const { marketSession, updatedAtEt } = detectMarketSession(now);
  const isNight = marketSession === "NIGHT_SESSION";
  const isPreMarket = marketSession === "PRE_MARKET";
  const isSessionActive = isNight || isPreMarket || marketSession === "INTRADAY";
  const cachedBySym = Object.create(null);
  if (cached && Array.isArray(cached.quotes)) {
    for (const q of cached.quotes) {
      if (q && q.sym) cachedBySym[q.sym] = q;
    }
  }

  const budgetMs = Number.isFinite(budgetMsOverride) && budgetMsOverride > 0
    ? budgetMsOverride
    : WORKER_CONFIG.LIVE_REFRESH_BUDGET_MS;
  const deadlineMs = Date.now() + budgetMs;

  // Primary: 2 parallel CNBC batch requests cover 50/52 live quotes + all 21 session_rotation tickers in ~500ms (2 subrequests).
  // During 23/5 NIGHT_SESSION, concurrently fetch Yahoo v7 spark (`fulldayPrice`) for live US overnight prints.
  const [equityItems, macroItems, yahooNightPrints] = await Promise.all([
    fetchCnbcBatchRaw(CNBC_SESSION_SYMBOLS).catch(() => []),
    fetchCnbcBatchRaw(CNBC_MACRO_SYMS).catch(() => []),
    isNight ? fetchYahooOvernightBatch(CNBC_SESSION_SYMBOLS, nowIso).catch(() => new Map()) : Promise.resolve(new Map()),
  ]);

  const fetched = new Array(LIVE_SYMBOLS.length).fill(null);
  const cnbcStatusBySym = Object.create(null);
  const cnbcEquitySymSet = new Set(CNBC_SESSION_SYMBOLS);
  const edgePrints = new Map();
  let freshCount = 0;
  const parsedAt = new Date();
  if (isNight && yahooNightPrints.size > 0) {
    for (const [sym, sp] of yahooNightPrints.entries()) {
      edgePrints.set(sym, sp);
    }
  }

  for (const item of equityItems) {
    const rawSym = String(item?.symbol || "").trim().toUpperCase();
    const canon = CNBC_TO_CANONICAL.get(rawSym) || rawSym;
    const idx = LIVE_INDEX_BY_SYM.get(canon);
    if (idx !== undefined) {
      const q = parseCnbcLiveQuote(item, canon, LIVE_NAME_MAP.get(canon) || canon, nowIso, marketSession);
      if (q && q.price !== null) {
        fetched[idx] = q;
        cnbcStatusBySym[canon] = String(item?.curmktstatus || "").trim().toUpperCase();
        freshCount++;
      }
    }
    if (isSessionActive) {
      const sp = parseCnbcPrint(item, parsedAt, marketSession);
      if (sp && sp.sym) edgePrints.set(sp.sym, sp);
    }
  }

  for (const item of macroItems) {
    const rawSym = String(item?.symbol || "").trim();
    const canon = CNBC_TO_CANONICAL.get(rawSym) || CNBC_TO_CANONICAL.get(rawSym.toUpperCase());
    if (!canon) continue;
    const idx = LIVE_INDEX_BY_SYM.get(canon);
    if (idx !== undefined && !fetched[idx]) {
      const q = parseCnbcLiveQuote(item, canon, LIVE_NAME_MAP.get(canon) || canon, nowIso, marketSession);
      if (q && q.price !== null) {
        fetched[idx] = q;
        cnbcStatusBySym[canon] = String(item?.curmktstatus || "").trim().toUpperCase();
        freshCount++;
      }
    }
  }

  // Fallback: fetch only missing symbols via Yahoo v8 (normally just 2 KR stocks), strictly capped below CF's 50-subrequest limit.
  const maxYahooCalls = Number.isFinite(maxYahooOverride) && maxYahooOverride >= 0
    ? maxYahooOverride
    : WORKER_CONFIG.MAX_YAHOO_FALLBACK_CALLS;
  const nightSparkCalls = isNight
    ? Math.ceil(Array.from(new Set(CNBC_SESSION_SYMBOLS)).filter(isUsCashOvernightSymbol).length / YAHOO_SPARK_CHUNK_SIZE)
    : 0;
  const fallbackBudget = Math.max(0, maxYahooCalls - nightSparkCalls);
  const missingOrder = LIVE_FETCH_ORDER.filter((idx) => !fetched[idx]).slice(0, fallbackBudget);
  if (missingOrder.length > 0 && Date.now() < deadlineMs) {
    const yfResults = await mapWithConcurrency(
      missingOrder,
      WORKER_CONFIG.YAHOO_CONCURRENCY,
      deadlineMs,
      (symIdx) => {
        const [sym, name] = LIVE_SYMBOLS[symIdx];
        return fetchYahooSymbol(sym, name, nowIso, marketSession);
      }
    );
    for (let i = 0; i < missingOrder.length; i++) {
      const symIdx = missingOrder[i];
      const item = yfResults[i];
      if (item && item.price !== null) {
        fetched[symIdx] = item;
        freshCount++;
      }
    }
  }

  let builtRotation = null;
  if (isSessionActive && edgePrints.size > 0) {
    const cand = compareEdgeSessionPrints(edgePrints, parsedAt, marketSession);
    if (cand.themes.length >= 2 || !(cached?.session_rotation?.session === marketSession)) {
      builtRotation = cand;
    }
  }
  const hasFreshRotation = Boolean(builtRotation && builtRotation.sampled_utc);

  // Never stamp a fake fresh updatedAt if upstream returned zero live quotes and no fresh session prints.
  if (freshCount === 0 && !hasFreshRotation && edgePrints.size === 0 && cached && Array.isArray(cached.quotes) && cached.quotes.length > 0) {
    await putCachedPayload(cacheKey, "live", cached, WORKER_CONFIG.FALLBACK_COOLDOWN_SEC, ctx, true);
    return cached;
  }

  const reusableRotation = isSessionActive
    ? (builtRotation || (cached?.session_rotation?.session === marketSession ? cached.session_rotation : null))
    : null;
  const sessionPrints = new Map();
  if (reusableRotation) {
    if (reusableRotation.benchmark?.sym) sessionPrints.set(reusableRotation.benchmark.sym, reusableRotation.benchmark);
    for (const t of reusableRotation.themes || []) {
      for (const m of t.members || []) {
        if (m?.sym) sessionPrints.set(m.sym, m);
      }
    }
  }
  for (const [sym, p] of edgePrints.entries()) {
    sessionPrints.set(sym, p);
  }
  const nowEtParts = getEtParts(now);
  const nowTradeDateStr = getUsTradeDateEt(now);
  const applyExtendedSessionPrint = (q) => {
    if (!q) return q;
    if (isNight) {
      const sp = sessionPrints.get(q.sym);
      if (sp && finiteOrNull(sp.price) !== null && finiteOrNull(sp.change) !== null) {
        const spDt = parseIsoTimestamp(sp.trade_utc);
        return {
          ...q,
          ahPrice: sp.price,
          ahChg: sp.change,
          ahSession: "NIGHT_SESSION",
          ahTradeDate: spDt ? getUsTradeDateEt(spDt) : nowTradeDateStr,
          ahSource: yahooNightPrints.has(q.sym) ? "yahoo_overnight" : "session_rotation",
          ahTsUtc: sp.trade_utc || q.ahTsUtc || null,
        };
      }
      if (q.ahSession === "AFTER_HOURS" || q.ahSession === "PRE_MARKET") {
        return {
          ...q,
          ahPrice: null,
          ahChg: null,
          ahSession: null,
          ahTradeDate: null,
          ahSource: null,
          ahTsUtc: null,
        };
      }
      return q;
    }
    if (!isPreMarket) {
      const nowEtDateCur = `${nowEtParts.year}-${nowEtParts.mm}-${nowEtParts.dd}`;
      const stalePriorAh = q.ahSession === "AFTER_HOURS"
        && marketSession === "OFF_HOURS"
        && Boolean(q.ahTradeDate && q.ahTradeDate !== nowEtDateCur);
      const clearStale = (marketSession === "INTRADAY" || marketSession === "HOLIDAY")
        ? (q.ahSession === "PRE_MARKET" || q.ahSession === "NIGHT_SESSION" || q.ahSession === "AFTER_HOURS")
        : (q.ahSession === "PRE_MARKET" || q.ahSession === "NIGHT_SESSION" || stalePriorAh);
      if (clearStale) {
        return {
          ...q,
          ahPrice: null,
          ahChg: null,
          ahSession: null,
          ahTradeDate: null,
          ahSource: null,
          ahTsUtc: null,
        };
      }
      return q;
    }
    const sp = sessionPrints.get(q.sym);
    if (sp && finiteOrNull(sp.price) !== null && finiteOrNull(sp.change) !== null) {
      const spDt = parseIsoTimestamp(sp.trade_utc);
      const spEt = spDt ? getEtParts(spDt) : nowEtParts;
      return {
        ...q,
        ahPrice: sp.price,
        ahChg: sp.change,
        ahSession: "PRE_MARKET",
        ahTradeDate: `${spEt.year}-${spEt.mm}-${spEt.dd}`,
        ahSource: "session_rotation",
        ahTsUtc: sp.trade_utc || q.ahTsUtc || null,
      };
    }
    if (q.ahSession === "AFTER_HOURS" || q.ahSession === "NIGHT_SESSION") {
      return {
        ...q,
        ahPrice: null,
        ahChg: null,
        ahSession: null,
        ahTradeDate: null,
        ahSource: null,
        ahTsUtc: null,
      };
    }
    return q;
  };

  const liveSymSet = new Set(LIVE_SYMBOLS.map(([sym]) => sym));
  const quotes = LIVE_SYMBOLS.map(([sym, name], idx) => {
    const fresh = fetched[idx];
    const old = cachedBySym[sym];
    if (fresh && fresh.price !== null) {
      let mergedChg = fresh.chg;
      if (old && old.chg !== null && old.chg !== undefined && old.price !== null && old.price !== undefined) {
        const diff = Math.abs(fresh.price - old.price);
        const sameClose = diff <= Math.max(0.02, old.price * 0.002);
        const exactClose = diff <= Math.max(0.01, old.price * 0.0005);
        const cnbcRolledOffHours =
          fresh.source === "cnbc_batch" &&
          cnbcEquitySymSet.has(sym) &&
          (marketSession === "NIGHT_SESSION" || marketSession === "OFF_HOURS" || marketSession === "HOLIDAY" || marketSession === "PRE_MARKET") &&
          cnbcStatusBySym[sym] !== "REG_MKT";
        if ((mergedChg === null && sameClose) || (cnbcRolledOffHours && exactClose)) {
          mergedChg = old.chg;
        }
      }
      return applyExtendedSessionPrint({
        ...fresh,
        chg: mergedChg,
        r5: fresh.r5 !== null ? fresh.r5 : (old ? old.r5 : null),
        r20: fresh.r20 !== null ? fresh.r20 : (old ? old.r20 : null),
      });
    }
    if (old) return applyExtendedSessionPrint(old);
    return {
      sym,
      name,
      price: null,
      chg: null,
      ahPrice: null,
      ahChg: null,
      r5: null,
      r20: null,
      source: "yahoo_v8",
      tsUtc: nowIso,
      ahTsUtc: null,
    };
  });
  // Preserve extra regional benchmarks cached by the Python pipeline (APAC/EU).
  for (const [sym, old] of Object.entries(cachedBySym)) {
    if (!liveSymSet.has(sym) && old) {
      quotes.push(applyExtendedSessionPrint(old));
    }
  }

  const nowCn = formatCnTimestamp(now);
  const hasCachedBatch = Boolean(cached && (cached.batchUpdatedAt || cached.updatedAt));
  const batchUpdatedAt = freshCount > 0 || !hasCachedBatch
    ? nowCn
    : (cached.batchUpdatedAt || cached.updatedAt);
  const batchUpdatedAtEt = freshCount > 0 || !hasCachedBatch
    ? updatedAtEt
    : (cached.batchUpdatedAtEt || cached.updatedAtEt);

  let rotationUpdatedAt = null;
  let rotationUpdatedAtEt = null;
  if (hasFreshRotation || edgePrints.size > 0) {
    const rotDate = reusableRotation?.sampled_utc ? new Date(reusableRotation.sampled_utc) : now;
    const validRotDate = Number.isFinite(rotDate.getTime()) ? rotDate : now;
    rotationUpdatedAt = formatCnTimestamp(validRotDate);
    rotationUpdatedAtEt = detectMarketSession(validRotDate).updatedAtEt;
  } else if (reusableRotation && cached) {
    rotationUpdatedAt = cached.rotationUpdatedAt || null;
    rotationUpdatedAtEt = cached.rotationUpdatedAtEt || null;
  }

  const payload = {
    updatedAt: batchUpdatedAt,
    updatedAtEt: batchUpdatedAtEt,
    batchUpdatedAt,
    batchUpdatedAtEt,
    rotationUpdatedAt,
    rotationUpdatedAtEt,
    marketSession,
    session_rotation: reusableRotation,
    count: quotes.length,
    quotes,
  };

  if (freshCount > 0 || hasFreshRotation || edgePrints.size > 0) {
    await putCachedPayload(cacheKey, "live", payload, WORKER_CONFIG.LIVE_EDGE_MAX_SEC, ctx);
    if (shouldPersistToKv(cached, WORKER_CONFIG.KV_LIVE_WRITE_MIN_MS, now.getTime())) {
      publishOrderedKvJson(env, "live", payload, ctx, "live");
    }
  }
  return payload;
}

async function resolveLive(env, ctx, force, requestUrl) {
  const cacheKey = buildCacheKey(requestUrl, "/api/live");
  const freshMs = getLiveFreshWindowMs();
  let seed = null;

  if (!force) {
    const hit = await getCachedPayload(cacheKey, "live");
    if (hit && isValidLivePayload(hit.data)) {
      seed = hit.data;
      const age = parseCnTimestampAgeMs(hit.data.updatedAt);
      const withinFresh = age !== null && age >= 0 && age <= freshMs;
      const inCooldown = Boolean(hit.isFallback) && (Date.now() - hit.cachedAt < WORKER_CONFIG.FALLBACK_COOLDOWN_SEC * 1000);
      if (withinFresh) {
        return { payload: hit.data, body: hit.body, etag: hit.etag, cacheStatus: `${hit.layer}-HIT` };
      }
      if (inCooldown) {
        return { payload: hit.data, body: hit.body, etag: hit.etag, cacheStatus: `${hit.layer}-FALLBACK` };
      }
    }
  }

  const cached = await readCommittedKvJson(env, "live");
  const hasValidKv = isValidLivePayload(cached);
  const bestSeed = hasValidKv ? cached : seed;

  if (!force && hasValidKv) {
    const age = parseCnTimestampAgeMs(cached.updatedAt);
    if (age !== null && age >= 0 && age <= freshMs) {
      const entry = await putCachedPayload(cacheKey, "live", cached, WORKER_CONFIG.LIVE_EDGE_MAX_SEC, ctx);
      return { payload: cached, body: entry.body, etag: entry.etag, cacheStatus: "KV-HIT" };
    }
  }

  // Because 2-batch CNBC + 2 KR Yahoo takes <1s (4 subrequests), await fresh data synchronously within a tight deadline.
  const refreshPromise = singleFlight("live-refresh", () =>
    fetchAndStoreLive(env, ctx, cacheKey, bestSeed, false, null, force)
  );

  const reuseMem = (payload) => {
    const mem = ISOLATE_CACHE.get("live");
    return mem && mem.data === payload ? { body: mem.body, etag: mem.etag } : {};
  };

  if (bestSeed) {
    const waitMs = force ? WORKER_CONFIG.LIVE_FORCE_WAIT_MS : WORKER_CONFIG.LIVE_STALE_WAIT_MS;
    const outcome = await raceWithDeadline(refreshPromise, waitMs, bestSeed);
    if (outcome.timedOut) {
      scheduleBackground(ctx, refreshPromise);
      return { payload: bestSeed, ...reuseMem(bestSeed), cacheStatus: "KV-FALLBACK" };
    }
    return {
      payload: outcome.value,
      ...reuseMem(outcome.value),
      cacheStatus: outcome.value === bestSeed ? "KV-FALLBACK" : (force ? "FORCE-FRESH" : "ORIGIN-FRESH"),
    };
  }

  const payload = await refreshPromise;
  return { payload, ...reuseMem(payload), cacheStatus: force ? "FORCE-COLD" : "ORIGIN-COLD" };
}

async function getLivePayload(env, ctx, force) {
  const res = await resolveLive(env, ctx, force, null);
  return res.payload;
}

function countChineseChars(s) {
  const m = String(s || "").match(/[\u4e00-\u9fff]/g);
  return m ? m.length : 0;
}

const US_RELEVANCE_RE = /(美股|纳指|标普|道指|华尔街|美股期货|纳指期货|标普期货|美联储|联储|鲍威尔|欧央行|日央行|植田|东京|美债|美元|日元|黄金|白银|原油|布伦特|英伟达|苹果|微软|谷歌|亚马逊|特斯拉|博通|美光|西部数据|希捷|迈威尔|台积电|海力士|三星电子|日经|台股|恒生科技|欧股|洛克希德|雷神|商业航天|光模块|半导体|芯片|算力|量子计算|后量子|网络安全|网安|零信任|派拓|飞塔|核电|电网|比特币|加密|关税|出口管制|出口禁令|商务部|参议院|听证|镓|锗|锑|稀土|301调查|通胀|通胀预期|非农|失业率|平均每小时工资|时薪|薪资|私营部门就业|劳动力参与率|密歇根|消费者信心|零售销售|耐用品|初请失业金|降息|加息|高盛|摩根|美银|富国|礼来|财报|并购|换股|摊薄|科技股|军工|(?<![a-z0-9])(wti|opec|fed|fomc|ecb|boj|nvidia|nvda|meta|avgo|amd|mu|micron|wdc|stx|mrvl|marvell|anet|arista|tsm|tsmc|asml|kospi|hbm|dram|ionq|rgti|rigetti|qbts|qubt|arqq|arqit|laes|sealsq|pqc|crwd|crowdstrike|panw|zscaler|cloudflare|ftnt|fortinet|sentinelone|okta|lmt|rtx|rklb|asts|ktos|vst|vistra|gev|vernova|ceg|oklo|smr|ccj|snow|snowflake|crm|salesforce|pltr|palantir|now|ddog|c3\.ai|netskope|ntsk|ai|btc|coinbase|mstr|cpi|pce|ppi|pmi|ism|adp|gdp|sec)(?![a-z0-9]))/i;
const BOILERPLATE_TITLE_RE = /(^提醒[：:]\s*日内请重点关注|^华尔街见闻早餐|^[【\[]?(?:早间|午间|晚间|盘前|盘后|隔夜)?(?:要闻|财经|市场)?(?:汇总|早报|晚报|速览)[】\]]?$|^(?:北京|上海|深圳|广州|杭州|成都|重庆|江苏|浙江|广东|四川|工信部|国家发改委|证监会)[：:]|^工信部(?:NVDB)?|^国家(?:外汇管理局|计算机病毒|算力互联互通)|^商务部[：:].*吸收外资|^\*ST|^ST[A-Za-z\u4e00-\u9fff]|重整计划获法院裁定|港股IPO获中国证监会备案|境外发行上市及境内未上市股份|马来西亚总理|日本新政党|解散国会|音乐(?:生成大)?模型|短剧.*配乐|豆包工作|阿里云|华为昇腾|印发.*行动计划|商业遥感|太空算力|印度\d+年期国债|网络视听.*版权|行业自律公约|沪指|深成指|创业板指|北证50|两市成交额|A股三大股指|板块午后|涨停潮|高考|作弊|相亲|婚恋|景区|赏秋|旅游客流|票房|春晚|明星|综艺|足球|篮球|奥运|世界杯|羽毛球|象鼻|夹爪|宠物|气象台|天气预报|地震台网|台风预警|客服回应)/i;
const GLOBAL_OVERRIDE_RE = /(美股|纳指|标普|美联储|英伟达|台积电|美光|苹果|特斯拉|比特币|原油|黄金|量子计算|后量子|网络安全|欧央行|日央行|东京|芯片法案|出口管制|CPI|PCE|FOMC|OPEC)/i;

function classifyNewsTag(text) {
  const t = String(text || "");
  if (/(比特币|以太坊|加密|(?<![a-z0-9])(bitcoin|btc|crypto|coinbase|mstr)(?![a-z0-9]))/i.test(t)) return "加密联动";
  if (/(英伟达|博通|美光|西部数据|希捷|迈威尔|芯片|半导体|算力|量子计算|量子概念|后量子|网络安全|网安|零信任|派拓|飞塔|台积电|海力士|三星电子|晶圆|光刻机|光模块|存储芯片|(?<![a-z0-9])(nvidia|nvda|avgo|amd|mu|micron|wdc|stx|mrvl|marvell|anet|arista|gpu|ai|openai|tsm|tsmc|2330|asml|lumentum|cohr|hbm|hbm3e|hbm4|dram|cowos|ionq|rgti|rigetti|qbts|qubt|arqq|arqit|laes|sealsq|pqc|crwd|crowdstrike|panw|zscaler|cloudflare|ftnt|fortinet|sentinelone|snowflake|snow|salesforce|crm|c3\.ai|netskope|ntsk|palantir|pltr)(?![a-z0-9]))/i.test(t)) return "AI与算力";
  if (/(原油|布伦特|炼油|裂解价差|霍尔木兹|天然气|黄金|金矿|白银|铜矿|铜价|稀土|大宗商品|(?<![a-z0-9])(wti|opec|gdx)(?![a-z0-9]))/i.test(t)) return "能源大宗";
  if (/(电力|核电|小型模块化|铀矿|电网|数据中心|公用事业|燃气轮机|变压器|变电|(?<![a-z0-9])(iren|nebius|nbis|coreweave|crwv|vistra|vst|vernova|gev|constellation|ceg|oklo|nuscale|cameco|ccj)(?![a-z0-9]))/i.test(t)) return "电力基建";
  if (/(美联储|鲍威尔|欧央行|日央行|植田|降息|加息|通胀|通胀预期|非农|失业率|平均每小时工资|时薪|薪资|私营部门就业|制造业就业|劳动力参与率|密歇根|消费者信心|消费者预期|消费者现况|零售销售|耐用品|初请失业金|美债|国债收益率|收益率|日元|美元指数|按揭利率|新屋开工|成屋销售|(?<![a-z0-9])(fed|fomc|ecb|boj|cpi|pce|ppi|ism|pmi|adp|gdp|jpy)(?![a-z0-9]))/i.test(t)) return "宏观利率";
  if (/(反垄断|关税|制裁|出口管制|出口禁令|商务部|参议院|众议院|美国国会|国会听证|国会山|禁令|镓|锗|锑|301调查|并购|换股|股权摊薄|增发|裁决|听证|商业航天|导弹|防务|(?<![a-z0-9])(sec|8-k|425|c-span|lmt|rtx|rklb|asts|ktos)(?![a-z0-9]))/i.test(t)) return "并购监管";
  if (/(日经|东证|韩股|韩国股市|韩国央行|韩元|台股|台湾加权|欧股|欧洲股市|欧元区|德国dax|法国cac|英国富时|英国央行|港股|恒生科技|恒生|恒指|亚太股市|亚太|新兴市场|标普期货|标普500指数期货|纳指期货|纳斯达克期货|纳斯达克100指数期货|道指期货|美股期货|(?<![a-z0-9])kospi(?![a-z0-9]))/i.test(t)) return "全市场宏观";
  return "美股快讯";
}

function classifyNewsTagForWire(title, summary = "") {
  const titleTag = classifyNewsTag(title);
  if (titleTag !== "美股快讯" || !summary) return titleTag;
  return classifyNewsTag(`${title} ${summary}`);
}

const HARD_NOISE_TITLE_RE = /(个股掘金|概念热股|证券之星|\(NVDA\.US\)|-\s*Moomoo$|-\s*富途牛牛$|涨停[：:].*概念|\$[^$\n]{1,48}\([A-Za-z0-9.\-]{1,12}\.(?:US|HK|SH|SZ|N|O)\)\$|距离回本|冲啊|晒单|持仓盈亏|stock\s+price,\s*news,\s*quote\s+and\s+history|stock\s+price\s+and\s+data|实时价格[、,，]?图表和市场数据|\(derivatives\)\s*价格)/i;

function isBoilerplateNoise(title) {
  if (HARD_NOISE_TITLE_RE.test(title)) return true;
  return BOILERPLATE_TITLE_RE.test(title) && !GLOBAL_OVERRIDE_RE.test(title);
}

function isRelevantToUsDesk(tag, title, text) {
  if (isBoilerplateNoise(title)) return false;
  if (tag !== "美股快讯") return true;
  return US_RELEVANCE_RE.test(String(text || ""));
}

async function fetchWscnChannel(channel, limit = 30) {
  const url = `https://api-one-wscn.awtmt.com/apiv1/content/lives?channel=${channel}&limit=${limit}`;
  const data = await fetchJsonWithTimeout(
    url,
    { headers: { "User-Agent": "Mozilla/5.0 StockTradingDesk/2.0" } },
    WORKER_CONFIG.WSCN_TIMEOUT_MS
  );
  return data?.data?.items || [];
}

function isValidNewsPayload(payload) {
  return Boolean(payload && Array.isArray(payload.items) && payload.items.length > 0);
}

async function fetchAndStoreNews(env, ctx, cacheKey, cachedSeed, checkKvFirst = false) {
  let cached = cachedSeed || null;
  if (checkKvFirst) {
    const kvLatest = await readCommittedKvJson(env, "news");
    if (isValidNewsPayload(kvLatest)) {
      cached = kvLatest;
      if (isFreshTimestamp(kvLatest.updatedAt, WORKER_CONFIG.NEWS_FRESH_MS)) {
        await putCachedPayload(cacheKey, "news", kvLatest, WORKER_CONFIG.NEWS_EDGE_MAX_SEC, ctx);
        return kvLatest;
      }
    }
  }

  const [usItems, globalItems] = await Promise.all([
    fetchWscnChannel("us-stock-channel", 60),
    fetchWscnChannel("global-channel", 60),
  ]);

  const seen = new Set();
  const relevant = [];
  const backfill = [];
  for (const raw of [...usItems, ...globalItems]) {
    const titleRaw = (raw.title || "").trim();
    const contentText = String(raw.content_text || "").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
    let title = titleRaw;
    let summary = contentText;
    if (!title && contentText) {
      const idx = contentText.search(/[。！？!?\n]/);
      title = idx > 6 && idx < 80 ? contentText.slice(0, idx) : contentText.slice(0, 60);
      summary = contentText;
    }
    if (!title || countChineseChars(title) < 4) continue;
    const link = [raw.uri, raw.global_more_uri, raw.reference?.uri]
      .filter((value) => typeof value === "string")
      .map((value) => value.trim())
      .find((value) => /^https?:\/\//i.test(value));
    if (!link) continue;
    const key = title.slice(0, 28);
    if (seen.has(key)) continue;
    seen.add(key);

    const tsSec = Number(raw.display_time);
    const validTs = Number.isFinite(tsSec) && tsSec > 1_000_000_000 && tsSec * 1000 <= Date.now();
    const publishedAt = validTs
      ? formatCnNewsDate(new Date(tsSec * 1000))
      : "发布时间未提供";
    const tag = classifyNewsTagForWire(title, summary);
    const sumClean = summary && summary !== title
      ? (summary.length > 180 ? `${summary.slice(0, 179).replace(/[，,、；;：:\s]+$/, "")}…` : summary)
      : `对应 ${tag} 市场动态追踪。`;
    const eventId = `wscn-${raw.id || seen.size}`;
    const rawImp = Number(raw.score);
    const importance = Number.isFinite(rawImp) ? Math.max(1, Math.min(3, Math.round(rawImp))) : 1;

    const entry = {
      sortTs: validTs ? tsSec : 0,
      item: {
        event_id: String(eventId),
        title,
        summary: sumClean,
        tag,
        source: "华尔街见闻",
        pubDate: publishedAt,
        link,
        importance,
      },
    };
    if (isRelevantToUsDesk(tag, title, `${title} ${summary}`)) {
      relevant.push(entry);
    } else if (!isBoilerplateNoise(title)) {
      backfill.push(entry);
    }
  }

  relevant.sort((a, b) => b.sortTs - a.sortTs);
  backfill.sort((a, b) => b.sortTs - a.sortTs);
  const picked = relevant.slice(0, 25);
  if (picked.length < 10) {
    picked.push(...backfill.slice(0, 10 - picked.length));
  }
  picked.sort((a, b) => b.sortTs - a.sortTs);
  const items = picked.map((entry) => entry.item);

  if (items.length === 0 && isValidNewsPayload(cached)) {
    await putCachedPayload(cacheKey, "news", cached, WORKER_CONFIG.FALLBACK_COOLDOWN_SEC, ctx, true);
    return cached;
  }

  const payload = {
    updatedAt: formatCnTimestamp(new Date()),
    count: items.length,
    items,
  };
  if (items.length > 0) {
    await putCachedPayload(cacheKey, "news", payload, WORKER_CONFIG.NEWS_EDGE_MAX_SEC, ctx);
    if (shouldPersistToKv(cached, WORKER_CONFIG.KV_NEWS_WRITE_MIN_MS)) {
      publishOrderedKvJson(env, "news", payload, ctx, "news");
    }
  }
  return payload;
}

async function resolveNews(env, ctx, force, requestUrl) {
  const cacheKey = buildCacheKey(requestUrl, "/api/news");

  if (!force) {
    const hit = await getCachedPayload(cacheKey, "news");
    if (hit && isValidNewsPayload(hit.data)) {
      const age = parseCnTimestampAgeMs(hit.data.updatedAt);
      const withinFresh = age !== null && age >= 0 && age <= WORKER_CONFIG.NEWS_FRESH_MS;
      const withinSwr = age !== null && age >= -5000 && age <= WORKER_CONFIG.NEWS_SWR_MAX_AGE_MS;
      const inCooldown = Boolean(hit.isFallback) && (Date.now() - hit.cachedAt < WORKER_CONFIG.FALLBACK_COOLDOWN_SEC * 1000);
      if (withinFresh) {
        return { payload: hit.data, body: hit.body, etag: hit.etag, cacheStatus: `${hit.layer}-HIT` };
      }
      if (withinSwr || inCooldown) {
        if (!inCooldown) {
          scheduleBackground(
            ctx,
            singleFlight("news-refresh", () => fetchAndStoreNews(env, ctx, cacheKey, hit.data, true))
          );
        }
        return {
          payload: hit.data,
          body: hit.body,
          etag: hit.etag,
          cacheStatus: inCooldown ? `${hit.layer}-FALLBACK` : `${hit.layer}-STALE`,
        };
      }
    }
  }

  const cached = await readCommittedKvJson(env, "news");
  const hasValidKv = isValidNewsPayload(cached);

  if (!force && hasValidKv) {
    const age = parseCnTimestampAgeMs(cached.updatedAt);
    if (age !== null && age >= 0 && age <= WORKER_CONFIG.NEWS_FRESH_MS) {
      const entry = await putCachedPayload(cacheKey, "news", cached, WORKER_CONFIG.NEWS_EDGE_MAX_SEC, ctx);
      return { payload: cached, body: entry.body, etag: entry.etag, cacheStatus: "KV-HIT" };
    }
    if (age !== null && age >= -5000 && age <= WORKER_CONFIG.NEWS_SWR_MAX_AGE_MS) {
      const entry = await putCachedPayload(cacheKey, "news", cached, WORKER_CONFIG.NEWS_EDGE_MAX_SEC, ctx);
      scheduleBackground(
        ctx,
        singleFlight("news-refresh", () => fetchAndStoreNews(env, ctx, cacheKey, cached, false))
      );
      return { payload: cached, body: entry.body, etag: entry.etag, cacheStatus: "KV-STALE" };
    }
  }

  const refreshPromise = singleFlight("news-refresh", () =>
    fetchAndStoreNews(env, ctx, cacheKey, cached, false)
  );

  const reuseMem = (payload) => {
    const mem = ISOLATE_CACHE.get("news");
    return mem && mem.data === payload ? { body: mem.body, etag: mem.etag } : {};
  };

  if (hasValidKv) {
    const waitMs = force ? WORKER_CONFIG.NEWS_FORCE_WAIT_MS : WORKER_CONFIG.NEWS_STALE_WAIT_MS;
    const outcome = await raceWithDeadline(refreshPromise, waitMs, cached);
    if (outcome.timedOut) {
      scheduleBackground(ctx, refreshPromise);
      return { payload: cached, ...reuseMem(cached), cacheStatus: "KV-FALLBACK" };
    }
    return {
      payload: outcome.value,
      ...reuseMem(outcome.value),
      cacheStatus: outcome.value === cached ? "KV-FALLBACK" : (force ? "FORCE-FRESH" : "ORIGIN-FRESH"),
    };
  }

  const payload = await refreshPromise;
  return { payload, ...reuseMem(payload), cacheStatus: force ? "FORCE-COLD" : "ORIGIN-COLD" };
}

async function getNewsPayload(env, ctx, force) {
  const res = await resolveNews(env, ctx, force, null);
  return res.payload;
}

const WEEKDAY_CN_BY_NUM = ["周日", "周一", "周二", "周三", "周四", "周五", "周六"];

function getNextUsTradingDayEt(year, month, day, strict = false) {
  let cur = strict ? addCalendarDaysEt(year, month, day, 1) : { year, month, day };
  for (let i = 0; i < 14; i++) {
    if (isUsTradingDayEt(cur.year, cur.month, cur.day)) return cur;
    cur = addCalendarDaysEt(cur.year, cur.month, cur.day, 1);
  }
  return cur;
}

function etWallToUtcDate(year, month, day, hour, minute) {
  let utcMs = Date.UTC(year, month - 1, day, hour + 5, minute, 0);
  const etCheck = getEtParts(new Date(utcMs));
  const desiredWall = Date.UTC(year, month - 1, day, hour, minute, 0);
  const actualWall = Date.UTC(etCheck.year, etCheck.month - 1, etCheck.day, etCheck.hour, etCheck.minute, 0);
  utcMs += desiredWall - actualWall;
  return new Date(utcMs);
}

function formatMilestoneEtCnPair(year, month, day, hour, minute) {
  const utcDate = etWallToUtcDate(year, month, day, hour, minute);
  const etWdNum = new Date(Date.UTC(year, month - 1, day)).getUTCDay();
  const wdEt = WEEKDAY_CN_BY_NUM[etWdNum];
  const cn = new Date(utcDate.getTime() + 8 * 3600_000);
  const wdCn = WEEKDAY_CN_BY_NUM[cn.getUTCDay()];
  const pad2 = (n) => String(n).padStart(2, "0");
  const etS = `${pad2(month)}-${pad2(day)} ${pad2(hour)}:${pad2(minute)} ET`;
  const cnS = `北京${wdCn} ${pad2(cn.getUTCMonth() + 1)}-${pad2(cn.getUTCDate())} ${pad2(cn.getUTCHours())}:${pad2(cn.getUTCMinutes())}`;
  return { utcDate, etS, cnS, wdEt };
}

function getNextUsMarketMilestone(now = new Date()) {
  const et = getEtParts(now);
  const sess = detectMarketSession(now).marketSession;
  const mins = et.hour * 60 + et.minute;

  if (sess === "PRE_MARKET") {
    const p = formatMilestoneEtCnPair(et.year, et.month, et.day, 9, 30);
    return {
      kind: "cash_open",
      trade_date: formatEtIsoDate(et.year, et.month, et.day),
      et_iso: formatUtcIso(p.utcDate),
      et_short: p.etS,
      cn_short: p.cnS,
      weekday_cn: p.wdEt,
      primary_gate_str: `${p.etS} 美股常规盘开盘（${p.wdEt}，${p.cnS}）`,
      cash_open_str: `${p.etS} 美股常规盘开盘（${p.wdEt}，${p.cnS}）`,
    };
  }
  if (sess === "INTRADAY") {
    const closeMin = getMarketCloseMinutesEt(et.year, et.month, et.day);
    const ch = Math.floor(closeMin / 60);
    const cm = closeMin % 60;
    const p = formatMilestoneEtCnPair(et.year, et.month, et.day, ch, cm);
    const lbl = ch === 13 ? "美股半日市提前收盘" : "美股常规盘收盘";
    return {
      kind: "cash_close",
      trade_date: formatEtIsoDate(et.year, et.month, et.day),
      et_iso: formatUtcIso(p.utcDate),
      et_short: p.etS,
      cn_short: p.cnS,
      weekday_cn: p.wdEt,
      primary_gate_str: `${p.etS} ${lbl}（${p.wdEt}，${p.cnS}）`,
      cash_open_str: `${p.etS} ${lbl}（${p.wdEt}，${p.cnS}）`,
    };
  }
  if (sess === "NIGHT_SESSION") {
    const tdIso = getUsTradeDateEt(now);
    const [ty, tm, td] = tdIso.split("-").map(Number);
    const preP = formatMilestoneEtCnPair(ty, tm, td, 4, 0);
    const openP = formatMilestoneEtCnPair(ty, tm, td, 9, 30);
    return {
      kind: "premarket_open",
      trade_date: tdIso,
      et_iso: formatUtcIso(preP.utcDate),
      et_short: preP.etS,
      cn_short: preP.cnS,
      weekday_cn: preP.wdEt,
      primary_gate_str: `${preP.etS} 美股盘前开启（${preP.wdEt}，${preP.cnS}）`,
      cash_open_str: `${openP.etS} 美股常规盘开盘（${preP.wdEt}，${openP.cnS}）`,
    };
  }

  const nextTd = isUsTradingDayEt(et.year, et.month, et.day) && mins < 4 * 60
    ? { year: et.year, month: et.month, day: et.day }
    : getNextUsTradingDayEt(et.year, et.month, et.day, true);
  const nextTdIso = formatEtIsoDate(nextTd.year, nextTd.month, nextTd.day);
  const preP = formatMilestoneEtCnPair(nextTd.year, nextTd.month, nextTd.day, 4, 0);
  const openP = formatMilestoneEtCnPair(nextTd.year, nextTd.month, nextTd.day, 9, 30);

  const nightDay = addCalendarDaysEt(nextTd.year, nextTd.month, nextTd.day, -1);
  const nightP = formatMilestoneEtCnPair(nightDay.year, nightDay.month, nightDay.day, 21, 0);
  let cmeNote = "";
  if (!isCmeFuturesOpenEt(now)) {
    const cmeP = formatMilestoneEtCnPair(nightDay.year, nightDay.month, nightDay.day, 18, 0);
    if (cmeP.utcDate.getTime() > now.getTime() && isCmeFuturesOpenEt(cmeP.utcDate)) {
      cmeNote = `；CME期指先于 ${cmeP.etS}（${cmeP.wdEt}，${cmeP.cnS}）开盘`;
    }
  }
  const nightEtParts = { year: nightDay.year, month: nightDay.month, day: nightDay.day, hour: 21, minute: 0 };
  if (nightP.utcDate.getTime() > now.getTime() && is23hTradingActiveEt(nightEtParts)) {
    return {
      kind: "night_session_open",
      trade_date: nextTdIso,
      et_iso: formatUtcIso(nightP.utcDate),
      et_short: nightP.etS,
      cn_short: nightP.cnS,
      weekday_cn: nightP.wdEt,
      premarket_str: `${preP.etS} 美股盘前开启（${openP.wdEt}，${preP.cnS}）`,
      primary_gate_str: `${nightP.etS} 美股23H夜盘开启（${nightP.wdEt}，${nightP.cnS}${cmeNote}）`,
      cash_open_str: `${openP.etS} 美股常规盘开盘（${openP.wdEt}，${openP.cnS}）`,
    };
  }
  return {
    kind: "premarket_open",
    trade_date: nextTdIso,
    et_iso: formatUtcIso(preP.utcDate),
    et_short: preP.etS,
    cn_short: preP.cnS,
    weekday_cn: openP.wdEt,
    premarket_str: `${preP.etS} 美股盘前开启（${openP.wdEt}，${preP.cnS}）`,
    primary_gate_str: `${preP.etS} 美股盘前开启（${openP.wdEt}，${preP.cnS}${cmeNote}）`,
    cash_open_str: `${openP.etS} 美股常规盘开盘（${openP.wdEt}，${openP.cnS}）`,
  };
}

async function fetchAndCacheState(env, ctx, cacheKey) {
  const rawState = await readCommittedKvJson(env, "state");
  if (!rawState) return null;
  const now = new Date();
  const sess = detectMarketSession(now).marketSession;
  const state = (sess === "HOLIDAY" || sess === "OFF_HOURS") && typeof rawState === "object" && !rawState.next_market_milestone
    ? { ...rawState, next_market_milestone: getNextUsMarketMilestone(now) }
    : rawState;
  return putCachedPayload(cacheKey, "state", state, WORKER_CONFIG.STATE_EDGE_MAX_SEC, ctx);
}

async function resolveState(env, ctx, force, requestUrl) {
  const cacheKey = buildCacheKey(requestUrl, "/api/state");

  if (!force) {
    const hit = await getCachedPayload(cacheKey, "state");
    if (hit && hit.data) {
      const cacheAge = Date.now() - hit.cachedAt;
      if (cacheAge <= WORKER_CONFIG.STATE_FRESH_MS) {
        return { payload: hit.data, body: hit.body, etag: hit.etag, cacheStatus: `${hit.layer}-HIT` };
      }
    }
  }

  // KV read takes ~15ms; fetch synchronously so newly published research lands on the very next poll without STALE lag.
  const entry = force
    ? await fetchAndCacheState(env, ctx, cacheKey)
    : await singleFlight("state-refresh", () => fetchAndCacheState(env, ctx, cacheKey));
  if (!entry) {
    return { payload: null, cacheStatus: "MISS" };
  }
  return {
    payload: entry.data,
    body: entry.body,
    etag: entry.etag,
    cacheStatus: force ? "FORCE-KV" : "KV-HIT",
  };
}

const REBALANCE_HISTORY_TYPES = new Set(["晋升主线", "降级淘汰", "主线复盘"]);

function isPostCloseRebalanceDue(stateObj, now = new Date()) {
  const et = getEtParts(now);
  if (et.weekday === "Sat" || et.weekday === "Sun") return { due: false, forceRebalance: false };
  if (isNyseHolidayEt(et.year, et.month, et.day)) return { due: false, forceRebalance: false };
  const closeMin = getMarketCloseMinutesEt(et.year, et.month, et.day);
  const nowMin = et.hour * 60 + et.minute;
  if (nowMin < closeMin + 30 || nowMin >= closeMin + 150) {
    return { due: false, forceRebalance: false };
  }
  const history = Array.isArray(stateObj?.history) ? stateObj.history : [];
  const etTodayKey = `${et.year}-${et.month}-${et.day}`;
  for (const entry of history) {
    if (!entry || !REBALANCE_HISTORY_TYPES.has(entry.type)) continue;
    const m = String(entry.time || "").match(/^(\d{4})[-/](\d{2})[-/](\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?/);
    if (!m) continue;
    const utcMs = Date.UTC(
      Number(m[1]),
      Number(m[2]) - 1,
      Number(m[3]),
      Number(m[4]) - 8,
      Number(m[5]),
      Number(m[6] || 0)
    );
    const entryEt = getEtParts(new Date(utcMs));
    const entryKey = `${entryEt.year}-${entryEt.month}-${entryEt.day}`;
    const entryMin = entryEt.hour * 60 + entryEt.minute;
    if (entryKey === etTodayKey && entryMin >= closeMin + 30) {
      return { due: false, forceRebalance: false };
    }
  }
  return { due: true, forceRebalance: nowMin >= closeMin + 60 };
}

const CME_FULL_CLOSE_HOLIDAYS = new Set(["New Year's Day", "Good Friday", "Christmas Day"]);

function isCmeFuturesOpenEt(now = new Date()) {
  const et = getEtParts(now);
  const dt = new Date(Date.UTC(et.year, et.month - 1, et.day));
  const wd = dt.getUTCDay(); // 0=Sun..6=Sat
  const mins = et.hour * 60 + et.minute;
  if (wd === 6) return false;
  if (wd === 0) {
    if (mins < 18 * 60) return false;
    const next = addCalendarDaysEt(et.year, et.month, et.day, 1);
    const nextHol = getNyseHolidayNameEt(next.year, next.month, next.day);
    return nextHol !== "New Year's Day" && nextHol !== "Christmas Day";
  }
  if (wd === 5 && mins >= 17 * 60) return false;
  if (mins >= 17 * 60 && mins < 18 * 60) return false;
  if (mins >= 18 * 60) {
    const next = addCalendarDaysEt(et.year, et.month, et.day, 1);
    const nextHol = getNyseHolidayNameEt(next.year, next.month, next.day);
    if (CME_FULL_CLOSE_HOLIDAYS.has(nextHol)) return false;
  }
  const hol = getNyseHolidayNameEt(et.year, et.month, et.day);
  if (CME_FULL_CLOSE_HOLIDAYS.has(hol)) {
    if (mins < 18 * 60) return false;
    const next = addCalendarDaysEt(et.year, et.month, et.day, 1);
    return isUsTradingDayEt(next.year, next.month, next.day);
  }
  if (hol !== null && mins >= 13 * 60 && mins < 18 * 60) return false;
  return true;
}

function isUsEquityAndFuturesClosed(now = new Date()) {
  const sess = detectMarketSession(now).marketSession;
  return (sess === "OFF_HOURS" || sess === "HOLIDAY") && !isCmeFuturesOpenEt(now);
}

function isCrossMarketWindowDue(stateObj, now = new Date()) {
  const nowMs = now.getTime();
  const cn = new Date(nowMs + 8 * 3600_000);
  const wd = cn.getUTCDay();
  if (wd === 0 || wd === 6 || isUsEquityAndFuturesClosed(now)) return { due: false, reason: "" };
  const cnMin = cn.getUTCHours() * 60 + cn.getUTCMinutes();
  let winStartMin = null;
  let winReason = "";
  if (cnMin >= 14 * 60 + 35 && cnMin < 15 * 60 + 15) {
    winStartMin = 14 * 60 + 35;
    winReason = "cross_market_apac_close";
  } else if (cnMin >= 16 * 60 + 5 && cnMin < 16 * 60 + 40) {
    winStartMin = 16 * 60 + 5;
    winReason = "cross_market_eu_open";
  } else {
    return { due: false, reason: "" };
  }
  const winStartUtcMs = Date.UTC(
    cn.getUTCFullYear(),
    cn.getUTCMonth(),
    cn.getUTCDate(),
    Math.floor(winStartMin / 60) - 8,
    winStartMin % 60,
    0
  );
  const ageMs = parseCnTimestampAgeMs(stateObj?.serverSyncedAt, nowMs);
  const syncedMs = ageMs !== null && ageMs >= 0 ? nowMs - ageMs : null;
  if (syncedMs === null || syncedMs < winStartUtcMs) {
    return { due: true, reason: winReason };
  }
  return { due: false, reason: "" };
}

function isSessionTransitionWindowDue(stateObj, now = new Date()) {
  const et = getEtParts(now);
  const sess = detectMarketSession(now).marketSession;
  const nowMin = et.hour * 60 + et.minute;
  let winStartMin = null;
  let winReason = "";
  if (sess === "NIGHT_SESSION" && nowMin >= 21 * 60 + 5 && nowMin < 21 * 60 + 40) {
    winStartMin = 21 * 60 + 5;
    winReason = "night_session_open";
  } else if (sess === "PRE_MARKET" && nowMin >= 4 * 60 + 5 && nowMin < 4 * 60 + 35) {
    winStartMin = 4 * 60 + 5;
    winReason = "premarket_open";
  } else {
    return { due: false, reason: "" };
  }
  const winStartUtcMs = now.getTime() - (nowMin - winStartMin) * 60_000;
  const ageMs = parseCnTimestampAgeMs(stateObj?.serverSyncedAt, now.getTime());
  const syncedMs = ageMs !== null && ageMs >= 0 ? now.getTime() - ageMs : null;
  if (syncedMs === null || syncedMs < winStartUtcMs) {
    return { due: true, reason: winReason };
  }
  return { due: false, reason: "" };
}

function evaluateResearchDispatch(stateObj, dispatchMeta, now = new Date()) {
  const nowMs = now.getTime();
  const stateAgeMs = parseCnTimestampAgeMs(stateObj?.serverSyncedAt, nowMs);
  const stateAgeMin = stateAgeMs !== null && stateAgeMs >= 0 ? Math.round(stateAgeMs / 60_000) : null;

  const lastTs = dispatchMeta?.lastDispatchedAt ? Date.parse(dispatchMeta.lastDispatchedAt) : NaN;
  if (Number.isFinite(lastTs) && nowMs - lastTs >= 0 && nowMs - lastTs < WORKER_CONFIG.DISPATCH_COOLDOWN_MS) {
    return { shouldDispatch: false, reason: "cooldown", forceRebalance: false, stateAgeMin };
  }

  const rebal = isPostCloseRebalanceDue(stateObj, now);
  if (rebal.due) {
    return {
      shouldDispatch: true,
      reason: rebal.forceRebalance ? "post_close_rebalance_catchup" : "post_close_rebalance",
      forceRebalance: rebal.forceRebalance,
      stateAgeMin,
    };
  }

  const transition = isSessionTransitionWindowDue(stateObj, now);
  if (transition.due) {
    return {
      shouldDispatch: true,
      reason: transition.reason,
      forceRebalance: false,
      stateAgeMin,
    };
  }

  const crossMarket = isCrossMarketWindowDue(stateObj, now);
  if (crossMarket.due) {
    return {
      shouldDispatch: true,
      reason: crossMarket.reason,
      forceRebalance: false,
      stateAgeMin,
    };
  }

  const session = detectMarketSession(now).marketSession;
  const active = isActiveMarketSession(now);
  const isNight = session === "NIGHT_SESSION";
  const et = getEtParts(now);
  const isWeekdayWorkday =
    et.weekday !== "Sat" && et.weekday !== "Sun" && !isNyseHolidayEt(et.year, et.month, et.day);
  const maxAgeMs = active
    ? WORKER_CONFIG.RESEARCH_ACTIVE_MAX_AGE_MS
    : (isNight
      ? WORKER_CONFIG.RESEARCH_NIGHT_MAX_AGE_MS
      : (isWeekdayWorkday ? WORKER_CONFIG.RESEARCH_WEEKDAY_IDLE_MAX_AGE_MS : WORKER_CONFIG.RESEARCH_IDLE_MAX_AGE_MS));
  if (stateAgeMs === null || stateAgeMs < 0 || stateAgeMs >= maxAgeMs) {
    return {
      shouldDispatch: true,
      reason: active
        ? "active_20m_due"
        : (isNight ? "night_30m_due" : (isWeekdayWorkday ? "weekday_hourly_due" : "idle_2h_due")),
      forceRebalance: false,
      stateAgeMin,
    };
  }
  return { shouldDispatch: false, reason: "fresh", forceRebalance: false, stateAgeMin };
}

async function maybeDispatchResearchWorkflow(env, ctx, now = new Date()) {
  const [stateObj, dispatchMeta] = await Promise.all([
    readCommittedKvJson(env, "state"),
    safeKvJson(env, "dispatch_meta"),
  ]);
  const decision = evaluateResearchDispatch(stateObj, dispatchMeta, now);
  const token = String(env?.GH_DISPATCH_TOKEN || "").trim();
  if (!decision.shouldDispatch) {
    return { dispatched: false, configured: Boolean(token), ...decision };
  }
  if (!token) {
    return { dispatched: false, configured: false, reason: "missing_token", ...decision, pendingReason: decision.reason };
  }

  const repo = String(env?.GH_DISPATCH_REPO || WORKER_CONFIG.GITHUB_REPO).trim();
  const workflow = String(env?.GH_DISPATCH_WORKFLOW || WORKER_CONFIG.GITHUB_WORKFLOW).trim();
  const ref = String(env?.GH_DISPATCH_REF || WORKER_CONFIG.GITHUB_REF).trim();
  const url = `https://api.github.com/repos/${repo}/actions/workflows/${workflow}/dispatches`;
  const nowIso = formatUtcIso(now);

  let statusCode = 0;
  let ok = false;
  try {
    const signal = typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function"
      ? AbortSignal.timeout(WORKER_CONFIG.DISPATCH_TIMEOUT_MS)
      : undefined;
    const resp = await fetch(url, {
      method: "POST",
      headers: {
        "Authorization": `Bearer ${token}`,
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
        "User-Agent": "StockTradingDesk-Worker/2.0",
        "X-GitHub-Api-Version": "2022-11-28",
      },
      body: JSON.stringify({
        ref,
        inputs: {
          deploy_worker: "false",
          force_rebalance: decision.forceRebalance ? "true" : "false",
        },
      }),
      signal,
    });
    statusCode = resp ? resp.status : 0;
    ok = Boolean(resp && (resp.ok || resp.status === 204));
  } catch (_) {
    statusCode = 0;
    ok = false;
  }

  // Never lock out retry cooldown on a failed dispatch; only stamp lastDispatchedAt when GitHub accepted it.
  const nextMeta = {
    lastDispatchedAt: ok ? nowIso : (dispatchMeta?.lastDispatchedAt || null),
    lastStatus: ok ? "dispatched" : `error_${statusCode || "network"}`,
    lastHttpStatus: statusCode,
    lastErrorAt: ok ? null : nowIso,
    reason: decision.reason,
    stateAgeMin: decision.stateAgeMin,
  };
  safeKvPut(env, "dispatch_meta", nextMeta, ctx);
  return { dispatched: ok, configured: true, statusCode, ...decision };
}

async function runScheduledMaintenance(env, ctx, now = new Date()) {
  const { marketSession, updatedAtEt } = detectMarketSession(now);
  const active = marketSession === "NIGHT_SESSION" || marketSession === "PRE_MARKET" || marketSession === "INTRADAY" || marketSession === "AFTER_HOURS";
  const liveMaxAgeMs = active ? WORKER_CONFIG.CRON_LIVE_ACTIVE_MS : WORKER_CONFIG.CRON_LIVE_IDLE_MS;
  const newsMaxAgeMs = active ? WORKER_CONFIG.CRON_NEWS_ACTIVE_MS : WORKER_CONFIG.CRON_NEWS_IDLE_MS;

  // Step 1: Always run GitHub research auto-dispatch FIRST (1 subrequest) so it can never be starved by quote fetches.
  const dispatch = await maybeDispatchResearchWorkflow(env, ctx, now).catch((err) => ({
    dispatched: false,
    reason: `error:${err?.name || "unknown"}`,
  }));

  const [cachedLive, cachedNews] = await Promise.all([
    readCommittedKvJson(env, "live"),
    readCommittedKvJson(env, "news"),
  ]);

  const tasks = [];
  const prevLiveBatchAt = isValidLivePayload(cachedLive)
    ? (cachedLive.batchUpdatedAt || cachedLive.updatedAt)
    : null;
  const prevNewsAt = isValidNewsPayload(cachedNews) ? cachedNews.updatedAt : null;
  const liveAge = prevLiveBatchAt ? parseCnTimestampAgeMs(prevLiveBatchAt, now.getTime()) : null;
  const newsAge = prevNewsAt ? parseCnTimestampAgeMs(prevNewsAt, now.getTime()) : null;
  let refreshedLive = false;
  let refreshedNews = false;
  let refreshedSessionRotation = false;
  const channels = {
    live: {
      attempted: false,
      ok: false,
      updatedAt: prevLiveBatchAt,
      error: null,
    },
    rotation: {
      attempted: false,
      ok: false,
      updatedAt: cachedLive?.rotationUpdatedAt || cachedLive?.session_rotation?.sampled_utc || null,
      error: null,
    },
    news: {
      attempted: false,
      ok: false,
      updatedAt: prevNewsAt,
      error: null,
    },
  };

  if (liveAge === null || liveAge < 0 || liveAge >= liveMaxAgeMs) {
    channels.live.attempted = true;
    tasks.push(
      fetchAndStoreLive(
        env,
        ctx,
        null,
        cachedLive,
        false,
        WORKER_CONFIG.LIVE_CRON_BUDGET_MS,
        true,
        WORKER_CONFIG.MAX_YAHOO_CRON_FALLBACK_CALLS
      )
        .then((res) => {
          const nextBatchAt = res ? (res.batchUpdatedAt || res.updatedAt) : null;
          const hasAnyPrice = Boolean(res && Array.isArray(res.quotes) && res.quotes.some((q) => q && q.price !== null));
          const liveSucceeded = Boolean(
            res &&
            res !== cachedLive &&
            isValidLivePayload(res) &&
            hasAnyPrice &&
            nextBatchAt &&
            nextBatchAt !== prevLiveBatchAt
          );
          if (liveSucceeded) {
            refreshedLive = true;
            channels.live.ok = true;
            channels.live.updatedAt = nextBatchAt;
          } else {
            channels.live.error = "upstream_unavailable_or_unchanged";
          }
          if (res?.session_rotation?.sampled_utc && res.session_rotation.sampled_utc !== cachedLive?.session_rotation?.sampled_utc) {
            refreshedSessionRotation = true;
            channels.rotation.attempted = true;
            channels.rotation.ok = true;
            channels.rotation.updatedAt = res.rotationUpdatedAt || res.session_rotation.sampled_utc;
          }
          return res;
        })
        .catch((err) => {
          channels.live.error = err?.message || err?.name || "live_refresh_failed";
          return null;
        })
    );
  } else if ((marketSession === "NIGHT_SESSION" || marketSession === "PRE_MARKET" || marketSession === "INTRADAY") && isValidLivePayload(cachedLive)) {
    channels.rotation.attempted = true;
    tasks.push(
      fetchEdgeSessionRotation(now, marketSession, cachedLive.session_rotation || null, {
        force: true,
        allowNasdaqFallback: true,
      })
        .then((edgeRes) => {
          if (!edgeRes || (!edgeRes.rotation && (!edgeRes.prints || edgeRes.prints.size === 0))) {
            channels.rotation.error = "no_session_prints";
            return;
          }
          const prints = edgeRes.prints instanceof Map ? edgeRes.prints : new Map();
          let updatedQuoteCount = 0;
          const nowEtP = getEtParts(now);
          const nowTradeStr = getUsTradeDateEt(now);
          const updatedQuotes = cachedLive.quotes.map((q) => {
            if ((marketSession !== "PRE_MARKET" && marketSession !== "NIGHT_SESSION") || !q) return q;
            const sp = prints.get(q.sym);
            if (sp && finiteOrNull(sp.price) !== null && finiteOrNull(sp.change) !== null) {
              updatedQuoteCount++;
              const spDt = parseIsoTimestamp(sp.trade_utc);
              const spEt = spDt ? getEtParts(spDt) : nowEtP;
              return {
                ...q,
                ahPrice: sp.price,
                ahChg: sp.change,
                ahSession: marketSession,
                ahTradeDate: marketSession === "NIGHT_SESSION"
                  ? (spDt ? getUsTradeDateEt(spDt) : nowTradeStr)
                  : `${spEt.year}-${spEt.mm}-${spEt.dd}`,
                ahSource: marketSession === "NIGHT_SESSION" ? "yahoo_overnight" : "session_rotation",
                ahTsUtc: sp.trade_utc || formatUtcIso(now),
              };
            }
            if (q.ahSession && q.ahSession !== marketSession) {
              return {
                ...q,
                ahPrice: null,
                ahChg: null,
                ahSession: null,
                ahTradeDate: null,
                ahSource: null,
                ahTsUtc: null,
              };
            }
            return q;
          });
          const hasNewRotation = Boolean(
            edgeRes.rotation &&
            edgeRes.rotation.sampled_utc &&
            edgeRes.rotation.sampled_utc !== cachedLive?.session_rotation?.sampled_utc
          );
          if (!hasNewRotation && updatedQuoteCount === 0) {
            channels.rotation.error = "rotation_unchanged";
            return;
          }

          const preservedBatchAt = cachedLive.batchUpdatedAt || cachedLive.updatedAt;
          const preservedBatchAtEt = cachedLive.batchUpdatedAtEt || cachedLive.updatedAtEt;
          const rotTs = edgeRes.rotation?.sampled_utc ? new Date(edgeRes.rotation.sampled_utc) : now;
          const validRotDate = Number.isFinite(rotTs.getTime()) ? rotTs : now;
          const rotUpdatedAt = formatCnTimestamp(validRotDate);
          const nextLive = {
            ...cachedLive,
            updatedAt: preservedBatchAt,
            updatedAtEt: preservedBatchAtEt,
            batchUpdatedAt: preservedBatchAt,
            batchUpdatedAtEt: preservedBatchAtEt,
            rotationUpdatedAt: rotUpdatedAt,
            rotationUpdatedAtEt: detectMarketSession(validRotDate).updatedAtEt,
            marketSession,
            session_rotation: edgeRes.rotation || cachedLive.session_rotation || null,
            quotes: updatedQuotes,
          };
          refreshedSessionRotation = true;
          channels.rotation.ok = true;
          channels.rotation.updatedAt = rotUpdatedAt;
          publishOrderedKvJson(env, "live", nextLive, ctx, "cron_rot");
        })
        .catch((err) => {
          channels.rotation.error = err?.message || err?.name || "rotation_refresh_failed";
          return null;
        })
    );
  }
  if (newsAge === null || newsAge < 0 || newsAge >= newsMaxAgeMs) {
    channels.news.attempted = true;
    tasks.push(
      fetchAndStoreNews(env, ctx, null, cachedNews, false)
        .then((res) => {
          const newsSucceeded = Boolean(
            res &&
            res !== cachedNews &&
            isValidNewsPayload(res) &&
            res.updatedAt &&
            res.updatedAt !== prevNewsAt
          );
          if (newsSucceeded) {
            refreshedNews = true;
            channels.news.ok = true;
            channels.news.updatedAt = res.updatedAt;
          } else {
            channels.news.error = "upstream_failed_or_empty";
          }
          return res;
        })
        .catch((err) => {
          channels.news.error = err?.message || err?.name || "news_refresh_failed";
          return null;
        })
    );
  }

  await Promise.allSettled(tasks);
  return { refreshedLive, refreshedNews, refreshedSessionRotation, channels, dispatch };
}

function getVpsProxyEdgeTtlSec(request, url) {
  if (!request || request.method !== "GET") return 0;
  if (isForce(url)) return 0;
  if (request.headers.get("Authorization")) return 0;
  return Number(VPS_EDGE_CACHE_TTL_SEC[url.pathname] || 0);
}

function buildVpsProxyEdgeCacheKey(requestUrl) {
  const src = new URL(requestUrl);
  const keyUrl = new URL(src.origin);
  keyUrl.pathname = `/__vps_edge_cache${src.pathname}`;
  keyUrl.search = "";
  keyUrl.hash = "";
  if (src.pathname === "/api/live") {
    const sym = (src.searchParams.get("sym") || "").trim().toUpperCase();
    if (sym) keyUrl.searchParams.set("sym", sym);
  } else if (src.pathname === "/api/news") {
    const limit = (src.searchParams.get("limit") || "").trim();
    if (limit) keyUrl.searchParams.set("limit", limit);
  }
  return new Request(keyUrl.toString(), { method: "GET" });
}

async function matchVpsProxyEdgeCache(request, cacheKey, buildSha, opts = null) {
  const cache = getDefaultCache();
  if (!cache || !cacheKey) return null;
  try {
    const hit = await cache.match(cacheKey);
    if (!hit || hit.status !== 200) return null;
    const cachedAt = Number(hit.headers.get("X-Edge-Cached-At") || 0);
    const ttlSec = Number(hit.headers.get("X-Edge-Cache-Ttl") || 0);
    const allowStaleMaxSec = Number(opts?.allowStaleMaxSec || 0);
    const nowMs = Date.now();
    const isExpired = cachedAt > 0 && ttlSec > 0 && nowMs > cachedAt + ttlSec * 1000;
    if (isExpired) {
      if (allowStaleMaxSec <= 0 || nowMs > cachedAt + allowStaleMaxSec * 1000) {
        return null;
      }
    }
    const outHeaders = new Headers(hit.headers);
    const origCc = outHeaders.get("X-Origin-Cache-Control") || "no-cache, must-revalidate";
    outHeaders.delete("X-Origin-Cache-Control");
    outHeaders.delete("X-Edge-Cached-At");
    outHeaders.delete("X-Edge-Cache-Ttl");
    outHeaders.set("Cache-Control", isExpired ? "no-store" : origCc);
    outHeaders.set("X-Edge-Cache", isExpired ? "STALE" : "HIT");
    outHeaders.set("X-Desk-Proxy", isExpired ? "vps-stale-edge" : "vps-origin");
    if (isExpired && cachedAt > 0) {
      outHeaders.set("X-Edge-Stale-Age-Sec", String(Math.max(0, Math.round((nowMs - cachedAt) / 1000))));
    }
    outHeaders.set("X-Spa-Etag", getHtmlEtag());
    outHeaders.set("X-Worker-Build-Sha", buildSha);
    for (const [k, v] of Object.entries(SECURITY_HEADERS)) outHeaders.set(k, v);
    for (const [k, v] of Object.entries(CORS_HEADERS)) outHeaders.set(k, v);
    const etag = outHeaders.get("ETag");
    if (!isExpired && etag && etagMatches(request.headers.get("If-None-Match"), etag)) {
      return new Response(null, { status: 304, headers: outHeaders });
    }
    return new Response(hit.body, { status: 200, headers: outHeaders });
  } catch (_) {
    return null;
  }
}

async function putVpsProxyEdgeCache(cacheKey, resp, ttlSec, ctx) {
  const cache = getDefaultCache();
  if (!cache || !cacheKey || !resp || resp.status !== 200 || ttlSec <= 0) return;
  try {
    const clone = resp.clone();
    const cacheHeaders = new Headers(clone.headers);
    const origCc = cacheHeaders.get("Cache-Control") || "no-cache, must-revalidate";
    const storeSec = Math.max(ttlSec, 900);
    cacheHeaders.set("X-Origin-Cache-Control", origCc);
    cacheHeaders.set("Cache-Control", `public, max-age=${storeSec}`);
    cacheHeaders.set("X-Edge-Cached-At", String(Date.now()));
    cacheHeaders.set("X-Edge-Cache-Ttl", String(ttlSec));
    cacheHeaders.delete("X-Edge-Cache");
    const cacheResp = new Response(clone.body, { status: 200, headers: cacheHeaders });
    const putPromise = Promise.resolve(cache.put(cacheKey, cacheResp)).catch(() => {});
    if (ctx && typeof ctx.waitUntil === "function") {
      ctx.waitUntil(putPromise);
    } else {
      await putPromise;
    }
  } catch (_) {
    // Cache API errors must never fail responses.
  }
}

async function proxyToVpsOrigin(request, env, ctx = null) {
  const originRaw = String(env?.VPS_ORIGIN_URL || "").trim().replace(/\/+$/, "");
  const buildSha = String(env?.WORKER_BUILD_SHA || APP_VERSION);
  if (request.method !== "GET" && request.method !== "HEAD") {
    return {
      fallbackEligible: false,
      response: jsonResponse({ ok: false, error: "Method Not Allowed", detail: "Method Not Allowed" }, { status: 405, workerBuildSha: buildSha }),
    };
  }
  const originSecret = String(env?.VPS_ORIGIN_SECRET || "").trim();
  if (!originSecret && String(env?.ALLOW_INSECURE_NO_ORIGIN_SECRET || "") !== "1") {
    return {
      fallbackEligible: false,
      response: jsonResponse(
        { ok: false, error: "VPS_ORIGIN_SECRET 未配置，边缘代理拒绝匿名转发至源站。", detail: "VPS_ORIGIN_SECRET not configured" },
        { status: 503, cacheControl: "no-store", request, workerBuildSha: buildSha }
      ),
    };
  }
  const reqUrl = new URL(request.url);
  const edgeTtlSec = getVpsProxyEdgeTtlSec(request, reqUrl);
  const edgeCacheKey = edgeTtlSec > 0 ? buildVpsProxyEdgeCacheKey(request.url) : null;
  if (edgeCacheKey) {
    const cachedHit = await matchVpsProxyEdgeCache(request, edgeCacheKey, buildSha);
    if (cachedHit) {
      return { fallbackEligible: false, response: cachedHit };
    }
  }
  const targetUrl = `${originRaw}${reqUrl.pathname}${reqUrl.search}`;
  const fwdHeaders = new Headers();
  const inm = request.headers.get("If-None-Match");
  if (inm) fwdHeaders.set("If-None-Match", inm);
  const accept = request.headers.get("Accept");
  if (accept) fwdHeaders.set("Accept", accept);
  const clientIp = request.headers.get("CF-Connecting-IP");
  if (clientIp) fwdHeaders.set("CF-Connecting-IP", clientIp);
  fwdHeaders.set("X-Forwarded-Proto", "https");
  if (originSecret) fwdHeaders.set("X-Desk-Origin-Secret", originSecret);

  let timeoutTimer = null;
  try {
    let signal;
    if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
      signal = AbortSignal.timeout(WORKER_CONFIG.VPS_PROXY_TIMEOUT_MS);
    } else if (typeof AbortController === "function") {
      const ctrl = new AbortController();
      timeoutTimer = setTimeout(() => {
        const err = new Error("VPS origin proxy timeout");
        err.name = "TimeoutError";
        ctrl.abort(err);
      }, WORKER_CONFIG.VPS_PROXY_TIMEOUT_MS);
      signal = ctrl.signal;
    }
    const upstream = await fetch(targetUrl, {
      method: request.method,
      headers: fwdHeaders,
      signal,
    });
    const isTransient5xx = upstream.status === 502 || upstream.status === 503 || upstream.status === 504;
    if (isTransient5xx && !env?.DESK_STATE && edgeCacheKey) {
      const staleHit = await matchVpsProxyEdgeCache(request, edgeCacheKey, buildSha, { allowStaleMaxSec: 900 });
      if (staleHit) {
        return { fallbackEligible: false, response: staleHit };
      }
    }
    const outHeaders = new Headers(upstream.headers);
    for (const [k, v] of Object.entries(SECURITY_HEADERS)) outHeaders.set(k, v);
    if (reqUrl.pathname.startsWith("/api/")) {
      for (const [k, v] of Object.entries(CORS_HEADERS)) outHeaders.set(k, v);
    }
    if (upstream.status !== 200 && upstream.status !== 304) {
      outHeaders.set("Cache-Control", "no-store");
    }
    outHeaders.set("X-Desk-Proxy", "vps-origin");
    outHeaders.set("X-Edge-Cache", edgeCacheKey ? "MISS" : "BYPASS");
    outHeaders.set("X-Spa-Etag", getHtmlEtag());
    outHeaders.set("X-Worker-Build-Sha", buildSha);
    const resp = new Response(request.method === "HEAD" || upstream.status === 304 ? null : upstream.body, {
      status: upstream.status,
      headers: outHeaders,
    });
    if (edgeCacheKey && upstream.status === 200) {
      await putVpsProxyEdgeCache(edgeCacheKey, resp, edgeTtlSec, ctx);
    }
    return { fallbackEligible: isTransient5xx, response: resp };
  } catch (err) {
    if (!env?.DESK_STATE && edgeCacheKey) {
      const staleHit = await matchVpsProxyEdgeCache(request, edgeCacheKey, buildSha, { allowStaleMaxSec: 900 });
      if (staleHit) {
        return { fallbackEligible: false, response: staleHit };
      }
    }
    const msg = `VPS origin unreachable: ${err?.name || "error"}`;
    return {
      fallbackEligible: true,
      response: jsonResponse(
        { ok: false, error: msg, detail: msg },
        { status: 502, cacheControl: "no-store", request, workerBuildSha: buildSha }
      ),
    };
  } finally {
    if (timeoutTimer !== null) clearTimeout(timeoutTimer);
  }
}

export default {
  async scheduled(event, env, ctx) {
    if (String(env?.VPS_ORIGIN_URL || "").trim() || String(env?.DISABLE_CRON || "").trim() === "1") {
      return { skipped: true, reason: "vps_origin_active" };
    }
    const now = event && Number.isFinite(event.scheduledTime) ? new Date(event.scheduledTime) : new Date();
    const task = runScheduledMaintenance(env, ctx, now);
    if (ctx && typeof ctx.waitUntil === "function") {
      ctx.waitUntil(task);
    }
    return task;
  },

  async fetch(request, env, ctx) {
    try {
      const url = new URL(request.url);
      const path = url.pathname;

      if (request.method === "OPTIONS") {
        return new Response(null, { status: 204, headers: { ...SECURITY_HEADERS, ...CORS_HEADERS } });
      }

      const htmlEtag = await ensureHtmlEtag();

      if (path === "/" || path === "/index.html") {
        if (request.method !== "GET" && request.method !== "HEAD") {
          return jsonResponse({ ok: false, detail: "Method Not Allowed" }, 405);
        }
        const headers = {
          "Content-Type": "text/html; charset=utf-8",
          "Cache-Control": CACHE_CONTROL_HTML,
          "Vary": "Accept-Encoding",
          "ETag": htmlEtag,
          "X-Spa-Etag": htmlEtag,
          "X-Worker-Build-Sha": String(env?.WORKER_BUILD_SHA || APP_VERSION),
          "X-Frame-Options": "SAMEORIGIN",
          "X-Desk-Cache": "MEM-HIT",
          ...SECURITY_HEADERS,
        };
        if (etagMatches(request.headers.get("If-None-Match"), htmlEtag)) {
          headers["X-Desk-Cache"] = "MEM-304";
          return new Response(null, { status: 304, headers });
        }
        if (acceptsGzip(request)) {
          const gzipBytes = await ensureHtmlGzip();
          if (gzipBytes && gzipBytes.byteLength > 0) {
            headers["Content-Encoding"] = "gzip";
            headers["Content-Length"] = String(gzipBytes.byteLength);
            const respInit = request.method === "HEAD"
              ? { status: 200, headers }
              : { status: 200, headers, encodeBody: "manual" };
            return new Response(request.method === "HEAD" ? null : gzipBytes, respInit);
          }
        }
        return new Response(request.method === "HEAD" ? null : INDEX_HTML, {
          status: 200,
          headers,
        });
      }

      if (path === "/favicon.ico") {
        return new Response(null, { status: 204, headers: SECURITY_HEADERS });
      }

      if (path.startsWith("/api/")) {
        let proxyFallbackTag = "";
        if (String(env?.VPS_ORIGIN_URL || "").trim()) {
          const proxied = await proxyToVpsOrigin(request, env, ctx);
          if (!proxied.fallbackEligible || !env?.DESK_STATE) {
            return proxied.response;
          }
          // VPS origin returned 502/503/504 or timed out while DESK_STATE KV is bound:
          // transparently fall back to Edge KV handlers below for read-only availability.
          proxyFallbackTag = "vps-fallback-edge";
        }
        if (request.method !== "GET" && request.method !== "HEAD") {
          return jsonResponse({ ok: false, detail: "Method Not Allowed" }, 405);
        }

        const force = isForce(url);
        const buildSha = String(env?.WORKER_BUILD_SHA || APP_VERSION);

        if (path === "/api/health") {
          const [stateRes, liveHit, newsHit, dispatchMeta] = await Promise.all([
            resolveState(env, ctx, force, request.url),
            force
              ? resolveLive(env, ctx, true, request.url).then((r) => r.payload)
              : getCachedPayload(buildCacheKey(request.url, "/api/live"), "live")
                  .then((h) => (h && h.data ? h.data : readCommittedKvJson(env, "live"))),
            force
              ? resolveNews(env, ctx, true, request.url).then((r) => r.payload)
              : getCachedPayload(buildCacheKey(request.url, "/api/news"), "news")
                  .then((h) => (h && h.data ? h.data : readCommittedKvJson(env, "news"))),
            safeKvJson(env, "dispatch_meta"),
          ]);
          const stateObj = stateRes.payload;
          const live = liveHit || (await getLivePayload(env, ctx, false));
          const news = newsHit || (await getNewsPayload(env, ctx, false));
          let stateUpdatedAt = null;
          let stateAgeMinutes = null;
          if (stateObj && stateObj.serverSyncedAt) {
            const m = String(stateObj.serverSyncedAt).match(/^(\d{4})\/(\d{2})\/(\d{2}) (\d{2}):(\d{2}):(\d{2})/);
            if (m) {
              const dt = new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]), Number(m[4]) - 8, Number(m[5]), Number(m[6])));
              stateUpdatedAt = formatUtcIso(dt);
              stateAgeMinutes = Math.max(0, Math.round((Date.now() - dt.getTime()) / 60_000));
            }
          }
          const liveBatchTs = live ? (live.batchUpdatedAt || live.updatedAt || null) : null;
          const liveAgeMs = liveBatchTs ? parseCnTimestampAgeMs(liveBatchTs) : null;
          return jsonResponse(
            {
              ok: true,
              version: APP_VERSION,
              build_sha: buildSha,
              spa_sha256: getHtmlSha256(),
              serverTimeUtc: formatUtcIso(new Date()),
              stateUpdatedAt,
              stateAgeMinutes,
              liveUpdatedAt: live ? live.updatedAt || null : null,
              batchUpdatedAt: liveBatchTs,
              rotationUpdatedAt: live ? live.rotationUpdatedAt || null : null,
              newsUpdatedAt: news ? news.updatedAt || null : null,
              liveAgeSeconds: liveAgeMs !== null && liveAgeMs >= 0 ? Math.round(liveAgeMs / 1000) : null,
              rotSampled: live?.session_rotation?.sampled_utc || null,
              rotThemes: Array.isArray(live?.session_rotation?.themes) ? live.session_rotation.themes.length : 0,
              newsCount: news ? news.count : 0,
              quotesCount: live ? live.count : 0,
              llmUsage: stateObj?.build_meta?.llm_usage || null,
              cronDispatchConfigured: Boolean(String(env?.GH_DISPATCH_TOKEN || "").trim()),
              lastDispatchAt: dispatchMeta?.lastDispatchedAt || null,
              lastDispatchStatus: dispatchMeta?.lastStatus || null,
              lastDispatchReason: dispatchMeta?.reason || null,
              lastDispatchErrorAt: dispatchMeta?.lastErrorAt || null,
            },
            { status: 200, cacheControl: "no-store", request, proxyStatus: proxyFallbackTag, workerBuildSha: buildSha }
          );
        }

        if (path === "/api/live") {
          const liveRes = await resolveLive(env, ctx, force, request.url);
          let live = liveRes.payload;
          const sym = (url.searchParams.get("sym") || "").trim().toUpperCase();
          if (sym) {
            const filtered = (live.quotes || []).filter((q) => String(q.sym).toUpperCase() === sym);
            const slicedStaleCount = filtered.filter((q) => Boolean(q && q.isStale)).length;
            const nextLive = { ...live, count: filtered.length, staleCount: slicedStaleCount, quotes: filtered };
            live = nextLive;
            return jsonResponse(live, {
              status: 200,
              cacheControl: force ? "no-store" : CACHE_CONTROL_LIVE,
              etagPrefix: "live",
              cacheStatus: liveRes.cacheStatus,
              proxyStatus: proxyFallbackTag,
              workerBuildSha: buildSha,
              request,
            });
          }
          return jsonResponse(live, {
            status: 200,
            cacheControl: force ? "no-store" : CACHE_CONTROL_LIVE,
            etag: liveRes.etag,
            etagPrefix: "live",
            preSerializedBody: liveRes.body,
            cacheStatus: liveRes.cacheStatus,
            proxyStatus: proxyFallbackTag,
            workerBuildSha: buildSha,
            request,
          });
        }

        if (path === "/api/state") {
          const stateRes = await resolveState(env, ctx, force, request.url);
          if (proxyFallbackTag === "vps-fallback-edge" && !force) {
            const kvAgeMs = stateRes.payload?.serverSyncedAt
              ? parseCnTimestampAgeMs(stateRes.payload.serverSyncedAt)
              : null;
            const kvMissingOrAncient = !stateRes.payload || (kvAgeMs !== null && kvAgeMs > 24 * 3600 * 1000);
            if (kvMissingOrAncient) {
              const staleEdge = await matchVpsProxyEdgeCache(
                request,
                buildVpsProxyEdgeCacheKey(request.url),
                buildSha,
                { allowStaleMaxSec: 900 }
              );
              if (staleEdge) {
                return staleEdge;
              }
            }
          }
          if (!stateRes.payload) {
            return jsonResponse(
              { ok: false, error: "Research state not initialized in KV" },
              { status: 503, cacheControl: "no-store", request, proxyStatus: proxyFallbackTag, workerBuildSha: buildSha }
            );
          }
          return jsonResponse(stateRes.payload, {
            status: 200,
            cacheControl: force ? "no-store" : CACHE_CONTROL_STATE,
            etag: stateRes.etag,
            preSerializedBody: stateRes.body,
            cacheStatus: stateRes.cacheStatus,
            proxyStatus: proxyFallbackTag,
            workerBuildSha: buildSha,
            request,
          });
        }

        if (path === "/api/news") {
          const newsRes = await resolveNews(env, ctx, force, request.url);
          let news = newsRes.payload;
          const limitRaw = url.searchParams.get("limit");
          if (limitRaw !== null) {
            const n = parseInt(limitRaw, 10);
            if (Number.isFinite(n)) {
              const clamped = Math.max(1, Math.min(n, 50));
              const sliced = (news.items || []).slice(0, clamped);
              news = { ...news, count: sliced.length, items: sliced };
              return jsonResponse(news, {
                status: 200,
                cacheControl: force ? "no-store" : CACHE_CONTROL_NEWS,
                etagPrefix: "news",
                cacheStatus: newsRes.cacheStatus,
                proxyStatus: proxyFallbackTag,
                workerBuildSha: buildSha,
                request,
              });
            }
          }
          return jsonResponse(news, {
            status: 200,
            cacheControl: force ? "no-store" : CACHE_CONTROL_NEWS,
            etag: newsRes.etag,
            etagPrefix: "news",
            preSerializedBody: newsRes.body,
            cacheStatus: newsRes.cacheStatus,
            proxyStatus: proxyFallbackTag,
            workerBuildSha: buildSha,
            request,
          });
        }

        return jsonResponse({ ok: false, detail: "Not Found" }, { status: 404, request });
      }

      return jsonResponse({ ok: false, detail: "Not Found" }, { status: 404, request });
    } catch (err) {
      return jsonResponse({ ok: false, detail: "Internal server error" }, 500);
    }
  },
};

/**
 * Optional Cloudflare Durable Object for single-writer linearizable KV publish serialization (M5).
 * When bound as `env.PUBLISH_COORDINATOR`, compares [primaryMs, secondaryMs] atomically before commit.
 */
export class PublishCoordinator {
  constructor(state) {
    this.state = state;
  }

  async fetch(request) {
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/read") {
      const key = url.searchParams.get("key") || "live";
      const stored = await this.state.storage.get(`latest:${key}`);
      return new Response(
        JSON.stringify(stored ? { found: true, orderTuple: stored.orderTuple, payload: stored.payload } : { found: false }),
        { headers: { "Content-Type": "application/json" } }
      );
    }
    if (request.method === "POST" && url.pathname === "/commit") {
      const { key, orderTuple, payload } = await request.json();
      const slotKey = `latest:${key || "live"}`;
      const existing = await this.state.storage.get(slotKey);
      if (existing && Array.isArray(existing.orderTuple) && compareOrderTuples(orderTuple, existing.orderTuple) < 0) {
        return new Response(
          JSON.stringify({ committed: false, reason: "stale_sample_rejected", latestOrderTuple: existing.orderTuple }),
          { headers: { "Content-Type": "application/json" } }
        );
      }
      await this.state.storage.put(slotKey, { orderTuple, payload });
      return new Response(
        JSON.stringify({ committed: true, latestOrderTuple: orderTuple }),
        { headers: { "Content-Type": "application/json" } }
      );
    }
    return new Response("Not Found", { status: 404 });
  }
}
