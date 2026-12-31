const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const path = require('node:path');
const nodeCrypto = require('node:crypto');
const zlib = require('node:zlib');

let source = fs.readFileSync(path.join(__dirname, '../worker/src/index.js'), 'utf8');
const calJsonPath = path.join(__dirname, '../src/us_market_calendar.json');
const calJson = JSON.parse(fs.readFileSync(calJsonPath, 'utf8'));
const contractFixturesDir = path.join(__dirname, 'fixtures');
const contractState = JSON.parse(fs.readFileSync(path.join(contractFixturesDir, 'contract_state.json'), 'utf8'));
const contractLive = JSON.parse(fs.readFileSync(path.join(contractFixturesDir, 'contract_live.json'), 'utf8'));
const contractHealth = JSON.parse(fs.readFileSync(path.join(contractFixturesDir, 'contract_health.json'), 'utf8'));
source = source
  .replace(/^import INDEX_HTML from "\.\/spa_html\.js";\s*$/m, 'const INDEX_HTML = "<!doctype html><html><body>test</body></html>"; const SPA_HTML = INDEX_HTML;')
  .replace(/^import US_MARKET_CALENDAR from "\.\/calendar_data\.js";\s*$/m, `const US_MARKET_CALENDAR = ${JSON.stringify(calJson)};`)
  .replace(/^export class (\w+)/gm, 'globalThis.$1 = class $1')
  .replace('export default {', 'globalThis.worker = {');

function createMockCache() {
  const store = new Map();
  return {
    store,
    puts: 0,
    matches: 0,
    async match(req) {
      this.matches++;
      const key = typeof req === 'string' ? req : req.url;
      const saved = store.get(key);
      return saved ? saved.clone() : undefined;
    },
    async put(req, resp) {
      this.puts++;
      const key = typeof req === 'string' ? req : req.url;
      store.set(key, resp.clone());
    },
  };
}

const mockCache = createMockCache();
const ctx = vm.createContext({
  console,
  URL,
  Response,
  Request,
  Headers,
  Date,
  Intl,
  TextEncoder,
  TextDecoder,
  Uint8Array,
  CompressionStream,
  DecompressionStream,
  crypto: globalThis.crypto || nodeCrypto.webcrypto,
  setTimeout,
  clearTimeout,
  AbortController,
  AbortSignal,
  caches: { default: mockCache },
});
vm.runInContext(source, ctx);

function makeLiveSnapshot(ageMs, priceBase = 100) {
  const tsDate = new Date(Date.now() - ageMs);
  const syms = vm.runInContext('LIVE_SYMBOLS', ctx);
  return {
    updatedAt: ctx.formatCnTimestamp(tsDate),
    updatedAtEt: '11-27 10:00 ET',
    marketSession: 'INTRADAY',
    count: syms.length,
    quotes: syms.map(([sym, name], i) => ({
      sym,
      name,
      price: priceBase + i,
      chg: 0.5,
      ahPrice: null,
      ahChg: null,
      r5: 1.2,
      r20: 3.4,
      source: 'yahoo_v8',
      tsUtc: tsDate.toISOString().replace(/\.\d{3}Z$/, 'Z'),
    })),
  };
}

function makeYahooResponse(price = 250) {
  return {
    ok: true,
    json: async () => ({
      chart: {
        result: [{
          meta: {
            regularMarketPrice: price,
            regularMarketChangePercent: 1.25,
            regularMarketTime: Math.floor(Date.now() / 1000) - 5,
          },
          timestamp: [1795528800, 1795615200],
          indicators: { quote: [{ close: [price - 5, price] }] },
        }],
      },
    }),
  };
}

let testsCompleted = false;
process.on('beforeExit', () => {
  if (!testsCompleted) {
    console.error('FAIL: worker_regressions exited before async assertions completed');
    process.exitCode = 1;
  }
});

(async () => {
  // --- Existing baseline assertions ---
  assert.equal(ctx.detectMarketSession(new Date('2026-11-27T18:00:00Z')).marketSession, 'AFTER_HOURS');
  assert.equal(ctx.detectMarketSession(new Date('2026-11-27T22:00:00Z')).marketSession, 'OFF_HOURS');
  assert.equal(ctx.isFreshTimestamp(new Date(Date.now() + 3600000).toISOString(), 60000), false);
  const meta = {
    regularMarketPrice: 110,
    preMarketPrice: 112,
    preMarketChangePercent: 1.82,
    postMarketPrice: 109,
    postMarketChangePercent: -0.91,
  };
  ctx.fetch = async () => ({
    ok: true,
    json: async () => ({
      chart: { result: [{ meta, timestamp: [1795528800, 1795615200], indicators: { quote: [{ close: [100, 110] }] } }] },
    }),
  });
  const quote = await ctx.fetchYahooSymbol('TEST', 'Test', '2026-11-25T13:00:00Z');
  assert.equal(quote.r20, null);
  assert.equal(quote.ahPrice, 112);
  assert.equal(quote.ahChg, 1.82);

  const state = { serverSyncedAt: '2026/11/25 21:00:00 UTC+8', mainlines: [] };
  const env = { DESK_STATE: { get: async () => state } };
  const response = await ctx.worker.fetch(new Request('https://test/api/state?force=1'), env, {});
  assert.equal((await response.json()).serverSyncedAt, state.serverSyncedAt);
  assert.equal(response.headers.get('cache-control'), 'no-store');

  const edgeSymbols = vm.runInContext('LIVE_SYMBOLS.map(([sym]) => sym)', ctx);
  assert.ok(edgeSymbols.includes('TSM') && edgeSymbols.includes('LMT') && edgeSymbols.includes('SPY') && edgeSymbols.includes('XLU'));

  ctx.fetch = async () => ({
    ok: true,
    json: async () => ({
      data: {
        items: [
          { id: 1, title: '美股将迎来财报季', uri: 'https://example.com/undated' },
          { id: 2, title: '联储公布经济数据', uri: 'https://example.com/dated', display_time: 1700000000 },
          { id: 3, title: '美国标普盘中反弹', uri: 'https://example.com/future', display_time: Math.ceil(Date.now() / 1000) + 60 },
          { id: 4, title: '纳指实时震荡', display_time: 1700000000 },
        ],
      },
    }),
  });
  const news = await ctx.getNewsPayload({ DESK_STATE: { get: async () => null } }, {}, true);
  assert.equal(news.count, 3);
  assert.equal(news.items.find((item) => item.event_id === 'wscn-1').pubDate, '发布时间未提供');
  assert.equal(news.items.find((item) => item.event_id === 'wscn-2').pubDate, '2023-11-15 06:13 UTC+8');
  assert.equal(news.items.find((item) => item.event_id === 'wscn-3').pubDate, '发布时间未提供');
  assert.equal(ctx.classifyNewsTag('智利铜矿工会Copper Workers Federation呼吁恢复铜冶炼'), '能源大宗');
  assert.notEqual(ctx.classifyNewsTag('法国Caisse基础设施部门暂停发债'), 'AI与算力');
  assert.notEqual(ctx.classifyNewsTag('以色列国防军称在边境地区发动打击'), '并购监管');
  assert.equal(ctx.classifyNewsTag('比特币升破6万美元关口'), '加密联动');

  const nowSec = Math.floor(Date.now() / 1000) - 60;
  ctx.fetch = async () => ({
    ok: true,
    json: async () => ({
      data: {
        items: [
          ...Array.from({ length: 12 }, (_, i) => ({
            id: 100 + i,
            title: `美股英伟达跟踪标题测试${i}`,
            uri: `https://example.com/r${i}`,
            display_time: nowSec - i * 60,
          })),
          { id: 201, title: '本地公园赏秋风景摄影活动', uri: 'https://example.com/noise1', display_time: nowSec + 10 },
          { id: 202, title: '提醒：日内请重点关注（以下均为北京时间）', uri: 'https://example.com/noise2', display_time: nowSec + 20 },
        ],
      },
    }),
  });
  const filteredNews = await ctx.getNewsPayload({ DESK_STATE: { get: async () => null } }, {}, true);
  assert.equal(filteredNews.count, 12);
  assert.ok(filteredNews.items.every((item) => !item.title.includes('公园赏秋') && !item.title.includes('提醒：日内')));

  // --- New performance, caching, ETag/304, SWR, concurrency & timeout fallback assertions ---

  // 1. HTML `/` SHA-256 ETag + gzip pre-compression + no-transform + weak/strong/multi If-None-Match 304 + HEAD
  const testIndexHtml = '<!doctype html><html><body>test</body></html>';
  const expectedHtmlSha16 = nodeCrypto.createHash('sha256').update(testIndexHtml, 'utf8').digest('hex').slice(0, 16);
  const expectedHtmlEtag = `W/"${expectedHtmlSha16}"`;
  const rootRes = await ctx.worker.fetch(new Request('https://test/'), env, {});
  assert.equal(rootRes.status, 200);
  assert.equal(rootRes.headers.get('cache-control'), 'public, max-age=0, must-revalidate, no-transform');
  assert.equal(rootRes.headers.get('vary'), 'Accept-Encoding');
  assert.equal(rootRes.headers.get('x-frame-options'), 'SAMEORIGIN');
  assert.equal(rootRes.headers.get('content-encoding'), null);
  const htmlEtag = rootRes.headers.get('etag');
  assert.equal(htmlEtag, expectedHtmlEtag);
  assert.equal(rootRes.headers.get('x-spa-etag'), expectedHtmlEtag);
  assert.equal(await rootRes.text(), testIndexHtml);

  const rootGzipRes = await ctx.worker.fetch(
    new Request('https://test/', { headers: { 'Accept-Encoding': 'gzip, deflate, br' } }),
    env,
    {}
  );
  assert.equal(rootGzipRes.status, 200);
  assert.equal(rootGzipRes.headers.get('content-encoding'), 'gzip');
  assert.equal(rootGzipRes.headers.get('cache-control'), 'public, max-age=0, must-revalidate, no-transform');
  assert.equal(rootGzipRes.headers.get('etag'), expectedHtmlEtag);
  assert.equal(rootGzipRes.headers.get('x-spa-etag'), expectedHtmlEtag);
  const gzipBuf = Buffer.from(await rootGzipRes.arrayBuffer());
  assert.equal(zlib.gunzipSync(gzipBuf).toString('utf8'), testIndexHtml);

  const rootGzipRejected = await ctx.worker.fetch(
    new Request('https://test/', { headers: { 'Accept-Encoding': 'gzip;q=0, identity' } }),
    env,
    {}
  );
  assert.equal(rootGzipRejected.status, 200);
  assert.equal(rootGzipRejected.headers.get('content-encoding'), null);

  // Weak ETag, strong ETag, and multi-value If-None-Match all return 304 (0 bytes)
  const root304 = await ctx.worker.fetch(
    new Request('https://test/', { headers: { 'If-None-Match': htmlEtag, 'Accept-Encoding': 'gzip' } }),
    env,
    {}
  );
  assert.equal(root304.status, 304);
  assert.equal(await root304.text(), '');
  assert.equal(root304.headers.get('etag'), expectedHtmlEtag);

  const root304Strong = await ctx.worker.fetch(
    new Request('https://test/', { headers: { 'If-None-Match': `"${expectedHtmlSha16}"` } }),
    env,
    {}
  );
  assert.equal(root304Strong.status, 304);
  assert.equal(await root304Strong.text(), '');

  const root304Multi = await ctx.worker.fetch(
    new Request('https://test/', { headers: { 'If-None-Match': `"stale-tag", W/"${expectedHtmlSha16}", "other"` } }),
    env,
    {}
  );
  assert.equal(root304Multi.status, 304);
  assert.equal(await root304Multi.text(), '');

  const root200Mismatch = await ctx.worker.fetch(
    new Request('https://test/', { headers: { 'If-None-Match': 'W/"0000000000000000"' } }),
    env,
    {}
  );
  assert.equal(root200Mismatch.status, 200);

  const rootHead = await ctx.worker.fetch(
    new Request('https://test/', { method: 'HEAD', headers: { 'Accept-Encoding': 'gzip' } }),
    env,
    {}
  );
  assert.equal(rootHead.status, 200);
  assert.equal(rootHead.headers.get('etag'), expectedHtmlEtag);
  assert.equal(rootHead.headers.get('content-encoding'), 'gzip');
  assert.equal(await rootHead.text(), '');

  // 2. `/api/state` edge cache + normalized cache-buster `?t=` + 304 + force bypass + 503 uncached
  ctx.resetWorkerCaches();
  mockCache.store.clear();
  let stateKvReads = 0;
  let kvStateVal = { serverSyncedAt: '2026/11/27 12:00:00 UTC+8', mainlines: [{ id: 'M1' }] };
  const stateEnv = {
    DESK_STATE: {
      get: async (key) => {
        if (key === 'state') {
          stateKvReads++;
          return kvStateVal;
        }
        return null;
      },
    },
  };
  const st1 = await ctx.worker.fetch(new Request('https://test/api/state?t=11111'), stateEnv, {});
  assert.equal(st1.status, 200);
  assert.equal(st1.headers.get('cache-control'), 'no-cache, must-revalidate');
  const stEtag = st1.headers.get('etag');
  assert.ok(stEtag && stEtag.startsWith('W/"state-'));
  assert.equal(stateKvReads, 1);
  assert.ok(mockCache.store.has('https://test/api/state'), 'canonical state key must strip ?t=');

  // Clear isolate RAM cache to verify caches.default EDGE-HIT works cleanly too
  vm.runInContext('ISOLATE_CACHE.clear()', ctx);
  const st2 = await ctx.worker.fetch(new Request('https://test/api/state?t=22222'), stateEnv, {});
  assert.equal(st2.status, 200);
  assert.equal(st2.headers.get('x-desk-cache'), 'EDGE-HIT');
  assert.equal(stateKvReads, 1, 'EDGE-HIT must not re-read KV');

  const st304 = await ctx.worker.fetch(
    new Request('https://test/api/state', { headers: { 'If-None-Match': stEtag } }),
    stateEnv,
    {}
  );
  assert.equal(st304.status, 304);
  assert.equal(await st304.text(), '');

  kvStateVal = { serverSyncedAt: '2026/11/27 13:00:00 UTC+8', mainlines: [{ id: 'M1' }] };
  const stForce = await ctx.worker.fetch(new Request('https://test/api/state?force=1'), stateEnv, {});
  assert.equal(stForce.status, 200);
  assert.equal(stForce.headers.get('cache-control'), 'no-store');
  assert.equal((await stForce.json()).serverSyncedAt, '2026/11/27 13:00:00 UTC+8');
  assert.equal(stateKvReads, 2);

  // Missing state returns 503 no-store and is never cached
  ctx.resetWorkerCaches();
  mockCache.store.clear();
  const st503 = await ctx.worker.fetch(
    new Request('https://test/api/state'),
    { DESK_STATE: { get: async () => null } },
    {}
  );
  assert.equal(st503.status, 503);
  assert.equal(st503.headers.get('cache-control'), 'no-store');
  assert.equal(mockCache.store.has('https://test/api/state'), false);

  // 3. `/api/live` synchronous fresh refresh via 2-batch CNBC (only 4 total subrequests: 2 CNBC + 2 KR Yahoo) + warm MEM-HIT + distinct ?sym= ETag
  ctx.resetWorkerCaches();
  mockCache.store.clear();
  const staleLive = makeLiveSnapshot(240_000, 100); // 4 minutes old (> fresh window)
  const kvStore = new Map([['live', staleLive]]);
  let kvPutCount = 0;
  let totalFetchCount = 0;
  let cnbcCalls = 0;
  let yahooCalls = 0;
  let yahooSparkCalls = 0;
  const isNightRightNow = ctx.detectMarketSession(new Date()).marketSession === 'NIGHT_SESSION';
  const liveEnv = {
    DESK_STATE: {
      get: async (k) => kvStore.get(k) || null,
      put: async (k, v) => {
        kvPutCount++;
        kvStore.set(k, JSON.parse(v));
      },
    },
  };
  ctx.fetch = async (url, opts) => {
    assert.ok(opts && opts.signal, 'Upstream fetch must pass AbortSignal');
    totalFetchCount++;
    const u = String(url);
    if (u.includes('quote.cnbc.com')) {
      cnbcCalls++;
      const symsParam = decodeURIComponent(new URL(u).searchParams.get('symbols') || '');
      const syms = symsParam.split('|').filter(Boolean);
      return {
        ok: true,
        json: async () => ({
          FormattedQuoteResult: {
            FormattedQuote: syms.map((s) => ({
              symbol: s,
              code: 0,
              curmktstatus: 'REG_MKT',
              last: '555.00',
              change_pct: '+1.25%',
              last_time: '2026-11-27T08:00:00.000-0500',
            })),
          },
        }),
      };
    }
    if (u.includes('/v7/finance/spark')) {
      yahooSparkCalls++;
      const sparkSyms = decodeURIComponent(new URL(u).searchParams.get('symbols') || '').split(',').filter(Boolean);
      assert.ok(sparkSyms.length > 0 && sparkSyms.length <= 20, `Yahoo spark batch exceeded 20-symbol limit: ${sparkSyms.length}`);
      return { ok: true, json: async () => ({ spark: { result: [] } }) };
    }
    yahooCalls++;
    await new Promise((r) => setTimeout(r, 10));
    return makeYahooResponse(555);
  };
  const pendingWaitUntil = [];
  const swrCtx = { waitUntil: (p) => pendingWaitUntil.push(p) };
  const freshResp = await ctx.worker.fetch(new Request('https://test/api/live?t=999'), liveEnv, swrCtx);
  assert.equal(freshResp.status, 200);
  assert.equal(freshResp.headers.get('x-desk-cache'), 'ORIGIN-FRESH');
  assert.equal(freshResp.headers.get('cache-control'), 'no-cache, must-revalidate');
  const freshJson = await freshResp.json();
  assert.notEqual(freshJson.updatedAt, staleLive.updatedAt, 'Fast CNBC batch refresh must return brand-new data on the first request (zero STALE lag)');
  assert.equal(freshJson.quotes[0].price, 555);
  await Promise.all(pendingWaitUntil);
  assert.equal(cnbcCalls, 2, 'Live refresh should issue exactly 2 CNBC batch requests');
  assert.equal(yahooCalls, 2, 'Only the 2 KR stocks not on CNBC should fall back to Yahoo');
  assert.equal(totalFetchCount, 4 + yahooSparkCalls, 'Full refresh must stay well under CF 50 subrequest limit');
  if (!isNightRightNow) assert.equal(yahooSparkCalls, 0);
  assert.equal(kvPutCount, 2, 'Ordered refresh should persist both immutable kv_v version key and live mirror to KV');

  // Next hit serves fresh quotes from warm cache with 0 additional fetches
  const warmResp = await ctx.worker.fetch(new Request('https://test/api/live'), liveEnv, swrCtx);
  assert.equal(warmResp.status, 200);
  assert.equal(warmResp.headers.get('x-desk-cache'), 'MEM-HIT');
  const warmJson = await warmResp.json();
  assert.equal(warmJson.quotes[0].price, 555);
  assert.equal(totalFetchCount, 4 + yahooSparkCalls, 'Warm hit must not invoke upstream fetch');

  // Filtered ?sym=NVDA gets distinct ETag and shares canonical cache
  const fullEtag = warmResp.headers.get('etag');
  const symResp = await ctx.worker.fetch(new Request('https://test/api/live?sym=NVDA'), liveEnv, swrCtx);
  assert.equal(symResp.status, 200);
  assert.notEqual(symResp.headers.get('etag'), fullEtag, 'Filtered ?sym= must have distinct ETag');
  const symJson = await symResp.json();
  assert.equal(symJson.count, 1);
  assert.equal(symJson.quotes[0].sym, 'NVDA');
  assert.equal(totalFetchCount, 4 + yahooSparkCalls, 'Filtered ?sym= should reuse canonical cache');

  // 4. Bounded concurrency + single-flight deduplication + hard Yahoo fallback cap (< 50 CF subrequests even during total CNBC outage)
  ctx.resetWorkerCaches();
  mockCache.store.clear();
  let active = 0;
  let maxConcurrent = 0;
  let dedupFetches = 0;
  ctx.fetch = async (url) => {
    if (!String(url).includes('yahoo.com')) return { ok: false, status: 503 };
    dedupFetches++;
    active++;
    if (active > maxConcurrent) maxConcurrent = active;
    await new Promise((r) => setTimeout(r, 8));
    active--;
    return makeYahooResponse(321);
  };
  const concurrentResps = await Promise.all([
    ctx.worker.fetch(new Request('https://test/api/live?force=1'), liveEnv, {}),
    ctx.worker.fetch(new Request('https://test/api/live?force=1'), liveEnv, {}),
    ctx.worker.fetch(new Request('https://test/api/live?force=1'), liveEnv, {}),
  ]);
  assert.ok(concurrentResps.every((r) => r.status === 200));
  const configuredConc = vm.runInContext('WORKER_CONFIG.YAHOO_CONCURRENCY', ctx);
  const maxFallbackCap = vm.runInContext('WORKER_CONFIG.MAX_YAHOO_FALLBACK_CALLS', ctx);
  assert.ok(maxConcurrent <= configuredConc, `maxConcurrent ${maxConcurrent} exceeded cap ${configuredConc}`);
  assert.equal(dedupFetches, maxFallbackCap, '3 concurrent refreshes must deduplicate and cap Yahoo fallback safely below CF 50-subrequest limit');

  // 5. Upstream hang/timeout -> tight deadline KV fallback with honest original timestamp (never hangs, never fabricates)
  ctx.resetWorkerCaches();
  mockCache.store.clear();
  const savedTimings = vm.runInContext('({...WORKER_CONFIG})', ctx);
  vm.runInContext(`
    WORKER_CONFIG.YAHOO_TIMEOUT_MS = 40;
    WORKER_CONFIG.WSCN_TIMEOUT_MS = 40;
    WORKER_CONFIG.LIVE_REFRESH_BUDGET_MS = 100;
    WORKER_CONFIG.LIVE_STALE_WAIT_MS = 60;
    WORKER_CONFIG.LIVE_FORCE_WAIT_MS = 60;
    WORKER_CONFIG.NEWS_STALE_WAIT_MS = 60;
    WORKER_CONFIG.NEWS_FORCE_WAIT_MS = 60;
  `, ctx);
  const oldLive = makeLiveSnapshot(2 * 3600_000, 88); // 2 hours old (beyond SWR window)
  const oldNews = {
    updatedAt: ctx.formatCnTimestamp(new Date(Date.now() - 2 * 3600_000)),
    count: 1,
    items: [{ event_id: 'wscn-old', title: '美股旧缓存测试新闻标题', summary: '旧摘要', tag: '美股快讯', source: '华尔街见闻', pubDate: '2026-11-27 10:00 UTC+8', link: 'https://example.com/old' }],
  };
  let fallbackKvPuts = 0;
  const fallbackEnv = {
    DESK_STATE: {
      get: async (k) => (k === 'live' ? oldLive : k === 'news' ? oldNews : k === 'state' ? kvStateVal : null),
      put: async () => { fallbackKvPuts++; },
    },
  };
  let sawAbort = false;
  ctx.fetch = async (url, opts) => new Promise((_, reject) => {
    // Keep a ref'd timer simulating an open network socket so Node does not exit
    // while waiting for the unref'd AbortSignal.timeout() handle to fire.
    const keepAlive = setTimeout(() => reject(new Error('Safety timeout')), 2000);
    if (opts && opts.signal) {
      opts.signal.addEventListener('abort', () => {
        clearTimeout(keepAlive);
        sawAbort = true;
        reject(new Error('Aborted by timeout'));
      });
    }
  });
  const bgTasks = [];
  const fbCtx = { waitUntil: (p) => bgTasks.push(p) };
  const tStart = Date.now();
  const fbLiveResp = await ctx.worker.fetch(new Request('https://test/api/live'), fallbackEnv, fbCtx);
  const fbLiveMs = Date.now() - tStart;
  assert.equal(fbLiveResp.status, 200);
  assert.equal(fbLiveResp.headers.get('x-desk-cache'), 'KV-FALLBACK');
  const fbLiveJson = await fbLiveResp.json();
  assert.equal(fbLiveJson.updatedAt, oldLive.updatedAt, 'Fallback must preserve honest KV updatedAt');
  assert.ok(fbLiveMs < 350, `Hung upstream must fall back quickly, took ${fbLiveMs}ms`);

  const tNewsStart = Date.now();
  const fbNewsResp = await ctx.worker.fetch(new Request('https://test/api/news?force=1'), fallbackEnv, fbCtx);
  const fbNewsMs = Date.now() - tNewsStart;
  assert.equal(fbNewsResp.status, 200);
  assert.equal(fbNewsResp.headers.get('x-desk-cache'), 'KV-FALLBACK');
  const fbNewsJson = await fbNewsResp.json();
  assert.equal(fbNewsJson.updatedAt, oldNews.updatedAt, 'News fallback must preserve honest KV updatedAt');
  assert.ok(fbNewsMs < 350, `Hung WSCN upstream must fall back quickly, took ${fbNewsMs}ms`);

  await Promise.all(bgTasks);
  assert.ok(sawAbort, 'Hung fetch must receive AbortSignal timeout abort');
  assert.equal(fallbackKvPuts, 0, 'Total upstream failure must NOT overwrite KV with fake fresh timestamp');

  // 6. `/api/health` fast non-blocking path (0 upstream fetches when KV already populated)
  ctx.resetWorkerCaches();
  mockCache.store.clear();
  let healthUpstreamCalls = 0;
  ctx.fetch = async () => {
    healthUpstreamCalls++;
    return makeYahooResponse(999);
  };
  const healthResp = await ctx.worker.fetch(new Request('https://test/api/health'), fallbackEnv, {});
  assert.equal(healthResp.status, 200);
  const healthJson = await healthResp.json();
  assert.equal(healthJson.ok, true);
  assert.equal(healthJson.quotesCount, oldLive.count);
  assert.equal(healthJson.newsCount, oldNews.count);
  assert.equal(healthUpstreamCalls, 0, '/api/health must not trigger synchronous upstream fetches when KV exists');

  // 7. `/api/news` SWR background refresh + limit slicing distinct ETag
  Object.assign(vm.runInContext('WORKER_CONFIG', ctx), savedTimings);
  ctx.resetWorkerCaches();
  mockCache.store.clear();
  const swrNewsSeed = {
    updatedAt: ctx.formatCnTimestamp(new Date(Date.now() - 120_000)), // 2m old (> 60s fresh, < 15m SWR)
    count: 2,
    items: [
      { event_id: 'wscn-a', title: '美股旧快讯一测试', summary: '摘要1', tag: '美股快讯', source: '华尔街见闻', pubDate: '2026-11-27 12:00 UTC+8', link: 'https://example.com/a' },
      { event_id: 'wscn-b', title: '美股旧快讯二测试', summary: '摘要2', tag: '美股快讯', source: '华尔街见闻', pubDate: '2026-11-27 11:55 UTC+8', link: 'https://example.com/b' },
    ],
  };
  const newsKv = new Map([['news', swrNewsSeed]]);
  let newsBgPuts = 0;
  const newsEnv = {
    DESK_STATE: {
      get: async (k) => newsKv.get(k) || null,
      put: async (k, v) => {
        newsBgPuts++;
        newsKv.set(k, JSON.parse(v));
      },
    },
  };
  const freshSec = Math.floor(Date.now() / 1000) - 10;
  ctx.fetch = async () => ({
    ok: true,
    json: async () => ({
      data: {
        items: [
          { id: 901, title: '英伟达新一代算力架构发布更新', uri: 'https://example.com/new1', display_time: freshSec },
          { id: 902, title: '美联储官员释放通胀观察信号', uri: 'https://example.com/new2', display_time: freshSec - 30 },
        ],
      },
    }),
  });
  const newsBg = [];
  const swrNewsResp = await ctx.worker.fetch(
    new Request('https://test/api/news'),
    newsEnv,
    { waitUntil: (p) => newsBg.push(p) }
  );
  assert.equal(swrNewsResp.status, 200);
  assert.equal(swrNewsResp.headers.get('x-desk-cache'), 'KV-STALE');
  assert.equal((await swrNewsResp.json()).items[0].event_id, 'wscn-a');
  await Promise.all(newsBg);
  assert.equal(newsBgPuts, 2, 'Ordered news publish writes immutable kv_v version key + legacy news mirror');

  const freshNewsResp = await ctx.worker.fetch(new Request('https://test/api/news'), newsEnv, {});
  assert.equal(freshNewsResp.headers.get('x-desk-cache'), 'MEM-HIT');
  const fullNewsEtag = freshNewsResp.headers.get('etag');
  assert.equal((await freshNewsResp.json()).items[0].event_id, 'wscn-901');
  const slicedNewsResp = await ctx.worker.fetch(new Request('https://test/api/news?limit=1'), newsEnv, {});
  assert.notEqual(slicedNewsResp.headers.get('etag'), fullNewsEtag, '?limit=1 must have distinct ETag');
  assert.equal((await slicedNewsResp.json()).count, 1);

  // 8. ORIGIN-FRESH ETag parity (must yield 304 on immediate next revalidation against MEM-HIT)
  ctx.resetWorkerCaches();
  mockCache.store.clear();
  const veryOldLive = makeLiveSnapshot(2 * 3600_000, 77);
  const veryOldNews = {
    updatedAt: ctx.formatCnTimestamp(new Date(Date.now() - 2 * 3600_000)),
    count: 1,
    items: [{ event_id: 'wscn-stale', title: '美股隔夜旧快讯测试', summary: '旧摘要', tag: '美股快讯', source: '华尔街见闻', pubDate: '2026-11-27 08:00 UTC+8', link: 'https://example.com/stale' }],
  };
  const originKv = new Map([['live', veryOldLive], ['news', veryOldNews]]);
  const originEnv = {
    DESK_STATE: {
      get: async (k) => originKv.get(k) || null,
      put: async (k, v) => originKv.set(k, JSON.parse(v)),
    },
  };
  ctx.fetch = async (url) => {
    if (String(url).includes('yahoo.com')) return makeYahooResponse(777);
    return {
      ok: true,
      json: async () => ({
        data: {
          items: [
            { id: 951, title: '标普盘中走强测试新闻一', uri: 'https://example.com/o1', display_time: freshSec },
          ],
        },
      }),
    };
  };
  const originLiveRes = await ctx.worker.fetch(new Request('https://test/api/live'), originEnv, {});
  assert.equal(originLiveRes.status, 200);
  assert.equal(originLiveRes.headers.get('x-desk-cache'), 'ORIGIN-FRESH');
  const originLiveEtag = originLiveRes.headers.get('etag');
  assert.ok(originLiveEtag && originLiveEtag.startsWith('W/"live-'), `Expected W/"live-..." ETag, got ${originLiveEtag}`);
  const nextLive304 = await ctx.worker.fetch(
    new Request('https://test/api/live', { headers: { 'If-None-Match': originLiveEtag } }),
    originEnv,
    {}
  );
  assert.equal(nextLive304.status, 304, 'Immediate revalidation after ORIGIN-FRESH live must return 304');
  assert.equal(await nextLive304.text(), '');

  const originNewsRes = await ctx.worker.fetch(new Request('https://test/api/news'), originEnv, {});
  assert.equal(originNewsRes.status, 200);
  assert.equal(originNewsRes.headers.get('x-desk-cache'), 'ORIGIN-FRESH');
  const originNewsEtag = originNewsRes.headers.get('etag');
  assert.ok(originNewsEtag && originNewsEtag.startsWith('W/"news-'), `Expected W/"news-..." ETag, got ${originNewsEtag}`);
  const nextNews304 = await ctx.worker.fetch(
    new Request('https://test/api/news', { headers: { 'If-None-Match': originNewsEtag } }),
    originEnv,
    {}
  );
  assert.equal(nextNews304.status, 304, 'Immediate revalidation after ORIGIN-FRESH news must return 304');
  assert.equal(await nextNews304.text(), '');

  // 9. raceWithDeadline handles late & immediate promise rejections without unhandledRejection
  let unhandledCount = 0;
  const onUnhandled = () => { unhandledCount++; };
  process.on('unhandledRejection', onUnhandled);
  const immediateRej = await ctx.raceWithDeadline(Promise.reject(new Error('boom')), 50, 'fallback-1');
  assert.equal(immediateRej.timedOut, true);
  assert.equal(immediateRej.value, 'fallback-1');
  const lateRej = await ctx.raceWithDeadline(
    new Promise((_, rej) => setTimeout(() => rej(new Error('late-boom')), 30)),
    10,
    'fallback-2'
  );
  assert.equal(lateRej.timedOut, true);
  assert.equal(lateRej.value, 'fallback-2');
  await new Promise((r) => setTimeout(r, 50));
  process.off('unhandledRejection', onUnhandled);
  assert.equal(unhandledCount, 0, 'raceWithDeadline must never emit unhandledRejection');

  // 10. Scheduled maintenance: APAC/EU live coverage, KV warm throttle, research auto-dispatch cadence & cooldown
  assert.ok(
    edgeSymbols.includes('^N225') &&
    edgeSymbols.includes('^HSI') &&
    edgeSymbols.includes('^GDAXI') &&
    edgeSymbols.includes('ES=F') &&
    edgeSymbols.includes('NQ=F') &&
    edgeSymbols.includes('2330.TW') &&
    edgeSymbols.includes('000660.KS') &&
    edgeSymbols.includes('005930.KS') &&
    edgeSymbols.includes('ASML.AS')
  );
  assert.equal(ctx.isBoilerplateNoise('韩国高考作弊查处量激增 涉智能设备案件增至去年3.6倍'), true);
  assert.equal(ctx.isBoilerplateNoise('传小米AI眼镜2代或将于12月中旬发布，客服回应'), true);
  assert.equal(ctx.isBoilerplateNoise('SK海力士大涨6%带动韩国KOSPI创收盘新高'), false);

  // Cross-market APAC close window (2026-11-27 14:40 UTC+8 = 06:40 UTC) dispatches even if state is only 50m old
  const apacCloseNow = new Date('2026-11-27T06:40:00Z');
  const preApacCloseState = { serverSyncedAt: '2026/11/27 13:50:00 UTC+8', history: [] };
  const apacDec = ctx.evaluateResearchDispatch(preApacCloseState, null, apacCloseNow);
  assert.equal(apacDec.shouldDispatch, true);
  assert.equal(apacDec.reason, 'cross_market_apac_close');
  // Once synced inside the APAC close window (14:38 UTC+8), does not re-dispatch
  const doneApacCloseState = { serverSyncedAt: '2026/11/27 14:38:00 UTC+8', history: [] };
  assert.equal(ctx.evaluateResearchDispatch(doneApacCloseState, null, apacCloseNow).shouldDispatch, false);
  // Cross-market EU open window (2026-11-27 16:10 UTC+8 = 08:10 UTC) dispatches when last sync was 14:40 UTC+8
  const euOpenNow = new Date('2026-11-27T08:10:00Z');
  const euDec = ctx.evaluateResearchDispatch({ serverSyncedAt: '2026/11/27 14:40:00 UTC+8', history: [] }, null, euOpenNow);
  assert.equal(euDec.shouldDispatch, true);
  assert.equal(euDec.reason, 'cross_market_eu_open');

  // Active US intraday (2026-11-25 15:00 UTC = 10:00 ET): 25m old state triggers 20m active dispatch
  const activeNow = new Date('2026-11-25T15:00:00Z');
  const staleActiveState = { serverSyncedAt: ctx.formatCnTimestamp(new Date(activeNow.getTime() - 25 * 60_000)), history: [] };
  const freshActiveState = { serverSyncedAt: ctx.formatCnTimestamp(new Date(activeNow.getTime() - 10 * 60_000)), history: [] };
  assert.equal(ctx.evaluateResearchDispatch(staleActiveState, null, activeNow).shouldDispatch, true);
  assert.equal(ctx.evaluateResearchDispatch(staleActiveState, null, activeNow).reason, 'active_20m_due');
  assert.equal(ctx.evaluateResearchDispatch(freshActiveState, null, activeNow).shouldDispatch, false);
  // Weekday off-hours (2026-11-25 04:00 UTC = 23:00 ET prior day, Wed Asia open): 60m triggers hourly dispatch
  const weekdayIdleNow = new Date('2026-11-25T05:00:00Z');
  const staleWeekdayState = { serverSyncedAt: ctx.formatCnTimestamp(new Date(weekdayIdleNow.getTime() - 60 * 60_000)), history: [] };
  assert.equal(ctx.evaluateResearchDispatch(staleWeekdayState, null, weekdayIdleNow).reason, 'weekday_hourly_due');
  // Weekend off-hours (2026-11-28 15:00 UTC = Sat 10:00 ET): 80m stays fresh, 120m triggers 2h dispatch
  const weekendNow = new Date('2026-11-28T15:00:00Z');
  assert.equal(ctx.evaluateResearchDispatch({ serverSyncedAt: ctx.formatCnTimestamp(new Date(weekendNow.getTime() - 80 * 60_000)), history: [] }, null, weekendNow).shouldDispatch, false);
  assert.equal(ctx.evaluateResearchDispatch({ serverSyncedAt: ctx.formatCnTimestamp(new Date(weekendNow.getTime() - 120 * 60_000)), history: [] }, null, weekendNow).reason, 'idle_2h_due');
  // Cooldown (12m) prevents duplicate dispatch
  assert.equal(
    ctx.evaluateResearchDispatch(staleActiveState, { lastDispatchedAt: new Date(activeNow.getTime() - 8 * 60_000).toISOString() }, activeNow).reason,
    'cooldown'
  );
  // Post-close rebalance on early-close day 2026-11-27 13:35 ET (18:35 UTC) triggers rebalance even if state is 25m old
  const earlyCloseRebalNow = new Date('2026-11-27T18:35:00Z');
  const recentPreCloseState = {
    serverSyncedAt: ctx.formatCnTimestamp(new Date(earlyCloseRebalNow.getTime() - 25 * 60_000)),
    history: [{ time: '2026-11-28 01:55 UTC+8', type: '防抖锁定' }],
  };
  const rebalDecision = ctx.evaluateResearchDispatch(recentPreCloseState, null, earlyCloseRebalNow);
  assert.equal(rebalDecision.shouldDispatch, true);
  assert.equal(rebalDecision.reason, 'post_close_rebalance');
  assert.equal(rebalDecision.forceRebalance, false);
  // Already rebalanced after 13:30 ET skips duplicate rebalance
  const doneRebalState = {
    serverSyncedAt: ctx.formatCnTimestamp(new Date(earlyCloseRebalNow.getTime() - 5 * 60_000)),
    history: [{ time: '2026-11-28 02:32 UTC+8', type: '主线复盘' }],
  };
  assert.equal(ctx.evaluateResearchDispatch(doneRebalState, null, earlyCloseRebalNow).shouldDispatch, false);

  // Full worker.scheduled() execution: refreshes stale live/news and dispatches GitHub workflow when token configured
  ctx.resetWorkerCaches();
  mockCache.store.clear();
  const schedKv = new Map([
    ['state', staleActiveState],
    ['live', makeLiveSnapshot(30 * 60_000, 120)],
    ['news', { updatedAt: ctx.formatCnTimestamp(new Date(activeNow.getTime() - 30 * 60_000)), count: 1, items: [{ event_id: 'old', title: '美股旧新闻测试条目', summary: 'old', tag: '美股快讯', source: '华尔街见闻', pubDate: '2026-11-25 22:00 UTC+8', link: 'https://example.com/old' }] }],
  ]);
  const dispatchCalls = [];
  const callOrder = [];
  ctx.fetch = async (url, opts) => {
    const u = String(url);
    if (u.includes('api.github.com')) {
      callOrder.push('github');
      dispatchCalls.push({ url: u, method: opts.method, body: JSON.parse(opts.body) });
      return { ok: true, status: 204 };
    }
    if (u.includes('quote.cnbc.com')) {
      callOrder.push('cnbc');
      const syms = decodeURIComponent(new URL(u).searchParams.get('symbols') || '').split('|').filter(Boolean);
      return {
        ok: true,
        json: async () => ({
          FormattedQuoteResult: {
            FormattedQuote: syms.map((s) => ({ symbol: s, code: 0, curmktstatus: 'REG_MKT', last: '444.00', change_pct: '+0.80%', last_time: '2026-11-25T10:00:00.000-0500' })),
          },
        }),
      };
    }
    if (u.includes('yahoo.com')) {
      callOrder.push('yahoo');
      return makeYahooResponse(444);
    }
    callOrder.push('wscn');
    return {
      ok: true,
      json: async () => ({
        data: { items: [{ id: 888, title: '标普盘中走强测试快讯', uri: 'https://example.com/s1', display_time: Math.floor(Date.now() / 1000) - 30 }] },
      }),
    };
  };
  const schedBg = [];
  const schedEnv = {
    GH_DISPATCH_TOKEN: 'test-token-only',
    DESK_STATE: {
      get: async (k) => schedKv.get(k) || null,
      put: async (k, v) => schedKv.set(k, JSON.parse(v)),
    },
  };
  const schedResult = await ctx.worker.scheduled(
    { scheduledTime: activeNow.getTime(), cron: '*/5 * * * *' },
    schedEnv,
    { waitUntil: (p) => schedBg.push(p) }
  );
  await Promise.all(schedBg);
  assert.equal(callOrder[0], 'github', 'Scheduled maintenance must dispatch GitHub workflow FIRST before quote/news fetches');
  const maxSchedCalls = isNightRightNow ? 14 : 10;
  assert.ok(callOrder.length <= maxSchedCalls, `Scheduled maintenance must stay far under CF 50-subrequest limit (got ${callOrder.length}, max ${maxSchedCalls})`);
  assert.equal(schedResult.refreshedLive, true);
  assert.equal(schedResult.refreshedNews, true);
  assert.equal(schedResult.dispatch.dispatched, true);
  assert.equal(dispatchCalls.length, 1);
  assert.equal(dispatchCalls[0].body.inputs.deploy_worker, 'false');
  assert.equal(schedKv.get('dispatch_meta').lastStatus, 'dispatched');

  // Failed GitHub dispatch must NOT stamp lastDispatchedAt cooldown, allowing immediate retry on next tick
  const failKv = new Map([['state', staleActiveState]]);
  const failEnv = {
    GH_DISPATCH_TOKEN: 'test-token-only',
    DESK_STATE: {
      get: async (k) => failKv.get(k) || null,
      put: async (k, v) => failKv.set(k, JSON.parse(v)),
    },
  };
  ctx.fetch = async () => ({ ok: false, status: 502 });
  const failRes = await ctx.maybeDispatchResearchWorkflow(failEnv, {}, activeNow);
  assert.equal(failRes.dispatched, false);
  const failMeta = failKv.get('dispatch_meta');
  assert.equal(failMeta.lastDispatchedAt, null, 'Failed dispatch must never poison cooldown with lastDispatchedAt');
  assert.ok(failMeta.lastErrorAt, 'Failed dispatch should record lastErrorAt for observability');
  const nextTickDecision = ctx.evaluateResearchDispatch(staleActiveState, failMeta, new Date(activeNow.getTime() + 5 * 60_000));
  assert.equal(nextTickDecision.shouldDispatch, true, 'Next 5-min cron tick must retry immediately after failed dispatch');

  // Edge Nasdaq premarket parser (EST & EDT) and session_rotation aggregation
  const estParsed = ctx.parseNasdaqEtTimestamp('Nov 27, 2026 6:31 AM ET');
  assert.equal(estParsed.toISOString(), '2026-11-27T11:31:00.000Z');
  const edtParsed = ctx.parseNasdaqEtTimestamp('Jul 15, 2026 6:30 AM ET');
  assert.equal(edtParsed.toISOString(), '2026-07-15T10:30:00.000Z');
  const preNow = new Date('2026-11-27T11:32:00Z');
  const spyPrint = ctx.parseNasdaqPrint('SPY', {
    marketStatus: 'Pre-Market',
    primaryData: { lastSalePrice: '$729.37', percentageChange: '+1.77%', lastTradeTimestamp: 'Nov 27, 2026 6:31 AM ET' },
  }, preNow, 'PRE_MARKET');
  const litePrint = ctx.parseNasdaqPrint('LITE', {
    marketStatus: 'Pre-Market',
    primaryData: { lastSalePrice: '$517.46', percentageChange: '+8.58%', lastTradeTimestamp: 'Nov 27, 2026 6:31 AM ET' },
  }, preNow, 'PRE_MARKET');
  const cohrPrint = ctx.parseNasdaqPrint('COHR', {
    marketStatus: 'Pre-Market',
    primaryData: { lastSalePrice: '$212.69', percentageChange: '+8.41%', lastTradeTimestamp: 'Nov 27, 2026 6:31 AM ET' },
  }, preNow, 'PRE_MARKET');
  assert.equal(litePrint.price, 517.46);
  const edgeRot = ctx.compareEdgeSessionPrints(new Map([['SPY', spyPrint], ['LITE', litePrint], ['COHR', cohrPrint]]), preNow, 'PRE_MARKET');
  assert.equal(edgeRot.themes.length, 1);
  assert.equal(edgeRot.themes[0].name, '光模块与高速互联');
  assert.equal(edgeRot.themes[0].excess, 6.73);
  // Blank percentageChange in Nasdaq payload must return null, never coerce to 0
  assert.equal(ctx.parseNasdaqPrint('ITB', {
    marketStatus: 'Pre-Market',
    primaryData: { lastSalePrice: '$98.34', percentageChange: '', lastTradeTimestamp: 'Nov 27, 2026 6:31 AM ET' },
  }, preNow, 'PRE_MARKET'), null);

  // CNBC batch real-time parser: PRE_MARKET + INTRADAY + stale/date-only rejection
  const cnbcPreSpy = ctx.parseCnbcPrint({
    symbol: 'SPY',
    curmktstatus: 'PRE_MKT',
    ExtendedMktQuote: { type: 'PRE_MKT', last: '728.46', change_pct: '+1.64%', last_time: '2026-11-27T06:31:36.251-0500' },
  }, preNow, 'PRE_MARKET');
  const cnbcPreAsml = ctx.parseCnbcPrint({
    symbol: 'ASML',
    curmktstatus: 'PRE_MKT',
    ExtendedMktQuote: { type: 'PRE_MKT', last: '1,336.73', change_pct: '+2.58%', last_time: '2026-11-27T06:31:30.000-0500' },
  }, preNow, 'PRE_MARKET');
  assert.equal(cnbcPreSpy.price, 728.46);
  assert.equal(cnbcPreSpy.change, 1.64);
  assert.equal(cnbcPreAsml.price, 1336.73);
  assert.equal(ctx.parseCnbcPrint({
    symbol: 'SPY',
    curmktstatus: 'REG_MKT',
    last: '716.70',
    change_pct: '-0.29%',
    last_time: '2026-11-25',
  }, new Date('2026-11-27T15:00:00Z'), 'INTRADAY'), null);
  const cnbcRegSpy = ctx.parseCnbcPrint({
    symbol: 'SPY',
    curmktstatus: 'REG_MKT',
    last: '731.20',
    change_pct: '+2.02%',
    last_time: '2026-11-27T09:59:10.000-0500',
  }, new Date('2026-11-27T15:00:00Z'), 'INTRADAY');
  assert.equal(cnbcRegSpy.price, 731.2);
  assert.equal(cnbcRegSpy.change, 2.02);

  // 11. KV write throttling protects free 1,000 writes/day cap during frequent live refreshes
  ctx.resetWorkerCaches();
  mockCache.store.clear();
  const recentLive = makeLiveSnapshot(45_000, 150); // 45s old: stale for display (>25s), but < 210s KV write throttle
  let throttledKvPuts = 0;
  const throttleEnv = {
    DESK_STATE: {
      get: async (k) => (k === 'live' ? recentLive : null),
      put: async () => { throttledKvPuts++; },
    },
  };
  ctx.fetch = async (url) => {
    const u = String(url);
    if (u.includes('quote.cnbc.com')) {
      const syms = decodeURIComponent(new URL(u).searchParams.get('symbols') || '').split('|').filter(Boolean);
      return {
        ok: true,
        json: async () => ({
          FormattedQuoteResult: {
            FormattedQuote: syms.map((s) => ({ symbol: s, code: 0, curmktstatus: 'REG_MKT', last: '600.00', change_pct: '+0.50%', last_time: '2026-11-27T10:00:00.000-0500' })),
          },
        }),
      };
    }
    return makeYahooResponse(600);
  };
  const throttleBg = [];
  const throttleRes = await ctx.worker.fetch(
    new Request('https://test/api/live?force=1'),
    throttleEnv,
    { waitUntil: (p) => throttleBg.push(p) }
  );
  await Promise.all(throttleBg);
  assert.equal(throttleRes.status, 200);
  assert.equal((await throttleRes.json()).quotes[0].price, 600);
  assert.equal(throttledKvPuts, 0, 'Recent live KV (<210s) must skip redundant KV write while serving fresh RAM quote');

  // 12. VPS origin proxy mode: zero KV reads/writes, transparent header forwarding, and cron short-circuit
  let proxyKvOps = 0;
  let proxySeenTarget = '';
  let proxySeenSecret = '';
  ctx.fetch = async (url, opts) => {
    proxySeenTarget = String(url);
    proxySeenSecret = opts?.headers?.get ? opts.headers.get('X-Desk-Origin-Secret') : '';
    return new Response(JSON.stringify({ ok: true, runtimeMode: 'vps-daemon' }), {
      status: 200,
      headers: { 'Content-Type': 'application/json', 'ETag': 'W/"vps-1"' },
    });
  };
  const vpsEnv = {
    VPS_ORIGIN_URL: 'https://43-110-59-73.sslip.io/',
    VPS_ORIGIN_SECRET: 'top-secret-origin',
    DESK_STATE: {
      get: async () => { proxyKvOps++; return null; },
      put: async () => { proxyKvOps++; },
    },
  };
  const vpsRootResp = await ctx.worker.fetch(new Request('https://test/'), vpsEnv, {});
  assert.equal(vpsRootResp.status, 200);
  assert.equal(vpsRootResp.headers.get('x-desk-cache'), 'MEM-HIT', 'Root SPA HTML should serve directly from Cloudflare Edge even in VPS proxy mode');
  const vpsResp = await ctx.worker.fetch(new Request('https://test/api/health?foo=1'), vpsEnv, {});
  assert.equal(vpsResp.status, 200);
  assert.equal(vpsResp.headers.get('x-desk-proxy'), 'vps-origin');
  assert.equal(proxySeenTarget, 'https://43-110-59-73.sslip.io/api/health?foo=1');
  assert.equal(proxySeenSecret, 'top-secret-origin');
  assert.equal((await vpsResp.json()).runtimeMode, 'vps-daemon');
  const vpsSched = await ctx.worker.scheduled({ scheduledTime: Date.now() }, vpsEnv, {});
  assert.equal(vpsSched.skipped, true);
  assert.equal(proxyKvOps, 0, 'VPS origin mode must perform zero KV operations');

  // 13. CNBC OFF_HOURS UNCH/POST_MKT rollover preserves verified cached regular chg + news noise & tag fixes
  assert.equal(ctx.classifyNewsTag('恒生科技指数盘中下跌2%'), '全市场宏观');
  assert.equal(ctx.classifyNewsTagForWire('纳斯达克100指数期货跌幅扩大至1%', '科技股走弱，英伟达盘前小幅回落'), '全市场宏观');
  assert.equal(ctx.isBoilerplateNoise('早间要闻汇总'), true);
  assert.equal(ctx.isBoilerplateNoise('北京：拓展空天技术关键应用 建设商业遥感、太空算力'), true);
  assert.equal(ctx.isBoilerplateNoise('阿里云刘伟光：AI Coding在企业中的价值远未释放'), true);
  assert.equal(ctx.isBoilerplateNoise('印度10年期国债收益率上行5个基点至7.34%'), true);
  assert.equal(ctx.isBoilerplateNoise('美联储官员称利率路径仍取决于通胀数据'), false);

  const flatReg = ctx.parseCnbcLiveQuote(
    { symbol: 'SPY', code: 0, curmktstatus: 'REG_MKT', last: '739.05', change_pct: 'UNCH', last_time: '2026-12-01T15:59:00.000-0500' },
    'SPY', '标普500 ETF', '2026-12-01T20:59:05Z', false
  );
  assert.equal(flatReg.chg, 0, 'REG_MKT UNCH should parse as 0%');
  const postUnch = ctx.parseCnbcLiveQuote(
    { symbol: 'SPY', code: 0, curmktstatus: 'POST_MKT', last: '739.05', change_pct: 'UNCH', last_time: '2026-12-01T21:10:00Z' },
    'SPY', '标普500 ETF', '2026-12-02T04:55:00Z', false
  );
  assert.equal(postUnch.chg, null, 'POST_MKT UNCH should parse as null so cached close chg can be preserved');

  ctx.resetWorkerCaches();
  mockCache.store.clear();
  const rolloverSeed = makeLiveSnapshot(120000, 100);
  rolloverSeed.quotes = rolloverSeed.quotes.map((q) => {
    if (q.sym === 'SPY') return { ...q, price: 739.05, chg: 0.84, source: 'yahoo_v8' };
    if (q.sym === 'NVDA') return { ...q, price: 156.67, chg: 2.7, source: 'yahoo_v8' };
    return q;
  });
  const RealDate = ctx.Date;
  class OffHoursDate extends RealDate {
    constructor(...args) {
      super(...(args.length ? args : ['2026-12-02T04:55:00Z']));
    }
    static now() {
      return RealDate.parse('2026-12-02T04:55:00Z');
    }
  }
  ctx.Date = OffHoursDate;
  try {
    ctx.fetch = async (url) => {
      const u = String(url);
      if (u.includes('quote.cnbc.com')) {
        const syms = decodeURIComponent(new URL(u).searchParams.get('symbols') || '').split('|').filter(Boolean);
        return {
          ok: true,
          json: async () => ({
            FormattedQuoteResult: {
              FormattedQuote: syms.map((s) => {
                if (s === 'SPY') {
                  return { symbol: 'SPY', code: 0, curmktstatus: 'POST_MKT', last: '739.05', change_pct: 'UNCH', last_time: '2026-12-01T21:10:00Z' };
                }
                if (s === 'NVDA') {
                  return { symbol: 'NVDA', code: 0, curmktstatus: 'POST_MKT', last: '156.67', change_pct: '+0.16%', last_time: '2026-12-01T21:15:00Z' };
                }
                return { symbol: s, code: 0, curmktstatus: 'POST_MKT', last: '100.00', change_pct: 'UNCH', last_time: '2026-12-01T21:10:00Z' };
              }),
            },
          }),
        };
      }
      return makeYahooResponse(100);
    };
    const rolledRes = await ctx.fetchAndStoreLive(
      { DESK_STATE: { get: async () => null, put: async () => {} } },
      {},
      'https://test/api/live',
      rolloverSeed,
      false,
      null,
      true,
      0
    );
    const spyRoll = rolledRes.quotes.find((q) => q.sym === 'SPY');
    const nvdaRoll = rolledRes.quotes.find((q) => q.sym === 'NVDA');
    assert.equal(spyRoll.chg, 0.84, 'OFF_HOURS CNBC UNCH must preserve verified cached SPY chg');
    assert.equal(nvdaRoll.chg, 2.7, 'OFF_HOURS CNBC POST_MKT rollover at exact same close must preserve verified NVDA chg');
  } finally {
    ctx.Date = RealDate;
  }

  // 15. Cyber & Quantum premarket leadership, sliding-window alignment, UNCH=0, and stub-tick filter
  {
    const tNow = new Date('2026-12-03T10:22:45Z');
    const mk = (sym, chg, ts) => ctx.parseCnbcPrint({
      symbol: sym,
      last: '100.00',
      curmktstatus: 'PRE_MKT',
      ExtendedMktQuote: { type: 'PRE_MKT', last: String((100 * (1 + chg / 100)).toFixed(2)), change_pct: chg === 0 ? 'UNCH' : `${chg}%`, last_time: ts },
    }, tNow, 'PRE_MARKET');
    const pMap = new Map([
      ['SPY', mk('SPY', -0.56, '2026-12-03T05:22:40.000-0500')],
      ['IONQ', mk('IONQ', 9.62, '2026-12-03T05:22:42.000-0500')],
      ['RGTI', mk('RGTI', 10.42, '2026-12-03T05:22:42.000-0500')],
      ['QBTS', mk('QBTS', 8.96, '2026-12-03T05:22:34.000-0500')],
      ['CRWD', mk('CRWD', 6.59, '2026-12-03T05:21:57.000-0500')],
      ['PANW', mk('PANW', 7.91, '2026-12-03T05:22:31.000-0500')],
      ['NET', mk('NET', 9.58, '2026-12-03T05:22:12.000-0500')],
      ['FTNT', mk('FTNT', 0, '2026-12-03T05:21:48.000-0500')], // UNCH -> 0%
      ['ZS', mk('ZS', 7.33, '2026-12-03T05:09:17.000-0500')],   // >10m behind SPY -> trimmed cleanly
    ]);
    const rot = ctx.compareEdgeSessionPrints(pMap, tNow, 'PRE_MARKET');
    assert.equal(rot.themes[0].name, '量子计算与加密安全');
    assert.equal(rot.themes[1].name, '网络安全与零信任');
    assert.equal(rot.themes[1].members.map((m) => m.sym).join(','), 'CRWD,PANW,NET,FTNT');
    assert.equal(ctx.parseCnbcPrint({
      symbol: 'WDC',
      last: '90.00',
      curmktstatus: 'PRE_MKT',
      ExtendedMktQuote: { type: 'PRE_MKT', last: '9,235.00', change_pct: '+10,161.11%', last_time: '2026-12-03T05:22:40.000-0500' },
    }, tNow, 'PRE_MARKET'), null, 'Corrupt >3.5x extended stub tick must be rejected');
    assert.equal(ctx.classifyNewsTag('美股量子计算概念股盘前上涨，IonQ涨超9%，D-Wave涨超7%'), 'AI与算力');
    assert.equal(ctx.classifyNewsTag('美股网络安全公司盘前普涨，Cloudflare涨近10%，派拓网络涨超7%'), 'AI与算力');
  }

  // 16. H1: Partial rotation-only refresh must NEVER advance batch updatedAt/updatedAtEt; only updated quotes gain ahTsUtc; legacy cache remains readable
  {
    ctx.resetWorkerCaches();
    mockCache.store.clear();
    const preMarketNow = new Date('2026-12-03T11:30:00Z'); // 06:30 ET PRE_MARKET
    const batchTime = new Date(preMarketNow.getTime() - 5 * 60_000); // 5m old (< 15m CRON_LIVE_ACTIVE_MS -> partial rotation path)
    const syms = vm.runInContext('LIVE_SYMBOLS', ctx);
    // Legacy cached live snapshot WITHOUT batchUpdatedAt/rotationUpdatedAt/ahTsUtc fields
    const legacyCachedLive = {
      updatedAt: ctx.formatCnTimestamp(batchTime),
      updatedAtEt: '12-03 06:25 ET',
      marketSession: 'PRE_MARKET',
      session_rotation: null,
      count: syms.length,
      quotes: syms.map(([sym, name], i) => ({
        sym,
        name,
        price: 100 + i,
        chg: 0.5,
        ahPrice: null,
        ahChg: null,
        r5: 1.0,
        r20: 2.0,
        source: 'cnbc_batch',
        tsUtc: '2026-12-02', // date-only prior close
      })),
    };
    const freshNews = {
      updatedAt: ctx.formatCnTimestamp(batchTime),
      count: 1,
      items: [{ event_id: 'n1', title: '美股盘前新鲜测试快讯', summary: 'ok', tag: '美股快讯', source: '华尔街见闻', pubDate: '2026-12-03 19:25 UTC+8', link: 'https://example.com/n1' }],
    };
    const h1Kv = new Map([
      ['live', legacyCachedLive],
      ['news', freshNews],
      ['state', { serverSyncedAt: ctx.formatCnTimestamp(batchTime), history: [] }],
    ]);
    const h1Env = {
      DESK_STATE: {
        get: async (k) => h1Kv.get(k) || null,
        put: async (k, v) => h1Kv.set(k, JSON.parse(v)),
      },
    };
    const RealDateH1 = ctx.Date;
    class FixedPreMarketDate extends RealDateH1 {
      constructor(...args) {
        super(...(args.length ? args : [preMarketNow.getTime()]));
      }
      static now() {
        return preMarketNow.getTime();
      }
    }
    ctx.Date = FixedPreMarketDate;
    try {
      ctx.fetch = async (url) => {
        const u = String(url);
        if (u.includes('quote.cnbc.com')) {
          return {
            ok: true,
            json: async () => ({
              FormattedQuoteResult: {
                FormattedQuote: [
                  { symbol: 'SPY', code: 0, last: '700.00', curmktstatus: 'PRE_MKT', ExtendedMktQuote: { type: 'PRE_MKT', last: '703.50', change_pct: '+0.50%', last_time: '2026-12-03T06:29:40.000-0500' } },
                  { symbol: 'LITE', code: 0, last: '500.00', curmktstatus: 'PRE_MKT', ExtendedMktQuote: { type: 'PRE_MKT', last: '520.00', change_pct: '+4.00%', last_time: '2026-12-03T06:29:42.000-0500' } },
                  { symbol: 'COHR', code: 0, last: '200.00', curmktstatus: 'PRE_MKT', ExtendedMktQuote: { type: 'PRE_MKT', last: '208.00', change_pct: '+4.00%', last_time: '2026-12-03T06:29:44.000-0500' } },
                ],
              },
            }),
          };
        }
        return { ok: false, status: 404 };
      };
      const bg = [];
      const res = await ctx.runScheduledMaintenance(h1Env, { waitUntil: (p) => bg.push(p) }, preMarketNow);
      await Promise.all(bg);
      assert.equal(res.refreshedLive, false, 'Partial rotation refresh must not report full live refresh');
      assert.equal(res.refreshedSessionRotation, true);
      const updated = h1Kv.get('live');
      assert.equal(updated.updatedAt, legacyCachedLive.updatedAt, 'Batch updatedAt MUST remain unchanged on rotation-only refresh');
      assert.equal(updated.updatedAtEt, legacyCachedLive.updatedAtEt, 'Batch updatedAtEt MUST remain unchanged on rotation-only refresh');
      assert.equal(updated.batchUpdatedAt, legacyCachedLive.updatedAt);
      assert.ok(updated.rotationUpdatedAt && updated.rotationUpdatedAt !== updated.batchUpdatedAt, 'Rotation timestamp must record the partial refresh independently');
      const liteQ = updated.quotes.find((q) => q.sym === 'LITE');
      const nvdaQ = updated.quotes.find((q) => q.sym === 'NVDA');
      assert.equal(liteQ.ahPrice, 520);
      assert.equal(liteQ.ahTsUtc, '2026-12-03T11:29:42Z', 'Updated pre-market quote gets its own ahTsUtc');
      assert.equal(liteQ.tsUtc, '2026-12-02', 'Regular close date-only tsUtc remains intact');
      assert.equal(nvdaQ.ahPrice, null, 'Untouched quote must not be fabricated');
      assert.equal(nvdaQ.ahTsUtc, undefined, 'Untouched legacy quote keeps original fields');
      assert.equal(nvdaQ.tsUtc, '2026-12-02');

      // Date-only CNBC quote must stay YYYY-MM-DD (no fabricated T21:00:00Z)
      const dateOnlyQ = ctx.parseCnbcLiveQuote(
        { symbol: 'SPY', code: 0, curmktstatus: 'CLOSED', last: '700.00', change_pct: '+0.10%', last_time: '2026-12-02' },
        'SPY', '标普500 ETF', '2026-12-03T11:30:00Z', false
      );
      assert.equal(dateOnlyQ.tsUtc, '2026-12-02');
    } finally {
      ctx.Date = RealDateH1;
    }
  }

  // 17. M4: Unified calendar module parity + out-of-coverage verification flag
  {
    assert.equal(ctx.detectMarketSession(new Date('2028-07-03T17:05:00Z')).marketSession, 'AFTER_HOURS', '2028-07-03 13:05 EDT must be AFTER_HOURS (early close)');
    assert.equal(ctx.detectMarketSession(new Date('2028-07-03T17:05:00Z')).calendarVerified, true);
    assert.equal(ctx.detectMarketSession(new Date('2029-11-23T18:30:00Z')).calendarVerified, false, '2029 falls outside 2026-2028 verified coverage');
    assert.equal(ctx.detectMarketSession(new Date('2029-11-23T18:30:00Z')).marketSession, 'INTRADAY', 'Out-of-coverage date falls back to regular 16:00 ET close');
    assert.equal(ctx.isPostCloseRebalanceDue({ history: [] }, new Date('2028-07-03T17:35:00Z')).due, true, 'Early-close rebalance triggers at 13:35 EDT on 2028-07-03');
  }

  // 18. M5: Versioned KV commit pointer isolates failed partial release + failed news refresh reports refreshedNews=false
  {
    ctx.resetWorkerCaches();
    mockCache.store.clear();
    const committedKv = new Map([
      ['release_manifest', {
        version: 1,
        releaseId: 'rel-v1',
        committedAtUtc: '2026-12-03T14:00:00Z',
        keys: { state: 'v:rel-v1:state', live: 'v:rel-v1:live', news: 'v:rel-v1:news' },
      }],
      ['v:rel-v1:state', { serverSyncedAt: '2026/12/03 22:00:00 UTC+8', mainlines: [{ id: 'M1', title: 'v1' }] }],
      ['v:rel-v1:live', makeLiveSnapshot(60_000, 100)],
      ['v:rel-v1:news', { updatedAt: '2026/12/03 22:00:00 UTC+8', count: 1, items: [{ event_id: 'v1', title: 'v1测试新闻条目', summary: 'v1', tag: '美股快讯', source: '华尔街见闻', pubDate: '2026-12-03 22:00 UTC+8', link: 'https://example.com/v1' }] }],
      // Uncommitted staged v2 state left behind after a partial KV publish failure
      ['v:rel-v2:state', { serverSyncedAt: '2026/12/03 22:30:00 UTC+8', mainlines: [{ id: 'M1', title: 'v2-uncommitted' }] }],
    ]);
    const commitEnv = {
      DESK_STATE: {
        get: async (k) => committedKv.get(k) || null,
        put: async (k, v) => committedKv.set(k, JSON.parse(v)),
      },
    };
    const stResp = await ctx.worker.fetch(new Request('https://test/api/state?force=1'), commitEnv, {});
    const stBody = await stResp.json();
    assert.equal(stBody.mainlines[0].title, 'v1', 'Worker must serve committed release_manifest v1 and ignore uncommitted v2 staged keys');

    // News fetch failure in runScheduledMaintenance must report refreshedNews=false & channels.news.ok=false
    const failNewsNow = new Date('2026-12-03T16:00:00Z');
    const freshLiveForNewsTest = makeLiveSnapshot(60_000, 100);
    freshLiveForNewsTest.updatedAt = ctx.formatCnTimestamp(new Date(failNewsNow.getTime() - 60_000));
    freshLiveForNewsTest.batchUpdatedAt = freshLiveForNewsTest.updatedAt;
    const staleNewsForFailTest = {
      updatedAt: ctx.formatCnTimestamp(new Date(failNewsNow.getTime() - 60 * 60_000)),
      count: 1,
      items: [{ event_id: 'old-n', title: '美股旧快讯测试条目', summary: 'old', tag: '美股快讯', source: '华尔街见闻', pubDate: '2026-12-03 23:00 UTC+8', link: 'https://example.com/old' }],
    };
    const failNewsKv = new Map([
      ['live', freshLiveForNewsTest],
      ['news', staleNewsForFailTest],
      ['state', { serverSyncedAt: ctx.formatCnTimestamp(failNewsNow), history: [] }],
    ]);
    const failNewsEnv = {
      DESK_STATE: {
        get: async (k) => failNewsKv.get(k) || null,
        put: async (k, v) => failNewsKv.set(k, JSON.parse(v)),
      },
    };
    ctx.fetch = async (url) => {
      if (String(url).includes('wscn')) {
        throw new Error('simulated_wscn_network_down');
      }
      return { ok: false, status: 503 };
    };
    const failNewsRes = await ctx.runScheduledMaintenance(failNewsEnv, {}, failNewsNow);
    assert.equal(failNewsRes.refreshedNews, false, 'Failed news fetch MUST NOT report refreshedNews=true');
    assert.equal(failNewsRes.channels.news.attempted, true);
    assert.equal(failNewsRes.channels.news.ok, false);
    assert.ok(failNewsRes.channels.news.error, 'Failed news fetch should record error detail');
    assert.equal(failNewsRes.channels.news.updatedAt, staleNewsForFailTest.updatedAt, 'Failed news refresh must preserve prior successful timestamp');
  }

  // 19. M5: Out-of-order concurrent async KV writes (t_old < t_new where t_new completes FIRST, t_old completes SECOND)
  //     AND PublishCoordinator Durable Object linearizable CAS must BOTH keep the newer sample visible.
  {
    const kvBacking = new Map();
    const delay = (ms) => new Promise((r) => setTimeout(r, ms));
    const orderedEnv = {
      DESK_STATE: {
        get: async (k) => (kvBacking.has(k) ? JSON.parse(kvBacking.get(k)) : null),
        put: async (k, v) => {
          // Simulate Task A (older sample) finishing MUCH later than Task B (newer sample) even on legacy key!
          if (String(k).includes('taskA') || (k === 'live' && JSON.parse(v).updatedAt.includes('22:00:00'))) {
            await delay(40);
          } else {
            await delay(5);
          }
          kvBacking.set(k, v);
        },
        list: async ({ prefix = '', limit = 1000 } = {}) => {
          const names = Array.from(kvBacking.keys())
            .filter((k) => k.startsWith(prefix))
            .sort()
            .slice(0, limit)
            .map((name) => ({ name }));
          return { keys: names };
        },
      },
    };

    const olderLive = makeLiveSnapshot(180_000, 100);
    olderLive.updatedAt = '2026/12/03 22:00:00 UTC+8';
    olderLive.batchUpdatedAt = olderLive.updatedAt;
    const newerLive = makeLiveSnapshot(60_000, 200);
    newerLive.updatedAt = '2026/12/03 22:05:00 UTC+8';
    newerLive.batchUpdatedAt = newerLive.updatedAt;

    // Launch older Task A first, newer Task B second; B finishes first, A finishes last (out of order)!
    const pA = ctx.publishOrderedKvJson(orderedEnv, 'live', olderLive, {}, 'taskA');
    const pB = ctx.publishOrderedKvJson(orderedEnv, 'live', newerLive, {}, 'taskB');
    await Promise.all([pA, pB]);

    // Even if a distributed race overwrote mutable legacy 'live' with olderLive, readCommittedKvJson resolves kv_v: to newerLive!
    kvBacking.set('live', JSON.stringify(olderLive));
    const visible = await ctx.readCommittedKvJson(orderedEnv, 'live');
    assert.equal(visible.updatedAt, '2026/12/03 22:05:00 UTC+8', 'Out-of-order older task finishing last MUST NOT regress visible live payload');
    assert.equal(visible.quotes[0].price, 200);

    // Durable Object PublishCoordinator CAS path also rejects older sample completing after newer sample
    const doStore = new Map();
    const coord = new ctx.PublishCoordinator({
      storage: {
        get: async (k) => doStore.get(k),
        put: async (k, v) => doStore.set(k, v),
      },
    });
    const doEnv = {
      PUBLISH_COORDINATOR: {
        idFromName: (name) => name,
        get: () => coord,
      },
      DESK_STATE: orderedEnv.DESK_STATE,
    };
    const rNew = await ctx.publishOrderedKvJson(doEnv, 'live', newerLive, {}, 'doNew');
    const rOld = await ctx.publishOrderedKvJson(doEnv, 'live', olderLive, {}, 'doOld');
    assert.equal(rNew.committed, true);
    assert.equal(rOld.committed, false, 'PublishCoordinator DO must reject older sample after newer commit');
    const visibleDo = await ctx.readCommittedKvJson(doEnv, 'live');
    assert.equal(visibleDo.updatedAt, '2026/12/03 22:05:00 UTC+8');
  }

  // 20. M6: Worker parseCnbcLiveQuote enforces strict extended-session isolation (PRE_MKT rejected in AFTER_HOURS)
  {
    const cnbcWrong = {
      code: '0',
      symbol: 'NVDA',
      last: '100.00',
      change_pct: '1.0',
      curmktstatus: 'POST_MKT',
      last_time: '2026-12-03T16:00:00.000-0500',
      ExtendedMktQuote: {
        type: 'PRE_MKT',
        last: '90.00',
        change_pct: '-10.0%',
        last_time: '2026-12-03T08:00:00.000-0500',
      },
    };
    const qAfter = ctx.parseCnbcLiveQuote(cnbcWrong, 'NVDA', '英伟达', '2026-12-03T22:00:00Z', 'AFTER_HOURS');
    assert.equal(qAfter.ahPrice, null, 'Worker MUST ignore PRE_MKT quote during AFTER_HOURS');
    assert.equal(qAfter.ahSession, null);

    const cnbcPre = { ...cnbcWrong, ExtendedMktQuote: { ...cnbcWrong.ExtendedMktQuote, last_time: '2026-12-03T08:00:00.000-0500' } };
    const qPre = ctx.parseCnbcLiveQuote(cnbcPre, 'NVDA', '英伟达', '2026-12-03T13:15:00Z', 'PRE_MARKET');
    assert.equal(qPre.ahPrice, 90);
    assert.equal(qPre.ahSession, 'PRE_MARKET');
    assert.equal(qPre.ahTradeDate, '2026-12-03');
  }

  // 21. M4 & M8: Frontend helper logic (punctuated US tickers BRK.B/BRK-B, date-only/closed/intraday stale, & M8 fallback verification badges)
  {
    const html = fs.readFileSync(path.join(__dirname, '../frontend/index.html'), 'utf8');
    const extractFn = (name) => {
      const m = html.match(new RegExp(`function ${name}\\([\\s\\S]*?\\n      \\}`));
      assert.ok(m, `Expected frontend helper function ${name} in frontend/index.html`);
      return m[0];
    };
    const feCtx = vm.createContext({
      Date,
      Intl,
      Number,
      String,
      Object,
      Array,
      numOrNull: (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null),
    });
    const feCode = [
      extractFn('stripSystemBoilerplate'),
      extractFn('extractVerificationChips'),
      extractFn('isNonUsEquitySymbol'),
      extractFn('formatQuoteTimeLabel'),
      extractFn('classifyQuoteFreshness'),
    ].join('\n');
    vm.runInContext(feCode, feCtx);

    // M4: BRK.B / BRK-B are US equities (NOT raw/futures) and MUST get stale '旧成交' badge during INTRADAY
    assert.equal(feCtx.isNonUsEquitySymbol('BRK.B'), false);
    assert.equal(feCtx.isNonUsEquitySymbol('BRK-B'), false);
    assert.equal(feCtx.isNonUsEquitySymbol('NQ=F'), true);
    assert.equal(feCtx.isNonUsEquitySymbol('BTC-USD'), true);
    assert.equal(feCtx.isNonUsEquitySymbol('2330.TW'), true);

    const nowMs = Date.parse('2026-12-03T15:00:00Z'); // 10:00 ET INTRADAY
    const staleBrk = feCtx.classifyQuoteFreshness({ sym: 'BRK.B', price: 450, tsUtc: '2026-12-03T14:40:00Z' }, 'INTRADAY', nowMs);
    assert.equal(staleBrk.status, 'stale_intraday');
    assert.equal(staleBrk.label, '旧成交');

    const dateOnlyClosed = feCtx.classifyQuoteFreshness({ sym: 'TSM', price: 370, tsUtc: '2026-12-02' }, 'OFF_HOURS', nowMs);
    assert.equal(dateOnlyClosed.status, 'date_only');
    assert.equal(dateOnlyClosed.label, '交易日 12-02');

    const dateOnlyIntradayStale = feCtx.classifyQuoteFreshness({ sym: 'TSM', price: 370, tsUtc: '2026-12-02' }, 'INTRADAY', nowMs);
    assert.equal(dateOnlyIntradayStale.status, 'stale_date_only');
    assert.equal(dateOnlyIntradayStale.label, '盘中陈旧');

    const closedCarry = feCtx.classifyQuoteFreshness({ sym: 'NVDA', price: 150, tsUtc: '2026-12-02T21:00:00Z' }, 'OFF_HOURS', nowMs);
    assert.equal(closedCarry.status, 'closed_carryover');
    assert.equal(closedCarry.label, '');

    // M8: Quantitative fallback copy preserves verification qualifications & distinguishes 3 verification tiers
    const stripped = feCtx.stripSystemBoilerplate('【量价观察，非事件核验】价格强弱不证明订单、现金流或机构买入；采集到申报索引不代表已核验正文或盈利影响，并非已验证技术支撑阻力');
    assert.ok(stripped.includes('仅量价信号'), 'stripSystemBoilerplate must retain compact quant-only qualifier');
    assert.ok(stripped.includes('仅申报索引'), 'stripSystemBoilerplate must retain filing-index-only qualifier');
    assert.ok(stripped.includes('观察阈值'), 'stripSystemBoilerplate must retain threshold qualifier');

    const chipsFallback = feCtx.extractVerificationChips({
      plain: '【量价观察，非事件核验】NVDA 动量走强',
      summary: '采集到申报索引不代表已核验正文或盈利影响',
      watch_points: '突破 $150，并非已验证技术支撑阻力',
      citation_audit: { claim_support: 'unverified_relevance', note: '仅采集索引未取正文' },
    });
    assert.ok(chipsFallback.includes('仅有量价信号'));
    assert.ok(chipsFallback.includes('只采集到申报索引'));
    assert.ok(!chipsFallback.includes('已核对正文'));

    const chipsVerified = feCtx.extractVerificationChips({
      plain: 'NVDA 财报催化兑现',
      citation_audit: { claim_support: 'company_catalyst_supported', note: 'SEC 8-K 正文对应' },
    });
    assert.ok(chipsVerified.includes('已核对正文'));
    assert.ok(!chipsVerified.includes('仅有量价信号'));

    // 23/5 US Night Session: Worker calendar, Yahoo fulldayPrice, dispatch, and frontend display
    assert.equal(ctx.detectMarketSession(new Date('2026-12-07T01:30:00Z')).marketSession, 'OFF_HOURS'); // Sun 20:30 ET pre-launch
    assert.equal(ctx.detectMarketSession(new Date('2026-12-07T02:00:00Z')).marketSession, 'NIGHT_SESSION'); // Sun 21:00 ET launch
    assert.equal(ctx.getUsTradeDateEt(new Date('2026-12-07T02:00:00Z')), '2026-12-07');
    for (const [hm, expected] of [['08:54','NIGHT_SESSION'],['08:55','TRANSITION_PAUSE'],
      ['08:58','TRANSITION_PAUSE'],['08:59','TRANSITION_PAUSE'],['09:00','PRE_MARKET']]) {
      assert.equal(ctx.detectMarketSession(new Date('2026-12-07T'+hm+':00Z')).marketSession, expected);
    }
    assert.equal(ctx.detectMarketSession(new Date('2026-12-07T09:00:00Z')).marketSession, 'PRE_MARKET'); // Mon 04:00 ET
    assert.equal(ctx.detectMarketSession(new Date('2026-12-08T01:30:00Z')).marketSession, 'OFF_HOURS'); // Mon 20:30 ET daily pause
    assert.equal(ctx.detectMarketSession(new Date('2026-12-08T02:00:00Z')).marketSession, 'NIGHT_SESSION'); // Mon 21:00 ET
    assert.equal(ctx.getUsTradeDateEt(new Date('2026-12-08T02:00:00Z')), '2026-12-08');
    assert.equal(ctx.detectMarketSession(new Date('2026-12-12T02:30:00Z')).marketSession, 'OFF_HOURS'); // Fri 21:30 ET closed
    assert.equal(ctx.detectMarketSession(new Date('2026-12-25T02:30:00Z')).marketSession, 'OFF_HOURS'); // Thu Dec 24 21:30 ET before Xmas

    // Yahoo overnight manual % computation (ignores broken fulldayChangePercent)
    ctx.fetch = async () => ({
      ok: true,
      json: async () => ({
        chart: {
          result: [{
            meta: {
              symbol: 'MU',
              regularMarketPrice: 761.10,
              regularMarketChangePercent: 1.15,
              hasPrePostMarketData: true,
              fulldayPrice: 720.87,
              fulldayChangePercent: 0.19,
              postMarketPrice: 776.76,
            },
            timestamp: [1796331600, 1796418000],
            indicators: { quote: [{ close: [752.45, 761.10] }] },
          }],
        },
      }),
    });
    const nightQuote = await ctx.fetchYahooSymbol('MU', '美光科技', '2026-12-07T07:30:00Z', 'NIGHT_SESSION');
    assert.equal(nightQuote.ahSession, 'NIGHT_SESSION');
    assert.equal(nightQuote.ahPrice, 720.87);
    assert.equal(nightQuote.ahChg, -5.29);
    assert.equal(nightQuote.ahSource, 'yahoo_overnight');
    assert.equal(nightQuote.ahTradeDate, '2026-12-07');

    // Research dispatch transitions: night_session_open + night_30m_due
    const dNightOpen = ctx.evaluateResearchDispatch(
      { serverSyncedAt: ctx.formatCnTimestamp(new Date('2026-12-07T01:50:00Z')), history: [] },
      null,
      new Date('2026-12-07T02:10:00Z') // Sun 21:10 ET
    );
    assert.equal(dNightOpen.shouldDispatch, true);
    assert.equal(dNightOpen.reason, 'night_session_open');
    const dNight30m = ctx.evaluateResearchDispatch(
      { serverSyncedAt: ctx.formatCnTimestamp(new Date('2026-12-07T05:50:00Z')), history: [] },
      null,
      new Date('2026-12-07T06:25:00Z') // Mon 01:25 ET (35m old)
    );
    assert.equal(dNight30m.shouldDispatch, true);
    assert.equal(dNight30m.reason, 'night_30m_due');

    // Frontend effectiveQuoteDisplay & sessionCn in NIGHT_SESSION
    const feNightCtx = vm.createContext({
      STORE: { live: { marketSession: 'NIGHT_SESSION' } },
      numOrNull: (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null),
    });
    vm.runInContext([extractFn('sessionCn'), extractFn('sessionStageLabel'), extractFn('effectiveQuoteDisplay')].join('\n'), feNightCtx);
    assert.equal(feNightCtx.sessionCn('NIGHT_SESSION'), '23H夜盘');
    assert.equal(feNightCtx.sessionStageLabel('NIGHT_SESSION'), '夜盘');
    const feHumanizeCtx = vm.createContext({
      RAW_CODE_REPL: [],
      PROSE_TICKER_REPL: [],
    });
    const feIndexHtml = fs.readFileSync(path.join(__dirname, '..', 'frontend', 'index.html'), 'utf8');
    const mSessEnum = feIndexHtml.match(/const SESSION_ENUM_REPL = (\[[\s\S]*?\n      \]);/);
    assert.ok(mSessEnum, 'Expected SESSION_ENUM_REPL in frontend/index.html');
    vm.runInContext([
      'const SESSION_ENUM_REPL = ' + mSessEnum[1] + ';',
      extractFn('stripSystemBoilerplate'),
      extractFn('normalizeCohrCnName'),
      extractFn('humanizeCopy'),
    ].join('\n'), feHumanizeCtx);
    assert.equal(
      feHumanizeCtx.humanizeCopy('NIGHT_SESSION 深V反转 · AI算力链集体修复'),
      '夜盘 深 V 反转 · AI 算力链集体修复'
    );
    assert.equal(
      feHumanizeCtx.humanizeCopy('23H夜盘 NIGHT_SESSION 偏强，PRE_MARKET 待确认'),
      '23H 夜盘 偏强，盘前 待确认'
    );
    const effNight = feNightCtx.effectiveQuoteDisplay({ price: 761.10, chg: 1.15, ahPrice: 720.87, ahChg: -5.29, ahSession: 'NIGHT_SESSION' });
    assert.equal(effNight.isNight, true);
    assert.equal(effNight.extTag, '夜盘');
    assert.equal(effNight.price, 720.87);
    assert.equal(effNight.chg, -5.29);
    const effStaleAh = feNightCtx.effectiveQuoteDisplay({ price: 761.10, chg: 1.15, ahPrice: 776.76, ahChg: 2.06, ahSession: 'AFTER_HOURS' });
    assert.equal(effStaleAh.isNight, false);
    assert.equal(effStaleAh.price, 761.10);

    // Weekend & Holiday frontend calendar, next_gate defense, ET date-only rel, and 24/7 BTC freshness
    const feDateCtx = vm.createContext({
      NYSE_HOLIDAYS: new Set(['2026-12-25', '2026-11-26']),
      NYSE_EARLY_CLOSE: new Set(['2026-11-27', '2026-12-24']),
      STORE: { state: { serverSyncedAt: '2026/12/05 15:04:00 UTC+8' }, live: { marketSession: 'OFF_HOURS' } },
      humanizeCopy: (s) => String(s || ''),
      stripSystemBoilerplate: (s) => String(s || ''),
      Intl,
      Date,
      Set,
      Map,
    });
    vm.runInContext([
      'const _NYSE_HOL_CACHE = new Map();',
      extractFn('_easterSundayYmd'),
      extractFn('_isoYmd'),
      extractFn('_observedYmd'),
      extractFn('_nthWeekdayYmd'),
      extractFn('_lastWeekdayYmd'),
      extractFn('isNyseHolidayDateStr'),
      extractFn('nyParts'),
      extractFn('shiftDate'),
      extractFn('isNyseSession'),
      extractFn('nextNyseSession'),
      extractFn('isUsWeekendClosedNow'),
      extractFn('cnParts'),
      extractFn('stateAnchorDate'),
      extractFn('etToUtcMs'),
      extractFn('cleanGateText'),
      extractFn('splitNextGate'),
      extractFn('resolveGateItemCalendar'),
      extractFn('computeGateRel'),
      extractFn('yieldCurveStateBadge'),
      extractFn('gemStateBadge'),
    ].join('\n'), feDateCtx);

    // Algorithmic NYSE calendar beyond 2028 + Rule 7.2 (2027-12-31 open!)
    assert.equal(feDateCtx.isNyseHolidayDateStr('2027-12-31'), false, 'NYSE Rule 7.2: 2027-12-31 must be open');
    assert.equal(feDateCtx.isNyseHolidayDateStr('2029-11-22'), true, '2029 Thanksgiving must be algorithmic holiday');
    assert.equal(feDateCtx.isNyseSession('2026-12-05'), false);
    assert.equal(feDateCtx.isNyseSession('2026-12-06'), false);
    assert.equal(feDateCtx.isNyseSession('2026-12-07'), true);

    // Exact Saturday screenshot bug: "12-05 04:00 ET 盘前开启" at Sat 02:04 ET MUST shift to Mon 12-07 04:00 ET (NOT 1h56m后)
    const satNow = new Date('2026-12-05T07:04:00Z'); // Sat 02:04 EST / 15:04 UTC+8
    assert.equal(feDateCtx.isUsWeekendClosedNow(satNow), true);
    const satItems = feDateCtx.splitNextGate('12-05 04:00 ET 盘前开启：先看纳指期货 → 12-09 14:00 ET 美联储 FOMC 点阵图');
    const fixedFirst = feDateCtx.resolveGateItemCalendar(satItems[0], satNow);
    const fixedSecond = feDateCtx.resolveGateItemCalendar(satItems[1], satNow);
    assert.equal(fixedFirst.time, '12-07 04:00 ET');
    const relFirst = feDateCtx.computeGateRel(fixedFirst, satNow);
    assert.notEqual(relFirst.text, '1h56m后');
    assert.equal(relFirst.text, '2天后');
    assert.equal(fixedSecond.time, '12-09 14:00 ET');

    // Beijing timezone parenthetical after ET timestamp must be stripped cleanly without splitting HH:MM colons
    const bjGateItems = feDateCtx.splitNextGate(
      '12-06 18:00 ET（北京周一 07:00）CME 股指与黄金期货先行开盘，看标普期货能否收复 7305；'
      + '12-06 21:00 ET (北京周一 10:00) 美股 23/5 夜盘恢复：验证 PANW 452；'
      + '12-07 09:30 ET 常规盘开盘接力，12-09 14:00 ET FOMC 决议与点阵图是本周估值的总闸口。'
    );
    assert.equal(bjGateItems.length, 4);
    assert.equal(bjGateItems[0].time, '12-06 18:00 ET');
    assert.equal(bjGateItems[0].title, 'CME 股指与黄金期货先行开盘，看标普期货能否收复 7305');
    assert.equal(bjGateItems[0].detail, '');
    assert.equal(bjGateItems[1].time, '12-06 21:00 ET');
    assert.equal(bjGateItems[1].title, '美股 23/5 夜盘恢复');
    assert.equal(bjGateItems[1].detail, '验证 PANW 452');
    assert.equal(bjGateItems[2].time, '12-07 09:30 ET');
    assert.equal(bjGateItems[2].title, '常规盘开盘接力');
    assert.equal(bjGateItems[3].time, '12-09 14:00 ET');
    assert.equal(bjGateItems[3].title, 'FOMC 决议与点阵图是本周估值的总闸口');
    // Inline HH:MM in body must never be split at the clock colon
    const clockBodyItems = feDateCtx.splitNextGate('12-07 09:30 ET 关注 14:00 决议与点阵图');
    assert.equal(clockBodyItems[0].title, '关注 14:00 决议与点阵图');
    assert.equal(clockBodyItems[0].detail, '');

    // GEM dual-momentum badge must render concise Chinese instead of raw enum codes like INTL_EQUITY
    assert.equal(feDateCtx.gemStateBadge({ state: 'US_EQUITY' }), '美股占优');
    assert.equal(feDateCtx.gemStateBadge({ state: 'INTL_EQUITY' }), '海外占优');
    assert.equal(feDateCtx.gemStateBadge({ state: 'DEFENSIVE_BOND_GOLD', defensive_pick: 'GLD' }), '黄金防守');
    assert.equal(feDateCtx.gemStateBadge({ state: 'DEFENSIVE_BOND_GOLD', defensive_pick: 'AGG' }), '债券防守');
    assert.equal(feDateCtx.gemStateBadge({ state: 'DEFENSIVE_BOND_GOLD' }), '债金防守');
    assert.equal(feDateCtx.gemStateBadge({ state: 'CASH_BIL' }), '现金避险');
    assert.equal(feDateCtx.gemStateBadge({ state: 'PENDING' }), '待补');

    // Yield curve badge must show regime status conclusion rather than raw source tag FRED
    assert.equal(feDateCtx.yieldCurveStateBadge({ quadrant: 'bear_flattener', recession_steepening_alert: false }), '偏紧观察');
    assert.equal(feDateCtx.yieldCurveStateBadge({ quadrant: 'bear_steepener', recession_steepening_alert: false }), '偏紧观察');
    assert.equal(feDateCtx.yieldCurveStateBadge({ quadrant: 'bull_steepener', recession_steepening_alert: false }), '顺风宽松');
    assert.equal(feDateCtx.yieldCurveStateBadge({ quadrant: 'bull_flattener', recession_steepening_alert: false }), '顺风宽松');
    assert.equal(feDateCtx.yieldCurveStateBadge({ quadrant: 'neutral', recession_steepening_alert: false }), '曲线平稳');
    assert.equal(feDateCtx.yieldCurveStateBadge({ quadrant: 'bull_steepener', recession_steepening_alert: true }), '衰退牛陡警报');
    assert.equal(feDateCtx.yieldCurveStateBadge({ quadrant: 'pending', recession_steepening_alert: false }), '待补');

    // Date-only ET event during Beijing early morning (01:00 UTC+8 = prior day 12:00 ET) MUST be 今日, NOT 已过
    const cnEarlyMorning = new Date('2026-12-03T17:00:00Z'); // Thu Dec 3 12:00 ET = Fri Dec 4 01:00 UTC+8
    const etDateOnlyRel = feDateCtx.computeGateRel(
      { meta: { kind: 'date', year: 2026, month: 12, day: 3, hour: null, minute: null, tz: 'ET' } },
      cnEarlyMorning
    );
    assert.equal(etDateOnlyRel.text, '今日');

    // 24/7 BTC freshness during OFF_HOURS
    const btcFresh = feCtx.classifyQuoteFreshness({ sym: 'BTC-USD', price: 44843, tsUtc: '2026-12-05T07:00:00Z' }, 'OFF_HOURS', Date.parse('2026-12-05T07:08:00Z'));
    assert.equal(btcFresh.status, 'fresh');
    assert.ok(btcFresh.title.includes('24/7'));
  }

  // Dedicated Yahoo v7 spark 20-symbol chunk cap regression check (Yahoo rejects >= 25 with HTTP 400)
  {
    const sparkChunkSizes = [];
    ctx.fetch = async (url) => {
      const u = String(url);
      assert.ok(u.includes('/v7/finance/spark'), `Unexpected URL: ${u}`);
      const syms = decodeURIComponent(new URL(u).searchParams.get('symbols') || '').split(',').filter(Boolean);
      sparkChunkSizes.push(syms.length);
      return { ok: true, json: async () => ({ spark: { result: [] } }) };
    };
    const sample45 = Array.from({ length: 45 }, (_, i) => `SYM${String.fromCharCode(65 + (i % 26))}${String.fromCharCode(65 + Math.floor(i / 26))}`);
    await vm.runInContext('fetchYahooOvernightBatch', ctx)(sample45, '2026-12-08T06:00:00Z');
    assert.deepEqual(sparkChunkSizes, [20, 20, 5], `Expected <=20 symbol spark chunks, got ${JSON.stringify(sparkChunkSizes)}`);
  }

  // Pkg-C Regressions: X-Spa-Etag, non-/api/ 404, VPS fail-closed 503, VPS 502 KV fallback, outlier-trimmed theme agg, KOSPI preservation, spa_html sync
  {
    // 1. Root & 304 expose X-Spa-Etag + X-Worker-Build-Sha
    const rRoot = await ctx.worker.fetch(new Request('https://desk.example.com/'), { WORKER_BUILD_SHA: 'sha-test-1' }, null);
    assert.equal(rRoot.status, 200);
    const spaEtag = rRoot.headers.get('etag');
    assert.equal(rRoot.headers.get('x-spa-etag'), spaEtag);
    assert.equal(rRoot.headers.get('x-worker-build-sha'), 'sha-test-1');

    // 2. Non-/api/ paths return 404 at edge even when VPS_ORIGIN_URL is set (must not hit VPS)
    let hitVpsForNonApi = false;
    ctx.fetch = async () => { hitVpsForNonApi = true; return new Response('ok'); };
    const rNonApi = await ctx.worker.fetch(
      new Request('https://desk.example.com/robots.txt'),
      { VPS_ORIGIN_URL: 'https://vps.example.com', VPS_ORIGIN_SECRET: 'sec-123' },
      null
    );
    assert.equal(rNonApi.status, 404);
    assert.equal(hitVpsForNonApi, false, 'Non-/api/ path must never be proxied to VPS');
    const j404 = await rNonApi.json();
    assert.equal(j404.error, j404.detail);

    // 3. Fail-closed 503 when VPS_ORIGIN_URL set without VPS_ORIGIN_SECRET
    const rNoSec = await ctx.worker.fetch(
      new Request('https://desk.example.com/api/state'),
      { VPS_ORIGIN_URL: 'https://vps.example.com' },
      null
    );
    assert.equal(rNoSec.status, 503);
    const jNoSec = await rNoSec.json();
    assert.ok(jNoSec.error && jNoSec.detail);

    // 4. VPS 502 falls back to DESK_STATE KV when bound (200 + X-Desk-Proxy: vps-fallback-edge); non-200 without KV forces Cache-Control: no-store
    ctx.fetch = async () => new Response(JSON.stringify({ ok: false, error: 'bad gateway' }), {
      status: 502,
      headers: { 'Content-Type': 'application/json', 'Cache-Control': 'public, max-age=300' },
    });
    const rNoKv502 = await ctx.worker.fetch(
      new Request('https://desk.example.com/api/state'),
      { VPS_ORIGIN_URL: 'https://vps.example.com', VPS_ORIGIN_SECRET: 'sec-123' },
      null
    );
    assert.equal(rNoKv502.status, 502);
    assert.equal(rNoKv502.headers.get('cache-control'), 'no-store');
    assert.equal(rNoKv502.headers.get('x-spa-etag'), spaEtag);

    const kvEnv = {
      VPS_ORIGIN_URL: 'https://vps.example.com',
      VPS_ORIGIN_SECRET: 'sec-123',
      DESK_STATE: {
        async get(k) {
          if (k === 'state') return contractState;
          return null;
        },
        async put() {},
      },
    };
    vm.runInContext('resetWorkerCaches()', ctx);
    const rFallback = await ctx.worker.fetch(new Request('https://desk.example.com/api/state'), kvEnv, null);
    assert.equal(rFallback.status, 200);
    assert.equal(rFallback.headers.get('x-desk-proxy'), 'vps-fallback-edge');
    assert.equal(rFallback.headers.get('x-spa-etag'), spaEtag);
    assert.deepEqual((await rFallback.json()).meta.updated_at_short, contractState.meta.updated_at_short);

    // 4b. Cross-language shared contract suite (Python pytest fixtures -> Worker proxy + KV fallback)
    {
      assert.equal(contractHealth.ok, true);
      assert.equal(contractHealth.quotesCount, contractLive.count);
      assert.deepEqual(contractState.mainlines.map((m) => m.id), ['M1', 'M2', 'M3', 'M4', 'M5']);
      assert.equal(contractState.candidates.length, 6);
      const uniqueCoords = new Set(contractState.candidates.map((c) => `${Number(c.r5).toFixed(4)}:${Number(c.r20).toFixed(4)}`));
      assert.ok(uniqueCoords.size >= 3, `Expected >=3 unique (r5, r20) candidate coords, got ${uniqueCoords.size}`);

      // (a) VPS origin proxy forwarding using exported Python contract payloads
      const contractOriginMap = {
        '/api/state': contractState,
        '/api/live': contractLive,
        '/api/health': contractHealth,
      };
      ctx.fetch = async (url) => {
        const pathname = new URL(String(url)).pathname;
        const body = contractOriginMap[pathname];
        assert.ok(body, `Unexpected origin proxy path: ${pathname}`);
        return new Response(JSON.stringify(body), {
          status: 200,
          headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-cache' },
        });
      };
      const proxyEnv = {
        VPS_ORIGIN_URL: 'https://vps.example.com',
        VPS_ORIGIN_SECRET: 'sec-contract',
        WORKER_BUILD_SHA: 'sha-contract-1',
      };
      for (const ep of ['/api/state', '/api/live', '/api/health']) {
        const resp = await ctx.worker.fetch(new Request(`https://desk.example.com${ep}`), proxyEnv, null);
        assert.equal(resp.status, 200, `Proxy ${ep} should return 200`);
        assert.equal(resp.headers.get('x-desk-proxy'), 'vps-origin');
        assert.equal(resp.headers.get('x-worker-build-sha'), 'sha-contract-1');
        const json = await resp.json();
        assert.deepEqual(json, contractOriginMap[ep], `Proxy ${ep} payload must match Python contract`);
      }

      // (b) VPS 502 transient outage -> Edge KV fallback serving contract_state + contract_live + synthesized /api/health
      const nowCn = ctx.formatCnTimestamp(new Date());
      const nowIso = new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');
      const freshContractLive = {
        ...contractLive,
        updatedAt: nowCn,
        batchUpdatedAt: nowCn,
        quotes: contractLive.quotes.map((q) => ({ ...q, tsUtc: nowIso, fetchedAtUtc: nowIso })),
      };
      ctx.fetch = async () => new Response(JSON.stringify({ ok: false, error: 'origin 502' }), {
        status: 502,
        headers: { 'Content-Type': 'application/json' },
      });
      const fallbackEnv = {
        VPS_ORIGIN_URL: 'https://vps.example.com',
        VPS_ORIGIN_SECRET: 'sec-contract',
        WORKER_BUILD_SHA: 'sha-contract-2',
        DESK_STATE: {
          async get(k) {
            if (k === 'state') return contractState;
            if (k === 'live') return freshContractLive;
            if (k === 'news') return { updatedAt: nowCn, count: 0, items: [] };
            return null;
          },
          async put() {},
        },
      };
      vm.runInContext('resetWorkerCaches()', ctx);
      mockCache.store.clear();

      const fbStateResp = await ctx.worker.fetch(new Request('https://desk.example.com/api/state'), fallbackEnv, null);
      assert.equal(fbStateResp.status, 200);
      assert.equal(fbStateResp.headers.get('x-desk-proxy'), 'vps-fallback-edge');
      const fbState = await fbStateResp.json();
      assert.deepEqual(fbState.mainlines.map((m) => m.id), ['M1', 'M2', 'M3', 'M4', 'M5']);
      assert.equal(fbState.candidates.length, 6);

      const fbLiveResp = await ctx.worker.fetch(new Request('https://desk.example.com/api/live'), fallbackEnv, null);
      assert.equal(fbLiveResp.status, 200);
      assert.equal(fbLiveResp.headers.get('x-desk-proxy'), 'vps-fallback-edge');
      const fbLive = await fbLiveResp.json();
      assert.equal(fbLive.count, contractLive.count);
      const fbNvda = fbLive.quotes.find((q) => q.sym === 'NVDA');
      assert.ok(fbNvda && fbNvda.ahPrice > 0 && fbNvda.ahTradeDate === '2026-11-27');

      const fbLiveSymResp = await ctx.worker.fetch(new Request('https://desk.example.com/api/live?sym=NVDA'), fallbackEnv, null);
      assert.equal(fbLiveSymResp.status, 200);
      const fbLiveSym = await fbLiveSymResp.json();
      assert.equal(fbLiveSym.count, 1);
      assert.equal(fbLiveSym.quotes[0].sym, 'NVDA');

      const fbHealthResp = await ctx.worker.fetch(new Request('https://desk.example.com/api/health'), fallbackEnv, null);
      assert.equal(fbHealthResp.status, 200);
      assert.equal(fbHealthResp.headers.get('x-desk-proxy'), 'vps-fallback-edge');
      const fbHealth = await fbHealthResp.json();
      assert.equal(fbHealth.ok, true);
      assert.equal(fbHealth.quotesCount, contractLive.count);
      assert.ok(typeof fbHealth.stateUpdatedAt === 'string' && fbHealth.stateUpdatedAt.endsWith('Z'));
    }

    // 5. Contract C-07: robustThemeChange trims >=15pp single-stock outliers when >=3 members
    const robustFn = vm.runInContext('robustThemeChange', ctx);
    assert.equal(Number(robustFn([1.0, 2.0, 45.0]).toFixed(2)), 1.5);
    assert.equal(Number(robustFn([1.0, 2.0, 3.0]).toFixed(2)), 2.0);
    assert.equal(Number(robustFn([2.0, 10.0]).toFixed(2)), 6.0);

    // 6. Frontend KOSPI preservation + V8 syntax + spa_html.js byte sync
    const tdHtml = fs.readFileSync(path.join(__dirname, '..', 'frontend', 'index.html'), 'utf8');
    const tdScripts = [...tdHtml.matchAll(/<script>([\s\S]*?)<\/script>/g)];
    assert.ok(tdScripts.length > 0, 'Expected inline <script> in automation/frontend/index.html');
    for (let i = 0; i < tdScripts.length; i++) {
      new vm.Script(tdScripts[i][1], { filename: `td-frontend-script-${i}.js` });
    }
    const mCopy = tdHtml.match(/const RAW_CODE_REPL = \[[\s\S]*?function humanizeCopy\(val\) \{[\s\S]*?\n      \}/);
    assert.ok(mCopy, 'Expected humanizeCopy in automation/frontend/index.html');
    const copyCtx = vm.createContext({});
    vm.runInContext(mCopy[0], copyCtx);
    assert.ok(copyCtx.humanizeCopy('韩国KOSPI大涨2%').includes('KOSPI'), '韩国KOSPI must not lose KOSPI');
    assert.ok(copyCtx.humanizeCopy('KOSPI大涨2%').includes('韩股'), 'Bare KOSPI should translate to 韩股');
    assert.equal(copyCtx.normalizeCohrCnName('相干公司是 5 日动量第一'), '高意是 5 日动量第一');
    assert.equal(copyCtx.normalizeCohrCnName('美国相干/相干集团/相干光电'), '高意/高意/高意');
    assert.equal(copyCtx.normalizeCohrCnName('COHR（相干）与相干(COHR)及相干 COHR'), 'COHR（高意）与高意(COHR)及高意 COHR');
    assert.equal(copyCtx.normalizeCohrCnName('COHR:相干, LITE:光模块'), 'COHR:高意, LITE:光模块');
    assert.equal(copyCtx.normalizeCohrCnName('两者毫不相干，与相干光通信和相干模块无关'), '两者毫不相干，与相干光通信和相干模块无关');
    assert.equal(copyCtx.normalizeCohrCnName('COHR 相干光通信'), 'COHR 相干光通信');
    const liveSyms = vm.runInContext('LIVE_SYMBOLS', ctx);
    const cohrEntry = liveSyms.find(([s]) => s === 'COHR');
    assert.ok(cohrEntry && cohrEntry[0] === 'COHR' && cohrEntry[1] === '高意');

    const mEz = tdHtml.match(/function parseSetupEntryZoneBounds\(ezStr\) \{[\s\S]*?\n      \}/);
    assert.ok(mEz, 'Expected parseSetupEntryZoneBounds in automation/frontend/index.html');
    const ezCtx = vm.createContext({});
    vm.runInContext(`${mEz[0]}; globalThis.parseSetupEntryZoneBounds = parseSetupEntryZoneBounds;`, ezCtx);
    assert.deepEqual(Array.from(ezCtx.parseSetupEntryZoneBounds('耐心等待 · 盯 BBI $570.86 / AVWAP $557.15')), [null, null], 'Watch/wait copy must never render as buy band');
    assert.deepEqual(Array.from(ezCtx.parseSetupEntryZoneBounds('回踩承接 $336.34–$349.95')), [336.34, 349.95], 'Actionable buy range must still parse');
    assert.ok(tdHtml.includes('const isWatchOnlyCard = fb.tier === "C" || row.category === "watch";'), 'C-tier watch cards must suppress buy band');
    assert.ok(tdHtml.includes('symFocusNotice'), 'Missing ?sym= fallback notice banner');

    const mDisc = tdHtml.match(/function formatDisciplinedLimitStrip\(evo\) \{[\s\S]*?\n      \}/);
    assert.ok(mDisc, 'Expected formatDisciplinedLimitStrip in automation/frontend/index.html');
    const discCtx = vm.createContext({
      numOrNull: (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null),
    });
    vm.runInContext(`${mDisc[0]}; globalThis.formatDisciplinedLimitStrip = formatDisciplinedLimitStrip;`, discCtx);
    assert.equal(discCtx.formatDisciplinedLimitStrip({}), null, 'Legacy evolution payload without disciplined fields should return null');
    const discPending = discCtx.formatDisciplinedLimitStrip({
      live_disciplined_limit: { label: '实盘纪律限价买区', holding_sessions: 3, total: 0, wins: 0, losses: 0, neutral: 0, decided: 0, win_rate_pct: null, avg_return_pct: null },
      skipped_above_zone_count: 0,
    });
    assert.equal(discPending.mode, 'pending');
    assert.equal(discPending.primaryText, '纪律限价买区样本采集中（首日落库，满 T+3 结算后自动展示对比）');
    assert.equal(discPending.skippedText, '');
    assert.equal(discPending.avgRetText, '');
    assert.equal(discPending.deltaText, '');
    const discSkipOnly = discCtx.formatDisciplinedLimitStrip({
      live_disciplined_limit: { label: '实盘纪律限价买区', holding_sessions: 3, total: 0, wins: 0, losses: 0, neutral: 0, decided: 0, win_rate_pct: null, avg_return_pct: null },
      skipped_above_zone_count: 4,
    });
    assert.equal(discSkipOnly.mode, 'skipped_only');
    assert.equal(discSkipOnly.primaryText, '纪律限价买区样本采集中（首日落库，满 T+3 结算后自动展示对比）');
    assert.equal(discSkipOnly.skippedText, '偏离买区跳过 4 笔');
    const discActive = discCtx.formatDisciplinedLimitStrip({
      live_setup_stats: { avg_return_pct: -2.38 },
      live_disciplined_limit: { label: '实盘纪律限价买区', holding_sessions: 3, total: 5, wins: 3, losses: 1, neutral: 1, decided: 4, win_rate_pct: 75.0, avg_return_pct: 1.62 },
      skipped_above_zone_count: 7,
    });
    assert.equal(discActive.mode, 'active');
    assert.equal(discActive.primaryText, '胜率 75%（胜/决 3/4 · 成交 5 笔 · 3期）');
    assert.equal(discActive.avgRetText, '均收益 +1.62%');
    assert.equal(discActive.deltaText, '较全量剧本 +4.00pp');
    assert.equal(discActive.skippedText, '偏离买区跳过 7 笔');
    const discNeutralOnly = discCtx.formatDisciplinedLimitStrip({
      live_disciplined_limit: { label: '实盘纪律限价买区', holding_sessions: 3, total: 1, wins: 0, losses: 0, neutral: 1, decided: 0, win_rate_pct: null, avg_return_pct: 0.15 },
      skipped_above_zone_count: 1,
    });
    assert.equal(discNeutralOnly.mode, 'active');
    assert.ok(discNeutralOnly.primaryText.includes('胜率 --（胜/决 0/0 · 成交 1 笔 · 3期）'));
    assert.ok(tdHtml.includes('id="evoDisciplinedStrip"'), 'renderEvolutionScorecard must mount evoDisciplinedStrip');

    // Phase 3 Regressions: VPS short-TTL edge cache (HIT / MISS / force & auth & health bypass / 502 non-cached) + UI helpers
    {
      vm.runInContext('resetWorkerCaches()', ctx);
      mockCache.store.clear();
      let originCalls = 0;
      let originPrice = 100;
      ctx.fetch = async (url) => {
        originCalls++;
        const u = new URL(String(url));
        if (u.pathname === '/api/live') {
          return new Response(JSON.stringify({ ok: true, price: originPrice, sym: u.searchParams.get('sym') || null }), {
            status: 200,
            headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-cache, must-revalidate', 'ETag': 'W/"live-p3"' },
          });
        }
        if (u.pathname === '/api/state') {
          return new Response(JSON.stringify({ ok: true, stateVer: originCalls }), {
            status: 200,
            headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-cache, must-revalidate' },
          });
        }
        if (u.pathname === '/api/news') {
          return new Response(JSON.stringify({ ok: true, limit: u.searchParams.get('limit') || null, call: originCalls }), {
            status: 200,
            headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-cache, must-revalidate' },
          });
        }
        if (u.pathname === '/api/health') {
          return new Response(JSON.stringify({ ok: true, build_sha: '0123456789abcdef', call: originCalls }), {
            status: 200,
            headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' },
          });
        }
        return new Response(JSON.stringify({ ok: false }), { status: 404 });
      };
      const p3Env = {
        VPS_ORIGIN_URL: 'https://vps.example.com',
        VPS_ORIGIN_SECRET: 'sec-p3',
        WORKER_BUILD_SHA: '0123456789abcdef',
      };
      const bgWait = [];
      const p3Ctx = { waitUntil: (p) => bgWait.push(p) };

      // 1. First /api/live misses edge cache and writes to caches.default via waitUntil; second with tracking param hits HIT
      const rLive1 = await ctx.worker.fetch(new Request('https://desk.example.com/api/live?t=111'), p3Env, p3Ctx);
      await Promise.all(bgWait.splice(0));
      assert.equal(rLive1.status, 200);
      assert.equal(rLive1.headers.get('x-edge-cache'), 'MISS');
      assert.equal(rLive1.headers.get('x-worker-build-sha'), '0123456789abcdef');
      assert.equal(originCalls, 1);

      originPrice = 999;
      const rLive2 = await ctx.worker.fetch(new Request('https://desk.example.com/api/live?utm_source=test'), p3Env, p3Ctx);
      assert.equal(rLive2.status, 200);
      assert.equal(rLive2.headers.get('x-edge-cache'), 'HIT');
      assert.equal(rLive2.headers.get('x-worker-build-sha'), '0123456789abcdef');
      assert.equal((await rLive2.json()).price, 100, 'Edge HIT must serve cached payload without hitting VPS');
      assert.equal(originCalls, 1);

      // 2. ?sym=NVDA uses separate normalized cache key; ?force=1 and Authorization always bypass edge cache
      const rLiveSym = await ctx.worker.fetch(new Request('https://desk.example.com/api/live?sym=nvda&t=222'), p3Env, p3Ctx);
      await Promise.all(bgWait.splice(0));
      assert.equal(rLiveSym.headers.get('x-edge-cache'), 'MISS');
      assert.equal((await rLiveSym.json()).sym, 'nvda');
      assert.equal(originCalls, 2);
      const rLiveSymHit = await ctx.worker.fetch(new Request('https://desk.example.com/api/live?sym=NVDA&t=333'), p3Env, p3Ctx);
      assert.equal(rLiveSymHit.headers.get('x-edge-cache'), 'HIT');
      assert.equal(originCalls, 2);

      const rLiveForce = await ctx.worker.fetch(new Request('https://desk.example.com/api/live?force=1'), p3Env, p3Ctx);
      assert.equal(rLiveForce.headers.get('x-edge-cache'), 'BYPASS');
      assert.equal((await rLiveForce.json()).price, 999);
      assert.equal(originCalls, 3);

      const rLiveAuth = await ctx.worker.fetch(
        new Request('https://desk.example.com/api/live', { headers: { Authorization: 'Bearer secret' } }),
        p3Env,
        p3Ctx
      );
      assert.equal(rLiveAuth.headers.get('x-edge-cache'), 'BYPASS');
      assert.equal(originCalls, 4);

      // 3. /api/health always bypasses edge cache
      const rH1 = await ctx.worker.fetch(new Request('https://desk.example.com/api/health'), p3Env, p3Ctx);
      const rH2 = await ctx.worker.fetch(new Request('https://desk.example.com/api/health'), p3Env, p3Ctx);
      assert.equal(rH1.headers.get('x-edge-cache'), 'BYPASS');
      assert.equal(rH2.headers.get('x-edge-cache'), 'BYPASS');
      assert.equal(originCalls, 6);

      // 4. /api/state and /api/news(?limit=) cache HIT cleanly
      const rNews1 = await ctx.worker.fetch(new Request('https://desk.example.com/api/news?limit=10&t=1'), p3Env, p3Ctx);
      await Promise.all(bgWait.splice(0));
      assert.equal(rNews1.headers.get('x-edge-cache'), 'MISS');
      const rNews2 = await ctx.worker.fetch(new Request('https://desk.example.com/api/news?limit=10&t=2'), p3Env, p3Ctx);
      assert.equal(rNews2.headers.get('x-edge-cache'), 'HIT');
      assert.equal((await rNews2.json()).limit, '10');

      // 5. Origin 502 must NEVER be cached in caches.default
      mockCache.store.clear();
      let errCalls = 0;
      ctx.fetch = async () => {
        errCalls++;
        return new Response(JSON.stringify({ ok: false, error: 'origin down' }), { status: 502 });
      };
      const r502a = await ctx.worker.fetch(new Request('https://desk.example.com/api/live'), p3Env, p3Ctx);
      const r502b = await ctx.worker.fetch(new Request('https://desk.example.com/api/live'), p3Env, p3Ctx);
      assert.equal(r502a.status, 502);
      assert.equal(r502b.status, 502);
      assert.equal(errCalls, 2, '502 responses must never be cached at edge');

      // 6. Frontend Quote Ribbon priority + Setup filter semantics + Watch Gates live + Cold-Start Disciplined Strip
      const mRibbon = tdHtml.match(/function selectQuoteRibbonSymbols\(state, qm, breakoutSyms = \[\]\) \{[\s\S]*?\n      \}/);
      assert.ok(mRibbon, 'Expected selectQuoteRibbonSymbols in frontend/index.html');
      const mFilter = tdHtml.match(/function isSetupCashPark\(r\) \{[\s\S]*?function isSetupWatchCard\(r\) \{[\s\S]*?\n      \}/);
      assert.ok(mFilter, 'Expected isSetupCashPark/isSetupActionable/isSetupWatchCard in frontend/index.html');
      const mGates = tdHtml.match(/function evaluateWatchGatesLive\(watchGates, qm\) \{[\s\S]*?\n      \}/);
      assert.ok(mGates, 'Expected evaluateWatchGatesLive in frontend/index.html');

      const uiCtx = vm.createContext({
        numOrNull: (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null),
        STORE: {
          state: {
            setups: [
              { symbol: 'TLT', conviction_tier: 'A', execution_status: 'IN_ENTRY_ZONE', position_pct: 9 },
              { symbol: 'COHR', execution_status: 'ABOVE_ENTRY_ZONE_WAIT', position_pct: 6 },
              { symbol: 'ORCL', conviction_tier: 'B', execution_status: 'IN_ENTRY_ZONE', position_pct: 5 },
              { symbol: 'APP', conviction_tier: 'A', execution_status: 'IN_ENTRY_ZONE', position_pct: 0 },
            ],
          },
        },
      });
      vm.runInContext(`${mRibbon[0]}\n${mFilter[0]}\n${mGates[0]}\n${mDisc[0]}`, uiCtx);

      // Quote ribbon puts NQ=F, ES=F then allocated holdings by descending position_pct (TLT 9%, COHR 6%, ORCL 5%) ahead of noise
      const allSyms = ['NQ=F', 'ES=F', 'TLT', 'COHR', 'ORCL', 'AVGO', 'MU', 'TSM', 'VST', 'GEV', 'NVDA', '^VIX', '^TNX', 'BTC-USD', 'GC=F', 'CL=F', 'XLE', 'ITB', 'LMT'];
      const qm = Object.fromEntries(allSyms.map((s, idx) => [s, { sym: s, price: 100 + idx }]));
      const rib = uiCtx.selectQuoteRibbonSymbols(
        {
          setups: [
            { symbol: 'ORCL', position_pct: 5, rank: 3 },
            { symbol: 'TLT', position_pct: 9, rank: 1 },
            { symbol: 'COHR', position_pct: 6, rank: 2 },
            { symbol: 'LMT', position_pct: 0, rank: 4 },
          ],
          mainlines: [{ anchor_sym: 'AVGO' }, { anchor_sym: 'MU' }, { anchor_sym: 'TSM' }, { anchor_sym: 'VST' }, { anchor_sym: 'GEV' }],
        },
        qm,
        ['XLE']
      );
      assert.equal(rib.length, 16);
      assert.deepEqual(Array.from(rib.slice(0, 5)), ['NQ=F', 'ES=F', 'TLT', 'COHR', 'ORCL']);
      assert.ok(rib.includes('TLT') && rib.includes('COHR') && rib.includes('ORCL'));

      // Setup filters: ABOVE_ENTRY_ZONE_WAIT excluded from actionable; Tier C / 0% setups matched by watch (excluding avoid/cash)
      assert.equal(uiCtx.isSetupActionable({ symbol: 'ORCL', conviction_tier: 'A', position_pct: 5, category: 'leader', execution_status: 'IN_ENTRY_ZONE', risk_guide: { eligible: true } }), true);
      assert.equal(uiCtx.isSetupActionable({ symbol: 'COHR', conviction_tier: 'A', position_pct: 6, category: 'leader', execution_status: 'ABOVE_ENTRY_ZONE_WAIT', risk_guide: { eligible: true } }), false);
      assert.equal(uiCtx.isSetupActionable({ symbol: 'GEV', conviction_tier: 'B', position_pct: 0, category: 'leader', execution_status: 'IN_ENTRY_ZONE', risk_guide: { eligible: true } }), false);
      assert.equal(uiCtx.isSetupActionable({ symbol: 'BIL', conviction_tier: 'B', position_pct: 10, category: 'hedge', execution_status: 'CASH_PARK_ACTIVE', risk_guide: { eligible: true } }), false);
      assert.equal(uiCtx.isSetupWatchCard({ symbol: 'GEV', conviction_tier: 'B', position_pct: 0, category: 'leader' }), true);
      assert.equal(uiCtx.isSetupWatchCard({ symbol: 'XOM', conviction_tier: 'C', position_pct: 0, category: 'dip' }), true);
      assert.equal(uiCtx.isSetupWatchCard({ symbol: 'BAD', conviction_tier: 'D', position_pct: 0, category: 'avoid' }), false);
      assert.equal(uiCtx.isSetupWatchCard({ symbol: 'BIL', conviction_tier: 'B', position_pct: 10, category: 'hedge', execution_status: 'CASH_PARK_ACTIVE' }), false);

      // Live watch_gates proximity & trigger pills
      const gateHits = uiCtx.evaluateWatchGatesLive(
        [
          { symbol: 'NVDA', op: 'break_above', level: 200 },
          { symbol: 'TLT', op: 'hold_above', level: 90 },
          { symbol: 'ORCL', op: 'break_above', level: 150 },
          { symbol: 'FAR', op: 'break_above', level: 500 },
        ],
        {
          NVDA: { price: 202.5 }, // triggered break_above
          TLT: { price: 89.2 },   // triggered hold_above breach
          ORCL: { price: 149.2 }, // 0.53% away -> near
          FAR: { price: 420.0 },  // 16% away -> ignored
        }
      );
      assert.equal(gateHits.length, 3);
      assert.equal(gateHits[0].sym, 'TLT');
      assert.equal(gateHits[0].tone, 'warn');
      assert.equal(gateHits[1].sym, 'NVDA');
      assert.equal(gateHits[1].tone, 'ok');
      assert.equal(gateHits[2].sym, 'ORCL');
      assert.equal(gateHits[2].tone, 'mid');

      // Cold-start disciplined limit strip with STORE setups
      const coldWithSetups = uiCtx.formatDisciplinedLimitStrip({
        live_disciplined_limit: { label: '实盘纪律限价买区', holding_sessions: 3, total: 0, wins: 0, losses: 0, neutral: 0, decided: 0 },
        skipped_above_zone_count: 0,
      });
      assert.equal(coldWithSetups.mode, 'pending');
      assert.equal(coldWithSetups.primaryText, '纪律限价买区样本采集中（首日落库，满 T+3 结算后自动展示对比）');
      assert.ok(coldWithSetups.hintText.includes('当期买区内 2 笔 · 偏离勿追 1 笔'), `Got: ${coldWithSetups.hintText}`);
      assert.ok(tdHtml.includes('★ 买区内可击球'));
      assert.ok(tdHtml.includes('id="heroQuickJumpSetups"'));
      assert.ok(tdHtml.includes('id="heroWatchGateStrip"'));

      // 7. Setup mainline-first ordering, Red Team DISABLED_BY_CONFIG quiet state, card risk badges & 3-tier breakpoints
      const mOrder = tdHtml.match(/function fallbackConviction\(row\) \{[\s\S]*?function orderSetupsForDisplay\(rows, sortMode = "mainline"\) \{[\s\S]*?\n      \}/);
      assert.ok(mOrder, 'Expected resolveRedTeamUiState/classifySetupDisplayGroup/orderSetupsForDisplay in frontend/index.html');
      const ordCtx = vm.createContext({
        numOrNull: (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null),
      });
      vm.runInContext(mOrder[0], ordCtx);

      const sampleSetups = [
        { symbol: 'AGG', mainline_binding_status: 'UNBOUND_STANDALONE', category: 'hedge', conviction_score: 82, rank: 1 },
        { symbol: 'SHY', mainline_binding_status: 'UNBOUND_STANDALONE', category: 'hedge', conviction_score: 80, rank: 2 },
        { symbol: 'BIIB', mainline_binding_status: 'UNBOUND_STANDALONE', category: 'dip', conviction_score: 79, rank: 3 },
        { symbol: 'AMT', mainline_binding_status: 'UNBOUND_STANDALONE', category: 'hedge', conviction_score: 78, rank: 4 },
        { symbol: 'AVGO', mainline_binding_status: 'BOUND', mainline: 'M1', category: 'leader', conviction_score: 72, rank: 6 },
        { symbol: 'NVDA', mainline_binding_status: 'BOUND', mainline: 'M1', category: 'leader', conviction_score: 76, rank: 5 },
        { symbol: 'BAD1', mainline_binding_status: 'BOUND', mainline: 'M2', category: 'avoid', conviction_score: 25, rank: 7 },
        { symbol: 'BAD2', mainline_binding_status: 'UNBOUND_STANDALONE', category: 'avoid', conviction_score: 30, rank: 8 },
      ];
      const byMainline = ordCtx.orderSetupsForDisplay(sampleSetups, 'mainline').map((r) => r.symbol);
      assert.deepEqual(
        Array.from(byMainline),
        ['NVDA', 'AVGO', 'AGG', 'SHY', 'BIIB', 'AMT', 'BAD2', 'BAD1'],
        'Default mainline-first order must place BOUND M1-M5 first, UNBOUND_STANDALONE middle, avoid last'
      );
      const byScore = ordCtx.orderSetupsForDisplay(sampleSetups, 'score').map((r) => r.symbol);
      assert.deepEqual(
        Array.from(byScore),
        ['AGG', 'SHY', 'BIIB', 'AMT', 'NVDA', 'AVGO', 'BAD2', 'BAD1'],
        'Score mode must sort flatly by conviction_score descending'
      );

      const allocMixSetups = [
        { symbol: 'WATCH_M1', mainline_binding_status: 'BOUND', mainline: 'M1', category: 'leader', conviction_score: 86, position_pct: 0, rank: 1 },
        { symbol: 'REAL_INDEP', mainline_binding_status: 'UNBOUND_STANDALONE', category: 'hedge', conviction_score: 76, position_pct: 13, rank: 3 },
        { symbol: 'REAL_M2', mainline_binding_status: 'BOUND', mainline: 'M2', category: 'leader', conviction_score: 74, position_pct: 8, rank: 2 },
        { symbol: 'WATCH_INDEP', mainline_binding_status: 'UNBOUND_STANDALONE', category: 'dip', conviction_score: 90, position_pct: 0, rank: 4 },
      ];
      const byAllocFirst = ordCtx.orderSetupsForDisplay(allocMixSetups, 'mainline').map((r) => r.symbol);
      assert.deepEqual(
        Array.from(byAllocFirst),
        ['REAL_M2', 'REAL_INDEP', 'WATCH_M1', 'WATCH_INDEP'],
        'Default mainline-first view must pin position_pct > 0 cards ahead of 0% watch cards'
      );

      const rtDisabled = ordCtx.resolveRedTeamUiState(null, { status: 'DISABLED_BY_CONFIG', stale: false, basis_batch_id: null });
      assert.equal(rtDisabled.showBadge, false);
      assert.equal(rtDisabled.isWarning, false);
      const rtFailed = ordCtx.resolveRedTeamUiState(null, { status: 'RUN_FAILED', stale: true, basis_batch_id: '' });
      assert.equal(rtFailed.showBadge, true);
      assert.equal(rtFailed.isWarning, true);
      const rtPass = ordCtx.resolveRedTeamUiState({ verdict: 'PASS', summary: 'ok' }, { status: 'COMPLETED', stale: false });
      assert.equal(rtPass.showBadge, true);
      assert.equal(rtPass.badgeTone, 'ok');

      const mediaMatches = [...tdHtml.matchAll(/@media\s*\([^)]+\)(?:\s+and\s+\([^)]+\))?/g)].map((m) => m[0]);
      assert.equal(mediaMatches.length, 3, `Expected exactly 3 standard responsive @media breakpoints, got ${mediaMatches.length}: ${JSON.stringify(mediaMatches)}`);
      assert.ok(tdHtml.includes('data-setup-sort="mainline"') && tdHtml.includes('data-setup-sort="score"'));
      assert.ok(tdHtml.includes('0% 财报盲盒禁开新仓') && tdHtml.includes('setup-cap-strip'));

      // 8. Non-repeating alloc/watch render groups, quick nav anchors, and compact M1-M5 / 独立 tags
      const mRenderHelpers = tdHtml.match(/function classifySetupRenderGroup\(row\) \{[\s\S]*?function formatSetupMainlineShortTag\(row, fullTitle = ""\) \{[\s\S]*?\n      \}/);
      assert.ok(mRenderHelpers, 'Expected classifySetupRenderGroup and formatSetupMainlineShortTag in frontend/index.html');
      vm.runInContext(mRenderHelpers[0], ordCtx);

      const allocWatchAvoidMix = [
        ...allocMixSetups,
        { symbol: 'BAD_WATCH', mainline_binding_status: 'BOUND', mainline: 'M4', category: 'avoid', conviction_score: 20, position_pct: 0, rank: 5 },
      ];
      const orderedFull = ordCtx.orderSetupsForDisplay(allocWatchAvoidMix, 'mainline');
      const renderGroups = orderedFull.map((r) => ordCtx.classifySetupRenderGroup(r));
      assert.deepEqual(
        Array.from(renderGroups),
        ['alloc_mainline', 'alloc_standalone', 'watch_mainline', 'watch_standalone', 'avoid'],
        'Render groups must be strictly monotonic and non-repeating after alloc-first ordering'
      );
      assert.equal(ordCtx.formatSetupMainlineShortTag({ mainline: 'M1', mainline_binding_status: 'BOUND' }, 'M1 AI算力链'), 'M1');
      assert.equal(ordCtx.formatSetupMainlineShortTag({ mainline: 'M5' }, 'M5 数字资产'), 'M5');
      assert.equal(ordCtx.formatSetupMainlineShortTag({ mainline: 'M3', mainline_binding_status: 'UNBOUND_STANDALONE' }, 'M3 抗通胀'), '独立');
      assert.equal(ordCtx.formatSetupMainlineShortTag({ mainline: 'INDEPENDENT', mainline_binding_status: 'UNBOUND_STANDALONE' }, '独立相对强弱'), '独立');
      assert.equal(ordCtx.formatSetupMainlineShortTag({ mainline: 'OTHER' }, '其他题材'), '独立');
      assert.equal(ordCtx.formatSetupMainlineShortTag({ mainline: '', mainline_title: '' }, ''), '');
      assert.ok(tdHtml.includes('id="setupQuickNav"'), 'Expected #setupQuickNav container above #setupPlot');
      assert.ok(tdHtml.includes('id="setupGroup_${esc(grpKey)}"'), 'Expected group anchor IDs setupGroup_<key>');
      assert.ok(tdHtml.includes('scroll-margin-top: 72px;'), 'Expected scroll-margin-top: 72px on .setup-group-head');

      // 9. Sticky single-row quick nav, collapsible filter drawer, and always-visible #setupPlot
      const mZeroWatch = tdHtml.match(/function isSetupZeroWatch\(row\) \{[\s\S]*?\n      \}/);
      assert.ok(mZeroWatch, 'Expected isSetupZeroWatch in frontend/index.html');
      vm.runInContext(mZeroWatch[0], ordCtx);

      assert.equal(ordCtx.isSetupZeroWatch({ mainline: 'M1', mainline_binding_status: 'BOUND', category: 'watch', position_pct: 0 }), true);
      assert.equal(ordCtx.isSetupZeroWatch({ mainline: 'INDEPENDENT', mainline_binding_status: 'UNBOUND_STANDALONE', category: 'dip', position_pct: 0 }), true);
      assert.equal(ordCtx.isSetupZeroWatch({ mainline: 'M1', mainline_binding_status: 'BOUND', category: 'leader', position_pct: 8 }), false);
      assert.equal(ordCtx.isSetupZeroWatch({ mainline: 'M4', mainline_binding_status: 'BOUND', category: 'avoid', position_pct: 0 }), false);

      assert.ok(
        tdHtml.includes('position: sticky; top: calc(max(12px, env(safe-area-inset-top)) + 56px); z-index: 9;'),
        'Expected sticky positioning on #setupQuickNav below main sticky nav without 2px overlap'
      );
      assert.ok(
        tdHtml.includes('display: flex; flex-wrap: nowrap; align-items: center; gap: 5px;'),
        'Expected #setupQuickNav main bar to stay strictly single-row (flex-wrap: nowrap)'
      );
      assert.ok(
        tdHtml.includes('.sqn-btn.sqn-filter-toggle { margin-left: auto; flex-shrink: 0; }'),
        'Expected filter toggle button pinned right in the single-row quick bar'
      );
      assert.equal(tdHtml.includes('.sqn-bar { flex-wrap: wrap'), false, 'Quick bar must not wrap into two rows on mobile');
      assert.ok(tdHtml.includes('id="setupFilterDrawer" hidden'), 'Expected default-hidden #setupFilterDrawer');
      assert.ok(tdHtml.includes('data-toggle-setup-filters'), 'Expected filter drawer toggle button');
      assert.ok(tdHtml.includes('data-reset-setup-filters'), 'Expected reset filters button inside drawer');
      assert.ok(
        tdHtml.includes('data-setup-view=') && tdHtml.includes('"alloc_mainline"') && tdHtml.includes('"watch_zero"'),
        'Expected 4 primary view tabs including alloc_mainline and watch_zero'
      );
      assert.equal(tdHtml.includes('data-toggle-setup-plot'), false, '#setupPlot collapse toggle button must be removed');
      assert.equal(tdHtml.includes('setupPlotCollapsed'), false, 'setupPlotCollapsed state must be removed so #setupPlot is always shown');
      assert.equal(tdHtml.includes('PLOT_COLLAPSE_KEY'), false, 'PLOT_COLLAPSE_KEY persistence must be removed');
      assert.equal(tdHtml.includes('plotEl.hidden'), false, '#setupPlot must never be hidden programmatically');
      assert.equal(tdHtml.includes('data-setup-group-jump'), false, 'Old group-jump block must be removed');

      // 10. Mobile tab swipe navigation guards, thresholds, and switchTab wiring
      const mSwipe = tdHtml.match(/const SWIPE_EDGE_GUARD_PX = 28;[\s\S]*?function initTabSwipeNavigation\(containerEl, deps = null\) \{[\s\S]*?\n      \}/);
      assert.ok(mSwipe, 'Expected swipe tab navigation helpers in frontend/index.html');
      const swipeCtx = vm.createContext({ Set, Number, Array, Math, String, Date, Boolean });
      vm.runInContext(mSwipe[0], swipeCtx);

      // Multi-touch & edge guards (viewportWidth = 390, guard = 28)
      assert.equal(swipeCtx.shouldIgnoreSwipeStart(180, 390, 2), true, 'Multi-touch must be ignored');
      assert.equal(swipeCtx.shouldIgnoreSwipeStart(0, 390, 1), true, 'Left edge 0 must be ignored');
      assert.equal(swipeCtx.shouldIgnoreSwipeStart(27, 390, 1), true, 'Left edge < 28 must be ignored');
      assert.equal(swipeCtx.shouldIgnoreSwipeStart(28, 390, 1), false, 'Exact left boundary 28 must be allowed');
      assert.equal(swipeCtx.shouldIgnoreSwipeStart(363, 390, 1), true, 'Right edge > width-28 must be ignored');
      assert.equal(swipeCtx.shouldIgnoreSwipeStart(389, 390, 1), true, 'Right edge 389 must be ignored');
      assert.equal(swipeCtx.shouldIgnoreSwipeStart(362, 390, 1), false, 'Exact right boundary width-28 must be allowed');

      // Horizontal scroll container & interactive element guards
      const mainBoundary = { tagName: 'MAIN', scrollWidth: 390, clientWidth: 390, parentElement: null };
      for (const tag of ['INPUT', 'TEXTAREA', 'SELECT', 'A', 'BUTTON', 'SUMMARY', 'SVG']) {
        const node = { tagName: tag, scrollWidth: 100, clientWidth: 100, parentElement: mainBoundary };
        assert.equal(swipeCtx.isSwipeBlockedTarget(node, mainBoundary, () => ({ overflowX: 'visible' })), true, `Interactive tag ${tag} must block swipe`);
      }
      const plotChild = { tagName: 'G', scrollWidth: 80, clientWidth: 80, parentElement: mainBoundary, closest: (sel) => (sel.includes('#setupPlot') ? {} : null) };
      assert.equal(swipeCtx.isSwipeBlockedTarget(plotChild, mainBoundary, () => ({ overflowX: 'visible' })), true, 'Element inside #setupPlot/chart/table must block swipe');
      const btnParent = { tagName: 'BUTTON', scrollWidth: 100, clientWidth: 100, parentElement: mainBoundary };
      const spanInBtn = { tagName: 'SPAN', scrollWidth: 40, clientWidth: 40, parentElement: btnParent };
      assert.equal(swipeCtx.isSwipeBlockedTarget(spanInBtn, mainBoundary, () => ({ overflowX: 'visible' })), true, 'Descendant of BUTTON must block swipe');

      const makeScrollAncestor = (scrollWidth, clientWidth, overflowX) => {
        const anc = { tagName: 'DIV', scrollWidth, clientWidth, parentElement: mainBoundary, _ovx: overflowX };
        const child = { tagName: 'DIV', scrollWidth: 80, clientWidth: 80, parentElement: anc, _ovx: 'visible' };
        return { child, styleFn: (el) => ({ overflowX: el._ovx || 'visible' }) };
      };
      const hAuto = makeScrollAncestor(640, 320, 'auto');
      assert.equal(swipeCtx.isSwipeBlockedTarget(hAuto.child, mainBoundary, hAuto.styleFn), true, 'overflow-x:auto scrollable ancestor must block swipe');
      const hScroll = makeScrollAncestor(640, 320, 'scroll');
      assert.equal(swipeCtx.isSwipeBlockedTarget(hScroll.child, mainBoundary, hScroll.styleFn), true, 'overflow-x:scroll scrollable ancestor must block swipe');
      const hTight = makeScrollAncestor(324, 320, 'auto');
      assert.equal(swipeCtx.isSwipeBlockedTarget(hTight.child, mainBoundary, hTight.styleFn), false, 'scrollWidth <= clientWidth+4 must not block swipe');
      const hVisible = makeScrollAncestor(640, 320, 'visible');
      assert.equal(swipeCtx.isSwipeBlockedTarget(hVisible.child, mainBoundary, hVisible.styleFn), false, 'overflow-x:visible (e.g. expanded ticker-strip) must not block swipe');
      const plainCard = { tagName: 'DIV', scrollWidth: 360, clientWidth: 360, parentElement: mainBoundary };
      assert.equal(swipeCtx.isSwipeBlockedTarget(plainCard, mainBoundary, () => ({ overflowX: 'visible' })), false, 'Plain card inside <main> must allow swipe');

      // Direction ratio, distance, duration & non-wrapping tab order
      const tabsOrder = ['chains', 'candidates', 'linkage', 'macro', 'news'];
      assert.deepEqual({ ...swipeCtx.resolveSwipeNextTab(tabsOrder, 'chains', -60, 0, 200) }, { nextTab: 'candidates', direction: 'next' });
      assert.deepEqual({ ...swipeCtx.resolveSwipeNextTab(tabsOrder, 'linkage', 80, 20, 250) }, { nextTab: 'candidates', direction: 'prev' });
      assert.equal(swipeCtx.resolveSwipeNextTab(tabsOrder, 'chains', 100, 0, 200), null, 'First tab right-swipe must not wrap');
      assert.equal(swipeCtx.resolveSwipeNextTab(tabsOrder, 'news', -100, 0, 200), null, 'Last tab left-swipe must not wrap');
      assert.equal(swipeCtx.resolveSwipeNextTab(tabsOrder, 'chains', -59, 0, 120), null, '|dx| < 60 must not switch');
      assert.equal(swipeCtx.resolveSwipeNextTab(tabsOrder, 'chains', -75, 50, 120), null, '|dx| <= |dy|*1.5 must not switch');
      assert.deepEqual({ ...swipeCtx.resolveSwipeNextTab(tabsOrder, 'chains', -76, 50, 120) }, { nextTab: 'candidates', direction: 'next' });
      assert.equal(swipeCtx.resolveSwipeNextTab(tabsOrder, 'chains', -100, 0, 601), null, 'duration > 600ms must not switch');
      assert.deepEqual({ ...swipeCtx.resolveSwipeNextTab(tabsOrder, 'chains', -100, 0, 600) }, { nextTab: 'candidates', direction: 'next' });

      // initTabSwipeNavigation listener options (passive: true) & switchTab integration
      const listeners = new Map();
      const recordedOpts = {};
      const mockMain = {
        tagName: 'MAIN',
        addEventListener(type, fn, opts) {
          listeners.set(type, fn);
          recordedOpts[type] = opts;
        },
        removeEventListener(type) {
          listeners.delete(type);
        },
      };
      let mockNow = 1000;
      let activeTab = 'chains';
      const switchCalls = [];
      const detachSwipe = swipeCtx.initTabSwipeNavigation(mockMain, {
        getTabs: () => tabsOrder,
        getActiveTab: () => activeTab,
        getViewportWidth: () => 390,
        getStyleFn: (el) => ({ overflowX: el._ovx || 'visible' }),
        nowFn: () => mockNow,
        switchTab: (nextTab, opts) => {
          switchCalls.push({ nextTab, direction: opts && opts.swipeDir });
          activeTab = nextTab;
        },
      });
      for (const evType of ['touchstart', 'touchmove', 'touchend', 'touchcancel']) {
        assert.ok(listeners.has(evType), `Expected ${evType} listener`);
        assert.equal(recordedOpts[evType] && recordedOpts[evType].passive, true, `${evType} must be passive: true`);
      }
      const emitTouch = (type, target, touches, changedTouches) => listeners.get(type)({ target, touches, changedTouches });
      const okTarget = { tagName: 'DIV', scrollWidth: 320, clientWidth: 320, parentElement: mockMain };

      // Valid left swipe chains -> candidates
      mockNow = 1000;
      emitTouch('touchstart', okTarget, [{ clientX: 280, clientY: 200 }]);
      mockNow = 1150;
      emitTouch('touchmove', okTarget, [{ clientX: 200, clientY: 210 }]);
      mockNow = 1220;
      emitTouch('touchend', okTarget, [], [{ clientX: 190, clientY: 210 }]);
      assert.deepEqual(switchCalls[0], { nextTab: 'candidates', direction: 'next' });

      // Valid right swipe candidates -> chains
      mockNow = 2000;
      emitTouch('touchstart', okTarget, [{ clientX: 100, clientY: 200 }]);
      mockNow = 2180;
      emitTouch('touchend', okTarget, [], [{ clientX: 200, clientY: 205 }]);
      assert.deepEqual(switchCalls[1], { nextTab: 'chains', direction: 'prev' });

      // Edge-start swipe ignored
      mockNow = 3000;
      emitTouch('touchstart', okTarget, [{ clientX: 15, clientY: 200 }]);
      mockNow = 3150;
      emitTouch('touchend', okTarget, [], [{ clientX: 150, clientY: 200 }]);
      assert.equal(switchCalls.length, 2, 'Edge-start swipe must not trigger switchTab');

      // Mid-gesture 2-finger touchmove cancels swipe
      mockNow = 4000;
      emitTouch('touchstart', okTarget, [{ clientX: 280, clientY: 200 }]);
      mockNow = 4080;
      emitTouch('touchmove', okTarget, [{ clientX: 220, clientY: 200 }, { clientX: 160, clientY: 210 }]);
      mockNow = 4150;
      emitTouch('touchend', okTarget, [], [{ clientX: 150, clientY: 200 }]);
      assert.equal(switchCalls.length, 2, 'Multi-touch mid-gesture must cancel swipe');

      // Swipe starting inside horizontally scrollable ancestor ignored
      const scrollerAnc = { tagName: 'DIV', scrollWidth: 700, clientWidth: 320, _ovx: 'auto', parentElement: mockMain };
      const scrollerChild = { tagName: 'DIV', scrollWidth: 120, clientWidth: 120, _ovx: 'visible', parentElement: scrollerAnc };
      mockNow = 5000;
      emitTouch('touchstart', scrollerChild, [{ clientX: 280, clientY: 200 }]);
      mockNow = 5150;
      emitTouch('touchend', scrollerChild, [], [{ clientX: 150, clientY: 200 }]);
      assert.equal(switchCalls.length, 2, 'Swipe inside horizontal scroll container must not trigger switchTab');
      detachSwipe();

      assert.ok(tdHtml.includes('initTabSwipeNavigation(document.querySelector("main"));'), 'Expected main swipe wiring');
      assert.ok(tdHtml.includes('prefers-reduced-motion: reduce'), 'Expected prefers-reduced-motion guard');
      assert.ok(tdHtml.includes('@keyframes tabSwipeInNext') && tdHtml.includes('@keyframes tabSwipeInPrev'), 'Expected swipe keyframe animations');
    }

    const tdSpaJsRaw = fs.readFileSync(path.join(__dirname, '..', 'worker', 'src', 'spa_html.js'), 'utf8');
    const tdSpaJsMatch = tdSpaJsRaw.match(/const\s+INDEX_HTML\s*=\s*("[\s\S]*");\s*\nexport\s+default\s+INDEX_HTML;\s*$/)
      || tdSpaJsRaw.match(/export\s+default\s+("[\s\S]*");\s*$/);
    assert.ok(tdSpaJsMatch, 'Expected INDEX_HTML JSON string in automation/worker/src/spa_html.js');
    assert.equal(JSON.parse(tdSpaJsMatch[1]), tdHtml, 'automation/worker/src/spa_html.js must match frontend/index.html byte-for-byte');

    // 11. Track-5 Audit Regressions: CNBC last_time_msec ahTsUtc + HOLIDAY POST_MKT hygiene + vps-stale-edge LKG + live setup exec status
    {
      const parseCnbcLiveFn = vm.runInContext('parseCnbcLiveQuote', ctx);
      const parseCnbcPrintFn = vm.runInContext('parseCnbcPrint', ctx);
      const ahMs = Date.parse('2026-12-24T19:10:00Z'); // 14:10 ET early-close after-hours
      const cnbcAh = parseCnbcLiveFn(
        {
          symbol: 'TSM',
          code: 0,
          last: '348.11',
          change_pct: '-0.45%',
          curmktstatus: 'POST_MKT',
          last_time: '2026-12-24',
          last_time_msec: String(Date.parse('2026-12-24T18:00:00Z')),
          ExtendedMktQuote: {
            type: 'POST_MKT',
            last: '347.80',
            change_pct: '-0.09%',
            last_time: '2026-12-24',
            last_time_msec: String(ahMs),
          },
        },
        'TSM',
        '台积电',
        '2026-12-24T19:15:00Z',
        'AFTER_HOURS'
      );
      assert.ok(cnbcAh, 'Expected valid CNBC AFTER_HOURS quote');
      assert.equal(cnbcAh.ahPrice, 347.8);
      assert.equal(cnbcAh.ahTsUtc, '2026-12-24T19:10:00Z', 'ext.last_time_msec must populate real UTC ahTsUtc');

      // On Christmas HOLIDAY (2026-12-25), stale Dec 24 POST_MKT must be cleared
      const cnbcHoliday = parseCnbcLiveFn(
        {
          symbol: 'TSM',
          code: 0,
          last: '348.11',
          change_pct: '-0.45%',
          curmktstatus: 'POST_MKT',
          last_time: '2026-12-24',
          ExtendedMktQuote: {
            type: 'POST_MKT',
            last: '347.80',
            change_pct: '-0.09%',
            last_time: '2026-12-24',
            last_time_msec: String(ahMs),
          },
        },
        'TSM',
        '台积电',
        '2026-12-25T15:00:00Z',
        'HOLIDAY'
      );
      assert.ok(cnbcHoliday, 'Expected valid regular quote on HOLIDAY');
      assert.equal(cnbcHoliday.ahPrice, null, 'Stale POST_MKT ahPrice must be cleared on HOLIDAY');
      assert.equal(cnbcHoliday.ahSession, null);

      const preMs = Date.parse('2026-12-24T13:15:00Z'); // 08:15 ET pre-market
      const cnbcPrePrint = parseCnbcPrintFn(
        {
          symbol: 'AVGO',
          last: '175.00',
          curmktstatus: 'PRE_MKT',
          ExtendedMktQuote: {
            type: 'PRE_MKT',
            last: '178.50',
            change_pct: '+2.00%',
            last_time: '2026-12-24',
            last_time_msec: String(preMs),
          },
        },
        new Date('2026-12-24T13:20:00Z'),
        'PRE_MARKET'
      );
      assert.ok(cnbcPrePrint && cnbcPrePrint.trade_utc === '2026-12-24T13:15:00Z', 'parseCnbcPrint must fall back to ext.last_time_msec');

      // vps-stale-edge LKG fallback when DESK_STATE KV is bound but missing or >24h ancient
      vm.runInContext('resetWorkerCaches()', ctx);
      mockCache.store.clear();
      const lkgStateBody = {
        serverSyncedAt: '2026/12/25 18:00:00 UTC+8',
        meta: { headline: 'LKG edge cached state' },
        mainlines: [],
        candidates: [],
      };
      ctx.fetch = async () => new Response(JSON.stringify(lkgStateBody), {
        status: 200,
        headers: { 'Content-Type': 'application/json; charset=utf-8' },
      });
      const staleEdgeEnv = {
        VPS_ORIGIN_URL: 'https://vps.example.com',
        VPS_ORIGIN_SECRET: 'sec-lkg',
        WORKER_BUILD_SHA: 'sha-lkg-1',
        DESK_STATE: {
          async get(k) {
            if (k === 'state') {
              return { serverSyncedAt: '2026/12/01 08:00:00 UTC+8', meta: { headline: 'Ancient KV state' } };
            }
            return null;
          },
          async put() {},
        },
      };
      const warmResp = await ctx.worker.fetch(new Request('https://desk.example.com/api/state'), staleEdgeEnv, null);
      assert.equal(warmResp.status, 200);
      assert.equal(warmResp.headers.get('x-desk-proxy'), 'vps-origin');
      // Age the edge cache entry past fresh TTL (30s) but within 900s stale LKG window
      for (const [k, entry] of mockCache.store.entries()) {
        const h = new Headers(entry.headers);
        h.set('X-Edge-Cached-At', String(Date.now() - 120_000));
        mockCache.store.set(k, new Response(await entry.clone().text(), { status: entry.status, headers: h }));
      }
      ctx.fetch = async () => new Response(JSON.stringify({ ok: false, error: '502 restart' }), {
        status: 502,
        headers: { 'Content-Type': 'application/json' },
      });
      const lkgResp = await ctx.worker.fetch(new Request('https://desk.example.com/api/state'), staleEdgeEnv, null);
      assert.equal(lkgResp.status, 200);
      assert.equal(lkgResp.headers.get('x-desk-proxy'), 'vps-stale-edge', 'Must serve <15m vps-stale-edge over >24h ancient KV state');
      const lkgJson = await lkgResp.json();
      assert.equal(lkgJson.meta.headline, 'LKG edge cached state');

      // Frontend live setup execution status & 0%-only watch filter checks
      const mExec = tdHtml.match(/function isSetupCashPark\(r\) \{[\s\S]*?function isSetupWatchCard\(r\) \{[\s\S]*?\n      \}/);
      assert.ok(mExec, 'Expected resolveEffectiveSetupExecStatus & isSetupWatchCard block in frontend/index.html');
      const execVm = vm.createContext({
        Number,
        String,
        Boolean,
        Math,
        Array,
        STORE: { live: { marketSession: 'HOLIDAY' } },
        numOrNull: (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null),
        quoteMap: () => ({
          TSM: { sym: 'TSM', price: 348.11 },
          ANET: { sym: 'ANET', price: 234.54 },
          AVGO: { sym: 'AVGO', price: 176.2 },
        }),
        effectiveQuoteDisplay: (q) => (q ? { price: q.price, isNight: false, isPre: false } : null),
      });
      vm.runInContext(mExec[0], execVm);
      const zero = {symbol:'TSM', conviction_tier:'A', position_pct:0, category:'leader',
                    invalidation_price:330, entry_zone:'$340.00~$360.00', execution_status:'IN_ENTRY_ZONE'};
      assert.equal(execVm.resolveEffectiveSetupExecStatus(zero), 'OBSERVE_IN_ZONE');
      assert.equal(execVm.resolveEffectiveSetupExecStatus({...zero, entry_zone:''}), 'OBSERVE_IN_ZONE');
      assert.equal(execVm.resolveEffectiveSetupExecStatus({...zero, position_pct:2}), 'IN_ENTRY_ZONE');
      assert.equal(execVm.resolveEffectiveSetupExecStatus({...zero, invalidation_price:350}), 'STOP_BREACHED');
      execVm.STORE.live.marketSession = 'INTRADAY';
      const review = { ...zero, position_pct: 2, entry_until: Date.now()/1000 + 80,
        shared_plan: { entry: {status: 'READY', kind:'BUY_NOW'},
          levels: {ideal_buy_low:340,ideal_buy_high:360,breakout_trigger:361,chase_limit:370,target_1:380} } };
      const quote = {TSM:{price:350,tsUtc:new Date().toISOString()}};
      assert.equal(execVm.isSetupActionable(review, quote), true);
      assert.equal(execVm.isSetupActionable({...review,entry_until:0}, quote), false);
      assert.equal(execVm.isSetupActionable(review,{TSM:{price:350}}), false);
      quote.TSM.price=362;
      assert.equal(execVm.isSetupActionable(review, quote), false);
      review.shared_plan.entry.kind='BUY_BREAKOUT';
      assert.equal(execVm.isSetupActionable(review, quote), true);
      quote.TSM.price=370;
      assert.equal(execVm.isSetupActionable(review, quote), false);
      execVm.STORE.live.marketSession = 'HOLIDAY';
      const banner = {};
      const ctxPulse = vm.createContext({document:{getElementById:()=>banner},
        STORE:{health:{pipelineRunning:true,breakingReceipts:{other:'completed'}}},
        pickRecentBreakingItems:()=>[{item:{event_id:'news',title:'wire'},imp:3}],
        getClientEventPulseState:()=>({}),esc:String,fmtHtml:String});
      vm.runInContext(tdHtml.match(/function renderBreakingPulseBanner\(\) \{[\s\S]*?\n      \}/)[0], ctxPulse);
      for (const [phase, label] of [[undefined,'暂无调度回执'],['queued','已排队'],['cooldown','等待冷却'],
                                    ['running','研判执行中'],['completed','研判已完成'],['failed','研判未完成']]) {
        ctxPulse.STORE.health.breakingReceipts.news = phase;
        ctxPulse.renderBreakingPulseBanner();
        assert.ok(banner.innerHTML.includes(label), label);
      }
      const tsmSetup = {
        symbol: 'TSM',
        conviction_tier: 'A',
        position_pct: 12,
        category: 'leader',
        invalidation_price: 351.59,
        entry_zone: '$356.00~$364.00',
        execution_status: 'IN_ENTRY_ZONE',
      };
      assert.equal(execVm.resolveEffectiveSetupExecStatus(tsmSetup), 'STOP_BREACHED', 'TSM $348.11 < $351.59 must flag STOP_BREACHED on HOLIDAY/OFF_HOURS');
      assert.equal(execVm.isSetupActionable(tsmSetup), false, 'Breached setup must drop out of actionable filter');

      const anetSetup = {
        symbol: 'ANET',
        conviction_tier: 'A',
        position_pct: 12,
        category: 'leader',
        invalidation_price: 184.0,
        entry_zone: '$195.90~$198.88',
        execution_status: 'IN_ENTRY_ZONE',
      };
      assert.equal(execVm.resolveEffectiveSetupExecStatus(anetSetup), 'ABOVE_ENTRY_ZONE_WAIT', 'ANET $234.54 > $198.88 must flag ABOVE_ENTRY_ZONE_WAIT');
      assert.equal(execVm.isSetupActionable(anetSetup), false, 'Extended runner above buy zone must not be marked actionable');
      assert.equal([tsmSetup, anetSetup].filter(execVm.isSetupActionable).length, 0, 'Array.prototype.filter(isSetupActionable) must ignore numeric index arg and use quoteMap()');
      assert.equal(execVm.isSetupWatchCard({ symbol: 'XLE', position_pct: 10, category: 'watch', conviction_tier: 'C' }), false, 'Allocated >0% card must never count as 0% watch');
      assert.equal(execVm.isSetupWatchCard({ symbol: 'CEG', position_pct: 0, category: 'watch', conviction_tier: 'C' }), true);
    }
  }

  testsCompleted = true;
  console.log('PASS: Worker assertions (all baseline + KV write throttle + zero-KV VPS origin proxy mode + rollover/news fixes + H1/M4/M5/M6/M8 + 23H Night Session + Pkg-C checks)');
})().catch((e) => {
  testsCompleted = true;
  console.error(e);
  process.exitCode = 1;
});
