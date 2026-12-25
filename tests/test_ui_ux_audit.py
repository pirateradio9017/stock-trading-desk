"""UI/UX, Schema Presentation, API Polling Backoff & Worker Parity Audit Tests for Trading Desk."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.deploy_worker import (  # noqa: E402
    CALENDAR_JSON,
    FRONTEND_HTML,
    WORKER_CALENDAR_JS,
    WORKER_SPA_JS,
)


def _extract_inline_script() -> str:
    html = FRONTEND_HTML.read_text(encoding="utf-8")
    blocks = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)
    assert blocks, "Expected inline <script> block in frontend/index.html"
    return "\n".join(blocks)


def _extract_js_fn(script: str, name: str) -> str:
    marker = f"function {name}("
    start = script.find(marker)
    assert start >= 0, f"Missing JS function {name} in frontend/index.html"
    brace_open = script.find("{", start)
    assert brace_open >= 0
    depth = 0
    in_str: str | None = None
    escaped = False
    for idx in range(brace_open, len(script)):
        ch = script[idx]
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return script[start : idx + 1]
    raise AssertionError(f"Unbalanced braces in JS function {name}")


def test_worker_spa_and_2027_calendar_exact_parity() -> None:
    html = FRONTEND_HTML.read_text(encoding="utf-8")
    expected_spa = f"const INDEX_HTML = {json.dumps(html, ensure_ascii=False)};\nexport default INDEX_HTML;\n"
    actual_spa = WORKER_SPA_JS.read_text(encoding="utf-8")
    assert actual_spa == expected_spa, "worker/src/spa_html.js is out of sync with frontend/index.html"

    cal_raw = json.loads(CALENDAR_JSON.read_text(encoding="utf-8"))
    expected_cal = (
        f"// Auto-generated from src/us_market_calendar.json by scripts/deploy_worker.py\n"
        f"const US_MARKET_CALENDAR = {json.dumps(cal_raw, ensure_ascii=False, indent=2)};\n"
        f"export default US_MARKET_CALENDAR;\n"
    )
    actual_cal = WORKER_CALENDAR_JS.read_text(encoding="utf-8")
    assert actual_cal == expected_cal, "worker/src/calendar_data.js is out of sync with src/us_market_calendar.json"
    assert cal_raw["verified_range"]["start"] <= "2026-01-01"
    assert cal_raw["verified_range"]["end"] >= "2027-12-31"
    assert "2027-11-26" in cal_raw["early_close_dates"]


def test_frontend_polling_visibility_and_tab_contracts() -> None:
    script = _extract_inline_script()
    assert "STORE.tab" not in script, "Regression: broken STORE.tab reference must be STORE.activeTab"
    assert 'if (STORE.activeTab !== "chains") switchTab("chains");' in script
    assert "if (document.hidden) return;" in script
    assert "MAX_STALE_FOLLOWUPS" in script, "Expected capped stale-cache followup retries"
    assert "closedBackoff ? 240000" in script, "Expected closed-market backoff inside onResume()"
    assert "patchHeroKpis" in script and "vixNoteDisplay" in _extract_js_fn(script, "patchHeroKpis")
    assert "const engineName = rawEngine.includes(\"gemini\")" in script, "Expected dynamic engine label instead of hardcoded DeepSeek"
    assert "const isStaleAnchor" in _extract_js_fn(script, "splitNextGate"), "Expected stale anchor date replacement for 今晚/今日 labels"
    gate_fn = _extract_js_fn(script, "buildNextGateInnerHtml")
    assert "milestone.et_short" in gate_fn and "milestone.primary_gate_str" in gate_fn and "milestone.cash_open_str" in gate_fn, (
        "Expected buildNextGateInnerHtml to consume get_next_us_market_milestone() schema keys"
    )

    node_probe = "\n".join(
        [
            "let lastOkAt = { state: 0, live: 0, news: 0, health: 0 };",
            "let lastAttemptAt = { state: 0, live: 0, news: 0, health: 0 };",
            "let errStreak = { state: 0, live: 0, news: 0, health: 0 };",
            "function isUsWeekendClosedNow(d) { const wd = d.getUTCDay(); return wd === 6 || wd === 0; }",
            _extract_js_fn(script, "markPollSuccess"),
            _extract_js_fn(script, "markPollFailure"),
            _extract_js_fn(script, "isPollDue"),
            _extract_js_fn(script, "isMarketClosedBackoffSession"),
            """
const satMs = Date.parse("2026-12-19T15:00:00Z");
const wedMs = Date.parse("2026-12-16T15:00:00Z");
if (!isMarketClosedBackoffSession("OFF_HOURS", satMs)) throw new Error("Expected Saturday OFF_HOURS closed backoff");
if (!isMarketClosedBackoffSession("HOLIDAY", wedMs)) throw new Error("Expected HOLIDAY closed backoff");
if (!isMarketClosedBackoffSession("CLOSED", wedMs)) throw new Error("Expected CLOSED closed backoff");
if (isMarketClosedBackoffSession("INTRADAY", wedMs)) throw new Error("INTRADAY must not back off as closed");

// Verify exponential error backoff stops 2.5s retry storm on 502/timeout
lastAttemptAt.live = 100000;
errStreak.live = 3; // 5000 * 2^2 = 20000ms backoff
if (isPollDue("live", 8000, 102500)) throw new Error("Must not retry after 2.5s during error streak");
if (!isPollDue("live", 8000, 121000)) throw new Error("Should allow retry once exponential backoff elapses");
console.log("POLL_OK");
""",
        ]
    )
    proc = subprocess.run(["node", "-e", node_probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "POLL_OK" in proc.stdout


def test_candidate_upgrade_prep_rrg_lagging_and_ruler_clamping_in_node() -> None:
    script = _extract_inline_script()
    node_probe = "\n".join(
        [
            "const STORE = { state: { theme_comparison: [], candidates: [] }, candFilter: 'all', health: null };",
            "const ASSET_CN = {};",
            "function numOrNull(v) { const n = typeof v === 'number' ? v : (v === null || v === undefined || v === '' ? NaN : Number(v)); return Number.isFinite(n) ? n : null; }",
            "function esc(v) { return String(v ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\"/g,'&quot;'); }",
            "function normalizeCohrCnName(s) { return String(s || ''); }",
            _extract_js_fn(script, "splitStockEntries"),
            _extract_js_fn(script, "parseStocks"),
            _extract_js_fn(script, "matchCandidateTheme"),
            _extract_js_fn(script, "resolveCandidateTierMeta"),
            _extract_js_fn(script, "computeMainlineRulerState"),
            _extract_js_fn(script, "renderQuantChips"),
            _extract_js_fn(script, "resolveEngineTelemetryMeta"),
            """
const rrgThemes = [
  { name: "量子与边缘算力", members: ["IONQ", "RGTI"], rrg_quadrant: "LAGGING" },
  { name: "HBM与晶圆代工", members: ["MU", "TSM"], rrg_quadrant: "LEADING" },
];
// 1) Legacy upgrade label normalizes to 晋升预备 when RRG is not LAGGING
const m1 = resolveCandidateTierMeta({ id: "C1", name: "HBM存储", stocks: "MU:美光 · TSM:台积电", tier: "upgrade", tier_label: "已晋升卫星仓" }, rrgThemes);
if (m1.effTier !== "upgrade" || m1.tierLabel !== "晋升预备") throw new Error("Legacy upgrade label failed: " + JSON.stringify(m1));

// 2) RRG LAGGING gates legacy upgrade down to watch and flags isLagging
const m2 = resolveCandidateTierMeta({ id: "C2", name: "量子计算", stocks: "IONQ:IonQ · RGTI:Rigetti", tier: "upgrade", tier_label: "准备升级" }, rrgThemes);
if (m2.effTier !== "watch" || !m2.isLagging || /晋升/.test(m2.tierLabel)) throw new Error("RRG LAGGING gate failed: " + JSON.stringify(m2));

// 3) Non-upgrade tier strips any stray 晋升* label
const m3 = resolveCandidateTierMeta({ id: "C3", name: "某方向", stocks: "XOM:埃克森", tier: "watch", tier_label: "晋升观察" }, rrgThemes);
if (/晋升/.test(m3.tierLabel)) throw new Error("Non-upgrade tier leaked 晋升*: " + JSON.stringify(m3));

// 4) Mainline price-ruler scale clamping for extreme gap / after-hours & scale outlier
const rGap = computeMainlineRulerState(245, 180, 210);
if (!rGap || rGap.pctR !== 96 || !rGap.isClamped) throw new Error("Gap clamp failed: " + JSON.stringify(rGap));
const rOutlier = computeMainlineRulerState(520, 180, 210);
if (!rOutlier || rOutlier.pctR !== 96 || !rOutlier.isClamped || !rOutlier.posTxt.includes("跨度越界")) throw new Error("Scale outlier clamp failed: " + JSON.stringify(rOutlier));

// 5) 4b/4d quant chips & XSS safety + DeepSeek cache telemetry
const chips = renderQuantChips({ clenow_r2: 0.72, fly_chase_wait: true, chandelier_22: 142.5, cmf20: 0.14, zscore35: -2.1, smc_structure: "BULL_BOS", ice_veto: true, ice_veto_reasons: ['<img src=x onerror=alert(1)>'] });
if (!chips.includes("趋势R² 0.72") || !chips.includes("追高缓行") || !chips.includes("突破确认") || !chips.includes("吊灯 $142.5") || chips.includes("<img")) {
  throw new Error("Quant chips contract/XSS failed: " + chips);
}

STORE.health = { llmUsage: { fp_cache_reused: true, gate_hit_count: 3, prompt_tokens: 10000, cached_tokens: 7200 } };
const tele = resolveEngineTelemetryMeta();
if (!tele.chipText.includes("指纹缓存复用") || !tele.detailText.includes("72%")) {
  throw new Error("Engine cache telemetry failed: " + JSON.stringify(tele));
}

// Paid DeepSeek run with cumulative gate_hit_count >= 1 must NOT be mislabeled as 指纹缓存复用 / 0额外消耗
STORE.health = { llmUsage: { fp_cache_reused: false, gate_hit_count: 4, prompt_tokens: 5400, prompt_cache_hit_tokens: 3780, cache_hit_ratio: 0.7 } };
const paidTele = resolveEngineTelemetryMeta();
if (paidTele.chipText.includes("指纹缓存复用") || paidTele.detailText.includes("0 额外 DeepSeek 消耗") || paidTele.chipText !== "DS 前缀命中 70%") {
  throw new Error("Paid DeepSeek run mislabeled as fp_cache: " + JSON.stringify(paidTele));
}
// Gemini engine must label as Gemini, not DeepSeek
STORE.health = { llmUsage: { engine: "gemini", model: "gemini-3.8-flash", fp_cache_reused: false, prompt_tokens: 4000, cached_tokens: 2000 } };
const gemTele = resolveEngineTelemetryMeta();
if (!gemTele.chipText.startsWith("Gemini ") || !gemTele.detailText.includes("Gemini")) {
  throw new Error("Gemini engine mislabeled: " + JSON.stringify(gemTele));
}
console.log("UX_CONTRACT_OK");
""",
        ]
    )
    proc = subprocess.run(["node", "-e", node_probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "UX_CONTRACT_OK" in proc.stdout


def test_transition_pause_scrubbed_in_trading_desk_humanize_and_session() -> None:
    script = _extract_inline_script()
    m_repl = re.search(r"const SESSION_ENUM_REPL = \[.*?\];", script, flags=re.S)
    assert m_repl is not None, "Missing SESSION_ENUM_REPL in frontend/index.html"
    assert "TRANSITION_PAUSE" in m_repl.group(0)
    node_probe = "\n".join(
        [
            "const RAW_CODE_REPL = [];",
            "const PROSE_TICKER_REPL = [];",
            "function isUsWeekendClosedNow() { return false; }",
            "function stripSystemBoilerplate(v) { return String(v || ''); }",
            "function normalizeCohrCnName(v) { return String(v || ''); }",
            m_repl.group(0),
            _extract_js_fn(script, "humanizeCopy"),
            _extract_js_fn(script, "sessionCn"),
            """
const h = humanizeCopy("夜盘至盘前 (TRANSITION_PAUSE) 处于 TRANSITION_PAUSE 窗口");
if (h.includes("TRANSITION_PAUSE") || !h.includes("切换暂停")) {
  throw new Error("TRANSITION_PAUSE leaked in humanizeCopy: " + h);
}
if (sessionCn("TRANSITION_PAUSE") !== "切换暂停") {
  throw new Error("sessionCn(TRANSITION_PAUSE) mismatch: " + sessionCn("TRANSITION_PAUSE"));
}
console.log("TD_TRANSITION_OK");
""",
        ]
    )
    proc = subprocess.run(["node", "-e", node_probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "TD_TRANSITION_OK" in proc.stdout


def test_td_null_bottom_sorting_vix_zero_cap_and_escape_cleanup() -> None:
    html = FRONTEND_HTML.read_text(encoding="utf-8")
    script = _extract_inline_script()
    assert 'data-theme-sort=' in html
    assert 'ev.key === "Escape"' in script
    assert 'NIGHT_SESSION_OPEN: "23H夜盘开盘"' in script
    assert 'CASH_CLOSE: "美股常规收盘"' in script
    assert "const parseEntryZoneBounds =" not in script

    node_probe = "\n".join(
        [
            "const assert = require('node:assert/strict');",
            "const STORE = { state: { candidates: [], theme_comparison: [], session_rotation: null }, live: { marketSession: 'PRE_MARKET', session_rotation: null }, candFilter: 'all' };",
            "const ASSET_CN = {};",
            "function normalizeCohrCnName(s) { return String(s || ''); }",
            _extract_js_fn(script, "numOrNull"),
            _extract_js_fn(script, "parseSortNum"),
            _extract_js_fn(script, "cmpNumBottom"),
            _extract_js_fn(script, "formatVixTermCapText"),
            _extract_js_fn(script, "sortThemeComparisonRows"),
            _extract_js_fn(script, "splitStockEntries"),
            _extract_js_fn(script, "parseStocks"),
            _extract_js_fn(script, "matchCandidateTheme"),
            _extract_js_fn(script, "resolveCandidateTierMeta"),
            _extract_js_fn(script, "visibleCandidates"),
            _extract_js_fn(script, "getActiveSessionRotation"),
            """
// 1) cmpNumBottom & sortThemeComparisonRows keep null/NaN/--/DATA_PENDING stably at bottom in asc & desc
const themes = [
  { name: "NullTheme", r5: null, r20: undefined, excess5: null },
  { name: "NegTheme", r5: -4.8, r20: -9.2, excess5: -3.1 },
  { name: "PendingTheme", r5: "DATA_PENDING", r20: "--", excess5: NaN },
  { name: "PosTheme", r5: 5.4, r20: 12.1, excess5: 2.7 },
  { name: "ZeroTheme", r5: 0, r20: 0, excess5: 0 },
];
assert.deepEqual(
  sortThemeComparisonRows(themes, "r5", false).map((t) => t.name),
  ["PosTheme", "ZeroTheme", "NegTheme", "NullTheme", "PendingTheme"]
);
assert.deepEqual(
  sortThemeComparisonRows(themes, "r5", true).map((t) => t.name),
  ["NegTheme", "ZeroTheme", "PosTheme", "NullTheme", "PendingTheme"]
);
assert.deepEqual(
  sortThemeComparisonRows(themes, "excess5", true).map((t) => t.name),
  ["NegTheme", "ZeroTheme", "PosTheme", "NullTheme", "PendingTheme"]
);

// 2) visibleCandidates never lets null r5 beat negative r5 within the same tier
STORE.state.candidates = [
  { id: "C1", name: "NullCand", stocks: "XOM:埃克森", tier: "watch", r5: null },
  { id: "C2", name: "NegCand", stocks: "CVX:雪佛龙", tier: "watch", r5: -6.5 },
  { id: "C3", name: "PosCand", stocks: "OXY:西方石油", tier: "watch", r5: 2.1 },
];
assert.deepEqual(visibleCandidates().map((c) => c.id), ["C3", "C2", "C1"]);

// 3) getActiveSessionRotation never lets invalid/missing sampled_utc (NaN) outrank valid live sample
const validIso = new Date(Date.now() - 5 * 60 * 1000).toISOString();
STORE.state.session_rotation = { session: "PRE_MARKET", sampled_utc: "INVALID_DATE", themes: [{ name: "Bad" }] };
STORE.live.session_rotation = { session: "PRE_MARKET", sampled_utc: validIso, themes: [{ name: "Good" }] };
const rot = getActiveSessionRotation();
assert.equal(rot.sig && rot.sig.themes[0].name, "Good");

// 4) #74 VIX budget_cap_pct: 0% crisis halt must NOT become 100%, and DATA_PENDING must NOT become NaN%
assert.equal(formatVixTermCapText({ budget_cap_pct: 0 }), "上限0%");
assert.equal(formatVixTermCapText({ budget_cap_pct: 65 }), "上限65%");
assert.equal(formatVixTermCapText({ budget_cap_pct: "DATA_PENDING" }), "上限待定");
assert.equal(formatVixTermCapText({ budget_cap_pct: null }), "上限待定");

console.log("TD_PHASE2_SORT_OK");
""",
        ]
    )
    proc = subprocess.run(["node", "-e", node_probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "TD_PHASE2_SORT_OK" in proc.stdout


def test_td_worker_zero_kv_stale_if_error_and_abort_controller_fallback() -> None:
    worker_index = ROOT / "worker" / "src" / "index.js"
    node_probe = f"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

let raw = fs.readFileSync({json.dumps(str(worker_index))}, "utf8");
const calJson = JSON.parse(fs.readFileSync({json.dumps(str(CALENDAR_JSON))}, "utf8"));
raw = raw
  .replace(/^import INDEX_HTML from "\\.\\/spa_html\\.js";\\s*$/m, "const INDEX_HTML = '<html>td</html>';")
  .replace(/^import US_MARKET_CALENDAR from "\\.\\/calendar_data\\.js";\\s*$/m, "const US_MARKET_CALENDAR = " + JSON.stringify(calJson) + ";")
  .replace(/^export class (\\w+)/gm, "globalThis.$1 = class $1")
  .replace(/export\\s+default\\s+\\{{/, "globalThis.__TD_WORKER__ = {{");

const store = new Map();
const mockCache = {{
  async match(req) {{
    const k = typeof req === "string" ? req : req.url;
    const hit = store.get(k);
    return hit ? hit.clone() : undefined;
  }},
  async put(req, resp) {{
    const k = typeof req === "string" ? req : req.url;
    store.set(k, resp.clone());
  }},
}};

let nowNow = Date.parse("2026-12-18T15:00:00Z");
class FakeDate extends Date {{
  constructor(...args) {{
    super(...(args.length ? args : [nowNow]));
  }}
  static now() {{ return nowNow; }}
}}

const sandbox = {{
  URL, Request, Response, Headers, AbortController,
  AbortSignal: {{}}, // force AbortController fallback path
  Date: FakeDate,
  caches: {{ default: mockCache }},
  crypto: globalThis.crypto,
  Uint8Array, TextEncoder, TextDecoder, ReadableStream, CompressionStream: undefined,
  console, setTimeout, clearTimeout,
  fetch: async () => new Response("ok"),
}};
sandbox.globalThis = sandbox;
const ctx = vm.createContext(sandbox);
vm.runInContext(raw, ctx);
const worker = ctx.__TD_WORKER__;
const zeroKvEnv = {{
  VPS_ORIGIN_URL: "https://vps.example.com",
  VPS_ORIGIN_SECRET: "sec-zero-kv",
  WORKER_BUILD_SHA: "sha-p2",
}};

(async () => {{
  // 1) Warm /api/state into edge cache (TTL 15s)
  ctx.fetch = async (_url, init) => {{
    assert.ok(init && init.signal, "Expected AbortController signal fallback");
    return new Response(JSON.stringify({{ ok: true, ver: 1 }}), {{
      status: 200,
      headers: {{ "Content-Type": "application/json", "Cache-Control": "no-cache" }},
    }});
  }};
  const r1 = await worker.fetch(new Request("https://desk.example.com/api/state"), zeroKvEnv, null);
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-edge-cache"), "MISS");

  // 2) Advance clock 45s (>15s fresh TTL, <900s stale-if-error window) and simulate upstream 502
  nowNow += 45_000;
  ctx.fetch = async () => new Response(JSON.stringify({{ ok: false, error: "bad gateway" }}), {{ status: 502 }});
  const rStale = await worker.fetch(new Request("https://desk.example.com/api/state"), zeroKvEnv, null);
  assert.equal(rStale.status, 200);
  assert.equal(rStale.headers.get("x-edge-cache"), "STALE");
  assert.equal(rStale.headers.get("x-desk-proxy"), "vps-stale-edge");
  assert.equal((await rStale.json()).ver, 1);

  // 3) Advance clock > 900s -> stale window expires -> fail-closed 502
  nowNow += 900_000;
  const rExpired = await worker.fetch(new Request("https://desk.example.com/api/state"), zeroKvEnv, null);
  assert.equal(rExpired.status, 502);
  console.log("TD_WORKER_STALE_OK");
}})().catch((e) => {{
  console.error(e);
  process.exit(1);
}});
"""
    proc = subprocess.run(["node", "-e", node_probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "TD_WORKER_STALE_OK" in proc.stdout


def test_patch_setups_live_after_hours_breach_and_actionable_hide() -> None:
    script = _extract_inline_script()
    fn_src = _extract_js_fn(script, "patchSetupsLive")
    assert "const isAhBreach = Boolean(" in fn_src
    assert 'liveSess === "AFTER_HOURS"' in fn_src
    assert "⚠ 盘后破位失效：" in fn_src
    assert 'STORE.setupView === "actionable" || STORE.setupCategory === "actionable"' in fn_src
    assert "card.hidden = !isSetupActionable(setupRow, qm);" in fn_src



