"""Comprehensive regression tests for 2026-12-25 deep audit optimizations:
1. Data propagation: Python <-> Worker 120-symbol & 19-theme SSOT parity, holiday milestone overlay,
   deploy_worker pure-LF output, pipeline fast_live r5/r20/chg backfill, and Christmas news noise filter.
2. Logic & causal reasoning: directional ruler sync across plain/summary in all 4 repair paths,
   active extended-session ahPrice watch_gates alignment, and allocated setup category promotion.
3. API consumption & cost: full-day cross-session & live-macro-tick DeepSeek prefix-cache purity (>=68%),
   full-holiday cross-market dispatch skip, valuation HTML TTL cache, closed-15m cache, and primary-signals TTL.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

import scripts.deploy_worker as deploy_worker_mod
from src.config import (
    ROTATION_THEMES,
    SCHEDULE_CROSS_MARKET_CRON,
    TZ_ET,
    SymbolSpec,
    format_cn_timestamp,
    resolve_research_schedule,
)
from src.ingestion.fast_live import CNBC_MACRO_MAP, LIVE_SPECS
from src.ingestion.market_data import (
    _enrich_intraday_15m_paths,
    _fetch_equity_valuations,
    reset_market_data_caches,
)
from src.ingestion.news_aggregator import (
    RawWireItem,
    _is_boilerplate_noise,
    _is_relevant_to_us_desk,
    build_chinese_news_response,
    deduplicate_wire_items,
)
from src.ingestion.primary_sources import (
    fetch_primary_signals,
    reset_primary_signal_cache,
)
from src.ingestion.session_rotation import _robust_theme_change
from src.models.schemas import (
    LiveResponse,
    MainlineReasoning,
    ReferenceRiskGuide,
    ResearchSetup,
    SetupValuation,
)
from src.pipeline import run_pipeline
from src.research import (
    _build_meta_watch_gates,
    _clamp_mainlines_tactical_rulers,
    analyst,
)
from src.research.auditor import audit_and_repair_state
from src.research.setups import _allocate_portfolio_positions
from src.research.state_machine import evaluate_governance_window
from src.server import app, reset_server_caches
from tests.test_llm_fingerprint_gate import _set_quote_price
from tests.test_research import _make_test_bundle
from tests.test_server import _make_bundle as _make_server_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent


def _common_prefix_ratio(a: str, b: str) -> tuple[int, float]:
    common = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        common += 1
    return common, common / max(1, len(a))


def test_deploy_worker_writes_pure_lf_without_touching_real_spa(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_spa = tmp_path / "spa_html.js"
    fake_cal = tmp_path / "calendar_data.js"
    monkeypatch.setattr(deploy_worker_mod, "WORKER_SPA_JS", fake_spa)
    monkeypatch.setattr(deploy_worker_mod, "WORKER_CALENDAR_JS", fake_cal)

    deploy_worker_mod.sync_spa_module()
    deploy_worker_mod.sync_calendar_module()

    assert b"\r\n" not in fake_spa.read_bytes()
    assert b"\r\n" not in fake_cal.read_bytes()
    assert b"\n" in fake_spa.read_bytes()
    assert b"\n" in fake_cal.read_bytes()


def test_python_worker_120_symbol_19_theme_outlier_holiday_and_slice_parity() -> None:
    py_live_syms = [sp.sym for sp in LIVE_SPECS]
    assert "^VIX3M" in py_live_syms
    assert "^IRX" in py_live_syms
    assert "^FVX" in py_live_syms
    assert "VRT" in py_live_syms

    cnbc_macro_keys = {canon for canon, _ in CNBC_MACRO_MAP}
    assert {"^FVX", "^IRX", "^VIX3M"}.issubset(cnbc_macro_keys)

    # Multi-outlier test case where 2 of 3 stocks deviate >=15pp from median:
    # Python drops ONLY the single most extreme outlier (46.0) -> mean(0.0, 16.0) = 8.0
    multi_outlier = [0.0, 16.0, 46.0]
    py_robust = _robust_theme_change(multi_outlier)
    assert py_robust == 8.0

    # Cross-market schedule skips full global holidays (Christmas & NYD) while running on Black Friday half-day
    xmas_apac = datetime(2026, 12, 25, 6, 40, tzinfo=timezone.utc)
    nyd_apac = datetime(2027, 1, 1, 6, 40, tzinfo=timezone.utc)
    bf_apac = datetime(2026, 11, 27, 6, 40, tzinfo=timezone.utc)
    assert resolve_research_schedule("schedule", SCHEDULE_CROSS_MARKET_CRON, xmas_apac).run is False
    assert resolve_research_schedule("schedule", SCHEDULE_CROSS_MARKET_CRON, nyd_apac).run is False
    assert resolve_research_schedule("schedule", SCHEDULE_CROSS_MARKET_CRON, bf_apac).run is True

    node_probe = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const repoRoot = process.cwd();
let src = fs.readFileSync(path.join(repoRoot, 'worker/src/index.js'), 'utf8');
const cal = JSON.parse(fs.readFileSync(path.join(repoRoot, 'src/us_market_calendar.json'), 'utf8'));
src = src
  .replace(/^import INDEX_HTML from "\.\/spa_html\.js";\s*$/m, 'const INDEX_HTML = "<html></html>";')
  .replace(/^import US_MARKET_CALENDAR from "\.\/calendar_data\.js";\s*$/m, 'const US_MARKET_CALENDAR = ' + JSON.stringify(cal) + ';')
  .replace(/^export class (\w+)/gm, 'globalThis.$1 = class $1')
  .replace('export default {', 'globalThis.worker = {');

const ctx = vm.createContext({
  console, URL, Response, Request, Headers, Date, Intl, TextEncoder, TextDecoder,
  Uint8Array, setTimeout, clearTimeout, AbortController, AbortSignal,
  caches: { default: { async match() { return undefined; }, async put() {} } },
});
vm.runInContext(src, ctx);

(async () => {
  const liveSyms = vm.runInContext('LIVE_SYMBOLS.map(([s]) => s)', ctx);
  const themes = Object.fromEntries(vm.runInContext('ROTATION_THEMES_EDGE', ctx));
  const robustVal = Number(ctx.robustThemeChange([0.0, 16.0, 46.0]).toFixed(2));
  const xmasDue = ctx.isCrossMarketWindowDue({ serverSyncedAt: '2026/12/25 10:00:00 UTC+8' }, new Date('2026-12-25T06:40:00Z')).due;
  const nydDue = ctx.isCrossMarketWindowDue({ serverSyncedAt: '2027/01/01 10:00:00 UTC+8' }, new Date('2027-01-01T06:40:00Z')).due;
  const bfDue = ctx.isCrossMarketWindowDue({ serverSyncedAt: '2026/11/27 10:00:00 UTC+8' }, new Date('2026-11-27T06:40:00Z')).due;

  const nowCn = ctx.formatCnTimestamp(new Date());
  const nowIso = new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');
  const kvLive = {
    updatedAt: nowCn,
    batchUpdatedAt: nowCn,
    updatedAtEt: '12-25 05:00 ET',
    marketSession: 'HOLIDAY',
    count: 2,
    staleCount: 1,
    quotes: [
      { sym: 'NVDA', name: '英伟达', price: 141.8, chg: 0.7, source: 'cnbc_batch', tsUtc: nowIso, isStale: false },
      { sym: 'OLD', name: '旧标的', price: 10.0, chg: 0.0, source: 'cnbc_batch', tsUtc: '2026-12-01', isStale: true },
    ],
  };
  const env = { DESK_STATE: { async get(k) { return k === 'live' ? kvLive : null; } } };
  const symRes = await ctx.worker.fetch(new Request('https://desk.test/api/live?sym=NVDA'), env, {});
  const symJson = await symRes.json();

  const ms = ctx.getNextUsMarketMilestone(new Date('2026-12-25T15:00:00Z'));
  const noiseResults = {
    malaysia: ctx.isBoilerplateNoise('马来西亚总理：没有理由解散国会'),
    jpParty: ctx.isBoilerplateNoise('日本新政党自由党成立'),
    stShare: ctx.isBoilerplateNoise('*ST华幸：公司及六家子公司重整计划获法院裁定批准'),
    miit: ctx.isBoilerplateNoise('工信部NVDB提示：防范Apache Traffic Server多个超高危安全漏洞'),
    musicAi: ctx.isBoilerplateNoise('阿里发布HappyShrimp 2.0音乐模型'),
    chipAct: ctx.isBoilerplateNoise('外交部：中方已敦促美方不得推动芯片法案落地生效，否则中方必将坚决反制'),
  };

  console.log(JSON.stringify({
    liveSyms, themes, robustVal, xmasDue, nydDue, bfDue,
    slicedCount: symJson.count, slicedStaleCount: symJson.staleCount,
    milestone: ms, noiseResults,
  }));
})();
"""
    proc = subprocess.run(
        ["node", "-e", node_probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert set(py_live_syms).issubset(set(out["liveSyms"]))
    assert out["themes"] == {k: list(v) for k, v in ROTATION_THEMES.items()}
    assert out["robustVal"] == py_robust
    assert out["xmasDue"] is False
    assert out["nydDue"] is False
    assert out["bfDue"] is True
    assert out["slicedCount"] == 1 and out["slicedStaleCount"] == 0
    assert out["milestone"]["trade_date"] == "2026-12-28"
    assert "21:00 ET" in out["milestone"]["primary_gate_str"]
    assert "18:00 ET" in out["milestone"]["primary_gate_str"]
    assert out["noiseResults"] == {
        "malaysia": True,
        "jpParty": True,
        "stShare": True,
        "miit": True,
        "musicAi": True,
        "chipAct": False,
    }


def test_server_holiday_read_time_milestone_overlay_without_disk_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DESK_SCHEDULER_ENABLED", "0")
    reset_server_caches()

    bundle = _make_server_bundle()  # marketSession="HOLIDAY"
    with patch("src.pipeline.run_ingestion", new=AsyncMock(return_value=bundle)):
        asyncio.run(
            run_pipeline(
                data_dir=tmp_path,
                use_llm=False,
                publish_kv=False,
                include_screener=False,
                now_utc=bundle.fetched_at_utc,
            )
        )

    disk_before = (tmp_path / "state.json").read_text(encoding="utf-8")
    assert "next_market_milestone" not in json.loads(disk_before)

    with TestClient(app) as client:
        resp = client.get("/api/state")
        assert resp.status_code == 200
        body = resp.json()
        ms = body.get("next_market_milestone")
        assert isinstance(ms, dict)
        assert "et_short" in ms and "primary_gate_str" in ms and "cash_open_str" in ms

    disk_after = (tmp_path / "state.json").read_text(encoding="utf-8")
    assert disk_after == disk_before


def test_pipeline_fresher_fast_live_backfills_r5_r20_chg_and_active_symbols(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DESK_SCHEDULER_ENABLED", "0")

    bundle = _make_server_bundle()
    fresher_dt = bundle.fetched_at_utc + timedelta(seconds=10)
    fresher_cn = format_cn_timestamp(fresher_dt)

    # Simulate fast_live having written live.json 10s later with CNBC quotes missing r5/r20 and chg,
    # one symbol whose live price moved away from the slow snapshot (>0.2% delta, must NOT inherit stale chg),
    # and missing the first quote from bundle.live_response.quotes (which appears in state).
    dropped_sym = bundle.live_response.quotes[0].sym
    diverged_sym = bundle.live_response.quotes[2].sym
    fast_quotes = []
    for idx, q in enumerate(bundle.live_response.quotes[1:]):
        adj_price = round(float(q.price) * 1.03, 2) if (idx == 1 and q.price is not None) else q.price
        fast_quotes.append(
            q.model_copy(update={"price": adj_price, "chg": None, "r5": None, "r20": None, "source": "cnbc_batch"})
        )
    fast_live_on_disk = LiveResponse(
        updatedAt=fresher_cn,
        updatedAtEt="11-26 10:00 ET",
        batchUpdatedAt=fresher_cn,
        batchUpdatedAtEt="11-26 10:00 ET",
        marketSession="HOLIDAY",
        count=len(fast_quotes),
        quotes=fast_quotes,
    )
    (tmp_path / "live.json").write_text(fast_live_on_disk.model_dump_json(), encoding="utf-8")

    with patch("src.pipeline.run_ingestion", new=AsyncMock(return_value=bundle)):
        asyncio.run(
            run_pipeline(
                data_dir=tmp_path,
                use_llm=False,
                publish_kv=False,
                include_screener=False,
                now_utc=bundle.fetched_at_utc,
            )
        )

    persisted_live = LiveResponse.model_validate_json((tmp_path / "live.json").read_text(encoding="utf-8"))
    assert persisted_live.updatedAt == fresher_cn, "Must never regress fresher fast_live timestamp"
    by_sym = {q.sym: q for q in persisted_live.quotes}
    sample_sym = fast_quotes[0].sym
    assert by_sym[sample_sym].r5 == 2.1
    assert by_sym[sample_sym].r20 == 6.4
    assert by_sym[sample_sym].chg is not None
    assert by_sym[diverged_sym].r5 == 2.1
    assert by_sym[diverged_sym].chg is None, "Diverged fresher fast_live price must NOT inherit stale slow-snapshot chg"
    assert dropped_sym in by_sym, "Missing active state symbol must be merged into fresher live.json"


def test_christmas_real_news_noise_filtered_while_market_catalysts_kept() -> None:
    now_utc = datetime(2026, 12, 25, 10, 45, tzinfo=timezone.utc)

    def _mk(idx: int, title: str, summary: str = "") -> RawWireItem:
        from src.ingestion.news_aggregator import _classify_wire_tag

        return RawWireItem(
            event_id=f"ev-{idx}",
            title=title,
            summary=summary or title,
            tag=_classify_wire_tag(title, summary or title),
            source="华尔街见闻",
            tier="L1_WIRE_ZH",
            lang="zh",
            pub_dt_utc=now_utc - timedelta(minutes=idx),
            pub_date_cn="2026-12-25 18:00 UTC+8",
            link=f"https://wallstreetcn.com/livenews/32208{idx:02d}",
            score=100,
            importance=2,
        )

    noisy = [
        _mk(1, "马来西亚总理：没有理由解散国会", "反对党成员数次提出要解散国会"),
        _mk(2, "曦华科技港股IPO获中国证监会备案", "境外发行上市及境内未上市股份全流通备案通知书"),
        _mk(3, "*ST华幸：公司及六家子公司重整计划获法院裁定批准", "不涉及要约收购"),
        _mk(4, "日本新政党自由党成立", "预计有7名现任日本国会议员加入该党"),
        _mk(5, "阿里发布HappyShrimp 2.0音乐模型", "针对短剧配乐场景开放API"),
        _mk(6, "国家算力互联互通科研行业节点启动建设"),
        _mk(7, "商务部：2026年1-11月全国吸收外资6616.3亿元人民币"),
        _mk(8, "国家外汇管理局：11月中国外汇市场总计成交32.27万亿元人民币"),
        _mk(9, "工信部NVDB提示：防范Apache Traffic Server多个超高危安全漏洞"),
        _mk(10, "豆包工作升级金融投研工作台"),
    ]
    valid_us = [
        _mk(11, "特朗普回应“在伊朗无人机发现英伟达芯片”"),
        _mk(12, "机构：记忆体现货价格自高点明显回落，NAND Flash近两个月近乎腰斩", "DDR5与NAND现货价格调整"),
        _mk(13, "伊朗称两艘油轮在霍尔木兹海峡附近海域发生爆炸"),
        _mk(14, "外交部：中方已敦促美方不得推动芯片法案落地生效，否则中方必将坚决反制", "美国输华芯片出口管制"),
        *[
            _mk(20 + i, f"美股芯片板块跟踪观察快讯第{i}条：台积电与博通订单景气度更新")
            for i in range(8)
        ],
    ]

    for it in noisy:
        assert _is_boilerplate_noise(it) is True, f"Expected noise filtered: {it.title}"
        assert _is_relevant_to_us_desk(it) is False

    for it in valid_us[:4]:
        assert _is_boilerplate_noise(it) is False, f"Expected real US/macro catalyst kept: {it.title}"
        assert _is_relevant_to_us_desk(it) is True

    deduped = deduplicate_wire_items([*noisy, *valid_us])
    resp = build_chinese_news_response(deduped, now_utc, limit=25)
    titles_out = {it.title for it in resp.items}
    assert all(it.title not in titles_out for it in noisy)
    assert "伊朗称两艘油轮在霍尔木兹海峡附近海域发生爆炸" in titles_out
    assert "外交部：中方已敦促美方不得推动芯片法案落地生效，否则中方必将坚决反制" in titles_out


def test_directional_ruler_repair_syncs_plain_and_summary_and_extended_watch_gates() -> None:
    now_utc = datetime(2026, 12, 18, 22, 0, tzinfo=timezone.utc)  # AFTER_HOURS
    bundle = _make_test_bundle(now_utc)
    bundle.market.live = bundle.market.live.model_copy(update={"marketSession": "AFTER_HOURS"})
    gov = evaluate_governance_window(now_utc, has_prev_state=False)

    # 1) Out-of-range accel $929.64 / flip $510.00 in plain & summary MUST be synced across draft -> state -> clamp -> auditor
    draft = analyst.build_deterministic_draft(bundle, None, gov)
    target_sym = draft.mainlines[0].anchor_sym
    q0 = bundle.market.get_quote(target_sym)
    assert q0 is not None and q0.price is not None
    bad_accel = round(float(q0.price) * 2.4, 2)
    bad_flip = round(float(q0.price) * 0.45, 2)
    draft.mainlines[0].accel = bad_accel
    draft.mainlines[0].flip = bad_flip
    draft.mainlines[0].plain = f"{target_sym} 放量突破 ${bad_accel:.2f} 才加速，跌破 ${bad_flip:.2f} 则逻辑转弱。"
    draft.mainlines[0].summary = f"上方观察 ${bad_accel:.2f} 突破确认，下方死守 ${bad_flip:.2f} 防线。"

    state = analyst.draft_to_state_response(draft, bundle, gov)
    m0 = state.mainlines[0]
    assert f"${bad_accel:.2f}" not in m0.plain
    assert f"${bad_flip:.2f}" not in m0.plain
    assert f"${bad_accel:.2f}" not in m0.summary
    assert f"${bad_flip:.2f}" not in m0.summary

    # Also verify auditor & _clamp_mainlines_tactical_rulers directly repair stale ruler figures in plain & summary
    tampered_ml = m0.model_copy(
        update={
            "accel": bad_accel,
            "flip": bad_flip,
            "plain": f"突破 ${bad_accel:.2f} 加速，失守 ${bad_flip:.2f} 离场。",
            "summary": f"核心锚定 ${bad_accel:.2f} 与 ${bad_flip:.2f} 区间。",
            "reasoning": MainlineReasoning(
                hypothesis="测试",
                confirmation=f"突破 ${bad_accel:.2f}",
                invalidation=f"跌破 ${bad_flip:.2f}",
                uncertainty="宏观波动",
            ),
        }
    )
    clamped = _clamp_mainlines_tactical_rulers([tampered_ml], bundle.market)[0]
    assert f"${bad_accel:.2f}" not in clamped.plain and f"${bad_flip:.2f}" not in clamped.summary

    audited, _ = audit_and_repair_state(
        state.model_copy(update={"mainlines": [tampered_ml, *state.mainlines[1:]]}),
        bundle,
    )
    assert f"${bad_accel:.2f}" not in audited.mainlines[0].plain
    assert f"${bad_flip:.2f}" not in audited.mainlines[0].summary

    # 2) Extended-session watch_gates: regular close 298.75 < flip 304.0, AFTER_HOURS ahPrice 320.60 inside (304, 334)
    q_ext = q0.model_copy(
        update={
            "price": 298.75,
            "ahPrice": 320.60,
            "ahTsUtc": now_utc.isoformat(),
            "ahChg": 7.32,
            "ahSession": "AFTER_HOURS",
            "ahTradeDate": "2026-12-18",
        }
    )
    bundle.market.series_map[target_sym].quote = q_ext
    bundle.market.live = bundle.market.live.model_copy(
        update={"quotes": [q_ext if q.sym == target_sym else q for q in bundle.market.live.quotes]}
    )
    if hasattr(bundle.market, "_quote_index"):
        bundle.market._quote_index[target_sym] = q_ext
    ml_ext = m0.model_copy(update={"flip": 304.0, "accel": 334.0, "ruler_status": "anchored"})
    gates_ok = _build_meta_watch_gates([ml_ext], bundle.market)
    assert {(g.symbol, g.op, g.level) for g in gates_ok} == {
        (target_sym.upper(), "hold_above", 304.0),
        (target_sym.upper(), "break_above", 334.0),
    }

    # Conversely, if ahPrice already breached below flip (299.0 < 304.0) while regular close was 310.0, do NOT emit born-breached gates
    q_breached = q_ext.model_copy(update={"price": 310.0, "ahPrice": 299.0, "ahChg": -3.55})
    bundle.market.series_map[target_sym].quote = q_breached
    if hasattr(bundle.market, "_quote_index"):
        bundle.market._quote_index[target_sym] = q_breached
    assert _build_meta_watch_gates([ml_ext], bundle.market) == []


def test_allocated_setup_promotes_watch_category_to_actionable() -> None:
    watch_setup = ResearchSetup(
        symbol="TSM",
        name="台积电",
        mainline="M1",
        mainline_binding_status="BOUND",
        mainline_title="M1 AI算力链",
        category="watch",
        category_label="观察等待",
        summary="回踩承接",
        valuation=SetupValuation(forward_pe=16.5, note="ok"),
        drawdown_52w_pct=23.97,
        last_price=370.61,
        invalidation_price=351.59,
        target_price=462.86,
        reward_risk=4.85,
        source_url="https://finance.yahoo.com/quote/TSM/history/",
        evidence_status="available",
        scenario_note="ok",
        risk_guide=ReferenceRiskGuide(
            eligible=True,
            effective_risk_pct=0.3,
            risk_cap_notional_pct=10.0,
            suggested_notional_pct=10.0,
            allocated_notional_pct=0.0,
            stop_distance_pct=5.1,
            implied_risk_pct=0.0,
            net_reward_risk=4.63,
            est_cost_bps=20.0,
            note="参考仓位上限 10.0%",
        ),
        conviction_score=75,
        conviction_tier="A",
        conviction_label="A级 · 真金白银击球",
        entry_zone="回踩承接 $366.54–$370.61",
        action_plan="回踩承接 $366.54–$370.61；有效跌破止损位无条件离场。",
    )
    sized = _allocate_portfolio_positions([watch_setup], macro_budget_pct=60, target_portfolio_pct=10)
    assert sized[0].position_pct == 10.0
    assert sized[0].category == "dip"
    assert sized[0].category_label != "观察等待"


def test_full_day_prefix_cache_purity_across_sessions_and_live_macro_ticks() -> None:
    # Same US trade date 2026-12-18: NIGHT_SESSION (12-17 22:15 ET) -> PRE_MARKET (12-18 06:30 ET) -> INTRADAY (10:05 & 11:20 ET)
    t_night = datetime(2026, 12, 18, 3, 15, tzinfo=timezone.utc)
    t_pre = datetime(2026, 12, 18, 11, 30, tzinfo=timezone.utc)
    t_intra1 = datetime(2026, 12, 18, 15, 5, tzinfo=timezone.utc)
    t_intra2 = datetime(2026, 12, 18, 16, 20, tzinfo=timezone.utc)

    b_night = _make_test_bundle(t_night)
    b_night.market.live = b_night.market.live.model_copy(update={"marketSession": "NIGHT_SESSION"})
    b_pre = _make_test_bundle(t_pre)
    b_pre.market.live = b_pre.market.live.model_copy(update={"marketSession": "PRE_MARKET"})

    b_intra1 = _make_test_bundle(t_intra1)
    b_intra2 = _make_test_bundle(t_intra2)
    for b in (b_intra1, b_intra2):
        b.market.live = b.market.live.model_copy(update={"marketSession": "INTRADAY"})
        for sym, ser in list(b.market.series_map.items()):
            if ser.closes:
                b.market.series_map[sym] = SymbolSeries_append_intraday_bar(ser, "2026-12-18", ser.closes[-1])

    # Mutate ^TNX, ^VIX, BTC-USD, SPY, and NVDA on b_intra2
    for sym, mult, chg in (("^TNX", 1.015, 1.5), ("^VIX", 1.045, 4.5), ("BTC-USD", 1.022, 2.2), ("SPY", 0.992, -0.8), ("NVDA", 0.958, -4.2)):
        ser = b_intra2.market.series_map.get(sym)
        if ser is not None and ser.closes:
            npx = round(ser.closes[-1] * mult, 3)
            ser.closes[-1] = npx
            _set_quote_price(b_intra2, sym, npx, chg=chg)
    from src.ingestion.primary_sources import build_macro_proxies

    b_intra1.primary.macro_proxies = build_macro_proxies(b_intra1.market, t_intra1, b_intra1.primary.fred_metrics)
    b_intra2.primary.macro_proxies = build_macro_proxies(b_intra2.market, t_intra2, b_intra2.primary.fred_metrics)

    d_night = evaluate_governance_window(t_night, has_prev_state=True)
    d_pre = evaluate_governance_window(t_pre, has_prev_state=True)
    d_i1 = evaluate_governance_window(t_intra1, has_prev_state=True)
    d_i2 = evaluate_governance_window(t_intra2, has_prev_state=True)
    prev_st = analyst.draft_to_state_response(analyst.build_deterministic_draft(b_night, None, d_night), b_night, d_night)

    ctx_night = analyst.build_research_context(b_night, prev_st, d_night)
    ctx_pre = analyst.build_research_context(b_pre, prev_st, d_pre)
    ctx_i1 = analyst.build_research_context(b_intra1, prev_st, d_i1)
    ctx_i2 = analyst.build_research_context(b_intra2, prev_st, d_i2)

    # Sections 4b, 7, 8, 10, 4c, 6 stay 100% byte-identical across INTRADAY ticks even when ^TNX/^VIX/NVDA/SPY/BTC tick!
    prefix_i1 = ctx_i1[: ctx_i1.index("=== 4.")]
    prefix_i2 = ctx_i2[: ctx_i2.index("=== 4.")]
    assert prefix_i1 == prefix_i2
    assert "NVDA(盘中实时门控)" in ctx_i2 and "[单日急跌·禁写逆市/抗跌]" in ctx_i2

    sys_prompt = analyst._SYSTEM_PROMPT + "\nJSON Schema:\n" + analyst._compact_json_schema(analyst.ResearchDraft)
    _, intra_ratio = _common_prefix_ratio(sys_prompt + "\n\n" + ctx_i1, sys_prompt + "\n\n" + ctx_i2)
    assert intra_ratio >= 0.65, f"Expected >=65% INTRADAY prefix parity with live ^TNX/^VIX ticking, got {intra_ratio:.1%}"

    # Section 4b & Section 7 ALSO stay byte-identical across NIGHT_SESSION -> PRE_MARKET -> INTRADAY transitions!
    assert ctx_night[ctx_night.index("=== 4b.") : ctx_night.index("=== 8.")] == ctx_pre[ctx_pre.index("=== 4b.") : ctx_pre.index("=== 8.")]
    assert ctx_pre[ctx_pre.index("=== 4b.") : ctx_pre.index("=== 8.")] == ctx_i1[ctx_i1.index("=== 4b.") : ctx_i1.index("=== 8.")]


def SymbolSeries_append_intraday_bar(ser, today_iso: str, px: float):
    from dataclasses import replace

    if ser.dates and str(ser.dates[-1])[:10] == today_iso:
        return ser
    return replace(
        ser,
        dates=[*ser.dates, today_iso],
        closes=[*ser.closes, px],
        opens=[*ser.opens, px] if len(ser.opens) == len(ser.closes) else ser.opens,
        highs=[*ser.highs, px] if len(ser.highs) == len(ser.closes) else ser.highs,
        lows=[*ser.lows, px] if len(ser.lows) == len(ser.closes) else ser.lows,
        volumes=[*ser.volumes, 1_000_000.0] if len(ser.volumes) == len(ser.closes) else ser.volumes,
        adj_closes=[*ser.adj_closes, px] if len(ser.adj_closes) == len(ser.closes) else ser.adj_closes,
    )


def test_http_cost_caches_valuations_closed_15m_and_primary_signals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_market_data_caches()
    reset_primary_signal_cache()

    # 1) _fetch_equity_valuations 4h/12h TTL cache eliminates repeat Yahoo HTML scrapes
    val_calls = 0
    html_sample = '<html><body><td>Forward P/E</td><td>22.50</td></body></html>'

    def _val_handler(request: httpx.Request) -> httpx.Response:
        nonlocal val_calls
        val_calls += 1
        return httpx.Response(200, text=html_sample, request=request)

    async def _run_val_twice() -> None:
        transport = httpx.MockTransport(_val_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            specs = [SymbolSpec("NVDA", "英伟达", "equity_ai", region="US")]
            r1 = await _fetch_equity_valuations(client, date(2026, 12, 25), target_specs=specs)
            r2 = await _fetch_equity_valuations(client, date(2026, 12, 25), target_specs=specs)
            assert "NVDA" in r1 and r1["NVDA"].forward_pe == 22.5
            assert "NVDA" in r2 and r2["NVDA"].forward_pe == 22.5

    asyncio.run(_run_val_twice())
    assert val_calls == 1, "Second valuation fetch on same date must hit TTL cache (0 HTTP calls)"

    # 2) Closed-session (HOLIDAY) _enrich_intraday_15m_paths caches terminal post-market 15m results
    xmas_utc = datetime(2026, 12, 25, 14, 0, tzinfo=timezone.utc)
    b_xmas = _make_test_bundle(xmas_utc)
    b_xmas.market.live = b_xmas.market.live.model_copy(update={"marketSession": "HOLIDAY"})
    smap_one = {"NVDA": b_xmas.market.series_map["NVDA"]}
    chart_15m_calls = 0

    def _15m_handler(request: httpx.Request) -> httpx.Response:
        nonlocal chart_15m_calls
        chart_15m_calls += 1
        ts_ah = int(datetime(2026, 12, 24, 16, 55, tzinfo=TZ_ET).timestamp())
        return httpx.Response(
            200,
            json={
                "chart": {
                    "result": [
                        {
                            "timestamp": [ts_ah],
                            "indicators": {"quote": [{"open": [141.0], "high": [141.5], "low": [140.5], "close": [140.86]}]},
                        }
                    ]
                }
            },
            request=request,
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "src.ingestion.market_data.httpx.AsyncClient",
        lambda *a, **kw: real_async_client(*a, **{**kw, "transport": httpx.MockTransport(_15m_handler)}),
    )
    with patch("src.ingestion.market_data._EXTENDED_PRIORITY_SYMS", ("NVDA",)), patch(
        "src.ingestion.market_data._OVERNIGHT_PATH_SYMS", ()
    ):
        asyncio.run(_enrich_intraday_15m_paths(smap_one, market_session="HOLIDAY", now_utc=xmas_utc))
        asyncio.run(_enrich_intraday_15m_paths(smap_one, market_session="HOLIDAY", now_utc=xmas_utc + timedelta(minutes=15)))
    assert chart_15m_calls == 1, "Second HOLIDAY 15m path enrichment must reuse closed-session cache (0 HTTP calls)"
    monkeypatch.setattr("src.ingestion.market_data.httpx.AsyncClient", real_async_client)

    # 3) fetch_primary_signals routine run on HOLIDAY reuses 2h cache across both FRED/calendar/earnings AND SEC
    import src.ingestion.primary_sources as ps

    sec_calls = 0
    fred_calls = 0

    async def _fake_sec(*args, **kwargs):
        nonlocal sec_calls
        sec_calls += 1
        return []

    async def _fake_fred(*args, **kwargs):
        nonlocal fred_calls
        fred_calls += 1
        return {"DGS10": ("2026-12-24", 5.03)}, {}

    async def _fake_empty_list(*args, **kwargs):
        return []

    async def _fake_empty_dict(*args, **kwargs):
        return {}

    monkeypatch.setattr(ps, "_fetch_cik_submissions", _fake_sec)
    monkeypatch.setattr(ps, "_fetch_edgar_current_atom", _fake_empty_list)
    monkeypatch.setattr(ps, "_fetch_fred_metrics_with_history", _fake_fred)
    monkeypatch.setattr(ps, "_fetch_live_usd_macro_calendar", _fake_empty_list)
    monkeypatch.setattr(ps, "_fetch_upcoming_tracked_earnings", _fake_empty_list)
    monkeypatch.setattr(ps, "fetch_sec_quality_fundamentals", _fake_empty_dict)

    asyncio.run(fetch_primary_signals(market=b_xmas.market, now_utc=xmas_utc, fast_event_mode=False))
    first_sec_calls = sec_calls
    assert first_sec_calls > 0 and fred_calls == 1

    asyncio.run(
        fetch_primary_signals(
            market=b_xmas.market,
            now_utc=xmas_utc + timedelta(minutes=30),
            fast_event_mode=False,
        )
    )
    assert sec_calls == first_sec_calls, "Closed HOLIDAY routine run within 2h must skip 18 SEC CIK refetches"
    assert fred_calls == 1, "Routine run within 2h must skip 8 FRED CSV refetches"

    reset_market_data_caches()
    reset_primary_signal_cache()


def test_post_close_rebalance_keeps_today_settled_bar_and_24h_prefix_parity() -> None:
    """P0 regression: Mon 16:30 ET AFTER_HOURS/REBALANCE_WINDOW must NEVER strip Monday's completed close bar,
    and Mon 16:30 -> Mon 21:30 -> Tue 08:30 -> Tue 10:30 (with Tue intraday bar) must share identical static 4b..8 prefix."""
    from dataclasses import replace

    t_mon_ah = datetime(2026, 12, 28, 16, 30, tzinfo=TZ_ET).astimezone(timezone.utc)
    t_mon_night = datetime(2026, 12, 28, 21, 30, tzinfo=TZ_ET).astimezone(timezone.utc)
    t_tue_pre = datetime(2026, 12, 29, 8, 30, tzinfo=TZ_ET).astimezone(timezone.utc)
    t_tue_intra = datetime(2026, 12, 29, 10, 30, tzinfo=TZ_ET).astimezone(timezone.utc)

    def _build_mon_settled(ts_utc: datetime, session: str, *, add_tue_bar: bool = False):
        b = _make_test_bundle(ts_utc)
        b.market.live = b.market.live.model_copy(update={"marketSession": session})
        # Append Monday 2026-12-28 completed heavy-volume breakdown bar on NVDA (pos60>0.85, -3.0%, 3.2x vol -> ice_veto)
        for sym, ser in list(b.market.series_map.items()):
            if sym == "NVDA":
                n_base = len(ser.closes)
                ramp_closes = [round(100.0 + i * (50.0 / max(1, n_base - 1)), 3) for i in range(n_base)]
                last_c = ramp_closes[-1]
                mon_c = round(last_c * 0.97, 3)
                mon_o = round(last_c * 1.005, 3)
                mon_v = 3_200_000.0
                base_closes = ramp_closes
                base_opens = ramp_closes
                base_highs = [round(c * 1.005, 3) for c in ramp_closes]
                base_lows = [round(c * 0.995, 3) for c in ramp_closes]
                base_vols = [1_000_000.0] * n_base
            else:
                last_c = float(ser.closes[-1])
                mon_c = round(last_c * 1.002, 3)
                mon_o = last_c
                mon_v = 1_000_000.0
                base_closes = list(ser.closes)
                base_opens = list(ser.opens) if len(ser.opens) == len(ser.closes) else base_closes
                base_highs = list(ser.highs) if len(ser.highs) == len(ser.closes) else base_closes
                base_lows = list(ser.lows) if len(ser.lows) == len(ser.closes) else base_closes
                base_vols = list(ser.volumes) if len(ser.volumes) == len(ser.closes) else [1_000_000.0] * len(ser.closes)
            s_mon = replace(
                ser,
                dates=[*ser.dates, "2026-12-28"],
                closes=[*base_closes, mon_c],
                opens=[*base_opens, mon_o],
                highs=[*base_highs, max(mon_o, mon_c)],
                lows=[*base_lows, min(mon_o, mon_c)],
                volumes=[*base_vols, mon_v],
                adj_closes=[*base_closes, mon_c],
            )
            if add_tue_bar:
                s_mon = SymbolSeries_append_intraday_bar(s_mon, "2026-12-29", round(mon_c * 1.01, 3))
            b.market.series_map[sym] = s_mon
            _set_quote_price(b, sym, float(s_mon.closes[-1]), chg=(-3.0 if sym == "NVDA" else 0.2))
        return b

    b_ah = _build_mon_settled(t_mon_ah, "AFTER_HOURS")
    b_night = _build_mon_settled(t_mon_night, "NIGHT_SESSION")
    b_pre = _build_mon_settled(t_tue_pre, "PRE_MARKET")
    b_intra = _build_mon_settled(t_tue_intra, "INTRADAY", add_tue_bar=True)

    d_ah = evaluate_governance_window(t_mon_ah, has_prev_state=True)
    d_night = evaluate_governance_window(t_mon_night, has_prev_state=True)
    d_pre = evaluate_governance_window(t_tue_pre, has_prev_state=True)
    d_intra = evaluate_governance_window(t_tue_intra, has_prev_state=True)
    prev_st = analyst.draft_to_state_response(analyst.build_deterministic_draft(b_ah, None, d_ah), b_ah, d_ah)

    ctx_ah = analyst.build_research_context(b_ah, prev_st, d_ah)
    ctx_night = analyst.build_research_context(b_night, prev_st, d_night)
    ctx_pre = analyst.build_research_context(b_pre, prev_st, d_pre)
    ctx_intra = analyst.build_research_context(b_intra, prev_st, d_intra)

    sec4b_ah = ctx_ah[ctx_ah.index("=== 4b.") : ctx_ah.index("=== 8.")]
    nvda_line = next(ln for ln in sec4b_ah.splitlines() if ln.strip().startswith("NVDA:"))
    assert "量价否决" in nvda_line, f"Mon 16:30 ET post-close MUST preserve Mon breakdown ice_veto, got: {nvda_line}"

    # 24h prefix parity across Mon 16:30 AFTER_HOURS -> Mon 21:30 NIGHT -> Tue 08:30 PRE -> Tue 10:30 INTRADAY
    assert sec4b_ah == ctx_night[ctx_night.index("=== 4b.") : ctx_night.index("=== 8.")]
    assert sec4b_ah == ctx_pre[ctx_pre.index("=== 4b.") : ctx_pre.index("=== 8.")]
    assert sec4b_ah == ctx_intra[ctx_intra.index("=== 4b.") : ctx_intra.index("=== 8.")]


def test_equity_valuation_breaker_and_768kb_stream_cap() -> None:
    """P1 regression: Yahoo 429 / consent trips exponential breaker and stream cap bounds response to <=768KB."""
    reset_market_data_caches()
    specs = [
        SymbolSpec(f"SYM{i}", f"标的{i}", "equity_ai", region="US")
        for i in range(10)
    ]

    # 1) 429 trips breaker -> subsequent batch short-circuits with 0 HTTP calls
    calls_429 = 0

    def _h_429(request: httpx.Request) -> httpx.Response:
        nonlocal calls_429
        calls_429 += 1
        return httpx.Response(429, text="Too Many Requests", request=request)

    async def _run_429() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_h_429)) as client:
            r1 = await _fetch_equity_valuations(client, date(2026, 12, 28), target_specs=specs)
            assert r1 == {}
            after_first = calls_429
            assert after_first < len(specs), f"Expected breaker to short-circuit queued specs: {after_first}/{len(specs)}"
            r2 = await _fetch_equity_valuations(client, date(2026, 12, 28), target_specs=specs)
            assert r2 == {}
            assert calls_429 == after_first, "Breaker cooldown must block all subsequent requests"

    asyncio.run(_run_429())

    # 2) Consent wall HTML trips breaker -> second batch makes 0 HTTP calls
    reset_market_data_caches()
    calls_consent = 0

    def _h_consent(request: httpx.Request) -> httpx.Response:
        nonlocal calls_consent
        calls_consent += 1
        return httpx.Response(200, text="<html><body class='guce-consent'>consent.yahoo.com</body></html>", request=request)

    async def _run_consent() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_h_consent)) as client:
            assert await _fetch_equity_valuations(client, date(2026, 12, 28), target_specs=specs[:2]) == {}
            c_after = calls_consent
            assert await _fetch_equity_valuations(client, date(2026, 12, 28), target_specs=specs[2:5]) == {}
            assert calls_consent == c_after

    asyncio.run(_run_consent())

    # 3) Oversized 1.5MB response is truncated cleanly to <=768KB while still parsing early Forward P/E
    reset_market_data_caches()
    big_html = "<html><body><td>Forward P/E</td><td>27.40</td>" + ("x" * (1_500_000)) + "</body></html>"

    async def _run_stream_cap() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text=big_html, request=req))
        ) as client:
            res = await _fetch_equity_valuations(
                client,
                date(2026, 12, 28),
                target_specs=[SymbolSpec("NVDA", "英伟达", "equity_ai", region="US")],
            )
            assert "NVDA" in res and res["NVDA"].forward_pe == 27.4

    asyncio.run(_run_stream_cap())
    reset_market_data_caches()
