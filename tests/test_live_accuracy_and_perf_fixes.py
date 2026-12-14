"""Regression tests for live /api/state accuracy hardening, SPA ETag/UI optimizations, and CI/systemd gates."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.ingestion.news_aggregator import RawWireItem
from src.models.schemas import (
    MainlineItem,
    ResearchEvidence,
    MainlineReasoning,
    ResearchSetup,
    SessionPrint,
    SessionRotation,
    SessionTheme,
    SetupValuation,
)
from src.research import _reconcile_mainline_actions_with_setups
from src.research.analyst import (
    _build_reused_synthesis_output,
    build_deterministic_draft,
    draft_to_state_response,
    find_primary_matched_company,
)
from src.research.auditor import _audit_evidence_items, _build_current_source_index, _evaluate_mainline_citation
from src.research.quant_signals import SymbolQuantProfile, sync_directional_ruler_text
from src.research.setups import _build_setup_action_plan, _infer_mainline_for_symbol
from src.research.state_machine import evaluate_governance_window
from test_research import _make_test_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mainline(
    ml_id: str,
    title: str,
    anchor_sym: str,
    stocks: str,
    *,
    action: str = "0%观察，等待催化确认",
    source_url: str = "https://finance.yahoo.com/quote/AVGO",
    status: str = "强势领涨",
    evidence: list[ResearchEvidence] | None = None,
) -> MainlineItem:
    return MainlineItem(
        id=ml_id,
        title=title,
        action=action,
        action_tone="sage",
        first_seen="2026-12-10",
        status=status,
        score=78,
        plain=f"{title} 主线核心逻辑验证中。",
        chain=f"{title} 需求传导 → {anchor_sym} 景气度提升",
        stocks=stocks,
        anchor_sym=anchor_sym,
        accel=250.0,
        flip=210.0,
        watch_points="突破 $250.00 进攻，防守 $210.00",
        source_url=source_url,
        summary=f"{title} 核心摘要",
        spark=[100.0] * 11,
        reasoning=MainlineReasoning(
            hypothesis=f"{anchor_sym} 受益于 {title}",
            confirmation="突破 $250.00",
            invalidation="跌破 $210.00",
            uncertainty="宏观利率波动",
            evidence=evidence or [],
        ),
    )


def test_lmt_not_hijacked_by_rtx_side_leg_and_reconciles_nonzero_mainline_action() -> None:
    m1 = _make_mainline("M1", "算力与半导体龙头", "NVDA", "NVDA:英伟达, TSM:台积电", action="10%底仓跟踪")
    m4_gold = _make_mainline(
        "M4",
        "黄金与贵金属避险",
        "GLD",
        "GLD:黄金ETF, NEM:纽蒙特矿业, RTX:军工地缘旁证",
        action="0%观察，等待降息与地缘升温",
    )
    ownership = {"NVDA": "M1", "GLD": "M4"}

    # RTX appears only as a side-leg in M4 Gold; LMT must NOT be hijacked into M4 Gold.
    inferred_lmt = _infer_mainline_for_symbol("LMT", "equity_defense", [m1, m4_gold], ownership)
    assert inferred_lmt == "INDEPENDENT"

    # Even if a gold mainline hypothetically sets anchor_sym=RTX, domain boundary blocks cross-sector binding.
    m4_gold_rtx_anchor = m4_gold.model_copy(update={"anchor_sym": "RTX"})
    assert _infer_mainline_for_symbol("LMT", "equity_defense", [m1, m4_gold_rtx_anchor], {"NVDA": "M1"}) == "INDEPENDENT"

    # Legitimate peer whose anchor IS a peer and domain-coherent still binds to M1.
    assert _infer_mainline_for_symbol("AVGO", "equity_semi", [m1, m4_gold], ownership) == "M1"

    # Deterministic reconciliation prevents a mainline with positive bound setups from keeping `0%观察`.
    setup_bound = ResearchSetup(
        symbol="NEM",
        name="纽蒙特矿业",
        mainline="M4",
        mainline_title="M4 黄金与贵金属避险",
        category="hedge",
        category_label="对冲",
        summary="黄金对冲底仓",
        valuation=SetupValuation(note="test"),
        source_url="https://finance.yahoo.com/quote/NEM/history/",
        evidence_status="available",
        scenario_note="基于测试锚点测算。",
        position_pct=4.0,
    )
    reconciled = _reconcile_mainline_actions_with_setups([m1, m4_gold], [setup_bound])
    by_id = {m.id: m for m in reconciled}
    assert by_id["M4"].action.startswith("已配4%底仓跟踪，")
    assert not by_id["M4"].action.startswith("0%观察")
    assert by_id["M1"].action == "10%底仓跟踪"


def test_find_primary_matched_company_blocks_ashare_and_other_protagonist_and_reports_true_symbol() -> None:
    # 1) Chinese A-share company announcement mentioning AMD in summary must return None.
    haiguang_title = "海光信息：正式发布新一代DCU产品“深算四号（DCU-4G）”"
    haiguang_summary = "海光信息表示深算四号在生态兼容上全面对标AMD高端算力产品。"
    assert find_primary_matched_company(
        haiguang_title,
        haiguang_summary,
        {"AVGO", "AMD", "NVDA"},
        preferred_anchor="AVGO",
    ) is None

    # 2) Headline protagonist is Oracle (non-member); summary mentions Micron in passing -> must return None.
    oracle_title = "Stocks are off to their worst December start since 2018. Now comes Oracle."
    oracle_summary = "After Micron Technology reported results last week, markets now focus on Oracle cloud margins."
    assert find_primary_matched_company(
        oracle_title,
        oracle_summary,
        {"MU", "WDC", "STX"},
        preferred_anchor="MU",
    ) is None

    # 3) Headline directly names AMD in {AVGO, AMD} with preferred_anchor=AVGO -> returns true symbol "AMD".
    assert find_primary_matched_company(
        "AMD unveils MI400 accelerator",
        "New datacenter GPU targets hyperscale AI training.",
        {"AVGO", "AMD"},
        preferred_anchor="AVGO",
    ) == "AMD"

    # 4) Industry headline without another corporate protagonist + first-sentence lead mentioning Micron -> "MU".
    assert find_primary_matched_company(
        "HBM memory supply tightens heading into Q1",
        "Micron Technology raises HBM wafer allocation for AI accelerators. Peers also expand.",
        {"MU", "WDC"},
        preferred_anchor="MU",
    ) == "MU"

    # 5) Auditor end-to-end verification: exact matched_symbol and zero false company_catalyst_supported.
    now_utc = datetime(2026, 12, 14, 13, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)
    url_hg = "https://news.example.com/haiguang-dcu4"
    url_orcl = "https://news.example.com/now-comes-oracle"
    url_amd = "https://news.example.com/amd-mi400"
    bundle.news.research_items = [
        RawWireItem(
            event_id="ev-hg-1",
            title=haiguang_title,
            summary=haiguang_summary,
            link=url_hg,
            source="财联社",
            pub_date_cn="2026-12-14 20:00 UTC+8",
            pub_dt_utc=now_utc,
            tag="芯片",
            tier="tier2",
            lang="zh",
        ),
        RawWireItem(
            event_id="ev-orcl-1",
            title=oracle_title,
            summary=oracle_summary,
            link=url_orcl,
            source="MarketWatch",
            pub_date_cn="2026-12-14 20:05 UTC+8",
            pub_dt_utc=now_utc,
            tag="美股",
            tier="tier2",
            lang="en",
        ),
        RawWireItem(
            event_id="ev-amd-1",
            title="AMD unveils MI400 accelerator",
            summary="AMD launches MI400 AI GPU.",
            link=url_amd,
            source="Reuters",
            pub_date_cn="2026-12-14 20:10 UTC+8",
            pub_dt_utc=now_utc,
            tag="芯片",
            tier="tier1",
            lang="en",
        ),
    ]
    src_idx = _build_current_source_index(bundle)

    m_avgo_hg = _make_mainline("M1", "算力芯片", "AVGO", "AVGO:博通, AMD:超威半导体", source_url=url_hg)
    cite_hg = _evaluate_mainline_citation(m_avgo_hg, src_idx, set())
    assert cite_hg.claim_support != "company_catalyst_supported"

    m_mu_orcl = _make_mainline("M2", "存储与HBM", "MU", "MU:美光科技, WDC:西部数据", source_url=url_orcl)
    cite_orcl = _evaluate_mainline_citation(m_mu_orcl, src_idx, set())
    assert cite_orcl.claim_support != "company_catalyst_supported"

    ev_amd = ResearchEvidence(kind="report", text="AMD unveils MI400 accelerator", source="Reuters", source_url=url_amd)
    m_avgo_amd = _make_mainline("M1", "算力芯片", "AVGO", "AVGO:博通, AMD:超威半导体", source_url=url_amd, evidence=[ev_amd])
    cite_amd = _evaluate_mainline_citation(m_avgo_amd, src_idx, set())
    assert cite_amd.claim_support == "company_catalyst_supported"
    assert cite_amd.matched_symbol == "AMD"

    audited_evs = _audit_evidence_items(m_avgo_amd, src_idx, set())
    assert len(audited_evs) == 1
    assert audited_evs[0].claim_support == "company_catalyst_supported"
    assert audited_evs[0].matched_symbol == "AMD"


def test_sync_directional_ruler_text_strips_mismatched_poc_suffix_and_preserves_matched() -> None:
    prof = SimpleNamespace(poc_90d=208.38, bbi=195.00, avwap_low60=192.50)

    # Replacing 208.38 -> 269.06 when poc_90d=208.38 MUST strip fake "POC" / "90日POC" tag.
    txt = "放量突破 $208.38 POC 加仓，破 $208.38 90日POC 进攻，防守 $195.00 BBI。"
    synced = sync_directional_ruler_text(txt, 208.38, 195.00, 269.06, 195.00, quant_profile=prof)
    assert "$269.06" in synced
    assert "$269.06 POC" not in synced
    assert "$269.06 90日POC" not in synced
    assert "POC" not in synced
    assert "防守 $195.00 BBI" in synced

    # When new flip matches quant_profile.bbi within 0.35%, keep BBI tag.
    txt2 = "跌破 $190.00 BBI 减仓"
    synced_match = sync_directional_ruler_text(txt2, None, 190.00, None, 195.20, quant_profile=prof)
    assert synced_match == "跌破 $195.20 BBI 减仓"

    # When quant_profile is None, strip mismatched suffix on price replacement.
    synced_none = sync_directional_ruler_text("突破 $208.38 筹码峰确认", 208.38, None, 269.06, None)
    assert synced_none == "突破 $269.06确认"


def test_setup_entry_zone_below_bbi_and_top_anchor_breakout_sync() -> None:
    # 1) LMT price ($610.34) slightly below BBI ($612.57, within 0.5%) -> "企稳承接", NOT "回踩承接".
    prof_below = SymbolQuantProfile(
        sym="LMT",
        bbi=612.57,
        above_bbi=False,
        avwap_low60=598.00,
    )
    ez_below, plan_below = _build_setup_action_plan(
        sym="LMT",
        spec_category="equity_defense",
        price=610.34,
        stop=588.00,
        target=665.00,
        category="hedge",
        tier="B",
        quant_profile=prof_below,
        suggested_pct=4.0,
        net_rr=2.1,
    )
    assert ez_below.startswith("企稳承接 ")
    assert "回踩承接" not in ez_below
    assert "企稳承接" in plan_below

    # 2) Price above BBI ($616.00 > $612.57) still uses "回踩承接".
    prof_above = SymbolQuantProfile(
        sym="LMT",
        bbi=612.57,
        above_bbi=True,
        avwap_low60=598.00,
    )
    ez_above, _ = _build_setup_action_plan(
        sym="LMT",
        spec_category="equity_defense",
        price=616.00,
        stop=588.00,
        target=665.00,
        category="hedge",
        tier="B",
        quant_profile=prof_above,
        suggested_pct=4.0,
        net_rr=1.8,
    )
    assert ez_above.startswith("回踩承接 ")

    # 3) M1-M3 anchor with "忌追高" near accel breakout appends right-side breakout sync clause.
    prof_hot = SymbolQuantProfile(
        sym="MU",
        bbi=245.00,
        above_bbi=True,
        fly_overheat=True,
    )
    ez_hot, plan_hot = _build_setup_action_plan(
        sym="MU",
        spec_category="equity_storage",
        price=264.50,
        stop=240.00,
        target=305.00,
        category="leader",
        tier="B",
        quant_profile=prof_hot,
        suggested_pct=6.0,
        net_rr=1.6,
        mainline_accel=269.06,
        ref_price=265.00,
    )
    assert ez_hot.startswith("忌追高")
    assert "（若常规盘量比≥1.2x放量站稳 $269.06 可右侧小仓跟进）" in plan_hot


def test_reused_synthesis_micro_refreshes_anchor_status_live_change() -> None:
    now_utc = datetime(2026, 12, 14, 13, 0, tzinfo=timezone.utc)
    ts_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    bundle = _make_test_bundle(now_utc)
    rot = SessionRotation(
        session="PRE_MARKET",
        sampled_utc=ts_iso,
        benchmark=SessionPrint(sym="SPY", change=0.6, trade_utc=ts_iso, price=605.0),
        themes=[
            SessionTheme(
                name="芯片设计与计算",
                change=2.1,
                excess=1.5,
                outperformers=2,
                members=[
                    SessionPrint(sym="AVGO", change=3.45, trade_utc=ts_iso, price=248.28),
                    SessionPrint(sym="NVDA", change=1.80, trade_utc=ts_iso, price=147.61),
                ],
            )
        ],
        universe=19,
    )
    bundle.market.live = bundle.market.live.model_copy(
        update={"marketSession": "PRE_MARKET", "session_rotation": rot}
    )
    gov = evaluate_governance_window(now_utc, has_prev_state=False)
    prev_state = draft_to_state_response(build_deterministic_draft(bundle, None, gov), bundle, gov)
    mls = list(prev_state.mainlines)
    mls[0] = mls[0].model_copy(
        update={
            "anchor_sym": "AVGO",
            "status": "博通盘前 +0.40% 延续强势 · AVGO +0.40%",
        }
    )
    prev_state = prev_state.model_copy(update={"mainlines": mls})

    out = _build_reused_synthesis_output(
        bundle,
        prev_state,
        gov,
        gate_record={"portfolio_pct": 40, "setup_hints": {}},
        fallback_engine="gemini",
        fallback_model="gemini-3-flash-preview",
    )
    refreshed_status = out.draft_state.mainlines[0].status
    assert "+3.45%" in refreshed_status
    assert "+0.40%" not in refreshed_status


def test_api_state_etag_returns_304_not_modified(tmp_path: Path, monkeypatch: object) -> None:
    import src.server as server_mod

    now_utc = datetime(2026, 12, 14, 13, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)
    gov = evaluate_governance_window(now_utc, has_prev_state=False)
    sample_state = draft_to_state_response(build_deterministic_draft(bundle, None, gov), bundle, gov)

    state_file = tmp_path / "state.json"
    state_file.write_text(sample_state.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(server_mod, "_state_file_path", lambda: state_file)  # type: ignore[attr-defined]
    server_mod._HOT_CACHE.clear()

    client = TestClient(server_mod.app)
    r1 = client.get("/api/state")
    assert r1.status_code == 200
    etag = r1.headers.get("etag") or ""
    assert etag.startswith('W/"state-')

    r2 = client.get("/api/state", headers={"If-None-Match": etag})
    assert r2.status_code == 304
    assert r2.headers.get("etag") == etag
    assert r2.content == b""


def test_frontend_etag_ui_and_deploy_ci_fail_closed_hardening() -> None:
    html = (REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert "etagCache" in html
    assert '"If-None-Match"' in html
    assert "notModified: true" in html
    assert "r.data.serverSyncedAt === STORE.state.serverSyncedAt" in html
    assert "scheduleSaveCache" in html
    assert "captureOpenDetails" in html
    assert "restoreOpenDetails" in html
    assert "https://stock-scout-desk.pirateradio9017.workers.dev/?market=US" in html
    assert "view=scout" in html
    assert "深诊 ↗" in html
    assert "筛选台 ↗" in html

    svc = (REPO_ROOT / "deploy" / "stock-trading-desk.service").read_text(encoding="utf-8")
    assert "Environment=MALLOC_ARENA_MAX=2" in svc
    assert "Environment=OMP_NUM_THREADS=1" in svc
    assert "Environment=OPENBLAS_NUM_THREADS=1" in svc
    assert "MemoryHigh=360M" in svc
    assert "MemoryMax=460M" in svc

    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "fetch-depth: 0" in ci
    assert "github.event.before" in ci
    assert "git diff --name-only HEAD~1 HEAD" not in ci
    assert "Missing required VPS deploy secrets; refusing silent exit-0 skip." in ci
    assert "skipping VPS auto-deploy" not in ci
    assert "skipping Cloudflare Worker auto-deploy" not in ci
