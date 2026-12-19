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
from src.research import (
    _clamp_mainlines_tactical_rulers,
    _reconcile_mainline_actions_with_setups,
    _reconcile_stance_clause_with_allocations,
)
from src.research.analyst import (
    _build_reused_synthesis_output,
    build_deterministic_draft,
    draft_to_state_response,
    find_primary_matched_company,
)
from src.research.auditor import _audit_evidence_items, _build_current_source_index, _evaluate_mainline_citation
from src.research.quant_signals import (
    SymbolQuantProfile,
    strip_mismatched_indicator_price_tags,
    sync_directional_ruler_text,
)
from src.research.setups import _build_setup_action_plan, _infer_mainline_for_symbol, _setup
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
    assert by_id["M4"].action.startswith("参考配比4%，")
    assert "已配" not in by_id["M4"].action
    assert not by_id["M4"].action.startswith("0%观察")
    assert by_id["M1"].action == "10%底仓跟踪"

    from src.research.analyst import sanitize_assumed_holding_phrasing
    cleaned_alloc = sanitize_assumed_holding_phrasing("已配1%底仓跟踪，突破806.34后验证加仓条件；已配置 4% 防御")
    assert "已配" not in cleaned_alloc
    assert "参考配比 1%" in cleaned_alloc and "参考配比 4%" in cleaned_alloc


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


def test_reused_synthesis_after_hours_preserves_regular_pct_and_updates_only_ah_clause() -> None:
    """Regression: AFTER_HOURS 0-token reuse must NOT overwrite regular-session % in m.status with ahChg."""
    now_utc = datetime(2026, 12, 19, 0, 30, tzinfo=timezone.utc)  # 2026-12-18 19:30 ET (AFTER_HOURS)
    bundle = _make_test_bundle(now_utc)
    # Attach live quotes with distinct regular chg vs after-hours ahChg
    updated_quotes = []
    ah_overrides = {
        "PANW": (487.45, 4.61, 491.55, 0.84),
        "CRWD": (255.14, 5.82, 257.49, 0.92),
        "FTNT": (189.82, 5.76, 191.60, 0.94),
        "ZS": (284.45, 5.78, 286.93, 0.87),
        "ARQQ": (21.18, 25.55, 20.90, -1.32),
        "RGTI": (14.50, 17.42, 14.82, 2.19),
        "AVGO": (391.05, 3.20, 391.68, 0.16),
        "ASML": (1020.0, 2.74, 1022.55, 0.25),
        "MU": (110.0, -6.21, 110.40, 0.36),
    }
    seen_syms: set[str] = set()
    for q in bundle.market.live.quotes:
        if q.sym in ah_overrides:
            px, reg_c, ah_p, ah_c = ah_overrides[q.sym]
            updated_quotes.append(
                q.model_copy(
                    update={
                        "price": px,
                        "chg": reg_c,
                        "ahPrice": ah_p,
                        "ahChg": ah_c,
                        "ahSession": "AFTER_HOURS",
                    }
                )
            )
            seen_syms.add(q.sym)
        else:
            updated_quotes.append(q)
    for sym, (px, reg_c, ah_p, ah_c) in ah_overrides.items():
        if sym not in seen_syms:
            base_q = bundle.market.live.quotes[0]
            updated_quotes.append(
                base_q.model_copy(
                    update={
                        "sym": sym,
                        "name": sym,
                        "price": px,
                        "chg": reg_c,
                        "ahPrice": ah_p,
                        "ahChg": ah_c,
                        "ahSession": "AFTER_HOURS",
                    }
                )
            )
    bundle.market.live = bundle.market.live.model_copy(
        update={"marketSession": "AFTER_HOURS", "quotes": updated_quotes, "count": len(updated_quotes)}
    )
    bundle.market._quote_index = {q.sym: q for q in updated_quotes}

    gov = evaluate_governance_window(now_utc, has_prev_state=True)
    prev_state = draft_to_state_response(build_deterministic_draft(bundle, None, gov), bundle, gov)
    mls = list(prev_state.mainlines)
    # Case A (M4): pure regular-session summary in AFTER_HOURS -> must stay untouched
    mls[0] = mls[0].model_copy(
        update={
            "anchor_sym": "PANW",
            "stocks": "PANW:平台整合主攻锚, FTNT:防火墙放量腿, ZS:零信任弹性腿, CRWD:端点安全强腿",
            "status": "[First_seen: 2026-12-16 | Score: 64] 安全板块FTNT+5.76%量比3.02x、ZS+5.78%、S+6.08%、CRWD+5.82%、PANW+4.61%齐飞，6成员全跑赢。",
        }
    )
    # Case B (M1): mixed regular + after-hours clause -> keep regular +25.55%, refresh only 盘后 clause
    mls[1] = mls[1].model_copy(
        update={
            "anchor_sym": "ARQQ",
            "stocks": "ARQQ:量子安全主攻锚, RGTI:超导量子弹性腿",
            "status": "[First_seen: 2026-12-18 | Score: 74] 常规盘量子5成员全跑赢标普，ARQQ+25.55%单日超额+13.98pp，盘后ARQQ -0.50%、RGTI盘后+0.80%延续。",
        }
    )
    # Case B2 (M2): peer ticker has suffix "AVGO盘后..." followed by regular-session "ASML+2.74%" -> must NOT leak to ASML/MU
    mls[2] = mls[2].model_copy(
        update={
            "anchor_sym": "AVGO",
            "stocks": "AVGO:博通, ASML:阿斯麦, MU:美光",
            "status": "[First_seen: 2026-12-09 | Score: 72] AVGO盘后391.68(+0.16%)量比2.83x放飞过热、ASML+2.74%欧股+1.82%，MU-6.21%存储兑现。",
        }
    )
    prev_state = prev_state.model_copy(update={"mainlines": mls})

    out = _build_reused_synthesis_output(
        bundle,
        prev_state,
        gov,
        gate_record={"portfolio_pct": 40, "setup_hints": {}},
        fallback_engine="deepseek",
        fallback_model="deepseek-flash",
    )
    m4_status = out.draft_state.mainlines[0].status
    assert "FTNT+5.76%" in m4_status
    assert "ZS+5.78%" in m4_status
    assert "CRWD+5.82%" in m4_status
    assert "PANW+4.61%" in m4_status
    assert "+0.92%" not in m4_status and "+0.84%" not in m4_status

    m1_status = out.draft_state.mainlines[1].status
    assert "ARQQ+25.55%" in m1_status
    assert "盘后ARQQ -1.32%" in m1_status
    assert "RGTI盘后+2.19%" in m1_status
    assert "-0.50%" not in m1_status and "+0.80%" not in m1_status

    m2_status = out.draft_state.mainlines[2].status
    assert "ASML+2.74%" in m2_status
    assert "MU-6.21%" in m2_status
    assert "ASML+0.25%" not in m2_status and "MU+0.36%" not in m2_status

    # Case C: PRE_MARKET mixed yesterday-close + pre-market clause -> only refresh pre-market part
    pre_quotes = [
        q.model_copy(update={"ahChg": -0.45, "ahSession": "PRE_MARKET"}) if q.sym == "PANW" else q
        for q in bundle.market.live.quotes
    ]
    bundle.market.live = bundle.market.live.model_copy(
        update={"marketSession": "PRE_MARKET", "quotes": pre_quotes, "session_rotation": None}
    )
    bundle.market._quote_index = {q.sym: q for q in pre_quotes}
    pre_mls = list(prev_state.mainlines)
    pre_mls[0] = pre_mls[0].model_copy(
        update={
            "anchor_sym": "PANW",
            "stocks": "PANW:平台整合主攻锚, CRWD:端点安全强腿",
            "status": "昨收PANW+4.61%、CRWD+5.82%，盘前PANW +0.10%小幅回吐",
        }
    )
    pre_prev = prev_state.model_copy(update={"mainlines": pre_mls})
    pre_out = _build_reused_synthesis_output(
        bundle,
        pre_prev,
        gov,
        gate_record={"portfolio_pct": 40, "setup_hints": {}},
        fallback_engine="deepseek",
        fallback_model="deepseek-flash",
    )
    pre_status = pre_out.draft_state.mainlines[0].status
    assert "昨收PANW+4.61%" in pre_status
    assert "盘前PANW -0.45%" in pre_status
    assert "+0.10%" not in pre_status

    # Case D: INTRADAY preserves explicit 盘前 clause while refreshing regular-session move after comma
    intra_quotes = [
        q.model_copy(update={"chg": 3.12}) if q.sym == "PANW" else q
        for q in bundle.market.live.quotes
    ]
    bundle.market.live = bundle.market.live.model_copy(
        update={"marketSession": "INTRADAY", "quotes": intra_quotes, "session_rotation": None}
    )
    bundle.market._quote_index = {q.sym: q for q in intra_quotes}
    intra_mls = list(prev_state.mainlines)
    intra_mls[0] = intra_mls[0].model_copy(
        update={
            "anchor_sym": "PANW",
            "stocks": "PANW:平台整合主攻锚, CRWD:端点安全强腿",
            "status": "周涨15.5%领跑，PANW盘前+0.50%，盘中PANW+1.00%走强",
        }
    )
    intra_prev = prev_state.model_copy(update={"mainlines": intra_mls})
    intra_out = _build_reused_synthesis_output(
        bundle,
        intra_prev,
        gov,
        gate_record={"portfolio_pct": 40, "setup_hints": {}},
        fallback_engine="deepseek",
        fallback_model="deepseek-flash",
    )
    intra_status = intra_out.draft_state.mainlines[0].status
    assert "PANW盘前+0.50%" in intra_status
    assert "盘中PANW+3.12%" in intra_status
    assert "+1.00%" not in intra_status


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


def test_reconcile_stance_bucket_alloc_conflict_rebuilds_all_independent_ledger() -> None:
    def _indep_setup(sym: str, pct: float) -> ResearchSetup:
        return ResearchSetup(
            symbol=sym,
            name=sym,
            mainline="INDEPENDENT",
            mainline_title="独立相对强弱/防御标的（非M1–M5主线归属）",
            category="hedge",
            category_label="防御对冲",
            summary=f"{sym} 测试仓位",
            valuation=SetupValuation(note="test"),
            source_url=f"https://finance.yahoo.com/quote/{sym}/history/",
            evidence_status="available",
            scenario_note="基于测试锚点测算。",
            position_pct=pct,
        )

    setups = [_indep_setup("LMT", 4.0), _indep_setup("TLT", 3.0), _indep_setup("META", 1.0)]
    mainlines = [
        _make_mainline("M1", "AI定制芯片", "AVGO", "AVGO:博通").model_copy(update={"accel": 357.51, "flip": 310.0}),
        _make_mainline("M3", "光模块与光互联", "COHR", "COHR:相干").model_copy(update={"accel": 269.06, "flip": 235.0}),
    ]
    stale_stance = (
        "当前配置 8%（LMT 4% + TLT 3% + META 1% · M4(4%)/独立(4%)）"
        "· 主线进攻盯盘（M1 AVGO 破$357.51/守$310.00 / M3 COHR 破$269.06/守$235.00）"
    )
    reconciled, overwritten = _reconcile_stance_clause_with_allocations(
        stale_stance,
        setups,
        mainlines=mainlines,
    )
    assert overwritten is True
    assert "· 独立(8%)" in reconciled
    assert "M4(4%)" not in reconciled
    assert "独立(4%)" not in reconciled
    assert reconciled.startswith("当前配置 8%（LMT 4% + TLT 3% + META 1% · 独立(8%)）")

    # Non-parenthesized watch text ("M1-M3 0%持仓观察") with accurate 独立(8%) must NOT false-trigger conflict.
    aligned_stance = (
        "当前配置 8%（LMT 4% + TLT 3% + META 1% · 独立(8%)）· M1-M3 0%持仓观察"
        "· 主线进攻盯盘（M1 AVGO 破$357.51/守$310.00 / M3 COHR 破$269.06/守$235.00）"
    )
    kept, kept_overwritten = _reconcile_stance_clause_with_allocations(
        aligned_stance,
        setups,
        mainlines=mainlines,
    )
    assert kept_overwritten is False
    assert "· 独立(8%)" in kept


def test_strip_mismatched_poc_when_ruler_unchanged_and_in_setup_catalyst(monkeypatch: object) -> None:
    import src.research as research_mod
    import src.research.setups as setups_mod
    from src.config import SymbolSpec
    from src.ingestion.market_data import SymbolSeries
    from src.models.schemas import QuoteItem

    now_utc = datetime(2026, 11, 25, 18, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)

    # 1) Mainline ruler unchanged (old_a == new_a == 269.06) + mismatched poc_90d=208.38 -> strip fake POC,
    #    while AVGO with matched poc_90d=357.51 keeps "$357.51 POC" verbatim.
    cohr_prof = SymbolQuantProfile(sym="COHR", bbi=235.0, above_bbi=True, poc_90d=208.38, avwap_low60=228.0)
    avgo_prof = SymbolQuantProfile(sym="AVGO", bbi=320.0, above_bbi=True, poc_90d=357.51, avwap_low60=315.0)
    prof_by_sym = {"COHR": cohr_prof, "AVGO": avgo_prof}

    assert strip_mismatched_indicator_price_tags("站上$269.06 POC确认", cohr_prof) == "站上$269.06确认"
    assert strip_mismatched_indicator_price_tags("站上$357.51 POC", avgo_prof) == "站上$357.51 POC"
    assert sync_directional_ruler_text("站上$269.06 POC确认", 269.06, 235.0, 269.06, 235.0, quant_profile=cohr_prof) == "站上$269.06确认"
    assert sync_directional_ruler_text("站上$357.51 POC", 357.51, 320.0, 357.51, 320.0, quant_profile=avgo_prof) == "站上$357.51 POC"

    fake_market = SimpleNamespace(
        series_map={"COHR": SimpleNamespace(spec=SimpleNamespace(sym="COHR")), "AVGO": SimpleNamespace(spec=SimpleNamespace(sym="AVGO"))},
        fetched_at_utc=now_utc,
        get_quote=lambda sym: SimpleNamespace(price={"COHR": 255.0, "AVGO": 345.0}.get(sym), r5=2.0),
    )
    monkeypatch.setattr(  # type: ignore[attr-defined]
        research_mod,
        "compute_symbol_quant_profile",
        lambda ser, **kw: prof_by_sym[ser.spec.sym],
    )
    monkeypatch.setattr(  # type: ignore[attr-defined]
        research_mod,
        "resolve_tactical_ruler",
        lambda px, a, f, **kw: (a, f, False),
    )

    m3_cohr = _make_mainline("M3", "光模块与光互联", "COHR", "COHR:相干").model_copy(
        update={
            "accel": 269.06,
            "flip": 235.0,
            "watch_points": "站上$269.06 POC确认右侧进攻，防守$235.00 BBI",
            "plain": "光互联核心标尺：站上$269.06 POC确认趋势延续。",
            "summary": "站上$269.06 POC确认加仓窗口",
            "reasoning": MainlineReasoning(
                hypothesis="光模块景气上行",
                confirmation="站上$269.06 POC确认",
                invalidation="跌破$235.00 BBI",
                uncertainty="关税扰动",
                evidence=[],
            ),
        }
    )
    m1_avgo = _make_mainline("M1", "AI定制芯片", "AVGO", "AVGO:博通").model_copy(
        update={
            "accel": 357.51,
            "flip": 320.0,
            "watch_points": "站上$357.51 POC放量确认，防守$320.00 BBI",
        }
    )
    clamped = {m.id: m for m in _clamp_mainlines_tactical_rulers([m3_cohr, m1_avgo], fake_market)}
    assert "站上$269.06确认" in clamped["M3"].watch_points
    assert "$269.06 POC" not in clamped["M3"].watch_points
    assert "防守$235.00 BBI" in clamped["M3"].watch_points
    assert "站上$269.06确认" in clamped["M3"].plain
    assert "站上$269.06确认" in clamped["M3"].summary
    assert clamped["M3"].reasoning is not None
    assert clamped["M3"].reasoning.confirmation == "站上$269.06确认"
    assert "站上$357.51 POC" in clamped["M1"].watch_points

    # 2) Setup catalyst_note end-to-end through _setup: strips COHR fake POC, preserves AVGO true POC.
    avgo_series = bundle.market.series_map["AVGO"]
    assert avgo_series.quote is not None
    cohr_series = SymbolSeries(
        spec=SymbolSpec(sym="COHR", name="相干公司", category="equity_optical", region="US"),
        dates=list(avgo_series.dates),
        closes=[255.0] * len(avgo_series.closes),
        opens=[254.0] * len(avgo_series.closes),
        highs=[257.0] * len(avgo_series.closes),
        lows=[252.0] * len(avgo_series.closes),
        volumes=[1_000_000.0] * len(avgo_series.closes),
        quote=QuoteItem(
            sym="COHR",
            name="相干公司",
            price=255.0,
            chg=1.2,
            r5=2.5,
            r20=8.0,
            source="yahoo_v8",
            tsUtc=avgo_series.quote.tsUtc,
        ),
        high_52w=275.0,
    )
    monkeypatch.setattr(  # type: ignore[attr-defined]
        setups_mod,
        "compute_symbol_quant_profile",
        lambda ser, **kw: prof_by_sym.get(ser.spec.sym, avgo_prof),
    )

    cohr_setup = _setup(
        cohr_series,
        "M3",
        bundle.market,
        mainline_title="M3 光模块与光互联",
        llm_hint={"catalyst_thesis": "光模块景气延续，站上$269.06 POC确认右侧突破。"},
    )
    assert "站上$269.06确认" in cohr_setup.catalyst_note
    assert "$269.06 POC" not in cohr_setup.catalyst_note

    avgo_setup = _setup(
        avgo_series,
        "M1",
        bundle.market,
        mainline_title="M1 AI定制芯片",
        llm_hint={"catalyst_thesis": "AI ASIC 订单上修，站上$357.51 POC。"},
    )
    assert "站上$357.51 POC" in avgo_setup.catalyst_note
