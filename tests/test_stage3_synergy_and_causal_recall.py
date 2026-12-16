from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from src.config import (
    EXTRA_SYMBOL_NAMES,
    SYMBOL_NAME_MAP,
    SymbolSpec,
    reset_build_sha_cache,
    resolve_build_sha,
)
from src.ingestion.market_data import SymbolSeries
from src.ingestion.news_aggregator import RawWireItem
from src.ingestion.primary_sources import SecFilingSignal
from src.models.schemas import (
    CandidateItem,
    MainlineItem,
    MainlineReasoning,
    ResearchEvidence,
)
from src.research import _merge_setup_hints_preserving_bridge_guard
from src.research.analyst import (
    _collect_briefing_urls,
    _reconcile_draft_source_urls,
    find_primary_matched_company,
)
from src.research.auditor import audit_and_repair_state
from src.research.setups import _compute_scenario_levels
from src.server import _resolve_build_sha, reset_server_caches


def test_ssot_resolve_build_sha_and_amt_bip_cn_names(tmp_path: Path, monkeypatch) -> None:
    assert EXTRA_SYMBOL_NAMES["AMT"] == "美国电塔"
    assert EXTRA_SYMBOL_NAMES["BIP"] == "布鲁克菲尔德基建"
    assert SYMBOL_NAME_MAP["AMT"] == "美国电塔"
    assert SYMBOL_NAME_MAP["BIP"] == "布鲁克菲尔德基建"

    # 1) .release_commit takes highest precedence over DESK_BUILD_SHA
    rel = tmp_path / ".release_commit"
    rel.write_text("abcdef1234567890deadbeef\n", encoding="utf-8")
    monkeypatch.setenv("DESK_BUILD_SHA", "999999999999")
    assert resolve_build_sha(tmp_path, use_cache=False) == "abcdef1234567890"

    # 2) Fallback to DESK_BUILD_SHA when .release_commit absent
    rel.unlink()
    assert resolve_build_sha(tmp_path, use_cache=False) == "999999999999"

    # 3) Repo SSOT resolves real git SHA (never "local") and matches server._resolve_build_sha()
    monkeypatch.delenv("DESK_BUILD_SHA", raising=False)
    reset_build_sha_cache()
    reset_server_caches()
    repo_sha = resolve_build_sha()
    assert repo_sha and repo_sha != "local"
    assert _resolve_build_sha() == repo_sha


def test_merged_hints_locks_external_bridge_observation_only_while_protecting_native_pool() -> None:
    ml = MainlineItem(
        id="M1",
        title="AI 算力链",
        score=85,
        delta=2,
        action="核心配置",
        action_tone="sage",
        status="强势",
        chain="需求 | 扩产 | 兑现",
        plain="算力主线强势",
        summary="算力主线强势",
        watch_points="盯紧 AVGO",
        anchor_sym="AVGO",
        stocks="AVGO:博通, NVDA:英伟达",
        source_url="https://finance.yahoo.com/quote/AVGO",
        accel=248.0,
        flip=220.0,
        spark=[100.0] * 11,
        first_seen="2026-12-16",
    )
    cand = CandidateItem(
        id="C1",
        name="电力基建",
        tier="watch",
        tier_label="观察候补",
        tone="ochre",
        linked_to="M1",
        score=70,
        r5=2.1,
        r20=5.4,
        stocks="GEV:GE Vernova, VST:Vistra 电力",
        plain="AI 数据中心电力需求扩张",
        rule="放量突破前高纳入主线",
        first_seen="2026-12-16",
        history_log="2026-12-16 纳入",
    )
    scout_bridge_items = [
        {"symbol": "AVGO", "role_label": "筛选台·龙头", "forward_pe": 28.4, "alloc_pct": 0.0, "observation_only": True},
        {"symbol": "GEV", "role_label": "筛选台·电力", "quality_grade": "A", "alloc_pct": 0.0, "observation_only": True},
        {"symbol": "AMT", "role_label": "筛选台·桥接", "forward_pe": 21.0, "alloc_pct": 0.0, "observation_only": True},
    ]
    # Suppose LLM synthesis hints also mention external bridge stock AMT with non-zero alloc_pct and omit observation_only
    synthesis_hints = {
        "AVGO": {"role_label": "主线核心", "alloc_pct": 12.0},
        "AMT": {"role_label": "外部进攻", "alloc_pct": 8.0},
    }

    merged = _merge_setup_hints_preserving_bridge_guard(
        scout_bridge_items=scout_bridge_items,
        synthesis_hints=synthesis_hints,
        mainlines=[ml],
        candidates=[cand],
    )
    # Native mainline symbol AVGO keeps valuation enrichment and is NOT observation_only
    assert merged["AVGO"]["observation_only"] is False
    assert merged["AVGO"]["alloc_pct"] == 12.0
    assert merged["AVGO"]["forward_pe"] == 28.4
    # Native candidate symbol GEV is protected from bridge observation_only lock
    assert merged["GEV"]["observation_only"] is False
    assert "alloc_pct" not in merged["GEV"]
    assert merged["GEV"]["quality_grade"] == "A"
    # External bridge stock AMT MUST stay observation_only=True & alloc_pct=0.0 despite synthesis override attempt
    assert merged["AMT"]["observation_only"] is True
    assert merged["AMT"]["alloc_pct"] == 0.0


def test_high_vol_structural_stop_threshold_048_aligns_avgo_avwap60() -> None:
    # Price=235, ATR=12.0 (atr_pct=0.0511 in [0.048, 0.06)), AVWAP60=220.5 (1.21x ATR below price)
    # With threshold >=0.048 (1.15x ATR), max_tight_stop = 235 - 1.15*12 = 221.2 >= 220.5 -> AVWAP60 is adopted!
    closes = [210.0 + i * 0.5 for i in range(40)] + [
        222.0, 224.0, 226.0, 228.0, 230.0, 233.0, 238.0, 241.0, 244.0, 246.0,
        245.0, 242.0, 240.0, 237.0, 234.0, 231.0, 229.0, 232.0, 236.0, 235.0,
    ]
    dates = [f"2026-10-{(i % 28) + 1:02d}" for i in range(len(closes))]
    series = SymbolSeries(
        spec=SymbolSpec("AVGO", "博通", "equity_ai", "US"),
        dates=dates,
        closes=closes,
        high_52w=290.0,
    )
    q_prof = SimpleNamespace(
        atr14=12.0,
        ice_veto=False,
        bbi=216.0,
        avwap_low60=220.5,
        chandelier_22=215.0,
        poc_90d=255.0,
        vcp_squeeze=False,
        pocket_pivot=True,
    )
    stop, target, rr, basis, _note = _compute_scenario_levels(
        price=235.0,
        recent_closes=closes[-20:],
        series=series,
        quant_profile=q_prof,
        prelim_category="leader",
        has_quality_val_cushion=False,
    )
    assert stop == 220.5, f"Expected AVGO AVWAP60 stop 220.5 at atr_pct=5.1%, got {stop}"
    assert target is not None and target > 235.0
    assert rr is not None and rr >= 1.5
    assert "机构均线支撑" in basis


def test_causal_recall_summary_lead_and_reconcile_and_auditor_ev_promotion() -> None:
    # 1) find_primary_matched_company recalls company mentioned in chars 100..260 of industry lead (no other protagonist)
    long_lead = (
        "Global hyperscale cloud capital expenditure is accelerating sharply across North America as next-generation "
        "AI training clusters scale out Ethernet fabric. Broadcom (AVGO) custom XPU and switching backlog rose 35% YoY."
    )
    assert find_primary_matched_company(
        "AI data center networking demand surges heading into 2027",
        long_lead,
        {"AVGO", "NVDA"},
        preferred_anchor="AVGO",
    ) == "AVGO"

    # 2) _collect_briefing_urls surfaces priority symbol's SEC filing & matched wire within budget
    now_utc = datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc)
    avgo_filing = SecFilingSignal(
        sym="AVGO",
        company="Broadcom Inc.",
        cik="0001730168",
        form="8-K",
        filing_date="2026-12-16",
        accession_number="0001730168-26-000123",
        items="2.02",
        url="https://www.sec.gov/Archives/edgar/data/1730168/000173016826000123/avgo-8k.htm",
        excerpt="Broadcom reported AI revenue rose 35% YoY with strong XPU demand.",
    )
    avgo_news = RawWireItem(
        event_id="wire-avgo-1",
        title="Broadcom raises AI networking guidance on hyperscaler orders",
        summary="AVGO sees custom silicon momentum.",
        tag="芯片",
        source="Reuters",
        tier="L1_OFFICIAL",
        lang="en",
        pub_dt_utc=now_utc,
        pub_date_cn="2026-12-16 22:30 UTC+8",
        link="https://www.reuters.com/technology/broadcom-ai-orders-2026-12-16/",
        score=85,
        importance=3,
    )
    filler_news = [
        RawWireItem(
            event_id=f"wire-macro-{i}",
            title=f"Global bond yields move slightly in quiet session {i}",
            summary="Rates steady.",
            tag="宏观利率",
            source="Wire",
            tier="L2_WIRE_EN",
            lang="en",
            pub_dt_utc=now_utc - timedelta(minutes=i + 1),
            pub_date_cn="2026-12-16 22:00 UTC+8",
            link=f"https://example.com/macro/{i}",
            score=90,
            importance=2,
        )
        for i in range(15)
    ]
    mini_bundle = SimpleNamespace(
        fetched_at_utc=now_utc,
        market=SimpleNamespace(
            valuations={"AVGO": SimpleNamespace(forward_pe=28.4, source_url="https://finance.yahoo.com/quote/AVGO")},
            live=SimpleNamespace(session_rotation=None),
        ),
        primary=SimpleNamespace(sec_filings=[avgo_filing], macro_proxies=[], calendar_events=[]),
        news=SimpleNamespace(research_items=[*filler_news, avgo_news]),
    )
    brief_urls = _collect_briefing_urls(mini_bundle, priority_syms=("AVGO",))
    brief_url_set = {u for _, u in brief_urls}
    assert avgo_filing.url in brief_url_set
    assert avgo_news.link in brief_url_set
    assert len(brief_urls) <= 25

    # 3) _reconcile_draft_source_urls upgrades generic Yahoo quote URL to verified SEC filing with excerpt
    draft_ml = SimpleNamespace(
        anchor_sym="AVGO",
        stocks="AVGO:博通, NVDA:英伟达",
        title="AI算力网络",
        chain="需求 | 扩产 | 兑现",
        plain="博通AI订单大增",
        summary="博通AI营收增长35%",
        source_url="https://finance.yahoo.com/quote/AVGO",
    )
    draft = SimpleNamespace(mainlines=[draft_ml])
    repaired_cnt = _reconcile_draft_source_urls(draft, mini_bundle)  # type: ignore[arg-type]
    assert repaired_cnt == 1
    assert draft_ml.source_url == avgo_filing.url

    # 4) auditor.audit_and_repair_state promotes generic quote source_url via verified audited_ev
    from src.research.analyst import build_deterministic_draft, draft_to_state_response
    from src.research.state_machine import evaluate_governance_window
    from test_research import _make_test_bundle

    full_bundle = _make_test_bundle(now_utc)
    full_bundle.primary.sec_filings = [avgo_filing, *full_bundle.primary.sec_filings]
    dec = evaluate_governance_window(now_utc, has_prev_state=False)
    base_state = draft_to_state_response(build_deterministic_draft(full_bundle, None, dec), full_bundle, dec)
    ml_generic_with_ev = base_state.mainlines[0].model_copy(
        update={
            "anchor_sym": "AVGO",
            "stocks": "AVGO:博通, NVDA:英伟达",
            "title": "AI 定制芯片与高速交换",
            "plain": "博通 AI 营收同比增长 35%，定制芯片需求强劲。",
            "summary": "2026-12-16 8-K 显示博通 AI 营收增长 35%。",
            "source_url": "https://finance.yahoo.com/quote/AVGO",
            "reasoning": MainlineReasoning(
                evidence=[
                    ResearchEvidence(
                        kind="filing",
                        text="Broadcom 8-K: AI revenue rose 35% YoY",
                        source="SEC EDGAR",
                        as_of="2026-12-16",
                        source_url=avgo_filing.url,
                    )
                ]
            ),
        }
    )
    test_state = base_state.model_copy(update={"mainlines": [ml_generic_with_ev, *base_state.mainlines[1:]]})
    repaired_state, _ = audit_and_repair_state(test_state, full_bundle)
    m0 = repaired_state.mainlines[0]
    assert m0.source_url == avgo_filing.url
    assert m0.citation_audit is not None
    assert m0.citation_audit.claim_support == "company_catalyst_supported"
    assert m0.citation_audit.matched_symbol == "AVGO"


def test_frontend_stage3_buy_band_exec_pill_ext_risk_and_mini_ruler() -> None:
    html = (Path(__file__).resolve().parent.parent / "frontend" / "index.html").read_text(encoding="utf-8")
    assert "ladder-buy-band" in html
    assert "setup-exec-pill" in html
    assert "extended_price_risk_preview" in html
    assert "setup-ext-risk-banner" in html
    assert "ml-mini-ruler" in html
    assert "data-ml-ruler-sym" in html
    assert "INITIAL_FOCUS_SYM" in html
