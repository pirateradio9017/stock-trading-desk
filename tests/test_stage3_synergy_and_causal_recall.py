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
from src.research import (
    _merge_setup_hints_preserving_bridge_guard,
    _normalize_mainlines_rank_order,
    should_reuse_prev_llm_synthesis,
)
from src.research.analyst import (
    _build_reused_synthesis_output,
    _collect_briefing_urls,
    _llm_heartbeat_minutes,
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


def _make_rank_ml(mid: str, anchor: str, score: int) -> MainlineItem:
    return MainlineItem(
        id=mid,
        title=f"主线-{anchor}",
        action="核心观察",
        action_tone="sage" if score >= 60 else "terra",
        first_seen="2026-12-16",
        score=score,
        status=f"{anchor} 实时跟踪",
        chain="催化 | 资金 | 印证 | 价位",
        stocks=f"{anchor}:{anchor}龙头, SPY:标普",
        anchor_sym=anchor,
        accel=110.0,
        flip=90.0,
        ruler_status="anchored",
        spark=[100.0] * 11,
        plain=f"{anchor} 主线观察",
        summary=f"{anchor} 主线摘要",
        watch_points=f"盯紧 {anchor}",
        source_url="https://finance.yahoo.com/quote/" + anchor,
    )


def _make_rank_cand(cid: str, linked_to: str) -> CandidateItem:
    return CandidateItem(
        id=cid,
        tier="watch",
        tier_label="强化跟踪",
        tone="ochre",
        name=f"候补-{cid}",
        linked_to=linked_to,
        stocks="GEV:GE Vernova, VST:Vistra",
        r5=1.5,
        r20=4.2,
        plain="候补观察",
        rule="放量突破前高升级",
        first_seen="2026-12-16",
        history_log="2026-12-16 纳入",
    )


def test_mainline_rank_order_hysteresis_and_candidate_linked_to_sync() -> None:
    # (1) Lock window: M1=68(AVGO)/M2=90(MU)/M3=74(COHR)/M4=24(GDX)/M5=30(ORCL)
    #     must hysteresis-bubble into M1=90(MU)/M2=74(COHR)/M3=68(AVGO)/M4=30(ORCL)/M5=24(GDX)
    #     and atomically remap candidates.linked_to without chained overwrite.
    inverted_mls = [
        _make_rank_ml("M1", "AVGO", 68),
        _make_rank_ml("M2", "MU", 90),
        _make_rank_ml("M3", "COHR", 74),
        _make_rank_ml("M4", "GDX", 24),
        _make_rank_ml("M5", "ORCL", 30),
    ]
    cands = [
        _make_rank_cand("C1", "M1"),
        _make_rank_cand("C2", "M2 潜在替代"),
        _make_rank_cand("C3", "M1/M2"),
        _make_rank_cand("C4", "M3"),
        _make_rank_cand("C5", "M4"),
        _make_rank_cand("C6", "M5"),
    ]
    out_mls, out_cands = _normalize_mainlines_rank_order(
        inverted_mls,
        cands,
        allow_structural_rebalance=False,
        hysteresis_margin=5,
    )
    assert [(m.id, m.anchor_sym, m.score) for m in out_mls] == [
        ("M1", "MU", 90),
        ("M2", "COHR", 74),
        ("M3", "AVGO", 68),
        ("M4", "ORCL", 30),
        ("M5", "GDX", 24),
    ]
    assert [c.linked_to for c in out_cands] == [
        "M3",
        "M1 潜在替代",
        "M3/M1",
        "M2",
        "M5",
        "M4",
    ]

    # (2) Lock window: <5pt spread (72 vs 74) MUST NOT jitter
    close_mls = [
        _make_rank_ml("M1", "AVGO", 72),
        _make_rank_ml("M2", "MU", 74),
        _make_rank_ml("M3", "COHR", 71),
        _make_rank_ml("M4", "ORCL", 70),
        _make_rank_ml("M5", "GDX", 69),
    ]
    kept_mls, kept_cands = _normalize_mainlines_rank_order(
        close_mls,
        cands[:2],
        allow_structural_rebalance=False,
        hysteresis_margin=5,
    )
    assert [(m.id, m.anchor_sym, m.score) for m in kept_mls] == [
        ("M1", "AVGO", 72),
        ("M2", "MU", 74),
        ("M3", "COHR", 71),
        ("M4", "ORCL", 70),
        ("M5", "GDX", 69),
    ]
    assert [c.linked_to for c in kept_cands] == ["M1", "M2 潜在替代"]

    # (3) Rebalance window: strictly descending by score
    rebal_mls, _ = _normalize_mainlines_rank_order(
        close_mls,
        cands[:2],
        allow_structural_rebalance=True,
    )
    assert [(m.id, m.anchor_sym, m.score) for m in rebal_mls] == [
        ("M1", "MU", 74),
        ("M2", "AVGO", 72),
        ("M3", "COHR", 71),
        ("M4", "ORCL", 70),
        ("M5", "GDX", 69),
    ]


def test_fp_cache_broken_by_score_inversion_build_sha_and_anchor_move(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import json
    from src.research.state_machine import evaluate_governance_window
    from test_llm_fingerprint_gate import (
        _make_calm_intraday_bundle,
        _seed_initial_cycle,
        _set_quote_price,
    )

    monkeypatch.delenv("DESK_LLM_HEARTBEAT_ACTIVE_MIN", raising=False)
    monkeypatch.delenv("DESK_LLM_HEARTBEAT_NIGHT_MIN", raising=False)
    assert _llm_heartbeat_minutes("INTRADAY") == 75
    assert _llm_heartbeat_minutes("PRE_MARKET") == 75
    assert _llm_heartbeat_minutes("NIGHT_SESSION") == 180
    assert _llm_heartbeat_minutes("AFTER_HOURS") == 180

    t0 = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
    _, res0, _ = _seed_initial_cycle(tmp_path, monkeypatch, t0)
    gate_path = tmp_path / "llm_synthesis_gate.json"
    gate_data = json.loads(gate_path.read_text(encoding="utf-8"))
    assert gate_data["build_sha"] == resolve_build_sha()
    assert isinstance(gate_data.get("anchor_prices"), dict) and len(gate_data["anchor_prices"]) >= 1

    t15 = t0 + timedelta(minutes=15)
    dec15 = evaluate_governance_window(t15, has_prev_state=True)
    prev_state = res0.state

    # Baseline calm 15m tick reuses fp-cache
    ok_base, reason_base = should_reuse_prev_llm_synthesis(
        _make_calm_intraday_bundle(t15),
        prev_state,
        dec15,
        gate_path=gate_path,
    )
    assert ok_base is True and reason_base.startswith("fp_cache_reuse:")

    # (a) In locked window, M1-M3 cap-induced low score must NOT infinite-bust fp-cache,
    # while un-reordered non-locked tail M4/M5 score inversion (>= 5 pts) still wakes LLM.
    inv_m12_mls = list(prev_state.mainlines)
    inv_m12_mls[0] = inv_m12_mls[0].model_copy(update={"score": 68})
    inv_m12_mls[1] = inv_m12_mls[1].model_copy(update={"score": 90})
    inverted_m12_state = prev_state.model_copy(update={"mainlines": inv_m12_mls})
    ok_inv12, reason_inv12 = should_reuse_prev_llm_synthesis(
        _make_calm_intraday_bundle(t15),
        inverted_m12_state,
        dec15,
        gate_path=gate_path,
    )
    assert ok_inv12 is True and reason_inv12.startswith("fp_cache_reuse:")

    inv_m45_mls = list(prev_state.mainlines)
    inv_m45_mls[3] = inv_m45_mls[3].model_copy(update={"score": 52})
    inv_m45_mls[4] = inv_m45_mls[4].model_copy(update={"score": 62})
    inverted_m45_state = prev_state.model_copy(update={"mainlines": inv_m45_mls})
    ok_inv, reason_inv = should_reuse_prev_llm_synthesis(
        _make_calm_intraday_bundle(t15),
        inverted_m45_state,
        dec15,
        gate_path=gate_path,
    )
    assert ok_inv is False and reason_inv == "mainline_score_inversion"

    # (b) build_sha change breaks fp-cache
    orig_gate_text = gate_path.read_text(encoding="utf-8")
    stale_gate = dict(gate_data, build_sha="deadbeef0000")
    gate_path.write_text(json.dumps(stale_gate, ensure_ascii=False), encoding="utf-8")
    ok_sha, reason_sha = should_reuse_prev_llm_synthesis(
        _make_calm_intraday_bundle(t15),
        prev_state,
        dec15,
        gate_path=gate_path,
    )
    assert ok_sha is False and reason_sha == "build_sha_changed"
    gate_path.write_text(orig_gate_text, encoding="utf-8")

    # (c) Anchor move >= 2.5% breaks fp-cache while +2.0% still reuses
    bench_syms = {"NQ=F", "ES=F", "^TNX", "^VIX", "GC=F", "CL=F", "BTC-USD"}
    target_idx, target_ml = next(
        ((i, m) for i, m in enumerate(prev_state.mainlines) if m.anchor_sym not in bench_syms),
        (0, prev_state.mainlines[0]),
    )
    sym = target_ml.anchor_sym
    base_px = float(gate_data["anchor_prices"][sym])
    # Widen tactical ruler so ruler crossing doesn't mask anchor_move check
    wide_mls = list(prev_state.mainlines)
    wide_mls[target_idx] = target_ml.model_copy(
        update={"accel": round(base_px * 1.15, 2), "flip": round(base_px * 0.85, 2)}
    )
    wide_state = prev_state.model_copy(update={"mainlines": wide_mls})

    b_20 = _make_calm_intraday_bundle(t15)
    _set_quote_price(b_20, sym, round(base_px * 1.02, 4))
    ok_20, _ = should_reuse_prev_llm_synthesis(b_20, wide_state, dec15, gate_path=gate_path)
    assert ok_20 is True

    b_26 = _make_calm_intraday_bundle(t15)
    _set_quote_price(b_26, sym, round(base_px * 1.026, 4))
    ok_26, reason_26 = should_reuse_prev_llm_synthesis(b_26, wide_state, dec15, gate_path=gate_path)
    assert ok_26 is False and reason_26 == f"anchor_move:{sym}"

    # (d) Constituent stock % micro-refresh inside _build_reused_synthesis_output
    b_ref = _make_calm_intraday_bundle(t15)
    _set_quote_price(b_ref, "NVDA", 150.0, chg=2.35)
    _set_quote_price(b_ref, "AVGO", 220.0, chg=-1.45)
    m_const = prev_state.mainlines[0].model_copy(
        update={
            "anchor_sym": "NVDA",
            "stocks": "NVDA:英伟达, AVGO:博通",
            "status": "英伟达盘中 +0.10% 领涨，博通 AVGO +0.20% 跟进",
        }
    )
    const_state = prev_state.model_copy(update={"mainlines": [m_const, *prev_state.mainlines[1:]]})
    reused = _build_reused_synthesis_output(
        b_ref,
        const_state,
        dec15,
        gate_record=gate_data,
        fallback_engine="deepseek",
        fallback_model="deepseek-flash",
    )
    st_txt = reused.draft_state.mainlines[0].status
    assert "+2.35%" in st_txt
    assert "-1.45%" in st_txt
    assert "+0.10%" not in st_txt and "+0.20%" not in st_txt


def test_cross_symbol_sec_mismatch_reconcile_and_auditor_promotion() -> None:
    now_utc = datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc)
    tsm_filing = SecFilingSignal(
        sym="TSM",
        company="Taiwan Semiconductor Manufacturing Co.",
        cik="0001046179",
        form="6-K",
        filing_date="2026-12-16",
        accession_number="0001046179-26-000088",
        items="9.01",
        url="https://www.sec.gov/Archives/edgar/data/1046179/000104617926000088/tsm-6k.htm",
        excerpt="TSMC reported monthly foundry revenue growth driven by advanced node demand.",
    )
    cohr_filing = SecFilingSignal(
        sym="COHR",
        company="Coherent Corp.",
        cik="0000820318",
        form="8-K",
        filing_date="2026-12-16",
        accession_number="0000820318-26-000041",
        items="2.02",
        url="https://www.sec.gov/Archives/edgar/data/820318/000082031826000041/cohr-8k.htm",
        excerpt="Coherent Corp. reported 800G optical transceiver shipments surged 42% YoY.",
    )
    lite_news = RawWireItem(
        event_id="wire-lite-1",
        title="Lumentum sees surging 800G optical laser orders from AI data centers",
        summary="Lumentum (LITE) raised optical transceiver shipment outlook on hyperscaler demand.",
        tag="光通信",
        source="Reuters",
        tier="L1_OFFICIAL",
        lang="en",
        pub_dt_utc=now_utc,
        pub_date_cn="2026-12-16 22:45 UTC+8",
        link="https://www.reuters.com/technology/lumentum-optical-orders-2026-12-16/",
        score=88,
        importance=3,
    )

    # (a1) _reconcile_draft_source_urls: TSM 6-K attached to COHR/LITE mainline -> re-assigned to matched LITE news
    bundle_news_only = SimpleNamespace(
        fetched_at_utc=now_utc,
        market=SimpleNamespace(
            valuations={"COHR": SimpleNamespace(forward_pe=24.0, source_url="https://finance.yahoo.com/quote/COHR")},
            live=SimpleNamespace(session_rotation=None),
        ),
        primary=SimpleNamespace(sec_filings=[tsm_filing], macro_proxies=[], calendar_events=[]),
        news=SimpleNamespace(research_items=[lite_news]),
    )
    dm_cohr_news = SimpleNamespace(
        anchor_sym="COHR",
        stocks="COHR:Coherent相干, LITE:Lumentum",
        title="光通信与800G光模块景气扩散",
        chain="AI集群带宽升级 | 800G光模块放量 | COHR与LITE订单兑现",
        plain="光通信高速率需求强劲。",
        summary="Lumentum 800G光模块订单超预期。",
        source_url=tsm_filing.url,
    )
    dm_tsm_own = SimpleNamespace(
        anchor_sym="TSM",
        stocks="TSM:台积电, NVDA:英伟达",
        title="晶圆代工先进制程满载",
        chain="AI算力需求 | 先进制程满载 | 台积电营收兑现",
        plain="台积电月度营收延续高增长。",
        summary="TSM 6-K 显示先进制程需求强劲。",
        source_url=tsm_filing.url,
    )
    repaired_a1 = _reconcile_draft_source_urls(
        SimpleNamespace(mainlines=[dm_cohr_news, dm_tsm_own]),  # type: ignore[arg-type]
        bundle_news_only,  # type: ignore[arg-type]
    )
    assert repaired_a1 == 1
    assert dm_cohr_news.source_url == lite_news.link
    assert dm_tsm_own.source_url == tsm_filing.url

    # (a2) _reconcile_draft_source_urls: when member SEC filing with excerpt exists, re-assign to COHR 8-K
    bundle_with_cohr_sec = SimpleNamespace(
        fetched_at_utc=now_utc,
        market=bundle_news_only.market,
        primary=SimpleNamespace(sec_filings=[tsm_filing, cohr_filing], macro_proxies=[], calendar_events=[]),
        news=SimpleNamespace(research_items=[lite_news]),
    )
    dm_cohr_sec = SimpleNamespace(
        anchor_sym="COHR",
        stocks="COHR:Coherent相干, LITE:Lumentum",
        title="光通信与800G光模块景气扩散",
        chain="AI集群带宽升级 | 800G光模块放量 | COHR订单兑现",
        plain="Coherent 800G出货大增。",
        summary="COHR 8-K 显示光模块出货增长42%。",
        source_url=tsm_filing.url,
    )
    repaired_a2 = _reconcile_draft_source_urls(
        SimpleNamespace(mainlines=[dm_cohr_sec]),  # type: ignore[arg-type]
        bundle_with_cohr_sec,  # type: ignore[arg-type]
    )
    assert repaired_a2 == 1
    assert dm_cohr_sec.source_url == cohr_filing.url

    # (b) audit_and_repair_state: top-level cross-symbol TSM SEC filing (was_unmatched=False,
    #     claim_support="unverified_relevance", matched_symbol="TSM") auto-promotes verified LITE evidence
    from src.research.analyst import build_deterministic_draft, draft_to_state_response
    from src.research.state_machine import evaluate_governance_window
    from test_research import _make_test_bundle

    full_bundle = _make_test_bundle(now_utc)
    full_bundle.primary.sec_filings = [tsm_filing, *full_bundle.primary.sec_filings]
    full_bundle.news.research_items = [lite_news, *full_bundle.news.research_items]
    dec = evaluate_governance_window(now_utc, has_prev_state=False)
    base_state = draft_to_state_response(build_deterministic_draft(full_bundle, None, dec), full_bundle, dec)

    # First verify baseline without promotable evidence: cross-symbol SEC stays unverified_relevance with matched_symbol="TSM"
    ml_cross_sec_no_ev = base_state.mainlines[0].model_copy(
        update={
            "anchor_sym": "COHR",
            "stocks": "COHR:Coherent相干, LITE:Lumentum",
            "title": "光通信与800G光模块景气扩散",
            "plain": "光模块需求拉动板块走强。",
            "summary": "Lumentum 与 Coherent 800G 光模块订单持续增长。",
            "source_url": tsm_filing.url,
            "reasoning": MainlineReasoning(evidence=[]),
        }
    )
    baseline_repaired, _ = audit_and_repair_state(
        base_state.model_copy(update={"mainlines": [ml_cross_sec_no_ev, *base_state.mainlines[1:]]}),
        full_bundle,
    )
    base_cite = baseline_repaired.mainlines[0].citation_audit
    assert base_cite is not None
    assert base_cite.source_traceability == "current_cycle_verified"
    assert base_cite.claim_support == "unverified_relevance"
    assert base_cite.matched_symbol == "TSM"

    # Now attach member LITE company_catalyst_supported news evidence -> top-level source_url auto-promotes
    ml_cross_sec_with_ev = ml_cross_sec_no_ev.model_copy(
        update={
            "reasoning": MainlineReasoning(
                evidence=[
                    ResearchEvidence(
                        kind="report",
                        text="Lumentum (LITE) sees surging 800G optical laser orders from AI data centers",
                        source="Reuters",
                        as_of="2026-12-16",
                        source_url=lite_news.link,
                    )
                ]
            ),
        }
    )
    promoted_state, report = audit_and_repair_state(
        base_state.model_copy(update={"mainlines": [ml_cross_sec_with_ev, *base_state.mainlines[1:]]}),
        full_bundle,
    )
    m0 = promoted_state.mainlines[0]
    assert m0.source_url == lite_news.link
    assert m0.citation_audit is not None
    assert m0.citation_audit.claim_support == "company_catalyst_supported"
    assert m0.citation_audit.matched_symbol == "LITE"
    assert any("联动晋升主线信源" in r for r in report.repairs)
