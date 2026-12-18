"""Targeted regression tests for P0/P1 fixes:
1. MU tactical ruler same-scale Single-Source-of-Truth & scale-mismatch fallback guard.
2. DeepSeek cross-30m prefix cache byte parity & schema `title` property preservation.
3. Zero-retry deterministic backfill for omitted `mainlines.*.title` and `meta.market_brief`.
4. Quiet-session `fp-cache` micro-jitter debounce without blocking material >=2.5% anchor moves.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from src.research import analyst
from src.research.quant_signals import resolve_tactical_ruler
from src.research.state_machine import _resolve_ruler_levels, evaluate_governance_window


def test_mu_ruler_same_scale_and_scale_mismatch_fallback(caplog) -> None:
    # 1) Verified MU live scale ($859.81, ATR14=$58.53, flip=$783.72, accel=$912.34) stays anchored
    mu_series = SimpleNamespace(closes=[756.75, 739.65, 743.26, 801.79, 859.81], highs=[770.0, 760.0, 765.0, 815.0, 875.0])
    mu_prof = SimpleNamespace(atr14=58.53, poc_90d=929.64, bbi=756.19, avwap_low60=721.21)
    ca, cf, rep = resolve_tactical_ruler(859.81, 912.34, 783.72, series=mu_series, quant_profile=mu_prof)
    assert ca == 912.34 and cf == 783.72 and rep is False
    assert cf < 859.81 < ca

    # 2) Cross-scale / split-mismatched series (4x lower closes) must trigger warning & fall back to px scale
    bad_series = SimpleNamespace(closes=[190.0, 195.0, 200.0, 210.0, 215.0], highs=[195.0, 200.0, 205.0, 215.0, 220.0])
    bad_prof = SimpleNamespace(atr14=14.0, poc_90d=230.0, bbi=195.0, avwap_low60=185.0)
    with caplog.at_level(logging.WARNING):
        ca2, cf2, rep2 = resolve_tactical_ruler(859.81, 240.0, 190.0, series=bad_series, quant_profile=bad_prof)
    assert rep2 is True
    assert ca2 is not None and cf2 is not None
    assert 720.0 <= cf2 < 859.81 < ca2 <= 1000.0
    assert any("scale mismatch" in rec.message for rec in caplog.records)

    # 3) Stale quote path in _resolve_ruler_levels must reject wildly out-of-scale raw levels
    from test_research import _make_test_bundle

    stale_t = datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(stale_t)
    q_mu = bundle.market.get_quote("MU") or bundle.market.get_quote("NVDA")
    assert q_mu is not None
    sym_k = q_mu.sym
    bundle.market.series_map[sym_k].quote = q_mu.model_copy(
        update={"price": 859.81, "tsUtc": "2026-12-10T21:00:00Z", "isStale": True}
    )
    a_s, f_s, st_s, _, _ = _resolve_ruler_levels(sym_k, 240.0, 190.0, bundle.market)
    assert st_s == "stale_unverified"
    assert a_s is not None and f_s is not None
    assert 700.0 <= f_s < 859.81 < a_s <= 1020.0


def test_compact_schema_preserves_title_and_deepseek_30m_prefix_parity() -> None:
    schema_str = analyst._compact_json_schema(analyst.ResearchDraft)
    schema_obj = json.loads(schema_str)
    ml_props = schema_obj["$defs"]["_DraftMainline"]["properties"]
    hn_props = schema_obj["$defs"]["_DraftHistoryNote"]["properties"]
    assert "title" in ml_props, "_compact_schema_node must preserve `title` property on _DraftMainline"
    assert "title" in hn_props, "_compact_schema_node must preserve `title` property on _DraftHistoryNote"

    # System prompt + static User prefix must explicitly carry `"title": "<必填:主线名称>"` and stay byte-identical
    sys1 = analyst._SYSTEM_PROMPT + "\nJSON Schema:\n" + schema_str
    sys2 = analyst._SYSTEM_PROMPT + "\nJSON Schema:\n" + analyst._compact_json_schema(analyst.ResearchDraft)
    assert sys1 == sys2
    assert len(sys1) < 7000

    # Simulate two cycles 30 minutes apart with mutated live prices & news
    from test_research import _make_test_bundle

    t1 = datetime(2026, 12, 18, 9, 5, tzinfo=timezone.utc)
    t2 = t1 + timedelta(minutes=30)
    b1 = _make_test_bundle(t1)
    b2 = _make_test_bundle(t2)
    for sym in ("SPY", "NVDA", "ES=F", "NQ=F"):
        if sym in b2.market.series_map and b2.market.series_map[sym].quote is not None:
            q_old = b2.market.series_map[sym].quote
            b2.market.series_map[sym].quote = q_old.model_copy(
                update={"ahPrice": round((q_old.price or 100.0) * 1.011, 2), "ahChg": 1.1, "ahSession": "PRE_MARKET"}
            )
    d1 = evaluate_governance_window(t1, has_prev_state=True)
    d2 = evaluate_governance_window(t2, has_prev_state=True)
    prev_st = analyst.draft_to_state_response(analyst.build_deterministic_draft(b1, None, d1), b1, d1)

    ctx1 = analyst.build_research_context(b1, prev_st, d1)
    ctx2 = analyst.build_research_context(b2, prev_st, d2)

    assert '"title":"<必填:主线名称>"' in ctx1
    # Static sections (10, 8, 6, 4b) MUST precede volatile VERIFIED_URLS (11), news (9), and current timestamp (1)
    assert ctx1.index("=== 4b.") < ctx1.index("=== 11.")
    assert ctx1.index("=== 9.") < ctx1.index("=== 11.")
    assert ctx1.index("=== 11.") < ctx1.index("=== 1.")

    full1 = sys1 + "\n\n" + ctx1
    full2 = sys2 + "\n\n" + ctx2
    common = 0
    for c1, c2 in zip(full1, full2):
        if c1 != c2:
            break
        common += 1
    prefix_ratio = common / max(1, len(full1))
    assert prefix_ratio >= 0.55, f"Expected >=55% byte-identical cross-30m prefix, got {prefix_ratio:.1%} ({common}/{len(full1)})"


def test_zero_retry_deterministic_backfill_for_missing_mainline_titles_and_market_brief() -> None:
    from test_research import _make_test_bundle

    t1 = datetime(2026, 12, 18, 9, 5, tzinfo=timezone.utc)
    b1 = _make_test_bundle(t1)
    d1 = evaluate_governance_window(t1, has_prev_state=False)
    det_draft = analyst.build_deterministic_draft(b1, None, d1)
    raw_obj = det_draft.model_dump()

    expected_titles = {m["id"]: m["title"] for m in raw_obj["mainlines"]}
    for ml in raw_obj["mainlines"]:
        del ml["title"]
    del raw_obj["meta"]["market_brief"]

    draft, repaired = analyst._parse_and_backfill_research_draft(
        json.dumps(raw_obj, ensure_ascii=False),
        prev_titles_by_id=expected_titles,
    )
    assert len(draft.mainlines) == 5
    for ml in draft.mainlines:
        assert ml.title == expected_titles[ml.id]
    assert len(draft.meta.market_brief) >= 80
    assert "mainlines.0.title" in repaired and "meta.market_brief" in repaired


def test_fp_cache_night_session_debounce_vs_material_move(tmp_path: Path, monkeypatch) -> None:
    from test_llm_fingerprint_gate import _make_calm_intraday_bundle, _seed_initial_cycle, _set_quote_price

    t0 = datetime(2026, 12, 18, 3, 0, tzinfo=timezone.utc)  # 22:00 ET -> NIGHT_SESSION
    b0, res0, _ = _seed_initial_cycle(tmp_path, monkeypatch, t0)
    gate_path = tmp_path / "llm_synthesis_gate.json"
    prev_state = res0.state.model_copy(
        update={"meta": res0.state.meta.model_copy(update={"brief_session": "NIGHT_SESSION"})}
    )

    # Mild overnight NQ=F micro-jitter (+0.42%) should reuse fp-cache in NIGHT_SESSION (threshold debounced to 0.525%)
    t1 = t0 + timedelta(minutes=25)
    b_mild = _make_calm_intraday_bundle(t1)
    b_mild.market.live = b_mild.market.live.model_copy(update={"marketSession": "NIGHT_SESSION"})
    nq0 = b0.market.get_quote("NQ=F").price
    assert nq0 is not None
    _set_quote_price(b_mild, "NQ=F", nq0 * 1.0042)
    dec1 = evaluate_governance_window(t1, has_prev_state=True)
    ok_mild, r_mild = analyst.should_reuse_prev_llm_synthesis(b_mild, prev_state, dec1, gate_path=gate_path)
    assert ok_mild is True and r_mild.startswith("fp_cache_reuse:"), f"Expected night debounce hit, got {r_mild}"

    # Material anchor shock (+2.6%) MUST still break fp-cache immediately
    b_shock = _make_calm_intraday_bundle(t1)
    b_shock.market.live = b_shock.market.live.model_copy(update={"marketSession": "NIGHT_SESSION"})
    anc = prev_state.mainlines[0].anchor_sym
    anc_px = b0.market.get_quote(anc).price
    assert anc_px is not None
    _set_quote_price(b_shock, anc, anc_px * 1.026)
    ok_shock, r_shock = analyst.should_reuse_prev_llm_synthesis(b_shock, prev_state, dec1, gate_path=gate_path)
    assert ok_shock is False
