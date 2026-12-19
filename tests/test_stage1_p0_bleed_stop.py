"""Stage-1 P0 data & reasoning bleed-stop regression tests (7 targeted P0 fixes)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.config import SymbolSpec
from src.ingestion.market_data import (
    EquityValuation,
    MarketSnapshot,
    SymbolSeries,
    _parse_yahoo_chart,
)
from src.ingestion.news_aggregator import RawWireItem
from src.ingestion.primary_sources import SecFilingSignal
from src.models.schemas import (
    AnalyticsData,
    CalendarEvent,
    HistoryEntry,
    LinkageStory,
    LinkageTrend,
    LinkageTrendSeries,
    LiveResponse,
    MainlineItem,
    MetaInfo,
    QuantTechnicals,
    QuoteItem,
    ReferenceRiskGuide,
    ResearchSetup,
    RotationAsset,
    SetupValuation,
    StateResponse,
)
from src.research import (
    _STANCE_SYM_PCT_RE,
    _clamp_mainlines_tactical_rulers,
    load_scout_us_bridge,
)
from src.research.analyst import (
    _extract_llm_gate_snapshot,
    _mainline_evidence,
    _save_llm_gate_record,
    should_reuse_prev_llm_synthesis,
)
from src.research.evolution import _extract_entries_from_state
from src.research.quant_signals import (
    SymbolQuantProfile,
    compute_symbol_quant_profile,
    strip_mismatched_indicator_price_tags,
)
from src.research.setups import (
    _allocate_portfolio_positions,
    _backfill_valuation_from_hint,
    _setup,
    _validate_setup_llm_copy_against_valuation,
    classify_setup_execution_status,
)
from src.research.state_machine import evaluate_governance_window
from test_llm_fingerprint_gate import _make_calm_intraday_bundle, _seed_initial_cycle, _set_quote_price


# ---------------------------------------------------------------------------
# P0-1: Yahoo chart null-close tail bar synthesis with regularMarketPrice
# ---------------------------------------------------------------------------


def test_p0_1_parse_yahoo_chart_synthesizes_null_close_tail_bar_and_keeps_adj() -> None:
    spec = SymbolSpec("NVDA", "英伟达", "equity_ai", region="US")
    # 2026-12-08 14:30 UTC (09:30 ET) and 2026-12-09 14:30 UTC (09:30 ET)
    ts_prev = int(datetime(2026, 12, 8, 14, 30, tzinfo=timezone.utc).timestamp())
    ts_last = int(datetime(2026, 12, 9, 14, 30, tzinfo=timezone.utc).timestamp())
    rmt_same_day = int(datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc).timestamp())  # 16:00 ET

    payload = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "regularMarketPrice": 195.5,
                        "regularMarketTime": rmt_same_day,
                        "regularMarketOpen": 192.0,
                        "regularMarketDayHigh": 196.8,
                        "regularMarketDayLow": 191.2,
                        "regularMarketVolume": 45_000_000,
                        "regularMarketChangePercent": 2.89,
                        "exchangeTimezoneName": "America/New_York",
                    },
                    "timestamp": [ts_prev, ts_last],
                    "indicators": {
                        "quote": [
                            {
                                "open": [188.0, None],
                                "high": [191.5, None],
                                "low": [187.2, None],
                                "close": [190.0, None],
                                "volume": [40_000_000, None],
                            }
                        ],
                        "adjclose": [{"adjclose": [190.0, None]}],
                    },
                }
            ]
        }
    }

    now_utc = datetime(2026, 12, 9, 21, 15, tzinfo=timezone.utc)
    ser = _parse_yahoo_chart(spec, payload, market_session="AFTER_HOURS", now_utc=now_utc)
    assert ser.dates == ["2026-12-08", "2026-12-09"]
    assert ser.closes[-1] == pytest.approx(195.5)
    assert ser.opens[-1] == pytest.approx(192.0)
    assert ser.highs[-1] == pytest.approx(196.8)
    assert ser.lows[-1] == pytest.approx(191.2)
    assert ser.volumes[-1] == pytest.approx(45_000_000.0)
    assert len(ser.adj_closes) == 2
    assert ser.adj_closes[-1] == pytest.approx(195.5)

    # Guard: if regularMarketTime belongs to an earlier date, do NOT fabricate a bar for ts_last
    payload_mismatch = json.loads(json.dumps(payload))
    payload_mismatch["chart"]["result"][0]["meta"]["regularMarketTime"] = ts_prev
    ser_mismatch = _parse_yahoo_chart(spec, payload_mismatch, market_session="AFTER_HOURS", now_utc=now_utc)
    assert ser_mismatch.dates == ["2026-12-08"]

    # Guard: daily URL must still preserve includePrePost=true
    md_src = (Path(__file__).resolve().parents[1] / "src" / "ingestion" / "market_data.py").read_text(encoding="utf-8")
    assert "includePrePost=true" in md_src


# ---------------------------------------------------------------------------
# P0-2: Peer indicator price tags preserved & stance signed-% exclusion
# ---------------------------------------------------------------------------


def test_p0_2_peer_indicator_tags_preserved_and_stance_signed_pct_excluded() -> None:
    anchor_prof = SymbolQuantProfile(sym="NVDA", bbi=140.0, poc_90d=136.5, avwap_low60=132.0)
    peer_prof = SymbolQuantProfile(sym="COHR", bbi=261.2, poc_90d=255.0, avwap_low60=248.0)

    raw_text = "NVDA 守 $140.00 BBI，联动腿 COHR 站稳 $261.20 BBI 与 $255.00 90日POC，警惕幻觉 $999.00 BBI。"
    cleaned = strip_mismatched_indicator_price_tags(
        raw_text,
        anchor_prof,
        peer_profiles={"COHR": peer_prof},
    )
    assert "$140.00 BBI" in cleaned
    assert "$261.20 BBI" in cleaned
    assert "$255.00 90日POC" in cleaned
    assert "$999.00 BBI" not in cleaned
    assert "$999.00" in cleaned

    # End-to-end through _clamp_mainlines_tactical_rulers
    dates = [(datetime(2026, 9, 1) + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(95)]
    nvda_closes = [135.0 + i * 0.1 for i in range(95)]
    cohr_closes = [245.0 + i * 0.2 for i in range(95)]
    nvda_ser = SymbolSeries(
        spec=SymbolSpec("NVDA", "英伟达", "equity_ai"),
        dates=dates,
        closes=nvda_closes,
        opens=nvda_closes,
        highs=[c * 1.015 for c in nvda_closes],
        lows=[c * 0.985 for c in nvda_closes],
        volumes=[30_000_000.0] * 95,
        quote=QuoteItem(sym="NVDA", name="英伟达", price=nvda_closes[-1], chg=1.0, r5=2.5, tsUtc="2026-12-09"),
    )
    cohr_ser = SymbolSeries(
        spec=SymbolSpec("COHR", "高意", "equity_ai"),
        dates=dates,
        closes=cohr_closes,
        opens=cohr_closes,
        highs=[c * 1.015 for c in cohr_closes],
        lows=[c * 0.985 for c in cohr_closes],
        volumes=[5_000_000.0] * 95,
        quote=QuoteItem(sym="COHR", name="高意", price=cohr_closes[-1], chg=1.5, r5=3.0, tsUtc="2026-12-09"),
    )
    cohr_real_prof = compute_symbol_quant_profile(cohr_ser)
    assert cohr_real_prof is not None and cohr_real_prof.bbi is not None
    cohr_bbi_str = f"${cohr_real_prof.bbi:.2f} BBI"

    ml = MainlineItem(
        id="M1",
        title="AI 算力光互联",
        action="顺势主攻",
        action_tone="sage",
        first_seen="2026-12-01",
        status="稳固",
        summary=f"COHR 守住 {cohr_bbi_str}，非真实 $999.00 BBI。",
        score=80,
        plain=f"成员股 COHR 参考 {cohr_bbi_str}，错价 $888.00 BBI。",
        chain="算力 | 光模块 | 交换机",
        stocks="NVDA:GPU, COHR:光模块",
        anchor_sym="NVDA",
        accel=round(nvda_closes[-1] * 1.05, 2),
        flip=round(nvda_closes[-1] * 0.95, 2),
        ruler_status="anchored",
        watch_points=f"盯 COHR {cohr_bbi_str}",
        source_url="https://finance.yahoo.com/quote/NVDA",
        spark=[100.0] * 11,
    )
    market = MarketSnapshot(
        fetched_at_utc=datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc),
        live=LiveResponse(
            updatedAt="2026/12/10 05:00:00 UTC+8",
            updatedAtEt="2026-12-09 16:00 ET",
            marketSession="AFTER_HOURS",
            count=2,
            quotes=[nvda_ser.quote, cohr_ser.quote],  # type: ignore[list-item]
        ),
        series_map={"NVDA": nvda_ser, "COHR": cohr_ser},
        spark_labels=[f"11-{d:02d}" for d in range(17, 28)],
        symbol_sparks={"NVDA": [100.0] * 11, "COHR": [100.0] * 11},
        corr_labels=["SPY", "QQQ", "TLT", "GLD", "NVDA", "BTC"],
        corr_matrix=[[1.0 if i == j else 0.2 for j in range(6)] for i in range(6)],
        linkage_trend=LinkageTrend(
            labels=["12-01"],
            series=[LinkageTrendSeries(sym="SPY", label="SPY", values=[1.0])],
        ),
        rotation_assets=[RotationAsset(sym="NVDA", name="英伟达", group="AI", r5=2.5, r20=5.0)],
    )
    clamped = _clamp_mainlines_tactical_rulers([ml], market)[0]
    assert cohr_bbi_str in clamped.plain
    assert cohr_bbi_str in clamped.summary
    assert cohr_bbi_str in clamped.watch_points
    assert "$888.00 BBI" not in clamped.plain
    assert "$999.00 BBI" not in clamped.summary

    # _STANCE_SYM_PCT_RE must explicitly exclude signed (+/-) return percentages
    assert r"(?![+\-])\s*(?<![+\-])" in _STANCE_SYM_PCT_RE.pattern
    stance_sample = "总仓位 12%：NVDA(12%)，警惕 QQQ(-2.3%)、SPY +1.5% 与 TSM(-1.8%)"
    matches = [(m.group(1), m.group(2)) for m in _STANCE_SYM_PCT_RE.finditer(stance_sample)]
    assert ("NVDA", "12") in matches
    assert all(sym not in {"QQQ", "SPY", "TSM"} for sym, _ in matches)


# ---------------------------------------------------------------------------
# P0-3: Execution status explicit buy_zone priority & LLM copy live grounding
# ---------------------------------------------------------------------------


def test_p0_3_execution_status_entry_zone_priority_and_llm_copy_live_validation() -> None:
    # Price inside explicit [buy_zone_low, buy_zone_high] without fly_overheat -> IN_ENTRY_ZONE even if fly_chase_wait=True
    assert (
        classify_setup_execution_status(
            symbol="NVDA",
            conviction_tier="B",
            category="leader",
            ice_veto=False,
            price=145.0,
            invalidation_price=135.0,
            buy_zone_low=142.0,
            buy_zone_high=148.0,
            fly_overheat=False,
            fly_chase_wait=True,
        )
        == "IN_ENTRY_ZONE"
    )
    # fly_overheat still overrides to ABOVE_ENTRY_ZONE_WAIT
    assert (
        classify_setup_execution_status(
            symbol="NVDA",
            conviction_tier="B",
            category="leader",
            ice_veto=False,
            price=145.0,
            invalidation_price=135.0,
            buy_zone_low=142.0,
            buy_zone_high=148.0,
            fly_overheat=True,
            fly_chase_wait=True,
        )
        == "ABOVE_ENTRY_ZONE_WAIT"
    )

    val = SetupValuation(forward_pe=28.0, reference_forward_pe=32.0, forward_pe_discount_pct=12.5, note="ok")
    # Extended-hours % mismatch (> 0.35%) rejected
    ok_ext_bad, reason_ext_bad = _validate_setup_llm_copy_against_valuation(
        "盘前大涨 +3.2% 催化落地",
        val,
        is_equity=True,
        last_price=145.0,
        ah_price=146.74,
        ah_chg=1.20,
    )
    assert ok_ext_bad is False and reason_ext_bad

    # Extended-hours % within 0.35% accepted
    ok_ext_good, _ = _validate_setup_llm_copy_against_valuation(
        "盘前 +1.35% 温和偏强",
        val,
        is_equity=True,
        last_price=145.0,
        ah_price=146.74,
        ah_chg=1.20,
    )
    assert ok_ext_good is True

    # 守/站稳 $X when live price < X rejected
    ok_hold_bad, reason_hold_bad = _validate_setup_llm_copy_against_valuation(
        "目前站稳 $150.00 关键支撑，顺势延续",
        val,
        is_equity=True,
        last_price=145.0,
        ah_price=None,
        ah_chg=None,
    )
    assert ok_hold_bad is False and reason_hold_bad

    ok_hold_bad2, _ = _validate_setup_llm_copy_against_valuation(
        "守住 $150 支撑有效",
        val,
        is_equity=True,
        last_price=152.0,
        ah_price=147.0,
        ah_chg=-3.29,
    )
    assert ok_hold_bad2 is False

    # Conditional reclaim phrasing ("待放量收复并站稳 $150") must remain allowed
    ok_hold_cond, _ = _validate_setup_llm_copy_against_valuation(
        "待放量收复并站稳 $150 后再评估右侧介入",
        val,
        is_equity=True,
        last_price=145.0,
        ah_price=None,
        ah_chg=None,
    )
    assert ok_hold_cond is True

    # Verify _setup threads last_price, ah_price, ah_chg into validator and rejects hallucinated catalyst_thesis
    now_utc = datetime(2026, 12, 9, 13, 0, tzinfo=timezone.utc)  # 08:00 ET PRE_MARKET
    dates = [(datetime(2026, 10, 1) + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(69)] + ["2026-12-09"]
    closes = [140.0 + (i % 6) for i in range(69)] + [145.0]
    q_nvda = QuoteItem(
        sym="NVDA",
        name="英伟达",
        price=145.0,
        chg=0.8,
        r5=1.5,
        r20=3.2,
        ahPrice=146.0,
        ahChg=0.69,
        ahSession="PRE_MARKET",
        ahTradeDate="2026-12-09",
        tsUtc="2026-12-09T13:00:00Z",
    )
    ser_nvda = SymbolSeries(
        spec=SymbolSpec("NVDA", "英伟达", "equity_ai"),
        dates=dates,
        closes=closes,
        opens=closes,
        highs=[c + 2.0 for c in closes],
        lows=[c - 2.0 for c in closes],
        volumes=[25_000_000.0] * len(dates),
        quote=q_nvda,
    )
    market = MarketSnapshot(
        fetched_at_utc=now_utc,
        live=LiveResponse(
            updatedAt="2026/12/09 21:00:00 UTC+8",
            updatedAtEt="2026-12-09 08:00 ET",
            marketSession="PRE_MARKET",
            count=1,
            quotes=[q_nvda],
        ),
        series_map={"NVDA": ser_nvda},
        spark_labels=["12-01"],
        symbol_sparks={"NVDA": [100.0] * 11},
        corr_labels=["SPY"],
        corr_matrix=[[1.0]],
        linkage_trend=LinkageTrend(labels=["12-01"], series=[LinkageTrendSeries(sym="SPY", label="SPY", values=[1.0])]),
        rotation_assets=[],
    )
    setup_item = _setup(
        ser_nvda,
        "M1",
        market,
        llm_hint={"catalyst_thesis": "盘前飙升 +4.8%，稳稳站稳 $155 关键位。"},
    )
    assert "盘前飙升 +4.8%" not in setup_item.catalyst_note
    assert "站稳 $155" not in setup_item.catalyst_note


# ---------------------------------------------------------------------------
# P0-4: Scout bridge observation_only, quality backfill, local val_tag, 0% alloc
# ---------------------------------------------------------------------------


def test_p0_4_scout_bridge_observation_only_valuation_backfill_and_zero_alloc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge_file = tmp_path / "scout_us_bridge.json"
    bridge_file.write_text(
        json.dumps(
            {
                "generated_at": "2026-12-09T12:00:00Z",
                "picks": [
                    {
                        "symbol": "ANET",
                        "role_label": "筛选台全池精选",
                        "short_call": "高速交换机周期强劲",
                        "valuation_tag": "跨台旧口径 48.0x PE",
                        "forward_pe": 48.0,
                        "quality_grade": "A",
                        "roe_pct": 33.5,
                        "fcf_to_assets_pct": 18.2,
                        "rev_yoy_pct": 21.4,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DESK_SCOUT_BRIDGE_PATH", str(bridge_file))
    picks = load_scout_us_bridge(now_utc=datetime(2026, 12, 9, 14, 0, tzinfo=timezone.utc))
    assert len(picks) == 1
    assert picks[0]["observation_only"] is True
    assert picks[0]["alloc_pct"] == 0.0

    # _backfill_valuation_from_hint must still backfill missing quality/ROE/FCF/Rev when local forward_pe exists
    local_val = SetupValuation(
        forward_pe=31.0,
        reference_forward_pe=34.0,
        forward_pe_discount_pct=8.82,
        reference_observations=5,
        note="local yahoo",
    )
    backfilled = _backfill_valuation_from_hint(local_val, picks[0], is_equity=True)
    assert backfilled.forward_pe == 31.0  # local forward_pe preserved!
    assert backfilled.quality_grade == "A"
    assert backfilled.roe_pct == pytest.approx(33.5)
    assert backfilled.fcf_to_assets_pct == pytest.approx(18.2)
    assert backfilled.rev_yoy_pct == pytest.approx(21.4)

    # _setup clears hint_val_tag when observation_only=True and local forward_pe exists
    now_utc = datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc)
    dates = [(datetime(2026, 10, 1) + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(69)] + ["2026-12-09"]
    closes = [180.0 + i * 0.2 for i in range(70)]
    q_anet = QuoteItem(sym="ANET", name="Arista", price=closes[-1], chg=1.2, r5=3.0, r20=6.5, tsUtc="2026-12-09")
    ser_anet = SymbolSeries(
        spec=SymbolSpec("ANET", "Arista", "equity_ai"),
        dates=dates,
        closes=closes,
        opens=closes,
        highs=[c + 2.0 for c in closes],
        lows=[c - 2.0 for c in closes],
        volumes=[8_000_000.0] * len(dates),
        quote=q_anet,
    )
    market = MarketSnapshot(
        fetched_at_utc=now_utc,
        live=LiveResponse(
            updatedAt="2026/12/10 05:00:00 UTC+8",
            updatedAtEt="2026-12-09 16:00 ET",
            marketSession="AFTER_HOURS",
            count=1,
            quotes=[q_anet],
        ),
        series_map={"ANET": ser_anet},
        spark_labels=["12-01"],
        symbol_sparks={"ANET": [100.0] * 11},
        corr_labels=["SPY"],
        corr_matrix=[[1.0]],
        linkage_trend=LinkageTrend(labels=["12-01"], series=[LinkageTrendSeries(sym="SPY", label="SPY", values=[1.0])]),
        rotation_assets=[],
        valuations={
            "ANET": EquityValuation(
                forward_pe=31.0,
                historical_forward_pe=(33.0, 34.0, 35.0, 34.5),
                source_url="https://finance.yahoo.com/quote/ANET/key-statistics",
            )
        },
    )
    s_anet = _setup(ser_anet, "INDEPENDENT", market, llm_hint=picks[0])
    assert "跨台旧口径" not in s_anet.valuation_tag
    assert "31.0x" in s_anet.valuation_tag
    assert s_anet.valuation.quality_grade == "A"

    # _allocate_portfolio_positions skips observation_only + INDEPENDENT (forces 0%)
    obs_indep = ResearchSetup(
        rank=1,
        symbol="ANET",
        name="Arista",
        mainline="INDEPENDENT",
        category="leader",
        category_label="右侧主攻",
        conviction_tier="A",
        conviction_score=82,
        last_price=200.0,
        invalidation_price=190.0,
        target_price=225.0,
        reward_risk=2.5,
        summary="ok",
        valuation=SetupValuation(note="ok"),
        source_url="https://finance.yahoo.com/quote/ANET",
        evidence_status="available",
        scenario_note="ok",
        risk_guide=ReferenceRiskGuide(eligible=True, risk_cap_notional_pct=14.0, note="ok"),
    )
    normal_m1 = obs_indep.model_copy(update={"rank": 2, "symbol": "NVDA", "name": "英伟达", "mainline": "M1"})
    allocated = _allocate_portfolio_positions(
        [obs_indep, normal_m1],
        macro_budget_pct=80,
        target_portfolio_pct=20,
        llm_setup_hints={"ANET": picks[0]},
    )
    by_sym = {x.symbol: x for x in allocated}
    assert by_sym["ANET"].position_pct == 0.0
    assert by_sym["NVDA"].position_pct > 0.0


# ---------------------------------------------------------------------------
# P0-5: Evolution mainline premarket causal entry & no contradictory veto
# ---------------------------------------------------------------------------


def test_p0_5_evolution_mainline_premarket_causal_entry_and_no_contradictory_veto() -> None:
    now_utc = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)  # 07:00 ET PRE_MARKET
    quotes = [
        QuoteItem(sym="SPY", name="SPY", price=600.0, chg=0.2, ahPrice=606.0, ahChg=1.0, ahSession="PRE_MARKET", tsUtc="2026-12-08"),
        QuoteItem(sym="ANET", name="Arista", price=190.0, chg=0.8, ahPrice=194.5, ahChg=2.37, ahSession="PRE_MARKET", tsUtc="2026-12-08"),
        QuoteItem(sym="SNPS", name="Synopsys", price=420.0, chg=1.0, ahPrice=455.0, ahChg=8.33, ahSession="PRE_MARKET", tsUtc="2026-12-08"),
        QuoteItem(sym="MRVL", name="Marvell", price=95.0, chg=0.5, ahPrice=88.0, ahChg=-7.37, ahSession="PRE_MARKET", tsUtc="2026-12-08"),
        QuoteItem(sym="AVGO", name="Broadcom", price=310.0, chg=-1.2, ahPrice=312.0, ahChg=0.65, ahSession="PRE_MARKET", tsUtc="2026-12-08"),
    ]
    smap = {
        q.sym: SymbolSeries(
            spec=SymbolSpec(q.sym, q.name, "equity_ai"),
            dates=["2026-12-07", "2026-12-08"],
            closes=[q.price * 0.99, q.price],  # type: ignore[operator]
            quote=q,
        )
        for q in quotes
    }
    market = MarketSnapshot(
        fetched_at_utc=now_utc,
        live=LiveResponse(
            updatedAt="2026/12/09 20:00:00 UTC+8",
            updatedAtEt="2026-12-09 07:00 ET",
            marketSession="PRE_MARKET",
            count=len(quotes),
            quotes=quotes,
        ),
        series_map=smap,
        spark_labels=["12-07", "12-08"],
        symbol_sparks={q.sym: [100.0] * 11 for q in quotes},
        corr_labels=["SPY"],
        corr_matrix=[[1.0]],
        linkage_trend=LinkageTrend(labels=["12-08"], series=[LinkageTrendSeries(sym="SPY", label="SPY", values=[1.0])]),
        rotation_assets=[],
    )

    def _ml(mid: str, sym: str, tone: str, flip: float, accel: float) -> MainlineItem:
        return MainlineItem(
            id=mid,
            title=f"主线{mid}",
            action="主攻" if tone == "sage" else "规避",
            action_tone=tone,  # type: ignore[arg-type]
            first_seen="2026-12-08",
            status="稳固",
            summary="s",
            score=75 if tone == "sage" else 40,
            plain="p",
            chain="a|b|c",
            stocks=f"{sym}:锚",
            anchor_sym=sym,
            accel=accel,
            flip=flip,
            ruler_status="anchored",
            watch_points="w",
            source_url=f"https://finance.yahoo.com/quote/{sym}",
            spark=[100.0] * 11,
            technicals=QuantTechnicals(ice_veto=False),
        )

    state = StateResponse(
        serverSyncedAt="2026/12/09 20:00:00 UTC+8",
        meta=MetaInfo(
            updated_at="2026-12-09 07:00 ET",
            updated_at_short="2026-12-09 07:00 ET",
            badge="盘前",
            headline="h",
            plain_guide="p",
            next_gate="g",
            regime="r",
            stance="s",
            vix_note="v",
            tnx_note="t",
            btc_note="b",
            self_review="sr",
        ),
        mainlines=[
            _ml("M1", "ANET", "sage", flip=180.0, accel=210.0),  # valid premarket entry -> 194.5
            _ml("M2", "SNPS", "sage", flip=400.0, accel=450.0),  # ahPrice=455 >= accel -> skip
            _ml("M3", "MRVL", "sage", flip=90.0, accel=110.0),   # ahPrice=88 <= flip -> skip
            _ml("M4", "AVGO", "terra", flip=295.0, accel=330.0), # held in setups with position_pct>0 & no ice_veto -> skip veto
        ],
        candidates=[],
        linkage=[LinkageStory(pair="SPY/TLT", corr="-0.2", tone="slate", signal="s", why="w")],
        macro=[],
        calendar=[CalendarEvent(day="2026-12-09", time="09:30 ET", title="开盘", tag="常规", tone="slate", desc="d")],
        history=[HistoryEntry(time="2026-12-09 20:00 UTC+8", type="t", tone="slate", title="t", detail="d")],
        analytics=AnalyticsData(
            sparkLabels=market.spark_labels,
            corrLabels=market.corr_labels,
            corrMatrix=market.corr_matrix,
            linkageTrend=market.linkage_trend,
            rotationAssets=[],
        ),
        setups=[
            ResearchSetup(
                rank=1,
                symbol="AVGO",
                name="Broadcom",
                mainline="M4",
                category="dip",
                category_label="回踩买点",
                conviction_tier="B",
                conviction_score=70,
                position_pct=6.0,
                last_price=310.0,
                ah_price=312.0,
                invalidation_price=295.0,
                target_price=340.0,
                reward_risk=2.0,
                summary="s",
                valuation=SetupValuation(note="ok"),
                source_url="https://finance.yahoo.com/quote/AVGO",
                evidence_status="available",
                scenario_note="ok",
                technicals=QuantTechnicals(ice_veto=False),
                risk_guide=ReferenceRiskGuide(eligible=True, note="ok"),
            )
        ],
    )

    entries = _extract_entries_from_state(state, market, "2026-12-09")
    ml_entries = {e["symbol"]: e for e in entries if e["signal_key"].startswith("2026-12-09:mainline:")}
    assert "ANET" in ml_entries
    assert ml_entries["ANET"]["entry_price"] == pytest.approx(194.5)
    assert ml_entries["ANET"]["benchmark_entry_price"] == pytest.approx(606.0)
    assert "SNPS" not in ml_entries
    assert "MRVL" not in ml_entries
    assert "AVGO" not in ml_entries


# ---------------------------------------------------------------------------
# P0-6: _mainline_evidence gossip filter & catalyst-relevance scoring
# ---------------------------------------------------------------------------


def test_p0_6_mainline_evidence_filters_gossip_and_scores_catalyst_relevance() -> None:
    t0 = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
    bundle = _make_calm_intraday_bundle(t0)
    pub_cn = t0.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8")
    bundle.news.research_items = [
        RawWireItem(
            event_id="ev-gossip",
            title="Tech billionaire admitted sex affair in court deposition while mentioning NVDA",
            summary="Tabloid gossip details about NVDA dinner party",
            tag="市场动态",
            source="TabloidWire",
            tier="media",
            lang="en",
            pub_date_cn=pub_cn,
            pub_dt_utc=t0,
            link="https://example.com/gossip-nvda",
            importance=3,
        ),
        RawWireItem(
            event_id="ev-fluff",
            title="NVDA appears briefly in weekend consumer gadget chat",
            summary="Casual lifestyle roundup with no earnings or product news",
            tag="科技",
            source="DailyBlog",
            tier="media",
            lang="en",
            pub_date_cn=pub_cn,
            pub_dt_utc=t0,
            link="https://example.com/fluff-nvda",
            importance=1,
        ),
        RawWireItem(
            event_id="ev-catalyst",
            title="NVIDIA Blackwell data center revenue beats guidance as hyperscaler GPU orders surge",
            summary="Quarterly earnings and backlog expansion lift AI accelerator margin outlook",
            tag="半导体",
            source="Reuters",
            tier="wire",
            lang="en",
            pub_date_cn=pub_cn,
            pub_dt_utc=t0,
            link="https://example.com/nvda-blackwell-earnings",
            importance=3,
        ),
    ]

    ev_list = _mainline_evidence(
        "NVDA",
        "https://example.com/gossip-nvda",
        bundle,
        stocks="NVDA:GPU, AVGO:ASIC",
        mainline_context="AI算力与数据中心GPU",
    )
    reports = [e for e in ev_list if e.kind == "report"]
    assert len(reports) == 1
    assert reports[0].source_url == "https://example.com/nvda-blackwell-earnings"
    assert "admitted sex" not in reports[0].text.lower()


# ---------------------------------------------------------------------------
# P0-7: LLM gate wakeup on stop breach, anchor cross, SEC filing, dynamic pool
# ---------------------------------------------------------------------------


def test_p0_7_llm_gate_wakes_on_stop_breach_anchor_cross_sec_filing_and_dynamic_pool_news(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0 = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)  # Wed 10:00 ET INTRADAY
    b0, res0, _ = _seed_initial_cycle(tmp_path, monkeypatch, t0)
    gate_path = tmp_path / "llm_synthesis_gate.json"
    prev_state = res0.state

    snap0 = _extract_llm_gate_snapshot(b0)
    assert "latest_sec_accessions" in snap0

    t15 = t0 + timedelta(minutes=15)
    dec15 = evaluate_governance_window(t15, has_prev_state=True)

    # Baseline calm tick reuses
    ok_base, _ = should_reuse_prev_llm_synthesis(
        _make_calm_intraday_bundle(t15),
        prev_state,
        dec15,
        sharp_shift=False,
        fast_event_mode=False,
        event_context="",
        gate_path=gate_path,
    )
    assert ok_base is True

    # (1) All-session holding stop breach (verify in NIGHT_SESSION via ahPrice <= invalidation_price)
    q_hold = b0.market.get_quote("NVDA")
    assert q_hold is not None and q_hold.price is not None
    hold_px = float(q_hold.price)
    stop_px = round(hold_px * 0.94, 2)
    tgt_px = round(hold_px * 1.12, 2)
    holding = ResearchSetup(
        rank=1,
        symbol="NVDA",
        name="英伟达",
        mainline="M1",
        category="leader",
        category_label="右侧主攻",
        conviction_tier="A",
        conviction_score=80,
        position_pct=6.0,
        last_price=hold_px,
        invalidation_price=stop_px,
        target_price=tgt_px,
        reward_risk=round((tgt_px - hold_px) / (hold_px - stop_px), 2),
        summary="核心持仓",
        valuation=SetupValuation(note="ok"),
        source_url="https://finance.yahoo.com/quote/NVDA",
        evidence_status="available",
        scenario_note="ok",
        risk_guide=ReferenceRiskGuide(eligible=True, note="ok"),
    )
    b_night = _make_calm_intraday_bundle(t15)
    b_night.market.live = b_night.market.live.model_copy(update={"marketSession": "NIGHT_SESSION"})
    prev_night = prev_state.model_copy(
        update={
            "meta": prev_state.meta.model_copy(update={"brief_session": "NIGHT_SESSION"}),
            "setups": [holding, *[s for s in prev_state.setups if s.symbol != "NVDA"]],
        }
    )
    # Persist matching NIGHT_SESSION gate record with baseline quotes
    _save_llm_gate_record(
        b_night,
        engine_mode="deepseek",
        model_used="deepseek-flash",
        portfolio_pct=20,
        setup_hints={},
        gate_path=gate_path,
    )
    # Now drop holding's ahPrice below invalidation_price in NIGHT_SESSION
    breach_px = round(float(holding.invalidation_price) * 0.98, 2)
    b_night_breach = _make_calm_intraday_bundle(t15 + timedelta(minutes=5))
    b_night_breach.market.live = b_night_breach.market.live.model_copy(
        update={
            "marketSession": "NIGHT_SESSION",
            "quotes": [
                q.model_copy(update={"ahPrice": breach_px, "ahSession": "NIGHT_SESSION", "ahChg": -4.5})
                if q.sym == holding.symbol
                else q
                for q in b_night_breach.market.live.quotes
            ],
        }
    )
    if holding.symbol in b_night_breach.market.series_map and b_night_breach.market.series_map[holding.symbol].quote:
        b_night_breach.market.series_map[holding.symbol].quote = (
            b_night_breach.market.series_map[holding.symbol].quote.model_copy(
                update={"ahPrice": breach_px, "ahSession": "NIGHT_SESSION", "ahChg": -4.5}
            )
        )
    ok_stop, r_stop = should_reuse_prev_llm_synthesis(
        b_night_breach,
        prev_night,
        dec15,
        sharp_shift=False,
        fast_event_mode=False,
        event_context="",
        gate_path=gate_path,
    )
    assert ok_stop is False and holding.symbol in r_stop

    # Restore INTRADAY gate record for remaining checks
    _save_llm_gate_record(
        b0,
        engine_mode="deepseek",
        model_used="deepseek-flash",
        portfolio_pct=20,
        setup_hints={},
        gate_path=gate_path,
    )

    # (2) Mainline anchor crossing flip / accel
    bench_syms = {"NQ=F", "ES=F", "^TNX", "^VIX", "GC=F", "CL=F", "BTC-USD"}
    target_ml = next(
        m
        for m in prev_state.mainlines
        if m.anchor_sym not in bench_syms and m.ruler_status == "anchored" and m.flip and m.accel
    )
    b_flip = _make_calm_intraday_bundle(t15)
    _set_quote_price(b_flip, target_ml.anchor_sym, round(float(target_ml.flip) * 0.99, 2))
    ok_flip, r_flip = should_reuse_prev_llm_synthesis(
        b_flip, prev_state, dec15, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )
    assert ok_flip is False and target_ml.anchor_sym in r_flip

    b_accel = _make_calm_intraday_bundle(t15)
    _set_quote_price(b_accel, target_ml.anchor_sym, round(float(target_ml.accel) * 1.01, 2))
    ok_accel, r_accel = should_reuse_prev_llm_synthesis(
        b_accel, prev_state, dec15, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )
    assert ok_accel is False and target_ml.anchor_sym in r_accel

    # (3) New SEC filing wakes LLM
    b_sec = _make_calm_intraday_bundle(t15)
    b_sec.primary.sec_filings.append(
        SecFilingSignal(
            sym="NVDA",
            company="NVIDIA Corp",
            cik="0001045810",
            form="8-K",
            filing_date="2026-12-09",
            accession_number="0001045810-26-999999",
            items="Item 2.02",
            url="https://www.sec.gov/Archives/edgar/data/1045810/000104581026999999/nvda-8k.htm",
            excerpt="New material 8-K filing.",
        )
    )
    ok_sec, r_sec = should_reuse_prev_llm_synthesis(
        b_sec, prev_state, dec15, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )
    assert ok_sec is False and "sec" in r_sec.lower()

    # (4) Dynamic active pool (rotation.THEMES ticker OKLO not in static _FP_US_SUBJECT_RE) imp>=2 news wakes LLM
    b_pool_news = _make_calm_intraday_bundle(t15)
    b_pool_news.news.research_items.insert(
        0,
        RawWireItem(
            event_id="oklo-pool-wake-1",
            title="OKLO 签署大型核电供电商业协议",
            summary="小型模块化反应堆订单落地",
            tag="公司动态",
            source="华尔街见闻",
            tier="media",
            lang="zh",
            pub_date_cn=(t15 - timedelta(minutes=2)).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8"),
            pub_dt_utc=t15 - timedelta(minutes=2),
            link="https://wallstreetcn.com/live/oklo-deal",
            importance=2,
        ),
    )
    ok_pool, r_pool = should_reuse_prev_llm_synthesis(
        b_pool_news, prev_state, dec15, sharp_shift=False, fast_event_mode=False, event_context="", gate_path=gate_path
    )
    assert ok_pool is False and "new_material_news" in r_pool
