"""Regression tests for weekend closure, CME futures hours, NYSE holidays, next_gate guards, and ledger safety."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

from src.config import (
    SYMBOL_SPEC_MAP,
    TZ_ET,
    get_next_us_market_milestone,
    is_cme_futures_open,
    is_daily_clearing_pause,
    is_us_equity_and_futures_closed,
    is_us_trading_day,
    is_us_weekend_closed,
)
from src.ingestion import IngestionBundle, classify_quote_freshness
from src.ingestion.market_data import MarketSnapshot, SymbolSeries
from src.ingestion.primary_sources import PrimarySignals, build_holiday_safe_calendar
from src.models.schemas import (
    AnalyticsData,
    CalendarEvent,
    LinkageTrend,
    LiveResponse,
    NewsResponse,
    QuoteItem,
)
from src.research.analyst import _quote_freshness_tag, build_deterministic_draft, build_research_context, draft_to_state_response
from src.research.auditor import _sanitize_closed_day_next_gate, audit_and_repair_state
from src.research.evolution import record_cycle_predictions
from src.research.quant_signals import _clean_aligned_ohlcv
from src.research.state_machine import evaluate_governance_window, evolve_state


from tests.test_research import _make_test_bundle


def _et(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=TZ_ET).astimezone(timezone.utc)


def _make_minimal_bundle(now_utc: datetime, session: str = "OFF_HOURS") -> IngestionBundle:
    bundle = _make_test_bundle(now_utc)
    bundle.market.live = bundle.market.live.model_copy(update={"marketSession": session})
    bundle.primary = PrimarySignals(
        fetched_at_utc=now_utc,
        sec_filings=bundle.primary.sec_filings,
        fred_metrics=bundle.primary.fred_metrics,
        macro_proxies=bundle.primary.macro_proxies,
        calendar_events=build_holiday_safe_calendar(now_utc, bundle.primary.sec_filings, live_macro_events=[]),
    )
    return bundle


def test_saturday_2026_12_05_weekend_closure_and_milestone() -> None:
    sat_utc = _et(2026, 12, 5, 2, 8)  # Exact screenshot instant: Sat 2026-12-05 02:08 ET (15:08 UTC+8)
    assert is_us_trading_day(date(2026, 12, 5)) is False
    assert is_us_trading_day(date(2026, 12, 6)) is False
    assert is_us_trading_day(date(2026, 12, 7)) is True
    assert is_us_weekend_closed(sat_utc) is True
    assert is_cme_futures_open(sat_utc) is False
    assert is_us_equity_and_futures_closed(sat_utc) is True

    # Milestone must point to Sun 12-06 21:00 ET (23/5 night open) + CME 18:00 ET, NEVER Sat 12-05 04:00 ET!
    ms = get_next_us_market_milestone(sat_utc)
    assert "12-05" not in ms["primary_gate_str"]
    assert "12-06 21:00 ET" in ms["primary_gate_str"]
    assert "18:00 ET" in ms["primary_gate_str"]
    assert ms["trade_date"] == "2026-12-07"

    # Sunday 18:30 ET: CME futures ARE open, US cash equities still weekend closed until 21:00 ET
    sun_cme = _et(2026, 12, 6, 18, 30)
    assert is_cme_futures_open(sun_cme) is True
    assert is_us_weekend_closed(sun_cme) is True

    # Sunday 20:30 ET & MLK Monday holiday 20:30 ET are NOT daily clearing pauses
    assert is_daily_clearing_pause(_et(2026, 12, 13, 20, 30)) is False
    assert is_daily_clearing_pause(_et(2027, 1, 18, 20, 30)) is False
    # Monday trading day 20:30 ET IS a daily clearing pause
    assert is_daily_clearing_pause(_et(2026, 12, 7, 20, 30)) is True


def test_saturday_quote_freshness_tags_separate_cme_closed_from_btc_247() -> None:
    sat_utc = _et(2026, 12, 5, 2, 8)  # 15:08 UTC+8
    gov = evaluate_governance_window(sat_utc, has_prev_state=True)
    assert gov.badge_suffix == "周末休市复盘锁定"

    # CME Friday 17:00 ET = Saturday 06:00 UTC+8 (same Beijing calendar date!) MUST NOT be tagged [今日最新]
    fri_cme_iso = _et(2026, 12, 4, 17, 0).strftime("%Y-%m-%dT%H:%M:%SZ")
    nq_tag = _quote_freshness_tag("NQ=F", fri_cme_iso, sat_utc, gov)
    assert "今日最新" not in nq_tag
    assert "休市" in nq_tag

    # BTC-USD is true 24/7
    btc_iso = _et(2026, 12, 5, 2, 5).strftime("%Y-%m-%dT%H:%M:%SZ")
    btc_tag = _quote_freshness_tag("BTC-USD", btc_iso, sat_utc, gov)
    assert "24/7实时" in btc_tag

    # classify_quote_freshness treats stale BTC as stale even in OFF_HOURS
    stale_btc = QuoteItem(
        sym="BTC-USD",
        name="比特币",
        price=44843.0,
        chg=-7.12,
        source="yahoo_v8",
        tsUtc=_et(2026, 12, 4, 10, 0).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    ok_btc, _, msg_btc = classify_quote_freshness(stale_btc, now_utc=sat_utc, market_session="OFF_HOURS")
    assert ok_btc is False
    assert "加密" in msg_btc


def test_saturday_research_context_and_auditor_intercept_buggy_next_gate(tmp_path: Path) -> None:
    sat_utc = _et(2026, 12, 5, 2, 8)
    bundle = _make_minimal_bundle(sat_utc, session="OFF_HOURS")
    gov = evaluate_governance_window(sat_utc, has_prev_state=True)

    ctx = build_research_context(bundle, None, gov)
    assert "周六" in ctx
    assert "所属美股交易日: 2026-12-05" not in ctx
    assert "今日为非交易日" in ctx
    assert "上一有效交易日: 2026-12-04" in ctx
    assert "下一美股交易日: 2026-12-07" in ctx
    assert "休市复盘铁律" in ctx
    assert "12-06 21:00 ET" in ctx

    # Exact buggy screenshot next_gate MUST be intercepted & repaired while preserving FOMC 12-09
    buggy_gate = (
        "12-05 04:00 ET 盘前开启：先看纳指期货能否收复 27333 (-1.17% 上沿) → "
        "派拓网络 $452 与飞塔 $173.82 缺口是网安多头最后防线 → "
        "12-09 14:00 ET 美联储 FOMC 点阵图为 10Y 5.02% 高利率能否松绑的总闸口"
    )
    repaired_gate, changed = _sanitize_closed_day_next_gate(buggy_gate, sat_utc)
    assert changed is True
    assert "12-05 04:00 ET" not in repaired_gate
    assert "12-06 21:00 ET" in repaired_gate
    assert "12-09 14:00 ET" in repaired_gate
    assert "派拓网络 $452" in repaired_gate

    # Full audit_and_repair_state also sanitizes "今天要盯的是" in plain_guide
    draft = build_deterministic_draft(bundle, None, gov)
    state = draft_to_state_response(draft, bundle, gov)
    state_buggy = state.model_copy(
        update={
            "meta": state.meta.model_copy(
                update={
                    "next_gate": buggy_gate,
                    "plain_guide": "今天要盯的是纳指期货能否收复 27333，以及今日盘前表现。",
                }
            )
        }
    )
    audited, report = audit_and_repair_state(state_buggy, bundle)
    assert "12-05 04:00 ET" not in audited.meta.next_gate
    assert "12-06 21:00 ET" in audited.meta.next_gate
    assert "今天要盯的是" not in audited.meta.plain_guide
    assert "今日盘前" not in audited.meta.plain_guide
    assert any("next_gate" in r for r in report.repairs)

    # Evolution ledger MUST skip recording duplicate calls on Saturday & NYSE holidays
    state_path = tmp_path / "state.json"
    record_cycle_predictions(audited, bundle.market, state_path=state_path, persist=True)
    ledger_path = tmp_path / "evolution_ledger.json"
    assert ledger_path.exists()
    import json

    ledger_entries = json.loads(ledger_path.read_text(encoding="utf-8")).get("entries", [])
    assert ledger_entries == []


def test_quant_signals_naive_datetime_no_name_error_and_weekend_history_type() -> None:
    sat_utc = _et(2026, 12, 5, 2, 8)
    bundle = _make_minimal_bundle(sat_utc, session="OFF_HOURS")
    spy_series = bundle.market.series_map["SPY"]
    # Naive datetime previously raised NameError: name 'timezone' is not defined
    out = _clean_aligned_ohlcv(spy_series, now_utc=datetime(2026, 12, 5, 7, 8))
    assert len(out[0]) > 0

    # Weekend history entry is tagged 周末休市复盘 instead of 亚盘/夜盘巡检
    gov = evaluate_governance_window(sat_utc, has_prev_state=True)
    draft = build_deterministic_draft(bundle, None, gov)
    state0 = draft_to_state_response(draft, bundle, gov)
    evolved = evolve_state(
        state0,
        state0,
        gov,
        sat_utc,
        bundle.market,
        history_note=("周末突发消息与BTC波动复盘", "周六全市场休市，跟踪下周开盘预案。", "严格区分休市与实盘。"),
    )
    assert evolved.history[0].type == "周末休市复盘"
