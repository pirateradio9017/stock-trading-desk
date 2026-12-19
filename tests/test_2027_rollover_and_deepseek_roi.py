"""Regression tests for 2027 rollover readiness, auditor stale-scale alignment,
and DeepSeek API prefix-cache, weekend/holiday zero-token gates, and usage telemetry.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from src.config import (
    TZ_CN,
    TZ_ET,
    get_market_close,
    get_market_session,
    get_us_market_holidays,
    is_cme_futures_open,
    is_us_equity_and_futures_closed,
    is_us_trading_day,
)
from src.ingestion import classify_quote_freshness
from src.ingestion.market_data import ScreenerMover
from src.ingestion.news_aggregator import RawWireItem, _is_explicit_old_recap
from src.ingestion.primary_sources import build_holiday_safe_calendar, build_macro_proxies
from src.models.schemas import (
    HistoryEntry,
    LiveResponse,
    NewsItem,
    NewsResponse,
    QuoteItem,
)
from src.research import analyst, run_research_cycle
from src.research.auditor import _sort_same_day_next_gate_segments, audit_and_repair_state
from src.research.state_machine import evaluate_governance_window
from src.scheduler import ResearchRuntimeStatus, SchedulerConfig, evaluate_research_due
from test_llm_fingerprint_gate import _make_calm_intraday_bundle, _set_quote_price
from test_research import _make_test_bundle


def _common_prefix_ratio(a: str, b: str) -> tuple[int, float]:
    common = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        common += 1
    return common, common / max(1, len(a))


def test_2027_nyse_holidays_rule72_dec31_and_official_fomc_rollover() -> None:
    hols_2027 = get_us_market_holidays(2027)
    assert date(2027, 1, 1) in hols_2027
    assert date(2027, 6, 18) in hols_2027  # Juneteenth observed Friday
    assert date(2027, 7, 5) in hols_2027  # Independence Day observed Monday
    assert date(2027, 11, 25) in hols_2027  # Thanksgiving
    assert date(2027, 12, 24) in hols_2027  # Christmas observed Friday
    # NYSE Rule 7.2: Jan 1, 2028 is Saturday -> Friday Dec 31, 2027 remains a full open trading day
    assert date(2027, 12, 31) not in hols_2027
    assert is_us_trading_day(date(2027, 12, 31)) is True
    assert get_market_close(date(2027, 12, 31)).hour == 16
    assert get_market_close(date(2027, 11, 26)).hour == 13  # Black Friday 2027 early close

    # Thursday 2026-12-31 21:30 ET: next day 2027-01-01 is NYD holiday -> OFF_HOURS (no phantom 23H night session)
    nye_night_utc = datetime(2026, 12, 31, 21, 30, tzinfo=TZ_ET).astimezone(timezone.utc)
    assert get_market_session(nye_night_utc) == "OFF_HOURS"
    assert is_cme_futures_open(nye_night_utc) is False
    assert is_us_equity_and_futures_closed(nye_night_utc) is True

    # Official 2027 FOMC schedule coverage (Jan 27, Mar 17 SEP, Oct 27 Strategy, Nov 17 SEP, no fake Dec 2027 FOMC)
    jan_now = datetime(2027, 1, 15, 15, 0, tzinfo=timezone.utc)
    jan_cal = build_holiday_safe_calendar(jan_now, [])
    assert any(ev.day == "2027-01-27" and "FOMC" in ev.title for ev in jan_cal)

    nov_now = datetime(2027, 11, 5, 15, 0, tzinfo=timezone.utc)
    nov_cal = build_holiday_safe_calendar(nov_now, [])
    assert any(ev.day == "2027-11-17" and "FOMC" in ev.title and "SEP" in ev.title for ev in nov_cal)

    dec_now = datetime(2027, 12, 3, 15, 0, tzinfo=timezone.utc)
    dec_cal = build_holiday_safe_calendar(dec_now, [])
    assert not any("FOMC" in ev.title and ev.day.startswith("2027-12") for ev in dec_cal)


def test_dec_to_jan_2027_year_rollover_in_news_recap_and_next_gate_sort() -> None:
    # 1) Late-Dec UTC wire (already Jan 1 in UTC+8) titled "【复盘】1月1日..." must NOT resolve to 2026-01-01 (364d old)
    assert _is_explicit_old_recap("【复盘】1月1日跨年流动性跟踪", date(2026, 12, 31)) is False
    assert _is_explicit_old_recap("【复盘】12月25日圣诞休市行情", date(2026, 12, 31)) is True

    # 2) Cross-year next_gate (12-31 -> 01-03) must NOT be sorted backwards into (01-03 -> 12-31)
    cross_year_gate = "12-31 16:00 ET 美股常规盘收盘 → 01-03 21:00 ET 美股23H夜盘恢复开盘"
    fixed_gate, changed = _sort_same_day_next_gate_segments(cross_year_gate)
    assert changed is False
    assert fixed_gate == cross_year_gate


def test_stale_futures_freshness_and_auditor_stale_ruler_scale_guard() -> None:
    # 1) Multi-day stale CME futures (ES=F from 4 trading days ago) in PRE_MARKET must be flagged stale
    wed_pre_utc = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)  # Wed 07:00 ET PRE_MARKET
    stale_es = QuoteItem(
        sym="ES=F",
        name="标普500期货",
        price=6050.0,
        chg=0.1,
        tsUtc="2026-12-10T21:00:00Z",  # Previous Thursday (>2 missed trading days)
    )
    is_fresh, has_ts, reason = classify_quote_freshness(
        stale_es,
        now_utc=wed_pre_utc,
        market_session="PRE_MARKET",
    )
    assert is_fresh is False and has_ts is True
    assert "滞后" in reason

    # 2) Auditor stale-quote branch must reject split/cross-scale 240/190 levels on $859.81 stale quote
    now_utc = datetime(2026, 12, 18, 13, 0, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)
    gov = evaluate_governance_window(now_utc, has_prev_state=False)
    state = analyst.draft_to_state_response(analyst.build_deterministic_draft(bundle, None, gov), bundle, gov)

    target_sym = state.mainlines[0].anchor_sym
    q_orig = bundle.market.get_quote(target_sym)
    assert q_orig is not None
    q_stale = q_orig.model_copy(update={"price": 859.81, "tsUtc": "2026-12-10T21:00:00Z", "isStale": True})
    bundle.market.series_map[target_sym].quote = q_stale
    bundle.market.live = bundle.market.live.model_copy(
        update={
            "marketSession": "PRE_MARKET",
            "quotes": [q_stale if q.sym == target_sym else q for q in bundle.market.live.quotes],
        }
    )
    if hasattr(bundle.market, "_quote_index"):
        bundle.market._quote_index[target_sym] = q_stale

    mls = list(state.mainlines)
    mls[0] = mls[0].model_copy(
        update={
            "accel": 240.0,
            "flip": 190.0,
            "action": "突破 $240.00 加仓，跌破 $190.00 止损",
            "watch_points": "观察 $240.00 与 $190.00",
        }
    )
    repaired_state, report = audit_and_repair_state(state.model_copy(update={"mainlines": mls}), bundle)
    m0 = repaired_state.mainlines[0]
    assert m0.ruler_status == "stale_unverified"
    assert m0.flip is not None and m0.accel is not None
    assert 700.0 <= m0.flip < 859.81 < m0.accel <= 1050.0
    assert "$240.00" not in m0.action and "$190.00" not in m0.action
    assert any("跨量级失真" in r for r in report.repairs)


def test_deepseek_system_prompt_parity_across_modes_and_intraday_extended_prefix_cache() -> None:
    # 1) System message stays 100% byte-identical across flash, fast_event_mode, and pro thinking
    captured_calls: list[dict] = []
    sse_ok = [
        "data: " + json.dumps({"choices": [{"delta": {"content": "{}"}, "finish_reason": "length"}]}),
        "data: "
        + json.dumps(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 5200,
                    "prompt_tokens_details": {"cached_tokens": 3640},
                    "completion_tokens": 1100,
                    "total_tokens": 6300,
                },
            }
        ),
        "data: [DONE]",
    ]

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self):
            return iter(sse_ok)

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def stream(self, method, url, headers=None, json=None):
            captured_calls.append(json or {})
            return _FakeResp()

    with patch.object(httpx, "Client", _FakeClient):
        for mdl, ev_mode in (("deepseek-flash", False), ("deepseek-flash", True), ("deepseek-v4-pro", False)):
            with pytest.raises(ValueError):
                analyst._call_deepseek_sync("k", mdl, "BASE_BRIEFING", timeout_sec=5.0, fast_event_mode=ev_mode)

    sys_flash = captured_calls[0]["messages"][0]["content"]
    sys_event = captured_calls[1]["messages"][0]["content"]
    sys_pro = captured_calls[2]["messages"][0]["content"]
    assert sys_flash == sys_event == sys_pro
    assert len(sys_flash) < 7000
    assert captured_calls[0]["temperature"] == 0.2
    assert "【思考预算】" not in captured_calls[0]["messages"][1]["content"]
    assert captured_calls[2]["messages"][1]["content"].startswith("BASE_BRIEFING")
    assert "【思考预算】" in captured_calls[2]["messages"][1]["content"]

    # 2) INTRADAY cross-45m prefix cache parity even when SPY/NVDA intraday bar, BTC-USD, DXY & movers tick
    t1 = datetime(2026, 12, 18, 15, 5, tzinfo=timezone.utc)  # 10:05 ET INTRADAY
    t2 = t1 + timedelta(minutes=45)  # 10:50 ET INTRADAY
    b1 = _make_test_bundle(t1)
    b2 = _make_test_bundle(t2)
    today_iso = "2026-12-18"
    for b in (b1, b2):
        b.market.live = b.market.live.model_copy(update={"marketSession": "INTRADAY"})
        for ser in b.market.series_map.values():
            if ser.dates:
                ser.dates[-1] = today_iso
        b.primary.macro_proxies = build_macro_proxies(b.market, b.fetched_at_utc, b.primary.fred_metrics)

    # Mutate live intraday bar on SPY & NVDA, plus BTC-USD, DX-Y.NYB, and live screener movers on b2
    for sym, mult, new_chg, vol_mult in (("SPY", 1.006, 0.62, 1.15), ("NVDA", 0.961, -3.90, 1.85)):
        ser2 = b2.market.series_map.get(sym)
        if ser2 is not None and ser2.closes and ser2.quote is not None:
            new_px = round(ser2.closes[-1] * mult, 2)
            ser2.closes[-1] = new_px
            if ser2.highs:
                ser2.highs[-1] = max(ser2.highs[-1], new_px)
            if ser2.lows:
                ser2.lows[-1] = min(ser2.lows[-1], new_px)
            if ser2.volumes:
                ser2.volumes[-1] = ser2.volumes[-1] * vol_mult
            _set_quote_price(b2, sym, new_px, chg=new_chg)
    if b2.market.get_quote("BTC-USD") is not None:
        _set_quote_price(b2, "BTC-USD", (b2.market.get_quote("BTC-USD").price or 95000.0) + 640.0, chg=1.35)
    b1.market.movers = [ScreenerMover(sym="NVDA", name="NVIDIA", category="day_gainers", price=145.0, chg=2.1, volume=40_000_000)]
    b2.market.movers = [ScreenerMover(sym="NVDA", name="NVIDIA", category="day_losers", price=139.2, chg=-3.9, volume=75_000_000)]
    b2.primary.macro_proxies = build_macro_proxies(b2.market, t2, b2.primary.fred_metrics)

    d1 = evaluate_governance_window(t1, has_prev_state=True)
    d2 = evaluate_governance_window(t2, has_prev_state=True)
    prev_st = analyst.draft_to_state_response(analyst.build_deterministic_draft(b1, None, d1), b1, d1)

    ctx1 = analyst.build_research_context(b1, prev_st, d1)
    ctx2 = analyst.build_research_context(b2, prev_st, d2)

    # Section 4b stays 100% byte-identical across the two INTRADAY ticks, while NVDA's -3.90% warning lands in 4d
    sec4b_1 = ctx1[ctx1.index("=== 4b.") : ctx1.index("=== 7.")]
    sec4b_2 = ctx2[ctx2.index("=== 4b.") : ctx2.index("=== 7.")]
    assert sec4b_1 == sec4b_2
    assert "=== 4d." in ctx2 and "NVDA(盘中实时门控)" in ctx2 and "[单日急跌·禁写逆市/抗跌]" in ctx2
    # quality_movers lives inside 3b (after === 3b.), never inside 4c (before === 4.)
    assert ctx2.index("过滤仙股后的高流动性异动参考") > ctx2.index("=== 3b.")

    full_intra_1 = sys_flash + "\n\n" + ctx1
    full_intra_2 = sys_flash + "\n\n" + ctx2
    intra_common, intra_ratio = _common_prefix_ratio(full_intra_1, full_intra_2)
    assert intra_common > full_intra_1.index("=== 7."), "INTRADAY common prefix must span entire 4b block into Sec 7"
    assert intra_ratio >= 0.52, f"Expected >=52% INTRADAY prefix parity on synthetic fixture, got {intra_ratio:.1%}"

    # 3) NIGHT_SESSION / PRE_MARKET prefix parity stays >=65% even when BTC-USD ticks by $800
    tn1 = datetime(2026, 12, 18, 9, 5, tzinfo=timezone.utc)  # 04:05 ET PRE_MARKET
    tn2 = tn1 + timedelta(minutes=30)
    bn1 = _make_test_bundle(tn1)
    bn2 = _make_test_bundle(tn2)
    bn1.primary.macro_proxies = build_macro_proxies(bn1.market, tn1, bn1.primary.fred_metrics)
    if bn2.market.get_quote("BTC-USD") is not None:
        _set_quote_price(bn2, "BTC-USD", (bn2.market.get_quote("BTC-USD").price or 95000.0) + 825.0, chg=1.8)
    bn2.primary.macro_proxies = build_macro_proxies(bn2.market, tn2, bn2.primary.fred_metrics)
    # UI MacroDimItem still carries live BTC dollar figure
    sent_ui = next(p for p in bn2.primary.macro_proxies if p.chain_id == "sentiment")
    assert "BTC $" in sent_ui.feature

    dn1 = evaluate_governance_window(tn1, has_prev_state=True)
    dn2 = evaluate_governance_window(tn2, has_prev_state=True)
    ctx_n1 = analyst.build_research_context(bn1, prev_st, dn1)
    ctx_n2 = analyst.build_research_context(bn2, prev_st, dn2)
    # Section 7 in prompt strips duplicate live BTC spot tail so 10..8..4b..7..6..4c all stay byte-identical
    assert ctx_n1[ctx_n1.index("=== 7.") : ctx_n1.index("=== 4.")] == ctx_n2[ctx_n2.index("=== 7.") : ctx_n2.index("=== 4.")]
    full_ext_1 = sys_flash + "\n\n" + ctx_n1
    full_ext_2 = sys_flash + "\n\n" + ctx_n2
    ext_common, ext_ratio = _common_prefix_ratio(full_ext_1, full_ext_2)
    assert ext_common > full_ext_1.index("=== 4."), "Extended-hours common prefix must span 10, 8, 4b, 7, 6, 4c"
    assert ext_ratio >= 0.55, f"Expected >=55% extended-hours prefix parity with BTC ticking, got {ext_ratio:.1%}"


def test_weekend_and_2027_holiday_zero_token_gates_and_health_usage_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = SchedulerConfig(enabled=True)

    # 1) Global holiday Friday 2027-01-01 14:40 CST (06:40 UTC): cross_market_apac_close MUST skip
    nyd_apac_utc = datetime(2027, 1, 1, 6, 40, tzinfo=timezone.utc)
    synced_prev = nyd_apac_utc - timedelta(hours=2)
    prev_cn = synced_prev.astimezone(TZ_CN).strftime("%Y/%m/%d %H:%M:%S UTC+8")
    b_seed = _make_test_bundle(synced_prev)
    g_seed = evaluate_governance_window(synced_prev, has_prev_state=False)
    st_seed = analyst.draft_to_state_response(
        analyst.build_deterministic_draft(b_seed, None, g_seed), b_seed, g_seed
    ).model_copy(
        update={
            "serverSyncedAt": prev_cn,
            "history": [HistoryEntry(time=prev_cn.replace("/", "-")[:16] + " UTC+8", type="主线复盘", tone="sage", title="复盘", detail="ok")],
        }
    )
    status = ResearchRuntimeStatus(
        last_benchmarks={"NQ=F": 21500.0, "ES=F": 6050.0, "^TNX": 4.25, "^VIX": 15.5, "BTC-USD": 95000.0}
    )
    flat_hol_live = LiveResponse(
        updatedAt=nyd_apac_utc.astimezone(TZ_CN).strftime("%Y/%m/%d %H:%M:%S UTC+8"),
        updatedAtEt="01-01 01:40 ET",
        marketSession="HOLIDAY",
        count=5,
        quotes=[
            QuoteItem(sym="NQ=F", price=21500.0, chg=0.0, tsUtc=nyd_apac_utc.isoformat()),
            QuoteItem(sym="ES=F", price=6050.0, chg=0.0, tsUtc=nyd_apac_utc.isoformat()),
            QuoteItem(sym="^TNX", price=4.25, chg=0.0, tsUtc=nyd_apac_utc.isoformat()),
            QuoteItem(sym="^VIX", price=15.5, chg=0.0, tsUtc=nyd_apac_utc.isoformat()),
            QuoteItem(sym="BTC-USD", price=95800.0, chg=0.84, tsUtc=nyd_apac_utc.isoformat()),  # +0.84% sub-threshold BTC noise
        ],
    )
    crypto_wire = NewsResponse(
        updatedAt=nyd_apac_utc.astimezone(TZ_CN).strftime("%Y/%m/%d %H:%M:%S UTC+8"),
        count=1,
        items=[
            NewsItem(
                event_id="btc-sat-1",
                title="比特币短线涨超2.1%，突破96800美元关口",
                pubDate=(nyd_apac_utc - timedelta(minutes=3)).astimezone(TZ_CN).strftime("%Y-%m-%d %H:%M UTC+8"),
                source="华尔街见闻",
                tag="加密联动",
                link="https://wallstreetcn.com/live/btc1",
                importance=3,
            )
        ],
    )
    dec_nyd = evaluate_research_due(st_seed, status, nyd_apac_utc, cfg, live=flat_hol_live, news=crypto_wire)
    assert dec_nyd.should_run is False

    # 2) Saturday 2026-12-19 16:00 UTC (11:00 ET): +0.84% sub-1.2% BTC wiggle + importance=3 crypto wire -> idle_no_material_delta,
    #    whereas a real US macro tariff breaking wire STILL triggers breaking_wire_trigger immediately!
    sat_utc = datetime(2026, 12, 19, 16, 0, tzinfo=timezone.utc)
    st_sat = st_seed.model_copy(
        update={"serverSyncedAt": (sat_utc - timedelta(hours=7)).astimezone(TZ_CN).strftime("%Y/%m/%d %H:%M:%S UTC+8")}
    )
    sat_crypto_news = crypto_wire.model_copy(
        update={
            "updatedAt": sat_utc.astimezone(TZ_CN).strftime("%Y/%m/%d %H:%M:%S UTC+8"),
            "items": [
                crypto_wire.items[0].model_copy(
                    update={"pubDate": (sat_utc - timedelta(minutes=4)).astimezone(TZ_CN).strftime("%Y-%m-%d %H:%M UTC+8")}
                )
            ],
        }
    )
    sat_live = flat_hol_live.model_copy(
        update={
            "updatedAt": sat_utc.astimezone(TZ_CN).strftime("%Y/%m/%d %H:%M:%S UTC+8"),
            "marketSession": "OFF_HOURS",
        }
    )
    dec_sat_crypto = evaluate_research_due(st_sat, status, sat_utc, cfg, live=sat_live, news=sat_crypto_news)
    assert dec_sat_crypto.should_run is False and dec_sat_crypto.reason == "idle_no_material_delta"

    sat_macro_news = NewsResponse(
        updatedAt=sat_utc.astimezone(TZ_CN).strftime("%Y/%m/%d %H:%M:%S UTC+8"),
        count=1,
        items=[
            NewsItem(
                event_id="us-tariff-sat-1",
                title="白宫宣布最新半导体关税豁免细则，美股芯片链获重大催化",
                pubDate=(sat_utc - timedelta(minutes=3)).astimezone(TZ_CN).strftime("%Y-%m-%d %H:%M UTC+8"),
                source="华尔街见闻",
                tag="宏观利率",
                link="https://wallstreetcn.com/live/tariff1",
                importance=3,
            )
        ],
    )
    dec_sat_macro = evaluate_research_due(st_sat, status, sat_utc, cfg, live=sat_live, news=sat_macro_news)
    assert dec_sat_macro.should_run is True and dec_sat_macro.reason == "breaking_wire_trigger"

    # 3) End-to-end llm_usage persistence into state.json build_meta & /api/health llmUsage + 0-token fp-cache reuse
    import src.server as server_mod

    t0 = datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc)  # Saturday OFF_HOURS
    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-ds-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("DESK_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DESK_ENABLE_RED_TEAM_VERIFIER", "0")

    b0 = _make_calm_intraday_bundle(t0)
    b0.market.live = b0.market.live.model_copy(update={"marketSession": "OFF_HOURS"})
    draft0 = analyst.build_deterministic_draft(b0, None, evaluate_governance_window(t0, has_prev_state=False))

    def _fake_ds_with_usage(api_key: str, model_name: str, prompt: str, timeout_sec: float = 35.0, **kwargs):
        sink = analyst._LLM_USAGE_SINK_CTX.get()
        if isinstance(sink, dict):
            sink.update(
                {
                    "engine": "deepseek",
                    "model": model_name,
                    "fp_cache_reused": False,
                    "prompt_tokens": 5400,
                    "prompt_cache_hit_tokens": 3780,
                    "prompt_cache_miss_tokens": 1620,
                    "cache_hit_ratio": 0.7,
                    "completion_tokens": 1250,
                    "total_tokens": 6650,
                }
            )
        return draft0

    monkeypatch.setattr(analyst, "_call_deepseek_sync", _fake_ds_with_usage)
    state_path = tmp_path / "state.json"
    res0 = asyncio.run(run_research_cycle(b0, state_path=state_path, persist=True, use_llm=True, enable_verifier=False))
    assert res0.state.build_meta is not None
    u0 = res0.state.build_meta["llm_usage"]
    assert u0["prompt_tokens"] == 5400 and u0["prompt_cache_hit_tokens"] == 3780 and u0["cache_hit_ratio"] == 0.7

    # Next weekend tick (+30m) with +3.2% (>2.7%, <4.5%) Saturday BTC move & pure-crypto importance=3 wire -> MUST reuse 0-token fp-cache!
    t1 = t0 + timedelta(minutes=30)
    b1 = _make_calm_intraday_bundle(t1)
    b1.market.live = b1.market.live.model_copy(update={"marketSession": "OFF_HOURS"})
    btc0 = b0.market.get_quote("BTC-USD").price
    assert btc0 is not None
    _set_quote_price(b1, "BTC-USD", round(btc0 * 1.032, 2), chg=3.2)
    b1.news.research_items.insert(
        0,
        RawWireItem(
            event_id="sat-btc-fp-1",
            title="比特币周末突破关口涨超3%",
            summary="加密市场波动",
            tag="加密联动",
            source="华尔街见闻",
            tier="media",
            lang="zh",
            pub_date_cn=(t1 - timedelta(minutes=2)).astimezone(TZ_CN).strftime("%Y-%m-%d %H:%M UTC+8"),
            pub_dt_utc=t1 - timedelta(minutes=2),
            link="https://wallstreetcn.com/live/sat-btc-fp",
            importance=3,
        ),
    )
    res1 = asyncio.run(run_research_cycle(b1, state_path=state_path, persist=True, use_llm=True, enable_verifier=False))
    assert res1.model_used.endswith("+fp-cache")
    u1 = res1.state.build_meta["llm_usage"]
    assert u1["fp_cache_reused"] is True and u1["total_tokens"] == 0
    assert u1["last_real_call"]["prompt_cache_hit_tokens"] == 3780

    # A true >=4.5% (+5.1%) weekend BTC liquidity shock MUST break fp-cache
    b2_shock = _make_calm_intraday_bundle(t1)
    b2_shock.market.live = b2_shock.market.live.model_copy(update={"marketSession": "OFF_HOURS"})
    _set_quote_price(b2_shock, "BTC-USD", round(btc0 * 1.051, 2), chg=5.1)
    ok_btc_shock, reason_btc_shock = analyst.should_reuse_prev_llm_synthesis(
        b2_shock,
        res1.state,
        evaluate_governance_window(t1, has_prev_state=True),
        gate_path=tmp_path / "llm_synthesis_gate.json",
    )
    assert ok_btc_shock is False and ("BTC-USD" in reason_btc_shock)

    server_mod.reset_server_caches()
    client = TestClient(server_mod.app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h_json = r_health.json()
    assert h_json["llmUsage"]["fp_cache_reused"] is True
    assert h_json["llmUsage"]["last_real_call"]["cache_hit_ratio"] == 0.7
