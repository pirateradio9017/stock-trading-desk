"""Regression tests for causal depth & ingestion upgrades (15m paths, catalyst discovery, macro calendar, tactical C1-C6, session inspections)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.config import TZ_ET, SymbolSpec
from src.ingestion.market_data import (
    ScreenerMover,
    SymbolSeries,
    _extract_15m_extended_and_path,
    discover_catalyst_symbols,
)
from src.ingestion.primary_sources import build_holiday_safe_calendar
from src.models.schemas import CalendarEvent, CandidateItem, QuoteItem
from src.research import (
    build_deterministic_draft,
    evaluate_governance_window,
    evolve_state,
    run_research_cycle,
)
from src.research.analyst import SynthesisOutput, draft_to_state_response
from tests.test_research import _make_test_bundle


def test_extract_15m_recovers_2000_et_postmarket_after_midnight() -> None:
    spec = SymbolSpec("SNOW", "Snowflake", "equity_software")
    series = SymbolSeries(
        spec=spec,
        dates=["2026-12-01", "2026-12-02"],
        closes=[295.0, 298.73],
        quote=QuoteItem(
            sym="SNOW",
            name="Snowflake",
            price=298.73,
            chg=1.26,
            ahPrice=None,
            ahChg=None,
            r5=2.1,
            r20=6.4,
            source="yahoo_v8",
            tsUtc="2026-12-02T21:00:00Z",
        ),
    )
    ts_1615 = int(datetime(2026, 12, 2, 16, 15, tzinfo=TZ_ET).timestamp())
    ts_1945 = int(datetime(2026, 12, 2, 19, 45, tzinfo=TZ_ET).timestamp())
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [ts_1615, ts_1945],
                    "indicators": {
                        "quote": [
                            {
                                "low": [305.0, 318.0],
                                "high": [315.0, 323.5],
                                "close": [312.0, 320.6],
                            }
                        ]
                    },
                }
            ]
        }
    }
    now_asian_morning = datetime(2026, 12, 3, 5, 30, tzinfo=timezone.utc)
    ah_px, ah_chg, ext_note, path_note = _extract_15m_extended_and_path(
        "SNOW",
        payload,
        series,
        market_session="OFF_HOURS",
        now_utc=now_asian_morning,
    )
    assert ah_px == 320.6
    assert ah_chg == 7.32
    assert ext_note is not None and "20:00盘后终盘 $320.60 (+7.32%" in ext_note
    assert path_note is None


def test_extract_15m_futures_deep_v_reversal_path() -> None:
    spec = SymbolSpec("NQ=F", "纳指100期货", "futures")
    series = SymbolSeries(
        spec=spec,
        dates=["2026-12-02", "2026-12-03"],
        closes=[20985.0, 21000.0],
        quote=QuoteItem(
            sym="NQ=F",
            name="纳指100期货",
            price=21000.0,
            chg=0.07,
            source="yahoo_v8",
            tsUtc="2026-12-03T05:00:00Z",
        ),
    )
    base_ts = int(datetime(2026, 12, 2, 18, 0, tzinfo=TZ_ET).timestamp())
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [base_ts + i * 900 for i in range(5)],
                    "indicators": {
                        "quote": [
                            {
                                "low": [20920.0, 20752.0, 20840.0, 20960.0, 20990.0],
                                "high": [20960.0, 20820.0, 20910.0, 21005.0, 21015.0],
                                "close": [20930.0, 20760.0, 20890.0, 20995.0, 21000.0],
                            }
                        ]
                    },
                }
            ]
        }
    }
    _, _, ext_note, path_note = _extract_15m_extended_and_path(
        "NQ=F",
        payload,
        series,
        market_session="OFF_HOURS",
        now_utc=datetime(2026, 12, 3, 5, 30, tzinfo=timezone.utc),
    )
    assert ext_note is None
    assert path_note is not None
    assert "深V翻红" in path_note


def test_discover_catalyst_symbols_extracts_wires_and_movers() -> None:
    existing = {"NVDA", "TSM", "SNOW", "CRM"}
    wires = [
        "C3.ai 盘后暴跌18%：订阅收入不及预期，管理层下调全年指引",
        "云安全龙头 Netskope 财报超预期盘后大涨11%，甲骨文 (ORCL) 同步走高；美联储 (FED) 官员发表讲话",
    ]
    movers = [
        ScreenerMover(category="day_gainers", sym="IOT", name="Samsara Inc.", price=48.5, chg=12.4),
        ScreenerMover(category="day_gainers", sym="PENNY", name="Tiny Corp", price=1.2, chg=45.0),
    ]
    specs = discover_catalyst_symbols(existing, wires, movers, max_count=6)
    syms = [s.sym for s in specs]
    assert "AI" in syms
    assert "NTSK" in syms
    assert "ORCL" in syms
    assert "IOT" in syms
    assert "FED" not in syms
    assert "PENNY" not in syms


def test_calendar_merges_live_usd_macro_events() -> None:
    now_utc = datetime(2026, 12, 3, 5, 0, tzinfo=timezone.utc)
    live_ev = [
        CalendarEvent(
            day="2026-12-03",
            time="10:00 ET",
            title="ISM Services PMI",
            tag="宏观实时日历",
            tone="terra",
            desc="市场预期 54.5 · 前值 56.0（USD 高波动数据）",
            source_url="https://www.forexfactory.com/calendar",
        )
    ]
    events = build_holiday_safe_calendar(now_utc, [], live_macro_events=live_ev)
    assert any("ISM Services PMI" in ev.title for ev in events)


def test_evolve_state_preserves_tactical_candidates_and_session_inspection() -> None:
    rebal_utc = datetime(2026, 12, 2, 21, 35, tzinfo=timezone.utc)  # 16:35 ET rebalance window
    bundle = _make_test_bundle(rebal_utc)
    gov_open = evaluate_governance_window(rebal_utc, has_prev_state=False)
    draft0 = build_deterministic_draft(bundle, None, gov_open)
    note0 = (draft0.history_note.title, draft0.history_note.detail, draft0.history_note.lesson)
    state0 = evolve_state(draft_to_state_response(draft0, bundle, gov_open), None, gov_open, rebal_utc, bundle.market, history_note=note0)

    asian_utc = datetime(2026, 12, 3, 5, 30, tzinfo=timezone.utc)  # 00:30 ET OFF_HOURS_LOCK
    gov_lock = evaluate_governance_window(asian_utc, has_prev_state=True)
    assert gov_lock.allow_structural_rebalance is False

    anchor0 = state0.mainlines[0].anchor_sym
    draft1_obj = draft_to_state_response(draft0, bundle, gov_lock)
    draft1_obj.mainlines[0].stocks = f"{anchor0}:核心锚点(高利率压制需求), TLT:20Y+美债ETF(盘后终盘微涨)"
    draft1_obj.mainlines[0].status = "亚盘美债企稳但静待初请与ISM服务业PMI"
    draft1_obj.candidates[0] = CandidateItem(
        id="C1",
        tier="upgrade",
        tier_label="已晋升主攻",
        tone="sage",
        name="HBM4E存储高弹性龙头",
        linked_to="M1 AI 算力与半导体供应链",
        stocks="ITB:房屋建筑ETF(测试强势篮子)",
        r5=5.5,
        r20=11.2,
        plain="盘后终盘强力拉回叠加韩股存储大涨，印证HBM主线高景气。",
        rule="晋升条件：站稳$715；降级条件：跌破$690。",
        first_seen="2026-11-28",
        stale_days=0,
        history_log="12/03 盘后拉回并获韩股验证",
    )
    evolved1 = evolve_state(
        draft1_obj,
        state0,
        gov_lock,
        asian_utc,
        bundle.market,
        history_note=(
            "亚盘韩台存储代工狂飙拉翻期指",
            "韩国与台湾存储代工大涨对冲参议院听证扰动，维持主线骨架。",
            "区分单一公司监管风险与底层产业链真实资本开支景气。",
        ),
    )
    assert "高利率压制需求" in evolved1.mainlines[0].stocks
    assert "静待初请与ISM服务业PMI" in evolved1.mainlines[0].status
    assert evolved1.history[0].type == "亚盘/夜盘巡检"


def test_run_research_cycle_preserves_llm_candidates_instead_of_overwriting(tmp_path: Path) -> None:
    now_utc = datetime(2026, 12, 3, 5, 30, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc)
    gov = evaluate_governance_window(now_utc, has_prev_state=False)
    draft0 = build_deterministic_draft(bundle, None, gov)
    llm_state = draft_to_state_response(draft0, bundle, gov)
    llm_state.candidates = [
        CandidateItem(
            id=f"C{i}",
            tier="watch" if i == 3 else ("demote" if i == 5 else "upgrade"),
            tier_label="并购折价观察" if i == 3 else ("降级淘汰席" if i == 5 else "已晋升主攻"),
            tone="ochre" if i == 3 else ("terra" if i == 5 else "sage"),
            name=f"战术观察席{i}",
            linked_to=llm_state.mainlines[0].id + " " + llm_state.mainlines[0].title,
            stocks="AAPL:苹果(并购套利观察)" if i == 3 else ("LITE:Lumentum(回撤淘汰观察)" if i == 5 else "ITB:房屋建筑ETF(强势主攻)"),
            r5=1.2 if i == 3 else (-13.0 if i == 5 else 5.5),
            r20=3.8 if i == 3 else (-40.0 if i == 5 else 11.2),
            plain="受收购方换股摊薄影响头顶并购封顶价，维持观察。",
            rule="突破封顶价或换股比例上调再评估；跌破前低剔除。",
            first_seen="2026-12-01",
            stale_days=0,
            history_log="12/01换股并购 -> 12/02盘后维持观察",
        )
        for i in range(1, 7)
    ]
    fake_outcome = SynthesisOutput(
        draft_state=llm_state,
        history_note=("战术复盘测试", "保留LLM生成的战术观察席位。", "避免机械轮动模板覆盖换股与听证风控席位。"),
        model_used="deepseek-v4-pro",
        engine_mode="deepseek",
    )
    with patch("src.research.synthesize_research_state", new=AsyncMock(return_value=fake_outcome)):
        result = asyncio.run(
            run_research_cycle(
                bundle,
                state_path=tmp_path / "state.json",
                force_rebalance=True,
                use_llm=True,
                persist=False,
            )
        )
    assert result.state.candidates[2].name == "战术观察席3"
    assert result.state.candidates[2].tier_label == "并购折价观察"
    assert result.state.candidates[4].tier_label == "降级淘汰席"
    assert "换股摊薄" in result.state.candidates[2].plain


def test_setup_structural_rr_postmarket_veto_and_coherent_portfolio_sizing() -> None:
    from src.ingestion.market_data import EquityValuation
    from src.research.setups import build_setups

    now_utc = datetime(2026, 11, 27, 5, 30, tzinfo=timezone.utc)
    bundle = _make_test_bundle(now_utc, vix_price=17.5)
    gov = evaluate_governance_window(now_utc, has_prev_state=False)
    draft0 = build_deterministic_draft(bundle, None, gov)
    st = draft_to_state_response(draft0, bundle, gov)

    # 1) AVGO rallying near 20d high ($340 vs 20d range $291..$364) with 52w high $495:
    # must use structural support & recovery target (R:R >= 1.8), NOT old 20d box R:R 0.49!
    avgo_ser = bundle.market.series_map["AVGO"]
    n_days = len(avgo_ser.dates)
    avgo_closes = [round(310.0 + (i % 7) * 4.5, 2) for i in range(n_days - 20)] + [
        291.53, 298.0, 305.0, 312.0, 318.0, 322.0, 325.0, 328.0, 331.0, 335.0,
        364.36, 355.0, 348.0, 332.0, 329.0, 334.0, 338.0, 342.0, 341.8, 340.36,
    ]
    bundle.market.series_map["AVGO"] = SymbolSeries(
        spec=avgo_ser.spec,
        dates=avgo_ser.dates,
        closes=avgo_closes,
        quote=QuoteItem(
            sym="AVGO", name="博通", price=340.36, chg=-0.44, ahPrice=336.18, ahChg=-1.23,
            r5=13.05, r20=2.48, tsUtc="2026-12-02T21:00:00Z",
        ),
        high_52w=495.0,
    )
    bundle.market.valuations["AVGO"] = EquityValuation(
        forward_pe=17.24,
        historical_forward_pe=(34.47, 36.1, 32.8, 35.0),
        source_url="https://finance.yahoo.com/quote/AVGO/key-statistics/",
    )

    # 2) CRM suffering -10.7% post-market earnings crash -> MUST be locked to 0% avoid Tier D!
    crm_spec = SymbolSpec("CRM", "Salesforce", "equity_software")
    crm_closes = [round(182.0 + (i % 9) * 5.0, 2) for i in range(n_days - 1)] + [192.37]
    bundle.market.series_map["CRM"] = SymbolSeries(
        spec=crm_spec,
        dates=avgo_ser.dates,
        closes=crm_closes,
        quote=QuoteItem(
            sym="CRM", name="Salesforce", price=192.37, chg=0.5, ahPrice=171.79, ahChg=-10.70,
            r5=-0.46, r20=-13.42, tsUtc="2026-12-02T21:00:00Z",
        ),
        high_52w=269.11,
    )

    # 3) Unvetted random screener catalyst stock (SMMT) must NOT pollute setup board unless explicitly picked
    bundle.market.series_map["SMMT"] = SymbolSeries(
        spec=SymbolSpec("SMMT", "Summit Therapeutics", "equity_catalyst"),
        dates=avgo_ser.dates,
        closes=[round(20.0 + i * 0.15, 2) for i in range(n_days)],
        quote=QuoteItem(sym="SMMT", name="Summit", price=28.0, chg=9.5, r5=18.0, r20=25.0, tsUtc="2026-12-02T21:00:00Z"),
        high_52w=32.0,
    )

    hints = {
        "AVGO": {
            "role_label": "核心重仓",
            "alloc_pct": 15,
            "valuation_tag": "低估安全垫 (17.2x 远期PE / 定制ASIC龙头)",
            "catalyst_thesis": "盘后终盘企稳$336.18，韩台半导体飙升印证零监管摩擦定制ASIC核心价值。",
        },
        "AAPL": {
            "role_label": "重仓首选",
            "alloc_pct": 12,
            "valuation_tag": "稳健现金流底座",
            "catalyst_thesis": "稳站BBI上方提供科技权重安全垫。",
        },
        "CRM": {
            "role_label": "0% 规避 / 财报破位",
            "alloc_pct": 0,
            "valuation_tag": "财报破位警示 (盘后暴跌10.7%)",
            "catalyst_thesis": "盘后暴跌10.70%至$171.79，企业预算向数据云迁移，严禁左侧抄底。",
        },
    }
    setups = build_setups(
        st.mainlines,
        bundle.market,
        macro_budget_pct=75,
        llm_setup_hints=hints,
        target_portfolio_pct=70,
    )
    syms = {s.symbol for s in setups}
    assert "SMMT" not in syms

    avgo_s = next(s for s in setups if s.symbol == "AVGO")
    assert avgo_s.reward_risk is not None and avgo_s.reward_risk >= 1.8
    assert avgo_s.position_pct > 0
    assert "核心重仓" in avgo_s.position_label
    assert avgo_s.valuation_score is not None and avgo_s.valuation_score >= 80

    crm_s = next(s for s in setups if s.symbol == "CRM")
    assert crm_s.category == "avoid"
    assert crm_s.conviction_tier == "D"
    assert crm_s.position_pct == 0.0
    assert "0%" in crm_s.position_label

    active = [s for s in setups if s.position_pct > 0]
    total_pct = int(round(sum(s.position_pct for s in setups)))
    assert len(active) >= 1
    assert 0 < total_pct <= 70
    for s in active:
        if s.risk_guide is not None and s.risk_guide.risk_cap_notional_pct is not None:
            assert s.position_pct <= s.risk_guide.risk_cap_notional_pct + 1e-9
            assert s.risk_guide.allocated_notional_pct == s.position_pct

