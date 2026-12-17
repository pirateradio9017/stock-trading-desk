"""先红后绿回归测试：针对线上 99a206fc771aace4 独立复测发现的 2 个跨层边界微瑕。

覆盖：
1. 在榜主线绑定标的（mainline_binding_status == "BOUND"，如 ORCL 绑定 M5）确定性豁免
   候选淘汰席（demote）跨池误伤（既不触发 force_avoid，也不触发 所属板块列降级席·防补跌封顶(≤65)
   与 ABOVE_ENTRY_ZONE_WAIT 状态降级）；而无主线背书的独立标的（UNBOUND_STANDALONE，如 BIIB）
   正常触发降级席封顶（build_setups + auditor 双重验证）。
2. 远期 PE 单次跳变（SSOT 同源判定）上游断源 + 语义指纹失效 + 下游主线/Meta 净化：
   - SSOT 判定与 setups.py 无近期财报/无拆股单次 >40% 跳变逻辑完全同源；
   - analyst.build_research_context 隐藏异常 forward_pe 与折价率，替换为「远期PE口径跳变待核（禁引折价）」，
     同时清洗上期主线骨架中的残留脏估值；
   - _extract_llm_gate_snapshot 与 should_reuse_prev_llm_synthesis 纳入 pe_jump_anomaly 标记，避免命中旧缓存；
   - auditor.audit_and_repair_state 对 mainlines[]（chain/plain/summary/status/watch_points/reasoning）
     及 meta 自动清洗残留异常 PE 数值与深折/极端折价/低估安全垫表述，且不误伤正常估值标的。
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from src.ingestion.market_data import EquityValuation
from src.models.schemas import MainlineReasoning, MetaInfo, ResearchEvidence, WatchGate
from src.research.analyst import (
    _extract_llm_gate_snapshot,
    _save_llm_gate_record,
    build_research_context,
    should_reuse_prev_llm_synthesis,
)
from src.research.auditor import audit_and_repair_state
from src.research.setups import (
    DEMOTE_SECTOR_CAP_REASON,
    PE_JUMP_PROMPT_MASK,
    build_setups,
    detect_forward_pe_jump_anomaly,
)
from src.research.state_machine import GovernanceDecision
from test_fc18_deterministic_gates import (
    _make_bundle,
    _make_candidate,
    _make_mainline,
    _make_minimal_state,
    _make_quote,
    _make_series,
    _make_snapshot,
)


def _make_in_entry_zone_uptrend(base: float, step: float = 0.45) -> list[float]:
    """Build a healthy uptrend ending right near BBI/EMA support so execution_status == IN_ENTRY_ZONE."""
    closes = [base + i * step for i in range(56)]
    peak = closes[-1]
    # Gentle 4-bar pullback right onto short-term support without breaking trend or triggering ice_veto
    closes.extend([peak * 0.996, peak * 0.992, peak * 0.988, peak * 0.990])
    return [round(c, 4) for c in closes]


def _make_base_meta(anchor_sym: str = "COHR") -> MetaInfo:
    return MetaInfo(
        updated_at="12-16 16:35 ET",
        updated_at_short="12-16 16:35 ET",
        updatedAt="12-16 16:35 ET",
        badge="盘后复盘",
        headline="主线分化，光模块与云基建领跑",
        plain_guide=f"重点跟踪 {anchor_sym} 与主线防守位。",
        market_brief="1. 科技股结构轮动；2. 美债收益率平稳；3. 资金向景气主线集中。",
        next_gate="明日 09:30 ET 开盘确认",
        regime="结构轮动",
        stance="当前配置 15%（COHR 12%、ORCL 3%）",
        vix_note="温和",
        tnx_note="平稳",
        btc_note="震荡",
        self_review="ok",
        brief_session="AFTER_HOURS",
        watch_gates=[WatchGate(symbol=anchor_sym, op="hold_above", level=104.0)],
    )


def _make_decision(session: str = "AFTER_HOURS") -> GovernanceDecision:
    return GovernanceDecision(
        window="OFF_HOURS",
        market_session=session,  # type: ignore[arg-type]
        allow_structural_rebalance=False,
        is_holiday=False,
        holiday_name=None,
        reason="常规跟踪窗口",
        badge_suffix="盘后监控",
    )


def _make_full_bundle(market):
    b = _make_bundle(market)
    if not hasattr(b.primary, "apac_eu_summary"):
        b.primary.apac_eu_summary = {}
    if not hasattr(b.primary, "macro_events"):
        b.primary.macro_events = []
    return b


# ---------------------------------------------------------------------------
# 1. 在榜主线 BOUND 标的豁免候选淘汰席跨池误伤（setups + auditor）
# ---------------------------------------------------------------------------


def test_bound_mainline_stock_exempt_from_demote_sector_cap_while_standalone_capped():
    up_cohr = _make_in_entry_zone_uptrend(85.0, 0.45)
    up_orcl = _make_in_entry_zone_uptrend(155.0, 0.55)
    up_biib = _make_in_entry_zone_uptrend(150.0, 0.50)
    up_msft = _make_in_entry_zone_uptrend(410.0, 0.70)
    spy_c = [580.0 + i * 0.15 for i in range(60)]

    q_cohr = _make_quote("COHR", up_cohr[-1], chg=0.6, r5=3.8, r20=10.5, category="equity_optical")
    q_orcl = _make_quote("ORCL", up_orcl[-1], chg=0.5, r5=3.5, r20=9.8, category="equity_software")
    q_biib = _make_quote("BIIB", up_biib[-1], chg=0.5, r5=3.6, r20=10.2, category="equity_biotech")
    q_msft = _make_quote("MSFT", up_msft[-1], chg=0.4, r5=2.8, r20=7.5, category="equity_tech")
    q_spy = _make_quote("SPY", spy_c[-1], chg=0.2, r5=1.0, r20=2.5, category="index_etf")

    market = _make_snapshot(
        {
            "COHR": _make_series("COHR", up_cohr, category="equity_optical", quote=q_cohr),
            "ORCL": _make_series("ORCL", up_orcl, name="甲骨文", category="equity_software", quote=q_orcl),
            "BIIB": _make_series("BIIB", up_biib, name="百健制药", category="equity_biotech", quote=q_biib),
            "MSFT": _make_series("MSFT", up_msft, name="微软", category="equity_tech", quote=q_msft),
            "SPY": _make_series("SPY", spy_c, category="index_etf", quote=q_spy),
        },
        [q_cohr, q_orcl, q_biib, q_msft, q_spy],
        valuations={
            "COHR": EquityValuation(
                forward_pe=22.0,
                historical_forward_pe=(26.0, 27.0, 28.0),
                source_url="https://finance.yahoo.com/quote/COHR/key-statistics/",
            ),
            "ORCL": EquityValuation(
                forward_pe=21.0,
                historical_forward_pe=(25.0, 26.0, 27.0),
                source_url="https://finance.yahoo.com/quote/ORCL/key-statistics/",
            ),
            "BIIB": EquityValuation(
                forward_pe=12.0,
                historical_forward_pe=(16.0, 17.0, 18.0),
                source_url="https://finance.yahoo.com/quote/BIIB/key-statistics/",
            ),
            "MSFT": EquityValuation(
                forward_pe=28.0,
                historical_forward_pe=(31.0, 32.0, 33.0),
                source_url="https://finance.yahoo.com/quote/MSFT/key-statistics/",
            ),
        },
    )

    # ORCL 绑定在榜主线 M5；同时 C3（企业软件与AI应用, demote）把 ORCL 直接列进成分股，
    # C4（生物医药, demote）覆盖独立股 BIIB 所在生物医药板块。
    mls = [
        _make_mainline("M1", "高速光模块", "COHR", "COHR:相干", score=84, accel=125.0, flip=104.0),
        _make_mainline("M2", "标普基准", "SPY", "SPY:标普500", score=74, accel=615.0, flip=575.0),
        _make_mainline("M3", "光通信延伸", "COHR", "COHR:相干", score=72, accel=125.0, flip=104.0),
        _make_mainline("M4", "云平台生态", "MSFT", "MSFT:微软", score=70, accel=470.0, flip=430.0),
        _make_mainline(
            "M5",
            "AI云基建与数据库",
            "ORCL",
            "ORCL:甲骨文, MSFT:微软",
            score=76,
            accel=200.0,
            flip=170.0,
        ),
    ]
    cands = [
        _make_candidate("C1", "能源防御", "XLE:能源ETF, XOM:埃克森", tier="watch"),
        _make_candidate("C2", "电力基建", "XLU:公用事业, VST:瑞致达", tier="watch"),
        _make_candidate(
            "C3",
            "企业软件与AI应用",
            "CRM:赛富时, ORCL:甲骨文, SNOW:雪花",
            tier="demote",
            tier_label="降级淘汰席",
            tone="terra",
            r5=-5.2,
            r20=-11.0,
        ),
        _make_candidate(
            "C4",
            "生物医药",
            "XBI:生物科技ETF, MRNA:莫德纳, LLY:礼来",
            tier="demote",
            tier_label="降级淘汰席",
            tone="terra",
            r5=-6.8,
            r20=-13.2,
        ),
        _make_candidate("C5", "贵金属", "GLD:黄金ETF, GDX:金矿ETF", tier="watch"),
        _make_candidate("C6", "工业军工", "LMT:洛克希德, RTX:雷神", tier="watch"),
    ]

    setups = build_setups(
        mls,
        market,
        candidates=cands,
        llm_setup_hints={
            "ORCL": {"alloc_pct": 6.0, "catalyst_thesis": "云基建订单稳健，回踩均线承接。"},
            "BIIB": {"alloc_pct": 8.0, "catalyst_thesis": "形态温和修复，跟踪均线承接。"},
            "COHR": {"alloc_pct": 12.0, "catalyst_thesis": "高速光模块主线景气延续。"},
        },
    )
    by_sym = {s.symbol: s for s in setups}
    orcl = by_sym["ORCL"]
    biib = by_sym["BIIB"]

    # 1) build_setups: BOUND 主线股 ORCL 确定性豁免 demote 跨池封顶与强制 avoid
    assert orcl.mainline == "M5"
    assert orcl.mainline_binding_status == "BOUND"
    assert orcl.category != "avoid"
    assert DEMOTE_SECTOR_CAP_REASON not in orcl.cap_reasons
    assert orcl.conviction_score is not None and orcl.conviction_score > 65
    assert orcl.execution_status != "VETO_AVOID"

    # 2) build_setups: UNBOUND_STANDALONE 独立股 BIIB 正常触发降级席封顶
    assert biib.mainline == "INDEPENDENT"
    assert biib.mainline_binding_status == "UNBOUND_STANDALONE"
    assert DEMOTE_SECTOR_CAP_REASON in biib.cap_reasons
    assert biib.conviction_score is not None and biib.conviction_score <= 65
    assert biib.execution_status == "ABOVE_ENTRY_ZONE_WAIT"

    # 3) auditor 兜底一致性：BOUND ORCL 不被 auditor 二次误伤；未封顶的独立 BIIB 被 auditor 兜底封顶
    orcl_in_zone = orcl.model_copy(
        update={
            "execution_status": "IN_ENTRY_ZONE",
            "conviction_score": 78,
            "conviction_tier": "A",
            "cap_reasons": [],
        }
    )
    tampered_biib = biib.model_copy(
        update={
            "execution_status": "IN_ENTRY_ZONE",
            "conviction_score": 78,
            "conviction_tier": "A",
            "cap_reasons": [],
        }
    )
    st = _make_minimal_state(
        market,
        meta=_make_base_meta("COHR"),
        mainlines=mls,
        candidates=cands,
        setups=[by_sym["COHR"], orcl_in_zone, tampered_biib],
    )
    repaired, _ = audit_and_repair_state(st, _make_bundle(market))
    rep_by_sym = {s.symbol: s for s in repaired.setups}

    rep_orcl = rep_by_sym["ORCL"]
    assert DEMOTE_SECTOR_CAP_REASON not in rep_orcl.cap_reasons
    assert rep_orcl.conviction_score == 78
    assert rep_orcl.execution_status == "IN_ENTRY_ZONE"

    rep_biib = rep_by_sym["BIIB"]
    assert DEMOTE_SECTOR_CAP_REASON in rep_biib.cap_reasons
    assert rep_biib.conviction_score is not None and rep_biib.conviction_score <= 65
    assert rep_biib.execution_status == "ABOVE_ENTRY_ZONE_WAIT"


# ---------------------------------------------------------------------------
# 2. 远期 PE 单次跳变：Prompt 源头隐藏 + 语义指纹失效 + Auditor 主线/Meta 净化
# ---------------------------------------------------------------------------


def test_pe_jump_anomaly_upstream_prompt_mask_and_fingerprint_invalidation(tmp_path: Path):
    up_nvda = [130.0 + i * 0.2 for i in range(60)]
    up_mu = [95.0 + i * 0.3 for i in range(60)]
    spy_c = [580.0 + i * 0.15 for i in range(60)]

    q_nvda = _make_quote("NVDA", up_nvda[-1], chg=0.5, r5=2.2, r20=6.5, category="equity_ai")
    q_mu = _make_quote("MU", up_mu[-1], chg=0.7, r5=3.5, r20=9.0, category="equity_storage")
    q_spy = _make_quote("SPY", spy_c[-1], chg=0.2, r5=1.0, r20=2.5, category="index_etf")

    now_utc = datetime(2026, 12, 16, 21, 35, tzinfo=timezone.utc)
    smap = {
        "NVDA": _make_series("NVDA", up_nvda, name="英伟达", category="equity_ai", quote=q_nvda),
        "MU": _make_series("MU", up_mu, name="美光科技", category="equity_storage", quote=q_mu),
        "SPY": _make_series("SPY", spy_c, category="index_etf", quote=q_spy),
    }

    # 基线：NVDA 远期 PE 正常（12.9x vs 上期 13.0x，无单次跳变）
    market_clean = _make_snapshot(
        smap,
        [q_nvda, q_mu, q_spy],
        valuations={
            "NVDA": EquityValuation(
                forward_pe=12.9,
                historical_forward_pe=(13.0, 24.3, 24.5, 25.0),
                source_url="https://finance.yahoo.com/quote/NVDA/key-statistics/",
            ),
            "MU": EquityValuation(
                forward_pe=14.2,
                historical_forward_pe=(16.0, 17.5, 18.0),
                source_url="https://finance.yahoo.com/quote/MU/key-statistics/",
            ),
        },
        now_utc=now_utc,
        session="AFTER_HOURS",
    )

    # 异常：NVDA 远期 PE 单次跳变 12.9x -> 7.29x（-43.5%，无近期财报/拆股）
    market_jump = _make_snapshot(
        smap,
        [q_nvda, q_mu, q_spy],
        valuations={
            "NVDA": EquityValuation(
                forward_pe=7.29,
                historical_forward_pe=(12.9, 24.3, 24.5, 25.0),
                source_url="https://finance.yahoo.com/quote/NVDA/key-statistics/",
            ),
            "MU": EquityValuation(
                forward_pe=14.2,
                historical_forward_pe=(16.0, 17.5, 18.0),
                source_url="https://finance.yahoo.com/quote/MU/key-statistics/",
            ),
        },
        now_utc=now_utc,
        session="AFTER_HOURS",
    )

    mls = [
        _make_mainline("M1", "存储与HBM", "MU", "MU:美光科技", score=84, accel=125.0, flip=105.0),
        _make_mainline("M2", "标普基准", "SPY", "SPY:标普500", score=74, accel=615.0, flip=575.0),
        _make_mainline("M3", "AI算力芯片", "NVDA", "NVDA:英伟达, MU:美光科技", score=76, accel=155.0, flip=130.0).model_copy(
            update={
                "chain": "算力需求高增 | NVDA 7.3x对24.3x深折 | 资金回流头部芯片",
                "summary": "NVDA 7.3x对24.3x深折，市场关注算力景气延续。",
            }
        ),
        _make_mainline("M4", "存储延伸", "MU", "MU:美光科技", score=70, accel=125.0, flip=105.0),
        _make_mainline("M5", "宽基跟踪", "SPY", "SPY:标普500", score=65, accel=615.0, flip=575.0),
    ]
    cands = [_make_candidate(f"C{i}", f"候补{i}", "XLE:能源ETF, XOM:埃克森") for i in range(1, 7)]
    prev_state = _make_minimal_state(market_clean, meta=_make_base_meta("MU"), mainlines=mls, candidates=cands)

    # 0) SSOT 远期 PE 单次跳变判定同源性（无近期财报/拆股 -> anomaly；有近7日财报或拆股 -> 豁免）
    nvda_ser = smap["NVDA"]
    assert detect_forward_pe_jump_anomaly(market_jump.valuations["NVDA"], nvda_ser, date(2026, 12, 16)).is_anomaly is True
    assert detect_forward_pe_jump_anomaly(market_clean.valuations["NVDA"], nvda_ser, date(2026, 12, 16)).is_anomaly is False
    val_with_earnings = EquityValuation(
        forward_pe=7.29,
        historical_forward_pe=(12.9, 24.3, 24.5, 25.0),
        source_url="https://finance.yahoo.com/quote/NVDA/key-statistics/",
        earnings_day="2026-12-14",
    )
    assert detect_forward_pe_jump_anomaly(val_with_earnings, nvda_ser, date(2026, 12, 16)).is_anomaly is False

    # 1) 上游断源：build_research_context 隐藏 NVDA 的 7.3x 与中位折价，替换为中性提示；正常 MU 保留 PE=14.2x
    bundle_jump = _make_full_bundle(market_jump)
    bundle_clean = _make_full_bundle(market_clean)
    briefing = build_research_context(bundle_jump, prev_state, _make_decision("AFTER_HOURS"))

    nvda_sec4_lines = [ln for ln in briefing.splitlines() if "NVDA(英伟达):" in ln]
    assert nvda_sec4_lines, "Expected NVDA quote line in Section 4 briefing"
    assert PE_JUMP_PROMPT_MASK in nvda_sec4_lines[0]
    assert "7.3x" not in nvda_sec4_lines[0]
    assert "7.29" not in nvda_sec4_lines[0]
    assert "24.3" not in nvda_sec4_lines[0]

    # 上期主线骨架（Section 2）也不得把旧 NVDA 7.3x对24.3x深折 喂回给 LLM
    assert "NVDA 7.3x" not in briefing
    assert "7.3x对24.3x深折" not in briefing

    # 正常标的 MU 仍保留实测 PE=14.2x
    mu_sec4_lines = [ln for ln in briefing.splitlines() if "MU(美光科技):" in ln]
    assert mu_sec4_lines and "PE=14.2x" in mu_sec4_lines[0]

    # 2) 语义指纹：pe_jump_anomaly 纳入 fingerprint，并阻断旧缓存复用
    snap_clean = _extract_llm_gate_snapshot(bundle_clean, mainlines=mls)
    snap_jump = _extract_llm_gate_snapshot(bundle_jump, mainlines=mls)
    assert snap_clean["fingerprint"] != snap_jump["fingerprint"]
    assert snap_clean.get("pe_jump_anomaly_syms") == []
    assert snap_jump.get("pe_jump_anomaly_syms") == ["NVDA"]

    gate_file = tmp_path / "llm_synthesis_gate.json"
    _save_llm_gate_record(
        bundle_clean,
        engine_mode="deepseek",
        model_used="deepseek-chat",
        portfolio_pct=30,
        setup_hints={},
        mainlines=mls,
        gate_path=gate_file,
    )
    bundle_jump_later = _make_bundle(
        _make_snapshot(
            smap,
            [q_nvda, q_mu, q_spy],
            valuations=market_jump.valuations,
            now_utc=now_utc + timedelta(minutes=10),
            session="AFTER_HOURS",
        )
    )
    reuse_ok, reuse_reason = should_reuse_prev_llm_synthesis(
        bundle_jump_later,
        prev_state,
        _make_decision("AFTER_HOURS"),
        gate_path=gate_file,
    )
    assert reuse_ok is False
    assert "pe_jump_anomaly" in reuse_reason


def test_auditor_scrubs_pe_jump_anomaly_from_mainlines_and_meta_without_touching_clean_peers():
    up_nvda = [130.0 + i * 0.2 for i in range(60)]
    up_mu = [95.0 + i * 0.3 for i in range(60)]
    spy_c = [580.0 + i * 0.15 for i in range(60)]

    q_nvda = _make_quote("NVDA", up_nvda[-1], chg=0.5, r5=2.2, r20=6.5, category="equity_ai")
    q_mu = _make_quote("MU", up_mu[-1], chg=0.7, r5=3.5, r20=9.0, category="equity_storage")
    q_spy = _make_quote("SPY", spy_c[-1], chg=0.2, r5=1.0, r20=2.5, category="index_etf")

    market = _make_snapshot(
        {
            "NVDA": _make_series("NVDA", up_nvda, name="英伟达", category="equity_ai", quote=q_nvda),
            "MU": _make_series("MU", up_mu, name="美光科技", category="equity_storage", quote=q_mu),
            "SPY": _make_series("SPY", spy_c, category="index_etf", quote=q_spy),
        },
        [q_nvda, q_mu, q_spy],
        valuations={
            "NVDA": EquityValuation(
                forward_pe=7.29,
                historical_forward_pe=(12.9, 24.3, 24.5, 25.0),
                source_url="https://finance.yahoo.com/quote/NVDA/key-statistics/",
            ),
            "MU": EquityValuation(
                forward_pe=14.2,
                historical_forward_pe=(16.0, 17.5, 18.0),
                source_url="https://finance.yahoo.com/quote/MU/key-statistics/",
            ),
        },
    )

    dirty_m3 = _make_mainline(
        "M3",
        "AI算力芯片",
        "NVDA",
        "NVDA:英伟达, MU:美光科技",
        score=76,
        accel=155.0,
        flip=130.0,
    ).model_copy(
        update={
            "status": "[First_seen: 2026-12-10 | Score: 76] NVDA 7.3x对24.3x深折观察",
            "chain": "算力景气延续 | NVDA 7.3x对24.3x深折 | MU 14.2x较历史中位折价19%",
            "plain": "AI芯片分化，NVDA（远期PE 7.29x，极端折价）仍为核心观察锚。",
            "summary": "算力龙头估值已压至7.3x对24.3x深折，NVDA具备低估安全垫，MU 14.2x仍属合理折价。",
            "watch_points": "观察 NVDA 7.3x 低估安全垫处是否放量承接。",
            "reasoning": MainlineReasoning(
                hypothesis="NVDA 7.3x对24.3x深折支撑中线赔率。",
                confirmation="英伟达 7.29x 极端折价获右侧放量确认。",
                invalidation="若 NVDA 跌破防守位则低估安全垫逻辑失效。",
                uncertainty="需核实 NVDA 远期PE 7.3x 较中位折价是否受口径影响。",
                evidence=[
                    ResearchEvidence(
                        kind="market",
                        text="NVDA 7.3x对24.3x深折引发资金关注。",
                        source="Yahoo Finance",
                        as_of="2026-12-16",
                        source_url="https://finance.yahoo.com/quote/NVDA/key-statistics/",
                    )
                ],
            ),
        }
    )

    mls = [
        _make_mainline("M1", "存储与HBM", "MU", "MU:美光科技", score=84, accel=125.0, flip=105.0),
        _make_mainline("M2", "标普基准", "SPY", "SPY:标普500", score=78, accel=615.0, flip=575.0),
        dirty_m3,
        _make_mainline("M4", "存储延伸", "MU", "MU:美光科技", score=72, accel=125.0, flip=105.0),
        _make_mainline("M5", "宽基跟踪", "SPY", "SPY:标普500", score=66, accel=615.0, flip=575.0),
    ]
    cands = [_make_candidate(f"C{i}", f"候补{i}", "XLE:能源ETF, XOM:埃克森") for i in range(1, 7)]
    dirty_meta = _make_base_meta("MU").model_copy(
        update={
            "headline": "芯片分化，NVDA收复131.3前不追，7.3x较24.3x深折引关注",
            "plain_guide": "算力主线关注 NVDA（7.29x 极端折价），存储盯紧 MU。",
            "market_brief": "1. 算力龙头 NVDA 具备低估安全垫；2. 存储 MU 14.2x 温和折价；3. 美债平稳。",
        }
    )
    st = _make_minimal_state(market, meta=dirty_meta, mainlines=mls, candidates=cands)
    bundle = _make_bundle(market)

    repaired, report = audit_and_repair_state(st, bundle)
    m3 = next(m for m in repaired.mainlines if m.id == "M3")
    m3_blob = json.dumps(m3.model_dump(mode="json"), ensure_ascii=False)
    meta_blob = json.dumps(repaired.meta.model_dump(mode="json"), ensure_ascii=False)

    for forbidden in ("7.3x", "7.29", "深折", "极端折价", "低估安全垫"):
        assert forbidden not in m3_blob, f"Leaked {forbidden!r} in M3: {m3_blob}"
        assert forbidden not in meta_blob, f"Leaked {forbidden!r} in meta: {meta_blob}"

    # 替换为中性口径提示
    assert "远期PE口径跳变待核（禁引折价）" in m3.chain
    assert "远期PE口径跳变待核（禁引折价）" in m3.summary
    assert "远期PE口径跳变待核（禁引折价）" in repaired.meta.headline

    # 正常估值标的 MU 未被误伤
    assert "MU 14.2x" in m3.chain
    assert "MU 14.2x" in m3.summary
    assert "MU 14.2x" in repaired.meta.market_brief
    assert any("PE" in r or "口径跳变" in r for r in report.repairs)

    # 幂等性校验：二次审计不得再改写文案或重复报错
    repaired_again, report_again = audit_and_repair_state(repaired, bundle)
    m3_again = next(m for m in repaired_again.mainlines if m.id == "M3")
    assert m3_again.model_dump(mode="json") == m3.model_dump(mode="json")
    assert not any("口径跳变" in r for r in report_again.repairs)
