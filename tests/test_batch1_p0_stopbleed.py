from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from src.config import SymbolSpec
from src.ingestion.fast_live import extract_active_state_symbols
from src.ingestion.market_data import SymbolSeries
from src.models.schemas import (
    AnalyticsData,
    CalendarEvent,
    CandidateItem,
    HistoryEntry,
    LinkageStory,
    LinkageTrend,
    LiveResponse,
    MacroDimItem,
    MainlineItem,
    MainlineReasoning,
    MetaInfo,
    NewsItem,
    NewsResponse,
    QuoteItem,
    ResearchEvidence,
    StateResponse,
)
from src.research import load_scout_us_bridge
from src.research.auditor import audit_and_repair_state
from src.research.quant_signals import strip_mismatched_indicator_price_tags
from src.research.setups import _infer_mainline_for_symbol


def _make_minimal_bundle(
    *,
    now_utc: datetime,
    quotes: list[QuoteItem],
    series_map: dict[str, object] | None = None,
    news_items: list[NewsItem] | None = None,
    sec_filings: list[object] | None = None,
) -> SimpleNamespace:
    q_by_sym = {q.sym.upper(): q for q in quotes}
    live = LiveResponse(
        updatedAt="2026-12-16 20:00:00 UTC+8",
        updatedAtEt="12-16 07:00 ET",
        marketSession="PRE_MARKET",
        count=len(quotes),
        quotes=quotes,
    )
    market = SimpleNamespace(
        live=live,
        quotes=quotes,
        series_map=series_map or {},
        symbol_sparks={},
        spark_labels=[],
        valuations={},
        corr_labels=[],
        corr_matrix=[[1.0] * 6 for _ in range(6)],
        corr_samples=[[20] * 6 for _ in range(6)],
        rotation_assets=[],
        linkage_trend=LinkageTrend(),
        fetched_at_utc=now_utc,
        get_quote=lambda sym: q_by_sym.get(str(sym or "").upper()),
    )
    research_items = [
        SimpleNamespace(
            link=it.link,
            title=it.title,
            summary=it.summary,
            tag=it.tag,
            source=it.source,
            pub_dt_utc=now_utc,
        )
        for it in (news_items or [])
    ]
    news = SimpleNamespace(
        response=NewsResponse(
            updatedAt="2026-12-16 20:00:00 UTC+8",
            count=len(news_items or []),
            items=news_items or [],
        ),
        research_items=research_items,
    )
    primary = SimpleNamespace(
        sec_filings=sec_filings or [],
        edgar_stream=[],
        macro_proxies=[],
        calendar_events=[],
        sec_fundamentals={},
        macro_series=[],
        fred_metrics={},
    )
    return SimpleNamespace(fetched_at_utc=now_utc, market=market, news=news, primary=primary)


def _make_base_state(mainlines: list[MainlineItem], candidates: list[CandidateItem]) -> StateResponse:
    chain_ids = ("rate", "credit", "sentiment", "compute", "semi_demand")
    return StateResponse(
        serverSyncedAt="2026-12-16 20:00:00 UTC+8",
        meta=MetaInfo(
            updated_at="12-16 07:00 ET",
            updated_at_short="12-16 07:00 ET",
            badge="盘前",
            headline="盘前结构测试",
            regime="震荡分化",
            stance="主线观察",
            plain_guide="按规则验证主线与证伪边界。",
            next_gate="09:30 ET 常规开盘",
            market_brief="盘前测试简报",
            vix_note="VIX 20.0",
            tnx_note="10Y 4.20%",
            btc_note="BTC $95,000",
            self_review="待审计",
        ),
        mainlines=mainlines,
        candidates=candidates,
        linkage=[
            LinkageStory(pair="NVDA/TSM", corr="+0.82", tone="sage", why="算力与先进制程共振", signal="强同步"),
            LinkageStory(pair="MU/WDC", corr="+0.76", tone="sage", why="存储周期联动", signal="温和修复"),
            LinkageStory(pair="LITE/COHR", corr="+0.81", tone="sage", why="光模块高速互联", signal="催化驱动"),
            LinkageStory(pair="GLD/TNX", corr="-0.55", tone="slate", why="利率黄金负相关", signal="中性"),
        ],
        macro=[
            MacroDimItem(
                chain_id=cid,
                title=f"维度{i}",
                state="中性",
                wind="中性风向",
                score=55,
                plain="宏观观察",
                m1_label="指标1",
                m1_val="1.0",
                m1_sub="+0.0%",
                m2_label="指标2",
                m2_val="2.0",
                m2_sub="+0.0%",
            )
            for i, cid in enumerate(chain_ids, start=1)
        ],
        calendar=[
            CalendarEvent(
                day="2026-12-16",
                time="08:30 ET",
                title="美国零售销售",
                tag="宏观数据",
                tone="ochre",
                desc="关注消费韧性",
            )
        ],
        history=[
            HistoryEntry(
                time="2026-12-16 20:00 UTC+8",
                type="盘前",
                tone="slate",
                title="初始测试",
                detail="盘前状态基线",
            )
        ],
        analytics=AnalyticsData(),
    )


def test_t1_load_scout_us_bridge_default_ttl_covers_24h_premarket_gap(tmp_path: Path, monkeypatch) -> None:
    now_utc = datetime(2026, 12, 16, 12, 9, 0, tzinfo=timezone.utc)  # 07:09 ET
    gen_utc = now_utc - timedelta(hours=20.0)  # >18h legacy cutoff, <30h new default
    bridge = tmp_path / "scout_us_bridge.json"
    bridge.write_text(
        json.dumps(
            {
                "generated_at": gen_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "source": "stock-scout-desk",
                "picks": [{"symbol": "APP", "quality_grade": "A", "roe_pct": 152.0}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DESK_SCOUT_BRIDGE_PATH", str(bridge))
    monkeypatch.delenv("DESK_SCOUT_BRIDGE_MAX_AGE_HOURS", raising=False)

    items = load_scout_us_bridge(now_utc=now_utc)
    assert len(items) == 1
    assert items[0]["symbol"] == "APP"
    assert items[0]["quality_grade"] == "A"
    assert items[0]["observation_only"] is True
    assert items[0]["alloc_pct"] == 0.0

    # Still expires cleanly beyond 30h
    too_old = load_scout_us_bridge(now_utc=gen_utc + timedelta(hours=31.0))
    assert too_old == []


def test_t2_and_t3_auditor_scrubs_ghost_tickers_and_promotes_verified_evidence() -> None:
    now_utc = datetime(2026, 12, 16, 12, 9, 0, tzinfo=timezone.utc)
    ts_iso = (now_utc - timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    base_syms = [
        ("MU", 120.0), ("WDC", 70.0), ("STX", 100.0), ("AVGO", 230.0), ("MRVL", 90.0),
        ("LITE", 580.0), ("COHR", 240.0), ("NVDA", 140.0), ("TSM", 200.0), ("GLD", 250.0),
        ("QQQ", 500.0), ("SPY", 600.0), ("IONQ", 30.0), ("RGTI", 12.0), ("NC", 30.5),
    ]
    extra_syms = [(f"S{i}", 50.0 + i) for i in range(1, 16)]
    quotes = [
        QuoteItem(sym=s, name=s, price=p, chg=1.2, r5=2.0, r20=5.0, source="cnbc", tsUtc=ts_iso)
        for s, p in (*base_syms, *extra_syms)
    ]
    q_map = {q.sym: q for q in quotes}
    series_map = {
        "NC": SymbolSeries(spec=SymbolSpec("NC", "NACCO", "equity_catalyst"), dates=[], closes=[], quote=q_map["NC"]),
        "MU": SymbolSeries(spec=SymbolSpec("MU", "美光科技", "equity_ai"), dates=[], closes=[], quote=q_map["MU"]),
        "LITE": SymbolSeries(spec=SymbolSpec("LITE", "Lumentum", "equity_optical"), dates=[], closes=[], quote=q_map["LITE"]),
    }
    unrelated_wire = NewsItem(
        event_id="wscn-3216240",
        title="海外宏观资金面早盘观察",
        summary="全球债市波动小幅收敛",
        tag="宏观快讯",
        source="华尔街见闻",
        pubDate="2026-12-16 19:50 UTC+8",
        link="https://wallstreetcn.com/livenews/3216240",
    )
    lite_sec_url = "https://www.sec.gov/Archives/edgar/data/1633978/000163397826000012/lite-425.htm"
    lite_sec = SimpleNamespace(
        sym="LITE",
        company="Lumentum Holdings Inc.",
        form="425",
        filing_date="2026-12-15",
        items="Rule 425 optical interconnect merger filing",
        url=lite_sec_url,
        excerpt="Lumentum Holdings Inc. optical transceiver and high-speed laser interconnect update.",
    )
    bundle = _make_minimal_bundle(
        now_utc=now_utc,
        quotes=quotes,
        series_map=series_map,
        news_items=[unrelated_wire],
        sec_filings=[lite_sec],
    )

    def _ml(
        idx: int,
        title: str,
        anchor: str,
        stocks: str,
        source_url: str,
        ev: list[ResearchEvidence] | None = None,
    ) -> MainlineItem:
        px = dict(base_syms).get(anchor, 100.0)
        return MainlineItem(
            id=f"M{idx}",
            title=title,
            score=72,
            status="核心主线",
            action="重点跟踪",
            action_tone="sage",
            anchor_sym=anchor,
            accel=round(px * 1.04, 2),
            flip=round(px * 0.96, 2),
            stocks=stocks,
            chain="产业催化落地 | 龙头订单确认 | 量价结构跟进",
            plain=f"{title}围绕 {anchor} 推进。",
            summary=f"{title} 核心催化与资金跟踪。",
            watch_points=f"观察 {anchor} 关键位得失。",
            source_url=source_url,
            spark=[100.0] * 11,
            first_seen="2026-12-16",
            reasoning=MainlineReasoning(
                hypothesis=f"{anchor} 催化兑现",
                confirmation=f"{anchor} 放量突破",
                invalidation=f"{anchor} 跌破防守位",
                uncertainty="宏观波动",
                evidence=ev or [],
            ),
        )

    mainlines = [
        _ml(1, "存储与数据中心硬件", "MU", "MU:美光主攻, WDC:数据中心强腿, NC:量价否决观察腿", unrelated_wire.link),
        _ml(2, "芯片设计与定制算力", "AVGO", "AVGO:定制ASIC龙头, MRVL:互连弹性腿", unrelated_wire.link),
        _ml(
            3,
            "光模块与高速互联",
            "LITE",
            "LITE:光通信并购催化, COHR:高速光模块龙头",
            unrelated_wire.link,
            ev=[
                ResearchEvidence(
                    kind="filing",
                    text="Lumentum 提交 Rule 425 光互联相关申报文件",
                    source="SEC EDGAR 425",
                    as_of="2026-12-15",
                    source_url=lite_sec_url,
                )
            ],
        ),
        _ml(4, "晶圆制造与算力龙头", "NVDA", "NVDA:算力总锚, TSM:先进制程龙头", unrelated_wire.link),
        _ml(5, "黄金避险对冲", "GLD", "GLD:黄金ETF, SPY:大盘对照", unrelated_wire.link),
    ]
    candidates = [
        CandidateItem(
            id=f"C{i}",
            name="量子计算与加密安全" if i == 3 else f"候补主题{i}",
            tier="watch",
            tier_label="观察",
            tone="slate",
            linked_to="独立观察",
            stocks="IONQ:量子锚, IQMX:幻觉微盘股" if i == 3 else "QQQ:纳指ETF, SPY:标普ETF",
            r5=1.0,
            r20=2.0,
            plain="等待信号确认",
            rule="放量站稳均线再观察",
            first_seen="2026-12-16",
            history_log="2026-12-16 纳入观察",
        )
        for i in range(1, 7)
    ]

    repaired, report = audit_and_repair_state(_make_base_state(mainlines, candidates), bundle, prev_state=None)

    # T2: NC stripped from M1 and IQMX stripped from C3
    assert "NC:" not in repaired.mainlines[0].stocks
    assert "MU:" in repaired.mainlines[0].stocks
    assert "IQMX:" not in repaired.candidates[2].stocks
    assert "IONQ:" in repaired.candidates[2].stocks
    assert any("NC" in r for r in report.repairs)
    assert any("IQMX" in r for r in report.repairs)

    # T3: M3 automatically promoted from unrelated wire to verified LITE SEC Rule 425 filing
    m3 = repaired.mainlines[2]
    assert m3.source_url == lite_sec_url
    assert m3.citation_audit is not None
    assert m3.citation_audit.claim_support == "company_catalyst_supported"

    # T2 second line of defense: fast_live never promotes unknown tickers from mainlines/candidates
    dyn_syms = extract_active_state_symbols(
        {
            "setups": [{"symbol": "APP"}],
            "mainlines": [{"anchor_sym": "MU", "stocks": "MU:美光, NC:煤炭幽灵"}],
            "candidates": [{"stocks": "IONQ:量子, IQMX:微盘幻觉"}],
        }
    )
    assert "APP" in dyn_syms
    assert "MU" in dyn_syms
    assert "IONQ" in dyn_syms
    assert "NC" not in dyn_syms
    assert "IQMX" not in dyn_syms


def test_t4_strip_mismatched_indicator_price_tags_handles_chinese_prefix_forms() -> None:
    prof = SimpleNamespace(bbi=330.85, poc_90d=322.10, avwap_low60=318.40)

    assert strip_mismatched_indicator_price_tags("盘前+1.90%，守BBI 343.54", prof) == "盘前+1.90%，守343.54"
    assert strip_mismatched_indicator_price_tags("回踩AVWAP120.63确认", prof) == "回踩120.63确认"
    assert strip_mismatched_indicator_price_tags("盯 60日AVWAP $350.00", prof) == "盯 $350.00"

    assert strip_mismatched_indicator_price_tags("盘前+1.90%，守BBI 330.85", prof) == "盘前+1.90%，守BBI 330.85"
    assert strip_mismatched_indicator_price_tags("盯 $322.10 90日POC", prof) == "盯 $322.10 90日POC"


def test_t5_infer_mainline_for_symbol_splits_semiconductor_subdomains() -> None:
    m1_storage = MainlineItem(
        id="M1",
        title="存储与数据中心硬件超跌修复",
        score=78,
        status="核心主线",
        action="观察",
        action_tone="sage",
        anchor_sym="MU",
        accel=130.0,
        flip=110.0,
        stocks="MU:美光, WDC:西部数据, STX:希捷",
        chain="a | b | c",
        plain="存储修复",
        summary="存储",
        watch_points="盯MU",
        source_url="https://example.com",
        spark=[100.0] * 11,
        first_seen="2026-12-16",
    )
    m2_asic = MainlineItem(
        id="M2",
        title="定制芯片与AI算力",
        score=76,
        status="核心主线",
        action="观察",
        action_tone="sage",
        anchor_sym="AVGO",
        accel=240.0,
        flip=210.0,
        stocks="AVGO:博通, MRVL:迈威尔",
        chain="a | b | c",
        plain="定制算力",
        summary="ASIC",
        watch_points="盯AVGO",
        source_url="https://example.com",
        spark=[100.0] * 11,
        first_seen="2026-12-16",
    )
    assert _infer_mainline_for_symbol("ASML", "equity_semi", [m1_storage, m2_asic], {}) == "INDEPENDENT"
    assert _infer_mainline_for_symbol("COHR", "equity_optical", [m1_storage, m2_asic], {}) == "INDEPENDENT"
    m3_equip = m1_storage.model_copy(
        update={"id": "M3", "title": "晶圆制造与半导体设备", "anchor_sym": "TSM", "stocks": "TSM:台积电, AMAT:应材"}
    )
    assert _infer_mainline_for_symbol("ASML", "equity_semi", [m1_storage, m2_asic, m3_equip], {}) == "M3"


def test_mrvl_belongs_to_optical_interconnect_group_not_asic():
    from src.config import ROTATION_THEMES, SYMBOL_SPEC_MAP
    from src.ingestion.market_data import _ROTATION_GROUPS
    from src.research.setups import _infer_mainline_for_symbol

    assert "MRVL" in ROTATION_THEMES["光模块与高速互联"]
    assert "MRVL" not in ROTATION_THEMES["芯片设计与计算"]
    assert SYMBOL_SPEC_MAP["MRVL"].category == "equity_optical"
    assert _ROTATION_GROUPS["MRVL"] == "光通信"

    m_asic = MainlineItem(
        id="M1",
        title="定制ASIC与硬核半导体",
        score=82,
        status="核心主线",
        action="观察",
        action_tone="sage",
        anchor_sym="AVGO",
        accel=370.0,
        flip=330.0,
        stocks="AVGO:博通, AMD:超威, NVDA:英伟达",
        chain="a | b | c",
        plain="定制算力",
        summary="ASIC",
        watch_points="盯AVGO",
        source_url="https://example.com",
        spark=[100.0] * 11,
        first_seen="2026-12-16",
    )
    m_optical = m_asic.model_copy(
        update={
            "id": "M2",
            "title": "光模块与高速互联",
            "anchor_sym": "LITE",
            "stocks": "LITE:Lumentum, COHR:高意",
        }
    )
    assert _infer_mainline_for_symbol("MRVL", "equity_optical", [m_asic], {}) == "INDEPENDENT"
    assert _infer_mainline_for_symbol("MRVL", "equity_optical", [m_asic, m_optical], {}) == "M2"


def test_auditor_blocks_mrvl_in_asic_stocks_and_scrubs_m2_text_leakage():
    from src.models.schemas import MainlineReasoning
    from src.research.auditor import (
        _mainline_domain_excluded_syms,
        _scrub_cross_mainline_leaked_tickers,
    )

    assert "MRVL" in _mainline_domain_excluded_syms("AVGO", "定制ASIC与硬核半导体深V修复")
    assert "MRVL" not in _mainline_domain_excluded_syms("COHR", "光模块与高速互联领跑")

    m2_dirty = MainlineItem(
        id="M2",
        title="定制ASIC与硬核半导体深V修复",
        score=87,
        status="盘中强势",
        action="持AVGO底仓，AMD/MRVL回踩BBI分批，不追盘中高点",
        action_tone="sage",
        anchor_sym="AVGO",
        accel=366.17,
        flip=336.34,
        stocks="AVGO:ASIC主攻锚, AMD:放量修复腿, ASML:设备确认腿",
        chain="MRVL派息稳治理叠加AMD盘中+4.83%与NVDA+1.68% | 阿斯麦欧股+4.14%与台积电+3.48%同步印证设备端 | 资金偏好ASIC与设备而非GPU单腿 | AVGO守340.09冲366.17，AMD守433.22",
        plain="AVGO与AMD领涨修复。",
        summary="ASIC估值安全垫充足。",
        watch_points="盯AVGO与AMD/MRVL关键位",
        source_url="https://example.com",
        spark=[100.0] * 11,
        first_seen="2026-12-16",
        reasoning=MainlineReasoning(
            hypothesis="ASIC与设备共振",
            confirmation="AMD收复BBI与ASML站回1309，MRVL+4.09%VCP结构完好",
            invalidation="AVGO跌破336.34",
            uncertainty="盘中量能持续性",
        ),
    )
    m3_optical = m2_dirty.model_copy(
        update={
            "id": "M3",
            "title": "光模块与高速互联领跑",
            "anchor_sym": "COHR",
            "action": "持有COHR/LITE，MRVL回踩承接",
            "stocks": "COHR:高意光模块主攻锚, LITE:高速互联高波腿, MRVL:互联芯片腿",
            "chain": "光模块需求续超预期叠加LITE与MRVL盘中同涨3-4% | 台积电台股+1.00%印证算力基建 | 资金超配高速互联 | COHR守246.01",
            "watch_points": "盯COHR、LITE与MRVL放量",
            "reasoning": MainlineReasoning(
                hypothesis="光互联领跑",
                confirmation="LITE站BBI上方+3.92%、MRVL VCP结构+4.03%共振",
                invalidation="COHR跌破244.52",
                uncertainty="并购套利波动",
            ),
        }
    )

    cleaned, repairs = _scrub_cross_mainline_leaked_tickers([m2_dirty, m3_optical])
    m2_clean, m3_clean = cleaned
    assert "MRVL" not in m2_clean.action
    assert m2_clean.action == "持AVGO底仓，AMD回踩BBI分批，不追盘中高点"
    assert "MRVL" not in m2_clean.chain
    assert m2_clean.chain.startswith("AMD盘中+4.83%与NVDA+1.68% | 阿斯麦欧股+4.14%与台积电+3.48%同步印证设备端")
    assert "MRVL" not in m2_clean.watch_points
    assert m2_clean.reasoning is not None and "MRVL" not in m2_clean.reasoning.confirmation
    assert m2_clean.reasoning.confirmation == "AMD收复BBI与ASML站回1309"
    # M3 optical retains MRVL intact
    assert "MRVL" in m3_clean.action
    assert "MRVL" in m3_clean.chain
    assert m3_clean.reasoning is not None and "MRVL" in m3_clean.reasoning.confirmation
    assert any("M2.action" in r for r in repairs)


def test_auditor_rewrites_assumed_live_holding_phrasing_to_model_reference():
    from src.research.auditor import _sanitize_assumed_holding_phrasing

    s_status = "盘中稳健领跑 · 等权 +3.31% 超额 +2.77pp，LITE+4.23%/MRVL+4.30% 强于 COHR+1.25%，MRVL 已为持仓 1%"
    s_action = "持有 MRVL/COHR · 等回踩"
    s_plain = "光模块是持续轮动主线，MRVL 已持仓，COHR 守住 246 就继续拿，LITE 波动大可小仓。"
    s_safe = "机构持仓持续稳定，维持支持多头结构，增持预期升温。"

    out_status = _sanitize_assumed_holding_phrasing(s_status)
    out_action = _sanitize_assumed_holding_phrasing(s_action)
    out_plain = _sanitize_assumed_holding_phrasing(s_plain)

    assert "已为持仓" not in out_status and "MRVL 模型参考仓位 1%" in out_status
    assert out_action == "参考关注 MRVL/COHR · 等回踩"
    assert "已持仓" not in out_plain and "继续拿" not in out_plain
    assert "MRVL 模型参考轻仓" in out_plain and "COHR 守住 246 可继续跟踪" in out_plain
    assert "持续轮动主线" in out_plain
    assert _sanitize_assumed_holding_phrasing(s_safe) == s_safe
