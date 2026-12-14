"""Tests for deterministic COHR -> 高意 Chinese naming normalization and static mappings."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from src.config import (
    SYMBOL_NAME_MAP,
    SYMBOL_SPEC_MAP,
    format_cn_timestamp,
    normalize_cohr_cn_name,
    normalize_cohr_payload,
)
from src.research.analyst import (
    _COMPANY_ALIASES,
    _SYSTEM_PROMPT,
    _sanitize_internal_enums,
    text_matches_company,
)
from src.server import app, reset_server_caches


def test_cohr_static_mappings_and_prompt_use_gaoyi() -> None:
    assert SYMBOL_SPEC_MAP["COHR"].name == "高意"
    assert SYMBOL_NAME_MAP["COHR"] == "高意"
    assert "高意" in _SYSTEM_PROMPT
    assert "COHR" in _SYSTEM_PROMPT
    assert "高意" in _COMPANY_ALIASES["COHR"]
    assert "相干" not in _COMPANY_ALIASES["COHR"]
    assert text_matches_company("高意盘前大涨 3%", {"COHR"}) is True
    assert text_matches_company("相干公司公布季报", {"COHR"}) is True
    assert text_matches_company("800G 相干光通信需求加速", {"COHR"}) is False
    assert text_matches_company("这两件事毫不相干", {"COHR"}) is False


def test_normalize_cohr_cn_name_precision_and_no_false_positives() -> None:
    # Positive corporate aliases & COHR-adjacent patterns
    assert normalize_cohr_cn_name("相干公司是 5 日动量第一") == "高意是 5 日动量第一"
    assert normalize_cohr_cn_name("美国相干盘前领涨，相干集团与相干光电同步走强") == "高意盘前领涨，高意与高意同步走强"
    assert normalize_cohr_cn_name("COHR（相干）突破前高") == "COHR（高意）突破前高"
    assert normalize_cohr_cn_name("COHR(相干)与相干(COHR)放量") == "COHR(高意)与高意(COHR)放量"
    assert normalize_cohr_cn_name("相干（COHR）回踩不破") == "高意（COHR）回踩不破"
    assert normalize_cohr_cn_name("相干 COHR 续强") == "高意 COHR 续强"
    assert normalize_cohr_cn_name("COHR 相干 续强") == "COHR 高意 续强"
    assert normalize_cohr_cn_name("COHR:相干, LITE:光模块") == "COHR:高意, LITE:光模块"

    # Negative anti-false-positive red lines: idioms & optical industry terms MUST stay intact
    assert normalize_cohr_cn_name("两者毫不相干") == "两者毫不相干"
    assert normalize_cohr_cn_name("这与业绩不相干，两者互不相干") == "这与业绩不相干，两者互不相干"
    assert normalize_cohr_cn_name("相干光通信") == "相干光通信"
    assert normalize_cohr_cn_name("800G 相干光、相干模块与相干通信放量") == "800G 相干光、相干模块与相干通信放量"
    assert normalize_cohr_cn_name("COHR 相干光通信龙头与 COHR:相干模块") == "COHR 相干光通信龙头与 COHR:相干模块"
    assert normalize_cohr_cn_name("毫不相干 COHR") == "毫不相干 COHR"

    # Analyst post-processing sanitizer integrates COHR normalization
    assert _sanitize_internal_enums("PRE_MARKET 阶段相干公司续强，但与能源毫不相干，相干光通信景气延续") == (
        "盘前 阶段高意续强，但与能源毫不相干，相干光通信景气延续"
    )


def test_normalize_cohr_payload_and_api_serialization_exit(tmp_path: Path, monkeypatch) -> None:
    fixtures_dir = Path(__file__).parent / "fixtures"
    state_raw = json.loads((fixtures_dir / "v39_state_snapshot.json").read_text(encoding="utf-8"))
    live_raw = json.loads((fixtures_dir / "contract_live.json").read_text(encoding="utf-8"))

    # Inject legacy 相干公司 + safe idioms/optical terms into cached snapshots to test HTTP exit
    state_raw["meta"]["headline"] = "盘前半导体重启：博通续强、相干公司盘前上冲，但与油价毫不相干"
    state_raw["meta"]["plain_guide"] = "COHR（相干）领跑相干光通信链条"
    for item in state_raw.get("setups") or []:
        if item.get("symbol") == "COHR":
            item["name"] = "相干公司"
            orig_price = item.get("last_price")
    for q in live_raw.get("quotes") or []:
        if q.get("sym") == "COHR":
            q["name"] = "相干公司"
            orig_live_price = q.get("price")

    live_raw["updatedAt"] = format_cn_timestamp(datetime.now(timezone.utc))
    (tmp_path / "state.json").write_text(json.dumps(state_raw, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "live.json").write_text(json.dumps(live_raw, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setenv("DESK_DATA_DIR", str(tmp_path))
    reset_server_caches()
    try:
        client = TestClient(app)
        st_resp = client.get("/api/state")
        assert st_resp.status_code == 200
        st_body = st_resp.json()
        assert st_body["meta"]["headline"] == "盘前半导体重启：博通续强、高意盘前上冲，但与油价毫不相干"
        assert st_body["meta"]["plain_guide"] == "COHR（高意）领跑相干光通信链条"
        cohr_setup = next(x for x in st_body["setups"] if x["symbol"] == "COHR")
        assert cohr_setup["name"] == "高意"
        assert cohr_setup["last_price"] == orig_price

        live_resp = client.get("/api/live")
        assert live_resp.status_code == 200
        live_body = live_resp.json()
        cohr_q = next(x for x in live_body["quotes"] if x["sym"] == "COHR")
        assert cohr_q["name"] == "高意"
        assert cohr_q["price"] == orig_live_price
    finally:
        reset_server_caches()

    # Recursive helper preserves numbers and URLs
    sample = {
        "name": "相干公司",
        "price": 255.83,
        "url": "https://example.com/相干公司",
        "items": ["相干光通信", "COHR:相干", 42],
    }
    norm = normalize_cohr_payload(sample)
    assert norm == {
        "name": "高意",
        "price": 255.83,
        "url": "https://example.com/相干公司",
        "items": ["相干光通信", "COHR:高意", 42],
    }
