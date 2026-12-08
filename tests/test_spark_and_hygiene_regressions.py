"""Regressions for Yahoo v7 spark 20-symbol chunk cap, non-equity acronym filtering, and yfinance cache dir."""

from __future__ import annotations

import asyncio
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from src.ingestion import fast_live, market_data, session_rotation


def test_fast_live_yahoo_overnight_spark_respects_20_symbol_limit() -> None:
    seen_chunk_sizes: list[int] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"spark": {"result": []}}

    class _FakeClient:
        async def get(self, url: str, *, params: dict, headers: dict, timeout: float):
            assert "/v7/finance/spark" in url
            syms = [s for s in str(params.get("symbols", "")).split(",") if s]
            seen_chunk_sizes.append(len(syms))
            assert 1 <= len(syms) <= 20, f"Yahoo spark rejects >20 symbols with HTTP 400; got {len(syms)}"
            return _FakeResp()

    symbols = [f"T{chr(65 + (i // 26))}{chr(65 + (i % 26))}" for i in range(55)]
    out = asyncio.run(
        fast_live._fetch_yahoo_overnight_batch(
            _FakeClient(),  # type: ignore[arg-type]
            symbols,
            datetime(2026, 12, 8, 6, 0, tzinfo=timezone.utc),
        )
    )
    assert out == {}
    assert sorted(seen_chunk_sizes, reverse=True) == [20, 20, 15]
    assert fast_live.YAHOO_SPARK_MAX_SYMBOLS <= 20


def test_session_rotation_yahoo_overnight_spark_respects_20_symbol_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_chunk_sizes: list[int] = []

    def _fake_get(url: str, *, params: dict, headers: dict, timeout: float):
        assert "/v7/finance/spark" in url
        syms = [s for s in str(params.get("symbols", "")).split(",") if s]
        seen_chunk_sizes.append(len(syms))
        assert 1 <= len(syms) <= 20, f"Yahoo spark rejects >20 symbols with HTTP 400; got {len(syms)}"
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"spark": {"result": []}}
        return resp

    monkeypatch.setattr(session_rotation.requests, "get", _fake_get)
    symbols = [f"S{chr(65 + (i // 26))}{chr(65 + (i % 26))}" for i in range(55)]
    out = session_rotation._fetch_yahoo_overnight_prints_sync(
        symbols,
        datetime(2026, 12, 8, 6, 0, tzinfo=timezone.utc),
    )
    assert out == {}
    assert seen_chunk_sizes == [20, 20, 15]
    assert session_rotation.YAHOO_SPARK_MAX_SYMBOLS <= 20


def test_discover_catalyst_symbols_filters_csp_llm_cpo_acronyms() -> None:
    wire_texts = [
        "TrendForce 指出，云端服务供应商（CSP）对大语言模型（LLM）与共封装光学（CPO）需求增长，带动美满电子（MRVL）订单预期。",
    ]
    specs = market_data.discover_catalyst_symbols(set(), wire_texts, [], max_count=10)
    discovered = {s.sym for s in specs}
    assert "CSP" not in discovered
    assert "LLM" not in discovered
    assert "CPO" not in discovered
    assert "MRVL" in discovered


def test_ensure_yfinance_cache_dir_uses_writable_temp_location(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(market_data, "_YFINANCE_CACHE_CONFIGURED", False)
    cache_dir = market_data._ensure_yfinance_cache_dir()
    assert cache_dir is not None
    p = Path(cache_dir)
    assert p.is_dir()
    assert Path(tempfile.gettempdir()).resolve() in p.resolve().parents
