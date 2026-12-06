"""Regression tests for Gemini-first tiered routing and DeepSeek cost controls."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import MagicMock

from src.research import analyst
from src.research.state_machine import GovernanceDecision


def _make_decision(*, rebalance: bool) -> GovernanceDecision:
    return GovernanceDecision(
        window="REBALANCE_WINDOW" if rebalance else "INTRADAY_LOCK",
        market_session="AFTER_HOURS" if rebalance else "INTRADAY",
        allow_structural_rebalance=rebalance,
        is_holiday=False,
        holiday_name=None,
        reason="rebalance" if rebalance else "intraday",
        badge_suffix="收盘复盘" if rebalance else "盘中",
    )


def test_gemini_tiered_attempt_plan(monkeypatch) -> None:
    monkeypatch.delenv("DESK_GEMINI_MODEL", raising=False)
    monkeypatch.delenv("DESK_GEMINI_REBALANCE_MODEL", raising=False)
    monkeypatch.delenv("DESK_GEMINI_USE_FLASH_FOR_REBALANCE", raising=False)

    routine_plan = [m for m, _ in analyst._resolve_gemini_attempt_plan(_make_decision(rebalance=False))]
    rebal_plan = [m for m, _ in analyst._resolve_gemini_attempt_plan(_make_decision(rebalance=True))]
    assert routine_plan == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    assert rebal_plan == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

    monkeypatch.setenv("DESK_GEMINI_USE_FLASH_FOR_REBALANCE", "0")
    rebal_off = [m for m, _ in analyst._resolve_gemini_attempt_plan(_make_decision(rebalance=True))]
    assert rebal_off == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


def test_red_team_verifier_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setenv("DESK_ENABLE_RED_TEAM_VERIFIER", "0")
    res = asyncio.run(
        analyst.run_red_team_verifier(
            MagicMock(),
            MagicMock(fetched_at_utc=datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)),
            _make_decision(rebalance=False),
            primary_engine="gemini",
        )
    )
    assert res is None


def test_deepseek_flash_thinking_defaults_disabled(monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_FLASH_THINKING", raising=False)
    captured: dict = {}

    class _DummyStream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self):
            yield 'data: {"choices":[{"finish_reason":"length","delta":{"content":"{}"}}]}'
            yield "data: [DONE]"

    class _DummyClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def stream(self, method, url, headers=None, json=None):
            captured["json"] = json
            return _DummyStream()

    monkeypatch.setattr(analyst.httpx, "Client", _DummyClient)
    try:
        analyst._call_deepseek_sync("test-key", "deepseek-flash", "hello", timeout_sec=10.0)
    except ValueError:
        pass
    assert captured["json"]["thinking"] == {"type": "disabled"}
