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


def test_sharp_shift_ignores_frozen_prior_close_and_fast_event_mode(monkeypatch) -> None:
    from types import SimpleNamespace

    qqq_frozen = SimpleNamespace(price=620.0, chg=-1.8, ahSession="NIGHT_SESSION", ahChg=0.2)
    nq_calm = SimpleNamespace(price=21500.0, chg=0.15, ahSession=None, ahChg=None)
    nvda_frozen = SimpleNamespace(price=135.0, chg=-5.7, ahSession="NIGHT_SESSION", ahChg=0.4)
    qmap = {"QQQ": qqq_frozen, "NQ=F": nq_calm, "NVDA": nvda_frozen}
    bundle = SimpleNamespace(
        fetched_at_utc=datetime(2026, 12, 8, 4, 0, tzinfo=timezone.utc),
        market=SimpleNamespace(get_quote=lambda s: qmap.get(s), live=SimpleNamespace(session_rotation=None)),
    )
    prev_state = SimpleNamespace(mainlines=[SimpleNamespace(id="M1", anchor_sym="NVDA", flip=140.0)])

    night_dec = GovernanceDecision(
        window="OFF_HOURS",
        market_session="NIGHT_SESSION",
        allow_structural_rebalance=False,
        is_holiday=False,
        holiday_name=None,
        reason="night",
        badge_suffix="23H夜盘",
    )
    shifted_night, _ = analyst._detect_sharp_market_regime_shift(bundle, prev_state, night_dec)
    assert shifted_night is False

    # Fast event mode should stay on fast low-latency flash rather than upgrading to 2-3m Pro tier
    intraday_dec = _make_decision(rebalance=False)
    shifted_fast, _ = analyst._detect_sharp_market_regime_shift(
        bundle, prev_state, intraday_dec, fast_event_mode=True
    )
    assert shifted_fast is False

    # Env toggle DESK_STRONG_MODEL_ON_SHARP_SHIFT=0 blocks Pro upgrade even when sharp_shift=True
    monkeypatch.setenv("DEEPSEEK_USE_PRO_FOR_REBALANCE", "0")
    monkeypatch.setenv("DESK_STRONG_MODEL_ON_SHARP_SHIFT", "0")
    ds_plan = [m for m, _ in analyst._resolve_deepseek_attempt_plan(intraday_dec, sharp_shift=True)]
    assert ds_plan == ["deepseek-flash", "deepseek-flash"]


def test_source_url_outside_allowlist_reconciles_without_wasting_retry(monkeypatch) -> None:
    from test_research import _make_test_bundle
    from src.research.state_machine import evaluate_governance_window

    bundle = _make_test_bundle(datetime(2026, 12, 8, 4, 0, tzinfo=timezone.utc))
    decision = evaluate_governance_window(bundle.fetched_at_utc, has_prev_state=False)
    draft = analyst.build_deterministic_draft(bundle, None, decision)
    draft.mainlines[0].source_url = "https://unverified-example.invalid/drift"

    calls = 0

    def fake_deepseek(*args, **kwargs):
        nonlocal calls
        calls += 1
        return draft

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DESK_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_USE_PRO_FOR_REBALANCE", "0")
    monkeypatch.setenv("DESK_STRONG_MODEL_ON_SHARP_SHIFT", "0")
    monkeypatch.setattr(analyst, "_call_deepseek_sync", fake_deepseek)

    out = asyncio.run(analyst.synthesize_research_state(bundle, None, decision))
    assert out.engine_mode == "deepseek"
    assert calls == 1
    allowed = {u for _, u in analyst._collect_context_urls(bundle)}
    assert out.draft_state.mainlines[0].source_url in allowed
    assert "unverified-example.invalid" not in out.draft_state.mainlines[0].source_url
