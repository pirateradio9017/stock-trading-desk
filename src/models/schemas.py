"""Unified Pydantic v2 API and state contracts for Stock Trading Desk v2.0."""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

Tone = Literal["sage", "terra", "ochre", "slate"]
MarketSession = Literal["OFF_HOURS", "TRANSITION_PAUSE", "NIGHT_SESSION", "PRE_MARKET", "INTRADAY", "AFTER_HOURS", "HOLIDAY"]
CandidateTier = Literal["upgrade", "watch", "demote"]
MacroChainId = Literal["rate", "credit", "sentiment", "compute", "semi_demand"]

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CLEAN_TS_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})"
    r"(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?"
    r"(?:\s*(?:Z|[+-]\d{2}:?\d{2}|UTC(?:[+-]\d{1,2}(?::\d{2})?)?|ET|EST|EDT))?"
    r"(?:\s*·.*)?)?$"
)
_SYNCED_TS_RE = re.compile(
    r"^(?:(\d{4})-(\d{2})-(\d{2})|(\d{4})/(\d{2})/(\d{2}))"
    r"(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?"
    r"(?:\s*(?:Z|[+-]\d{2}:?\d{2}|UTC(?:[+-]\d{1,2}(?::\d{2})?)?|ET|EST|EDT))?"
    r"(?:\s*·.*)?)?$"
)
_ET_SHORT_TS_RE = re.compile(
    r"^(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?"
    r"(?:\s+(?:ET|EST|EDT|UTC(?:[+-]\d{1,2}(?::\d{2})?)?)(?:\s+.*)?)?$"
)


def _reject_gviz(v: str) -> str:
    if "date(" in v.lower():
        raise ValueError("Google gviz Date(...) syntax is forbidden")
    return v


def _validate_hms(
    hour_str: str | None,
    minute_str: str | None,
    second_str: str | None,
) -> None:
    if hour_str is None or minute_str is None:
        return
    hh = int(hour_str)
    mm = int(minute_str)
    ss = int(second_str) if second_str is not None else 0
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        raise ValueError(
            f"Time component out of bounds: {hour_str}:{minute_str}"
            + (f":{second_str}" if second_str is not None else "")
        )


def _validate_iso_date(v: object) -> str:
    if isinstance(v, datetime):
        raise ValueError("Expected YYYY-MM-DD date, got datetime")
    if isinstance(v, date):
        return v.isoformat()
    if not isinstance(v, str):
        raise ValueError("Expected YYYY-MM-DD date string")
    s = v.strip()
    _reject_gviz(s)
    if not _ISO_DATE_RE.match(s):
        raise ValueError(f"Expected YYYY-MM-DD ISO date, got {s!r}")
    date.fromisoformat(s)
    return s


def _validate_clean_timestamp(v: str) -> str:
    s = v.strip()
    if not s:
        raise ValueError("Timestamp must not be empty")
    _reject_gviz(s)
    m = _CLEAN_TS_RE.match(s)
    if not m:
        raise ValueError(f"Expected clean YYYY-MM-DD timestamp, got {s!r}")
    date.fromisoformat(m.group(1))
    _validate_hms(m.group(2), m.group(3), m.group(4))
    return s


def _validate_synced_timestamp(v: str) -> str:
    s = v.strip()
    if not s:
        raise ValueError("Timestamp must not be empty")
    _reject_gviz(s)
    m = _SYNCED_TS_RE.match(s)
    if not m:
        raise ValueError(f"Expected YYYY/MM/DD or YYYY-MM-DD timestamp, got {s!r}")
    if m.group(1) is not None:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        year, month, day = int(m.group(4)), int(m.group(5)), int(m.group(6))
    date(year, month, day)
    _validate_hms(m.group(7), m.group(8), m.group(9))
    return s


def _validate_et_timestamp(v: str) -> str:
    s = v.strip()
    if not s:
        raise ValueError("Timestamp must not be empty")
    _reject_gviz(s)
    m_full = _CLEAN_TS_RE.match(s)
    if m_full:
        date.fromisoformat(m_full.group(1))
        _validate_hms(m_full.group(2), m_full.group(3), m_full.group(4))
        return s
    m_et = _ET_SHORT_TS_RE.match(s)
    if not m_et:
        raise ValueError(
            f"Expected 'MM-DD HH:MM ET...' or 'YYYY-MM-DD...' timestamp, got {s!r}"
        )
    month, day = int(m_et.group(1)), int(m_et.group(2))
    # Use leap year 2024 to validate calendar month/day without rejecting Feb 29.
    date(2024, month, day)
    _validate_hms(m_et.group(3), m_et.group(4), m_et.group(5))
    return s


def _validate_no_gviz_str(v: str) -> str:
    s = v.strip()
    if not s:
        raise ValueError("String must not be empty")
    return _reject_gviz(s)


def _check_http_url(s: str) -> str:
    if any(ch.isspace() or ord(ch) < 32 for ch in s):
        raise ValueError(f"URL must not contain whitespace or control characters: {s!r}")
    parsed = urlparse(s)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Expected valid http(s) URL with hostname, got {s!r}")
    return s


def _validate_optional_http_url(v: str) -> str:
    s = v.strip()
    if not s:
        return ""
    return _check_http_url(s)


def _validate_required_http_url(v: str) -> str:
    s = v.strip()
    if not s:
        raise ValueError("Expected non-empty http(s) URL, got ''")
    return _check_http_url(s)


def _reject_bool_float(v: object) -> object:
    if isinstance(v, bool):
        raise ValueError("Boolean value is not allowed for float field")
    return v


def _validate_finite_float(v: float) -> float:
    if math.isnan(v) or math.isinf(v):
        raise ValueError("Value must be finite (NaN/Inf forbidden)")
    return v


def is_valid_positive_price(v: object) -> bool:
    """Return True iff v is a finite positive number (explicitly rejecting bool/None/NaN/Inf)."""
    if v is None or isinstance(v, bool):
        return False
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and f > 0.0


IsoDateStr = Annotated[str, BeforeValidator(_validate_iso_date)]
CleanTimestampStr = Annotated[str, AfterValidator(_validate_clean_timestamp)]
SyncedTimestampStr = Annotated[str, AfterValidator(_validate_synced_timestamp)]
EtTimestampStr = Annotated[str, AfterValidator(_validate_et_timestamp)]
NoGvizStr = Annotated[str, AfterValidator(_validate_no_gviz_str)]
OptionalHttpUrl = Annotated[str, AfterValidator(_validate_optional_http_url)]
RequiredHttpUrl = Annotated[str, AfterValidator(_validate_required_http_url)]
FiniteFloat = Annotated[
    float,
    BeforeValidator(_reject_bool_float),
    AfterValidator(_validate_finite_float),
]


class _DeskModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)


class HealthResponse(_DeskModel):
    ok: bool = True
    version: str = Field(default="2.0.0", min_length=1)
    serverTimeUtc: CleanTimestampStr
    stateUpdatedAt: CleanTimestampStr | None = None
    newsCount: int = Field(default=0, ge=0)
    quotesCount: int = Field(default=0, ge=0)


class QuoteItem(_DeskModel):
    sym: str = Field(min_length=1)
    name: str = ""
    price: FiniteFloat | None = Field(default=None, ge=0)
    chg: FiniteFloat | None = None
    ahPrice: FiniteFloat | None = Field(default=None, ge=0)
    ahChg: FiniteFloat | None = None
    ahSession: Literal["NIGHT_SESSION", "PRE_MARKET", "AFTER_HOURS"] | None = None
    ahTradeDate: IsoDateStr | None = None
    ahSource: str | None = None
    r5: FiniteFloat | None = None
    r20: FiniteFloat | None = None
    source: str = Field(default="yahoo_v8", min_length=1)
    tsUtc: CleanTimestampStr
    ahTsUtc: CleanTimestampStr | None = None
    fetchedAtUtc: CleanTimestampStr | None = None
    isStale: bool | None = None
    freshnessNote: str = ""


class SessionPrint(_DeskModel):
    sym: str
    change: FiniteFloat
    trade_utc: CleanTimestampStr
    price: FiniteFloat | None = None


class SessionTheme(_DeskModel):
    name: str
    change: FiniteFloat
    excess: FiniteFloat
    outperformers: int
    members: list[SessionPrint]


class SessionRotation(_DeskModel):
    session: Literal["NIGHT_SESSION", "PRE_MARKET", "INTRADAY"]
    sampled_utc: CleanTimestampStr
    benchmark: SessionPrint | None
    themes: list[SessionTheme]
    universe: int


class LiveResponse(_DeskModel):
    session_rotation: SessionRotation | None = None
    updatedAt: SyncedTimestampStr
    updatedAtEt: EtTimestampStr
    batchUpdatedAt: SyncedTimestampStr | None = None
    batchUpdatedAtEt: EtTimestampStr | None = None
    rotationUpdatedAt: SyncedTimestampStr | None = None
    rotationUpdatedAtEt: EtTimestampStr | None = None
    marketSession: MarketSession
    count: int = Field(ge=0)
    staleCount: int = Field(default=0, ge=0)
    quotes: list[QuoteItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_count_matches_quotes(self) -> LiveResponse:
        if self.count != len(self.quotes):
            raise ValueError(
                f"LiveResponse count ({self.count}) != len(quotes) ({len(self.quotes)})"
            )
        return self


class WatchGate(_DeskModel):
    """Structured live price gate exported to co-located Stock Scout Desk bridge (Contract C-05)."""

    symbol: str = Field(min_length=1, max_length=20)
    op: Literal["hold_above", "break_above", "hold_below"] = "hold_above"
    level: FiniteFloat = Field(gt=0)


class MetaInfo(_DeskModel):
    updated_at: EtTimestampStr = Field(min_length=1, max_length=120)
    updated_at_short: EtTimestampStr = Field(min_length=1, max_length=40)
    updatedAt: str = ""
    badge: str = Field(min_length=1)
    headline: str = Field(min_length=1)
    plain_guide: str = Field(min_length=1)
    next_gate: str = Field(min_length=1)
    regime: str = ""
    stance: str = ""
    vix_note: str = ""
    tnx_note: str = ""
    btc_note: str = ""
    self_review: str = ""
    market_brief: str = ""
    brief_session: MarketSession | None = None
    watch_gates: list[WatchGate] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def _ensure_updated_at_bridge_alias(self) -> MetaInfo:
        if not self.updatedAt:
            self.updatedAt = self.updated_at
        return self


EvidenceTraceability = Literal["current_cycle", "prior_cycle", "generic_quote_page", "unmatched"]
ClaimSupportTier = Literal[
    "company_catalyst_supported",
    "macro_inferred",
    "market_reference_only",
    "unverified_relevance",
]
RulerStatus = Literal["anchored", "stale_unverified", "historical_unverified", "unverifiable"]


class CitationAudit(_DeskModel):
    """Three-tier citation verification result: URL syntax, source traceability, and claim support."""

    url_syntax_valid: bool = False
    source_traceability: Literal[
        "current_cycle_verified",
        "prior_cycle_carried",
        "generic_quote_page",
        "unmatched",
    ] = "unmatched"
    claim_support: ClaimSupportTier = "unverified_relevance"
    matched_symbol: str | None = None
    matched_event_date: str | None = None
    numeric_verified: bool | None = None
    numeric_discrepancies: list[str] = Field(default_factory=list)
    inference_link: str = ""
    note: str = ""


class ResearchEvidence(_DeskModel):
    kind: Literal["market", "filing", "report"]
    text: str = Field(min_length=1, max_length=450)
    source: str = Field(min_length=1, max_length=120)
    as_of: str | None = Field(default=None, max_length=45)
    source_url: RequiredHttpUrl
    url_valid: bool = True
    source_traceable: EvidenceTraceability = "current_cycle"
    claim_support: ClaimSupportTier = "unverified_relevance"
    matched_symbol: str | None = None
    matched_event_date: str | None = None
    numeric_verified: bool | None = None
    inference_note: str | None = Field(default=None, max_length=240)


class MainlineReasoning(_DeskModel):
    evidence: list[ResearchEvidence] = Field(default_factory=list, max_length=5)
    hypothesis: str | None = Field(default=None, max_length=500)
    confirmation: str | None = Field(default=None, max_length=500)
    invalidation: str | None = Field(default=None, max_length=500)
    uncertainty: str | None = Field(default=None, max_length=500)


class QuantTechnicals(_DeskModel):
    """Strictly causal technical & volume-price diagnostics (ported from quant-research-desk)."""

    bbi: FiniteFloat | None = Field(default=None, gt=0)
    above_bbi: bool | None = None
    macd_state: Literal["bull", "bear", "neutral"] | None = None
    atr14: FiniteFloat | None = Field(default=None, ge=0)
    atr_pct: FiniteFloat | None = Field(default=None, ge=0)
    atr_ratio: FiniteFloat | None = Field(default=None, ge=0)
    vol_ratio: FiniteFloat | None = Field(default=None, ge=0)
    vol_projected: bool = False
    ice_veto: bool = False
    ice_veto_reasons: list[str] = Field(default_factory=list)
    resid_ir60: FiniteFloat | None = None
    clenow_r2: FiniteFloat | None = Field(default=None, ge=0, le=1)
    cmf20: FiniteFloat | None = Field(default=None, ge=-1, le=1)
    zscore35: FiniteFloat | None = None
    ud_vol_ratio50: FiniteFloat | None = Field(default=None, ge=0)
    bb_pct_120: FiniteFloat | None = Field(default=None, ge=0, le=1)
    vcp_squeeze: bool = False
    pocket_pivot: bool = False
    fly_overheat: bool = False
    fly_cmf_div: bool = False
    fly_chase_wait: bool = False
    smc_structure: str | None = None
    liquidity_sweep_bull: bool = False
    avwap_low60: FiniteFloat | None = Field(default=None, gt=0)
    poc_90d: FiniteFloat | None = Field(default=None, gt=0)
    overhead_supply_pct: FiniteFloat | None = Field(default=None, ge=0, le=100)
    chandelier_22: FiniteFloat | None = Field(default=None, gt=0)
    playbook_tags: list[str] = Field(default_factory=list)
    signal_action: str | None = None


class ReferenceRiskGuide(_DeskModel):
    """Paper/research-only deterministic position-sizing discipline reference (non-AI)."""

    eligible: bool = False
    effective_risk_pct: FiniteFloat | None = Field(default=None, ge=0)
    risk_cap_notional_pct: FiniteFloat | None = Field(default=None, ge=0, le=100)
    allocated_notional_pct: FiniteFloat | None = Field(default=None, ge=0, le=100)
    suggested_notional_pct: FiniteFloat | None = Field(default=None, ge=0, le=100)
    stop_distance_pct: FiniteFloat | None = Field(default=None, ge=0, le=100)
    implied_risk_pct: FiniteFloat | None = Field(default=None, ge=0)
    net_reward_risk: FiniteFloat | None = Field(default=None, ge=0)
    est_cost_bps: FiniteFloat = Field(default=20.0, ge=0)
    vol_scaled: bool = False
    note: str = ""

    @model_validator(mode="after")
    def _check_allocation_within_risk_cap(self) -> ReferenceRiskGuide:
        if (
            self.risk_cap_notional_pct is not None
            and self.allocated_notional_pct is not None
            and self.allocated_notional_pct > self.risk_cap_notional_pct + 1e-6
        ):
            raise ValueError(
                f"allocated_notional_pct ({self.allocated_notional_pct}) exceeds "
                f"risk_cap_notional_pct ({self.risk_cap_notional_pct})"
            )
        return self


class QuantAlert(_DeskModel):
    """Deterministic quant-guard warning (correlation cluster overlap, volume-price conflict, high vol)."""

    kind: Literal[
        "cluster_overlap",
        "volume_price_conflict",
        "overheat_conflict",
        "structure_conflict",
        "high_volatility",
        "data_gap",
    ]
    severity: Literal["info", "warn", "high"]
    title: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    symbols: list[str] = Field(default_factory=list)


class RedTeamReview(_DeskModel):
    """Read-only cross-provider Verifier Lite red-team critique (post-close rebalance)."""

    reviewer_engine: str = Field(min_length=1)
    reviewer_model: str = Field(min_length=1)
    verdict: Literal["PASS", "WARN", "CHALLENGE"]
    summary: str = Field(min_length=1, max_length=600)
    challenges: list[str] = Field(default_factory=list, max_length=6)
    as_of: CleanTimestampStr


class MainlineItem(_DeskModel):
    id: str = Field(pattern=r"^M[1-5]$")
    title: str = Field(min_length=1)
    action: str = Field(min_length=1)
    action_tone: Tone
    first_seen: IsoDateStr
    score: int = Field(ge=0, le=100)
    status: str = Field(min_length=1)
    chain: str = Field(min_length=1)
    stocks: str = Field(min_length=1)
    anchor_sym: str = Field(min_length=1)
    accel: FiniteFloat | None = None
    flip: FiniteFloat | None = None
    ruler_status: RulerStatus = "anchored"
    ruler_as_of: SyncedTimestampStr | None = None
    ruler_source: str = ""
    spark: list[FiniteFloat] = Field(min_length=2, max_length=60)
    plain: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    watch_points: str = Field(min_length=1)
    source_url: OptionalHttpUrl = ""
    citation_audit: CitationAudit | None = None
    thesis_id: str | None = None
    thesis_version: int = Field(default=1, ge=1)
    thesis_effective_at: IsoDateStr | None = None
    thesis_history: list[str] = Field(default_factory=list, max_length=10)
    reasoning: MainlineReasoning | None = None
    technicals: QuantTechnicals | None = None

    @model_validator(mode="after")
    def _check_directional_ruler(self) -> MainlineItem:
        if self.accel is None and self.flip is None:
            if self.ruler_status != "unverifiable":
                raise ValueError("Missing accel/flip requires ruler_status='unverifiable'")
            return self
        if self.accel is None or self.flip is None:
            raise ValueError("accel and flip must either both be set or both be None")
        if self.ruler_status == "unverifiable":
            raise ValueError("ruler_status='unverifiable' must not carry numeric accel/flip placeholders")
        if self.accel <= 0 or self.flip <= 0:
            raise ValueError("accel and flip must be positive when present")
        if self.accel == self.flip:
            raise ValueError("accel and flip must differ for a non-zero directional ruler")
        return self


class CandidateItem(_DeskModel):
    id: str = Field(pattern=r"^C[1-9]\d*$")
    tier: CandidateTier
    tier_label: str = Field(min_length=1)
    tone: Tone
    name: str = Field(min_length=1)
    linked_to: str = Field(min_length=1)
    stocks: str = ""
    r5: FiniteFloat
    r20: FiniteFloat
    plain: str = Field(min_length=1)
    rule: str = Field(min_length=1)
    first_seen: IsoDateStr
    stale_days: int = Field(default=0, ge=0)
    history_log: str = ""
    as_of: IsoDateStr | None = None
    excess5: FiniteFloat | None = None


class LinkageStory(_DeskModel):
    pair: str = Field(min_length=1)
    corr: str = Field(min_length=1)
    tone: Tone
    why: str = Field(min_length=1)
    signal: str = Field(min_length=1)


class MacroDimItem(_DeskModel):
    chain_id: MacroChainId
    title: str = Field(min_length=1)
    state: str = Field(min_length=1)
    wind: str = Field(min_length=1)
    score: int = Field(ge=0, le=100)
    feature: str = ""
    concern: str = ""
    plain: str = Field(min_length=1)
    m1_label: str = ""
    m1_val: str = ""
    m1_date: str = ""
    m1_sub: str = ""
    m2_label: str = ""
    m2_val: str = ""
    m2_date: str = ""
    m2_sub: str = ""
    source_url: OptionalHttpUrl = ""


class CalendarEvent(_DeskModel):
    day: IsoDateStr
    time: str = Field(min_length=1)
    title: str = Field(min_length=1)
    tag: str = Field(min_length=1)
    tone: Tone
    desc: str = Field(min_length=1)
    source_url: OptionalHttpUrl = ""
    url_audit_status: Literal["verified", "unverified_preserved", "matched_official", "invalid_cleared"] = "verified"
    url_audit_note: str = ""


class HistoryEntry(_DeskModel):
    time: CleanTimestampStr
    type: str = Field(min_length=1)
    tone: Tone
    title: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    lesson: str = ""


class RotationAsset(_DeskModel):
    sym: str = Field(min_length=1)
    name: str = Field(min_length=1)
    group: str = Field(min_length=1)
    r5: FiniteFloat
    r20: FiniteFloat


class LinkageTrendSeries(_DeskModel):
    sym: str = Field(min_length=1)
    label: str = Field(min_length=1)
    values: list[FiniteFloat] = Field(default_factory=list)


class LinkageTrend(_DeskModel):
    labels: list[str] = Field(default_factory=list)
    series: list[LinkageTrendSeries] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_series_lengths(self) -> LinkageTrend:
        expected_len = len(self.labels)
        for item in self.series:
            if len(item.values) != expected_len:
                raise ValueError(
                    f"Series {item.sym!r} values length ({len(item.values)}) "
                    f"!= labels length ({expected_len})"
                )
        return self


class AnalyticsData(_DeskModel):
    sparkLabels: list[str] = Field(default_factory=list)
    rotationAssets: list[RotationAsset] = Field(default_factory=list)
    corrLabels: list[str] = Field(default_factory=list)
    corrMatrix: list[list[FiniteFloat]] = Field(default_factory=list)
    corrSamples: list[list[int]] = Field(default_factory=list)
    linkageTrend: LinkageTrend = Field(default_factory=LinkageTrend)

    @model_validator(mode="after")
    def _check_corr_matrix_square_and_bounded(self) -> AnalyticsData:
        n = len(self.corrLabels)
        if len(self.corrMatrix) != n:
            raise ValueError(
                f"corrMatrix row count ({len(self.corrMatrix)}) != corrLabels ({n})"
            )
        for row_idx, row in enumerate(self.corrMatrix):
            if len(row) != n:
                raise ValueError(
                    f"corrMatrix row {row_idx} length ({len(row)}) != corrLabels ({n})"
                )
            for col_idx, val in enumerate(row):
                if not (-1.0001 <= val <= 1.0001):
                    raise ValueError(
                        f"corrMatrix[{row_idx}][{col_idx}]={val} outside [-1.0001, 1.0001]"
                    )
        return self


class ConvictionPillars(_DeskModel):
    """Five-pillar deterministic conviction score breakdown + closed-loop evolution adjustment."""

    macro_regime: int = Field(default=0, ge=0, le=15)
    trend_alpha: int = Field(default=0, ge=0, le=25)
    volume_pattern: int = Field(default=0, ge=0, le=20)
    valuation_quality: int = Field(default=0, ge=0, le=20)
    rr_structure: int = Field(default=0, ge=0, le=20)
    evolution_adj: int = Field(default=0, ge=-8, le=8)
    raw_conviction_score: int | None = Field(default=None, ge=0, le=100)
    cap_reasons: list[str] = Field(default_factory=list)


class PlaybookCalibration(_DeskModel):
    """Empirical rolling performance & sample-gated Bayesian-shrunk conviction score adjustment per tactical archetype."""

    key: str = Field(min_length=1)
    label: str = Field(min_length=1)
    samples: int = Field(ge=0)
    live_samples: int = Field(default=0, ge=0)
    replay_samples: int = Field(default=0, ge=0)
    win_rate_pct: FiniteFloat | None = Field(default=None, ge=0, le=100)
    avg_return_pct: FiniteFloat | None = None
    avg_excess_pct: FiniteFloat | None = None
    benchmark_matched_samples: int = Field(default=0, ge=0)
    score_adj: int = Field(default=0, ge=-8, le=8)
    sample_gated: bool = False
    effective_weight: FiniteFloat = Field(default=1.0, ge=0.0, le=1.0)
    status_note: str = ""


class EvolutionCohortStats(_DeskModel):
    """Explicit numerator/denominator and horizon statistics for a single evaluation cohort."""

    label: str = ""
    holding_sessions: int = Field(default=3, ge=1)
    total: int = Field(default=0, ge=0)
    wins: int = Field(default=0, ge=0)
    losses: int = Field(default=0, ge=0)
    neutral: int = Field(default=0, ge=0)
    decided: int = Field(default=0, ge=0)
    win_rate_pct: FiniteFloat | None = Field(default=None, ge=0, le=100)
    avg_return_pct: FiniteFloat | None = None
    avg_excess_pct: FiniteFloat | None = None
    benchmark_matched_samples: int = Field(default=0, ge=0)
    avg_next_open_return_pct: FiniteFloat | None = None
    next_open_samples: int = Field(default=0, ge=0)


class GradedCallItem(_DeskModel):
    """Auditable outcome of a recorded or causally replayed research call."""

    call_id: str | None = None
    recorded_date: IsoDateStr
    evaluated_date: IsoDateStr
    holding_sessions: int | None = Field(default=None, ge=1)
    first_hit_date: IsoDateStr | None = None
    barrier_outcome: Literal["target_hit", "stop_hit", "both_hit_stop_first", "time_exit"] | None = None
    barrier_resolution: str = ""
    exit_price_rule: str = ""
    entry_basis: str = ""
    entry_date: IsoDateStr | None = None
    fixed_horizon_date: IsoDateStr | None = None
    fixed_horizon_return_pct: FiniteFloat | None = None
    benchmark_missing_dates: list[IsoDateStr] = Field(default_factory=list)
    next_open_return_pct: FiniteFloat | None = None
    kind: Literal["mainline", "setup_long", "setup_veto"]
    symbol: str = Field(min_length=1)
    label: str = Field(min_length=1)
    stance: str = Field(min_length=1)
    entry_price: FiniteFloat = Field(gt=0)
    exit_price: FiniteFloat = Field(gt=0)
    horizon_target_price: FiniteFloat | None = Field(default=None, gt=0)
    return_pct: FiniteFloat
    excess_vs_spy_pct: FiniteFloat | None = None
    benchmark_symbol: str | None = None
    position_pct: FiniteFloat | None = Field(default=None, ge=0, le=100)
    conviction_tier: Literal["A", "B", "C", "D"] | None = None
    signal_version: int = Field(default=1, ge=1)
    scoring_role: Literal["primary_first_call", "intraday_revision", "continuation_overlap"] = "primary_first_call"
    recalc_status: Literal["ok", "unrecalculable"] = "ok"
    outcome: Literal["WIN", "LOSS", "NEUTRAL", "VETO_SAVED", "VETO_MISSED"]
    source_mode: Literal["live_ledger", "causal_replay"] = "live_ledger"
    note: str = ""


class EvolutionSummary(_DeskModel):
    """Closed-loop review scorecard & self-evolving calibration state."""

    rules_version: str = "2.3"
    scoring_basis: str = "first_published_per_day"
    publish_batch_id: str = ""
    ledger_sha256: str = ""
    ledger_entry_count: int = Field(default=0, ge=0)
    reconciliation_status: Literal["matched", "mismatch", "unverified"] = "unverified"
    reconciliation_note: str = ""
    replay_execution_note: str = ""
    updated_at: CleanTimestampStr
    live_total_graded: int = Field(default=0, ge=0)
    live_pending_calls: int = Field(default=0, ge=0)
    live_win_rate_pct: FiniteFloat | None = Field(default=None, ge=0, le=100)
    replay_window_days: int = Field(default=20, ge=0)
    replay_samples: int = Field(default=0, ge=0)
    live_published_stats: EvolutionCohortStats | None = None
    live_setup_stats: EvolutionCohortStats | None = None
    live_mainline_stats: EvolutionCohortStats | None = None
    live_allocated_stats: EvolutionCohortStats | None = None
    live_disciplined_limit: EvolutionCohortStats | None = None
    skipped_above_zone_count: int = Field(default=0, ge=0)
    replay_backtest_stats: EvolutionCohortStats | None = None
    conviction_ab_win_rate_pct: FiniteFloat | None = Field(default=None, ge=0, le=100)
    conviction_ab_avg_excess_pct: FiniteFloat | None = None
    blended_rule_note: str = ""
    veto_save_rate_pct: FiniteFloat | None = Field(default=None, ge=0, le=100)
    veto_avg_avoided_loss_pct: FiniteFloat | None = None
    calibrations: list[PlaybookCalibration] = Field(default_factory=list)
    recent_graded: list[GradedCallItem] = Field(default_factory=list, max_length=12)
    adaptive_rules: list[str] = Field(default_factory=list, max_length=6)
    headline_summary: str = ""


class SetupValuation(_DeskModel):
    forward_pe: FiniteFloat | None = Field(default=None, gt=0)
    reference_forward_pe: FiniteFloat | None = Field(default=None, gt=0)
    forward_pe_discount_pct: FiniteFloat | None = None
    reference_observations: int = Field(default=0, ge=0, le=5)
    note: str = Field(min_length=1)
    source_url: OptionalHttpUrl = ""
    roe_pct: FiniteFloat | None = None
    fcf_to_assets_pct: FiniteFloat | None = None
    rev_yoy_pct: FiniteFloat | None = None
    quality_grade: Literal["A", "B", "C", "D"] | None = None
    quality_as_of: IsoDateStr | None = None


class ResearchSetup(_DeskModel):
    symbol: str = Field(min_length=1)
    name: str = Field(min_length=1)
    mainline: str = Field(pattern=r"^(M[1-5]|INDEPENDENT)$")
    mainline_binding_status: Literal["BOUND", "UNBOUND_STANDALONE"] = "BOUND"
    category: Literal["leader", "dip", "hedge", "spec", "avoid", "watch"]
    category_label: str
    summary: str
    valuation: SetupValuation
    drawdown_52w_pct: FiniteFloat | None = Field(default=None, ge=0, le=100)
    high_52w: FiniteFloat | None = Field(default=None, gt=0)
    last_price: FiniteFloat | None = Field(default=None, gt=0)
    invalidation_price: FiniteFloat | None = Field(default=None, gt=0)
    target_price: FiniteFloat | None = Field(default=None, gt=0)
    reward_risk: FiniteFloat | None = Field(default=None, ge=0)
    as_of: CleanTimestampStr | None = None
    source_url: RequiredHttpUrl
    evidence_status: Literal["available", "partial", "unavailable"]
    scenario_note: str
    technicals: QuantTechnicals | None = None
    risk_guide: ReferenceRiskGuide | None = None
    rank: int | None = Field(default=None, ge=1, le=25)
    conviction_score: int | None = Field(default=None, ge=0, le=100)
    raw_conviction_score: int | None = Field(default=None, ge=0, le=100)
    cap_reasons: list[str] = Field(default_factory=list)
    conviction_tier: Literal["A", "B", "C", "D"] | None = None
    conviction_label: str = ""
    pillars: ConvictionPillars | None = None
    scenario_basis: str = ""
    entry_zone: str = ""
    action_plan: str = ""
    mainline_title: str = ""
    position_pct: FiniteFloat = Field(default=0.0, ge=0.0, le=35.0)
    position_label: str = ""
    position_tone: Tone = "slate"
    valuation_tag: str = ""
    valuation_score: int | None = Field(default=None, ge=0, le=100)
    ah_price: FiniteFloat | None = Field(default=None, gt=0)
    ah_chg: FiniteFloat | None = None
    ah_session: Literal["NIGHT_SESSION", "PRE_MARKET", "AFTER_HOURS"] | None = None
    ah_ts_utc: CleanTimestampStr | None = None
    ah_trade_date: IsoDateStr | None = None
    ah_source: str | None = None
    catalyst_note: str = ""
    execution_status: str | None = None
    extended_price_risk_preview: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _check_scenario(self) -> ResearchSetup:
        levels = (self.invalidation_price, self.target_price, self.reward_risk)
        if all(level is None for level in levels):
            return self
        if any(level is None for level in levels) or self.last_price is None:
            raise ValueError("Scenario requires both levels, price, and reward/risk")
        if not self.invalidation_price < self.last_price < self.target_price:
            raise ValueError("Scenario must bracket the observed price")
        expected = (self.target_price - self.last_price) / (self.last_price - self.invalidation_price)
        if not math.isclose(self.reward_risk, round(expected, 2), abs_tol=0.005):
            raise ValueError("Reward/risk must agree with scenario levels")
        return self


class AnchorReview(_DeskModel):
    mainline: str = Field(pattern=r"^M[1-5]$")
    anchor_symbol: str
    candidate_symbol: str
    anchor_r5: FiniteFloat
    candidate_r5: FiniteFloat
    lead_sessions: int = Field(ge=3)
    governance_window: str
    structural_change_allowed: bool
    as_of: IsoDateStr


class ThemeComparison(_DeskModel):
    name: str
    members: list[str]
    as_of: IsoDateStr
    r5: FiniteFloat
    r20: FiniteFloat
    excess5: FiniteFloat
    rrg_quadrant: Literal["LEADING", "IMPROVING", "WEAKENING", "LAGGING", "NEUTRAL"] | None = None
    rrg_rs_ratio: FiniteFloat | None = None
    rrg_rs_momentum: FiniteFloat | None = None


class VixTermSignal(_DeskModel):
    """#74 VIX/VIX3M Term Structure Signal (Signal-Only; zero short-VIX execution)."""

    vix: FiniteFloat | None = None
    vix3m: FiniteFloat | None = None
    ratio: FiniteFloat | None = None
    status: Literal["normal", "amber_elevated", "amber_inverted", "red_crisis", "pending"] = "pending"
    label: str = "波动率期限待补"
    budget_cap_pct: int = Field(default=100, ge=0, le=100)
    signal_only_no_short_vix: Literal[True] = True


class YieldCurveRegime(_DeskModel):
    """#73* Treasury Yield Curve Slope & 4-Quadrant State Machine (Signal-Only Strip)."""

    y10: FiniteFloat | None = None
    y2: FiniteFloat | None = None
    y3m: FiniteFloat | None = None
    spread_10y_2y: FiniteFloat | None = None
    spread_10y_3m: FiniteFloat | None = None
    delta_spread_20d: FiniteFloat | None = None
    delta_y10_20d: FiniteFloat | None = None
    min_spread_120d: FiniteFloat | None = None
    quadrant: Literal[
        "bull_steepener",
        "bear_steepener",
        "bull_flattener",
        "bear_flattener",
        "neutral",
        "pending",
    ] = "pending"
    quadrant_cn: str = "数据待补"
    recession_steepening_alert: bool = False
    source: str = "DATA_PENDING"
    consistency_status: Literal["CLOSED", "DEGRADED_UNCLOSED", "PENDING"] = "PENDING"
    leg_dates: dict[str, str] = Field(default_factory=dict)
    leg_sources: dict[str, str] = Field(default_factory=dict)
    spread_derivation: str = ""
    summary: str = ""


class GemRotationSignal(_DeskModel):
    """#46 Dual Momentum GEM (2022 Inflation-Safe with BIL/GLD fallback) & #50 Stock-Bond Corr."""

    state: Literal["US_EQUITY", "INTL_EQUITY", "DEFENSIVE_BOND_GOLD", "CASH_BIL", "PENDING"] = "PENDING"
    label: str = "GEM 状态待补"
    horizon_days: int = Field(default=0, ge=0)
    window_start_date: str | None = None
    window_end_date: str | None = None
    price_basis: str = ""
    rf_ann_pct: FiniteFloat | None = None
    bil_ret_pct: FiniteFloat | None = None
    cash_hurdle_pct: FiniteFloat | None = None
    spy_ret_pct: FiniteFloat | None = None
    vxus_ret_pct: FiniteFloat | None = None
    agg_ret_pct: FiniteFloat | None = None
    gld_ret_pct: FiniteFloat | None = None
    defensive_pick: Literal["AGG", "GLD", "BIL", "NONE"] = "NONE"
    stock_bond_corr_60d: FiniteFloat | None = None
    inflation_rate_shock: bool = False
    summary: str = ""


class TsmomAssetSignal(_DeskModel):
    """#29 Cross-Asset Composite TSMOM (1M/3M/12M excess) + #27 Wilder ADX(14) trend strength."""

    sym: str = Field(min_length=1)
    name: str = ""
    ret_1m_pct: FiniteFloat | None = None
    ret_3m_pct: FiniteFloat | None = None
    ret_12m_pct: FiniteFloat | None = None
    composite_score: FiniteFloat = 0.0
    trend_state: Literal["BULL", "NEUTRAL", "BEAR"] = "NEUTRAL"
    adx14: FiniteFloat | None = None
    adx_label: str = ""


class MacroRegimeSignals(_DeskModel):
    """Structured Wave 2 deterministic macro signals persisted into state.json & bridged to Scout Desk."""

    vix_term: VixTermSignal = Field(default_factory=VixTermSignal)
    yield_curve: YieldCurveRegime = Field(default_factory=YieldCurveRegime)
    gem: GemRotationSignal = Field(default_factory=GemRotationSignal)
    tsmom: list[TsmomAssetSignal] = Field(default_factory=list)
    tsmom_bull_count: int = Field(default=0, ge=0)
    tsmom_total_count: int = Field(default=0, ge=0)
    as_of_utc: CleanTimestampStr | None = None


class StateResponse(_DeskModel):
    session_rotation: SessionRotation | None = None
    theme_comparison: list[ThemeComparison] = Field(default_factory=list)
    serverSyncedAt: SyncedTimestampStr
    meta: MetaInfo
    mainlines: list[MainlineItem] = Field(default_factory=list)
    overseas_watch: str = ""
    rotation_note: str = ""
    candidates: list[CandidateItem] = Field(default_factory=list)
    linkage: list[LinkageStory] = Field(default_factory=list)
    macro: list[MacroDimItem] = Field(default_factory=list)
    calendar: list[CalendarEvent] = Field(default_factory=list)
    history: list[HistoryEntry] = Field(default_factory=list)
    analytics: AnalyticsData
    setups: list[ResearchSetup] = Field(default_factory=list, max_length=16)
    anchor_reviews: list[AnchorReview] = Field(default_factory=list, max_length=5)
    quant_alerts: list[QuantAlert] = Field(default_factory=list)
    red_team_review: RedTeamReview | None = None
    red_team_status: dict[str, Any] | None = None
    evolution: EvolutionSummary | None = None
    macro_regime_signals: MacroRegimeSignals | None = None
    build_meta: dict[str, Any] | None = None


class NewsItem(_DeskModel):
    event_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    summary: str = ""
    tag: str = Field(min_length=1)
    source: str = Field(min_length=1)
    pubDate: CleanTimestampStr | Literal["发布时间未提供"]
    link: RequiredHttpUrl
    importance: int = Field(default=1, ge=1, le=3)


class NewsResponse(_DeskModel):
    updatedAt: SyncedTimestampStr
    count: int = Field(ge=0)
    items: list[NewsItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_count_matches_items(self) -> NewsResponse:
        if self.count != len(self.items):
            raise ValueError(
                f"NewsResponse count ({self.count}) != len(items) ({len(self.items)})"
            )
        return self
