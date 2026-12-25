"""CLI research pipeline: ingest -> state machine -> synthesis -> audit -> atomic save & KV publish."""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import logging
import os
import re
import sys
import uuid
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from src.config import TZ_CN, TZ_ET, format_utc_iso, get_market_close, load_settings
from src.ingestion import IngestionBundle, annotate_live_quote_freshness, run_ingestion
from src.ingestion.fast_live import extract_active_state_symbols
from src.ingestion.market_data import enrich_snapshot_with_catalysts
from src.models.schemas import LiveResponse, NewsResponse, StateResponse
from src.research import ResearchResult, load_previous_state, run_research_cycle
from src.storage import atomic_write_json_file, cross_process_write_lock

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

DEFAULT_CF_KV_NAMESPACE_ID = "abc99f1cc4ae4314a085daa5d0006076"
RELEASE_MANIFEST_KEY = "release_manifest"
_KV_RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_REBALANCE_HISTORY_TYPES = frozenset({"晋升主线", "降级淘汰", "主线复盘"})
_HISTORY_TS_RE = re.compile(r"^(\d{4})[-/](\d{2})[-/](\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?")


def _kv_timeout(timeout_sec: float) -> httpx.Timeout:
    return httpx.Timeout(
        connect=min(5.0, timeout_sec),
        read=timeout_sec,
        write=timeout_sec,
        pool=min(5.0, timeout_sec),
    )


def _already_rebalanced_after_close(prev_state: StateResponse | None, now_utc: datetime) -> bool:
    """Return True if prev_state already logged a post-close rebalance on the same ET trading day."""
    if prev_state is None or not prev_state.history:
        return False
    et_now = now_utc.astimezone(TZ_ET)
    close_h = get_market_close(et_now.date()).hour
    rebalance_start = time(close_h, 30)
    for entry in prev_state.history:
        if entry.type not in _REBALANCE_HISTORY_TYPES:
            continue
        m = _HISTORY_TS_RE.match(entry.time)
        if not m:
            continue
        try:
            dt_cn = datetime(
                int(m.group(1)),
                int(m.group(2)),
                int(m.group(3)),
                int(m.group(4)),
                int(m.group(5)),
                int(m.group(6) or 0),
                tzinfo=TZ_CN,
            )
        except ValueError:
            continue
        dt_et = dt_cn.astimezone(TZ_ET)
        if dt_et.date() == et_now.date() and dt_et.time() >= rebalance_start:
            return True
    return False


async def _get_kv_state_with_retry(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    *,
    retry_delays: tuple[float, ...] = (0.25, 0.6),
) -> httpx.Response:
    total_attempts = 1 + len(retry_delays)
    last_exc: Exception | None = None
    for attempt in range(total_attempts):
        try:
            resp = await client.get(url, headers=headers)
            if resp.status_code in _KV_RETRYABLE_STATUSES and attempt < total_attempts - 1:
                logger.warning(
                    "Cloudflare KV GET state returned HTTP %d (attempt %d/%d); retrying",
                    resp.status_code,
                    attempt + 1,
                    total_attempts,
                )
                await asyncio.sleep(retry_delays[attempt])
                continue
            return resp
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt < total_attempts - 1:
                logger.warning(
                    "Cloudflare KV GET state network error (attempt %d/%d): %s; retrying",
                    attempt + 1,
                    total_attempts,
                    type(exc).__name__,
                )
                await asyncio.sleep(retry_delays[attempt])
                continue
            raise
    assert last_exc is not None
    raise last_exc


async def _put_kv_value_with_retry(
    client: httpx.AsyncClient,
    url: str,
    key: str,
    body: bytes,
    headers: dict[str, str],
    *,
    retry_delays: tuple[float, ...] = (0.35, 0.9),
) -> bool:
    total_attempts = 1 + len(retry_delays)
    last_err: Exception | None = None
    for attempt in range(total_attempts):
        try:
            resp = await client.put(url, headers=headers, content=body)
            if resp.status_code in _KV_RETRYABLE_STATUSES and attempt < total_attempts - 1:
                logger.warning(
                    "Cloudflare KV PUT '%s' returned HTTP %d (attempt %d/%d); retrying",
                    key,
                    resp.status_code,
                    attempt + 1,
                    total_attempts,
                )
                await asyncio.sleep(retry_delays[attempt])
                continue
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Cloudflare KV PUT '{key}' failed ({resp.status_code}): {resp.text[:300]}"
                )
            parsed = resp.json()
            if not parsed.get("success", False):
                raise RuntimeError(f"Cloudflare KV PUT '{key}' rejected: {parsed}")
            return True
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = exc
            if attempt < total_attempts - 1:
                logger.warning(
                    "Cloudflare KV PUT '%s' network error (attempt %d/%d): %s; retrying",
                    key,
                    attempt + 1,
                    total_attempts,
                    type(exc).__name__,
                )
                await asyncio.sleep(retry_delays[attempt])
                continue
            raise RuntimeError(f"Cloudflare KV PUT '{key}' transport failed: {exc}") from exc
    raise RuntimeError(f"Cloudflare KV PUT '{key}' failed after retries: {last_err}")


def atomic_write_json(path: Path, payload: BaseModel | dict[str, Any]) -> Path:
    """Atomically write JSON payload to disk using a unique temp file + os.replace."""
    data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
    return atomic_write_json_file(path, data)


def _make_release_id(now_utc: datetime | None = None) -> str:
    ts = now_utc or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return f"{ts.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"


def _is_release_manifest(obj: Any) -> bool:
    return (
        isinstance(obj, dict)
        and isinstance(obj.get("releaseId"), str)
        and bool(obj["releaseId"].strip())
        and isinstance(obj.get("keys"), dict)
    )


async def read_committed_kv_bundle(
    client: httpx.AsyncClient,
    *,
    account_id: str,
    api_token: str,
    namespace_id: str = DEFAULT_CF_KV_NAMESPACE_ID,
    logical_keys: tuple[str, ...] = ("state", "live", "news"),
    retry_delays: tuple[float, ...] = (0.25, 0.6),
) -> dict[str, Any]:
    """Read a consistent committed KV release via `release_manifest`, falling back to legacy keys."""
    base = (
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
        f"/storage/kv/namespaces/{namespace_id}/values"
    )
    headers = {"Authorization": f"Bearer {api_token}"}

    manifest_resp = await _get_kv_state_with_retry(
        client, f"{base}/{RELEASE_MANIFEST_KEY}", headers, retry_delays=retry_delays
    )
    manifest: dict[str, Any] | None = None
    if manifest_resp.status_code != 404:
        manifest_resp.raise_for_status()
        parsed_manifest = manifest_resp.json()
        if _is_release_manifest(parsed_manifest):
            manifest = parsed_manifest

    out: dict[str, Any] = {"releaseId": manifest["releaseId"] if manifest else None}
    for k in logical_keys:
        target_key = manifest["keys"].get(k, k) if manifest else k
        resp = await _get_kv_state_with_retry(
            client, f"{base}/{target_key}", headers, retry_delays=retry_delays
        )
        if resp.status_code == 404:
            out[k] = None
        else:
            resp.raise_for_status()
            out[k] = resp.json()
    return out


async def publish_to_cloudflare_kv(
    *,
    state: StateResponse | None = None,
    live: LiveResponse | None = None,
    news: NewsResponse | None = None,
    account_id: str,
    api_token: str,
    namespace_id: str = DEFAULT_CF_KV_NAMESPACE_ID,
    timeout_sec: float = 20.0,
    retry_delays: tuple[float, ...] = (0.35, 0.9),
    release_id: str | None = None,
    publish_report: dict[str, Any] | None = None,
) -> dict[str, bool]:
    """Push validated payloads into Cloudflare Workers KV.

    - Coordinated research releases (`state is not None`): write all payloads to versioned
      keys (`v:<release_id>:<key>`) first, then atomically flip the single `release_manifest`
      commit pointer only after every staged write succeeds. If any key fails, the commit
      pointer is untouched so readers continue reading the prior complete committed release.
    - Independent channel refreshes (`state is None`, e.g. live/news fallback): write each
      channel independently to its top-level key and record per-channel success/timestamps
      in `publish_report` without touching `release_manifest` or `state`.
    """
    if not account_id or not api_token:
        raise ValueError("CF_ACCOUNT_ID and CF_API_TOKEN are required for KV publishing")

    base = (
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
        f"/storage/kv/namespaces/{namespace_id}/values"
    )
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json; charset=utf-8",
    }
    entries: dict[str, bytes] = {}
    channel_timestamps: dict[str, str] = {}
    if state is not None:
        entries["state"] = json.dumps(state.model_dump(mode="json"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        channel_timestamps["state"] = state.serverSyncedAt
    if live is not None:
        entries["live"] = json.dumps(live.model_dump(mode="json"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        channel_timestamps["live"] = live.batchUpdatedAt or live.updatedAt
    if news is not None:
        entries["news"] = json.dumps(news.model_dump(mode="json"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        channel_timestamps["news"] = news.updatedAt
    if not entries:
        raise ValueError("At least one payload (state, live, or news) is required for KV publishing")

    keys = list(entries.keys())
    now_iso = format_utc_iso(datetime.now(timezone.utc))

    async with httpx.AsyncClient(timeout=_kv_timeout(timeout_sec)) as client:
        if state is not None:
            rid = release_id or _make_release_id()
            staged_map = {k: f"v:{rid}:{k}" for k in keys}
            # Phase 1: stage all versioned payloads; abort before commit pointer if any write fails.
            stage_results = await asyncio.gather(
                *(
                    _put_kv_value_with_retry(
                        client,
                        f"{base}/{staged_map[key]}",
                        staged_map[key],
                        entries[key],
                        headers,
                        retry_delays=retry_delays,
                    )
                    for key in keys
                ),
                return_exceptions=True,
            )
            channel_outcomes: dict[str, dict[str, Any]] = {}
            first_exc: Exception | None = None
            for key, res in zip(keys, stage_results):
                if isinstance(res, Exception):
                    channel_outcomes[key] = {
                        "ok": False,
                        "key": staged_map[key],
                        "updatedAt": channel_timestamps.get(key),
                        "error": str(res),
                    }
                    if first_exc is None:
                        first_exc = res
                else:
                    channel_outcomes[key] = {
                        "ok": True,
                        "key": staged_map[key],
                        "updatedAt": channel_timestamps.get(key),
                        "committedAtUtc": now_iso,
                    }
            if publish_report is not None:
                publish_report.update(
                    {
                        "mode": "versioned_commit",
                        "releaseId": rid,
                        "committed": False,
                        "channels": channel_outcomes,
                    }
                )
            if first_exc is not None:
                raise first_exc

            # Phase 2: single atomic commit pointer flip.
            manifest_payload = {
                "version": 1,
                "releaseId": rid,
                "committedAtUtc": now_iso,
                "keys": staged_map,
                "channelTimestamps": channel_timestamps,
            }
            manifest_bytes = json.dumps(manifest_payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            await _put_kv_value_with_retry(
                client,
                f"{base}/{RELEASE_MANIFEST_KEY}",
                RELEASE_MANIFEST_KEY,
                manifest_bytes,
                headers,
                retry_delays=retry_delays,
            )
            if publish_report is not None:
                publish_report["committed"] = True
                publish_report["committedAtUtc"] = now_iso
                publish_report["manifestKey"] = RELEASE_MANIFEST_KEY
            return {k: True for k in keys}

        # Independent channel refresh (live / news without coordinated state commit)
        # Write immutable reverse-timestamp keys (`kv_v:<key>:...`) alongside channel keys to eliminate overwrite races (M5).
        secondary_ts_map: dict[str, str | None] = {
            "live": live.rotationUpdatedAt if live is not None else None,
            "news": news.updatedAt if news is not None else None,
        }
        vkey_map = {
            key: _monotonic_version_key(key, channel_timestamps.get(key), secondary_ts_map.get(key), writer_tag="py")
            for key in keys
        }

        async def _put_channel_ordered(key: str) -> None:
            vk = vkey_map[key]
            await _put_kv_value_with_retry(
                client,
                f"{base}/{vk}?expiration_ttl={_MONOTONIC_KV_TTL_SEC}",
                vk,
                entries[key],
                headers,
                retry_delays=retry_delays,
            )
            await _put_kv_value_with_retry(
                client,
                f"{base}/{key}",
                key,
                entries[key],
                headers,
                retry_delays=retry_delays,
            )

        indep_results = await asyncio.gather(
            *(_put_channel_ordered(key) for key in keys),
            return_exceptions=True,
        )
        outcomes_bool: dict[str, bool] = {}
        channel_meta: dict[str, dict[str, Any]] = {}
        first_err: Exception | None = None
        for key, res in zip(keys, indep_results):
            if isinstance(res, Exception):
                outcomes_bool[key] = False
                channel_meta[key] = {
                    "ok": False,
                    "key": key,
                    "versionKey": vkey_map[key],
                    "updatedAt": channel_timestamps.get(key),
                    "error": str(res),
                }
                if first_err is None:
                    first_err = res
            else:
                outcomes_bool[key] = True
                channel_meta[key] = {
                    "ok": True,
                    "key": key,
                    "versionKey": vkey_map[key],
                    "updatedAt": channel_timestamps.get(key),
                    "publishedAtUtc": now_iso,
                }
        if publish_report is not None:
            publish_report.update(
                {
                    "mode": "independent",
                    "channels": channel_meta,
                }
            )
        if first_err is not None:
            raise first_err
        return outcomes_bool


_MONOTONIC_MAX_MS = 9_999_999_999_999
_MONOTONIC_KV_PREFIX = "kv_v:"
_MONOTONIC_KV_TTL_SEC = 7 * 86400


def _cn_ts_to_utc_ms(ts_str: str | None) -> int | None:
    if not ts_str or not isinstance(ts_str, str):
        return None
    m = re.match(r"^(\d{4})[-/](\d{2})[-/](\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?", ts_str.strip())
    if not m:
        return None
    try:
        dt_cn = datetime(
            int(m.group(1)),
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
            int(m.group(6) or 0),
            tzinfo=TZ_CN,
        )
        return int(dt_cn.astimezone(timezone.utc).timestamp() * 1000)
    except ValueError:
        return None


def _monotonic_version_key(logical_key: str, primary_ts: str | None, secondary_ts: str | None = None, writer_tag: str = "py") -> str:
    p_ms = _cn_ts_to_utc_ms(primary_ts) or int(datetime.now(timezone.utc).timestamp() * 1000)
    s_ms = _cn_ts_to_utc_ms(secondary_ts) or p_ms
    inv_p = f"{max(0, _MONOTONIC_MAX_MS - p_ms):013d}"
    inv_s = f"{max(0, _MONOTONIC_MAX_MS - s_ms):013d}"
    tag = re.sub(r"[^A-Za-z0-9_-]", "", writer_tag)[:16] or "py"
    return f"{_MONOTONIC_KV_PREFIX}{logical_key}:{inv_p}:{inv_s}:{tag}_{uuid.uuid4().hex[:6]}"


def _write_snapshot(
    data_dir: Path,
    now_utc: datetime,
    bundle: IngestionBundle,
    research: ResearchResult,
) -> Path:
    """Persist a full, auditable point-in-time judgment snapshot under data/snapshots/."""
    et_now = now_utc.astimezone(TZ_ET)
    snap_dir = data_dir / "snapshots"
    snap_name = f"{et_now.strftime('%Y-%m-%d_%H%M%S')}_et.json"
    audit_passed = sum(1 for c in research.audit.checks if c.passed)
    audit_total = len(research.audit.checks)
    evo = research.state.evolution
    publish_batch_id = (
        evo.publish_batch_id
        if (evo is not None and evo.publish_batch_id)
        else f"batch-{et_now.strftime('%Y%m%dT%H%M%S')}-et"
    )
    snapshot_payload = {
        "publishBatchId": publish_batch_id,
        "evolutionRulesVersion": evo.rules_version if evo is not None else None,
        "ledgerSha256": evo.ledger_sha256 if evo is not None else None,
        "generatedAtUtc": format_utc_iso(now_utc),
        "etTime": et_now.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "serverSyncedAt": research.state.serverSyncedAt,
        "engineMode": research.engine_mode,
        "modelUsed": research.model_used,
        "fallbackReason": research.fallback_reason,
        "governanceWindow": research.governance.window,
        "marketSession": research.governance.market_session,
        "allowStructuralRebalance": research.governance.allow_structural_rebalance,
        "ingestionSummary": bundle.summary_dict(),
        "auditPassed": audit_passed,
        "auditTotal": audit_total,
        "auditRepairs": research.audit.repairs,
        "auditSummary": research.audit.summary,
        "meta": research.state.meta.model_dump(mode="json"),
        "mainlines": [m.model_dump(mode="json") for m in research.state.mainlines],
        "candidates": [c.model_dump(mode="json") for c in research.state.candidates],
        "setups": [s.model_dump(mode="json") for s in research.state.setups],
        "evolution": (
            research.state.evolution.model_dump(mode="json")
            if research.state.evolution is not None
            else None
        ),
    }
    written = atomic_write_json(snap_dir / snap_name, snapshot_payload)
    # P2-1: Rolling retention for point-in-time snapshots (keep latest 60 files to prevent unbounded VPS disk growth)
    try:
        snaps = sorted(snap_dir.glob("*_et.json"), key=lambda p: p.name, reverse=True)
        for stale_snap in snaps[60:]:
            stale_snap.unlink(missing_ok=True)
    except OSError as exc:
        logger.debug("Snapshot pruning skipped: %s", exc)
    return written


async def run_pipeline(
    *,
    data_dir: Path | None = None,
    use_llm: bool = True,
    force_rebalance: bool = False,
    catchup_rebalance: bool = False,
    publish_kv: bool = False,
    include_screener: bool = True,
    now_utc: datetime | None = None,
    fast_event_mode: bool = False,
    event_context: str = "",
) -> dict[str, Any]:
    """Execute the full M2 + M3 pipeline, persist artifacts, and optionally publish KV."""
    settings = load_settings()
    target_dir = data_dir or settings.data_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    ts_now = now_utc or datetime.now(timezone.utc)
    if ts_now.tzinfo is None:
        ts_now = ts_now.replace(tzinfo=timezone.utc)

    kv_id = os.getenv("CF_KV_NAMESPACE_ID", "").strip() or DEFAULT_CF_KV_NAMESPACE_ID
    restored_state: StateResponse | None = None

    # CI runners are ephemeral: recover the durable accepted state (versioned manifest first, legacy fallback).
    if publish_kv:
        if not settings.cf_account_id or not settings.cf_api_token:
            raise ValueError("Cloudflare credentials required before ingestion")
        base_kv_url = (
            f"https://api.cloudflare.com/client/v4/accounts/{settings.cf_account_id}"
            f"/storage/kv/namespaces/{kv_id}/values"
        )
        auth_headers = {"Authorization": f"Bearer {settings.cf_api_token}"}
        async with httpx.AsyncClient(timeout=_kv_timeout(20.0)) as client:
            manifest_resp = await _get_kv_state_with_retry(
                client, f"{base_kv_url}/{RELEASE_MANIFEST_KEY}", auth_headers
            )
            state_key = "state"
            direct_state_json: Any = None
            if manifest_resp.status_code != 404:
                manifest_resp.raise_for_status()
                maybe_manifest = manifest_resp.json()
                if _is_release_manifest(maybe_manifest) and isinstance(maybe_manifest["keys"].get("state"), str):
                    state_key = maybe_manifest["keys"]["state"]
                elif isinstance(maybe_manifest, dict) and "mainlines" in maybe_manifest:
                    # Compatible with single-response mock clients returning StateResponse directly.
                    direct_state_json = maybe_manifest

            if direct_state_json is not None:
                restored_state = StateResponse.model_validate(direct_state_json)
                atomic_write_json(target_dir / "state.json", restored_state)
            else:
                response = await _get_kv_state_with_retry(
                    client, f"{base_kv_url}/{state_key}", auth_headers
                )
                if response.status_code == 404:
                    if (target_dir / "state.json").exists():
                        raise ValueError("Remote state missing while local state exists; refusing divergent publication")
                else:
                    response.raise_for_status()
                    restored_state = StateResponse.model_validate(response.json())
                    atomic_write_json(target_dir / "state.json", restored_state)

    effective_force_rebalance = force_rebalance
    if catchup_rebalance and not force_rebalance:
        prior = restored_state if restored_state is not None else load_previous_state(target_dir / "state.json")
        if _already_rebalanced_after_close(prior, ts_now):
            logger.info("Skipping catchup rebalance: post-close rebalance already recorded today")
            effective_force_rebalance = False
        else:
            effective_force_rebalance = True

    from src.research import load_scout_us_bridge
    from src.research.evolution import extract_open_ledger_symbols
    from src.storage import async_cross_desk_heavy_scan_lock

    prior_for_pins = restored_state if restored_state is not None else load_previous_state(target_dir / "state.json")
    scout_bridge_syms = [str(it.get("symbol") or "").upper() for it in load_scout_us_bridge(now_utc=ts_now)]
    open_ledger_syms = extract_open_ledger_symbols(target_dir / "state.json", limit=12)

    async with async_cross_desk_heavy_scan_lock(timeout_sec=15.0 if fast_event_mode else 45.0):
        bundle = await run_ingestion(
            now_utc=ts_now,
            include_screener=include_screener,
            fast_event_mode=fast_event_mode,
        )
        if prior_for_pins is not None or scout_bridge_syms or open_ledger_syms:
            pinned_missing: list[str] = [
                s
                for s in (*scout_bridge_syms, *open_ledger_syms)
                if re.fullmatch(r"[A-Z]{1,5}(?:[.-][A-Z]{1,2})?", s) and s not in bundle.market.series_map
            ]
            pinned_missing = list(dict.fromkeys(pinned_missing))
            for raw_tok in extract_active_state_symbols(prior_for_pins):
                sym_u = (raw_tok or "").strip().upper()
                if (
                    re.fullmatch(r"[A-Z]{1,5}(?:[.-][A-Z]{1,2})?", sym_u)
                    and sym_u not in bundle.market.series_map
                    and sym_u not in pinned_missing
                ):
                    pinned_missing.append(sym_u)
            if pinned_missing:
                bundle.market = await enrich_snapshot_with_catalysts(
                    bundle.market,
                    [],
                    now_utc=ts_now,
                    max_count=0,
                    pinned_symbols=tuple(pinned_missing),
                )
                bundle.market.live = annotate_live_quote_freshness(bundle.market.live, bundle.market.fetched_at_utc)
    from src.scheduler import parse_cn_timestamp_utc
    from src.storage import cross_process_write_lock

    live_path = target_dir / "live.json"
    news_path = target_dir / "news.json"
    with cross_process_write_lock(target_dir):
        # P1-5: Never regress fresher high-frequency fast_live disk quotes with a slower Yahoo snapshot,
        # while still backfilling daily r5/r20 (and missing regular chg at identical close) from the full snapshot.
        should_write_live = True
        merged_existing_live: LiveResponse | None = None
        if live_path.is_file():
            try:
                existing_raw = json.loads(live_path.read_text(encoding="utf-8"))
                existing_dt = parse_cn_timestamp_utc(
                    existing_raw.get("batchUpdatedAt") or existing_raw.get("updatedAt")
                )
                incoming_dt = parse_cn_timestamp_utc(
                    bundle.live_response.batchUpdatedAt or bundle.live_response.updatedAt
                )
                if existing_dt is not None and incoming_dt is not None and existing_dt > incoming_dt:
                    should_write_live = False
                    existing_model = LiveResponse.model_validate(existing_raw)
                    inc_by_sym = {q.sym: q for q in bundle.live_response.quotes}
                    backfilled_quotes = []
                    backfill_changed = False
                    for eq in existing_model.quotes:
                        iq = inc_by_sym.get(eq.sym)
                        if iq is None:
                            backfilled_quotes.append(eq)
                            continue
                        q_upd: dict[str, Any] = {}
                        if eq.r5 is None and iq.r5 is not None:
                            q_upd["r5"] = iq.r5
                        if eq.r20 is None and iq.r20 is not None:
                            q_upd["r20"] = iq.r20
                        if (
                            eq.chg is None
                            and iq.chg is not None
                            and eq.price is not None
                            and iq.price is not None
                            and abs(eq.price - iq.price) <= max(0.02, iq.price * 0.002)
                        ):
                            q_upd["chg"] = iq.chg
                        if q_upd:
                            backfill_changed = True
                            backfilled_quotes.append(eq.model_copy(update=q_upd))
                        else:
                            backfilled_quotes.append(eq)
                    if backfill_changed:
                        merged_existing_live = existing_model.model_copy(update={"quotes": backfilled_quotes})
                    else:
                        merged_existing_live = existing_model
            except Exception:
                should_write_live = True
        if should_write_live:
            live_path = atomic_write_json(live_path, bundle.live_response)
        elif merged_existing_live is not None:
            live_path = atomic_write_json(live_path, merged_existing_live)
        news_path = atomic_write_json(news_path, bundle.news_response)

    try:
        research = await run_research_cycle(
            bundle,
            state_path=target_dir / "state.json",
            persist=True,
            force_rebalance=effective_force_rebalance,
            use_llm=use_llm,
            fast_event_mode=fast_event_mode,
            event_context=event_context,
        )
    except Exception:
        if publish_kv:
            # Preserve prior accepted research state while still keeping KV live quotes & news fresh.
            try:
                await publish_to_cloudflare_kv(
                    state=None,
                    live=bundle.live_response,
                    news=bundle.news_response,
                    account_id=settings.cf_account_id,
                    api_token=settings.cf_api_token,
                    namespace_id=kv_id,
                )
                logger.warning("Research cycle failed; published fresh live/news to KV while preserving prior state")
            except Exception as kv_exc:
                logger.warning("Fallback live/news KV publish also failed: %s", kv_exc)
        gc.collect()
        raise

    state_path = research.saved_path or (target_dir / "state.json")
    # Ensure every symbol present in final setups/mainlines/candidates is covered by live.json
    # without clobbering a fresher fast_live disk snapshot.
    base_live_for_active = bundle.live_response
    if live_path.is_file():
        try:
            disk_live_raw = json.loads(live_path.read_text(encoding="utf-8"))
            disk_dt = parse_cn_timestamp_utc(
                disk_live_raw.get("batchUpdatedAt") or disk_live_raw.get("updatedAt")
            )
            inc_dt = parse_cn_timestamp_utc(
                bundle.live_response.batchUpdatedAt or bundle.live_response.updatedAt
            )
            if disk_dt is not None and inc_dt is not None and disk_dt > inc_dt:
                base_live_for_active = LiveResponse.model_validate(disk_live_raw)
        except Exception:
            base_live_for_active = bundle.live_response

    inc_by_sym = {q.sym: q for q in bundle.live_response.quotes}
    backfilled_live_changed = False
    repaired_base_quotes = []
    for q_base in base_live_for_active.quotes:
        q_inc = inc_by_sym.get(q_base.sym)
        if q_inc is not None:
            q_upd: dict[str, Any] = {}
            if q_base.r5 is None and q_inc.r5 is not None:
                q_upd["r5"] = q_inc.r5
            if q_base.r20 is None and q_inc.r20 is not None:
                q_upd["r20"] = q_inc.r20
            if q_base.chg is None and q_inc.chg is not None:
                q_upd["chg"] = q_inc.chg
            if q_upd:
                q_base = q_base.model_copy(update=q_upd)
                backfilled_live_changed = True
        repaired_base_quotes.append(q_base)
    if backfilled_live_changed:
        base_live_for_active = base_live_for_active.model_copy(update={"quotes": repaired_base_quotes})

    existing_live_syms = {q.sym for q in base_live_for_active.quotes}
    added_live_quotes = []
    for q_inc in bundle.live_response.quotes:
        if q_inc.sym not in existing_live_syms:
            added_live_quotes.append(q_inc)
            existing_live_syms.add(q_inc.sym)
    for sym_act in extract_active_state_symbols(research.state):
        if sym_act in existing_live_syms:
            continue
        ser_act = bundle.market.series_map.get(sym_act)
        if ser_act is not None and ser_act.quote is not None:
            added_live_quotes.append(ser_act.quote)
            existing_live_syms.add(sym_act)
    if added_live_quotes or backfilled_live_changed:
        merged_quotes = [*base_live_for_active.quotes, *added_live_quotes]
        ref_utc = (
            parse_cn_timestamp_utc(base_live_for_active.batchUpdatedAt or base_live_for_active.updatedAt)
            or bundle.fetched_at_utc
        )
        updated_live = annotate_live_quote_freshness(
            base_live_for_active.model_copy(
                update={"count": len(merged_quotes), "quotes": merged_quotes}
            ),
            ref_utc,
        )
        bundle.market.live = updated_live
        if "live_response" in getattr(bundle, "__dict__", {}):
            bundle.live_response = updated_live
        with cross_process_write_lock(target_dir):
            live_path = atomic_write_json(live_path, updated_live)
    snap_path = _write_snapshot(target_dir, bundle.fetched_at_utc, bundle, research)

    kv_status: dict[str, bool] = {}
    kv_report: dict[str, Any] = {}
    if publish_kv:
        kv_status = await publish_to_cloudflare_kv(
            state=research.state,
            live=bundle.live_response,
            news=bundle.news_response,
            account_id=settings.cf_account_id,
            api_token=settings.cf_api_token,
            namespace_id=kv_id,
            publish_report=kv_report,
        )

    audit_passed = sum(1 for c in research.audit.checks if c.passed)
    audit_total = len(research.audit.checks)
    summary_out = {
        "engine_mode": research.engine_mode,
        "model_used": research.model_used,
        "fallback_reason": research.fallback_reason,
        "governance_window": research.governance.window,
        "market_session": research.governance.market_session,
        "quotes_count": bundle.live_response.count,
        "news_count": bundle.news_response.count,
        "audit_passed": audit_passed,
        "audit_total": audit_total,
        "state_path": str(state_path),
        "live_path": str(live_path),
        "news_path": str(news_path),
        "snapshot_path": str(snap_path),
        "kv_published": kv_status,
        "kv_publish_report": kv_report,
    }
    del bundle, research
    gc.collect()
    return summary_out


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stock Trading Desk v2.0 — Research Pipeline CLI",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable Gemini synthesis and run deterministic quantitative fallback only",
    )
    parser.add_argument(
        "--force-rebalance",
        action="store_true",
        help="Bypass intraday/off-hours anti-jitter lock and evaluate structural rebalance",
    )
    parser.add_argument(
        "--catchup-rebalance",
        action="store_true",
        help="Run delayed post-close rebalance once if no post-close rebalance was recorded today",
    )
    parser.add_argument(
        "--publish-kv",
        action="store_true",
        help="Push generated state, live, and news payloads to Cloudflare KV (DESK_STATE)",
    )
    parser.add_argument(
        "--no-screener",
        action="store_true",
        help="Skip Yahoo predefined screener queries for faster runs",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override output data directory (defaults to DESK_DATA_DIR or ./data)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parse_args(argv)
    settings = load_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    summary = asyncio.run(
        run_pipeline(
            data_dir=args.data_dir,
            use_llm=not args.no_llm,
            force_rebalance=args.force_rebalance,
            catchup_rebalance=args.catchup_rebalance,
            publish_kv=args.publish_kv,
            include_screener=not args.no_screener,
        )
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
