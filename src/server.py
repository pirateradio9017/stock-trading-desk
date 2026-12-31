"""FastAPI always-on HTTP server serving the SPA, hot-cached /api/* endpoints, and VPS scheduler."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Coroutine, TypeVar

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response

from src.config import (
    APP_VERSION,
    PROJECT_ROOT,
    format_utc_iso,
    get_market_session,
    get_next_us_market_milestone,
    load_settings,
    normalize_cohr_payload,
    reset_build_sha_cache,
    resolve_build_sha,
)
from src.equity_plans import project_state, read_feed
from src.ingestion.fast_live import extract_active_state_symbols, fetch_fast_live
from src.ingestion.market_data import fetch_market_snapshot
from src.ingestion.news_aggregator import fetch_aggregated_news
from src.models.schemas import HealthResponse, LiveResponse, NewsResponse, StateResponse
from src.pipeline import atomic_write_json, run_pipeline
from src.storage import InvalidBatchError, resolve_committed_artifact_path
from src.scheduler import (
    DeskScheduler,
    SchedulerConfig,
    get_active_macro_event_window,
    parse_cn_timestamp_utc,
)

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


class ServerHealthResponse(HealthResponse):
    """Extended /api/health payload preserving full compatibility with HealthResponse."""

    stateAgeMinutes: int | None = None
    liveUpdatedAt: str | None = None
    liveAgeSeconds: int | None = None
    rotSampled: str | None = None
    rotThemes: int = 0
    runtimeMode: str = "local"
    schedulerEnabled: bool = False
    pipelineRunning: bool = False
    breakingReceipts: dict[str, str] | None = None
    fastEventMode: bool = False
    eventPulseActive: bool = False
    eventPulseLabel: str | None = None
    lastPipelineAt: str | None = None
    lastPipelineStatus: str | None = None
    lastPipelineReason: str | None = None
    lastPipelineError: str | None = None
    quietSkipsCount: int = 0
    llmUsage: dict[str, Any] | None = None
    build_sha: str = "dev"
    spa_sha256: str = ""

FRONTEND_PATH = PROJECT_ROOT / "frontend" / "index.html"
CACHE_TTL_SEC = 12.0
LIVE_CACHE_TTL_ACTIVE_SEC = 5.0
LIVE_CACHE_TTL_NIGHT_SEC = 10.0
LIVE_CACHE_TTL_IDLE_SEC = 90.0
LIVE_CACHE_TTL_EVENT_SEC = 5.0
LIVE_SWR_MAX_AGE_SEC = 90.0
NEWS_CACHE_TTL_SEC = 30.0
NEWS_CACHE_TTL_EVENT_SEC = 10.0
NEWS_SWR_MAX_AGE_SEC = 300.0

TModel = TypeVar("TModel")


@dataclass
class _HotEntry:
    data_dir: Path
    model: Any
    body: bytes
    etag: str
    file_sig: tuple[int, int] | None
    updated_mono: float


@dataclass
class _HtmlCache:
    file_sig: tuple[int, int]
    content: str
    etag: str


_HOT_CACHE: dict[str, _HotEntry] = {}
_HTML_CACHE: _HtmlCache | None = None
_SPA_SHA_CACHE: tuple[tuple[int, int] | None, str] = (None, "")
_BG_REFRESH_TASKS: dict[str, asyncio.Task[Any]] = {}
_live_lock = asyncio.Lock()
_news_lock = asyncio.Lock()
_scheduler: DeskScheduler | None = None


def _resolve_build_sha() -> str:
    return resolve_build_sha(PROJECT_ROOT)


def _resolve_spa_sha256() -> str:
    global _SPA_SHA_CACHE
    sig = _file_sig(FRONTEND_PATH)
    if sig is not None and _SPA_SHA_CACHE[0] == sig and _SPA_SHA_CACHE[1]:
        return _SPA_SHA_CACHE[1]
    try:
        if FRONTEND_PATH.is_file():
            digest = hashlib.sha256(FRONTEND_PATH.read_bytes()).hexdigest()[:16]
            _SPA_SHA_CACHE = (sig, digest)
            return digest
    except OSError:
        pass
    return ""


def reset_server_caches() -> None:
    """Clear in-memory caches (primarily for deterministic unit tests)."""
    global _HTML_CACHE
    _HOT_CACHE.clear()
    _HTML_CACHE = None
    for task in list(_BG_REFRESH_TASKS.values()):
        if not task.done():
            try:
                task.cancel()
            except RuntimeError:
                pass
    _BG_REFRESH_TASKS.clear()
    reset_build_sha_cache()


def _make_weak_etag(prefix: str, payload_bytes: bytes) -> str:
    digest = hashlib.blake2b(payload_bytes, digest_size=8).hexdigest()
    return f'W/"{prefix}-{len(payload_bytes):x}-{digest}"'


def _normalize_etag(tag: str) -> str:
    s = (tag or "").strip()
    if s.startswith(("W/", "w/")):
        return s[2:].strip()
    return s


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    if not if_none_match or not etag:
        return False
    raw = if_none_match.strip()
    if raw == "*":
        return True
    target = _normalize_etag(etag)
    return any(_normalize_etag(part) == target for part in raw.split(","))


def _file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _data_dir() -> Path:
    return load_settings().data_dir


def _state_file_path(data_dir: Path | None = None) -> Path | None:
    base = data_dir or _data_dir()
    try:
        return resolve_committed_artifact_path(base / "state.json", "state")
    except InvalidBatchError as exc:
        logger.warning("State batch unavailable: %s", exc)
        return None


def _is_force(val: str | None) -> bool:
    if not val:
        return False
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _file_age_seconds(path: Path) -> float:
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return float("inf")


def _file_mtime_utc_iso(path: Path) -> str | None:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    dt = datetime.fromtimestamp(mtime, tz=timezone.utc)
    return format_utc_iso(dt)


def _serialize_model(model: Any) -> bytes:
    raw = model.model_dump(mode="json") if hasattr(model, "model_dump") else model
    payload = normalize_cohr_payload(raw)
    return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _store_hot(
    key: str,
    data_dir: Path,
    model: Any,
    *,
    file_sig: tuple[int, int] | None,
) -> _HotEntry:
    body = _serialize_model(model)
    entry = _HotEntry(
        data_dir=data_dir,
        model=model,
        body=body,
        etag=_make_weak_etag(key, body),
        file_sig=file_sig,
        updated_mono=time.monotonic(),
    )
    _HOT_CACHE[key] = entry
    return entry


def _read_json_model(path: Path, model_cls: type[TModel]) -> TModel | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return model_cls.model_validate(raw)
    except Exception as exc:
        logger.warning("Failed to validate cached %s: %s", path.name, exc)
        return None


def _get_hot_or_disk(
    key: str,
    path: Path | None,
    model_cls: type[TModel],
    *,
    allow_mem_newer_than_disk: bool = False,
) -> tuple[_HotEntry | None, str]:
    """Load validated model from hot RAM cache or disk, auto-invalidating on file changes."""
    if path is None:
        _HOT_CACHE.pop(key, None)
        return None, "BATCH_MISMATCH"
    data_dir = path.parent
    disk_sig = _file_sig(path)
    existing = _HOT_CACHE.get(key)

    if existing is not None and existing.data_dir == data_dir:
        if disk_sig == existing.file_sig:
            if disk_sig is not None or allow_mem_newer_than_disk:
                return existing, "MEM-HIT"
        elif allow_mem_newer_than_disk and disk_sig is None and existing.file_sig is None:
            return existing, "MEM-HIT"

    if disk_sig is None:
        if existing is not None and existing.data_dir == data_dir and not allow_mem_newer_than_disk:
            _HOT_CACHE.pop(key, None)
        return None, "MISS"

    model = _read_json_model(path, model_cls)
    if model is None:
        if existing is not None and existing.data_dir == data_dir:
            if allow_mem_newer_than_disk:
                return existing, "MEM-HIT"
            _HOT_CACHE.pop(key, None)
        return None, "MISS"

    if allow_mem_newer_than_disk and existing is not None and existing.data_dir == data_dir:
        mem_dt = parse_cn_timestamp_utc(getattr(existing.model, "updatedAt", None))
        disk_dt = parse_cn_timestamp_utc(getattr(model, "updatedAt", None))
        if mem_dt is not None and disk_dt is not None and mem_dt > disk_dt:
            existing.file_sig = disk_sig
            return existing, "MEM-HIT"

    entry = _store_hot(key, data_dir, model, file_sig=disk_sig)
    return entry, "DISK-HIT"


def _json_response(
    model: Any,
    *,
    request: Request | None = None,
    etag: str | None = None,
    etag_prefix: str = "json",
    pre_serialized: bytes | None = None,
    cache_control: str = "no-store",
    cache_status: str | None = None,
    status_code: int = 200,
) -> Response:
    body = pre_serialized if pre_serialized is not None else _serialize_model(model)
    effective_etag = etag
    if effective_etag is None and status_code == 200 and cache_control != "no-store":
        effective_etag = _make_weak_etag(etag_prefix, body)

    headers: dict[str, str] = {"Cache-Control": cache_control}
    if effective_etag:
        headers["ETag"] = effective_etag
    if cache_status:
        headers["X-Desk-Cache"] = cache_status

    if (
        status_code == 200
        and effective_etag
        and cache_control != "no-store"
        and request is not None
        and _etag_matches(request.headers.get("if-none-match"), effective_etag)
    ):
        headers["X-Desk-Cache"] = f"{cache_status}-304" if cache_status else "304"
        return Response(status_code=304, headers=headers)

    is_head = request is not None and request.method.upper() == "HEAD"
    return Response(
        content=b"" if is_head else body,
        status_code=status_code,
        media_type="application/json; charset=utf-8",
        headers=headers,
    )


def _is_macro_pulse_window_now() -> bool:
    state = _scheduler_load_state()
    if state is None:
        return False
    now_utc = datetime.now(timezone.utc)
    synced = parse_cn_timestamp_utc(state.serverSyncedAt)
    return get_active_macro_event_window(state, now_utc, synced_utc=synced).in_pulse_window


def _live_cache_ttl_sec() -> float:
    if _is_macro_pulse_window_now():
        return LIVE_CACHE_TTL_EVENT_SEC
    session = get_market_session()
    if session in {"PRE_MARKET", "INTRADAY", "AFTER_HOURS"}:
        return LIVE_CACHE_TTL_ACTIVE_SEC
    if session == "NIGHT_SESSION":
        return LIVE_CACHE_TTL_NIGHT_SEC
    return LIVE_CACHE_TTL_IDLE_SEC


def _news_cache_ttl_sec() -> float:
    return NEWS_CACHE_TTL_EVENT_SEC if _is_macro_pulse_window_now() else NEWS_CACHE_TTL_SEC


def _live_entry_age_sec(entry: _HotEntry) -> float:
    # Reloading an old file must not start a new freshness window.
    ts_utc = parse_cn_timestamp_utc(getattr(entry.model, "updatedAt", None))
    if ts_utc is None:
        return float("inf")
    age = (datetime.now(timezone.utc) - ts_utc).total_seconds()
    return age if age >= 0 else float("inf")


def _live_entry_fresh(entry: _HotEntry, ttl_sec: float) -> bool:
    return _live_entry_age_sec(entry) <= ttl_sec


def _news_entry_age_sec(entry: _HotEntry, path: Path) -> float:
    # Prefer embedded payload timestamp (like _live_entry_fresh) so reloading a stale
    # news.json on process restart does not fabricate a brand-new freshness window.
    ts_utc = parse_cn_timestamp_utc(getattr(entry.model, "updatedAt", None))
    if ts_utc is not None:
        age = (datetime.now(timezone.utc) - ts_utc).total_seconds()
        return age if age >= 0 else float("inf")
    mem_age = max(0.0, time.monotonic() - entry.updated_mono)
    if entry.file_sig is None:
        return mem_age
    return min(mem_age, _file_age_seconds(path))


def _news_entry_fresh(entry: _HotEntry, path: Path, ttl_sec: float) -> bool:
    return _news_entry_age_sec(entry, path) <= ttl_sec


def _schedule_bg_refresh(
    key: str,
    coro_factory: Callable[[], Coroutine[Any, Any, Any]],
) -> bool:
    """Ensure a single-flight background refresh task with a strong reference to prevent GC."""
    existing = _BG_REFRESH_TASKS.get(key)
    if existing is not None and not existing.done():
        return False

    async def _runner() -> Any:
        return await coro_factory()

    task = asyncio.create_task(_runner(), name=f"desk-swr-{key}")
    _BG_REFRESH_TASKS[key] = task

    def _on_done(done_task: asyncio.Task[Any]) -> None:
        if _BG_REFRESH_TASKS.get(key) is done_task:
            _BG_REFRESH_TASKS.pop(key, None)
        if done_task.cancelled():
            return
        exc = done_task.exception()
        if exc is not None:
            logger.warning("Background SWR refresh '%s' failed: %s", key, exc)

    task.add_done_callback(_on_done)
    return True


async def _fetch_live_upstream(
    cached: LiveResponse | None,
    *,
    extra_symbols: list[str] | None = None,
) -> LiveResponse:
    """Refresh quotes within the live budget. Reserve the full fetch for a cold start."""
    try:
        return await fetch_fast_live(cached=cached, extra_symbols=extra_symbols)
    except Exception as fast_exc:
        if cached is not None and cached.quotes:
            return cached
        logger.warning("Fast live fetch degraded (%s); falling back to snapshot fetcher", fast_exc)
        snap = await fetch_market_snapshot(include_screener=False)
        return snap.live


async def _refresh_live_locked(
    data_dir: Path,
    live_path: Path,
    ttl_sec: float,
    *,
    force: bool,
    persist_disk: bool,
    observed: _HotEntry | None,
) -> tuple[_HotEntry, str]:
    async with _live_lock:
        entry, hit_layer = _get_hot_or_disk(
            "live",
            live_path,
            LiveResponse,
            allow_mem_newer_than_disk=True,
        )
        if entry is not None and (not force or entry is not observed) and _live_entry_fresh(entry, ttl_sec):
            return entry, hit_layer
        cached_model: LiveResponse | None = entry.model if entry is not None else None
        state_entry, _ = _get_hot_or_disk("state", data_dir / "state.json", StateResponse)
        active_extra_syms = extract_active_state_symbols(state_entry.model if state_entry is not None else None)
        try:
            fresh_live = await _fetch_live_upstream(cached_model, extra_symbols=active_extra_syms or None)
            is_unchanged_fallback = (
                entry is not None
                and cached_model is not None
                and (
                    fresh_live is cached_model
                    or (
                        fresh_live.updatedAt == cached_model.updatedAt
                        and fresh_live.batchUpdatedAt == cached_model.batchUpdatedAt
                        and fresh_live.rotationUpdatedAt == cached_model.rotationUpdatedAt
                    )
                )
            )
            if is_unchanged_fallback and entry is not None:
                if fresh_live is not cached_model:
                    updated_fb = _store_hot("live", data_dir, fresh_live, file_sig=entry.file_sig)
                    return updated_fb, "MEM-FALLBACK"
                return entry, "MEM-FALLBACK"
            sig = entry.file_sig if entry is not None else _file_sig(live_path)
            if persist_disk:
                atomic_write_json(live_path, fresh_live)
                sig = _file_sig(live_path)
            updated = _store_hot("live", data_dir, fresh_live, file_sig=sig)
            return updated, ("FORCE-FRESH" if force else "ORIGIN-FRESH")
        except Exception as exc:
            logger.warning("Live market refresh failed: %s", exc)
            if entry is not None:
                return entry, "MEM-FALLBACK"
            raise HTTPException(
                status_code=503,
                detail={"ok": False, "error": f"Live market data unavailable: {exc}"},
            ) from exc


async def _get_or_refresh_live(
    *,
    force: bool = False,
    persist_disk: bool = True,
) -> tuple[_HotEntry, str]:
    data_dir = _data_dir()
    live_path = data_dir / "live.json"
    ttl_sec = _live_cache_ttl_sec()

    entry, hit_layer = _get_hot_or_disk(
        "live",
        live_path,
        LiveResponse,
        allow_mem_newer_than_disk=True,
    )
    age_sec = _live_entry_age_sec(entry) if entry is not None else float("inf")
    if not force and entry is not None and age_sec <= ttl_sec:
        return entry, hit_layer

    if not force and entry is not None and age_sec < LIVE_SWR_MAX_AGE_SEC:
        _schedule_bg_refresh(
            "live",
            lambda: _refresh_live_locked(
                data_dir,
                live_path,
                ttl_sec,
                force=False,
                persist_disk=persist_disk,
                observed=entry,
            ),
        )
        return entry, "MEM-SWR"

    return await _refresh_live_locked(
        data_dir,
        live_path,
        ttl_sec,
        force=force,
        persist_disk=persist_disk,
        observed=entry,
    )


async def _refresh_news_locked(
    data_dir: Path,
    news_path: Path,
    ttl_sec: float,
    *,
    force: bool,
) -> tuple[_HotEntry, str]:
    async with _news_lock:
        entry, hit_layer = _get_hot_or_disk("news", news_path, NewsResponse)
        if not force and entry is not None and _news_entry_fresh(entry, news_path, ttl_sec):
            return entry, hit_layer
        try:
            agg = await fetch_aggregated_news()
            if agg.response.count > 0 or entry is None:
                atomic_write_json(news_path, agg.response)
                sig = _file_sig(news_path)
                updated = _store_hot("news", data_dir, agg.response, file_sig=sig)
                return updated, ("FORCE-FRESH" if force else "ORIGIN-FRESH")
            return entry, "MEM-FALLBACK"
        except Exception as exc:
            logger.warning("News refresh failed: %s", exc)
            if entry is not None:
                return entry, "MEM-FALLBACK"
            raise HTTPException(
                status_code=502,
                detail={"ok": False, "error": f"News upstream unavailable: {exc}"},
            ) from exc


async def _get_or_refresh_news(*, force: bool = False) -> tuple[_HotEntry, str]:
    data_dir = _data_dir()
    news_path = data_dir / "news.json"
    ttl_sec = _news_cache_ttl_sec()

    entry, hit_layer = _get_hot_or_disk("news", news_path, NewsResponse)
    age_sec = _news_entry_age_sec(entry, news_path) if entry is not None else float("inf")
    if not force and entry is not None and age_sec <= ttl_sec:
        return entry, hit_layer

    if not force and entry is not None and age_sec < NEWS_SWR_MAX_AGE_SEC:
        _schedule_bg_refresh(
            "news",
            lambda: _refresh_news_locked(
                data_dir,
                news_path,
                ttl_sec,
                force=False,
            ),
        )
        return entry, "MEM-SWR"

    return await _refresh_news_locked(
        data_dir,
        news_path,
        ttl_sec,
        force=force,
    )


async def _scheduler_refresh_live(persist_disk: bool) -> None:
    await _get_or_refresh_live(force=True, persist_disk=persist_disk)


async def _scheduler_refresh_news() -> None:
    await _get_or_refresh_news(force=True)


def _scheduler_load_state() -> StateResponse | None:
    state_path = _state_file_path()
    entry, _ = _get_hot_or_disk("state", state_path, StateResponse)
    return entry.model if entry is not None else None


def _scheduler_load_live() -> LiveResponse | None:
    live_path = _data_dir() / "live.json"
    entry, _ = _get_hot_or_disk("live", live_path, LiveResponse, allow_mem_newer_than_disk=True)
    return entry.model if entry is not None else None


def _scheduler_load_news() -> NewsResponse | None:
    news_path = _data_dir() / "news.json"
    entry, _ = _get_hot_or_disk("news", news_path, NewsResponse)
    return entry.model if entry is not None else None


async def _scheduler_run_research(
    reason: str,
    force_rebalance: bool,
    catchup_rebalance: bool,
    *,
    fast_event_mode: bool = False,
    event_context: str = "",
) -> dict[str, object]:
    cfg = SchedulerConfig.from_env()
    data_dir = _data_dir()
    summary = await run_pipeline(
        data_dir=data_dir,
        use_llm=cfg.use_llm,
        force_rebalance=force_rebalance,
        catchup_rebalance=catchup_rebalance,
        publish_kv=cfg.publish_kv,
        include_screener=not fast_event_mode,
        fast_event_mode=fast_event_mode,
        event_context=event_context,
    )
    # Immediately hydrate hot RAM caches from freshly persisted files without regressing newer live RAM cache.
    _get_hot_or_disk("state", _state_file_path(data_dir), StateResponse)
    _get_hot_or_disk("live", data_dir / "live.json", LiveResponse, allow_mem_newer_than_disk=True)
    _get_hot_or_disk("news", data_dir / "news.json", NewsResponse)
    return summary


def _ensure_scheduler() -> DeskScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = DeskScheduler(
            config=SchedulerConfig.from_env(),
            refresh_live_cb=_scheduler_refresh_live,
            refresh_news_cb=_scheduler_refresh_news,
            load_state_cb=_scheduler_load_state,
            load_live_cb=_scheduler_load_live,
            load_news_cb=_scheduler_load_news,
            run_research_cb=_scheduler_run_research,
        )
    return _scheduler


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    global _scheduler
    cfg = SchedulerConfig.from_env()
    data_dir = _data_dir()
    # Pre-warm RAM caches from existing disk artifacts on startup.
    _get_hot_or_disk("state", _state_file_path(data_dir), StateResponse)
    _get_hot_or_disk("live", data_dir / "live.json", LiveResponse)
    _get_hot_or_disk("news", data_dir / "news.json", NewsResponse)

    _scheduler = DeskScheduler(
        config=cfg,
        refresh_live_cb=_scheduler_refresh_live,
        refresh_news_cb=_scheduler_refresh_news,
        load_state_cb=_scheduler_load_state,
        load_live_cb=_scheduler_load_live,
        load_news_cb=_scheduler_load_news,
        run_research_cb=_scheduler_run_research,
    )
    if cfg.enabled:
        _scheduler.start()
    try:
        yield
    finally:
        pending_bg = [t for t in _BG_REFRESH_TASKS.values() if not t.done()]
        for task in pending_bg:
            task.cancel()
        if pending_bg:
            await asyncio.gather(*pending_bg, return_exceptions=True)
        _BG_REFRESH_TASKS.clear()
        if _scheduler is not None:
            await _scheduler.stop()


app = FastAPI(
    title="美股交易链观察 · Stock Trading Desk",
    version=APP_VERSION,
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "HEAD", "OPTIONS", "POST"],
    allow_headers=["*"],
    expose_headers=["ETag", "X-Desk-Cache"],
)


_FORWARDED_HEADERS: tuple[str, ...] = (
    "x-forwarded-for",
    "cf-connecting-ip",
    "forwarded",
    "x-real-ip",
)


def _is_direct_loopback_request(request: Request) -> bool:
    """True only for direct local loopback calls that did NOT arrive via a reverse proxy (e.g. Caddy/CF)."""
    client_host = request.client.host if request.client else ""
    if client_host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
        return False
    return not any(request.headers.get(h) for h in _FORWARDED_HEADERS)


@app.middleware("http")
async def origin_secret_and_security_headers(request: Request, call_next: Any) -> Response:
    settings = load_settings()
    require_origin_secret = os.getenv("DESK_REQUIRE_ORIGIN_SECRET", "").strip().lower() in {"1", "true", "yes", "on"}
    if request.method.upper() != "OPTIONS" and not _is_direct_loopback_request(request):
        if settings.origin_secret:
            provided = request.headers.get("x-desk-origin-secret", "")
            if not provided or not hmac.compare_digest(provided, settings.origin_secret):
                return JSONResponse(
                    status_code=403,
                    content={"ok": False, "detail": "Forbidden origin"},
                    headers={"Cache-Control": "no-store"},
                )
        elif require_origin_secret:
            return JSONResponse(
                status_code=503,
                content={"ok": False, "detail": "Origin secret required but not configured"},
                headers={"Cache-Control": "no-store"},
            )

    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    if request.url.path in ("/", "/index.html"):
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    return resp


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"ok": False, "detail": "Internal server error"},
        headers={"Cache-Control": "no-store"},
    )


def _load_html_cached() -> _HtmlCache:
    global _HTML_CACHE
    sig = _file_sig(FRONTEND_PATH)
    if sig is None:
        raise HTTPException(status_code=503, detail="frontend/index.html not built yet")
    if _HTML_CACHE is not None and _HTML_CACHE.file_sig == sig:
        return _HTML_CACHE
    content = FRONTEND_PATH.read_text(encoding="utf-8")
    etag = _make_weak_etag("html", content.encode("utf-8"))
    _HTML_CACHE = _HtmlCache(file_sig=sig, content=content, etag=etag)
    return _HTML_CACHE


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
@app.api_route("/index.html", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def serve_index(request: Request) -> Response:
    html_entry = _load_html_cached()
    headers = {
        "Cache-Control": "public, max-age=0, must-revalidate",
        "ETag": html_entry.etag,
        "X-Desk-Cache": "MEM-HIT",
    }
    if _etag_matches(request.headers.get("if-none-match"), html_entry.etag):
        headers["X-Desk-Cache"] = "MEM-304"
        return Response(status_code=304, headers=headers)
    if request.method.upper() == "HEAD":
        return Response(status_code=200, media_type="text/html; charset=utf-8", headers=headers)
    return HTMLResponse(
        content=html_entry.content,
        media_type="text/html; charset=utf-8",
        headers=headers,
    )


@app.api_route("/favicon.ico", methods=["GET", "HEAD"])
async def favicon() -> Response:
    return Response(status_code=204)


@app.api_route("/api/health", methods=["GET", "HEAD"])
async def api_health(
    request: Request,
    force: str | None = Query(default=None),
) -> Response:
    data_dir = _data_dir()
    state_path = _state_file_path(data_dir)
    live_path = data_dir / "live.json"
    news_path = data_dir / "news.json"

    if _is_force(force):
        results = await asyncio.gather(
            _get_or_refresh_live(force=True),
            _get_or_refresh_news(force=True),
            return_exceptions=True,
        )
        for res in results:
            if isinstance(res, Exception) and not isinstance(res, HTTPException):
                logger.warning("Health force-refresh subtask error: %s", res)

    state_entry, _ = _get_hot_or_disk("state", state_path, StateResponse)
    live_entry, _ = _get_hot_or_disk(
        "live",
        live_path,
        LiveResponse,
        allow_mem_newer_than_disk=True,
    )
    news_entry, _ = _get_hot_or_disk("news", news_path, NewsResponse)

    now_utc = datetime.now(timezone.utc)
    state_obj: StateResponse | None = state_entry.model if state_entry else None
    live_obj: LiveResponse | None = live_entry.model if live_entry else None
    news_obj: NewsResponse | None = news_entry.model if news_entry else None

    state_updated: str | None = None
    state_age_min: int | None = None
    if state_obj is not None:
        synced_dt = parse_cn_timestamp_utc(state_obj.serverSyncedAt)
        if synced_dt is not None:
            state_updated = format_utc_iso(synced_dt)
            state_age_min = max(0, int(round((now_utc - synced_dt).total_seconds() / 60.0)))
    if state_updated is None:
        state_updated = _file_mtime_utc_iso(state_path) if state_path else None

    live_updated_at: str | None = live_obj.updatedAt if live_obj is not None else None
    live_age_sec: int | None = None
    if live_obj is not None:
        live_dt = parse_cn_timestamp_utc(live_obj.updatedAt)
        if live_dt is not None:
            live_age_sec = max(0, int(round((now_utc - live_dt).total_seconds())))

    rot = live_obj.session_rotation if live_obj is not None else None
    sched = _scheduler
    cfg_enabled = load_settings().enable_scheduler
    ev_win_now = get_active_macro_event_window(
        state_obj,
        now_utc,
        synced_utc=parse_cn_timestamp_utc(state_obj.serverSyncedAt) if state_obj is not None else None,
    )
    tele = sched.snapshot_telemetry() if sched is not None else {
        "schedulerEnabled": cfg_enabled,
        "pipelineRunning": False,
        "fastEventMode": False,
        "eventPulseActive": ev_win_now.in_pulse_window,
        "eventPulseLabel": ev_win_now.active_label or None,
        "lastPipelineAt": None,
        "lastPipelineStatus": None,
        "lastPipelineReason": None,
        "lastPipelineError": None,
    }

    llm_usage_meta: dict[str, Any] | None = None
    if state_obj is not None and isinstance(state_obj.build_meta, dict):
        raw_usage = state_obj.build_meta.get("llm_usage")
        if isinstance(raw_usage, dict) and raw_usage:
            llm_usage_meta = raw_usage
    if llm_usage_meta is None:
        gate_file = data_dir / "llm_synthesis_gate.json"
        if gate_file.is_file():
            try:
                gate_obj = json.loads(gate_file.read_text(encoding="utf-8"))
                if isinstance(gate_obj, dict) and isinstance(gate_obj.get("last_llm_usage"), dict):
                    llm_usage_meta = gate_obj["last_llm_usage"]
            except Exception:
                pass

    health = ServerHealthResponse(
        ok=True,
        version=APP_VERSION,
        serverTimeUtc=format_utc_iso(now_utc),
        stateUpdatedAt=state_updated,
        stateAgeMinutes=state_age_min,
        liveUpdatedAt=live_updated_at,
        liveAgeSeconds=live_age_sec,
        rotSampled=rot.sampled_utc if rot is not None else None,
        rotThemes=len(rot.themes) if rot is not None else 0,
        newsCount=news_obj.count if news_obj is not None else 0,
        quotesCount=live_obj.count if live_obj is not None else 0,
        runtimeMode="vps-daemon" if cfg_enabled else "local",
        schedulerEnabled=bool(tele["schedulerEnabled"]),
        pipelineRunning=bool(tele["pipelineRunning"]),
        fastEventMode=bool(tele.get("fastEventMode", False)),
        eventPulseActive=bool(tele.get("eventPulseActive", ev_win_now.in_pulse_window)),
        eventPulseLabel=tele.get("eventPulseLabel"),  # type: ignore[arg-type]
        lastPipelineAt=tele["lastPipelineAt"],  # type: ignore[arg-type]
        lastPipelineStatus=tele["lastPipelineStatus"],  # type: ignore[arg-type]
        lastPipelineReason=tele["lastPipelineReason"],  # type: ignore[arg-type]
        lastPipelineError=tele["lastPipelineError"],  # type: ignore[arg-type]
        quietSkipsCount=int(tele.get("quietSkipsCount", 0) or 0),
        breakingReceipts=tele.get("breakingReceipts") or {},
        llmUsage=llm_usage_meta,
        build_sha=_resolve_build_sha(),
        spa_sha256=_resolve_spa_sha256(),
    )
    return _json_response(health, request=request, cache_control="no-store")


@app.api_route("/api/live", methods=["GET", "HEAD"])
async def api_live(
    request: Request,
    force: str | None = Query(default=None),
    sym: str | None = Query(default=None),
) -> Response:
    is_forced = _is_force(force)
    entry, cache_status = await _get_or_refresh_live(force=is_forced)
    live: LiveResponse = entry.model
    cache_control = "no-store" if is_forced else "no-cache, must-revalidate"

    if sym:
        sym_clean = sym.strip().upper()
        filtered = [q for q in live.quotes if q.sym.upper() == sym_clean]
        sliced = LiveResponse(
            session_rotation=live.session_rotation,
            updatedAt=live.updatedAt,
            updatedAtEt=live.updatedAtEt,
            batchUpdatedAt=live.batchUpdatedAt,
            batchUpdatedAtEt=live.batchUpdatedAtEt,
            rotationUpdatedAt=live.rotationUpdatedAt,
            rotationUpdatedAtEt=live.rotationUpdatedAtEt,
            marketSession=live.marketSession,
            count=len(filtered),
            staleCount=sum(1 for q in filtered if q.isStale),
            quotes=filtered,
        )
        return _json_response(
            sliced,
            request=request,
            etag_prefix="live",
            cache_control=cache_control,
            cache_status=cache_status,
        )

    return _json_response(
        live,
        request=request,
        etag=None if is_forced else entry.etag,
        pre_serialized=entry.body,
        cache_control=cache_control,
        cache_status=cache_status,
    )


@app.api_route("/api/state", methods=["GET", "HEAD"])
async def api_state(
    request: Request,
    force: str | None = Query(default=None),
) -> Response:
    is_forced = _is_force(force)
    data_dir = _data_dir()
    state_path = _state_file_path()
    if state_path is None:
        raise HTTPException(status_code=503, detail={"ok": False, "error": "BATCH_MISMATCH"})
    if is_forced:
        _HOT_CACHE.pop("state", None)
    entry, cache_status = _get_hot_or_disk("state", state_path, StateResponse)
    if entry is None:
        raise HTTPException(
            status_code=503,
            detail={"ok": False, "error": "Research state not initialized yet; run pipeline first"},
        )
    eff_cache_control = "no-store" if is_forced else "no-cache, must-revalidate"
    eff_cache_status = "FORCE-DISK" if is_forced else cache_status

    live_entry, _ = _get_hot_or_disk(
        "live",
        data_dir / "live.json",
        LiveResponse,
        allow_mem_newer_than_disk=True,
    )
    if live_entry is not None:
        live_sess = live_entry.model.marketSession
        ref_utc = parse_cn_timestamp_utc(live_entry.model.updatedAt) or datetime.now(timezone.utc)
    else:
        ref_utc = datetime.now(timezone.utc)
        live_sess = get_market_session(ref_utc)

    feed = read_feed()
    if feed is not None or live_sess in ("HOLIDAY", "OFF_HOURS"):
        payload_dict = entry.model.model_dump(mode="json")
        if feed is not None:
            project_state(payload_dict, feed)
        if live_sess in ("HOLIDAY", "OFF_HOURS"):
            now_utc = datetime.now(timezone.utc)
            milestone_ref = now_utc if get_market_session(now_utc) in ("HOLIDAY", "OFF_HOURS") else ref_utc
            payload_dict["next_market_milestone"] = get_next_us_market_milestone(milestone_ref)
        return _json_response(
            payload_dict,
            request=request,
            etag_prefix="state",
            cache_control=eff_cache_control,
            cache_status=eff_cache_status,
        )

    return _json_response(
        entry.model,
        request=request,
        etag=None if is_forced else entry.etag,
        pre_serialized=entry.body,
        cache_control=eff_cache_control,
        cache_status=eff_cache_status,
    )


@app.api_route("/api/news", methods=["GET", "HEAD"])
async def api_news(
    request: Request,
    force: str | None = Query(default=None),
    limit: str | None = Query(default=None),
) -> Response:
    is_forced = _is_force(force)
    entry, cache_status = await _get_or_refresh_news(force=is_forced)
    news: NewsResponse = entry.model
    cache_control = "no-store" if is_forced else "no-cache, must-revalidate"

    if limit is not None:
        try:
            parsed = int(limit.strip())
        except ValueError:
            parsed = None
        if parsed is not None:
            clamped = max(1, min(parsed, 50))
            sliced = news.items[:clamped]
            trimmed = NewsResponse(
                updatedAt=news.updatedAt,
                count=len(sliced),
                items=sliced,
            )
            return _json_response(
                trimmed,
                request=request,
                etag_prefix="news",
                cache_control=cache_control,
                cache_status=cache_status,
            )

    return _json_response(
        news,
        request=request,
        etag=None if is_forced else entry.etag,
        pre_serialized=entry.body,
        cache_control=cache_control,
        cache_status=cache_status,
    )


@app.post("/api/admin/run-pipeline")
async def api_admin_run_pipeline(
    request: Request,
    force_rebalance: str | None = Query(default=None),
) -> JSONResponse:
    """Protected endpoint to trigger an immediate background research cycle on the VPS."""
    expected = load_settings().admin_token
    if not expected:
        return JSONResponse(
            status_code=403,
            content={"ok": False, "detail": "Admin trigger disabled (DESK_ADMIN_TOKEN not set)"},
            headers={"Cache-Control": "no-store"},
        )
    auth = request.headers.get("authorization", "")
    bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    provided = request.headers.get("x-admin-token", "").strip() or bearer
    if not provided or not hmac.compare_digest(provided, expected):
        return JSONResponse(
            status_code=403,
            content={"ok": False, "detail": "Invalid admin token"},
            headers={"Cache-Control": "no-store"},
        )

    sched = _ensure_scheduler()
    started = sched.trigger_research_background(
        reason="manual_api",
        force_rebalance=_is_force(force_rebalance),
    )
    return JSONResponse(
        status_code=202 if started else 200,
        content={
            "ok": True,
            "started": started,
            "reason": "manual_api" if started else "already_running",
            "forceRebalance": _is_force(force_rebalance),
        },
        headers={"Cache-Control": "no-store"},
    )


def main() -> None:
    settings = load_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    uvicorn.run(
        "src.server:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
