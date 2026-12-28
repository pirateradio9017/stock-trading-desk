"""Cross-process file locking, unique-temp atomic writes, and versioned batch commits."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterator

logger = logging.getLogger(__name__)

CURRENT_BATCH_FILENAME = "current_batch.json"
BATCHES_DIRNAME = "batches"
WRITE_LOCK_FILENAME = ".desk_write.lock"
_SAFE_BATCH_RE = re.compile(r"[^A-Za-z0-9._-]")


def _sanitize_batch_id(batch_id: str) -> str:
    cleaned = _SAFE_BATCH_RE.sub("_", (batch_id or "").strip())
    if cleaned in {".", ".."}:
        raise ValueError("invalid batch identifier")
    return cleaned[:96] or f"batch-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"


def canonical_ledger_sha256(entries: list[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 digest over canonicalized ledger entries."""
    canonical = json.dumps(
        entries,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def atomic_write_text(path: Path, text: str) -> Path:
    """Atomically write UTF-8 text using a process/call-unique temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:10]}.tmp"
    tmp_path = path.parent / tmp_name
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        if os.name == "nt":
            for attempt in range(3):
                try:
                    os.replace(tmp_path, path)
                    break
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(0.03 * (attempt + 1))
        else:
            os.replace(tmp_path, path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return path


def atomic_write_json_file(path: Path, payload: Any) -> Path:
    """Atomically write JSON with NaN/Inf forbidden and unique temp file."""
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    return atomic_write_text(path, serialized)


@contextmanager
def cross_process_write_lock(
    data_dir: Path,
    *,
    timeout_sec: float = 30.0,
    poll_interval_sec: float = 0.05,
) -> Iterator[Path]:
    """Acquire an exclusive advisory cross-process file lock under `data_dir`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = data_dir / WRITE_LOCK_FILENAME
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    # Ensure at least 1 byte exists for Windows msvcrt.locking byte-range lock.
    try:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"0")
    except OSError:
        pass

    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    acquired = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt  # type: ignore[import-not-found]

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl  # type: ignore[import-not-found]

                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring cross-process lock {lock_path}: {exc}") from exc
                time.sleep(poll_interval_sec)
        yield lock_path
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt  # type: ignore[import-not-found]

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl  # type: ignore[import-not-found]

                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


def read_current_batch_pointer(data_dir: Path) -> dict[str, Any] | None:
    """Read and minimally validate `current_batch.json` if present."""
    ptr_path = data_dir / CURRENT_BATCH_FILENAME
    if not ptr_path.is_file():
        return None
    try:
        raw = json.loads(ptr_path.read_text(encoding="utf-8"))
        if (
            isinstance(raw, dict)
            and isinstance(raw.get("batch_id"), str)
            and raw["batch_id"].strip()
            and isinstance(raw.get("state_relpath"), str)
            and isinstance(raw.get("ledger_relpath"), str)
        ):
            return raw
    except Exception as exc:
        logger.warning("Ignoring invalid current_batch.json under %s: %s", data_dir, exc)
    return None


class InvalidBatchError(ValueError):
    """A commit pointer exists, but does not identify a complete local pair."""


def resolve_committed_artifact_path(default_path: Path, kind: str) -> Path:
    """Resolve the active committed batch artifact path if `current_batch.json` is valid.

    Only intercepts canonical top-level `state.json` / `evolution_ledger.json` paths when a valid
    committed batch pointer exists in the same directory and both paired batch files are present.
    """
    expected_name = "state.json" if kind == "state" else "evolution_ledger.json"
    if default_path.name != expected_name:
        return default_path
    data_dir = default_path.parent
    ptr = read_current_batch_pointer(data_dir)
    if ptr is None:
        if (data_dir / CURRENT_BATCH_FILENAME).exists():
            raise InvalidBatchError("invalid batch pointer")
        return default_path
    batch = ptr["batch_id"]
    revision = ptr.get("revision", "")
    if (not re.fullmatch(r"[A-Za-z0-9._-]{1,96}", batch) or batch in {".", ".."}
            or not isinstance(revision, str) or not re.fullmatch(r"(?:-[0-9a-f]{12})?", revision)):
        raise InvalidBatchError("invalid batch identifier")
    folder = data_dir / BATCHES_DIRNAME / (batch + revision)
    state_p, ledger_p = folder / "state.json", folder / "evolution_ledger.json"
    if not folder.resolve().is_relative_to(data_dir.resolve()):
        raise InvalidBatchError("invalid batch folder")
    for key, path in (("state_relpath", state_p), ("ledger_relpath", ledger_p)):
        if ptr[key] != f"batches/{folder.name}/{path.name}" or path.is_symlink() or not path.is_file():
            raise InvalidBatchError("incomplete batch")
    # Compatibility files may be rewritten after the pointer flips. Their mtime
    # cannot establish which snapshot was committed.
    return state_p if kind == "state" else ledger_p


def _prune_stale_tmp_files(directory: Path, *, max_age_sec: float = 3600.0) -> None:
    """Best-effort cleanup of orphaned `.*.tmp` files left behind by prior SIGKILL/OOM crashes."""
    if not directory.is_dir():
        return
    cutoff = time.time() - max_age_sec
    try:
        for entry in directory.iterdir():
            if entry.is_file() and entry.name.startswith(".") and entry.name.endswith(".tmp"):
                try:
                    if entry.stat().st_mtime < cutoff:
                        entry.unlink(missing_ok=True)
                except OSError:
                    pass
    except OSError:
        pass


def _prune_old_batches(data_dir: Path, *, active_batch_id: str, keep_batches: int) -> None:
    _prune_stale_tmp_files(data_dir)
    batches_root = data_dir / BATCHES_DIRNAME
    if keep_batches <= 0 or not batches_root.is_dir():
        return
    _prune_stale_tmp_files(batches_root)
    dirs = [d for d in batches_root.iterdir() if d.is_dir()]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    kept = 0
    for d in dirs:
        if d.name == active_batch_id:
            kept += 1
            continue
        if kept < keep_batches:
            kept += 1
            continue
        try:
            shutil.rmtree(d)
        except OSError:
            pass


def commit_research_batch(
    data_dir: Path,
    *,
    batch_id: str,
    rules_version: str,
    state_payload: dict[str, Any],
    ledger_payload: dict[str, Any],
    ledger_sha256: str,
    keep_batches: int = 30,
    _fail_after_stage_hook: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """Atomically commit validated state + evolution ledger into one versioned batch directory.

    Commit sequence under cross-process lock:
    1. Stage `evolution_ledger.json`, `state.json`, and `batch_manifest.json` under `batches/<batch_id>/`.
    2. Atomically flip `current_batch.json` pointer to `batches/<batch_id>/`.
    3. Refresh top-level compatibility copies (`state.json` and `evolution_ledger.json`).

    If the process crashes or raises during step 1 (before step 2), `current_batch.json` and the
    previous committed `state.json` / `evolution_ledger.json` remain completely untouched and paired.
    """
    safe_id = _sanitize_batch_id(batch_id)
    committed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rel_dir = f"{BATCHES_DIRNAME}/{safe_id}"
    manifest = {
        "version": 1,
        "batch_id": safe_id,
        "rules_version": rules_version,
        "ledger_sha256": ledger_sha256,
        "ledger_entry_count": len(ledger_payload.get("entries") or []),
        "server_synced_at": state_payload.get("serverSyncedAt"),
        "committed_at_utc": committed_at,
        "state_relpath": f"{rel_dir}/state.json",
        "ledger_relpath": f"{rel_dir}/evolution_ledger.json",
    }

    # Pre-serialize and validate NaN-free JSON once outside the file lock to halve peak string RAM & lock hold time.
    ledger_json = json.dumps(ledger_payload, ensure_ascii=False, indent=2, allow_nan=False)
    state_json = json.dumps(state_payload, ensure_ascii=False, indent=2, allow_nan=False)
    manifest_json = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)

    with cross_process_write_lock(data_dir):
        batch_dir = data_dir / BATCHES_DIRNAME / safe_id
        # Reprocessing the same research timestamp cannot mutate an already visible pair.
        if batch_dir.exists():
            manifest["revision"] = "-" + uuid.uuid4().hex[:12]
            batch_dir = batch_dir.with_name(safe_id + manifest["revision"])
            for field in ("state_relpath", "ledger_relpath"):
                manifest[field] = manifest[field].replace(rel_dir + "/", f"batches/{batch_dir.name}/")
            manifest_json = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)
        batch_dir.mkdir(parents=True, exist_ok=False)
        # Stage ledger first, then state & manifest inside isolated batch directory.
        atomic_write_text(batch_dir / "evolution_ledger.json", ledger_json)
        if _fail_after_stage_hook is not None:
            _fail_after_stage_hook(batch_dir)
        atomic_write_text(batch_dir / "state.json", state_json)
        atomic_write_text(batch_dir / "batch_manifest.json", manifest_json)

        # Single atomic pointer flip makes the batch active.
        atomic_write_text(data_dir / CURRENT_BATCH_FILENAME, manifest_json)

        # Keep top-level files synchronized for legacy/direct readers.
        atomic_write_text(data_dir / "state.json", state_json)
        atomic_write_text(data_dir / "evolution_ledger.json", ledger_json)

        _prune_old_batches(data_dir, active_batch_id=batch_dir.name, keep_batches=keep_batches)

    return manifest


DEFAULT_CROSS_DESK_LOCK_PATH = Path("/run/stock-vps-lock/heavy-scan.lock")


def _resolve_cross_desk_lock_path(lock_file: str | Path | None = None) -> Path:
    if lock_file is not None:
        return Path(lock_file)
    env_p = os.getenv("STOCK_VPS_HEAVY_SCAN_LOCK", "").strip()
    return Path(env_p) if env_p else DEFAULT_CROSS_DESK_LOCK_PATH


def _open_cross_desk_lock_fd(lpath: Path) -> int:
    """Open shared cross-service lock file safely without mutating process-global umask.

    Prefers non-O_CREAT open first so existing files remain accessible under Linux
    `fs.protected_regular=2` when co-located services run under different UIDs (`stockdesk`
    vs `stockscout`) sharing the `stockdesk` group inside `/run/stock-vps-lock` (mode 2770).
    """
    lpath.parent.mkdir(parents=True, exist_ok=True)
    try:
        return os.open(str(lpath), os.O_RDWR)
    except FileNotFoundError:
        fd = os.open(str(lpath), os.O_CREAT | os.O_RDWR, 0o660)
        try:
            os.chmod(lpath, 0o660)
        except OSError:
            pass
        return fd
    except PermissionError:
        # Linux flock(LOCK_EX) works on O_RDONLY descriptors as a safe fallback if write perms lag.
        return os.open(str(lpath), os.O_RDONLY)


def _scan_locks(lock_file: str | Path | None, deadline: float, interval: float) -> Iterator[float]:
    """Yield remaining wait slices. Keep both OS locks until the caller closes this iterator."""
    import tempfile

    scan = _resolve_cross_desk_lock_path(lock_file)
    deployment = os.environ.get("STOCK_VPS_DEPLOY_LOCK", "").strip()
    production = os.name != "nt" and (Path("/opt/stock-trading-desk").is_dir()
                                      or Path("/opt/stock-scout-desk").is_dir())
    if not production and scan == DEFAULT_CROSS_DESK_LOCK_PATH:
        scan = Path(tempfile.gettempdir()) / "stock-vps-lock" / "heavy-scan.lock"
    deploy = Path(deployment) if deployment else Path("/var/lock/stock-vps-serial-deploy.lock")
    handles: list[int] = []
    try:
        # Lock the scan file first so queued scans cannot starve a deploy.
        for path in [scan] + ([deploy] if deployment or production else []):
            fd = _open_cross_desk_lock_fd(path) if path == scan else os.open(path, os.O_RDONLY)
            handles.append(fd)
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except (BlockingIOError, PermissionError):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("cross-desk heavy scan or deployment is busy") from None
                    yield min(remaining, max(0.01, interval))
        yield 0.0
    finally:
        for fd in reversed(handles):
            os.close(fd)


@contextmanager
def cross_desk_heavy_scan_lock(
    lock_file: str | Path | None = None, *, timeout_sec: float = 45.0, poll_interval_sec: float = 0.25,
) -> Iterator[bool]:
    waits = _scan_locks(lock_file, time.monotonic() + timeout_sec, poll_interval_sec)
    try:
        for delay in waits:
            if not delay:
                break
            time.sleep(delay)
        yield True
    finally:
        waits.close()


@asynccontextmanager
async def async_cross_desk_heavy_scan_lock(
    lock_file: str | Path | None = None, *, timeout_sec: float = 45.0, poll_interval_sec: float = 0.25,
) -> AsyncIterator[bool]:
    waits = _scan_locks(lock_file, time.monotonic() + timeout_sec, poll_interval_sec)
    try:
        for delay in waits:
            if not delay:
                break
            await asyncio.sleep(delay)
        yield True
    finally:
        waits.close()
