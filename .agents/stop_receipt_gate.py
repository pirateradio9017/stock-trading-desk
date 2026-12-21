"""Antigravity SessionStart + Stop Hook gate for stock-trading-desk (automation).

State machine:
  - SessionStart (`--session-start`): records current HEAD SHA into
    `.git/antigravity_session_head` (inside `.git/`, zero `git status` noise)
    and emits `{}`.
  - Stop (default):
    1. Code/config `dirty_files` non-empty (excluding `.agents/last_receipt.json`):
       must pass pytest + worker_regressions gate (unless `.agents/last_receipt.json`
       already matches exact HEAD + dirty-file bytes with `status="pass"`).
    2. `dirty_files` empty AND `.agents/last_receipt.json` matches current HEAD
       with `status="pass"`: instant `allow`.
    3. `dirty_files` empty AND current HEAD == `.git/antigravity_session_head`
       (auto-initialized on cold start only if HEAD commit is older than 120s):
       instant `allow` (pure Q&A / read-only inspection, skips pytest/node).
    4. `dirty_files` empty AND current HEAD != `.git/antigravity_session_head`
       without a matching passing receipt (new commit created during session):
       must pass full pytest + worker_regressions gate, then updates
       `.agents/last_receipt.json` and `.git/antigravity_session_head`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

CODE_PREFIXES = ("src/", "tests/", "frontend/", "worker/", "scripts/", "deploy/", ".github/")
CODE_FILES = {"pyproject.toml", "requirements.txt", "requirements.lock.txt", "AGENTS.md"}
EXCLUDED_FILES = {".agents/last_receipt.json"}
SESSION_HEAD_FILENAME = "antigravity_session_head"
COLD_START_MIN_AGE_SECONDS = 120
MAX_OUTPUT_CHARS = 1500


def _emit(decision: str, reason: str = "") -> None:
    payload: dict[str, str] = {"decision": decision}
    if reason:
        payload["reason"] = reason
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    sys.stdout.flush()


def _get_git_dir(repo_root: Path) -> Path:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--git-dir"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        raw = Path(proc.stdout.strip())
        return raw if raw.is_absolute() else (repo_root / raw).resolve()
    return repo_root / ".git"


def _get_head_sha(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _get_head_commit_timestamp(repo_root: Path) -> int | None:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", "-s", "--format=%ct", "HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    raw = proc.stdout.strip()
    if proc.returncode == 0 and raw.isdigit():
        return int(raw)
    return None


def _write_session_head(session_head_path: Path, head_sha: str) -> None:
    if not head_sha or not session_head_path.parent.is_dir():
        return
    try:
        session_head_path.write_text(head_sha + "\n", encoding="utf-8")
    except OSError:
        pass


def _read_or_init_session_head(repo_root: Path, session_head_path: Path, head_sha: str) -> str:
    if session_head_path.is_file():
        try:
            return session_head_path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""
    if not head_sha:
        return ""
    commit_ts = _get_head_commit_timestamp(repo_root)
    if commit_ts is not None and (int(time.time()) - commit_ts) > COLD_START_MIN_AGE_SECONDS:
        _write_session_head(session_head_path, head_sha)
        return head_sha
    return ""


def _get_dirty_code_files(repo_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "-uall"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return []

    dirty: list[str] = []
    for raw_line in proc.stdout.splitlines():
        if len(raw_line) < 4:
            continue
        rel_path = raw_line[3:].strip().strip('"')
        if " -> " in rel_path:
            rel_path = rel_path.split(" -> ", 1)[1].strip().strip('"')
        rel_norm = rel_path.replace("\\", "/")
        if rel_norm in EXCLUDED_FILES or rel_norm.startswith(".agents/"):
            continue
        if "/__pycache__/" in f"/{rel_norm}" or rel_norm.endswith(".pyc"):
            continue
        if rel_norm.startswith(CODE_PREFIXES) or rel_norm in CODE_FILES:
            dirty.append(rel_norm)
    return sorted(set(dirty))


def _compute_workspace_fingerprint(repo_root: Path, head_sha: str, dirty_files: list[str]) -> str:
    h = hashlib.sha256()
    h.update(f"HEAD={head_sha}\n".encode("utf-8"))
    for rel in sorted(dirty_files):
        fp = repo_root / rel
        h.update(f"FILE={rel}\n".encode("utf-8"))
        if fp.is_file():
            try:
                h.update(fp.read_bytes())
            except OSError:
                h.update(b"<unreadable>")
        else:
            h.update(b"<deleted>")
    return h.hexdigest()


def _receipt_matches_current(receipt_path: Path, head_sha: str, fingerprint: str) -> bool:
    if not receipt_path.is_file():
        return False
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        isinstance(data, dict)
        and data.get("status") == "pass"
        and data.get("head_sha") == head_sha
        and data.get("fingerprint") == fingerprint
    )


def _write_receipt(
    receipt_path: Path,
    *,
    status: str,
    head_sha: str,
    fingerprint: str,
    changed_files: list[str],
    exit_code: int,
    output: str,
) -> None:
    receipt = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "head_sha": head_sha,
        "fingerprint": fingerprint,
        "exit_code": exit_code,
        "changed_files": changed_files,
        "output_tail": output[-MAX_OUTPUT_CHARS:],
    }
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _handle_session_start(repo_root: Path) -> int:
    try:
        _ = sys.stdin.read()
    except OSError:
        pass
    git_dir = _get_git_dir(repo_root)
    head_sha = _get_head_sha(repo_root)
    _write_session_head(git_dir / SESSION_HEAD_FILENAME, head_sha)
    sys.stdout.write("{}")
    sys.stdout.flush()
    return 0


def main() -> int:
    agents_dir = Path(__file__).resolve().parent
    repo_root = agents_dir.parent

    if "--session-start" in sys.argv[1:]:
        return _handle_session_start(repo_root)

    try:
        hook_input = json.loads(sys.stdin.read() or "{}")
    except json.JSONDecodeError:
        hook_input = {}

    if hook_input.get("terminationReason") != "NO_TOOL_CALL":
        _emit("allow")
        return 0

    if hook_input.get("continuationActive"):
        _emit("allow")
        return 0

    receipt_path = agents_dir / "last_receipt.json"
    git_dir = _get_git_dir(repo_root)
    session_head_path = git_dir / SESSION_HEAD_FILENAME

    head_sha = _get_head_sha(repo_root)
    dirty_files = _get_dirty_code_files(repo_root)
    fingerprint = _compute_workspace_fingerprint(repo_root, head_sha, dirty_files)

    # Branch 1 (dirty) & Branch 2 (clean): if exact HEAD + file-byte fingerprint already passed, allow.
    if _receipt_matches_current(receipt_path, head_sha, fingerprint):
        if not dirty_files and head_sha:
            _write_session_head(session_head_path, head_sha)
        _emit("allow")
        return 0

    # Branch 3: clean working tree and HEAD unchanged since SessionStart (or cold commit >120s old).
    if not dirty_files:
        session_head = _read_or_init_session_head(repo_root, session_head_path, head_sha)
        if head_sha and session_head == head_sha:
            _emit("allow")
            return 0

    # Branch 1 (unverified dirty files) & Branch 4 (clean tree with new unverified commit in session).
    python_exe = repo_root / ".venv" / "Scripts" / "python.exe"
    if not python_exe.exists():
        python_exe = Path(sys.executable)

    test_proc = subprocess.run(
        [str(python_exe), "-m", "pytest", "tests", "-q"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    node_proc = subprocess.run(
        ["node", "tests/worker_regressions.cjs"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    combined_output = (
        "[pytest]\n"
        + (test_proc.stdout + "\n" + test_proc.stderr).strip()
        + "\n[worker_regressions]\n"
        + (node_proc.stdout + "\n" + node_proc.stderr).strip()
    ).strip()
    exit_code = test_proc.returncode if test_proc.returncode != 0 else node_proc.returncode

    if exit_code == 0:
        _write_receipt(
            receipt_path,
            status="pass",
            head_sha=head_sha,
            fingerprint=fingerprint,
            changed_files=dirty_files,
            exit_code=0,
            output=combined_output,
        )
        if not dirty_files and head_sha:
            _write_session_head(session_head_path, head_sha)
        _emit("allow")
        return 0

    _write_receipt(
        receipt_path,
        status="fail",
        head_sha=head_sha,
        fingerprint=fingerprint,
        changed_files=dirty_files,
        exit_code=exit_code,
        output=combined_output,
    )
    tail = combined_output[-800:] if combined_output else "(no output)"
    scope_desc = ", ".join(dirty_files) if dirty_files else f"新提交 HEAD {head_sha[:10]}"
    _emit(
        "continue",
        f"Stop Hook 收据门禁拦截：检测到未验真变更（{scope_desc}），"
        f"但测试未通过（pytest={test_proc.returncode}, node={node_proc.returncode}）。请修复后再结束：\n{tail}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
