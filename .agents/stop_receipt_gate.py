"""Antigravity Stop Hook gate for stock-trading-desk (automation).

Only enforces pytest verification when code/config files in the repo are dirty,
and writes a machine-readable JSON receipt to `.agents/last_receipt.json`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

CODE_PREFIXES = ("src/", "tests/", "frontend/", "worker/", "scripts/", "deploy/", ".github/")
CODE_FILES = {"pyproject.toml", "requirements.txt", "requirements.lock.txt", "AGENTS.md"}
MAX_OUTPUT_CHARS = 1500


def _emit(decision: str, reason: str = "") -> None:
    payload: dict[str, str] = {"decision": decision}
    if reason:
        payload["reason"] = reason
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    sys.stdout.flush()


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


def _get_dirty_code_files(repo_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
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


def main() -> int:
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

    agents_dir = Path(__file__).resolve().parent
    repo_root = agents_dir.parent
    receipt_path = agents_dir / "last_receipt.json"
    head_sha = _get_head_sha(repo_root)
    dirty_files = _get_dirty_code_files(repo_root)
    fingerprint = _compute_workspace_fingerprint(repo_root, head_sha, dirty_files)

    # P0-7: Enforce HEAD SHA + workspace fingerprint check so `git commit` can NEVER bypass receipt verification.
    if _receipt_matches_current(receipt_path, head_sha, fingerprint):
        _emit("allow")
        return 0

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
    scope_desc = ", ".join(dirty_files) if dirty_files else f"HEAD {head_sha[:10]}"
    _emit(
        "continue",
        f"Stop Hook 收据门禁拦截：检测到未验真变更（{scope_desc}），"
        f"但测试未通过（pytest={test_proc.returncode}, node={node_proc.returncode}）。请修复后再结束：\n{tail}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
