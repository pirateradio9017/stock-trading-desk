"""Build a self-contained, runnable audit bundle zip with synced Worker artifacts and workflow files."""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deploy_worker import (  # noqa: E402
    CALENDAR_JSON,
    FRONTEND_HTML,
    WORKER_CALENDAR_JS,
    WORKER_SPA_JS,
    sync_worker_assets,
)

_CODE_DIRS: tuple[str, ...] = ("src", "frontend", "scripts", "tests", "worker", "deploy", ".agents")
_CODE_FILES: tuple[str, ...] = (
    "README.md",
    "pyproject.toml",
    "requirements.txt",
    "requirements.lock.txt",
    ".gitignore",
    ".gitattributes",
    ".github/workflows/pipeline.yml",
)
_DATA_FILES: tuple[str, ...] = (
    "data/live.json",
    "data/news.json",
    "data/state.json",
    "data/evolution_ledger.json",
    "data/sec_fundamentals_cache.json",
)
_SKIP_PARTS: frozenset[str] = frozenset({"__pycache__", ".pytest_cache", ".venv", ".git", "node_modules"})


def _should_skip(rel_path: Path) -> bool:
    if any(part in _SKIP_PARTS for part in rel_path.parts):
        return True
    if rel_path.suffix in {".pyc", ".pyo", ".tmp"}:
        return True
    if rel_path.name == ".env":
        return True
    return False


def _run_cmd_capture(args: list[str], cwd: Path | None = None) -> str:
    try:
        proc = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=8)
        if proc.returncode == 0:
            return proc.stdout.strip()
    except OSError:
        pass
    return ""


def _sanitized_pip_freeze() -> list[str]:
    raw = _run_cmd_capture([sys.executable, "-m", "pip", "freeze"])
    if not raw:
        return ["# pip freeze unavailable"]
    out: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        # Sanitize any local file paths, credentials, or auth tokens in VCS URLs (L4)
        if " @" in s or "file://" in s or "://" in s:
            pkg = s.split(" @", 1)[0].split("==", 1)[0].strip()
            out.append(f"{pkg} (redacted-url)")
        else:
            out.append(s)
    return out


def _environment_snapshot_text(root: Path | None = None) -> str:
    repo = root or PROJECT_ROOT
    node_ver = _run_cmd_capture(["node", "-v"]) or "unavailable"
    git_commit = _run_cmd_capture(["git", "rev-parse", "HEAD"], cwd=repo) or "unavailable"
    git_branch = _run_cmd_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo) or "unavailable"
    git_status = _run_cmd_capture(["git", "status", "--short"], cwd=repo)
    dirty_count = len([ln for ln in git_status.splitlines() if ln.strip()]) if git_status else 0
    req_path = repo / "requirements.txt"
    req_lines = (
        [ln.strip() for ln in req_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if req_path.is_file()
        else []
    )
    freeze_lines = _sanitized_pip_freeze()
    return "\n".join(
        [
            f"generated_utc: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
            f"git_branch: {git_branch}",
            f"git_commit: {git_commit}",
            f"git_working_tree_modified_files: {dirty_count}",
            f"export_host_platform: {platform.platform()}",
            f"export_host_python_version: {platform.python_version()}",
            f"export_host_node_version: {node_ver}",
            "production_verification_scope: OFFLINE_LOCAL_EXPORT_ONLY (production Linux VPS virtualenv per env/deploy/install_vps.sh & live Cloudflare Worker/KV were NOT directly accessed during this export)",
            "",
            "[requirements.txt]",
            *req_lines,
            "",
            "[sanitized_pip_freeze_export_host]",
            *freeze_lines,
            "",
        ]
    )


def _readme_text() -> str:
    return "\n".join(
        [
            "# Stock Trading Desk v2.0 — Self-Contained Audit Bundle",
            "",
            "This bundle includes generated Worker ES modules (`code/worker/src/spa_html.js` and",
            "`code/worker/src/calendar_data.js`) and `code/.github/workflows/pipeline.yml` so that",
            "both Python and Worker test suites run directly from a clean extraction without missing files.",
            "",
            "## Reproduce & Verify From Clean Extraction",
            "",
            "```bash",
            "cd code",
            "python scripts/deploy_worker.py --sync-only",
            "python -m pytest -q",
            "node tests/worker_regressions.cjs",
            "```",
            "",
        ]
    )


def build_audit_bundle(
    output_zip: Path,
    *,
    project_root: Path | None = None,
    include_snapshots: int = 3,
) -> dict[str, object]:
    """Sync Worker modules and pack a clean, self-contained audit zip archive."""
    root = project_root or PROJECT_ROOT
    if root == PROJECT_ROOT:
        sync_worker_assets()
    else:
        # When called against an alternate root, verify artifacts exist.
        if not (root / "worker" / "src" / "spa_html.js").is_file():
            raise FileNotFoundError(f"Missing synced SPA module under {root}")

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    added: list[str] = []

    def _add_file(zf: zipfile.ZipFile, src: Path, arcname: str) -> None:
        if not src.is_file():
            return
        norm_arc = arcname.replace("\\", "/")
        if norm_arc in added:
            return
        zf.write(src, norm_arc)
        added.append(norm_arc)

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("00_README_FOR_AUDIT.md", _readme_text())
        added.append("00_README_FOR_AUDIT.md")
        zf.writestr("env/environment_snapshot.txt", _environment_snapshot_text(root))
        added.append("env/environment_snapshot.txt")

        for rel_dir in _CODE_DIRS:
            base = root / rel_dir
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(root)
                if _should_skip(rel):
                    continue
                _add_file(zf, path, f"code/{rel.as_posix()}")

        for rel_file in _CODE_FILES:
            _add_file(zf, root / rel_file, f"code/{rel_file}")

        # Keep env/ copies of deploy & workflow descriptors for audit convenience as well.
        wf = root / ".github" / "workflows" / "pipeline.yml"
        if wf.is_file():
            _add_file(zf, wf, "env/.github/workflows/pipeline.yml")
        deploy_dir = root / "deploy"
        if deploy_dir.is_dir():
            for path in sorted(deploy_dir.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(root)
                if _should_skip(rel):
                    continue
                _add_file(zf, path, f"env/{rel.as_posix()}")

        for rel_data in _DATA_FILES:
            _add_file(zf, root / rel_data, rel_data)

        # Include deterministic state/ledger reconciliation manifest inside exported bundle.
        state_p = root / "data" / "state.json"
        ledger_p = root / "data" / "evolution_ledger.json"
        reconciliation_report: dict[str, object] | None = None
        if state_p.is_file():
            try:
                import json as _json
                from src.research.evolution import reconcile_state_and_ledger

                st_obj = _json.loads(state_p.read_text(encoding="utf-8"))
                ld_obj = _json.loads(ledger_p.read_text(encoding="utf-8")) if ledger_p.is_file() else None
                reconciliation_report = reconcile_state_and_ledger(st_obj, ld_obj)
                zf.writestr(
                    "data/reconciliation_report.json",
                    _json.dumps(reconciliation_report, ensure_ascii=False, indent=2),
                )
                added.append("data/reconciliation_report.json")
            except Exception as exc:
                zf.writestr(
                    "data/reconciliation_report.json",
                    f'{{"status": "error", "error": "{str(exc).replace(chr(34), chr(39))}"}}',
                )
                added.append("data/reconciliation_report.json")

        snap_dir = root / "data" / "snapshots"
        if include_snapshots > 0 and snap_dir.is_dir():
            snaps = sorted(snap_dir.glob("*.json"))[-include_snapshots:]
            for snap in snaps:
                _add_file(zf, snap, f"data/snapshots/{snap.name}")

    return {
        "output_zip": str(output_zip),
        "entry_count": len(added),
        "has_spa_html_js": "code/worker/src/spa_html.js" in added,
        "has_calendar_data_js": "code/worker/src/calendar_data.js" in added,
        "has_workflow_in_code": "code/.github/workflows/pipeline.yml" in added,
        "reconciliation_matched": bool(reconciliation_report.get("matched")) if reconciliation_report else None,
        "spa_source": str(FRONTEND_HTML),
        "spa_artifact": str(WORKER_SPA_JS),
        "calendar_source": str(CALENDAR_JSON),
        "calendar_artifact": str(WORKER_CALENDAR_JS),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export self-contained runnable audit bundle zip.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "audit_bundle.zip",
        help="Destination zip path",
    )
    parser.add_argument(
        "--snapshots",
        type=int,
        default=3,
        help="Number of latest data/snapshots/*.json files to include",
    )
    args = parser.parse_args(argv)
    info = build_audit_bundle(args.output, include_snapshots=max(0, args.snapshots))
    print(f"Exported {info['entry_count']} entries -> {info['output_zip']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
