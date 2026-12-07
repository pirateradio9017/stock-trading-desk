"""Build a self-contained, runnable audit bundle zip with synced Worker artifacts and workflow files."""

from __future__ import annotations

import argparse
import json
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
    "data/current_batch.json",
)
_SKIP_PARTS: frozenset[str] = frozenset({"__pycache__", ".pytest_cache", ".venv", ".git", "node_modules"})
_SECRET_SUFFIXES: frozenset[str] = frozenset({".pem", ".key", ".p12", ".pfx", ".jks", ".crt"})


def _should_skip(rel_path: Path) -> bool:
    if any(part in _SKIP_PARTS for part in rel_path.parts):
        return True
    if rel_path.suffix.lower() in {".pyc", ".pyo", ".tmp"} | _SECRET_SUFFIXES:
        return True
    name_l = rel_path.name.lower()
    if name_l == ".env" or (name_l.startswith(".env.") and name_l != ".env.example"):
        return True
    return False


def _run_cmd_capture(args: list[str], cwd: Path | None = None) -> str:
    try:
        proc = subprocess.run(
            args,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
        )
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


def _environment_snapshot_text(root: Path | None = None, *, prod_data_sourced: bool = False) -> str:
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
    scope_line = (
        "production_verification_scope: LIVE_VPS_DATA_SNAPSHOT_INCLUDED (data/ pulled read-only from production VPS; code from synced repo)"
        if prod_data_sourced
        else "production_verification_scope: OFFLINE_LOCAL_EXPORT_ONLY (production Linux VPS virtualenv per env/deploy/install_vps.sh & live Cloudflare Worker/KV were NOT directly accessed during this export)"
    )
    return "\n".join(
        [
            f"generated_utc: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
            f"git_branch: {git_branch}",
            f"git_commit: {git_commit}",
            f"git_working_tree_modified_files: {dirty_count}",
            f"export_host_platform: {platform.platform()}",
            f"export_host_python_version: {platform.python_version()}",
            f"export_host_node_version: {node_ver}",
            scope_line,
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
    data_dir: Path | None = None,
    include_snapshots: int = 3,
    sync_worker: bool = False,
) -> dict[str, object]:
    """Pack a clean, self-contained audit zip archive without dirtying the working tree by default."""
    root = project_root or PROJECT_ROOT
    eff_data_dir = data_dir or (root / "data")
    if sync_worker and root == PROJECT_ROOT:
        sync_worker_assets()
    elif not (root / "worker" / "src" / "spa_html.js").is_file():
        if root == PROJECT_ROOT:
            sync_worker_assets()
        else:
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
        zf.writestr(
            "env/environment_snapshot.txt",
            _environment_snapshot_text(root, prod_data_sourced=(data_dir is not None)),
        )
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
            fname = Path(rel_data).name
            _add_file(zf, eff_data_dir / fname, rel_data)

        # Include active atomic batch directory if referenced by current_batch.json
        cur_batch_p = eff_data_dir / "current_batch.json"
        if cur_batch_p.is_file():
            try:
                cb_obj = json.loads(cur_batch_p.read_text(encoding="utf-8"))
                batch_id = str(cb_obj.get("batch_id") or "").strip()
                if batch_id and "/" not in batch_id and "\\" not in batch_id and ".." not in batch_id:
                    bdir = eff_data_dir / "batches" / batch_id
                    if bdir.is_dir():
                        for bp in sorted(bdir.glob("*.json")):
                            _add_file(zf, bp, f"data/batches/{batch_id}/{bp.name}")
            except Exception:
                pass

        # Include deterministic state/ledger reconciliation manifest inside exported bundle.
        state_p = eff_data_dir / "state.json"
        ledger_p = eff_data_dir / "evolution_ledger.json"
        reconciliation_report: dict[str, object] | None = None
        if state_p.is_file():
            try:
                from src.research.evolution import reconcile_state_and_ledger

                st_obj = json.loads(state_p.read_text(encoding="utf-8"))
                ld_obj = json.loads(ledger_p.read_text(encoding="utf-8")) if ledger_p.is_file() else None
                reconciliation_report = reconcile_state_and_ledger(st_obj, ld_obj)
                zf.writestr(
                    "data/reconciliation_report.json",
                    json.dumps(reconciliation_report, ensure_ascii=False, indent=2),
                )
                added.append("data/reconciliation_report.json")
            except Exception as exc:
                zf.writestr(
                    "data/reconciliation_report.json",
                    json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False, indent=2),
                )
                added.append("data/reconciliation_report.json")

        snap_dir = eff_data_dir / "snapshots"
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
        "--data-dir",
        type=Path,
        default=None,
        help="Optional alternate data directory (e.g. read-only production VPS snapshot)",
    )
    parser.add_argument(
        "--snapshots",
        type=int,
        default=3,
        help="Number of latest data/snapshots/*.json files to include",
    )
    parser.add_argument(
        "--sync-worker",
        action="store_true",
        help="Regenerate worker/src/spa_html.js & calendar_data.js before packing",
    )
    args = parser.parse_args(argv)
    info = build_audit_bundle(
        args.output,
        data_dir=args.data_dir,
        include_snapshots=max(0, args.snapshots),
        sync_worker=bool(args.sync_worker),
    )
    print(f"Exported {info['entry_count']} entries -> {info['output_zip']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
