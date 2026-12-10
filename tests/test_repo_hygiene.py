"""Cross-platform repository hygiene gates (LF endings, no local drive paths, CI tracked scripts)."""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

# Matches Windows drive-letter paths (backslash or forward-slash root) without matching URLs.
_WINDOWS_DRIVE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:/])[A-Za-z]:(?:\\[^\s\"'`<>|]+|/[A-Za-z0-9_\u4e00-\u9fff][^\s\"'`<>|]*)"
)

_SCANNABLE_SUFFIXES = frozenset(
    {
        ".py",
        ".js",
        ".cjs",
        ".mjs",
        ".ts",
        ".tsx",
        ".sh",
        ".ps1",
        ".yml",
        ".yaml",
        ".toml",
        ".service",
        ".html",
        ".css",
    }
)

_SCRIPT_RUNNERS = frozenset({"python", "python3", "node", "bash", "sh"})
_LOCAL_SCRIPT_EXTS = (".py", ".js", ".cjs", ".mjs", ".sh", ".txt")


def _git_ls_files(repo_root: Path = REPO_ROOT) -> list[str]:
    out = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-files"],
        text=True,
        encoding="utf-8",
    )
    return [line.strip().replace("\\", "/") for line in out.splitlines() if line.strip()]


def find_crlf_violations(paths: list[Path], repo_root: Path = REPO_ROOT) -> list[str]:
    """Return repo-relative paths containing CRLF line endings."""
    bad: list[str] = []
    for path in sorted(paths):
        if path.is_file() and b"\r\n" in path.read_bytes():
            try:
                rel = path.relative_to(repo_root).as_posix()
            except ValueError:
                rel = path.as_posix()
            bad.append(rel)
    return bad


def find_hardcoded_drive_paths(rel_paths: list[str], repo_root: Path = REPO_ROOT) -> list[str]:
    """Scan repo-relative source/script files for hardcoded Windows drive-letter paths."""
    violations: list[str] = []
    for rel in sorted(set(rel_paths)):
        path = repo_root / rel
        if not path.is_file():
            continue
        if path.suffix.lower() not in _SCANNABLE_SUFFIXES:
            continue
        if path.name == "spa_html.js":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            match = _WINDOWS_DRIVE_PATH_RE.search(line)
            if match:
                violations.append(f"{rel}:{lineno}: hardcoded local drive path '{match.group(0)}'")
    return violations


def _normalize_repo_token(token: str) -> str | None:
    cleaned = token.strip().strip("\"'").replace("\\", "/")
    if not cleaned or cleaned.startswith(("-", "$", "/", "~", "http://", "https://")):
        return None
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or any(ch in cleaned for ch in ("*", "?", "{", "}", "|", ";")):
        return None
    return cleaned


def extract_ci_invoked_local_paths(ci_yaml_text: str) -> list[str]:
    """Parse a GitHub Actions workflow YAML and extract local script/file paths invoked in run steps."""
    doc = yaml.safe_load(ci_yaml_text) or {}
    jobs = doc.get("jobs") or {}
    found: list[str] = []

    for job in jobs.values():
        if not isinstance(job, dict):
            continue
        for step in job.get("steps") or []:
            if not isinstance(step, dict):
                continue
            run_block = step.get("run")
            if not isinstance(run_block, str):
                continue
            for raw_line in run_block.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    tokens = shlex.split(line, posix=True)
                except ValueError:
                    tokens = line.split()
                if not tokens:
                    continue

                cmd = Path(tokens[0]).name.lower()
                # Skip remote ssh command payloads
                if cmd == "ssh":
                    continue

                # pip install -r <requirements file>
                if cmd in {"pip", "pip3"} or (
                    cmd in {"python", "python3"} and len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] == "pip"
                ):
                    for idx, tok in enumerate(tokens):
                        if tok in {"-r", "--requirement"} and idx + 1 < len(tokens):
                            norm = _normalize_repo_token(tokens[idx + 1])
                            if norm:
                                found.append(norm)
                    continue

                # pytest <target> or python -m pytest <target>
                if cmd == "pytest" or (
                    cmd in {"python", "python3"} and len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] == "pytest"
                ):
                    start = 3 if cmd in {"python", "python3"} else 1
                    for tok in tokens[start:]:
                        if tok.startswith("-"):
                            continue
                        norm = _normalize_repo_token(tok)
                        if norm:
                            found.append(norm)
                    continue

                # python/node/bash/sh <script>
                if cmd in _SCRIPT_RUNNERS:
                    idx = 1
                    while idx < len(tokens):
                        tok = tokens[idx]
                        if tok in {"-m", "-c", "-e"}:
                            idx += 2
                            continue
                        if tok.startswith("-"):
                            idx += 1
                            continue
                        norm = _normalize_repo_token(tok)
                        if norm and norm.endswith(_LOCAL_SCRIPT_EXTS):
                            found.append(norm)
                        break
                    continue

                # Direct ./script.sh invocation
                if tokens[0].startswith("./"):
                    norm = _normalize_repo_token(tokens[0])
                    if norm:
                        found.append(norm)

    return sorted(set(found))


def find_untracked_ci_paths(ci_yaml_text: str, tracked_files: set[str]) -> list[str]:
    """Return CI-invoked local paths missing from git ls-files."""
    missing: list[str] = []
    for path in extract_ci_invoked_local_paths(ci_yaml_text):
        if path in tracked_files:
            continue
        prefix = path.rstrip("/") + "/"
        if any(f.startswith(prefix) for f in tracked_files):
            continue
        missing.append(path)
    return missing


def test_workflows_and_deploy_scripts_are_lf_only() -> None:
    targets: list[Path] = []
    wf_dir = REPO_ROOT / ".github" / "workflows"
    if wf_dir.is_dir():
        targets.extend(wf_dir.glob("*.yml"))
        targets.extend(wf_dir.glob("*.yaml"))
    deploy_dir = REPO_ROOT / "deploy"
    if deploy_dir.is_dir():
        targets.extend(deploy_dir.glob("*.sh"))

    assert targets, "Expected workflow YAML and deploy shell scripts in repository"
    crlf_files = find_crlf_violations(targets, REPO_ROOT)
    assert not crlf_files, (
        "CRLF line endings detected in CI/deploy files — convert them to LF "
        "(e.g. replace '\\r\\n' with '\\n' and run `git add --renormalize`): "
        f"{crlf_files}"
    )


def test_no_hardcoded_local_drive_paths_in_tracked_and_agent_scripts() -> None:
    tracked = _git_ls_files(REPO_ROOT)
    agent_scripts = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in (REPO_ROOT / ".agents").rglob("*")
        if p.is_file() and p.suffix.lower() in {".py", ".sh", ".ps1", ".js", ".cjs", ".mjs"}
        and "__pycache__" not in p.parts
    ] if (REPO_ROOT / ".agents").is_dir() else []

    violations = find_hardcoded_drive_paths(tracked + agent_scripts, REPO_ROOT)
    assert not violations, (
        "Hardcoded local Windows drive path(s) found — replace with repo-relative Path(__file__) "
        "or env vars:\n" + "\n".join(violations)
    )


def test_ci_workflow_invoked_scripts_are_git_tracked() -> None:
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), f"Missing CI workflow: {ci_path}"
    ci_text = ci_path.read_text(encoding="utf-8")
    invoked = extract_ci_invoked_local_paths(ci_text)
    assert "tests/worker_regressions.cjs" in invoked
    assert "requirements.lock.txt" in invoked

    tracked = set(_git_ls_files(REPO_ROOT))
    missing = find_untracked_ci_paths(ci_text, tracked)
    assert not missing, (
        "CI workflow references local path(s) NOT tracked in `git ls-files` "
        "(could fail with FileNotFoundError on GitHub Actions due to .gitignore or .git/info/exclude): "
        f"{missing}"
    )


def test_hygiene_gates_catch_intentional_violations(tmp_path: Path) -> None:
    """Prove each hygiene gate actively fails on real violations before relying on it."""
    # 1. CRLF violation detection
    bad_sh = tmp_path / "deploy" / "bad.sh"
    bad_sh.parent.mkdir(parents=True, exist_ok=True)
    bad_sh.write_bytes(b"#!/usr/bin/env bash\r\necho hi\r\n")
    bad_yml = tmp_path / ".github" / "workflows" / "bad.yml"
    bad_yml.parent.mkdir(parents=True, exist_ok=True)
    bad_yml.write_bytes(b"name: bad\r\non: [push]\r\n")
    assert find_crlf_violations([bad_sh, bad_yml], tmp_path) == [
        ".github/workflows/bad.yml",
        "deploy/bad.sh",
    ]

    # 2. Hardcoded local drive path detection (constructed dynamically to keep this file clean)
    sample_py = tmp_path / "src" / "bad_path.py"
    sample_py.parent.mkdir(parents=True, exist_ok=True)
    fake_win_path = chr(69) + ":" + chr(92) + "Antigravity" + chr(92) + "local.json"
    sample_py.write_text(f'LOCAL_PATH = "{fake_win_path}"\n', encoding="utf-8")
    drive_hits = find_hardcoded_drive_paths(["src/bad_path.py"], tmp_path)
    assert len(drive_hits) == 1
    assert "src/bad_path.py:1" in drive_hits[0]

    # 3. Untracked CI script detection
    fake_ci = """
name: Fake CI
on: [push]
jobs:
  verify:
    runs-on: ubuntu-latest
    steps:
      - run: python .agents/excluded_gate.py
      - run: node tests/worker_regressions.cjs
"""
    missing = find_untracked_ci_paths(fake_ci, {"tests/worker_regressions.cjs"})
    assert missing == [".agents/excluded_gate.py"]
