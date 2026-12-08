"""Executable static guardrails & lint tests replacing prose rules.

Enforces:
1. Read-only research boundary ('只研不交易'): forbids live broker/order-execution SDKs & order calls.
2. Secret hygiene: forbids hardcoded API keys/tokens in tracked source, worker, deploy, and workflow files.
3. LF-only line endings on Linux shell scripts, systemd units, and GitHub Actions workflows.
4. Clean Python AST syntax across src/, scripts/, deploy/, .agents/, and tests/.
5. No stale repo-relative code path references inside README.md / AGENTS.md.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_BROKER_MODULES = frozenset({
    "ib_insync",
    "ibapi",
    "alpaca_trade_api",
    "alpaca",
    "ccxt",
    "robin_stocks",
    "futu",
    "xtquant",
    "qmt",
})

FORBIDDEN_ORDER_CALLS = frozenset({
    "placeOrder",
    "place_order",
    "submit_order",
    "create_order",
    "cancelOrder",
    "cancel_order",
})

SECRET_PATTERNS = (
    re.compile(r"""(?:DEEPSEEK_API_KEY|GEMINI_API_KEY|CF_API_TOKEN)\s*=\s*["'][A-Za-z0-9_\-]{16,}["']"""),
    re.compile(r"""["']sk-[A-Za-z0-9]{20,}["']"""),
    re.compile(r"""["']AIza[0-9A-Za-z\-_]{30,}["']"""),
)

BACKTICK_REPO_PATH_RE = re.compile(
    r"`((?:src|scripts|frontend|worker|deploy|tests)/[A-Za-z0-9_./-]+)`"
)


def _iter_python_files(dirs: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        base = REPO_ROOT / d
        if not base.exists():
            continue
        for p in base.rglob("*.py"):
            if "__pycache__" in p.parts or ".venv" in p.parts:
                continue
            files.append(p)
    return sorted(files)


def test_read_only_no_live_broker_execution_imports_or_calls() -> None:
    violations: list[str] = []
    for py_file in _iter_python_files(("src", "scripts", "deploy")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".", 1)[0]
                    if root_mod in FORBIDDEN_BROKER_MODULES:
                        violations.append(f"{rel}:{node.lineno} imports forbidden broker module '{alias.name}'")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".", 1)[0]
                if root_mod in FORBIDDEN_BROKER_MODULES:
                    violations.append(f"{rel}:{node.lineno} imports from forbidden broker module '{node.module}'")
            elif isinstance(node, ast.Call):
                func = node.func
                call_name = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")
                if call_name in FORBIDDEN_ORDER_CALLS:
                    violations.append(f"{rel}:{node.lineno} calls forbidden order API '{call_name}'")
    assert not violations, "Read-only research guardrail violated:\n" + "\n".join(violations)


def test_no_hardcoded_api_secrets() -> None:
    scan_roots = ("src", "scripts", "deploy", "worker", ".github")
    exts = {".py", ".js", ".cjs", ".yml", ".yaml", ".sh", ".toml"}
    violations: list[str] = []
    for root_name in scan_roots:
        base = REPO_ROOT / root_name
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or p.suffix not in exts or "__pycache__" in p.parts:
                continue
            if p.name == "spa_html.js":
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            rel = p.relative_to(REPO_ROOT).as_posix()
            for pat in SECRET_PATTERNS:
                if pat.search(text):
                    violations.append(f"{rel}: matches secret pattern {pat.pattern}")
    assert not violations, "Hardcoded secret detected:\n" + "\n".join(violations)


def test_lf_only_on_linux_and_ci_files() -> None:
    targets: list[Path] = []
    deploy_dir = REPO_ROOT / "deploy"
    if deploy_dir.exists():
        targets.extend(deploy_dir.glob("*.sh"))
        targets.extend(deploy_dir.glob("*.service"))
        targets.extend(deploy_dir.glob(".env.example"))
    wf_dir = REPO_ROOT / ".github" / "workflows"
    if wf_dir.exists():
        targets.extend(wf_dir.glob("*.yml"))
        targets.extend(wf_dir.glob("*.yaml"))

    crlf_files = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in sorted(targets)
        if b"\r\n" in p.read_bytes()
    ]
    assert not crlf_files, f"CRLF detected in Linux/CI files (must be LF): {crlf_files}"


def test_all_python_files_parse_cleanly() -> None:
    for py_file in _iter_python_files(("src", "scripts", "deploy", ".agents", "tests")):
        src = py_file.read_text(encoding="utf-8")
        ast.parse(src, filename=str(py_file))


def test_root_docs_do_not_reference_missing_repo_paths() -> None:
    missing: list[str] = []
    for doc_name in ("README.md", "AGENTS.md"):
        doc_path = REPO_ROOT / doc_name
        if not doc_path.is_file():
            continue
        text = doc_path.read_text(encoding="utf-8")
        for match in BACKTICK_REPO_PATH_RE.finditer(text):
            rel = match.group(1).rstrip("/")
            if "*" in rel or "<" in rel:
                continue
            if not (REPO_ROOT / rel).exists():
                missing.append(f"{doc_name} references missing path `{rel}`")
    assert not missing, "Stale doc references detected:\n" + "\n".join(missing)


def test_frontend_inline_scripts_parse_cleanly_and_no_raw_xss_sinks() -> None:
    """Failure mode -> lint: verify frontend/index.html inline JS compiles under node --check and lacks raw XSS sinks."""
    import shutil
    import subprocess
    import tempfile

    html_path = REPO_ROOT / "frontend" / "index.html"
    html = html_path.read_text(encoding="utf-8")
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)</script>", html, flags=re.IGNORECASE)
    assert scripts, "Expected inline <script> block in frontend/index.html"
    # Disallow unsafe raw inline handlers inside template strings
    assert not re.search(r"""onerror\s*=\s*["']?alert\(""", html, flags=re.IGNORECASE)
    node_bin = shutil.which("node")
    if node_bin:
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write("\n".join(scripts))
            tmp_js = Path(tf.name)
        try:
            proc = subprocess.run([node_bin, "--check", str(tmp_js)], capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"frontend/index.html inline JS syntax error:\n{proc.stderr}"
        finally:
            tmp_js.unlink(missing_ok=True)


def test_is_valid_positive_price_rejects_bool_and_non_finite() -> None:
    """Failure mode -> typed primitive test: bool must never pass as a valid positive price."""
    import math
    from src.models.schemas import is_valid_positive_price

    assert is_valid_positive_price(123.45) is True
    assert is_valid_positive_price(1) is True
    for bad in (True, False, None, 0, 0.0, -5.0, float("nan"), float("inf"), float("-inf"), "abc"):
        assert is_valid_positive_price(bad) is False, f"Expected False for {bad!r}"
    assert math.isfinite(123.45)


def test_quiet_wake_tags_are_subset_of_canonical_news_tags() -> None:
    """Contract guard: scheduler quiet-skip wake tags must never drift into ghost tags."""
    from src.ingestion.news_aggregator import ALL_NEWS_TAGS, US_MATERIAL_WAKE_TAGS

    assert US_MATERIAL_WAKE_TAGS, "US_MATERIAL_WAKE_TAGS must not be empty"
    assert US_MATERIAL_WAKE_TAGS.issubset(ALL_NEWS_TAGS), (
        f"Ghost wake tags detected: {US_MATERIAL_WAKE_TAGS - ALL_NEWS_TAGS}"
    )


def test_deploy_worker_defaults_to_not_overwriting_prod_kv_data() -> None:
    """Contract guard: deploy_worker_rest must default publish_data=False to prevent stale local KV overwrites."""
    import inspect
    from scripts.deploy_worker import deploy_worker_rest

    assert inspect.signature(deploy_worker_rest).parameters["publish_data"].default is False
