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


def _audit_scope_tree(tree: ast.Module, rel_path: str) -> list[str]:
    """Definite-assignment CFG scope checker: catches NameError & conditional UnboundLocalError."""
    import builtins as _builtins

    builtin_names = set(dir(_builtins)) | {
        "__name__", "__file__", "__doc__", "__package__", "__spec__",
        "__annotations__", "__builtins__", "__cached__", "__loader__",
    }

    def _target_names(node: ast.AST) -> set[str]:
        if isinstance(node, ast.Name):
            return {node.id}
        if isinstance(node, (ast.Tuple, ast.List)):
            out: set[str] = set()
            for elt in node.elts:
                out.update(_target_names(elt))
            return out
        if isinstance(node, ast.Starred):
            return _target_names(node.value)
        return set()

    def _walrus_names(expr: ast.AST) -> set[str]:
        return {
            sub.target.id
            for sub in ast.walk(expr)
            if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name)
        }

    def _collect_locals(body: list[ast.stmt]) -> tuple[set[str], set[str], set[str]]:
        assigned: set[str] = set()
        g_decls: set[str] = set()
        nl_decls: set[str] = set()

        def _visit(node: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assigned.add(node.name)
                return
            if isinstance(node, ast.Lambda):
                return
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                assigned.update(_walrus_names(node))
                return
            if isinstance(node, ast.Global):
                g_decls.update(node.names)
            elif isinstance(node, ast.Nonlocal):
                nl_decls.update(node.names)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    assigned.update(_target_names(t))
            elif isinstance(node, ast.AugAssign):
                assigned.update(_target_names(node.target))
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                assigned.update(_target_names(node.target))
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                assigned.update(_target_names(node.target))
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        assigned.update(_target_names(item.optional_vars))
            elif isinstance(node, ast.ExceptHandler) and node.name:
                assigned.add(node.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    assigned.add(a.asname or a.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name != "*":
                        assigned.add(a.asname or a.name)
            elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
                assigned.add(node.target.id)
            elif isinstance(node, ast.Delete):
                for t in node.targets:
                    assigned.update(_target_names(t))
            for ch in ast.iter_child_nodes(node):
                _visit(ch)

        for s in body:
            _visit(s)
        return assigned - g_decls - nl_decls, g_decls, nl_decls

    def _module_names(mod: ast.Module) -> set[str]:
        names: set[str] = set()
        for s in mod.body:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(s.name)
            elif isinstance(s, ast.Import):
                for a in s.names:
                    names.add(a.asname or a.name.split(".", 1)[0])
            elif isinstance(s, ast.ImportFrom):
                for a in s.names:
                    if a.name != "*":
                        names.add(a.asname or a.name)
            elif isinstance(s, ast.Assign):
                for t in s.targets:
                    names.update(_target_names(t))
            elif isinstance(s, ast.AnnAssign):
                names.update(_target_names(s.target))
            elif isinstance(s, (ast.If, ast.Try, ast.With, ast.For)):
                for sub in ast.walk(s):
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        names.add(sub.name)
                    elif isinstance(sub, ast.Import):
                        for a in sub.names:
                            names.add(a.asname or a.name.split(".", 1)[0])
                    elif isinstance(sub, ast.ImportFrom):
                        for a in sub.names:
                            if a.name != "*":
                                names.add(a.asname or a.name)
                    elif isinstance(sub, ast.Assign):
                        for t in sub.targets:
                            names.update(_target_names(t))
                    elif isinstance(sub, ast.AnnAssign):
                        names.update(_target_names(sub.target))
        return names

    mod_names = _module_names(tree)
    violations: list[str] = []

    def _check_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef, enclosing: set[str]) -> None:
        params = {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
        if fn.args.vararg:
            params.add(fn.args.vararg.arg)
        if fn.args.kwarg:
            params.add(fn.args.kwarg.arg)
        locals_b, g_decls, nl_decls = _collect_locals(fn.body)
        all_locals = params | locals_b
        outer = enclosing | mod_names | builtin_names

        def _expr(node: ast.AST | None, must: set[str], maybe: set[str], cl: set[str] | None = None) -> tuple[set[str], set[str]]:
            if node is None:
                return must, maybe
            comp = cl or set()
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                nid = node.id
                if nid in comp:
                    return must, maybe
                if nid in all_locals:
                    if nid not in must:
                        tag = "UNBOUND_LOCAL" if nid not in maybe else "CONDITIONAL_UNBOUND_LOCAL"
                        violations.append(f"{rel_path}:{node.lineno} [{tag}] in `{fn.name}()`: `{nid}`")
                elif nid not in outer and nid not in g_decls and nid not in nl_decls:
                    violations.append(f"{rel_path}:{node.lineno} [UNDEFINED_NAME] in `{fn.name}()`: `{nid}`")
                return must, maybe
            if isinstance(node, ast.BoolOp):
                cm, cmb = _expr(node.values[0], must, maybe, comp)
                if isinstance(node.op, ast.And):
                    am = set(cm)
                    for v in node.values[1:]:
                        am, cmb = _expr(v, am, cmb, comp)
                    return cm, cmb
                for v in node.values[1:]:
                    _, cmb = _expr(v, cm, cmb, comp)
                return cm, cmb
            if isinstance(node, ast.IfExp):
                cm, cmb = _expr(node.test, must, maybe, comp)
                m1, mb1 = _expr(node.body, cm, cmb, comp)
                m2, mb2 = _expr(node.orelse, cm, cmb, comp)
                return m1 & m2, mb1 | mb2
            if isinstance(node, ast.NamedExpr):
                cm, cmb = _expr(node.value, must, maybe, comp)
                if isinstance(node.target, ast.Name):
                    return cm | {node.target.id}, cmb | {node.target.id}
                return cm, cmb
            if isinstance(node, ast.Lambda):
                lp = {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
                if node.args.vararg:
                    lp.add(node.args.vararg.arg)
                if node.args.kwarg:
                    lp.add(node.args.kwarg.arg)
                for d in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
                    must, maybe = _expr(d, must, maybe, comp)
                _expr(node.body, must | all_locals, maybe | all_locals, comp | lp)
                return must, maybe
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                cm, cmb = must, maybe
                icl = set(comp)
                em = set(cm)
                for idx_g, gen in enumerate(node.generators):
                    cm, cmb = _expr(gen.iter, cm, cmb, icl if idx_g > 0 else comp)
                    icl |= _target_names(gen.target)
                    for cond in gen.ifs:
                        cond_m, cmb = _expr(cond, em, cmb, icl)
                        em |= _walrus_names(cond) | (cond_m - em)
                        cmb |= _walrus_names(cond)
                if isinstance(node, ast.DictComp):
                    _, cmb = _expr(node.key, em, cmb, icl)
                    _, cmb = _expr(node.value, em, cmb, icl)
                else:
                    _, cmb = _expr(node.elt, em, cmb, icl)
                return cm, cmb
            cm, cmb = must, maybe
            for ch in ast.iter_child_nodes(node):
                if not isinstance(ch, ast.expr_context):
                    cm, cmb = _expr(ch, cm, cmb, comp)
            return cm, cmb

        def _blk(stmts: list[ast.stmt], must: set[str], maybe: set[str]) -> tuple[set[str], set[str], bool]:
            cm, cmb = set(must), set(maybe)
            for s in stmts:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in s.decorator_list:
                        cm, cmb = _expr(dec, cm, cmb)
                    for d in s.args.defaults + [x for x in s.args.kw_defaults if x is not None]:
                        cm, cmb = _expr(d, cm, cmb)
                    cm.add(s.name)
                    cmb.add(s.name)
                    _check_fn(s, enclosing | all_locals)
                elif isinstance(s, ast.ClassDef):
                    cm.add(s.name)
                    cmb.add(s.name)
                    for sub in s.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            _check_fn(sub, enclosing | all_locals)
                elif isinstance(s, ast.Assign):
                    cm, cmb = _expr(s.value, cm, cmb)
                    for t in s.targets:
                        if not isinstance(t, ast.Name):
                            for sub in ast.iter_child_nodes(t):
                                if not isinstance(sub, ast.expr_context):
                                    cm, cmb = _expr(sub, cm, cmb)
                        tn = _target_names(t)
                        cm |= tn
                        cmb |= tn
                elif isinstance(s, ast.AugAssign):
                    if isinstance(s.target, ast.Name):
                        rf = ast.Name(id=s.target.id, ctx=ast.Load())
                        ast.copy_location(rf, s.target)
                        cm, cmb = _expr(rf, cm, cmb)
                    else:
                        cm, cmb = _expr(s.target, cm, cmb)
                    cm, cmb = _expr(s.value, cm, cmb)
                    tn = _target_names(s.target)
                    cm |= tn
                    cmb |= tn
                elif isinstance(s, ast.AnnAssign) and s.value is not None:
                    cm, cmb = _expr(s.value, cm, cmb)
                    tn = _target_names(s.target)
                    cm |= tn
                    cmb |= tn
                elif isinstance(s, (ast.Import, ast.ImportFrom)):
                    for a in s.names:
                        if a.name != "*":
                            nm = a.asname or a.name.split(".", 1)[0]
                            cm.add(nm)
                            cmb.add(nm)
                elif isinstance(s, ast.If):
                    cm, cmb = _expr(s.test, cm, cmb)
                    tw = _walrus_names(s.test)
                    m1, mb1, ex1 = _blk(s.body, cm | tw, cmb | tw)
                    m2, mb2, ex2 = _blk(s.orelse, cm, cmb | tw) if s.orelse else (set(cm), set(cmb | tw), False)
                    if ex1 and ex2:
                        return cm, mb1 | mb2, True
                    cm, cmb = (m2, mb1 | mb2) if ex1 else ((m1, mb1 | mb2) if ex2 else (m1 & m2, mb1 | mb2))
                elif isinstance(s, (ast.For, ast.AsyncFor)):
                    cm, cmb = _expr(s.iter, cm, cmb)
                    tn = _target_names(s.target)
                    mb, mbb, exb = _blk(s.body, cm | tn, cmb | tn)
                    if s.orelse:
                        me, mbe, exe = _blk(s.orelse, cm, cmb | mbb)
                        cm = (mb if not exb else cm) if exe else (cm & me)
                        cmb = mbb | mbe
                    else:
                        cmb = cmb | mbb | tn
                elif isinstance(s, ast.While):
                    cm, cmb = _expr(s.test, cm, cmb)
                    _, mbb, _ = _blk(s.body, cm, cmb)
                    cmb |= mbb
                    if s.orelse:
                        _, mbe, _ = _blk(s.orelse, cm, cmb)
                        cmb |= mbe
                elif isinstance(s, (ast.With, ast.AsyncWith)):
                    for item in s.items:
                        cm, cmb = _expr(item.context_expr, cm, cmb)
                        if item.optional_vars is not None:
                            tn = _target_names(item.optional_vars)
                            cm |= tn
                            cmb |= tn
                    cm, cmb, ex = _blk(s.body, cm, cmb)
                    if ex:
                        return cm, cmb, True
                elif isinstance(s, ast.Try):
                    pre_m = set(cm)
                    mt, mbt, ext = _blk(s.body, cm, cmb)
                    if s.orelse and not ext:
                        mt, mbt, ext = _blk(s.orelse, mt, mbt)
                    live_m: list[set[str]] = []
                    all_mb = set(mbt)
                    if not ext:
                        live_m.append(mt)
                    for h in s.handlers:
                        if h.type is not None:
                            _expr(h.type, pre_m, all_mb)
                        hm, hmb = set(pre_m), set(all_mb)
                        if h.name:
                            hm.add(h.name)
                            hmb.add(h.name)
                        mh, mbh, exh = _blk(h.body, hm, hmb)
                        all_mb |= mbh
                        if not exh:
                            if h.name:
                                mh = mh - {h.name}
                            live_m.append(mh)
                    if s.finalbody:
                        fin_in = pre_m if (not s.handlers or not live_m) else (pre_m & set.intersection(*live_m))
                        mf, mbf, exf = _blk(s.finalbody, fin_in, all_mb)
                        all_mb |= mbf
                        if exf:
                            return mf, all_mb, True
                        if live_m:
                            cm, cmb = set.intersection(*live_m) | (mf - fin_in), all_mb
                        else:
                            return mf, all_mb, True
                    else:
                        if not live_m:
                            return pre_m, all_mb, True
                        cm, cmb = set.intersection(*live_m), all_mb
                elif isinstance(s, (ast.Return, ast.Raise)):
                    if isinstance(s, ast.Return) and s.value is not None:
                        cm, cmb = _expr(s.value, cm, cmb)
                    elif isinstance(s, ast.Raise):
                        if s.exc is not None:
                            cm, cmb = _expr(s.exc, cm, cmb)
                        if s.cause is not None:
                            cm, cmb = _expr(s.cause, cm, cmb)
                    return cm, cmb, True
                elif isinstance(s, (ast.Break, ast.Continue)):
                    return cm, cmb, True
                elif isinstance(s, ast.Assert):
                    cm, cmb = _expr(s.test, cm, cmb)
                    if s.msg is not None:
                        cm, cmb = _expr(s.msg, cm, cmb)
                elif isinstance(s, ast.Expr):
                    cm, cmb = _expr(s.value, cm, cmb)
                elif isinstance(s, ast.Delete):
                    for t in s.targets:
                        if isinstance(t, ast.Name):
                            cm.discard(t.id)
            return cm, cmb, False

        _blk(fn.body, set(params), set(params))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _check_fn(node, set())
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _check_fn(sub, set())
    return violations


def test_no_unbound_local_or_undefined_name_in_backend() -> None:
    """AST/CFG static gate: block NameError & conditional UnboundLocalError across src/, scripts/, .agents/."""
    # Positive self-test: ensure analyzer catches conditional UnboundLocalError & NameError
    sample_bad = ast.parse(
        "def f(flag):\n"
        "    if flag:\n"
        "        category = 'leader'\n"
        "    return category + unknown_var\n"
    )
    sample_hits = _audit_scope_tree(sample_bad, "<selftest>")
    assert any("CONDITIONAL_UNBOUND_LOCAL" in h and "category" in h for h in sample_hits)
    assert any("UNDEFINED_NAME" in h and "unknown_var" in h for h in sample_hits)

    violations: list[str] = []
    for py_file in _iter_python_files(("src", "scripts", ".agents")):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        violations.extend(_audit_scope_tree(tree, rel))
    assert not violations, "Python scope / UnboundLocalError hazard(s) detected:\n" + "\n".join(violations)


def test_vps_autodeploy_security_and_serial_lock_guardrails() -> None:
    """Guardrails: update_vps.sh uses host flock, forced-command wrapper validates 40-hex SHA, CI pins known_hosts & concurrency."""
    upd = (REPO_ROOT / "deploy" / "update_vps.sh").read_text(encoding="utf-8")
    assert "flock -w" in upd and "/var/lock/stock-vps-serial-deploy.lock" in upd
    assert "merge-base --is-ancestor" in upd

    wrapper = (REPO_ROOT / "deploy" / "deploy-stock-desk.sh").read_text(encoding="utf-8")
    assert "SSH_ORIGINAL_COMMAND" in wrapper
    assert "[0-9a-f]{40}" in wrapper
    assert "DESK_REQUIRE_ON_BRANCH=\"1\"" in wrapper

    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "stock-desk-vps-serial-deploy" in ci
    assert "StrictHostKeyChecking=yes" in ci
    assert "VPS_KNOWN_HOSTS" in ci
    assert "deploy ${GITHUB_SHA}" in ci

