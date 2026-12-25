#!/usr/bin/env python3
"""Repository-local static wiring, dead-import & fail-closed CI gate (zero third-party deps).

Verifies:
  1. Zero dead/unused imports in src/**/*.py and changed scripts/*.py (excluding TYPE_CHECKING & __all__).
  2. Core production pipeline modules under src/ have reachable cross-module production call sites.
  3. Fail-closed deploy secret checks in .github/workflows/ci.yml (LF-only, no silent exit 0).
  4. Zero CRLF in Linux deploy / CI files.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _is_tc_guard(node: ast.expr) -> bool:
    return (isinstance(node, ast.Name) and node.id == "TYPE_CHECKING") or (
        isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING"
    )


def _tc_node_ids(tree: ast.AST) -> set[int]:
    skipped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _is_tc_guard(node.test):
            for st in node.body:
                for sub in ast.walk(st):
                    skipped.add(id(sub))
    return skipped


def _dunder_all_names(tree: ast.Module) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            if isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                for elt in node.value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        out.add(elt.value)
    return out


def _attr_chain(node: ast.AST) -> list[str] | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Load):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _changed_script_paths() -> set[Path]:
    out: set[Path] = set()
    try:
        p1 = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "diff", "--name-only", "HEAD", "--", "scripts"],
            capture_output=True,
            text=True,
            check=False,
        )
        p2 = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", "--others", "--exclude-standard", "--", "scripts"],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in (p1.stdout + "\n" + p2.stdout).splitlines():
            rel = line.strip()
            if rel.endswith(".py"):
                fp = (REPO_ROOT / rel).resolve()
                if fp.is_file():
                    out.add(fp)
    except Exception:
        pass
    return out


def check_dead_imports() -> list[str]:
    violations: list[str] = []
    targets: list[Path] = sorted((REPO_ROOT / "src").rglob("*.py"))
    for sp in sorted(_changed_script_paths()):
        if sp not in targets:
            targets.append(sp)
    for py_file in targets:
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            violations.append(f"[SYNTAX] {rel}:{exc.lineno} {exc.msg}")
            continue
        if py_file.name == "__init__.py":
            # Package __init__.py intentionally re-exports public symbols
            continue
        tc_ids = _tc_node_ids(tree)
        dunder_all = _dunder_all_names(tree)
        used_names: set[str] = set(dunder_all)
        dotted_chains: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                used_names.add(node.id)
            elif isinstance(node, ast.Attribute):
                ch = _attr_chain(node)
                if ch:
                    for k in range(1, len(ch) + 1):
                        dotted_chains.add(".".join(ch[:k]))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                anns = [node.returns] + [
                    a.annotation
                    for a in list(node.args.posonlyargs)
                    + list(node.args.args)
                    + list(node.args.kwonlyargs)
                    + ([node.args.vararg] if node.args.vararg else [])
                    + ([node.args.kwarg] if node.args.kwarg else [])
                ]
                for ann in anns:
                    if ann is None:
                        continue
                    for sub in ast.walk(ann):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            used_names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sub.value))
            elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
                for sub in ast.walk(node.annotation):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        used_names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sub.value))

        for node in ast.walk(tree):
            if id(node) in tc_ids:
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname == "_":
                        continue
                    if alias.asname:
                        if alias.asname not in used_names:
                            violations.append(f"[DEAD-IMPORT] {rel}:{node.lineno} unused `{alias.asname}`")
                    elif "." in alias.name:
                        if alias.name not in dotted_chains and alias.name not in dunder_all:
                            violations.append(f"[DEAD-IMPORT] {rel}:{node.lineno} unused `{alias.name}`")
                    elif alias.name not in used_names:
                        violations.append(f"[DEAD-IMPORT] {rel}:{node.lineno} unused `{alias.name}`")
            elif isinstance(node, ast.ImportFrom):
                if node.module == "__future__":
                    continue
                for alias in node.names:
                    if alias.name == "*" or alias.asname == "_":
                        continue
                    bound = alias.asname or alias.name
                    if bound not in used_names:
                        violations.append(f"[DEAD-IMPORT] {rel}:{node.lineno} unused `{bound}`")
    return violations


CORE_PIPELINE_ENTRYPOINTS: dict[str, tuple[str, ...]] = {
    "src/research/auditor.py": ("audit_and_repair_state",),
    "src/research/setups.py": ("build_setups", "build_anchor_reviews"),
    "src/research/quant_signals.py": (
        "compute_symbol_quant_profile",
        "strip_mismatched_indicator_price_tags",
        "sync_directional_ruler_text",
    ),
    "src/research/state_machine.py": ("evolve_state",),
    "src/ingestion/fast_live.py": (
        "extract_active_state_symbols",
        "build_live_specs",
    ),
}


def _module_name_for_rel(rel: str) -> str:
    return rel[:-3].replace("/", ".")


def check_core_wiring() -> list[str]:
    trees: dict[str, ast.Module] = {}
    tc_map: dict[str, set[int]] = {}
    for py_file in sorted((REPO_ROOT / "src").rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        t = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        trees[rel] = t
        tc_map[rel] = _tc_node_ids(t)

    mod_to_rel = {_module_name_for_rel(rel): rel for rel in CORE_PIPELINE_ENTRYPOINTS}
    direct_calls: dict[tuple[str, str], list[str]] = {}

    for caller_rel, tree in trees.items():
        tc_ids = tc_map[caller_rel]
        sym_alias: dict[str, tuple[str, str]] = {}
        mod_alias: dict[str, str] = {}
        for node in ast.walk(tree):
            if id(node) in tc_ids:
                continue
            if isinstance(node, ast.ImportFrom) and node.module in mod_to_rel and mod_to_rel[node.module] != caller_rel:
                for a in node.names:
                    if a.name != "*":
                        sym_alias[a.asname or a.name] = (mod_to_rel[node.module], a.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in mod_to_rel and mod_to_rel[a.name] != caller_rel and a.asname:
                        mod_alias[a.asname] = mod_to_rel[a.name]

        for node in ast.walk(tree):
            if id(node) in tc_ids or not isinstance(node, ast.Call):
                continue
            fn = node.func
            loc = f"{caller_rel}:{node.lineno}"
            if isinstance(fn, ast.Name) and fn.id in sym_alias:
                direct_calls.setdefault(sym_alias[fn.id], []).append(loc)
            elif isinstance(fn, ast.Attribute):
                ch = _attr_chain(fn)
                if not ch:
                    continue
                if len(ch) >= 2 and ch[0] in sym_alias:
                    direct_calls.setdefault(sym_alias[ch[0]], []).append(loc)
                elif len(ch) >= 2 and ch[0] in mod_alias:
                    direct_calls.setdefault((mod_alias[ch[0]], ch[1]), []).append(loc)

    violations: list[str] = []
    for mod_rel, req_syms in CORE_PIPELINE_ENTRYPOINTS.items():
        tree = trees.get(mod_rel)
        if tree is None:
            violations.append(f"[WIRING] missing module {mod_rel}")
            continue
        defined_top = {
            st.name: st
            for st in tree.body
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        intra: dict[str, set[str]] = {n: set() for n in defined_top}
        for name, def_node in defined_top.items():
            for sub in ast.walk(def_node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name) and sub.func.id in defined_top and sub.func.id != name:
                        intra[name].add(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute):
                        ch = _attr_chain(sub.func)
                        if ch and ch[0] in defined_top and ch[0] != name:
                            intra[name].add(ch[0])

        wired = {sym for (m_r, sym), locs in direct_calls.items() if m_r == mod_rel and locs}
        queue = list(wired)
        while queue:
            cur = queue.pop()
            for nxt in intra.get(cur, ()):
                if nxt not in wired:
                    wired.add(nxt)
                    queue.append(nxt)

        for sym in req_syms:
            if sym not in defined_top:
                violations.append(f"[WIRING] {mod_rel}: `{sym}` not defined")
            elif sym not in wired:
                violations.append(f"[WIRING] {mod_rel}: `{sym}` has zero reachable production call sites")
    return violations


def check_fail_closed_ci_and_hygiene() -> list[str]:
    violations: list[str] = []
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    if not ci_path.is_file():
        return ["[CI] missing .github/workflows/ci.yml"]
    raw = ci_path.read_bytes()
    if b"\r\n" in raw:
        violations.append("[CRLF] .github/workflows/ci.yml contains CRLF")
    text = raw.decode("utf-8")
    blocks = re.findall(
        r"if\s+\[[^\n]*(?:VPS_HOST|VPS_SSH_KEY|CF_ACCOUNT_ID|CF_API_TOKEN)[^\n]*\];\s*then[\s\S]*?fi",
        text,
    )
    if len(blocks) < 2:
        violations.append(f"[CI] expected >=2 deploy secret guard blocks, found {len(blocks)}")
    for blk in blocks:
        if "exit 0" in blk or "exit 1" not in blk:
            violations.append("[CI] deploy secret check must fail-closed with exit 1 (never exit 0)")
    for dep in sorted((REPO_ROOT / "deploy").glob("*")):
        if dep.is_file() and dep.suffix in {".sh", ".service"}:
            if b"\r\n" in dep.read_bytes():
                violations.append(f"[CRLF] {dep.relative_to(REPO_ROOT).as_posix()} contains CRLF")
    for extra_lf in (
        REPO_ROOT / ".github" / "workflows" / "pipeline.yml",
        REPO_ROOT / "worker" / "src" / "calendar_data.js",
        REPO_ROOT / "worker" / "src" / "index.js",
    ):
        if extra_lf.is_file() and b"\r\n" in extra_lf.read_bytes():
            violations.append(f"[CRLF] {extra_lf.relative_to(REPO_ROOT).as_posix()} contains CRLF")
    return violations


def main() -> int:
    _configure_stdio()
    violations: list[str] = []
    violations.extend(check_dead_imports())
    violations.extend(check_core_wiring())
    violations.extend(check_fail_closed_ci_and_hygiene())
    if violations:
        print(f"[FAIL] check_wiring: {len(violations)} violation(s) found:")
        for v in violations:
            print(f"  - {v}")
        return 1
    print("[PASS] check_wiring: 0 dead imports, all core production entrypoints wired, CI fail-closed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
