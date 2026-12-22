"""Shared packaging, version, export, and import-resolution contracts."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import re
import subprocess
import tomllib
from collections.abc import Iterable
from pathlib import Path

EXCLUDED_PARTS: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        ".git",
        "build",
        "dist",
        "runs",
        "docs",
        "tests",
    }
)


def normalize_dep(dep: str) -> str:
    return "".join(dep.split()).replace('"', "'")


def _has_conflict_pair(conflicts: object, left: tuple[str, str], right: tuple[str, str]) -> bool:
    if not isinstance(conflicts, list):
        return False
    for group in conflicts:
        if not isinstance(group, list):
            continue
        entries = {
            (key, val)
            for item in group
            if isinstance(item, dict)
            for key in ("extra", "group")
            if isinstance((val := item.get(key)), str)
        }
        if {left, right}.issubset(entries):
            return True
    return False


def has_cuda_tpu_conflicts(manifest: dict[str, object]) -> tuple[bool, bool]:
    tool = manifest.get("tool")
    if not isinstance(tool, dict):
        return False, False
    uv_cfg = tool.get("uv")
    if not isinstance(uv_cfg, dict):
        return False, False
    conflicts = uv_cfg.get("conflicts")
    return (
        _has_conflict_pair(conflicts, ("extra", "cuda"), ("extra", "tpu")),
        _has_conflict_pair(conflicts, ("group", "cuda"), ("extra", "tpu")),
    )


def check_accelerator_extra(
    optional: dict[str, object],
    extra_name: str,
    required_prefix: str,
    forbidden_prefixes: tuple[str, ...],
    forbidden_label: str,
) -> list[str]:
    errors: list[str] = []
    raw_deps = optional.get(extra_name)
    deps = [normalize_dep(dep) for dep in raw_deps] if isinstance(raw_deps, list) else []
    if not any(dep.startswith(required_prefix) for dep in deps):
        errors.append(
            f"pyproject.toml [project.optional-dependencies].{extra_name} must declare "
            f"`{required_prefix}`."
        )
    if any(dep.startswith(forbidden_prefixes) for dep in deps):
        errors.append(
            f"pyproject.toml [project.optional-dependencies].{extra_name} must not include "
            f"{forbidden_label} packages."
        )
    return errors


def _extract_top_level_str_assign(path: Path, name: str) -> str | None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == name
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    return node.value.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == name
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            return node.value.value
    return None


def export_locked_packages(
    root: Path,
    *,
    extras: tuple[str, ...] = (),
    groups: tuple[str, ...] = (),
    no_default_groups: bool = True,
) -> tuple[int, set[str], str]:
    cmd = [
        "uv",
        "--no-config",
        "export",
        "--project",
        str(root),
        "--locked",
        "--no-hashes",
        "--no-annotate",
        "--no-header",
    ]
    if no_default_groups:
        cmd.append("--no-default-groups")
    for group in groups:
        cmd.extend(["--group", group])
    for extra in extras:
        cmd.extend(["--extra", extra])
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=False, timeout=30)
    if proc.returncode != 0:
        return proc.returncode, set(), proc.stderr.strip() or proc.stdout.strip()
    packages: set[str] = set()
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "-")):
            continue
        pkg = re.split(r"[=<>!~;@\s\[]", line, maxsplit=1)[0].strip().lower()
        if pkg:
            packages.add(pkg)
    return 0, packages, ""


def check_version_consistency(
    root: Path, version_assignment_files: Iterable[tuple[str, str]] = ()
) -> list[str]:
    errors: list[str] = []
    manifest = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    expected = manifest.get("project", {}).get("version")
    if not isinstance(expected, str) or not expected.strip():
        return ["pyproject.toml is missing a string `[project].version`."]

    citation_path = root / "CITATION.cff"
    if not citation_path.is_file():
        errors.append("CITATION.cff is missing.")
    else:
        citation_version: str | None = None
        for line in citation_path.read_text(encoding="utf-8").splitlines():
            match = re.match(r'^version\s*:\s*["\']?([^"\'#\s]+)["\']?', line)
            if match:
                citation_version = match.group(1)
                break
        if citation_version != expected:
            errors.append(
                f"CITATION.cff version `{citation_version}` does not match "
                f"pyproject.toml version `{expected}`."
            )

    for rel_path, attr_name in version_assignment_files:
        file_path = root / rel_path
        if not file_path.is_file():
            errors.append(f"Expected version file `{rel_path}` is missing.")
            continue
        found = _extract_top_level_str_assign(file_path, attr_name)
        if found != expected:
            errors.append(
                f"`{rel_path}` `{attr_name}` (`{found}`) does not match "
                f"pyproject.toml version `{expected}`."
            )

    return errors


def _extract_string_list(node: ast.AST) -> list[str] | None:
    if not isinstance(node, (ast.List, ast.Tuple)):
        return None
    items: list[str] = []
    for elt in node.elts:
        if not isinstance(elt, ast.Constant) or not isinstance(elt.value, str):
            return None
        items.append(elt.value)
    return items


def _is_type_checking_guard(test: ast.AST) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name):
        return test.value.id == "typing" and test.attr == "TYPE_CHECKING"
    return False


def _type_checking_node_ids(tree: ast.AST) -> set[int]:
    guarded: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _is_type_checking_guard(node.test):
            for child in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                guarded.add(id(child))
    return guarded


def check_init_exports_parity(root: Path, init_path: Path) -> list[str]:
    rel = init_path.relative_to(root).as_posix()
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    dunder_all: list[str] | None = None
    exports_keys: set[str] | None = None

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    dunder_all = _extract_string_list(stmt.value)
                elif (
                    isinstance(target, ast.Name)
                    and target.id == "_EXPORTS"
                    and isinstance(stmt.value, ast.Dict)
                ):
                    exports_keys = {
                        key.value
                        for key in stmt.value.keys
                        if isinstance(key, ast.Constant) and isinstance(key.value, str)
                    }
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "_EXPORTS"
            and isinstance(stmt.value, ast.Dict)
        ):
            exports_keys = {
                key.value
                for key in stmt.value.keys
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            }

    if exports_keys is not None:
        if dunder_all is None:
            return [f"{rel} defines `_EXPORTS` without a literal `__all__` list."]
        all_set = set(dunder_all)
        if exports_keys != all_set:
            missing = sorted(all_set - exports_keys)
            extra = sorted(exports_keys - all_set)
            return [
                f"{rel} `_EXPORTS` keys drifted from `__all__` (missing={missing}, extra={extra})."
            ]
    return []


def iter_source_py_files(root: Path, source_roots: Iterable[str]) -> list[Path]:
    files: list[Path] = []
    for source_root in source_roots:
        base = root / source_root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(root)
            if any(part in EXCLUDED_PARTS or part.endswith(".egg-info") for part in rel.parts):
                continue
            if path.name.startswith("test_") or path.name.endswith("_test.py"):
                continue
            files.append(path)
    return files


def check_file_imports_resolve(
    root: Path, py_path: Path, checked_roots: frozenset[str]
) -> list[str]:
    errors: list[str] = []
    rel = py_path.relative_to(root)
    rel_posix = rel.as_posix()
    package = ".".join(rel.parts[:-1])
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    tc_ids = _type_checking_node_ids(tree)

    for node in ast.walk(tree):
        if id(node) in tc_ids:
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in checked_roots:
                    continue
                try:
                    importlib.import_module(alias.name)
                except Exception as exc:
                    errors.append(
                        f"{rel_posix}:{node.lineno} cannot import `{alias.name}` "
                        f"({type(exc).__name__}: {exc})"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            if node.level:
                if not package:
                    continue
                try:
                    mod_name = importlib.util.resolve_name("." * node.level + mod_name, package)
                except Exception as exc:
                    errors.append(
                        f"{rel_posix}:{node.lineno} invalid relative import "
                        f"({type(exc).__name__}: {exc})"
                    )
                    continue
            if not mod_name or mod_name.split(".")[0] not in checked_roots:
                continue
            try:
                mod = importlib.import_module(mod_name)
            except Exception as exc:
                errors.append(
                    f"{rel_posix}:{node.lineno} cannot import module `{mod_name}` "
                    f"({type(exc).__name__}: {exc})"
                )
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                try:
                    getattr(mod, alias.name)
                except AttributeError:
                    try:
                        importlib.import_module(f"{mod_name}.{alias.name}")
                    except Exception as exc:
                        errors.append(
                            f"{rel_posix}:{node.lineno} missing symbol "
                            f"`{mod_name}.{alias.name}` ({type(exc).__name__}: {exc})"
                        )
                except Exception as exc:
                    errors.append(
                        f"{rel_posix}:{node.lineno} failed resolving "
                        f"`{mod_name}.{alias.name}` ({type(exc).__name__}: {exc})"
                    )
    return errors
