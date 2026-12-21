"""Compare full-product ty diagnostics with the actual PR target revision."""

import argparse
import io
import json
import os
import site
import subprocess
import sys
import tarfile
import tomllib
from collections import Counter
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypedDict
from urllib.parse import unquote, urlsplit

_SYNC_ENV_OVERRIDES = frozenset(
    {
        "UV_ALL_EXTRAS",
        "UV_ALL_GROUPS",
        "UV_DEFAULT_GROUPS",
        "UV_EXTRA",
        "UV_FROZEN",
        "UV_GROUP",
        "UV_INEXACT",
        "UV_LOCKED",
        "UV_NO_DEFAULT_GROUPS",
        "UV_NO_DEV",
        "UV_NO_EDITABLE",
        "UV_NO_GROUP",
        "UV_NO_INSTALL_LOCAL",
        "UV_NO_INSTALL_PACKAGE",
        "UV_NO_INSTALL_PROJECT",
        "UV_NO_INSTALL_WORKSPACE",
        "UV_NO_SYNC",
        "UV_ONLY_DEV",
        "UV_ONLY_GROUP",
        "VIRTUAL_ENV",
    }
)


class Diagnostic(TypedDict):
    path: str
    line: int
    column: int
    name: str
    description: str
    severity: str
    baselined: bool


def check(root: Path, interpreter: Path) -> list[Diagnostic]:
    command = [
        sys.executable,
        "-m",
        "ty",
        "check",
        "--config-file",
        "ty.toml",
        "--python",
        str(interpreter),
        "--output-format=sarif",
    ]
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
    print(result.stderr, file=sys.stderr, end="")
    if result.returncode not in (0, 1):
        raise RuntimeError(f"ty failed with exit code {result.returncode}")
    (run,) = json.loads(result.stdout)["runs"]
    diagnostics: list[Diagnostic] = []
    for error in run["results"]:
        location = error["locations"][0]["physicalLocation"]
        uri = urlsplit(location["artifactLocation"]["uri"])
        if uri.scheme != "file":
            raise ValueError(f"Expected a file URI in ty output: {uri.geturl()}")
        path = Path(unquote(uri.path)).relative_to(root)
        region = location["region"]
        description = (
            error["message"]["text"]
            .replace(str(interpreter.parent.parent), "<python-environment>")
            .replace(str(root), "<repository>")
        )
        diagnostics.append(
            Diagnostic(
                path=path.as_posix(),
                line=region["startLine"],
                column=region["startColumn"],
                name=error["ruleId"],
                description=description,
                severity=error["level"],
                baselined=False,
            )
        )
    if result.returncode == 1 and not diagnostics:
        raise RuntimeError("ty failed without reporting diagnostics")
    return diagnostics


def _uv_sync_env(env_dir: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in _SYNC_ENV_OVERRIDES}
    env["UV_PROJECT_ENVIRONMENT"] = str(env_dir)
    return env


def _uv_sync_command(target: Path, manifest: dict[str, Any], *, check_only: bool) -> list[str]:
    command = [
        "uv",
        "sync",
        "--quiet",
        "--project",
        str(target),
        "--python",
        sys.executable,
        "--no-install-project",
    ]
    if check_only:
        command.extend(["--check", "--locked", "--offline"])
    elif (target / "uv.lock").is_file():
        command.append("--locked")
    if "dependency-groups" in manifest and "dev" in manifest["dependency-groups"]:
        command.extend(["--no-default-groups", "--group", "dev"])
    elif (
        "project" in manifest
        and "optional-dependencies" in manifest["project"]
        and "dev" in manifest["project"]["optional-dependencies"]
    ):
        command.extend(["--extra", "dev"])
    return command


def _can_reuse_current_interpreter(root: Path, target: Path) -> bool:
    if Path(sys.prefix).resolve() == Path(sys.base_prefix).resolve():
        return False
    pyvenv_cfg = Path(sys.prefix) / "pyvenv.cfg"
    if not pyvenv_cfg.is_file():
        return False
    for line in pyvenv_cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
        key, sep, value = line.partition("=")
        if (
            sep
            and key.strip().lower() == "include-system-site-packages"
            and value.strip().lower() == "true"
        ):
            return False
    lock_root = root / "uv.lock"
    lock_target = target / "uv.lock"
    if not (lock_root.is_file() and lock_target.is_file()):
        return False
    if lock_root.read_bytes() != lock_target.read_bytes():
        return False
    if (root / "pyproject.toml").read_bytes() != (target / "pyproject.toml").read_bytes():
        return False
    manifest = tomllib.loads((target / "pyproject.toml").read_text(encoding="utf-8"))
    project = manifest["project"] if "project" in manifest else {}
    project_name = project["name"] if isinstance(project, dict) and "name" in project else None
    if not isinstance(project_name, str) or not project_name:
        return False
    # Only reuse sys.executable when the project itself is not installed into
    # site-packages (e.g. via editable `.pth`), so `ty` resolves `target`'s files.
    try:
        distribution(project_name)
        return False
    except PackageNotFoundError:
        pass
    resolved_root = str(root.resolve())
    for site_dir in map(Path, site.getsitepackages()):
        if not site_dir.is_dir():
            continue
        for pth in site_dir.glob("*.pth"):
            if resolved_root in pth.read_text(encoding="utf-8", errors="ignore"):
                return False
    # Verify the active venv's installed distributions (versions, origins, and
    # VCS commit IDs, with no editable/local overrides) exactly match uv.lock.
    try:
        result = subprocess.run(
            _uv_sync_command(target, manifest, check_only=True),
            cwd=target,
            env=_uv_sync_env(Path(sys.prefix)),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    return result.returncode == 0


def target_interpreter(root: Path, target: Path) -> Path:
    if _can_reuse_current_interpreter(root, target):
        print("Target dependencies: reusing current interpreter (matching lockfile)", flush=True)
        return Path(sys.executable)
    manifest = tomllib.loads((target / "pyproject.toml").read_text(encoding="utf-8"))
    command = _uv_sync_command(target, manifest, check_only=False)
    if (target / "uv.lock").is_file():
        print("Target dependencies: using the target revision's uv.lock", flush=True)
    else:
        print("Target has no uv.lock; resolving its dependency declarations", flush=True)
    subprocess.run(
        command,
        cwd=target,
        env=_uv_sync_env(target / ".venv"),
        check=True,
    )
    return target / ".venv" / "bin" / "python"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main", help="PR target revision")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    base = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{args.base}^{{commit}}"],
        cwd=root,
        text=True,
    ).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    print(f"ty {version('ty')} | target={base} | head={head}")
    with TemporaryDirectory(prefix="ty-pr-") as directory:
        target = Path(directory) / "target"
        target.mkdir()
        archive = subprocess.check_output(["git", "archive", base], cwd=root)
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(target, filter="data")
        # Keep the checker/config fixed while loading each revision's dependencies.
        (target / "ty.toml").write_bytes((root / "ty.toml").read_bytes())
        previous = check(target, target_interpreter(root, target))
        current = check(root, Path(sys.executable))
    renamed = subprocess.check_output(
        ["git", "diff", "--name-status", "-z", "--find-renames", "--diff-filter=R", base, head],
        cwd=root,
        text=True,
    ).split("\0")[:-1]
    paths = dict(zip(renamed[1::3], renamed[2::3], strict=True))
    for error in previous:
        if error["path"] in paths:
            error["path"] = paths[error["path"]]
    # Count identical diagnostics: line movement is harmless, additional copies are new.
    remaining = Counter(
        (error["path"], error["name"], error["description"], error["severity"])
        for error in previous
    )
    for error in current:
        key = (error["path"], error["name"], error["description"], error["severity"])
        if remaining[key] > 0:
            error["baselined"] = True
            remaining[key] -= 1
    new = [error for error in current if not error["baselined"] and error["severity"] == "error"]
    for error in current:
        label = "EXISTING" if error["baselined"] else "NEW"
        print(
            f"{label} {error['path']}:{error['line']}:{error['column']} "
            f"[{error['name']}] {error['description']}"
        )
    print(f"Diagnostics: target={len(previous)}, current={len(current)}, new={len(new)}")
    print(f"New diagnostics gate: {'FAIL' if new else 'PASS'}")
    print(f"Full type check: {'FAIL' if current else 'PASS'}")
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
