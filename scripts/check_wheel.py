#!/usr/bin/env python3
"""Build the wheel and verify its package surface.

The check is deliberately install-based, not just file-list based:

* build a wheel from a temporary copy of the source packages;
* require every top-level package in the repository to be present;
* reject evidence, tests, caches and generated output in the wheel;
* install the wheel into a temporary target and import every package from
  outside the repository, proving the installed artifact is self-contained.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
FORBIDDEN_PREFIXES = (
    "runs/",
    "data/",
    "tests/",
    "paper/",
    "publication/",
    "docs/",
    "scripts/",
    "configs/",
    "figures/generated/",
)
FORBIDDEN_SUFFIXES = (".pyc", ".pyo", ".DS_Store")


def fail(message: str) -> None:
    print(f"FAIL {message}")
    raise SystemExit(1)


def expected_packages() -> list[str]:
    packages = sorted(
        path.name
        for path in ROOT.iterdir()
        if path.is_dir() and (path / "__init__.py").exists()
    )
    if not packages:
        fail("no top-level packages found")
    return packages


def build_wheel(source: pathlib.Path, outdir: pathlib.Path) -> pathlib.Path:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            str(source),
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(outdir),
        ],
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        print(result.stdout[-3000:])
        print(result.stderr[-3000:])
        fail("wheel build failed")
    wheels = sorted(outdir.glob("*.whl"))
    if len(wheels) != 1:
        fail(f"expected one wheel, found {len(wheels)}")
    return wheels[0]


def inspect_wheel(wheel: pathlib.Path, packages: list[str]) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()

    top_level = {name.split("/", 1)[0] for name in names if "/" in name}
    missing = [package for package in packages if package not in top_level]
    if missing:
        fail(f"wheel is missing packages: {missing}")

    forbidden = [
        name
        for name in names
        if name.startswith(FORBIDDEN_PREFIXES) or name.endswith(FORBIDDEN_SUFFIXES)
    ]
    if forbidden:
        fail(f"wheel contains forbidden files: {forbidden[:10]}")

    if any("__pycache__" in name for name in names):
        fail("wheel contains __pycache__ entries")

    print(f"wheel: {wheel.name} ({len(names)} files)")
    print(f"packages: {', '.join(packages)}")


def verify_install(wheel: pathlib.Path, install: pathlib.Path, packages: list[str], cwd: pathlib.Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--target",
            str(install),
            str(wheel),
        ],
        text=True,
        capture_output=True,
        cwd=cwd,
    )
    if result.returncode != 0:
        print(result.stdout[-3000:])
        print(result.stderr[-3000:])
        fail("wheel install failed")

    code = """
import importlib
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve()
paths = {}
for name in sys.argv[2:]:
    module = importlib.import_module(name)
    path = pathlib.Path(module.__file__).resolve()
    if root not in path.parents:
        raise SystemExit(f"{name} imported from {path}, not {root}")
    paths[name] = str(path)
print(json.dumps(paths, indent=2))
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(install)
    result = subprocess.run(
        [sys.executable, "-c", code, str(install), *packages],
        text=True,
        capture_output=True,
        cwd=cwd,
        env=env,
    )
    if result.returncode != 0:
        print(result.stdout[-3000:])
        print(result.stderr[-3000:])
        fail("installed imports failed")
    print(result.stdout.strip())
    print(f"installed imports: {len(packages)}/{len(packages)} from wheel")


def main() -> int:
    packages = expected_packages()
    with tempfile.TemporaryDirectory(prefix="pinn-wheel-") as tmp:
        temp = pathlib.Path(tmp)
        source = temp / "source"
        source.mkdir()
        for name in packages:
            shutil.copytree(
                ROOT / name,
                source / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "generated"),
            )
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copy2(ROOT / name, source / name)

        wheel = build_wheel(source, temp / "dist")
        inspect_wheel(wheel, packages)
        verify_install(wheel, temp / "install", packages, cwd=temp)

    print("\nWheel integrity: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
