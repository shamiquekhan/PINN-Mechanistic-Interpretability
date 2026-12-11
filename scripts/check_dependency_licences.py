#!/usr/bin/env python3
"""Compare or record runtime dependency provenance for the R15 package.

Default (``--check``) compares installed package versions with
``publication/dependency_versions.csv``.  Nothing is written.  ``--write``
requires an explicit candidate output and refuses to overwrite the recorded
release file.  This is a provenance check, not a legal opinion.
"""
from __future__ import annotations

import argparse
import csv
import io
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from audit_io import ProtectedPathError, write_text

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "publication" / "dependency_versions.csv"

PACKAGES = [
    ("torch", "BSD-3-Clause", "PINN training, autograd, interventions"),
    ("numpy", "BSD-3-Clause", "numerical arrays and reference caching"),
    ("scipy", "BSD-3-Clause", "scientific utilities"),
    ("matplotlib", "PSF-based (BSD-compatible)", "figures"),
    ("pandas", "BSD-3-Clause", "result tables and CSV handling"),
    ("pytest", "MIT", "test suite"),
    ("PyYAML", "MIT", "configuration files"),
    ("pydantic", "MIT", "configuration schema validation"),
    ("scikit-learn", "BSD-3-Clause", "calibration and baseline metrics"),
]


def _rows() -> tuple[list[list[str]], list[str]]:
    rows = [["package", "version", "licence", "role"]]
    rows.append(["python", platform.python_version(), "PSF-2.0", "runtime"])
    failures = []
    for name, licence, role in PACKAGES:
        try:
            rows.append([name, version(name), licence, role])
        except PackageNotFoundError:
            failures.append(name)
    return rows, failures


def _read_recorded() -> list[list[str]] | None:
    if not OUT.exists():
        return None
    with OUT.open(newline="") as handle:
        return list(csv.reader(handle))


def _recorded_versions(rows: list[list[str]]) -> dict[str, str]:
    return {row[0]: row[1] for row in rows[1:] if len(row) >= 2}


def check() -> int:
    installed, failures = _rows()
    recorded = _read_recorded()
    if recorded is None:
        print(f"FAIL missing recorded dependency versions: {OUT}")
        return 1
    expected = _recorded_versions(recorded)
    actual = _recorded_versions(installed)
    mismatched = sorted(
        name for name in set(expected) | set(actual)
        if expected.get(name) != actual.get(name))
    if failures or mismatched:
        for name in failures:
            print(f"MISSING PACKAGE {name}")
        for name in mismatched:
            print(f"MISMATCH {name}: recorded={expected.get(name)} "
                  f"installed={actual.get(name)}")
        print("FAIL dependency versions differ from the recorded release")
        return 1
    print(f"OK dependency versions: {len(expected)} recorded entries match")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="compare installed and recorded versions (default)")
    mode.add_argument("--write", action="store_true",
                      help="write a candidate dependency record")
    parser.add_argument("--output", help="candidate CSV output path")
    parser.add_argument("--force", action="store_true",
                        help="allow overwriting an existing non-protected output")
    args = parser.parse_args(argv)

    if not args.write and args.output:
        parser.error("--output requires --write")
    if args.write:
        if not args.output:
            parser.error("--write requires --output")
        rows, failures = _rows()
        buffer = io.StringIO()
        csv.writer(buffer).writerows(rows)
        try:
            path = write_text(ROOT, args.output, buffer.getvalue(), force=args.force)
        except (ProtectedPathError, FileExistsError) as exc:
            print(f"ERROR {exc}", file=sys.stderr)
            return 2
        print(f"wrote {len(rows) - 1} dependency rows to {path}")
        if failures:
            print(f"FAIL missing dependencies: {', '.join(failures)}")
            return 1
        return 0

    return check()


if __name__ == "__main__":
    raise SystemExit(main())
