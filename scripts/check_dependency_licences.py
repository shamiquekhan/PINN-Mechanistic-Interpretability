#!/usr/bin/env python3
"""Record the runtime dependency versions used for the R15 package.

This is a provenance check, not a legal opinion.  The licence labels are the
declared licences of the installed distributions (or their well-known
SPDX-equivalent names where the metadata is verbose).
"""
from __future__ import annotations

import csv
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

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
]


def main():
    rows = [["package", "version", "licence", "role"]]
    rows.append(["python", platform.python_version(), "PSF-2.0", "runtime"])
    failures = []
    for name, licence, role in PACKAGES:
        try:
            rows.append([name, version(name), licence, role])
        except PackageNotFoundError:
            failures.append(name)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    if failures:
        print(f"FAIL missing dependencies: {', '.join(failures)}")
        return 1
    print(f"OK  wrote {len(rows) - 1} dependency rows to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
