#!/usr/bin/env python3
"""Ruff ratchet: fail on *new* lint findings without demanding a clean tree.

The tree is not lint-clean and will not be until the refactor work packages.
A plain ``ruff check --exit-zero`` therefore proves nothing, and a count gate
can be gamed: fixing one error while introducing another leaves the total
unchanged.

This compares the current findings against a recorded baseline **set of
fingerprints** (rule code + repo-relative path + source line, not the line
number, which moves whenever code is reformatted).

  * a finding absent from the baseline is NEW      -> failure
  * a baseline finding that is gone is an improvement -> reported, never a failure
  * the baseline is never extended automatically

Usage:
    python scripts/check_lint_ratchet.py                 # compare
    python scripts/check_lint_ratchet.py --update        # rewrite baseline (review the diff!)
    python scripts/check_lint_ratchet.py --json

Requires the pinned ruff version recorded in the baseline; a different version
can report different findings, so the version is checked before comparing.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "docs" / "lint_baseline.json"
SELECT = "E9,F"


def _ruff_bin() -> list[str]:
    return [sys.executable, "-m", "ruff"]


def _version() -> str:
    out = subprocess.run(_ruff_bin() + ["--version"], capture_output=True, text=True)
    return out.stdout.strip().split()[-1] if out.stdout else "unknown"


def _findings() -> list[dict]:
    out = subprocess.run(
        _ruff_bin() + ["check", ".", "--select", SELECT, "--output-format", "json"],
        cwd=ROOT, capture_output=True, text=True,
    )
    if not out.stdout.strip():
        print(out.stderr, file=sys.stderr)
        raise SystemExit("ruff produced no JSON; is it installed?")
    return json.loads(out.stdout)


def _fingerprint(item: dict) -> str:
    rel = Path(item["filename"]).resolve().relative_to(ROOT).as_posix()
    loc = item["location"]
    return f"{item['code']} {rel} {loc['row']}:{loc['column']}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true",
                        help="rewrite the baseline from the current tree")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    current_version = _version()
    items = _findings()
    current = sorted(_fingerprint(i) for i in items)

    if args.update:
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps(
            {"ruff_version": current_version, "select": SELECT,
             "count": len(current), "findings": current}, indent=2) + "\n")
        print(f"wrote {len(current)} findings to {BASELINE.relative_to(ROOT)}")
        return 0

    if not BASELINE.exists():
        print(f"FAIL no baseline at {BASELINE.relative_to(ROOT)}; "
              f"run with --update and commit the result")
        return 3

    data = json.loads(BASELINE.read_text())
    if data.get("ruff_version") != current_version:
        print(f"FAIL ruff version {current_version} != baseline "
              f"{data.get('ruff_version')}; findings are not comparable")
        return 3

    baseline = set(data["findings"])
    now = set(current)
    new = sorted(now - baseline)
    fixed = sorted(baseline - now)

    if args.json:
        print(json.dumps({"new": new, "fixed": len(fixed),
                          "count": len(now), "baseline": len(baseline),
                          "ruff_version": current_version}, indent=2))
    else:
        print(f"ruff {current_version}  select={SELECT}")
        print(f"  baseline findings : {len(baseline)}")
        print(f"  current findings  : {len(now)}")
        print(f"  newly introduced   : {len(new)}")
        print(f"  removed            : {len(fixed)}")
        for f in new[:25]:
            print(f"    NEW {f}")

    if new:
        print("FAIL new lint findings introduced; the ratchet only moves down")
        return 1
    print("OK no new lint findings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
