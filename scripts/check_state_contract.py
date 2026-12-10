#!/usr/bin/env python3
"""Assert the recorded repository-state contract, including its known gap.

``audit_r14_repository_state.py`` exits 1 on this branch because 37 R13 logs
were never committed. That exit status is a correct report, not a defect, and
must not be forced to zero. But "exit 1 is expected" is a weak contract: it
would also accept a genuine checksum mismatch, a rewritten manifest, or a
spurious training run.

This wrapper runs the audit and asserts the *shape* of the failure:

  * R13 reports exactly 37 failures, every one prefixed ``missing:``
    (a coverage gap, never ``mismatch:``)
  * data checksums are clean
  * no training and no alignment ran during the audit
  * the merge touched no R11/R12/R13 path

Any deviation is a real regression and fails.

Exit status: 0 contract holds, 1 regression, 3 audit did not produce JSON.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "scripts" / "audit_r14_repository_state.py"

EXPECTED_R13_MISSING = 37


def main() -> int:
    out = subprocess.run([sys.executable, str(AUDIT)],
                         capture_output=True, text=True, cwd=ROOT)
    if not out.stdout.strip():
        print("FAIL audit produced no JSON", file=sys.stderr)
        print(out.stderr[-2000:], file=sys.stderr)
        return 3
    try:
        state = json.loads(out.stdout)
    except json.JSONDecodeError as exc:
        print(f"FAIL audit output is not JSON: {exc}", file=sys.stderr)
        return 3

    r13 = state.get("r13_checksums", {})
    failures = r13.get("failures", [])
    missing = [f for f in failures if f.startswith("missing:")]
    mismatched = [f for f in failures if not f.startswith("missing:")]

    checks: list[tuple[str, bool, str]] = [
        ("audit exit status is 1 (gap present, as recorded)",
         out.returncode == 1, f"exit={out.returncode}"),
        ("R13 failure count == 37", len(failures) == EXPECTED_R13_MISSING,
         f"count={len(failures)}"),
        ("every R13 failure is a missing file",
         len(missing) == len(failures),
         f"{len(mismatched)} non-missing failure(s)"),
        ("R13 reports no checksum mismatch",
         not any("mismatch" in f for f in failures),
         f"{len(mismatched)} suspicious"),
        ("data checksums clean", state.get("data_checksums", {}).get("ok") is True,
         str(state.get("data_checksums", {}).get("ok"))),
        ("no training performed in audit",
         state.get("training_performed_in_r14_0") is False, ""),
        ("no alignment performed in audit",
         state.get("alignment_runs_performed_in_r14_0") is False, ""),
        ("merge touched no R11/R12/R13 path",
         state.get("merge_touched_r11_r12_r13_paths") == [], ""),
    ]

    width = max(len(n) for n, _, _ in checks)
    ok = True
    for name, passed, detail in checks:
        mark = "PASS" if passed else "FAIL"
        extra = f"  ({detail})" if detail else ""
        print(f"  {mark}  {name.ljust(width)}{extra}")
        ok = ok and passed

    if not ok:
        print("FAIL repository-state contract violated")
        return 1
    print(f"OK repository-state contract holds "
          f"({EXPECTED_R13_MISSING} known missing R13 logs, 0 mismatches)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
