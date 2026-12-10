#!/usr/bin/env python3
"""Run ``final_repo_audit.py`` and shape its exit status for non-main branches.

``final_repo_audit.py`` contains a release-time assertion:

    check("Branch = main", branch == "main", ...)

That is the right assertion for a release gate and the wrong one for a pull
request, where the checkout is a detached HEAD or a feature branch by design.
Left alone, the audit fails 1/33 on *every* PR, so the other 32 integrity
checks are invisible — which is how a real failure eventually gets ignored.

This wrapper runs the audit unchanged and decides:

  * all checks pass                                  -> 0
  * the ONLY failing check is ``Branch = main``      -> 0, with a warning
    (and only when ``--allow-branch`` is given, which CI sets on PRs)
  * any other check fails                            -> that failure's status

The audit itself is never modified, weakened or monkey-patched. Its branch
assertion still runs and still reports; this wrapper only decides whether that
particular finding is permitted to gate the caller.

Exit status: 0 clean (or branch-only), 1 a real integrity failure,
             3 the audit produced no recognisable output.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "scripts" / "final_repo_audit.py"

FAIL_RE = re.compile(r"^\s*FAIL\s+(?P<name>.+?)\s*$")
# The audit prints two different summary shapes:
#   PASS (33/33 checks passed)   -> numerator is checks passed
#   FAIL (1/33 checks failed)    -> numerator is checks failed
SUMMARY_RE = re.compile(
    r"OVERALL:\s*(?P<verdict>PASS|FAIL)\s*\((?P<n>\d+)/(?P<total>\d+)"
    r" checks (?P<kind>passed|failed)\)")

PERMITTED = {"Branch = main"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-branch",
        action="store_true",
        help="permit the 'Branch = main' assertion to fail (use on PR checkouts)",
    )
    args = parser.parse_args(argv)

    out = subprocess.run([sys.executable, str(AUDIT)],
                         capture_output=True, text=True, cwd=ROOT)
    text = out.stdout + out.stderr
    print(text, end="" if text.endswith("\n") else "\n")

    summary = SUMMARY_RE.search(text)
    if not summary:
        print("FAIL could not parse the audit summary", file=sys.stderr)
        return 3

    failed = [m.group("name").strip()
              for line in text.splitlines()
              if (m := FAIL_RE.match(line))]

    if summary.group("verdict") == "PASS":
        print(f"OK repository audit clean ({summary.group('n')}/{summary.group('total')})")
        return 0

    unpermitted = [f for f in failed if f not in PERMITTED]
    if args.allow_branch and failed and not unpermitted:
        passed = int(summary.group("total")) - int(summary.group("n"))
        print(f"OK repository audit: {passed}/{summary.group('total')} checks passed; "
              f"the only failure is the release-time 'Branch = main' assertion, "
              f"which is expected on a pull-request checkout")
        return 0

    if unpermitted:
        print(f"FAIL repository audit: {len(unpermitted)} real failure(s):")
        for name in unpermitted:
            print(f"  FAIL {name}")
    else:
        print("FAIL repository audit failed at the branch assertion but "
              "--allow-branch was not given")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
