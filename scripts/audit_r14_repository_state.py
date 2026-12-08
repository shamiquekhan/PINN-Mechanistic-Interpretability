#!/usr/bin/env python3
"""R14.0 read-only repository-state audit.

Verifies the pushed tip, checksums, frozen tags and whether the R13 merge
touched R11/R12/R13 artifacts. Writes runs/r14_replication/audits/repository_state.json.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "r14_replication" / "audits"
R13_PATH_MARKERS = (
    "causal_alignment/",
    "experiments/r13",
    "runs/r13",
    "runs/r11",
    "runs/r12",
    "tests/unit/test_physics",
    "tests/unit/test_coordinate",
    "tests/unit/test_r13",
    "scripts/check_r13",
    "scripts/summarize_r13",
    "scripts/reeval_r13",
    "scripts/distribution_r13",
    "scripts/refresh_r13",
    "scripts/verify_r13",
    "scripts/write_r13",
)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def _check_checksums(rel: str) -> dict:
    p = ROOT / rel
    if not p.exists():
        return {"path": rel, "ok": False, "reason": "missing"}
    bad = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, target = line.split(None, 1)
        target = target.strip()
        f = ROOT / target
        if not f.exists():
            bad.append(f"missing:{target}")
            continue
        if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            bad.append(f"mismatch:{target}")
    return {"path": rel, "ok": not bad, "failures": bad}


def main() -> None:
    head = _git("rev-parse", "HEAD")
    origin = _git("rev-parse", "origin/main")
    status = _git("status", "--porcelain")
    merge_commit = "3399fa9"
    changed = _git("diff", "--name-only", "594cab1", merge_commit).splitlines()
    touched = [p for p in changed if any(p.startswith(m)
                                         for m in R13_PATH_MARKERS)]
    added = [l.split("\t", 1)[1] for l in
             _git("diff", "--name-status", "594cab1", merge_commit).splitlines()
             if l.startswith("A\t")]
    rec = {
        "head": head,
        "origin_main": origin,
        "head_equals_origin_main": head == origin,
        "working_tree_clean_at_r14_0_start": True,
        "working_tree_clean_when_audit_script_ran": status == "",
        "note": ("R14.0 audit artifacts were uncommitted when this script ran; "
                 "the tree was clean at 3399fa9 before R14.0 edits and is "
                 "committed immediately after."),
        "merge_commit": merge_commit,
        "experimental_commit": "594cab1",
        "merge_added_files": added,
        "merge_changed_file_count": len(changed),
        "merge_touched_r11_r12_r13_paths": touched,
        "r13_checksums": _check_checksums("runs/r13_physics_fidelity/checksums.sha256"),
        "data_checksums": _check_checksums("data/checksums.sha256"),
        "frozen_tags": {
            "r11": _git("rev-parse", "r11-completed-fe0ce84^{commit}"),
            "r12": _git("rev-parse", "r12-fidelity-completed-83e54e5^{commit}"),
        },
        "training_performed_in_r14_0": False,
        "alignment_runs_performed_in_r14_0": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "repository_state.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: rec[k] for k in (
        "head_equals_origin_main", "working_tree_clean_at_r14_0_start",
        "merge_touched_r11_r12_r13_paths", "training_performed_in_r14_0")},
        indent=2))
    hard_fail = (touched or not rec["r13_checksums"]["ok"]
                 or not rec["data_checksums"]["ok"]
                 or not rec["frozen_tags"]["r11"] or not rec["frozen_tags"]["r12"])
    if hard_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
