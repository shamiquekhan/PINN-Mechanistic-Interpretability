#!/usr/bin/env python3
"""Report evidence integrity and coverage as two separate verdicts.

This tool exists because "the checksum manifest passed" and "the evidence
collection is complete" are different claims, and conflating them is how a
repository silently converts a coverage gap into a false integrity guarantee.

For each campaign it reports:

  integrity  -- of the files the manifest lists, do any fail to hash-match?
                (a corrupted or edited artifact)
  coverage   -- how many of the manifest's entries are actually present?
                (a missing artifact, e.g. history that was never committed)

It never writes, never regenerates a manifest and never repairs a gap.

Exit status:
  0  every campaign is integrity-clean and the expected-coverage floors hold
  1  integrity failure (a present file does not match its recorded digest)
  2  coverage below the declared floor
  3  a manifest is missing or unreadable

Layers 0-2 are deliberately distinct so a CI job can contract on them
individually instead of collapsing everything into one red X.

Usage:
    python scripts/check_evidence_coverage.py            # default table
    python scripts/check_evidence_coverage.py --json     # machine readable
    python scripts/check_evidence_coverage.py --strict   # coverage floor = 100%
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Campaign:
    name: str
    manifest: str
    # Coverage floor: the number of entries that MUST be present. This is a
    # recorded historical fact, not an aspiration. Raising it requires
    # recovering an artifact; it must never be lowered to make CI green.
    expected_present: int | None = None
    # Number of entries the manifest itself is expected to list. A grounding
    # gate can only confirm that listed entries exist; it cannot see an entry
    # that was deleted from the manifest. This field closes that hole: if the
    # manifest is truncated, total drops below expected_total.
    expected_total: int | None = None
    # Optional sibling manifest.json whose n_files must agree with the list.
    json_manifest: str | None = None
    note: str = ""
    missing: list[str] = field(default_factory=list)
    mismatched: list[str] = field(default_factory=list)
    truncated: bool = False
    present: int = 0
    total: int = 0
    error: str | None = None


CAMPAIGNS = [
    Campaign(
        "R11",
        "runs/r11_causal_alignment/checksums.sha256",
        expected_present=83,
        expected_total=166,
        note="historical collection partially uncommitted; 0 mismatches",
    ),
    Campaign("R12", "runs/r12_fidelity/checksums.sha256",
             expected_present=12, expected_total=12),
    Campaign(
        "R13",
        "runs/r13_physics_fidelity/checksums.sha256",
        expected_present=152,
        expected_total=189,
        note="37 historical logs absent; 0 mismatches",
    ),
    Campaign("R14", "runs/r14_replication/checksums.sha256",
             expected_present=737, expected_total=737,
             json_manifest="runs/r14_replication/manifest.json"),
    Campaign(
        "R15.5.0",
        "runs/r15_submission/identity_controls/checksums.sha256",
        expected_present=5,
        expected_total=5,
    ),
    Campaign("data", "data/checksums.sha256",
             expected_present=33, expected_total=33),
]


def _parse_manifest(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        rows[rel.strip()] = digest
    return rows


def audit(campaign: Campaign) -> Campaign:
    path = ROOT / campaign.manifest
    if not path.exists():
        campaign.error = f"manifest not found: {campaign.manifest}"
        return campaign
    try:
        expected = _parse_manifest(path)
    except (OSError, ValueError) as exc:  # pragma: no cover - defensive
        campaign.error = f"manifest unreadable: {exc}"
        return campaign

    campaign.total = len(expected)
    for rel, digest in sorted(expected.items()):
        target = ROOT / rel
        if not target.exists():
            campaign.missing.append(rel)
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != digest:
            campaign.mismatched.append(rel)
        else:
            campaign.present += 1

    # A truncated manifest lists fewer entries than it should. Every listed
    # entry would still hash-match, so no grounding gate would notice.
    if campaign.expected_total is not None and campaign.total < campaign.expected_total:
        campaign.truncated = True

    if campaign.json_manifest:
        sibling = ROOT / campaign.json_manifest
        if sibling.exists():
            try:
                declared = json.loads(sibling.read_text()).get("n_files")
            except (OSError, ValueError):
                declared = None
            if isinstance(declared, int) and declared != campaign.total:
                campaign.truncated = True
    return campaign


def render(campaigns: list[Campaign]) -> str:
    lines = [
        "",
        "EVIDENCE REPORT -- integrity and coverage are separate verdicts",
        "=" * 78,
        f"{'campaign':10} {'integrity':12} {'coverage':22} {'present':>8}",
        "-" * 78,
    ]
    for c in campaigns:
        if c.error:
            integrity = "UNREADABLE"
            coverage = "-"
        else:
            integrity = "MISMATCH" if c.mismatched else "OK"
            if c.truncated:
                integrity = "TRUNCATED"
            coverage = f"{c.present}/{c.total}"
            if c.expected_present is not None:
                floor = (
                    "at floor"
                    if c.present >= c.expected_present
                    else f"BELOW {c.expected_present}"
                )
                coverage = f"{coverage} ({floor})"
        lines.append(f"{c.name:10} {integrity:12} {coverage:22} {c.present:>8}")
    lines.append("-" * 78)
    lines.append(
        "integrity = listed files hash-match.  coverage = listed files exist."
    )
    lines.append(
        "A missing file is a coverage gap, not a mismatch, and never a pass."
    )
    lines.append(
        "TRUNCATED = the manifest itself lists fewer entries than it should;"
    )
    lines.append(
        "every remaining entry can still hash-match, so it is reported separately."
    )

    for c in campaigns:
        if c.error:
            lines.append(f"  {c.name}: ERROR {c.error}")
        if c.truncated:
            lines.append(
                f"  {c.name}: TRUNCATED manifest -- lists {c.total} entries, "
                f"expected {c.expected_total if c.expected_total is not None else 'n_files'}"
            )
        if c.mismatched:
            lines.append(f"  {c.name}: {len(c.mismatched)} checksum mismatch(es)")
            for rel in c.mismatched[:10]:
                lines.append(f"      MISMATCH {rel}")
        if c.note:
            lines.append(f"  {c.name}: {c.note}")
    lines.append("")
    return "\n".join(lines)


def to_json(campaigns: list[Campaign]) -> str:
    return json.dumps(
        {
            "campaigns": [
                {
                    "name": c.name,
                    "manifest": c.manifest,
                    "total": c.total,
                    "present": c.present,
                    "missing": len(c.missing),
                    "mismatched": len(c.mismatched),
                    "expected_present": c.expected_present,
                    "expected_total": c.expected_total,
                    "truncated": c.truncated,
                    "coverage_ok": (
                        c.expected_present is None or c.present >= c.expected_present
                    ),
                    "integrity_ok": not c.mismatched and not c.truncated,
                    "error": c.error,
                    "note": c.note,
                }
                for c in campaigns
            ]
        },
        indent=2,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="require 100%% coverage (no historical gaps tolerated)",
    )
    args = parser.parse_args(argv)

    campaigns = [audit(Campaign(name=c.name, manifest=c.manifest,
                                expected_present=c.expected_present,
                                expected_total=c.expected_total,
                                json_manifest=c.json_manifest,
                                note=c.note)) for c in CAMPAIGNS]

    if args.json:
        print(to_json(campaigns))
    else:
        print(render(campaigns))

    if any(c.error for c in campaigns):
        return 3
    if any(c.mismatched or c.truncated for c in campaigns):
        return 1
    for c in campaigns:
        if args.strict:
            if c.present != c.total:
                return 2
        elif c.expected_present is not None and c.present < c.expected_present:
            return 2
    return 0


if __name__ == "__main__":
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    raise SystemExit(main())
