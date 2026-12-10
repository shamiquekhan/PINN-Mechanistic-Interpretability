#!/usr/bin/env python3
"""Read-only integrity gate for the R15.5.0 identity-control evidence.

The gate does not re-run any control and does not modify any artifact.  It
checks the committed summary for full 108-record coverage, unique run IDs,
the pre-registered tolerance, exact hook identities, finite outputs, and
SHA-256 agreement between every checkpoint/aligner and the frozen R11/R14
checksum manifests.  Missing files, duplicate runs, hash mismatches and
non-finite records are reported and make the gate fail.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "runs" / "r15_submission" / "identity_controls"
SUMMARY = EVIDENCE / "summary.json"
R11_MANIFEST = ROOT / "runs" / "r11_causal_alignment" / "checksums.sha256"
R14_MANIFEST = ROOT / "runs" / "r14_replication" / "checksums.sha256"

FAMILIES = ("burgers", "poisson", "allen_cahn")
SEEDS = (7, 11, 22, 33, 42, 123)
MODES = ("standard_raw", "pde_norm")
INITS = (0, 1, 2)
LAYER = 1
VALUE_TOL = 1e-5
MAX_ABS_TOL = 1e-4
N_EXPECTED = len(FAMILIES) * len(SEEDS) * len(MODES) * len(INITS)
N_CHECKPOINTS = len(FAMILIES) * len(SEEDS)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_manifest(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        entries[rel.strip()] = digest
    return entries


def expected_keys() -> set[tuple[str, int, str, int]]:
    return {
        (family, seed, mode, init)
        for family in FAMILIES
        for seed in SEEDS
        for mode in MODES
        for init in INITS
    }


def _number(value, label: str, errors: list[str]) -> float | None:
    if not isinstance(value, (int, float)):
        errors.append(f"{label}: not numeric ({value!r})")
        return None
    return float(value)


def validate_summary(summary: dict) -> list[str]:
    errors: list[str] = []
    if summary.get("stage") != "r15_identity_controls":
        errors.append(f"wrong stage: {summary.get('stage')!r}")
    if summary.get("baseline_commit") != "689ca28":
        errors.append(
            f"wrong baseline commit: {summary.get('baseline_commit')!r}"
        )
    for key in ("n_expected", "n_evaluated", "n_pass"):
        if summary.get(key) != N_EXPECTED:
            errors.append(f"{key}={summary.get(key)!r}, expected {N_EXPECTED}")
    for key in ("n_fail", "n_error"):
        if summary.get(key) != 0:
            errors.append(f"{key}={summary.get(key)!r}, expected 0")
    expected_tol = {"mean_scaled": VALUE_TOL, "max_abs": MAX_ABS_TOL}
    if summary.get("tolerance") != expected_tol:
        errors.append(
            f"tolerance={summary.get('tolerance')!r}, expected {expected_tol!r}"
        )
    return errors


def validate_record_files(
    record: dict,
    *,
    root: Path = ROOT,
    r11_manifest: dict[str, str] | None = None,
    r14_manifest: dict[str, str] | None = None,
) -> list[str]:
    """Check one record's paths, file hashes and manifest cross-references."""
    errors: list[str] = []
    label = (
        f"{record.get('family')}/seed{record.get('seed')}/"
        f"{record.get('mode')}/init{record.get('init')}"
    )
    for kind, rel_key, hash_key in (
        ("checkpoint", "checkpoint", "checkpoint_sha256"),
        ("aligner", "aligner", "aligner_sha256"),
    ):
        rel = record.get(rel_key)
        digest = record.get(hash_key)
        if not isinstance(rel, str) or not rel:
            errors.append(f"{label}: missing {kind} path")
            continue
        path = root / rel
        if not path.is_file():
            errors.append(f"{label}: missing {kind} file {rel}")
            continue
        actual = _sha256(path)
        if actual != digest:
            errors.append(
                f"{label}: {kind} hash mismatch for {rel} "
                f"(record {digest!r}, file {actual})"
            )
        manifest = r11_manifest if rel.startswith("runs/r11") else r14_manifest
        if manifest is None:
            continue
        expected = manifest.get(rel)
        if expected is None:
            errors.append(f"{label}: {kind} not in frozen manifest: {rel}")
        elif expected != actual:
            errors.append(
                f"{label}: {kind} manifest mismatch for {rel} "
                f"(manifest {expected}, file {actual})"
            )
    return errors


def validate_records(
    records: list[dict],
    *,
    check_files: bool = True,
    root: Path = ROOT,
    r11_manifest: dict[str, str] | None = None,
    r14_manifest: dict[str, str] | None = None,
) -> list[str]:
    errors: list[str] = []
    keys: list[tuple[str, int, str, int]] = []
    checkpoint_hashes: set[str] = set()
    aligner_hashes: set[str] = set()

    for index, record in enumerate(records):
        key = (
            record.get("family"), record.get("seed"),
            record.get("mode"), record.get("init"),
        )
        keys.append(key)
        label = f"record[{index}] {key}"
        if record.get("status") != "pass":
            errors.append(f"{label}: status={record.get('status')!r}")
        for flag in (
            "coordinate_hash_match", "frozen_pinn", "checkpoint_unchanged",
            "finite", "integrity",
        ):
            if record.get(flag) is not True:
                errors.append(f"{label}: {flag}={record.get(flag)!r}")
        if record.get("layer") != LAYER:
            errors.append(f"{label}: layer={record.get('layer')!r}")
        if record.get("n_test") != 96:
            errors.append(f"{label}: n_test={record.get('n_test')!r}")
        if record.get("source_path") != "coupled":
            errors.append(
                f"{label}: source_path={record.get('source_path')!r}"
            )

        for control in ("no_swap", "full_donor"):
            stats = record.get(control)
            if not isinstance(stats, dict):
                errors.append(f"{label}: missing {control}")
                continue
            mean = _number(stats.get("mean_scaled"), f"{label} {control} mean",
                           errors)
            maximum = _number(stats.get("max_abs"), f"{label} {control} max",
                              errors)
            if mean is not None and mean != 0.0:
                errors.append(f"{label}: {control} mean is not exactly 0")
            if maximum is not None and maximum != 0.0:
                errors.append(f"{label}: {control} max is not exactly 0")
            if stats.get("pass") is not True:
                errors.append(f"{label}: {control} did not pass")

        das = record.get("das_no_swap")
        if not isinstance(das, dict):
            errors.append(f"{label}: missing das_no_swap")
        else:
            mean = _number(das.get("mean_scaled"), f"{label} das mean", errors)
            maximum = _number(das.get("max_abs"), f"{label} das max", errors)
            if mean is not None and mean > VALUE_TOL:
                errors.append(f"{label}: das mean {mean} > {VALUE_TOL}")
            if maximum is not None and maximum > MAX_ABS_TOL:
                errors.append(f"{label}: das max {maximum} > {MAX_ABS_TOL}")
            if das.get("pass") is not True:
                errors.append(f"{label}: das_no_swap did not pass")

        checkpoint_hash = record.get("checkpoint_sha256")
        aligner_hash = record.get("aligner_sha256")
        if isinstance(checkpoint_hash, str):
            checkpoint_hashes.add(checkpoint_hash)
        if isinstance(aligner_hash, str):
            aligner_hashes.add(aligner_hash)

        if check_files:
            errors.extend(validate_record_files(
                record, root=root, r11_manifest=r11_manifest,
                r14_manifest=r14_manifest,
            ))

    if len(records) != N_EXPECTED:
        errors.append(f"{len(records)} records, expected {N_EXPECTED}")
    if len(set(keys)) != len(keys):
        errors.append("duplicate run IDs in summary records")
    missing = expected_keys() - set(keys)
    extra = set(keys) - expected_keys()
    if missing:
        errors.append(
            f"missing run IDs: {sorted(missing)[:5]}"
            f"{' ...' if len(missing) > 5 else ''}"
        )
    if extra:
        errors.append(
            f"unexpected run IDs: {sorted(extra)[:5]}"
            f"{' ...' if len(extra) > 5 else ''}"
        )
    if len(checkpoint_hashes) != N_CHECKPOINTS:
        errors.append(
            f"{len(checkpoint_hashes)} unique checkpoint hashes, "
            f"expected {N_CHECKPOINTS}"
        )
    if len(aligner_hashes) != N_EXPECTED:
        errors.append(
            f"{len(aligner_hashes)} unique aligner hashes, "
            f"expected {N_EXPECTED}"
        )
    return errors


def validate_checksums(
    root: Path = ROOT, evidence: Path = EVIDENCE
) -> list[str]:
    path = evidence / "checksums.sha256"
    if not path.is_file():
        return [f"missing evidence checksum manifest: {path}"]
    errors: list[str] = []
    n_entries = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        n_entries += 1
        digest, rel = line.split(None, 1)
        rel = rel.strip()
        target = root / rel
        if not target.is_file():
            errors.append(f"checksum target missing: {rel}")
        elif _sha256(target) != digest:
            errors.append(f"checksum mismatch: {rel}")
    if n_entries != 5:
        errors.append(f"{n_entries} evidence checksums, expected 5")
    return errors


def main() -> int:
    if not SUMMARY.is_file():
        print(f"FAIL  missing summary: {SUMMARY}")
        return 1
    summary = json.loads(SUMMARY.read_text())
    errors = validate_summary(summary)
    if not R11_MANIFEST.is_file():
        errors.append(f"missing R11 manifest: {R11_MANIFEST}")
        r11_manifest = None
    else:
        r11_manifest = _read_manifest(R11_MANIFEST)
    if not R14_MANIFEST.is_file():
        errors.append(f"missing R14 manifest: {R14_MANIFEST}")
        r14_manifest = None
    else:
        r14_manifest = _read_manifest(R14_MANIFEST)
    errors.extend(validate_records(
        summary.get("records", []),
        r11_manifest=r11_manifest,
        r14_manifest=r14_manifest,
    ))
    errors.extend(validate_checksums())

    if errors:
        for error in errors:
            print(f"FAIL  {error}")
        print(f"\n{len(errors)} R15.5.0 integrity failure(s)")
        return 1
    print(
        f"OK  {N_EXPECTED} R15.5.0 identity controls grounded; "
        f"{N_CHECKPOINTS} checkpoints and {N_EXPECTED} aligners match "
        "the frozen manifests"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
