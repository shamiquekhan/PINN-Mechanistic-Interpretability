# R13 evidence availability

**Status:** partial; **not** a complete historical archive.
**Audited:** 2026-12-11 (R15.5.3), baseline `03001f3`.
**Manifest:** `runs/r13_physics_fidelity/checksums.sha256`.

## Result

| Measure | Value |
| --- | ---: |
| Entries in the frozen R13 manifest | 189 |
| Present and hash-verified | 152 |
| Missing | 37 |
| Hash mismatches | 0 |
| Structured result files present | yes |
| Coverage verdict | `coverage_ok: true` for the declared 152-file scope |
| Integrity verdict | `integrity_ok: true` |

The correct release statement is:

> R13 evidence is **152/189**: 37 historical per-run `.log` files are absent,
> and **0** present files mismatch their frozen SHA-256. The structured
> results, metrics, manifests, summaries and reconciliation artifacts are
> present. R13 is not a complete log archive.

## What is missing

All 37 absent entries are `.log` files:

| Directory | Missing logs |
| --- | ---: |
| `runs/r13_physics_fidelity/objectives/physics_das/` | 17 |
| `runs/r13_physics_fidelity/objectives/distribution_das/` | 11 |
| `runs/r13_physics_fidelity/objectives/derivative_das/` | 6 |
| `runs/r13_physics_fidelity/objectives/physics_das/{allen_cahn,burgers,poisson}_replication/` | 1 each (3 total) |

No JSON result, manifest, summary, table or reconciliation file is missing.
The gap is a historical logging/ignore-pattern issue, not a missing-result
issue.

## What this establishes and does not establish

**Establishes:**

- Every one of the 152 present files matches the frozen manifest.
- The missing set is fully enumerated and limited to logs.
- The R13 result artifacts used by the manuscript are present and
  hash-verified.

**Does not establish:**

- That `sha256sum -c runs/r13_physics_fidelity/checksums.sha256` passes from a
  clean clone. It reports 37 missing files.
- That the 37 logs can be recovered bit-for-bit, or that any unmanifested
  artifact exists.
- That R13 is complete. Do not describe it as 189/189 or as fully archived.

## Reproduction

```bash
python scripts/check_evidence_coverage.py --json
```

Expected R13 block:

```json
{
  "name": "R13",
  "total": 189,
  "present": 152,
  "missing": 37,
  "mismatched": 0,
  "coverage_ok": true,
  "integrity_ok": true
}
```

A direct count without the project tool:

```bash
python - <<'PY'
from pathlib import Path
import hashlib
root = Path(".")
missing = mismatched = present = 0
for line in Path("runs/r13_physics_fidelity/checksums.sha256").read_text().splitlines():
    digest, path = line.split(None, 1)
    path = path.strip()
    target = root / path
    if not target.exists():
        missing += 1
        continue
    present += 1
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        mismatched += 1
print(f"present={present} missing={missing} mismatched={mismatched}")
PY
# present=152 missing=37 mismatched=0
```

## Treatment

R15.5.3 records the gap; it does not recover, regenerate or fabricate logs, and
it does not rewrite the manifest to remove missing entries. Recovery would be a
separate provenance task with its own hash verification. The frozen manifest
and the present R13 artifacts were not modified.

See [`r15_5_submission_plan.md`](r15_5_submission_plan.md) for the R15.5
release sequence and [`r15_5_3_provenance_audit.md`](r15_5_3_provenance_audit.md)
for the wider licence/provenance audit.
