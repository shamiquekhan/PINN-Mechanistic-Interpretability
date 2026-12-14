# Submission environment specification

> **Status: PROVISIONAL / UNVALIDATED for the submission.** This document specifies the intended
> environment; it does **not** claim a verified lockfile for the submission. The existing
> `requirements.lock` pins the historical **v3 campaign** environment (Python 3.13.9, CUDA 12.4,
> `torch==2.6.0+cu124`) and has not been re-validated for this branch.

---

## 1. Declared dependencies (from `pyproject.toml` / `requirements.txt`)

| Package | Constraint | Import frequency (top-level source) |
|---|---|---|
| torch | `>=2.2` | high (core) |
| numpy | `>=1.26` | high |
| scipy | `>=1.10` | moderate |
| scikit-learn | `>=1.4` | moderate |
| matplotlib | `>=3.8` | figures |
| pyyaml | `>=6.0` | config |
| pydantic | `>=2.6` | config |
| pytest | `>=8.0` | tests (dev) |

Python: `>=3.10` (declared). Historical lock used 3.13.9.

## 2. Profiles

### CPU profile (recommended for P0–P3 where possible)
- Python ≥3.10; `torch` CPU wheel; numpy/scipy/scikit-learn/matplotlib/pyyaml/pydantic.
- Intended for: artifact inspection (P0), hash verification (P1), table re-derivation from stored
  JSON (P2), and selected analyses that do not require GPU training (P3 subset).
- **Caveat:** many analysis scripts import `torch`; a torch-free environment caused the historical
  G2 failure (29 collection errors). Install a CPU torch wheel before running the suite.

### GPU profile (only where genuinely required)
- CUDA 12.4 / driver compatible with the pinned torch; the historical lock targets
  `torch==2.6.0+cu124`.
- Only for operations that actually need GPU execution. **GPU compatibility is not claimed for
  every configuration without testing.**

## 3. Hardware assumptions

- CPU architecture: x86_64 Linux (historical reference). Other platforms unverified.
- RAM/GPU/disk: **not measured** for this branch — do not quote runtime or memory figures that were
  not recorded.

## 4. How a validated lock would be produced (not done here)

1. Create a clean venv with the supported Python.
2. Install declared deps; record resolved versions.
3. Run safe import checks and a small unit test subset.
4. Freeze into a submission lockfile.
5. Re-install in a second clean venv and confirm.

Until steps 1–5 are executed, this specification is **UNVALIDATED**. See
`SRA2_DEPENDENCY_AUDIT.md`.

## 5. Known historical fact (must be disclosed honestly)

At the frozen candidate `5ee2390`, the G2 validation environment lacked PyTorch: **29 pytest
collection errors, 0 tests executed**. No CI run is recorded for that commit. This document does not
convert that into a pass.