# R15.5.0 per-checkpoint causal identity controls

**Status:** complete; verified for the WP1 evidence commit
**Baseline:** `689ca28`
**Branch:** `research/r15-submission`
**Worktree:** `../pinn-r15-submission`
**Runner:** `scripts/run_r15_identity_controls.py`
**Evidence:** `runs/r15_submission/identity_controls/`

## Scope

This task tests whether the saved R14 primary aligners preserve the two
implementation identities that any valid interchange operator must satisfy:

1. **No-swap identity:** a forward hook that returns the natural activation
   must reproduce the target-parameter forward pass.
2. **Full-donor replacement:** replacing the complete activation with the
   donor activation must reproduce the direct source-parameter forward pass.
3. **DAS-mediated no-swap:** the saved aligner must mix a target activation
   into itself and reproduce the target forward pass up to the numerical
   orthogonality floor of its learned rotation.

The task is evaluation-only. No PINN was trained, no aligner was optimized, no
objective or tolerance was changed, and no MMD or new endpoint was introduced.
The R14 primary analysis remains untouched.

## Evaluated inventory

| Family | Architecture | Checkpoints | Aligners |
| --- | --- | --- | --- |
| Burgers | Fourier | 6 (`7, 11, 22, 33, 42, 123`) | 36 |
| Poisson | tanh | 6 (`7, 11, 22, 33, 42, 123`) | 36 |
| Allen-Cahn | Fourier | 6 (`7, 11, 22, 33, 42, 123`) | 36 |
| **Total** | | **18** | **108** |

Each checkpoint contributes three alignment initializations (`init0`,
`init1`, `init2`) and two eligible modes (`standard_raw`, `pde_norm`), for
`18 x 3 x 2 = 108` evaluated aligners. All 108 saved aligners were found and
evaluated; none were assumed to exist.

## Protocol

For each aligner:

- Load the frozen PINN checkpoint with the R14 `_load_custom_pinn` path and
  freeze the model.
- Rebuild the deterministic coordinate sets with `seed + 600` and assert that
  the reconstructed test-coordinate hash matches the committed R14 manifest.
- Enumerate the locked test set with `seed + 33`; every record has
  `n_test = 96`.
- Capture the target activation `h_target` from `model(z_base)` and the donor
  activation `h_src` from `model(z_src)` at layer 1.
- Evaluate the R12 `NoOpHook` and `FullDonorHook` controls.
- Load the saved aligner with `strict=True` and `eval()`, then evaluate
  `DASIntervention(aligner, h_target, hard=True, detach_source=True)`.
- Run every forward pass under `torch.no_grad()`. No optimizer is constructed
  or stepped; the aligner is never placed in training mode.
- Record checkpoint SHA-256 before and after evaluation, aligner SHA-256,
  coordinate hash, the frozen-weight check, finiteness, and mean/max
  discrepancy for each control.

### Device handling

The committed evidence is a CPU run; reproduce it with
`CUDA_VISIBLE_DEVICES=""` set in the shell. The runner does not mutate
`CUDA_VISIBLE_DEVICES` at import time, and it moves the loaded aligner to the
model's device so the same controls can be evaluated on CPU or GPU. An earlier
import-time environment mutation caused test-order-dependent CUDA failures in
the full suite; it was removed before commit without regenerating or changing
the stored evidence.

### Controls and tolerances

| Control | Reference | Expected |
| --- | --- | --- |
| `no_swap` | target output `model(z_base)` | exact identity |
| `full_donor` | direct source output `model(z_src)` | exact identity |
| `das_no_swap` | target output `model(z_base)` | identity up to rotation error |

Pass rule, fixed before the full run: mean field-scale discrepancy
`<= 1e-5` **and** maximum absolute discrepancy `<= 1e-4`. Field-scale error
uses the target-field RMS normalization from `causal_alignment.metrics`.

## Results

All 108 aligners pass all three controls.

| Family | Aligners | No-swap mean / max | Full-donor mean / max | DAS no-swap mean / max | Pass |
| --- | --- | --- | --- | --- | --- |
| Burgers | 36 | `0.0 / 0.0` | `0.0 / 0.0` | `3.60e-6 / 3.04e-6` | 36/36 |
| Poisson | 36 | `0.0 / 0.0` | `0.0 / 0.0` | `7.75e-6 / 1.94e-5` | 36/36 |
| Allen-Cahn | 36 | `0.0 / 0.0` | `0.0 / 0.0` | `1.97e-6 / 2.56e-6` | 36/36 |
| **Total** | **108** | **`0.0 / 0.0`** | **`0.0 / 0.0`** | **`7.75e-6 / 1.94e-5`** | **108/108** |

Family values are the worst observed record in that family; the complete
per-aligner table is in `summary.csv` and the machine-readable records are in
`summary.json` and `*/controls.json`.

- The worst DAS no-swap record is Poisson seed 42, `standard_raw`, `init1`:
  mean `7.7522e-06`, max `1.9431e-05`.
- The maximum orthogonality error among the 108 saved rotations is
  `3.0853e-05`. The DAS-mediated no-swap discrepancy is at this numerical
  floor, not a semantic mismatch.
- Both hook-based controls are bit-identical (`0.0`) because the hook returns
  the same activation the frozen network would have used.

### Integrity

| Check | Result |
| --- | --- |
| Checkpoints found | 18/18 |
| Checkpoint SHA-256 matches R11/R14 manifests | 18/18 |
| Aligner SHA-256 matches R14 manifest | 108/108 |
| Unique checkpoint hashes in the run | 18 |
| Unique aligner hashes in the run | 108 |
| Reconstructed test-coordinate hash matches manifest | 108/108 |
| PINN weights unchanged during evaluation | 108/108 |
| Checkpoint bytes unchanged during evaluation | 108/108 |
| All outputs finite | 108/108 |
| Overall record integrity | 108/108 |
| Evidence checksums | 5/5 verified |
| Read-only integrity verifier | pass |

The read-only gate `scripts/check_r15_identity_controls.py` re-checks the
committed summary without re-running any model: 108/108 coverage, unique run
IDs, exact hook identities, the fixed DAS tolerance, finite/integrity flags,
and SHA-256 agreement with the frozen R11/R14 manifests. It exits non-zero on
a missing file, duplicate run ID, hash mismatch or non-finite record.
Focused tests: 15 passed.

No failed or non-finite control was discarded; there were none to retain.
Any future failure must be retained in the same files.

## Interpretation and boundaries

These controls establish **implementation identity**, not scientific validity.
They show that the saved aligner states, hooks, coordinate reconstruction and
source/target semantics are internally consistent. They do **not** show that
DAS recovers the correct causal subspace, that the intervention is
mechanistically faithful, or that the R14 effect sizes are physically
meaningful.

In particular:

- The R12 identity/damage table remains R12-scoped seed-7 validation-cohort
  evidence. It is not relabeled as per-checkpoint R14 evidence.
- R15.5.0 is a separate per-checkpoint evidence tier covering the 18 R14
  primary checkpoints and 108 saved primary aligners.
- The controls are not a substitute for the R14 endpoint analysis or for
  external review.
- No new scientific tolerance is defined here. The identity tolerance is a
  numerical implementation check only.

## Provenance correction

The R14 aligners are tracked, but the older R11 PINN checkpoints were ignored
by `.gitignore` and existed only in the main experimental worktree. Before the
control run:

- 13 required R11 checkpoints were copied into this worktree;
- all 18 checkpoints (13 copied plus 5 already tracked under
  `runs/r14_replication/*/checkpoints/`) were verified against the
  `checkpoint_sha256` recorded in their R14 `manifest.json`;
- no checkpoint hash mismatch was found.

The 13 copied files were force-added unchanged in the WP1 evidence commit so
the controls are reproducible from the submission branch. All 13 hashes match
the frozen `runs/r11_causal_alignment/checksums.sha256`; they are small (about
45 KB each). This is a provenance fix, not a change to any checkpoint.

Tracked R14 checkpoints (5): Allen-Cahn seeds 11, 22, 33; Burgers seed 33;
Poisson seed 33. Copied and hash-verified R11 checkpoints (13): the remaining
Burgers, Poisson and Allen-Cahn seeds.

The R11 checksum manifest also lists 52 R11 `.pt` entries (39 aligners and 13
pilot/alternate-architecture checkpoints) and 31 R11 logs that were not staged
by WP1. **WP9 (`168cf7f`) resolved this:** all 83 entries were located, verified
against the frozen manifest (83/83 SHA-256, 52/52 `torch.load`) and committed
unchanged. R11 now verifies **166/166** in a clean clone, so
`sha256sum -c runs/r11_causal_alignment/checksums.sha256` passes. R15.5.3 does
not own an R11 gap.

### R14 log distribution

The frozen R14 manifest covers 737 files: 694 tracked files plus 43 `.log`
files ignored by `*.log`. The 43 logs were restored and force-added unchanged;
all 43 hashes match `runs/r14_replication/checksums.sha256` (737/737 total).

Five R14 logs contain absolute `/home/shamique/...` paths: four PyTorch CUDA
warnings and one audit-output path. No credentials or secrets were found. At
the R15.5.0 audit the same path prefix appeared in 10 tracked files; at the
R15.5.3 audit it appears in **49 tracked files** (45 evidence files and four
docs), including R11/R12/R13/R14 evidence and
`docs/development_environment.md`. Redacting only these five lines would break
the frozen manifest without reducing disclosure. The approved treatment is
therefore to distribute the logs unchanged and record the disclosure. A future
public-redaction migration, if required, must cover all tracked absolute paths
in a separate documented change and must not claim the original hashes. See
[`docs/r15_5_3_provenance_audit.md`](r15_5_3_provenance_audit.md).

## Reproduction

```bash
cd "../pinn-r15-submission"
git rev-parse --short HEAD            # must contain WP1 evidence commit 5389f1b
CUDA_VISIBLE_DEVICES="" /home/shamique/anaconda3/bin/python \
  scripts/run_r15_identity_controls.py
sha256sum -c runs/r15_submission/identity_controls/checksums.sha256
/home/shamique/anaconda3/bin/python \
  scripts/check_r15_identity_controls.py
sha256sum -c runs/r14_replication/checksums.sha256
```

## Acceptance checklist

- [x] 108/108 expected aligners evaluated.
- [x] Identity controls pass at the stated tolerance; no failures to
      investigate.
- [x] No checkpoint or aligner bytes change during evaluation.
- [x] Reconstructed coordinates match the committed manifests.
- [x] `summary.json`, `summary.csv`, family JSON files and
      `checksums.sha256` generated and verified.
- [x] Evaluation-only: no training, no optimization, no objective changes.
- [x] Focused tests: 15 passed. Full suite: 311 passed, 1 skipped.
- [x] `check_r15_grounded.py` and `check_r14_grounded.py` pass; R14 manifest
      737/737 with the restored logs.
- [x] Read-only verifier passes: 108/108 records, 18 checkpoints and 108
      aligners match the frozen manifests.
- [x] `final_repo_audit.py`: 31/33; only the expected `Git tree clean` and
      `Branch = main` checks fail in this worktree.
- [x] Committed with the force-added 13 R11 checkpoints and 43 R14 logs
      unchanged (WP1).
- [x] Tracked-file clean clone: 13/13 checkpoints, 43/43 logs, R14 737/737,
      R15 evidence 5/5, all grounding gates and verifier pass, 311 passed /
      1 skipped.
- [x] R14 log treatment resolved in WP1: distribute unchanged, preserve
      737/737. WP9 resolved the residual R11 aligner/log entries; R15.5.3 owns
      only the documented R13 log gap (152/189, 37 missing, 0 mismatches).
- [ ] Reviewer sign-off that the R12 and R15.5.0 evidence tiers are kept
      separate in the manuscript.

## Artifact map

| Artifact | Purpose |
| --- | --- |
| `scripts/run_r15_identity_controls.py` | Evaluation-only control runner |
| `scripts/check_r15_identity_controls.py` | Read-only integrity gate for the 108 records |
| `runs/r15_submission/identity_controls/summary.json` | Full records and summary |
| `runs/r15_submission/identity_controls/summary.csv` | Per-aligner tabular view |
| `runs/r15_submission/identity_controls/{family}/controls.json` | Family records |
| `runs/r15_submission/identity_controls/checksums.sha256` | Evidence checksums |
| `docs/r15_5_submission_plan.md` | Submission task tracker |
