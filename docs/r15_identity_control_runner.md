# R15.5.0 identity-control runner and verifier

Guide to the per-checkpoint causal identity controls: what the evaluation
stage computes, what it writes, what the read-only verifier checks, and how to
read a pass or a failure.

**Baseline:** `research/wp2-integration` (`ad49720`); evidence frozen at
`6bd50b7`, verifier **108/108**.
**Mode:** documentation only. No control was re-run and no evidence file was
regenerated for this guide.

Verification labels used below: **source-verified** (parser and code support
the statement), **help-verified** (`--help` checked), **execution-verified**
(the command was run successfully).

---

## 1. Purpose and scope

R15.5.0 tests two implementation identities that any valid interchange
operator must satisfy, plus a third identity induced by the learned aligner:

1. **No-swap** — a hook that returns the natural activation must reproduce the
   target forward pass.
2. **Full-donor** — replacing the whole activation with the donor activation
   must reproduce the direct source forward pass.
3. **DAS-mediated no-swap** — the saved aligner, mixing a target activation
   into itself, must reproduce the target forward pass up to the numerical
   orthogonality floor of its learned rotation.

This is **implementation** evidence. It does not show that DAS recovers the
correct causal subspace, that the intervention is mechanistically faithful, or
that the R14 effect sizes are physically meaningful. Those remain claims of the
R14 analyses.

The task is evaluation-only: no PINN training, no alignment optimisation, no
objective change, no new tolerance. The R14 primary analysis is untouched.

Prior context documents: [`docs/r15_identity_controls.md`](r15_identity_controls.md)
(results record), [`docs/r15_5_submission_plan.md`](r15_5_submission_plan.md)
(submission tracker).

## 2. Two supported entry points

| Stage | Script | Writes | Safety class |
| --- | --- | --- | --- |
| Execution | `scripts/run_r15_identity_controls.py` | `runs/r15_submission/identity_controls/{summary.json,summary.csv,<family>/controls.json,checksums.sha256}` | Scientific execution (evaluation-only, but it rewrites evidence) |
| Verification | `scripts/check_r15_identity_controls.py` | nothing — stdout only | Read-only verification |

The two are **not** interchangeable. The verifier never loads a model and never
recomputes a control; the runner never checks the committed summary. A passing
verifier means "the committed evidence is internally consistent and
hash-grounded", not "the controls were just re-run".

## 3. Evaluation inventory

```text
families    burgers (fourier), poisson (tanh), allen_cahn (fourier)
seeds       7, 11, 22, 33, 42, 123
modes       standard_raw, pde_norm
inits       0, 1, 2
layer       1
```

`N_CHECKPOINTS = 3 × 6 = 18`, and `N_EXPECTED = 3 × 6 × 2 × 3 = 108` aligners.
Both constants are defined independently in the runner and the verifier and are
asserted against the committed evidence.

The 18 checkpoints are resolved by `checkpoint_path(family, seed, arch)`:
`runs/r14_replication/<family>/checkpoints/<family>_<arch>_seed<k>/checkpoint.pt`
first, then
`runs/r11_causal_alignment/pinn/<family>_<arch>_seed<k>/checkpoint.pt`. A
missing checkpoint raises `FileNotFoundError`, which is **retained** as a
`status: "error"` record rather than aborting the run.

Aligners come from `runs/r14_replication/<family>/seed<k>/<mode>_init<i>.pt`.
The R14 run JSON and the seed directory's `manifest.json` are required
alongside — the aligner alone is not enough, because the checkpoint hash and
coordinate hash are cross-checked against them.

## 4. Execution stage — `scripts/run_r15_identity_controls.py`

```bash
# full campaign (108 controls)
CUDA_VISIBLE_DEVICES="" python scripts/run_r15_identity_controls.py

# a subset
CUDA_VISIBLE_DEVICES="" python scripts/run_r15_identity_controls.py \
  --family poisson --seed 42 --mode pde_norm --init 1
```

**status:** help-verified (parser checked); the full-campaign form is
execution-verified by history — the committed evidence was produced by it.

| Flag | Default | Accepted values |
| --- | --- | --- |
| `--family` | `all` | `all` or any of `burgers`, `poisson`, `allen_cahn` (no `choices` restriction) |
| `--seed` | `all` | `all` or an integer |
| `--mode` | `all` | `all`, `standard_raw`, `pde_norm` (enforced) |
| `--init` | `all` | `all` or an integer |

Output path is fixed: `runs/r15_submission/identity_controls/`. There is no
output argument and no dry-run mode.

### 4.1 Per-aligner procedure (`evaluate_one`)

1. Require the aligner `.pt`, the run `.json` and the seed `manifest.json`;
   otherwise record an error.
2. Verify the run metadata matches the requested `(family, seed, mode, init)`,
   that `source_path == "coupled"`, and that `frozen_pinn_unchanged is True`.
3. Resolve the checkpoint; hash it **before** loading; require the hash to equal
   `manifest["checkpoint_sha256"]`.
4. Load the frozen model via the R14 private loader
   `experiments.r14_replicate_alignment._load_custom_pinn` (builds the model,
   loads the state dict, `eval()`, freezes parameters, recomputes the
   deterministic parameter split).
5. Rebuild coordinates with `seed + 600` and require
   `coords["test_hash"] == manifest["coordinates"]["test"]`.
6. Enumerate the locked test set with `seed + 33`
   (`12 ordered pairs × 8 = 96` rows).
7. Snapshot `model.state_dict()`; compute `target = model(z_base)` and
   `direct = model(z_src)`; capture `h_src` and `h_target` at layer 1.
8. Run the two hook controls under `torch.no_grad()`; load the aligner with
   `strict=True`, move it to `h_target.device`, and run the DAS control.
9. Hash the checkpoint again; require unchanged bytes; require every output
   tensor finite and every model parameter `torch.equal` to the snapshot.
10. Score each control and set `status` to `pass` or `fail`.

No optimizer is constructed, no `.backward()` is called, no `.step()` exists —
this is asserted by `tests/unit/test_r15_identity_controls.py::test_runner_is_evaluation_only`.

The source recognition assertions in step 2 are why an aligner produced under a
different source path (e.g. a detached-source ablation) cannot be smuggled into
the control set: it would be rejected before any number was computed.

### 4.2 Controls and tolerance

| Control | Reference | Hook | Expected |
| --- | --- | --- | --- |
| `no_swap` | `model(z_base)` | `NoOpHook` returns the natural activation | exact |
| `full_donor` | `model(z_src)` | `FullDonorHook(h_src)` returns the donor | exact |
| `das_no_swap` | `model(z_base)` | `DASIntervention(aligner, h_target, hard=True, detach_source=True)` | up to rotation error |

Pass rule, fixed before the full run and encoded as module constants:

```text
mean_scaled <= 1e-5   and   max_abs <= 1e-4
```

`mean_scaled` is the target-RMS-normalised field discrepancy from
`causal_alignment.metrics.scaled_field_error`; `max_abs` is the plain maximum
absolute difference. `rms_abs` is recorded but not scored.

The exact-zero expectation for the two hook controls is not a threshold: those
hooks return the same tensor the network would have used, so the difference is
bit-identical zero. `check_r15_identity_controls.py` enforces `== 0.0` for
them, which is stricter than the tolerance and is intentional.

### 4.3 Output contract

| File | Content |
| --- | --- |
| `summary.json` | `stage`, `baseline_commit`, `generated_utc`, `n_expected`, `n_evaluated`, `n_pass`, `n_fail`, `n_error`, `tolerance`, `records` |
| `summary.csv` | one row per aligner with the flattened control statistics |
| `<family>/controls.json` | the family subset of `records` |
| `checksums.sha256` | SHA-256 of the five files above (exactly 5 lines) |

Exit status is `0` only when `n_pass == n_expected`; otherwise `1`. Failed and
errored records stay in the files — they are not dropped.

`generated_utc` is a wall-clock timestamp, so a re-run produces a different
`summary.json` hash even with identical controls. The committed value is
`2026-12-09T03:19:20.892024+00:00`. This is why the evidence is treated as a
frozen artifact and not regenerated for convenience.

### 4.4 Device behaviour

- `DEVICE` comes from `experiments/r11_das_pinn.py`: CUDA if available.
- The aligner is explicitly moved to the activation device before use, so the
  same code path works on CPU and GPU.
- The committed evidence is a CPU run and is reproduced with
  `CUDA_VISIBLE_DEVICES=""`.
- **The runner does not mutate `CUDA_VISIBLE_DEVICES` at import time.** An
  earlier version did; that caused test-order-dependent CUDA failures in the
  full suite. The fix was to remove the import-time mutation and move the
  aligner instead. The stored evidence was not regenerated. Do not reintroduce
  import-time environment mutation: it is both a test-ordering hazard and a
  silent reproducibility drift.

## 5. Verification stage — `scripts/check_r15_identity_controls.py`

```bash
python scripts/check_r15_identity_controls.py
# OK  108 R15.5.0 identity controls grounded; 18 checkpoints and 108 aligners
#     match the frozen manifests
```

**status:** execution-verified on the integrated baseline.

The verifier reads only `summary.json`, the two frozen checksum manifests and
the referenced files. It is entirely read-only, takes no arguments, and exits
`1` with one `FAIL` line per problem.

### 5.1 What it checks

**Summary level** (`validate_summary`):

- `stage == "r15_identity_controls"`;
- `baseline_commit == "689ca28"`;
- `n_expected == n_evaluated == n_pass == 108`;
- `n_fail == n_error == 0`;
- `tolerance == {"mean_scaled": 1e-5, "max_abs": 1e-4}` exactly.

**Record level** (`validate_records`):

- 108 records, no duplicate `(family, seed, mode, init)`;
- the expected key set is covered with no extras;
- every `status == "pass"`; `layer == 1`; `n_test == 96`;
  `source_path == "coupled"`;
- `coordinate_hash_match`, `frozen_pinn`, `checkpoint_unchanged`, `finite`,
  `integrity` are all `True`;
- both hook controls have `mean == 0.0` and `max == 0.0` and `pass is True`;
- the DAS control is within `VALUE_TOL` / `MAX_ABS_TOL` and `pass is True`;
- 18 unique checkpoint hashes and 108 unique aligner hashes.

**File and manifest level** (`validate_record_files`):

- each referenced checkpoint and aligner exists;
- its on-disk SHA-256 equals the recorded hash;
- that hash also equals the entry in `runs/r11_causal_alignment/checksums.sha256`
  or `runs/r14_replication/checksums.sha256`, selected by path prefix;
- an artifact absent from the frozen manifest is a failure.

**Evidence level** (`validate_checksums`): exactly 5 checksum entries, each
target present and hash-matching.

### 5.2 What constitutes a failure

Any of: wrong stage or baseline commit; counts below 108; non-zero fail/error;
changed tolerance; duplicate, missing or extra run ID; a non-pass record; a
non-zero hook discrepancy; a DAS discrepancy above tolerance; a file that is
missing, has a hash mismatch, or is absent from the frozen manifest; a checksum
line count other than 5.

A missing artifact and a hash mismatch are **separate** failure classes and are
reported as such. Neither is downgraded to a warning.

## 6. What proves the source checkpoints were not modified

Four independent assertions, all per record:

1. `checkpoint_before == checkpoint_after` — the file bytes are re-hashed after
   evaluation (`checkpoint_unchanged`).
2. `frozen_pinn` — every tensor in the pre-evaluation `state_dict` snapshot is
   `torch.equal` to the post-evaluation value.
3. `checkpoint_before == manifest["checkpoint_sha256"]` — the loaded checkpoint
   is the frozen one, not a local variant.
4. `coordinate_hash_match` — the reconstructed test coordinates are the frozen
   draw, so the evaluation ran on the locked test set.

The verifier re-checks (1) and (3) from disk and asserts the corresponding
boolean flags for all four. A future run that trained or fine-tuned the PINN
would fail at step 2 and would also change the checkpoint hash at step 1.

## 7. Result interpretation

Verified state of the committed evidence:

| Item | Value |
| --- | --- |
| Controls | 108/108 pass |
| Checkpoints | 18, all hash-matching |
| Aligners | 108, all hash-matching |
| Unique checkpoint hashes | 18 |
| Unique aligner hashes | 108 |
| Worst DAS no-swap | Poisson seed 42 `standard_raw` `init1`: mean `7.7522e-06`, max `1.9431e-05` |
| Max orthogonality error over 108 rotations | `3.0853e-05` |
| Hook controls | exactly `0.0` mean and max |
| Evidence checksums | 5/5 |

The DAS no-swap discrepancy sits at the numerical orthogonality floor of the
learned rotation, not at a semantic mismatch. Family maxima (Burgers
`3.60e-06 / 3.04e-06`, Poisson `7.75e-06 / 1.94e-05`, Allen–Cahn
`1.97e-06 / 2.56e-06`) are reported per family in the results document.

Correct reading:

- **pass** = the saved aligner state, the hooks, the coordinate reconstruction
  and the source/target semantics are mutually consistent with the frozen
  artefacts;
- **pass** ≠ scientific validity, ≠ causal-subspace recovery, ≠ R14 effect
  significance;
- the R12 identity/damage table stays R12-scoped seed-7 evidence and is not
  relabelled as per-checkpoint R14 evidence.

## 8. Related limitations

- R15.5.0 covers the 18 R14 **primary** checkpoints and their 108
  standard_raw / pde_norm aligners. It does not cover `pde_off`, `derivative`,
  the architecture variant, or the layer sweep.
- The controls do not establish that R14's headline effects are physically
  meaningful; that is the R14 analysis's claim, and it depends on the same
  frozen checkpoints.
- The verifier depends on both frozen manifests. On this branch the R11 manifest
  verifies at **83/166** (83 missing, 0 mismatched), and R13 logs are **37
  missing** (0 mismatched). That historic incompleteness does not affect the
  108 controls — all 18 checkpoints and 108 aligners they reference are present
  and hash-matching — but a reader must not infer that the R11 collection is
  whole. See [`docs/r14_runner_guide.md`](r14_runner_guide.md) §12.
- The committed `summary.json` timestamp means the evidence file is
  not byte-reproducible; only the control values are.

## 9. Read-only reproduction checklist

```bash
export CUDA_VISIBLE_DEVICES=""

sha256sum -c runs/r15_submission/identity_controls/checksums.sha256   # 5/5
sha256sum -c runs/r14_replication/checksums.sha256                    # 737/737
python scripts/check_r15_identity_controls.py                         # 108/108
python scripts/check_r15_grounded.py                                  # OK
python scripts/check_r14_grounded.py                                  # OK
python -m pytest tests/unit/test_r15_identity_controls.py -q          # 15 passed
```

Re-running the **execution** stage is a scientific action that rewrites the
committed evidence (including its timestamp); it is not a verification step.

## 10. Artifact map

| Artifact | Purpose |
| --- | --- |
| `scripts/run_r15_identity_controls.py` | Evaluation-only control runner |
| `scripts/check_r15_identity_controls.py` | Read-only integrity gate |
| `tests/unit/test_r15_identity_controls.py` | 15 focused tests |
| `runs/r15_submission/identity_controls/summary.json` | Full records + summary |
| `runs/r15_submission/identity_controls/summary.csv` | Per-aligner table |
| `runs/r15_submission/identity_controls/<family>/controls.json` | Family records |
| `runs/r15_submission/identity_controls/checksums.sha256` | Evidence checksums (5) |
| `experiments/r14_replicate_alignment.py` | Source of the private `_load_custom_pinn` loader used here |
| `experiments/r12_input_counterfactuals.py` | `NoOpHook`, `FullDonorHook` |

## 11. Related documentation

- [`docs/r15_identity_controls.md`](r15_identity_controls.md) — full results record, provenance correction, log-distribution rationale
- [`docs/r15_5_submission_plan.md`](r15_5_submission_plan.md) — submission WP tracker
- [`docs/r15_evidence_audit.md`](r15_evidence_audit.md), [`docs/r15_reviewer_audit.md`](r15_reviewer_audit.md) — evidence review
- [`docs/r14_runner_guide.md`](r14_runner_guide.md) — how the aligners being verified were produced
- [`experiments/README.md`](../experiments/README.md) — package map and safety classes
- [`docs/audit_script_contracts.md`](audit_script_contracts.md) — WP2 safe-CLI contracts
