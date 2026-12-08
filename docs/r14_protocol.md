# R14 protocol — independent PINN-checkpoint replication

**Status:** pre-registered protocol. R14.0 audited the repository and existing
checkpoints. **No PINN training, no alignment optimization, and no objective
change were performed in R14.0.**

**Baseline:** `3399fa9` (merged tip); experimental commit `594cab1`.
**Machine-readable config:** `runs/r14_replication/configs/r14_protocol.json`.

---

## 1. Research question

> Does PDE reweighting of distributed causal interventions in PINNs produce
> reproducible improvements in held-out physical consistency while preserving
> direct-source counterfactual fidelity **across independently trained PINN
> checkpoints**?

R13.5.3 varied only the alignment initialization on one frozen checkpoint.
R14 varies the checkpoint itself. Alignment initializations are nested within a
checkpoint and are **not** independent experimental replicates.

## 2. Primary comparison

| Method | Objective | Source path |
| --- | --- | --- |
| `standard_raw` | Exact R11 raw objective, `λ_PDE = 1e-3` | coupled / graph-attached |
| `pde_reweighted` | Identical objective with normalized `λ_PDE = 0.01` (`L_raw / field_scale`) | coupled / graph-attached |
| `pde_off` | Secondary ablation, no PDE term | coupled / graph-attached |

Excluded from the first R14 campaign:
- BC and IC penalties (R13.5.3 shows `weak_gradient`; diagnostics retained).
- Derivative-aware matching, CL, MMD.
- Any combined objective.
- Adaptive loss balancing.
- Architecture or intervention-layer sweeps (deferred to R14.4).

## 3. Hypotheses (pre-registered)

**H1 — physical consistency (primary).**
PDE-reweighted DAS reduces held-out PDE residual on Burgers relative to matched
coupled Standard DAS.

**H2 — counterfactual fidelity (primary, non-inferiority).**
The PDE reduction in H1 does not degrade direct-source field-counterfactual
error beyond the pre-specified margin `δ_u`.

**H3 — differential fidelity (secondary).**
PDE-reweighted DAS improves or preserves `u_xx` error on held-out coordinates.

H1 and H2 are co-primary decision criteria. A method is declared successful
only if **both** pass. H3 alone cannot establish success.

## 4. Endpoints and directions

All metrics use the canonical evaluator
(`causal_alignment/residual_metrics.py`, `causal_alignment/metrics.py`) on the
locked test coordinates. `E` = `field_error_vs_reference`; `P` =
`pde_global_relative_l2`.

For checkpoint `j` and alignment init `k`:

```
ΔE_{j,k} = E_{j,k}^{PDE} − E_{j,k}^{Standard}      (positive = worse field)
ΔP_{j,k} = (P_{j,k}^{PDE} − P_{j,k}^{Standard}) / P_{j,k}^{Standard}
                                                  (negative = better PDE)
ΔX_{j,k} = (X_{j,k}^{PDE} − X_{j,k}^{Standard}) / X_{j,k}^{Standard}
          for X ∈ {u_x, u_t, u_xx, agreement, excess_mahalanobis}
```

Checkpoint-level effect over `K = 3` alignment initializations:
`Δ̄_j = (1/K) Σ_k Δ_{j,k}`. Inference is over checkpoints, not over `j,k`
pairs.

| Endpoint | Symbol | Direction | Role |
| --- | --- | --- | --- |
| Field counterfactual error | `E` | lower better | co-primary (non-inferiority) |
| PDE global relative L2 | `P` | lower better | co-primary (superiority) |
| `u_xx` relative error | `X_xx` | lower better | secondary |
| `u_x`, `u_t` | `X_x`, `X_t` | lower better | secondary |
| Interchange agreement | `A` | lower better | secondary |
| Excess Mahalanobis | — | lower better | secondary distribution |
| BC / IC violations | — | lower better | diagnostic only |

## 5. Field-fidelity margin `δ_u`

**Decision rule (H2):** H2 passes if the checkpoint-level median
`median_j ΔE_j ≤ δ_u = +0.0030` **and** the upper bound of the 90% bootstrap CI
over checkpoints is `≤ +0.0060`.

Justification (fixed before R14 test outcomes):
- Within-checkpoint, across-initialization paired-delta SD on the matched
  Burgers cell is ≈ `1.3 × 10⁻⁴` (deltas `0.00185, 0.00202, 0.00210`).
- `δ_u = 0.0030` is ≈ 23× that noise and ≈ 5% of the matched baseline field
  error (`0.061`).
- The across-coordinate-set baseline level shift (≈ `0.0124`, see
  `docs/r13_burgers_result_reconciliation.md`) is a level shift, not paired
  noise; it cancels because R14 fixes coordinates within a checkpoint.
- Sensitivity is reported at the stricter `δ_u = 0.0015` and the looser
  `δ_u = 0.0060` (gross-harm guard).

`δ_u` is not changed after seeing R14 test results.

## 6. H1 success threshold

H1 passes if:
- `median_j ΔP_j ≤ −0.10` (at least a 10% relative reduction in held-out PDE
  global residual), and
- at least `4/5` checkpoints have `ΔP_j < 0`.

The 10% threshold is set from the R13 matched effects (Burgers −21.6%,
Poisson −18.0%, Allen-Cahn −1.0%) and is the smallest effect that would be
scientifically interesting relative to the observed init variability.

## 7. Replication hierarchy and seed cohort

```
PDE family
└── PINN checkpoint (independent training seed)        ← inferential unit
    └── alignment init 0, 1, 2                          ← nested sensitivity
        └── standard_raw | pde_reweighted | pde_off
```

- Alignment seed mapping: `init_seed = pinn_seed + 101 × k`, `k ∈ {0,1,2}`.
- All methods on a checkpoint use identical coordinates, optimizer and steps.
- The checkpoint, not the alignment, is the unit of inference.

**Audited reusable checkpoints** (see
`docs/r14_checkpoint_quality_protocol.md`):

| Family | Reusable seeds | Missing seeds |
| --- | --- | --- |
| Burgers (Fourier) | 7, 11, 22, 42, 123 | — |
| Poisson (tanh) | 7, 11, 22, 42, 123 | — |
| Allen-Cahn (Fourier) | 7, 42, 123 | 11, 22 |

**Proposed R14.2 Burgers feasibility cohort:** `{7, 11, 22, 42, 123}` (all
reusable, `N = 5`), `K = 3` → 30 primary alignment runs (45 including
`pde_off`).

**Reserve seeds for power top-up:** `{33, 44, 55, 66, 77}`. These are trained
only if the prospective power calculation requires more checkpoints. Seeds
42/123 are preferred over 33/44/55 because they already exist and pass the
quality gate.

**R14.4 cross-PDE cohorts:** Poisson uses the same `{7,11,22,42,123}`;
Allen-Cahn must train seeds 11/22 (and optionally 33) before matching `N`.

## 8. Coordinate protocol

Reuse `causal_alignment/coordinate_sets.py`; do not introduce a second sampler.

- Per checkpoint: `make_coordinate_sets(pde, 2048, 512, 96, seed=pinn_seed+600)`.
- Train 2048 / validation 512 / test 96, pairwise disjoint, hashed.
- Validation used only for stopping/selection; it never updates alignment
  parameters.
- **Selection rule (predeclared):** evaluate the method's own validation
  objective every 250 steps over a fixed 2000-step budget, then report the
  step with the lowest validation objective. The rule is identical across
  checkpoints, and each method selects on its own objective (not on test
  metrics).
- Test locked before any method is run; no test-based selection of coefficient,
  checkpoint, stopping step or layer.
- The same coordinate arrays are used for every method on a checkpoint.

## 9. Normalization protocol

- `field_scale` = mean square of the direct-source field, computed by
  `causal_alignment/physics_losses.compute_scales` with its fixed procedure
  (seed 1234) from **training** parameters only.
- Normalized coefficient `λ_PDE = 0.01`; raw loss unchanged.
- Log for every checkpoint: raw PDE loss, `field_scale`, normalized PDE loss,
  and `effective_raw_lambda = 0.01 / field_scale`.
- Never derive scales from validation or test outcomes.

## 10. Checkpoint quality gate

Apply `docs/r14_checkpoint_quality_protocol.md` **before** running alignments.
A checkpoint is admitted on direct-source quality only, never on whether
PDE-reweighted DAS performs well. Failed training attempts are retained and
reported.

## 11. Statistical analysis and power

- Compute per-checkpoint paired effects `Δ̄_j` by averaging over `K = 3`
  alignment inits.
- Report each checkpoint separately, then the median, minimum, maximum, the
  proportion of checkpoints improving, and the alignment-init range within each
  checkpoint.
- Confidence intervals: bootstrap resampling **whole checkpoints** (10,000
  resamples, percentile and BCa). With `N = 5` this is a feasibility estimate,
  not a definitive interval.
- Secondary check: exact paired sign test over checkpoints.
- Do **not** compute or claim significance from the three alignment
  initializations.
- Multiple comparisons: co-primary H1/H2 use a gatekeeping rule (both must
  pass). Secondary endpoints use Holm adjustment and are labelled exploratory.

**Power plan.** After R14.2, estimate the between-checkpoint SD of `ΔP_j` and
`ΔE_j`, the checkpoint acceptance rate and the alignment-init SD. Then compute
the number of checkpoints `N` needed for 80% power at two-sided `α = 0.05` for
the observed median effect (paired-t and sign-test approximations). Train
reserve seeds only as required. The former 163-checkpoint target is **not**
assumed.

## 12. Failure and attrition policy

- Retain every failed, interrupted and non-converged run.
- Classify: `non_finite_loss`, `did_not_converge`, `gate_fail:<metric>`,
  `runtime_error`, `interrupted`.
- Report the attrition table and the acceptance rate.
- Primary analysis is complete-case over admitted checkpoints; a sensitivity
  analysis includes failures at the worst observed value (or excludes them
  explicitly). Failures are never silently dropped.

## 13. Reproducibility and manifests

Record for every checkpoint and run:
- PINN and aligner hashes; aligner-only optimizer parameter groups; PINN hash
  unchanged.
- Source path (`coupled`) and graph-attached verification.
- Coordinate hashes; train/validation/test counts.
- Objective config, `field_scale`, effective raw `λ`.
- Steps, optimizer, LR schedule, clipping, batch size.
- Device, torch version, thread count, wall time.
- Git commit and environment manifest.

## 14. Decision rules after R14.2

| Outcome | Next action |
| --- | --- |
| H1 and H2 pass; 90% CI of `median ΔP` excludes 0 | Proceed to Poisson and Allen-Cahn cross-PDE replication |
| H1 passes, H2 fails | Report as a PDE/field trade-off; do not claim fidelity-preserving improvement |
| H1 passes but only in ≤2 checkpoints | Report checkpoint sensitivity; do not pool; no combined objective |
| H1 fails | Stop; do not proceed to combined objectives |
| Large heterogeneity across checkpoints | Report the interaction/variance; power up before any universal claim |

Only after Burgers replicates across independent checkpoints may R13.5.4
(derivative + physics) be reconsidered, and only as a Burgers-specific pilot.

## 15. R14.0 audit findings (executed)

- Working tree clean; `HEAD == origin/main == 3399fa9`.
- R13 checksums verify; `data/checksums.sha256` verifies; R11/R12 tags resolve
  to `fe0ce84` / `83e54e5` and are ancestors of `HEAD`.
- The merge `3399fa9` added upstream prospective-pilot / calibration work
  (17 new files, 354 modified) and **touched no R11, R12 or R13 artifact,
  script or test**. R13 assumptions are unchanged.
- Burgers pilot vs matched result reconciled in
  `docs/r13_burgers_result_reconciliation.md`: same checkpoint, source path,
  objective, scale, steps and parameter split; the sign flip is attributable
  to alignment seed and coordinate draw. Matched locked-test result is primary;
  the groups are not pooled.
- 13 existing checkpoints audited and all pass the quality gate; Allen-Cahn
  seeds 11/22 are missing.

## 16. What R14.0 does not claim

- It does not report any new experimental result.
- It does not claim R14 will reproduce the R13 effect.
- It does not describe this protocol as an executed experiment.
