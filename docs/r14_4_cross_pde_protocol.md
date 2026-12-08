# R14.4 cross-PDE protocol addendum

**Status:** frozen before any Poisson or Allen-Cahn alignment run.
**Baseline:** `abda0fd` (R14.2 Burgers success).
**Readiness audit:** `runs/r14_replication/audits/r14_4_checkpoint_readiness.json`.

This addendum extends `docs/r14_protocol.md` without changing the R14.2
treatment. It does **not** re-tune the PDE coefficient, add objectives, or
change the metric definitions after seeing cross-PDE results.

## 1. Scope

Two family-specific replications of the R14.2 paired comparison:

| Family | Checkpoints | Methods | Runs |
| --- | --- | --- | --- |
| Poisson (tanh) | 7, 11, 22, 42, 123 (existing) | 3 | 45 |
| Allen-Cahn (Fourier) | 7, 42, 123 (existing) + 11, 22 (new) | 3 | 45 |
| **Total** | 10 | | **90** |

Methods (unchanged):

1. `standard_raw` coupled — exact raw R11 objective, `λ_PDE = 1e-3`.
2. `pde_norm` coupled — normalized `λ_PDE = 0.01`, `L_PDE / s_u`.
3. `pde_off` coupled — secondary ablation, no PDE term.

No BC/IC, derivative, CL, MMD or combined objective. No coefficient sweep.

## 2. Fixed conditions

- Source path: coupled / graph-attached for every run.
- PINN weights frozen; only alignment parameters optimized; checkpoint hash
  unchanged.
- Coordinates: `make_coordinate_sets_deterministic` (CPU draw, moved to the
  compute device), `seed = pinn_seed + 600`; disjoint train 2048 / val 512 /
  test 96; identical coordinates for all methods on a checkpoint; locked test.
- Alignment: `init_seed = pinn_seed + 101·k`, `k ∈ {0,1,2}`; 2000 steps, Adam
  `lr=3e-3`, cosine schedule, clip 1.0, batch 256.
- Checkpoint configuration: the **stored** training configuration, not the
  dataclass default (`pinn_steps=4000`, `[64,64,64]`, tanh, Fourier 16/0.25
  for Burgers/Allen-Cahn).
- Normalization: `s_u` from the direct-source field mean square via
  `compute_scales` (seed 1234, training parameters only); log
  `effective_raw_lambda = 0.01 / s_u` per checkpoint.
- Selection: minimum validation objective of the same method, every 250 steps;
  locked test evaluated at the selected step.
- Fixed-budget sensitivity: additionally evaluate the **final** 2000-step
  aligner and report it separately. It never replaces the primary result.

## 3. Checkpoint quality gate

Apply `docs/r14_checkpoint_quality_protocol.md` before inspecting any
alignment result. Existing Poisson and Allen-Cahn checkpoints pass the audit.
The two missing Allen-Cahn checkpoints (seeds 11, 22) are trained with the
exact recipe stored in the frozen seed-7 checkpoint; failures are retained and
reported. A checkpoint is never accepted or rejected on alignment performance.

## 4. Endpoints by family

Canonical evaluator only. `E` = scaled direct-source field error; `P` =
`pde_global_relative_l2`.

- **Both families (co-primary):** `E` non-inferiority, `P` superiority.
- **Poisson:** applicable derivatives `u_x`, `u_xx`; no temporal metric.
  The per-example relative PDE metric is reported as ill-conditioned
  secondary; `P` remains the physical endpoint.
- **Allen-Cahn:** `u_x`, `u_t`, `u_xx`; BC and IC diagnostics.
- Secondary for both: interchange agreement, excess Mahalanobis, conditional
  target distance, BC (and IC for Allen-Cahn).

Checkpoint-level effect: mean over `K=3` alignment inits. Inference over
checkpoints; bootstrap resamples whole checkpoints (10,000; 90% CI).
Report median, min, max, proportion improving, init ranges, sign test,
leave-one-checkpoint-out.

## 5. Decision rules (unchanged from R14)

- H1 passes if median `ΔP/P ≤ −0.10` and ≥4/5 checkpoints improve.
- H2 passes if median `ΔE ≤ +0.003` and the 90% CI upper bound ≤ +0.006.
- H3 (secondary) supported if median relative `u_xx` change ≤ 0.
- Family success = H1 ∧ H2.

Family-by-method interaction is exploratory only; the two families are **not**
pooled as ten identical replicates.

## 6. Reading the cross-PDE pattern

| Poisson | Allen-Cahn | Interpretation |
| --- | --- | --- |
| positive in margin | positive in margin | stronger cross-family robustness |
| trade-off | neutral | PDE-dependent effect; not universal |
| trade-off | positive | different physical systems respond differently |
| neutral | neutral | Burgers-specific result more plausible |
| negative | negative | Burgers may be configuration-specific |
| mixed | mixed | heterogeneity / more replication needed |

This table is fixed before execution.

## 7. Execution order

1. Readiness audit (done).
2. Poisson smoke run, then 45-run matrix.
3. Train Allen-Cahn seeds 11/22, apply quality gate.
4. Allen-Cahn smoke run, then 45-run matrix.
5. Family analyses, fixed-budget sensitivity, cross-PDE consolidation,
   power update.
6. Verification, commit, push.

## 8. Non-goals

- No new objective, no combined derivative+physics method.
- No change to `λ_PDE`, selection rule, margins or metrics after results.
- No claim of a universal method winner.
