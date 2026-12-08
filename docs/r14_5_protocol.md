# R14.5 protocol — N=6 robustness replication

**Status:** pre-registered before training seed 33 or running any R14.5
alignment. Baseline `7a02139`.

This addendum extends R14.2/R14.4. It does **not** change the treatment,
coefficient, metric definitions, field margin or decision rules. It adds one
independently trained checkpoint per family so the exact sign test can cross
the conventional threshold, and it pre-registers the robustness analyses that
were previously reported post hoc.

## 1. Cohort

| Family | Existing seeds | New seed | N |
| --- | --- | --- | --- |
| Burgers (Fourier) | 7, 11, 22, 42, 123 | 33 | 6 |
| Poisson (tanh) | 7, 11, 22, 42, 123 | 33 | 6 |
| Allen-Cahn (Fourier) | 7, 11, 22, 42, 123 | 33 | 6 |

Seed 33 is trained with the exact recipe stored in the frozen seed-7
checkpoint of each family (same architecture, Fourier settings, 4000 PINN
steps, batch 256, lr 1e-3, `lambda_bc=1.0`, clip 10). It is written under
`runs/r14_replication/{family}/checkpoints/`, leaving the R11 tree untouched.
The checkpoint-quality gate is applied before any alignment result is
inspected.

## 2. Treatment and controls (unchanged)

- `standard_raw` coupled: raw `λ_PDE = 1e-3`.
- `pde_norm` coupled: normalized `λ_PDE = 0.01`, `L_PDE / s_u`.
- `pde_off` coupled: secondary ablation.
- 3 nested alignment inits per checkpoint (`seed + 101·k`), 2000 steps,
  Adam lr 3e-3, cosine, clip 1.0, batch 256.
- Device-independent CPU-drawn coordinates (`pinn_seed + 600`), disjoint
  train/val/test, identical across methods, locked test.
- Validation-based selection (method-specific objective); fixed-budget final
  step also reported.
- Frozen PINN; coupled/graph-attached source.

## 3. Frozen analyses (registered before results)

1. **H1:** median relative change in `pde_global_relative_l2` ≤ −0.10 and at
   least `N−1` checkpoints improve (now 5/6).
2. **H2:** median `Δfield` ≤ +0.003 and 90% bootstrap CI upper ≤ +0.006.
3. **H3 (secondary):** median relative `u_xx` change ≤ 0.
4. **Sign test:** exact two-sided at `N=6`; all six improving gives
   `p = 0.03125`.
5. **Field-margin sensitivity:** H2 at margins 0.0015, 0.003, 0.006.
6. **Baseline-residual association:** Spearman correlation between each
   checkpoint's Standard PDE global residual and its `ΔPDE`, per family.
   Exploratory at `N=6`.
7. **Initialization spread:** max−min of the three alignment-level `ΔPDE`.
8. **Fixed-budget sensitivity:** final 2000-step aligner, all families.

## 4. Artifact separation

R14.2 and R14.4 primary artifacts are frozen. R14.5 writes:

- `runs/r14_replication/{family}/analysis_n6/`
- `runs/r14_replication/statistics/*_n6.json`
- `docs/r14_5_results.md`

## 5. Decision rules

- Family success = H1 ∧ H2, unchanged.
- The N=6 sign test is reported as confirmatory only if the direction is
  consistent; it does not replace the effect/non-inferiority criteria.
- Families are not pooled.
- No coefficient tuning, no new objective, no combined method.

## 6. Non-goals

- No change to `λ=0.01`, the field margin, or the analysis rules after seeing
  R14.5 test results.
- No architecture or intervention-layer sweep (separate R14.7).
- No derivative/MMD/combined objective (separate R14.6, and only if
  justified).
