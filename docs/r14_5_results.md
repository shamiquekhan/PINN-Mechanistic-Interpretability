# R14.5 — N=6 robustness replication (full results)

**Status:** executed. One new independently trained PINN per family (seed 33)
was added to the R14.2/R14.4 cohorts, using the frozen seed-7 recipes. No
treatment, coefficient or metric was changed.
**Protocol:** `docs/r14_5_protocol.md` (pre-registered before seed-33 training).
**Artifacts:** `runs/r14_replication/{family}/analysis_n6/`,
`runs/r14_replication/statistics/*_n6.json`.

## 1. New checkpoints (seed 33)

| Family | Field error | PDE global | BC max | IC max | Gate | Best step |
| --- | --- | --- | --- | --- | --- | --- |
| Burgers | 0.0914 | 0.0813 | 0.1171 | 0.1618 | PASS | 3999 |
| Poisson | 0.0366 | 0.0327 | 0.1597 | n/a | PASS | 3999 |
| Allen-Cahn | 0.0635 | 0.0632 | 0.0843 | 0.1245 | PASS | 3999 |

27 new matched alignment runs (3 families × 9), 0 failed, frozen PINN,
coupled source, identical coordinates.

## 2. Per-family N=6 outcomes

| Family | Median ΔPDE | 90% CI | Improve | Median Δfield | 90% CI field | H1 | H2 | Overall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers | **−11.45%** | [−17.21, −6.98]% | 6/6 | −0.0003 | [−0.0014, +0.0007] | pass | pass | **SUCCESS** |
| Poisson | −7.74% | [−11.79, −4.41]% | 6/6 | +0.0018 | [−0.0009, +0.0076] | fail | fail | **TRADE-OFF** |
| Allen-Cahn | −0.54% | [−0.91, −0.20]% | 6/6 | +0.0000 | [−0.0000, +0.0000] | fail | pass | **NEUTRAL** |

Exact two-sided sign test: 6/6 improvements in every family →
**p = 0.03125**. This is the first conventional-threshold sign-test result,
but the effect/non-inferiority criteria remain the primary decision rules.

PDE-off ablation at N=6: Burgers +0.43%, Poisson +1.58%, Allen-Cahn +0.04%;
0/6 improve in every family → the PDE term is responsible.

## 3. N=5 → N=6 comparison

| Family | N=5 median ΔPDE | N=6 median ΔPDE | N=5 field CI upper | N=6 field CI upper | N=5 sign p | N=6 sign p |
| --- | --- | --- | --- | --- | --- | --- |
| Burgers | −12.71% | −11.45% | +0.00186 | **+0.00067** | 0.0625 | **0.03125** |
| Poisson | −7.47% | −7.74% | +0.01297 | +0.00765 | 0.0625 | 0.03125 |
| Allen-Cahn | −0.53% | −0.54% | +0.00006 | +0.00005 | 0.0625 | 0.03125 |

The added checkpoint tightens the Burgers interval and moves the strict-margin
question:

| Family | Pass at 0.0015 | Pass at 0.003 | Pass at 0.006 |
| --- | --- | --- | --- |
| Burgers | **yes (N=6)** | yes | yes |
| Poisson | no | no | no |
| Allen-Cahn | yes | yes | yes |

The N=5 Burgers strict-margin failure was a small-sample artifact; at N=6 the
90% CI upper is +0.00067, inside even the strict margin. This is the main
uncertainty resolved by R14.5.

## 4. Baseline-residual association (pre-registered, exploratory)

Spearman correlation between each checkpoint's Standard PDE global residual
and its ΔPDE:

| Family | ρ | p | Reading |
| --- | --- | --- | --- |
| Burgers | **−0.943** | 0.0048 | higher baseline residual → larger PDE improvement |
| Poisson | +0.257 | 0.62 | no association |
| Allen-Cahn | −0.771 | 0.072 | weak direction, effect tiny |

At N=6 the Burgers association is nominally significant, but it is an
observational association across six checkpoints, not a causal claim.

## 5. Initialization spread

Within-checkpoint max−min of the initialization-level ΔPDE:

| Family | Median spread | Max spread |
| --- | --- | --- |
| Burgers | 3.74 pp | 40.87 pp (seed 22) |
| Poisson | 1.44 pp | 5.52 pp |
| Allen-Cahn | 0.21 pp | 1.02 pp |

The Burgers seed-22 alignment tail remains the largest initialization effect.
It is retained in the primary analysis; the checkpoint-level result is robust
to it (the median remains −11.45%).

## 6. Fixed-budget sensitivity

| Family | Selected ΔPDE | Fixed-budget ΔPDE | Selected Δfield | Fixed-budget Δfield |
| --- | --- | --- | --- | --- |
| Poisson | −7.74% | −7.12% | +0.0018 | +0.0022 |
| Allen-Cahn | −0.54% | −1.07% | +0.0000 | −0.0000 |
| Burgers | −11.45% | N=5: −13.33% | −0.0003 | N=5: −0.0002 |

Burgers N=6 fixed-budget is not available because the five R14.2 runs predate
the `test_final_budget` field; the separately validated N=5 fixed-budget rerun
is reported. Poisson and Allen-Cahn are unchanged at the common 2000-step
budget.

## 7. Interpretation

- **Burgers is a robust positive result at N=6.** It passes H1 and H2, the
  sign test crosses the conventional threshold, and the field interval is
  inside the strict sensitivity margin.
- **Poisson is a reproducible trade-off.** Every checkpoint improves the PDE
  residual, but the median effect is below the pre-registered 10% threshold
  and field non-inferiority fails (CI upper +0.0076, driven by seed 123).
- **Allen-Cahn is a clean null.** Sub-1% PDE change, field unchanged.
- **The family-dependent pattern is stable from N=5 to N=6.** No family
  changed its qualitative verdict.

## 8. Remaining uncertainties

- N=6 is the minimum for a conventional sign test; the field non-inferiority
  interval is still wide in Poisson.
- One architecture per family, one intervention layer, one coefficient
  (`λ=0.01`).
- The baseline-residual association is observational.
- Burgers N=6 fixed-budget requires re-running the five R14.2 checkpoints; the
  N=5 result is consistent and is reported instead.
- No derivative/MMD/combined objective (R14.6), no architecture/layer sweep
  (R14.7).
