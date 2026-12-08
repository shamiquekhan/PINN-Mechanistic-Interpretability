# R14.5 preliminary robustness summary

**Status:** preliminary N=5 robustness. Superseded by the full N=6 results in
`docs/r14_5_results.md`; this file is retained as the N=5 record.
**Artifact:** `runs/r14_replication/statistics/robustness.json`.
**Scope:** no new training, no new objective, no coefficient tuning.

## 1. Baseline-residual association (exploratory)

For each checkpoint, the source PINN's baseline PDE residual (Standard DAS,
selected test) is compared with the PDE-reweighted effect.

| Family | Baseline PDE median | Median ΔPDE | Spearman ρ | p |
| --- | --- | --- | --- | --- |
| Burgers | 0.419 | −12.71% | **−0.90** | 0.037 |
| Poisson | 1.122 | −7.47% | +0.30 | 0.62 |
| Allen-Cahn | 0.050 | −0.53% | **−0.90** | 0.037 |

Negative ρ means a higher baseline residual is associated with a larger PDE
improvement. Burgers and Allen-Cahn show this direction, Poisson does not.
With `N=5` these are exploratory and should not be reported as established
associations.

## 2. Field-margin sensitivity

The pre-registered primary margin is `δ_u = 0.003` with a 0.006 CI guard.
Sensitivity to stricter/looser margins:

| Family | Median Δfield | CI upper | Pass at 0.0015 | Pass at 0.003 | Pass at 0.006 |
| --- | --- | --- | --- | --- | --- |
| Burgers | −0.0005 | +0.00186 | **no** | yes | yes |
| Poisson | +0.0023 | +0.01297 | no | no | no |
| Allen-Cahn | −0.0000 | +0.00006 | yes | yes | yes |

Burgers passes the pre-registered 0.003 margin but would **fail a stricter
0.0015 margin** because its 90% CI upper bound is +0.00186. The field margin
choice therefore matters for the Burgers claim; this is a disclosed
sensitivity, not a post-hoc change to the primary rule.

## 3. Alignment-initialization spread

Within-checkpoint max−min of the initialization-level ΔPDE:

| Family | Median spread | Max spread |
| --- | --- | --- |
| Burgers | 2.58 pp | 40.87 pp (seed 22) |
| Poisson | 1.71 pp | 5.52 pp |
| Allen-Cahn | 0.18 pp | 1.02 pp |

Burgers has the largest initialization sensitivity, concentrated in seed 22
(one init does not improve). This is retained in the primary analysis and is a
reason to keep reporting per-initialization effects.

## 4. Numerical stability

All evaluated runs across the three families are finite in field, PDE and
derivative metrics (`all_finite = true`). No run was dropped for instability.

## 5. Consequences for the publication

- Report Burgers as a pre-registered success at `δ_u=0.003`, with the explicit
  note that a stricter 0.0015 margin would fail.
- Report Poisson as a trade-off that fails all tested field margins.
- Report Allen-Cahn as a neutral null.
- Keep the baseline-residual association exploratory only.
- Keep the per-initialization spread visible; do not report only checkpoint
  medians.
