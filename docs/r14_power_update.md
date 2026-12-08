# R14 power update

**Status:** prospective update after R14.2/R14.4. Uses checkpoint-level paired
effects; the alignment initializations are nested and are not counted as
independent replications.

Inputs: `runs/r14_replication/statistics/power_update.json`,
`cross_pde_summary.json`.

## 1. Observed checkpoint-level variability

| Family | N | Median ΔPDE | SD(ΔPDE) | Median Δfield | SD(Δfield) |
| --- | --- | --- | --- | --- | --- |
| Burgers | 5 | −12.71% | 0.0581 | −0.0005 | 0.00153 |
| Poisson | 5 | −7.47% | 0.0544 | +0.0023 | 0.00612 |
| Allen-Cahn | 5 | −0.53% | 0.0036 | −0.0000 | 0.00004 |

## 2. Required checkpoints (paired t approximation, 80% power, two-sided α=0.05)

| Family | N for a 10% PDE effect | N for the observed PDE effect | N for observed field non-inferiority |
| --- | --- | --- | --- |
| Burgers | 3 | 2 | not applicable (candidate non-worse) |
| Poisson | 3 | 5 | 55 |
| Allen-Cahn | 1 | 4 | not applicable (effect ≈ 0) |

- **A 10% PDE effect is detectable with about three checkpoints** in
  Burgers/Poisson given the observed between-checkpoint SD.
- **Tight field non-inferiority is the expensive endpoint.** Detecting the
  observed Poisson field change (+0.0023) against its between-checkpoint
  SD (0.0061) would need ≈55 checkpoints. The non-inferiority conclusion is
  therefore descriptive at N=5, not a high-powered test.
- Allen-Cahn's effect is so small that power is not the limiting factor; the
  finding is a genuine null at this coefficient.

## 3. Sign-test power

With `N=5` and all five checkpoints improving, the exact two-sided sign test
gives `p = 0.0625`; the test cannot cross 0.05 at `N=5`. Under a true
improvement rate of 0.9, the power of the all-five-improve rule is ≈0.59.

**A conventional sign-test threshold requires `N ≥ 6`** (all six improving →
`p = 0.03125`). Under a 0.9 true rate, power at `N=6` is ≈0.53; at `N=8` it is
≈0.62. This is a property of the sign test, not a reason to lower the
evidence standard.

## 4. Recommended future cohort sizes

- **PDE effect replication:** `N=6` per family is the minimum for a
  conventional sign-test claim; `N=5` remains adequate for effect
  estimation and direction.
- **Field non-inferiority:** plan for `N≈20–60` if the field SD is ≈0.006 and
  the margin is ≈0.003, unless the effect is truly zero (then the margin is
  easier but still needs power).
- **Do not reuse the old 163-checkpoint planning number.** It was tied to a
  different endpoint and is not justified by these data.

## 5. Consequence for the publication

The current paper can report:

- a successful pre-registered Burgers result;
- a reproducible Poisson trade-off;
- a clean Allen-Cahn null;
- checkpoint-level CIs and an explicit power limitation.

It should not claim a statistically significant universal effect from five
checkpoints, and it should not pool families.
