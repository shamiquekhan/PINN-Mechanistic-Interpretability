# R13 results — autograd integrity and calibrated fidelity

**Status:** R13.0/R13.1 complete; R13.2/R13.3 first block complete.
**R12 frozen at:** `83e54e5` (tag `r12-fidelity-completed-83e54e5`).
**Artifacts:** `runs/r13_physics_fidelity/`; machine summary
`runs/r13_physics_fidelity/RESULTS.md`.
**Grounding:** `python scripts/check_r13_grounded.py` (PASS).

## 1. R13.1 autograd gate: PASS

| Run | Full-donor derivative max | No-swap derivative max | Synthetic max | FD | Gate |
| --- | --- | --- | --- | --- | --- |
| Poisson tanh | 0.000 | 0.000 | 0.000 | pass | PASS |
| Burgers Fourier | 0.000 | 0.000 | 0.000 | pass | PASS |
| Allen-Cahn Fourier | 0.000 | 0.000 | 0.000 | pass | PASS |

Full-donor replacement reproduces the direct source-parameter field and its
first/second derivatives exactly; no-swap reproduces the target exactly;
synthetic analytic derivatives match; finite differences agree with autograd
at the well-conditioned step. The derivative path is therefore trustworthy.

## 2. The R12 residual gap is not an autograd artifact

Per-example normalized PDE residual (mean):

| Run | Direct | DAS coupled source | DAS detached source | R12 reported |
| --- | --- | --- | --- | --- |
| Poisson tanh | 0.042 | 4.564 | 3.864 | 3.864 |
| Burgers Fourier | 0.244 | 0.736 | 0.889 | 0.889 |
| Allen-Cahn Fourier | 0.045 | 0.054 | 0.052 | 0.052 |

The detached-source column reproduces the R12 numbers exactly. Coupling the
source branch to the same differentiable coordinates changes the residual
(Poisson worse, Burgers better) but does **not** remove the gap. The large
residual is a genuine property of the intervened field, not a derivative-
graph implementation error.

## 2a. R13.5.0 baseline reconciliation: PASS

The three Poisson residual values were all reproduced exactly under one
canonical evaluator:

| Source | Value | Aligner | Source path | Reconstructed |
| --- | --- | --- | --- | --- |
| R12 headline | 3.864 | init 2 | detached | 3.864 |
| R13.1 coupled | 4.564 | init 2 | coupled | 4.564 |
| R13.4 standard | 2.477 | init 0 | detached | 2.477 |

The apparent discrepancy is fully explained by aligner initialization (init 0
vs init 2) and source-graph coupling (detached vs coupled), not by a metric or
operator mismatch. Residual values are strongly initialization-dependent:
init 0/1/2 detached residuals are 2.477 / 5.895 / 3.864. Future objective
comparisons must report the median across initializations and state the source
path. Details: `docs/r13_residual_reconciliation.md`.

## 3. R13.3 derivative-level fidelity

Relative difference between the coupled DAS field and the direct input
counterfactual:

| Run | Field | u_x | u_t | u_xx |
| --- | --- | --- | --- | --- |
| Poisson tanh | 0.070 | 0.092 | -- | 0.122 |
| Burgers Fourier | 0.073 | 0.166 | 0.220 | 0.241 |
| Allen-Cahn Fourier | 0.013 | 0.033 | 0.127 | 0.060 |

Field agreement is 1–7%, but derivative agreement degrades with order. Burgers
is the worst (u_xx 24%); Allen-Cahn is the best (u_xx 6%) but is a causal
null. This is the differential-fidelity gap: a field-level match does not
imply a derivative-level match.

## 4. R13.2 calibrated distribution

| Run | Natural-natural Mahalanobis | DAS Mahalanobis | Excess | Natural-natural NN | DAS NN | Cond. source | Cond. target |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Poisson tanh | 2.12 | 6.51 | 4.39 | 0.108 | 2.889 | 0.216 | 0.261 |
| Burgers Fourier | 3.41 | 4.21 | 0.80 | 0.778 | 1.452 | 0.156 | 0.113 |
| Allen-Cahn Fourier | 3.39 | 3.93 | 0.54 | 0.750 | 1.238 | 0.098 | 0.088 |

The natural-to-natural baseline is essential: the raw Mahalanobis numbers
were not interpretable without it. Poisson shows a large excess shift; Burgers
and Allen-Cahn show moderate shifts. Conditional distances reveal a further
issue: Poisson DAS is closer to the natural source state (0.216 vs 0.261),
but Burgers and Allen-Cahn DAS remain closer to the target state
(0.113 vs 0.156; 0.088 vs 0.098). The intervention does not fully move the
activation toward the source representation in those families.

## 5. Decision

**R13.1 gate PASS.** The R12 residual gap is genuine; it is not explained by
detaching the source branch or by an autograd error. R12's conclusion stands
and is now stronger:

- DAS is field-level close to the direct parameter counterfactual.
- It is not derivative-level or distributionally faithful in Poisson and
  Burgers.
- Allen-Cahn is closer on derivatives and distribution but has no causal
  specificity advantage.

No new alignment objective is justified as a fix for a measurement artifact;
a new objective would be a genuine method change. R13.4/R13.5 should therefore
be evaluated as a method contribution, not as a correction of a bug.

## 6. Scope

One seed per family; Poisson tanh, Burgers Fourier, Allen-Cahn Fourier. The
gate is deterministic and does not depend on seed averaging. The distribution
and derivative tables are pilot-scale and descriptive.

## 7. R13.4 pilot — distribution-regularized DAS

One exploratory sweep on Poisson tanh seed 7, one alignment initialization per
lambda. The standard row uses **aligner init 0**, not the R12 headline init 2;
the 2.477 vs 3.864 difference is reconciled in
`docs/r13_residual_reconciliation.md` and is caused by initialization, not a
metric change. `lambda_dist` multiplies a Mahalanobis penalty on the intervened
activation, estimated from training activations.

| lambda_dist | Field error | Agreement with direct | PDE residual | Mahalanobis | NN |
| --- | --- | --- | --- | --- | --- |
| 0 (standard, R11 audit init) | 0.056 | 0.051 | 2.477 | 6.556 | 2.913 |
| 0.01 | 0.059 | 0.053 | 7.317 | 5.951 | 2.810 |
| 0.1 | 0.079 | 0.064 | 1.728 | 3.555 | 2.210 |
| 1.0 | 0.123 | 0.114 | 3.554 | 3.026 | 1.852 |

The sweep is not monotonic. Lambda 0.1 reduces distribution distance and the
PDE residual at a field-accuracy cost; lambda 0.01 worsens the residual in
this single run, and lambda 1.0 over-regularizes. This is a pilot, not a
selected method. A proper comparison needs multiple alignments, seeds and a
preregistered selection rule. Artifact:
`runs/r13_physics_fidelity/objectives/cl_pilot/`.

The qualitative trade-off is the useful result: distribution regularization
can move the activation back toward the natural manifold, but it does not
automatically improve differential/physical fidelity, and it can degrade the
field counterfactual.

## 8. R13.5.1 derivative-aware DAS pilot

Implemented a separate derivative-aware objective that matches the direct
source-parameter PINN's field and derivatives. Standard DAS is unchanged.

Median over three alignment initializations, lambda = 1.0:

| Cell | Method | Field | u_x | u_t | u_xx | PDE residual |
| --- | --- | --- | --- | --- | --- | --- |
| Poisson | Standard | 0.0567 | 0.0653 | -- | 0.1114 | 4.564 |
| Poisson | Derivative | 0.0679 | 0.0641 | -- | 0.1025 | 2.322 |
| Burgers | Standard | 0.0481 | 0.1082 | 0.1537 | 0.1953 | 0.736 |
| Burgers | Derivative | 0.0594 | 0.0752 | 0.0803 | 0.1419 | 1.157 |
| Allen-Cahn | Standard | 0.0317 | 0.0249 | 0.1107 | 0.0465 | 0.054 |
| Allen-Cahn | Derivative | 0.0321 | 0.0183 | 0.0502 | 0.0386 | 0.136 |

Derivative fidelity improves in all three cells, with good initialization
stability. Field error is modestly worse in Poisson/Burgers. The per-example
PDE residual improves in Poisson but worsens in Burgers and Allen-Cahn.
Against a matched random control, derivative-DAS has better field/derivative
agreement in all three, but the Burgers PDE residual is worse than random
(1.157 vs 0.739). This is a genuine multi-objective trade-off, not a
universal method win. Details: `docs/r13_derivative_das.md`.

## 9. R13.5.2 distribution-aware DAS pilot

Two separately labelled methods were tested: a CL-inspired centroid
regularizer and a conditional RBF-MMD comparator. Standard DAS remains frozen.

Poisson weight sweep (init 1200):

| Method | lambda | Field | u_xx | PDE residual | Mahalanobis | Cond. source |
| --- | --- | --- | --- | --- | --- | --- |
| Standard | 0 | 0.0567 | 0.1104 | 3.864 | 6.555 | 0.2155 |
| CL | 0.05 | 0.0620 | 0.0998 | 12.318 | 5.931 | 0.1748 |
| CL | 0.1 | 0.2025 | 0.3666 | 24.542 | 4.288 | 0.2903 |
| MMD | 0.1 | 0.0638 | 0.0970 | 3.025 | 5.617 | 0.1606 |
| MMD | 0.5 | 0.0676 | 0.0947 | 1.711 | 4.791 | 0.1302 |
| MMD | 1.0 | 0.0726 | 0.0963 | 1.601 | 4.243 | 0.1136 |

MMD 0.5 over two initializations reduces distribution distance, conditional
source distance and the PDE residual at a modest field cost. CL 0.05 improves
derivative/distribution metrics but badly degrades the PDE residual; larger CL
weights destroy the field.

Across families at CL 0.05 / MMD 0.5:

| Cell | Method | Field | u_xx | PDE residual | Mahalanobis | Cond. source |
| --- | --- | --- | --- | --- | --- | --- |
| Poisson | Standard | 0.0567 | 0.1104 | 3.864 | 6.555 | 0.2155 |
| Poisson | CL 0.05 | 0.0620 | 0.0998 | 12.318 | 5.931 | 0.1748 |
| Poisson | MMD 0.5 | 0.0676 | 0.0947 | 1.711 | 4.791 | 0.1302 |
| Burgers | Standard | 0.0481 | 0.2314 | 0.889 | 4.206 | 0.1562 |
| Burgers | CL 0.05 | 0.0685 | 0.7454 | 0.833 | 3.670 | 0.1881 |
| Burgers | MMD 0.5 | 0.0687 | 0.7444 | 0.830 | 3.670 | 0.1879 |
| Allen-Cahn | Standard | 0.0317 | 0.0705 | 0.052 | 3.926 | 0.0976 |
| Allen-Cahn | CL 0.05 | 0.0319 | 0.7303 | 1.362 | 3.681 | 0.1315 |
| Allen-Cahn | MMD 0.5 | 0.0319 | 0.7300 | 1.441 | 3.681 | 0.1315 |

Distribution distance improves in all three cells, but model-faithful
derivative fidelity collapses in Burgers and Allen-Cahn, and the conditional
distance to the source worsens there. The gate is not passed as a universal
method. MMD on Poisson is a promising trade-off; CL is not competitive at
these weights. Details: `docs/r13_distribution_das.md`.
