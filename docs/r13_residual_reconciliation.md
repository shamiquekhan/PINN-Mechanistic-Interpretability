# R13.5.0 — Poisson residual reconciliation

**Status:** PASS. All three historical values are reproduced exactly under one
canonical evaluator when the aligner initialization and source-branch path are
matched.

## The three values

| Source | Reported value | Aligner | Source path | Reconstructed | Match |
| --- | --- | --- | --- | --- | --- |
| R12 headline | 3.864 | init 2 | detached | 3.864 | exact |
| R13.1 coupled audit | 4.564 | init 2 | coupled | 4.564 | exact |
| R13.4 "standard" pilot | 2.477 | init 0 | detached | 2.477 | exact |

The canonical evaluator uses the same checkpoint
(`poisson_tanh_seed7`), the same counterfactual test pairs (12 pairs, 8
coordinates each), the same PDE operator, the same dtype/device and the same
aggregation (`mean_i(||r_i|| / ||u_i||)`).

## Classification

- **2.477 vs 3.864** is an **aligner-initialisation difference**: the R13.4
  standard row used init 0, while the R12 headline selected the median-field
  init 2. The R12 per-init table already contains init 0 = 2.477 and init 2 =
  3.864.
- **3.864 vs 4.564** is a **source-graph difference** on the same init 2:
  detached source versus coupled source. This is the R13.1 autograd-audit
  comparison.
- **No metric-definition or evaluator mismatch remains.**

## Initialisation variability

The residual is strongly initialization-dependent even on the same checkpoint
and pairs:

| Init | Detached | Coupled |
| --- | --- | --- |
| 0 | 2.477 | 2.902 |
| 1 | 5.895 | 7.275 |
| 2 | 3.864 | 4.564 |

This is why a single-init "standard" row is not a stable baseline. Future
objective comparisons must report the median across initializations, not
`init_0` by convenience, and must state the source path.

## Raw residual information

`runs/r13_physics_fidelity/reconciliation/comparison.csv` stores, per init and
source path:

- field error versus reference;
- agreement with the direct source-parameter forward pass;
- per-example relative residual mean (the headline convention);
- global relative L2;
- signed raw mean, raw mean squared residual, RMS;
- L2 numerator and denominator.

The signed raw mean residual is small because positive and negative
contributions cancel spatially (roughly -0.013 to 0.037 across paths), but the
raw mean squared residual is about 0.89 and the RMS is about 0.94. The
global L2 numerator/denominator is about 85/64. The per-example relative mean
is large because the denominator is small at some evaluation points. This is a
real property of the Poisson residual, not a units error, and it is why the
per-example normalisation must be stated explicitly. This is a real property of the Poisson
residual, not a units error, and it is why the per-example normalisation must
be stated explicitly.

The full JSON includes the component decomposition (`uxx`, `forcing`, total),
full-donor and no-swap checks, and per-init results.

## Gate

**PASS.** The standard DAS baseline is reproducible under one explicitly
defined evaluation protocol. Historical values remain valid; the apparent
discrepancy was a reporting/provenance difference, not a numerical error.

## Consequence for R13.5

Future objective comparisons must state the aligner initialization and source
path. Do not compare an init-0 pilot against an init-2 headline as though they
were the same baseline. The canonical evaluator is
`causal_alignment/residual_metrics.py`; the reconciliation runner is
`experiments/r13_residual_reconciliation.py`.
