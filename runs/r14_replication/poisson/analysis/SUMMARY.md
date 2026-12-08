# R14.4 poisson independent-checkpoint analysis

Checkpoints: 5 · alignment inits: 3 (averaged) · missing runs: 0

## Per-checkpoint paired effects (PDE-reweighted − Standard)

| Seed | Δ field | Δ PDE (rel) | Δ u_xx (rel) |
| --- | --- | --- | --- |
| 7 | +0.0027 | -16.06% | -16.48% |
| 11 | -0.0032 | -2.79% | -2.62% |
| 22 | +0.0023 | -11.79% | -12.48% |
| 42 | -0.0004 | -4.41% | -2.62% |
| 123 | +0.0130 | -7.47% | -7.18% |

## Checkpoint-level summary

| Endpoint | Median | Min | Max | 90% bootstrap CI |
| --- | --- | --- | --- | --- |
| Δ field | +0.0023 | -0.0032 | +0.0130 | [-0.0032, +0.0130] |
| Δ PDE rel | -7.47% | -16.06% | -2.79% | [-16.06%, -2.79%] |
| Δ u_xx rel | -7.18% | -16.48% | -2.62% | — |

## Hypothesis outcomes

- **H1:** FAIL (median ΔPDE -7.47%, 5/5 improve; sign p=0.0625).
- **H2:** FAIL (median Δfield +0.0023, CI upper +0.0130).
- **H3:** supported.
- **Overall:** NOT ESTABLISHED.

## PDE-off ablation

- median ΔPDE +1.51%, median Δfield +0.0005, 0/5 improve PDE.

## Fixed-budget sensitivity (2000 steps)

- median ΔPDE -7.01%, median Δfield +0.0018, H1 fail, H2 fail.

## Secondary distribution endpoints

- median Δexcess Mahalanobis -0.0191
- median Δconditional target distance +0.0024

Positive Δfield = worse field fidelity; negative ΔPDE = improvement.
