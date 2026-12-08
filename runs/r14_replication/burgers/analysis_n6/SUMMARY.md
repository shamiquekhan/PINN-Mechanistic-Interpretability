# R14.4 burgers independent-checkpoint analysis

Checkpoints: 6 · alignment inits: 3 (averaged) · missing runs: 0

## Per-checkpoint paired effects (PDE-reweighted − Standard)

| Seed | Δ field | Δ PDE (rel) | Δ u_xx (rel) |
| --- | --- | --- | --- |
| 7 | -0.0009 | -17.21% | -14.49% |
| 11 | -0.0023 | -12.71% | -14.98% |
| 22 | +0.0003 | -18.15% | -9.60% |
| 33 | -0.0001 | -6.98% | -5.98% |
| 42 | -0.0005 | -10.19% | -4.41% |
| 123 | +0.0019 | -3.80% | -5.21% |

## Checkpoint-level summary

| Endpoint | Median | Min | Max | 90% bootstrap CI |
| --- | --- | --- | --- | --- |
| Δ field | -0.0003 | -0.0023 | +0.0019 | [-0.0014, +0.0007] |
| Δ PDE rel | -11.45% | -18.15% | -3.80% | [-17.21%, -6.98%] |
| Δ u_xx rel | -7.79% | -14.98% | -4.41% | — |

## Hypothesis outcomes

- **H1:** PASS (median ΔPDE -11.45%, 6/6 improve; sign p=0.03125).
- **H2:** PASS (median Δfield -0.0003, CI upper +0.0007).
- **H3:** supported.
- **Overall:** SUCCESS.

## PDE-off ablation

- median ΔPDE +0.43%, median Δfield +0.0000, 0/6 improve PDE.

## Secondary distribution endpoints

- median Δexcess Mahalanobis -0.0016
- median Δconditional target distance +0.0009

Positive Δfield = worse field fidelity; negative ΔPDE = improvement.
