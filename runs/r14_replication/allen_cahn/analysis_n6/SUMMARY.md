# R14.4 allen_cahn independent-checkpoint analysis

Checkpoints: 6 · alignment inits: 3 (averaged) · missing runs: 0

## Per-checkpoint paired effects (PDE-reweighted − Standard)

| Seed | Δ field | Δ PDE (rel) | Δ u_xx (rel) |
| --- | --- | --- | --- |
| 7 | +0.0000 | -0.94% | -0.10% |
| 11 | -0.0000 | -0.01% | -0.00% |
| 22 | -0.0000 | -0.20% | -0.15% |
| 33 | +0.0000 | -0.91% | -0.26% |
| 42 | +0.0001 | -0.56% | +0.42% |
| 123 | -0.0000 | -0.53% | -0.14% |

## Checkpoint-level summary

| Endpoint | Median | Min | Max | 90% bootstrap CI |
| --- | --- | --- | --- | --- |
| Δ field | +0.0000 | -0.0000 | +0.0001 | [-0.0000, +0.0000] |
| Δ PDE rel | -0.54% | -0.94% | -0.01% | [-0.91%, -0.20%] |
| Δ u_xx rel | -0.12% | -0.26% | +0.42% | — |

## Hypothesis outcomes

- **H1:** FAIL (median ΔPDE -0.54%, 6/6 improve; sign p=0.03125).
- **H2:** PASS (median Δfield +0.0000, CI upper +0.0000).
- **H3:** supported.
- **Overall:** NOT ESTABLISHED.

## PDE-off ablation

- median ΔPDE +0.04%, median Δfield +0.0000, 0/6 improve PDE.

## Fixed-budget sensitivity (2000 steps)

- median ΔPDE -1.07%, median Δfield -0.0000, H1 fail, H2 pass.

## Secondary distribution endpoints

- median Δexcess Mahalanobis +0.0001
- median Δconditional target distance -0.0000

Positive Δfield = worse field fidelity; negative ΔPDE = improvement.
