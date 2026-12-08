# R14.4 burgers independent-checkpoint analysis

Checkpoints: 5 · alignment inits: 3 (averaged) · missing runs: 0

## Per-checkpoint paired effects (PDE-reweighted − Standard)

| Seed | Δ field | Δ PDE (rel) | Δ u_xx (rel) |
| --- | --- | --- | --- |
| 7 | -0.0009 | -17.21% | -14.49% |
| 11 | -0.0023 | -12.71% | -14.98% |
| 22 | +0.0003 | -18.15% | -9.60% |
| 42 | -0.0005 | -10.19% | -4.41% |
| 123 | +0.0019 | -3.80% | -5.21% |

## Checkpoint-level summary

| Endpoint | Median | Min | Max | 90% bootstrap CI |
| --- | --- | --- | --- | --- |
| Δ field | -0.0005 | -0.0023 | +0.0019 | [-0.0023, +0.0019] |
| Δ PDE rel | -12.71% | -18.15% | -3.80% | [-18.15%, -3.80%] |
| Δ u_xx rel | -9.60% | -14.98% | -4.41% | — |

## Hypothesis outcomes

- **H1:** PASS (median ΔPDE -12.71%, 5/5 improve; sign p=0.0625).
- **H2:** PASS (median Δfield -0.0005, CI upper +0.0019).
- **H3:** supported.
- **Overall:** SUCCESS.

## PDE-off ablation

- median ΔPDE +0.63%, median Δfield +0.0000, 0/5 improve PDE.

## Fixed-budget sensitivity (2000 steps)

- median ΔPDE -13.33%, median Δfield -0.0002, H1 pass, H2 pass.

Positive Δfield = worse field fidelity; negative ΔPDE = improvement.
