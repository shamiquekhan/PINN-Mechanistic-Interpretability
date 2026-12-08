# R14.4 poisson independent-checkpoint analysis

Checkpoints: 3 · alignment inits: 3 (averaged) · missing runs: 0

## Per-checkpoint paired effects (PDE-reweighted − Standard)

| Seed | Δ field | Δ PDE (rel) | Δ u_xx (rel) |
| --- | --- | --- | --- |
| 7 | +0.0019 | -6.43% | -5.28% |
| 11 | +0.0043 | -8.05% | -4.82% |
| 22 | +0.0021 | -1.77% | -1.45% |

## Checkpoint-level summary

| Endpoint | Median | Min | Max | 90% bootstrap CI |
| --- | --- | --- | --- | --- |
| Δ field | +0.0021 | +0.0019 | +0.0043 | [+0.0019, +0.0043] |
| Δ PDE rel | -6.43% | -8.05% | -1.77% | [-8.05%, -1.77%] |
| Δ u_xx rel | -4.82% | -5.28% | -1.45% | — |

## Hypothesis outcomes

- **H1:** FAIL (median ΔPDE -6.43%, 3/3 improve; sign p=0.25).
- **H2:** PASS (median Δfield +0.0021, CI upper +0.0043).
- **H3:** supported.
- **Overall:** NOT ESTABLISHED.

## PDE-off ablation

- median ΔPDE +0.77%, median Δfield -0.0000, 0/3 improve PDE.

## Fixed-budget sensitivity (2000 steps)

- median ΔPDE -5.88%, median Δfield +0.0016, H1 fail, H2 pass.

Positive Δfield = worse field fidelity; negative ΔPDE = improvement.
