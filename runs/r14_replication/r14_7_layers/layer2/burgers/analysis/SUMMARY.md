# R14.4 burgers independent-checkpoint analysis

Checkpoints: 3 · alignment inits: 3 (averaged) · missing runs: 0

## Per-checkpoint paired effects (PDE-reweighted − Standard)

| Seed | Δ field | Δ PDE (rel) | Δ u_xx (rel) |
| --- | --- | --- | --- |
| 7 | -0.0027 | -64.27% | -47.31% |
| 33 | +0.0010 | -3.32% | +26.81% |
| 123 | -0.0011 | -25.03% | -13.81% |

## Checkpoint-level summary

| Endpoint | Median | Min | Max | 90% bootstrap CI |
| --- | --- | --- | --- | --- |
| Δ field | -0.0011 | -0.0027 | +0.0010 | [-0.0027, +0.0010] |
| Δ PDE rel | -25.03% | -64.27% | -3.32% | [-64.27%, -3.32%] |
| Δ u_xx rel | -13.81% | -47.31% | +26.81% | — |

## Hypothesis outcomes

- **H1:** PASS (median ΔPDE -25.03%, 3/3 improve; sign p=0.25).
- **H2:** PASS (median Δfield -0.0011, CI upper +0.0010).
- **H3:** supported.
- **Overall:** SUCCESS.

## PDE-off ablation

- median ΔPDE +1.67%, median Δfield +0.0001, 0/3 improve PDE.

## Fixed-budget sensitivity (2000 steps)

- median ΔPDE -25.31%, median Δfield -0.0018, H1 pass, H2 pass.

Positive Δfield = worse field fidelity; negative ΔPDE = improvement.
