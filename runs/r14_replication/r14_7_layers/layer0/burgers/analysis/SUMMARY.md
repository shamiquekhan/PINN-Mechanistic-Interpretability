# R14.4 burgers independent-checkpoint analysis

Checkpoints: 3 · alignment inits: 3 (averaged) · missing runs: 0

## Per-checkpoint paired effects (PDE-reweighted − Standard)

| Seed | Δ field | Δ PDE (rel) | Δ u_xx (rel) |
| --- | --- | --- | --- |
| 7 | +0.0027 | -29.49% | -22.21% |
| 33 | +0.0010 | -15.10% | -16.15% |
| 123 | +0.0011 | -13.92% | -3.98% |

## Checkpoint-level summary

| Endpoint | Median | Min | Max | 90% bootstrap CI |
| --- | --- | --- | --- | --- |
| Δ field | +0.0011 | +0.0010 | +0.0027 | [+0.0010, +0.0027] |
| Δ PDE rel | -15.10% | -29.49% | -13.92% | [-29.49%, -13.92%] |
| Δ u_xx rel | -16.15% | -22.21% | -3.98% | — |

## Hypothesis outcomes

- **H1:** PASS (median ΔPDE -15.10%, 3/3 improve; sign p=0.25).
- **H2:** PASS (median Δfield +0.0011, CI upper +0.0027).
- **H3:** supported.
- **Overall:** SUCCESS.

## PDE-off ablation

- median ΔPDE +0.84%, median Δfield +0.0000, 0/3 improve PDE.

## Fixed-budget sensitivity (2000 steps)

- median ΔPDE -15.76%, median Δfield +0.0005, H1 pass, H2 pass.

Positive Δfield = worse field fidelity; negative ΔPDE = improvement.
