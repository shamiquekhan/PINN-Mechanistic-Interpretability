# R14.2 Burgers independent-checkpoint analysis

Checkpoints: 5 · alignment inits per checkpoint: 3 (averaged before inference) · missing runs: 0

## Per-checkpoint paired effects (PDE-reweighted − Standard)

| Seed | Δ field | Δ PDE (rel) | Δ u_xx (rel) | Δ PDE/ex (rel) |
| --- | --- | --- | --- | --- |
| 7 | -0.0009 | -17.21% | -14.49% | -15.26% |
| 11 | -0.0023 | -12.71% | -14.98% | +23.07% |
| 22 | +0.0003 | -18.15% | -9.60% | -3.86% |
| 42 | -0.0005 | -10.19% | -4.41% | +1.51% |
| 123 | +0.0019 | -3.80% | -5.21% | -6.08% |

## Checkpoint-level summary

| Endpoint | Median | Min | Max | 90% CI (bootstrap) |
| --- | --- | --- | --- | --- |
| Δ field (absolute) | -0.0005 | -0.0023 | +0.0019 | [-0.0023, +0.0019] |
| Δ PDE (relative) | -12.71% | -18.15% | -3.80% | [-18.15%, -3.80%] |
| Δ u_xx (relative) | -9.60% | -14.98% | -4.41% | — |

## Hypothesis outcomes

- **H1 physical consistency:** PASS — median ΔPDE -12.71%, 5/5 checkpoints improve; sign-test p = 0.0625.
- **H2 field non-inferiority:** PASS — median Δfield -0.0005, 90% CI upper +0.0019 (margin +0.0030, CI guard +0.0060).
- **H3 differential (secondary):** supported — median Δu_xx -9.60%.
- **Overall (H1 ∧ H2):** SUCCESS.

## PDE-off ablation (candidate = pde_off)

- Median ΔPDE +0.63%, median Δfield +0.0000, 0/5 improve PDE.

## Secondary distribution endpoints (candidate − standard)

- Median Δexcess Mahalanobis: +0.0007 (positive = further from the natural manifold).
- Median Δconditional distance to target: +0.0010 (positive = further from the target distribution).
- Reported for transparency; not part of the H1/H2 decision.

## Validation selection

| Mode | Median selected step | Range | Selected at step 0 |
| --- | --- | --- | --- |
| standard_raw | 1000 | 250–1999 | 0 |
| pde_norm | 1250 | 250–1999 | 0 |
| pde_off | 1000 | 250–1999 | 0 |

## Robustness sensitivity (post hoc; not the pre-registered primary)

- Init-median aggregation: median ΔPDE -13.39%, median Δfield -0.0006; H1 pass, H2 pass.
- Leave-one-checkpoint-out (init-mean primary aggregation):
  - drop seed 7: median ΔPDE -11.45%, median Δfield -0.0001.
  - drop seed 11: median ΔPDE -13.70%, median Δfield -0.0001.
  - drop seed 22: median ΔPDE -11.45%, median Δfield -0.0007.
  - drop seed 42: median ΔPDE -14.96%, median Δfield -0.0003.
  - drop seed 123: median ΔPDE -14.96%, median Δfield -0.0007.

Positive Δfield = worse field fidelity. Negative ΔPDE/Δu_xx = improvement. Three alignment initializations are nested, not independent PINN seeds.
