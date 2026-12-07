# R13.5.2 — distribution-aware DAS

**Status:** pilot complete for three families; second initialization running
for the MMD variant. Standard DAS remains frozen.

## Methods

Two separately labelled methods:

1. **CL-inspired centroid regularization.** Not claimed to be an exact
   reproduction of the published Counterfactual Latent objective. The
   intervened activation is pulled toward the mean natural source activation
   \(h_s\), with a configurable weight.
2. **Conditional MMD.** An RBF-kernel MMD between intervened activations and
   natural source activations, computed within source-parameter quantile bins
   (four bins), with the median-distance bandwidth.

Both keep the R11 field + PDE objective. The MMD variant also keeps the small
base CL term. The source branch is detached for these distribution objectives
(no derivative target is being trained here).

## Poisson weight sweep (init 1200)

| Method | lambda | Field | Agreement | u_xx | PDE residual | Mahalanobis | Cond. source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | 0 | 0.0567 | 0.0508 | 0.1104 | 3.864 | 6.555 | 0.2155 |
| CL | 0.05 | 0.0620 | 0.0497 | 0.0998 | 12.318 | 5.931 | 0.1748 |
| CL | 0.1 | 0.2025 | 0.1993 | 0.3666 | 24.542 | 4.288 | 0.2903 |
| CL | 0.5 | 0.3138 | 0.3413 | 0.6077 | 8.993 | 2.841 | 0.3382 |
| MMD | 0.1 | 0.0638 | 0.0502 | 0.0970 | 3.025 | 5.617 | 0.1606 |
| MMD | 0.5 | 0.0680 | 0.0508 | 0.0949 | 1.703 | 4.779 | 0.1299 |
| MMD | 1.0 | 0.0726 | 0.0535 | 0.0963 | 1.601 | 4.243 | 0.1136 |

MMD is the more promising variant: it reduces distribution distance,
conditional distance and the PDE residual at a modest field/agreement cost.
CL at 0.05 improves derivative/distribution metrics but severely degrades the
PDE residual; larger CL weights destroy the field.

## Cross-family pilot (CL 0.05, MMD 0.5)

| Cell | Method | Field | Agreement | u_xx | PDE residual | Mahalanobis | Cond. source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Poisson | Standard | 0.0567 | 0.0508 | 0.1104 | 3.864 | 6.555 | 0.2155 |
| Poisson | CL 0.05 | 0.0620 | 0.0497 | 0.0998 | 12.318 | 5.931 | 0.1748 |
| Poisson | MMD 0.5 | 0.0676 | 0.0505 | 0.0947 | 1.711 | 4.791 | 0.1302 |
| Burgers | Standard | 0.0481 | 0.0468 | 0.2314 | 0.889 | 4.206 | 0.1562 |
| Burgers | CL 0.05 | 0.0685 | 0.0508 | 0.7454 | 0.833 | 3.670 | 0.1881 |
| Burgers | MMD 0.5 | 0.0687 | 0.0510 | 0.7444 | 0.830 | 3.670 | 0.1879 |
| Allen-Cahn | Standard | 0.0317 | 0.0098 | 0.0705 | 0.052 | 3.926 | 0.0976 |
| Allen-Cahn | CL 0.05 | 0.0319 | 0.0085 | 0.7303 | 1.362 | 3.681 | 0.1315 |
| Allen-Cahn | MMD 0.5 | 0.0319 | 0.0086 | 0.7300 | 1.441 | 3.681 | 0.1315 |

The distribution metrics improve, but the model-faithful derivative fidelity
collapses in Burgers and Allen-Cahn (`u_xx` 0.73–0.745 versus 0.23 and 0.07).
The conditional distance to the source even worsens in those two cells
(0.188 vs 0.156; 0.132 vs 0.098). This is a real fidelity trade-off, not a
successful distribution-aware causal alignment.

## Gate assessment

- Calibrated distribution distance: improved in all three cells.
- Counterfactual field: modestly degraded in Poisson/Burgers; preserved in
  Allen-Cahn.
- Differential/model fidelity: destroyed in Burgers and Allen-Cahn.
- Physical residual: improved in Poisson; mixed/worse in Burgers and
  Allen-Cahn.
- **Gate not passed** as a universal method. MMD on Poisson is a promising
  trade-off; CL is not competitive at these weights. The negative result is
  reportable.

## Artifacts

`runs/r13_physics_fidelity/objectives/distribution_das/`:
`*.json`, `summary.json`, `SUMMARY.md`.

## Caveats

- One alignment initialization for most cells; a second MMD initialization is
  in progress.
- CL is a centroid adaptation, not an exact published CL reproduction.
- The source branch is detached; this task does not target derivative
  fidelity.
- Do not select a final coefficient from the test set; the sweep is
  exploratory.
