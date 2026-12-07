# R11 statistical decisions

Registered before the confirmatory matrix (see docs/r11_preregistration.md).

- Replication unit: parameter instance / PINN checkpoint, not spatial point.
- Test pairs: all ordered pairs of the held-out parameter values.
- Primary endpoint: held-out counterfactual field error normalized by the
  RMS of the held-out reference field (stable at field zeros).
- Paired inference: bootstrap CI across counterfactual pairs; two-sided
  sign-flip randomization p-value (5000 permutations).
- Multiple comparisons: Holm-Bonferroni across DAS vs random, PCA, SAE and
  probe within each PDE/architecture cell.
- Negative controls: no-swap DAS is operative; shuffled-target DAS is
  secondary.
- No test-set tuning of layer, k, stopping epoch, initialization or PDE.
- All seeds and cells are reported; no winner selection.
- Cell verdict codes: R11a (advantage survives Holm, stable subspace,
  negative control fails), R11b (no advantage), R11c (inconclusive).
