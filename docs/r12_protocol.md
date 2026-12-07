# R12 protocol — intervention fidelity and physical counterfactual validation

**Status:** registered extension, separate from R11.
**R11 frozen commit:** `fe0ce84` (tag `r11-completed-fe0ce84`).
**Purpose:** test whether the R11 DAS interventions are *faithful* to the
parameter-conditioned PINN's natural computation and whether they remain in a
plausible activation region.

## Scientific question

Can intervention-trained distributed subspaces recover parameter-dependent
physical counterfactuals in PINNs, and under what conditions are those
representations interventionally faithful?

## Hypotheses

- **H12.1 (direct-input fidelity).** A successful DAS intervention should
  agree with the natural forward pass that receives the source parameter at
  the same coordinates. If DAS is much worse than the direct input swap, the
  hidden-state intervention is not reproducing the model's natural
  parameter-dependent computation.
- **H12.2 (physical validity).** The DAS field should match the independent
  reference field and have a small residual under the source-parameter PDE
  operator. Direct-input and DAS residuals are reported separately.
- **H12.3 (distributional fidelity).** DAS-intervened activations should not
  be grossly out of distribution relative to natural activations. We measure
  norm distance, Mahalanobis distance, nearest-neighbour distance, and a
  natural-vs-intervened classifier.
- **H12.4 (intervention path).** Interpolating the exchanged subspace from
  alpha=0 to alpha=1 should produce a physically interpretable path toward
  the source-parameter reference, not an abrupt off-manifold jump.

All four can fail. A failure of H12.1 changes the interpretation of R11: a
DAS win over reconstruction bases is not enough if it does not reproduce the
model's own parameter-dependent computation.

## Scope of the first block

- Substrates: Poisson tanh seed 7, Burgers Fourier seed 7, and Allen-Cahn
  Fourier seed 7, using the existing R11 checkpoints and tagged `audit`
  aligners.
- The direct-input comparison is implemented in
  `experiments/r12_input_counterfactuals.py`.
- The distribution audit is implemented in
  `experiments/r12_distribution_audit.py`.
- The intervention-path sweep is implemented in
  `experiments/r12_intervention_path.py`.

## Separateness from R11

R12 does not modify or overwrite R11 reports. New artifacts live in
`runs/r12_fidelity/`. R11's confirmatory verdict, replication, Allen-Cahn
extension, and rowspace audit remain the historical record.
