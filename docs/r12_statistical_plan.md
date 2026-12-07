# R12 statistical plan

Registered before the fidelity runs.

- **Independent unit:** independently trained PINN checkpoint. Counterfactual
  pairs and alignment initializations are repeated measurements within a
  checkpoint.
- **First block:** Poisson tanh seed 7, Burgers Fourier seed 7, and
  Allen-Cahn Fourier seed 7. These are engineering/validation substrates,
  not a powered multi-PDE claim.
- **Primary fidelity endpoint:** \(E_{\mathrm{agreement}}\), the normalized
  difference between the DAS-intervened field and the direct source-parameter
  forward pass.
- **Secondary endpoints:** \(E_{\mathrm{DAS}}\) and \(E_{\mathrm{direct}}\)
  against the reference; PDE residual under the source operator; boundary and
  initial-condition error where applicable.
- **Paired inference:** per-pair aggregation, bootstrap confidence intervals,
  and two-sided sign-flip randomization p-values.
- **Controls:** full donor, random alignment, shuffled donor, no-swap.
- **No test-set tuning:** layer, k, alignment initialization and stopping
  epoch are fixed by the R11 tagged runs.
- **Distribution audit:** natural vs intervened norm distance, Mahalanobis
  distance with shrinkage covariance, nearest-neighbour distance, and a
  held-out natural-vs-intervened classifier (ROC-AUC and balanced accuracy).
- **Intervention path:** alpha in {0, 0.25, 0.5, 0.75, 1}; report field error,
  PDE residual, activation distance, and model-level agreement at each alpha.
- **Decision rule:** a DAS result is called *interventionally faithful* only
  if it is close to the direct input counterfactual on held-out pairs and does
  not show a gross distribution shift relative to natural activations. If it
  fails, the R11 interpretation is revised rather than defended.
- **Missing runs:** reported explicitly; no seed is silently dropped.
