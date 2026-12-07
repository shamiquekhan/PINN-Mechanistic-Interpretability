# R13 statistical plan

- **Independent unit:** independently trained PINN checkpoint.
- **Within-checkpoint repeats:** counterfactual pairs and DAS
  initializations are repeated measurements.
- **First block:** Poisson tanh seed 7, Burgers Fourier seed 7, Allen-Cahn
  Fourier seed 7. Engineering/validation substrates, not a powered claim.
- **Primary derivative endpoint:** relative \(u_{xx}\) difference between DAS
  and the direct source-parameter forward pass.
- **Secondary endpoints:** field error, \(u_x\), \(u_t\), PDE residual and its
  components, BC/IC error, distribution distance.
- **Paired inference:** aggregate within counterfactual pairs, bootstrap
  confidence intervals, two-sided sign-flip p-values.
- **Derivative audit gate:** must pass before any fidelity ratio is treated as
  a genuine property of the intervention.
- **No test-set tuning:** layer, k, initialization and stopping epoch are
  fixed by the frozen R11 tagged runs.
- **Sample size:** no 163-checkpoint campaign until the audit passes and the
  original power calculation is audited. Current R13 block is explicitly a
  pilot.
