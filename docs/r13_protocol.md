# R13 protocol — physics-faithful causal alignment

**Status:** registered extension; R12 frozen at `83e54e5`
(tag `r12-fidelity-completed-83e54e5`).
**Purpose:** determine whether the R12 PDE-residual gap is a genuine property
of the intervention or an artifact of how derivatives are computed through
the intervention. No new alignment objective is implemented until that audit
passes.

## Questions

1. Does full-donor replacement reproduce the direct source-parameter field
   **and its first/second derivatives**?
2. Does no-swap reproduce the target field and derivatives?
3. Do autograd derivatives agree with analytic derivatives on a synthetic
   function and with finite differences on the PINN field?
4. Which residual component (time, advection, diffusion, forcing) carries any
   discrepancy?
5. Does the R12 residual gap survive once source and target share the same
   differentiable coordinates?

## Hypotheses

- **H13.1 (autograd integrity).** The full-donor and no-swap controls match
  the direct/target field and all reported derivatives. If they do not, the
  R12 residual conclusion is provisional.
- **H13.2 (source-graph coupling).** The source activation must depend on the
  same coordinate tensor as the target for the intervened field's
  derivatives to be meaningful. Detaching the source branch is expected to
  produce correct field values but incorrect derivatives.
- **H13.3 (residual decomposition).** Any residual gap is localized to
  specific derivative terms, not a uniform scaling artifact.

## Scope of the first block

Poisson tanh seed 7, Burgers Fourier seed 7, and Allen-Cahn Fourier seed 7,
using the frozen R11 checkpoints and tagged `audit` aligners. No retraining
of PINNs or aligners in the audit.

## Separation

R13 artifacts live under `runs/r13_physics_fidelity/`. R11 and R12 artifacts
are not modified. A failed audit blocks the new-objective work and forces a
revision of the R12 fidelity claim.
