# R13 physics-aware objectives (planned, not implemented before R13.1 passes)

Four methods will be compared within the same checkpoint, test pairs and
operator:

| Method | Objective |
|---|---|
| Standard DAS | R11 interchange objective |
| CL-DAS | interchange + Counterfactual Latent / distribution term |
| PDE-DAS | interchange + field/derivative/PDE/BC/IC terms |
| Combined DAS | interchange + distribution + physics terms |

Definitions:

- **Model target:** the direct source-parameter forward pass \(u_{direct}\).
  This tests whether DAS implements the PINN's own counterfactual.
- **External target:** the independent reference field and its residual under
  the source operator. This tests physical validity.

The two targets must not be conflated. Training only against the external
reference produces a supervised physics-guided latent intervention, which is
a different claim from recovering the PINN's existing computation.

## Loss components

\[
\mathcal L = \lambda_0\mathcal L_{field}
+ \lambda_x\mathcal L_{u_x}
+ \lambda_t\mathcal L_{u_t}
+ \lambda_{xx}\mathcal L_{u_{xx}}
+ \lambda_r\mathcal L_{PDE}
+ \lambda_b\mathcal L_{BC}
+ \lambda_i\mathcal L_{IC}
+ \lambda_d\mathcal L_{dist}.
\]

A residual-only optimum is not acceptable: the field and boundary/initial
constraints must remain active.

## Gate

No new objective is trained until the R13.1 autograd audit passes. The
standard DAS baseline is preserved as a separate method.
