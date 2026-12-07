# R13.5.1 — derivative-aware DAS

**Status:** pilot complete with three alignment initializations per cell.
Standard DAS remains frozen and unchanged.

## Objective

\[
\mathcal L = \mathcal L_{\mathrm{interchange}}
+ \lambda_{\mathrm{deriv}}\left(w_uL_u+w_xL_{u_x}+w_tL_{u_t}+w_{xx}L_{u_{xx}}\right)
\]

- \(\mathcal L_{\mathrm{interchange}}\) is the R11 field + PDE + CL objective.
- \(L_\bullet = \mathrm{mean}(\hat u_\bullet-u_{\bullet,\mathrm{direct}})^2 / s_\bullet\),
  with fixed scales estimated from a training batch.
- The target is the **direct source-parameter PINN forward pass**, not the
  numerical reference. This is a model-faithfulness objective.
- The source branch is coupled to the same differentiable coordinate tensor
  (`detach_source=False`); detaching it would make the derivative target
  meaningless.

## Multi-initialization results (lambda = 1.0)

Medians over three alignment initializations:

| Cell | Method | Field | Agreement | u_x | u_t | u_xx | PDE residual |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Poisson | Standard | 0.0567 | 0.0508 | 0.0653 | -- | 0.1114 | 4.564 |
| Poisson | Derivative | 0.0679 | 0.0551 | 0.0641 | -- | 0.1025 | 2.322 |
| Burgers | Standard | 0.0481 | 0.0468 | 0.1082 | 0.1537 | 0.1953 | 0.736 |
| Burgers | Derivative | 0.0594 | 0.0294 | 0.0752 | 0.0803 | 0.1419 | 1.157 |
| Allen-Cahn | Standard | 0.0317 | 0.0098 | 0.0249 | 0.1107 | 0.0465 | 0.054 |
| Allen-Cahn | Derivative | 0.0321 | 0.0070 | 0.0183 | 0.0502 | 0.0386 | 0.136 |

Initialization stability is good: the three-init median ranges are
0.1024–0.1027 (Poisson u_xx), 0.1419–0.1432 (Burgers u_xx) and
0.0385–0.0387 (Allen-Cahn u_xx).

## Matched random control

| Cell | Random field | Random u_xx | Random PDE residual |
| --- | --- | --- | --- |
| Poisson | 0.3297 | 0.3333 | 3.983 |
| Burgers | 0.0659 | 0.2652 | 0.739 |
| Allen-Cahn | 0.0324 | 0.1063 | 0.330 |

Derivative-DAS has lower field error than random in Poisson and Burgers,
matches it in Allen-Cahn, and has better derivative agreement in all three.
The exception is the Burgers per-example PDE residual: derivative-DAS (1.157)
is worse than both standard DAS (0.736) and random (0.739). The objective
improves model-faithful derivatives while degrading one physical endpoint.

## Lambda pilot (Poisson, one init)

| lambda | Field | u_x | u_xx | PDE residual |
| --- | --- | --- | --- | --- |
| 0.1 | 0.0603 | 0.0642 | 0.1132 | 11.105 |
| 1.0 | 0.0679 | 0.0641 | 0.1025 | 2.322 |
| 10.0 | 0.0753 | 0.0655 | 0.0969 | 2.004 |

The sweep is not monotonic. It is not used to select a final coefficient;
selection requires validation and multiple initializations.

## Gate assessment

- **Derivative fidelity:** improved versus Standard DAS and random in all
  three cells. **PASS on this axis.**
- **Field / counterfactual specificity:** preserved better than random; field
  error is modestly worse than Standard DAS in Poisson/Burgers. **Partial.**
- **Physical consistency:** Poisson improves; Burgers/Allen-Cahn per-example
  residual worsens. **FAIL as a universal claim.**
- **Initialization stability:** good across three inits. **PASS.**

Overall: derivative-DAS is a real multi-objective trade-off, not a universal
improvement. It should advance to a controlled validation-split comparison,
not be declared the final method.

## Artifacts

`runs/r13_physics_fidelity/objectives/derivative_das/`:
`*.json`, `summary.json`, `SUMMARY.md`, `random_control_*.json`.

## Caveats

- Pilot scale; one seed per family, three alignment initializations.
- The direct-source target can reproduce the PINN's own physical error.
- The random control uses the fixed-basis operator, which detaches the donor;
  its derivative values are a chance diagnostic, not a coupled-source
  fidelity estimate.
- No distribution-aware or PDE-aware penalty is included in this task.
