# R13.5.3.0 — Physics objective and PDE operator audit

**Scope:** read-only audit and implementation specification. No new loss
function, training run or scientific-code change.
**Baseline:** R13.5.2, commit `2feb29e`.
**R11/R12 frozen:** `fe0ce84` / `83e54e5`.

## 1. Existing objective decomposition

| Method | Loss | PDE term | Source path | Coefficient |
| --- | --- | --- | --- | --- |
| Standard DAS (R11) | `field + lambda_pde*pde + epsilon_cl*cl` | `normalized_residual_loss(residual(pred, source_param), pred)` | donor detached (`h_src_train` precomputed) | `lambda_pde=1e-3`, `epsilon_cl=0.05` |
| Derivative-DAS (R13.5.1) | Standard + `lambda_deriv*deriv` | same counterfactual PDE term | coupled (`detach_source=False`) | `lambda_pde=1e-3`, `lambda_deriv` swept |
| CL-inspired (R13.5.2) | `field + lambda_pde*pde + lambda_dist*cl_centroid` | same | donor detached | `lambda_dist` swept |
| Conditional MMD (R13.5.2) | `field + lambda_pde*pde + epsilon_cl*cl + lambda_dist*mmd` | same | donor detached | `lambda_dist` swept |

Locations:

- Standard objective: `experiments/r11_das_pinn.py`, `_train_das`, lines
  221–224.
- Derivative objective: `experiments/r13_derivative_das.py`, `_train`, lines
  117–121.
- Distribution objective: `experiments/r13_distribution_das.py`, `_train`,
  lines 114–123.
- Loss definitions: `causal_alignment/losses.py`.

### The critical finding

**The standard R11 objective already contains a counterfactual PDE residual.**
It is evaluated on the intervened field, under the source parameter, on the
same collocation coordinates as the field loss. A new physics loss that adds
another copy of the same residual would double-count the constraint.

The genuine non-duplicative components are:

- an explicit **reweighting/replacement** of the existing PDE term;
- **boundary-condition** and **initial-condition** terms, which are not in
  the DAS objective.

## 2. Exact PDE operators used by the repository

| Family | Implemented residual | Source parameter | BC / IC | Reference |
| --- | --- | --- | --- | --- |
| Poisson | `u_xx + a*pi^2*sin(pi*x)` (`residual_from_output`) | amplitude `a` | `u(-1)=u(1)=0`; no IC | analytic `a*sin(pi*x)` |
| Burgers | `u_t + u*u_x - nu*u_xx` | viscosity `nu` | `u(t,-1)=u(t,1)=0`; `u(0,x)=-sin(pi*x)` | Chebyshev Dirichlet IMEX |
| Allen-Cahn | `u_t - eps^2*u_xx - u + u^3` | `epsilon` | `u(t,-1)=u(t,1)=0`; `u(0,x)=sin(pi*x)` | Chebyshev Dirichlet IMEX |

Sources: `causal_alignment/parametric_pdes.py`,
`ParametricPoisson1D.residual_from_output`, `ParametricBurgers1D`, and
`ParametricAllenCahn1D`. The canonical evaluator is
`causal_alignment/residual_metrics.py`.

For these three families the BCs and ICs do **not** change with the source
parameter. A physics objective must still enforce them; it must not reuse
target conditions blindly in future parameter-dependent cases.

## 3. Intervention semantics

- Base query: coordinates `(x,t)` and target parameter `p_t`.
- Source: the same coordinates and source parameter `p_s`.
- Reference target: `pde.counterfactual_field(coords, p_s)`.
- Direct model counterfactual: `u_direct = model(make_input(coords, p_s))`.
- DAS counterfactual: intervened hidden state, downstream field.

The counterfactual PDE operator uses **`p_s`**, not `p_t`. Report both source
and target residuals where the distinction is relevant. The direct source PINN
residual is a required reference because the frozen PINN itself may have
nonzero residual.

## 4. Evaluation-consistency audit

| Artifact | Aligner | Source path | Headline residual | Metric name |
| --- | --- | --- | --- | --- |
| R12 headline | init 2 | detached | 3.864 | per-example relative mean |
| R13.1 coupled audit | init 2 | coupled | 4.564 | per-example relative mean |
| R13.4 standard pilot | init 0 | detached | 2.477 | per-example relative mean |
| R13.5.1 standard reference | median init | coupled | 4.564 | per-example relative mean |
| R13.5.2 standard reference | median init | detached* | 3.864 | per-example relative mean |

`*` In `experiments/r13_distribution_das.py`, `_eval` uses
`capture_activation(...)`, which detaches the source tensor before passing it
to `DASIntervention(detach_source=False)`. The flag therefore cannot couple a
tensor that is already detached. This is why R13.5.2's standard residual is
3.864 rather than 4.564. It is a source-path difference, not a new metric.

**Rule for R13.5.3:** every table must state:

- aligner initialization;
- coupled vs detached source;
- metric name: `per_example_relative_mean`, `global_relative_l2`, `rms`,
  `mean_abs` or `max_abs`;
- raw numerator and denominator where normalized.

Do not use a generic “PDE residual” column across methods with different
source paths or aggregations.

## 5. Proposed physics-aware objective

The baseline is:

\[
\mathcal L_{\mathrm{base}}
= \mathcal L_{\mathrm{field}}
+ 1\times10^{-3}\mathcal L_{\mathrm{PDE,cf}}
+ 0.05\mathcal L_{\mathrm{CL}}.
\]

The new method must **replace/reweight** the PDE term and add the missing
constraints:

\[
\mathcal L_{\mathrm{phys}}
= \mathcal L_{\mathrm{field}}
+ \lambda_P\widetilde{\mathcal L}_{\mathrm{PDE,cf}}
+ \lambda_B\widetilde{\mathcal L}_{\mathrm{BC,cf}}
+ \lambda_I\widetilde{\mathcal L}_{\mathrm{IC,cf}}
+ \epsilon_{\mathrm{cl}}\mathcal L_{\mathrm{CL}},
\]

with

\[
\widetilde{\mathcal L}_{\mathrm{PDE,cf}}
= \frac{\mathrm{mean}(r_{\mathrm{cf}}^2)}{s_{\mathrm{PDE}}},\quad
\widetilde{\mathcal L}_{\mathrm{BC,cf}}
= \frac{\mathrm{mean}(B_{\mathrm{cf}}^2)}{s_{\mathrm{BC}}},\quad
\widetilde{\mathcal L}_{\mathrm{IC,cf}}
= \frac{\mathrm{mean}(I_{\mathrm{cf}}^2)}{s_{\mathrm{IC}}}.
\]

- \(r_{\mathrm{cf}}\) is evaluated on the intervened field with the source
  operator.
- BC/IC points are sampled from the source-parameter problem; for the current
  three families they are the same zero/initial conditions.
- \(s_\bullet\) are fixed training/reference scales; no test-set statistics,
  no per-run dynamic normalization.
- Poisson has no IC term.
- The source branch must be coupled to the shared differentiable coordinates
  for PDE and derivative paths; BC/IC source activations must also be
  constructed at their own coordinates.

### Ablations, not duplicates

| Configuration | PDE | BC | IC | Purpose |
| --- | --- | --- | --- | --- |
| Standard | 1e-3 | 0 | 0 | frozen baseline |
| PDE-reweighted | grid | 0 | 0 | isolates PDE weight |
| BC-only | 0 | grid | 0 | isolates boundary constraint |
| IC-only | 0 | 0 | grid | isolates initial constraint |
| Physics | grid | fixed | fixed | combined |

Pilot grid: `lambda_P in {0, 0.01, 0.1, 1, 10}`; BC/IC weights fixed after
normalization, not tuned on test. The full grid is reported, not just the
best-looking run.

## 6. Duplicate-loss and gradient-flow risks

1. **Double-counted PDE.** Do not add a second unnormalized PDE penalty. Use
   the existing term with an explicit `lambda_P` or replace it.
2. **Detached source.** A `detach_source=False` flag does nothing if the
   source activation was produced by `capture_activation` (which detaches).
   R13.5.2 exposed this. Physics-aware DAS must construct `h_s` from a
   graph-attached forward pass at the same coordinates.
3. **BC/IC branch mismatch.** Boundary/IC points are different coordinates
   from the collocation batch. Their source activations must be recomputed at
   those points; reusing the training-batch donor would be a shape/semantic
   error.
4. **Scale dominance.** PDE, BC and IC terms have different units. Fixed
   normalized scales and per-component gradient norms are mandatory.
5. **Second-derivative graph.** Optimizing `L_PDE` requires mixed derivatives
   of the frozen network with respect to coordinates and then to `Q`. Do not
   detach the activation that carries `Q`.

## 7. Required tests before any pilot

- `test_pde_operator_matches_reference`: residual of the exact/reference field
  is near zero for each family.
- `test_pde_gradient_reaches_aligner`: `d L_PDE / d Q` is finite and nonzero
  through second derivatives.
- `test_bc_ic_gradient_reaches_aligner`: BC/IC losses produce finite nonzero
  gradients.
- `test_no_swap_bc_ic_identity`: no-swap reproduces target BC/IC.
- `test_full_donor_bc_ic_identity`: full donor reproduces direct source BC/IC.
- `test_fixed_normalization`: scales are constant across steps and runs.
- `test_no_duplicate_pde`: standard and reweighted-PDE configurations differ
  only by the declared coefficient, not by an extra hidden term.

## 8. Open questions

- Should BC/IC source activations be coupled through the same coordinate graph
  as the PDE term? Recommended: yes, for consistency.
- Should the existing `lambda_pde=1e-3` be retained as the “standard” arm and
  a separate reweighted arm be introduced? Recommended: yes; preserve the
  frozen baseline.
- Do any future parameter-dependent BC/IC families require source-dependent
  conditions? Not for the current three; document the assumption.
- What fixed scales are appropriate? Use the direct source residual/BC/IC
  statistics on the training split, declared once.
- Does the validation split exist for weight selection? R13 currently uses the
  test split for descriptive comparison; R13.5.3 must add a separate
  validation split before choosing a weight.

## 9. Implementation plan for Task B

1. Add `causal_alignment/physics_losses.py` with normalized PDE/BC/IC
   components and fixed scales.
2. Add `experiments/r13_physics_das.py`:
   - loads a frozen checkpoint and tagged aligner initialization;
   - samples fixed training collocation, boundary and IC sets;
   - constructs graph-attached source activations at those points;
   - computes `field + lambda_P*PDE + lambda_B*BC + lambda_I*IC + CL`;
   - logs each component and its gradient norm;
   - saves aligner state.
3. Add tests from section 7.
4. Run the Poisson pilot first; inspect loss/gradient scales.
5. Run the three seed-7 cells with matched inits 0/1/2.
6. Evaluate with `causal_alignment/residual_metrics.py`, reporting raw
   components and the exact metric names.
7. Report the full sweep and a Pareto comparison with Standard, Derivative
   and MMD methods. Do not declare a winner from one run.

## 10. Audit conclusion

The R11 baseline is **not** missing a PDE term. It already has a
counterfactual PDE residual on the intervened field. R13.5.3 must therefore be
a **reweighting/replacement plus BC/IC** study, not an additive duplicate
physics loss. The most important implementation risk is the source-graph
coupling: R13.5.2 already demonstrated how a detached source tensor can make a
`detach_source=False` flag ineffective and change the residual from 4.564 to
3.864. Task B must test the gradient path explicitly before any pilot result is
interpreted.
