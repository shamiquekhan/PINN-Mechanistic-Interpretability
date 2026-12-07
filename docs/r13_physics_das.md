# R13.5.3.1 — physics-aware DAS implementation

**Status:** implementation and tests complete. No training run, weight sweep
or pilot was launched.

## Objective modes

| Mode | PDE | BC | IC | CL | Source path |
| --- | --- | --- | --- | --- | --- |
| `standard_raw` | original raw coefficient `1e-3` | no | no | `0.05` | configurable |
| `pde_off` | 0 | no | no | `0.05` | coupled |
| `pde_bc` | normalized λ_P | yes | no | `0.05` | coupled |
| `pde_ic` | normalized λ_P | no | yes | `0.05` | coupled |
| `physics` | normalized λ_P | yes | yes | `0.05` | coupled |
| `bc_only` / `ic_only` | 0 | yes/no | no/yes | `0.05` | coupled |

`standard_raw` preserves the exact R11 structure: one raw PDE term with
coefficient `1e-3`, one CL term with `0.05`. The normalized modes use
`L_norm = L_raw / s`; to reproduce the original raw coefficient, use
`lambda_norm = 1e-3 * s`. The runner records both the normalized coefficient
and its raw equivalent.

## PDE, BC, IC components

- PDE: the existing counterfactual residual, evaluated once on the intervened
  field with the source parameter.
- BC: zero Dirichlet at the repository's domain endpoints, at source
  parameters.
- IC: Burgers `-sin(pi*x)` and Allen-Cahn `sin(pi*x)` at `t=0`; Poisson has no
  IC.
- Scales: `compute_scales` uses direct source-parameter fields on training
  points and fixed seeds; test data is never used.

## Source graph

`capture_activation(..., preserve_graph=True)` is an explicit opt-in. The
default remains detached, preserving frozen R11/R12 behavior. The physics
runner:

- freezes all PINN parameters;
- constructs source activations from graph-attached coordinate tensors;
- uses `DASIntervention(detach_source=False)`;
- verifies the PINN state dict is bit-identical after an alignment step.

## Duplicate-loss guard

The runner has one PDE term in every mode. `standard_raw` uses the raw PDE
term; normalized modes replace its coefficient, not add a second penalty.
`physics_loss()` returns exactly one `pde_normalized` term, and the tests
assert the total-loss formula.

## Tests

`tests/unit/test_physics_losses.py`:

- Poisson exact residual is near zero.
- BC/IC contracts for Burgers/Poisson.
- condition loss identity.
- one PDE term in the standard objective.
- normalized physics total.
- raw/normalized coefficient round trip.
- positive scales for all three families.

`tests/unit/test_physics_das.py`:

- default capture is detached.
- `preserve_graph=True` reaches the input coordinates.
- PDE loss reaches alignment parameters.
- BC loss reaches alignment parameters.
- IC loss reaches alignment parameters.
- an alignment optimizer step leaves the frozen PINN state unchanged.

## Not done

- No Poisson smoke run.
- No λ sweep.
- No Burgers/Allen-Cahn pilot.
- No combined objective.
- No R14 replication.

Those require a separate task after this implementation is reviewed.
