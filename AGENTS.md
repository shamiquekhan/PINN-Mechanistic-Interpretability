# PINN Mechanistic Interpretability — Research Instructions

## Project purpose

Investigate causal parameter representations and intervention fidelity in
physics-informed neural networks. The research evaluates:

- counterfactual specificity
- field-level fidelity
- differential fidelity
- activation-distribution fidelity
- physical PDE consistency
- statistical reproducibility

## Research integrity

1. Preserve all frozen experimental campaigns.
2. Never overwrite historical experiment artifacts.
3. Separate confirmatory and exploratory experiments.
4. Never change preregistered hypotheses or endpoints silently.
5. Never select final results based on test-set performance.
6. Never report unexecuted experiments as completed.
7. Every manuscript claim must map to an actual result artifact.
8. Report negative and inconclusive outcomes.

## Frozen campaigns

- R11: `fe0ce84` (tag `r11-completed-fe0ce84`).
- R12: `83e54e5` (tag `r12-fidelity-completed-83e54e5`).
- R13: active extension; register and commit changes separately.

Treat frozen R11/R12 artifacts as immutable. New research belongs under
`runs/r13_physics_fidelity/` and its own protocol.

## R13 priorities

1. Autograd and derivative correctness.
2. Direct-input counterfactual agreement.
3. Calibrated activation-distribution analysis.
4. Differential fidelity.
5. Distribution-aware alignment.
6. Physics-aware alignment.
7. Multi-seed replication.
8. Independent reproduction.

Do not start large campaigns before the small-scale validation gates pass.

## Implementation rules

- Inspect existing code before creating new modules.
- Reuse existing model hooks, solvers, metrics and alignment code.
- Keep frozen PINN parameters unchanged during alignment training.
- Preserve autograd graphs through all interventions.
- Do not silently detach the source branch when evaluating derivatives.
  `DASAligner` defaults to `detach_source=True` for training; evaluation of
  derivative fidelity must use `detach_source=False` and a shared
  differentiable coordinate tensor.
- Avoid duplicate metrics or experiment implementations.
- Use deterministic seeds where applicable.
- Record device, dtype, software versions and checkpoint hashes.
- Do not mix exploratory and confirmatory configurations.

## Testing

Use test-driven development for behavioral changes. Verify:

- no-swap identity (values and derivatives)
- full-donor identity (values and derivatives)
- synthetic analytic derivatives
- first- and second-order autograd
- finite-difference agreement
- PDE residual correctness
- reference-solver convergence

Run relevant tests after every implementation batch. Do not claim completion
without fresh verification.

## Experiment management

Every run must record:

- run ID
- git commit
- configuration
- architecture
- checkpoint SHA-256
- random seed
- reference solver and version
- data split
- command
- exit status
- metrics
- output artifact hashes

Do not overwrite existing results. Use `scripts/write_experiment_manifest.py`
where practical.

## Development safety

- Use separate Git branches or worktrees for substantial tasks.
- Do not reset or discard existing user work.
- Do not push or merge without explicit approval.
- Do not run paid model calls without approval.
- Do not start large GPU campaigns without approval.
- Preserve raw data, checkpoints and logs.
- Never put credentials or private environment values in reports.

## Required completion report

Every completed development task must include:

1. changed files
2. mathematical or engineering assumptions
3. tests executed
4. exact verification output
5. generated result artifacts
6. failed or skipped checks
7. remaining limitations
8. git commit

The research protocol is the scientific source of truth. Tooling and skills
are supporting procedures, not replacements.
