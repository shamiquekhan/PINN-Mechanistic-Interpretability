# R14.6a protocol — derivative-aware DAS replication

**Status:** pre-registered before the full derivative matrix. Baseline
`8601f4b`. **Single objective; no combined derivative+physics method.**

The physical-reweighting result is established (R14.2/R14.4/R14.5/R14.7).
This phase asks whether the R13.5.1 derivative objective replicates across
independent Burgers checkpoints, which is the prerequisite for ever
considering a combined objective.

## 1. Cohort and treatment

- Family: Burgers/Fourier, six checkpoints: 7, 11, 22, 33, 42, 123.
- Treatment: Standard R11 objective (field + raw `λ_PDE=1e-3` residual + CL)
  **plus** the R13.5.1 derivative loss:

```
L = L_field + 1e-3 · L_PDE + 0.05 · L_CL + λ_D · L_deriv
L_deriv = mean over {u, u_x, u_t, u_xx} of MSE(∂pred, ∂direct) / scale_∂
λ_D = 1.0, all derivative weights = 1.0
```

- Derivative scales come from the direct source on training coordinates.
- Comparators: existing Standard and PDE-reweighted runs from R14.2/R14.5
  (identical checkpoints, coordinates, init seeds, optimizer, 2000 steps).
- 3 alignment inits per checkpoint (`seed + 101·k`) → 18 new runs.

## 2. Fixed conditions

Coupled/graph-attached source; frozen PINN; device-independent CPU-drawn
coordinates (`pinn_seed + 600`); disjoint train/val/test; validation-based
selection; locked test; fixed-budget final step also reported.

## 3. Hypotheses (frozen)

- **D1 differential:** median relative `u_xx` change vs Standard ≤ **−0.05**
  and at least 5/6 checkpoints improve.
- **D2 field non-inferiority:** median `Δfield` ≤ **+0.003** and 90% CI upper
  ≤ +0.006.
- **D3 physical not worse:** median relative PDE change vs Standard ≤ 0.
- **Overall success = D1 ∧ D2 ∧ D3.**

Secondary: derivative vs PDE-reweighted reference; per-derivative terms;
distribution metrics; sign test at N=6.

## 4. Analysis rules

Checkpoint-level mean over the three alignment inits; median, min/max, 90%
bootstrap CI over checkpoints; per-initialization effects; sign test.
No pooling with other objectives. No coefficient tuning. No combined
objective.

## 5. Artifacts

- `runs/r14_replication/r14_6_derivative/burgers/`
- `runs/r14_replication/r14_6_derivative/burgers/analysis/`
- `docs/r14_6_derivative_results.md`

## 6. Decision rule

- If D1/D2/D3 pass, derivative-aware DAS is a replicated method and a
  Burgers-specific combined pilot becomes justifiable as a separate
  pre-registered experiment.
- If D1 fails or is heterogeneous, do not combine objectives; report the
  negative result.
