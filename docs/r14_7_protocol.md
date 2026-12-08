# R14.7 protocol — architecture and intervention-layer generalization

**Status:** pre-registered before any R14.7 alignment run. Baseline `02d11fb`.
**Readiness audit:** `runs/r14_replication/audits/r14_7_readiness.json`.

This phase tests whether the R14 PDE-reweighting result depends on the network
architecture or the intervention layer. It does **not** add a new objective,
coefficient or metric.

## 1. Architecture study

The primary architectures are Burgers/Fourier, Poisson/tanh and
Allen-Cahn/Fourier. The available alternative checkpoints are:

| Variant | Checkpoints | Gate |
| --- | --- | --- |
| Poisson/Fourier (alternative) | 7, 11, 22 | all pass (field 0.020–0.023, PDE 0.040–0.051) |
| Burgers/tanh (alternative) | 7, 11, 22 | **not admissible**: 2/3 fail the Burgers field gate (0.1377, 0.1671) |

The Burgers/tanh variants are recorded but **excluded** from the matched
comparison by the pre-registered quality gate. The architecture study therefore
uses **Poisson/Fourier**, three checkpoints, methods Standard / PDE-reweighted
/ PDE-off, three alignment inits → 27 runs.

## 2. Intervention-layer study

Checkpoints: Burgers/Fourier seeds **7, 33, 123** (layer 1 is the primary
R14.2/R14.5 result). Layers **0 and 2** are pre-declared. Methods: Standard and
PDE-reweighted (the secondary PDE-off ablation is omitted to keep the sweep
small); three alignment inits → `3 checkpoints × 2 layers × 2 methods × 3
inits = 36` runs.

The PINN checkpoint is shared across layers; only the hook location changes.

## 3. Fixed conditions

Unchanged from R14.5: coupled/graph-attached source, frozen PINN,
`λ_PDE = 0.01` normalized, device-independent CPU-drawn coordinates
(`pinn_seed + 600`), disjoint train/val/test, validation-based selection,
locked test, `init_seed = pinn_seed + 101·k`.

## 4. Analyses (frozen)

- Per-variant checkpoint-level ΔPDE, Δfield, Δu_xx; median, min/max, 90%
  bootstrap CI; proportion improving.
- H1 (median ΔPDE ≤ −0.10, ≥2/3 improve) and H2 (median Δfield ≤ 0.003,
  CI upper ≤ 0.006) reported for each variant.
- Layer effect: compare layer 0 / layer 2 ΔPDE and Δfield against the layer-1
  primary result for the same checkpoints; report direction and spread.
- No pooling of architecture/layer variants with the primary families.

## 5. Artifact separation

- `runs/r14_replication/r14_7_arch/poisson_fourier/`
- `runs/r14_replication/r14_7_layers/layer{0,2}/`
- `runs/r14_replication/statistics/r14_7_summary.json`
- `docs/r14_7_architecture_layer.md`

R14.2/R14.4/R14.5 primaries stay untouched.

## 6. Decision rules

- Architecture/layer effects are generalization checks, not new success
  criteria for the method.
- If Poisson/Fourier shows the same trade-off as Poisson/tanh, the family
  conclusion is architecture-robust.
- If the layer changes the Burgers result materially, report the layer
  sensitivity; do not select the best layer post hoc.
- No coefficient tuning; no combined objective.
