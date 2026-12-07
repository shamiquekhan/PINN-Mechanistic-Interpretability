# R13.5.3.2d — matched Poisson replication

**Baseline:** `9cb6c49` (with the R13.5.3.2b protocol).
**Scope:** Poisson tanh seed 7; alignment initializations 0, 1, 2; coupled
source path; same protocol as Burgers/Allen-Cahn.

## 1. Why this run exists

The Poisson pilot (`docs/r13_physics_results.md`) used a single training draw
and a shared evaluation generator, so it was not directly comparable to the
matched Burgers/Allen-Cahn results. This run repeats Poisson under the locked
train/validation/test split so the three families can be compared on the same
protocol.

## 2. Protocol

- Disjoint deterministic coordinate sets (`causal_alignment/coordinate_sets.py`),
  manifest in `poisson_replication/coordinate_manifest.json`.
- Graph-attached source activations; frozen PINN checkpoint
  `poisson_tanh_seed7/checkpoint.pt`.
- 2000 steps, Adam `lr=3e-3`, cosine schedule, gradient clipping 1.0.
- `λ_PDE = 0.01` normalized by the direct-source field mean square.
- Alignment init `i` uses `init_seed = 7 + 101*i`.

Poisson has no initial condition, so IC is `None`; the boundary is the fixed
Dirichlet trace (deterministic, no BC re-sampling).

## 3. Locked test results

| Init | Standard field | PDE λ=0.01 field | Standard PDE/ex | PDE λ=0.01 PDE/ex | Standard PDE/global | PDE λ=0.01 PDE/global | Standard u_xx | PDE λ=0.01 u_xx |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0462 | 0.0584 | 2.7809 | 2.8116 | 1.2706 | 1.0415 | 0.1128 | 0.0933 |
| 1 | 0.0461 | 0.0584 | 2.7566 | 2.8191 | 1.2697 | 1.0391 | 0.1128 | 0.0933 |
| 2 | 0.0459 | 0.0588 | 2.7747 | 2.7474 | 1.2616 | 1.0363 | 0.1119 | 0.0930 |

Paired test differences (`standard - candidate`; positive = candidate better):

| Init | Field | PDE/ex | PDE/global | u_xx |
| --- | --- | --- | --- | --- |
| 0 | −0.0122 | −0.0307 | +0.2291 | +0.0195 |
| 1 | −0.0123 | −0.0625 | +0.2306 | +0.0195 |
| 2 | −0.0129 | +0.0273 | +0.2253 | +0.0189 |
| median | −0.0123 | −0.0307 | +0.2291 | +0.0195 |

## 3b. Secondary activation-distribution endpoints

Mean over inits (`distribution_secondary.json`, not used for selection):
excess Mahalanobis 4.413 (standard) vs 4.277 (PDE λ=0.01); conditional
distance to target 0.2565 vs 0.2654. The reweighted aligner is marginally
closer to the natural activation manifold but marginally farther from the
target distribution — another mixed trade-off, not a clean win.

## 4. Interpretation

Poisson is the clearest **trade-off** case:

- The canonical global PDE residual improves by ≈ 18.0% and `u_xx` by ≈ 17.3%,
  consistently across initializations.
- Field error degrades by ≈ 26.4% (0.0462 → 0.0584). That is a large relative
  cost, not a rounding difference.
- The per-example relative PDE metric is dominated by near-zero-`||u||`
  examples, so it is uninformative for Poisson (values ≈ 2.8). The global
  metric and `u_xx` are the meaningful differential endpoints here.

The similarity of the three initializations for `pde_norm` (field
0.0584–0.0588, global 1.036–1.042, `u_xx` 0.0930–0.0933) is notable: the
Poisson trade-off is stable but real. Unlike Burgers, the field cost is not
acceptable for a counterfactual-fidelity claim.

## 5. Decision

Poisson does **not** support a universal physics-aware claim. It confirms the
pilot's trade-off under the matched protocol. The empirical effect remains
**PDE reweighting**, and its sign of field trade-off is family-dependent.
