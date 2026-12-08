# R15 publication synthesis — fidelity of distributed causal interventions in PINNs

**Status:** evidence synthesis for a new manuscript. The frozen v4.3
SAE/PINN paper (`paper/main.tex`) is a different study and is not modified.

**Evidence base:** R11 (causal alignment), R12 (fidelity), R13 (autograd,
differential, distribution, physics objective), R13.5.3 (PDE reweighting),
R14.2/R14.4/R14.5 (independent-checkpoint and cross-PDE), R14.6a (derivative
objective), R14.7 (architecture/layer). Every number below is grounded in
`runs/` artifacts and the evidence ledger.

## 1. Working title and contribution

> **Differential, Distributional and Physical Fidelity of Distributed Causal
> Interventions in Physics-Informed Neural Networks**

The contribution is a controlled fidelity study, not a universal method win:

1. Distributed alignments (DAS) can recover parameter-dependent causal
   directions in frozen PINNs under an explicit coupled-source protocol.
2. Counterfactual, differential, distributional and physical fidelity are
   **distinct** properties that can trade off.
3. PDE-loss reweighting is **family-dependent**: a fidelity-preserving success
   for Burgers, a reproducible trade-off for Poisson, a neutral null for
   Allen-Cahn.
4. The derivative objective strongly improves differential fidelity but fails
   field non-inferiority, so a combined objective is not justified.

## 2. Verified claims and artifact anchors

| # | Claim | Evidence | Tier |
| --- | --- | --- | --- |
| 1 | Standard DAS reproduces the raw R11 objective; normalized `1e-3·s_u` is exactly equivalent | `runs/r13_physics_fidelity/.../pde_norm_equivalent_*` | verified |
| 2 | Source path must be graph-attached; autograd gates pass | `runs/r13_physics_fidelity/autograd/*.json` | verified |
| 3 | BC/IC alignment gradients are 4–6 orders weaker than interchange | `runs/r13_physics_fidelity/.../bc_ic_gradient_audit.json` | verified |
| 4 | Burgers N=6: median ΔPDE −11.45%, Δu_xx −7.79%, Δfield −0.0003; sign p=0.03125 | `runs/r14_replication/burgers/analysis_n6/summary.json` | independent checkpoints |
| 5 | Burgers PDE-off ablation removes the gain (+0.43%, 0/6) | same | independent checkpoints |
| 6 | Burgers result is layer-robust (layers 0/1/2 all improve PDE) | `runs/r14_replication/statistics/r14_7_summary.json` | independent checkpoints |
| 7 | Poisson N=6: ΔPDE −7.74% (6/6) but field +0.0018, H2 fails | `runs/r14_replication/poisson/analysis_n6/summary.json` | independent checkpoints |
| 8 | Poisson trade-off is architecture-robust (Fourier: −6.43%) | `runs/r14_replication/r14_7_arch/.../analysis/summary.json` | 3 checkpoints |
| 9 | Allen-Cahn N=6: ΔPDE −0.54%, field unchanged | `runs/r14_replication/allen_cahn/analysis_n6/summary.json` | independent checkpoints |
| 10 | Derivative-aware: Δu_xx −43.19%, ΔPDE −21.18%, Δfield +0.0047 (D2 fail) | `runs/r14_replication/r14_6_derivative/burgers/analysis/summary.json` | independent checkpoints |
| 11 | No universal winner; family pattern stable N=5→N=6 | `runs/r14_replication/statistics/cross_pde_summary_n6.json` | synthesis |

## 3. Main results table

| Family | N | Median ΔPDE | 90% CI | Median Δfield | Median Δu_xx | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Burgers | 6 | **−11.45%** | [−17.21, −6.98]% | −0.0003 | −7.79% | success |
| Poisson | 6 | −7.74% | [−11.79, −4.41]% | +0.0018 | −7.00% | trade-off |
| Allen-Cahn | 6 | −0.54% | [−0.91, −0.20]% | +0.0000 | −0.12% | neutral |

Secondary endpoints: distribution cost is small (Burgers Δexcess Mahalanobis
≈ −0.0016, target distance +0.0009); BC/IC unchanged; all runs finite.

Derivative-aware Burgers (reference): Δu_xx −43.19%, ΔPDE −21.18%,
Δfield +0.0047 → strongest differential method, not fidelity-preserving.

## 4. Recommended figures

1. **Protocol and evidence hierarchy** — frozen PINN → alignment inits →
   methods → checkpoint-level inference.
2. **Burgers fidelity panel** — per-checkpoint ΔPDE/Δu_xx/Δfield with
   checkpoint-level medians and CIs.
3. **Poisson trade-off** — paired ΔPDE vs Δfield per checkpoint; highlight the
   seed-123 tail.
4. **Allen-Cahn null and family interaction** — three-family pattern, not a
   pooled average.
5. **Objective comparison** — Standard vs PDE-reweighted vs derivative-aware
   on field/PDE/`u_xx` (Burgers).
6. **Robustness** — layer 0/1/2 and architecture variant; field-margin
   sensitivity.

Use only experiment-generated plots. Regenerate from the committed JSONs.

## 5. Recommended tables

- Per-family checkpoint-level paired effects (main table above).
- PDE-off ablation per family.
- Field-margin sensitivity (0.0015/0.003/0.006).
- Baseline-residual Spearman association (exploratory).
- Fixed-budget sensitivity.
- Checkpoint quality/inventory.

## 6. Evidence tiers for the ledger

- **Verified software properties:** autograd gates, exact baseline
  reproduction, frozen weights, checksums.
- **Reproduced pilot:** R13.5.3 single-checkpoint results.
- **Independent-checkpoint results:** R14.2/R14.4/R14.5 (N=6).
- **Generalization checks:** R14.7 architecture/layer.
- **Exploratory:** baseline-residual association, layer magnitude variation.
- **Negative/unresolved:** combined objective (not run; derivative fails H2);
  MMD coupled-source ranking (not run).

## 7. Threats to validity

- Six checkpoints per family; one architecture per family, one intervention
  layer, one coefficient (`λ=0.01`).
- Alignment initializations are nested, not independent PINN seeds.
- Poisson field failure is tail-driven (seed 123); the N=6 CI upper is +0.0076.
- Layer magnitude varies up to an order of magnitude; layer 1 subset H1 fails
  while the full N=6 layer-1 result passes.
- Burgers/tanh architecture checkpoints failed the quality gate and were
  excluded.
- The derivative weight is fixed at 1.0; no sweep.
- No MMD or combined objective was run.

## 8. What must not be claimed

- A universal physics-aware or derivative-aware winner.
- Generalization to arbitrary PDEs, architectures or coefficients.
- Statistical significance from alignment initializations.
- That BC/IC penalties contributed to any improvement.
- That the combined objective is justified.

## 9. Final scientific statement

In the tested Burgers/Fourier configuration, PDE reweighting produced
consistent checkpoint-level improvements in held-out PDE residual and
second-derivative fidelity while satisfying a pre-registered field
non-inferiority margin. The same treatment was a trade-off for Poisson and a
null for Allen-Cahn. Counterfactual fidelity and physical consistency are
therefore related but distinct properties, and the effect of PDE reweighting
depends on the physical system.
