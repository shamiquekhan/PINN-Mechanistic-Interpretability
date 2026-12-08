# R14.7 — architecture and intervention-layer generalization

**Status:** executed. Pre-registered in `docs/r14_7_protocol.md`.
**Artifacts:** `runs/r14_replication/r14_7_arch/`,
`runs/r14_replication/r14_7_layers/`,
`runs/r14_replication/statistics/r14_7_summary.json`.

No new objective, coefficient or metric. R14.2/R14.4/R14.5 primaries remain
frozen.

## 1. Architecture study — Poisson/Fourier

The primary Poisson model is tanh. The alternative Fourier checkpoints
(seeds 7, 11, 22) pass the Poisson quality gate; Burgers/tanh was **excluded**
because 2/3 checkpoints fail the Burgers field gate (0.1377, 0.1671).

27 matched runs (3 checkpoints × 3 inits × 3 methods), 0 failed.

| Seed | Δ field | Δ PDE rel | Δ u_xx rel |
| --- | --- | --- | --- |
| 7 | +0.0019 | −6.43% | −5.28% |
| 11 | +0.0043 | −8.05% | −4.82% |
| 22 | +0.0021 | −1.77% | −1.45% |
| **Median** | **+0.0021** | **−6.43%** | **−4.82%** |

- H1 (10% threshold): **fail** (median −6.43%, 3/3 improve).
- H2 (field margin 0.003, CI guard 0.006): **pass** (median +0.0021, CI upper
  +0.0043).
- H3 (secondary): supported (median `u_xx` −4.82%).
- PDE-off ablation: +0.77%, 0/3 improve.
- Fixed budget: median ΔPDE −5.88%, Δfield +0.00156.

**Reading:** Poisson/Fourier reproduces the Poisson/tanh trade-off
(primary tanh N=6: −7.74%, field +0.0018, H2 fail). The effect is smaller in
the alternative architecture and H2 passes in this 3-checkpoint subset, but the
qualitative pattern — consistent PDE improvement, small field cost, no 10%
effect — is architecture-robust. It is not a new success claim.

## 2. Intervention-layer study — Burgers/Fourier

Checkpoints seeds 7, 33, 123; layers 0, 1, 2. Layer 1 is the primary R14
result. 27 runs per layer (3 inits × 3 methods); 0 failed.

| Layer | Median ΔPDE | Median Δfield | Median Δu_xx | H1 | H2 |
| --- | --- | --- | --- | --- | --- |
| 0 | **−15.10%** | +0.0011 | −16.15% | pass | pass |
| 1 (primary) | −6.98% | −0.0001 | −5.98% | fail (subset) | pass |
| 2 | **−25.03%** | −0.0011 | −13.81% | pass | pass |

Per-checkpoint ΔPDE:

| Seed | Layer 0 | Layer 1 | Layer 2 |
| --- | --- | --- | --- |
| 7 | −29.49% | −17.21% | **−64.27%** |
| 33 | −15.10% | −6.98% | −3.32% |
| 123 | −13.92% | −3.80% | −25.03% |

- The PDE-reweighting effect is present at **all three layers** and improves
  the PDE residual for 3/3 checkpoints at every layer.
- Field fidelity stays within the pre-registered margin at every layer
  (layer 0 +0.0011, layer 2 −0.0011).
- The magnitude is layer- and checkpoint-dependent: layer 2 is strongest on
  seed 7 (−64%) but weakest on seed 33 (−3.3%).
- Layer 1's subset H1 "fail" is a property of the 3-seed subset
  (median −6.98% < 10%); the full 6-checkpoint layer-1 result is a success
  (−11.45%). No layer is selected post hoc.
- Fixed budget: layer 0 −15.76%, layer 2 −25.31%; consistent with the selected
  results.

**Reading:** the Burgers benefit is not confined to layer 1. The intervention
layer changes the effect size but not its sign or the field-non-inferiority
conclusion.

## 3. Combined interpretation

- **Architecture:** the Poisson trade-off is not an artifact of the tanh
  architecture; Fourier shows the same qualitative pattern.
- **Layer:** the Burgers PDE benefit is layer-robust; magnitude varies by up to
  an order of magnitude across layers and checkpoints.
- **No universal winner:** the family-dependent pattern from R14.4/R14.5
  survives both generalization checks.
- The excluded Burgers/tanh checkpoints illustrate that the quality gate
  matters: architecture comparisons must not mix poorly trained PINNs into the
  treatment comparison.

## 4. Limitations

- Architecture study uses `N=3` Poisson/Fourier checkpoints; the Burgers/tanh
  variant was not admissible.
- Layer study uses `N=3` Burgers checkpoints at layers 0/2; the primary
  layer-1 full cohort is `N=6`. Layer magnitude heterogeneity is large.
- One coefficient (`λ=0.01`); no layer-specific tuning.
- No derivative/MMD/combined objective (R14.6).

## 5. Decision

The architecture and layer checks support the main scientific conclusion
(family-dependent PDE reweighting) without changing any primary decision.
Report the layer sensitivity and the excluded architecture variant in the
publication limitations. R14.6 (matched objectives) and R15 (manuscript) remain
the next phases.
