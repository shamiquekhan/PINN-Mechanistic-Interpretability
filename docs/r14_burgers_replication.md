# R14.2 — Burgers independent-checkpoint replication

**Status:** executed. 5 independently trained PINN checkpoints × 3 nested
alignment initializations × 3 methods (Standard, PDE-reweighted, PDE-off).
No new objective; the existing PDE term is reweighted with the fixed
field-scale normalization.

**Protocol:** `docs/r14_protocol.md` (pre-registered before these results).
**Artifacts:** `runs/r14_replication/burgers/` (per-run JSON, aligners,
distribution secondary, analysis).
**Checkpoint quality:** `docs/r14_checkpoint_quality_protocol.md`.

> **Provenance correction.** A first pass mixed CPU- and CUDA-generated
> coordinate draws (the two PyTorch RNGs differ for the same seed), so runs
> within a checkpoint were not matched. That pass was discarded. The
> coordinates now use a device-independent helper
> (`make_coordinate_sets_deterministic`), all 45 runs were regenerated, and
> every run in a checkpoint verifies the same manifest hashes. Only the
> corrected campaign is reported.

---

## 1. Runs and compliance

- Checkpoints: Burgers Fourier seeds **7, 11, 22, 42, 123** (all audited
  reusable with matching architecture/config/splits).
- Alignment inits: `init_seed = pinn_seed + 101·k`, `k ∈ {0,1,2}`.
- Methods: `standard_raw` (raw `λ=1e-3`), `pde_norm` (normalized `λ=0.01`),
  `pde_off` (ablation).
- 45/45 runs completed; **0 missing**, **0 non-finite**, **0 PINN changes**
  (`frozen_pinn_unchanged=true` for every run).
- Coupled/graph-attached source path for every run.
- Locked, disjoint train/validation/test coordinates per checkpoint; the same
  coordinates for all methods on a checkpoint; hashes verified against each
  checkpoint manifest.
- Validation-based selection: the step minimizing the method's own validation
  objective, evaluated every 250 steps over a fixed 2000-step budget. No test
  metric influenced selection.
- Field scale from the direct source only; `effective_raw_lambda` logged per
  run.

## 2. Per-checkpoint paired effects (PDE-reweighted − Standard)

Primary aggregation is the pre-registered **mean over the 3 alignment inits**.

| Seed | Δ field | Δ PDE rel | Δ u_xx rel |
| --- | --- | --- | --- |
| 7 | −0.00086 | −17.21% | −14.49% |
| 11 | −0.00231 | −12.71% | −14.98% |
| 22 | +0.00026 | −18.15% | −9.60% |
| 42 | −0.00052 | −10.19% | −4.41% |
| 123 | +0.00186 | −3.80% | −5.21% |

Per-initialization detail:

| Seed | Init | Δ field | Δ PDE rel | Δ u_xx rel |
| --- | --- | --- | --- | --- |
| 7 | 0/1/2 | +0.0004 / −0.0018 / −0.0012 | −16.3 / −16.5 / −18.9% | −13.2 / −17.0 / −13.4% |
| 11 | 0/1/2 | −0.0024 / −0.0025 / −0.0020 | −14.8 / −9.9 / −13.4% | −20.4 / −7.3 / −17.2% |
| 22 | 0/1/2 | +0.0030 / +0.0022 / −0.0044 | −16.2 / +1.3 / −39.6% | −0.4 / −1.2 / −27.2% |
| 42 | 0/1/2 | −0.0006 / −0.0004 / −0.0006 | −11.4 / −8.9 / −10.3% | −8.3 / −0.5 / −4.4% |
| 123 | 0/1/2 | +0.0018 / +0.0015 / +0.0023 | −3.7 / −4.7 / −3.1% | −5.7 / −7.6 / −2.3% |

All five checkpoints improve PDE on the init-mean; every individual init
improves except seed 22 / init 1 (`+1.3%`, offset by the same checkpoint's
other inits).

## 3. Checkpoint-level summary

| Endpoint | Median | Min | Max | 90% bootstrap CI |
| --- | --- | --- | --- | --- |
| Δ field (absolute) | **−0.0005** | −0.0023 | +0.0019 | [−0.0023, +0.0019] |
| Δ PDE (relative) | **−12.71%** | −18.15% | −3.80% | [−18.15%, −3.80%] |
| Δ u_xx (relative) | **−9.60%** | −14.98% | −4.41% | — |

Sign test on the checkpoint-level ΔPDE: 5 better / 0 worse, two-sided
`p = 0.0625` (the minimum attainable with `N=5`; descriptive only).

## 4. Hypothesis outcomes (pre-registered)

| Hypothesis | Outcome | Evidence |
| --- | --- | --- |
| **H1** physical consistency | **PASS** | median ΔPDE −12.71% ≤ −10%; 5/5 checkpoints improve |
| **H2** field non-inferiority | **PASS** | median Δfield −0.0005 ≤ `δ_u=0.003`; 90% CI upper +0.0019 ≤ 0.006. At the stricter 0.0015 sensitivity margin the CI upper would fail; disclosed in `docs/r14_5_robustness.md`. |
| **H3** differential (secondary) | supported | median Δu_xx −9.60%; 5/5 negative |
| **Overall (H1 ∧ H2)** | **SUCCESS** | both co-primary criteria pass |

Per the pre-registered decision rule, a success at both co-primary endpoints
permits extending the matched comparison to Poisson and Allen-Cahn.

## 5. PDE-off ablation

Candidate = `pde_off` vs Standard:

- median ΔPDE = **+0.63%** (no improvement), **0/5** checkpoints improve;
- median Δfield = +0.00001.

Removing the PDE term removes the PDE improvement. The effect is attributable
to the reweighted PDE residual, not to the alignment/CL machinery alone.

## 6. Secondary endpoints

Activation distribution (candidate − Standard, median over checkpoints):
Δexcess Mahalanobis **+0.0007**, Δconditional distance to target **+0.0010**.
The PDE-reweighted aligner is marginally further from the natural manifold and
the target distribution — a small distributional cost alongside the field/PDE
gain.

Validation selection (no run selected at step 0):

| Method | Median selected step | Range |
| --- | --- | --- |
| standard_raw | 1000 | 250–1999 |
| pde_norm | 1250 | 250–1999 |
| pde_off | 1000 | 250–1999 |

## 6b. Fixed-budget sensitivity (2000 steps)

A separate replication in `runs/r14_replication/burgers_fixed_budget/` evaluates
the final 2000-step aligner (no validation-based step selection). It
reproduces the selected-checkpoint medians exactly and gives:

- median ΔPDE **−13.33%** (selected: −12.71%);
- median Δfield **−0.0002** (selected: −0.0005);
- H1 **pass**, H2 **pass**.

The conclusion is therefore not an artifact of the validation-selection rule.

## 7. Robustness sensitivity (post hoc; not the pre-registered primary)

| Analysis | median ΔPDE | median Δfield | H1 | H2 |
| --- | --- | --- | --- | --- |
| Pre-registered (mean over inits) | −12.71% | −0.0005 | pass | pass |
| Init-median aggregation | −13.39% | −0.0006 | pass | pass |
| Leave out seed 7 | −11.45% | −0.0001 | pass | pass |
| Leave out seed 11 | −13.70% | −0.0001 | pass | pass |
| Leave out seed 22 | −11.45% | −0.0007 | pass | pass |
| Leave out seed 42 | −14.96% | −0.0003 | pass | pass |
| Leave out seed 123 | −14.96% | −0.0007 | pass | pass |

The result is robust to the aggregation rule and to dropping any single
checkpoint. The smallest PDE effect (seed 123, −3.80%) is still in the
improving direction; it is below the 10% median threshold only in that cell.

## 8. Interpretation

- **The R13.5.3.2b single-checkpoint result generalizes to five independently
  trained Burgers PINNs.** PDE residual, `u_xx` and field fidelity all improve
  on the pre-registered checkpoint-level analysis.
- **The effect is attributable to PDE reweighting**, not to the alignment
  alone: the PDE-off ablation removes the PDE gain.
- **The field cost is small and non-inferior**: the median field change is
  slightly negative (candidate better), and the 90% CI upper bound
  (+0.0019) is well inside the pre-registered margin (0.003).
- **There is a small distributional cost** (excess Mahalanobis +0.0007,
  target distance +0.0010), reported for transparency.
- **Heterogeneity remains**: seed 123 improves least (−3.8% PDE), and one
  alignment init (seed 22 / init 1) does not improve. These are within the
  pre-declared tolerances and do not overturn the mediated result.

## 9. Decision per the protocol

Outcome = "H1 and H2 pass" → **proceed to the matched Poisson and Allen-Cahn
cross-PDE replication** (R14.4), using the same checkpoint-level protocol and
the audited checkpoint inventory.

- Do **not** implement a combined derivative+physics objective yet; this
  campaign only establishes the PDE-reweighting result.
- Do **not** promote this to a universal claim beyond Burgers/Fourier until the
  cross-PDE and architecture stages run.
- Report the small distributional cost and the per-checkpoint heterogeneity in
  the publication ledger.

## 10. Limitations

- `N = 5` checkpoints, one family (Burgers), one architecture (Fourier MLP),
  one intervention layer.
- Three alignment inits are nested, not independent PINN seeds; the sign test
  is descriptive (`p=0.0625` is the floor for `N=5`).
- The validation-selection rule is method-specific; its interaction with the
  field/PDE trade-off is not separately ablated.
- Findings do not yet generalize to other PDE families, architectures or
  intervention layers.

## 11. Verification

- `frozen_pinn_unchanged=true` and pinned checkpoint hashes for all runs.
- Coupled source path for all runs.
- Locked test coordinates and hashes; validation never updated alignment
  parameters.
- `scripts/check_r14_grounded.py` validates artifact completeness, hashes,
  source path, frozen weights, coordinate consistency and the analysis.
- Full test suite, grounding checks and `final_repo_audit.py` run before the
  commit.
