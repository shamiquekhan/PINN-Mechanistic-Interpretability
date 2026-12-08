# R13.5.3.2 Burgers result reconciliation

**Purpose.** Two Burgers result groups exist and appear to disagree in the
sign of the field-fidelity change. This document traces both to their
artifacts, hashes and configurations. They are **not pooled**; the matched
locked-test group is the primary evidence.

**Baseline:** `9cb6c49` (pilot), `594cab1` (matched replication), merged tip
`3399fa9`.

---

## 1. Group A — exploratory single-initialization pilot

Artifacts (commit `9cb6c49`):

- `runs/r13_physics_fidelity/objectives/physics_das/burgers_fourier_seed7_standard_raw_coupled_lp0.0_lb0.0_li0.0_init1200.json`
- `runs/r13_physics_fidelity/objectives/physics_das/burgers_fourier_seed7_pde_norm_coupled_lp0.01_lb0.0_li0.0_init1200.json`

| Property | Value |
| --- | --- |
| PINN checkpoint | `runs/r11_causal_alignment/pinn/burgers_fourier_seed7/checkpoint.pt` |
| Checkpoint SHA-256 | `e9f8c49a761a36503bbd7f12fe868b46fa26faad5e15f5f7cd421850615a6bac` |
| Source path | `coupled` (graph-attached) |
| Objective | `standard_raw` = raw `λ_PDE = 1e-3`; candidate = normalized `λ_PDE = 0.01` |
| Normalization scale | `field_scale = 0.2716001272201538` (identical to Group B) |
| Effective raw λ for candidate | `0.0368188340` |
| Alignment initialization | CLI `init_seed = 1200`; **actual aligner seed = 7 + 1200 = 1207** |
| Training coordinates | default draw, `sample_counterfactuals(seed=18)` → coordinate seed `1009` |
| Training-coordinate hash (reconstructed) | `6390d529…6866b` |
| Evaluation coordinates | default draw, `enumerate_counterfactuals(seed=40)` → coordinate seed `57` |
| Evaluation-coordinate hash (reconstructed) | `55ac4872…08a3` |
| Test parameter values | 4 values (0.0225, 0.0325, 0.0450, 0.0500) |
| Steps / optimizer | 2000 / Adam lr 3e-3, cosine, clip 1.0 |
| Frozen PINN verified | `frozen_pinn_unchanged = true` |

Coordinate hashes come from `runs/r14_replication/audits/r13_burgers_pilot_coordinates.json`,
regenerated with `scripts/reconstruct_r13_pilot_coords.py`; the pilot did not
save them, so this is a deterministic reconstruction, not a saved artifact.

### Group A metrics (pilot evaluation coordinates)

| Method | Field | Agreement | PDE/ex | PDE/global | u_xx |
| --- | --- | --- | --- | --- | --- |
| `standard_raw` | 0.0487678 | 0.0446380 | 0.6094373 | 0.2869740 | 0.1851825 |
| `pde_norm` 0.01 | 0.0499351 | 0.0404003 | 0.5196654 | 0.2355935 | 0.1636345 |
| Δ (std − candidate) | **−0.0011673** | +0.0042377 | +0.0897719 | +0.0513805 | +0.0215480 |

In Group A the candidate has **worse** field error by `0.00117` (field delta
negative) but **better** agreement with the direct source (`Δ` positive).

---

## 2. Group B — matched three-initialization replication

Artifacts (commit `594cab1`): `runs/r13_physics_fidelity/objectives/physics_das/burgers_replication/`.

| Property | Value |
| --- | --- |
| PINN checkpoint | same file, SHA-256 `e9f8c49a…a6bac` |
| Source path | `coupled` (graph-attached) |
| Objective | `standard_raw` raw `λ_PDE = 1e-3`; candidate normalized `λ_PDE = 0.01` |
| Normalization scale | `field_scale = 0.2716001272201538` |
| Effective raw λ | `0.0368188340` |
| Alignment seeds | `7, 108, 209` |
| Training coordinates | locked draw, seed `607`, hash `33f6a053…4b4217`, 2048 rows |
| Validation coordinates | locked draw, hash `4def142d…5f215b8`, 512 rows |
| Test coordinates | locked draw, hash `289ff92a…3802a`, 96 rows |
| Test parameter values | same 4 values as Group A |
| Steps / optimizer | 2000 / Adam lr 3e-3, cosine, clip 1.0 |
| Frozen PINN verified | `frozen_verification.json` + `manifest.json` |

### Group B metrics (locked test coordinates)

| Init | Method | Field | PDE/ex | PDE/global | u_xx |
| --- | --- | --- | --- | --- | --- |
| 0 | standard | 0.0611672 | 0.4361863 | 0.4887856 | 0.2484335 |
| 0 | pde_norm | 0.0593220 | 0.3350722 | 0.3834375 | 0.2279805 |
| 1 | standard | 0.0611419 | 0.4328892 | 0.4859529 | 0.2488630 |
| 1 | pde_norm | 0.0591236 | 0.3329166 | 0.3825585 | 0.2286133 |
| 2 | standard | 0.0617604 | 0.4435303 | 0.4973166 | 0.2504166 |
| 2 | pde_norm | 0.0596640 | 0.3419935 | 0.3926484 | 0.2295011 |

| Init | Δ field | Δ PDE/ex | Δ global | Δ u_xx |
| --- | --- | --- | --- | --- |
| 0 | +0.0018452 | +0.1011141 | +0.1053481 | +0.0204530 |
| 1 | +0.0020183 | +0.0999726 | +0.1033944 | +0.0202497 |
| 2 | +0.0020964 | +0.1015368 | +0.1046682 | +0.0209155 |

In Group B the candidate has **better** field error in all three inits.

---

## 3. What differs between the groups

| Factor | Group A | Group B | Same? |
| --- | --- | --- | --- |
| PINN checkpoint hash | `e9f8c49a…` | `e9f8c49a…` | **yes** |
| Source path (coupled) | yes | yes | **yes** |
| Objective definition | raw 1e-3 / norm 0.01 | raw 1e-3 / norm 0.01 | **yes** |
| Normalization scale | 0.27160013 | 0.27160013 | **yes** |
| Test parameter values | 4 values | 4 values | **yes** |
| Steps / optimizer / LR | 2000 / Adam 3e-3 | 2000 / Adam 3e-3 | **yes** |
| Alignment seed | 1207 | 7 / 108 / 209 | no |
| Training coordinate draw | seed 1009 | seed 607 | no |
| Evaluation coordinate draw | seed 57 | locked `289ff92a…` | no |

The two groups differ **only** in alignment initialization and coordinate
draws. The objective, checkpoint, source path, normalization and optimizer are
identical.

## 4. Magnitude of the discrepancy

- Baseline (standard) field error moves from **0.04877** (Group A coords) to
  **0.06117** (Group B coords): a shift of **0.0124**, i.e. **25%** of the
  Group A baseline.
- The Group A method effect was **−0.00117**.
- The Group B method effect is **+0.00185 to +0.00210**.

The coordinate-draw shift in the baseline (`0.0124`) is about **10×** the
Group A method effect and **6–7×** the Group B method effect. The sign flip is
therefore dominated by the evaluation/training coordinate draw, not by the
objective. The Group A result is a single-draw estimate whose baseline was not
comparable to the locked test sample.

## 5. Resolution

- The two groups are **not pooled** and no aggregate is reported.
- **Group B (matched, locked test, 3 alignment inits) is the primary
  evidence.** It passes the provenance checks: same checkpoint, coupled
  source, exact baseline reproduction, hashed disjoint coordinates, frozen
  PINN.
- Group A remains **exploratory** and is retained for the record. Its sign
  should not be quoted as a competing result.
- The reconciliation does not establish that "PDE reweighting always improves
  field error"; it establishes that on the locked Burgers cell the field and
  physical endpoints move together, and that single-draw field comparisons are
  unstable at the ~25% baseline level.

## 6. Consequence for R14

R14 must keep the evaluation coordinate set fixed across methods and report
the **baseline** field error alongside the paired delta. A minimum requirement
is that the observed method effect be larger than the across-coordinate-set
baseline variability measured here (≈0.012 for Burgers). This is captured in
`docs/r14_protocol.md` as the field-fidelity margin rationale.
