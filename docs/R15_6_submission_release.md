# R15.6 — IEEE TAI submission release (current status addendum)

> **Current-release addendum.** It supplements, and does **not** overwrite, the historical
> receipts (`publication/release_manifest.md`, `docs/paper_repository_map.md`) and the historical
> technical-review distributions. Those remain authoritative for their historical state.

---

## 1. What this release is

This branch (`submission/ieee-tai-ready`) prepares a **separately authored** manuscript for
submission to IEEE Transactions on Artificial Intelligence (TAI). It is **not** a replacement of
the frozen research candidate and **not** a rewrite of the technical-review distributions.

| Object | Identity | Status |
|---|---|---|
| Frozen research candidate | commit `5ee2390c5b5d86f3e87a8078054809ce1ff9915e`, tree `89b849d6814dfd39655c08810b657b3a74d7f03e` | frozen |
| Technical-review distributions | `R15_release/R15.6_distribution_v2` / `.1` / `.2` (outside this repo) | frozen |
| Original author manuscript | `paper/r15_fidelity/` | preserved |
| Original anonymized master | `paper/r15_tai_submission/` | preserved |
| **Submission manuscript source** | `paper/submission_candidate/` | current (this branch) |

## 2. Supported reproduction scope — P0–P3 only

| Level | Supported | Meaning |
|---|---|---|
| P0 | yes | inspect repository and evidence |
| P1 | yes | verify artifact integrity/hashes |
| P2 | yes | re-derive reported tables from stored per-run records |
| P3 | yes | selected, explicitly scoped analyses |
| P4 | **no** | full-pipeline execution |
| P5 | **no** | model retraining |

The frozen checkpoints are not distributed with the manuscript. See
`docs/submission_environment.md` and `docs/submission_ci_plan.md`.

## 3. Scientific corrections relative to the frozen PDF

The submission source applies the corrections in
`R15_release/audit/submission_readiness/SRA1_CORRECTIONS_APPLIED.md`, notably: the N=6
preregistration statement (adaptive extension, not independent confirmation), the PDE-off objective
description (two objective implementations, not a single-coefficient ablation), the nominal N=6
sign test, the analytic binomial probability `P(Bin(5,0.2)≥3)=0.05792`, and the row-level
distributional split.

## 4. What this addendum does not claim

- It does not claim the manuscript has passed external independent review.
- It does not claim full (P4/P5) reproducibility.
- It does not claim CI has run for this branch (see `docs/submission_ci_plan.md`).
- It does not claim the software test suite has executed in this environment.

## 5. History

| Stage | Commit | Note |
|---|---|---|
| Base | `5ee2390` | frozen research candidate |
| SRA-1 | `92d4e35` | first submission corrections |
| SRA-2 | (this commit) | documentation/environment/CI/licensing prep |