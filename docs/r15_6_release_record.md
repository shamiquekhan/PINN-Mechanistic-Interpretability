# R15.6 release record

Version-specific record for the R15.6 referee revision. This is an addendum; it
does **not** modify the historical release receipt in
[`publication/release_manifest.md`](../publication/release_manifest.md), which
remains accurate for the earlier snapshot it describes.

## Baseline

| Item | Value |
| --- | --- |
| Branch | `r15.6-referee-revision` |
| Base | `d775b1897dfb6c4e0ed18f7a14e30f1f6d7ac9c4` |
| Scientific revision | `16617f7068923736096ba5394a9bbf9b7b35a31c` |
| Distributional methods | `6d97f42129e77e3d0b7c9b1f824f8a1362264e4b` |
| Activation-split correction | `5ee2390c5b5d86f3e87a8078054809ce1ff9915e` (tip) |
| Distinct files changed | 96 (+3,699 / −606) |

The two-commit baseline earlier reported is intact and remains exactly
recoverable at `6d97f42`. `5ee2390` is a documentation correction added on top:
it fixes the stated activation sample size (the implemented tensor is 2048 rows
= 256 pairs × 8 coordinates, split 1024/1024) and replaces "natural manifold"
with "natural-activation reference distribution". It changes no result, table,
JSON value, endpoint or frozen artifact, and the manuscript remains 10 pages.

## Artifact hashes

| Artifact | Pages | SHA-256 |
| --- | ---: | --- |
| `paper/r15_tai_submission/main.pdf` (anonymous) | 10 | `2c6fd13244b882f1b9e7a29006556a6de1aa3bfdbc833fd43b9552d8f115c5fd` |
| `paper/r15_fidelity/main.pdf` (author-identified) | 11 | `0a1816e36d3e82e3484b5f55711992380f2d005ead4b06cbc669ae23d5394f02` |

The earlier hash `b78b2fb9…71cf72` belongs to the build at `16617f7` and must
not be substituted for the final PDF.

## Verification status

| Check | Status |
| --- | --- |
| TAI submission contract (`scripts/check_r15_tai_submission.py`) | PASS — 10 pages, 247/250 abstract, 148/150 impact, 6/6 keywords, byte-identical evidence |
| CPU suite | 345 passed, 1 skipped (recorded run) |
| Audit tests | 6 passed |
| Grounding (`scripts/check_results_grounded.py`) | PASS — 737 artifacts |
| Lint ratchet | 0 newly introduced |
| `analysis/r15_revision/manifest.csv` | 146 entries, 0 missing, 0 mismatched |
| `scripts/verify_all.sh` | PASS with the explicit `--allow-branch` override (the release-time `Branch = main` assertion is permitted; this is not an unconditional 33/33) |

Results above are recorded from the revision session unless marked as a fresh
check. Remote CI at the `5ee2390` tip has **not** been verified.

## Scientific limits that must remain visible

1. The direct-source agreement endpoint is **post hoc**. The original
   reference-error analysis is retained and is not replaced.
2. Poisson agreement is **fragile and extrapolation-weighted**: N=6 median
   −0.00404, N=5 (drop seed 33) −0.00649 with upper +0.00925, in-range subset
   (2 pairs × 8 = 16 points) +0.000214, 3/6.
3. Effective raw PDE coefficients differ by family (Burgers 35–39×, Poisson
   21–30×, Allen–Cahn 18–19× relative to raw 1e-3), so cross-family differences
   are **not** dose-matched.
4. The BC/IC audit covers **13 of 18** checkpoints (39 rows), not the full
   primary cohort.
5. The derivative-aware objective includes a direct `u`-matching term, so its
   agreement gain is partly by construction.
6. The distributional diagnostic is secondary and descriptive; the covariance
   uses 1024 activations at one layer with 0.9/0.1 shrinkage and a
   pseudo-inverse.

## Reviewer package scope

The anonymous reviewer package supports inspection (P0), integrity verification
(P1), table re-derivation (P2) and selected analysis regeneration (P3). It does
**not** support full pipeline execution (P4) or PINN retraining (P5). It is not
tracked in this repository; re-executing the alignment or retraining the models
requires the project code plus the frozen checkpoint files.

## Review status

External technical review has **not** started. `docs/r15_reviewer_audit.md` is
an internal self-audit and does not count. The repository is public, so the
planned activity should be described as **independent pre-submission technical
review**, not double-anonymous peer review.

## Submission status

Not submitted. IEEE TAI submission requires a separate, explicit author
decision and its own administrative checks.
