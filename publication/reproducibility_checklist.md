# R15 reproducibility checklist

Baseline: `7579162` (experimental freeze). Last verified public merge:
`6dbcae9` (PR #13; the citation-correction merge `7593bc9` was its base); run
`git rev-parse origin/main` for the live tip. Manuscript: `paper/r15_fidelity/`;
the anonymized IEEE TAI master is `paper/r15_tai_submission/` (10 pages, 31
verified references; separate from the frozen v4.3 paper).

## Evidence and counts
- [x] 306 R14 alignment runs derived from raw per-run JSON
      (`paper/r15_fidelity/run_inventory.json`).
- [x] Five new PINN checkpoints committed with provenance
      (Allen-Cahn 11/22; seed 33 for all three families).
- [x] All runs coupled-source, frozen-PINN, finite, with manifest coordinates.
- [x] R14 checksums: 737 entries verify.
- [x] R11/R12/R13/R14/results grounding pass.
- [x] Current CI: 345 CPU-only tests across the four layers
      (`scripts/verify_all.sh`). With CUDA available, 344 pass and one
      CUDA-specific test skips. Denominator: `publication/test_denominator.md`.
- [x] R15.4 receipt: 296 passed, 1 skipped (historical, 2026-12-08).
- [x] `final_repo_audit`: 33/33 on main.

## Manuscript traceability
- [x] `evidence_matrix.csv` maps 20 claims to artifacts, counts, metrics,
      controls and status.
- [x] `publication/table_to_data.csv` maps generated tables to artifacts and
      the baseline or amended table generator.
- [x] `publication/figure_to_data.csv` maps the six planned figures to data.
- [x] Tables generated programmatically; no hand-typed numbers.
- [x] `main.tex` compiles (10 pages with figures/tables) with no undefined citations or overfull boxes.
- [x] Bibliography gate: no placeholder entries; committed `.bbl` files match a fresh BibTeX run (`scripts/check_bibliography.py`).
- [x] Citation audit: 31 R15 references verified against publisher, proceedings, JMLR or arXiv records; see `publication/citation_audit.csv`.
- [x] Anonymized IEEE TAI master at `paper/r15_tai_submission/`: 10 pages,
      title 12/15, abstract 237/250, impact 148/150, keywords 6/6; 31 cited
      references; tables, figures, supplementary CSVs, evidence matrix and run
      inventory byte-identical to `paper/r15_fidelity/`.
- [x] R15.6 post hoc field-endpoint amendment recorded in
      `docs/r15_6_field_endpoint_amendment.md`; direct-source agreement is the
      primary field endpoint, the original reference-error analysis and table
      are retained unchanged, and the amendment is not described as
      preregistered. Re-evaluation is in `analysis/r15_revision/` (133-file
      manifest; 40/40 reference-endpoint checks; 114/114 canonical checks).
- [x] Canonical submission source frozen at `paper/r15_tai_submission/` (PR #12,
      `7593bc9`); the three supplied 9-page variants and rewrite source are
      archived under `paper/archive/r15_variants/` with SHA-256 hashes and a
      not-for-submission notice (PR #13, `6dbcae9`); comparison in
      `publication/r15_rewrite_comparison.md`.
- [x] Six main figures and eleven tables generated from raw artifacts.
- [x] Six supplementary CSVs generated.
- [x] Reference-solver resolution table generated from R12 solver validation.
- [x] R12 identity/damage controls tabulated. R15.5.0 evaluated all 108 primary
      aligners with no-swap, full-donor and DAS-mediated no-swap controls:
      108/108 pass. The R12 table remains a deliberately scoped validation
      control in the manuscript.

## Integrity disclosures
- [x] Detached vs coupled source path documented; historical detached runs not
      pooled.
- [x] Invalidated CPU/CUDA coordinate-draw pass documented; corrected runs
      only.
- [x] Burgers/tanh architecture cohort excluded by the quality gate and
      reported as a limitation.
- [x] Poisson seed 123 retained; leave-one-out sensitivity reported.
- [x] R13 availability: 152/189 present, 37 missing logs, 0 mismatches; not
      complete.
- [x] Fixed-budget sample counts stated (Burgers N=5; Poisson/Allen-Cahn N=6).
- [x] BC/IC weak-gradient classification and exclusion documented.

## Before public release
- [x] Wheel builds and all 11 top-level packages import from an isolated
      install (`scripts/check_wheel.py`).
- [x] Verify licences for code, data and third-party dependencies
      (`publication/dependency_licences.md`).
- [x] Check repository for secrets/local configuration/personal information.
- [x] Confirm checkpoint-release permissions: checkpoints are repository-generated
      and covered by CC BY 4.0.
- [ ] Confirm IEEE template redistribution terms.
- [x] Formal R15.5.4 (2026-12-12): IEEE TAI selected; anonymized master at
      `paper/r15_tai_submission/` (PR #6, `d286f1a`); no submission.
- [x] R15.2 full draft and R15.3 structured review completed.
- [ ] R15.5.5: external peer review before submission.
