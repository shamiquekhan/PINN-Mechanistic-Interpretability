# R15 fidelity manuscript (separate from the frozen v4.3 paper)

**Working title:** *Physical and Counterfactual Fidelity of Distributed Causal
Interventions in Physics-Informed Neural Networks*

**Status:** R15.4 manuscript and release-readiness package complete; R15.5.3
provenance audit complete; post-review
release-identity consolidation merged at `ccd18c01` (PR #3; reviewed candidate
`ddf4c28`), and the release-record consistency updates merged at `4cad501`
(PR #4) and `83ff04c` (PR #5). **R15.5.4 venue selection is complete:** IEEE
TAI was selected on 2026-12-12 and the anonymized submission master is
[`paper/r15_tai_submission/`](../r15_tai_submission/), merged at `d286f1a`
(PR #6). A repo-wide prose humanization pass merged at `57bf10b` (PR #8).
**R15.6 revision (2026-12-13):** a post hoc field-endpoint amendment makes
direct-source agreement the primary field endpoint; the original
reference-error analysis is retained unchanged. The amendment record is
[`docs/r15_6_field_endpoint_amendment.md`](../../docs/r15_6_field_endpoint_amendment.md),
and the re-evaluation is in `analysis/r15_revision/`. R15.5.5 external review
is not started. The experimental programme
(R11–R14.7) is frozen at commit `7579162`; the public evidence snapshot is
`aa2c62f`. This directory is a separate manuscript; `paper/main.tex` (the v4.3
SAE/PINN paper) is not modified.

**Repository map:** [`docs/paper_repository_map.md`](../../docs/paper_repository_map.md)
records the claim-to-artifact chain, frozen commits and exclusions. Release
identity and verification receipts are in
[`publication/release_manifest.md`](../../publication/release_manifest.md).

## Scope and evidence tier

- **Included:** R11–R14.7 coupled-source DAS/fidelity experiments; six
  checkpoints per family; three nested alignment initializations; Burgers,
  Poisson and Allen–Cahn.
- **Exploratory/historical:** R13.5.2 detached-source MMD/CL objectives and the
  R13 coefficient pilot; never pooled with the coupled-source primary results.
- **Not included:** the v4.3 SAE/PCA campaign, a 2D PDE family, architecture
  independence beyond the Poisson/Fourier cohort, a coupled-source MMD ranking,
  or a validated combined derivative+physics objective.
- **Partial evidence:** R13 is 152/189 present (37 missing logs, 0 mismatches)
  and is not described as complete.

## Build

```bash
cd paper/r15_fidelity
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

`IEEEtai.cls` (IEEE TAI) and `IEEEtran.bst` are included so the manuscript
compiles independently. This directory remains the source/review draft. The
anonymized IEEE TAI submission master is
[`paper/r15_tai_submission/`](../r15_tai_submission/); it preserves every
scientific file byte-for-byte. Both copies now share the R15.6 prose; the TAI
master anonymizes the author block and is checked against the venue limits.

## Evidence rule

Every numerical table is generated from raw run artifacts:

```
runs/... JSON -> scripts/generate_r15_tables.py -> paper/r15_fidelity/tables/*.tex
analysis/r15_revision/endpoint_results.json
  -> analysis/r15_revision/make_tables.py -> amended tables
```

Do not hand-edit table numbers. `scripts/generate_r15_tables.py` verifies the
expected checkpoint count and fails on missing or incomplete studies.

## Provenance maps

- `evidence_matrix.csv` — claim ID, section, claim, artifacts, checkpoint/run
  counts, metric, control, statistical result, source path, evidence status,
  caveat.
- `run_inventory.json` — 306 R14 alignment runs derived from per-run JSON.
- `../../publication/figure_to_data.csv` — planned figures and data sources.
- `../../publication/table_to_data.csv` — generated/planned tables and data
  sources.
- `../../docs/r15_evidence_audit.md` — baseline verification and reporting
  decisions.

## Layout

```
main.tex
references.bib
IEEEtai.cls
IEEEtran.bst
sections/        abstract, impact, intro, related work, formulation,
                 methodology, validation, fidelity, distribution,
                 PDE reweighting, replication, architecture/layers,
                 derivative, discussion, limitations, conclusion
tables/          generated LaTeX tables
figures/         planned figures (R15.1)
supplementary/   per-checkpoint and secondary tables (R15.1)
```

## Status of sections

- Methods, formulation and validation: drafted from the frozen protocol;
  validation reports the completed R15.5.0 per-checkpoint identity controls
  (108/108).
- Results: verified tables included; prose uses the N=6 and derivative
  numbers, and reports the amended direct-source agreement endpoint beside the
  original reference-error analysis.
- Introduction, related work, discussion, limitations and conclusion: revised
  for the R15.6 four-quantity thesis.
- Abstract: the source and anonymized masters share the revised abstract; the
  TAI master is checked against the 250-word limit.

## What this manuscript does not claim

- Universal superiority of PDE reweighting.
- Architecture independence from one alternative cohort.
- A coupled-source MMD ranking.
- A validated combined derivative+physics objective.
