# R15 fidelity manuscript (separate from the frozen v4.3 paper)

**Working title:** *Physical and Counterfactual Fidelity of Distributed Causal
Interventions in Physics-Informed Neural Networks*

**Status:** R15.2 full draft, R15.3 review and R15.4 release-readiness package complete (9 pages, six figures, nine tables). The experimental programme (R11–R14.7) is frozen
at commit `7579162`. This directory is a new manuscript; `paper/main.tex`
(the v4.3 SAE/PINN paper) is not modified.

## Build

```bash
cd paper/r15_fidelity
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

`IEEEtai.cls` (IEEE TAI) and `IEEEtran.bst` are included so the manuscript
compiles independently. No journal template beyond the provided TAI class is
selected; venue-specific conversion is deferred.

## Evidence rule

Every numerical table is generated from raw run artifacts:

```
runs/... JSON -> scripts/generate_r15_tables.py -> paper/r15_fidelity/tables/*.tex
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

- Methods, formulation and validation: drafted from the frozen protocol.
- Results: verified tables included; prose uses the N=6 and derivative
  numbers.
- Introduction, related work, discussion, limitations and conclusion:
  structured drafts to be expanded in R15.2.
- Abstract: working draft, to be finalized after the statistical audit.

## What this manuscript does not claim

- Universal superiority of PDE reweighting.
- Architecture independence from one alternative cohort.
- A coupled-source MMD ranking.
- A validated combined derivative+physics objective.
