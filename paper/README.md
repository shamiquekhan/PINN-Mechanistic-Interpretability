# `paper/` — Manuscripts

This directory contains two separate manuscripts. They share code and
infrastructure but have different protocols, evidence tiers and claim ledgers.

| Manuscript | Source | Status | Evidence map |
| --- | --- | --- | --- |
| **R15 fidelity/DAS** — *Physical and Counterfactual Fidelity of Distributed Causal Interventions in Physics-Informed Neural Networks* | [`r15_fidelity/`](r15_fidelity/) | Current journal draft (R15.4); R15.5.3 audit complete; **R15.5.4 complete** — IEEE TAI selected, anonymized master at [`r15_tai_submission/`](r15_tai_submission/) (PR #6, `d286f1a`); repo-wide humanization at `57bf10b` (PR #8); R15.5.5 external review not started; not submitted | [`r15_fidelity/evidence_matrix.csv`](r15_fidelity/evidence_matrix.csv) |
| **v4.3 SAE/PCA** — *When Sparse Features Become Mechanistic: Representation Geometry and Causal Interpretability in Physics-Informed Neural Networks* | [`main.tex`](main.tex) | Frozen publication campaign | [`RESULTS.md`](../RESULTS.md) |

The repository-wide claim-to-artifact map, frozen commits and exclusions are in
[`docs/paper_repository_map.md`](../docs/paper_repository_map.md). The R15
study is not the evidence base for the v4.3 paper, and vice versa. The last
verified public merge is `57bf10b` (PR #8; the R15.5.4 merge `d286f1a` was its
base); run `git rev-parse origin/main` for the live tip. The R15 evidence
snapshot is `aa2c62f`.

## v4.3 manuscript (`main.tex`)

Full LaTeX manuscript (v4.3 evidence state: complete prose, 10 figures,
7 artifact-generated tables, 17-page compiled PDF — H1–H19 + R1–R5,
PhysSAE reconciliation, the within-PINN architecture boundary as the
centerpiece). The historical v3 draft skeleton is
[`docs/paper_draft.md`](../docs/paper_draft.md) (marked HISTORICAL);
this directory is the frozen v4.3 artifact.

### Layout

| File | Purpose |
| --- | --- |
| `main.tex` | Full manuscript (all sections in prose; tables `\input`) |
| `references.bib` | Citation backbone (placeholder entries resolved 2026-12-12; verify remaining bibliographic details before submission) |
| `main.pdf` | Reference build (17 pages) |
| `tables/*.tex` | **Generated** by `scripts/generate_tables.py` from `runs/` JSONs — do not hand-edit |
| `figures/` | Copies of `figures/generated/*.png` (refreshed by `scripts/generate_figures.sh`) |
| `supplementary/` | Appendices (proofs from `docs/theory_activation_rank.md`, full protocol text) |
| `arxiv_package/` | Self-contained submission bundle (README = submission checklist) |

### Build

```bash
bash scripts/generate_tables.sh                  # regenerate tables from artifacts
cp figures/generated/*.png paper/figures/        # if you want figures in the build
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

### Discipline rules

1. **No hand-entered numbers**: every quantitative value in the tables comes
   from the authoritative `runs/` artifacts via `scripts/generate_tables.py`.
   If a number looks wrong, fix the pipeline, not the table.
2. **Traceability**: each table maps to an experiment row in
   [`docs/experiment_matrix.md`](../docs/experiment_matrix.md).
3. **Claims ladder**: the strength of every claim is governed by
   [`RESULTS.md` §8](../RESULTS.md); the paper cannot outrun the claim ladder.

## R15 fidelity manuscript (`r15_fidelity/`)

Nine-page IEEE TAI draft covering the R11–R14.7 fidelity/DAS results. It is a
separate manuscript; `main.tex` is not modified by it.

### Build

```bash
cd paper/r15_fidelity
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

### Regenerate outputs

```bash
python scripts/inventory_r15_runs.py          # 306/306 alignment runs
python scripts/generate_r15_tables.py         # 9 tables, count-checked
python scripts/generate_r15_supplementary.py  # 6 CSVs
python scripts/make_r15_figures.py            # 6 figures
python scripts/check_r15_grounded.py          # claim grounding
```

### Evidence discipline

Same rules as the v4.3 paper: no hand-entered table numbers; committed
artifacts are the source of truth. The R15 evidence matrix has 20 claims,
including the unsupported boundary claims C19/C20, and the run inventory covers
306 alignment runs. Scope, frozen commits and known gaps are recorded in
[`docs/paper_repository_map.md`](../docs/paper_repository_map.md).
