# Figures (R15.6 submission candidate)

All six PDFs are generated from committed run artifacts by
`scripts/make_r15_figures.py`. The generator sets
`matplotlib.rcParams["pdf.fonttype"] = 42` (CID TrueType), so the figures pass
IEEE PDF eXpress font checks. Do not hand-edit or hand-draw result plots.

## Used in the manuscript

Upload these individually if the portal requests figure files:

- `architecture_overview.pdf`
- `activation_distribution.pdf`
- `derivative_fidelity.pdf`

## Evidence set (not in the manuscript)

These complete the six-figure evidence set but are not referenced in the
current manuscript text; do not upload them as manuscript figures:

- `cross_pde_effects.pdf`
- `field_counterfactuals.pdf`
- `layer_sensitivity.pdf`

## Regenerate

From the repository root:

```sh
R15_FIG_OUT=paper/submission_candidate/figures \
  python scripts/make_r15_figures.py
```

The `R15_FIG_OUT` override keeps the frozen `paper/r15_fidelity/figures`
untouched. Page sizes and numeric labels are unchanged from the R15.1
originals; only font encoding and glyph antialiasing differ.
