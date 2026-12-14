# Supplementary material — IEEE TAI candidate (R15.6)

Anonymized supplementary package for *Physical and Counterfactual Fidelity
of Distributed Causal Interventions in Physics-Informed Neural Networks*.
It contains no author names, affiliations, contact details,
acknowledgements, funding information or repository links.

## Upload artifacts

| File | Contents |
|---|---|
| `supplementary.pdf` | Six-page compiled supplement: positioning table (Table S1, Section S2), fidelity-metric summary (S2, S3), pre-declared margin-transfer grid (S3, S4), distributional diagnostics with a descriptive summary table (S5, Table S4), data dictionary (S6, Table S5), and artifact inventory and checksums (S7). |
| `R15_6_supplementary_data.zip` | Deterministic data package: the nine CSVs, this README and `SHA256SUMS`. |

The PDF is the primary supplementary upload. The ZIP is the optional data
package for portals that accept a dataset archive.

## Source files

| File | Role |
|---|---|
| `supplementary.tex` | Supplement master. |
| `distribution_methods.tex` | Implemented distributional diagnostics, converted from `DISTRIBUTION_METHODS.md`. |
| `DISTRIBUTION_METHODS.md` | Markdown source of the methods note. |
| `tables/positioning.tex` | Contextual positioning table relocated from the manuscript in SRA-3.2. |
| `tables/metrics.tex` | Fidelity-metric summary table relocated from the manuscript; identical to `../tables/metrics.tex` apart from the `[H]` placement. |
| `tables/margin_sensitivity.tex` | Pre-declared margin-transfer grid transcribed from `../tables/margin_sensitivity.tex`. |

## Build

From this directory:

```sh
SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1 \
  pdflatex -interaction=nonstopmode supplementary.tex
SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1 \
  pdflatex -interaction=nonstopmode supplementary.tex
```

| Field | Value |
|---|---|
| Pages | 6 |
| SHA-256 | `44105fb884be8da1b759b61cb4a12382c3f860df89d302856c7eefd70bae545b` |
| Page size | 612 × 792 pt (US Letter) |
| Fonts | Type 1 only, all embedded; 0 Type 3 |
| Overfull boxes | 0 |
| Identity strings | 0 |

Two consecutive builds with the fixed epoch produced the same SHA-256.

## Data files

| File | Rows | Contents |
|---|---:|---|
| `architecture_layers.csv` | 9 | Architecture and layer sensitivity. |
| `checkpoint_quality.csv` | 18 | Per-checkpoint quality diagnostics and frozen checkpoint hash. |
| `distribution.csv` | 18 | Distributional diagnostic differences. |
| `fixed_budget.csv` | 3 | Fixed-budget cohorts. |
| `margin_sensitivity.csv` | 48 | Pre-declared margin-transfer grid. |
| `parameter_pairs.csv` | 36 | Ordered base/source test-index pairs. |
| `parameter_values.csv` | 51 | 17-point parameter grid per family. |
| `per_checkpoint_cross_pde.csv` | 54 | Per-initialization cross-PDE effects. |
| `per_checkpoint_derivative.csv` | 6 | Derivative-aware DAS effects for Burgers. |

Column definitions and aggregation rules are in the compiled supplement
(Sections S3–S6).

## Data provenance

The CSVs are generated from the committed per-run artifacts by
`scripts/generate_r15_supplementary.py`,
`analysis/r15_revision/export_parameter_pairs.py` and
`analysis/r15_revision/recompute_endpoints.py`. The supplement transcribes
the implemented diagnostics and introduces no new result, selection rule or
claim.

`SHA256SUMS` covers the nine CSVs and this README. Verify with:

```sh
sha256sum -c SHA256SUMS
```
