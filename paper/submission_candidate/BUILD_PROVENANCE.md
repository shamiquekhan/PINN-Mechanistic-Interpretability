# Build provenance — final IEEE TAI submission PDF (SRA-3.3)

- **Status:** final anonymous Regular Manuscript candidate for IEEE TAI
- **Source commit:** `807b6051e4d701da3eac247a7bb3c42cdbaa97ab` (SRA-3.3 figure-font fix)
- **Source tree:** `4745268717864cf217b2069a0912c4dd11216dc2`
- **Build finished (UTC):** 2026-12-14
- **Builder:** local `pdfTeX` toolchain; no network access during build

---

## 1. Toolchain

| Component | Version |
|---|---|
| pdfTeX | `3.141592653-2.6-1.40.28 (TeX Live 2025/Debian)` |
| BibTeX | `0.99d (TeX Live 2025/Debian)` |
| OS | Linux 7.0.0-42-generic x86_64 |
| Build class/bst | `IEEEtai.cls`, `IEEEtran.bst` (tracked in this directory) |

## 2. Fixed build date

`SOURCE_DATE_EPOCH=1797206400` (`2026-12-14T00:00:00Z`) and
`FORCE_SOURCE_DATE=1` were set for every pass. The PDF `CreationDate` and
`ModDate` are therefore fixed, and the build is reproducible.

## 3. Commands

Run from `paper/submission_candidate/`:

```sh
SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode main.tex
SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1 bibtex main
SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode main.tex
SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode main.tex
```

## 4. Artifact

| Field | Value |
|---|---|
| File | `main.pdf` |
| Pages | **10** |
| Page size | 612 × 792 pt (US Letter) |
| SHA-256 | `4abc9d097b792b8b9fb1ec27b8df96ea85b241df85a6461a973209a0515d44b6` |
| Size | 379,399 bytes |
| Build log | `SRA3_3_BUILD.log` (audit archive) |
| Build-log SHA-256 | `ac66927a084b71e93b398136ea23edddcf3865de62feeff1af9995821f017bad` |

## 5. Reproducibility

Four independent builds produced the identical SHA-256:

1. worktree build 1;
2. worktree build 2;
3. clean `git archive` of commit `807b605`;
4. clean `git archive` of commit `979cf28` (the PDF commit).

Local build directories are omitted from this upload-facing record.

## 6. Verification summary

| Check | Result |
|---|---|
| Pages | 10 |
| Undefined references/citations | 0 |
| Overfull `\hbox` warnings | 0 |
| Missing files | 0 |
| Fonts | 24 Type 1 + 6 CID TrueType, **0 Type 3**, all embedded |
| Bibliography items rendered | 32/32 (`[1]`–`[32]`) |
| Abstract length | 249 words (limit 250) |
| Keywords | 6 (required 3–6) |
| Impact statement | 148 words (required 100–150) |
| Title length | 12 words (limit 15) |
| Identity strings in PDF text | 0 |
| PDF annotations / URI actions | 0 / 0 |
| PDF Title/Author metadata | empty |

The manuscript is double-anonymous: the byline is “Anonymous Submission”, and
no acknowledgements, names, affiliations or repository links are present.

## 7. Figure provenance

The six candidate figures were regenerated from the committed artifacts with
`scripts/make_r15_figures.py` (commit `807b605`) and:

```sh
R15_FIG_OUT=paper/submission_candidate/figures python scripts/make_r15_figures.py
```

The script sets `matplotlib.rcParams["pdf.fonttype"] = 42`; the output is
CID TrueType. The historical `paper/r15_fidelity/figures` were not modified.

Figure hashes:

```text
c563538c189a817630bca890bec6987b6c1fdcfe9b751dd0c21b633fabdd40fb  activation_distribution.pdf
dedc97cec0ae9109a7d06736cbd491794681cce058a981452a3b67111d0dcb2b  architecture_overview.pdf
ca023c56d2d84d7713b7a941674c2af32ce108757f719ff6b639f0ee79b9761c  cross_pde_effects.pdf
082bdc19ad4f11c7639790230a0690f352165ce2b80b71e41ac12df56a18669b  derivative_fidelity.pdf
88c7bdbdc11e4d820f68b823913dd12457e50f6bdc7ce6e02a6274937c465d94  field_counterfactuals.pdf
ff6ca7f2b53af0f5f84c20f6b5cf536bd4c6721adc15bde3537180ae672c1de8  layer_sensitivity.pdf
```

Only `architecture_overview.pdf`, `activation_distribution.pdf` and
`derivative_fidelity.pdf` are included in the manuscript; the other three are
part of the six-figure evidence set and are carried for completeness.

## 8. Scope note

This PDF is a **submission candidate**, not evidence of submission. No IEEE
account upload, DOI, acceptance or reviewer contact is implied.

## 9. Packaging revision

The anonymous supplementary PDF, data package, upload manifest and
portal-facing templates were added after the PDF commit. No file that enters
`main.pdf` changed. The packaging-tree rebuild is checked separately and must
reproduce `4abc9d097b792b8b9fb1ec27b8df96ea85b241df85a6461a973209a0515d44b6`;
the figure hashes above are unchanged.
