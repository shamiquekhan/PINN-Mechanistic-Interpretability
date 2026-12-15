# IEEE TAI submission candidate (double-anonymous)

**Status:** structurally complete for an IEEE TAI *Original Research Regular
Manuscript*. The manuscript prose is a working draft that the author is
rewriting; the required sections, disclosures, figures, supplement and
metadata scaffolding are present. **Not submitted.** No IEEE account, fee,
DOI or portal upload is implied.

Identity-bearing portal text is deliberately **outside** this directory:
[`../submission_portal/PORTAL_STATEMENTS.md`](../submission_portal/PORTAL_STATEMENTS.md).

## Directory map

| Path | Role |
|---|---|
| `main.pdf` | Anonymous 10-page rewritten manuscript, SHA-256 `f9cb0de41265af11b13b6c715c9114ebab78f22faf2c42016c4d15b5a38dd3e4`. |
| `main.tex` | Manuscript master. |
| `sections/` | Section sources (abstract through conclusion). |
| `tables/` | Table sources. The metrics table is retained for the supplement; the positioning table lives in `supplementary/tables/`. |
| `figures/` | Six generated figure PDFs; three are used in the manuscript. |
| `references.bib` | 32 verified bibliography entries. |
| `main.bbl` | Generated bibliography for portals that request LaTeX source. |
| `supplementary/` | Six-page supplement (five tables), nine data CSVs, checksums and deterministic data ZIP. |
| `SUBMISSION_MANIFEST.md` | Upload map and package checksums. |
| `BUILD_PROVENANCE.md` | Reproducible build record (internal; not a submission item). |
| `citation_audit_r15_tai_v2.csv`, `citation_claim_map_r15_tai_v2.md`, `evidence_matrix.csv`, `run_inventory.json` | Internal audit records; not uploaded. |

## Build

From this directory:

```sh
SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode main.tex
SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1 bibtex main
SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode main.tex
SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode main.tex
```

The fixed epoch is `2026-12-14T00:00:00Z`. The rewritten PDF is 10 pages and
has SHA-256 `f9cb0de41265af11b13b6c715c9114ebab78f22faf2c42016c4d15b5a38dd3e4`.
The supplement is built separately; see `supplementary/README.md`.

## Anonymity — never add these here

IEEE TAI uses double-anonymous review. Do **not** add author names,
affiliations, emails, ORCIDs, acknowledgements, funding statements, AI-use
disclosure text, repository/GitHub links or local filesystem paths to
anything in this directory, including figures, tables, references and the
supplement. Put them in `../submission_portal/PORTAL_STATEMENTS.md`; the
portal collects them outside the manuscript.

## TAI limits

| Item | Current | Limit |
|---|---:|---|
| Pages | 10 | 10 normal (15 maximum, US$200/extra page) |
| Title | 12 words | 15 words |
| Abstract | 230 words | 250 words |
| Impact statement | 148 words | 100–150 words |
| Keywords | 6 | 3–6 |
| Running head | portal field only | 25 characters |

The PDF has no running head; set it in the portal. A 24-character candidate is
`Causal Fidelity in PINNs`.

## If you rewrite the manuscript

1. Keep the required structure: title, abstract, impact statement, body,
   conclusion/future work, references, and the supplementary material pointer.
2. Keep the D1–D8 limitations, the post hoc endpoint disclosure, the small-*n*
   qualifications and the “agreement is not accuracy” wording.
3. If a reported number changes, regenerate the affected table, figure or
   supplement CSV and update the hashes in `BUILD_PROVENANCE.md` and
   `SUBMISSION_MANIFEST.md`.
4. Do not add identity, acknowledgements or funding text to the PDF or
   supplement. The supplement is already self-contained, so the existing
   pointers may stay or go.
5. If any section contains AI-generated text, cite the AI system in that
   section and disclose its use in the portal acknowledgements, per IEEE
   policy.

## Package checks (current artifacts)

- Main PDF: 10 pages, 32/32 references, 0 undefined references/citations,
  0 overfull boxes, 0 Type 3 fonts, 0 unembedded fonts, 0 identity strings,
  0 annotations/URI actions, empty Title/Author metadata.
- Supplement: 6 pages, 5 tables (S1–S5), 0 Type 3 fonts, all fonts embedded,
  0 overfull boxes, 243 data rows, checksums verified.
