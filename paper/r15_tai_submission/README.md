# IEEE TAI submission master (anonymized)

**Status:** converted, prose-humanized and citation-audited for IEEE Transactions
on Artificial Intelligence (TAI) double-anonymous review on 2026-12-12.
**Not submitted.** No author account, fee payment, ORCID link or portal upload
has been performed.

**Source:** `paper/r15_fidelity/` at commit `680c3c5` on branch
`research/r15-5-4-venue`.

**Venue decision:** IEEE TAI was selected on 2026-12-12. The comparison and
rationale are in [`docs/r15_5_4_venue_matrix.md`](../../docs/r15_5_4_venue_matrix.md).
TMLR remains the better fit on the paper's merits but cannot accept submissions
until 2027-01-04; TNNLS remains the prestige alternative.

## What changed from the source manuscript

Anonymity, accessibility, prose style and bibliography metadata changed. No
claim, number, endpoint, margin, seed, cohort, table, figure or evidence file
changed.

| Item | Source | Submission master |
| --- | --- | --- |
| Author block | Name, date, public GitHub URL | `Anonymous Submission` |
| Abstract | 183 words, technical opening | 209 words, plain-language opening; all numbers and claims preserved |
| Impact statement | 118 words | 122 words, plain-language version; same claims |
| Prose sections | Technical AI-style phrasing | Humanized throughout: staged contrasts, inflated significance and stock connectors removed |
| Related work | 9 cited references | 29 verified cited references; all entries cited and audited in `publication/citation_audit.csv` |
| `physsae2026` metadata | Placeholder `PhysSAE authors` | Verified arXiv title and authors (Patil, Eshwar R. A., Honnavar) |
| Tables, figures, supplementary | — | Byte-identical to `paper/r15_fidelity/` |
| `evidence_matrix.csv`, `run_inventory.json` | — | Byte-identical to `paper/r15_fidelity/` |

All prose sections differ from the source. `scripts/check_r15_tai_submission.py`
allows prose changes but enforces the byte-identity of every evidence-bearing
file, an unchanged multiset of numeric tokens, and retention of every source
citation; the four corrected keys are mapped to their verified replacements.

## IEEE TAI limits

| Item | Current | Limit | Status |
| --- | ---: | ---: | --- |
| Pages | 10 | 10 normal; 15 maximum | At the normal limit, no over-length charge |
| Title | 12 words | 15 | Pass |
| Abstract | 209 words | 250 | Pass |
| Impact statement | 122 words | 100–150 | Pass |
| Keywords | 6 | 3–6 | Pass |
| Anonymity | No name, email, URL or absolute path in sources or PDF | Double-anonymous | Pass |

Word counts exclude LaTeX comments and treat `\%` as an escaped character, not
a comment. The source abstract is 183 words under the same rule. The earlier
171-word count came from a comment stripper that truncated lines at `\%`; it
was wrong and has been corrected in the venue matrix.

## Build

```bash
cd paper/r15_tai_submission
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

`IEEEtai.cls`, `IEEEtran.bst` and the generated `main.bbl` are included so the
master builds from this directory alone.

## Pre-submission checklist

Completed:

- [x] Select IEEE TAI and preserve the comparison record.
- [x] Anonymize the author block, remove the public GitHub URL and scan the
      sources and PDF for identity, email and absolute-path leaks.
- [x] Rewrite the abstract and impact statement for broad AI accessibility
      without changing claims or numbers.
- [x] Humanize all prose sections, preserving every numeric token and citation.
- [x] Audit every reference against publisher, proceedings, JMLR or arXiv records
      and expand the bibliography from 14 to 29 cited references.
- [x] Record the audit in `publication/citation_audit.csv` and the
      claim-to-citation map in `publication/citation_claim_map.md`.
- [x] Correct the `physsae2026` placeholder metadata.
- [x] Verify page, title, abstract, impact and keyword limits.
- [x] Keep tables, figures, supplementary files, evidence matrix and run
      inventory byte-identical.

Open before submission:

- [ ] Run an external similarity check and keep the index under TAI's 20%
      straight-reject threshold.
- [ ] Add ORCIDs and complete the IEEE author profiles.
- [ ] Choose traditional (no APC) or open access (US$2,995 in 2027) and check
      institutional discounts.
- [ ] Prepare separate figure files and the IEEE Author Portal upload.
- [ ] Confirm the AI-text disclosure wording.
- [ ] Decide whether to post a preprint before or after the first decision.
- [ ] Resolve the IEEE TAI sample-manuscript redistribution question before any
      public release announcement.

## What this directory does not do

- It does not submit the manuscript or create an author account.
- It does not pay a fee or commit to open access.
- It does not change the frozen R15 evidence, the v4.3 manuscript, the Phase 2
  bibliography branch or any `runs/` or `data/` artifact.
- It does not claim that IEEE TAI has accepted or reviewed the paper.
