# IEEE TAI submission master (anonymized)

**Status:** converted, prose-humanized, citation-audited and revised for IEEE
Transactions on Artificial Intelligence (TAI) double-anonymous review. The
R15.6 revision adopts direct-source agreement as the primary field endpoint
through a documented post hoc amendment. **Not submitted.** No author account,
fee payment, ORCID link or portal upload has been performed.

**Source:** `paper/r15_fidelity/` (R15.6 revision on branch
`research/r15-agreement-primary`). The amendment record is
[`docs/r15_6_field_endpoint_amendment.md`](../../docs/r15_6_field_endpoint_amendment.md)
and the re-evaluation is in `analysis/r15_revision/`.

**Venue decision:** IEEE TAI was selected on 2026-12-12. The comparison and
rationale are in [`docs/r15_5_4_venue_matrix.md`](../../docs/r15_5_4_venue_matrix.md).
TMLR remains the better fit on the paper's merits but cannot accept submissions
until 2027-01-04; TNNLS remains the prestige alternative.

## What changed from the source manuscript

Anonymity, accessibility, prose style and bibliography metadata changed. The
R15.6 revision additionally changes the field endpoint, the abstract, the
results prose, the discussion, the limitations and the field-related tables,
including two new tables. The original reference-error analysis and its table
are retained unchanged, and the amendment is labeled post hoc in the
manuscript.

| Item | Source | Submission master |
| --- | --- | --- |
| Author block | Name, date, public GitHub URL | `Anonymous Submission` |
| Abstract | Revised R15.6 abstract (247 words) | Same abstract; within the 250-word limit |
| Impact statement | Revised R15.6 statement (148 words) | Same statement; within 100–150 words |
| Field endpoint | Original reference-error H2 plus amended agreement H2 | Both, with agreement primary and reference diagnostic |
| Tables | R15.6 tables, including agreement and margin-transfer tables | Byte-identical to `paper/r15_fidelity/` |
| Prose sections | Revised R15.6 sections | Byte-identical to the source sections |
| Related work | 32 verified cited references | Same references; all entries cited. The frozen audit covers 31; the added Makelov entry was checked against arXiv/NeurIPS. |
| `physsae2026` metadata | Placeholder `PhysSAE authors` | Verified arXiv title and authors (Patil, Eshwar R. A., Honnavar) |
| Tables, figures, supplementary | — | Byte-identical to `paper/r15_fidelity/` |
| `evidence_matrix.csv`, `run_inventory.json` | — | Byte-identical to `paper/r15_fidelity/` |

All prose sections are now identical across the two manuscript copies.
`scripts/check_r15_tai_submission.py` enforces the byte-identity of every
evidence-bearing file and the numeric/citation invariance of the prose.

## IEEE TAI limits

| Item | Current | Limit | Status |
| --- | ---: | ---: | --- |
| Pages | 10 | 10 normal; 15 maximum | At the normal limit, no over-length charge |
| Title | 12 words | 15 | Pass |
| Abstract | 247 words | 250 | Pass |
| Impact statement | 148 words | 100–150 | Pass |
| Keywords | 6 | 3–6 | Pass |
| Anonymity | No name, email, URL or absolute path in sources or PDF | Double-anonymous | Pass |

Word counts exclude LaTeX comments and treat `\%` as an escaped character, not
a comment. The source abstract is the same revised text. The earlier 171-word
count came from a comment stripper that truncated lines at `\%`; it was wrong
and has been corrected in the venue matrix.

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
      without changing claims or numbers at conversion time; R15.6 then
      updated both for the amended endpoint.
- [x] Humanize all prose sections, preserving every numeric token and citation.
- [x] Audit every reference against publisher, proceedings, JMLR or arXiv records
      and expand the bibliography from 14 to 31 cited references.
- [x] Record the audit in `publication/citation_audit.csv` and the
      claim-to-citation map in `publication/citation_claim_map.md`.
- [x] Correct the `physsae2026` placeholder metadata.
- [x] Record and apply the R15.6 post hoc field-endpoint amendment; retain the
      original reference-error analysis unchanged.
- [x] Regenerate the amended agreement and margin-transfer tables from the
      frozen per-run JSON.
- [x] Verify page, title, abstract, impact and keyword limits.
- [x] Keep tables, figures, supplementary files, evidence matrix and run
      inventory byte-identical.

## Citation audit versions

- `publication/citation_audit.csv` is the historical 31-entry audit. It remains
  immutable and is not used as the current-manuscript audit.
- `citation_audit_r15_tai_v2.csv` is the version-specific audit for this
  submission's 32-entry bibliography. It uses the official ICLR 2024 author list
  for `cunningham2024sae`, adds `makelov2023subspace`, and identifies
  `physsae2026` as arXiv v3.
- `citation_claim_map_r15_tai_v2.md` maps the manuscript's claims to those
  references.

## BC/IC audit provenance

`analysis/r15_revision/BC_IC_AUDIT_PROVENANCE.md` records the earlier audit
invocation that accidentally generated five missing R11 PINNs, the removal of
those untracked artifacts, the fail-closed guard, and the final 13-checkpoint /
39-row audit. Those generated checkpoints are not used in any reported result.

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
