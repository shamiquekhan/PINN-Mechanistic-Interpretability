# Submission manifest — IEEE TAI Regular Manuscript

**Anonymous upload root:** this directory
(`paper/submission_candidate/`).

**Status:** structurally complete. Main PDF, supplement, figures, data
package and LaTeX source are ready. Author names, ORCIDs, acknowledgements,
AI-use disclosure, funding, conflict-of-interest and reviewer fields are the
only remaining inputs; they are collected outside this directory in
[`../submission_portal/PORTAL_STATEMENTS.md`](../submission_portal/PORTAL_STATEMENTS.md).

---

## 1. Upload map

| Portal item | File | Status |
|---|---|---|
| Main document (PDF) | `main.pdf` | Ready — 10 pages |
| Supplementary material (PDF) | `supplementary/supplementary.pdf` | Ready — 6 pages |
| Supplementary data package (optional) | `supplementary/R15_6_supplementary_data.zip` | Ready — deterministic ZIP |
| Figure 1 | `figures/architecture_overview.pdf` | Ready |
| Figure 2 | `figures/activation_distribution.pdf` | Ready |
| Figure 3 | `figures/derivative_fidelity.pdf` | Ready |
| LaTeX source (if requested) | `main.tex`, `sections/`, `tables/`, `figures/`, `references.bib`, `main.bbl`, `IEEEtai.cls`, `IEEEtran.bst` | Ready |
| Author names, affiliations, emails, ORCIDs | `../submission_portal/PORTAL_STATEMENTS.md` | **Author** |
| Acknowledgements, AI-use disclosure, funding, COI, data/code statement | `../submission_portal/PORTAL_STATEMENTS.md` | **Author** |
| Suggested reviewers (optional) | `../submission_portal/PORTAL_STATEMENTS.md` | **Author** — do not invent |

The manuscript title, abstract, impact statement and keywords are already in
`main.pdf`; the portal keyword field must use the portal dropdown (map the six
manuscript keywords to the closest available choices).

## 2. Checksums

| Artifact | SHA-256 |
|---|---|
| `main.pdf` | `4abc9d097b792b8b9fb1ec27b8df96ea85b241df85a6461a973209a0515d44b6` |
| `main.bbl` | `3e1a6f45690e811298ebf7abad148dc52eb7de05c2f6fae2db9a2fffab26d8b2` |
| `supplementary/supplementary.pdf` | `44105fb884be8da1b759b61cb4a12382c3f860df89d302856c7eefd70bae545b` |
| `supplementary/R15_6_supplementary_data.zip` | `56a37e96e054949b49bc66941fd769bc7bee7ad848c90f4f5dd979f2c98eb70a` |

The supplement's own `SHA256SUMS` covers the nine CSVs and its README; all
ten entries verify with `sha256sum -c`.

## 3. Figure files

| Figure | Used in manuscript | SHA-256 |
|---|---|---|
| `architecture_overview.pdf` | Yes | `dedc97cec0ae9109a7d06736cbd491794681cce058a981452a3b67111d0dcb2b` |
| `activation_distribution.pdf` | Yes | `c563538c189a817630bca890bec6987b6c1fdcfe9b751dd0c21b633fabdd40fb` |
| `derivative_fidelity.pdf` | Yes | `082bdc19ad4f11c7639790230a0690f352165ce2b80b71e41ac12df56a18669b` |
| `cross_pde_effects.pdf` | No (evidence set) | `ca023c56d2d84d7713b7a941674c2af32ce108757f719ff6b639f0ee79b9761c` |
| `field_counterfactuals.pdf` | No (evidence set) | `88c7bdbdc11e4d820f68b823913dd12457e50f6bdc7ce6e02a6274937c465d94` |
| `layer_sensitivity.pdf` | No (evidence set) | `ff6ca7f2b53af0f5f84c20f6b5cf536bd4c6721adc15bde3537180ae672c1de8` |

## 4. Do not upload

These are internal records, not submission items:

- `BUILD_PROVENANCE.md` — build record; retained for the audit trail.
- `README.md`, `SUBMISSION_MANIFEST.md` — package documentation.
- `citation_audit_r15_tai_v2.csv`, `citation_claim_map_r15_tai_v2.md` —
  reference audit.
- `evidence_matrix.csv`, `run_inventory.json` — internal evidence inventory.
- `figures/README.md`, `supplementary/README.md` — package instructions.
- The three evidence-set figures above.

## 5. Before pressing submit

1. Fill every bracketed field in `../submission_portal/PORTAL_STATEMENTS.md`;
   do not copy that file into the anonymous upload.
2. Confirm the 10-page version is the intended submission and that the author
   sign-off covers the D1–D8 disclosures.
3. Select 3–6 keywords from the portal dropdown and set the ≤25-character
   running head.
4. Confirm the AI-use disclosure wording and, if required, the in-text tool
   citation.
5. Confirm the data/code release plan; do not claim a repository that is not
   yet public.
6. Upload `main.pdf`, `supplementary/supplementary.pdf`, the three manuscript
   figures and, optionally, the data ZIP.

No IEEE upload, fee, DOI, acceptance or reviewer contact is implied by this
package.
