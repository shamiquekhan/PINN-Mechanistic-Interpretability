# Paper-to-repository map

**Status:** release-readiness documentation, 2026-12-12.
**Last verified public merge:** `6dbcae9e5c370b509bd9e41b8455f157aad1ee2a`
(PR #13); run `git rev-parse origin/main` for the live tip.
**Provenance chain:** PR #2 base `aa2c62f`; PR #3 reviewed candidate `ddf4c28`;
PR #3 final head `72a6d91`; PR #3 merge `ccd18c01`; PR #4 head `cfd9552`;
PR #4 merge `4cad501`; PR #5 head `ea87e2a`, merge `83ff04c`; PR #6 head
`efb3666`, merge `d286f1a`; PR #7 head `bd720d8`, merge `03c70f6`; PR #8 head
`907cc68`, merge `57bf10b`; PR #9 head `4b7f8fc`, merge `0d4c5d8`; PR #10 head
`2eb976f`, merge `2df38ad`; PR #11 head `51e41eb`, merge `89c34d5`; PR #12 head
`ae9bc14`, merge `7593bc9`; PR #13 head `b321007`, merge `6dbcae9`.
**Purpose:** identify which manuscript a reader is looking at, which
artifacts support its claims, and which material is explicitly out of scope.

This map is documentation, not independent validation. The evidence is
maintainer-authored and machine-checked where stated; no external replication
is claimed.

## 1. Two manuscripts, two evidence tiers

| | R15 fidelity/DAS | v4.3 SAE/PCA |
| --- | --- | --- |
| **Title** | *Physical and Counterfactual Fidelity of Distributed Causal Interventions in Physics-Informed Neural Networks* | *When Sparse Features Become Mechanistic: Representation Geometry and Causal Interpretability in Physics-Informed Neural Networks* |
| **Source** | [`paper/r15_fidelity/`](../paper/r15_fidelity/) | [`paper/main.tex`](../paper/main.tex) |
| **Status** | Current journal draft (R15.4); R15.5.3 audit complete; post-review release-identity consolidation merged at `ccd18c01` (PR #3), release-record consistency merged at `4cad501` (PR #4) and `83ff04c` (PR #5), **R15.5.4 complete** — IEEE TAI selected, anonymized master at [`paper/r15_tai_submission/`](../paper/r15_tai_submission/) (10 pages, 31 verified references; PRs #6, #11, #12), repo-wide prose humanization merged at `57bf10b` (PR #8), and the 9-page variants archived at `6dbcae9` (PR #13); R15.5.5 external review not started; not submitted | Frozen publication campaign (v4.3) |
| **Evidence tier** | R11–R14.7 coupled-source DAS/fidelity experiments | v4.3 SAE/PCA campaign (H1–H19, R1–R10) |
| **Claim ledger** | [`evidence_matrix.csv`](../paper/r15_fidelity/evidence_matrix.csv) (20 claims) | [`RESULTS.md`](../RESULTS.md) §8 claim ladder |
| **Run inventory** | [`run_inventory.json`](../paper/r15_fidelity/run_inventory.json) (306 alignment runs) | `runs/` campaign artifacts |
| **Reproduce** | `scripts/inventory_r15_runs.py`; `scripts/generate_r15_tables.py`; build in the [R15 README](../paper/r15_fidelity/README.md) | `bash scripts/reproduce_main_results.sh` |
| **Grounding gate** | `scripts/check_r15_grounded.py`; `scripts/check_r15_identity_controls.py` | `scripts/check_results_grounded.py` |

The two studies share code, PDE solvers, checkpoint formats and test
infrastructure. They do **not** share a primary hypothesis, a checkpoint
cohort, a decision rule or a claim ledger. Results from one must not be cited
as evidence for the other.

## 2. R15 fidelity/DAS

### Identity and freeze

- **Manuscript:** `paper/r15_fidelity/main.tex`; 9-page IEEE TAI draft.
- **Experimental programme:** R11–R14.7, frozen at commit `7579162`
  (`docs(r15): evidence synthesis, figures/tables plan and threats to
  validity`).
- **Public evidence snapshot:** `aa2c62f` (the R15.5.3 audit merge, PR #2).
- **Post-review release-identity consolidation:** reviewed candidate `ddf4c28`,
  final PR head `72a6d91`, merged at `ccd18c01` (PR #3). This changes release
  identity and validation reporting only; it is not formal R15.5.4.
- **Release-record consistency follow-up:** branch head `cfd9552`, merged at
  `4cad501` (PR #4); the post-PR-#4 test-denominator reconciliation merged at
  `83ff04c` (PR #5, head `ea87e2a`). Documentation only.
- **Formal R15.5.4:** complete. IEEE TAI was selected on 2026-12-12; the
  anonymized master is `paper/r15_tai_submission/`, merged at `d286f1a`
  (PR #6, head `efb3666`). No manuscript has been submitted.
- **Repo-wide prose humanization:** merged at `57bf10b` (PR #8, head `907cc68`).
  First-party prose and comments only; no evidence file changed.
- **Citation audit and expansion:** PR #11 (`89c34d5`, head `51e41eb`) expanded
  the TAI bibliography from 14 to 29 verified references and added
  `publication/citation_audit.csv` and `publication/citation_claim_map.md`;
  PR #12 (`7593bc9`, head `ae9bc14`) added the Gao/Daw collocation sources and
  brought the master to 31.
- **Final-readiness correction:** PR #12 corrected the source/target
  interchange direction to match `h_cf = (I-P)h_base + P h_src`, replaced the
  Chebyshev solver citation with Trefethen (2000), and separated the collocation
  coverage claim from gradient-flow and spectral-bias failures.
- **Variant archive:** PR #13 (`6dbcae9`, head `b321007`) archived the three
  supplied 9-page variants and the 31-reference rewrite under
  `paper/archive/r15_variants/` with SHA-256 hashes. The canonical master
  remains `paper/r15_tai_submission/`; the rewrite is not a drop-in
  replacement. See `publication/r15_rewrite_comparison.md`.
- **Protocol:** `docs/r14_protocol.md`; preregistered H1/H2 margins and the
  checkpoint-level inferential unit.
- **Primary cohort:** 18 checkpoints (six per family), 108 saved primary
  aligners (three alignment initializations × two methods per checkpoint).

### Claim-to-artifact chain

| Claim group | Evidence matrix rows | Primary artifacts |
| --- | --- | --- |
| DAS recovers a parameter-dependent counterfactual direction; field reconstruction alone is insufficient | C01–C02 | `runs/r11_causal_alignment/` |
| Autograd/source-path validation | C03 | `runs/r13_physics_fidelity/autograd/` |
| Differential errors exceed field errors; distributional shift | C04–C05 | `runs/r13_physics_fidelity/` |
| Exploratory PDE reweighting pilot and BC/IC gradient audit | C06–C07 | `runs/r13_physics_fidelity/objectives/physics_das/` |
| **Burgers N=6: H1/H2 pass** | **C08–C09, C18** | `runs/r14_replication/burgers/analysis_n6/summary.json` |
| **Poisson N=6: reproducible PDE/field trade-off** | **C10** | `runs/r14_replication/poisson/analysis_n6/summary.json` |
| **Allen–Cahn N=6: practically neutral** | **C11** | `runs/r14_replication/allen_cahn/analysis_n6/summary.json` |
| Architecture/layer probes | C12–C13 | `runs/r14_replication/r14_7_arch/`, `.../statistics/r14_7_summary.json` |
| **Derivative-aware: derivative/PDE gain, field failure** | **C14–C15** | `runs/r14_replication/r14_6_derivative/` |
| Exploratory baseline association | C16 | `runs/r14_replication/statistics/robustness_n6.json` |
| Fixed-budget sensitivity | C17 | `runs/r14_replication/*/analysis_n6/`, `.../burgers_fixed_budget/` |
| **Not established:** architecture independence | C19 | `runs/r14_replication/r14_7_arch/` |
| **Not supported:** universal superiority | C20 | `runs/r14_replication/statistics/cross_pde_summary_n6.json` |

The evidence matrix is the authoritative claim ledger. Rows C19 and C20 are
negative boundary claims: they are retained to prevent the paper from
overgeneralizing. Table and figure numbers are generated by
`scripts/generate_r15_tables.py`, `scripts/generate_r15_supplementary.py` and
`scripts/make_r15_figures.py`; no headline number is hand-entered.

### Per-checkpoint identity controls

R15.5.0 evaluated all 108 primary aligners with no-swap, full-donor and
DAS-mediated no-swap controls. All passed; both hook controls are exactly zero,
and the worst DAS no-swap discrepancy is mean `7.75e-6` / max `1.94e-5` at the
learned-rotation orthogonality floor. Checkpoint, aligner and coordinate hashes
were verified for every record. Evidence:
`runs/r15_submission/identity_controls/`; report:
`docs/r15_identity_controls.md`; read-only verifier:
`scripts/check_r15_identity_controls.py`.

This is implementation-identity evidence. It is not a new damage result and
does not replace the R12-scoped control table in the manuscript.

### Scope and exclusions

- **Included:** three 1D PDE families (Burgers, Poisson, Allen–Cahn), six
  checkpoints per family, three nested alignment initializations, one primary
  architecture per family plus a Poisson/Fourier alternative.
- **Exploratory/historical:** R13.5.2 detached-source MMD/CL objectives and the
  R13 coefficient pilot; never pooled with coupled-source primary results.
- **Not included:** a 2D PDE family, architecture independence beyond the
  Poisson/Fourier cohort, a coupled-source MMD ranking, a validated combined
  derivative+physics objective, or a full coefficient Pareto surface.
- **Partial evidence:** R13 is 152/189 present (37 missing logs, 0 mismatches)
  and is not described as complete. See `docs/r13_availability.md`.
- **Statistical boundary:** N=6 is the minimum conventional sign-test
  threshold. The Poisson field interval would need ~140 checkpoints at the
  observed effect; the PDE endpoint fails on magnitude and cannot be rescued
  by sample size. See `docs/r15_5_1_poisson_power.md`.

### Reproduction path

```bash
python scripts/inventory_r15_runs.py          # 306/306 alignment runs
python scripts/generate_r15_tables.py         # 9 tables, count-checked
python scripts/generate_r15_supplementary.py  # 6 CSVs
python scripts/make_r15_figures.py            # 6 figures
python scripts/check_r15_grounded.py          # claim grounding
python scripts/check_r15_identity_controls.py # 108/108 controls
cd paper/r15_fidelity
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The full acceptance sequence is `bash scripts/verify_all.sh` (see
`publication/release_manifest.md` for the current receipt).

## 3. v4.3 SAE/PCA

- **Manuscript:** `paper/main.tex` (17 pages, v4.3 evidence state).
- **Claim ladder:** `RESULTS.md` §8; hypothesis ledger:
  `docs/preregistration.md`; experiment matrix:
  `docs/experiment_matrix.md`.
- **Evidence:** frozen `runs/` artifacts, `data/manifest.json` 4.3.0 and
  `data/checksums.sha256` (33/33).
- **Reproduce:** `bash scripts/reproduce_main_results.sh`; grounding:
  `python scripts/check_results_grounded.py`.
- **Citation metadata:** `CITATION.cff` names the v4.3.0 paper. The README and
  `PROJECT_STATUS.md` also carry later v4.3.1/v4.3.2 validation labels; those
  are historical campaign labels, not new citations.

This paper is not the R15 manuscript. Its SAE/PCA nulls, geometry boundary and
controller/monitor results are a separate research programme.

## 4. Version semantics

The repository currently exposes three different kinds of version:

| Identifier | Meaning | Authoritative file |
| --- | --- | --- |
| `pinn-mechanistic 3.0.0` | Installable Python package version | `pyproject.toml` |
| `4.3.0` | Frozen v4.3 SAE/PCA campaign cited by `CITATION.cff` | `CITATION.cff` |
| `v4.3.1` / `v4.3.2` | Historical validation/extension labels in README and `PROJECT_STATUS.md` | historical receipts |

The R15 manuscript has no assigned semantic version. Its public evidence
snapshot is `aa2c62f`; the post-review release-identity consolidation,
including the R15.5.0 validation-reporting update, was reviewed at `ddf4c28`,
merged from `72a6d91` as `ccd18c01` (PR #3), and the release-record
consistency updates merged as `4cad501` (PR #4) and `83ff04c` (PR #5). The
R15.5.4 IEEE TAI master merged as `d286f1a` (PR #6); the release-record refresh
merged as `03c70f6` (PR #7), the repo-wide prose humanization merged as
`57bf10b` (PR #8), the humanization record sync merged as `0d4c5d8` (PR #9),
the wheel and bibliography gates merged as `2df38ad` (PR #10), the bibliography
audit merged as `89c34d5` (PR #11), the interchange/solver correction merged as
`7593bc9` (PR #12), and the variant archive merged as `6dbcae9` (PR #13). The
master is not submitted.
These identifiers are not interchangeable. A single release
version has not been assigned; do not infer that `3.0.0`, `4.3.0` and `v4.3.2`
describe the same artifact.

## 5. Known release gaps

Open decisions are recorded, not waived:

1. `ieee/TAI_template.pdf` and `ieee/IEEE-Title-List-August-2026-Hybrid.xlsx`
   have unresolved IEEE redistribution terms; remove them or record permission.
2. `ieee/API.html` is upstream bignumber.js documentation; keep its MIT notice
   or remove it.
3. `requirements.lock` is the historical v3 lock, not the R15 environment
   record. Add a verified R15 lock or declare
   `publication/dependency_versions.csv` authoritative.
4. 49 tracked files contain an absolute home-directory path. They are disclosed
   and unredacted because frozen hashes must stand; a future redaction requires
   a separately versioned migration.
5. R13 has 37 missing historical logs; the campaign is not complete.
6. R15.5.5 external review and IEEE TAI portal submission require human
   decisions: ORCIDs, similarity check, traditional vs. open access, AI-text
   disclosure and an anonymous artifact route. R15.5.4 conversion is complete;
   no manuscript has been submitted.

See [`publication/release_manifest.md`](../publication/release_manifest.md) and
[`docs/r15_5_3_provenance_audit.md`](r15_5_3_provenance_audit.md) for the full
record.
