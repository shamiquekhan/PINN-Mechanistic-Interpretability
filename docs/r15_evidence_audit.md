# R15.0 evidence audit

> **R15.6 amendment note (2026-12-13).** This audit records the R15.0
> baseline and is retained as history. The R15.6 revision makes direct-source
> agreement the primary field endpoint through a documented post hoc
> amendment; the original reference-error analysis remains in the paper and
> in this audit. The amended analysis is
> `analysis/r15_revision/endpoint_results.json`, and the authority is
> `docs/r15_6_field_endpoint_amendment.md`. Where this audit says "field" or
> "H2" without qualification, it refers to the original reference-error
> operationalization.

**Baseline commit:** `7579162` (branch `research/r15-manuscript`).
**Scope:** evidence audit and manuscript setup only. No new experiments, no
changes to frozen R11/R12/R13/R14 artifacts, no changes to the v4.3
manuscript.

## 1. Publication baseline

| Item | Value |
| --- | --- |
| Baseline commit | `7579162` |
| `origin/main` at baseline | `7579162` |
| Working tree at baseline | clean |
| Frozen tags | `r11-completed-fe0ce84`, `r12-fidelity-completed-83e54e5` |
| R14 checksums | 737 entries, all verify |
| Tests | 296 passed, 1 skipped |
| R11/R12/R13/R14/results grounding | all pass |
| `final_repo_audit` on main at baseline | 33/33 pass (prior run) |
| Current R15 branch audit | only `branch = main` and `tree clean` fail during preparation; no research check fails |

## 2. Run inventory (derived from raw JSON)

`paper/r15_fidelity/run_inventory.json` verifies 306 R14 alignment runs:

| Study | Runs |
| --- | --- |
| Burgers N=6 | 54 |
| Poisson N=6 | 54 |
| Allen-Cahn N=6 | 54 |
| Burgers fixed-budget | 45 |
| Architecture (Poisson/Fourier) | 27 |
| Layer sweep (Burgers layers 0/2) | 54 |
| Derivative-aware | 18 |
| **Total** | **306** |

Every run is coupled-source, frozen-PINN, finite, and uses the checkpoint
manifest coordinates. Five new PINN checkpoints were trained (Allen-Cahn
11/22; seed 33 for all three families) and are committed.

## 3. Claim audit summary

The full matrix is `paper/r15_fidelity/evidence_matrix.csv`. Key statuses:

| Claim | Status |
| --- | --- |
| DAS recovers a parameter-dependent direction in tested cells | supported (tested cells) |
| Field reconstruction/linear decodability is insufficient for causal fidelity | supported (tested cells) |
| Autograd/source-path gates | verified |
| Derivative errors exceed field errors | supported |
| Distribution shift is measurable | exploratory |
| BC/IC gradients are weak and non-contributing | supported |
| Burgers N=6 PDE reweighting (H1/H2) | supported |
| Burgers PDE-off ablation removes the gain | supported |
| Poisson N=6 trade-off | supported |
| Allen-Cahn N=6 neutral | supported |
| Poisson/Fourier architecture reproduces trade-off | supported (N=3) |
| Burgers layers 0/1/2 improve PDE | supported (N=3 per layer) |
| Derivative-aware improves differential/PDE but fails field | supported |
| Combined objective is justified | **untested / not supported** |
| Baseline-residual association is causal | **not supported (exploratory)** |
| Architecture independence | **not established** |
| Universal PDE-reweighting superiority | **not supported** |
| Coupled-source MMD ranking | **untested** |

## 4. Reporting details resolved

- **N=6 values:** Burgers ΔPDE −11.45% [−17.21,−6.98]%, field −0.0003
  [−0.0014,+0.0007]; Poisson −7.74% [−11.79,−4.41]%, field +0.0018
  [−0.0009,+0.0076]; Allen-Cahn −0.54% [−0.91,−0.20]%, field ≈0.
- **H1/H2/H3:** Burgers H1/H2 pass, H3 supported; Poisson H1/H2 fail, H3
  supported; Allen-Cahn H1 fails, H2 passes, H3 nominal.
- **Sign test:** 6/6 in every family, two-sided `p=0.03125`. Families were
  pre-registered as separate analyses; no pooled p-value is computed. The
  sign tests are descriptive, not three independent confirmatory
  discoveries.
- **Field-margin sensitivity:** at 0.0015 Burgers passes (CI upper +0.00067),
  Poisson fails all margins, Allen-Cahn passes all.
- **Poisson seed 123:** retained in the primary; leave-one-out (drop 123)
  gives median field +0.00136 and median PDE −8.00%. This is a sensitivity
  check, not a redefinition of the primary sample.
- **Burgers fixed budget:** N=5 (45 runs), median PDE −13.33%, field −0.0002.
  N=6 fixed-budget is unavailable because the five R14.2 runs predate the
  field; the selected N=6 analysis is primary.
- **Architecture exclusions:** Burgers/tanh excluded (2/3 fail the field
  gate); Poisson/Fourier used (27 runs).
- **Layers:** 27 runs per layer (layers 0 and 2), three checkpoints; layer 1
  comparison uses the three-checkpoint subset of the N=6 primary.
- **Derivative:** 18 runs; D1/D3 pass, D2 fails (field +0.0047).
- **Distributional cost:** Burgers Δexcess Mahalanobis −0.0016, target
  distance +0.0009; Poisson −0.0462/+0.0029; Allen-Cahn ≈0.
- **BC/IC:** classified `weak_gradient`; excluded from the treatment.

## 5. Claims reclassified during R15.0

1. "PDE reweighting improves physical and field fidelity" → **family-dependent**
   (only Burgers passes both).
2. "The R13 pilot is confirmatory" → **pilot/exploratory**; the N=6
   replication is confirmatory.
3. "Derivative-aware is a better method" → **differential benefit with field
   cost**; not a replacement.
4. "Architecture-independent" → **bounded architecture evidence**, not
   established.
5. "MMD is comparable" → **not comparable** (detached source path).

## 6. Open evidence gaps

- Coupled-source MMD replication (optional).
- Higher-dimensional/stiff PDE families.
- More architectures and intervention layers.
- Coefficient sensitivity for PDE reweighting.
- Burgers N=6 fixed-budget replication (N=5 available).
- Causal test of the baseline-residual association (currently exploratory).
- Combined derivative+physics objective (not implemented; no field-preserving
  derivative term validated).

## 7. LaTeX compilation

`paper/r15_fidelity/main.tex` compiles with the provided `IEEEtai.cls` and
`IEEEtran.bst` (9 pages with six generated figures and nine generated tables; no undefined citations, references or overfull boxes). The v4.3
`paper/main.tex` is untouched.

## 8. Deliverables

- `paper/r15_fidelity/{main.tex,references.bib,README.md,IEEEtai.cls,IEEEtran.bst}`
- `paper/r15_fidelity/sections/*.tex`
- `paper/r15_fidelity/tables/*.tex` (generated)
- `paper/r15_fidelity/evidence_matrix.csv`
- `paper/r15_fidelity/run_inventory.json`
- `publication/figure_to_data.csv`
- `publication/table_to_data.csv`
- `scripts/inventory_r15_runs.py`
- `scripts/generate_r15_tables.py`
