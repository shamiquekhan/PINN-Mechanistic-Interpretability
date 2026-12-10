# R15.5.2 — Numerical and statistical audit

**Status:** complete; F1 corrected in the manuscript. Read-only audit of the
frozen R14/R15 result artifacts.
**Branch:** `research/r15-5-1-poisson-power` (from `research/wp9-r11-availability`).
**Audit artifact:** [`docs/r15_5_2_audit.json`](r15_5_2_audit.json).
**Reproduce with:** `scripts/audit_r15_5_2_claims.py`.
**No training, no alignment, no write under `runs/`.**

## 1. Scope

The R15.5 submission plan names five audit items:

1. sampled-residual wording;
2. seed-123 primary/LOO handling;
3. sign-test interpretation;
4. multiple testing;
5. bounded architecture claim.

The audit also re-derives every headline number in the manuscript from the
frozen artifact that is supposed to support it. It is a **claim-to-artifact**
check, not a re-analysis: no endpoint, margin, cohort or seed rule is changed.

## 2. Method

`scripts/audit_r15_5_2_claims.py` loads the frozen summaries, recomputes the
reported statistics where possible, and records 60 pass/fail checks plus two
findings in `docs/r15_5_2_audit.json`. The script is read-only; it writes only
the `--out` path.

The checks fall into eight groups: primary family claims, Poisson LOO, fixed
budget, derivative study, architecture variant, intervention layers, sampled
residual, and validation selection. A failed check exits non-zero.

**Result: 60/60 checks pass. Two documentation findings follow; neither is a
numeric error in the result artifacts.**

## 3. The five named items

### 3.1 Sampled-residual wording — consistent

The PDE endpoint is the **batch-global** relative $L_2$ residual
$\|\mathcal{N}[\hat u]\|_2/\|\hat u\|_2$ computed on the 96 locked test
coordinates (`causal_alignment/residual_metrics.py:18,80`). All 162 primary
runs record `coordinates.n_test = 96`.

`methodology.tex:30-31` states this explicitly: the endpoint is "a sample-based
estimator of the residual norm, not a continuum norm." `formulation.tex:62-64`
calls the same quantity the "canonical global relative $L_2$ residual" and
contrasts it with the per-example variant. "Global" there means over the
evaluation batch, not over the continuum; the methodology sentence supplies the
disambiguation. No contradiction.

### 3.2 Seed-123 primary and LOO — correct

The primary Poisson analysis retains all six seeds. Dropping seed 123 gives
median field change **+0.00136** and median PDE change **−8.00%**, both
reproduced exactly from
`runs/r14_replication/poisson/analysis_n6/summary.json`
(`sensitivity_leave_one_checkpoint_out`). The manuscript reports both numbers
and says the primary retains all six checkpoints. Correct, and the seed is not
removed.

### 3.3 Sign-test interpretation — correct and appropriately bounded

The exact two-sided sign test with $N=6$ and 6/6 improvements gives
$p = 2/2^6 = 0.03125$. Burgers reports 6/6, $p=0.03125$. The abstract reports
the same. The manuscript does not treat this as strong evidence:

- `limitations.tex:11-13` calls $N=6$ "the minimum conventional threshold";
- `methodology.tex:63` calls the sign test descriptive;
- `independent_replication.tex:40-45` says the sign tests are not three
  independent confirmatory discoveries, no family-combined $p$-value is
  computed, and the H1/H2 decision rules determine success.

Poisson and Allen–Cahn also improve 6/6, but the manuscript does not use their
sign tests to claim success; it reports their magnitudes against the practical
threshold. That is the correct use of a direction-only test.

### 3.4 Multiple testing — correct at the decision level; one minor text gap

The protocol (`docs/r14_protocol.md:196-197`) specifies co-primary gatekeeping
(both H1 and H2 must pass) and Holm adjustment for secondary endpoints. The
manuscript states the gatekeeping and the no-pooling rule. It does **not**
mention Holm.

No secondary endpoint is reported with a $p$-value: the only $p$-values in the
manuscript are the Burgers sign test ($p=0.03125$) and the exploratory
baseline-residual Spearman correlation ($p=0.005$, explicitly labelled a
hypothesis). With no secondary test, there is no uncorrected secondary
inference. This is a protocol-to-text gap, not a statistical error (finding
R15.5.2-F2, minor).

### 3.5 Bounded architecture claim — correctly bounded

`architecture_layers.tex:8-15` describes exactly one alternative cohort
(Poisson/Fourier) and says the result "does not establish architecture
independence." `limitations.tex:7-10` repeats the bound and records the
excluded Burgers/tanh cohort. The artifact gives $N=3$, median PDE **−6.43%**,
median field **+0.0021**, H2 pass / H1 fail — all verified. No universal or
architecture-independent claim appears.

## 4. Headline numbers re-derived

Every row was checked against the frozen summary named in
`docs/r15_5_2_audit.json`.

| Claim | Manuscript | Artifact | Verdict |
| --- | ---: | ---: | --- |
| Burgers median ΔPDE | −11.45% | −11.45% | pass |
| Burgers ΔPDE CI | [−17.21, −6.98]% | [−17.21, −6.98]% | pass |
| Burgers median Δfield | −0.0003 | −0.00032 | pass |
| Burgers field CI upper | +0.00067 | +0.00067 | pass |
| Burgers median Δu_xx | −7.79% | −7.79% | pass |
| Poisson median ΔPDE | −7.74% | −7.74% | pass |
| Poisson ΔPDE CI | [−11.79, −4.41]% | [−11.79, −4.41]% | pass |
| Poisson median Δfield | +0.0018 | +0.00184 | pass |
| Poisson field CI upper | +0.0076 | +0.00765 | pass |
| Allen–Cahn median ΔPDE | −0.54% | −0.54% | pass |
| Allen–Cahn ΔPDE CI | [−0.91, −0.20]% | [−0.91, −0.20]% | pass |
| Allen–Cahn median Δu_xx | −0.12% | −0.12% | pass |
| Burgers fixed budget (N=5) | −13.33%, field −0.0002 | same | pass |
| Poisson fixed budget | −7.12% | −7.12% | pass |
| Allen–Cahn fixed budget | −1.07% | −1.07% | pass |
| Derivative median Δu_xx | −43.19% | −43.19% | pass |
| Derivative Δu_xx CI | [−51.02, −35.49]% | same | pass |
| Derivative median ΔPDE | −21.18% | −21.18% | pass |
| Derivative median Δfield | +0.0047 | +0.00468 | pass |
| Architecture median ΔPDE | −6.43% | −6.43% | pass |
| Architecture median Δfield | +0.0021 | +0.00212 | pass |
| Layer 0 / 1 / 2 median ΔPDE | −15.10 / −6.98 / −25.03% | same | pass |

The layer check also confirms that layers 0, 1 and 2 use the **same** matched
seed subset `(7, 33, 123)`. Layer 1 has no run directory of its own; the audit
recomputes it from the primary N=6 rows rather than trusting the generated
table.

## 5. Finding R15.5.2-F1 — validation-selection sentence is the N=5 cohort

**Severity: moderate. Status: corrected in this branch.**

`paper/r15_fidelity/sections/independent_replication.tex` (now `:47-54`)
said:

> Validation-based selection chose a non-trivial step in every run: the median
> selected step is 1000 for Standard, 1250 for PDE-reweighted and 1000 for the
> PDE-off ablation, and no run selected step 0.

That is true of the **Burgers-only N=5** replication
(`docs/r14_burgers_replication.md:109-115`), which excludes seed 33. It is not
true of the three-family N=6 study that the section reports. The artifact
values are:

| Cohort | Standard | PDE-reweighted | PDE-off | Step-0 runs |
| --- | ---: | ---: | ---: | ---: |
| Burgers N=5 | 1000 | 1250 | 1000 | 0 |
| Burgers N=6 | 1250 | 1375 | 1250 | 0 |
| Poisson N=6 | 1250 | 1250 | 1250 | 0 |
| Allen–Cahn N=6 | 750 | 750 | 750 | 12 |

The manuscript's `1000 / 1250 / 1000` and its zero step-0 count reproduce the
Burgers N=5 row exactly. In the N=6 study, 12 of 162 runs selected step 0 —
four of 18 per method in Allen–Cahn, at seeds 11 and 123. All are Allen–Cahn;
Burgers and Poisson have none.

**Impact.** No H1/H2 decision changes. Selection was validation-only, frozen
and applied uniformly; the step-0 selections are a legitimate outcome of the
rule, and the fixed-budget sensitivity is independent of selection. The defect
is a scope error in the text: a correct N=5 statement was left unqualified when
the paragraph became a three-family N=6 summary. The source document
`docs/r14_burgers_replication.md` is correct for its own N=5 scope and must not
be changed.

**Correction (applied in this branch):**

> Validation selected a non-trivial step in every Burgers and Poisson run
> (median 1250; 1375 for Burgers/PDE-reweighted) and in 42 of 54 Allen–Cahn
> runs (median 750). The other 12 Allen–Cahn runs (four of 18 per method, at
> seeds 11 and 123) selected step 0, the identity alignment. The test set was
> never used for selection.

This is the only claim-level defect found. The replacement changes only the
descriptive paragraph; the validation-only selection rule, the frozen artifacts
and every H1/H2 outcome are unchanged. The audit script records the finding as
`corrected` and a unit test pins the corrected paragraph so the N=5 numbers
cannot silently return.

## 6. Finding R15.5.2-F2 — Holm clause omitted

**Severity: minor. Status: documentation note.**

The protocol assigns Holm adjustment to secondary endpoints; the manuscript's
multiplicity paragraph does not mention it. Because no secondary endpoint is
reported with a $p$-value, no inference is affected. If a secondary test is
added later, the manuscript should state the Holm rule and the exploratory
label. No change is required for the current results.

## 7. What this audit does not change

- The R14 primary analysis, the N=6 cohort and seed 123 are untouched.
- The pre-registered margins `0.0015 / 0.0030 / 0.0060` are untouched.
- H1/H2 verdicts are untouched: Burgers passes both, Poisson fails both,
  Allen–Cahn is a practical null.
- No architecture-independence or universal-superiority claim is added.
- The R15 manuscript's validation-selection paragraph is corrected (F1); no
  experimental number, endpoint or margin changes.

## 8. Reproduction

```bash
python scripts/audit_r15_5_2_claims.py --out docs/r15_5_2_audit.json
```

The script prints every check and exits non-zero on any failure. It reads only
committed artifacts under `runs/r14_replication/` and writes only the requested
JSON path.

## 9. Limits of the audit

- It verifies the manuscript's numbers against the artifacts, not the
  correctness of the R14 experiment itself (that is R14's own validation).
- It does not parse LaTeX; the F1 mismatch was found by reading the text and
  is encoded as a provenance check (the N=5 row) plus the recorded finding.
- The step-0 count is a property of the frozen validation rule, not evidence
  that the Allen–Cahn result is invalid. It is disclosed because the manuscript
  asserted the opposite.
