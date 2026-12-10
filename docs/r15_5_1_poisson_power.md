# R15.5.1 — Poisson field-fidelity sample-size update

**Status:** complete. Read-only analysis of the frozen N=6 Poisson results.
**Branch:** `research/r15-5-1-poisson-power` (from `research/wp9-r11-availability`).
**Decision artifact:** [`docs/r15_5_1_poisson_power.json`](r15_5_1_poisson_power.json).
**No training, no alignment, no write under `runs/`.**

## 1. The question

Poisson fails the co-primary gate. The N=6 result cannot be changed, but a
reader is entitled to ask: *is this just too few checkpoints, or is the effect
itself on the wrong side of the bar?* R15.5.1 answers that, and only that.

The pre-registered gate (`docs/r14_protocol.md` §5) is a **conjunction**:

- H2 passes iff checkpoint-level `median ΔE ≤ 0.0030` **and** the 90%
  bootstrap CI upper bound `≤ 0.0060`.

R15.5.1 must not move these margins. It reports how many checkpoints each margin
would need at 80% power, and whether such a cohort is feasible.

## 2. What the N=6 data actually says

Source `runs/r14_replication/poisson/analysis_n6/summary.json`
(sha256 recorded in the artifact), six checkpoints, seed 123 retained.

| Quantity | Value | Gate | Verdict |
| --- | ---: | ---: | --- |
| median field Δ | +0.001841 | ≤ +0.0030 | **passes** |
| 90% CI upper | +0.007646 | ≤ +0.0060 | **fails** |
| median PDE Δ | −0.0774 | ≤ −0.10 | **fails** |

**This is the crux: Poisson's two failures are different in kind.**

H2 fails *only on interval width*. The point estimate is already inside the
margin; the upper CI is 0.0016 beyond the guard. That is the one kind of failure
more checkpoints can fix.

H1 fails *on effect magnitude*. The median is −7.74%, the bar is −10%. Adding
checkpoints makes the median a more precise estimate of the same wrong-side
value; it does not move it across the threshold. No feasible cohort can rescue
H1 unless the true effect is already beyond −10%.

## 3. Variance decomposition

The N=6 cohort gives one measurement of each checkpoint, each the mean of three
alignment inits. Decomposed:

| Component | SD |
| --- | ---: |
| Within-checkpoint (init) | 0.001480 |
| Between-checkpoint (true seed) | 0.005441 |
| Checkpoint mean (what is measured) | 0.005507 |
| Single init | 0.005638 |

**Between-checkpoint variance is 97.6% of the checkpoint-mean variance.** This
has a direct operational consequence: raising the init count from 3 to 20 would
reduce the sampling SD by only **1.03%**. Initializations are repeated measures
nested in a checkpoint; they are never independent samples, and they are nearly
useless as a way to buy precision. The expansion lever is checkpoints.

For power, the SD used is the **checkpoint-mean SD (0.005507)** — a future
cohort is measured the same way this one was. Using the init-corrected
`0.005441` would understate the required cohort by ~2%.

## 4. Required cohort per margin

Checkpoints needed for 80% power, one-sided α = 0.05, at two assumptions for the
true effect: the observed median (+0.001841) and a field-neutral intervention
(0).

| Margin | At observed effect | At zero effect | Reading |
| ---: | ---: | ---: | --- |
| 0.0015 | **infeasible** | 84 | observed effect already exceeds the margin |
| 0.0030 (pre-registered) | **140** | 21 | feasible only if the true effect is near zero |
| 0.0060 | 11 | 6 | the gross-harm guard is easy; the point margin is not |

Two results deserve emphasis.

**The stricter 0.0015 margin is unreachable at any n.** The observed median
0.001841 is already above 0.0015, so no cohort size produces a non-inferiority
claim there. That margin is a sensitivity check, not an expansion target.

**The pre-registered margin needs ~140 checkpoints at the observed effect, but
only ~21 if the true effect is zero.** The requirement is dominated by how far
the true effect sits from the margin, and the N=6 data cannot distinguish
"effect ≈ 0.0018" from "effect ≈ 0".

### The point estimate is not precise enough to plan against

The between-checkpoint SD is estimated from only six checkpoints, and the
required cohort scales with `sd²`. A 90% chi-square interval for that SD is
`[0.00370, 0.01151]` (df = 5), which translates into a required cohort of

| Margin | SD low | Point | SD high |
| ---: | ---: | ---: | ---: |
| 0.0030 | 64 | **140** | 610 |
| 0.0060 | 5 | 11 | 48 |

A single number would overstate precision. The recommendation below does not
depend on which value in the range is true: even the low end (~64) is an order
of magnitude beyond a campaign that trained six, and the high end (~610) is a
further argument against expanding. This is the honest reading — the analysis
bounds the *cost*, and every plausible cost is prohibitive. This is the honest bound: expansion is
worth ~21–140 checkpoints depending on an effect the current data cannot pin
down.

## 5. Attrition

Poisson's observed acceptance is 6/6 (all trained checkpoints admitted). No
failures are recorded in the N=6 cohort. Because an expansion is speculative,
the artifact also reports two lower acceptance scenarios:

| Acceptance | Train for 140 | Train for 11 |
| ---: | ---: | ---: |
| 100% (observed) | 140 | 11 |
| 85% | 165 | 13 |
| 75% | 187 | 15 |

Attrition is not the binding constraint. Even at a pessimistic 75% acceptance
the pre-registered margin needs ~187 trained checkpoints. The cost is the cohort
size, not the failure rate.

## 6. Recommendation

**Do not expand the Poisson cohort for H2, and do not expand it for H1.**

- H2: the point estimate is inside the margin but the CI is wide. Closing that
  width honestly needs ~140 checkpoints at the observed effect — an order of
  magnitude beyond the campaign's seed budget — and only ~21 if the true effect
  is near zero, which the data cannot establish.
- H1: not an expansion question at all. The median is on the wrong side of the
  gate; more checkpoints converge to the same conclusion.
- The N=6 result stands and the manuscript's current language is correct:
  Poisson is a **reproducible physical/field trade-off**, and the limitations
  section already says the field-non-inferiority interval is wide.

Expanding and then reporting whichever happens to clear the bar would be
outcome-contingent sampling — the exact practice the pre-registration forbids.
The honest position is the one already in the paper.

## 7. A corrected mislabel

`runs/r14_replication/statistics/power_update_n6.json` stores
`poisson.required_n_field_noninf = 71`. That number is **not** a
non-inferiority sample size. It is the number of checkpoints needed to detect
that the field delta is non-zero (two-sided α = 0.05, 80% power):
`ceil((1.96 + 0.8416)·0.005507/0.001841)² = 71`, reproduced exactly in the
artifact.

Read as a non-inferiority requirement it is wrong in both directions: it is far
too small for the 0.003 margin (140) and meaningless for 0.0015 (infeasible).
The field is left in place because that file is frozen evidence; this document
and the artifact supply the correct interpretation.

## 8. Reproduction

```bash
python scripts/analyze_r15_5_1_poisson_power.py \
    --out docs/r15_5_1_poisson_power.json
python -m pytest tests/unit/test_r15_5_1_poisson_power.py -q
```

The script reads only the frozen summary and the frozen legacy power file. It
writes only the artifact path given on the command line.

## 9. What this does not establish

- It is not a re-analysis of the Poisson result. The N=6 primary is unchanged.
- It does not prove the true effect is zero, or 0.0018, or anything else. The
  range across the two assumptions is the point.
- It does not authorise training. Any Poisson expansion remains a separately
  approved task.
- The normal-approximation power calculation is an estimate; the between-
  checkpoint SD is itself estimated from six points and carries its own
  uncertainty, so the headline counts are approximate, not exact. The artifact
  reports the full SD-confidence range (64–610 at the 0.003 margin) rather than
  a single figure.
