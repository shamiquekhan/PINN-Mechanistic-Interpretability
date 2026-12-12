# Project Status

**Current release:** v4.3.2 frozen campaign (commit `be51b5a`) + R11 extension (commit `1b1bd2c`)
**Experimental campaign:** frozen (no new experiments)
**R7+ intermediate replication:** complete, R7+b inconclusive
**Full-power R7+ target (163 checkpoints):** registered extension, not part of the core frozen claim set
**v4.3.2 historical verification:** 296 passed, 1 skipped (297 collected) · grounding PASS · 33/33 frozen checksums
**R11 causal-alignment extension:** complete (12 runs); strict overall R11b, 7 R11a / 5 R11b per run

> **Repository engineering status (2026-12-13).** The last verified public merge
> is `6dbcae9` (PR #13: manuscript-variant archive); run
> `git rev-parse origin/main` for the live tip. PR #3, merged at `ccd18c01`,
> added the post-review release-identity consolidation; PR #2
> (`research/r15-5-3-provenance`) merged at `aa2c62f` is the prior public base.
> The reviewed release-identity candidate was `ddf4c28`, the final PR #3 head
> was `72a6d91`, and PR #4 merged the branch head `cfd9552`. PRs #6–#13 added
> the IEEE TAI master, the citation audit, the final-readiness corrections and
> the variant archive. CI is four workflows; all seven jobs passed on the
> `6dbcae9` merge, and 345 tests pass CPU-only. The v4.3.2 verification figures
> below are the historical release record, not the current tree's test count.
> Current release identity and evidence completeness:
> [`publication/release_manifest.md`](publication/release_manifest.md).

---

**Last verified:** 2026-10-25 (full CPU validation rerun; current artifact ledger refreshed)
**Verification method:** commands executed end-to-end on this machine; every
"verified" item lists the exact command and the artifact it produced. A
machine check (`scripts/check_results_grounded.py`, wired into CI via
`.github/workflows/results_check.yml`) enforces that the results-bearing
docs cite only artifact-grounded numbers.

---

## Current validation rerun (2026-10-25)

The publication campaign remains historically frozen, but the current working
tree regenerated the protocol-dependent artifacts after the audit fixes. The
full ledger is [`docs/fresh_pipeline_rerun_2026-10-25.md`](docs/fresh_pipeline_rerun_2026-10-25.md).

| Area | Current receipt |
|---|---|
| Full pipeline | Stages 1–15 completed on CPU; pipeline log ended with `=== PIPELINE COMPLETE ===`. |
| SAE/PCA causal batteries | Stage 5: 0/8 survivors; stage 8: 0/8 survivors; both current CIs span zero. |
| Operator causal battery | 3/8 Bonferroni and 3/8 BH-FDR survivors; H14b remains recorded. |
| Architecture boundary | Fourier PR 4.12–5.63, mean 4.85; SAE beats k-matched PCA in 3/3 runs. |
| R2 Fourier follow-up | R2b; Fourier 0/45 Bonferroni and 0 crossover survivors. |
| R6 dose response | High-rank SAE/PCA/FNO arms 0 R6a; tanh-PCA retains 2 scoped shape-only R6a findings. |
| R7 equivalence | R7b at the current 8-pair checkpoint-matched test. |
| R7+ replication | R7+c; 21 combined checkpoints; cluster 90% CI [−0.03235, −0.01374]. |
| Verification | Rerun receipt: 201 tests; checkout at that rerun: 208 tests; grounding check and 33/33 frozen checksums pass. |
| Prospective statistical/control audit | Separate synthetic calibration report; frozen campaign artifacts unchanged. Max-control sign test: 0.0% rejection under the exchangeable target-vs-three-controls null; sign-flip randomization: 5.4% under the sign-exchangeable null. |

## Historical publication campaign (v4.3)

Each row records what ran and where the output lives.

| Item | Command | Artifact | Last-run receipt |
|---|---|---|---|
| Full 15-stage campaign, fresh training | `python -m experiments.run_pipeline` (stages 1–15) | `runs/*.json`, `runs/<config>/` | 2026-09-08 post-fix campaign; verdict drift recorded in `docs/external_review_response.md` |
| Failure atlas (10 seeds × 5 regimes) | `--stages 2` | `runs/failure_atlas/seed_matrix_stats.json` | boundary 10/10, spectral 10/10 labels |
| SAE causal battery + positive control | `--stages 5` | `runs/causal_intervention_results.json`, `runs/positive_control.json` | E_T = −0.0173 [−0.0329, −0.0037] (matched-deletion controls, 0 no-ops); 0/8 Bonferroni & BH; control PASS (cosine 0.989, 9.2×) |
| PCA causal battery | `--stages 8` | `runs/pca_causal_results.json` | E_T = −0.0131 [−0.0268, −0.0006] (row-level; cluster CI spans zero — R8); 0/8; paired PCA−SAE spans zero |
| Causal abstraction (interchange) | `--stages 9` | `runs/causal_abstraction_results.json` | PCA/SAE both fail beats-random-every-run |
| Dimensional boundary (2D + time-dep.) | `--stages 10` | `runs/dimensional_boundary_expanded/` | tangent rank = input dim in all families; time-dep rel L2 now genuine space-time error (0.111/0.550, was 6.1/6.0 artifacts) |
| FNO regime boundary | `--stages 11` | `runs/operator_boundary/operator_boundary_report.json` | PR 6.80/64; SAE beats k-matched PCA 4.7× |
| SOTA baselines | `--stages 12` | `runs/sota_baselines/sota_baseline_report.json` | Config-faithful: controller 0.0002 < NTK 0.0064 (NTK beat the pre-fix controller 0.0166 — see drift record); GradNorm 2.01 / RBA 2.19 (harm) |
| Statistical hardening | `--stages 13` | `runs/statistical_hardening/analysis_report.json` | MDE 85.7% @ 80% power; P(SAE monitor better) 0.51 |
| NTK conflict↔SAE bridge | `--stages 15` | `runs/ntk_bridge/ntk_bridge_report.json` | H15b: 0/8 survive; best \|ρ\| 0.578 exceeds random p95 0.494 but fails Bonferroni (p=0.56) → no bridge at the registered bar; machinery gate PASS |
| Controller failure battery (H17) | `python -m experiments.controller_failure_battery` | `runs/controller_failure_battery/controller_failure_battery_report.json` | Machinery gate PASS (F1 seed-7 rescue 0.421 → 0.000162); H17a: controller wins F1 (0.00012), NTK-adaptive wins F2 (0.0036) & F3 (1.67); controller never catastrophic (worst mean Δ vs no-action +0.019); GradNorm harms F1 (3.82) |
| Architecture boundary probe (H18) | `python -m experiments.architecture_boundary` | `runs/architecture_boundary/architecture_boundary_report.json` | H18a: Fourier PINN PR 4.0–5.6 (PR/W 0.075) → SAE beats k-matched PCA 3/3 by 25–56× (mean 40.7); depth sweep PR falls 2.05 → 1.15; tangent rank 1 everywhere (covariance/tangent dissociation) |
| Monitor label provenance audit (H19) | `python -m experiments.monitor_label_audit` | `runs/monitor_audit/monitor_audit_report.json` | Label trace: RD2D stage-10 runs never entered training; 2 artifact-labeled pool runs excluded (57→55); loss-trajectory floor AUROC 0.786 [0.615, 0.898] closes 78.2% of the threshold→conventional gap |
| R1 PhysSAE head-to-head (v4.1) | `python -m experiments.r1_physSAE_head_to_head` | `runs/r1_physSAE/r1_report.json` | Gates 3/3 PASS; R1b: alignment generic (random 0.85–0.96), ESF80 concentration replicates but generic (SAE/random 2.0–2.3×), E_T null for every basis (random 0/8 floor on all 6 runs) |
| R3 Fourier frequency sweep (v4.1) | `python -m experiments.r3_frequency_sweep` | `runs/r3_frequency_sweep/r3_report.json` | Gate PASS; 18 runs; PR saturates at the width ceiling (~4.8, ρ 0.075) while the SAE/PCA ratio keeps climbing (TopK 6→41×, ReLU+L1 24→137×) past the plateau — geometry gates, embedding richness drives; tangent 1 everywhere; Spearman +0.87/+0.88 |
| R4 SAE-seed robustness (v4.1) | `python -m experiments.r4_sae_seed_robustness` | `runs/r4_sae_seed_robustness/r4_report.json` | Cross-SAE-seed cosine 0.41/0.41 (non-unique dictionaries, replicating PhysSAE §4.7) with 18/18 stable SAE>PCA verdicts — the dissociation is measured: the regime, not the dictionary, is the unit of claim |
| R5 Burgers within-PINN boundary (v4.1) | `python -m experiments.r5_burgers_boundary` | `runs/r5_burgers_boundary/r5_report.json` | **R5a** — the boundary replicates on a time-dependent family: Fourier (t,x) PR 14.0–15.8 (ρ 0.25, above FNO's 6.8), SAE beats PCA 31–38× all seeds; tanh twin stays at PR ~1.8; tangent 1; rel L2 comparable (architectural, not convergence) |
| R2 causal battery on the Fourier PINN (v4.1) | `python -m experiments.r2_fourier_causal` | `runs/r2_fourier_causal/r2_report.json` | Gate PASS (planted cosine 0.989, 20/20); **R2b both arms**: Fourier E_T −15.89 [−17.46, −14.27] (4/45 Bonf negative-side, 0/45 crossover) despite PR 4.0–5.6 and 25–56× reconstruction; tanh control same null at −0.058. Superposition necessary but not sufficient |
| R6 intervention dose-response (v4.2) | `python -m experiments.r6_dose_response` | `runs/r6_dose_response/r6_report.json` | Gate PASS (planted cosine 0.989, monotone-in-\|α−1\|, anchors 2.0×/2.1× the corrected control floor; gate criterion corrected pre-verdict — planted readout is a quadratic channel). **0 R6a in every high-rank regime** (Fourier SAE/PCA 0/24 each; FNO 0/8); dose-symmetric reconstructive signature at same-sign 1.00, ctrl-matched controls; two pre-verdict corrections recorded (control-matching, inert guard); two shape-only R6a on inert-scale tanh-PCA components (max \|Δ\| ≈ 1e-6) recorded as-measured with scope annotation |
| R7 equivalence test (v4.2) | `python scripts/equivalence_test.py` | `runs/equivalence_test/equivalence_report.json` | Preregistered TOST (δ=0.01, 88 checkpoint-matched pairs): **R7b inconclusive** — point difference +0.0042 inside the margin, 90% CI [−0.0124, +0.0209] straddling the boundary; formal equivalence NOT established at this n (underpowered; ~4× checkpoints would close it). Secondary: neither basis equivalent to zero (same negative representational signature). Classification rule corrected pre-verdict (CI-vs-margin trichotomy) |
| R8 hierarchical analysis (v4.2) | `python scripts/hierarchical_analysis.py` | `runs/hierarchical_analysis/hierarchical_report.json` | **R8b** — ICC 0.192, DEFF 2.34 (n_eff 37.6/88), SE inflation 1.46×; core nulls cluster-robust (paired diff CI [−0.026, +0.031] still spans zero; SAE negative-side CI [−0.034, −0.003] survives); **PCA negative-side CI does not survive clustering** ([−0.039, +0.008] spans zero) — reworded everywhere per the pre-written rule. R7+ power preregistered: **163 checkpoints for 80% at δ=0.01** |
| R9 reaction–diffusion boundary (v4.2) | `python -m experiments.r9_rd_boundary` | `runs/r9_rd_boundary/r9_report.json` | **R9a** — the boundary replicates on the steady-stiff family: Fourier PR 4.3–6.0 (mean 5.10 > bar 3.0) vs tanh twin 1.7–2.0; SAE beats PCA 28.5–32.8× all seeds (tanh twin: PCA ahead 0.5–0.9×); tangent 1 everywhere; rel L2 ~0.001 (architectural contrast). One pre-run machinery fix recorded (degenerate exact≡0 config → non-degenerate forcing=1, the fresh-campaign §3 bug class). Three-family external validity complete |
| R10 geometry predictors (v4.2) | `python scripts/geometry_predictors.py` | `runs/geometry_predictors/geometry_predictors_report.json` | **R10c refined** — all rank statistics correlate with the advantage (Spearman 0.66–0.83, arm-clustered CIs exclude zero) but none predicts it continuously (leave-one-arm-out CV R² all negative; R3 plateau spans 6–137× at fixed ρ): **the PR family is a validated GATE, not a continuous predictor** — residual is embedding structure beyond the covariance spectrum |
| R7+ equivalence replication (v4.3) | `python -m experiments.r7plus_equivalence` | `runs/r7plus_equivalence/r7plus_report.json` | **R7+b (inconclusive at higher power) — complete at intermediate n.** 20 new seeds through the identical batteries; combined 31 ckpts: mean −0.0049 (sign moved past zero — not stable), cluster SD 0.0419 (−19%), 90% CI [−0.0174, +0.0062] still overlapping δ=0.01; TOST p 0.251; achieved power 0.38/0.80. **Registered full-power extension (163 checkpoints) remains optional future work — does not block the paper.** |
| R1 side-by-side reconciliation table (v4.2) | `python scripts/r1_reconciliation_table.py` | `runs/r1_physSAE/reconciliation_table.json` | The basis × criteria matrix from the committed R1 artifact: L1 alignment generic (all bases 0.77–0.99 incl. random), L4 concentration SAE-specific (2.1–3.5× vs PCA AND random), L3 survivors scatter without basis-specificity (SAE 1–5, PCA/ICA 1–2/run, random 0 floor), L0 recon SAE-best — the R1b dissociation in one table |
| Monitors + controller + monitor-source ablation | `--stages 6,7` | `runs/monitor_report.json`, `runs/controller_demo/` | AUROC 0.875/0.877 (gradient arm real); rescue 0.421→0.0002 (config-faithful); SAE arm bit-identical to random |
| Unit tests | `python -m pytest tests/ -q` | — | **296 passed, 1 skipped** (2026-12-08; includes R11/R12/R13 causal-alignment, reconciliation, objective, physics-loss, coordinate-set and replication-artifact tests) |
| Smoke test | `bash scripts/run_smoke_test.sh` | transient `runs/ci_smoke/` (cleaned) | PASSED (tests + 60-step train + geometry) |
| Figures | `bash scripts/generate_figures.sh` | `figures/generated/*.png` | 9/9 generated |
| Tables | `bash scripts/generate_tables.sh` | `paper/tables/*.tex` | 7/7 generated from artifacts |
| Artifact integrity | `sha256sum -c data/checksums.sha256` | `data/manifest.json` (v4.3.0) | 33/33 OK |
| Results-doc grounding | `python scripts/check_results_grounded.py` | — | OK (exit 0) |

## Completed since last verification (stage 14 — preregistered, run, recorded)

- **Stage 14 — operator causal battery** (`--stages 14` →
  `runs/operator_causal/operator_causal_report.json`): preregistered
  (H14a/H14b at `f6eedf9`), executed, recorded H14b. **Post-external-review
  (v3.4) outcome under matched-deletion controls:** machinery gate PASS;
  2/8 Bonferroni + BH-FDR survivors (was 6/8 under the pre-fix asymmetric
  controls, see docs/external_review_response.md §2), each at 8/8 batch
  consistency; E_T CI [+5.6e-6, +1.6e-5] positive; beats-all 66%.
  Reported as a **suggestive, weakened asymmetry** (2/8 vs 0/8 on PINNs),
  NOT a confirmed boundary. Thread resolved by H16b (6/16 Bonferroni,
  0/16 direction-reversal; boundary claim rests on reconstruction side).
  Full record: RESULTS.md §5A.7.

## Completed since last verification (stages 16–17 — preregistered, run, recorded)

- **Stage 16 — operator causal asymmetry high-n resolution (H16):** see
  RESULTS.md claim 5; preregistered (H16a/H16b at `ae8dafd`), executed,
  recorded H16b: 6/16 Bonferroni survivors, 0/16 direction-reversal;
  thread T1 closed; the boundary claim rests on the reconstruction side.
- **Stage 17 — controller failure battery (H17):** preregistered (v3.5
  section, `docs/preregistration.md` §H17), executed 2026-09-10,
  recorded **H17a**: the controller wins its home class (boundary
  starvation 0.00012, beats NTK 0.0044) and loses to NTK-adaptive on
  spectral suppression (0.335 vs 0.0036) and RD-2D (1.98 vs 1.67),
  never catastrophically below no-action. Machinery gate PASS. A
  v3.4.2-driver machinery incident (5 defects, incl. fake NTK/GradNorm
  arms and a hard-coded failure_class) was fixed at `fc77850` BEFORE
  the run and before any verdict was read; recorded in §H17 and
  RESULTS.md §5A.9. Full numbers:
  `runs/controller_failure_battery/controller_failure_battery_report.json`.
- **Stage 18 — architecture boundary probe (H18):** preregistered
  (v3.5 section, `docs/preregistration.md` §H18), executed 2026-09-10,
  recorded **H18a**: the Fourier-feature PINN (width 64, n_freq=32)
  reaches activation PR 4.0–5.6 (above the width-scaling envelope
  1.14–2.51, FNO neighborhood), and there the same TopK SAE that is
  null on tanh PINNs beats k-matched PCA **25–56×** (mean 40.7, 3/3
  seeds). Depth sweep: PR falls monotonically 2.05 → 1.15 (depth does
  not rescue superposition). Tangent rank = 1 everywhere; covariance
  PR, not manifold dimension, is the regime discriminator. Pre-run
  machinery fix: the dead `fourier_embed` wiring in
  `experiments/train.py` was fixed at `f647dca` before the run. Full
  numbers: `runs/architecture_boundary/architecture_boundary_report.json`;
  RESULTS.md §5A.10.
- **Stage 19 — monitor label provenance audit (H19):** preregistered
  (v3.5 section, `docs/preregistration.md` §H19), executed 2026-09-10,
  recorded: label provenance traced per-run (the stage-10 RD2D runs
  never entered monitor training; 2 artifact-labeled pool runs excluded,
  57→55; collocation derives no failure step, never tested), and the
  loss-trajectory floor (AUROC 0.786 [0.615, 0.898]) closes 78.2% of
  the threshold→conventional gap: the threshold floor was a straw man,
  the conventional arm's marginal value is thin but real. Full numbers:
  `runs/monitor_audit/monitor_audit_report.json`; RESULTS.md §5A.11.

## Explicitly not yet started (honest backlog)

- OSF / AsPredicted external archival of `docs/preregistration.md`
  (repo-internal preregistration only, so far). **Bundle prepared:** the
  upload-ready files + manifest + provenance table live in
  `docs/osf_upload/`; only the account-holder upload step remains.
- arXiv submission: **package prepared and compiled** at
  `paper/arxiv_package/` (main.tex, references.bib, 10 figures, 7 tables,
  17-page reference PDF; build recipe + submission checklist in its
  README). Remaining: verify bib details against originals, then upload
  (requires author account).
- Human-expert validation study (blinded PCA-vs-SAE identification).
- Wider function-space suite (Darcy-style operators, DeepONet, wider FNOs).
- Power upgrade for the causal batteries (44 runs/feature).
- arXiv preprint (blocked on stage-14 outcome + paper polish).
- R11 full-power replication (3 seeds/cell in the confirmatory matrix;
  more parameter instances and seeds are the registered extension).
- R11 reconstruction diagnostics (post-hoc script ready; run before the
  manuscript reconstruction table is frozen).
- R11 independent reproduction in a clean environment.

## R11 extension — causal physical subspaces (2026-12-07)

Separate from the frozen v4.3 claim set. R11 asks whether a
parameter-conditioned PINN contains a causally interchangeable subspace for a
physical parameter, and whether DAS recovers it when PCA/SAE do not.

- Registration: `docs/r11_preregistration.md`
- Protocol and results: `docs/r11_results.md`
- Machine summary: `runs/r11_causal_alignment/RESULTS.md`
- Aggregate: `runs/r11_causal_alignment/aggregate.json`
- Synthetic gate: `runs/r11_causal_alignment/synthetic_gate.json`
- Grounding: `python scripts/check_r11_grounded.py` (12/12 reports)
- Completion checklist: `docs/r11_completion.md`
- R12 fidelity: `docs/r12_results.md`, `docs/r12_completion.md`

Result pattern: all six Poisson runs (two architectures x three seeds) record
R11a: DAS beats the matched random basis, PCA, SAE and the linear probe,
with stable subspaces and a failing no-swap control. Burgers is mixed: one of
six runs records R11a and five record R11b, with the no-swap specificity
control close to DAS and one tanh seed showing unstable alignments. The
strict overall conjunction is R11b; the cell pattern is the scientific unit.
For the reconstruction diagnostic, SAE reconstruction
error is about 0.02 to 0.04 and the probe $R^2$ about 0.996 to 0.9998, while
their counterfactual field errors remain 2x to 8x DAS in Poisson. A
post-confirmatory Allen-Cahn extension is a null family (all three seeds
R11b). A representative rowspace audit finds the subspace in the stacked
per-example Jacobian rowspace and the effect survives rowspace projection.
Exploratory $k$ and layer sweeps are stable at $k=1,2$ and layers 0/1/2, and
fail the stability bar at $k=4,8$. A clean-room worktree reproduces the
Poisson tanh seed 7 result exactly, and two new seeds per cell replicate the
cell pattern (Poisson 4/4 R11a, Burgers 4/4 R11b). These are pilot-scale
results, not a full-power replication.

**R12 fidelity follow-up:** the direct source-parameter forward pass matches
the DAS field closely, but the DAS PDE residual is much larger (Poisson 3.864
vs 0.042; Burgers 0.889 vs 0.244) and the activation moves off the natural
manifold. The claim is narrowed to a field-level parameter counterfactual.
See `docs/r12_results.md`.

**R13 autograd/fidelity audit:** gate PASS in all three families (full-donor
and no-swap values/derivatives, synthetic analytic derivatives, finite
differences). The R12 residual gap is genuine: coupled-source Poisson
residual 4.564 vs 0.042 direct; Burgers 0.736 vs 0.244; Allen-Cahn 0.054 vs
0.045. Differential fidelity degrades with derivative order (u_xx 6-24%).
See `docs/r13_results.md`.

R14.4 cross-PDE replication complete: 90/90 alignment runs (Poisson 45,
Allen-Cahn 45); two missing Allen-Cahn PINNs trained and gated. Burgers
positive, Poisson trade-off, Allen-Cahn neutral; family-dependent, not pooled.
See `docs/r14_4_cross_pde_analysis.md`. R15.4 release-readiness package complete:
9-page manuscript, nine tables, solver/control validation and dependency
provenance in `publication/release_readiness.md`; post-review release-identity
consolidation merged at `ccd18c01` (PR #3) and release-record consistency at
`4cad501` (PR #4). Draft not yet submitted; formal R15.5.4 venue selection and
R15.5.5 external review remain.

R15.2/R15.3 full manuscript draft and structured review complete: 8-page
IEEE TAI draft, six figures, seven tables; camera-ready items listed in
`docs/r15_reviewer_audit.md`.

R15.1 results/figures pipeline complete: 6 figures, 7 tables and 6
supplementary CSVs generated from raw artifacts; manuscript compiles (8 pages).

R15.0 evidence audit and separate IEEE TAI manuscript setup complete:
`paper/r15_fidelity/` (306 runs, evidence matrix, generated tables, compiles);
v4.3 paper untouched.

R15 evidence synthesis for the new fidelity manuscript:
`docs/r15_publication_synthesis.md`; frozen v4.3 paper unmodified.

R14.6a derivative-aware DAS replication complete: 18 runs; D1/D3 pass, D2
fail (field +0.0047); no combined objective. See
`docs/r14_6_derivative_results.md`.

R14.7 architecture/layer generalization complete: Poisson/Fourier trade-off
reproduced; Burgers PDE benefit layer-robust (0/1/2) with field within margin;
Burgers/tanh excluded by the gate. See `docs/r14_7_architecture_layer.md`.

R14.5 N=6 replication complete: Burgers success (sign p=0.03125, strict margin passes), Poisson trade-off, Allen-Cahn neutral. See `docs/r14_5_results.md`.

R14.2 Burgers independent-checkpoint replication complete: 45/45 runs;
H1 pass (median PDE -12.71%, 5/5 checkpoints), H2 pass (median field
-0.0005, CI upper +0.0019), H3 supported (u_xx -9.60%); overall SUCCESS;
PDE-off ablation removes the gain. See `docs/r14_burgers_replication.md`.

R14.0 independent-checkpoint replication protocol complete (audit-only,
pre-registered): 13 existing PINN checkpoints audited, all reusable;
Allen-Cahn seeds 11/22 missing; Burgers pilot vs matched results reconciled
and not pooled; no training or alignment run executed. See
`docs/r14_protocol.md` and `docs/r14_checkpoint_quality_protocol.md`.

R13.5.3.2b/c matched replications complete: Burgers PDE reweighting
(lambda_P=0.01) improves locked-test field, PDE residual and u_xx across all
three alignment initializations; Allen-Cahn neutral; BC/IC gradients are
~1e-6 of the field gradient and are omitted. See
`docs/r13_burgers_replication.md`, `docs/r13_allen_cahn_replication.md` and
`docs/r13_matched_comparison.md`.

R13.5.3.2 physics-aware DAS pilot complete: Poisson PDE/field trade-off,
Burgers promising at lambda_P=0.01 (single init), Allen-Cahn neutral,
BC/IC inactive. See `docs/r13_physics_results.md`.

R13.5.3.1 physics-aware DAS implementation complete: PDE/BC/IC components,
exact Standard reproduction, graph-preserving source capture, and tests;
no training launched. See `docs/r13_physics_das.md`.

R13.5.2 distribution-DAS pilot: distribution metrics improve, but differential
fidelity collapses in Burgers/Allen-Cahn; MMD on Poisson is a trade-off, not
a universal method. See `docs/r13_distribution_das.md`.

R13.5.1 derivative-DAS pilot: derivative fidelity improves in all three
families over three initializations, at a field/physics trade-off; not yet a
selected method. See `docs/r13_derivative_das.md`.

R13.5.0 residual reconciliation PASS: 2.477 (init 0 detached), 3.864 (init 2
detached) and 4.564 (init 2 coupled) reconstruct exactly. The discrepancy is
initialization plus source-path provenance, not a metric error. See
`docs/r13_residual_reconciliation.md`.

## R12 fidelity extension (2026-12-07)

R11 is frozen at `fe0ce84` (tag `r11-completed-fe0ce84`). R12 tests whether
the DAS intervention is faithful to the parameter-conditioned PINN's natural
computation.

- Direct input-side baseline: `runs/r12_fidelity/reports/`
- Distribution audit: `runs/r12_fidelity/metrics/`
- Intervention path: `runs/r12_fidelity/metrics/`
- Solver convergence and sensitivity: `runs/r12_fidelity/metrics/`
- Machine summary: `runs/r12_fidelity/RESULTS.md`
- Interpretation: `docs/r12_results.md`
- Completion checklist: `docs/r12_completion.md`
- Grounding: `python scripts/check_r12_grounded.py`

Main result: DAS is field-level faithful to the direct source-parameter
forward pass in all three families, but the DAS PDE residual is about 92x the
direct-input residual in Poisson and 3.6x in Burgers; the activation also
moves off the natural manifold. Allen-Cahn is the mild-fidelity case but has
no random/PCA advantage. The claim is narrowed to a field-level parameter
counterfactual, not a fully faithful physical mechanism.

## Known discrepancies (documented, not hidden)

- The pooled 1D-suite mean participation ratio moved 1.34 → 1.78 in the
  fresh rerun. Explanation + drift table:
  [`docs/fresh_campaign_record.md`](docs/fresh_campaign_record.md) §3:
  the old value was biased by a degenerate reaction-diffusion baseline
  (exact solution u ≡ 0) that also silently failed to retrain due to a
  stage-1 logging bug. Both bugs are fixed; all artifacts on `main` are
  from the corrected pipeline.
- Monitor AUROCs moved (v3.0 published) → 0.859/0.864 on the fresh split (run-level noise;
  conclusion unchanged: no SAE advantage).

## How to re-verify any row of the table above

```bash
git clone https://github.com/shamiquekhan/PINN-Mechanistic-Interpretability
cd PINN-Mechanistic-Interpretability
CUDA_VISIBLE_DEVICES="" python -m pytest tests/ -q      # 345 passed (CPU-only)
python scripts/check_results_grounded.py                # doc/artifact grounding
sha256sum -c data/checksums.sha256                      # artifact integrity
python -m experiments.run_pipeline --stages 5           # re-run any stage
```

Full environment + per-stage wall times: [`docs/reproducibility.md`](docs/reproducibility.md).
