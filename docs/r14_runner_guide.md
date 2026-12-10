# R14 runner guide

Operational guide to the R14 independent-checkpoint replication campaign:
what trains checkpoints, what runs alignments, what analyses exist, what each
command reads and writes, and how to verify the evidence without changing it.

**Baseline:** `research/wp2-integration` (`ad49720`); R14 evidence frozen at
`6bd50b7`, 737/737 manifest entries verified.
**Mode:** documentation only. No checkpoint was trained, no alignment was
re-run, and no artifact was regenerated for this guide.

Every command below carries a verification label:

- **source-verified** — the parser and implementation support the claim;
- **help-verified** — `--help` output was checked against the text;
- **execution-verified** — the command was actually run against suitable
  inputs.

A training command is never labelled execution-verified merely because its
parser accepts the arguments.

---

## 1. Scope and scientific context

R14 asks whether PDE reweighting of distributed causal interventions
reproduces across **independently trained PINN checkpoints**, while preserving
direct-source counterfactual fidelity.

R13 varied only the alignment initialization on one frozen checkpoint. R14
varies the checkpoint itself; alignment initializations are nested within a
checkpoint and are **not** independent replicates. This distinction governs
every aggregation in the analyses: inference is over checkpoints.

Authoritative preregistration: [`docs/r14_protocol.md`](r14_protocol.md).
Checkpoint admission: [`docs/r14_checkpoint_quality_protocol.md`](r14_checkpoint_quality_protocol.md).

## 2. Campaign organization

The frozen manifest covers **737 files** and **306 alignment runs**:

| Arm | Directory | Runs | Seeds | Methods |
| --- | --- | ---: | --- | --- |
| Burgers N=5 primary | `burgers/seed<k>/` | 45 | 7, 11, 22, 42, 123 | standard_raw, pde_norm, pde_off × 3 inits |
| Poisson N=5 primary | `poisson/seed<k>/` | 45 | 7, 11, 22, 42, 123 | same |
| Allen–Cahn N=5 primary | `allen_cahn/seed<k>/` | 45 | 7, 11, 22, 42, 123 | same |
| Burgers fixed-budget N=5 | `burgers_fixed_budget/burgers/seed<k>/` | 45 | 7, 11, 22, 42, 123 | same |
| Burgers N=6 top-up (seed 33) | `burgers/seed33/` | 9 | 33 | same |
| Poisson N=6 top-up (seed 33) | `poisson/seed33/` | 9 | 33 | same |
| Allen–Cahn N=6 top-up (seed 33) | `allen_cahn/seed33/` | 9 | 33 | same |
| Poisson/Fourier architecture | `r14_7_arch/poisson_fourier/poisson/seed<k>/` | 27 | 7, 11, 22 | same |
| Burgers layer sweep (layers 0, 2) | `r14_7_layers/layer{0,2}/burgers/seed<k>/` | 54 | 7, 33, 123 | standard_raw, pde_norm, pde_off × 3 inits |
| Derivative-aware Burgers | `r14_6_derivative/burgers/seed<k>/` | 18 | 7, 11, 22, 33, 42, 123 | derivative × 3 inits |
| **Total** | | **306** | | |

Counts were verified from the committed `manifest.json` files, not from prose:

```bash
python - <<'EOF'
import glob, json
n = 0
for p in glob.glob("runs/r14_replication/**/manifest.json", recursive=True):
    n += len(json.load(open(p))["runs"])
print(n)   # 306
EOF
```

The `analysis` (N=5) and `analysis_n6` (N=6) directories are two views of the
same runs: `analysis_n6` adds seed 33. Both are committed and both are inside
the 737-entry manifest, so neither may be rewritten casually.

Naming note: the preregistration calls the normalized method
`pde_reweighted`; the code and every artifact call it `pde_norm`. They are the
same method.

## 3. Experimental inputs

| Input | Path | Role |
| --- | --- | --- |
| Frozen PINN checkpoints | `runs/r11_causal_alignment/pinn/<family>_<arch>_seed<N>/checkpoint.pt` (13) and `runs/r14_replication/<family>/checkpoints/<family>_<arch>_seed<N>/checkpoint.pt` (5) | The 18 R14 primary checkpoints |
| Training recipe | `runs/r11_causal_alignment/pinn/<family>_<arch>_seed7/checkpoint.pt` | `config` field is reused verbatim by the training runner |
| Parameter splits | computed by `counterfactual_dataset.split_parameter_values(pde, n_values=17)` | 9 train / 4 validation / 4 test parameter values, disjoint |
| Reference fields | `causal_alignment/parametric_pdes.py` (Chebyshev Dirichlet reference) | `y_cf`, `exact`, error normalisation |
| Protocol config | `runs/r14_replication/configs/r14_protocol.json` | machine-readable R14.0 preregistration |
| Frozen evidence | `runs/r14_replication/` (737 entries) | everything the analyses read |
| Data checksums | `data/checksums.sha256` | self-generated data, no external dataset |

Architecture per family: Burgers → `fourier`, Poisson → `tanh`,
Allen–Cahn → `fourier` (`ARCH` in both R14 runners).
Alternative architecture for the R14.7 arm: Poisson → `fourier`.

## 4. Checkpoint inventory

The 18 primary checkpoints and where they live:

| Family | Seeds | Checkpoint source |
| --- | --- | --- |
| Burgers (Fourier) | 7, 11, 22, 42, 123 | `runs/r11_causal_alignment/pinn/burgers_fourier_seed<N>/` |
| Burgers (Fourier) | 33 | `runs/r14_replication/burgers/checkpoints/burgers_fourier_seed33/` |
| Poisson (tanh) | 7, 11, 22, 42, 123 | `runs/r11_causal_alignment/pinn/poisson_tanh_seed<N>/` |
| Poisson (tanh) | 33 | `runs/r14_replication/poisson/checkpoints/poisson_tanh_seed33/` |
| Allen–Cahn (Fourier) | 7, 42, 123 | `runs/r11_causal_alignment/pinn/allen_cahn_fourier_seed<N>/` |
| Allen–Cahn (Fourier) | 11, 22, 33 | `runs/r14_replication/allen_cahn/checkpoints/allen_cahn_fourier_seed<N>/` |

`scripts/run_r15_identity_controls.py::checkpoint_path` resolves R14 first,
then R11. Seed 33 exists only as an R14-trained top-up; seeds 11/22 for
Allen–Cahn likewise.

Read-only inventory:

```bash
python scripts/audit_r14_checkpoints.py            # stdout only
```

**status:** source-verified (parser `--output`, `--force`; no write without
`--output`).

## 5. Training runners

### 5.1 `experiments/r14_train_pinn_checkpoints.py`

Trains extra checkpoints for a family with that family's seed-7 recipe.

```bash
python -m experiments.r14_train_pinn_checkpoints --family allen_cahn --seeds 11,22
```

**status:** help-verified (parser checked; not executed).

| Item | Value |
| --- | --- |
| `--family` | `allen_cahn` (default) / `burgers` / `poisson` |
| `--seeds` | comma list, default `33` |
| Recipe source | `runs/r11_causal_alignment/pinn/<family>_<arch>_seed7/checkpoint.pt` → `config` |
| Output dir | `runs/r14_replication/<family>/checkpoints/<family>_<arch>_seed<N>/` |
| Outputs | `checkpoint.pt` (from `train_parametric_pinn`), `metrics.json`, `provenance.json` |
| Gate | `field ≤ 0.12/0.10/0.10`, `pde ≤ 0.40/0.12/0.20`, `bc ≤ 0.20/0.30/0.20`, `ic ≤ 0.25/n-a/0.20` for burgers/poisson/allen_cahn |
| Overwrite | Yes — same seed, same path. There is no `--force` and no skip check |

Quality evaluation inside the runner uses the deterministic coordinate sets
(`256*8` train, `64*8` val, `12*8` test, `seed + 600`) and the locked test
enumeration (`12 pairs × 8 = 96` rows, `seed + 33`), with BC/IC draws from a
generator seeded `20261208`.

`provenance.json` records the recipe hash, the checkpoint SHA-256,
`best_val_error`, `best_step`, wall time, the full quality dict, the gate, the
gate verdict and the test split. A failed gate is **recorded**, not deleted.

Running this on the integrated tree would retrain a committed checkpoint. Do
not run it against `runs/`; it is listed for inspection only.

### 5.2 The R11 trainer (`experiments/r11_das_pinn.py`)

Produces the 13 original checkpoints. `--pde`, `--arch`, `--seed`,
`--pinn-steps`, `--das-steps`, `--das-inits`, `--k`, `--layer`, `--boundless`,
`--no-reuse`, `--tag`, `--aggregate`.

**status:** source-verified. `R11Config.reuse_checkpoint` defaults to `True`,
so an existing checkpoint is loaded and a missing one is trained.

## 6. Alignment runners

### 6.1 `experiments/r14_replicate_alignment.py`

The single R14 alignment entry point. It also produces every `.pt` aligner that
R15.5.0 later verifies.

```bash
# one family, one seed, all methods, all three inits (what the campaign ran)
python -m experiments.r14_replicate_alignment --family burgers --seed 7

# a single method / init
python -m experiments.r14_replicate_alignment \
  --family poisson --seed 33 --method pde_norm --init 0

# an alternate arm (architecture / layer / output root)
python -m experiments.r14_replicate_alignment \
  --family poisson --seed 7 --arch fourier \
  --checkpoint-dir runs/r11_causal_alignment/pinn/poisson_fourier_seed7 \
  --out-base runs/r14_replication/r14_7_arch/poisson_fourier --out-name seed7
```

**status:** help-verified (parser + defaults checked; not executed).

| Flag | Default | Meaning |
| --- | --- | --- |
| `--family` | `burgers` | PDE family |
| `--seed` | `7` | PINN seed (the inferential unit) |
| `--method` | `all` | `standard_raw` / `pde_norm` / `pde_off` / `derivative` / `all` |
| `--init` | `-1` | alignment init index; `-1` means `(0, 1, 2)` |
| `--force` | off | recompute a run whose JSON already exists |
| `--checkpoint-dir` | none | load this checkpoint instead of the default resolution |
| `--out-base` | `runs/r14_replication` | output root |
| `--arch` | family default | override architecture |
| `--layer` | `1` | intervention layer |
| `--out-name` | `seed<seed>` | final path component |

Output path: `<out-base>/<family>/<out-name>/`.

| Output | Content |
| --- | --- |
| `<mode>_init<k>.json` | selection, validation, test, fixed-budget test, coordinate hashes, `frozen_pinn_unchanged` |
| `<mode>_init<k>.pt` | `DASAligner` state dict |
| `manifest.json` | checkpoint SHA-256, train config, `field_scale`, `effective_raw_lambda`, coordinate hashes, run list |

Behaviour that matters for reproduction:

- **Resume by presence.** If `<mode>_init<k>.json` exists and `--force` is not
  given, that run is skipped and only listed in `manifest.json`. `manifest.json`
  is rewritten on every invocation.
- **Silent training hazard.** Without `--checkpoint-dir`, the runner calls
  `_build_or_load_pinn`, whose `reuse_checkpoint=True` means *load if present,
  otherwise train in place* into `runs/r11_causal_alignment/pinn/…`. A missing
  checkpoint therefore triggers PINN training rather than an error.
- **PINN is frozen during alignment.** Parameters are set `requires_grad=False`,
  and every run re-checks `frozen_pinn_unchanged` by comparing the full
  `state_dict` before and after.
- **Optimizer scope.** Only `aligner.parameters()` are optimised (Adam,
  `lr = cfg.das_lr = 3e-3`, `CosineAnnealingLR` to `T_max=2000`, grad-norm clip
  1.0).
- **Budget.** `STEPS = 2000`, validation every `250`, batch `cfg.das_batch`.
- **Seed mapping.** `init_seed = pinn_seed + 101·init`; the bootstrap generator
  is seeded `init_seed + 881`.
- **Source path** is `coupled` (graph-attached) for every R14 primary run. The
  derivative method differentiates through the direct branch with a shared
  coordinate tensor.
- **Objectives.** `standard_raw` uses the raw PDE coefficient `cfg.lambda_pde`
  (1e-3); `pde_norm` uses the normalized coefficient `0.01` on the same raw
  loss (`effective_raw_lambda = 0.01 / field_scale`); `pde_off` sets the PDE
  term to zero; `derivative` adds derivative matching (`LAMBDA_DERIV = 1.0`,
  unit weights on `u, u_x, u_t, u_xx`, scales from a 256-row training sample).
- **Device.** `DEVICE` is `cuda` if available, else `cpu`. Coordinates are drawn
  on CPU and copied, so coordinate hashes are device-independent; numerical
  endpoints are not bit-identical across devices. The committed evidence is a
  CPU run.

### 6.2 Method-to-artifact map

| Arm | `--method` | `lambda_pde` recorded | Artifact subdir |
| --- | --- | --- | --- |
| Primary matrix | `all` | 1e-3 / 0.01-normalized / 0 | `<family>/seed<k>/` |
| Fixed-budget sensitivity | `all` with `--out-base runs/r14_replication/burgers_fixed_budget` | same | `burgers/seed<k>/` |
| Architecture | `all` with `--arch fourier --out-base …/r14_7_arch/poisson_fourier` | same | `poisson/seed<k>/` |
| Layer sweep | `all` with `--layer 0` or `--layer 2`, `--out-base …/r14_7_layers/layer<L>` | same | `burgers/seed<k>/` |
| Derivative | `derivative` with `--out-base …/r14_6_derivative` | 1e-3 + `lambda_deriv=1.0` | `burgers/seed<k>/` |

## 7. Evaluation and analysis

All analysis scripts read committed JSON and write into frozen R14 paths. None
of them takes a "dry run" flag.

| Script | CLI | Reads | Writes | status |
| --- | --- | --- | --- | --- |
| `scripts/analyze_r14_burgers.py` | none | `burgers/seed*/`, `burgers/analysis*/distribution_secondary.json` | `burgers/analysis/{summary.json,per_checkpoint.csv,SUMMARY.md}` | source-verified |
| `scripts/analyze_r14_family.py` | `--family` (required), `--base`, `--seeds`, `--out-name` | `<base>/<family>/seed*/` | `<base>/<family>/<out-name>/…` | help-verified |
| `scripts/analyze_r14_cross_pde.py` | `--n6` | `<family>/analysis[_n6]/summary.json`, `burgers_fixed_budget/.../analysis/summary.json` | `statistics/cross_pde_summary[_n6].json`, `bootstrap_results[…]`, `power_update[…]` | help-verified |
| `scripts/analyze_r14_robustness.py` | `--n6` | family `analysis[_n6]/summary.json` | `statistics/robustness[_n6].json` | help-verified |
| `scripts/analyze_r14_6.py` | none | `r14_6_derivative/burgers/seed*/` | `r14_6_derivative/burgers/analysis/{summary.json,SUMMARY.md}` | source-verified |
| `scripts/analyze_r14_7.py` | none | `r14_7_arch/…/analysis/`, `r14_7_layers/layer{0,2}/…/analysis/`, `burgers/analysis_n6/` | `statistics/r14_7_summary.json` | source-verified |
| `scripts/distribution_r14.py` | none | saved aligners + checkpoints | `<family>/seed<k>/distribution_secondary.json` | execution-verified (see §12) |

Aggregation rules shared by the analyzers
(`analyze_r14_burgers.py`, `analyze_r14_family.py`):

- the three inits are averaged **within** a checkpoint (`agg=np.mean`);
- effects are `ΔE = E_pde_norm − E_standard_raw` and
  `ΔP = (P_pde_norm − P_standard_raw)/P_standard_raw`;
- CIs bootstrap whole checkpoints, 10,000 resamples, `seed=0`, percentile
  5/95;
- H1 passes at `median ΔP ≤ −0.10` **and** ≥4/5 checkpoints improving;
- H2 passes at `median ΔE ≤ 0.003` **and** 90% CI upper `≤ 0.006`;
- `pde_off` is a secondary ablation and never establishes success;
- an incomplete checkpoint (missing any init) is skipped and reported in
  `missing_runs`, never imputed.

`analyze_r14_family.py --base` is resolved relative to the repository root if
it is not absolute, so `--base runs/r14_replication/r14_7_layers/layer0` is the
intended form for the layer arm.

`distribution_r14.py` is the most hazardous of the group: it has no parser, no
output argument, and if an R14 checkpoint is missing it falls back to
`_build_or_load_pinn`, which **trains** a PINN when the R11 checkpoint is also
absent. Never invoke it on a tree where checkpoints may be missing.

## 8. Reproducibility and random seeds

| Quantity | Rule |
| --- | --- |
| PINN seed | family/architecture/seed triple; checkpoint SHA-256 recorded in `manifest.json` |
| Alignment init seed | `pinn_seed + 101·k`, `k ∈ {0,1,2}` |
| Coordinate draw | `make_coordinate_sets_deterministic(pde, 2048, 512, 96, seed=pinn_seed+600)` |
| Coordinate hashes | SHA-256 over the contiguous CPU bytes of the draw (`hash_coords`) |
| Test enumeration | `enumerate_counterfactuals(pde, test_params, 8, seed=pinn_seed+33)` |
| Bootstrap | `np.random.default_rng(0)`, 10,000 resamples |
| BC/IC draws | generator seeded `20261208` |
| Field scale | `compute_scales` on **training** parameters only (fixed procedure, seed 1234) |

The parameter split is deterministic: `n_values=17` → 9 train / 4 validation /
4 test values; the 4 test values give 12 ordered pairs × 8 coordinates =
**96 held-out rows** per checkpoint.

The seed-123 checkpoint is retained deliberately. It is not replaced by a
"cleaner" seed, and R15.5.1 (Poisson power) must work with seed 123 as-is.

## 9. CPU and CUDA behaviour

- `DEVICE`/`DTYPE` come from `experiments/r11_das_pinn.py`:
  `cuda` if `torch.cuda.is_available()`, `float32`.
- Coordinate sets are drawn on CPU and moved to `DEVICE`, so
  `coordinate_hash` is identical on CPU and GPU. Do not substitute a
  device-local draw: it changes the hash and breaks manifest agreement.
- The committed evidence was produced on CPU. Reproducing it means
  `export CUDA_VISIBLE_DEVICES=""`; a GPU run will match structurally but not
  bit-for-bit in the floating-point endpoints.
- No R14 module mutates `CUDA_VISIBLE_DEVICES` at import time. That behaviour
  existed once in the R15.5.0 runner and was removed (see
  [`docs/r15_identity_control_runner.md`](r15_identity_control_runner.md) §8).

## 10. Evidence manifests and checksums

`runs/r14_replication/checksums.sha256` is the freeze boundary: **737**
entries, every one an `sha256sum -c` line relative to the repository root.

```bash
# verify (read-only)
sha256sum -c runs/r14_replication/checksums.sha256      # 737/737 OK

# verify through the guarded tool (read-only by default)
python scripts/refresh_r14_checksums.py --check          # OK R14 checksums: 737 entries
```

`runs/r14_replication/manifest.json` lists the same files plus campaign
metadata (`r14_0_status`, baseline commits, `files`).

Write mode exists but is not a verification step:

```bash
python scripts/refresh_r14_checksums.py --write \
  --output runs/r14_replication/audits/candidate_checksums.sha256
# optional: --manifest-output runs/r14_replication/audits/candidate_manifest.json
```

`--write` requires `--output`, refuses to overwrite protected evidence, and
requires `--force` to replace an existing non-protected candidate. The
committed `checksums.sha256`, `manifest.json` and the four audit JSONs are
protected by `scripts/audit_io.py`: no `--force` can override them.
See [`docs/audit_script_contracts.md`](audit_script_contracts.md).

## 11. Verification workflow

Read-only sequence, safe on the integrated tree:

```bash
export CUDA_VISIBLE_DEVICES=""

sha256sum -c runs/r14_replication/checksums.sha256          # 737/737
sha256sum -c runs/r11_causal_alignment/checksums.sha256     # 83/166 (see §12)
python scripts/refresh_r14_checksums.py --check              # 737 entries, nothing written
python scripts/check_r14_grounded.py                         # OK  R14.2/R14.4 grounded
python scripts/audit_r14_checkpoints.py                      # stdout inventory
python scripts/audit_r14_4_readiness.py                      # stdout; exit 1 = finding
python scripts/audit_r14_7_readiness.py                      # stdout; exit 1 = finding
python scripts/audit_r14_repository_state.py                 # stdout; exit 1 = R13 coverage gap
python scripts/check_r15_identity_controls.py                # 108/108 controls
python scripts/check_results_grounded.py                     # every registered claim grounded
```

Expected outcomes on this baseline are recorded in
[`docs/repository_health_audit.md`](repository_health_audit.md) and
[`docs/r15_5_submission_plan.md`](r15_5_submission_plan.md).

A **non-zero exit from `audit_r14_repository_state.py` is correct** on this
branch: it reports the incomplete R13 checksum coverage. It is not a failure
to be suppressed.

**status:** `check_r14_grounded.py`, `refresh_r14_checksums.py --check`,
`audit_r14_checkpoints.py` (default mode) and `check_r15_identity_controls.py`
were execution-verified on the integrated baseline during WP1/WP2 acceptance;
the remaining audit commands are source-verified here and were exercised by
WP2 on its own branch.

## 12. Known limitations

These are real and must stay visible.

### 12.1 Evidence availability by campaign

Read this before quoting any R-number as reproducible. "Grounded" and
"complete" are different properties.

| Campaign | Evidence in the integrated baseline | What may be claimed | What may not |
| --- | --- | --- | --- |
| **R11** | 83/166 manifest entries; 83 missing, **0 hash mismatches**; 12 reports grounded | Report-level grounding passes; the committed reports and the R14/R15-required checkpoints are present | "R11 is fully reproducible." The 166-artifact historical collection is incomplete |
| **R12** | 12/12 manifest entries verified (`sha256sum -c runs/r12_fidelity/checksums.sha256`); 3 reports + 8 metric files grounded | The R12 validation block is present, hash-complete and grounded | Anything about R14 per-checkpoint scope — R12 evidence is R12-scoped |
| **R13** | 37 logs missing, **0 mismatched**, 0 extra; 3 autograd + 3 distribution audits grounded | Existing grounding passes; nothing is corrupt | "R13 log coverage is complete." 37 logs are absent |
| **R14** | **737/737** manifest entries verified | The R14 evidence inventory is complete and unmodified | That R14 supersedes R11 history |
| **R15** | **5/5** evidence checksums verified; R15.1 figures/tables/supplementary grounded | Publication evidence is grounded | Manuscript acceptance |
| **R15.5.0** | **108/108** identity controls, 18 checkpoints, 108 aligners, all hash-matching | Implementation identity holds for the evaluated aligners | Scientific validity, causal-subspace recovery, or R14 effect significance |

Three separate failure classes, never collapsed:

```text
missing artifact    — file absent; coverage gap
hash mismatch       — file present but altered; integrity failure
present and matching — verified
```

A missing file is never a mismatch, and a passing grounding gate is never
evidence that a historical collection is whole. `check_r11_grounded.py`
validates the JSON reports; it does not certify the 166-entry manifest.

The 83 R11 gaps are not a single block. Measured directly from
`sha256sum -c` output on this branch:

| Kind | Count | What is absent |
| --- | ---: | --- |
| Aligner state dicts | 39 | `pinn/*/aligners/init_{0,1,2}.pt` for 13 historical/audit/replication runs |
| PINN checkpoints | 13 | 10 `pinn/*/checkpoint.pt` (historical and `*_audit` runs) plus 3 `pilots/*/checkpoint.pt` |
| Run logs | 31 | `logs/*.log`, including the ablation and aggregate logs |

All 83 are absent files; **none** is a checksum mismatch. The gaps fall in
historical, `*_audit` and pilot artifacts, not in the checkpoints the downstream
campaigns load: the 13 `runs/r11_causal_alignment/pinn/*/checkpoint.pt` files
that R14 resolves are all present and hash-matching, and R15.5.0 additionally
uses 5 R14-trained checkpoints for 18 in total. That is why the campaigns still
run end to end. Use `grep -c` on the manifest, not a pass/fail summary, if you
need to reproduce this split.

On this branch `audit_r14_repository_state.py` exits `1` because R13 coverage
is incomplete. That exit status is a correct report, not a defect, and it must
not be forced to zero.

### 12.2 Per-area limitations

| Area | State | Correct reading |
| --- | --- | --- |
| R14 manifest | 737/737 entries present and hash-matching | The R14 evidence inventory is complete |
| R11 manifest | 83/166 present, 83 missing, **0 hash mismatches** | Historical R11 artifacts are incomplete; nothing is corrupt |
| R12 manifest | 12/12 present and hash-matching | The R12 validation block is complete |
| R13 manifest | 37 logs missing, **0 mismatches** | R13 log distribution is incomplete |
| R11 grounding | 12 reports pass | Report-level grounding only — it does not prove the 166-artifact collection exists |
| R14 spatial claim | 96 held-out rows per checkpoint | A sample-based residual estimator, not a continuum norm |
| R14 field/BC/IC | single deterministic draw, seed `20261208` | Diagnostic, not a second independent test set |
| Upstream ablation | only seed 33 as a top-up in the primary arms | N=6 for Burgers/Poisson/Allen–Cahn, not N=8+ |
| Analysis scripts | no atomic writes; write into frozen roots | Copy the tree before re-running any of them |

Reported headline effects, for orientation only (N=6 analysis):

| Family | median ΔPDE | H1 | field change | H2 |
| --- | ---: | --- | --- | --- |
| Burgers | −11.45% | pass (6/6 improve) | small | pass |
| Poisson | −7.74% | fail (below the −10% bar) | +0.0018 | pass |
| Allen–Cahn | −0.54% | fail | small | practical null |

These numbers come from `runs/r14_replication/<family>/analysis_n6/summary.json`
and are restated, not recomputed. The R14.7 layer-1 baseline used by
`analyze_r14_7.py` reads `burgers/analysis_n6`.

A full historical R11 reproduction is **not** available from this branch. Do
not describe R14 as "fully reproducible from history"; describe it as
"R14 evidence complete and verified, R11 history partial".

### Documentation incident recorded for transparency

While preparing this guide, `python scripts/distribution_r14.py --help` was
executed. The script has no parser, so the flag was ignored and the full
analysis ran, rewriting all 18 `distribution_secondary.json` files. The files
were restored with `git checkout -- runs/r14_replication` and every entry was
re-verified against `runs/r14_replication/checksums.sha256` (**737/737 OK**,
worktree clean). No committed evidence was altered. The incident is why §7 and
§9 flag the no-parser scripts explicitly: **`--help` is not a safe probe for
this repository.**

## 13. Related documentation

- [`docs/r14_protocol.md`](r14_protocol.md) — preregistration, hypotheses, margins
- [`docs/r14_checkpoint_quality_protocol.md`](r14_checkpoint_quality_protocol.md) — admission gate
- [`docs/r14_4_cross_pde_protocol.md`](r14_4_cross_pde_protocol.md) — cross-PDE protocol
- [`docs/r14_7_protocol.md`](r14_7_protocol.md) — architecture and layer protocol
- [`docs/r14_6_protocol.md`](r14_6_protocol.md) — derivative-aware protocol
- [`docs/r14_power_update.md`](r14_power_update.md) — prospective power analysis
- [`docs/r14_burgers_replication.md`](r14_burgers_replication.md), [`docs/r14_4_cross_pde_analysis.md`](r14_4_cross_pde_analysis.md), [`docs/r14_7_architecture_layer.md`](r14_7_architecture_layer.md) — results
- [`docs/r15_identity_control_runner.md`](r15_identity_control_runner.md) — the evaluation that consumes these aligners
- [`docs/audit_script_contracts.md`](audit_script_contracts.md), [`docs/audit_script_side_effects.json`](audit_script_side_effects.json) — safe-CLI contracts
- [`docs/repository_health_audit.md`](repository_health_audit.md) — H1–H6 findings
- [`experiments/README.md`](../experiments/README.md) — package map and safety classes
