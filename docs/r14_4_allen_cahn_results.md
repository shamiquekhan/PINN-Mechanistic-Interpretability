# R14.4b — Allen-Cahn independent-checkpoint replication

**Status:** executed. 5 Allen-Cahn/Fourier checkpoints (3 existing + 2 newly
trained) × 3 nested alignment inits × 3 methods = 45 runs (0 missing,
0 non-finite, 0 PINN changes).
**Protocol:** `docs/r14_4_cross_pde_protocol.md`.
**Artifacts:** `runs/r14_replication/allen_cahn/`.

## 1. Checkpoint cohort completion

The R14.0 audit found Allen-Cahn seeds 7, 42, 123 and reported seeds 11 and 22
missing. Both were trained with the **exact** recipe stored in the frozen
seed-7 checkpoint into `runs/r14_replication/allen_cahn/checkpoints/`, so the
R11 tree is untouched.

| Seed | Field error | PDE global | BC max | IC max | Gate | Best step |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | 0.0425 | 0.0242 | 0.0746 | 0.1078 | PASS | 3999 |
| 22 | 0.0571 | 0.0383 | 0.0809 | 0.1104 | PASS | 3999 |

Training config: `[64,64,64]`, tanh, Fourier 16/0.25, 4000 steps, batch 256,
lr 1e-3, `lambda_bc=1.0`, clip 10. Full provenance:
`allen_cahn_fourier_seed{11,22}/provenance.json`.

## 2. Per-checkpoint paired effects (PDE-reweighted − Standard)

| Seed | Δ field | Δ PDE rel | Δ u_xx rel | Init ΔPDE |
| --- | --- | --- | --- | --- |
| 7 | +0.00005 | −0.94% | −0.10% | −0.88 / −0.90 / −1.06% |
| 11 | −0.00000 | −0.01% | −0.00% | −0.01 / −0.00 / −0.00% |
| 22 | −0.00003 | −0.20% | −0.15% | −0.35 / +0.03 / −0.27% |
| 42 | +0.00006 | −0.56% | +0.42% | −0.49 / −0.63 / −0.55% |
| 123 | −0.00003 | −0.53% | −0.14% | −0.60 / −1.01 / +0.01% |

## 3. Checkpoint-level summary

| Endpoint | Median | Min | Max | 90% bootstrap CI |
| --- | --- | --- | --- | --- |
| Δ field | −0.0000 | −0.0000 | +0.0001 | [−0.0000, +0.0001] |
| Δ PDE rel | −0.53% | −0.94% | −0.01% | [−0.94%, −0.01%] |
| Δ u_xx rel | −0.10% | −0.15% | +0.42% | — |

Sign test: 5/5 PDE improvements, `p = 0.0625` (descriptive only).

## 4. Hypothesis outcomes

| Hypothesis | Outcome | Evidence |
| --- | --- | --- |
| **H1** physical consistency | **FAIL** | median ΔPDE −0.53% is far below the −10% threshold |
| **H2** field non-inferiority | **PASS** | median Δfield ≈ 0; CI upper +0.0001 |
| **H3** differential (secondary) | nominally supported | median Δu_xx −0.10%, effectively zero |
| **Overall** | **NOT ESTABLISHED** | H1 fails |

## 5. PDE-off ablation and fixed budget

- `pde_off` vs Standard: median ΔPDE **+0.03%**, 0/5 improve.
- Fixed 2000-step budget: median ΔPDE **−0.95%**, median Δfield **+0.0000**,
  H1 fail / H2 pass. Selected and fixed-budget results agree.

## 6. Secondary endpoints

- Distribution (candidate − Standard): median Δexcess Mahalanobis **+0.0002**,
  Δconditional target distance **−0.0000** — effectively no change.
- BC/IC diagnostics unchanged within numerical noise.

## 7. Interpretation

Allen-Cahn is **neutral**. The PDE-reweighted objective changes the residual by
less than 1% in every checkpoint and leaves field and distribution metrics
unchanged. This is the expected null test: at `λ=0.01` the Allen-Cahn
counterfactual residual is already small, so reweighting the same term has
little to fix.

The result is scientifically useful: it shows that the Burgers improvement is
not a generic consequence of adding the same normalized PDE term, and that the
method does not degrade field fidelity where the PDE term has little signal.

## 8. Limitations

- `N=5` after training two new checkpoints; three alignment inits are nested,
  not independent seeds.
- The two new checkpoints use the frozen seed-7 recipe exactly; they are new
  independent training seeds but share the same pipeline.
- Fixed-budget sensitivity is available; the primary remains the
  validation-selected result.
