# R15 rewrite vs canonical TAI master: claim-by-claim comparison

**Date:** 2026-12-12  
**Canonical candidate:** `paper/r15_tai_submission/` at `ae9bc14` (10 pages, 31 references)  
**Rewrite:** `paper/paers vareations/PINN_fidelity_TAI_rewrite_source/` (9-page PDF, 31 references)  
**Verdict:** the rewrite is scientifically close and more readable, but it is not a drop-in replacement for the canonical master.

## 1. Objective parity

| Section | Rewrite words | Canonical words | Numeric tokens | Citation keys | Labels/refs |
| --- | ---: | ---: | --- | --- | --- |
| abstract | 189 | 209 | match | match | match |
| architecture_layers | 190 | 190 | match | match | match |
| conclusion | 104 | 209 | match | match | match |
| derivative | 131 | 162 | differ (stage labels) | match | match |
| discussion | 263 | 341 | differ (spelled counts) | match | match |
| distribution | 203 | 244 | differ (R13/R14 labels) | match | match |
| field_differential | 161 | 230 | match | match | match |
| formulation | 333 | 335 | match | match | match |
| impact | 118 | 122 | match | match | match |
| independent_replication | 405 | 447 | differ (spelled counts) | match | match |
| introduction | 479 | 718 | differ (spelled count) | match | match |
| limitations | 166 | 180 | differ (adds 0.05) | match | match |
| methodology | 555 | 546 | differ (R13/R14 labels) | match | match |
| pde_reweighting | 185 | 193 | differ (R11/R13 labels) | match | match |
| related_work | 392 | 498 | match | per-section grouping differs | table ref added |
| validation | 505 | 508 | differ (R12–R15 labels) | match | control table referenced twice |

**Global bibliography:** both have 31 keys, all 31 are cited, and there are no missing or unused keys. The per-section citation differences are regrouping, not lost references.

**Tables and figures:** byte-identical file sets and byte-identical contents for every table and figure.

**Numeric differences:** no headline result number changed. The differences are stage labels (`R11`, `R12`, `R13.5`, `R14`, `R15`), spelled-out counts where the canonical uses digits, and one added explanation that a unanimous two-sided sign test at six checkpoints falls below `0.05`.

## 2. Headline claim comparison

| Claim | Canonical | Rewrite | Verdict |
| --- | --- | --- | --- |
| Field agreement alone is insufficient; four dimensions are separate | Explicit in abstract, introduction, conclusion | Explicit in abstract and body; implicit in conclusion | Preserved in body; weaker in conclusion |
| Burgers: PDE reweighting passes both co-primary criteria | Median residual −11.45%, derivative error −7.79%, field −0.0003, 6/6, p=0.03125 | Same numbers in abstract and results | Preserved |
| Poisson: reproducible PDE improvement, field non-inferiority fails | Median residual −7.74%, field +0.0018, CI upper +0.0076, LOO +0.00136/−8.00% | Same numbers; uses “improve by 7.74%” alongside a negative CI | Numbers preserved; sign convention ambiguous |
| Allen–Cahn: practically neutral | Median residual −0.54%, CI [−0.91,−0.20], field ≈0, uxx −0.12% | Same numbers; uses “falls by 0.54%” alongside a negative CI | Numbers preserved; sign convention ambiguous |
| Derivative-aware objective is a field-fidelity counterexample | uxx −43.19%, PDE −21.18%, field +0.0047, D2 fails | Same numbers and D2 failure | Preserved |
| Checkpoint, not alignment initialization, is the inferential unit | Explicit | Explicit | Preserved |
| Three alignment starts are nested, not independent | Explicit | Explicit | Preserved |
| 96 locked test coordinates; sampled residual, not continuum norm | Explicit in methodology and results | Explicit in methodology | Preserved |
| 108/108 identity controls; R12 table is R12-scoped evidence | Explicit, with R12 label and artifact path | 108/108 and controls preserved; “initial validation checkpoint” replaces R12; artifact path omitted | Evidence preserved; provenance weaker |
| Historical MMD runs used a detached source path and are exploratory | Explicit | Explicit | Preserved |
| No universal superiority; effects are family-dependent | Explicit | Explicit | Preserved |
| Source/target interchange direction | Corrected: target component replaced by source component | Corrected: target component replaced by source component | Preserved |

## 3. Material differences

### Conclusion compression

The rewrite’s conclusion is 104 words versus 209 in the canonical. It keeps the family-level outcome and the derivative failure, but drops the explicit recommendation to report the four fidelity dimensions separately and the specific Burgers/Poisson/Allen numbers. The canonical conclusion carries the paper’s interpretive claim more completely.

### Provenance labels removed

The rewrite removes `R11`, `R12`, `R13.1`, `R13.5.1`, `R13.5.2`, `R14`, and `R15` stage labels. The science is unchanged, but a reader can no longer map a sentence directly to the named internal stage. In validation, “controls run at the initial validation checkpoint” replaces “the R12 validation controls,” and the artifact path is omitted. This is a real loss of traceability for the safety/identity evidence.

### Sign convention in Poisson and Allen–Cahn results

The rewrite says Poisson checkpoints “improve … by a median of 7.74%” and gives a negative confidence interval, and says the Allen–Cahn residual “falls … by a median of only 0.54%” with a negative interval. The magnitudes are correct, but the canonical’s signed “median change −7.74%” / “−0.54%” is less ambiguous. The rewrite should not be used without fixing this convention.

### Readability gains

The rewrite is shorter and often plainer. Its related-work grouping is more precise: gradient flow, problem configurations, collocation coverage, adaptive weighting and causality-aware training are separated. It also states the target/source replacement in plain language. These are useful editorial qualities, but they do not outweigh the provenance and conclusion losses for the submission master.

## 4. Recommendation

Keep `paper/r15_tai_submission/` at `ae9bc14` as the canonical submission candidate. Archive the 9-page rewrite as an alternative narrative and use it only as a source of plain-language phrasing after a targeted edit. Do not replace the canonical master wholesale.

If the rewrite is ever promoted, it must first:

1. restore the `R11`–`R15` provenance labels or an equivalent explicit artifact mapping;
2. use one signed-change convention throughout the results and abstract;
3. restore the R12-scoped control-table wording and artifact path;
4. restore the explicit four-dimension recommendation in the conclusion;
5. rerun the TAI checker, bibliography gate and full four-layer gate.

## 5. Hashes

| Item | SHA-256 |
| --- | --- |
| Canonical TAI PDF | `058caf5d9bbe393a8b5ad1b1152dc4cf8cbb239d9958c706745cb7cbc17bc43b` |
| Rewrite source tree | `c260c5bafa18f5bacbab35c0f5a93de6ec5a58906e62a0eb731acbca55e4fa05` |
| Rewrite PDF | `1515cad2aedffe9a4d2e0d26dc0bb505e07aa87a069f7efed8accc90b63750fe` |
