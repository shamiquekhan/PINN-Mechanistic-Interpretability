# Supplementary material (R15.6)

Contents: per-checkpoint cross-PDE results, per-checkpoint derivative results,
per-layer and architecture outcomes, distribution diagnostics, fixed-budget
results, checkpoint-quality records, the H2 margin-transfer grid, the exact
17-value/4-test/12-pair parameter construction, and the anonymized artifact
inventory. Every table is generated from committed artifacts. The manuscript's
per-run records and claim-to-artifact mappings are included in the anonymized
package that accompanies the submission.

`DISTRIBUTION_METHODS.md` transcribes the implemented distributional
diagnostics: the activation split, the covariance shrinkage and its constants,
the pseudo-inverse Mahalanobis form, the natural-to-natural baseline, the
standardised nearest-neighbour metric, the conditional source/target distances,
and how the three nested initializations are averaged into one value per
checkpoint before the six-checkpoint median. It documents the code as written
and introduces no new result.
