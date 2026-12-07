# R13.2 distributional-fidelity plan

R12 used a global training-split reference and a grouped classifier. R13
calibrates the comparison.

## Calibration

1. Natural-to-natural baseline: split held-out natural activations into two
   independent halves; measure Mahalanobis and nearest-neighbour distances
   between them using the same estimator.
2. Intervention-to-natural: measure DAS activations against the same natural
   reference bank.
3. Conditional comparison: for matched-coordinate pairs, compare the
   intervened state with natural states at the source parameter, not only the
   global mixture.
4. Report the selected subspace and the complementary subspace separately.
5. Classifier: check label orientation, class balance, grouped splits, chance
   baseline, and confidence intervals. Do not treat a near-chance AUC as
   proof of on-manifold fidelity.

## Primary distributional result

The difference between natural-to-natural variation and
intervention-to-natural variation, with checkpoint-level uncertainty. A shift
is called meaningful only when it exceeds the natural-to-natural baseline.
