"""R15.5.1 -- Poisson field-fidelity sample-size (power) update.

This module answers the question R15.5.1 asks: given the frozen N=6 Poisson
checkpoint-level results, how many checkpoints would a larger cohort need in
order to meet the pre-registered H2 field non-inferiority gate at 80% power,
and is such an expansion feasible?

The design decisions encoded here are deliberate and are themselves part of
the result:

* The inferential unit is the **checkpoint**.  The three alignment
  initializations are repeated measurements nested inside a checkpoint and are
  averaged before inference.  They are never promoted to independent samples.
  ``n_checkpoints`` counts checkpoints, not ``checkpoints x inits``.
* Two hypotheses are analysed **separately** because they fail for different
  reasons.  H1 (PDE residual) fails on effect magnitude; H2 (field fidelity)
  fails on interval width only.
* Power is computed against the *non-inferiority* margin, not against zero.
  The ``required_n_field_noninf`` value in the older ``power_update_n6.json``
  is the number of checkpoints needed to detect a non-zero field change; it is
  not a non-inferiority sample size.  Relabelling that number as a
  non-inferiority requirement would overstate or understate the true
  requirement depending on the margin, so it is recomputed here.

No training, no alignment optimisation and no writes under ``runs/`` happen in
this module.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Sequence

import numpy as np
from scipy.stats import chi2, norm

# Pre-registered gate constants (docs/r14_protocol.md section 5).
DELTA_U = 0.0030        # point-estimate field margin
DELTA_U_CI = 0.0060     # gross-harm CI guard
SENSITIVITY_MARGINS = (0.0015, 0.0030, 0.0060)
H1_REL = -0.10          # H1 PDE improvement threshold
ALPHA = 0.05
POWER = 0.80


def variance_components(
    per_checkpoint: Sequence[Sequence[float]],
) -> Dict[str, float]:
    """Decompose field-delta variance into init and checkpoint components.

    ``per_checkpoint`` holds, for each checkpoint, the field deltas of its
    alignment initializations.  The checkpoint effect is the mean over inits.

    Returns the within-checkpoint (init) SD, the between-checkpoint (true
    seed) SD, the SD of the checkpoint mean and the total single-init SD.

    The between-checkpoint variance is a corrected estimate: the observed
    variance of checkpoint means contains ``sigma_w^2 / K`` of measurement
    noise, so that term is removed.  It is floored at zero because with six
    checkpoints the corrected estimate is itself noisy.

    Which SD to use downstream matters.  A future cohort is measured the same
    way the current one was -- each checkpoint as the mean of K inits -- so the
    sampling SD of that statistic is ``checkpoint_mean_sd``
    (``sqrt(sigma_b^2 + sigma_w^2/K)``), not the init-corrected
    ``between_checkpoint_sd``.  The latter is the asymptotic floor reached
    only with effectively infinite inits, and using it would understate the
    required cohort by ~2% here.  Power calculations therefore use
    ``checkpoint_mean_sd``; the decomposition is reported to show that adding
    inits would not materially help (see ``init_averaging_gain``).
    """
    per = [np.asarray(x, dtype=float) for x in per_checkpoint if len(x) > 0]
    if len(per) < 2:
        raise ValueError("need at least two checkpoints")
    k = np.array([len(x) for x in per], dtype=float)
    if np.any(k < 2):
        raise ValueError("every checkpoint needs at least two initializations")

    within_vars = [float(np.var(x, ddof=1)) for x in per]
    sigma_w2 = float(np.mean(within_vars))
    means = np.array([float(np.mean(x)) for x in per], dtype=float)
    var_means = float(np.var(means, ddof=1))
    # means themselves have variance sigma_w^2 / k; remove the mean noise.
    mean_k = float(np.mean(k))
    sigma_b2 = max(var_means - sigma_w2 / mean_k, 0.0)
    return {
        "n_checkpoints": int(len(per)),
        "n_inits_per_checkpoint": mean_k,
        "within_init_sd": float(np.sqrt(sigma_w2)),
        "between_checkpoint_sd": float(np.sqrt(sigma_b2)),
        "checkpoint_mean_sd": float(np.sqrt(var_means)),
        "single_init_sd": float(np.sqrt(sigma_b2 + sigma_w2)),
        "var_means": var_means,
        "sigma_w2": sigma_w2,
        "sigma_b2": sigma_b2,
    }


def required_n_noninf(mu: float, sd: float, margin: float,
                      alpha: float = ALPHA, power: float = POWER) -> Dict[str, Any]:
    """Checkpoints needed to demonstrate non-inferiority at ``margin``.

    One-sided test of ``H0: delta >= margin`` against ``H1: delta < margin``.
    ``mu`` is the assumed true checkpoint-level field delta and ``sd`` the
    between-checkpoint SD.  Returns ``feasible=False`` when the assumed true
    effect already meets or exceeds the margin, in which case no sample size
    can rescue the claim.
    """
    if sd <= 0:
        raise ValueError("sd must be positive")
    if margin <= mu:
        return {"margin": margin, "assumed_mu": mu, "required_n": None,
                "feasible": False,
                "reason": "assumed true effect already >= margin; power -> 0"}
    z = norm.ppf(1 - alpha) + norm.ppf(power)
    n = (z * sd / (margin - mu)) ** 2
    return {"margin": margin, "assumed_mu": mu,
            "required_n": int(np.ceil(n)), "feasible": True,
            "z_sum": float(z)}


def required_n_detect(mu: float, sd: float,
                      alpha: float = ALPHA, power: float = POWER) -> int | None:
    """Checkpoints needed to detect ``mu`` against zero (two-sided).

    This reproduces the historical ``required_n_field_noninf`` arithmetic and
    exists only to document that the old label was a detect-vs-zero count, not
    a non-inferiority count.  It must be fed the same SD the original used
    (the checkpoint-mean SD) to reproduce the stored value.
    """
    if mu == 0 or sd <= 0:
        return None
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil((z * sd / abs(mu)) ** 2))


def init_averaging_gain(components: Dict[str, float],
                        extra_inits: int = 17) -> Dict[str, float]:
    """Show how little extra init averaging would shrink the sampling SD.

    Adding inits reduces only the ``sigma_w^2 / K`` measurement-noise term.
    With the observed components the between-checkpoint variance dominates, so
    the asymptotic gain is small.  This quantifies why the expansion must add
    checkpoints, not initializations.
    """
    sb2 = components["sigma_b2"]
    sw2 = components["sigma_w2"]
    k0 = components["n_inits_per_checkpoint"]
    k1 = k0 + extra_inits
    sd0 = float(np.sqrt(sb2 + sw2 / k0))
    sd1 = float(np.sqrt(sb2 + sw2 / k1))
    return {
        "current_inits_per_checkpoint": float(k0),
        "hypothetical_inits_per_checkpoint": float(k1),
        "current_checkpoint_mean_sd": sd0,
        "hypothetical_checkpoint_mean_sd": sd1,
        "relative_sd_reduction": float(1.0 - sd1 / sd0)
        if sd0 > 0 else 0.0,
        "between_checkpoint_variance_share": float(sb2 / (sb2 + sw2 / k0))
        if (sb2 + sw2 / k0) > 0 else 0.0,
    }


def attrition_adjusted_n(required_n: int, acceptance_rate: float) -> Dict[str, Any]:
    """Inflate a required checkpoint count for expected training attrition.

    ``acceptance_rate`` is the fraction of trained checkpoints that pass the
    pre-registered quality gate.  ``planned_n`` is how many must be trained so
    that ``required_n`` are expected to be admitted.
    """
    if not 0.0 < acceptance_rate <= 1.0:
        raise ValueError("acceptance_rate must be in (0, 1]")
    planned = int(np.ceil(required_n / acceptance_rate))
    return {"required_admitted_n": int(required_n),
            "acceptance_rate": float(acceptance_rate),
            "planned_training_n": planned,
            "expected_attrition": planned - int(required_n)}


def h1_is_power_limit(observed_median: float, threshold: float = H1_REL,
                      sd: float | None = None, n_checkpoints: int | None = None,
                      alpha: float = ALPHA, power: float = POWER) -> Dict[str, Any]:
    """Decide whether H1 failure is a power problem or an effect-size problem.

    H1 needs the median PDE change at or below ``threshold``.  If the observed
    median is on the wrong side of the threshold, increasing ``n`` converges
    the sample median toward the true effect, which is also on the wrong side;
    more checkpoints therefore cannot pass the gate.  Only a true effect that
    already lies beyond the threshold is fixable by sampling.

    When the observed median is beyond the threshold, report the ``n`` that
    would be needed to *detect* it with the usual two-sided power calculation,
    as context for how far the cohort is from resolving H1.
    """
    resolvable = observed_median <= threshold
    out: Dict[str, Any] = {
        "observed_median": float(observed_median),
        "threshold": float(threshold),
        "on_correct_side": bool(resolvable),
        "reason": ("effect already beyond threshold; larger n tightens the "
                   "estimate but does not change its sign relative to the gate"
                   if resolvable else
                   "median is on the wrong side of the gate; larger n "
                   "converges to the true effect and cannot cross the "
                   "threshold unless the true effect is beyond it"),
    }
    if not resolvable and sd is not None:
        z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
        out["shortfall_abs"] = float(abs(threshold - observed_median))
        # This is NOT a route to passing H1.  It is the n that would let the
        # interval distinguish the observed effect from the threshold with
        # 80% power -- i.e. resolve the disagreement, in either direction.
        out["n_to_distinguish_from_threshold"] = (
            int(np.ceil((z * sd / out["shortfall_abs"]) ** 2))
            if out["shortfall_abs"] > 0 else 0)
        out["passing_h1_requires"] = (
            "a true effect at or beyond the threshold; more checkpoints only "
            "make the observed median a more precise estimate of the same "
            "wrong-side value")
        out.pop("n_to_move_within_gate", None)
    return out


def power_curve(mu: float, sd: float, margins: Iterable[float] = SENSITIVITY_MARGINS,
                n_grid: Sequence[int] = (6, 8, 10, 12, 16, 20, 24, 30, 40, 60, 80, 120),
                alpha: float = ALPHA) -> Dict[str, Dict[str, float]]:
    """Approximate power at each candidate ``n`` for each margin.

    Uses the normal approximation to the sampling distribution of the
    checkpoint-mean delta, ``SE = sd / sqrt(n)``.  Power is the probability
    that the one-sided test statistic clears the margin.
    """
    if sd <= 0:
        raise ValueError("sd must be positive")
    out: Dict[str, Dict[str, float]] = {}
    for margin in margins:
        row: Dict[str, float] = {}
        z_alpha = norm.ppf(1 - alpha)
        for n in n_grid:
            se = sd / np.sqrt(n)
            if se <= 0:
                row[str(n)] = 0.0
                continue
            # P(reject) = P( (mu_hat - margin)/SE < -z_alpha )
            power_n = norm.cdf((margin - mu) / se - z_alpha)
            row[str(n)] = float(power_n)
        out[f"{margin:g}"] = row
    return out


def minimum_n_for_power(mu: float, sd: float, margin: float,
                        target: float = POWER, alpha: float = ALPHA,
                        n_max: int = 5000) -> int | None:
    """Smallest ``n`` whose approximate power reaches ``target``."""
    if margin <= mu:
        return None
    z_alpha = norm.ppf(1 - alpha)
    z_power = norm.ppf(target)
    n = ((z_alpha + z_power) * sd / (margin - mu)) ** 2
    n = int(np.ceil(n))
    return n if n <= n_max else None


def sd_confidence_interval(sd: float, n: int, level: float = 0.90) -> Dict[str, float]:
    """Chi-square interval for an SD estimated from ``n`` checkpoints.

    ``n`` is the number of independent checkpoints, not inits.  The required
    cohort scales with ``sd^2``, so this interval translates directly into a
    wide range of plausible sample sizes.  Reporting the point estimate alone
    would overstate precision.
    """
    if n < 2:
        raise ValueError("need at least two checkpoints")
    df = n - 1
    lo = float(np.sqrt(df * sd ** 2 / chi2.ppf(1 - (1 - level) / 2, df)))
    hi = float(np.sqrt(df * sd ** 2 / chi2.ppf((1 - level) / 2, df)))
    return {"sd": float(sd), "n": int(n), "df": int(df),
            "level": float(level), "sd_lower": lo, "sd_upper": hi}


def required_n_range(mu: float, sd: float, margin: float,
                     n_for_sd_ci: int, target: float = POWER,
                     alpha: float = ALPHA) -> Dict[str, Any]:
    """Required n at the SD point estimate and across its confidence interval."""
    ci = sd_confidence_interval(sd, n_for_sd_ci)
    point = minimum_n_for_power(mu, sd, margin, target=target, alpha=alpha)
    at_lo = minimum_n_for_power(mu, ci["sd_lower"], margin, target=target,
                                alpha=alpha)
    at_hi = minimum_n_for_power(mu, ci["sd_upper"], margin, target=target,
                                alpha=alpha)
    return {"margin": float(margin), "assumed_mu": float(mu),
            "point": point, "sd_low_n": at_lo, "sd_high_n": at_hi,
            "sd_ci": ci}
