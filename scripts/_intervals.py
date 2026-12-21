"""Binomial interval estimators shared by the calibration scripts.

Kept apart from any one script because the floor calibration and the sliding
year screen must report intervals the same way for their numbers to be read
side by side, and because a copy in each would drift.

No SciPy dependency: the normal quantile uses Acklam's inverse-normal
approximation, accurate to ~1e-9 over the coverages these scripts are given.
"""

from __future__ import annotations

import math



def normal_quantile(coverage: float) -> float:
    """Return the two-sided normal quantile for a coverage level.

    Parameters
    ----------
    coverage : float
        Interval coverage, e.g. ``0.95``.

    Returns
    -------
    float
        The ``z`` such that a standard normal lies within ``+/-z`` with the
        given probability.
    """
    # Acklam's inverse-normal approximation, accurate to ~1e-9 over the range
    # of coverages this script is ever given; avoids a SciPy dependency.
    p = (1.0 + coverage) / 2.0
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    low, high = 0.02425, 1 - 0.02425
    if p < low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    if p > high:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1
    )


def wilson_interval(hits: int, total: int, z: float) -> tuple[float, float]:
    """Wilson score interval for a proportion, as percentages.

    Chosen over the Wald interval because several strata sit near 0% on
    33-111 genomes, where Wald gives intervals that cross zero or collapse to
    a point.

    Parameters
    ----------
    hits : int
        Successes.
    total : int
        Trials.
    z : float
        Two-sided normal quantile.

    Returns
    -------
    tuple[float, float]
        Lower and upper bound, in percent. ``(nan, nan)`` if ``total`` is 0.
    """
    if total == 0:
        return (float("nan"), float("nan"))
    phat = hits / total
    denom = 1.0 + z * z / total
    centre = (phat + z * z / (2 * total)) / denom
    halfwidth = (
        z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denom
    )
    return (100 * max(0.0, centre - halfwidth), 100 * min(1.0, centre + halfwidth))


def newcombe_interval(
    hits_a: int, total_a: int, hits_b: int, total_b: int, z: float
) -> tuple[float, float]:
    """Newcombe hybrid-score interval for a difference of proportions.

    Parameters
    ----------
    hits_a, total_a : int
        Successes and trials in the first group (here: post-split).
    hits_b, total_b : int
        Successes and trials in the second group (here: the floor).
    z : float
        Two-sided normal quantile.

    Returns
    -------
    tuple[float, float]
        Lower and upper bound on ``a - b``, in percentage points.
    """
    if total_a == 0 or total_b == 0:
        return (float("nan"), float("nan"))
    a_lo, a_hi = (v / 100 for v in wilson_interval(hits_a, total_a, z))
    b_lo, b_hi = (v / 100 for v in wilson_interval(hits_b, total_b, z))
    pa, pb = hits_a / total_a, hits_b / total_b
    lower = (pa - pb) - z * math.sqrt(
        a_lo * (1 - a_lo) / total_a + b_hi * (1 - b_hi) / total_b
    )
    upper = (pa - pb) + z * math.sqrt(
        a_hi * (1 - a_hi) / total_a + b_lo * (1 - b_lo) / total_b
    )
    return (100 * max(-1.0, lower), 100 * min(1.0, upper))
