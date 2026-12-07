"""Zero-dependency statistical distributions and empirical parameter fitting for FAIR."""

from __future__ import annotations

import math
import random
from typing import Sequence

from .models import LognormalParams, PertParams


def sample_pert(rng: random.Random, params: PertParams) -> float:
    """Draw a single sample from a Beta-PERT distribution (default shape lambda=4)."""
    params.validate("Beta-PERT")
    span = params.maximum - params.minimum
    if span == 0.0:
        return params.minimum

    lam = params.confidence
    alpha = 1.0 + lam * ((params.most_likely - params.minimum) / span)
    beta = 1.0 + lam * ((params.maximum - params.most_likely) / span)
    return params.minimum + rng.betavariate(alpha, beta) * span


def sample_lognormal(
    rng: random.Random, params: LognormalParams, *, max_cap: float | None = None
) -> float:
    """Draw a single sample from a Lognormal(mu, sigma) distribution."""
    params.validate("Lognormal")
    value = rng.lognormvariate(params.mu, params.sigma)
    if max_cap is not None and value > max_cap:
        return max_cap
    return value


def sample_poisson(rng: random.Random, lam: float) -> int:
    """Draw a non-negative integer count from Poisson(lam)."""
    if lam <= 0.0:
        return 0
    if lam < 30.0:
        # Exact Knuth algorithm
        threshold = math.exp(-lam)
        count = 0
        product = 1.0
        while True:
            count += 1
            product *= rng.random()
            if product <= threshold:
                return count - 1
    # Accurate normal approximation for large lambda
    approx = rng.gauss(lam, math.sqrt(lam))
    return max(0, int(round(approx)))


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile q in [0, 100] on a pre-sorted sequence."""
    if not sorted_values:
        return 0.0
    if q <= 0.0:
        return float(sorted_values[0])
    if q >= 100.0:
        return float(sorted_values[-1])

    idx = (q / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_values[lo])
    frac = idx - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def fit_lognormal(values: Sequence[float]) -> LognormalParams:
    """Maximum-likelihood fit of Lognormal(mu, sigma) to strictly positive observations."""
    positive = [float(v) for v in values if float(v) > 0.0]
    if not positive:
        raise ValueError("Cannot fit Lognormal distribution without positive values.")
    logs = [math.log(v) for v in positive]
    n = len(logs)
    mu = sum(logs) / n
    if n == 1:
        return LognormalParams(mu=round(mu, 4), sigma=0.0)
    variance = sum((x - mu) ** 2 for x in logs) / (n - 1)
    sigma = math.sqrt(max(variance, 0.0))
    return LognormalParams(mu=round(mu, 4), sigma=round(sigma, 4))


def fit_pert_from_percentiles(values: Sequence[float]) -> tuple[PertParams, float, float, float]:
    """Derive robust Beta-PERT (P10, P50, P90) parameters from historical observations.

    Returns:
        (PertParams(p10, p50, p90), p10, p50, p90)
    """
    cleaned = sorted(float(v) for v in values if float(v) >= 0.0)
    if not cleaned:
        raise ValueError("Cannot fit PERT parameters from an empty dataset.")
    p10 = round(percentile(cleaned, 10.0), 2)
    p50 = round(percentile(cleaned, 50.0), 2)
    p90 = round(percentile(cleaned, 90.0), 2)
    return PertParams(minimum=p10, most_likely=p50, maximum=max(p90, p50)), p10, p50, p90


def build_exceedance_curve(
    sorted_losses: Sequence[float], *, num_points: int = 40
) -> list[dict[str, float]]:
    """Construct Loss Exceedance Curve (LEC) points: P(Annual Loss >= x) vs x."""
    n = len(sorted_losses)
    if n == 0:
        return []

    # Use quantile grid across positive losses plus 0 and P99.5 for smooth heavy tails
    max_loss = sorted_losses[-1]
    if max_loss <= 0.0:
        return [{"loss_usd": 0.0, "exceedance_prob": 0.0}]

    # Quantile-spaced thresholds capture both the body and heavy tail cleanly
    quantiles = [i * (99.5 / max(num_points - 1, 1)) for i in range(num_points)]
    thresholds = sorted({0.0} | {round(percentile(sorted_losses, q), 2) for q in quantiles})

    points: list[dict[str, float]] = []
    # Two-pointer scan in O(N + M)
    idx = 0
    for thresh in thresholds:
        while idx < n and sorted_losses[idx] < thresh:
            idx += 1
        exceed_prob = (n - idx) / n if thresh > 0 else sum(1 for v in sorted_losses if v > 0) / n
        points.append({"loss_usd": round(thresh, 2), "exceedance_prob": round(exceed_prob, 4)})
    return points


def build_histogram(
    sorted_losses: Sequence[float], *, num_bins: int = 24, cap_percentile: float = 98.0
) -> list[dict[str, float]]:
    """Build histogram bins of Annualized Loss Exposure (capped at P98 for executive readability)."""
    n = len(sorted_losses)
    if n == 0:
        return []

    upper = percentile(sorted_losses, cap_percentile)
    if upper <= 0.0:
        upper = max(sorted_losses[-1], 1.0)

    bin_width = upper / num_bins
    counts = [0] * num_bins
    for val in sorted_losses:
        if val >= upper:
            counts[-1] += 1
        else:
            b = min(int(val / bin_width), num_bins - 1)
            counts[max(b, 0)] += 1

    bins: list[dict[str, float]] = []
    for i, cnt in enumerate(counts):
        bins.append(
            {
                "bin_start": round(i * bin_width, 2),
                "bin_end": round((i + 1) * bin_width, 2),
                "count": cnt,
                "pct": round((cnt / n) * 100.0, 2),
            }
        )
    return bins
