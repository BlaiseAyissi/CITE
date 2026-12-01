"""Paired comparisons of two models on the same questions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom, norm

from ..config import STATS


@dataclass
class BootstrapCI:
    diff: float
    low: float
    high: float
    confidence: float


def paired_bootstrap_avg_ci(a, b, closed, n_resamples: int = STATS.n_bootstrap, confidence: float = STATS.confidence,
                            seed: int = 0) -> BootstrapCI:
    """CI of the difference in Avg = (open + closed) / 2, resampling within open and within closed questions."""
    d = np.asarray(a, dtype=float).reshape(-1) - np.asarray(b, dtype=float).reshape(-1)
    k = np.asarray(closed, dtype=bool).reshape(-1)
    do, dc = d[~k], d[k]
    if not len(do) or not len(dc):
        raise ValueError("need both open and closed questions")
    rng = np.random.default_rng(seed)
    means = (do[rng.integers(0, len(do), size=(n_resamples, len(do)))].mean(1)
             + dc[rng.integers(0, len(dc), size=(n_resamples, len(dc)))].mean(1)) / 2
    tail = (1.0 - confidence) / 2
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return BootstrapCI(float((do.mean() + dc.mean()) / 2), float(low), float(high), confidence)


@dataclass
class NoninferiorityPower:
    se: float
    needed_estimate: float  # smallest estimate whose CI lower bound clears -margin
    p_pass_at_parity: float
    margin_at_half_power: float
    margin_at_power: float
    power: float
    n: int
    n_for_power: int  # questions needed to establish `margin` at parity with probability `power`


def noninferiority_power(low: float, high: float, margin: float, n: int, power: float = STATS.power,
                         confidence: float = STATS.confidence) -> NoninferiorityPower:
    if not high > low or margin <= 0 or n <= 0:
        raise ValueError("need high > low, margin > 0 and n > 0")
    z, zp = float(norm.ppf(1 - (1 - confidence) / 2)), float(norm.ppf(power))
    se = (high - low) / (2 * z)
    return NoninferiorityPower(se=se, needed_estimate=-margin + z * se,
                               p_pass_at_parity=float(norm.sf(z - margin / se)), margin_at_half_power=z * se,
                               margin_at_power=(z + zp) * se, power=power, n=int(n),
                               n_for_power=int(np.ceil(n * (se * (z + zp) / margin) ** 2)))


@dataclass
class McNemar:
    only_a: int  # questions only A got right
    only_b: int
    p_value: float  # exact two-sided


def mcnemar_exact(correct_a, correct_b) -> McNemar:
    a = np.asarray(correct_a, dtype=bool).reshape(-1)
    b = np.asarray(correct_b, dtype=bool).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("correct_a and correct_b must have the same length")
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = n01 + n10
    p = 1.0 if n == 0 else min(1.0, 2.0 * float(binom.cdf(min(n01, n10), n, 0.5)))
    return McNemar(n01, n10, p)
