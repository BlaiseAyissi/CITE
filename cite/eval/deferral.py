"""Deferral with a guaranteed error rate (Learn-then-Test, Angelopoulos et al.).

For thresholds tau_1 > tau_2 > ... fixed before the calibration data are seen, fixed-sequence testing rejects
"selective error at tau_j exceeds alpha" while p_j = P[Bin(n_j, alpha) <= errors_j] <= delta, and keeps the most
lenient rejected threshold. The selective error on exchangeable new questions is then at most alpha with
probability at least 1 - delta. The grid must come from a split other than calibration.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import beta, binom

from ..config import DEFERRAL, STATS


def _check(scores, correct):
    s = np.asarray(scores, dtype=float).reshape(-1)
    ok = np.asarray(correct, dtype=bool).reshape(-1)
    if s.shape != ok.shape:
        raise ValueError(f"{s.size} scores but {ok.size} correctness labels")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")
    return s, ok


def threshold_grid(reference_scores, n_calibration: int, n_thresholds: int = DEFERRAL.n_thresholds,
                   min_expected_answered: int = DEFERRAL.min_expected_answered) -> np.ndarray:
    ref = np.asarray(reference_scores, dtype=float).reshape(-1)
    c_min = min(1.0, min_expected_answered / n_calibration)
    thr = np.quantile(ref, 1.0 - np.linspace(c_min, 1.0, n_thresholds))
    return np.append(np.unique(thr)[::-1], -np.inf)


@dataclass
class LTTResult:
    threshold: float  # answer when score >= threshold; +inf defers everything
    alpha: float
    delta: float
    thresholds: np.ndarray
    p_values: np.ndarray
    answered: np.ndarray
    errors: np.ndarray
    n_rejected: int
    n_calibration: int

    @property
    def calibration_coverage(self) -> float:
        return float(self.answered[self.n_rejected - 1] / self.n_calibration) if self.n_rejected else 0.0

    @property
    def calibration_selective_error(self) -> float:
        if not self.n_rejected:
            return float("nan")
        i = self.n_rejected - 1
        return float(self.errors[i] / self.answered[i]) if self.answered[i] else float("nan")


def _check_grid(thresholds, alpha: float, delta: float) -> np.ndarray:
    thr = np.asarray(thresholds, dtype=float).reshape(-1)
    if thr.size == 0:
        raise ValueError("thresholds is empty")
    if np.any(np.diff(thr) >= 0):
        raise ValueError("thresholds must be strictly decreasing (strictest first)")
    if not (0 < alpha < 1 and 0 < delta < 1):
        raise ValueError("alpha and delta must be in (0, 1)")
    return thr


def _fixed_sequence(thr, answered, errors, n_calibration: int, alpha: float, delta: float) -> LTTResult:
    p = binom.cdf(errors, answered, alpha)
    failed = np.flatnonzero(p > delta)
    m = int(failed[0]) if failed.size else thr.size
    return LTTResult(threshold=float(thr[m - 1]) if m else float("inf"), alpha=alpha, delta=delta, thresholds=thr,
                     p_values=p, answered=answered, errors=errors, n_rejected=m, n_calibration=n_calibration)


def selective_counts(scores, correct, thresholds) -> tuple:
    s, ok = _check(scores, correct)
    order = np.argsort(-s, kind="stable")
    cum_err = np.concatenate([[0], np.cumsum(~ok[order])])
    answered = np.searchsorted(-s[order], -np.asarray(thresholds, dtype=float), side="right")
    return answered, cum_err[answered]


def learn_then_test(scores, correct, thresholds, alpha: float = DEFERRAL.alpha,
                    delta: float = DEFERRAL.delta) -> LTTResult:
    """Choose the deferral threshold on calibration data."""
    thr = _check_grid(thresholds, alpha, delta)
    answered, errors = selective_counts(scores, correct, thr)
    return _fixed_sequence(thr, answered, errors, len(np.asarray(correct).reshape(-1)), alpha, delta)


def _check_rounds(probs, correct):
    p = np.asarray(probs, dtype=float)
    ok = np.asarray(correct, dtype=bool)
    if p.ndim != 2 or p.shape != ok.shape:
        raise ValueError(f"probs {p.shape} and correct {ok.shape} must both be [questions, rounds]")
    if not np.all(np.isfinite(p)):
        raise ValueError("probs must be finite")
    return p, ok


def stop_rounds(probs, threshold: float) -> np.ndarray:
    hit = np.asarray(probs, dtype=float) >= threshold
    return np.where(hit.any(1), np.argmax(hit, axis=1), -1)


def adaptive_counts(probs, correct, thresholds) -> tuple:
    p, ok = _check_rounds(probs, correct)
    rows = np.arange(p.shape[0])
    answered, errors = [], []
    for thr in np.asarray(thresholds, dtype=float).reshape(-1):
        r = stop_rounds(p, thr)
        a = r >= 0
        answered.append(int(a.sum()))
        errors.append(int((a & ~ok[rows, np.maximum(r, 0)]).sum()))
    return np.array(answered), np.array(errors)


def learn_then_test_adaptive(probs, correct, thresholds, alpha: float = DEFERRAL.alpha,
                             delta: float = DEFERRAL.delta) -> LTTResult:
    thr = _check_grid(thresholds, alpha, delta)
    p, _ = _check_rounds(probs, correct)
    answered, errors = adaptive_counts(probs, correct, thr)
    return _fixed_sequence(thr, answered, errors, p.shape[0], alpha, delta)


@dataclass
class GuaranteeTest:
    errors: int
    answered: int
    alpha: float
    selective_error: float
    p_breach: float  # P(Bin(answered, alpha) >= errors)
    breach: bool
    level: float
    interval: tuple  # Clopper-Pearson
    confidence: float


def guarantee_test(errors: int, answered: int, alpha: float = DEFERRAL.alpha, level: float = DEFERRAL.breach_level,
                   confidence: float = STATS.confidence) -> GuaranteeTest:
    e, n = int(errors), int(answered)
    if not 0 <= e <= n:
        raise ValueError("need 0 <= errors <= answered")
    tail = (1 - confidence) / 2
    p = float(binom.sf(e - 1, n, alpha)) if n else 1.0
    lo = float(beta.ppf(tail, e, n - e + 1)) if e > 0 else 0.0
    hi = float(beta.ppf(1 - tail, e + 1, n - e)) if e < n else 1.0
    return GuaranteeTest(errors=e, answered=n, alpha=alpha, selective_error=e / n if n else float("nan"), p_breach=p,
                         breach=bool(p < level), level=level,
                         interval=(lo, hi) if n else (float("nan"), float("nan")), confidence=confidence)


@dataclass
class Selective:
    coverage: float
    selective_error: float
    answered: int
    total: int


def selective_metrics(scores, correct, threshold: float) -> Selective:
    s, ok = _check(scores, correct)
    ans = s >= threshold
    n = int(ans.sum())
    err = float((~ok[ans]).sum() / n) if n else float("nan")
    return Selective(coverage=n / len(s) if len(s) else float("nan"), selective_error=err, answered=n, total=len(s))


@dataclass
class RiskCoverage:
    thresholds: np.ndarray
    coverage: np.ndarray
    selective_error: np.ndarray


def risk_coverage_curve(scores, correct) -> RiskCoverage:
    s, ok = _check(scores, correct)
    order = np.argsort(-s, kind="stable")
    s_desc = s[order]
    cum_err = np.concatenate([[0], np.cumsum(~ok[order])])
    last = np.flatnonzero(np.r_[s_desc[1:] != s_desc[:-1], True])
    answered = last + 1
    return RiskCoverage(s_desc[last], answered / len(s), cum_err[answered] / answered)


def aurc(scores, correct) -> float:
    rc = risk_coverage_curve(scores, correct)
    return float(np.sum(np.diff(np.r_[0.0, rc.coverage]) * rc.selective_error))


def coverage_at_error(scores, correct, max_error: float = DEFERRAL.alpha) -> float:
    rc = risk_coverage_curve(scores, correct)
    ok = rc.selective_error <= max_error
    return float(rc.coverage[ok].max()) if ok.any() else 0.0


def expected_calibration_error(probs, correct, n_bins: int = DEFERRAL.ece_bins) -> float:
    p = np.clip(np.asarray(probs, dtype=float).reshape(-1), 0.0, 1.0)
    ok = np.asarray(correct, dtype=float).reshape(-1)
    b = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    conf = np.bincount(b, weights=p, minlength=n_bins)
    acc = np.bincount(b, weights=ok, minlength=n_bins)
    return float(np.abs(acc - conf).sum() / len(p))
