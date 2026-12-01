import numpy as np
import pytest
from scipy.stats import binom

from cite.eval.deferral import (
    aurc,
    coverage_at_error,
    expected_calibration_error,
    learn_then_test,
    risk_coverage_curve,
    selective_counts,
    selective_metrics,
    threshold_grid,
)


def test_selective_counts_match_brute_force_with_ties():
    r = np.random.default_rng(0)
    s = np.round(r.random(300), 1)  # many ties
    ok = r.random(300) < 0.8
    thr = np.array([0.95, 0.7, 0.5, 0.5001, 0.0, -np.inf])
    n, e = selective_counts(s, ok, thr)
    for j, t in enumerate(thr):
        assert n[j] == np.sum(s >= t)
        assert e[j] == np.sum((s >= t) & ~ok)


def test_threshold_grid_is_strictly_decreasing():
    g = threshold_grid(np.random.default_rng(1).random(1000), n_calibration=500)
    assert np.all(np.diff(g) < 0) and g[-1] == -np.inf
    assert g[0] == pytest.approx(np.quantile(np.random.default_rng(1).random(1000), 0.9), abs=0.01)


def test_binomial_p_value():
    res = learn_then_test(np.r_[np.ones(99), 0.0], np.r_[np.ones(99, bool), False], [0.5], 0.05, 0.1)
    assert res.p_values[0] == pytest.approx(binom.cdf(0, 99, 0.05))
    res = learn_then_test(np.ones(100), np.r_[np.ones(99, bool), False], [0.5], 0.05, 0.1)
    assert res.p_values[0] == pytest.approx(0.0371, abs=1e-4)  # P[Bin(100, .05) <= 1]


def test_ltt_extremes():
    s = np.linspace(0, 1, 500)
    grid = np.linspace(0.9, 0.0, 10)
    all_right = learn_then_test(s, np.ones(500, bool), grid)
    assert all_right.n_rejected == 10 and all_right.threshold == 0.0
    assert all_right.calibration_coverage == 1.0 and all_right.calibration_selective_error == 0.0
    all_wrong = learn_then_test(s, np.zeros(500, bool), grid)
    assert all_wrong.threshold == np.inf and all_wrong.calibration_coverage == 0.0
    with pytest.raises(ValueError):
        learn_then_test(s, np.ones(500, bool), [0.1, 0.5])


def test_ltt_guarantee_holds_in_simulation():
    """v ~ U(0,1), P(wrong | v) = 0.6 (1 - v)^2  =>  selective error R(tau) = 0.2 (1 - tau)^2.
    R(tau) <= 0.05 exactly when tau >= 0.5. The chosen threshold may fall below 0.5 in at most
    delta = 10% of calibration draws."""
    r = np.random.default_rng(123)
    alpha, delta, n_cal, trials = 0.05, 0.10, 1000, 400
    grid = threshold_grid(r.random(5000), n_cal, n_thresholds=200, min_expected_answered=100)
    violations, chosen = 0, []
    for _ in range(trials):
        v = r.random(n_cal)
        wrong = r.random(n_cal) < 0.6 * (1 - v) ** 2
        res = learn_then_test(v, ~wrong, grid, alpha, delta)
        true_risk = 0.2 * (1 - res.threshold) ** 2 if np.isfinite(res.threshold) else 0.0
        violations += true_risk > alpha
        chosen.append(res.threshold)
    assert violations / trials <= delta + 0.03
    assert np.median(chosen) < 0.7  # and it still answers a useful share


def test_risk_coverage_curve_and_aurc():
    s = np.array([0.9, 0.8, 0.8, 0.3])
    ok = np.array([True, True, False, False])
    rc = risk_coverage_curve(s, ok)
    assert rc.thresholds.tolist() == [0.9, 0.8, 0.3]  # the tie at 0.8 enters together
    assert rc.coverage.tolist() == [0.25, 0.75, 1.0]
    assert rc.selective_error.tolist() == pytest.approx([0.0, 1 / 3, 0.5])
    assert aurc(s, ok) == pytest.approx(0.25 * 0 + 0.5 * (1 / 3) + 0.25 * 0.5)
    assert coverage_at_error(s, ok, 0.05) == 0.25
    assert coverage_at_error(s, ok, 0.5) == 1.0
    perfect = aurc([4, 3, 2, 1], [True, True, False, False])
    assert perfect == pytest.approx((0 + 0 + 1 / 3 + 1 / 2) / 4)


def test_selective_metrics():
    m = selective_metrics([0.9, 0.6, 0.2], [True, False, False], 0.5)
    assert (m.coverage, m.selective_error, m.answered) == (pytest.approx(2 / 3), 0.5, 2)
    assert np.isnan(selective_metrics([0.1], [True], 0.5).selective_error)


def test_calibration_errors():
    assert expected_calibration_error([0.75] * 4, [1, 1, 1, 0]) == pytest.approx(0.0)
    assert expected_calibration_error([0.95] * 4, [1, 0, 1, 0]) == pytest.approx(0.45)


def test_adaptive_stopping_matches_brute_force_and_reduces_to_one_round():
    from cite.eval.deferral import adaptive_counts, learn_then_test_adaptive, stop_rounds

    r = np.random.default_rng(7)
    p = r.random((300, 4))
    ok = r.random((300, 4)) < 0.8
    thr = np.array([0.95, 0.8, 0.5, 0.2, -np.inf])
    answered, errors = adaptive_counts(p, ok, thr)
    for j, t in enumerate(thr):
        a = e = 0
        for i in range(300):
            hits = [k for k in range(4) if p[i, k] >= t]
            if hits:
                a += 1
                e += not ok[i, hits[0]]
        assert answered[j] == a and errors[j] == e
    assert stop_rounds(np.array([[0.1, 0.9, 0.95]]), 0.9).tolist() == [1]
    assert stop_rounds(np.array([[0.1, 0.2]]), 0.9).tolist() == [-1]
    # one round: identical to the ordinary procedure
    one = learn_then_test_adaptive(p[:, :1], ok[:, :1], thr)
    ref = learn_then_test(p[:, 0], ok[:, 0], thr)
    assert one.threshold == ref.threshold and np.array_equal(one.answered, ref.answered)


def test_adaptive_ltt_guarantee_holds_in_simulation():
    from cite.eval.deferral import adaptive_counts, learn_then_test_adaptive

    r = np.random.default_rng(11)

    def sample(n):
        q = r.random(n)  # question ease
        p = np.clip(q[:, None] + 0.1 * np.arange(4)[None] + 0.05 * r.normal(size=(n, 4)), 0, 1)
        ok = r.random((n, 4)) < p  # the reported probability is calibrated
        return p, ok

    grid = np.append(np.linspace(0.99, 0.5, 30), -np.inf)
    bad = 0
    for _ in range(200):
        pc, okc = sample(500)
        res = learn_then_test_adaptive(pc, okc, grid, alpha=0.1, delta=0.1)
        if np.isinf(res.threshold):
            continue
        pt, okt = sample(20000)
        a, e = adaptive_counts(pt, okt, [res.threshold])
        bad += a[0] > 0 and e[0] / a[0] > 0.1
    assert bad / 200 <= 0.1 + 0.05


def test_guarantee_test_matches_the_binomial_tail_and_clopper_pearson():
    from math import comb

    from cite.eval import guarantee_test

    n, e, a = 789, 43, 0.05
    g = guarantee_test(e, n, a, level=0.05, confidence=0.95)
    brute = sum(comb(n, k) * a**k * (1 - a) ** (n - k) for k in range(e, n + 1))
    assert g.p_breach == pytest.approx(brute, rel=1e-9) and g.p_breach == pytest.approx(0.30, abs=0.01)
    assert not g.breach and g.selective_error == pytest.approx(e / n)
    lo, hi = g.interval
    assert binom.sf(e - 1, n, lo) == pytest.approx(0.025, rel=1e-6) and binom.cdf(e, n, hi) == pytest.approx(0.025, rel=1e-6)
    assert lo < a < hi
    assert guarantee_test(80, n, a).breach  # 10% error on 789 answered: the bound is clearly broken
    assert guarantee_test(0, n, a).p_breach == 1.0 and guarantee_test(0, n, a).interval[0] == 0.0
    assert guarantee_test(0, 0, a).p_breach == 1.0 and not guarantee_test(0, 0, a).breach
    with pytest.raises(ValueError):
        guarantee_test(5, 3, a)


def test_guarantee_test_breaches_at_its_level_when_the_bound_just_holds():
    from cite.eval import guarantee_test

    rng = np.random.default_rng(0)
    n, a, level = 789, 0.05, 0.05
    errors = rng.binomial(n, a, size=4000)
    breach = np.mean([guarantee_test(int(e), n, a, level=level).breach for e in errors])
    assert breach <= level + 0.01
    assert 0.4 < np.mean(errors / n > a) < 0.6
