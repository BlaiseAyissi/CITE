import numpy as np
import pytest

from cite.eval.stats import mcnemar_exact, noninferiority_power, paired_bootstrap_avg_ci


def test_mcnemar_exact():
    a = np.r_[np.ones(10, bool), np.zeros(2, bool), np.ones(50, bool)]
    b = np.r_[np.zeros(10, bool), np.ones(2, bool), np.ones(50, bool)]
    r = mcnemar_exact(a, b)
    assert (r.only_a, r.only_b) == (10, 2)
    assert r.p_value == pytest.approx(2 * (1 + 12 + 66) / 4096)
    assert mcnemar_exact([True], [True]).p_value == 1.0


def test_paired_bootstrap_avg_ci_matches_the_avg_definition():
    r = np.random.default_rng(3)
    closed = r.random(600) < 0.4
    a = (r.random(600) < np.where(closed, 0.9, 0.8)).astype(float)
    b = (r.random(600) < np.where(closed, 0.88, 0.75)).astype(float)
    ci = paired_bootstrap_avg_ci(a, b, closed, n_resamples=3000, seed=0)
    want = ((a[~closed] - b[~closed]).mean() + (a[closed] - b[closed]).mean()) / 2
    assert ci.diff == pytest.approx(want) and ci.low < want < ci.high
    with pytest.raises(ValueError):
        paired_bootstrap_avg_ci(a, b, np.zeros(600, bool))


def test_noninferiority_power_matches_the_normal_model_and_simulation():
    from scipy.stats import norm


    p = noninferiority_power(-2.12, 1.58, 1.5, 1061, power=0.8, confidence=0.95)
    z = norm.ppf(0.975)
    assert p.se == pytest.approx(3.70 / (2 * z)) and p.needed_estimate == pytest.approx(-1.5 + z * p.se)
    assert p.needed_estimate == pytest.approx(0.35, abs=0.01) and p.p_pass_at_parity == pytest.approx(0.36, abs=0.01)
    est = np.random.default_rng(0).normal(0.0, p.se, size=200_000)
    assert np.mean(est - z * p.se > -1.5) == pytest.approx(p.p_pass_at_parity, abs=0.005)
    assert np.mean(est - z * p.se > -p.margin_at_power) == pytest.approx(0.8, abs=0.005)
    assert np.mean(est - z * p.se > -p.margin_at_half_power) == pytest.approx(0.5, abs=0.005)
    se_n = p.se * np.sqrt(1061 / p.n_for_power)
    assert (z + norm.ppf(0.8)) * se_n <= 1.5 < (z + norm.ppf(0.8)) * p.se * np.sqrt(1061 / (p.n_for_power - 1))
    with pytest.raises(ValueError):
        noninferiority_power(1.0, 1.0, 1.5, 10)
