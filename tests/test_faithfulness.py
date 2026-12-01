import numpy as np
import pytest

from cite.eval.faithfulness import (
    change_rate,
    cited_faithfulness,
    erasure_curves,
    leakage_probe,
    spearman_rows,
    swap_donors,
)

T, N, BIAS = 61, 50, -2.0
rng = np.random.default_rng(0)
W = np.zeros((N, T))
EVIDENCE = np.zeros((N, T), dtype=bool)
for i in range(N):
    units = rng.choice(T, 3, replace=False)
    W[i, units] = 3.0
    EVIDENCE[i, units] = True


def prob_fn(ids, keep):
    z = (W[ids] * keep).sum(1) + BIAS
    return 1 / (1 + np.exp(-z))


IDS = np.arange(N)


def test_true_evidence_is_sufficient_and_comprehensive():
    r = cited_faithfulness(prob_fn, IDS, EVIDENCE, batch_size=7)
    assert np.allclose(r.sufficiency, 0.0)
    assert np.allclose(r.comprehensiveness, r.p_full - 1 / (1 + np.exp(-BIAS)))
    assert r.comprehensiveness.min() > 0.5


def test_irrelevant_citations_are_insufficient():
    other = np.zeros_like(EVIDENCE)
    for i in range(N):
        other[i, rng.choice(np.flatnonzero(~EVIDENCE[i]), 3, replace=False)] = True
    r = cited_faithfulness(prob_fn, IDS, other)
    assert r.sufficiency.min() > 0.5
    assert np.allclose(r.comprehensiveness, 0.0)


def test_cited_unit_must_be_available():
    avail = ~EVIDENCE
    with pytest.raises(ValueError):
        cited_faithfulness(prob_fn, IDS, EVIDENCE, available=avail)


def test_aopc_ranks_true_attribution_above_random():
    true = erasure_curves(prob_fn, IDS, W + 1e-3 * rng.random((N, T)), ks=(1, 2, 4, 6, 8))
    rand = erasure_curves(prob_fn, IDS, rng.random((N, T)), ks=(1, 2, 4, 6, 8))
    assert true.p_keep.shape == (N, 5) and true.sufficiency.shape == (N, 5)
    assert true.aopc_sufficiency() < rand.aopc_sufficiency()
    assert true.aopc_comprehensiveness() > rand.aopc_comprehensiveness()
    # once k >= 3 every evidence unit is kept: sufficiency is exactly 0
    assert np.allclose(true.sufficiency[:, 2:], 0.0)


def test_prob_fn_length_is_checked():
    with pytest.raises(ValueError):
        cited_faithfulness(lambda ids, keep: np.zeros(1), IDS, EVIDENCE)


def test_swap_donors_use_another_image_of_the_same_group():
    images = np.repeat(np.arange(10), 4)
    groups = np.tile([0, 1], 20)
    d = swap_donors(images, seed=1, groups=groups)
    assert (d >= 0).all()
    assert (images[d] != images).all() and (groups[d] == groups).all()
    assert (swap_donors(np.zeros(5)) == -1).all()


def test_change_rate():
    assert change_rate(["yes", "no", "liver"], ["no", "no", "lung"]) == pytest.approx(2 / 3)
    assert change_rate(["a", "b"], ["b", "b"], valid=[False, True]) == 0.0


def test_leakage_probe_detects_answer_coded_in_mask():
    r = np.random.default_rng(3)
    n_tr, n_te, k = 600, 300, 6

    def masks(labels, leaky):
        m = np.zeros((len(labels), T), dtype=bool)
        for i, y in enumerate(labels):
            m[i, r.choice(np.arange(10, T), k - leaky, replace=False)] = True
            if leaky:
                m[i, y] = True  # unit y is cited exactly when the answer is y
        return m

    y_tr = r.choice(5, n_tr, p=[0.4, 0.2, 0.2, 0.1, 0.1])
    y_te = r.choice(5, n_te, p=[0.4, 0.2, 0.2, 0.1, 0.1])
    ans_tr, ans_te = np.array(["a", "b", "c", "d", "e"])[y_tr], np.array(["a", "b", "c", "d", "e"])[y_te]

    clean = leakage_probe(masks(y_tr, 0), ans_tr, masks(y_te, 0), ans_te)
    assert abs(clean.excess) < 0.08

    leaky = leakage_probe(masks(y_tr, 1), ans_tr, masks(y_te, 1), ans_te)
    assert leaky.probe_acc > 0.95
    assert abs(leaky.random_mask_acc - leaky.majority_acc) < 0.1
    assert leaky.n_classes == 5


def test_leakage_beyond_the_question_separates_question_coding_from_answer_coding():
    r = np.random.default_rng(5)
    n_tr, n_te, n_types = 800, 400, 4

    def sample(n):
        q = r.integers(n_types, size=n)
        y = 2 * q + r.integers(2, size=n)  # the question type fixes the answer to one of two
        ctx = np.hstack([np.eye(n_types)[q], r.normal(size=(n, 3))])
        return q, y, ctx

    def masks(q, y, leaky):
        m = np.zeros((len(q), T), dtype=bool)
        for i in range(len(q)):
            m[i, 10 + q[i]] = True  # the gate cites by question type
            m[i, r.choice(np.arange(20, T), 4, replace=False)] = True
            if leaky:
                m[i, y[i]] = True  # unit y is cited exactly when the answer is y
        return m

    q_tr, y_tr, c_tr = sample(n_tr)
    q_te, y_te, c_te = sample(n_te)
    names = np.array([f"a{i}" for i in range(2 * n_types)])
    clean = leakage_probe(masks(q_tr, y_tr, 0), names[y_tr], masks(q_te, y_te, 0), names[y_te],
                          train_context=c_tr, test_context=c_te)
    assert clean.excess > 0.25  # the mask alone looks leaky against the majority answer...
    assert abs(clean.context_acc - 0.5) < 0.08  # ...but the question alone already gets one of two right
    assert abs(clean.excess_over_context) < 0.08

    leaky = leakage_probe(masks(q_tr, y_tr, 1), names[y_tr], masks(q_te, y_te, 1), names[y_te],
                          train_context=c_tr, test_context=c_te)
    assert leaky.context_mask_acc > 0.95
    assert leaky.excess_over_context > 0.4
    assert leakage_probe(masks(q_tr, y_tr, 0), names[y_tr], masks(q_te, y_te, 0), names[y_te]).excess_over_context is None


def test_unseen_test_answers_count_as_wrong():
    m = np.eye(4, T, dtype=bool)
    res = leakage_probe(m, ["a", "a", "b", "b"], m[:2], ["zz", "zz"])
    assert res.probe_acc == 0.0 and res.majority_acc == 0.0


def test_spearman_rows():
    a = np.arange(10.0)[None].repeat(3, 0)
    b = np.stack([np.arange(10.0), -np.arange(10.0), np.ones(10)])
    r = spearman_rows(a, b)
    assert r[0] == pytest.approx(1.0) and r[1] == pytest.approx(-1.0) and np.isnan(r[2])
