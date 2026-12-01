import numpy as np

from cite.units import CASE, CONCEPT, REGION, UnitLayout, select_topk, select_with_quotas

L = UnitLayout()


def test_default_layout_is_61_units():
    assert (L.n_regions, L.n_concepts, L.n_cases, L.n_units) == (49, 8, 4, 61)
    t = L.type_ids()
    assert (t[:49] == REGION).all() and (t[49:57] == CONCEPT).all() and (t[57:] == CASE).all()


def test_select_topk_respects_availability():
    s = np.array([[5.0, 4.0, 3.0, 2.0], [1.0, 2.0, 3.0, 4.0]])
    avail = np.array([[False, True, True, True], [True, True, True, True]])
    out = select_topk(s, 2, avail)
    assert out.tolist() == [[False, True, True, False], [False, False, True, True]]
    assert select_topk(s, 0).sum() == 0
    nan_row = np.array([[np.nan, 1.0, np.nan, np.nan]])
    assert select_topk(nan_row, 3).tolist() == [[False, True, False, False]]


def test_quotas_cap_each_type():
    s = np.zeros(L.n_units)
    s[:49] = np.linspace(10, 9, 49)  # every region outranks every concept and case
    s[49:57] = np.arange(8)
    s[57:] = np.arange(4) - 10
    out = select_with_quotas(s[None], L, quotas=(3, 2, 1))[0]
    assert out.sum() == 6
    assert out[:3].all() and out[:49].sum() == 3  # the 3 best regions
    assert out[55] and out[56] and out[49:57].sum() == 2  # the 2 best concepts
    assert out[60] and out[57:].sum() == 1  # the best case


def test_quotas_with_too_few_available():
    s = np.random.default_rng(0).random((3, L.n_units))
    avail = np.ones_like(s, dtype=bool)
    avail[:, 57:] = False  # no prior cases
    out = select_with_quotas(s, L, quotas=(3, 2, 1), available=avail)
    assert (out.sum(1) == 5).all() and not out[:, 57:].any()
