import pytest

from cite.eval.accuracy import is_closed, strict_accuracy, strict_correct, strict_norm


def test_strict_norm():
    assert strict_norm("  The Left  Lung. ") == "left lung"
    assert strict_norm("An MRI") == "mri"
    assert strict_norm("theater") == "theater"  # only a whole leading word is an article
    assert strict_norm("a") == "a"  # an article alone is kept, not emptied


def test_strict_correct():
    assert strict_correct("the liver", "Liver")
    assert not strict_correct("liver, spleen", "liver")  # no substring credit
    assert not strict_correct("", "")  # an empty prediction is always wrong


def test_closed_rule_per_dataset():
    assert is_closed("vqarad", "Yes", "OPEN") and not is_closed("vqarad", "left", "CLOSED")
    assert is_closed("slake", "Left", "CLOSED") and not is_closed("slake", "yes", "OPEN")


def test_avg_is_mean_of_open_and_closed():
    acc = strict_accuracy(["liver", "lung", "yes", "no", "no"], ["liver", "heart", "yes", "no", "yes"],
                          [False, False, True, True, True])
    assert acc.open == pytest.approx(50.0) and acc.closed == pytest.approx(200 / 3)
    assert acc.avg == pytest.approx((50 + 200 / 3) / 2) and acc.overall == pytest.approx(60.0)
    assert (acc.n_open, acc.n_closed) == (2, 3)
