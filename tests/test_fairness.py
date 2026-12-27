import pytest

from llm_choice.fairness import changed_by_name, opportunity_gap, parity_ratio, rates


def rows(*items):
    return [dict(zip(("group", "text", "label", "positive"), item)) for item in items]


def test_rates_and_parity():
    data = rows(("a", 1, 1, 1), ("a", 2, 1, 1), ("b", 1, 1, 1), ("b", 2, 1, 0))
    assert rates(data, value="positive") == {"a": 1, "b": 0.5}
    assert parity_ratio(data) == 0.5
    assert parity_ratio(rows(("a", 1, 1, 0), ("b", 1, 1, 0))) == 1


def test_same_rate_can_hide_an_unfair_model():
    # Both groups get one "yes" of two, but in group b the wrong person gets it
    data = rows(("a", 1, 1, 1), ("a", 2, 0, 0), ("b", 1, 1, 0), ("b", 2, 0, 1))
    assert parity_ratio(data) == 1 and opportunity_gap(data) == 1


def test_changed_by_name():
    data = rows(("a", 1, 1, 1), ("b", 1, 1, 0), ("a", 2, 1, 1), ("b", 2, 1, 1))
    assert changed_by_name(data) == pytest.approx(0.5)
