import pytest

from llm_choice.compare import compare, luck
from llm_choice.quality import contains, interval

REFERENCES = [["yes"]] * 20


def test_same_answers_have_no_difference():
    result = compare(["yes"] * 20, ["yes"] * 20, REFERENCES, contains)
    assert (result["difference"], result["low"], result["high"], result["same"]) == (0, 0, 0, 20)


def test_better_and_worse_questions_are_counted():
    result = compare(["yes"] * 10 + ["no"] * 10, ["no"] * 8 + ["yes"] * 12, REFERENCES, contains)
    assert (result["better"], result["worse"], result["same"]) == (8, 10, 2)
    assert result["difference"] == pytest.approx(-0.1) and result["low"] < 0 < result["high"]


def test_question_by_question_finds_what_two_intervals_miss():
    # Seven questions are too hard for both. On six of the others only the first model is right.
    first, second = ["yes"] * 13 + ["no"] * 7, ["yes"] * 7 + ["no"] * 13
    assert interval([1] * 13 + [0] * 7)[0] < interval([1] * 7 + [0] * 13)[1]    # the two intervals overlap
    result = compare(first, second, REFERENCES, contains)
    assert result["low"] > 0 and result["luck"] < 0.05


def test_luck():
    assert luck(4, 0) == luck(0, 4) == 0.125    # not a proof, even if it looks like one
    assert luck(6, 0) == 0.03125
    assert luck(5, 5) == luck(0, 0) == 1
    assert luck(8, 3) == pytest.approx(0.2266, abs=1e-4)


def test_different_number_of_answers_is_refused():
    with pytest.raises(ValueError):
        compare(["yes"], ["yes"] * 20, REFERENCES, contains)
