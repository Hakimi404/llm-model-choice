import pytest

from llm_choice.choose import not_beaten, pairs, scores, stability, within_limits

MODELS = {"small": {"f1": 0.6, "seconds_p95": 1.0}, "large": {"f1": 0.9, "seconds_p95": 5.0},
          "bad": {"f1": 0.5, "seconds_p95": 2.0}}


def test_limits():
    assert list(within_limits(MODELS, maximum={"seconds_p95": 2})) == ["small", "bad"]
    assert list(within_limits(MODELS, minimum={"f1": 0.6}, maximum={"seconds_p95": 2})) == ["small"]


def test_beaten_model_is_left_out():
    assert not_beaten(MODELS, ["f1", "seconds_p95"]) == ["small", "large"]
    assert len(not_beaten({"a": MODELS["bad"], "b": MODELS["bad"]}, ["f1"])) == 2


def test_weights_decide():
    assert scores(MODELS, {"f1": 1})["large"] == 1
    fast = scores(MODELS, {"f1": 1, "seconds_p95": 9})
    assert max(fast, key=fast.get) == "small"


def test_fairer_model_wins():
    result = scores({"fair": {"parity_ratio": 1.0}, "unfair": {"parity_ratio": 0.5}}, {"parity_ratio": 1})
    assert result == {"fair": 1, "unfair": 0}


def test_stability():
    clear, close = stability(MODELS, {"f1": 9, "seconds_p95": 1}), stability(MODELS, {"f1": 1, "seconds_p95": 0.75})
    assert clear["large"] == 1
    assert 0.2 < close["large"] < 0.8 and sum(close.values()) == 1


def test_wrong_input_is_explained():
    assert pairs(["f1=3", "seconds_p95=0.5"], {"f1", "seconds_p95"}) == {"f1": 3, "seconds_p95": 0.5}
    with pytest.raises(SystemExit, match="Possible: f1, seconds_p95"):
        pairs(["speed=1"], {"f1", "seconds_p95"})
    for text in ("f1", "f1=", "f1=high"):
        with pytest.raises(SystemExit, match="needs a number"):
            pairs([text], {"f1"})
