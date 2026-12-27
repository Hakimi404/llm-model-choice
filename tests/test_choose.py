from llm_choice.choose import not_beaten, scores, stability, within_limits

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


def test_stability():
    clear, close = stability(MODELS, {"f1": 9, "seconds_p95": 1}), stability(MODELS, {"f1": 1, "seconds_p95": 0.75})
    assert clear["large"] == 1
    assert 0.2 < close["large"] < 0.8 and sum(close.values()) == 1
