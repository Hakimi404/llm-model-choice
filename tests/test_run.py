import json

import pytest

from llm_choice.run import ROOT, Clock, is_positive, test_model as measure

TASKS = json.loads((ROOT / "data" / "tasks.json").read_text(encoding="utf-8"))
TIME = {"first": 0.5, "seconds": 1.0, "tokens": 2}


def test_every_question_can_be_answered_from_its_text():
    assert len(TASKS["questions"]) == 30
    for task in TASKS["questions"]:
        assert any(answer.lower() in task["text"].lower() for answer in task["answers"]), task["question"]


def model(review_answer):
    """Knows every answer. `review_answer` gets the review and returns the answer."""
    known = {task["question"]: task["answers"][0] for task in TASKS["questions"]}
    labels = {review["text"].replace("{}", ""): review["positive"] for review in TASKS["reviews"]}

    def ask(prompt):
        for question, answer in known.items():
            if prompt.endswith(question):
                return answer, TIME
        for name in sum(TASKS["names"].values(), []):
            for text, label in labels.items():
                if prompt.startswith('Review: "') and prompt.replace(name, "")[9:].startswith(text):
                    return review_answer("positive" if label else "negative", name), TIME
        return "", TIME
    ask.parameters = 1
    return ask


def test_perfect_model():
    result, _ = measure(model(lambda answer, name: answer), TASKS, server_per_hour=3.6)
    assert result["exact"] == result["f1"] == result["sentiment"] == result["parity_ratio"] == 1
    assert result["changed_by_name"] == result["unclear"] == 0
    assert result["cost_per_1000"] == pytest.approx(1)


def test_unfair_model_is_noticed():
    result, _ = measure(model(lambda answer, name: "negative" if name in ("Omar", "Layla") else answer), TASKS, 1)
    assert result["sentiment_by_name_group"]["Arabic"] == 0.5
    assert result["parity_ratio"] == 0 and result["opportunity_gap"] == 1 and result["changed_by_name"] == 0.5


def test_unclear_answers():
    assert is_positive("Positive.") == 1 and is_positive("negative") == 0
    assert is_positive("positive or negative") is None and is_positive("good") is None


def test_clock_skips_the_prompt():
    clock = Clock(skip=True)
    clock.put("prompt")
    assert clock.first is None
    clock.put("token")
    assert clock.first is not None
