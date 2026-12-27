import pytest

from llm_choice.speed import percentile, simulate, summarize


def test_percentile():
    assert percentile([4, 1, 3, 2], 50) == 2.5
    assert percentile([7], 95) == 7
    assert percentile(range(101), 95) == 95


def test_summary():
    result = summarize([{"first": 1, "seconds": 3, "tokens": 5}, {"first": 1, "seconds": 1, "tokens": 1}])
    assert result["seconds_p50"] == 2
    assert result["tokens_per_second"] == 2    # four more tokens in two seconds


def test_simulation_agrees_with_queueing_theory():
    # One slot: average time = answer time / (1 - load)
    times = simulate(per_second=0.5, seconds=1, slots=1, requests=100_000)
    assert sum(times) / len(times) == pytest.approx(2, rel=0.05)


def test_more_load_means_more_waiting():
    slow, fast = (percentile(simulate(rate, 1, 4), 95) for rate in (3.8, 2))
    assert slow > 1.5 * fast
