import pytest

from llm_choice.cost import break_even, cache_gb, capacity, request_cost, weights_gb


def test_request_cost():
    assert request_cost(1_000_000, 500_000, 2, 8) == 6
    assert request_cost(1_000_000, 0, 2, 8, cached_tokens=500_000, cached_price=0.2) == pytest.approx(1.1)


def test_break_even():
    assert break_even(0.01, 1) == 73_000


def test_capacity():
    # Four slots with two seconds each are two answers per second, and 70 % of that is 1.4
    assert capacity(2, 4) == pytest.approx(1.4 * 3600 * 730)
    assert capacity(20, 4) == pytest.approx(capacity(2, 4) / 10)


def test_memory():
    assert weights_gb(7) == 14 and weights_gb(7, bits=4) == 3.5
    # 32 layers, 32 heads of 128, 4096 tokens: a known example with about 2 GB
    assert cache_gb(32, 32, 128, 4096) == pytest.approx(2.147, abs=0.001)
    assert cache_gb(32, 8, 128, 4096, parallel=4) == pytest.approx(cache_gb(32, 32, 128, 4096))
