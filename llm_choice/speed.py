"""How fast is a model, and what happens when many people use it at the same time?

python -m llm_choice.speed --seconds 2 --slots 4
"""

import argparse
import heapq
import random


def percentile(values, percent):
    """p95 = 95 % of the values are not higher. An average hides the slow requests."""
    ordered = sorted(values)
    place = (len(ordered) - 1) * percent / 100
    low = int(place)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (place - low)


def summarize(requests):
    """Each request has `first` (seconds until the first token), `seconds` (in total) and `tokens`."""
    writing = [r for r in requests if r["tokens"] > 1]
    return {
        "first_token_p50": percentile([r["first"] for r in requests], 50),
        "seconds_p50": percentile([r["seconds"] for r in requests], 50),
        "seconds_p95": percentile([r["seconds"] for r in requests], 95),
        "tokens_per_second": sum(r["tokens"] - 1 for r in writing)
        / sum(r["seconds"] - r["first"] for r in writing) if writing else 0.0,
    }


def simulate(per_second, seconds, slots, requests=5000, seed=0):
    """Waiting plus answer time for requests that arrive by chance. `slots` requests run at the same time."""
    chance = random.Random(seed)
    free = [0.0] * slots
    now, times = 0.0, []
    for _ in range(requests):
        now += chance.expovariate(per_second)
        start = max(now, heapq.heappop(free))
        end = start + chance.expovariate(1 / seconds)
        heapq.heappush(free, end)
        times.append(end - now)
    return times


def main():
    parser = argparse.ArgumentParser(description="Show how the waiting time grows with the load")
    parser.add_argument("--seconds", type=float, default=2, help="average time for one answer")
    parser.add_argument("--slots", type=int, default=4, help="answers at the same time")
    args = parser.parse_args()
    print("load   requests/s   p50     p95")
    for load in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
        rate = load * args.slots / args.seconds
        times = simulate(rate, args.seconds, args.slots)
        print("{0:4.0%} {1:11.2f} {2:6.1f}s {3:6.1f}s".format(load, rate, percentile(times, 50), percentile(times, 95)))


if __name__ == "__main__":
    main()
