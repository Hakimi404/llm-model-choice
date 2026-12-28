"""Choose a model: hard limits first, then the trade-offs.

python -m llm_choice.choose results.json --max seconds_p95=3 --weights f1=3 seconds_p95=1 cost_per_1000=1
"""

import argparse
import json
import random
from pathlib import Path

HIGHER_IS_BETTER = {"exact", "contains", "f1", "rouge_l", "bleu", "sentiment", "parity_ratio", "tokens_per_second"}


def within_limits(models, minimum=None, maximum=None):
    """Models that keep every limit. A great score cannot make up for a broken limit."""
    return {name: values for name, values in models.items()
            if all(values[key] >= limit for key, limit in (minimum or {}).items())
            and all(values[key] <= limit for key, limit in (maximum or {}).items())}


def goodness(values, key):
    return values[key] if key in HIGHER_IS_BETTER else -values[key]


def not_beaten(models, keys):
    """Models for which no other one is at least as good everywhere and better somewhere (Pareto front)."""
    def beats(a, b):
        pairs = [(goodness(a, key), goodness(b, key)) for key in keys]
        return all(x >= y for x, y in pairs) and any(x > y for x, y in pairs)
    return [name for name, values in models.items() if not any(beats(other, values) for other in models.values())]


def scores(models, weights):
    """Weighted average. In every column the best model gets 1 and the worst 0."""
    result = dict.fromkeys(models, 0.0)
    for key, weight in weights.items():
        column = {name: goodness(values, key) for name, values in models.items()}
        low, high = min(column.values()), max(column.values())
        for name, value in column.items():
            result[name] += weight * ((value - low) / (high - low) if high > low else 1.0)
    return {name: value / sum(weights.values()) for name, value in result.items()}


def stability(models, weights, rounds=2000, seed=0):
    """How often each model wins when every weight is changed by chance (between half and double)."""
    chance = random.Random(seed)
    wins = dict.fromkeys(models, 0)
    for _ in range(rounds):
        result = scores(models, {key: weight * 2 ** chance.uniform(-1, 1) for key, weight in weights.items()})
        wins[max(result, key=result.get)] += 1
    return {name: count / rounds for name, count in wins.items()}


def pairs(texts, known):
    """Read "f1=3 seconds_p95=1". A misspelled name must not be ignored or end in a crash."""
    result = {}
    for text in texts:
        name, _, value = text.partition("=")
        if name not in known:
            raise SystemExit("There is no value called {0!r}. Possible: {1}".format(name, ", ".join(sorted(known))))
        try:
            result[name] = float(value)
        except ValueError:
            raise SystemExit("{0!r} needs a number, for example {1}=1".format(text, name)) from None
    return result


def main():
    parser = argparse.ArgumentParser(description="Choose a model")
    parser.add_argument("file", type=Path)
    parser.add_argument("--min", nargs="*", default=[], metavar="NAME=LIMIT")
    parser.add_argument("--max", nargs="*", default=[], metavar="NAME=LIMIT")
    parser.add_argument("--weights", nargs="+", required=True, metavar="NAME=WEIGHT")
    args = parser.parse_args()
    everyone = json.loads(args.file.read_text(encoding="utf-8"))["models"]
    # Only plain numbers that every model has can be compared
    known = set.intersection(*({key for key, value in values.items() if isinstance(value, (int, float))}
                               for values in everyone.values()))
    weights = pairs(args.weights, known)
    if min(weights.values()) < 0 or not sum(weights.values()):
        raise SystemExit("Weights must not be negative, and at least one must be more than 0.")
    models = within_limits(everyone, pairs(args.min, known), pairs(args.max, known))
    for name in everyone.keys() - models.keys():
        print("{0} breaks a limit".format(name))
    if not models:
        raise SystemExit("No model keeps all limits.")
    best, wins, front = scores(models, weights), stability(models, weights), not_beaten(models, weights)
    print("{0:32} {1:>6} {2:>22}".format("model", "score", "wins, other weights"))
    for name in sorted(best, key=best.get, reverse=True):
        print("{0:32} {1:6.2f} {2:22.0%}{3}".format(
            name, best[name], wins[name], "" if name in front else "   another model is better in everything"))


if __name__ == "__main__":
    main()
