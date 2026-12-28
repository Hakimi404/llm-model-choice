"""Is one model really better, or was it luck? Compares two models question by question.

python -m llm_choice.compare results.json google/flan-t5-base google/flan-t5-small --metric contains
"""

import argparse
import json
import math
from pathlib import Path

from llm_choice.quality import contains, exact_match, interval, rouge_n

ROOT = Path(__file__).parent.parent
METRICS = {"exact": exact_match, "contains": contains,
           "f1": lambda answer, references: max(rouge_n(answer, r) for r in references)}


def luck(better, worse):
    """How often would two equally good models differ at least this clearly? (sign test)

    Like flipping a coin for every question on which only one of them is better. Four times heads and never
    tails looks clear, but four equal flips happen in one of eight tries.
    """
    flips = better + worse
    return min(1.0, 2 * sum(math.comb(flips, k) for k in range(min(better, worse) + 1)) / 2 ** flips)


def compare(first, second, references, metric):
    """Both models got the same questions, so the difference is measured for each question.

    A hard question is hard for both. Two separate intervals would count that as uncertainty twice.
    """
    differences = [metric(a, r) - metric(b, r) for a, b, r in zip(first, second, references, strict=True)]
    low, high = interval(differences)
    better, worse = sum(d > 0 for d in differences), sum(d < 0 for d in differences)
    return {"difference": sum(differences) / len(differences), "low": low, "high": high,
            "better": better, "worse": worse, "same": len(differences) - better - worse, "luck": luck(better, worse)}


def main():
    parser = argparse.ArgumentParser(description="Compare two models question by question")
    parser.add_argument("file", type=Path)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--metric", choices=METRICS, default="contains")
    args = parser.parse_args()
    answers = json.loads(args.file.read_text(encoding="utf-8"))["answers"]
    for name in (args.first, args.second):
        if name not in answers:
            raise SystemExit("There are no answers from {0!r}. Possible: {1}".format(name, ", ".join(answers)))
    tasks = json.loads((ROOT / "data" / "tasks.json").read_text(encoding="utf-8"))["questions"]
    result = compare(answers[args.first], answers[args.second], [task["answers"] for task in tasks], METRICS[args.metric])
    print("{0} against {1}, {2}".format(args.first, args.second, args.metric))
    print("better on {better} questions, worse on {worse}, the same on {same}".format(**result))
    print("difference: {difference:+.2f} (95 % interval {low:+.2f} to {high:+.2f})".format(**result))
    # The interval is too sure of itself when only a few answers differ, so the exact test decides
    print("Two equally good models would differ this much in {0:.1%} of all tests. {1}".format(
        result["luck"], "Hardly luck." if result["luck"] < 0.05 else "This can be luck, more questions would help."))


if __name__ == "__main__":
    main()
