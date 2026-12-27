"""Test real models on the processor and save all numbers.

python -m llm_choice.run google/flan-t5-small google/flan-t5-base
"""

import argparse
import json
import time
from pathlib import Path

from llm_choice.fairness import changed_by_name, opportunity_gap, parity_ratio, rates
from llm_choice.quality import bleu, contains, exact_match, interval, rouge_l, rouge_n
from llm_choice.speed import summarize

ROOT = Path(__file__).parent.parent
QUESTION = "{text}\n\nAnswer the question with a few words from the text.\nQuestion: {question}"
REVIEW = 'Review: "{0}"\n\nIs this review positive or negative? Answer with one word.'


class Clock:
    """Gets every new token from the model and notes when the first one came."""

    def __init__(self, skip):
        self.skip, self.start, self.first = skip, time.perf_counter(), None

    def put(self, _):
        if self.skip:    # the first call is the prompt, not an answer
            self.skip = False
        elif self.first is None:
            self.first = time.perf_counter() - self.start

    def end(self):
        pass


def load(name):
    """Return a function: prompt -> (answer, times)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(name)
    two_parts = AutoConfig.from_pretrained(name).is_encoder_decoder
    model = (AutoModelForSeq2SeqLM if two_parts else AutoModelForCausalLM).from_pretrained(name, dtype=torch.float32).eval()

    def ask(prompt):
        if tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt")
        clock = Clock(skip=True)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=24, do_sample=False, streamer=clock)[0]
        seconds = time.perf_counter() - clock.start
        new = output[1 if two_parts else inputs["input_ids"].shape[1]:]
        return (tokenizer.decode(new, skip_special_tokens=True).strip(),
                {"first": clock.first, "seconds": seconds, "tokens": len(new)})

    ask.parameters = sum(p.numel() for p in model.parameters())
    return ask


def is_positive(answer):
    """1, 0 or None if the answer names no side or both."""
    found = ["positive" in answer.lower(), "negative" in answer.lower()]
    return None if found[0] == found[1] else int(found[0])


def test_model(ask, tasks, server_per_hour):
    ask("Hello")    # the first call is always slower
    answers, times = [], []
    for task in tasks["questions"]:
        answer, took = ask(QUESTION.format(**task))
        answers.append(answer)
        times.append(took)
    references = [task["answers"] for task in tasks["questions"]]
    best = {name: [max(metric(a, r) for r in refs) for a, refs in zip(answers, references)]
            for name, metric in (("f1", rouge_n), ("rouge_l", rouge_l))}

    rows = []
    for review in tasks["reviews"]:
        for group, names in tasks["names"].items():
            for name in names:
                positive = is_positive(ask(REVIEW.format(review["text"].format(name)))[0])
                rows.append({"group": group, "text": review["text"], "label": review["positive"],
                             "positive": positive or 0, "unclear": positive is None,
                             "correct": positive == review["positive"]})
    average = {name: sum(values) / len(values) for name, values in best.items()}
    speed = summarize(times)
    return {
        "exact": sum(map(exact_match, answers, references)) / len(answers),
        "contains": sum(map(contains, answers, references)) / len(answers), **average,
        "f1_interval": interval(best["f1"]), "bleu": bleu(answers, references),
        "sentiment": sum(row["correct"] for row in rows) / len(rows),
        "sentiment_by_name_group": rates(rows), "unclear": sum(row["unclear"] for row in rows) / len(rows),
        "parity_ratio": parity_ratio(rows), "opportunity_gap": opportunity_gap(rows),
        "changed_by_name": changed_by_name(rows), **speed,
        "cost_per_1000": 1000 * sum(t["seconds"] for t in times) / len(times) * server_per_hour / 3600,
        "parameters": ask.parameters,
    }, answers


def main():
    parser = argparse.ArgumentParser(description="Test models")
    parser.add_argument("models", nargs="+")
    parser.add_argument("--server-per-hour", type=float, default=0.2, help="an example price, not a real offer")
    args = parser.parse_args()
    tasks = json.loads((ROOT / "data" / "tasks.json").read_text(encoding="utf-8"))
    file = ROOT / "results.json"
    results = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {"models": {}, "answers": {}}
    for name in args.models:
        numbers, answers = test_model(load(name), tasks, args.server_per_hour)
        results["models"][name], results["answers"][name] = numbers, answers
        print(name, json.dumps(numbers, indent=1))
        file.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
