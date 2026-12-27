"""How good are the answers? Exact match, F1, BLEU and ROUGE, written from scratch."""

import math
import random
import re
from collections import Counter


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def without_articles(text):
    return [word for word in tokens(text) if word not in ("a", "an", "the")]


def exact_match(answer, references):
    """Capital letters, punctuation and articles do not count."""
    return float(any(without_articles(answer) == without_articles(reference) for reference in references))


def contains(answer, references):
    """1 if a right answer is somewhere in the text. Fair to models that answer in whole sentences,
    but too kind to a model that only repeats everything it has read."""
    text = " {0} ".format(" ".join(without_articles(answer)))
    return float(any(" {0} ".format(" ".join(without_articles(reference))) in text for reference in references))


def f_score(shared, answer_length, reference_length):
    if not shared:
        return 0.0
    precision, recall = shared / answer_length, shared / reference_length
    return 2 * precision * recall / (precision + recall)


def ngrams(words, n):
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def rouge_n(answer, reference, n=1):
    """Shared groups of n words. With n=1 this is the token F1 that is used for questions and answers."""
    a, r = ngrams(tokens(answer), n), ngrams(tokens(reference), n)
    return f_score(sum((a & r).values()), sum(a.values()), sum(r.values()))


def rouge_l(answer, reference):
    """The longest row of words that both texts have in the same order. Gaps are allowed."""
    a, r = tokens(answer), tokens(reference)
    best = [0] * (len(r) + 1)
    for word in a:
        previous = 0
        for j, other in enumerate(r, 1):
            previous, best[j] = best[j], previous + 1 if word == other else max(best[j], best[j - 1])
    return f_score(best[-1], len(a), len(r))


def bleu(answers, references, max_n=4):
    """BLEU from 0 to 100 for a whole list of answers. `references` has a list of texts for every answer.

    BLEU was made for a corpus: an average over single sentences would be a different number.
    """
    right, total, answer_length, reference_length = [0] * max_n, [0] * max_n, 0, 0
    for answer, texts in zip(answers, references, strict=True):
        a, options = tokens(answer), [tokens(text) for text in texts]
        answer_length += len(a)
        reference_length += min((abs(len(o) - len(a)), len(o)) for o in options)[1]
        for n in range(1, max_n + 1):
            allowed = Counter()
            for option in options:
                allowed |= ngrams(option, n)    # the highest count in any reference
            found = ngrams(a, n)
            right[n - 1] += sum((found & allowed).values())
            total[n - 1] += sum(found.values())
    if not right[0] or not total[-1]:
        return 0.0
    logs, halvings = 0.0, 0
    for hit, count in zip(right, total):
        if not hit:    # smoothing: a missing length does not make the whole score 0
            halvings += 1
        logs += math.log(hit / count if hit else 1 / (2 ** halvings * count))
    too_short = min(0.0, 1 - reference_length / answer_length)
    return 100 * math.exp(too_short + logs / max_n)


def interval(scores, rounds=2000, seed=0):
    """95 % interval of the average (bootstrap). It is wide when there are only a few examples."""
    chance = random.Random(seed)
    means = sorted(sum(chance.choices(scores, k=len(scores))) / len(scores) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]
