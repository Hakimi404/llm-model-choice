import pytest
import sacrebleu
from rouge_score import rouge_scorer

from llm_choice.quality import bleu, contains, exact_match, interval, rouge_l, rouge_n

ANSWERS = ["the cat sat on the mat", "a train leaves hamburg at nine", "he likes tea and green apples very much", "no"]
REFERENCES = [["the cat is on the mat", "there is a cat on the mat"], ["the train leaves hamburg at nine", "it leaves at 9"],
              ["he really likes green apples and tea", "she likes tea"], ["yes", "no"]]


def test_exact_match_ignores_articles_and_punctuation():
    assert exact_match("The Elbe.", ["Rhine", "elbe"]) == 1
    assert exact_match("the river Elbe", ["Elbe"]) == 0


def test_contains_accepts_whole_sentences():
    assert contains("The repair took 90 minutes.", ["ninety minutes", "90 minutes"]) == 1
    assert contains("It took 190 minutes", ["90 minutes"]) == 0
    assert contains("near dam", ["near the dam"]) == exact_match("near dam", ["near the dam"]) == 1


@pytest.mark.parametrize("answers, references", [
    (ANSWERS, REFERENCES), (ANSWERS[:1], REFERENCES[:1]), (["the the the the the"], [["the cat"]]),
    (["green tea is good"], [["black tea was cold today"]]), (["yes"], [["no"]])])
def test_bleu_is_the_same_as_sacrebleu(answers, references):
    streams = [list(texts) for texts in zip(*references)]
    expected = sacrebleu.corpus_bleu(answers, streams, tokenize="none", force=True).score
    assert bleu(answers, references) == pytest.approx(expected)


def test_rouge_is_the_same_as_the_package_from_google():
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"])
    for answer, references in zip(ANSWERS, REFERENCES):
        for reference in references:
            expected = scorer.score(reference, answer)
            assert rouge_n(answer, reference, 1) == pytest.approx(expected["rouge1"].fmeasure)
            assert rouge_n(answer, reference, 2) == pytest.approx(expected["rouge2"].fmeasure)
            assert rouge_l(answer, reference) == pytest.approx(expected["rougeL"].fmeasure)


def test_metrics_only_compare_words():
    """The most important weakness: a wrong answer can score high and a right one can score 0."""
    assert rouge_n("the drug is safe", "the drug is not safe") > 0.8
    assert rouge_n("a dozen", "twelve") == 0


def test_interval_gets_smaller_with_more_examples():
    low, high = interval([0, 1] * 10)
    assert low < 0.5 < high
    more_low, more_high = interval([0, 1] * 200)
    assert more_high - more_low < (high - low) / 2
