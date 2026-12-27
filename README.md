# LLM model choice

Which language model is good enough, fast enough, cheap enough and fair? This toolkit measures it with real models and own questions, and then chooses with clear rules.

[![Tests](https://github.com/Hakimi404/llm-model-choice/actions/workflows/tests.yml/badge.svg)](https://github.com/Hakimi404/llm-model-choice/actions/workflows/tests.yml)

I built it alongside Codecademy's path *LLM Metrics and Trade-Offs*. The code, questions and texts are my own and do not contain the course's files.

## What is inside

| File | Answers the question |
|---|---|
| [quality.py](llm_choice/quality.py) | How good are the answers? Exact match, F1, BLEU and ROUGE, written from scratch |
| [speed.py](llm_choice/speed.py) | How long do people wait, also when many of them come at the same time? |
| [cost.py](llm_choice/cost.py) | What does a request cost, how much memory is needed, and when is an own server cheaper than an API? |
| [fairness.py](llm_choice/fairness.py) | Does the answer change when only the name in the text changes? |
| [run.py](llm_choice/run.py) | Tests real models and saves all numbers |
| [choose.py](llm_choice/choose.py) | Which model is the best choice for my limits and weights? |

The tests compare my BLEU and ROUGE with the packages `sacrebleu` and `rouge-score`. The numbers are the same.

## Results

Four small open models, on the processor of a normal PC. 30 questions about 10 short texts, and 10 reviews that were each tested with different German, Arabic, Turkish and Polish names. All numbers and answers are in [results.json](results.json).

| Model | Parameters | Exact match | Contains the answer | F1 (95 % interval) | Reviews right | p95 time | Cost per 1,000 |
|---|---|---|---|---|---|---|---|
| flan-t5-small | 77 M | 87 % | 87 % | 0.87 (0.73–0.97) | 100 % | 0.24 s | 0.007 |
| **flan-t5-base** | 248 M | **100 %** | **100 %** | 0.99 (0.97–1.00) | 100 % | 0.64 s | 0.018 |
| SmolLM2-135M-Instruct | 135 M | 0 % | 67 % | 0.27 (0.21–0.34) | 50 % | 3.32 s | 0.084 |
| SmolLM2-360M-Instruct | 362 M | 17 % | 83 % | 0.50 (0.40–0.61) | 59 % | 2.04 s | 0.079 |

The cost uses an invented example price of 0.20 per server hour. It shows the difference between the models, not a real bill.

The choice, if the slowest 5 % may take longer than one second and at least 90 % of the answers must be right:

```
python -m llm_choice.choose results.json --max seconds_p95=1 --min contains=0.9 --weights contains=3 seconds_p95=1
```

Only flan-t5-base keeps both limits. It also wins without limits (weights: quality 3, speed 1, cost 1), and still does in 100 % of 2,000 rounds in which the weights change by chance.

## What I learned

- **The metric can decide who wins.** SmolLM2-360M gets 17 % with exact match and 83 % when the answer only has to be somewhere in the text, because it answers in whole sentences.
- **The kinder metric makes mistakes too.** "Copper is lighter than aluminium" counts as right for the answer "aluminium", although the sentence is false. "40 meters" counts as wrong, because my list only has the British spelling "metres". It helps to read the answers, not only the scores.
- **Fair does not mean good.** SmolLM2-135M treats all name groups exactly the same, and gets half of the reviews wrong.
- **One answer can ruin a fairness number.** SmolLM2-360M has a parity ratio of 0.5. That sounds bad, but it said "positive" for 2 of 20 reviews with German, Arabic and Turkish names and for 1 of 20 with Polish names. This is a reason to test more, not a proof.
- **More parameters are not always better.** flan-t5-small has the fewest and beats both SmolLM2 models. It was trained for short tasks like these.
- **A busy server gets slow suddenly.** In the simulation (2 seconds per answer, 4 at the same time) the p95 time is 5.9 s at 30 % load, 8.6 s at 80 % and 17.6 s at 95 %.

## Try it

Python 3.12 or newer:

```
pip install -r requirements.txt
pytest
python -m llm_choice.speed --seconds 2 --slots 4
python -m llm_choice.cost --input-price 1 --output-price 4 --server-per-hour 2
```

To test models, no graphics card is needed:

```
pip install -r requirements-models.txt
python -m llm_choice.run google/flan-t5-small google/flan-t5-base
```

## Limits

- 30 questions are few, and I wrote them myself. The intervals show how uncertain the scores are.
- The answers are always in a short text, which suits the flan-t5 models. Chat, long texts or other languages could give another winner.
- The times are from one PC on which other programs were running. Another computer gives other numbers.
- The name test looks at one kind of unfairness only.
