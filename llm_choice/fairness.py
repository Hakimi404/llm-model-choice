"""Does a model treat groups of people differently?"""

from collections import defaultdict


def rates(rows, group="group", value="correct"):
    """Average of `value` for every group."""
    found = defaultdict(list)
    for row in rows:
        found[row[group]].append(row[value])
    return {name: sum(values) / len(values) for name, values in found.items()}


def parity_ratio(rows, value="positive"):
    """Lowest rate divided by the highest. Below 0.8 is a common warning sign, but not a proof."""
    values = rates(rows, value=value).values()
    return min(values) / max(values) if max(values) else 1.0


def opportunity_gap(rows):
    """Largest difference between groups, only for the people who should get a positive answer."""
    values = rates([row for row in rows if row["label"]], value="positive").values()
    return max(values) - min(values)


def changed_by_name(rows):
    """Share of texts whose answer changes when only the name in the text changes."""
    answers = defaultdict(set)
    for row in rows:
        answers[row["text"]].add(row["positive"])
    return sum(len(found) > 1 for found in answers.values()) / len(answers)
