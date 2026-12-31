"""Run this file in VSCodium. No third-party packages required."""
from collections import Counter
from math import exp, log
from random import Random

TRAIN = ["plasma is hot"] * 3 + ["coffee is cold"]
TEST = ["plasma is hot", "coffee is cold"]
VOCAB = sorted(set(" ".join(TRAIN).split()))


def fit(lines, width):
    """Count next words without crossing sentence boundaries."""
    table = {}
    for line in lines:
        words = line.split()
        for i in range(1, len(words)):
            context = tuple(words[max(0, i-width):i])
            table.setdefault(context, Counter())[words[i]] += 1
    return table


def predict(counts, alpha=0.1, temperature=1.0):
    """Additive smoothing followed by temperature scaling."""
    if alpha <= 0 or temperature <= 0:
        raise ValueError("Use positive smoothing and temperature")
    scores = [log(counts.get(w, 0) + alpha) / temperature for w in VOCAB]
    weights = [exp(s - max(scores)) for s in scores]
    return dict(zip(VOCAB, [v / sum(weights) for v in weights]))


def loss(table, width, lines=TEST):
    # Evaluate only the final token of each three-word sentence.
    total = 0
    for line in lines:
        *prefix, target = line.split()
        p = predict(table.get(tuple(prefix[-width:]), {}))
        total -= log(p[target])
    return total / len(lines)


def generate(table, width, seed=7):
    rng = Random(seed)
    words = ["coffee", "is"]
    for _ in range(5):
        row = table.get(tuple(words[-width:]))
        if not row:
            break
        words.extend(rng.choices(VOCAB, weights=list(predict(row).values())))
    return " ".join(words)


if __name__ == "__main__":
    for width in (1, 2):
        table = fit(TRAIN, width)
        print(width, table, loss(table, width), generate(table, width))
