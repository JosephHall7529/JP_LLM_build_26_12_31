"""Learn one row of logits for 'is' by full-batch gradient descent."""
from math import exp, log
from model import VOCAB, TRAIN, fit, predict


def softmax(scores):
    weights = [exp(x - max(scores)) for x in scores]
    return [w / sum(weights) for w in weights]


def step(scores, target, rate):
    p = softmax(scores)
    return [x - rate * (p[i] - (i == target)) for i, x in enumerate(scores)]


def train(steps=300, rate=1., alpha=.1):
    counts = fit(TRAIN, 1)[("is",)]
    # Fractional pseudo-counts make the optimum match the count model.
    totals = [counts[w] + alpha for w in VOCAB]
    q = [n / sum(totals) for n in totals]
    z = [0.] * len(q)
    for k in range(steps):
        p = softmax(z)
        z = [x - rate * (a-b) for x, a, b in zip(z, p, q)]
        if k in (0, 9, steps-1):
            print("Before update", k+1, "loss", -sum(b*log(a) for a,b in zip(p,q)))
    return dict(zip(VOCAB, softmax(z)))


if __name__ == "__main__":
    print(train())
    print(predict(fit(TRAIN, 1)[("is",)]))
