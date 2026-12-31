"""Run after each exercise. Replace each pass with your implementation."""
from math import exp, log, isclose
from collections import Counter


def followers(sentences, prefix):
    # 1. Return a Counter of words immediately following this tuple.
    # Slide a window through each sentence. Include repeated matches.
    pass


def softmax(scores):
    # 2. Subtract the largest score, exponentiate and normalise.
    pass


def step(scores, target, rate):
    # 3. Return new scores after one gradient step on -log p[target].
    # Derive the gradient first. See notes.md for a hint.
    pass


def check():
    lines = ["a is x is x", "b is y"]
    assert followers(lines, ("is",)) == Counter(x=2, y=1), "Exercise 1a"
    assert followers(lines, ("a","is")) == Counter(x=1), "Exercise 1b"
    assert followers(lines, ("x","b")) == Counter(), "Sentence boundary"
    print("1 passed")
    p = softmax([1000, 1000 + log(3)])
    assert p and isclose(p[1], .75) and isclose(sum(p), 1), "Exercise 2"
    print("2 passed")
    z = step([0., 0.], 1, .2)
    assert z and isclose(z[0], -.1) and isclose(z[1], .1), "Exercise 3"
    print("3 passed. Try training on three hot targets for every cold one.")


if __name__ == "__main__":
    check()
