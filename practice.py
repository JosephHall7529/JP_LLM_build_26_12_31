"""Run after each exercise. Replace each pass with your implementation."""
# Labs 13–14: practice_stories.py implements the learning schedule and accumulated gradient.
# Lab 12: implement RMSNorm, SwiGLU and their signed interaction in practice_blocks.py.
# Lab 11: derive RoFormer equations 14–16 and implement them in practice_rope.py.
# Lab 10: implement the BPE learner in practice_bpe.py and train both tokenisations.
# For natural language, run generate_text.py with trained weights and open practice_text.py.
# For the trainable transformer, run gpt.py and then open practice_gpt.py.
# Fast track: open practice_embeddings.py for full-batch backpropagation,
# then practice_attention.py for causal self-attention. Both run independently.
# Only standard-library tools are needed. exp and log implement the
# mathematical functions e^x and ln(x); isclose compares floating-point
# results approximately. Counter stores integer frequencies by key.
from math import exp, log, isclose
from collections import Counter


def followers(sentences, prefix):
    # EXERCISE 1 — Learn a conditional next-token distribution from counts.
    #
    # A language model estimates P(next token | context). Here each
    # whitespace-separated word is a token, and the context is a fixed
    # sequence of preceding tokens (an n-gram context).
    #
    # Inputs:
    #   sentences: list of strings, each representing a separate sentence.
    #   prefix: non-empty tuple of strings, e.g. ("coffee", "is").
    # Output:
    #   Counter mapping each observed following word to its frequency.
    #   Return an empty Counter if there are no matches with a next word.
    #
    # Example: ["plasma is hot", "plasma is hot", "coffee is cold"]
    # with prefix ("is",) should give Counter(hot=2, cold=1).
    # These counts imply empirical probabilities 2/3 and 1/3 respectively.
    # This function returns counts, not probabilities.
    #
    # Approach:
    #   - Split each sentence separately into words using str.split().
    #   - Let k be the number of words in prefix. Consider every window
    #     of k consecutive words for which a following word exists.
    #   - Compare the window with prefix (remember that a list and a
    #     tuple are different types in Python).
    #   - Accumulate the following word for every match, including repeats.
    # Never join sentences: that would invent contexts across boundaries.
    #
    # Investigate: compare ("is",) with ("coffee", "is"). How does
    # increasing context length affect ambiguity and available evidence?
    # Related implementation: model.py, fit().
    pass


def softmax(scores):
    # EXERCISE 2 — Convert logits into a categorical probability distribution.
    #
    # A logit is an unconstrained real-valued score. A language model
    # produces one score per vocabulary token before assigning probabilities.
    #
    # Input: scores, a non-empty list of finite real numbers (length V).
    # Output: a list of V probabilities in the original token order.
    #
    # Mathematics: p_i = exp(z_i) / sum_j exp(z_j).
    # Every probability is positive in exact arithmetic and their sum is 1.
    # A larger logit implies a larger probability, but a logit itself
    # is not a probability.
    #
    # Numerical issue: exp(1000) overflows in ordinary Python floats.
    # Softmax is invariant under adding the same constant to every logit.
    # Use this property to shift the largest score to zero before
    # exponentiating. The denominator must include ALL shifted weights.
    #
    # Example: scores = [0, log(3)] -> probabilities = [0.25, 0.75].
    # Adding 1000 to both scores should give the same result.
    #
    # Investigate: compare [0, 0], [0, 1] and [0, 10]. Explain why
    # increasing the difference between logits concentrates probability.
    # Related implementation: train.py, softmax(); model.py, predict().
    pass


def step(scores, target, rate):
    # EXERCISE 3 — Learn logits through gradient descent.
    #
    # Instead of estimating probabilities directly from counts, treat
    # the logits as adjustable model parameters and optimise them using
    # an observed next token. This is a miniature version of the
    # next-token training objective used in neural language models.
    #
    # Inputs:
    #   scores: list of V finite real-valued logits (current parameters).
    #   target: integer index of the observed token, from 0 to V-1.
    #   rate: positive learning rate controlling the update magnitude.
    # Output: a new list of V updated logits; leave scores unchanged.
    #
    # For one observed token y, the negative log-likelihood is
    # L(z, y) = -log(p_y) = log(sum_j exp(z_j)) - z_y.
    # A gradient descent update has the form
    # z_i(new) = z_i(old) - rate * dL/dz_i.
    #
    # Derive dL/dz_i on paper using the chain rule. Differentiate the
    # log-sum-exp term and the target logit separately. The derivative
    # of z_y with respect to z_i is 1 when i == y and 0 otherwise.
    # See notes.md for derivation space.
    #
    # Reuse softmax() from exercise 2. Compute probabilities from the
    # original scores once, so all components use the same old state.
    # Do not update scores sequentially in place.
    #
    # Example: scores=[0., 0.], target=1, rate=0.2.
    # Initially both probabilities are 0.5. After one update the
    # logits should be [-0.1, 0.1], favouring the observed token.
    #
    # Investigate: repeat updates with target 1 and monitor -log(p[1]).
    # Then alternate targets in a 3:1 ratio and compare the learned
    # probabilities with empirical frequencies. A constant learning rate
    # with individual examples can cause fluctuations around the optimum.
    # Related implementation: train.py, step() and train().
    pass


def check():
    # Run this file after implementing each exercise. Assertions stop at
    # the first failing check, so later unfinished exercises may still fail.
    # The tests are examples of the contract, not exhaustive validation.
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
