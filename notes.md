# Lab notebook · 01

Before touching a slider, write down your prediction.

- Which count changes when the context grows from “is” to “coffee is”?
- At T=1, what is the denominator with five possible words and α=0.1?
- Which vanishingly unlikely completions did smoothing introduce?
- Change coffee is cold to coffee is hot in TEST only. Does longer context still help? Record both losses and explain.
- What would a genuine held-out corpus have to contain?

## Derivation space

Let z be a vector of five trainable scores, one for each possible next word.
For target y, L = log(sum_j exp(z_j)) − z_y. Differentiate each term.
Hint for exercise 3: the derivative of z_y with respect to z_i is 1 if i=y and 0 otherwise.
What happens to the sum of the scores after each update?

## Run log

| Date | Commit | Prediction | Changed variable | Result | Interpretation |
|---|---|---|---|---|---|
| | | | | | |

## Paper notes

Record a section or equation, its assumptions, a reproduction idea and one unresolved question.

## Lab 02 · Can the model complete an unseen pair?

Predict the two missing endings before running embeddings.py. Every word
occurs in training. Each test pair is new. These six synthetic training
sentences define the rules of this game, including coffee always being cold.

1. With V = 8 and D = 2, count the parameters in E (V × D) and W (V × 2D).
   Which rows of E receive no gradient when only final words are predicted?
2. Write h = [E[a], E[b]], z = Wh and p = softmax(z). Starting from the
   Lab 01 loss, derive dW and dh. Trace one coordinate back to coffee.
   Compare with the central difference (L(x+ε) − L(x−ε))/(2ε) for ε = 1e-5.
3. Record mean final-word loss at 0, 10, 30 and 120 steps. Repeat with
   seeds 8 and 9. Do the axes mean the same thing across runs?
4. As a control, pool counts by subject alone. Does the verb add useful
   evidence here? Try a new split where changing the verb changes the answer.

The exact-pair baseline has no backoff. A subject-only rule also gets both
answers right. Two examples cannot establish general language understanding.
The model uses a linear output on concatenated embeddings, a simplification
of the architecture in [Bengio et al., section 2](https://www.jmlr.org/papers/v3/bengio03a.html).
There is no hidden nonlinear layer or attention. The two position contributions
add, so changing the verb shifts a given logit equally for every subject.

## Lab 03 · Can a future token change the past?

Use the vectors from Lab 02 as a probe. The sequence “coffee is tea” is
a diagnostic input. Replace tea with steam. Predict which output rows
can change before you run attention.py. Compare both mask settings.

Read [Vaswani et al., §3.2.1, equation 1 and §3.2.3](https://arxiv.org/pdf/1706.03762).
Use Q = K = V = X to isolate the operation. For row i the allowed scores
are x_i · x_j / √D for j ≤ i. Excluding later scores before softmax is
equivalent to setting them to negative infinity. Zero logits still have
positive exponential weight. Try masking after normalisation and explain
why this can leak information even if the hidden values are zero.

The output at “is” is a vector, not a next-word probability. Nothing here
trains attention projections. Without position information the final row
cannot distinguish permutations of earlier tokens. Swap the first two
words and check this experimentally. How would a positional signal help?
