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
