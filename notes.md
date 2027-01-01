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

## Labs 04–06 · A decoder that learns order

Before training, compare abc| and cba|. Both contain the same symbols.
At the separator a single attention layer without positions sees the same
multiset of keys and values. How could it choose different first answers?

- **04** · Add learned position vectors to token embeddings. Project to
  Q, K and V and split each 24-vector into three 8-dimensional heads.
  Derive the gradient of one head in practice_gpt.py. The attention
  map shows only the final query row for each generation step.
- **05** · Trace both residual paths through forward() and objective().
  For X of shape (batch, time, 24), R = X + MHA(LN(X)) and
  H = R + ReLU(LN(R) U) D. Each token is normalised independently.
  Why does the gradient of a residual sum include an identity term?
- **06** · Feed dac|ca as input and ac|cad as targets. Each position
  predicts the following character. Generation starts at dac| and feeds
  back only its own guesses. A single wrong letter fails exact match.

The first two predictions involve unknown prompt letters. Under independent
uniform sampling they alone contribute 2 ln(6) / 6 ≈ 0.597 nats per target
in expectation. This is a scale for interpreting the loss, not a strict
bound on a finite training split. The separator and reversed suffix are
deterministic. Compare mean loss with full-suffix accuracy.

Zeroing positions after training is an intervention on the same weights.
It tests reliance on positions. A separately trained control would answer
a different question. A high attention weight alone does not establish
which feature caused the prediction. Values and residual paths also matter.

Read [Vaswani et al., §§3.1–3.5](https://arxiv.org/abs/1706.03762).
Compare the original decoder with this pre-norm, decoder-only variant.
For the optimiser see [Kingma and Ba, Algorithm 1](https://arxiv.org/abs/1412.6980).

## Labs 07–09 · Predicting prose

**07. Corpus.** Lewis Carroll, [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11).
The reference UTF-8 download has SHA-256
`01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e`.
The online edition can change. Strip front and back matter, lowercase,
collapse whitespace and split before chapter XI. Learn the alphabet on
chapters I–X only. Hold XI–XII for validation. Unknown characters map
to ID zero. Each input of 64 characters predicts the next 64 shifted by one.

**08. Model.** Learn absolute positions and character embeddings of width
64. Apply two pre-norm blocks with four causal heads each, GELU, 256 hidden
units and dropout 0.1. Compare Block.forward with the manual gradients in
gpt.py. The head operation is now batched and PyTorch computes gradients.
See [Vaswani et al., §3.2](https://arxiv.org/abs/1706.03762).
Local CPU-scale settings use seed 7, window seed 23, AdamW at 0.003,
weight decay 0.01, gradient norm limit 1 and 16 windows per update.
Training selects CUDA, then MPS, then CPU. Results can vary by device.

Validation resets the context at each 64-target boundary, scoring every
character after the first exactly once. Perplexity is exp(mean negative
log probability). Compare runs only with the same alphabet and boundaries.
Validation is inspected repeatedly. It is not an independent final test.

**09. Sampling.** Holding the prompt and seed fixed, when does the model
begin repeating itself? When do words break apart? For each character,
divide logits by temperature, apply top-k, normalise and keep the shortest
descending prefix covering mass p. Renormalise and sample. The next step
sees the last 64 characters including that draw. The same seed controls
randomness but different draws rapidly lead to different contexts.
Read [Holtzman et al., §3](https://arxiv.org/abs/1904.09751).

## Lab 10 · Byte-pair encoding and training budgets

How far back can a 64-token model see? Enter prose and a plasma physics
equation in the token viewer. Move from raw bytes to all 128 merges.
The slider changes segmentation only. The validation curves represent
two trained models, one character model and one using the full merge list.

Read [Sennrich et al., §3](https://aclanthology.org/P16-1162/) for pair
merging. Our base alphabet consists of all 256 UTF-8 byte values. We allow
merges across spaces. Learn rules on chapters I–X only, with deterministic
tie breaking. Replay them in order on every new string. A token can span
words or end inside a character. Generation masks malformed UTF-8 and
reserves enough remaining draws to finish the last character.

Both runs use the Lab 08 architecture, seeds, optimiser, batch and context.
Only the embedding and readout sizes change. The 1,200 updates process
1,228,800 training targets per model, sampled with replacement. This is
one seed. The two vocabularies change the initialisation sequence, context
span, parameter count and compute. Equality of updates does not control
these other variables.

Score exactly the same validation suffix after the first character, forcing
a token boundary after it. Use the deterministic encoding of that suffix.
The score is the sum of negative natural log probabilities divided by
ln(2) times the number of UTF-8 bytes in the suffix (22,862). This measures
the code length of the chosen encoding. It does not sum probabilities over
alternative segmentations or include the cost of storing the vocabulary.
As in Lab 08, context resets at 64-target boundaries in each token stream.

| Reference CPU run | Character | Byte pairs |
|---|---:|---:|
| Parameters | 110,255 | 153,728 |
| Training tokens | 120,765 | 64,406 |
| Mean bytes per 64 tokens | 66.9 | 125.4 |
| Validation bits/byte after 600 updates | 2.551 | 2.419 |
| Validation bits/byte after 1,200 updates | 2.265 | 2.135 |

Compare 600 BPE updates with 1,200 character updates. Using corpus-average
bytes per token, these cover about 1.20 and 1.28 million target bytes
respectively. This is an approximate exposure comparison, not a matched
experiment. The ranking changes. How would you sample identical byte
spans while preserving the original context length?

<a id="lab-11"></a>
## Lab 11 · How absolute rotations encode relative position

**First prediction.** Two occurrences of the same words move four positions
to the right. Hold their projected query and key fixed. Should their
compatibility change? Distinguish renumbering from inserting four words.

### Reading from the equations into the decoder

1. Vaswani et al., [Attention Is All You Need](https://papers.nips.cc/paper/7181-attention-is-all-you-need),
   NeurIPS 2017. Compare [§3.5](https://arxiv.org/pdf/1706.03762#page=6)
   and Table 3 row E with the learned table in `Decoder.forward`.
   Addition changes the inputs to all three projections. Trace Q, K and V.
2. Shaw, Uszkoreit and Vaswani, [Self-Attention with Relative Position Representations](https://aclanthology.org/N18-2074/),
   NAACL 2018. Read equations 3–4 and §3.2. Their score includes a learned
   term for a clipped offset. Work out the indices for distances 3 and 9
   when the clipping radius is 2. This method is a reading comparison only.
3. Su et al., [RoFormer](https://doi.org/10.1016/j.neucom.2023.127063),
   Neurocomputing 568 (2024), 127063. Equation numbering below follows the
   [open manuscript, §3.2.2](https://arxiv.org/pdf/2104.09864#page=5).
   This lab borrows the rotation and frequency schedule. Our causal Alice
   decoder, corpus and training budget constitute a separate experiment.

| Manuscript | Code in text_gpt.py | Numerical check |
| --- | --- | --- |
| Eq. 14 | Block.forward projects Q, K and V and calls rotate on Q and K | A future token cannot affect prefix logits |
| Eq. 15 | rotate pairs channels 2j and 2j+1 within each head | Complex multiplication gives the same values and gradients |
| Eq. 16 | Scaled dot product after rotation | Translating both indices preserves the dot product |

### Derivation

Take two adjacent coordinates and write them as a complex number.
Multiplication by exp(i m θ) gives the pair (a cos mθ − b sin mθ,
a sin mθ + b cos mθ). Here θ = 10000^(−2j/d), d = 16 and j runs
from 0 to 7. The first pair turns once in about 6.28 positions.
The last takes roughly 19,869 positions. Compare both within our 64-token window.

For fixed projected vectors q and k the dot product is

$$
(R_m q)^T(R_n k)=q^T R_m^T R_n k=q^T R_{n-m} k.
$$

A common offset cancels because the transpose reverses a rotation.
At query m = 8 and key n = 3, the relative rotation uses −5. Check the
sign by switching the order of the vectors and reversing the displacement.
The diagram displays one plane, then sums all eight contributions and
divides by √16. The displayed probability also includes the other visible
keys through the softmax denominator. Deeper layers can encode context in
q and k. The identity alone makes no prediction about long-context quality.

### Matched runs

Use the Lab 10 byte stream, 128 merges and the same split. Copy all common
parameters for each pair, initialise dropout with seed + 1000, and draw
identical windows with seed 23. Both train for 600 updates of 16 × 64
targets. Learned positions use 64 × 64 extra weights. The original model
remains the default for loading older checkpoints.

| Initialisation seed | Learned absolute loss | Rotary loss |
| --- | ---: | ---: |
| 7 | 3.2896 | 2.9364 |
| 17 | 3.3202 | 2.9471 |

Loss is mean validation negative log-likelihood in nats per BPE token.
Both models use the same tokenisation, so this unit is comparable here.
These are two CPU runs on one book, not a significance test. Changing the
position mechanism also changes parameter count. No length extrapolation
or replication of the paper's benchmark scores is claimed.

<a id="lab-12"></a>
## Lab 12 · Do the effects of RMSNorm and SwiGLU add up?

Try predicting the fourth cell from the other three. Would replacing
LayerNorm have the same effect with either feed-forward layer?

### Read the mechanism, then trace one token

1. Zhang and Sennrich, [Root Mean Square Layer Normalization, NeurIPS 2019](https://papers.neurips.cc/paper_files/paper/2019/hash/1e8a19426224ca89e83cef47f1e7f53b-Abstract.html).
   Compare [equations 2–4](https://arxiv.org/pdf/1910.07467#page=3).
   Add a constant to all channels of one token. The centred values stay
   fixed, but the root mean square changes. In block_ops.py, rms computes
   x times the reciprocal square root of mean(x²) + 1e-5, then applies
   a learned gain. LayerNorm has a learned bias as well. The switch
   changes both pre-norms in each block and the final output norm.
2. Shazeer, [GLU Variants Improve Transformer, preprint, equations 5–6](https://arxiv.org/pdf/2002.05202#page=2).
   In SwiGLU.forward one linear operation produces two projections a and b.
   Their elementwise product SiLU(a) × b feeds the down projection. SiLU
   can be negative and can exceed one. Our projections retain biases.
3. Chowdhery et al., [PaLM, JMLR 2023, p. 7](https://jmlr.org/papers/volume24/22-1144/22-1144.pdf#page=7).
   Compare their parallel residual path with the sequential path in Block.forward.
   We keep the latter fixed. The [LLaMA paper, §2.2](https://arxiv.org/pdf/2302.13971#page=3)
   illustrates the combination of RMSNorm, SwiGLU and RoPE. This experiment
   isolates two architectural choices in a much smaller decoder.

The browser uses one real residual vector before the first feed-forward
normalisation at the last token of “alice was ”. Its shift experiment
sets gain to one and bias to zero. The separate gate experiment uses the
actual learned gain and selects the smallest, nearest-zero and largest
gate inputs of the same model. Each control perturbs one intermediate
quantity locally. Neither control retrains the model.

### Paired factorial design

Use the Lab 11 RoPE control, BPE vocabulary, chapters and training schedule.
For each seed (7, 17) match shared tensors, dropout seeds and sampled windows.
The gated matrices are initialised with seed + 2000, shared across both norms.
A GELU block has two dense weight matrices with hidden width 256. For
three gated matrices, round 2 × 256 / 3 to 171. The resulting models
differ by at most 620 parameters. Compute and wall time are not matched.

| Normalisation | FFN | Parameters | Seed 7 | Seed 17 | Mean |
|---|---|---:|---:|---:|---:|
| LayerNorm | GELU | 149632 | 2.93643 | 2.94714 | 2.94178 |
| RMSNorm | GELU | 149312 | 2.93039 | 2.94722 | 2.93881 |
| LayerNorm | SwiGLU | 149932 | 2.91926 | 2.89732 | 2.90829 |
| RMSNorm | SwiGLU | 149612 | 2.92706 | 2.92204 | 2.92455 |

Let A, B, C and D denote the four rows in order. All values are validation
losses in nats per BPE token after 600 updates. Lower is better.

- RMSNorm effect averaged over feed-forward choices = ((B−A)+(D−C))/2.
- SwiGLU effect averaged over normalisation choices = ((C−A)+(D−B))/2.
- Interaction = (D−C)−(B−A). Equivalently compare D to B+C−A.

The mean additive prediction is 2.90531. The actual combined loss is
2.92455. The positive interaction (+0.01924) means the combined gain
was smaller than the sum of the individual gains. The two interactions
were +0.01383 and +0.02464. These are descriptive estimates on two seeds
of one small corpus. A useful follow-up would repeat the comparison across
more seeds and learning rates with a separate final evaluation corpus.

<a id="lab-13-14"></a>
## Labs 13–14 · A larger decoder trained from scratch

### Published basis

Eldan and Li, [TinyStories (2023), arXiv:2305.07759](https://arxiv.org/abs/2305.07759).
Read the data generation and model experiments, then compare their scale with
our bounded sample. Their goal is coherent simple English using a restricted
domain. We use the original GPT-3.5/GPT-4 synthetic stories, with no imported weights.
The [dataset revision](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64)
reports CDLA-Sharing-1.0; provenance and license accompany the local data.
The contiguous prefixes are a reproducible convenience, not a random subset.

Public architecture reference: [TinyStories-8M config at 8612e3b](https://huggingface.co/roneneldan/TinyStories-8M/blob/8612e3b15c66ffa94eaa6ee0de5c96edd2d630af/config.json).
GPT-Neo uses width 256, eight layers, 16 heads, alternating global and
local (256) attention, maximum positions 2048, vocab 50,257, zero dropout,
GELU and initializer standard deviation 0.02. The configuration is a reference
only; we do not download its model weights or assert its optimiser settings.

Training reference: [nanoGPT Shakespeare configuration at 3adf61e](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_shakespeare_char.py)
(MIT license; numerical hyperparameters adapted, no code copied). The public
configuration specifies six blocks, six heads, width 384, context 256,
batch 64, dropout 0.2, peak learning rate 1e-3, minimum 1e-4, beta2 0.99,
100 warmup updates and 5,000 total updates. Compare these with the local choices.

| Setting | Published reference | Local |
|---|---|---|
| Width | 256 (TinyStories) | 256 |
| Blocks | 6 (nanoGPT) | 6 |
| Heads | 6 (nanoGPT) | 4 (64 channels/head) |
| Context | 256 (nanoGPT) | 256 |
| Vocabulary | 50,257 (TinyStories) | 4,096 trained byte-level BPE |
| Dropout | 0 (TinyStories) | 0 |
| FFN / position | GELU / GPT-Neo absolute | SwiGLU / RoPE, LayerNorm |
| Initialisation | 0.02 (TinyStories) | normal std 0.02; norm gain 1, bias 0 |
| Batch | 64 (nanoGPT) | 4 microbatch × 2 accumulation |
| AdamW | beta2 0.99 (nanoGPT) | betas 0.9, 0.99; decay 0.1 on matrices |
| Learning rate | 1e-3 to 1e-4, 100 warmup, 5,000 total | same |
| Gradient clipping | local choice | norm 1 |

Tie the token embedding to the output matrix. This saves 1,048,576
weights. The unique parameter count is 5,795,332. RoPE and SwiGLU reuse
our Lab 11–12 implementations; we keep LayerNorm as our previous small
experiment favoured it. No weight tensor originates from an external model.

### Data and measurements

Bounded download 8 MiB from TinyStories-train.txt and 512 KiB from
TinyStories-valid.txt. Cut at the last complete end-of-text marker, strip
outer whitespace, retain original case, deduplicate exact stories and
remove exact validation duplicates found in training. Train the byte-level
BPE on training only. An explicit EOS separates documents; packed windows
may attend across EOS, as in continuous language modelling. Data hashes,
split sizes and source revision are stored in manifest.json. The validation
metric is an estimate on eight deterministic batches sampled with replacement
from the independent validation prefix, scored in nats/token. It is not a
full validation pass or a measure of story quality.

A training update sees 4 × 2 × 256 = 2,048 target tokens. Gradient accumulation
averages two microbatch losses before clipping and stepping AdamW. Check
that it matches a larger batch when dropout is disabled. Learn the cosine
schedule from the reference config and implement it in practice_stories.py.
Resume stores weights, optimiser moments, absolute update, sampled-window
RNG, relevant device RNG, config, data and schedule identities, and history.
Checkpoint writes use a temporary file followed by atomic replacement.
The default run time is a soft session limit checked between updates.
Changing device type requires a fresh run; exact numerical reproducibility
on the same device is still subject to hardware and PyTorch version.

The benchmark measures four complete training updates after one warm-up,
including data transfer and gradient accumulation. It excludes validation,
checkpoint writing and model construction. Estimate wall time from measured
tokens/s rather than advertised floating-point throughput.

For novelty we count distinct whitespace-separated five-word sequences in a
continuation absent from the bounded training sample. This is a limited
lexical diagnostic: malformed or random text can also be novel, and we
have not audited overlap with the entire upstream dataset.

### Measured pilot (2027-01-01)

CPU, PyTorch 2.16.0+cpu, four threads. Benchmark four updates after warmup:
3,129 target tokens/s (2.618 s measured). The initial separate benchmark
measured 2,393 target tokens/s. The variation motivates measuring again
on the local machine. The three-minute training session completed 335
updates (686,080 sampled targets). Validation loss fell from 8.35086 to
3.52356 nats/token (perplexity about 33.9). Corpus size 2,070,559 training
tokens from 9,562 stories; validation 128,610 tokens from 640 stories.
The 5,000-update schedule remains intact. At the second measured throughput,
the 10.24M-target schedule takes approximately 55 minutes excluding overhead
on this CPU, with no promise of coherent stories at that budget.

For the rabbit-on-the-moon prompt, 58 of 67 distinct five-word continuation
sequences were absent from the sample. The model produced readable local
phrases but drifted to other characters and an unrelated park. The result
does not establish compositional generalisation or independence from
memorisation. See the other two actual sampled outputs in index.HTML.
