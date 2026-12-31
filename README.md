# JP_LLM_build_26_12_31

**Fast track** — Start with [batch backpropagation](practice_embeddings.py)
then [causal self-attention](practice_attention.py). Lab 01 is optional.

Open index.HTML locally in a browser. Use Python 3.10+ and open this folder in VSCodium.
For Lab 01, run practice.py as a file, completing one function per pass. The first assertion fails until you implement followers.
Use model.py and train.py for comparison after attempting the exercises.
Run test_lab.py for reference checks. It substitutes reference functions when testing exercise design, so run practice.py separately to check your own work.

For Lab 01 the vocabulary comes from TRAIN. Keep the same five words for comparison with the browser.
The browser reproduces the default data independently. Edits to Python do not update it.
The sample is deliberately tiny. Generation stops at an unknown context or after five new words.
The direct model uses counts. The trainable model optimises five logits for one context, equivalent to one row of a one-hot linear classifier.
There is no transformer yet.

## Working agreement

Start each change with a question and a failing check. Give hints before opening a solution.
Keep previous baselines runnable. Add a section to index.HTML, link notes, code and one primary source.
For borrowed settings record the exact upstream revision, licence, original scale, local change and reason. Keep a fixed evaluation split and report seeds.

## Lab 02 · Shared embeddings

Open index.HTML at experiment 02. Try practice_embeddings.py first, then
run embeddings.py and compare with notes.md. Run test_embeddings.py for
reference checks, including finite differences. Run practice_embeddings.py
directly to check your own answers. All scripts use the standard library.

The default run uses seed 7, 120 full-batch updates, learning rate 0.5 and
two coordinates per word. The six training and two held-out triples are
listed in embeddings.py. Only final tokens are scored. This lab uses its own
eight-word vocabulary. Run export_embeddings.py to rebuild frames.js for
the offline page after changing training settings. The plot assumes D = 2.

## Lab 03 · Causal self-attention

Implement the full head in practice_attention.py. Run attention.py for the
reference probe and test_attention.py for its checks. Both labs supply the
data handling. You can start directly with the batch update or attention.
Run python -m unittest for all reference tests. The practice files remain
deliberately incomplete and can be run separately in VSCodium.
