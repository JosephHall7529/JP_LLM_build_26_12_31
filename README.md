# JP_LLM_build_26_12_31

## Set up with uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) once.
On macOS with Homebrew, run `brew install uv`. In the repository root, choose one setup.

| Labs | Command |
| --- | --- |
| All labs, including text generation on CPU or Apple Silicon | `uv sync --locked --extra text` |
| Labs 01–06 only, with NumPy | `uv sync --locked` |
| All labs on Linux with a compatible NVIDIA driver and CUDA-enabled PyTorch from PyPI | `uv sync --locked --extra cuda` |

The project selects Python 3.12 by default. uv creates .venv and installs the versions in uv.lock.
In VSCodium, open the repository folder and choose **Python → Select Interpreter** from the command palette.
Select `.venv/bin/python` on macOS or Linux, or `.venv\Scripts\python.exe` on Windows.
Run files with the editor's **Run Python File** command. No manual activation is needed.

After pulling changes, repeat your chosen sync command. A plain sync removes optional packages.
Use one of text or cuda at a time. For a terminal check, run
`uv run --locked --extra text python -m unittest` or use the matching extra for your setup.
The lightweight setup skips the PyTorch tests. Use `uv add` for new dependencies
and commit both pyproject.toml and uv.lock.

## Labs 13–14 · Train a TinyStories GPT

Use `uv sync --locked --extra text --extra stories` (or replace text with cuda).
Select the same .venv interpreter in VSCodium. No pretrained weights are loaded.

- **Resume the pilot:** extract the supplied Lab13_14_pilot.zip in the repository root.
  It contains story_data/ and story_run/, stopped at update 335. Set DEVICE = 'cpu' in story_train.py to
  resume the CPU run, or use a new run directory for a fresh accelerator run.
  Running story_train.py benchmarks first, then continues the checkpoint for
  SESSION_SECONDS (default 180). The optimiser schedule and sampled-window stream
  continue at the saved update. Do not mix the pilot tokenizer with another run.
- **Fresh training:** run [story_data.py](story_data.py) to fetch bounded prefixes
  from the pinned TinyStories train and validation files. This fits the tokenizer
  and packs tokens into arrays. Run [story_train.py](story_train.py) to benchmark
  and train. Use a fresh run directory if changing data or configuration.
- **Generate:** edit PROMPT in [story_generate.py](story_generate.py) and run it.
  The terminal shows the continuation and the novel five-word-gram count relative
  to our training sample. [story_export.py](story_export.py) refreshes Lab 13–14
  in index.HTML using the trained checkpoint.
- **Practice:** [practice_stories.py](practice_stories.py) implements cosine
  scheduling and gradient accumulation. Both enter the actual GPT training loop,
  with independent checkpoints. [test_stories.py](test_stories.py) checks data,
  resume equivalence, causality and parameter count.

The original 12 labs and uv extras remain independent. See
[the detailed methods and upstream settings](notes.md#lab-13-14).
## Lab 12 · Do RMSNorm and SwiGLU help each other?

Open [index.HTML](index.HTML#blocks) locally, choose **12 RMSNorm × SwiGLU**
and compare the two seeds. The saved results work offline. For Python use
the same uv text or cuda environment as Labs 07–11.

- Run [generate_blocks.py](generate_blocks.py) with the four seed 7 checkpoints in this directory. Change SEED to 17 for the second set.
- Run [compare_blocks.py](compare_blocks.py) to train all eight models. This refreshes block_runs.js and replaces the lab12 checkpoints. Run [export_blocks.py](export_blocks.py) afterwards to refresh block_probe.js. Reload the page.
- Implement [practice_blocks.py](practice_blocks.py). It checks your operations and their gradients, then trains with them in practice_runs/. Try the signed interaction before inspecting [the reference](block_ops.py).
- See [the methods and papers](notes.md#lab-12) and [the offline tests](test_factorial.py). The decoder accepts independent rmsnorm and swiglu flags. Both default to false for compatibility.

## Lab 11 · Rotary position embeddings

Open index.HTML locally and select **11 RoPE**. The arrow diagram and paired
results use saved data. The **Paper guide** links each mechanism to a specific
passage, a code location and a question. See [the notebook](notes.md#lab-11)
for derivations, sources and limitations.

1. Run [practice_rope.py](practice_rope.py) after implementing the rotation. It checks values and gradients before training in practice_runs/.
2. Run [compare_positions.py](compare_positions.py) for the reference experiment. It trains four BPE models and refreshes position_runs.js. Run [export_positions.py](export_positions.py) to refresh the diagram from seed 7.
3. Run [generate_positions.py](generate_positions.py) with the two seed 7 checkpoints beside it. Edit SEED or PROMPT to compare samples.
4. See [the decoder](text_gpt.py), [the checks](test_rope.py) and [the published RoFormer paper](https://doi.org/10.1016/j.neucom.2023.127063).

## Lab 10 · Does a shorter sequence make prediction easier?

Open [index.HTML](index.HTML#tokens) locally. The saved training curves and merge
rules work offline. For Python, use the same uv text or cuda environment as Labs 07–09.

- Run [compare_tokens.py](compare_tokens.py) to fit a vocabulary and train two fresh GPTs on the Alice split. The first run uses the same book download as Lab 07. It replaces lab10_character.pt, lab10_bpe.pt and token_runs.js, leaving alice_gpt.pt intact.
- Run [generate_tokens.py](generate_tokens.py) with both Lab 10 checkpoints beside it. Edit PROMPT in VSCodium. A fixed number of tokens gives different lengths of text.
- Implement [practice_bpe.py](practice_bpe.py). The checks use your learner and the training run writes to practice_runs/. See [the methods](notes.md) and [tests](test_bpe.py).

## Generate prose (Labs 07–09)

Open index.HTML locally for saved examples.

- **With weights** — Put alice_gpt.pt beside [generate_text.py](generate_text.py), edit PROMPT and run the file. No corpus download is needed.
- **From scratch** — Run [text_gpt.py](text_gpt.py). The first run downloads [Project Gutenberg ebook 11](https://www.gutenberg.org/cache/epub/11/pg11.txt) as alice.txt. For offline training save that UTF-8 file here beforehand. Training replaces alice_gpt.pt after 4,000 updates. It contains inference weights, architecture, vocabulary, source digest and validation history. It does not store optimiser state.
- **Practice** — Replace the sampler in [practice_text.py](practice_text.py). Run it to test the policy and generate from the trained model.
- **Reproduce** — Run [export_text.py](export_text.py) after training and reload index.HTML. Run [test_text.py](test_text.py) for offline checks. See [notes.md](notes.md) for the split and hyperparameters.

## Train the reversal decoder (Labs 04–06)

In VSCodium, run these as Python files. No command-line arguments are needed.

1. [gpt.py](gpt.py) trains from scratch and replaces reverse_gpt.npz next to the script.
2. [generate.py](generate.py) loads those weights. Edit PROMPT to any three letters from abcdef followed by |.
3. [practice_gpt.py](practice_gpt.py) plugs your own multi-head attention and backward pass into the same model. It checks all parameter gradients and trains in memory, leaving the saved model intact.
4. [export_gpt.py](export_gpt.py) refreshes decoder.js from the checkpoint. Open index.HTML locally to inspect per-head predictions. A default trace is included.
5. [test_gpt.py](test_gpt.py) checks prefix causality, gradients, position removal, training, checkpoint reload and the exercise interface.

This is a small character language model for a controlled task. It has a single pre-norm decoder block, three attention heads, width 24, a 96-unit ReLU layer, learned absolute positions and a six-token context. All seven parameter arrays are trained from scratch. No pretrained weights. The local checkpoint stores inference weights only.

The fixed split (seed 19) uses 180 training triples and 36 held-out triples. Initialisation uses seed 7 and minibatch sampling uses seed 23. Adam runs 250 updates with batches of 32 and learning rate 0.005. See [the experiment notes](notes.md) for what the loss measures.

## Earlier experiments
**Fast track** — Start with [batch backpropagation](practice_embeddings.py)
then [causal self-attention](practice_attention.py). Lab 01 is optional.

Open index.HTML locally in a browser. Open this folder in VSCodium.
For Lab 01, run practice.py as a file, completing one function per pass. The first assertion fails until you implement followers.
Use model.py and train.py for comparison after attempting the exercises.
Run test_lab.py for reference checks. It substitutes reference functions when testing exercise design, so run practice.py separately to check your own work.

For Lab 01 the vocabulary comes from TRAIN. Keep the same five words for comparison with the browser.
The browser reproduces the default data independently. Edits to Python do not update it.
The sample is deliberately tiny. Generation stops at an unknown context or after five new words.
The direct model uses counts. The trainable model optimises five logits for one context, equivalent to one row of a one-hot linear classifier.
The full decoder is in gpt.py.

## Working agreement

Start each change with a question and a failing check. Give hints before opening a solution.
Keep previous baselines runnable. Add a section to index.HTML, link notes, code and one primary source.
For borrowed settings record the exact upstream revision, licence, original scale, local change and reason. Keep a fixed evaluation split and report seeds.

## Lab 02 · Shared embeddings

Open index.HTML at experiment 02. Try practice_embeddings.py first, then
run embeddings.py and compare with notes.md. Run test_embeddings.py for
reference checks, including finite differences. Run practice_embeddings.py
directly to check your own answers. Labs 01–03 use only the standard library.

The default run uses seed 7, 120 full-batch updates, learning rate 0.5 and
two coordinates per word. The six training and two held-out triples are
listed in embeddings.py. Only final tokens are scored. This lab uses its own
eight-word vocabulary. Run export_embeddings.py to rebuild frames.js for
the offline page after changing training settings. The plot assumes D = 2.

## Lab 03 · Causal self-attention

Implement the full head in practice_attention.py. Run attention.py for the
reference probe and test_attention.py for its checks. Both labs supply the
data handling. You can start directly with the batch update or attention.
Use the test command above for all reference tests. The practice files remain
deliberately incomplete and can be run separately in VSCodium.
