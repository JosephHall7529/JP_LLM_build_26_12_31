# JP_LLM_build_26_12_31

Open index.HTML locally in a browser. Use Python 3.10+ and open this folder in VSCodium.
Run practice.py as a file, completing one function per pass. The first assertion fails until you implement followers.
Use model.py and train.py for comparison after attempting the exercises.
Run test_lab.py for reference checks. It substitutes reference functions when testing exercise design, so run practice.py separately to check your own work.

The vocabulary comes from TRAIN. Keep the same five words for comparison with the browser.
The browser reproduces the default data independently. Edits to Python do not update it.
The sample is deliberately tiny. Generation stops at an unknown context or after five new words.
The direct model uses counts. The trainable model optimises five logits for one context, equivalent to one row of a one-hot linear classifier.
There is no transformer yet.

## Working agreement

Start each change with a question and a failing check. Give hints before opening a solution.
Keep previous baselines runnable. Add a section to index.HTML, link notes, code and one primary source.
For borrowed settings record the exact upstream revision, licence, original scale, local change and reason. Keep a fixed evaluation split and report seeds.
