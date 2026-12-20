# Milestone 5: report material, explained

## What was added

| File | What it is |
|---|---|
| `docs/figures/architecture.mmd` | Mermaid source of the system diagram (Fig. 1). Edit this, not the PNG. |
| `docs/figures/architecture.png` | Rendered diagram, 2× scale, white background. |
| `docs/make_figures.py` | One command that rebuilds every report table and collects every figure from saved results. It runs no model. |
| `docs/figures/tables/t1…t7.{md,csv,tex}` | Report tables in three formats: `.tex` for the IEEE LaTeX template (booktabs), `.md` for reading, `.csv` for Word or Sheets. |
| `docs/figures/p1_*.png`, `p3_qlora_loss.png` | Loss curves copied from the phase result folders, so all figures sit in one place. |
| `docs/report_outline.md` | IEEE outline: page budget, figures, tables, numbers and sources per section. **No prose**; you write it. |
| `README.md` | Final: setup, API key, data, one block of commands per phase, a table mapping every report item to its producing script, citations. |

## How `make_figures.py` works
1. **Tables.** Each `t*` function reads one result file (named in the table's caption as its source), formats the numbers to 3 decimals, and writes `.md`, `.csv` and `.tex`.
   - `to_tex()` is a 15-line booktabs writer. It escapes `_`, `&`, `%` and `#`, which would otherwise break LaTeX.
   - It doesn't use `DataFrame.to_latex`, so it needs no extra dependency, and each line can be explained.
2. **Figures.** `copy_plots()` copies the loss curves and confusion matrix written by the training scripts.
3. **Diagram.** `render_diagram()` runs mermaid-cli through `npx`, using the local Chrome (`PUPPETEER_SKIP_DOWNLOAD`, so no 150 MB browser download).
   - Without Node or Chrome it prints a hint: paste the `.mmd` file into mermaid.live.

The rule behind it: **every number in the report traces to a file, and every file traces to a script.** If a result changes (for example, after hand-verifying the benchmark), rerun the phase script and then `make_figures.py`, and the tables update.

## Diagram design notes
- The layout is left to right, with the online path drawn top to bottom inside its own box.
- Mermaid ignores a subgraph's own `direction` when its nodes link to nodes outside it. So the boxes are linked to each other ("FAISS + BM25 indexes", "trained adapter") rather than node to node. Our first version came out 5,400 px tall because of this.
- Colours encode roles: grey = data stores, red = guardrails, blue = models, orange = fine-tuning, green = outputs. Say this in the figure caption.

## What still needs a human before submitting
The outline marks every such number with **[CHECK]**:
1. **Benchmark verification** (0/50 so far): `python eval/review_benchmark.py --export`, check the rows, then `--import`. Then re-run the evaluations with `--verified-only` if any items are dropped.
2. **Val-split verification** (5/71 so far; 4 labels corrected): `phase3_peft/data/val_review.csv`, then `python phase3_peft/review_val.py`. The handout requires this ("manually verify a validation split").
3. ~~LoRA judge score~~: done (4.17 → 4.60, both runs scored by gemini-3.1-flash-lite).
4. `eval/review_priority.md` lists which benchmark and val rows to check first (both models disagree with the gold label).

## Viva questions

**Q1. Your benchmark eligibility gain is +2.6 points. Is the fine-tuning worthless?**
No. Eligibility on the 38 answerable questions is one metric. Refusal accuracy (0.75 → 0.92), citation precision (0.83 → 0.91) and NLI-contradicted claims (10.5% → 2.2%) all moved clearly. On the 71-example val split, accuracy rose 0.59 → 0.82 with p = 0.0001. The benchmark number is small because 14 of its 38 answerable questions are Conditional, the one label the adapter didn't learn.

**Q2. Why McNemar and not a t-test or comparing two accuracies?**
Both systems answer the *same* questions, so the data are paired. The only informative questions are the ones whose outcome changed: 5 fixed vs 2 broken. If LoRA made no difference, each change would be fixed or broken with probability 0.5, so the count follows a binomial distribution. The exact two-sided p-value is P(≤ 2 of 7) × 2 = 0.45. A two-sample test would ignore the pairing and treat unchanged questions as evidence.

**Q3. Why report the val split at all, when its labels are LLM-drafted?**
It answers a different question: did the adapter learn its training distribution? The benchmark asks whether that transfers to hard edge cases. The val labels went through the same cross-check pipeline as training, and we say clearly that they are unverified. Hand-verifying them is a stated to-do.

**Q4. Why is the architecture diagram a Mermaid file instead of a drawing?**
It is plain text in git, so changes show up as diffs and it re-renders in one command. The handout accepts "draw.io or Mermaid source + PNG". It also keeps the diagram honest: the numbers in the boxes (0.745, RRF k = 60, r = 16) are the same ones in the configs.

**Q5. If you had one more week, what would you change first?**
In this order:
1. Hand-verify both label sets, since every number depends on them.
2. Put `conditions` before `eligibility` in the target JSON and retrain, which addresses the Conditional gap.
3. Add a country/product metadata filter (B041).
4. Merge the adapter to remove the +2.6 s latency.
