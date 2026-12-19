# Phase 3: QLoRA fine-tuning, explained

**Owner:** Member C (Phase 3 + dataset)
**Code:** `phase3_peft/`, `eval/compare_base_vs_lora.py`, `notebooks/phase3_colab.ipynb`

## 1. Why fine-tune at all?

Phase 2 showed that **retrieval is not the bottleneck**. Recall@5 is 0.974, and in 16 of the 19 wrong answers the gold chunk was ranked first. The failures are in how the 1.5B generator *uses* the context (see `eval/error_analysis.md`):

- **It never outputs `Conditional`:** 0 of 14 Conditional questions; "subject to sole discretion" becomes "No".
- **It flips polarity:** it follows the general rule and misses the exception that overrides it.
- **It answers unanswerable questions** from pre-training knowledge, including a hallucinated phone number.
- **Its label disagrees with its own answer text.**

These are **behaviour** problems: the model knows the words but not the task's conventions. Prompting already tried and failed (the key-order experiment). Behaviour problems are what supervised fine-tuning is good at, so we fine-tune the generator **on the exact input it sees at inference time**: the system prompt plus the question plus the 5 chunks our own retriever returns.

We do *not* fine-tune to add knowledge. The policies stay in the retrieved context, so the model can still be updated by re-indexing. Fine-tuning only teaches it how to read and label the context.

## 2. The dataset (`phase3_peft/build_dataset.py`)

```
stage 1 questions   Gemini reads each document's chunks -> new questions of 4 types
                    (normal 30%, conditional 30%, multi-clause 20%, unanswerable 20%),
                    told to avoid the benchmark/dev questions of that document
                    + 70 out-of-scope questions (40 unrelated, 30 personal legal advice)
stage 2 targets     OUR hybrid retriever gets the top-5 chunks for each question (same as inference)
                    -> Gemini writes the target JSON from ONLY those chunks
stage 3 crosscheck  a second, independent Gemini pass labels eligibility from the same chunks
stage 3b tiebreak   where draft and cross-check disagree (25%, mostly Conditional vs Yes), a third vote with a
                    stricter rubric; a target is kept only if 2 of the 3 votes agree with it
stage 4 build       schema check (same pydantic Answer as Phase 2), citations must be a subset of the
                    example's own context IDs, blank answers fixed/dropped, near-duplicate check vs
                    benchmark + dev, stratified val split
```

Design choices worth defending in the viva:

- **The context comes from our retriever, not the "right" chunk.** At inference the model sometimes gets imperfect context. Training on real retriever output teaches it to say "Insufficient evidence" when the top 5 don't contain the answer, which is exactly the failure in Case 4.
- **The cross-check is label noise control.** One LLM pass is wrong maybe 10–15% of the time, and two independent passes rarely make the same mistake.
  - The draft and the cross-check disagreed on 155 of 612 targets. 85 of those were Conditional vs Yes, the very boundary the base model gets wrong.
  - Dropping all of them would have removed the examples we need most, so a **third vote with a stricter rubric** decides. A target is kept only if 2 of the 3 votes back it: 46 rescued, 106 dropped.
- **The overlap check guards against benchmark leakage.** A training question is dropped if its bge cosine similarity to any benchmark or dev question is ≥ 0.92, or its character similarity is ≥ 0.80. The closest kept pairs are listed in `data/report.md`, so a reader can see the threshold is strict enough. Training questions can come from the same *documents* as the benchmark (unavoidable with 26 docs) but are not the same *questions*.
- **Out-of-scope targets are fixed refusal texts**, not LLM-generated, so the refusal wording is consistent.
  - The regex in `guardrails.py` catches most personal-legal-advice questions before the model runs.
  - The model is trained to refuse anyway, as a second line of defence for phrasings the regex misses ("Can I sue my grocery store for…").
  - The regex was widened in M3 and re-checked: it wrongly refuses 0 of 1,145 answerable questions.
- **Validation split:** 71 examples, stratified by type, exported to `data/val_review.csv` for hand checking (section 8).

**Our dataset** (`phase3_peft/data/report.md`):

| | train | val |
|---|---|---|
| examples | 469 | 71 |
| types | normal 138, conditional 129, unanswerable 92, out-of-scope 57, multi-clause 53 | 21 / 19 / 14 / 9 / 8 |
| eligibility | Insufficient 143, Yes 138, Conditional 106, No 82 | 23 / 28 / 10 / 10 |

- All 26 documents are covered.
- 30 questions were dropped as near-duplicates of benchmark or dev questions; the closest one kept has cosine 0.919.
- 42 unanswerable targets had a blank answer from the drafter and were given a standard sentence.
- Prompts average 1,250 tokens (max 1,731) and answers 92 tokens (max 226), so answer tokens are **6.9%** of all tokens.

## 3. LoRA in one equation

For a frozen weight matrix W (d_out × d_in), LoRA learns a low-rank update:

```
h = W x + (alpha / r) * B (A x)          A: (r x d_in)   B: (d_out x r)   r << d
      ^ frozen        ^ trainable         A ~ small random,  B = 0 at start -> training starts exactly at the base model
```

- **Why low rank?** The weight *change* needed to adapt a pretrained model to a narrow task has low "intrinsic rank". A rank-16 update has 16·(d_in + d_out) parameters instead of d_in·d_out.
- **alpha / r** is a scaling factor. With alpha = 2r (32 / 16) the update size stays comparable when r changes, so the learning rate need not be retuned for the r = 8 ablation.
- **Target modules:** all 7 linear layers in every block: attention `q, k, v, o` and the MLP `gate, up, down`. Adapting the MLP as well helps behaviour and format learning more than attention alone.
- **After training**, `B A` can be merged into W, so inference is no slower. We keep it separate (a 70 MB adapter file) so Base and LoRA can be switched in the demo.

**Trainable parameters**, from `get_peft_model`, computed exactly for Qwen2.5-1.5B:

| r | trainable | base (frozen) | % |
|---|---|---|---|
| 8 | 9,232,384 | 1,543,714,304 | 0.60 % |
| 16 | 18,464,768 | 1,543,714,304 | 1.18 % |

When run on Colab, the log reports a smaller "total", because bitsandbytes stores two 4-bit weights in one int8 element. The trainable count is unaffected.

## 4. The "Q" in QLoRA

QLoRA (Dettmers et al., 2023) makes LoRA fit on small GPUs by storing the **frozen** base in 4 bits:

| piece | what it does | our setting |
|---|---|---|
| **NF4** (4-bit NormalFloat) | 16 quantisation levels placed at quantiles of a normal distribution, because pretrained weights are roughly normal; this loses less information than evenly spaced int4 | `bnb_4bit_quant_type: nf4` |
| **Block-wise scales** | each block of 64 weights has its own absmax scale, so one outlier only affects its block | (bitsandbytes default) |
| **Double quantisation** | the scales themselves are quantised to 8-bit, saving about 0.37 bits per parameter | `bnb_4bit_use_double_quant: true` |
| **Compute dtype** | weights are de-quantised to fp16 on the fly for each matmul; the LoRA path is computed in higher precision | `float16` (a T4 has no bfloat16) |
| **Paged optimizer** | optimizer states can spill to CPU RAM on memory spikes instead of crashing | `optim: paged_adamw_8bit` |

Gradients flow *through* the frozen 4-bit weights into A and B. Nothing 4-bit is ever updated.

Memory on the T4: about 1.2 GB for 4-bit weights, about 0.2 GB for the adapter plus its Adam state, and the activations for a 2 × 2,048-token batch. Gradient checkpointing keeps the activations small: activations are recomputed in the backward pass instead of being stored, costing about 30% more time for a lot less memory.

**At inference** we load the base in fp16 and put the adapter on top (`generate.py`). The adapter was trained against the 4-bit base, so this is a tiny mismatch. It is standard practice, and the comparison is still fair because the base run uses the same fp16 weights.

## 5. Loss masking: train on the answer only

Each example is stored as `{"prompt": [system, user], "completion": [assistant]}`. TRL's `SFTTrainer` renders it with Qwen's chat template and, because of `completion_only_loss=True`, sets the label to **-100** (ignored by cross-entropy) for every prompt token:

```
<|im_start|>system ... rules ...<|im_end|>               labels = -100
<|im_start|>user Question ... [D23_S9_C4] ...<|im_end|>  labels = -100   (~1,300 tokens)
<|im_start|>assistant {"question_intent": ... }<|im_end|> labels = token ids  (~100 tokens)  <- loss here only
```

**Why mask:**
- Without masking, about 93% of the loss (prompt tokens are 93.1% of all tokens in our data) would be on *copying the policy text and the system prompt*. That is wasted capacity, and it could make the model memorise the corpus.
- With masking, all the learning signal goes to *producing the right JSON given the context*.

`train_qlora.py` prints a **masking check** before training. It shows how many tokens carry loss and decodes them, so you can see that the loss starts at `{"question_intent"`.

## 6. Hyperparameters (`phase3_peft/configs/qlora.yaml`)

| | value | why |
|---|---|---|
| r / alpha / dropout | 16 / 32 / 0.05 | standard QLoRA settings; the dropout regularises the small dataset |
| learning rate | 2e-4, cosine, 3% warmup | LoRA needs a higher LR than full fine-tuning (only small matrices move) |
| epochs | 2 | 469 training examples (≈ 59 optimizer steps); a 3rd epoch tends to overfit the target wording (watch the val loss) |
| batch | 2 × grad-accum 8 = 16 effective | fits 2,048-token sequences on a T4 |
| max length | 2,048 | prompt with 5 chunks is about 1.4k tokens, plus the answer |
| max grad norm | 0.3 | QLoRA-paper default; stabilises fp16 |
| seed | 462 | fixed for data split, LoRA init and the data order |

Everything is written to `phase3_peft/adapter/train_log.json`, together with the trainable %, the train time, the final val loss and the full loss history. `loss_curve.png` plots train and val loss.

## 7. How the comparison is kept fair

`eval/compare_base_vs_lora.py` compares two runs of the *same* `eval/evaluate.py`:
- Same benchmark (50 questions) and same retriever (hybrid, bge, 256/32), k = 5, threshold 0.745.
- Same GPU and decoding settings (greedy, max 400 new tokens).
- **Only `--adapter` differs.** The script warns if any other setting differs.

Outputs:
- `eval/results/base_vs_lora.md`: the table, per-category accuracy and per-question *flips* (questions that LoRA fixed or broke).
- `docs/figures/base_vs_lora.png` and `base_vs_lora_confusion.png`.

**What to expect:**
- Expected improvements: Conditional recall, the missed-exception rate, and fallback accuracy on unanswerable questions.
- Expected to stay the same: false fallbacks (B007 is a retrieval/threshold problem that the model never sees), and Recall@k (retrieval is identical).

**Possible regressions to look for:** over-predicting Conditional, or more Insufficient-evidence answers on answerable questions. Report whatever happens; a regression with a clear root cause is a good error-analysis case.

**Caveat:** with 50 questions, one question is 2 points of accuracy (2.6 points on the 38 answerable). A difference of 1–2 questions is noise. Report the flips table, not just the headline number.

## 8. Reviewing the validation split (Member C, plus one other member for a second opinion)

1. Open `phase3_peft/data/val_review.csv` in Excel or Google Sheets. The `cited_text` column shows the chunks the target cites.
2. For each row, check:
   - Is the eligibility right *according to the cited text only*?
   - Does `conditions` list every exception?
   - Is each citation really the source?
   - Is the answer free of facts that are not in the text?
3. Fix anything wrong directly in the cells. Separate conditions with ` || ` and citations with spaces.
4. Put `TRUE` in `verified` and your name in `reviewer`.
5. Run `python phase3_peft/review_val.py`. This re-validates every row, updates `val.jsonl` and records which rows were verified (and what changed) in `data/val_review_log.json`.

Do this **before** the final training run, so the val loss is measured on clean labels. Report "N/71 verified, M corrected" in the report.

## 9. Commands

```bash
# local (needs GEMINI_API_KEY in .env, ~30-40 min because of the free-tier rate limit; resumable)
python phase3_peft/build_dataset.py --all          # stages: questions, targets, crosscheck, tiebreak, build
python phase3_peft/review_val.py                      # after the hand review

# local smoke test of the training code (CPU, tiny random model, ~1 min)
python phase3_peft/train_qlora.py --model <tiny-model-dir> --no-4bit --max-steps 3 --out /tmp/x

# Colab T4: notebooks/phase3_colab.ipynb, or
python phase3_peft/train_qlora.py                                     # -> phase3_peft/adapter
python eval/evaluate.py --run base_hybrid_k5
python eval/evaluate.py --run lora_hybrid_k5 --adapter phase3_peft/adapter
python phase3_peft/train_qlora.py --r 8 --out adapter_r8              # optional ablation
python eval/evaluate.py --run lora_r8_hybrid_k5 --adapter phase3_peft/adapter_r8
python eval/compare_base_vs_lora.py [--extra lora_r8_hybrid_k5]

# back on the laptop: add judge scores, then redo the comparison
python eval/evaluate.py --run lora_hybrid_k5 --rescore --judge
python eval/compare_base_vs_lora.py
```

## 10. Viva questions

**Q1. What is the difference between LoRA and QLoRA?**
LoRA freezes the base and trains low-rank matrices A and B added to selected weights. QLoRA does the same, but stores the frozen base in 4-bit NF4 with double quantisation and uses paged optimizers. That is what lets a 1.5B model (or a 7B one) train on a 16 GB T4. The trainable part (A, B) is identical in both.

**Q2. Why is B initialised to zero?**
So that B·A = 0 at step 0: the model starts exactly at the base model and training only moves it from there. If both were random, the first forward pass would add noise to every layer.

**Q3. What does alpha do, and why alpha = 2r?**
The update is scaled by alpha/r. Keeping that ratio fixed (2) means changing r does not change the update's effective size, so the same learning rate works for r = 8 and r = 16.

**Q4. Why NF4 instead of normal int4?**
Pretrained weights are roughly normally distributed. NF4 places its 16 levels at the quantiles of a normal distribution, so each level is used about equally often and the rounding error is lower than with evenly spaced int4 levels.

**Q5. What would happen without loss masking?**
Most of the loss would come from predicting the system prompt and the policy chunks, about 93% of the tokens. The model would spend its capacity learning to reproduce the corpus, risk memorising it, and learn the JSON answer much more slowly.

**Q6. How do you know the training data doesn't leak the benchmark?**
- Every training question was compared with all 150 benchmark and dev questions. Any question with embedding cosine ≥ 0.92 or character similarity ≥ 0.80 was dropped, and the drops plus the closest surviving pairs are in `data/report.md`.
- The question generator was also given the benchmark questions as an explicit "avoid" list.
- The targets were written from our retriever's context, not from the benchmark's gold answers.

**Q7. The fine-tuned model got better on Conditional but X got worse. Why?**
(Answer from the flips table.) Typical answer: the training set has 30% conditional examples, so the model's prior moved towards Conditional, and some clear Yes/No cases with an incidental "if" clause are now labelled Conditional. The fix is to rebalance the data, or add hard negatives where an "if" clause is present but irrelevant.

**Q8. Why fine-tune on retrieved context instead of the gold chunk?**
Train and inference conditions should match. At inference the top 5 sometimes miss the answer or contain distractors. If training always had the perfect chunk, the model would never learn to say "Insufficient evidence" or to ignore a related but irrelevant chunk, and Case 4 (the hallucinated IKEA number) is exactly that failure.

**Q9. Why didn't LoRA fix B007?**
B007 is a false fallback. The best retrieval score (0.729) is below the threshold, so the guardrail returns the safe fallback *before the model is called*. No change to the generator can affect it. That is a retrieval and threshold problem (see the error analysis, Case 3).

**Q10. What does "1.18% trainable" mean for cost?**
- Gradients and Adam states exist only for 18.5M parameters, not 1.54B.
- The optimizer memory is about 0.2 GB instead of about 18 GB.
- The saved adapter is about 70 MB instead of a 3 GB model copy.
- Several adapters (r = 8, r = 16) can be swapped on one base, which is what the demo's Base/LoRA toggle does.
