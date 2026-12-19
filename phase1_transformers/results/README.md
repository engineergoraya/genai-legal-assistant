# Phase 1 results (seed 42, Apple M3 Pro CPU)

| Model | Params | Task / data | Main metric | Train time |
|---|---|---|---|---|
| EncoderClassifier (d128, 2 layers, 4 heads) | 1.42 M | 5-way intent, 2,752 train clauses | **test acc 0.925, macro-F1 0.930** (n=345) | 92 s, 11 epochs (early stop) |
| DecoderLM (d256, 4 layers, 4 heads, ctx 128) | 5.21 M | next token, 1.81 M train tokens | **val perplexity 27.8** (uniform = 8,000) | 17.5 min, 6 epochs |
| Seq2Seq (d256, 3+3 layers, 4 heads), warm-started from DecoderLM | 7.58 M | clause → plain English, 259 train pairs | **test ROUGE-L 0.215**, R-1 0.242, R-2 0.100 (n=45, human refs) | 132 s, 32 epochs (early stop) |

## Seq2seq ablation (test set, 45 human-written pairs)

| Setting | Best val loss | ROUGE-1 | ROUGE-2 | ROUGE-L | Typical output |
|---|---|---|---|---|---|
| Random init, all 311 pairs (first run) | 3.77 | 0.178 | 0.056 | 0.153 | the same sentence for every input ("this service does not track you.") |
| Random init, duplicate summaries capped at 2 (259 pairs) | 3.87 | 0.169 | 0.048 | 0.164 | varies a little, mostly stock phrases |
| **Warm start from our DecoderLM + cap (final)** | **3.05** | **0.242** | **0.100** | **0.215** | topic-aware but often not faithful |
| Baseline: first 15 words of the clause | — | 0.268 | 0.082 | 0.219 | — |

Reading: with ~260 pairs a from-scratch seq2seq cannot learn generation, and collapses to the most frequent summary. Re-using our own LM (trained on 1.8 M tokens of legal text) for the encoder and decoder weights gives the biggest gain (ROUGE-L +0.05, val loss −0.8). ROUGE-2 now beats the copy baseline, ROUGE-1/L are level with it. The remaining gap is data size; `make_simplification_pairs.py` can add reviewed LLM pairs to the training split.

## Sanity checks (all in `<model>/sanity_checks.md`)

| Check | Result |
|---|---|
| Classifier: logits unchanged after appending 20 [PAD] | max diff 0.0 — PASS |
| Classifier: attention weight on padding keys | 0.0 — PASS |
| Classifier: 5 consumer *questions* (out of domain) | 2/5 correct — domain shift (trained on clauses) |
| LM: changing the last token changes earlier logits | max diff 0.0 — PASS (causal mask works) |
| LM: real clause vs shuffled words perplexity | 339 vs 2,243 — PASS (learned word order) |
| LM: 3 generations | fluent contract-style legalese (LEDGAR is 63 % of LM text) |
| Seq2seq: source padding changes logits | max diff 0.0 — PASS (cross-attn memory mask) |
| Seq2seq: different source → different prediction | max logit change 1.73 — PASS (uses cross-attention) |

Files per model: `loss_curve.png`, `history.json`, `config.yaml`, `metrics.json`, `sanity_checks.md`, `best.pt` (not in git); classifier also `confusion_matrix.png`; seq2seq also `test_predictions.jsonl`.
