# IEEE report outline (DS462 Track 2)

**This is a plan, not the report.** Each section lists what to show, the numbers to quote and the files they come from. Write the prose yourselves: the rubric marks down "generic LLM-generated text" (handout §7, report row).

**Format:** IEEE conference template, two columns, **4–6 pages** (handout §5.2). Must contain:
- system architecture;
- Phase 1 loss curves;
- Phase 2 retrieval and grounding design;
- Phase 3 LoRA hyperparameters and before/after tables;
- a qualitative error analysis.

For 4.5–5/5 the rubric wants "crisp custom diagrams, thorough comparisons, and honest limitations".

**Regenerate every table and figure:** `python docs/make_figures.py`. Tables are in `docs/figures/tables/` as `.tex` (paste into LaTeX; add `\usepackage{booktabs}` to the preamble; not compile-tested here), `.md` and `.csv`.

**Labels:** the benchmark (50/50) and val split (71/71) are hand-verified, so every number below is final.

## Page budget (6 pages)

| § | Section | Pages | Figures / tables |
|---|---|---|---|
| — | Abstract + Index Terms | 0.2 | — |
| I | Introduction | 0.4 | — |
| II | Related Work | 0.4 | — |
| III | System Architecture | 0.6 | Fig. 1 (full width) |
| IV | Phase 1: Transformers from Scratch | 0.9 | Fig. 2, Table I |
| V | Phase 2: RAG Pipeline and Guardrails | 0.9 | Table II, Fig. 3 |
| VI | Phase 3: QLoRA Adaptation | 0.6 | Fig. 4, Table III (hyperparameters) |
| VII | Evaluation | 0.9 | Table IV, Table V, Fig. 5 |
| VIII | Error Analysis | 0.6 | Table VI (cases) |
| IX | Limitations and Ethics | 0.3 | — |
| X | Conclusion | 0.15 | — |
| — | References | 0.4 | — |

For 4 pages: drop Fig. 3 and Fig. 5, merge Tables IV and V, and cut Related Work to 4 references.

---

## Abstract (150–200 words)
- **Problem:** consumers can't easily tell whether a policy covers their case.
- **System:** a question-answering assistant that gives a 4-way verdict (Yes / No / Conditional / Insufficient evidence) with clause-level citations.
- **Three parts:**
  - from-scratch Transformers;
  - a hybrid RAG pipeline with 4 guardrails over 26 real policies;
  - QLoRA adaptation of Qwen2.5-1.5B.
- **Headline numbers:**
  - Recall@5 0.974, MRR 0.852 (hybrid);
  - QLoRA: correct refusals 0.75 → 0.92, citation precision 0.83 → 0.91, NLI-contradicted claims 10.5% → 2.2%;
  - val split 0.59 → 0.82 (p = 0.0001);
  - benchmark eligibility 0.50 → 0.53, not significant.
- **Honest finding:** the "Conditional" label was not learned.
- **Index Terms:** retrieval-augmented generation, LoRA, QLoRA, legal NLP, Transformers, guardrails, citation verification.

## I. Introduction
- **Motivation:** long, jurisdiction-specific policies (refunds, warranties, privacy, ToS), and the high stakes of a wrong "yes".
- **Task definition:** question → `{question_intent, eligibility, answer, conditions[], citations[], disclaimer}`.
- **Contributions (numbered list):**
  1. three from-scratch Transformer variants with mask sanity checks;
  2. a 26-document PK/US corpus with page- and section-level chunk metadata;
  3. hybrid retrieval with a tuned refusal threshold and 4 guardrails;
  4. a 540-example instruction set built with cross-checking and benchmark-overlap filtering;
  5. a QLoRA before/after study with significance tests;
  6. NLI claim-level citation verification and a Gradio demo.
- **Bonus features to name:** hybrid BM25 + dense (+4), Gradio UI (+3), claim-level verification (+3) (handout §7).

## II. Related Work (4–6 references, one or two lines each)
- Transformer [Vaswani 2017]; minGPT and the Annotated Transformer, which we followed (cite them, required).
- RAG [Lewis 2020]; dense retrieval and BGE embeddings [Xiao 2023]; BM25 [Robertson 2009]; RRF [Cormack 2009].
- LoRA [Hu 2022]; QLoRA [Dettmers 2023].
- Legal and policy NLP: LexGLUE [Chalkidis 2022]; OPP-115 [Wilson 2016]; plain-English contract summarisation [Manor & Li 2019].
- Evaluation: BERTScore [Zhang 2020]; LLM-as-a-judge [Zheng 2023]; NLI-based factuality checking (cite the model card of `cross-encoder/nli-deberta-v3-base` and DeBERTa-v3 [He 2023]).
- Keep it short: one sentence per reference on how we use or differ from it.

## III. System Architecture
- **Fig. 1:** `docs/figures/architecture.png` (source `architecture.mmd`), full width (`figure*`).
- **Points to cover:**
  - offline indexing: 26 docs → 625 sections → 893 chunks of 256/32 tokens with IDs like `D07_S3_C2`;
  - online path with guardrails 1–4;
  - the adapter plugs into the same generator;
  - the claim check runs after the answer.
- **Chunk metadata:** doc_id, company, doc_type, country, product_category, section title, page, source URL. The handout requires Document ID, Section and Page.
- **Hardware:** laptop CPU (Apple M3 Pro, MPS unusable) and Colab T4.
- **Models:**
  - Qwen2.5-1.5B-Instruct (generator);
  - bge-small-en-v1.5 (embedder); MiniLM-L6 (ablation only);
  - nli-deberta-v3-base (claim check);
  - Gemini (drafting and judging only, never answering).

## IV. Phase 1: Transformers from Scratch
- **Fig. 2:** 3 loss curves side by side. Files: `p1_classifier_loss.png`, `p1_lm_loss.png`, `p1_seq2seq_loss.png`. Optional: `p1_classifier_confusion.png`, `intent_class_balance.png`.
- **Table I:** `tables/t2_phase1.tex`.
- **Implementation:**
  - written ourselves: BPE tokenizer (8k), sinusoidal positional encoding, scaled dot-product multi-head attention, FFN, residual + LayerNorm, padding and causal masks;
  - **no** `nn.Transformer` or `nn.MultiheadAttention`;
  - sizes within the handout limits (d_model 128–256, 2–4 layers, 2–4 heads).
- **Encoder:**
  - data: 3,441 clauses, 5 classes (Refund 353, Privacy 800, Warranty 688, Liability 800, Other 800), split 80/10/10, inverse-frequency class weights; sources in `docs/label_mapping.md`;
  - 1.42 M params; test accuracy **0.925**, macro-F1 **0.930** (n = 345).
- **Decoder:** 5.21 M params, 1.81 M training tokens, val perplexity **27.8** (uniform baseline 8,000).
- **Encoder-decoder:**
  - 7.58 M params, 259 train pairs, test ROUGE-L **0.215** with warm start from our LM, vs 0.164 from random init;
  - first-15-words baseline: 0.219;
  - report it honestly: about level with the copy baseline on ROUGE-L, better on ROUGE-2 (0.100 vs 0.082).
- **Sanity checks**, the handout's "≥ 3 qualitative checks per variant" (`phase1_transformers/results/*/sanity_checks.md`):
  - padding invariance: max diff 0.0;
  - attention on pad keys: 0.0;
  - causal check (changing a later token leaves earlier logits unchanged): 0.0;
  - real vs shuffled-word perplexity: 339 vs 2,243;
  - cross-attention padding: 0.0.
- **Takeaway bullets:**
  - masks verified numerically, not only by eye;
  - warm-starting fixes seq2seq collapse on tiny data;
  - domain shift: the classifier gets 2/5 on consumer *questions*, because it was trained on clauses.

## V. Phase 2: RAG Pipeline and Guardrails
- **Table II:** retrieval ablation, `tables/t3_retrieval_ablation.tex`. Shorten it to the bge rows plus one MiniLM-hybrid row if space is tight.
- **Fig. 3 (optional):** `threshold_score_distribution.png` or `ablation_retrieval.png`.
- **Ingestion:** PDF text plus 5 curated HTML pages; cleaning rules in `configs/ingest.yaml`; section-aware chunking.
- **Retrieval:**
  - dense (bge, FAISS inner product) and BM25, fused with RRF (k = 60), top-5;
  - Recall@1/3/5 = 0.724 / 0.934 / 0.974, MRR 0.852 (hybrid, 256/32);
  - dense alone: 0.671 / 0.829 / 0.895, MRR 0.787. Hybrid adds +0.08 R@5 and +0.07 MRR.
- **Chunk-size trade-off:** 384/48 hybrid reaches R@5 = 1.0, but the default stays 256/32. Reasons:
  - 256 already reaches 0.97;
  - smaller chunks give more precise citations and shorter prompts;
  - the gaps are 1–2 of 38 questions.
  - Note: gold IDs are for 256/32; other sizes map the evidence quotes, and one quote can't be mapped at 384, hence n = 37.
- **BM25 alone is strong** (R@5 0.947), partly a benchmark bias: the questions were drafted from the chunks, so they share words with them. Hybrid is the safe choice for real paraphrased queries.
- **Guardrails** (one line each):
  1. legal-advice regex refusal: 26/30 out-of-scope advice questions refused, 0/824 policy questions wrongly refused (`eval/results/guardrail_check.json`);
  2. similarity threshold 0.745 on the best dense score, tuned on 97 dev questions (keeps 90.8% of answerable, rejects 81.0% of negatives, balanced accuracy 0.859);
  3. JSON schema (pydantic): syntax repair, then 1 LLM retry; first-try compliance 1.00;
  4. citation check: cited IDs must be in the top-5.
- **Prompt design:** system rules (excerpts only, cite IDs, label definitions) + question + 5 chunks with metadata headers. Show a short prompt snippet only if space allows.
- **Generation ablation** (`tables/t4_generation_ablation.tex`, optional): k = 3 / 5 / 8 / dense.
  - k = 5 has the best eligibility accuracy (0.500);
  - k = 3 has the best citation precision (0.871) but the worst missed-exception rate (0.750);
  - this is the "chunk granularity vs faithfulness" trade-off (WP2).

## VI. Phase 3: QLoRA Adaptation
- **Fig. 4:** `p3_qlora_loss.png` (train and val loss).
- **Table III (hyperparameters, write it as a small table):**
  - base Qwen2.5-1.5B-Instruct in 4-bit NF4 with double quantisation, fp16 compute;
  - r = 16, α = 32, dropout 0.05;
  - targets q, k, v, o, gate, up, down;
  - lr 2e-4, cosine, warmup 3%; effective batch 16 (2 × 8 accumulation); 2 epochs = 60 steps; max length 2048;
  - paged AdamW 8-bit; seed 462; T4, 25.3 min.
  - Source: `phase3_peft/configs/qlora.yaml`, `adapter/train_log.json`.
- **Trainable parameters:** 18,464,768 / 1,562,179,072 = **1.18%**. Use the corrected figure from `train_log.json`, not the 2.04% the pre-fix script logged.
- **Dataset:** 540 examples (469 train / 71 val).
  - Each example is the exact inference input: system prompt + question + our retriever's top-5 chunks.
  - Types: normal 138, conditional 129, unanswerable 92, out-of-scope 57, multi-clause 53 (train).
  - Labels: Insufficient 143, Yes 138, Conditional 106, No 82 (train).
- **Data quality pipeline:**
  - LLM draft → independent cross-check → 2-of-3 tie-break; 155 disagreements, 46 kept, 106 dropped;
  - citations must be in the context (6 dropped);
  - benchmark-overlap filter: cosine ≥ 0.92 or lexical ≥ 0.80, 30 dropped, closest kept cosine 0.919 (`phase3_peft/data/report.md`).
- **Loss masking:** loss only on the answer JSON, 119 of 1,510 tokens in the logged example (`completion_only_loss`).
- **Validation split:** 71/71 hand-verified (handout: "manually verify a validation split"). The review corrected 4 of 71 LLM-drafted labels (5.6%) and reworded 1 answer; notes in `phase3_peft/data/val_review_log.json`. Quote the 5.6% as an estimate of the drafting pipeline's label error rate.
- **Loss curve:** train loss 0.47 → 0.16; val loss 0.256 / 0.227 / 0.226 at steps 20 / 40 / 60. It flattened in epoch 2, so we did not train longer.

## VII. Evaluation
- **Benchmark:** 50 questions (`tables/t7_benchmark.tex`).
  - normal 16, edge 22, unanswerable 7, out-of-scope 5;
  - answerable gold labels: Yes 10, No 14, Conditional 14;
  - gold chunk IDs given for every answerable question;
  - hand-verified: 50/50 (no label changes needed).
- **Metrics (define each in one line):**
  - Recall@k, MRR;
  - format compliance;
  - eligibility accuracy;
  - citation precision and recall;
  - missed-exception rate;
  - fallback and false-fallback rates;
  - ROUGE-L, BERTScore;
  - NLI claim support;
  - LLM-judge faithfulness (1–5).
- **Table IV, base vs QLoRA** (`tables/t5_base_vs_lora.tex`). Same T4, retriever, k = 5 and threshold; only the adapter differs.
  - format compliance 1.00 / 1.00;
  - eligibility 0.500 / 0.526;
  - citation precision 0.829 / **0.914**, recall 0.750 / **0.803**;
  - missed exceptions 0.588 / 0.529;
  - fallback accuracy 0.750 / **0.917**; false fallback 0.079 / 0.079;
  - ROUGE-L 0.438 / 0.475; BERTScore 0.505 / 0.535;
  - answers fully supported (NLI) 0.553 / **0.667**; contradicted claims 0.105 / **0.022**;
  - latency 3.0 / 5.6 s.
  - judge faithfulness (gemini-3.1-flash-lite, 35 paired answers): 4.17 / **4.60**; Wilcoxon p = 0.085, a trend, not significant; 7 up, 4 down.
  - judge reliability: a second judge model agreed on 29/35 base scores (83%).
- **Significance:** 5 fixed, 2 broken, exact McNemar p = 0.45 → **not significant** on 50 questions. Say this explicitly; it is part of "honest limitations".
- **Table V, held-out val split** (`tables/t6_val_split.tex`), adapter off vs on:
  - accuracy 0.59 → **0.82**; 17 fixed, 1 broken; p = 0.0001;
  - by label: Insufficient 10/24 → 21/24, No 8/11 → 10/11, Yes 24/27 → 25/27, Conditional 0/9 → 2/9.
- **Fig. 5:** `base_vs_lora.png` (bars) or `base_vs_lora_confusion.png` (two confusion matrices). The confusion pair shows the missing Conditional column best.
- **Interpretation bullets:**
  - the adapter learned format, refusal and citation;
  - in-distribution gain is large and significant; the transfer to hard edge cases is small;
  - the gap is explained by the Conditional label (§VIII).
- **Cost:** +2.6 s per answer from unmerged LoRA layers on top of the fp16 base; merging the adapter removes most of it.

## VIII. Error Analysis
Source: `eval/error_analysis.md`. Pick 3–4 cases for a table (Table VI: id, question summary, output, root cause, fix) and walk through 1–2 in the text.

| Case | Use for | One-line root cause |
|---|---|---|
| B023 / B017 (Case 1) | exceptions flattened to "No" | label committed before the conditions; "sole discretion" read as absolute |
| B007 (Case 3) | component attribution | answer split across a chunk boundary, best score 0.729 < 0.745 → refused before the LLM; identical in both runs |
| B039 (Cases 4, 6) | hallucination fixed by LoRA | base invented a German phone number; LoRA → `Insufficient evidence` |
| B006 (Case 8) | regression introduced by LoRA | 90-day fact not compared with the 180-day rule, rewritten as "not unless"; NLI flags it as contradicted (P = 0.999) |
| B041 | still wrong | no country check (Singapore question, Pakistan policy) |
| Conditional gap | systematic | label is about 1% of loss tokens; label generated before conditions; noisiest label (96 of 155 disputes) |

- **Message:** each error is attributed to a component (retrieval, threshold, generator, data). Fine-tuning cannot fix retrieval errors (B007).
- **Claim check as a safety net:** flags 13/19 wrong or negative answers and 5/19 correct ones (base run); B031 is a known NLI false positive.

## IX. Limitations and Ethics
- **Labels:**
  - the benchmark (50) and val split (71) were drafted by an LLM and auto-cross-checked, then hand-verified by one group member (50/50 and 71/71; 4 val labels corrected). One reviewer means no inter-annotator agreement, so say so;
  - the refusal regex was written while looking at the drafts, so the out-of-scope refusal rate is optimistic.
- **Sample size and seeds:** 50 questions → ±1 question = 2.6 points on the 38 answerable; single seed; no confidence intervals beyond McNemar.
- **Coverage:** 26 documents, PK/US only, English only. No jurisdiction check (B041). Policies change; we snapshot them with access dates.
- **Not legal advice:**
  - every answer carries a disclaimer;
  - personal legal-advice requests are refused;
  - risk of over-trust in a "Yes";
  - the claim check reduces but does not remove hallucination.
- **Data and IP:** company policies are used for non-commercial academic research and listed in `manifest.csv`; public datasets cited.
- **LLM use:** Gemini drafted benchmark, dev and training questions and targets, and judged faithfulness. It never generates the assistant's answers. The judge model is named in each run's `summary.json`.
- **Compute:** free T4 limits model size (1.5B); the free API tier limits judging (500 requests per day).

## X. Conclusion
- Three bullets of results:
  - from-scratch masks verified;
  - hybrid RAG with R@5 0.97 and guarded refusals;
  - QLoRA improves refusal and citation but not Conditional.
- **Future work:**
  - `conditions` before `eligibility` in the target;
  - label-token loss weighting or Conditional oversampling;
  - a country/product metadata filter;
  - merge the adapter for latency;
  - a larger, hand-verified benchmark.

## References (IEEE style; check each entry against the original before submitting)
1. A. Vaswani et al., "Attention is all you need," NeurIPS 2017.
2. A. Karpathy, minGPT, GitHub. A. Rush et al., The Annotated Transformer, Harvard NLP.
3. P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," NeurIPS 2020.
4. E. J. Hu et al., "LoRA: Low-rank adaptation of large language models," ICLR 2022.
5. T. Dettmers et al., "QLoRA: Efficient finetuning of quantized LLMs," NeurIPS 2023.
6. G. V. Cormack, C. L. A. Clarke, S. Büttcher, "Reciprocal rank fusion outperforms Condorcet and individual rank learning methods," SIGIR 2009.
7. S. Robertson, H. Zaragoza, "The probabilistic relevance framework: BM25 and beyond," FnTIR 2009.
8. S. Xiao et al., "C-Pack: Packaged resources to advance general Chinese embedding" (BGE), 2023.
9. Qwen Team, "Qwen2.5 technical report," 2024.
10. I. Chalkidis et al., "LexGLUE," ACL 2022. L. Manor, J. J. Li, "Plain English summarization of contracts," NLLP 2019. S. Wilson et al., OPP-115, ACL 2016.
11. T. Zhang et al., "BERTScore," ICLR 2020. C.-Y. Lin, "ROUGE," 2004.
12. L. Zheng et al., "Judging LLM-as-a-judge with MT-Bench and Chatbot Arena," NeurIPS 2023.
13. P. He et al., "DeBERTaV3," ICLR 2023 (NLI claim checker backbone).

## Figure and table checklist

| Report item | File | Made by |
|---|---|---|
| Fig. 1 architecture | `docs/figures/architecture.png` (+ `.mmd`) | `docs/make_figures.py` |
| Fig. 2 Phase 1 loss curves | `p1_classifier_loss.png`, `p1_lm_loss.png`, `p1_seq2seq_loss.png` | `phase1_transformers/train_*.py` → copied by make_figures |
| Fig. 3 threshold / retrieval | `threshold_score_distribution.png`, `ablation_retrieval.png` | `tune_threshold.py`, `ablate.py` |
| Fig. 4 QLoRA loss | `p3_qlora_loss.png` | `train_qlora.py` → copied |
| Fig. 5 base vs LoRA | `base_vs_lora.png`, `base_vs_lora_confusion.png` | `eval/compare_base_vs_lora.py` |
| Table I Phase 1 | `tables/t2_phase1.tex` | make_figures |
| Table II retrieval ablation | `tables/t3_retrieval_ablation.tex` | make_figures |
| (opt.) generation ablation | `tables/t4_generation_ablation.tex` | make_figures |
| Table III QLoRA hyperparameters | write by hand from `configs/qlora.yaml` | — |
| Table IV base vs LoRA | `tables/t5_base_vs_lora.tex` | make_figures |
| Table V val split | `tables/t6_val_split.tex` | make_figures |
| Table VI error cases | write by hand from `eval/error_analysis.md` | — |
| (opt.) corpus / benchmark | `tables/t1_corpus.tex`, `tables/t7_benchmark.tex` | make_figures |
