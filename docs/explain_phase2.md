# Phase 2 — RAG with citations and guardrails (explainer)

Owner: Member B. Everything in `phase2_rag/` and `eval/`.
Goal: answer a consumer question **only** from our 26 policy documents, return a JSON verdict
(`Yes / No / Conditional / Insufficient evidence`) and cite the exact chunk IDs (e.g. `D07_S3_C2`).

## 1. Pipeline at a glance

```
question
  │ guardrails.refuse_reason()       "should I sue…", "write me a legal notice…" → refuse (no retrieval)
  ▼
retrieve.Retriever.search()          dense (bge-small + FAISS) and BM25, fused with RRF → top-k chunks
  │ best cosine < threshold (0.745)  → "Insufficient evidence", LLM is skipped
  ▼
generate.Generator.chat()            Qwen2.5-1.5B-Instruct, greedy, prompt = rules + numbered chunks
  ▼
guardrails.parse_and_validate()      JSON → pydantic schema; 1 repair retry; else safe fallback
guardrails.check_citations()         cited IDs ∉ retrieved IDs are dropped + flagged
  ▼
{output: JSON verdict, trace: retrieved chunks, scores, fallback reason, flags, latency}
```

## 2. Files

| File | What it does | Key functions |
|---|---|---|
| `ingest.py` + `configs/ingest.yaml` | PDF/Markdown → clean sections with metadata | `pdf_lines`, `clean_text`, `is_heading`, `cut_body`, `pdf_to_sections`, `md_to_sections` |
| `chunking.py` | section-aware, sentence-packed chunks with overlap; IDs `D07_S3_C2` | `chunk_section`, `build` |
| `index.py` | embeddings (bge-small / MiniLM) → FAISS `IndexFlatIP`, saved to `phase2_rag/index/` | `build`, `embed_query` |
| `retrieve.py` | dense, BM25, hybrid (RRF) | `Retriever.search`, `best_dense` |
| `generate.py` | prompt template + Qwen generation (`--adapter` for LoRA in Phase 3) | `SYSTEM_PROMPT`, `build_messages`, `Generator.chat` |
| `guardrails.py` | refusal, schema validation, repair, citation check | `refuse_reason`, `Answer`, `parse_and_validate`, `check_citations` |
| `pipeline.py` + `configs/rag.yaml` | the whole flow above; CLI | `RAG.answer` |
| `tune_threshold.py` | picks the similarity threshold on the **dev** split, saves the plot | |
| `ablate.py` | retrieval ablation (chunk size × embedder × dense/BM25/hybrid) and generation ablation (top-k, dense vs hybrid) | |
| `llm_api.py` | small client for a *drafting* LLM (Gemini or Claude) — used only to draft the benchmark/dev questions and the optional judge, never to answer | `complete` |
| `compat.py` | macOS fix: torch and faiss each ship OpenMP; load order + thread settings stop a segfault/hang | |
| `eval/make_benchmark.py` | drafts benchmark + dev questions, automatic checks, stratified selection | `draft`, `crosscheck`, `select` |
| `eval/evaluate.py` | all metrics, one CSV per run + `eval/results/summary.csv` | `retrieval_metrics`, `score` |

## 3. Ingestion (ingest.py)

The policies are browser "print to PDF" files, so every page carries things that are *not* policy text.
Cleaning, in order:

1. **Print header/footer**: lines in the top/bottom 28 pt of a page (date, page title, URL, "3/7").
2. **Repeated lines**: a line that appears on ≥ 50 % of pages is site chrome.
3. **Inline URLs** like `Returns Policy (https://…)` → `Returns Policy`; bare URL lines and page numbers are dropped.
4. **Cookie banners**: short lines mentioning cookies + accept/consent/preferences.
5. **Missing spaces**: some PDFs place glyphs without space characters (Gul Ahmed came out as
   `Westrivetogiveyou…`). `spaced_text` rebuilds each line from character boxes and inserts a space where
   the gap between two glyphs is > 0.22 × font size.
6. **Letter-spaced headings** (`R E T U R N S`) are collapsed.
7. **Broken hyphenation**: `pro-` + `duct` → `product` when the next line starts lower-case.
8. **Site menus**: per-document `start` / `stop` markers and `drop_between` ranges in `configs/ingest.yaml`
   (the policy body is between them), plus a global list of exact menu lines ("Search", "LOGIN", …).

**Heading detection** (`is_heading`), measured against the body font size (the size covering most characters):
bigger font (≥ body + 1.5 pt); bold short line; numbered heading (`3.`, `A.`, `IV.`); ALL-CAPS short line
**with white space above it** (gap ≥ 0.6 × font size). The gap rule matters: legal disclaimers are written in
capitals, and without it every line of "THE LICENSED APPLICATION IS AT YOUR SOLE RISK…" became a heading.
Markdown files use `#` headings and `4. Title . text` numbered sections (Netflix).
Sections with < 120 characters are merged into the next one so we do not get heading-only chunks.

Result: 26 documents → 625 sections, 590k characters. Every section keeps
`doc_id, company, doc_type, country, product_category, source_url, section_idx, section_title` and the page of
every paragraph.

## 4. Chunking (chunking.py)

* **Section-aware**: a chunk never crosses a section boundary, so one chunk = one topic and its title stays meaningful.
* Inside a section we split into sentences and **pack whole sentences** until the budget (`size` tokens of the
  bge tokenizer, minus the header). We never cut mid-sentence, so a clause like "except opened software" is not split.
* **Overlap**: the next chunk starts with the last sentences of the previous one (≤ `overlap` tokens). If an exception
  sits at a boundary, at least one chunk has the rule *and* its exception.
* **Header**: the text that is embedded is `Apple Return & Refund Policy (US) - Standard Return Policy\n<text>`.
  A chunk that says "within 14 days" does not name the company; the header lets "Can I return to Apple…" find it.
* **ID** `D02_S3_C1` = document D02, section 3, chunk 1 → a human can find the clause from the citation.

| config | chunks | median tokens |
|---|---|---|
| 256 / 32 (default) | 893 | 150 |
| 384 / 48 | 751 | 143 |
| 512 / 64 | 691 | 141 |

Medians are similar because most policy sections are short; the bigger budget only changes long sections.

## 5. Indexing and retrieval (index.py, retrieve.py)

* **Embeddings**: `BAAI/bge-small-en-v1.5` (33 M params, 384-d). Queries get bge's instruction prefix
  "Represent this sentence for searching relevant passages: " (passages do not) — that is how bge was trained.
  Ablation: `all-MiniLM-L6-v2` (22 M, 384-d, no prefix).
* **FAISS `IndexFlatIP` on L2-normalised vectors** → inner product = cosine similarity. Flat = exact search;
  with < 1,000 vectors an approximate index (IVF/HNSW) would only add error.
* **BM25** (`rank_bm25`) on lower-cased words without stop-words. Catches exact terms the embedder blurs:
  "EBT card", "Daraz Mall", "14 days", product names.
* **Hybrid = Reciprocal Rank Fusion**: `score(d) = Σ_lists 1 / (60 + rank(d))` over the dense and BM25 top-50.
  RRF uses ranks, not raw scores, so we never have to put a cosine (0–1) and a BM25 score (0–30) on one scale.
  k = 60 is the constant from Cormack et al. (2009): it damps the difference between rank 1 and rank 2.
* The guardrail threshold always uses the **best dense cosine** (also in hybrid mode), so it has one meaning.

## 6. Generation (generate.py)

* `Qwen/Qwen2.5-1.5B-Instruct`, fp16 on a T4 (≈ 3.5 GB), fp32 on a CPU. Chat template from the tokenizer.
* **Greedy decoding** (`do_sample=False`): same input → same output, so benchmark runs are reproducible.
* The system prompt: answer only from the excerpts; the four eligibility labels are *defined*; copy chunk IDs
  exactly; list every condition; reply with one JSON object with exactly these keys.
  Each excerpt is shown as `[D02_S2_C1] Apple - refund_return (US) - Standard Return Policy` + text,
  so the model sees the ID right next to the clause it supports.
* `--adapter DIR` loads a LoRA adapter (Phase 3) on top of the same base model; nothing else changes.
* **Prompt experiment (on 12 dev questions, not the benchmark):** we tried asking the model to write `answer` and
  `conditions` *before* `eligibility` ("reason first"). It made things worse: valid JSON 4/12 instead of 12/12,
  eligibility 1/12 instead of 8/12 — the 1.5B model follows the familiar key order much more reliably. We kept the
  original order. In both versions the model got **0/4 "Conditional"** questions right: it flattens
  "yes, but only if…" into Yes or No. This is the main target for the Phase 3 fine-tune.

## 7. Guardrails (guardrails.py)

| Guardrail | When | Result |
|---|---|---|
| Legal-advice refusal | regex: "should I sue/report…", "do I have grounds / a case", "will I win", "write/draft a … letter/notice/contract", "am I legally required…" | refuse before retrieval |
| Similarity threshold | best cosine < 0.745 | `Insufficient evidence`, `citations: []`, LLM skipped |
| JSON validation | pydantic `Answer` (Literal types for eligibility/intent, lists for conditions/citations; `disclaimer` optional — the system always writes the fixed text) | normalises `"conditional"` → `Conditional` |
| Syntax-only fix | `json.loads` failed | `light_repair`: missing comma between list items / after `]`, trailing comma, curly quotes — content untouched |
| Repair retry | still invalid | the model sees its output + the error: "return the SAME answer with the syntax fixed" |
| Safe fallback | still invalid | `Insufficient evidence` with a fixed message |
| Citation check | every cited ID must be one of the retrieved IDs | others dropped, flag `dropped_citation`; `no_valid_citation` if a verdict has none left |

The refusal targets *personal advice*, not legal topics: "Can I sue Amazon in court?" is a fair question about the
policy (its arbitration clause says no), so it must be answered, not refused. We checked the regex on all 254 drafted
questions: 0 answerable questions refused. Honest caveat: the patterns were written while looking at those drafts,
so the out-of-scope refusal rate on the benchmark is slightly optimistic.

Two bugs we found by reading raw outputs (worth telling in the viva):
1. The first run had only 85 % valid JSON. Cause: Qwen often omits the `disclaimer` key and our schema required it.
   The disclaimer is fixed text, so the model should not have to produce it → made optional → 100 %.
2. The LLM repair retry *changed the content*: a nearly perfect answer with one missing comma came back as
   "No" with no conditions and no citations. Fix: first a deterministic syntax-only repair (no model call), and a
   repair prompt that says "same answer, fix the syntax only".

**Threshold tuning** (`tune_threshold.py`, plot `docs/figures/threshold_score_distribution.png`) uses the
**dev** questions only (100 drafted questions, disjoint from the benchmark). We sweep 0.30–0.90 and keep the
best balanced accuracy = ½(answerable kept + negatives rejected); ties go to the lower threshold.
Result: **0.745** → 91 % of answerable dev questions pass, 81 % of negatives are rejected.
The two distributions overlap (0.67–0.80): a question about a company we have, but on a topic it does not
cover, is *semantically close* to that company's policy. So the threshold catches clearly unrelated questions;
the near-misses must be caught by the LLM answering "Insufficient evidence" (rule 1 of the prompt).

## 8. Benchmark (eval/make_benchmark.py → eval/benchmark.jsonl)

50 questions: 38 answerable (16 normal, 22 edge), 7 unanswerable, 5 out-of-scope;
gold eligibility: 10 Yes, 14 No, 14 Conditional, 12 Insufficient evidence; all 26 documents appear.

How they were drafted (Gemini, key in `.env`) and filtered automatically:
1. per document, the LLM sees the chunks with IDs and writes questions + gold chunk IDs + a **verbatim evidence quote**
   + eligibility + gold answer + exceptions that must be mentioned;
2. drafts whose quote is not really in the cited chunk, or whose chunk ID does not exist, are dropped (34 dropped);
3. a **second, independent LLM pass** labels each question from the question + gold chunks only; drafts where the
   two labels disagree are dropped (21 dropped);
4. "unanswerable" drafts are checked against the top-3 retrieved chunks; ones the corpus does answer are dropped (4);
5. stratified pick: every document once, balanced eligibility, near-duplicates removed; the rest → dev set.

**Every item is still `"verified": false`.** Member C must check each one by hand (`notes` gives a hint for the
negatives: the closest chunk and its cosine). Final numbers in the report should use `--verified-only`.

Gold chunk IDs refer to the 256/32 chunking. For the 384 and 512 ablations, `evaluate.gold_for_config` maps the
evidence quotes to whichever chunks of the same document contain them — otherwise bigger chunks could not be scored.

## 9. Metrics (eval/evaluate.py)

| Metric | Definition |
|---|---|
| Recall@k | share of gold chunks in the top k (k = 1, 3, 5), answerable questions |
| MRR | mean of 1 / rank of the first gold chunk |
| JSON compliance | valid schema on the first try / after the repair retry |
| Eligibility accuracy | predicted == gold on answerable questions |
| Citation precision / recall | cited ∩ gold over cited / over gold |
| Missed-exception rate | share of `must_mention_exceptions` not found in answer + conditions (≥ 50 % of an exception's content words must appear) |
| Fallback accuracy | unanswerable + out-of-scope questions answered with `Insufficient evidence` (incl. refusals) |
| False-fallback rate | answerable questions wrongly answered `Insufficient evidence` |
| ROUGE-L, BERTScore-F1 | answer text vs gold answer (BERTScore: roberta-large, baseline-rescaled) |
| Judge faithfulness | optional (`--judge`): LLM rates 1–5 whether the answer is supported by its cited chunks |

## 10. Results

### Retrieval ablation (`eval/results/ablation_retrieval.csv`, `docs/figures/ablation_retrieval.png`)

| embedder   |   chunk_size | mode   |   recall@1 |   recall@3 |   recall@5 |   mrr |   n |
|:-----------|-------------:|:-------|-----------:|-----------:|-----------:|------:|----:|
| bge        |          256 | dense  |      0.671 |      0.829 |      0.895 | 0.787 |  38 |
| -          |          256 | bm25   |      0.671 |      0.895 |      0.947 | 0.796 |  38 |
| bge        |          256 | hybrid |      0.724 |      0.934 |      0.974 | 0.852 |  38 |
| bge        |          384 | dense  |      0.757 |      0.838 |      0.946 | 0.815 |  37 |
| -          |          384 | bm25   |      0.784 |      0.892 |      0.973 | 0.846 |  37 |
| bge        |          384 | hybrid |      0.784 |      1.000 |      1.000 | 0.878 |  37 |
| bge        |          512 | dense  |      0.763 |      0.842 |      0.921 | 0.822 |  38 |
| -          |          512 | bm25   |      0.763 |      0.868 |      0.947 | 0.831 |  38 |
| bge        |          512 | hybrid |      0.763 |      0.974 |      1.000 | 0.866 |  38 |
| minilm     |          256 | dense  |      0.645 |      0.816 |      0.908 | 0.778 |  38 |
| minilm     |          256 | hybrid |      0.803 |      0.934 |      0.961 | 0.897 |  38 |
| minilm     |          384 | dense  |      0.730 |      0.892 |      0.973 | 0.821 |  37 |
| minilm     |          384 | hybrid |      0.838 |      0.973 |      0.973 | 0.904 |  37 |
| minilm     |          512 | dense  |      0.684 |      0.895 |      0.921 | 0.785 |  38 |
| minilm     |          512 | hybrid |      0.816 |      0.947 |      0.974 | 0.882 |  38 |

* **Hybrid beats dense and BM25 in every setting** (bge 256: MRR 0.787 dense → 0.852 hybrid). Dense finds paraphrases,
  BM25 finds exact terms; RRF keeps what either ranks high.
* BM25 alone is surprisingly strong. Part of this is a **benchmark bias**: questions were drafted *from* the chunks,
  so they share words with them. Real users paraphrase more; hybrid is the safe choice.
* Bigger chunks raise Recall@1 (more of the answer in one chunk) but each chunk costs more prompt tokens.
  We keep 256/32 as default: hybrid 256 already has Recall@5 = 0.97, citations are more precise with small chunks,
  and the differences are 1–2 questions out of 38.
* Embedder: dense-only, bge is a little better than MiniLM at 256 (MRR 0.787 vs 0.778); inside the hybrid, MiniLM
  scores higher (MRR 0.897 vs 0.852). With 38 questions one question = 0.026 Recall, so these gaps are 1–2 questions
  and not significant; we keep bge (the stronger model on public retrieval benchmarks such as MTEB).

### End-to-end (`eval/results/summary.csv`)

| run            |   R@5 |   JSON 1st |   elig. acc |   cite P |   cite R |   missed exc ↓ |   fallback acc |   false fallback ↓ |   ROUGE-L |   BERTScore |   judge (1-5) |   s / question (CPU) |
|:---------------|------:|-----------:|------------:|---------:|---------:|---------------:|---------------:|-------------------:|----------:|------------:|--------------:|---------------------:|
| base_hybrid_k3 | 0.974 |      1.000 |       0.474 |    0.871 |    0.776 |          0.750 |          0.750 |              0.079 |     0.450 |       0.525 |       –     |                6.952 |
| base_hybrid_k5 | 0.974 |      1.000 |       0.500 |    0.829 |    0.750 |          0.588 |          0.750 |              0.079 |     0.437 |       0.502 |         4.057 |                9.012 |
| base_hybrid_k8 | 0.974 |      1.000 |       0.474 |    0.809 |    0.697 |          0.632 |          0.750 |              0.079 |     0.460 |       0.525 |       –     |               11.071 |
| base_dense_k5  | 0.895 |      1.000 |       0.474 |    0.781 |    0.724 |          0.574 |          0.833 |              0.079 |     0.415 |       0.469 |       –     |                8.646 |

Eligibility confusion matrix of the default run: `docs/figures/eligibility_confusion_base.png`; ablation chart:
`docs/figures/ablation_generation.png`. All runs: greedy decoding, CPU (Apple M3 Pro) — a T4 is ~3–5× faster.

What the numbers say:
* **Retrieval is not the bottleneck; the 1.5B model's reasoning is.** Recall@5 = 0.97 but eligibility accuracy = 0.50.
  Normal questions: 15/16 right; edge cases: 4/22.
* **The model never answers "Conditional"** (0/14). "Yes, but only if…" becomes Yes (6) or No (8), and the conditions
  list stays short → missed-exception rate 0.59. This is the main target for the Phase 3 LoRA fine-tune.
* **Yes is always right (10/10)**; most errors push towards a confident Yes/No rather than "Insufficient evidence".
* **Fallback accuracy 0.75 (9/12)**: all 5 out-of-scope and 3 unanswerable are stopped *before* the LLM (refusal
  regex or threshold). Of the 4 unanswerable that reach the LLM, it says "Insufficient evidence" once; the other 3
  get confident answers — one (IKEA *Germany*, our document is IKEA US) with an invented phone number. The citation
  check cannot catch this: the cited chunk is real, the claim is not in it → Milestone 4 claim verification.
* **False fallbacks 0.079** = 3/38 answerable questions whose best cosine was just under the threshold (0.72–0.73).
* **top-k**: k = 3 gives the best citation precision/recall (fewer distractors) and is fastest, but misses more
  exceptions (0.75), because an exception often sits in the 4th/5th chunk. k = 8 adds distractors (citation recall
  0.70) and latency. **k = 5 is the best balance** and has the best eligibility accuracy.
* **Hybrid vs dense (k = 5)**: hybrid has better retrieval (R@5 0.97 vs 0.89), citations, ROUGE-L and BERTScore.
  Eligibility is the same within one question; dense caught one more unanswerable question (noise at n = 12).
* **Judge faithfulness 4.06 / 5** (Gemini rates whether the answer is supported by the chunks it cites; 35 answers
  with citations). Mostly faithful wording — the errors are wrong *verdicts* and missing conditions, not invented text.
* Differences of ≤ 0.03 are one question out of 38: treat them as ties.

## 11. Viva questions

1. **Why section-aware chunking instead of fixed windows?**
   A fixed window can start in the middle of one section and end in another, mixing two topics ("returns" + "privacy")
   in one vector, and it can cut a rule from its exception. Section-aware chunks stay on one topic and the section
   title can be added to the embedded text. Inside a section we pack whole sentences, with overlap for long sections.

2. **What does the overlap buy you, and what does it cost?**
   If "Items can be returned within 30 days" ends chunk 1 and "except perishables" starts chunk 2, a question about
   perishables might retrieve only one half. Overlap repeats the last sentences, so one chunk has both. Cost: ~10–15 %
   more chunks and near-duplicate hits in the top-k.

3. **Why inner product on normalised vectors?**
   For unit vectors `a·b = cos(a, b)`. FAISS `IndexFlatIP` is an exact dot-product search, so after L2-normalising we get
   exact cosine search. Cosine ignores vector length, which mostly reflects text length rather than meaning.

4. **Explain reciprocal rank fusion. Why not add the scores?**
   `RRF(d) = Σ 1/(60 + rank_i(d))`. BM25 scores are unbounded (0–30), cosines are in [−1, 1]; adding them would let BM25
   dominate. RRF only uses ranks, so both lists vote equally; a chunk ranked high by either list gets a high fused score.
   60 damps the advantage of rank 1 over rank 2 so one list cannot dominate.

5. **How did you choose the threshold, and why not on the benchmark?**
   On a separate dev split: sweep thresholds, maximise balanced accuracy, plot both score distributions. Tuning on the
   benchmark would leak test information and overstate fallback accuracy. The plot shows the overlap 0.67–0.80, which is
   why the LLM must also be able to say "Insufficient evidence".

6. **Recall@k vs MRR?**
   Recall@k: did the gold chunk get into the top k at all (what the LLM can see). MRR: how high the first gold chunk is
   (1, ½, ⅓…). With k = 5 the LLM sees all five, so Recall@5 matters most for answer quality; MRR matters for k = 1/3
   and for which chunk the model trusts first.

7. **What stops the model from inventing a citation?**
   The prompt shows each ID next to its text and says "cite only IDs shown". After generation, `check_citations`
   removes every ID not in the retrieved set (and flags it). An invented clause can still be paraphrased wrongly —
   that is what the faithfulness judge and the claim checker (Milestone 4) measure.

8. **Why greedy decoding?** Reproducibility: the same benchmark run gives the same numbers, so ablations differ only
   because of the setting we changed. Sampling adds variance we would have to average over several runs.

9. **Your JSON repair: why not just ask the model again?**
   We did at first and measured it: the retry "fixed" the syntax but changed the verdict and dropped the citations.
   A small model treats "try again" as "answer again". So the first repair is deterministic (regex for the usual syntax
   slips: missing commas, trailing commas, curly quotes) and the model retry is the last resort, with an explicit
   "keep the same content" instruction. After both, a safe fallback guarantees the API always returns valid JSON.

10. **Why is the benchmark not human-written? Is that a problem?**
   Drafting by an LLM is fast, but it can mislabel and it copies wording from the chunk (which favours BM25).
   We reduce this with automatic checks (quote must be in the chunk, second independent labelling, answerability check
   for negatives) and **every item must be verified by hand** before the final run (`--verified-only`).

## 12. Checklist for Member C (benchmark verification)

1. `python eval/review_benchmark.py --export` → open `eval/benchmark_review.csv`.
2. For each row read the question and the gold chunk text: is the eligibility right? Are the gold chunk IDs the
   ones that answer it (add/remove IDs)? Is the gold answer correct and complete? Are the must-mention exceptions real?
   For the 12 negatives: is it *really* not answered by our corpus (the note shows the closest chunk)?
3. Fix fields in place, set `verified` to `TRUE`, write what you changed in `notes`.
4. `python eval/review_benchmark.py --import`, then rerun `python eval/evaluate.py --run base_hybrid_k5 --verified-only`.
5. Do not change `configs/ingest.yaml` or the chunking after verifying — chunk IDs would move.
   `evaluate.py` prints a WARNING if a gold quote is no longer inside its gold chunk.
