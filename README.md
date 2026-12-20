# Legal & Policy Compliance Assistant (DS462 GenAI Project — Track 2)

An assistant that answers consumer questions about Terms of Service, refund/return policies, warranties and privacy policies. It returns a structured eligibility verdict (`Yes / No / Conditional / Insufficient evidence`) and cites the exact policy chunk it relied on.

> Status: **all milestones done (M0–M5)**. Remaining human tasks: hand-verify the 50-question benchmark (`eval/review_priority.md` says which rows to check first), write the report from `docs/report_outline.md`, and record the two videos.

## Results at a glance

| Part | Result | Source |
|---|---|---|
| Phase 1 encoder (5-way clause intent) | test acc 0.925, macro-F1 0.930 | `phase1_transformers/results/` |
| Phase 1 decoder LM | val perplexity 27.8 | 〃 |
| Phase 1 encoder-decoder (clause to plain English) | test ROUGE-L 0.215 (warm start), 0.164 (random init) | 〃 |
| Phase 2 retrieval (hybrid, 256/32) | Recall@5 0.974, MRR 0.852 (dense alone: 0.895 / 0.787) | `eval/results/ablation_retrieval.md` |
| Phase 2 generation (base Qwen2.5-1.5B) | JSON compliance 1.00, citation precision 0.83, eligibility 0.50 | `eval/results/base_hybrid_k5/` |
| Phase 3 QLoRA on the benchmark | correct refusals 0.75 → 0.92, citation precision 0.83 → 0.91, contradicted claims 10.5% → 2.2%, judge faithfulness 4.17 → 4.60 (p = 0.085), eligibility 0.50 → 0.53 (p = 0.45) | `eval/results/base_vs_lora.md` |
| Phase 3 QLoRA on the held-out val split | 0.59 → 0.82 (p = 0.0001) | `eval/results/val_split_eval.json` |

Labels were LLM-drafted and auto-checked. The Phase 3 val split is hand-verified (71/71; 4 labels corrected). The 50-question benchmark is not yet (`verified: false`), so treat the benchmark generation numbers as provisional.

## Repository layout
```
phase1_transformers/   from-scratch Encoder / Decoder / Encoder-Decoder Transformers
phase2_rag/            ingestion, chunking, FAISS index, retrieval, generation, guardrails, evaluation
phase3_peft/           instruction dataset, QLoRA training, adapter, before/after evaluation
data/raw/policies/     our policy corpus (21 PDF + 5 curated Markdown) + manifest.csv
data/raw/              downloaded public datasets (not committed; see below)
data/processed/        generated intermediate files
eval/                  benchmark questions, result tables and plots
app/                   Gradio demo
notebooks/             Colab notebooks for GPU steps
docs/                  handout, plan, explain_*.md, figures
```

## Setup
Python 3.10–3.12 (PyTorch does not support newer versions yet).
```bash
git clone https://github.com/engineergoraya/genai-legal-assistant.git && cd genai-legal-assistant
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
On Google Colab (GPU steps), the notebooks clone this repo and also install `requirements-colab.txt` (bitsandbytes, CUDA only).

**API key (optional).** Only needed to *rebuild* LLM-drafted data or to run the LLM judge; the assistant itself never calls an API. Put one of these in `.env` (git-ignored):
```
GEMINI_API_KEY=...        # used by default (Google Interactions API, gemini-3.5-flash-lite)
ANTHROPIC_API_KEY=...     # alternative
```

**Hardware used:** laptop CPU (Apple M3 Pro; MPS is not used) for Phase 1, indexing and the demo; free Colab T4 for Phase 3 training and the base vs LoRA runs. Seeds: 42 (Phase 1), 462 (Phase 3).

## Data
```bash
python phase1_transformers/data/download_datasets.py   # LexGLUE, Manor & Li, OPP-115
python phase1_transformers/data/check_datasets.py      # prints sizes + examples
python phase2_rag/curate_html.py                       # rebuilds the 5 curated .md policies from saved HTML
python phase2_rag/inspect_corpus.py                    # checks every policy file
```
If a download fails, the script prints the URL and the folder to put the file in.

## Phase 1 — Transformers from scratch
Encoder classifier, decoder LM and encoder-decoder simplifier, all built from our own layers (`phase1_transformers/layers.py`, no `nn.Transformer`/`nn.MultiheadAttention`).
```bash
python phase1_transformers/build_datasets.py     # intent / LM / simplification data + docs/label_mapping.md
python phase1_transformers/tokenizer.py          # our 8k byte-level BPE
python phase1_transformers/masks.py              # prints padding/causal masks for a toy batch
python phase1_transformers/train_classifier.py   # ~1.5 min on CPU
python phase1_transformers/train_lm.py           # ~18 min on CPU, ~2 min on a Colab T4
python phase1_transformers/train_seq2seq.py      # ~2 min; warm-starts from the LM, so run train_lm.py first
python phase1_transformers/train_seq2seq.py --no-warm-start   # ablation
```
Results: `phase1_transformers/results/README.md` (accuracy 0.925 / macro-F1 0.930, LM perplexity 27.8, seq2seq ROUGE-L 0.215). Colab: `notebooks/phase1_colab.ipynb`. Explainer: `docs/explain_phase1.md`.
Optional extra seq2seq training pairs: `python phase1_transformers/make_simplification_pairs.py --n 300` (needs `ANTHROPIC_API_KEY` in `.env`; output must be reviewed before use).

## Phase 2 — RAG pipeline
Ingest → section-aware chunks (`D07_S3_C2`) → bge-small + FAISS and BM25, fused with RRF → Qwen2.5-1.5B-Instruct → JSON verdict with citations, wrapped in guardrails (legal-advice refusal, similarity threshold, schema validation + one repair, citation check). Defaults: `phase2_rag/configs/rag.yaml`.
```bash
python phase2_rag/ingest.py              # 26 docs -> 625 sections (cleaning rules: phase2_rag/configs/ingest.yaml)
python phase2_rag/chunking.py --all      # 256/32 (default), 384/48, 512/64
python phase2_rag/index.py --all         # bge-small and MiniLM FAISS indexes for every chunking
python phase2_rag/retrieve.py "Is water damage covered by the iPhone warranty?"     # retrieval only
python phase2_rag/pipeline.py "Can I return opened software to Apple?"              # full answer (loads Qwen)
python phase2_rag/tune_threshold.py      # threshold on the dev split + docs/figures/threshold_score_distribution.png
python phase2_rag/ablate.py              # retrieval ablation table + plot (no LLM)
python eval/evaluate.py --run base_hybrid_k5          # full benchmark run (CPU ~25 min, T4 ~6 min)
python phase2_rag/ablate.py --with-llm   # top-k 3/5/8 and dense vs hybrid (Colab recommended)
```
Benchmark: `eval/benchmark.jsonl` (50 questions, drafted with an LLM and auto-checked; **`verified: false` until checked by hand**, then use `--verified-only`). Rebuild drafts: `python eval/make_benchmark.py --draft --draft-yes --crosscheck --select` (needs `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` in `.env`). Results: `eval/results/`. Colab: `notebooks/phase2_colab.ipynb`. Explainer: `docs/explain_phase2.md`.

## Phase 3 — QLoRA fine-tuning
Fine-tunes the Phase 2 generator (Qwen2.5-1.5B-Instruct) with 4-bit NF4 QLoRA. Settings: r=16, alpha=32, all 7 projection layers (1.18 % of parameters trainable), loss on the answer JSON only. Training data uses the exact inference input: system prompt + question + our retriever's top 5 chunks.
```bash
python phase3_peft/build_dataset.py --all     # questions -> targets -> cross-check -> tie-break -> train/val (needs GEMINI_API_KEY; resumable)
python phase3_peft/review_val.py              # import the hand-checked phase3_peft/data/val_review.csv
python phase3_peft/train_qlora.py             # Colab T4 -> phase3_peft/adapter (train_log.json, loss_curve.png)
python eval/evaluate.py --run lora_hybrid_k5 --adapter phase3_peft/adapter
python eval/compare_base_vs_lora.py           # eval/results/base_vs_lora.md + docs/figures/base_vs_lora*.png
```
Results (Colab T4, same retriever and k): on the 50-question benchmark the adapter improves fallback accuracy 0.75 → 0.92, citation precision 0.83 → 0.91 and NLI-contradicted claims 10.5% → 2.2%, but eligibility accuracy only 0.50 → 0.53 (McNemar p = 0.45, not significant). On the 71-example held-out val split it is 0.59 → 0.82 (p = 0.0001). Conditional is still the weak label; see `eval/results/base_vs_lora.md` and `eval/error_analysis.md`. `python phase3_peft/eval_val.py` reproduces the val numbers.

Dataset report: `phase3_peft/data/report.md`. Config: `phase3_peft/configs/qlora.yaml`. Colab: `notebooks/phase3_colab.ipynb`. Error analysis: `eval/error_analysis.md`. Explainer: `docs/explain_phase3.md`.

## Demo
Gradio app on top of the same `RAG.answer()` used for evaluation. Controls: Base / Base + LoRA toggle (one model; LoRA switched with peft `disable_adapter`), Hybrid vs Dense retrieval, top-k slider, and claim checking on or off. It shows a verdict card, a claim-by-claim NLI check, the retrieved chunks (cited ones outlined, evidence sentences highlighted) and the raw trace.
```bash
python app/gradio_app.py                     # http://127.0.0.1:7860   (--share on Colab)
python phase2_rag/verify_claims.py --demo    # NLI claim check on the error-analysis cases
python phase2_rag/verify_claims.py --run base_hybrid_k5   # claim metrics for a benchmark run
```
Claim check: each answer sentence and condition is tested against the cited chunks with `cross-encoder/nli-deberta-v3-base` and labelled supported, contradicted, unsupported, or supported only by an uncited chunk. Explainer: `docs/explain_m4.md`. Video walkthrough: `docs/demo_script.md`.

## Reproducing the tables and figures
Every number in the report comes from a file under `eval/results/`, `phase1_transformers/results/` or `phase3_peft/adapter/`. Rebuild the report material from those files (no model is run):
```bash
python docs/make_figures.py        # docs/figures/*.png + docs/figures/tables/*.{md,csv,tex}; renders architecture.mmd if Node + Chrome exist
```

| Report item | Produced by | Output |
|---|---|---|
| Architecture diagram | `docs/figures/architecture.mmd` → `docs/make_figures.py` | `docs/figures/architecture.png` |
| Phase 1 table + loss curves | `phase1_transformers/train_classifier.py`, `train_lm.py`, `train_seq2seq.py` (+ `--no-warm-start`) | `tables/t2_phase1`, `p1_*_loss.png`, `p1_classifier_confusion.png` |
| Class balance | `phase1_transformers/build_datasets.py` | `intent_class_balance.png`, `docs/label_mapping.md` |
| Corpus table | `data/raw/policies/manifest.csv`, `phase2_rag/ingest.py`, `chunking.py` | `tables/t1_corpus` |
| Retrieval ablation | `python phase2_rag/ablate.py` | `tables/t3_retrieval_ablation`, `ablation_retrieval.png` |
| Threshold choice | `python phase2_rag/tune_threshold.py` | `threshold_score_distribution.png`, `eval/results/threshold/` |
| Generation ablation (top-k, dense vs hybrid) | `python phase2_rag/ablate.py --with-llm` | `tables/t4_generation_ablation`, `ablation_generation.png` |
| Benchmark composition | `eval/benchmark.jsonl` | `tables/t7_benchmark` |
| Base vs LoRA | Colab: `evaluate.py` base + `--adapter`, `verify_claims.py --run`, then `python eval/compare_base_vs_lora.py` | `tables/t5_base_vs_lora`, `base_vs_lora*.png`, `eval/results/base_vs_lora.md` |
| Val split, adapter on/off | `python phase3_peft/eval_val.py` | `tables/t6_val_split`, `eval/results/val_split_eval.json` |
| QLoRA loss curve | `phase3_peft/train_qlora.py` | `p3_qlora_loss.png` |
| LLM-judge faithfulness | `python eval/evaluate.py --run <run> --rescore --judge --no-bertscore` (resumable; cache in `eval/results/<run>/judge_cache.json`) | `judge_faithfulness`, `judge_model`, `judge_n` in `summary.json` |
| Error analysis | by hand, from `eval/results/*/per_question.csv` and `base_vs_lora_flips.csv` | `eval/error_analysis.md` |

Report plan (IEEE, 4–6 pages, figures and numbers per section): `docs/report_outline.md`.

**Videos.** Demo and evaluation video: `docs/demo_script.md`. Code walkthrough: the `docs/explain_*.md` files list each file's key functions, tensor shapes and viva questions.

## Credits and citations
**Code we followed**
- A. Karpathy, *minGPT*, https://github.com/karpathy/minGPT
- A. Rush et al., *The Annotated Transformer*, Harvard NLP, https://nlp.seas.harvard.edu/annotated-transformer/

**Datasets**
- I. Chalkidis et al., "LexGLUE: A Benchmark Dataset for Legal Language Understanding in English," ACL 2022 (`ledgar`, `unfair_tos`), https://huggingface.co/datasets/coastalcph/lex_glue
- L. Manor and J. J. Li, "Plain English Summarization of Contracts," NLLP Workshop 2019, https://github.com/lauramanor/legal_summarization
- S. Wilson et al., "The Creation and Analysis of a Website Privacy Policy Corpus" (OPP-115), ACL 2016, https://usableprivacy.org/data
- Company policy documents in `data/raw/policies/` belong to their respective companies; see `manifest.csv` for sources and access dates. Used for non-commercial academic research only.

**Models**: Qwen2.5-1.5B-Instruct (Qwen Team, "Qwen2.5 Technical Report," 2024); BAAI/bge-small-en-v1.5 (S. Xiao et al., "C-Pack," 2023); sentence-transformers/all-MiniLM-L6-v2; cross-encoder/nli-deberta-v3-base (P. He et al., "DeBERTaV3," ICLR 2023) for the claim check; roberta-large (BERTScore). Benchmark, dev and Phase 3 training questions and targets were drafted with Google Gemini (gemini-3.5-flash-lite), which also serves as the LLM judge. Gemini never produces the assistant's answers, and all drafted data must be human-verified.

**Architecture and fine-tuning**: A. Vaswani et al., "Attention Is All You Need," NeurIPS 2017. P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," NeurIPS 2020. E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," ICLR 2022. T. Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs," NeurIPS 2023. Libraries: PyTorch, Hugging Face transformers / peft / trl, bitsandbytes, FAISS, rank-bm25, Gradio.

**Evaluation**: L. Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena," NeurIPS 2023.

**Methods**: G. Cormack, C. Clarke, S. Büttcher, "Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods," SIGIR 2009. S. Robertson, H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond," 2009. T. Zhang et al., "BERTScore," ICLR 2020. C.-Y. Lin, "ROUGE," 2004.
