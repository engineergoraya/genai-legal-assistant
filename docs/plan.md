# Project Plan — DS462 Track 2: Legal & Policy Compliance Assistant

Goal: a consumer-policy assistant that answers questions about refunds, warranties, privacy and liability from ~30 real policy documents, returns a structured verdict (`Yes / No / Conditional / Insufficient evidence`) and cites the exact chunk it used.

Grading weights we optimise for (from the handout): Phase 1 = 10, Phase 2 = 10, Phase 3 = 10, Evaluation = 10, Report = 5, Videos = 30 (Video 2 = 20: **every member explains their own code**), Viva = 25, Bonus = +10 (hybrid BM25 +4, Gradio UI +3, claim-level citation check +3).
→ Over half the marks depend on each of us explaining our own code. Owners below are real owners: you write it, you run it, you defend it.

---

## Ownership split

| Member | Owns | Explains in Video 2 | Viva focus |
|---|---|---|---|
| **A — Phase 1** | `phase1_transformers/` (layers, masks, tokenizer, 3 models, training, plots) | attention blocks, padding/causal masks, cross-attention, one tensor-shape walk-through | attention math, masking, pre-LN vs post-LN, teacher forcing, perplexity |
| **B — Phase 2 + Evaluation** | `phase2_rag/`, `eval/`, `app/` | chunking logic, similarity fallback threshold, citation prompt, guardrails | chunk size trade-offs, top-k, Recall@k/MRR, threshold tuning, hybrid RRF |
| **C — Phase 3 + Dataset** | `phase3_peft/`, `data/raw/policies/manifest.csv`, benchmark verification, Colab notebooks | instruction dataset formatting, QLoRA config, loss masking, adapter integration | LoRA math (W + BA, r, α/r scaling), NF4, trainable %, before/after results |

Shared: README, report (each member writes their phase section), error analysis (B + C together).
Cross-review rule: each member reads one other member's `docs/explain_*.md` and asks them the viva questions in it.

---

## Milestones

### M0 — Setup and plan *(this milestone)*
| File | Purpose |
|---|---|
| `requirements.txt`, `requirements-colab.txt` | pinned deps (local CPU/MPS; Colab GPU extras) |
| `.gitignore`, `README.md` (skeleton) | repo hygiene |
| `docs/plan.md` | this file |
| `phase1_transformers/data/download_datasets.py` | LexGLUE `ledgar` + `unfair_tos`, Manor & Li summaries, OPP-115 |
| `phase1_transformers/data/check_datasets.py` | loads everything, prints sizes and examples |
| `phase2_rag/inspect_corpus.py` | opens every policy PDF, prints pages/chars, flags parsing problems |
| `data/raw/policies/manifest.csv` | one row per policy document (draft; C verifies) |

### M1 — Phase 1: three Transformers from scratch (Owner: A)
| File | Purpose |
|---|---|
| `phase1_transformers/build_datasets.py` | builds the intent-classification set (label mapping), LM corpus, simplification pairs |
| `phase1_transformers/make_simplification_pairs.py` | optional: extra (clause → plain English) pairs from an LLM API, saved for review |
| `phase1_transformers/tokenizer.py` | our own BPE tokenizer (PAD, BOS, EOS, UNK, CLS) |
| `phase1_transformers/masks.py` | `make_padding_mask`, `make_causal_mask` + toy test |
| `phase1_transformers/layers.py` | embeddings, sinusoidal PE, multi-head attention, FFN, encoder/decoder blocks |
| `phase1_transformers/models.py` | `EncoderClassifier`, `DecoderLM`, `Seq2Seq` |
| `phase1_transformers/train_{classifier,lm,seq2seq}.py` + `configs/*.yaml` | training with warmup, clipping, early stopping |
| `phase1_transformers/results/` | loss curves, confusion matrix, metrics JSON, ≥3 sanity checks per model |
| `docs/label_mapping.md`, `docs/explain_phase1.md` | mapping table + class balance; tensor-shape walk-through |

### M2 — Phase 2: RAG with citations and guardrails (Owner: B) — done
`ingest.py` (+ `configs/ingest.yaml`), `chunking.py`, `index.py`, `retrieve.py` (dense / BM25 / hybrid RRF), `generate.py` (Qwen2.5-1.5B-Instruct, JSON prompt, `--adapter`), `guardrails.py` (refusal, threshold, pydantic + syntax repair + retry, citation check), `pipeline.py` (+ `configs/rag.yaml`), `tune_threshold.py`, `ablate.py`, `llm_api.py` (drafting LLM: Gemini/Claude), `compat.py` (macOS torch+faiss fix), `eval/make_benchmark.py`, `eval/benchmark.jsonl` (50 Qs, `verified:false`), `eval/review_benchmark.py` (CSV round trip for hand-checking), `eval/evaluate.py`, `phase2_rag/data/dev_questions.jsonl`, `notebooks/phase2_colab.ipynb`, `docs/explain_phase2.md`.

### M3 — Phase 3: QLoRA (Owner: C) — done (trained on Colab T4, 20 Dec 2026)
`build_dataset.py` (500–800 examples, overlap check vs benchmark), `data/val_review.csv`, `train_qlora.py`, `notebooks/phase3_colab.ipynb`, `adapter/`, `--adapter` flag in Phase 2, `eval/compare_base_vs_lora.py`, `eval/error_analysis.md`, `docs/explain_phase3.md`, `phase3_peft/review_val.py` (val review import), `phase3_peft/eval_val.py` (val split, adapter on/off), `configs/qlora.yaml`.

### M4 — Demo + bonus (Owner: B, with C) — done
`app/gradio_app.py` (Base/LoRA toggle, hybrid toggle, top-k slider, chunk highlighting), `phase2_rag/verify_claims.py` (NLI claim check), `docs/demo_script.md`.

### M5 — Report material (all) — done
`docs/figures/` (architecture.mmd + PNG, all plots, `tables/` in md/csv/tex), `docs/make_figures.py` (rebuilds them), `docs/report_outline.md`, final `README.md`, `docs/explain_m5.md`.

---

## Compute plan
| Work | Where | Why |
|---|---|---|
| Phase 1 training | Laptop (Apple M3 Pro, PyTorch MPS) or Colab T4 | models ≤ ~5 M params; target < 20 min each |
| Ingestion, chunking, indexing, retrieval eval | Laptop | bge-small is 33 M params, fine on CPU/MPS |
| Phase 2 generation, benchmark runs | Colab T4 (notebook) | Qwen2.5-1.5B in fp16 ≈ 3.5 GB VRAM |
| Phase 3 QLoRA | Colab T4 (notebook) | needs CUDA for bitsandbytes 4-bit |

## Risks and mitigations
- **Scanned / image-only PDFs** → `inspect_corpus.py` flags low text-per-page; we re-save those as HTML or replace them.
- **Small seq2seq dataset** (Manor & Li ≈ 450 pairs) → optional LLM-generated pairs for training only; test split stays human-written.
- **Benchmark quality decides the evaluation marks** → Member C hand-verifies every question (`verified: true`) before final runs.
- **Colab session limits** → every notebook step saves to disk/Drive and can resume.
