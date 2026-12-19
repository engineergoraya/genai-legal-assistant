# Milestone 0 — Setup, data download and corpus check

## What each file does
| File | What it does |
|---|---|
| `requirements.txt` | Pinned packages for the laptop (CPU / Apple MPS). Pinned = exact versions, so every member and Colab get the same behaviour. |
| `requirements-colab.txt` | Extra GPU-only packages for Phase 3 (`bitsandbytes`, `peft`, `trl`, `accelerate`). They need CUDA, so they are installed only on Colab. |
| `.gitignore` | Keeps the virtual env, `.env` (API keys), large downloaded datasets and model checkpoints out of git. Our policy PDFs **are** committed because they are the RAG corpus. |
| `phase1_transformers/data/download_datasets.py` | Downloads LexGLUE (`ledgar`, `unfair_tos`) as parquet from Hugging Face, the Manor & Li summary pairs from GitHub, and the OPP-115 zip. Skips files already downloaded. If a download fails it prints the URL and folder for a manual download; it never makes up data. |
| `phase1_transformers/data/check_datasets.py` | Loads every dataset and prints split sizes, the label counts we care about, and one example. |
| `phase2_rag/inspect_corpus.py` | Opens each policy PDF with PyMuPDF and reports pages, characters and characters per page; flags pages with almost no text (scanned or failed print). Also pulls the source URL and date out of the browser's print footer. |
| `phase2_rag/curate_html.py` | Rebuilds the 5 curated Markdown policies from saved web pages in `data/raw/policies_source_html/`, cutting out older versions / other regions and keeping headings. |
| `data/raw/policies/manifest.csv` | One row per document: `doc_id, file, company, doc_type, country, product_category, source_url, date_accessed, status, notes`. `doc_id` (D01..D30) is the ID used in every chunk ID later (`D07_S3_C2`). |

## Dataset sizes (from `check_datasets.py`)
| Dataset | Size | Used for |
|---|---|---|
| LexGLUE `ledgar` | 60k / 10k / 10k (train/val/test), 100 classes | Warranty (`Warranties` 499), Liability (`Indemnifications` 936 + `Indemnity` 271), decoder LM text |
| LexGLUE `unfair_tos` | 5,532 / 2,275 / 1,607 sentences, 8 multi-labels | Liability (`Limitation of liability` 191), decoder LM text |
| Manor & Li | 446 human-written (clause, plain English) pairs | Seq2seq simplification |
| OPP-115 | 115 privacy policies, 3,792 segments | Privacy class |
| Our policies | 26 documents (21 PDF + 5 curated Markdown), ~662k characters | RAG corpus + Refund class |

## Design choices and why
- **Python 3.11 virtual env, not the system Python 3.15.** PyTorch has no wheels for 3.15 yet.
- **Parquet straight from the Hub, not `load_dataset("coastalcph/lex_glue")`.** The original dataset uses a loading script, which recent versions of `datasets` no longer run. The auto-converted parquet files contain the same data.
- **Label names saved next to the parquet.** Parquet stores labels as integers only; `label_names.json` turns 98 into "Warranties".
- **Refund has no public source.** None of LexGLUE or OPP-115 has a refund label, so in Milestone 1 Refund examples come from our own return-policy documents using keyword rules. The class will be smaller, so we reweight the loss.
- **A corpus check before any ingestion code.** "Print to PDF" from a browser can silently lose text. The check found 9 files with no or broken policy text. They are kept in `data/raw/policies_rejected/` with the reason for each; 5 were replaced by clean versions built from the official web pages with `phase2_rag/curate_html.py` (keeping only the current version / one region), and the rest were dropped. A RAG system cannot cite text it never ingested.

## Likely viva questions
1. **Why pin package versions?** So results are reproducible: a newer `transformers` or `faiss` can change tokenisation, defaults or scores. Every member and Colab run the same code with the same libraries.
2. **Why is `ledgar` "Warranties" not a perfect match for consumer warranties?** LEDGAR comes from SEC company contracts, so its "warranties" are corporate representations ("the Borrower warrants…"), not product warranties. We add warranty clauses from our own corpus to close the gap and report it as a limitation.
3. **How did you detect broken PDFs?** By characters per page: a normal text page has 1,000–5,000 characters; Airbnb had about 100 per page (only the header and footer), and others were short lookup pages. We then read the start of each suspicious file to confirm.
4. **Why does the manifest have `country` and `product_category`?** Policies differ by country and product. These fields go into every chunk's metadata so the assistant can say "According to Apple's US warranty…" and return `Insufficient evidence` when asked about a country or product we do not cover.
5. **Why is OPP-115 used only for the Privacy class?** It is a corpus of privacy policies; every annotated segment is about data practices, so it supplies clean Privacy examples but nothing for the other classes.
6. **Why are the large datasets not committed to git?** They are big (OPP-115 alone is ~436 MB unzipped) and can be re-downloaded with one command; committing them would bloat the repo.
