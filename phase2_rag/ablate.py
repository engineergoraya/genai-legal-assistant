"""Ablations.

Retrieval (fast, no LLM, runs on a laptop):
    chunk size (256/384/512) x embedder (bge / MiniLM) x retrieval (dense / BM25 / hybrid)
    -> Recall@1/3/5, MRR on the answerable benchmark questions
Generation (needs the LLM; Colab T4 recommended):  --with-llm
    top-k 3 / 5 / 8 with the default retriever, and dense vs hybrid at k=5 -> eval/evaluate.py runs

Outputs: eval/results/ablation_retrieval.csv / .md, docs/figures/ablation_retrieval.png,
         eval/results/ablation_generation.csv (with --with-llm)
Run:  python phase2_rag/ablate.py [--with-llm]
"""
import argparse
import subprocess
import sys
from pathlib import Path

import compat  # noqa: F401
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from evaluate import gold_for_config, load_bench, retrieval_metrics  # noqa: E402

from chunking import CONFIGS, load_chunks  # noqa: E402
from retrieve import Retriever  # noqa: E402

RES = ROOT / "eval" / "results"


def retrieval_ablation():
    items = [q for q in load_bench() if q["category"] in ("normal", "edge")]
    rows = []
    for embedder in ("bge", "minilm"):
        for size, overlap in CONFIGS:
            chunks = load_chunks(size, overlap)
            by_doc = {}
            for c in chunks:
                by_doc.setdefault(c["doc_id"], []).append(c)
            for mode in ("dense", "bm25", "hybrid"):
                if mode == "bm25" and embedder == "minilm":
                    continue                                   # BM25 does not use the embedder
                r = Retriever(mode, embedder, size, overlap)
                ms = []
                for q in items:
                    gold = gold_for_config(q, by_doc, size, overlap)
                    if not gold:
                        continue
                    ranked = [h["chunk_id"] for h in r.search(q["question"], 10)]
                    ms.append(retrieval_metrics(ranked, gold))
                df = pd.DataFrame(ms)
                row = {"embedder": "-" if mode == "bm25" else embedder, "chunk_size": size, "overlap": overlap,
                       "mode": mode, "n": len(df), **{c: round(df[c].mean(), 4) for c in df.columns}}
                rows.append(row)
                print(f"{row['embedder']:6s} {size}/{overlap:<3d} {mode:6s} R@1 {row['recall@1']:.3f} "
                      f"R@3 {row['recall@3']:.3f} R@5 {row['recall@5']:.3f} MRR {row['mrr']:.3f}  (n={row['n']})")
    out = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    out.to_csv(RES / "ablation_retrieval.csv", index=False)
    (RES / "ablation_retrieval.md").write_text(out.to_markdown(index=False))

    fig, ax = plt.subplots(figsize=(9, 4))
    labels = [f"{r.embedder}\n{r.chunk_size}\n{r['mode']}" for _, r in out.iterrows()]
    x = range(len(out))
    ax.bar([i - 0.2 for i in x], out["recall@5"], width=0.4, label="Recall@5", color="#264653")
    ax.bar([i + 0.2 for i in x], out["mrr"], width=0.4, label="MRR", color="#e9c46a")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylim(0.5, 1.02)
    ax.set_title("Retrieval ablation (benchmark, answerable questions)")
    ax.legend(loc="lower right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "ablation_retrieval.png", dpi=150)
    print(f"-> {(RES / 'ablation_retrieval.csv').relative_to(ROOT)}, docs/figures/ablation_retrieval.png")


def generation_ablation():
    runs = [("base_hybrid_k3", ["--mode", "hybrid", "--k", "3"]),
            ("base_hybrid_k5", ["--mode", "hybrid", "--k", "5"]),
            ("base_hybrid_k8", ["--mode", "hybrid", "--k", "8"]),
            ("base_dense_k5", ["--mode", "dense", "--k", "5"])]
    for name, extra in runs:
        if (RES / name / "summary.json").exists():
            print(f"{name}: already done (delete eval/results/{name} to rerun)")
            continue
        subprocess.run([sys.executable, str(ROOT / "eval" / "evaluate.py"), "--run", name, *extra], check=True)
    summ = pd.read_csv(RES / "summary.csv").set_index("run").loc[[n for n, _ in runs]].reset_index()
    summ.to_csv(RES / "ablation_generation.csv", index=False)
    metrics = ["eligibility_accuracy", "citation_precision", "citation_recall", "missed_exception_rate",
               "fallback_accuracy", "rougeL", "bertscore_f1"]
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.8 / len(summ)
    for i, (_, r) in enumerate(summ.iterrows()):
        ax.bar([m + i * w for m in range(len(metrics))], [r[c] for c in metrics], width=w, label=r["run"])
    ax.set_xticks([m + 0.4 - w / 2 for m in range(len(metrics))])
    ax.set_xticklabels([m.replace("_", " ") + (" (lower=better)" if "missed" in m else "") for m in metrics], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title("Generation ablation (Qwen2.5-1.5B, 50-question benchmark)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "ablation_generation.png", dpi=150)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-llm", action="store_true")
    args = ap.parse_args()
    retrieval_ablation()
    if args.with_llm:
        generation_ablation()
