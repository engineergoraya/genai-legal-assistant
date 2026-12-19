"""Tune the similarity-fallback threshold on the DEV questions (never on the benchmark).

For every dev question we take the best dense cosine of the retriever. Answerable questions should
score high, unanswerable / out-of-scope ones low. We sweep the threshold and keep the one with the
best balanced accuracy (mean of: answerable kept, negatives rejected); ties -> the lower threshold
(fewer wrong "Insufficient evidence" answers). Writes the value into configs/rag.yaml and saves a plot.

Run:  python phase2_rag/tune_threshold.py
"""
import json
import re
from pathlib import Path

import compat  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from guardrails import refuse_reason  # noqa: E402
from retrieve import Retriever  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "phase2_rag" / "data" / "dev_questions.jsonl"
CFG = ROOT / "phase2_rag" / "configs" / "rag.yaml"
OUT = ROOT / "eval" / "results" / "threshold"
FIG = ROOT / "docs" / "figures" / "threshold_score_distribution.png"


def main():
    items = [json.loads(l) for l in open(DEV)]
    items = [q for q in items if not refuse_reason(q["question"])]     # refusals never reach the threshold
    r = Retriever("dense")
    pos = np.array([r.best_dense(q["question"]) for q in items if q["category"] in ("normal", "edge")])
    neg = np.array([r.best_dense(q["question"]) for q in items if q["category"] not in ("normal", "edge")])

    grid = np.round(np.arange(0.30, 0.90, 0.005), 3)
    rows = []
    for t in grid:
        tpr = float((pos >= t).mean())          # answerable that pass
        tnr = float((neg < t).mean())           # negatives that are rejected
        rows.append({"threshold": float(t), "answerable_kept": tpr, "negatives_rejected": tnr,
                     "balanced_accuracy": (tpr + tnr) / 2})
    best = max(rows, key=lambda x: (round(x["balanced_accuracy"], 6), -x["threshold"]))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sweep.json").write_text(json.dumps(rows, indent=1))
    (OUT / "chosen.json").write_text(json.dumps({**best, "n_answerable": len(pos), "n_negative": len(neg)},
                                                indent=2))
    cfg = CFG.read_text()
    cfg = re.sub(r"threshold: [0-9.]+", f"threshold: {best['threshold']:.3f}", cfg)
    CFG.write_text(cfg)

    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0.2, 1.0, 33)
    ax.hist(pos, bins=bins, alpha=0.6, label=f"answerable (n={len(pos)})", color="#2a9d8f")
    ax.hist(neg, bins=bins, alpha=0.6, label=f"unanswerable / out-of-scope (n={len(neg)})", color="#e76f51")
    ax.axvline(best["threshold"], color="k", ls="--", label=f"threshold = {best['threshold']:.3f}")
    ax.set_xlabel("best retrieval score (cosine, bge-small)")
    ax.set_ylabel("dev questions")
    ax.set_title("Similarity fallback threshold (dev split)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    fig.savefig(OUT / "score_distribution.png", dpi=150)

    print(f"answerable  cos: mean {pos.mean():.3f}  min {pos.min():.3f}")
    print(f"negatives   cos: mean {neg.mean():.3f}  max {neg.max():.3f}")
    print(f"chosen threshold {best['threshold']:.3f}: answerable kept {best['answerable_kept']:.2%}, "
          f"negatives rejected {best['negatives_rejected']:.2%}, balanced acc {best['balanced_accuracy']:.3f}")
    print(f"-> {CFG.relative_to(ROOT)} updated, plot {FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
