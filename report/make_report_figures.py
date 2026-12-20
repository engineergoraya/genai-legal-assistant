"""Vector figures for the IEEE report, sized for a 3.5-inch column (8 pt text). Reads saved results only.

    python report/make_report_figures.py      -> report/figures/*.pdf (+ copied PNGs)
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
RES = ROOT / "eval" / "results"
P1 = ROOT / "phase1_transformers" / "results"
COL = 3.45                                   # IEEE column width in inches
BLUE, GREY, ORANGE, RED = "#2f6fdb", "#9aa5b1", "#e08a2c", "#c0392b"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
                     "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("  ", name + ".pdf")


def p1_losses():
    fig, axes = plt.subplots(1, 3, figsize=(COL * 2.05, 1.55))
    titles = {"classifier": "(a) Encoder classifier", "lm": "(b) Decoder LM", "seq2seq": "(c) Encoder-decoder"}
    for ax, (m, t) in zip(axes, titles.items()):
        h = json.loads((P1 / m / "history.json").read_text())
        ax.plot(h["epoch"], h["train_loss"], color=BLUE, label="train")
        ax.plot(h["epoch"], h["val_loss"], color=ORANGE, label="val")
        best = int(np.argmin(h["val_loss"]))
        ax.scatter([h["epoch"][best]], [h["val_loss"][best]], s=12, color=RED, zorder=3, label="best val")
        ax.set_title(t)
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy")
    axes[0].legend(frameon=False)
    fig.tight_layout(w_pad=1.0)
    save(fig, "p1_losses")


def masks():
    sys.path.insert(0, str(ROOT / "phase1_transformers"))
    import torch
    from masks import make_causal_mask, make_decoder_self_mask, make_padding_mask
    ids = torch.tensor([[5, 9, 7, 4, 0, 0]])                         # (B=1, T=6), last two are [PAD]=0
    pad = make_padding_mask(ids).float().reshape(1, -1).expand(6, 6)  # key mask broadcast over queries
    causal = make_causal_mask(6).float().reshape(6, 6)
    dec = make_decoder_self_mask(ids).float().reshape(6, 6)
    fig, axes = plt.subplots(1, 3, figsize=(COL, 1.35))
    for ax, m, t in zip(axes, (pad, causal, dec), ("(a) padding", "(b) causal", "(c) padding + causal")):
        ax.imshow(m.numpy(), cmap="Blues", vmin=0, vmax=1.4)
        ax.set_title(t)
        ax.set_xticks(range(6), ["k1", "k2", "k3", "k4", "P", "P"], fontsize=6)
        ax.set_yticks(range(6), [f"q{i}" for i in range(1, 7)], fontsize=6)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(w_pad=0.6)
    save(fig, "masks")


def qlora_loss():
    d = json.loads((ROOT / "phase3_peft" / "adapter" / "train_log.json").read_text())
    tr = [(h["step"], h["loss"]) for h in d["history"] if "loss" in h]
    va = [(h["step"], h["eval_loss"]) for h in d["history"] if "eval_loss" in h]
    va = sorted(set(va))
    fig, ax = plt.subplots(figsize=(COL, 1.6))
    ax.plot(*zip(*tr), color=BLUE, label="train (answer tokens only)")
    ax.plot(*zip(*va), color=ORANGE, marker="o", ms=3, label="val")
    ax.axvline(30, color=GREY, lw=0.6, ls=":")
    ax.text(30.5, max(l for _, l in tr) * 0.97, "epoch 1 | epoch 2", fontsize=6, color="#57606a")
    ax.set_xlabel("optimizer step (effective batch 16)")
    ax.set_ylabel("cross-entropy")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "qlora_loss")


def base_vs_lora():
    rows = {r["metric"]: r for r in csv.DictReader(open(RES / "base_vs_lora.csv"))}
    show = [("Eligibility accuracy", "Elig.\nacc."), ("Citation precision", "Cite\nprec."),
            ("Citation recall", "Cite\nrecall"), ("Fallback accuracy", "Fallback\nacc."),
            ("Answers fully supported (NLI)", "Fully\nsupported"), ("Claims contradicted (NLI) rate", "Contra-\ndicted ↓"),
            ("Missed-exception rate", "Missed\nexc. ↓")]
    b = [float(rows[k]["base_hybrid_k5"]) for k, _ in show]
    lo = [float(rows[k]["lora_hybrid_k5"]) for k, _ in show]
    x = np.arange(len(show))
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    for off, vals, c, lab in ((-0.19, b, GREY, "Base"), (0.19, lo, BLUE, "Base + LoRA")):
        bars = ax.bar(x + off, vals, 0.38, color=c, label=lab)
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=5.5)
    ax.set_xticks(x, [s for _, s in show], fontsize=6)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("score")
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.13))
    fig.tight_layout()
    save(fig, "base_vs_lora")


def confusion():
    labels = ["Yes", "No", "Conditional", "Insufficient evidence"]
    short = ["Yes", "No", "Cond.", "Insuff."]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75))
    for ax, (run, title) in zip(axes, (("base_hybrid_k5", "Base"), ("lora_hybrid_k5", "Base + LoRA"))):
        rows = list(csv.DictReader(open(RES / run / "per_question.csv")))
        rows = [r for r in rows if r["category"] in ("normal", "edge")]
        m = np.zeros((4, 4), int)
        for r in rows:
            if r["pred_eligibility"] in labels:
                m[labels.index(r["gold_eligibility"]), labels.index(r["pred_eligibility"])] += 1
        acc = np.trace(m) / len(rows)
        ax.imshow(m, cmap="Blues", vmin=0, vmax=14)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=7, color="white" if m[i, j] > 7 else "black")
        ax.set_xticks(range(4), short, fontsize=6)
        ax.set_yticks(range(4), short, fontsize=6)
        ax.set_xlabel("predicted")
        ax.set_title(f"{title} (acc. {acc:.3f}, n={len(rows)})")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("gold")
    fig.tight_layout(w_pad=0.8)
    save(fig, "confusion")


def retrieval_ablation():
    rows = list(csv.DictReader(open(RES / "ablation_retrieval.csv")))
    rows = [r for r in rows if r["embedder"] in ("bge", "-")]
    sizes = ["256", "384", "512"]
    modes = [("dense", GREY, "dense (bge)"), ("bm25", ORANGE, "BM25"), ("hybrid", BLUE, "hybrid (RRF)")]
    x = np.arange(len(sizes))
    fig, ax = plt.subplots(figsize=(COL, 1.5))
    for i, (m, c, lab) in enumerate(modes):
        v = [float(next(r for r in rows if r["chunk_size"] == s and r["mode"] == m)["mrr"]) for s in sizes]
        bars = ax.bar(x + (i - 1) * 0.26, v, 0.26, color=c, label=lab)
        for bb, val in zip(bars, v):
            ax.text(bb.get_x() + bb.get_width() / 2, val + 0.008, f"{val:.2f}", ha="center", fontsize=5.5)
    ax.set_xticks(x, [f"{s} tokens" for s in sizes])
    ax.set_ylim(0.7, 0.92)
    ax.set_ylabel("MRR")
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.2))
    fig.tight_layout()
    save(fig, "retrieval_mrr")


def copies():
    for src, dst in ((ROOT / "docs/figures/threshold_score_distribution.png", "threshold_score_distribution.png"),
                     (ROOT / "docs/figures/architecture.png", "architecture_full.png")):
        shutil.copy2(src, FIG / dst)
        print("  ", dst, "(copied)")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (p1_losses, masks, qlora_loss, base_vs_lora, confusion, retrieval_ablation, copies):
        f()
