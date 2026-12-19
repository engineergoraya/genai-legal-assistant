"""Train the encoder-only (BERT-style) intent classifier.

Run:  python phase1_transformers/train_classifier.py [--config phase1_transformers/configs/classifier.yaml]
Out:  phase1_transformers/results/classifier/  (loss_curve.png, confusion_matrix.png, metrics.json, sanity_checks.md)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from models import EncoderClassifier, count_params
from tokenizer import LegalTokenizer
from train_utils import fit, get_device, load_config, pad_batch, set_seed

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "processed" / "phase1"
LABELS = ["Refund", "Privacy", "Warranty", "Liability", "Other"]

SANITY_QUESTIONS = [  # consumer questions: a different text style from the training clauses
    "Can I get my money back if the shoes I ordered online don't fit?",
    "Does the company sell my personal data to advertisers?",
    "My phone screen stopped working after 3 months, will they fix it for free?",
    "Is the company responsible if their app causes me to lose money?",
    "How do I change the email address on my account?",
]


def make_loader(df, tok, max_len, batch_size, shuffle):
    items = [(tok.encode(t, max_len=max_len, add_cls=True), LABELS.index(l)) for t, l in zip(df.text, df.label)]
    collate = lambda b: (pad_batch([x for x, _ in b], tok.pad_id), torch.tensor([y for _, y in b]))
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, gold = [], []
    for ids, y in loader:
        preds += model(ids.to(device)).argmax(-1).tolist()  # (B, C) -> (B,)
        gold += y.tolist()
    return gold, preds


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(5, 4.4))
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=30)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Intent classifier — test confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "configs" / "classifier.yaml"))
    cfg = load_config(ap.parse_args().config)
    set_seed(cfg["seed"])
    device = get_device()
    out = HERE / "results" / "classifier"
    tok = LegalTokenizer()
    mc, tc = cfg["model"], cfg["train"]

    train_df, val_df, test_df = (pd.read_csv(DATA / f"intent_{s}.csv") for s in ["train", "val", "test"])
    train_dl = make_loader(train_df, tok, mc["max_len"], tc["batch_size"], True)
    val_dl = make_loader(val_df, tok, mc["max_len"], tc["batch_size"], False)
    test_dl = make_loader(test_df, tok, mc["max_len"], tc["batch_size"], False)

    # inverse-frequency class weights: rare classes (Refund) count more in the loss
    counts = train_df.label.value_counts().reindex(LABELS).values
    weights = torch.tensor(counts.sum() / (len(LABELS) * counts), dtype=torch.float) if tc["class_weights"] else None
    print("class weights:", dict(zip(LABELS, weights.round(decimals=2).tolist())) if weights is not None else None)

    model = EncoderClassifier(tok.vocab_size, len(LABELS), **mc, pad_id=tok.pad_id).to(device)
    print(f"EncoderClassifier: {count_params(model):,} parameters on {device}")
    w = weights.to(device) if weights is not None else None

    def loss_fn(m, batch, dev):
        ids, y = batch
        return F.cross_entropy(m(ids.to(dev)), y.to(dev), weight=w)  # logits (B, C) vs labels (B,)

    history = fit(model, train_dl, val_dl, loss_fn, cfg, out, device)

    # ---------- test metrics ----------
    gold, preds = predict(model, test_dl, device)
    cm = confusion_matrix(gold, preds, labels=range(len(LABELS)))
    plot_confusion(cm, out / "confusion_matrix.png")
    metrics = {
        "test_accuracy": round(accuracy_score(gold, preds), 4),
        "test_macro_f1": round(f1_score(gold, preds, average="macro"), 4),
        "per_class": classification_report(gold, preds, target_names=LABELS, output_dict=True, zero_division=0),
        "params": count_params(model), "best_val_loss": history["best_val_loss"],
        "epochs_run": len(history["epoch"]), "train_seconds": history["train_seconds"],
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"\nTEST accuracy = {metrics['test_accuracy']:.3f}, macro-F1 = {metrics['test_macro_f1']:.3f}")
    print(classification_report(gold, preds, target_names=LABELS, zero_division=0))

    # ---------- sanity checks ----------
    model.eval()
    lines = ["# Encoder classifier — sanity checks", ""]

    lines += ["## 1. Consumer questions (never seen: training data is policy clauses, not questions)", "",
              "| Question | Predicted | Confidence | Top-2 |", "|---|---|---|---|"]
    with torch.no_grad():
        for q in SANITY_QUESTIONS:
            ids = torch.tensor([tok.encode(q, max_len=mc["max_len"], add_cls=True)], device=device)  # (1, T)
            p = F.softmax(model(ids), -1)[0]                                                      # (C,)
            top = p.topk(2)
            lines.append(f"| {q} | **{LABELS[top.indices[0]]}** | {top.values[0]:.2f} | "
                         f"{LABELS[top.indices[1]]} ({top.values[1]:.2f}) |")

    lines += ["", "## 2. Padding invariance", ""]
    with torch.no_grad():
        ids = torch.tensor([tok.encode(SANITY_QUESTIONS[0], add_cls=True)], device=device)           # (1, T)
        padded = torch.cat([ids, torch.full((1, 20), tok.pad_id, device=device)], dim=1)               # (1, T+20)
        diff = (model(ids) - model(padded)).abs().max().item()
    lines.append(f"Max |logit difference| after appending 20 [PAD] tokens: **{diff:.2e}** "
                 f"({'PASS' if diff < 1e-4 else 'FAIL'}: the padding mask makes padding invisible).")

    lines += ["", "## 3. Attention on padding keys", ""]
    with torch.no_grad():
        model(padded)
        attn = model.blocks[0].attn.last_attn                                      # (1, H, T+20, T+20)
        on_pad = attn[0, :, :, ids.size(1):].sum().item()
    lines.append(f"Total attention weight that any query puts on the 20 padding keys (layer 1, all heads): "
                 f"**{on_pad:.2e}** ({'PASS' if on_pad < 1e-6 else 'FAIL'}).")

    lines += ["", "## 4. Test-set mistakes (first 5)", "", "| Text | True | Predicted |", "|---|---|---|"]
    wrong = [(t, LABELS[g], LABELS[p]) for t, g, p in zip(test_df.text, gold, preds) if g != p][:5]
    lines += [f"| {t[:140]}... | {g} | {p} |" for t, g, p in wrong]
    lines += ["", f"Test accuracy {metrics['test_accuracy']:.3f}, macro-F1 {metrics['test_macro_f1']:.3f}. "
              "See confusion_matrix.png and loss_curve.png."]
    (out / "sanity_checks.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
