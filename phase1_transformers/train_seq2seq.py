"""Train the encoder-decoder (T5/BART-style) clause -> plain-English simplifier.

Teacher forcing: decoder input = [BOS] y1 .. y(n-1), target = y1 .. yn [EOS].
Test split = human-written pairs only (Manor & Li 2019).

Run:  python phase1_transformers/train_seq2seq.py [--config phase1_transformers/configs/seq2seq.yaml]
Out:  phase1_transformers/results/seq2seq/  (loss_curve.png, metrics.json, test_predictions.jsonl, sanity_checks.md)
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from rouge_score import rouge_scorer
from torch.utils.data import DataLoader

from models import Seq2Seq, count_params
from tokenizer import LegalTokenizer
from train_utils import fit, get_device, load_config, pad_batch, set_seed

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "processed" / "phase1"
OWN_CLAUSE = ("Items purchased on sale or with a discount code are not eligible for return or exchange, "
              "and refunds will be issued only as store credit.")


def load_pairs(split):
    return [json.loads(l) for l in (DATA / f"simplify_{split}.jsonl").read_text().splitlines() if l.strip()]


def cap_duplicate_targets(pairs, max_per_target=2):
    """TOS;DR reuses stock summaries (one appears 9x). Capping them stops the model
    collapsing to the single most frequent sentence. Train split only."""
    seen, kept = Counter(), []
    for p in pairs:
        if seen[p["target"]] < max_per_target:
            kept.append(p)
            seen[p["target"]] += 1
    return kept


def warm_start_from_lm(model, lm_ckpt: Path) -> int:
    """Copy our own Phase 1 DecoderLM weights into the Seq2Seq (same d_model / d_ff / heads).
    LM block i -> encoder block i and decoder block i (self-attn, FFN, LayerNorms).
    Cross-attention has no LM counterpart and stays randomly initialised."""
    lm = torch.load(lm_ckpt, map_location="cpu")["model"]
    own = model.state_dict()
    mapping = {"embed.emb.weight": "embed.emb.weight"}
    for i in range(len(model.enc_blocks)):  # EncoderBlock: attn, ffn, ln1, ln2  <-  LM block: self_attn, ffn, ln1, ln3
        for k in lm:
            if k.startswith(f"blocks.{i}."):
                rest = k[len(f"blocks.{i}."):]
                enc = rest.replace("self_attn.", "attn.").replace("ln3.", "ln2.")
                mapping[f"enc_blocks.{i}.{enc}"] = k
                mapping[f"dec_blocks.{i}.{rest}"] = k  # DecoderBlock uses the same names
    copied = 0
    for dst, src in mapping.items():
        if dst in own and own[dst].shape == lm[src].shape:
            own[dst] = lm[src].clone()
            copied += own[dst].numel()
    model.load_state_dict(own)
    return copied


def make_loader(pairs, tok, mc, batch_size, shuffle):
    items = []
    for p in pairs:
        src = tok.encode(p["source"], max_len=mc["max_src_len"], add_eos=True)
        tgt = tok.encode(p["target"], max_len=mc["max_tgt_len"], add_bos=True, add_eos=True)  # [BOS] y [EOS]
        items.append((src, tgt))
    collate = lambda b: (pad_batch([s for s, _ in b], tok.pad_id), pad_batch([t for _, t in b], tok.pad_id))
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def make_loss(pad_id):
    def loss_fn(model, batch, device):
        src, tgt = (t.to(device) for t in batch)             # (B, S), (B, T+1)
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]            # teacher forcing: shift by one, (B, T) each
        logits = model(src, tgt_in)                          # (B, T, V)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                               ignore_index=pad_id)          # padding positions do not count
    return loss_fn


def simplify(model, tok, text, mc, device):
    src = torch.tensor([tok.encode(text, max_len=mc["max_src_len"], add_eos=True)], device=device)  # (1, S)
    return tok.decode(model.greedy_decode(src, tok.bos_id, tok.eos_id))


def rouge(preds, refs):
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = [sc.score(r, p) for p, r in zip(preds, refs)]
    return {k: round(sum(s[k].fmeasure for s in scores) / len(scores), 4) for k in ["rouge1", "rouge2", "rougeL"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "configs" / "seq2seq.yaml"))
    ap.add_argument("--no-warm-start", action="store_true", help="ablation: random init instead of the LM")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.no_warm_start:
        cfg["init_from_lm"] = False
    set_seed(cfg["seed"])
    device = get_device()
    out = HERE / "results" / ("seq2seq_no_warm_start" if args.no_warm_start else "seq2seq")
    tok = LegalTokenizer()
    mc, tc = cfg["model"], cfg["train"]

    train, val, test = load_pairs("train"), load_pairs("val"), load_pairs("test")
    n_raw = len(train)
    train = cap_duplicate_targets(train, tc["max_per_target"])
    print(f"pairs: train={len(train)} (from {n_raw} after capping duplicate summaries), val={len(val)}, "
          f"test={len(test)} (test = human-written only)")
    train_dl = make_loader(train, tok, mc, tc["batch_size"], True)
    val_dl = make_loader(val, tok, mc, tc["batch_size"], False)

    model = Seq2Seq(tok.vocab_size, **mc, pad_id=tok.pad_id)
    lm_ckpt = HERE / "results" / "lm" / "best.pt"
    warm = cfg["init_from_lm"] and lm_ckpt.exists()
    if warm:
        n = warm_start_from_lm(model, lm_ckpt)
        print(f"warm start: copied {n:,} parameters from our Phase 1 DecoderLM ({lm_ckpt.name})")
    elif cfg["init_from_lm"]:
        print("init_from_lm is on but no LM checkpoint found -> training from random init (run train_lm.py first)")
    model = model.to(device)
    print(f"Seq2Seq: {count_params(model):,} parameters on {device}")
    history = fit(model, train_dl, val_dl, make_loss(tok.pad_id), cfg, out, device)

    # ---------- test ROUGE ----------
    preds = [simplify(model, tok, p["source"], mc, device) for p in test]
    refs = [p["target"] for p in test]
    lead = [" ".join(p["source"].split()[:15]) for p in test]  # baseline: copy the first 15 words
    metrics = {"test_rouge_model": rouge(preds, refs), "test_rouge_lead15_baseline": rouge(lead, refs),
               "n_test": len(test), "n_train": len(train), "warm_start_from_lm": warm, "params": count_params(model), "best_val_loss": history["best_val_loss"],
               "epochs_run": len(history["epoch"]), "train_seconds": history["train_seconds"]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    with open(out / "test_predictions.jsonl", "w") as f:
        for p, pred in zip(test, preds):
            f.write(json.dumps({"source": p["source"], "reference": p["target"], "prediction": pred}) + "\n")
    print(f"\nTEST ROUGE model    : {metrics['test_rouge_model']}")
    print(f"TEST ROUGE lead-15  : {metrics['test_rouge_lead15_baseline']}")

    # ---------- sanity checks ----------
    lines = ["# Seq2Seq simplifier — sanity checks", "",
             f"Test ROUGE (n={len(test)}, human-written references): model {metrics['test_rouge_model']} | "
             f"lead-15-words baseline {metrics['test_rouge_lead15_baseline']}", "",
             "## 1. Test examples", ""]
    for p, pred in list(zip(test, preds))[:3]:
        lines += [f"- **Clause:** {p['source'][:300]}", f"  - **Reference:** {p['target']}",
                  f"  - **Model:** {pred}", ""]
    lines += ["## 2. A clause from our own policy corpus (out of distribution)", "",
              f"- **Clause:** {OWN_CLAUSE}", f"  - **Model:** {simplify(model, tok, OWN_CLAUSE, mc, device)}", ""]

    lines += ["## 3. Source padding is invisible to the decoder", ""]
    with torch.no_grad():
        model.eval()
        src = torch.tensor([tok.encode(test[0]["source"], max_len=mc["max_src_len"], add_eos=True)], device=device)
        src_pad = torch.cat([src, torch.full((1, 15), tok.pad_id, device=device)], 1)   # (1, S+15)
        tgt_in = torch.tensor([[tok.bos_id] + tok.encode(test[0]["target"])], device=device)
        diff = (model(src, tgt_in) - model(src_pad, tgt_in)).abs().max().item()
    lines.append(f"Max |logit difference| with 15 extra [PAD] tokens on the source: **{diff:.2e}** "
                 f"({'PASS' if diff < 1e-4 else 'FAIL'}: the cross-attention memory mask hides source padding).")

    lines += ["", "## 4. The output depends on the source (cross-attention is used)", ""]
    with torch.no_grad():
        other = torch.tensor([tok.encode(test[1]["source"], max_len=mc["max_src_len"], add_eos=True)], device=device)
        d_src = (model(src, tgt_in)[0, -1] - model(other, tgt_in)[0, -1]).abs().max().item()
    lines.append(f"Same decoder input, different source clause -> max logit change at the last position **{d_src:.2f}** "
                 f"({'PASS' if d_src > 0.1 else 'FAIL'}: predictions are conditioned on the encoder output).")
    (out / "sanity_checks.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
