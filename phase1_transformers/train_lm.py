"""Train the decoder-only (GPT-style) next-token language model on policy clauses.

Data: all clauses joined into one token stream, separated by [EOS], cut into
blocks of max_len + 1 tokens. input = block[:-1], target = block[1:] (shift by one).

Run:  python phase1_transformers/train_lm.py [--config phase1_transformers/configs/lm.yaml]
Out:  phase1_transformers/results/lm/  (loss_curve.png, metrics.json, sanity_checks.md)
"""
import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import DecoderLM, count_params
from tokenizer import LegalTokenizer
from train_utils import fit, get_device, load_config, set_seed

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "processed" / "phase1"


def make_blocks(path: Path, tok: LegalTokenizer, block: int) -> torch.Tensor:
    stream = []
    for line in path.read_text().splitlines():
        stream += tok.encode(line) + [tok.eos_id]                  # [EOS] marks clause boundaries
    n = len(stream) // (block + 1)
    return torch.tensor(stream[: n * (block + 1)]).view(n, block + 1)  # (N, max_len + 1)


def lm_loss(model, batch, device):
    batch = batch.to(device)                                   # (B, T+1)
    x, y = batch[:, :-1], batch[:, 1:]                         # input (B, T), target shifted by one (B, T)
    logits = model(x)                                          # (B, T, V)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))  # (B*T, V) vs (B*T,)


@torch.no_grad()
def perplexity_of(model, tok, text, device):
    ids = torch.tensor([[tok.bos_id] + tok.encode(text)], device=device)  # (1, T)
    logits = model(ids[:, :-1])
    return math.exp(F.cross_entropy(logits[0], ids[0, 1:]).item())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "configs" / "lm.yaml"))
    cfg = load_config(ap.parse_args().config)
    set_seed(cfg["seed"])
    device = get_device()
    out = HERE / "results" / "lm"
    tok = LegalTokenizer()
    mc, tc, gc = cfg["model"], cfg["train"], cfg["generate"]

    train_blocks = make_blocks(DATA / "lm_train.txt", tok, mc["max_len"])
    val_blocks = make_blocks(DATA / "lm_val.txt", tok, mc["max_len"])
    print(f"train: {train_blocks.numel():,} tokens in {len(train_blocks)} blocks; "
          f"val: {val_blocks.numel():,} tokens in {len(val_blocks)} blocks")
    train_dl = DataLoader(train_blocks, batch_size=tc["batch_size"], shuffle=True)
    val_dl = DataLoader(val_blocks, batch_size=tc["batch_size"])

    model = DecoderLM(tok.vocab_size, **mc, pad_id=tok.pad_id).to(device)
    print(f"DecoderLM: {count_params(model):,} parameters on {device}")
    history = fit(model, train_dl, val_dl, lm_loss, cfg, out, device)

    val_ppl = math.exp(history["best_val_loss"])
    metrics = {"val_loss": history["best_val_loss"], "val_perplexity": round(val_ppl, 2),
               "uniform_baseline_perplexity": tok.vocab_size, "params": count_params(model),
               "train_tokens": train_blocks.numel(), "epochs_run": len(history["epoch"]),
               "train_seconds": history["train_seconds"]}
    print(f"\nVAL perplexity = {val_ppl:.2f} (a uniform guess over the vocabulary = {tok.vocab_size})")

    # ---------- sanity checks ----------
    model.eval()
    lines = ["# Decoder LM — sanity checks", "",
             f"Validation perplexity **{val_ppl:.2f}** (uniform guessing would be {tok.vocab_size}).", "",
             f"## 1. Generations (temperature {gc['temperature']}, top-k {gc['top_k']})", ""]
    torch.manual_seed(cfg["seed"])
    for prompt in gc["prompts"]:
        ids = torch.tensor([[tok.bos_id] + tok.encode(prompt)], device=device)        # (1, T0)
        gen = model.generate(ids, gc["max_new_tokens"], gc["temperature"], gc["top_k"], eos_id=tok.eos_id)
        cont = tok.decode(gen[0, ids.size(1):].tolist())
        lines += [f"- **Prompt:** `{prompt}`", f"  **Continuation:** {cont}", ""]

    lines += ["## 2. Causal mask check (no peeking at the future)", ""]
    with torch.no_grad():
        ids = torch.tensor([[tok.bos_id] + tok.encode("this warranty does not cover damage caused by water")],
                           device=device)                                   # (1, T)
        changed = ids.clone()
        changed[0, -1] = tok.encode(" accidents")[0]                         # change only the LAST token
        a, b = model(ids), model(changed)                                    # (1, T, V) each
        diff_before = (a[0, :-1] - b[0, :-1]).abs().max().item()             # positions before the change
        diff_last = (a[0, -1] - b[0, -1]).abs().max().item()
    lines.append(f"Changing only the last input token changes the logits at earlier positions by "
                 f"**{diff_before:.2e}** ({'PASS' if diff_before < 1e-4 else 'FAIL'}) and at the last position by "
                 f"{diff_last:.2f}. Earlier predictions cannot see later tokens.")

    lines += ["", "## 3. Real clause vs. shuffled words", "", "| Text | Perplexity |", "|---|---|"]
    real = "you may return most new and unopened items within 30 days of delivery for a full refund."
    words = real.split()
    random.Random(0).shuffle(words)
    shuffled = " ".join(words)
    p_real, p_shuf = perplexity_of(model, tok, real, device), perplexity_of(model, tok, shuffled, device)
    lines += [f"| {real} | {p_real:.1f} |", f"| {shuffled} | {p_shuf:.1f} |", "",
              f"{'PASS' if p_real < p_shuf else 'FAIL'}: the model finds the grammatical clause "
              f"{p_shuf / p_real:.1f}x less surprising, so it learned word order, not just word frequency."]
    metrics.update(causal_check_max_diff=diff_before, ppl_real=round(p_real, 2), ppl_shuffled=round(p_shuf, 2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (out / "sanity_checks.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
