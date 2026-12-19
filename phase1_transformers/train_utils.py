"""Shared training loop: AdamW + linear warmup -> cosine decay, gradient clipping,
early stopping on validation loss, best-checkpoint saving, loss-curve plot."""
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA / MPS generators


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        try:  # newer torch MPS kernels can fail on older macOS: test one op before trusting it
            (torch.ones(2, dtype=torch.long, device="mps") != 0).any().item()
            return torch.device("mps")
        except RuntimeError:
            print("MPS available but not usable with this macOS/torch version -> using CPU")
    return torch.device("cpu")


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text())


def warmup_cosine(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    """LR multiplier: linear 0 -> 1 over `warmup` steps, then cosine 1 -> min_ratio."""
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def fit(model, train_loader, val_loader, loss_fn, cfg: dict, out_dir: Path, device) -> dict:
    """loss_fn(model, batch, device) -> scalar loss. Returns the history dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tc = cfg["train"]
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"], betas=(0.9, 0.98))
    total_steps = tc["epochs"] * len(train_loader)
    warmup = int(tc["warmup_ratio"] * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, warmup, total_steps))

    history = {"epoch": [], "train_loss": [], "val_loss": [], "lr": []}
    best, bad_epochs, t0 = float("inf"), 0, time.time()
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        running, n = 0.0, 0
        for batch in train_loader:
            loss = loss_fn(model, batch, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])  # stops exploding updates
            opt.step()
            sched.step()
            running, n = running + loss.item(), n + 1
        train_loss = running / n
        val_loss = evaluate_loss(model, val_loader, loss_fn, device)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(sched.get_last_lr()[0])
        print(f"epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} | "
              f"lr {sched.get_last_lr()[0]:.2e} | {time.time() - t0:.0f}s")

        if val_loss < best - 1e-4:  # improvement -> save checkpoint
            best, bad_epochs = val_loss, 0
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "val_loss": val_loss},
                       out_dir / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= tc["patience"]:
                print(f"early stopping: no val improvement for {tc['patience']} epochs (best {best:.4f})")
                break

    history.update(best_val_loss=best, train_seconds=round(time.time() - t0, 1), device=str(device))
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    plot_curves(history, out_dir / "loss_curve.png", cfg.get("name", ""))
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device)["model"])  # restore best
    return history


@torch.no_grad()
def evaluate_loss(model, loader, loss_fn, device) -> float:
    model.eval()
    losses = [loss_fn(model, batch, device).item() for batch in loader]
    return sum(losses) / len(losses)


def plot_curves(history: dict, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(history["epoch"], history["train_loss"], label="train", color="#4C72B0", lw=2)
    ax.plot(history["epoch"], history["val_loss"], label="validation", color="#DD8452", lw=2)
    best = int(np.argmin(history["val_loss"]))
    ax.scatter([history["epoch"][best]], [history["val_loss"][best]], color="#DD8452", zorder=3,
               label=f"best val = {history['val_loss'][best]:.3f}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"{title} — training curve")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pad_batch(seqs: list[list[int]], pad_id: int = 0) -> torch.Tensor:
    """List of id lists -> right-padded LongTensor (B, T_max)."""
    T = max(len(s) for s in seqs)
    return torch.tensor([s + [pad_id] * (T - len(s)) for s in seqs], dtype=torch.long)
