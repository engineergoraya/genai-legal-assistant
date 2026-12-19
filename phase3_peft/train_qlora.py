"""QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on the Phase 3 instruction dataset (Colab T4).

  base weights  : frozen, stored in 4-bit NF4 (bitsandbytes)
  trainable     : LoRA adapters A (r x d_in), B (d_out x r) on all attention + MLP projections
                  W' = W + (alpha / r) * B @ A
  loss          : only on the assistant answer (prompt-completion dataset -> TRL completion_only_loss)
  saves         : phase3_peft/<out>/ adapter + config.json, train_log.json, loss_curve.png

Run (Colab):   python phase3_peft/train_qlora.py                      # r=16 -> phase3_peft/adapter
               python phase3_peft/train_qlora.py --r 8 --out adapter_r8   # ablation
Smoke test (CPU, tiny model, no 4-bit):
               python phase3_peft/train_qlora.py --model <dir> --no-4bit --max-steps 3 --out /tmp/x
"""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from datasets import Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "phase3_peft" / "data"


def count_trainable(model):
    """bitsandbytes packs two 4-bit weights into one uint8 element (Params4bit), so numel() of a quantised
    weight is half its real parameter count -> count those twice to report the true model size."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() * (2 if type(p).__name__ == "Params4bit" else 1) for p in model.parameters())
    return trainable, total


def plot_loss(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = [(h["step"], h["loss"]) for h in history if "loss" in h]
    ev = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    if tr:
        ax.plot(*zip(*tr), label="train loss (answer tokens)")
    if ev:
        ax.plot(*zip(*ev), "o-", label="val loss")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("cross-entropy")
    ax.set_title("QLoRA fine-tuning")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def check_masking(trainer, tok):
    """Show that labels are -100 everywhere except on the assistant answer."""
    batch = trainer.data_collator([trainer.train_dataset[0]])
    ids, labels = batch["input_ids"][0], batch["labels"][0]                 # (T,), (T,)
    keep = labels != -100
    print(f"masking check: {int(keep.sum())} of {len(ids)} tokens carry loss")
    print("  loss is computed on:", repr(tok.decode(ids[keep])[:160]), "...")
    print("  first masked tokens:", repr(tok.decode(ids[:40])[:120]), "...")
    return int(keep.sum()), len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "phase3_peft" / "configs" / "qlora.yaml"))
    ap.add_argument("--model", help="override base model (e.g. a tiny local model for a smoke test)")
    ap.add_argument("--r", type=int, help="override LoRA rank (alpha is kept at 2*r)")
    ap.add_argument("--attn-only", action="store_true", help="ablation: LoRA on q,k,v,o only")
    ap.add_argument("--epochs", type=float)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--no-4bit", action="store_true", help="CPU smoke test without bitsandbytes")
    ap.add_argument("--out", default="adapter")
    ap.add_argument("--data", default=str(DATA), help="folder with train.jsonl / val.jsonl")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.model:
        cfg["base_model"] = args.model
    if args.r:
        cfg["lora_r"], cfg["lora_alpha"] = args.r, 2 * args.r
    if args.attn_only:
        cfg["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if args.epochs:
        cfg["epochs"] = args.epochs
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / "phase3_peft" / args.out
    out.mkdir(parents=True, exist_ok=True)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(cfg["seed"])
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    tok.pad_token = tok.pad_token or tok.eos_token

    # ---- frozen base model, 4-bit NF4
    if args.no_4bit:
        model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], dtype=torch.float32)
    else:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=cfg["bnb_4bit_quant_type"],
                                 bnb_4bit_use_double_quant=cfg["bnb_4bit_use_double_quant"],
                                 bnb_4bit_compute_dtype=getattr(torch, cfg["bnb_4bit_compute_dtype"]))
        model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], quantization_config=bnb,
                                                     dtype=torch.float16, device_map={"": 0})
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg["gradient_checkpointing"])
    model.config.use_cache = False                                   # incompatible with checkpointing

    # ---- trainable LoRA adapters
    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                      target_modules=cfg["target_modules"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable, total = count_trainable(model)
    print(f"trainable params: {trainable:,} / {total:,} = {100 * trainable / total:.3f} %")

    # ---- data: {"prompt": [system, user], "completion": [assistant]}  -> loss on completion only
    # read each split on its own and keep only the 2 training columns: val.jsonl carries extra review
    # fields ("verified") that train.jsonl does not, and one json load of both files would fail on that
    data = Path(args.data)
    ds = {}
    for split in ("train", "val"):
        rows = [json.loads(line) for line in open(data / f"{split}.jsonl")]
        ds[split] = Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in rows])

    sft = SFTConfig(
        output_dir=str(out / "checkpoints"), num_train_epochs=cfg["epochs"], max_steps=args.max_steps,
        per_device_train_batch_size=cfg["per_device_batch_size"], per_device_eval_batch_size=cfg["per_device_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"], learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler"], warmup_steps=cfg["warmup_ratio"], weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"], optim=cfg["optim"] if cuda else "adamw_torch",
        gradient_checkpointing=cfg["gradient_checkpointing"] and cuda, fp16=cuda, bf16=False,
        logging_steps=cfg["logging_steps"] if args.max_steps < 0 else 1,
        eval_strategy="steps", eval_steps=cfg["eval_steps"] if args.max_steps < 0 else max(1, args.max_steps),
        save_strategy="no", report_to="none", seed=cfg["seed"], use_cpu=not cuda,   # MPS is broken here
        max_length=cfg["max_length"], completion_only_loss=True, packing=False)
    trainer = SFTTrainer(model=model, args=sft, train_dataset=ds["train"], eval_dataset=ds["val"],
                         processing_class=tok)
    n_loss, n_tok = check_masking(trainer, tok)

    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    final_eval = trainer.evaluate()

    model.save_pretrained(out)                                       # adapter only (~MBs)
    tok.save_pretrained(out)
    log = {"config": cfg, "trainable_params": trainable, "total_params": total,
           "trainable_percent": round(100 * trainable / total, 4), "train_examples": len(ds["train"]),
           "val_examples": len(ds["val"]), "train_minutes": round(minutes, 1),
           "final_val_loss": final_eval.get("eval_loss"), "masking_example": [n_loss, n_tok],
           "gpu": torch.cuda.get_device_name(0) if cuda else "cpu", "history": trainer.state.log_history}
    (out / "train_log.json").write_text(json.dumps(log, indent=2))
    plot_loss(trainer.state.log_history, out / "loss_curve.png")
    print(f"done in {minutes:.1f} min, val loss {final_eval.get('eval_loss'):.4f} -> {out}")


if __name__ == "__main__":
    main()
