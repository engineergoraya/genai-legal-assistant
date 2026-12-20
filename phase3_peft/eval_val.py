"""Eligibility accuracy on the held-out Phase 3 validation split, with the adapter on and off.

Tells apart two explanations for a weak benchmark score on one label:
  * the adapter never learned the label            -> low accuracy here too
  * the benchmark asks a different kind of question -> high accuracy here, low on the benchmark

Each val example already holds the exact pipeline prompt (system + question + top-5 chunks),
so this only generates and parses; no retrieval.

    python phase3_peft/eval_val.py                    # adapter on and off, ~71 x 2 generations
    python phase3_peft/eval_val.py --only lora --limit 20
    python phase3_peft/eval_val.py --rescore          # re-score saved predictions after labels were hand-fixed
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase2_rag"))
import compat  # noqa: F401,E402  (before torch)
from generate import Generator  # noqa: E402
from guardrails import parse_and_validate  # noqa: E402

DATA = ROOT / "phase3_peft" / "data"


def summarise(gold_pred):
    per_label, conf = defaultdict(lambda: [0, 0]), Counter()
    for gold, pred in gold_pred:
        per_label[gold][0] += pred == gold
        per_label[gold][1] += 1
        conf[(gold, pred)] += 1
    correct = sum(c for c, _ in per_label.values())
    return {"accuracy": round(correct / len(gold_pred), 4),
            "per_label": {k: f"{c}/{n}" for k, (c, n) in sorted(per_label.items())},
            "confusion": {f"{g} -> {p}": n for (g, p), n in sorted(conf.items())}}


def rescore(val, out):
    gold = {e["id"]: e["eligibility"] for e in val}
    result = json.loads(out.read_text())
    for mode, run in result["runs"].items():
        for p in run["predictions"]:
            p["gold"] = gold[p["id"]]
        run.update(summarise([(p["gold"], p["pred"]) for p in run["predictions"]]))
        print(mode, run["accuracy"], run["per_label"])
    result["n_verified"] = sum(bool(e.get("verified")) for e in val)
    out.write_text(json.dumps(result, indent=2))
    print("->", out.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(ROOT / "phase3_peft" / "adapter"))
    ap.add_argument("--only", choices=["base", "lora"], default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "eval" / "results" / "val_split_eval.json"))
    ap.add_argument("--rescore", action="store_true", help="reuse saved predictions, re-read gold labels")
    args = ap.parse_args()

    val = [json.loads(l) for l in open(DATA / "val.jsonl")][: args.limit]
    if args.rescore:
        rescore(val, Path(args.out))
        return
    gen = Generator(adapter=args.adapter)
    modes = [args.only] if args.only else ["base", "lora"]
    result = {"n": len(val), "adapter": args.adapter, "runs": {}}
    for mode in modes:
        gen.adapter_on = mode == "lora"
        per_label, conf, preds = defaultdict(lambda: [0, 0]), Counter(), []
        for i, e in enumerate(val):
            gold = e["eligibility"]
            raw = gen.chat(e["prompt"])                       # prompt = [system, user] messages
            ans, _ = parse_and_validate(raw)
            pred = ans["eligibility"] if ans else "invalid"
            per_label[gold][0] += pred == gold
            per_label[gold][1] += 1
            conf[(gold, pred)] += 1
            preds.append({"id": e["id"], "gold": gold, "pred": pred})
            print(f"[{mode}] {i + 1}/{len(val)} gold={gold:<22} pred={pred}", flush=True)
        correct = sum(c for c, _ in per_label.values())
        result["runs"][mode] = {
            "accuracy": round(correct / len(val), 4),
            "per_label": {k: f"{c}/{n}" for k, (c, n) in sorted(per_label.items())},
            "confusion": {f"{g} -> {p}": n for (g, p), n in sorted(conf.items())},
            "predictions": preds}
        print(mode, json.dumps({k: v for k, v in result["runs"][mode].items() if k != "predictions"}, indent=1))
    Path(args.out).write_text(json.dumps(result, indent=2))
    print("->", Path(args.out).relative_to(ROOT))


if __name__ == "__main__":
    main()
