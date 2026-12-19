"""OPTIONAL: create extra (legal clause -> plain English) training pairs with an LLM.

The Manor & Li dataset has only ~400 usable pairs. This script asks Claude to write a
short plain-English version of clauses from our TRAINING data (never the test split),
in the same style as the human references (few-shot examples from the train split).

Output: data/processed/phase1/simplify_synthetic.jsonl  (every row has "approved": null)
Review: open the file, set "approved": true / false per row, save it as
        simplify_synthetic_reviewed.jsonl, then re-run build_datasets.py.
        Only approved rows are added, and only to the TRAIN split.

Credentials: put ANTHROPIC_API_KEY=... in .env (or run `ant auth login`).
Run:  python phase1_transformers/make_simplification_pairs.py --n 300
      python phase1_transformers/make_simplification_pairs.py --n 3 --dry-run   # print prompts, no API call
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "phase1"
OUT = DATA / "simplify_synthetic.jsonl"
SEED = 42

SYSTEM = ("You rewrite legal clauses from consumer terms of service, refund, warranty and privacy policies "
          "into ONE short plain-English sentence (at most 20 words) that a non-lawyer understands. "
          "Keep any condition or exception that changes the meaning. Do not add facts that are not in the clause. "
          "Write in lowercase like the examples. Reply with the sentence only.")


def few_shot_block(k: int = 6) -> str:
    train = [json.loads(l) for l in (DATA / "simplify_train.jsonl").read_text().splitlines()]
    shots = random.Random(SEED).sample([t for t in train if len(t["source"].split()) < 80], k)
    return "\n\n".join(f"Clause: {s['source']}\nPlain English: {s['target']}" for s in shots)


def pick_clauses(n: int) -> list[str]:
    df = pd.read_csv(DATA / "intent_train.csv")  # train split only -> no test leakage
    df = df[df.source.str.startswith(("corpus", "unfair_tos")) & df.text.str.split().str.len().between(15, 120)]
    return df.sample(min(n, len(df)), random_state=SEED).text.tolist()


def simplify(client, model: str, shots: str, clause: str) -> str | None:
    response = client.beta.messages.create(
        model=model,
        max_tokens=256,
        system=SYSTEM,
        output_config={"effort": "low"},          # short rewriting task
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                      # on a policy refusal, the API retries on a fallback model
        messages=[{"role": "user", "content": f"{shots}\n\nClause: {clause}\nPlain English:"}],
    )
    if response.stop_reason == "refusal":
        return None
    text = next((b.text for b in response.content if b.type == "text"), "").strip()
    return text or None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    shots, clauses = few_shot_block(), pick_clauses(args.n)
    if args.dry_run:
        print(f"SYSTEM: {SYSTEM}\n\nUSER (first clause):\n{shots}\n\nClause: {clauses[0]}\nPlain English:")
        raise SystemExit(0)

    import anthropic
    load_dotenv(ROOT / ".env")
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant auth login` profile

    done = {json.loads(l)["source"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
    with open(OUT, "a") as f:  # append: safe to stop and resume
        for i, clause in enumerate(clauses, 1):
            if clause in done:
                continue
            try:
                target = simplify(client, args.model, shots, clause)
            except anthropic.APIStatusError as e:
                print(f"[{i}] API error {e.status_code}: {e.message}")
                continue
            except anthropic.APIConnectionError:
                print(f"[{i}] network error, skipping")
                continue
            if target:
                f.write(json.dumps({"source": clause, "target": target.lower(), "model": args.model,
                                    "approved": None}) + "\n")
                f.flush()
                print(f"[{i}/{len(clauses)}] {target}")
    print(f"\nSaved to {OUT.relative_to(ROOT)}. Review it, set approved true/false, "
          f"save as simplify_synthetic_reviewed.jsonl, then re-run build_datasets.py.")
