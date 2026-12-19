"""Import the hand-checked validation split back into val.jsonl.

  1. open phase3_peft/data/val_review.csv (Excel / Google Sheets)
  2. for each row: read cited_text, fix eligibility / answer / conditions / citations if wrong,
     put TRUE in `verified` and your name in `reviewer` (notes are optional)
  3. python phase3_peft/review_val.py           -> updates val.jsonl, writes data/val_review_log.json

Edited rows are re-validated with the same rules as the builder (pydantic schema, citations must be
in the example's own context). Rows marked verified are tagged "verified": true in val.jsonl.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase2_rag"))
from generate import DISCLAIMER                       # noqa: E402
from guardrails import Answer                         # noqa: E402

DATA = ROOT / "phase3_peft" / "data"
KEYS = ["question_intent", "eligibility", "answer", "conditions", "citations"]


def is_true(v):
    return str(v).strip().lower() in {"true", "1", "yes", "y", "x"}


def split(v, sep):
    v = "" if pd.isna(v) else str(v)
    return [s.strip() for s in v.split(sep) if s.strip()]


def main():
    val = [json.loads(l) for l in open(DATA / "val.jsonl")]
    sheet = pd.read_csv(DATA / "val_review.csv").set_index("id")
    changed, verified, errors = [], [], []
    for e in val:
        if e["id"] not in sheet.index:
            continue
        r = sheet.loc[e["id"]]
        old = json.loads(e["completion"][0]["content"])
        cell = lambda k: "" if pd.isna(r[k]) else str(r[k]).strip()          # noqa: E731  (empty cell -> "")
        new = dict(old, eligibility=cell("eligibility"), answer=cell("answer"),
                   conditions=split(r["conditions"], "||"), citations=split(r["citations"], " "))
        try:
            ans = Answer(**new)
        except Exception as ex:                       # keep the old target, report the row
            errors.append(f"{e['id']}: {ex}".splitlines()[0])
            continue
        bad = set(ans.citations) - set(e["context_ids"])
        if bad:
            errors.append(f"{e['id']}: citations not in its context: {sorted(bad)}")
            continue
        new = {k: getattr(ans, k) for k in KEYS}
        new["disclaimer"] = DISCLAIMER
        if any(new[k] != old.get(k) for k in KEYS):
            changed.append(e["id"])
            e["completion"][0]["content"] = json.dumps(new, ensure_ascii=False)
            e["eligibility"] = new["eligibility"]
        e["verified"] = is_true(r["verified"])
        if e["verified"]:
            verified.append({"id": e["id"], "reviewer": "" if pd.isna(r["reviewer"]) else str(r["reviewer"]),
                             "notes": "" if pd.isna(r["notes"]) else str(r["notes"])})
    with open(DATA / "val.jsonl", "w") as f:
        for e in val:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    log = {"n_val": len(val), "n_verified": len(verified), "n_changed": len(changed),
           "changed_ids": changed, "verified": verified, "errors": errors}
    (DATA / "val_review_log.json").write_text(json.dumps(log, indent=2))
    print(f"verified {len(verified)}/{len(val)} | targets changed {len(changed)} | errors {len(errors)}")
    for x in errors:
        print("  !", x)


if __name__ == "__main__":
    main()
