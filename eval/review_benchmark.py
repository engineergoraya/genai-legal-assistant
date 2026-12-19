"""Hand-verification helper for eval/benchmark.jsonl (Member C).

--export : eval/benchmark_review.csv, one row per question with the TEXT of its gold chunks next to it
           (open in Excel / Google Sheets / Numbers).
           Fix any field, set `verified` to TRUE for rows you checked, write corrections in `notes`.
           List fields (gold_chunk_ids, gold_evidence, must_mention_exceptions) use " || " between items.
--import : reads the edited CSV back into eval/benchmark.jsonl (keeps a backup), checks chunk IDs exist.

Run:  python eval/review_benchmark.py --export
      python eval/review_benchmark.py --import
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase2_rag"))
from chunking import load_chunks  # noqa: E402

BENCH = ROOT / "eval" / "benchmark.jsonl"
CSV = ROOT / "eval" / "benchmark_review.csv"
LISTS = ["gold_chunk_ids", "gold_evidence", "must_mention_exceptions"]
SEP = " || "


def export():
    text = {c["chunk_id"]: c["text"] for c in load_chunks(256, 32)}
    rows = []
    for l in open(BENCH):
        q = json.loads(l)
        row = {k: (SEP.join(v) if k in LISTS else v) for k, v in q.items()}
        row["gold_chunk_text (read-only)"] = "\n\n".join(f"[{c}] {text.get(c, '?? unknown id')}"
                                                         for c in q["gold_chunk_ids"])
        rows.append(row)
    pd.DataFrame(rows).to_csv(CSV, index=False)
    print(f"-> {CSV.relative_to(ROOT)} ({len(rows)} rows). Edit it, then run --import.")


def import_():
    valid = {c["chunk_id"] for c in load_chunks(256, 32)}
    df = pd.read_csv(CSV, keep_default_na=False)
    shutil.copy(BENCH, BENCH.with_suffix(".jsonl.bak"))
    problems, out = [], []
    for _, r in df.iterrows():
        q = {k: r[k] for k in df.columns if not k.endswith("(read-only)")}
        for k in LISTS:
            q[k] = [x.strip() for x in str(q[k]).split("||") if x.strip()]
        q["verified"] = str(q["verified"]).strip().lower() in ("true", "1", "yes", "y")
        for k in ("doc_id", "company"):
            q[k] = q[k] or None                    # negatives have no document
        bad = [c for c in q["gold_chunk_ids"] if c not in valid]
        if bad:
            problems.append(f"{q['id']}: unknown chunk ids {bad}")
        if q["gold_eligibility"] not in ("Yes", "No", "Conditional", "Insufficient evidence"):
            problems.append(f"{q['id']}: bad gold_eligibility {q['gold_eligibility']!r}")
        out.append(q)
    with open(BENCH, "w") as f:
        for q in out:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"-> {BENCH.relative_to(ROOT)}: {len(out)} items, {sum(q['verified'] for q in out)} verified "
          f"(backup: benchmark.jsonl.bak)")
    for p in problems:
        print("  PROBLEM:", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--import", dest="do_import", action="store_true")
    a = ap.parse_args()
    if a.export:
        export()
    if a.do_import:
        import_()
