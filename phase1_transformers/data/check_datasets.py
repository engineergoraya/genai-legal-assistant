"""Load every downloaded dataset and print sizes + one example each.

Run:  python phase1_transformers/data/check_datasets.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

# ledgar / unfair_tos labels that will feed our intent classes in Milestone 1
LEDGAR_OF_INTEREST = ["Warranties", "Indemnifications", "Indemnity"]
UNFAIR_OF_INTEREST = ["Limitation of liability"]


def short(text: str, n: int = 160) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n] + "..."


def check_lex_glue() -> None:
    for cfg in ["ledgar", "unfair_tos"]:
        d = RAW / "lex_glue" / cfg
        names = json.loads((d / "label_names.json").read_text())
        sizes = {s: len(pd.read_parquet(d / f"{s}.parquet")) for s in ["train", "validation", "test"]}
        print(f"\n[lex_glue/{cfg}] splits={sizes}, classes={len(names)}")
        train = pd.read_parquet(d / "train.parquet")
        if cfg == "ledgar":
            counts = train.label.value_counts()
            for lab in LEDGAR_OF_INTEREST:
                print(f"  {lab:18s} train={counts.get(names.index(lab), 0)}")
        else:
            # multi-label: 'labels' is a list per sentence; empty list = fair clause
            flat = train.labels.explode().dropna().astype(int).value_counts()
            n_empty = (train.labels.apply(len) == 0).sum()
            for lab in UNFAIR_OF_INTEREST:
                print(f"  {lab:24s} train={flat.get(names.index(lab), 0)}")
            print(f"  no unfair label          train={n_empty}")
        print(f"  example: {short(train.text.iloc[0])}")


def check_legal_summarization() -> None:
    total = 0
    for name in ["tldrlegal_v1.json", "tosdr_annotated_v1.json"]:
        data = json.loads((RAW / "legal_summarization" / name).read_text())
        total += len(data)
        ex = next(iter(data.values()))
        print(f"\n[legal_summarization/{name}] pairs={len(data)}")
        print(f"  clause : {short(ex['original_text'])}")
        print(f"  summary: {short(ex['reference_summary'])}")
    print(f"  total human-written pairs = {total}")


def check_opp115() -> None:
    base = RAW / "opp115" / "OPP-115"
    policies = sorted((base / "sanitized_policies").glob("*.html"))
    n_segments = sum(len(p.read_text(errors="ignore").split("|||")) for p in policies)
    ann = pd.concat(pd.read_csv(f, header=None) for f in (base / "consolidation" / "threshold-0.75-overlap-similarity").glob("*.csv"))
    cats = ann[5].value_counts()  # column 5 = category_name
    print(f"\n[opp115] policies={len(policies)}, segments={n_segments}, consolidated annotations={len(ann)}")
    print("  categories: " + ", ".join(f"{k}={v}" for k, v in cats.items()))


def check_policies() -> None:
    files = [p for p in (RAW / "policies").iterdir() if p.suffix.lower() in {".pdf", ".html", ".htm", ".md", ".txt"}]
    manifest = RAW / "policies" / "manifest.csv"
    print(f"\n[policies] files={len(files)}, manifest={'yes' if manifest.exists() else 'MISSING'}")
    if manifest.exists():
        m = pd.read_csv(manifest)
        print(f"  manifest rows={len(m)}; by doc_type: {m.doc_type.value_counts().to_dict()}")


if __name__ == "__main__":
    for name, fn in [("lex_glue", check_lex_glue), ("legal_summarization", check_legal_summarization),
                     ("opp115", check_opp115), ("policies", check_policies)]:
        try:
            fn()
        except FileNotFoundError as e:
            print(f"\n[{name}] MISSING: {e}. Run phase1_transformers/data/download_datasets.py first.")
