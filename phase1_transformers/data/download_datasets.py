"""Download the public datasets used in Phase 1.

Saves to data/raw/:
  lex_glue/{ledgar,unfair_tos}/{train,validation,test}.parquet + label_names.json
  legal_summarization/{tldrlegal_v1,tosdr_annotated_v1}.json   (Manor & Li, 2019)
  opp115/  (OPP-115 privacy policy corpus, unzipped)

Run:  python phase1_transformers/data/download_datasets.py [--skip-opp115]
"""
import argparse
import json
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

HF_PARQUET = "https://huggingface.co/api/datasets/coastalcph/lex_glue/parquet/{cfg}/{split}/0.parquet"
HF_INFO = "https://datasets-server.huggingface.co/info?dataset=coastalcph/lex_glue&config={cfg}"
SUMM_URL = "https://raw.githubusercontent.com/lauramanor/legal_summarization/master/{name}"
OPP115_URL = "https://usableprivacy.org/static/data/OPP-115_v1_0.zip"


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.relative_to(ROOT)} already exists")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [get ] {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)


def get_lex_glue() -> None:
    print("LexGLUE (ledgar, unfair_tos)")
    for cfg in ["ledgar", "unfair_tos"]:
        out = RAW / "lex_glue" / cfg
        for split in ["train", "validation", "test"]:
            download(HF_PARQUET.format(cfg=cfg, split=split), out / f"{split}.parquet")
        # parquet stores integer labels only; save the names next to them
        names_path = out / "label_names.json"
        if not names_path.exists():
            feats = requests.get(HF_INFO.format(cfg=cfg), timeout=60).json()["dataset_info"]["features"]
            lab = feats["label"] if "label" in feats else feats["labels"]["feature"]
            names_path.write_text(json.dumps(lab["names"], indent=1))


def get_legal_summarization() -> None:
    print("Manor & Li (2019) plain-English contract summaries")
    for name in ["tldrlegal_v1.json", "tosdr_annotated_v1.json", "README.md"]:
        download(SUMM_URL.format(name=name), RAW / "legal_summarization" / name)


def get_opp115() -> None:
    print("OPP-115 privacy policy corpus (~100 MB)")
    zpath = RAW / "opp115" / "OPP-115_v1_0.zip"
    download(OPP115_URL, zpath)
    if not (RAW / "opp115" / "OPP-115").exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(RAW / "opp115")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-opp115", action="store_true")
    args = ap.parse_args()

    failures = []
    steps = [("lex_glue", get_lex_glue), ("legal_summarization", get_legal_summarization)]
    if not args.skip_opp115:
        steps.append(("opp115", get_opp115))
    for name, fn in steps:
        try:
            fn()
        except Exception as e:  # report clearly; never fabricate a replacement
            failures.append((name, repr(e)))

    if failures:
        print("\nSOME DOWNLOADS FAILED. Download these by hand:")
        manual = {
            "lex_glue": "https://huggingface.co/datasets/coastalcph/lex_glue -> data/raw/lex_glue/<config>/<split>.parquet",
            "legal_summarization": "https://github.com/lauramanor/legal_summarization -> data/raw/legal_summarization/",
            "opp115": f"{OPP115_URL} -> unzip into data/raw/opp115/",
        }
        for name, err in failures:
            print(f"  - {name}: {err}\n    {manual[name]}")
    else:
        print("\nAll downloads OK. Now run: python phase1_transformers/data/check_datasets.py")
