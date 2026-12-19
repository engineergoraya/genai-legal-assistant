"""Quick health check of the policy corpus before ingestion.

For every PDF/HTML/Markdown file in data/raw/policies/ prints: pages, characters, chars/page,
the first URL and date found in the text (browser 'print to PDF' adds them),
and flags files that look scanned (almost no extractable text).

Run:  python phase2_rag/inspect_corpus.py [--out data/processed/corpus_inspection.csv]
"""
import argparse
import re
from pathlib import Path

import pymupdf
import pandas as pd
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = ROOT / "data" / "raw" / "policies"

URL_RE = re.compile(r"https?://[^\s\"'<>]+")
DATE_RE = re.compile(r"\b(\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{2}-\d{2})\b")
MIN_CHARS_PER_PAGE = 200  # below this a page is probably an image


def read_pdf(path: Path) -> tuple[int, str]:
    with pymupdf.open(path) as doc:
        return doc.page_count, "\n".join(page.get_text() for page in doc)


def read_html(path: Path) -> tuple[int, str]:
    soup = BeautifulSoup(path.read_text(errors="ignore"), "html.parser")
    return 1, soup.get_text("\n")


def read_markdown(path: Path) -> tuple[int, str]:
    return 1, path.read_text()


def inspect(path: Path) -> dict:
    suffix = path.suffix.lower()
    reader = read_pdf if suffix == ".pdf" else read_markdown if suffix in {".md", ".txt"} else read_html
    pages, text = reader(path)
    urls = URL_RE.findall(text)
    dates = DATE_RE.findall(text)
    cpp = len(text) / max(pages, 1)
    return {
        "file": path.name,
        "pages": pages,
        "chars": len(text),
        "chars_per_page": round(cpp),
        "first_url": urls[0] if urls else "",
        "first_date": dates[0] if dates else "",
        "flag": "LOW_TEXT (scanned?)" if cpp < MIN_CHARS_PER_PAGE else "",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "corpus_inspection.csv"))
    args = ap.parse_args()

    files = sorted(p for p in POLICY_DIR.iterdir() if p.suffix.lower() in {".pdf", ".html", ".htm", ".md", ".txt"})
    rows = [inspect(p) for p in files]
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    print(df[["file", "pages", "chars", "chars_per_page", "flag"]].to_string(index=False))
    print(f"\n{len(df)} documents, {df.pages.sum()} pages, {df.chars.sum():,} characters")
    print(f"flagged: {(df.flag != '').sum()}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"saved -> {Path(args.out).relative_to(ROOT)}")
