"""Ingestion: policy PDFs / Markdown  ->  clean sections with metadata.

For every row of data/raw/policies/manifest.csv:
  1. read lines with font size + bold flag (PyMuPDF) or Markdown headings,
  2. clean: browser print header/footer, page numbers, lines repeated on many pages,
     inline link URLs, cookie banners, site navigation, broken hyphenation,
  3. detect section headings (bigger font, bold short line, numbered heading, ALL-CAPS, '#'),
  4. cut site menus before/after the policy body with per-document markers (configs/ingest.yaml).

Output: data/processed/phase2/sections.jsonl   (one line per section)
  {doc_id, company, doc_type, country, product_category, source_url,
   section_idx, section_title, paragraphs: [{text, page}]}

Run:  python phase2_rag/ingest.py [--show D03]
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import pymupdf
import yaml

ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = ROOT / "data" / "raw" / "policies"
OUT_DIR = ROOT / "data" / "processed" / "phase2"
CFG = ROOT / "phase2_rag" / "configs" / "ingest.yaml"

PRINT_MARGIN = 28          # browser "print to PDF" header/footer live in the top/bottom 28 pt
URL_IN_PARENS = re.compile(r"\s*\((?:https?:)?//[^)]*\)?")
BARE_URL = re.compile(r"^(?:\(?(?:https?:)?//\S+|www\.\S+)$")
PAGE_NUM = re.compile(r"^(?:page\s*)?\d{1,3}\s*(?:/|of)\s*\d{1,3}$", re.I)
COOKIE = re.compile(r"\b(cookie|cookies)\b.*\b(accept|consent|preferences|settings)\b", re.I)
NUMBERED_HEADING = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})*\.?|[IVX]{1,4}\.|[A-Z]\.)\s+[A-Z][^.]{2,80}$")
BULLET = re.compile(r"^(?:[•●▪◦‣\-–*]|\d{1,2}[.)]|\(?[a-z]\))\s+")


def load_overrides():
    return yaml.safe_load(CFG.read_text()) if CFG.exists() else {}


GLOBAL = {k: v for k, v in load_overrides().items() if k.startswith("global_")}


# ---------------------------------------------------------------- PDF reading
def pdf_lines(path):
    """Yield dicts {text, size, bold, page, y, gap} for every visual line of the PDF."""
    lines = []
    with pymupdf.open(path) as doc:
        for pno, page in enumerate(doc, start=1):
            h = page.rect.height
            prev_bottom = None
            for block in page.get_text("rawdict")["blocks"]:
                for ln in block.get("lines", []):
                    for s in ln["spans"]:
                        s["text"] = "".join(c["c"] for c in s["chars"])
                    spans = [s for s in ln["spans"] if s["text"].strip()]
                    if not spans:
                        continue
                    text = " ".join(spaced_text(spans).split())
                    y0, y1 = ln["bbox"][1], ln["bbox"][3]
                    if y1 < PRINT_MARGIN or y0 > h - PRINT_MARGIN:
                        continue                                    # browser print header/footer
                    n_chars = sum(len(s["text"].strip()) for s in spans)
                    bold_chars = sum(len(s["text"].strip()) for s in spans
                                     if s["flags"] & 16 or "bold" in s["font"].lower())
                    size = max(spans, key=lambda s: len(s["text"]))["size"]
                    gap = (y0 - prev_bottom) if prev_bottom is not None else 99
                    prev_bottom = y1
                    lines.append({"text": text, "size": round(size, 1), "bold": bold_chars >= 0.8 * n_chars,
                                  "page": pno, "y": y0, "gap": gap})
    return lines


def spaced_text(spans):
    """Rebuild a line from characters, inserting a space where there is a visible gap.
    Some PDFs (e.g. D05) position glyphs without real space characters."""
    out, prev = [], None
    for s in spans:
        for c in s["chars"]:
            if prev is not None and c["c"] != " " and out and out[-1] != " " \
                    and c["bbox"][0] - prev["bbox"][2] > 0.22 * s["size"]:
                out.append(" ")
            out.append(c["c"])
            prev = c
    return "".join(out)


def unletterspace(t):
    """'R E T U R N S & E XC H A N G ES' -> 'RETURNS & EXCHANGES' (decorative letter spacing)."""
    toks = t.split(" ")
    if len(toks) >= 6 and sum(len(x) <= 2 for x in toks) / len(toks) > 0.7:
        return re.sub(r"(?<=\S) (?=\S)", "", t.replace("  ", " | ")).replace("|", " ").replace("&", " & ")
    return t


def clean_text(t):
    t = unletterspace(URL_IN_PARENS.sub("", t))
    t = t.replace(" ", " ").replace("​", "")
    return " ".join(t.split())


def is_junk(t):
    return (not t or BARE_URL.match(t) or PAGE_NUM.match(t) or len(re.sub(r"\W", "", t)) < 2
            or (COOKIE.search(t) and len(t) < 300))


def is_heading(ln, body_size, prev_text="", plain=False):
    t = ln["text"]
    letters = re.sub(r"[^A-Za-z]", "", t)
    if len(letters) < 3 or len(t) > 120 or t.endswith((",", ";")):
        return False
    if ln["size"] >= body_size + 1.5:                                     # visibly bigger font
        return True
    short = len(t) <= 90 and (not t.endswith(".") or len(t.split()) <= 6)
    if ln["bold"] and short and ln["size"] >= body_size - 0.1:            # bold short line
        return True
    if plain and ln["gap"] >= 0.6 * ln["size"] and len(t) <= 70 and t[:1].isupper() and not t.endswith((".", ":", ",")) \
            and prev_text.endswith((".", ":", "!", "?")) and not BULLET.match(t):
        return True                                                       # plain-text heading
    if NUMBERED_HEADING.match(t) and short and (ln["bold"] or t.isupper()):
        return True
    spaced = ln["gap"] >= 0.6 * ln["size"]        # real headings have white space above them
    return spaced and short and letters.isupper() and len(letters) >= 4 and len(t.split()) <= 12  # ALL-CAPS


def pdf_to_sections(path, ov):
    lines = pdf_lines(path)
    n_pages = max(l["page"] for l in lines)
    # lines repeated on >= 50 % of pages (site header / footer / nav)
    if n_pages >= 3:
        rep = Counter(l["text"] for l in {(l["text"], l["page"]): l for l in lines}.values())
        repeated = {t for t, c in rep.items() if c >= max(2, n_pages // 2)}
        lines = [l for l in lines if l["text"] not in repeated]
    for l in lines:
        l["text"] = clean_text(l["text"])
    lines = [l for l in lines if not is_junk(l["text"])]
    if ov.get("drop_small_font"):
        lines = [l for l in lines if l["size"] >= ov["drop_small_font"]]
    lines = cut_body(lines, ov)

    sizes = Counter()
    for l in lines:
        sizes[l["size"]] += len(l["text"])
    body = sizes.most_common(1)[0][0]

    sections, cur, para = [], {"title": ov.get("first_title", "Introduction"), "paras": []}, None
    prev = ""
    for l in lines:
        heading = is_heading(l, body, prev, ov.get("plain_headings", False))
        prev = l["text"]
        if heading:
            if para:
                cur["paras"].append(para)
                para = None
            if cur["paras"]:
                sections.append(cur)
                cur = {"title": l["text"], "paras": []}
            else:                                   # consecutive heading lines -> one title
                cur["title"] = l["text"] if cur["title"] == ov.get("first_title", "Introduction") \
                    else f'{cur["title"]} {l["text"]}'
            continue
        new_para = (para is None or l["gap"] > 0.9 * l["size"] or BULLET.match(l["text"]))
        if new_para:
            if para:
                cur["paras"].append(para)
            para = {"text": l["text"], "page": l["page"]}
        else:
            para["text"] = join_lines(para["text"], l["text"])
    if para:
        cur["paras"].append(para)
    if cur["paras"]:
        sections.append(cur)
    return sections


def join_lines(a, b):
    if re.search(r"[a-z]-$", a) and b[:1].islower():           # broken hyphenation "pro-\nduct"
        return a[:-1] + b
    return f"{a} {b}"


def find_line(lines, prefix, occurrence=1, start_at=0):
    hits = [i for i in range(start_at, len(lines)) if lines[i]["text"].startswith(prefix)]
    if len(hits) < occurrence:
        raise ValueError(f"marker not found: {prefix!r} (occurrence {occurrence})")
    return hits[occurrence - 1]


def cut_body(lines, ov):
    """Keep only the policy body: start/stop markers, side menus (drop_between), junk lines."""
    if ov.get("start"):
        lines = lines[find_line(lines, ov["start"], ov.get("start_occurrence", 1)):]
    if ov.get("stop"):
        lines = lines[:find_line(lines, ov["stop"], ov.get("stop_occurrence", 1))]
    for a, b in ov.get("drop_between", []):
        i = find_line(lines, a)
        j = find_line(lines, b, start_at=i)
        lines = lines[:i] + lines[j + 1:]
    drop = [re.compile(p) for p in ov.get("drop_lines", []) + GLOBAL.get("global_drop_regex", [])]
    exact = set(GLOBAL.get("global_drop_exact", []))
    return [l for l in lines if l["text"] not in exact and not any(p.search(l["text"]) for p in drop)]


# ----------------------------------------------------------- Markdown reading
def md_to_sections(path, ov):
    sections, cur = [], {"title": "Introduction", "paras": []}
    for block in re.split(r"\n\s*\n", path.read_text()):
        block = block.strip()
        if not block:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", block)
        num = re.match(r"^(\d{1,2})\.\s+([A-Z][^.\n]{2,60}?)(?:\s\.\s|$)", block)   # "4. Account Access . text"
        if num and not m:
            if cur["paras"]:
                sections.append(cur)
            cur = {"title": f"{num.group(1)}. {num.group(2).strip()}", "paras": []}
            if block == num.group(0).strip():
                continue
        if m and "\n" not in block:
            if cur["paras"]:
                sections.append(cur)
                cur = {"title": m.group(2).strip(), "paras": []}
            elif len(m.group(1)) > 1 or cur["title"] == "Introduction":
                cur["title"] = m.group(2).strip()
            continue
        text = clean_text(re.sub(r"^\s*[-*]\s+", "• ", block, flags=re.M).replace("\n", " "))
        text = re.sub(r"\*\*|__", "", text)
        if not is_junk(text):
            cur["paras"].append({"text": text, "page": 1})
    if cur["paras"]:
        sections.append(cur)
    return sections


def merge_tiny(sections, min_chars=120):
    """A section with almost no text (e.g. a heading followed by one short line) joins the next one."""
    out, carry = [], None
    for s in sections:
        if carry:
            s = {"title": f'{carry["title"]} / {s["title"]}', "paras": carry["paras"] + s["paras"]}
            carry = None
        if sum(len(p["text"]) for p in s["paras"]) < min_chars:
            carry = s
        else:
            out.append(s)
    if carry:
        if out:
            out[-1]["paras"] += carry["paras"]
        else:
            out.append(carry)
    return out


def ingest(show=None):
    manifest = pd.read_csv(POLICY_DIR / "manifest.csv")
    overrides = load_overrides()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, stats = [], []
    for _, d in manifest.iterrows():
        path = POLICY_DIR / d.file
        ov = overrides.get(d.doc_id, {}) or {}
        try:
            secs = pdf_to_sections(path, ov) if path.suffix.lower() == ".pdf" else md_to_sections(path, ov)
        except ValueError as e:
            raise SystemExit(f"{d.doc_id}: {e}  (fix phase2_rag/configs/ingest.yaml)")
        secs = merge_tiny(secs)
        for i, s in enumerate(secs, start=1):
            rows.append({"doc_id": d.doc_id, "company": d.company, "doc_type": d.doc_type,
                         "country": d.country, "product_category": d.product_category,
                         "source_url": d.source_url, "section_idx": i,
                         "section_title": s["title"][:150], "paragraphs": s["paras"]})
        chars = sum(len(p["text"]) for s in secs for p in s["paras"])
        stats.append((d.doc_id, d.company, d.doc_type, len(secs), chars))
        if show == d.doc_id:
            for i, s in enumerate(secs, start=1):
                print(f"\n## S{i} {s['title']}")
                for p in s["paras"]:
                    print(f"  [p{p['page']}] {p['text'][:160]}")
    with open(OUT_DIR / "sections.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{'doc':4} {'company':22} {'type':14} {'sections':>8} {'chars':>8}")
    for s in stats:
        print(f"{s[0]:4} {s[1][:22]:22} {s[2]:14} {s[3]:8d} {s[4]:8,d}")
    print(f"\n{len(stats)} documents, {len(rows)} sections, {sum(s[4] for s in stats):,} characters"
          f" -> {(OUT_DIR / 'sections.jsonl').relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", help="print the sections of one doc_id, e.g. D03")
    args = ap.parse_args()
    ingest(args.show)
