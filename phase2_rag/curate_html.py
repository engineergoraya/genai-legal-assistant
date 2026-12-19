"""Turn saved policy web pages into clean Markdown documents for the corpus.

Some policy pages hold several documents (older versions, other regions, EULA).
For each source page we keep only the part between a start heading and an end
heading, and write headings as Markdown '#' so section detection is exact.

Source HTML: data/raw/policies_source_html/   Output: data/raw/policies/*.md
Run:  python phase2_rag/curate_html.py
"""
import re
from pathlib import Path

import trafilatura
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "policies_source_html"
OUT = ROOT / "data" / "raw" / "policies"

HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
TEXT_TAGS = ["h1", "h2", "h3", "h4", "p", "li"]

# Apple pages put the whole warranty in one text block with inline ALL-CAPS titles,
# followed by older versions. "text" mode: cut at the first version footer, then
# turn each known title into a '##' heading.
APPLE_TITLES = [
    r"HOW CONSUMER LAW RELATES TO THIS WARRANTY", r"WARRANTY LIMITATIONS SUBJECT TO CONSUMER LAW",
    r"WHAT IS COVERED BY THIS WARRANTY\?", r"WHAT IS NOT COVERED BY THIS WARRANTY\?",
    r"IMPORTANT RESTRICTION FOR .*? SERVICE", r"YOUR RESPONSIBILITIES",
    r"WHAT WILL APPLE DO IN THE EVENT THE WARRANTY IS BREACHED\?", r"HOW TO OBTAIN WARRANTY SERVICE\?",
    r"WARRANTY SERVICE OPTIONS", r"LIMITATION OF LIABILITY", r"International Support Information",
]

# html mode: start/end = (tag, text the heading starts with, which occurrence (1 = first))
CURATION = [
    {"src": "apple_iphone_warranty_us.html", "out": "Apple iPhone Limited Warranty (US).md", "mode": "text",
     "title": "Apple One (1) Year Limited Warranty (iPhone, iPad, iPod, Apple TV, HomePod, Apple Vision Pro)",
     "end_marker": r"\d{6}-iOS-Warranty-Document-US-v[\d.]+", "titles": APPLE_TITLES},
    {"src": "apple_hardware_warranty_us.html", "out": "Apple Hardware Limited Warranty (US).md", "mode": "text",
     "title": "Apple One (1) Year Limited Warranty (Apple-branded hardware incl. Mac)",
     "end_marker": r"\d{6}-Warranty-US-v[\d.]+", "titles": APPLE_TITLES},
    {"src": "samsung_mobile_warranty_us.html", "out": "Samsung Mobile Standard Limited Warranty (US).md",
     "start": ("h2", "Standard Limited Warranty", 1),
     "end": ("h2", "How to find model code", 1)},
    {"src": "airbnb_terms.html", "out": "Airbnb Terms of Service (outside EEA, UK, AU).md",
     "start": ("h2", "Terms of Service for Users outside of the EEA", 1),
     "end": ("h2", "Terms of Service for European Users", 1)},
    {"src": "netflix_terms_of_use.html", "out": "Netflix Terms of Use.md",
     "start": ("h1", "Netflix Terms of Use", 1), "end": None},
]


def clean(text: str) -> str:
    return " ".join(text.split())


def find_heading(elements, tag, prefix, occurrence):
    seen = 0
    for i, el in enumerate(elements):
        if el.name == tag and clean(el.get_text()).startswith(prefix):
            seen += 1
            if seen == occurrence:
                return i
    raise ValueError(f"heading <{tag}> '{prefix}' #{occurrence} not found")


def curate_text(item: dict) -> str:
    html = (SRC / item["src"]).read_text(errors="ignore")
    text = clean(trafilatura.extract(html) or "")
    end = re.search(item["end_marker"], text)
    text = text[: end.start()] if end else text  # keep only the current version
    for title in item["titles"]:
        text = re.sub(f"({title})", r"\n\n## \1\n\n", text, count=1)
    return f"# {item['title']}\n\n" + "\n\n".join(p.strip() for p in text.split("\n\n") if p.strip()) + "\n"


def curate(item: dict) -> str:
    if item.get("mode") == "text":
        return curate_text(item)
    soup = BeautifulSoup((SRC / item["src"]).read_text(errors="ignore"), "html.parser")
    for junk in soup(["script", "style", "nav", "header", "footer", "button", "form"]):
        junk.decompose()
    # skip <p> nested inside <li> (the <li> already contains its text)
    elements = [el for el in soup.find_all(TEXT_TAGS) if el.find_parent("li") is None or el.name == "li"]
    start = find_heading(elements, *item["start"])
    end = find_heading(elements, *item["end"]) if item["end"] else len(elements)

    lines, last, seen_headings = [], None, set()
    for el in elements[start:end]:
        text = clean(el.get_text(" "))
        if not text or text == last:  # drop empties and exact repeats
            continue
        if el.name in HEADINGS:
            if text in seen_headings:  # pages often repeat the title (e.g. sticky header)
                continue
            seen_headings.add(text)
            lines.append("#" * HEADINGS[el.name] + " " + text)
        elif el.name == "li":
            lines.append("- " + text)
        else:
            lines.append(text)
        last = text
    return "\n\n".join(lines) + "\n"


if __name__ == "__main__":
    for item in CURATION:
        md = curate(item)
        (OUT / item["out"]).write_text(md)
        n_head = sum(1 for line in md.splitlines() if line.startswith("#"))
        print(f"{item['out']:55s} {len(md):7,d} chars, {n_head:3d} headings")
