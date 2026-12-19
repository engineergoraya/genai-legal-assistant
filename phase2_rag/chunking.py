"""Section-aware chunking with overlap.

A chunk never crosses a section boundary. Inside a section we pack whole sentences
until `size` tokens (bge tokenizer), then start a new chunk that repeats the last
`overlap` tokens' worth of sentences, so an exception split at a boundary is still
seen whole by at least one chunk.

Chunk id: D07_S3_C2 = document D07, section 3, chunk 2 (1-based).

Output: data/processed/phase2/chunks_<size>_<overlap>.jsonl
Run:    python phase2_rag/chunking.py                 # default 256/32
        python phase2_rag/chunking.py --all           # 256/32, 384/48, 512/64 (for ablation)
"""
import argparse
import json
import re
import statistics
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "phase2"
TOKENIZER = "BAAI/bge-small-en-v1.5"
CONFIGS = [(256, 32), (384, 48), (512, 64)]
DOC_TYPE_NAME = {"refund_return": "Return & Refund Policy", "warranty": "Warranty",
                 "privacy": "Privacy Policy", "tos": "Terms of Service"}

SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\"“•])|\s+(?=•\s)")

_tok = None


def n_tokens(text):
    global _tok
    if _tok is None:
        _tok = AutoTokenizer.from_pretrained(TOKENIZER)
    return len(_tok(text, add_special_tokens=False)["input_ids"])


def chunk_file(size, overlap):
    return DATA / f"chunks_{size}_{overlap}.jsonl"


def sentences(paragraphs, max_tokens):
    """[(sentence, page, n_tokens)]; a sentence longer than max_tokens is cut into word windows."""
    out = []
    for p in paragraphs:
        for s in SENT_SPLIT.split(p["text"]):
            s = s.strip()
            if not s:
                continue
            n = n_tokens(s)
            if n <= max_tokens:
                out.append((s, p["page"], n))
                continue
            words, step = s.split(), max(20, int(len(s.split()) * max_tokens / n * 0.9))
            for i in range(0, len(words), step):
                piece = " ".join(words[i:i + step])
                out.append((piece, p["page"], n_tokens(piece)))
    return out


def chunk_section(sec, size, overlap):
    header = f'{sec["company"]} {DOC_TYPE_NAME[sec["doc_type"]]} ({sec["country"]}) - {sec["section_title"]}'
    budget = size - n_tokens(header) - 2           # header is part of what the embedder sees
    units = sentences(sec["paragraphs"], budget)
    chunks, cur = [], []
    for u in units:
        if cur and sum(x[2] for x in cur) + u[2] > budget:
            chunks.append(cur)
            carry, tot = [], 0
            for x in reversed(cur):                    # overlap: repeat trailing sentences
                if tot + x[2] > overlap:
                    break
                carry.insert(0, x)
                tot += x[2]
            cur = carry
        cur.append(u)
    if cur and (not chunks or cur != chunks[-1][-len(cur):]):
        chunks.append(cur)

    out = []
    for c_idx, units in enumerate(chunks, start=1):
        text = " ".join(u[0] for u in units)
        out.append({
            "chunk_id": f'{sec["doc_id"]}_S{sec["section_idx"]}_C{c_idx}',
            "doc_id": sec["doc_id"], "company": sec["company"], "doc_type": sec["doc_type"],
            "country": sec["country"], "product_category": sec["product_category"],
            "source_url": sec["source_url"], "section_idx": sec["section_idx"],
            "section_title": sec["section_title"], "page": units[0][1],
            "text": text, "embed_text": f"{header}\n{text}",
            "n_tokens": sum(u[2] for u in units) + n_tokens(header),
        })
    return out


def build(size, overlap):
    sections = [json.loads(l) for l in open(DATA / "sections.jsonl")]
    chunks = [c for s in sections for c in chunk_section(s, size, overlap)]
    with open(chunk_file(size, overlap), "w") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    lens = [c["n_tokens"] for c in chunks]
    print(f"size={size:3d} overlap={overlap:2d}: {len(chunks):5d} chunks | tokens median {statistics.median(lens):.0f}"
          f", max {max(lens)}, min {min(lens)} -> {chunk_file(size, overlap).relative_to(ROOT)}")
    return chunks


def load_chunks(size=256, overlap=32):
    return [json.loads(l) for l in open(chunk_file(size, overlap))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=32)
    ap.add_argument("--all", action="store_true", help="build every ablation config")
    args = ap.parse_args()
    for size, ov in (CONFIGS if args.all else [(args.size, args.overlap)]):
        chunks = build(size, ov)
    print("example:", json.dumps({k: chunks[5][k] for k in ("chunk_id", "section_title", "page", "n_tokens")}),
          "\n ", chunks[5]["text"][:300])
