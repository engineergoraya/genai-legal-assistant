"""Embed chunks and store them in a FAISS index (inner product on L2-normalised vectors = cosine).

Saved to phase2_rag/index/<model>_<size>_<overlap>/ : index.faiss, chunks.jsonl, meta.json
Rebuild (reproducible, deterministic):
    python phase2_rag/index.py                       # bge-small, 256/32
    python phase2_rag/index.py --all                 # every chunk config x both embedders
"""
import argparse
import json
import time
from pathlib import Path

import compat  # noqa: F401  (must come before faiss/torch)
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from chunking import CONFIGS, load_chunks

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "phase2_rag" / "index"
EMBEDDERS = {
    "bge": {"name": "BAAI/bge-small-en-v1.5",
            "query_prefix": "Represent this sentence for searching relevant passages: "},
    "minilm": {"name": "sentence-transformers/all-MiniLM-L6-v2", "query_prefix": ""},
}
_models = {}


def get_embedder(key):
    if key not in _models:
        _models[key] = SentenceTransformer(EMBEDDERS[key]["name"], device="cpu")
    return _models[key]


def index_path(embedder="bge", size=256, overlap=32):
    return INDEX_DIR / f"{embedder}_{size}_{overlap}"


def embed_passages(embedder, texts):
    vecs = get_embedder(embedder).encode(texts, batch_size=32, normalize_embeddings=True,
                                         show_progress_bar=False)        # (N, d)
    return np.asarray(vecs, dtype="float32")


def embed_query(embedder, text):
    q = EMBEDDERS[embedder]["query_prefix"] + text
    return np.asarray(get_embedder(embedder).encode([q], normalize_embeddings=True), dtype="float32")  # (1, d)


def build(embedder="bge", size=256, overlap=32):
    t0 = time.time()
    chunks = load_chunks(size, overlap)
    vecs = embed_passages(embedder, [c["embed_text"] for c in chunks])     # (N, d)
    index = faiss.IndexFlatIP(vecs.shape[1])                              # exact cosine search
    index.add(vecs)
    out = index_path(embedder, size, overlap)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "index.faiss"))
    with open(out / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    meta = {"embedder": EMBEDDERS[embedder]["name"], "chunk_size": size, "overlap": overlap,
            "n_chunks": len(chunks), "dim": int(vecs.shape[1]), "metric": "inner_product_on_normalised"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{out.name:16s} {len(chunks):4d} vectors x {vecs.shape[1]} dims  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="bge", choices=list(EMBEDDERS))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=32)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.all:
        for e in EMBEDDERS:
            for s, o in CONFIGS:
                build(e, s, o)
    else:
        build(args.embedder, args.size, args.overlap)
