"""Retrieval: dense (FAISS), sparse (BM25) and hybrid (reciprocal rank fusion).

    r = Retriever(mode="hybrid")            # or "dense" / "bm25"
    hits = r.search("Can I return opened software to Apple?", k=5)
    hits[0] -> {chunk_id, text, ..., "score": fused/dense score, "dense_score": cosine}

The guardrail threshold always uses `dense_score` of the best hit (a cosine in [-1, 1]),
so the threshold means the same thing in every mode.

Run:  python phase2_rag/retrieve.py "question" [--mode hybrid] [--k 5]
"""
import argparse
import json
import re

import compat  # noqa: F401
import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from index import embed_query, index_path

RRF_K = 60          # standard constant from Cormack et al. (2009)
STOP = set("a an the and or of to in on for with by is are be can do does i my me you your we our it this that "
           "at as from if what how when will would should could which who there their they them was were has have "
           "any not no".split())


def bm25_tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class Retriever:
    def __init__(self, mode="dense", embedder="bge", size=256, overlap=32):
        self.mode, self.embedder = mode, embedder
        path = index_path(embedder, size, overlap)
        if not path.exists():
            raise SystemExit(f"No index at {path}. Run: python phase2_rag/index.py "
                             f"--embedder {embedder} --size {size} --overlap {overlap}")
        self.index = faiss.read_index(str(path / "index.faiss"))
        self.chunks = [json.loads(l) for l in open(path / "chunks.jsonl")]
        self.bm25 = BM25Okapi([bm25_tokens(c["embed_text"]) for c in self.chunks])

    def dense_scores(self, query):
        q = embed_query(self.embedder, query)                      # (1, d)
        scores, ids = self.index.search(q, len(self.chunks))       # (1, N) sorted by cosine
        return dict(zip(ids[0].tolist(), scores[0].tolist()))

    def search(self, query, k=5, pool=50):
        dense = self.dense_scores(query)                           # {chunk_idx: cosine}
        dense_rank = sorted(dense, key=dense.get, reverse=True)
        if self.mode == "dense":
            ranked = [(i, dense[i]) for i in dense_rank]
        else:
            bm = self.bm25.get_scores(bm25_tokens(query))          # (N,)
            bm_rank = np.argsort(-bm).tolist()
            if self.mode == "bm25":
                ranked = [(i, float(bm[i])) for i in bm_rank]
            else:                                                  # hybrid: reciprocal rank fusion
                fused = {}
                for ranking in (dense_rank[:pool], bm_rank[:pool]):
                    for r, i in enumerate(ranking):
                        fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
                ranked = sorted(fused.items(), key=lambda x: -x[1])
        hits = []
        for i, s in ranked[:k]:
            h = dict(self.chunks[i])
            h.update(score=round(float(s), 4), dense_score=round(dense[i], 4))
            hits.append(h)
        return hits

    def best_dense(self, query):
        return max(self.dense_scores(query).values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", default="hybrid", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--embedder", default="bge")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    r = Retriever(args.mode, args.embedder)
    for h in r.search(args.question, args.k):
        print(f"{h['chunk_id']:12s} score={h['score']:.4f} cos={h['dense_score']:.3f} | "
              f"{h['company']} / {h['section_title'][:40]}\n    {h['text'][:200]}")
