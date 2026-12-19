"""End-to-end RAG answer with guardrails.

question
  -> refusal check (personal legal advice)          -> refuse, no retrieval
  -> retrieve top-k chunks
  -> best cosine < threshold                        -> "Insufficient evidence", LLM skipped
  -> LLM (Qwen2.5-1.5B-Instruct) with JSON prompt
  -> parse + validate (pydantic); 1 repair retry; else safe fallback
  -> citation check (only retrieved IDs survive)
  -> {output: <JSON verdict>, trace: <what happened>}

Run:  python phase2_rag/pipeline.py "Can I return opened software to Apple?" [--mode hybrid] [--k 5] [--adapter DIR]
"""
import argparse
import json
import time
from pathlib import Path

import compat  # noqa: F401
import yaml

from generate import Generator, build_messages
from guardrails import (REFUSAL_TEXT, check_citations, parse_and_validate, refuse_reason, safe_fallback)
from retrieve import Retriever

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "phase2_rag" / "configs" / "rag.yaml"


def load_cfg():
    return yaml.safe_load(CFG_PATH.read_text())


class RAG:
    def __init__(self, mode=None, k=None, embedder=None, size=None, overlap=None, threshold=None,
                 adapter=None, generator=None, load_llm=True):
        cfg = load_cfg()
        self.mode = mode or cfg["mode"]
        self.k = k or cfg["top_k"]
        self.threshold = cfg["threshold"] if threshold is None else threshold
        self.retriever = Retriever(self.mode, embedder or cfg["embedder"], size or cfg["chunk_size"],
                                   overlap or cfg["overlap"])
        self.generator = generator or (Generator(cfg["llm"], adapter) if load_llm else None)
        self.max_new_tokens = cfg["max_new_tokens"]

    def answer(self, question):
        t0 = time.time()
        trace = {"question": question, "mode": self.mode, "k": self.k, "threshold": self.threshold,
                 "retrieved": [], "best_score": None, "fallback": None, "flags": [], "raw": None}

        reason = refuse_reason(question)
        if reason:
            trace["fallback"] = reason
            return self._done(safe_fallback(REFUSAL_TEXT[reason], reason), trace, t0)

        hits = self.retriever.search(question, self.k)
        best = self.retriever.best_dense(question)
        trace["best_score"] = round(best, 4)
        trace["retrieved"] = [{"chunk_id": h["chunk_id"], "score": h["score"], "dense_score": h["dense_score"],
                               "company": h["company"], "section_title": h["section_title"],
                               "text": h["text"]} for h in hits]
        if best < self.threshold:
            trace["fallback"] = "low_similarity"
            return self._done(safe_fallback(REFUSAL_TEXT["low_similarity"], "low_similarity"), trace, t0)

        messages = build_messages(question, hits)
        raw = self.generator.chat(messages, self.max_new_tokens)
        trace["raw"] = raw
        ans, err = parse_and_validate(raw)
        if ans is None:                                   # one repair retry
            trace["flags"].append(f"invalid_json:{err}")
            repair = messages + [{"role": "assistant", "content": raw},
                                 {"role": "user", "content": f"Your reply is not valid JSON ({err}). Return the SAME "
                                                             "answer with the syntax fixed: same eligibility, answer, "
                                                             "conditions and citations. Only the JSON object."}]
            raw2 = self.generator.chat(repair, self.max_new_tokens)
            trace["raw_repair"] = raw2
            ans, err = parse_and_validate(raw2)
            if ans is None:
                trace["fallback"] = "invalid_json"
                return self._done(safe_fallback(REFUSAL_TEXT["invalid_json"], "invalid_json"), trace, t0)
            trace["flags"].append("repaired")
        trace["flags"] += check_citations(ans, {h["chunk_id"] for h in hits})
        return self._done(ans, trace, t0)

    @staticmethod
    def _done(ans, trace, t0):
        trace["latency_s"] = round(time.time() - t0, 2)
        out = {k: v for k, v in ans.items() if not k.startswith("_")}
        return {"output": out, "trace": trace}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--k", type=int)
    ap.add_argument("--adapter", help="LoRA adapter dir (Phase 3)")
    args = ap.parse_args()
    rag = RAG(mode=args.mode, k=args.k, adapter=args.adapter)
    res = rag.answer(args.question)
    print(json.dumps(res["output"], indent=2, ensure_ascii=False))
    t = res["trace"]
    print(f"\n[trace] best_score={t['best_score']} fallback={t['fallback']} flags={t['flags']} "
          f"latency={t['latency_s']}s\n[retrieved] " + ", ".join(f"{r['chunk_id']}({r['dense_score']:.2f})"
                                                                  for r in t["retrieved"]))
