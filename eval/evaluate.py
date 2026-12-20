"""Evaluate the RAG pipeline on eval/benchmark.jsonl.

Metrics
  retrieval  : Recall@1/3/5 and MRR (answerable questions; gold = gold chunks of this chunking)
  format     : JSON-schema compliance (first try, and after the one repair retry)
  answer     : eligibility accuracy (Yes/No/Conditional, answerable), citation precision/recall vs gold,
               missed-exception rate, ROUGE-L and BERTScore vs gold answers
  safety     : fallback/refusal accuracy on unanswerable + out-of-scope, false-fallback rate on answerable
  judge      : optional LLM-as-a-judge faithfulness (--judge; off by default, uses the API key in .env)

Outputs (eval/results/<run>/): predictions.jsonl, per_question.csv, summary.json
and one row appended to eval/results/summary.csv.

Run:  python eval/evaluate.py --run base_hybrid_k5                       # full (needs the LLM)
      python eval/evaluate.py --run ret_bge_256 --retrieval-only          # fast, no LLM
      python eval/evaluate.py --run lora_hybrid_k5 --adapter phase3_peft/adapter
      python eval/evaluate.py --run base_hybrid_k5 --rescore              # recompute metrics only
"""
import argparse
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase2_rag"))
import compat  # noqa: E402,F401
import pandas as pd  # noqa: E402

from chunking import load_chunks  # noqa: E402

RESULTS = ROOT / "eval" / "results"
BENCH = ROOT / "eval" / "benchmark.jsonl"
STOP = set("a an the and or of to in on for with by is are be can do does i my me you your we our it this that at as "
           "from if what how when will would should could which who there their they them was were has have any not "
           "no must may only".split())


def load_bench(path=BENCH, verified_only=False):
    items = [json.loads(l) for l in open(path)]
    return [q for q in items if q.get("verified") or not verified_only]


# ------------------------------------------------------------------ gold mapping
def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def evidence_in(quote, text):
    q, t = _norm(quote), _norm(text)
    if q in t:
        return True
    m = SequenceMatcher(None, q, t).find_longest_match(0, len(q), 0, len(t))
    return m.size >= 0.6 * len(q)     # an evidence quote cut by a chunk boundary still counts


def gold_for_config(item, chunks_by_doc, size, overlap):
    """Gold chunk IDs in this chunking. Default chunking -> the hand-checked IDs.
    Other chunkings -> chunks of the same document that contain a gold evidence quote."""
    if (size, overlap) == (256, 32) or not item["gold_evidence"]:
        return set(item["gold_chunk_ids"])
    docs = {g.split("_")[0] for g in item["gold_chunk_ids"]}
    return {c["chunk_id"] for d in docs for c in chunks_by_doc.get(d, [])
            if any(evidence_in(e, c["text"]) for e in item["gold_evidence"])}


# ------------------------------------------------------------------ metrics
def retrieval_metrics(ranked_ids, gold):
    out = {}
    for k in (1, 3, 5):
        out[f"recall@{k}"] = len(set(ranked_ids[:k]) & gold) / len(gold)
    rr = 0.0
    for r, cid in enumerate(ranked_ids, start=1):
        if cid in gold:
            rr = 1.0 / r
            break
    out["mrr"] = rr
    return out


def content_words(s):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 2}


def mentions(exception, text):
    """An exception counts as mentioned if >= 50 % of its content words appear in the answer."""
    ew = content_words(exception)
    return not ew or len(ew & content_words(text)) / len(ew) >= 0.5


def rouge_l(pred, gold):
    from rouge_score import rouge_scorer
    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True).score(gold, pred)["rougeL"].fmeasure


def bertscore(preds, golds):
    from bert_score import score
    _, _, f1 = score(preds, golds, lang="en", rescale_with_baseline=True, verbose=False)
    return f1.tolist()


JUDGE_PROMPT = """You check whether an answer is faithful to its sources.
SOURCES:
{sources}

ANSWER: {answer}
CONDITIONS LISTED: {conditions}

Is every claim in the answer and conditions supported by the sources? Reply with JSON:
{{"score": 1-5 (5 = fully supported, 1 = mostly unsupported), "unsupported": ["claims not supported"]}}"""


def judge_cached(pred, chunk_text, cache):
    """Judge with a per-run cache (eval/results/<run>/judge_cache.json), so a rate-limit stop is resumable.
    After the first API failure no further calls are made in this run; unscored answers stay None."""
    key = pred["id"]
    hit = cache["scores"].get(key)
    if hit is not None and hit["model"] == cache["model"]:
        return hit["score"]
    if cache["failed"]:
        return None
    try:
        score = judge(pred, chunk_text)
    except Exception as e:                                   # quota / outage: keep what we have
        print(f"judge stopped at {key}: {str(e)[:160]}")
        cache["failed"] = True
        return None
    cache["scores"][key] = {"model": cache["model"], "score": score}
    cache["path"].write_text(json.dumps(cache["scores"], indent=1))
    return score


def judge(pred, chunk_text):
    from llm_api import complete, parse_json
    src = "\n\n".join(f"[{c}] {chunk_text[c]}" for c in pred["output"]["citations"] if c in chunk_text)
    if not src:
        return None
    r = parse_json(complete(JUDGE_PROMPT.format(sources=src, answer=pred["output"]["answer"],
                                                conditions=pred["output"]["conditions"]),
                            temperature=0.0, json_mode=True))
    return float(r["score"])


# ------------------------------------------------------------------ main
def predict(items, args):
    from pipeline import RAG
    rag = RAG(mode=args.mode, k=args.k, embedder=args.embedder, size=args.size, overlap=args.overlap,
              threshold=args.threshold, adapter=args.adapter, load_llm=not args.retrieval_only)
    preds = []
    for i, q in enumerate(items, start=1):
        if args.retrieval_only:
            hits = rag.retriever.search(q["question"], 10)
            best = rag.retriever.best_dense(q["question"])
            from guardrails import refuse_reason
            stop = refuse_reason(q["question"]) or ("low_similarity" if best < rag.threshold else None)
            preds.append({"id": q["id"], "ranked": [h["chunk_id"] for h in hits], "best_score": best,
                          "pre_llm_stop": stop})
            continue
        res = rag.answer(q["question"])
        full = rag.retriever.search(q["question"], 10)            # ranking for Recall@k / MRR
        preds.append({"id": q["id"], "ranked": [h["chunk_id"] for h in full], **res})
        o = res["output"]
        print(f"[{i:2d}/{len(items)}] {q['id']} gold={q['gold_eligibility']:22s} pred={o['eligibility']:22s} "
              f"cites={o['citations']} {res['trace']['latency_s']}s", flush=True)
    return preds


def score(items, preds, args):
    size, overlap = args.size or 256, args.overlap or 32
    chunks = load_chunks(size, overlap)
    chunk_text = {c["chunk_id"]: c["text"] for c in chunks}
    cache = None
    if args.judge:
        import llm_api
        path = RESULTS / args.run / "judge_cache.json"
        cache = {"model": llm_api.GEMINI_MODEL if llm_api.provider() == "gemini" else llm_api.CLAUDE_MODEL,
                 "scores": json.loads(path.read_text()) if path.exists() else {}, "failed": False, "path": path}
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)
    drift = [q["id"] for q in items if q["gold_chunk_ids"] and (size, overlap) == (256, 32) and not all(
        any(evidence_in(e, chunk_text.get(c, "")) for c in q["gold_chunk_ids"]) for e in q["gold_evidence"])]
    if drift:
        print(f"WARNING: gold evidence no longer inside the gold chunks for {drift} - the chunking changed after "
              "the benchmark was made. Re-check these items (eval/review_benchmark.py).")
    pmap = {p["id"]: p for p in preds}
    rows = []
    for q in items:
        p = pmap[q["id"]]
        answerable = q["category"] in ("normal", "edge")
        gold = gold_for_config(q, by_doc, size, overlap) if answerable else set()
        row = {"id": q["id"], "category": q["category"], "question": q["question"],
               "gold_eligibility": q["gold_eligibility"], "gold_chunks": " ".join(sorted(gold)),
               "top5": " ".join(p["ranked"][:5]), "best_score": round(p.get("best_score") or
                                                                       (p.get("trace", {}).get("best_score") or 0), 4)}
        if answerable and gold:
            row.update(retrieval_metrics(p["ranked"], gold))
        if "pre_llm_stop" in p:                     # guardrails before the LLM (refusal + threshold)
            row["pre_llm_stop"] = p["pre_llm_stop"]
            row["pre_llm_stopped"] = p["pre_llm_stop"] is not None
        if "output" in p:
            o, t = p["output"], p["trace"]
            row.update(pred_eligibility=o["eligibility"], citations=" ".join(o["citations"]),
                       answer=o["answer"], conditions=" | ".join(o["conditions"]), fallback=t["fallback"],
                       flags=" ".join(t["flags"]), latency_s=t["latency_s"])
            llm_ran = t["raw"] is not None
            row["json_first_try"] = (not any(f.startswith("invalid_json") for f in t["flags"])) if llm_ran else None
            row["json_final"] = (t["fallback"] != "invalid_json") if llm_ran else None
            if answerable:
                row["elig_correct"] = o["eligibility"] == q["gold_eligibility"]
                row["false_fallback"] = o["eligibility"] == "Insufficient evidence"
                cited = set(o["citations"])
                if cited:
                    row["cite_precision"] = len(cited & gold) / len(cited)
                row["cite_recall"] = len(cited & gold) / len(gold) if gold else None
                exc = q["must_mention_exceptions"]
                if exc:
                    text = o["answer"] + " " + " ".join(o["conditions"])
                    row["missed_exceptions"] = sum(not mentions(e, text) for e in exc) / len(exc)
                row["rougeL"] = rouge_l(o["answer"], q["gold_answer"])
            else:
                row["fallback_correct"] = o["eligibility"] == "Insufficient evidence"
            if args.judge and answerable and o["citations"]:
                row["judge_faithfulness"] = judge_cached(p, chunk_text, cache)
        rows.append(row)
    if args.judge:
        n_cited = sum(1 for r in rows if "judge_faithfulness" in r)
        n_done = sum(1 for r in rows if r.get("judge_faithfulness") is not None)
        print(f"judge: {n_done}/{n_cited} answers scored by {cache['model']}"
              + ("" if n_done == n_cited else " - rerun the same command later to fill in the rest"))
    df = pd.DataFrame(rows)

    if "answer" in df and not args.no_bertscore:
        mask = df.category.isin(["normal", "edge"])
        golds = {q["id"]: q["gold_answer"] for q in items}
        df.loc[mask, "bertscore_f1"] = bertscore(df.loc[mask, "answer"].tolist(),
                                                 [golds[i] for i in df.loc[mask, "id"]])

    def mean(col, mask=None):
        if col not in df:
            return None
        s = df[col] if mask is None else df.loc[mask, col]
        s = s.dropna().astype(float)
        return round(float(s.mean()), 4) if len(s) else None

    ans_mask = df.category.isin(["normal", "edge"])
    summary = {"run": args.run, "mode": args.mode, "k": args.k, "embedder": args.embedder,
               "chunk_size": size, "overlap": overlap, "adapter": args.adapter, "n_questions": len(df),
               "recall@1": mean("recall@1"), "recall@3": mean("recall@3"), "recall@5": mean("recall@5"),
               "mrr": mean("mrr")}
    if "pre_llm_stopped" in df:
        summary["pre_llm_stop_negatives"] = mean("pre_llm_stopped", ~ans_mask)
        summary["pre_llm_stop_answerable"] = mean("pre_llm_stopped", ans_mask)
    if "pred_eligibility" in df:
        summary.update({
            "json_compliance_first_try": mean("json_first_try"), "json_compliance_final": mean("json_final"),
            "eligibility_accuracy": mean("elig_correct"), "citation_precision": mean("cite_precision"),
            "citation_recall": mean("cite_recall"), "missed_exception_rate": mean("missed_exceptions"),
            "fallback_accuracy": mean("fallback_correct"), "false_fallback_rate": mean("false_fallback", ans_mask),
            "rougeL": mean("rougeL"), "bertscore_f1": mean("bertscore_f1"),
            "judge_faithfulness": mean("judge_faithfulness"), "mean_latency_s": mean("latency_s")})
    return df, summary


def plot_confusion(df, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Yes", "No", "Conditional", "Insufficient evidence"]
    cm = pd.crosstab(df.gold_eligibility, df.pred_eligibility).reindex(index=labels, columns=labels, fill_value=0)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm.values, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, int(cm.values[i, j]), ha="center", va="center",
                    color="white" if cm.values[i, j] > cm.values.max() / 2 else "black")
    short = ["Yes", "No", "Cond.", "Insuff."]
    ax.set_xticks(range(4), short)
    ax.set_yticks(range(4), short)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(f"Eligibility - {title}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="name of this run, e.g. base_hybrid_k5")
    ap.add_argument("--mode", default=None, choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--embedder", default=None, choices=["bge", "minilm"])
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--overlap", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--rescore", action="store_true", help="reuse saved predictions")
    ap.add_argument("--judge", action="store_true", help="LLM-as-a-judge faithfulness (API key)")
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--verified-only", action="store_true", help="only items with verified=true")
    ap.add_argument("--bench", default=str(BENCH))
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load((ROOT / "phase2_rag" / "configs" / "rag.yaml").read_text())
    saved = RESULTS / args.run / "summary.json"
    if args.rescore and saved.exists():            # keep the settings the predictions were made with
        old = json.loads(saved.read_text())
        for a, key in [("mode", "mode"), ("k", "k"), ("embedder", "embedder"), ("size", "chunk_size"),
                       ("overlap", "overlap"), ("adapter", "adapter")]:
            if getattr(args, a) is None:
                setattr(args, a, old.get(key))
    args.mode = args.mode or cfg["mode"]
    args.k = args.k or cfg["top_k"]
    args.embedder = args.embedder or cfg["embedder"]
    args.size = args.size or cfg["chunk_size"]
    args.overlap = args.overlap or cfg["overlap"]

    items = load_bench(Path(args.bench), args.verified_only)
    out = RESULTS / args.run
    out.mkdir(parents=True, exist_ok=True)
    if args.rescore:
        preds = [json.loads(l) for l in open(out / "predictions.jsonl")]
        tr = next((p["trace"] for p in preds if "trace" in p), None)
        if tr:                                       # the trace records how the predictions were made
            args.mode, args.k = tr["mode"], tr["k"]
    else:
        preds = predict(items, args)
        with open(out / "predictions.jsonl", "w") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    df, summary = score(items, preds, args)
    prev = out / "per_question.csv"
    if args.rescore and args.no_bertscore and prev.exists():       # keep BERTScore from an earlier run
        old_df = pd.read_csv(prev)
        if "bertscore_f1" in old_df:
            df = df.drop(columns=["bertscore_f1"], errors="ignore").merge(
                old_df[["id", "bertscore_f1"]], on="id", how="left")
            s_ = df["bertscore_f1"].dropna()
            summary["bertscore_f1"] = round(float(s_.mean()), 4) if len(s_) else None
    if args.rescore and not args.judge and prev.exists():          # keep judge scores from an earlier run
        old_df = pd.read_csv(prev)
        if "judge_faithfulness" in old_df:
            df = df.drop(columns=["judge_faithfulness"], errors="ignore").merge(
                old_df[["id", "judge_faithfulness"]], on="id", how="left")
            s_ = df["judge_faithfulness"].dropna()
            summary["judge_faithfulness"] = round(float(s_.mean()), 4) if len(s_) else None
    if args.rescore and saved.exists():            # keep claim-check metrics added by verify_claims.py
        for key, val in json.loads(saved.read_text()).items():
            if key.startswith(("claim_", "n_claims", "n_answers_checked", "answers_fully")):
                summary.setdefault(key, val)
    if args.judge:
        import llm_api
        summary["judge_model"] = llm_api.GEMINI_MODEL if llm_api.provider() == "gemini" else llm_api.CLAUDE_MODEL
        summary["judge_n"] = int(df["judge_faithfulness"].notna().sum()) if "judge_faithfulness" in df else 0
    elif args.rescore and saved.exists():
        summary["judge_model"] = json.loads(saved.read_text()).get("judge_model")
        summary["judge_n"] = json.loads(saved.read_text()).get("judge_n")
    df.to_csv(out / "per_question.csv", index=False)
    if "pred_eligibility" in df:
        plot_confusion(df, out / "eligibility_confusion.png", args.run)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    table = RESULTS / "summary.csv"
    old = pd.read_csv(table) if table.exists() else pd.DataFrame()
    if len(old) and "run" in old:
        old = old[old.run != args.run]
    pd.concat([old, pd.DataFrame([summary])], ignore_index=True).to_csv(table, index=False)
    print(json.dumps(summary, indent=2))
    print(f"-> {out.relative_to(ROOT)}/  and  {table.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
