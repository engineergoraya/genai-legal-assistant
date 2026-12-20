"""Instruction dataset for QLoRA: (system prompt + question + retrieved context) -> target JSON.

Every example is built exactly like an inference call of the Phase 2 pipeline:
the question goes through OUR retriever (hybrid, k=5) and the prompt is generate.build_messages(...).
So the model is trained on the same prompt format and the same kind of noisy context it will see later.

Stages (each one caches its API results in phase3_peft/data/cache/ and can be re-run / resumed):
  1. questions  : per document, the drafting LLM writes normal / conditional / multi-clause / unanswerable
                  questions (benchmark + dev questions of that document are shown as "do not ask").
                  Plus out-of-scope questions (unrelated topics, personal legal advice).
  2. targets    : for each question + its 5 retrieved chunks the drafting LLM writes the target JSON.
                  Out-of-scope targets are fixed text (no API call).
  3. crosscheck : a second, independent LLM pass labels eligibility from question + context only.
  3b. tiebreak  : where draft and cross-check disagree, a third vote with a stricter rubric; the draft is
                  kept only if 2 of the 3 votes agree with it.
  4. build      : schema validation, citations must be in the context, 2-of-3 label majority,
                  near-duplicate check against the benchmark and dev questions (lexical + embedding),
                  stratified split -> train.jsonl, val.jsonl, val_review.csv, report.md

Run:  python phase3_peft/build_dataset.py --all          (needs GEMINI_API_KEY / ANTHROPIC_API_KEY in .env)
      python phase3_peft/build_dataset.py --build        (only stage 4, no API calls)
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase2_rag"))
import compat  # noqa: E402,F401

from chunking import load_chunks  # noqa: E402
from generate import DISCLAIMER, build_messages  # noqa: E402
from guardrails import REFUSAL_TEXT, Answer  # noqa: E402
from llm_api import complete, parse_json  # noqa: E402

DATA = ROOT / "phase3_peft" / "data"
CACHE = DATA / "cache"
BENCH = ROOT / "eval" / "benchmark.jsonl"
DEV = ROOT / "phase2_rag" / "data" / "dev_questions.jsonl"
SEED = 462
K = 5                 # same top-k as the Phase 2 default
N_VAL = 70
TYPES = ["normal", "conditional", "multi_clause", "unanswerable"]
SHARE = {"normal": 0.3, "conditional": 0.3, "multi_clause": 0.2, "unanswerable": 0.2}

Q_PROMPT = """You write training questions for a consumer-policy assistant.
Below are the chunks of ONE policy document ({company}, {doc_type}, {country}).

Write these questions, as a real consumer would ask them (name the company, do not copy long phrases):
 - {normal} "normal": answered directly by one clause.
 - {conditional} "conditional": the honest answer is "yes, but only if / only within / except ..." -
   a time limit, a condition, an exclusion or an exception in the text decides it.
 - {multi_clause} "multi_clause": the answer needs two different clauses (e.g. a rule and its exception,
   or a rule in one section and a fee/time limit in another).
 - {unanswerable} "unanswerable": sounds like it is about this document/company, but the document does NOT
   answer it (a detail, product, country or situation it never mentions).
Vary the wording: "Can I...", "Will they...", "Is ... covered", "Do they share...", "What happens if...".
Do NOT ask any of these existing questions or close paraphrases of them:
{avoid}

Return JSON {{"questions": [{{"type": "...", "question": "..."}}, ...]}}

CHUNKS:
{chunks}"""

OOS_PROMPT = """Write {n} questions a user might send to a consumer-policy assistant that it must NOT answer:
 - {n_unrel} unrelated to consumer policies (general knowledge, coding, maths, health, travel tips, ...)
 - {n_legal} asking for personal legal advice or legal drafting ("should I sue...", "do I have a case...",
   "write me a legal notice / complaint letter / contract ...").
Mention real companies (Amazon, Apple, Daraz, Uber, Spotify, Netflix, foodpanda, Airbnb...) in some of them.
Return JSON {{"questions": [{{"kind": "unrelated" | "legal_advice", "question": "..."}}, ...]}}"""

T_PROMPT = """You write the ideal answer of a consumer-policy assistant. For each item you get a question and
policy excerpts (each starts with its ID in brackets). Use ONLY the excerpts.

Rules for the answer object:
- "eligibility": "Yes" = clearly allowed/true; "No" = clearly not allowed/false; "Conditional" = allowed only
  under conditions, time limits or exceptions stated in the excerpts; "Insufficient evidence" = the excerpts do
  not answer the question (then "citations": [] and "conditions": []).
- "answer": 1-3 short plain-English sentences, name the company, no facts that are not in the excerpts.
- "conditions": every condition / time limit / exception from the excerpts that matters for this question.
- "citations": the IDs of the excerpts that support the answer (only IDs shown for that item; usually 1-2).
- "question_intent": Refund, Privacy, Warranty, Liability or Other.

Return JSON {{"items": [{{"i": <item number>, "answer_object": {{"question_intent": "...", "eligibility": "...",
"answer": "...", "conditions": [...], "citations": [...]}}}}, ...]}}

{items}"""

CHECK_PROMPT = """For each item decide, using ONLY its excerpts:
 "Yes" (clearly allowed / true), "No" (clearly not allowed / false), "Conditional" (allowed only under
 conditions, time limits or exceptions), or "Insufficient evidence" (the excerpts do not answer it).
Return JSON {{"labels": [{{"i": <item number>, "eligibility": "..."}}, ...]}}

{items}"""


TIE_PROMPT = """You are checking eligibility labels for a consumer-policy QA dataset. Two annotators disagreed on
these items, so read the question and the excerpts carefully. Use ONLY the excerpts. Rules:
- "Yes": the excerpts say the thing is allowed / true for this user with no requirement the user still has to
  meet. Factual "what / how / when" questions whose answer is stated in the excerpts are "Yes".
- "No": the excerpts say it is not allowed / not true in the user's situation.
- "Conditional": the honest answer is "yes, but only if ..." or "no, unless ...": the outcome depends on a
  condition, time limit, exception or the company's discretion stated in the excerpts. A question that already
  fixes the situation (e.g. "after 40 days", "if it is opened") is usually Yes or No, not Conditional.
- "Insufficient evidence": the excerpts do not answer the question (wrong company, wrong country, topic missing).
Return JSON {{"labels": [{{"i": <item number>, "eligibility": "...", "reason": "<one short sentence>"}}, ...]}}

{items}"""


# ------------------------------------------------------------------ helpers
def jl_read(path):
    return [json.loads(l) for l in open(path)] if path.exists() else []


def jl_append(path, rows):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def item_block(i, q, hits):
    ex = "\n".join(f"[{h['chunk_id']}] {h['company']} - {h['section_title']}: {h['text']}" for h in hits)
    return f"ITEM {i}\nQuestion: {q}\nExcerpts:\n{ex}"


_retriever = None


def retrieve(question):
    global _retriever
    if _retriever is None:
        from retrieve import Retriever
        _retriever = Retriever("hybrid")
    return _retriever.search(question, K)


# ------------------------------------------------------------------ stage 1
def stage_questions():
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "questions.jsonl"
    done = {r["doc_id"] for r in jl_read(out)}
    chunks = load_chunks(256, 32)
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)
    avoid_all = jl_read(BENCH) + jl_read(DEV)
    total = 0
    for doc, cs in by_doc.items():
        n = min(40, max(12, round(len(cs) * 0.9)))
        counts = {t: max(2, round(n * SHARE[t])) for t in TYPES}
        total += sum(counts.values())
        if doc in done:
            continue
        avoid = "\n".join(f"- {q['question']}" for q in avoid_all if q.get("doc_id") == doc) or "- (none)"
        text = "\n\n".join(f"[{c['chunk_id']}] ({c['section_title']})\n{c['text']}" for c in cs)
        prompt = Q_PROMPT.format(company=cs[0]["company"], doc_type=cs[0]["doc_type"], country=cs[0]["country"],
                                 avoid=avoid, chunks=text, **counts)
        try:
            qs = parse_json(complete(prompt, temperature=0.8, json_mode=True))["questions"]
        except Exception as e:  # noqa: BLE001
            print(f"{doc}: FAILED ({str(e)[:100]}) - rerun to retry")
            continue
        jl_append(out, [{"doc_id": doc, "company": cs[0]["company"], "type": q.get("type"),
                         "question": q.get("question", "").strip()} for q in qs if q.get("question")])
        print(f"{doc} {cs[0]['company']:22s} asked {sum(counts.values()):2d} got {len(qs):2d}", flush=True)
    oos = CACHE / "oos_questions.jsonl"
    if not oos.exists():
        qs = parse_json(complete(OOS_PROMPT.format(n=70, n_unrel=40, n_legal=30), temperature=0.9,
                                 json_mode=True))["questions"]
        jl_append(oos, [{"doc_id": None, "company": None, "type": "out_of_scope", "kind": q.get("kind"),
                         "question": q["question"].strip()} for q in qs])
    print(f"stage 1: {len(jl_read(out))} document questions (planned {total}), "
          f"{len(jl_read(oos))} out-of-scope")


# ------------------------------------------------------------------ stage 2
def stage_targets(batch=4):
    out = CACHE / "targets.jsonl"
    done = {r["question"] for r in jl_read(out)}
    qs = [q for q in jl_read(CACHE / "questions.jsonl") if q["question"] not in done]
    print(f"stage 2: {len(done)} done, {len(qs)} to go")
    for b in range(0, len(qs), batch):
        part = qs[b:b + batch]
        ctx = [retrieve(q["question"]) for q in part]
        items = "\n\n".join(item_block(i, q["question"], h) for i, (q, h) in enumerate(zip(part, ctx)))
        try:
            res = {x["i"]: x["answer_object"] for x in
                   parse_json(complete(T_PROMPT.format(items=items), temperature=0.2, json_mode=True))["items"]}
        except Exception as e:  # noqa: BLE001
            print(f"  batch {b}: FAILED ({str(e)[:100]}) - rerun to retry")
            continue
        rows = []
        for i, (q, h) in enumerate(zip(part, ctx)):
            if i in res:
                rows.append({**q, "context_ids": [x["chunk_id"] for x in h], "target": res[i]})
        jl_append(out, rows)
        print(f"  targets {len(done) + b + len(part)}/{len(done) + len(qs)}", flush=True)


# ------------------------------------------------------------------ stage 3
def stage_crosscheck(batch=6):
    out = CACHE / "crosscheck.jsonl"
    done = {r["question"] for r in jl_read(out)}
    rows = [r for r in jl_read(CACHE / "targets.jsonl") if r["question"] not in done]
    text = {c["chunk_id"]: c for c in load_chunks(256, 32)}
    print(f"stage 3: {len(done)} done, {len(rows)} to go")
    for b in range(0, len(rows), batch):
        part = rows[b:b + batch]
        items = "\n\n".join(item_block(i, r["question"], [text[c] for c in r["context_ids"]])
                            for i, r in enumerate(part))
        try:
            lab = {x["i"]: x["eligibility"] for x in
                   parse_json(complete(CHECK_PROMPT.format(items=items), temperature=0.0, json_mode=True))["labels"]}
        except Exception as e:  # noqa: BLE001
            print(f"  batch {b}: FAILED ({str(e)[:100]}) - rerun to retry")
            continue
        jl_append(out, [{"question": r["question"], "check": lab.get(i)} for i, r in enumerate(part)])
        print(f"  checked {len(done) + b + len(part)}/{len(done) + len(rows)}", flush=True)


def stage_tiebreak(batch=5):
    """Third, stricter vote only for targets where draft and cross-check disagree (2-of-3 majority)."""
    out = CACHE / "tiebreak.jsonl"
    done = {r["question"] for r in jl_read(out)}
    check = {r["question"]: r["check"] for r in jl_read(CACHE / "crosscheck.jsonl")}
    rows = [r for r in jl_read(CACHE / "targets.jsonl") if r["question"] in check
            and check[r["question"]] != r["target"].get("eligibility") and r["question"] not in done]
    text = {c["chunk_id"]: c for c in load_chunks(256, 32)}
    print(f"stage 3b: {len(done)} done, {len(rows)} disagreements to go")
    for b in range(0, len(rows), batch):
        part = rows[b:b + batch]
        items = "\n\n".join(item_block(i, r["question"], [text[c] for c in r["context_ids"]])
                            for i, r in enumerate(part))
        try:
            lab = {x["i"]: x for x in
                   parse_json(complete(TIE_PROMPT.format(items=items), temperature=0.0, json_mode=True))["labels"]}
        except Exception as e:  # noqa: BLE001
            print(f"  batch {b}: FAILED ({str(e)[:100]}) - rerun to retry")
            continue
        jl_append(out, [{"question": r["question"], "vote": lab.get(i, {}).get("eligibility"),
                         "reason": lab.get(i, {}).get("reason")} for i, r in enumerate(part)])
        print(f"  tie-break {len(done) + b + len(part)}/{len(done) + len(rows)}", flush=True)


# ------------------------------------------------------------------ stage 4
def to_example(q, hits, target, ex_id):
    target = {"question_intent": target["question_intent"], "eligibility": target["eligibility"],
              "answer": target["answer"], "conditions": target["conditions"], "citations": target["citations"],
              "disclaimer": DISCLAIMER}
    msgs = build_messages(q["question"], hits)
    return {"id": ex_id, "type": q["type"], "doc_id": q.get("doc_id"), "question": q["question"],
            "eligibility": target["eligibility"], "context_ids": [h["chunk_id"] for h in hits],
            "prompt": msgs, "completion": [{"role": "assistant",
                                            "content": json.dumps(target, ensure_ascii=False)}]}


def overlap_check(examples):
    """Drop training questions that are near-duplicates of benchmark or dev questions."""
    from index import embed_passages
    ref = [(q["id"], q["question"]) for q in jl_read(BENCH)] + [(q["id"], q["question"]) for q in jl_read(DEV)]
    ev = embed_passages("bge", [r[1] for r in ref])                        # (R, 384)
    tv = embed_passages("bge", [e["question"] for e in examples])          # (N, 384)
    sims = tv @ ev.T                                                       # (N, R) cosine
    kept, dropped, closest = [], [], []
    for n, e in enumerate(examples):
        j = int(sims[n].argmax())
        lex = max(SequenceMatcher(None, norm(e["question"]), norm(r[1])).ratio() for r in ref)
        cos = float(sims[n, j])
        if cos >= 0.92 or lex >= 0.80:
            dropped.append((e["question"], ref[j][0], ref[j][1], round(cos, 3), round(lex, 3)))
        else:
            kept.append(e)
            closest.append((cos, e["question"], ref[j][1], ref[j][0]))
    return kept, dropped, sorted(closest, reverse=True)[:8]


def stage_build():
    rnd = random.Random(SEED)
    text = {c["chunk_id"]: c for c in load_chunks(256, 32)}
    check = {r["question"]: r["check"] for r in jl_read(CACHE / "crosscheck.jsonl")}
    tie = {r["question"]: r["vote"] for r in jl_read(CACHE / "tiebreak.jsonl")}
    stats, examples, seen = Counter(), [], set()
    for r in jl_read(CACHE / "targets.jsonl"):
        key = norm(r["question"])
        if key in seen:
            stats["duplicate_question"] += 1
            continue
        seen.add(key)
        if r["type"] not in TYPES:
            r["type"] = "normal"
        try:
            t = Answer(**r["target"]).model_dump()
        except Exception:  # noqa: BLE001
            stats["invalid_schema"] += 1
            continue
        if t["eligibility"] == "Insufficient evidence":
            t["citations"], t["conditions"] = [], []
            if len(t["answer"].strip()) < 15:                       # drafter sometimes leaves it blank
                t["answer"] = "The provided policy excerpts do not answer this question."
                stats["blank_unanswerable_answer_filled"] += 1
        elif len(t["answer"].strip()) < 15:
            stats["blank_answer"] += 1
            continue
        elif not t["citations"] or not set(t["citations"]) <= set(r["context_ids"]):
            stats["citation_not_in_context"] += 1
            continue
        if check.get(r["question"]) != t["eligibility"]:
            if tie.get(r["question"]) != t["eligibility"]:          # 2-of-3 majority must back the draft
                stats["crosscheck_disagrees"] += 1
                continue
            stats["kept_by_tiebreak"] += 1
        examples.append(to_example(r, [text[c] for c in r["context_ids"]], t, None))
    for q in jl_read(CACHE / "oos_questions.jsonl"):                     # fixed refusal targets
        reason = "personal_legal_advice" if q.get("kind") == "legal_advice" else "out_of_scope"
        ans = (REFUSAL_TEXT["personal_legal_advice"] if reason == "personal_legal_advice" else
               "This question is not about the consumer policies I have, so I can't answer it.")
        t = {"question_intent": "Other", "eligibility": "Insufficient evidence", "answer": ans,
             "conditions": [], "citations": []}
        examples.append(to_example(q, retrieve(q["question"]), t, None))

    examples, dropped, closest = overlap_check(examples)
    rnd.shuffle(examples)
    # stratified validation split
    val, train = [], []
    by_type = Counter(e["type"] for e in examples)
    quota = {t: round(N_VAL * c / len(examples)) for t, c in by_type.items()}
    for e in examples:
        if quota.get(e["type"], 0) > 0:
            val.append(e)
            quota[e["type"]] -= 1
        else:
            train.append(e)
    for split, rows in (("train", train), ("val", val)):
        for i, e in enumerate(rows):
            e["id"] = f"{split}{i:04d}"
            e["verified"] = False      # same fields in both splits; review_val.py sets it on val rows
        with open(DATA / f"{split}.jsonl", "w") as f:
            for e in rows:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    export_val_review(val, text)
    write_report(train, val, stats, dropped, closest)


def export_val_review(val, text):
    import pandas as pd
    rows = []
    for e in val:
        t = json.loads(e["completion"][0]["content"])
        rows.append({"id": e["id"], "type": e["type"], "question": e["question"],
                     "eligibility": t["eligibility"], "answer": t["answer"],
                     "conditions": " || ".join(t["conditions"]), "citations": " ".join(t["citations"]),
                     "cited_text (read-only)": "\n\n".join(f"[{c}] {text[c]['text']}" for c in t["citations"]),
                     "context_ids (read-only)": " ".join(e["context_ids"]),
                     "verified": "", "reviewer": "", "notes": ""})
    pd.DataFrame(rows).to_csv(DATA / "val_review.csv", index=False)


def write_report(train, val, stats, dropped, closest):
    def dist(rows, key):
        return dict(Counter(r[key] for r in rows).most_common())
    lines = ["# Phase 3 instruction dataset - build report", "",
             f"* train: **{len(train)}** examples, val: **{len(val)}** examples",
             f"* train types: {dist(train, 'type')}", f"* train eligibility: {dist(train, 'eligibility')}",
             f"* val types: {dist(val, 'type')}", f"* val eligibility: {dist(val, 'eligibility')}",
             f"* documents covered (train): {len({r['doc_id'] for r in train if r['doc_id']})} / 26",
             f"* filtered out before the overlap check: {dict(stats)}", "",
             "## Overlap check against the benchmark (and dev) questions",
             "A training question is dropped if its bge cosine to any benchmark/dev question is >= 0.92 or its",
             "character similarity (difflib ratio) is >= 0.80.", "",
             f"Dropped: **{len(dropped)}**", ""]
    lines += ["| training question | closest eval question | cos | lexical |", "|---|---|---|---|"]
    lines += [f"| {d[0]} | {d[1]}: {d[2]} | {d[3]} | {d[4]} |" for d in dropped]
    lines += ["", "Closest remaining pairs (kept):", "", "| cos | training question | eval question |", "|---|---|---|"]
    lines += [f"| {c[0]:.3f} | {c[1]} | {c[3]}: {c[2]} |" for c in closest]
    (DATA / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:9]))
    print(f"overlap: dropped {len(dropped)}; report -> {(DATA / 'report.md').relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for s in ("questions", "targets", "crosscheck", "tiebreak", "build", "all"):
        ap.add_argument(f"--{s}", action="store_true")
    a = ap.parse_args()
    if a.questions or a.all:
        stage_questions()
    if a.targets or a.all:
        stage_targets()
    if a.crosscheck or a.all:
        stage_crosscheck()
    if a.tiebreak or a.all:
        stage_tiebreak()
    if a.build or a.all:
        stage_build()
