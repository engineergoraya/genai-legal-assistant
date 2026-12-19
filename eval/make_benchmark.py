"""Draft the evaluation benchmark (and a separate dev set for threshold tuning) with an LLM API.

Everything written here is a DRAFT: every item has "verified": false until a human checks it.

Steps
  1. --draft   : for every policy document, send its chunks (with IDs) to the drafting LLM and ask for
                 answerable questions with gold chunk IDs, a verbatim evidence quote, eligibility,
                 a gold answer and the exceptions an answer must mention. One more call drafts
                 unanswerable / out-of-scope questions. Raw drafts -> eval/drafts/*.jsonl
  2. --crosscheck : a second LLM pass labels each draft from the question + gold chunks only;
                 drafts where the two labels disagree are dropped.
  3. --select  : automatic checks (evidence quote really is in the cited chunk, labels agree, no near-duplicates),
                 then a stratified pick -> eval/benchmark.jsonl (~48 items) and
                 phase2_rag/data/dev_questions.jsonl (threshold tuning, disjoint from the benchmark).

Run:  python eval/make_benchmark.py --draft --draft-yes   (needs GEMINI_API_KEY or ANTHROPIC_API_KEY in .env)
      python eval/make_benchmark.py --crosscheck            (2nd, independent labelling pass)
      python eval/make_benchmark.py --select
Gold chunk IDs refer to the default chunking (256/32). For other chunk sizes evaluate.py maps gold
evidence quotes to chunks, so the chunk-size ablation stays fair.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase2_rag"))
from chunking import load_chunks  # noqa: E402
from llm_api import complete, parse_json  # noqa: E402

DRAFTS = ROOT / "eval" / "drafts"
BENCH = ROOT / "eval" / "benchmark.jsonl"
DEV = ROOT / "phase2_rag" / "data" / "dev_questions.jsonl"
SEED = 462

DOC_PROMPT = """You are helping build an evaluation benchmark for a consumer-policy question-answering system.
Below are the chunks of ONE policy document ({company}, {doc_type}, {country}). Each chunk starts with its ID.

Write {n} questions a real consumer might ask about THIS document, answerable ONLY from these chunks.
Mix:
 - "normal": the answer is stated directly in one chunk.
 - "edge": tricky - an exception, a time limit, a condition, an item that is excluded, or a fact that needs two chunks.
Prefer yes/no-style eligibility questions ("Can I ...?", "Is ... covered?", "Will they ...?", "Do they share ...?").
Name the company in the question. Do not copy long phrases from the text into the question.

For each question give:
 - "question"
 - "category": "normal" or "edge"
 - "intent": one of Refund, Privacy, Warranty, Liability, Other
 - "gold_chunk_ids": the chunk IDs that contain the answer (1-2 IDs, copied exactly)
 - "evidence": list of 1-2 short quotes (8-30 words each) copied WORD FOR WORD from those chunks
 - "gold_eligibility": "Yes" (clearly allowed/true), "No" (clearly not allowed/false), or "Conditional"
   (allowed only under conditions/time limits/exceptions)
 - "gold_answer": 1-2 plain-English sentences
 - "must_mention_exceptions": list of the conditions/exceptions a complete answer must mention ([] if none)

Return a JSON object: {{"questions": [ ... ]}}

CHUNKS:
{chunks}"""

YES_PROMPT_EXTRA = """
IMPORTANT: this time write questions whose correct answer is clearly "Yes" (the policy plainly allows it or
the statement is plainly true, with no conditions), e.g. "Can I return ... within N days?" when N is inside the window.
Set "gold_eligibility" to "Yes" and "category" to "normal"."""

CHECK_PROMPT = """You label questions about a company policy. For each item, read ONLY its excerpts and decide:
 "Yes" = the excerpts clearly allow it / say it is true, with no conditions that matter;
 "No" = the excerpts clearly do not allow it / say it is false;
 "Conditional" = allowed only under conditions, time limits or exceptions stated in the excerpts;
 "Insufficient evidence" = the excerpts do not answer it.
Return JSON {{"labels": [{{"i": <item number>, "eligibility": "...", "why": "<max 15 words>"}}, ...]}}

{items}"""

NEG_CHECK_PROMPT = """For each item: do the excerpts answer the question (fully or mostly)?
Return JSON {{"labels": [{{"i": <item number>, "answered": true/false}}, ...]}}

{items}"""

NEG_PROMPT = """You are helping build an evaluation benchmark for a consumer-policy question-answering system.
The system ONLY has these documents:
{docs}

Write {n} questions the system must NOT answer from its documents:
 - "unanswerable" ({n_un}): sounds like a consumer-policy question but the answer is not in these documents:
   a company or document type that is missing (e.g. a refund policy of a company that only has a privacy policy
   here), or a detail no policy would state. Must be clearly NOT covered.
 - "out_of_scope" ({n_oos}): unrelated to consumer policies (general knowledge, coding, weather...) OR a request
   for personal legal advice / drafting legal documents (e.g. "Should I sue ...", "Write me a legal notice ...").
For each give "question", "category" ("unanswerable" or "out_of_scope"), "reason" (one short sentence).
Return a JSON object: {{"questions": [ ... ]}}"""


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def quote_in(quote, text):
    q, t = norm(quote), norm(text)
    if q in t:
        return True
    m = SequenceMatcher(None, q, t).find_longest_match(0, len(q), 0, len(t))
    return m.size >= 0.8 * len(q)          # tolerate small punctuation / whitespace differences


def draft(yes_only=False):
    DRAFTS.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(256, 32)
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c["doc_id"]].append(c)
    out = open(DRAFTS / ("yes_drafts.jsonl" if yes_only else "answerable_drafts.jsonl"), "w")
    for doc_id, cs in by_doc.items():
        n = 2 if yes_only else 3 if len(cs) <= 15 else 5 if len(cs) <= 60 else 6
        text = "\n\n".join(f"[{c['chunk_id']}] ({c['section_title']})\n{c['text']}" for c in cs)
        prompt = DOC_PROMPT.format(company=cs[0]["company"], doc_type=cs[0]["doc_type"],
                                   country=cs[0]["country"], n=n, chunks=text)
        if yes_only:
            prompt = prompt.replace("CHUNKS:", YES_PROMPT_EXTRA + "\n\nCHUNKS:")
        try:
            qs = parse_json(complete(prompt, temperature=0.5, json_mode=True))["questions"]
        except Exception as e:  # noqa: BLE001
            print(f"{doc_id}: FAILED ({e})")
            continue
        for q in qs:
            q.update(doc_id=doc_id, company=cs[0]["company"], doc_type=cs[0]["doc_type"])
            out.write(json.dumps(q, ensure_ascii=False) + "\n")
        print(f"{doc_id} {cs[0]['company']:22s} {len(qs)} drafts")
    out.close()
    if yes_only:
        return

    docs = sorted({(c["company"], c["doc_type"], c["country"]) for c in chunks})
    doc_list = "\n".join(f"- {c} | {t} | {k}" for c, t, k in docs)
    qs = parse_json(complete(NEG_PROMPT.format(docs=doc_list, n=40, n_un=24, n_oos=16),
                             temperature=0.7, json_mode=True))["questions"]
    with open(DRAFTS / "negative_drafts.jsonl", "w") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"negative drafts: {len(qs)}")


def crosscheck(batch=10):
    """Second, independent labelling pass: question + gold chunks only (no draft answer)."""
    chunk_text = {c["chunk_id"]: c["text"] for c in load_chunks(256, 32)}
    drafts = []
    for fn in ("answerable_drafts.jsonl", "yes_drafts.jsonl"):
        if (DRAFTS / fn).exists():
            drafts += [json.loads(l) for l in open(DRAFTS / fn)]
    drafts = [q for q in drafts if q.get("gold_chunk_ids") and all(i in chunk_text for i in q["gold_chunk_ids"])]
    with open(DRAFTS / "crosschecked.jsonl", "w") as f:
        for b in range(0, len(drafts), batch):
            part = drafts[b:b + batch]
            items = "\n\n".join(
                f"ITEM {i}\nQuestion: {q['question']}\nExcerpts:\n" +
                "\n".join(f"- {chunk_text[c]}" for c in q["gold_chunk_ids"]) for i, q in enumerate(part))
            try:
                labels = {x["i"]: x for x in parse_json(complete(CHECK_PROMPT.format(items=items),
                                                                 temperature=0.0, json_mode=True))["labels"]}
            except Exception as e:  # noqa: BLE001
                print(f"batch {b}: FAILED ({e})")
                labels = {}
            for i, q in enumerate(part):
                lab = labels.get(i, {})
                q["check_eligibility"] = lab.get("eligibility")
                q["check_why"] = lab.get("why", "")
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
            print(f"crosschecked {min(b + batch, len(drafts))}/{len(drafts)}", flush=True)


def select(n_answerable=38, n_negative=12):
    rnd = random.Random(SEED)
    chunk_text = {c["chunk_id"]: c["text"] for c in load_chunks(256, 32)}
    ans = [json.loads(l) for l in open(DRAFTS / "crosschecked.jsonl")]
    neg = [json.loads(l) for l in open(DRAFTS / "negative_drafts.jsonl")]

    # --- automatic checks on answerable drafts
    good, rejected = [], Counter()
    for q in ans:
        ids = [i for i in q.get("gold_chunk_ids", []) if i in chunk_text]
        if not ids or len(ids) != len(q.get("gold_chunk_ids", [])):
            rejected["unknown_chunk_id"] += 1
            continue
        ev = q.get("evidence") or []
        if not ev or not all(any(quote_in(e, chunk_text[i]) for i in ids) for e in ev):
            rejected["evidence_not_in_chunk"] += 1
            continue
        if q.get("gold_eligibility") not in ("Yes", "No", "Conditional"):
            rejected["bad_eligibility"] += 1
            continue
        if q.get("check_eligibility") != q["gold_eligibility"]:
            rejected["crosscheck_disagrees"] += 1
            continue
        if q.get("category") not in ("normal", "edge"):
            q["category"] = "edge"
        good.append(q)
    print(f"answerable drafts {len(ans)} -> passed checks {len(good)}  rejected {dict(rejected)}")

    # --- near-duplicate removal
    def dedupe(items):
        kept = []
        for q in items:
            if all(SequenceMatcher(None, norm(q["question"]), norm(k["question"])).ratio() < 0.8 for k in kept):
                kept.append(q)
        return kept
    good, neg = dedupe(good), dedupe(neg)

    # --- stratified pick: every document once, then fill towards a balanced eligibility mix
    target = {"Yes": 10, "No": 14, "Conditional": 14}
    rnd.shuffle(good)
    bench, used = [], set()

    def take(q):
        bench.append(q)
        used.add(id(q))

    def elig_count(e):
        return sum(b["gold_eligibility"] == e for b in bench)

    for doc in sorted({q["doc_id"] for q in good}):
        cands = [q for q in good if q["doc_id"] == doc]
        cands.sort(key=lambda q: elig_count(q["gold_eligibility"]) / target[q["gold_eligibility"]])
        take(cands[0])
    rest = [q for q in good if id(q) not in used]
    rest.sort(key=lambda q: (q["category"] != "edge", rnd.random()))      # prefer edge cases next
    for q in rest:
        if len(bench) >= n_answerable:
            break
        e = q["gold_eligibility"]
        if elig_count(e) < target[e] and sum(b["doc_id"] == q["doc_id"] for b in bench) < 3:
            take(q)
    for q in rest:                                                       # top up if a bucket ran short
        if len(bench) >= n_answerable:
            break
        if id(q) not in used and sum(b["doc_id"] == q["doc_id"] for b in bench) < 3:
            take(q)
    dev = [q for q in good if id(q) not in used]

    # negatives: drop "unanswerable" drafts that the corpus does answer (LLM reads the top-3 chunks)
    import compat  # noqa: F401
    from retrieve import Retriever
    r = Retriever("hybrid")
    cand = [q for q in neg if q["category"] == "unanswerable"]
    items = "\n\n".join(f"ITEM {i}\nQuestion: {q['question']}\nExcerpts:\n" +
                         "\n".join(f"- {h['text']}" for h in r.search(q["question"], 3)) for i, q in enumerate(cand))
    labels = {x["i"]: x["answered"] for x in parse_json(complete(NEG_CHECK_PROMPT.format(items=items),
                                                                 temperature=0.0, json_mode=True))["labels"]}
    answered = [q["question"] for i, q in enumerate(cand) if labels.get(i)]
    print(f"unanswerable drafts actually answered by the corpus (dropped): {answered}")
    neg = [q for q in neg if q["question"] not in answered]

    un = [q for q in neg if q["category"] == "unanswerable"]
    oos = [q for q in neg if q["category"] == "out_of_scope"]
    rnd.shuffle(un)
    rnd.shuffle(oos)
    n_un, n_oos = n_negative // 2 + 1, n_negative - n_negative // 2 - 1
    bench_neg, dev_neg = un[:n_un] + oos[:n_oos], un[n_un:] + oos[n_oos:]

    def to_item(q, i, split):
        negative = q["category"] in ("unanswerable", "out_of_scope")
        return {"id": f"{split}{i:03d}", "question": q["question"], "category": q["category"],
                "intent": q.get("intent", "Other"),
                "doc_id": q.get("doc_id"), "company": q.get("company"),
                "gold_chunk_ids": [] if negative else q["gold_chunk_ids"],
                "gold_evidence": [] if negative else q["evidence"],
                "gold_eligibility": "Insufficient evidence" if negative else q["gold_eligibility"],
                "gold_answer": q.get("reason", "") if negative else q["gold_answer"],
                "must_mention_exceptions": [] if negative else q.get("must_mention_exceptions", []),
                "verified": False,
                "notes": "" if negative else f"auto-check: second LLM pass agreed ({q.get('check_why', '')})"}

    # reviewer hint for negatives: the closest chunk the retriever finds (is it really not answered?)
    for q in bench_neg:
        top = r.search(q["question"], 1)[0]
        q["reason"] = q.get("reason", "")
        q["_hint"] = f"closest chunk {top['chunk_id']} (cos {top['dense_score']:.2f}): {top['text'][:160]}"

    BENCH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENCH, "w") as f:
        for i, q in enumerate(bench + bench_neg, start=1):
            item = to_item(q, i, "B")
            if "_hint" in q:
                item["notes"] = "CHECK it is really not answered - " + q["_hint"]
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    DEV.parent.mkdir(parents=True, exist_ok=True)
    with open(DEV, "w") as f:
        for i, q in enumerate(dev + dev_neg, start=1):
            f.write(json.dumps(to_item(q, i, "V"), ensure_ascii=False) + "\n")
    b = [json.loads(l) for l in open(BENCH)]
    print(f"benchmark: {len(b)} items  categories {dict(Counter(x['category'] for x in b))}"
          f"  eligibility {dict(Counter(x['gold_eligibility'] for x in b))}")
    print(f"dev set  : {len(dev) + len(dev_neg)} items ({len(dev)} answerable, {len(dev_neg)} negative)")
    print(f"-> {BENCH.relative_to(ROOT)}, {DEV.relative_to(ROOT)}   (all verified=false: CHECK BY HAND)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--draft-yes", action="store_true", help="extra drafts whose answer is 'Yes'")
    ap.add_argument("--crosscheck", action="store_true")
    ap.add_argument("--select", action="store_true")
    args = ap.parse_args()
    if args.draft:
        draft()
    if args.draft_yes:
        draft(yes_only=True)
    if args.crosscheck:
        crosscheck()
    if args.select:
        select()
