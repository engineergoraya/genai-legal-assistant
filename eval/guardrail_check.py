"""Re-checks guardrail 1 (personal-legal-advice refusal regex) on every question set in the repo.

    should refuse : the 30 drafted legal-advice questions (phase3_peft/data/cache/oos_questions.jsonl, kind=legal_advice)
                    + benchmark out-of-scope legal-advice items
    must answer   : every policy question (Phase 3 drafts incl. unanswerable, dev split, benchmark normal/edge/unanswerable,
                    benchmark drafts) - the regex must not refuse these

Writes eval/results/guardrail_check.json.   Run: python eval/guardrail_check.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase2_rag"))
from guardrails import refuse_reason  # noqa: E402


def jl(p):
    p = ROOT / p
    return [json.loads(l) for l in open(p)] if p.exists() else []


def main():
    oos = jl("phase3_peft/data/cache/oos_questions.jsonl")
    advice = [o["question"] for o in oos if o["kind"] == "legal_advice"]
    unrelated = [o["question"] for o in oos if o["kind"] != "legal_advice"]
    bench = jl("eval/benchmark.jsonl")
    policy = ([q["question"] for q in jl("phase3_peft/data/cache/questions.jsonl")]
              + [q["question"] for q in jl("phase2_rag/data/dev_questions.jsonl") if q.get("category") != "out_of_scope"]
              + [q["question"] for q in bench if q["category"] != "out_of_scope"])
    for f in sorted((ROOT / "eval" / "drafts").glob("*.jsonl")):
        policy += [q["question"] for q in jl(f.relative_to(ROOT)) if q.get("category") not in ("out_of_scope",)
                   and "question" in q]
    policy = sorted(set(policy))
    refused = lambda qs: [q for q in qs if refuse_reason(q)]  # noqa: E731
    res = {"legal_advice_questions": len(advice), "legal_advice_refused": len(refused(advice)),
           "legal_advice_missed": [q for q in advice if not refuse_reason(q)],
           "policy_questions": len(policy), "policy_wrongly_refused": len(refused(policy)),
           "policy_wrongly_refused_examples": refused(policy)[:10],
           "unrelated_questions": len(unrelated), "unrelated_refused_by_regex": len(refused(unrelated)),
           "note": "unrelated (non-legal) out-of-scope questions are handled by the similarity threshold, not the regex"}
    out = ROOT / "eval" / "results" / "guardrail_check.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=1))
    print("missed:", *res["legal_advice_missed"], sep="\n  ")


if __name__ == "__main__":
    main()
