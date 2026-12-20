"""Numbers the report quotes that are computed from several result files (written to report/derived_numbers.json).

    python report/derive_numbers.py
"""
import csv
import json
from math import comb
from pathlib import Path

from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "eval" / "results"
ANSWERABLE = ("normal", "edge")


def per_q(run):
    return {r["id"]: r for r in csv.DictReader(open(RES / run / "per_question.csv"))}


def outcome(r):
    return (r["elig_correct"] == "True") if r["category"] in ANSWERABLE else (r["fallback_correct"] == "True")


def mcnemar(f, b):
    n, k = f + b, min(f, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    out = {}
    B, L = per_q("base_hybrid_k5"), per_q("lora_hybrid_k5")
    # eligibility flips on answerable questions, and outcome flips on all 50
    ef = [i for i in B if B[i]["category"] in ANSWERABLE and B[i]["elig_correct"] != L[i]["elig_correct"]]
    out["elig_flips_fixed"] = [i for i in ef if L[i]["elig_correct"] == "True"]
    out["elig_flips_broken"] = [i for i in ef if B[i]["elig_correct"] == "True"]
    of = [i for i in B if outcome(B[i]) != outcome(L[i])]
    fixed = [i for i in of if outcome(L[i])]
    out["outcome_flips_fixed"], out["outcome_flips_broken"] = fixed, [i for i in of if i not in fixed]
    out["outcome_mcnemar_p"] = round(mcnemar(len(fixed), len(of) - len(fixed)), 3)
    # claim-check flag rates (an answer is flagged if any claim is not 'supported')
    for key, run, P in (("base", "base_hybrid_k5", B), ("lora", "lora_hybrid_k5", L)):
        C = {(c := json.loads(l))["id"]: c["claims"] for l in open(RES / run / "claims.jsonl")}
        w = [i for i in C if C[i] and not outcome(P[i])]
        c = [i for i in C if C[i] and outcome(P[i])]
        out[f"{key}_flagged_wrong"] = f"{sum(any(x['label'] != 'supported' for x in C[i]) for i in w)}/{len(w)}"
        out[f"{key}_flagged_correct"] = f"{sum(any(x['label'] != 'supported' for x in C[i]) for i in c)}/{len(c)}"
    # judge: paired Wilcoxon
    jb = json.loads((RES / "base_hybrid_k5" / "judge_cache.json").read_text())
    jl = json.loads((RES / "lora_hybrid_k5" / "judge_cache.json").read_text())
    ids = sorted(set(jb) & set(jl))
    x, y = [jb[i]["score"] for i in ids], [jl[i]["score"] for i in ids]
    out["judge_model"] = jb[ids[0]]["model"]
    out["judge_n"] = len(ids)
    out["judge_base_mean"], out["judge_lora_mean"] = round(sum(x) / len(x), 3), round(sum(y) / len(y), 3)
    out["judge_lora_higher"] = sum(b < a for a, b in zip(y, x))
    out["judge_lora_lower"] = sum(b > a for a, b in zip(y, x))
    out["judge_wilcoxon_p"] = round(float(wilcoxon(x, y).pvalue), 3)
    # val split flips
    v = json.loads((RES / "val_split_eval.json").read_text())
    vb = {p["id"]: p["pred"] == p["gold"] for p in v["runs"]["base"]["predictions"]}
    vl = {p["id"]: p["pred"] == p["gold"] for p in v["runs"]["lora"]["predictions"]}
    out["val_fixed"], out["val_broken"] = sum(vl[i] and not vb[i] for i in vb), sum(vb[i] and not vl[i] for i in vb)
    out["val_mcnemar_p"] = round(mcnemar(out["val_fixed"], out["val_broken"]), 4)
    # Phase 1 intent dataset size = sum of the class totals in docs/label_mapping.md
    import re
    lm = (ROOT / "docs" / "label_mapping.md").read_text()
    out["intent_total"] = sum(int(m) for m in re.findall(r"^\| (?:Refund|Privacy|Warranty|Liability|Other) \| (\d+) \|", lm, re.M))
    (ROOT / "report" / "derived_numbers.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
