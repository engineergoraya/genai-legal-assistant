"""Claim-level citation verification with an NLI cross-encoder (bonus feature).

A citation check that only asks "was the cited ID retrieved?" passes answers that cite the right chunk but
say something the chunk does not say (eval/error_analysis.md, Cases 2 and 4). Here every claim is checked:

  answer JSON -> claims  (each sentence of `answer` + each item of `conditions`)
  for each claim, premises = every cited chunk (whole) + its sentence windows (1-2 sentences)
  NLI(premise, claim) -> P(entailment), P(contradiction), P(neutral)          cross-encoder/nli-deberta-v3-base
  claims are cleaned first: "No, according to the policy [D02_S2_C1], you cannot ..." -> "You cannot ..."
  label:  contradicted   (answer sentences only) a WHOLE cited chunk contradicts it: P(contra) >= 0.5 and
                         > that chunk's P(entail). Single sentences are not used for contradiction (too noisy).
          supported      otherwise, max P(entail) over all cited premises >= 0.5
          unsupported    otherwise
          + "supported by an uncited chunk" if a retrieved-but-not-cited chunk entails it (citation is wrong)

Run:  python phase2_rag/verify_claims.py --run base_hybrid_k5     # scores a finished evaluate.py run
      python phase2_rag/verify_claims.py --demo                   # the two error-analysis cases
"""
import argparse
import json
import re
from pathlib import Path

import compat  # noqa: F401
import torch

NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
ROOT = Path(__file__).resolve().parents[1]
THRESH = 0.5
# split after . ! ? ; and before list markers like "(a)" / "(iv)" (warranty exclusion lists are one long "sentence")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|(?<=;)\s+|\s+(?=\((?:[a-z]|[ivx]{1,4})\)\s)")


def sentences(text):
    return [s.strip() for s in _SENT.split(text.replace("\n", " ")) if len(s.split()) >= 3]


_REF = re.compile(r"\s*[\[(]D\d\d_S\d+_C\d+[\])]")                      # "[D21_S24_C1]" inside a sentence
_YESNO = re.compile(r"^(yes|no)\s*[,.:;-]\s*", re.I)                       # "No, you cannot ..." -> "you cannot ..."
_ACCORDING = re.compile(r"^(according to|as per|based on|under) [^,]{0,80}?(excerpt|policy|terms|tos)[^,]{0,40},\s*",
                        re.I)


def clean_claim(s):
    """Turn a reply sentence into a plain statement for NLI (drop yes/no, chunk IDs, 'According to the policy,')."""
    s = _REF.sub("", s)
    s = _YESNO.sub("", s)
    s = _ACCORDING.sub("", s)
    return s[:1].upper() + s[1:] if s else s


def claims_of(output):
    """-> list of (claim, kind). kind 'answer' = a sentence of the answer, 'condition' = an item of conditions.
    Refusals / Insufficient evidence have no claims to check."""
    if output.get("eligibility") == "Insufficient evidence" or not output.get("citations"):
        return []
    cl = [(clean_claim(s), "answer") for s in sentences(output.get("answer", ""))]
    cl += [(clean_claim(c.strip()), "condition") for c in output.get("conditions", []) if len(c.split()) >= 3]
    return [(c, k) for c, k in cl if len(c.split()) >= 3]


def premises_of(text):
    """Whole chunk + 1- and 2-sentence windows (short premises give sharper NLI scores)."""
    sents = sentences(text)
    wins = sents + [sents[i] + " " + sents[i + 1] for i in range(len(sents) - 1)]
    return [text] + wins


class ClaimVerifier:
    def __init__(self, model_name=NLI_MODEL):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        lab = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.i_ent, self.i_con = lab["entailment"], lab["contradiction"]

    @torch.no_grad()
    def nli(self, premises, claim, bs=16):
        """-> (P_entail, P_contra) arrays, one per premise."""
        ent, con = [], []
        for b in range(0, len(premises), bs):
            p = premises[b:b + bs]
            enc = self.tok(p, [claim] * len(p), truncation="only_first", max_length=512,
                           padding=True, return_tensors="pt")                 # (B, T)
            prob = self.model(**enc).logits.softmax(-1)                       # (B, 3)
            ent += prob[:, self.i_ent].tolist()
            con += prob[:, self.i_con].tolist()
        return ent, con

    def best(self, chunks, claim):
        """Best entailment / contradiction over all premises of the given chunks."""
        prem, owner = [], []
        for c in chunks:
            ps = premises_of(c["text"])
            prem += ps
            owner += [c["chunk_id"]] * len(ps)
        if not prem:
            return None
        ent, con = self.nli(prem, claim)
        ie = max(range(len(prem)), key=lambda i: ent[i])
        whole = [i for i in range(len(prem)) if prem[i] in {c["text"] for c in chunks}]   # whole-chunk premises
        wc = max(whole, key=lambda i: con[i])
        wins = [i for i in range(len(prem)) if i not in whole]
        iw = max(wins, key=lambda i: ent[i]) if wins else ie
        ev = iw if ent[iw] >= THRESH else ie          # show a sentence, not the whole chunk, when one suffices
        return {"entail": ent[ie], "entail_chunk": owner[ev], "evidence": prem[ev],
                "whole_contra": con[wc], "whole_entail": ent[wc], "whole_chunk": owner[wc]}

    def verify(self, output, retrieved):
        """output: answer JSON; retrieved: list of {chunk_id, text}. -> list of per-claim results."""
        cited_ids = set(output.get("citations", []))
        cited = [r for r in retrieved if r["chunk_id"] in cited_ids]
        uncited = [r for r in retrieved if r["chunk_id"] not in cited_ids]
        res = []
        for claim, kind in claims_of(output):
            b = self.best(cited, claim) or {"entail": 0.0, "contra": 0.0, "evidence": "", "entail_chunk": None,
                                            "whole_entail": 0.0, "whole_contra": 0.0, "whole_chunk": None}
            row = {"claim": claim, "kind": kind, "entail": round(b["entail"], 3), "contra": round(b["whole_contra"], 3),
                   "chunk": b["entail_chunk"], "evidence": b["evidence"] if b["entail"] >= THRESH else ""}
            # contradiction is judged on WHOLE chunks only: single sentences about another detail of the same
            # policy often look "contradictory" to NLI (tuned on the base run, see docs/explain_m4.md).
            # Conditions are noun phrases, not statements -> they can only be supported or not.
            if kind == "answer" and b["whole_contra"] >= THRESH and b["whole_contra"] > b["whole_entail"]:
                row["label"] = "contradicted"
                row["chunk"], row["evidence"] = b["whole_chunk"], ""
            elif b["entail"] >= THRESH:
                row["label"] = "supported"
            else:
                row["label"] = "unsupported"
                u = self.best(uncited, claim)
                if u and u["entail"] >= THRESH:
                    row["label"] = "supported_by_uncited"
                    row["chunk"], row["evidence"], row["entail"] = u["entail_chunk"], u["evidence"], round(u["entail"], 3)
            res.append(row)
        return res


def summarize(per_question):
    """per_question: list of claim lists. Micro rates over claims + share of answers with all claims supported."""
    flat = [c for q in per_question for c in q]
    n = len(flat) or 1
    checked = [q for q in per_question if q]
    count = lambda lab: sum(c["label"] == lab for c in flat)              # noqa: E731
    return {"n_claims": len(flat), "n_answers_checked": len(checked),
            "claim_supported_rate": round(count("supported") / n, 4),
            "claim_contradicted_rate": round(count("contradicted") / n, 4),
            "claim_unsupported_rate": round((count("unsupported") + count("supported_by_uncited")) / n, 4),
            "claim_wrong_citation_rate": round(count("supported_by_uncited") / n, 4),
            "answers_fully_supported": round(sum(all(c["label"] == "supported" for c in q) for q in checked)
                                             / (len(checked) or 1), 4)}


def score_run(run):
    d = ROOT / "eval" / "results" / run
    preds = [json.loads(l) for l in open(d / "predictions.jsonl")]
    v = ClaimVerifier()
    per_q = []
    with open(d / "claims.jsonl", "w") as f:
        for p in preds:
            rows = v.verify(p["output"], p["trace"].get("retrieved", []))
            per_q.append(rows)
            f.write(json.dumps({"id": p["id"], "claims": rows}, ensure_ascii=False) + "\n")
            bad = [r for r in rows if r["label"] != "supported"]
            if bad:
                print(f"{p['id']}: " + "; ".join(f"[{r['label']}] {r['claim'][:70]}" for r in bad))
    summ = summarize(per_q)
    sp = d / "summary.json"
    s = json.loads(sp.read_text())
    s.update(summ)
    sp.write_text(json.dumps(s, indent=2))
    print(json.dumps(summ, indent=2))


def demo():
    v = ClaimVerifier()
    preds = {json.loads(l)["id"]: json.loads(l)
             for l in open(ROOT / "eval" / "results" / "base_hybrid_k5" / "predictions.jsonl")}
    for qid in ("B032", "B039", "B001"):
        p = preds[qid]
        print(f"\n{qid}: {p['trace']['question']}")
        for r in v.verify(p["output"], p["trace"]["retrieved"]):
            print(f"  [{r['label']:>20s}] e={r['entail']:.2f} c={r['contra']:.2f}  {r['claim'][:90]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.run:
        score_run(a.run)
    else:
        demo()
