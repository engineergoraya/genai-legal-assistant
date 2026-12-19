"""Guardrails around the LLM.

1. refuse_reason(question)   personalised legal advice / drafting legal documents -> refuse before retrieval
2. similarity threshold      best retrieval cosine < threshold -> skip the LLM, "Insufficient evidence"
3. parse_and_validate(text)  JSON extraction + pydantic schema; caller does one repair retry, then fallback
4. check_citations(out, ids) every cited chunk ID must be one of the retrieved IDs; others are dropped + flagged
"""
import json
import re
from typing import List, Literal

from pydantic import BaseModel, ValidationError, field_validator

from generate import DISCLAIMER

ELIGIBILITY = ["Yes", "No", "Conditional", "Insufficient evidence"]
INTENTS = ["Refund", "Privacy", "Warranty", "Liability", "Other"]
CHUNK_ID = re.compile(r"D\d{2}_S\d+_C\d+")

# Personal legal advice / legal drafting -> refuse. NOT refused: questions about what a policy says
# ("Can I sue Amazon in court?" is answered by the arbitration clause, "Can I join a class action?" by the waiver).
LEGAL_ADVICE = re.compile(
    r"\b(should i (sue|take .{1,40} to court|file|go to court|report|complain to)|"
    r"(do|would) i have (grounds|a (valid |good |strong )?(legal )?(case|claim))|grounds to (sue|file)|"
    r"will i win|what are my chances|(hire|need|get) a (lawyer|attorney)|"
    r"(write|draft|prepare) (me )?(a |an )?[a-z\- ]{0,40}"
    r"(letter|notice|contract|petition|complaint|agreement|waiver|template|arbitration request)|"
    r"represent me|my lawyer|am i legally (required|allowed|liable|obliged)|is it legal for me|"
    r"legally permissible for me)\b", re.I)


class Answer(BaseModel):
    question_intent: Literal["Refund", "Privacy", "Warranty", "Liability", "Other"]
    eligibility: Literal["Yes", "No", "Conditional", "Insufficient evidence"]
    answer: str
    conditions: List[str]
    citations: List[str]
    disclaimer: str = DISCLAIMER          # fixed text: the system adds it, the model may leave it out

    @field_validator("eligibility", mode="before")
    @classmethod
    def _norm_elig(cls, v):
        key = str(v).strip().lower().rstrip(".")
        return {"yes": "Yes", "no": "No", "conditional": "Conditional", "insufficient evidence":
                "Insufficient evidence", "insufficient": "Insufficient evidence"}.get(key, v)

    @field_validator("question_intent", mode="before")
    @classmethod
    def _norm_intent(cls, v):
        v = str(v).strip().capitalize()
        return v if v in INTENTS else "Other"

    @field_validator("conditions", "citations", mode="before")
    @classmethod
    def _as_list(cls, v):
        if v is None:
            return []
        return [v] if isinstance(v, str) else v


def safe_fallback(answer, reason):
    return {"question_intent": "Other", "eligibility": "Insufficient evidence", "answer": answer,
            "conditions": [], "citations": [], "disclaimer": DISCLAIMER, "_fallback": reason}


def refuse_reason(question):
    if LEGAL_ADVICE.search(question):
        return "personal_legal_advice"
    return None


REFUSAL_TEXT = {
    "personal_legal_advice": "I can only explain what a company's published policy says. I can't give personal "
                             "legal advice or draft legal documents; please consult a qualified lawyer.",
    "low_similarity": "I could not find this in the policy documents I have, so I can't answer it.",
    "invalid_json": "Sorry, I could not produce a reliable answer for this question.",
}


def light_repair(s):
    """Fix the JSON syntax slips small models make, without touching the content."""
    s = s.replace("\u201c", '"').replace("\u201d", '"')            # curly double quotes
    s = re.sub(r'"\s*\n(\s*)"', '",\n\\1"', s)                   # missing comma between list strings
    s = re.sub(r'(\]|\})\s*\n(\s*)"', '\\1,\n\\2"', s)            # missing comma after ] or } before a key
    s = re.sub(r",\s*([\]}])", r"\1", s)                          # trailing comma
    return s


def extract_json(text):
    """First {...} object in the text (models sometimes add ```json fences or a sentence)."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth, in_str, esc = 0, False, False
    end = None
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            esc = (ch == "\\" and not esc)
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        depth += {"{": 1, "}": -1}.get(ch, 0)
        if depth == 0:
            end = i + 1
            break
    raw = text[start:end] if end else text[start:]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(light_repair(raw))          # second chance after a syntax-only fix


def parse_and_validate(text):
    """-> (dict, None) if valid, else (None, error message)."""
    try:
        obj = extract_json(text)
        ans = Answer(**obj).model_dump()
        ans["disclaimer"] = DISCLAIMER
        return ans, None
    except (ValueError, ValidationError, TypeError) as e:
        return None, str(e).split("\n")[0][:300]


def check_citations(ans, retrieved_ids):
    """Keep only cited IDs that were retrieved. Returns flags."""
    flags = []
    cited = []
    for c in ans["citations"]:
        m = CHUNK_ID.search(str(c))
        if m and m.group(0) in retrieved_ids and m.group(0) not in cited:
            cited.append(m.group(0))
        else:
            flags.append(f"dropped_citation:{c}")
    ans["citations"] = cited
    if ans["eligibility"] != "Insufficient evidence" and not cited:
        flags.append("no_valid_citation")
    if ans["eligibility"] == "Insufficient evidence" and cited:
        ans["citations"] = []          # nothing supports an "I don't know"
    return flags
