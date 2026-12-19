"""Build the three Phase 1 datasets from the raw downloads + our policy corpus.

Outputs (data/processed/phase1/):
  intent_{train,val,test}.csv      text,label,source           (encoder classifier)
  lm_{train,val}.txt               one clause/paragraph per line (decoder LM)
  simplify_{train,val,test}.jsonl  {"source","target","origin"} (encoder-decoder)
and docs/label_mapping.md + docs/figures/intent_class_balance.png

Run:  python phase1_transformers/build_datasets.py
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pymupdf
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "phase1"
SEED = 42
LABELS = ["Refund", "Privacy", "Warranty", "Liability", "Other"]
MAX_PER_CLASS = 800          # cap so one source cannot dominate
LEDGAR_OTHER_PER_LABEL = 40  # sample per generic ledgar label for "Other"

# ---------------- label mapping ----------------
LEDGAR_MAP = {"Warranties": "Warranty", "Indemnifications": "Liability", "Indemnity": "Liability"}
LEDGAR_OTHER = ["Governing Laws", "Notices", "Severability", "Entire Agreements", "Counterparts",
                "Amendments", "Assignments", "Waivers", "Terminations", "Headings", "Successors"]
UNFAIR_MAP = {"Limitation of liability": "Liability"}

# keyword rules for our corpus + unlabelled unfair_tos sentences
KEYWORDS = {
    "Refund": r"\brefund|\breturn(s|ed|ing)?\b|\bexchange|money back|store credit|cancell?ation fee",
    "Privacy": r"personal (data|information)|\bprivacy\b|\bcookies?\b|data protection|\bprocess(ing)? (your|personal)|\b(we|may) collect|\bcollection of (your )?(data|information)|\byour (data|information)\b|\bshare (your )?(data|information)",
    "Warranty": r"\bwarrant(y|ies)\b|\bdefects? in materials|\bworkmanship\b|\brepair(ed)? or replace",
    "Liability": r"\bliab(le|ility)\b|\bindemnif|\bconsequential damages|\bnot (be )?responsible for",
}
DOC_TYPE_PRIOR = {"refund_return": "Refund", "privacy": "Privacy", "warranty": "Warranty"}

NOISE = re.compile(r"^\s*(\d{1,2}/\d{1,2}/\d{4},? \d{1,2}:\d{2}.*|https?://\S+|\d+/\d+|page \d+.*)\s*$", re.I | re.M)


def keyword_label(text: str, doc_type: str | None = None) -> str:
    scores = {c: len(re.findall(p, text, re.I)) for c, p in KEYWORDS.items()}
    if doc_type in DOC_TYPE_PRIOR:
        scores[DOC_TYPE_PRIOR[doc_type]] += 0.5  # break ties towards the document's topic
    best = max(scores, key=scores.get)
    return best if scores[best] >= 1 else "Other"


def norm(text: str) -> str:
    return " ".join(str(text).split())


# ---------------- our policy corpus ----------------
def policy_paragraphs(path: Path) -> list[str]:
    if path.suffix == ".pdf":
        with pymupdf.open(path) as doc:
            blocks = [b[4] for page in doc for b in page.get_text("blocks")]
    else:  # curated markdown: paragraphs separated by blank lines
        blocks = [b for b in path.read_text().split("\n\n") if not b.startswith("#")]
    paras = []
    for b in blocks:
        b = norm(NOISE.sub("", b))
        if len(b.split()) >= 8:
            paras.append(b)
    return paras


def split_long(text: str, max_words: int = 90) -> list[str]:
    """Split a long paragraph into sentence groups of <= max_words words."""
    sents, out, cur = re.split(r"(?<=[.;!?])\s+", text), [], []
    for s in sents:
        if cur and len(" ".join(cur + [s]).split()) > max_words:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out


def load_corpus_clauses() -> pd.DataFrame:
    manifest = pd.read_csv(RAW / "policies" / "manifest.csv")
    rows = []
    for _, m in manifest.iterrows():
        for para in policy_paragraphs(RAW / "policies" / m.file):
            for clause in split_long(para):
                rows.append({"text": clause, "doc_id": m.doc_id, "doc_type": m.doc_type})
    return pd.DataFrame(rows)


# ---------------- intent dataset ----------------
def build_intent(corpus: pd.DataFrame) -> pd.DataFrame:
    rng = random.Random(SEED)
    rows = []

    led = pd.read_parquet(RAW / "lex_glue" / "ledgar" / "train.parquet")
    led_names = json.loads((RAW / "lex_glue" / "ledgar" / "label_names.json").read_text())
    led["name"] = led.label.map(lambda i: led_names[i])
    for name, target in LEDGAR_MAP.items():
        for t in led[led.name == name].text:
            rows.append((t, target, f"ledgar:{name}"))
    for name in LEDGAR_OTHER:
        sub = led[led.name == name].sample(LEDGAR_OTHER_PER_LABEL, random_state=SEED)
        rows += [(t, "Other", f"ledgar:{name}") for t in sub.text]

    unfair = pd.read_parquet(RAW / "lex_glue" / "unfair_tos" / "train.parquet")
    unfair_names = json.loads((RAW / "lex_glue" / "unfair_tos" / "label_names.json").read_text())
    for t, labs in zip(unfair.text, unfair.labels):
        names = [unfair_names[i] for i in labs]
        mapped = [UNFAIR_MAP[n] for n in names if n in UNFAIR_MAP]
        if mapped:
            rows.append((t, mapped[0], "unfair_tos:Limitation of liability"))
        elif not names:  # fair sentence: label with keyword rules
            rows.append((t, keyword_label(t), "unfair_tos:keyword"))

    base = RAW / "opp115" / "OPP-115"
    for csv in (base / "consolidation" / "threshold-0.75-overlap-similarity").glob("*.csv"):
        ann = pd.read_csv(csv, header=None)
        privacy_segments = set(ann[ann[5] != "Other"][4])  # col 4 = segment_id, col 5 = category
        html = (base / "sanitized_policies" / (csv.stem + ".html")).read_text(errors="ignore")
        segments = html.split("|||")
        for sid in privacy_segments:
            if sid < len(segments):
                text = norm(re.sub(r"<[^>]+>", " ", segments[sid]))
                if len(text.split()) >= 8:
                    rows.append((" ".join(text.split()[:150]), "Privacy", "opp115"))

    for t, dt in zip(corpus.text, corpus.doc_type):
        rows.append((t, keyword_label(t, dt), f"corpus:{dt}"))

    df = pd.DataFrame(rows, columns=["text", "label", "source"])
    df["text"] = df.text.map(norm)
    df = df[df.text.str.split().str.len() >= 6].drop_duplicates("text")

    # unmatched clauses from privacy/warranty documents are usually on-topic text the
    # keywords missed, so they are NOT safe "Other" examples
    df = df[~((df.label == "Other") & df.source.isin(["corpus:privacy", "corpus:warranty"]))]

    # cap each class. Topic classes: prefer our corpus (in-domain) first.
    # Other: sample evenly across source families so it is not one document style.
    parts = []
    for lab in LABELS:
        sub = df[df.label == lab].sample(frac=1, random_state=SEED)
        if lab == "Other":
            family = sub.source.str.split(":").str[0]
            sub = sub.assign(_r=sub.groupby(family).cumcount()).sort_values("_r", kind="stable").drop(columns="_r")
        else:
            sub = pd.concat([sub[sub.source.str.startswith("corpus")], sub[~sub.source.str.startswith("corpus")]])
        parts.append(sub.head(MAX_PER_CLASS))
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def write_mapping_doc(df: pd.DataFrame, splits: dict) -> None:
    by_source = df.groupby(["label", "source"]).size().reset_index(name="n")
    lines = ["# Intent label mapping (Phase 1 encoder)", "",
             "Generated by `phase1_transformers/build_datasets.py`. Classes: " + ", ".join(LABELS) + ".", "",
             "## Mapping rules", "",
             "| Source | Original label | Our label |", "|---|---|---|"]
    lines += [f"| LexGLUE ledgar | {k} | {v} |" for k, v in LEDGAR_MAP.items()]
    lines += [f"| LexGLUE ledgar | {', '.join(LEDGAR_OTHER)} ({LEDGAR_OTHER_PER_LABEL} each) | Other |"]
    lines += [f"| LexGLUE unfair_tos | {k} | {v} |" for k, v in UNFAIR_MAP.items()]
    lines += ["| LexGLUE unfair_tos | sentences with no unfair label | keyword rules |",
              "| OPP-115 | any privacy category except 'Other' (consolidated, threshold 0.75) | Privacy |",
              "| Our policy corpus | clauses split from 26 documents | keyword rules (+0.5 bonus for the document's own type) |",
              "", "Keyword rules (case-insensitive regex; most hits wins; no hit = Other):", ""]
    lines += [f"- **{c}**: `{p}`" for c, p in KEYWORDS.items()]
    lines += ["", f"Each class is capped at {MAX_PER_CLASS} examples (our own corpus first, then public data).", "",
              "## Class balance", "", "| Class | Total | Train | Val | Test |", "|---|---|---|---|---|"]
    for lab in LABELS:
        lines.append(f"| {lab} | {(df.label == lab).sum()} | " +
                     " | ".join(str((s.label == lab).sum()) for s in splits.values()) + " |")
    lines += ["", "Imbalance is handled with class weights in the loss (inverse frequency, see `train_classifier.py`).",
              "", "## Examples per source", "", "| Class | Source | n |", "|---|---|---|"]
    lines += [f"| {r.label} | {r.source} | {r.n} |" for r in by_source.itertuples()]
    lines += ["", "## Known limitations",
              "- Keyword-labelled examples are noisy and partly teach the model the keywords themselves.",
              "- LEDGAR 'Warranties' are corporate representations & warranties, not consumer product warranties.",
              "- No public dataset has a Refund label, so Refund comes only from keyword rules."]
    (ROOT / "docs" / "label_mapping.md").write_text("\n".join(lines) + "\n")

    counts = df.label.value_counts().reindex(LABELS)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(counts.index, counts.values, color="#4C72B0")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 10, str(v), ha="center", fontsize=9)
    ax.set_ylabel("examples")
    ax.set_title("Intent dataset class balance")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "docs" / "figures" / "intent_class_balance.png", dpi=150)


# ---------------- LM corpus ----------------
def build_lm(corpus: pd.DataFrame) -> tuple[list[str], list[str]]:
    texts = list(corpus.text)
    texts += list(pd.read_parquet(RAW / "lex_glue" / "unfair_tos" / "train.parquet").text)
    led = pd.read_parquet(RAW / "lex_glue" / "ledgar" / "train.parquet").sample(12000, random_state=SEED)
    texts += list(led.text)
    texts = list(dict.fromkeys(norm(t) for t in texts if len(str(t).split()) >= 6))
    random.Random(SEED).shuffle(texts)
    n_val = int(0.05 * len(texts))
    return texts[n_val:], texts[:n_val]


# ---------------- simplification pairs ----------------
def build_simplify() -> dict:
    pairs = []
    for name, origin in [("tldrlegal_v1.json", "tldrlegal"), ("tosdr_annotated_v1.json", "tosdr")]:
        for ex in json.loads((RAW / "legal_summarization" / name).read_text()).values():
            src, tgt = norm(ex["original_text"]), norm(ex["reference_summary"])
            if len(tgt.split()) >= 3 and 5 <= len(src.split()) <= 200:  # drops "hi." etc.
                pairs.append({"source": src, "target": tgt, "origin": origin})
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    test, val, train = pairs[:45], pairs[45:85], pairs[85:]

    synth = ROOT / "data" / "processed" / "phase1" / "simplify_synthetic_reviewed.jsonl"
    if synth.exists():  # optional LLM pairs: TRAIN ONLY, after human review
        extra = [json.loads(l) for l in synth.read_text().splitlines() if l.strip()]
        train += [dict(e, origin="synthetic") for e in extra if e.get("approved") is True]
    return {"train": train, "val": val, "test": test}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus_clauses()
    print(f"policy corpus: {corpus.doc_id.nunique()} docs -> {len(corpus)} clauses")

    intent = build_intent(corpus)
    train, rest = train_test_split(intent, test_size=0.2, stratify=intent.label, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=SEED)
    splits = {"train": train, "val": val, "test": test}
    for name, d in splits.items():
        d.to_csv(OUT / f"intent_{name}.csv", index=False)
    write_mapping_doc(intent, splits)
    print(f"intent: {len(intent)} examples -> " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    print("  class balance:", intent.label.value_counts().reindex(LABELS).to_dict())

    lm_train, lm_val = build_lm(corpus)
    (OUT / "lm_train.txt").write_text("\n".join(lm_train) + "\n")
    (OUT / "lm_val.txt").write_text("\n".join(lm_val) + "\n")
    print(f"lm: train={len(lm_train)} lines, val={len(lm_val)} lines, "
          f"~{sum(len(t.split()) for t in lm_train):,} train words")

    simp = build_simplify()
    for name, rows in simp.items():
        (OUT / f"simplify_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("simplify: " + ", ".join(f"{k}={len(v)}" for k, v in simp.items()) +
          f"  (origins in train: {dict(Counter(r['origin'] for r in simp['train']))})")
