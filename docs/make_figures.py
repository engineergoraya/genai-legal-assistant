"""Collect every report figure and table into docs/figures/ from saved results (no models are run).

    python docs/make_figures.py              # all tables + copied plots + architecture.png (if npx + Chrome)
    python docs/make_figures.py --no-diagram # skip the Mermaid render

Tables go to docs/figures/tables/ as .md (README / outline), .csv (spreadsheets) and .tex (IEEE booktabs).
Each table is built from the result file named in its caption, so re-running a phase and then this
script refreshes the report material.
"""
import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
TAB = FIG / "tables"
P1 = ROOT / "phase1_transformers" / "results"
RES = ROOT / "eval" / "results"

# (source, name in docs/figures) - plots made by the phase scripts
COPIES = [(P1 / "classifier" / "loss_curve.png", "p1_classifier_loss.png"),
          (P1 / "classifier" / "confusion_matrix.png", "p1_classifier_confusion.png"),
          (P1 / "lm" / "loss_curve.png", "p1_lm_loss.png"),
          (P1 / "seq2seq" / "loss_curve.png", "p1_seq2seq_loss.png"),
          (ROOT / "phase3_peft" / "adapter" / "loss_curve.png", "p3_qlora_loss.png")]
CHROME = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
          "/usr/bin/google-chrome", "/usr/bin/chromium-browser", "/usr/bin/chromium"]


# ------------------------------------------------------------------ writers

def tex_escape(v):
    s = str(v)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("→", r"$\rightarrow$"), ("≥", r"$\geq$")]:
        s = s.replace(a, b)
    return s


def to_tex(df, caption, label):
    cols = "l" + "r" * (len(df.columns) - 1)
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{tex_escape(caption)}}}", rf"\label{{{label}}}",
             r"\small", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(tex_escape(c) for c in df.columns) + r" \\", r"\midrule"]
    for row in df.itertuples(index=False):
        lines.append(" & ".join(tex_escape(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def save_table(df, name, caption, source):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.tex").write_text(to_tex(df, caption, f"tab:{name}"))
    (TAB / f"{name}.md").write_text(f"**{caption}**\n\n{df.to_markdown(index=False)}\n\n*Source: `{source}`*\n")
    print(f"  table  {name:<24} {len(df)} rows   <- {source}")


def f3(x):
    return "-" if x is None or pd.isna(x) else f"{x:.3f}"


# ------------------------------------------------------------------ tables

def t1_corpus():
    rows = list(csv.DictReader(open(ROOT / "data" / "raw" / "policies" / "manifest.csv")))
    by = Counter((r["doc_type"], r["country"]) for r in rows)
    types = sorted({t for t, _ in by})
    countries = sorted({c for _, c in by})
    df = pd.DataFrame([{"document type": t, **{c: by.get((t, c), 0) for c in countries},
                        "total": sum(by.get((t, c), 0) for c in countries)} for t in types])
    df.loc[len(df)] = {"document type": "total", **{c: sum(by.get((t, c), 0) for t in types) for c in countries},
                       "total": len(rows)}
    proc = ROOT / "data" / "processed" / "phase2"
    n_sec = sum(1 for _ in open(proc / "sections.jsonl")) if (proc / "sections.jsonl").exists() else "?"
    n_chk = sum(1 for _ in open(proc / "chunks_256_32.jsonl")) if (proc / "chunks_256_32.jsonl").exists() else "?"
    save_table(df, "t1_corpus", f"Policy corpus: {len(rows)} documents, {n_sec} sections, {n_chk} chunks (256/32)",
               "data/raw/policies/manifest.csv")


def t2_phase1():
    m = {k: json.loads((P1 / k / "metrics.json").read_text())
         for k in ("classifier", "lm", "seq2seq", "seq2seq_no_warm_start") if (P1 / k / "metrics.json").exists()}
    rows = []
    if "classifier" in m:
        c = m["classifier"]
        rows.append({"model": "Encoder classifier", "task": "5-way clause intent",
                     "metric": "test acc / macro-F1", "value": f"{c['test_accuracy']:.3f} / {c['test_macro_f1']:.3f}"})
    if "lm" in m:
        lm = m["lm"]
        rows.append({"model": f"Decoder LM ({lm['params'] / 1e6:.2f} M)", "task": "next token",
                     "metric": "val perplexity", "value": f"{lm['val_perplexity']:.1f}"})
    for key, name in (("seq2seq", "Enc-dec, warm start"), ("seq2seq_no_warm_start", "Enc-dec, random init")):
        if key in m:
            r = m[key]["test_rouge_model"]
            rows.append({"model": name, "task": "clause to plain English",
                         "metric": "test ROUGE-1/2/L", "value": f"{r['rouge1']:.3f} / {r['rouge2']:.3f} / {r['rougeL']:.3f}"})
    if "seq2seq" in m:
        r = m["seq2seq"]["test_rouge_lead15_baseline"]
        rows.append({"model": "Baseline: first 15 words", "task": "clause to plain English",
                     "metric": "test ROUGE-1/2/L", "value": f"{r['rouge1']:.3f} / {r['rouge2']:.3f} / {r['rougeL']:.3f}"})
    save_table(pd.DataFrame(rows), "t2_phase1", "Phase 1 from-scratch Transformers (seed 42)",
               "phase1_transformers/results/*/metrics.json")


def t3_retrieval():
    df = pd.read_csv(RES / "ablation_retrieval.csv")
    keep = ["embedder", "chunk_size", "overlap", "mode", "n", "recall@1", "recall@3", "recall@5", "mrr"]
    df = df[[c for c in keep if c in df]].copy()
    for c in ("recall@1", "recall@3", "recall@5", "mrr"):
        df[c] = df[c].map(f3)
    save_table(df, "t3_retrieval_ablation",
               "Retrieval ablation on the answerable benchmark questions (no LLM)", "eval/results/ablation_retrieval.csv")


def t4_generation():
    df = pd.read_csv(RES / "ablation_generation.csv")
    cols = {"run": "run", "eligibility_accuracy": "elig. acc", "citation_precision": "cite P",
            "citation_recall": "cite R", "missed_exception_rate": "missed exc.", "fallback_accuracy": "fallback acc",
            "rougeL": "ROUGE-L", "mean_latency_s": "latency (s)"}
    df = df[[c for c in cols if c in df]].rename(columns=cols)
    for c in df.columns[1:]:
        df[c] = df[c].map(lambda v: f"{v:.1f}" if c == "latency (s)" else f3(v))
    save_table(df, "t4_generation_ablation",
               "Generation ablation, base model, 50 questions (top-k and dense vs hybrid; laptop CPU latency)",
               "eval/results/ablation_generation.csv")


def t5_base_vs_lora():
    f = RES / "base_vs_lora.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    num = [c for c in df.columns if c not in ("metric", "better")]
    for c in num:
        df[c] = df[c].map(f3)
    save_table(df, "t5_base_vs_lora", "Base vs QLoRA on the 50-question benchmark (Colab T4, same retriever, k = 5)",
               "eval/results/base_vs_lora.csv")


def t6_val_split():
    f = RES / "val_split_eval.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    b, l = d["runs"]["base"], d["runs"]["lora"]
    rows = [{"gold label": k, "base": b["per_label"][k], "LoRA": l["per_label"].get(k, "-")} for k in b["per_label"]]
    rows.append({"gold label": "overall accuracy", "base": f3(b["accuracy"]), "LoRA": f3(l["accuracy"])})
    save_table(pd.DataFrame(rows), "t6_val_split",
               f"Held-out Phase 3 val split ({d['n']} examples), adapter off vs on", "eval/results/val_split_eval.json")


def t7_benchmark():
    items = [json.loads(x) for x in open(ROOT / "eval" / "benchmark.jsonl")]
    cats = Counter(i["category"] for i in items)
    labels = Counter(i["gold_eligibility"] for i in items if i["category"] in ("normal", "edge"))
    rows = [{"group": f"category: {c}", "n": n} for c, n in sorted(cats.items())]
    rows += [{"group": f"gold label (answerable): {k}", "n": n} for k, n in sorted(labels.items())]
    rows.append({"group": "hand-verified", "n": sum(bool(i.get("verified")) for i in items)})
    save_table(pd.DataFrame(rows), "t7_benchmark", f"Evaluation benchmark composition ({len(items)} questions)",
               "eval/benchmark.jsonl")


# ------------------------------------------------------------------ figures

def copy_plots():
    for src, name in COPIES:
        if src.exists():
            shutil.copy2(src, FIG / name)
            print(f"  figure {name:<24} <- {src.relative_to(ROOT)}")
        else:
            print(f"  figure {name:<24} MISSING ({src.relative_to(ROOT)}) - run that phase first")


def render_diagram():
    src, out = FIG / "architecture.mmd", FIG / "architecture.png"
    chrome = next((c for c in CHROME if Path(c).exists()), None)
    if not shutil.which("npx") or not chrome:
        print("  diagram skipped: needs Node (npx) and Chrome; or paste architecture.mmd into https://mermaid.live")
        return
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"executablePath": chrome, "args": ["--no-sandbox"]}, f)
    cmd = ["npx", "-y", "@mermaid-js/mermaid-cli@12.2.0", "-i", str(src), "-o", str(out),
           "-s", "2", "-b", "white", "-p", f.name]
    r = subprocess.run(cmd, capture_output=True, text=True, env={**__import__("os").environ,
                                                                 "PUPPETEER_SKIP_DOWNLOAD": "1"})
    print(f"  figure architecture.png{' ' * 9}<- architecture.mmd" if r.returncode == 0
          else f"  diagram failed: {r.stderr[-300:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-diagram", action="store_true")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    print("tables:")
    for fn in (t1_corpus, t2_phase1, t3_retrieval, t4_generation, t5_base_vs_lora, t6_val_split, t7_benchmark):
        fn()
    print("figures:")
    copy_plots()
    if not args.no_diagram:
        render_diagram()


if __name__ == "__main__":
    main()
