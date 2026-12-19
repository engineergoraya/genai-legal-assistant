"""Side-by-side comparison of the base model and the QLoRA model on the same benchmark.

Needs two finished runs of eval/evaluate.py (same retriever, k, threshold - only the adapter differs):
    python eval/evaluate.py --run base_hybrid_k5
    python eval/evaluate.py --run lora_hybrid_k5 --adapter phase3_peft/adapter
    python eval/compare_base_vs_lora.py                       # or --base X --lora Y [--extra lora_r8_hybrid_k5]

Claim metrics appear once both runs were scored with: python phase2_rag/verify_claims.py --run <run>
Writes eval/results/base_vs_lora.md (+ .csv), docs/figures/base_vs_lora.png,
docs/figures/base_vs_lora_confusion.png and the per-question flips.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "eval" / "results"
FIG = ROOT / "docs" / "figures"
LABELS = ["Yes", "No", "Conditional", "Insufficient evidence"]

# (metric key, display name, higher is better?)
METRICS = [("json_compliance_first_try", "Format compliance (1st try)", True),
           ("eligibility_accuracy", "Eligibility accuracy", True),
           ("citation_precision", "Citation precision", True),
           ("citation_recall", "Citation recall", True),
           ("missed_exception_rate", "Missed-exception rate", False),
           ("fallback_accuracy", "Fallback accuracy", True),
           ("false_fallback_rate", "False-fallback rate", False),
           ("rougeL", "ROUGE-L", True),
           ("bertscore_f1", "BERTScore F1", True),
           ("claim_supported_rate", "Claims supported (NLI)", True),
           ("answers_fully_supported", "Answers fully supported (NLI)", True),
           ("claim_contradicted_rate", "Claims contradicted (NLI) rate", False),
           ("judge_faithfulness", "Judge faithfulness (1-5)", True),
           ("mean_latency_s", "Mean latency (s)", False)]


def load(run):
    d = RES / run
    if not (d / "summary.json").exists():
        sys.exit(f"missing {d}/summary.json - run eval/evaluate.py --run {run} first")
    return json.loads((d / "summary.json").read_text()), pd.read_csv(d / "per_question.csv")


def table(summaries):
    rows = []
    for key, name, up in METRICS:
        vals = [s.get(key) for s in summaries.values()]
        row = {"metric": name, **{r: v for r, v in zip(summaries, vals)}}
        base, lora = vals[0], vals[1]
        if base is not None and lora is not None and not pd.isna(base) and not pd.isna(lora):
            delta = lora - base
            row["delta (lora-base)"] = round(delta, 4)
            row["better"] = "=" if abs(delta) < 1e-9 else ("LoRA" if (delta > 0) == up else "base")
        rows.append(row)
    return pd.DataFrame(rows)


def bar_chart(df, runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    keep = df[~df.metric.isin(["Judge faithfulness (1-5)", "Mean latency (s)"])].dropna(subset=runs[:2])
    x = np.arange(len(keep))
    w = 0.8 / len(runs)
    colors = ["#9aa5b1", "#2f6fdb", "#e08a2c"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, r in enumerate(runs):
        vals = keep[r].astype(float).values
        bars = ax.bar(x + (i - (len(runs) - 1) / 2) * w, vals, w, label=r, color=colors[i % 3])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, [m.replace(" (1st try)", "\n(1st try)").replace("-rate", "-\nrate") for m in keep.metric],
                  fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("score (rates marked 'rate': lower is better)")
    ax.set_title("Base vs QLoRA on the 50-question benchmark (same retriever, k=5)")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion_pair(dfs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(dfs), figsize=(5 * len(dfs), 4.4))
    short = ["Yes", "No", "Cond.", "Insuff."]
    for ax, (name, df) in zip(axes, dfs.items()):
        cm = pd.crosstab(df.gold_eligibility, df.pred_eligibility).reindex(index=LABELS, columns=LABELS, fill_value=0)
        ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=max(14, cm.values.max()))
        for i in range(4):
            for j in range(4):
                v = int(cm.values[i, j])
                ax.text(j, i, v, ha="center", va="center", color="white" if v > 7 else "black")
        ax.set_xticks(range(4), short)
        ax.set_yticks(range(4), short)
        ax.set_xlabel("predicted")
        ax.set_ylabel("gold")
        acc = (df.gold_eligibility == df.pred_eligibility).mean()
        ax.set_title(f"{name}  (acc {acc:.2f})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def flips(base, lora):
    m = base.merge(lora, on="id", suffixes=("_base", "_lora"))
    out = []
    for _, r in m.iterrows():
        b, l = bool(r.elig_correct_base), bool(r.elig_correct_lora)
        if b != l:
            out.append({"id": r.id, "category": r.category_base, "gold": r.gold_eligibility_base,
                        "base": r.pred_eligibility_base, "lora": r.pred_eligibility_lora,
                        "change": "fixed by LoRA" if l else "broken by LoRA",
                        "question": r.question_base})
    return pd.DataFrame(out)


def by_category(dfs):
    rows = []
    for name, df in dfs.items():
        g = df.groupby("category").elig_correct.agg(["sum", "count"])
        for cat, r in g.iterrows():
            rows.append({"run": name, "category": cat, "eligibility": f"{int(r['sum'])}/{int(r['count'])}"})
    return pd.DataFrame(rows).pivot(index="category", columns="run", values="eligibility")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="base_hybrid_k5")
    ap.add_argument("--lora", default="lora_hybrid_k5")
    ap.add_argument("--extra", nargs="*", default=[], help="more runs to add, e.g. lora_r8_hybrid_k5")
    args = ap.parse_args()
    runs = [args.base, args.lora] + args.extra
    loaded = {r: load(r) for r in runs}
    summaries = {r: s for r, (s, _) in loaded.items()}
    dfs = {r: d for r, (_, d) in loaded.items()}

    for r in runs[1:]:                                   # fairness check: only the adapter may differ
        for k in ("mode", "k", "embedder", "chunk_size", "overlap", "n_questions"):
            if summaries[r].get(k) != summaries[runs[0]].get(k):
                print(f"WARNING: {r} differs from {runs[0]} in {k}: {summaries[r].get(k)} vs {summaries[runs[0]].get(k)}")

    df = table(summaries)
    fl = flips(dfs[args.base], dfs[args.lora])
    cat = by_category(dfs)
    FIG.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / "base_vs_lora.csv", index=False)
    fl.to_csv(RES / "base_vs_lora_flips.csv", index=False)
    bar_chart(df, runs, FIG / "base_vs_lora.png")
    confusion_pair(dfs, FIG / "base_vs_lora_confusion.png")

    fixed = int((fl.change == "fixed by LoRA").sum()) if len(fl) else 0
    broken = len(fl) - fixed
    run_list = ", ".join(f"`{r}` (adapter: {summaries[r].get('adapter')})" for r in runs)
    md = ["# Base vs QLoRA", "",
          f"Runs: {run_list}. "
          "Same retriever, chunks, k and threshold; only the generator weights differ.", "",
          df.to_markdown(index=False, floatfmt=".3f"), "",
          "## Eligibility accuracy by question category", "", cat.to_markdown(), "",
          f"## Per-question flips ({fixed} fixed by LoRA, {broken} broken by LoRA)", "",
          fl.to_markdown(index=False) if len(fl) else "No eligibility flips.", "",
          "![bars](../../docs/figures/base_vs_lora.png)", "",
          "![confusion](../../docs/figures/base_vs_lora_confusion.png)"]
    (RES / "base_vs_lora.md").write_text("\n".join(md) + "\n")
    print(df.to_string(index=False))
    print(f"\nflips: {fixed} fixed, {broken} broken -> eval/results/base_vs_lora.md, docs/figures/base_vs_lora*.png")


if __name__ == "__main__":
    main()
