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


ANSWERABLE = ("normal", "edge")


def outcome(df):
    """Correct outcome per question: the eligibility label for answerable questions,
    the right refusal for out-of-scope / unanswerable ones."""
    df = df.copy()
    df["outcome_correct"] = [bool(r.elig_correct) if r.category in ANSWERABLE else bool(r.fallback_correct)
                             for r in df.itertuples()]
    return df


def flips(base, lora):
    m = outcome(base).merge(outcome(lora), on="id", suffixes=("_base", "_lora"))
    out = []
    for _, r in m.iterrows():
        b, l = r.outcome_correct_base, r.outcome_correct_lora
        if b != l:
            show = lambda x: x if isinstance(x, str) else "-"                       # noqa: E731
            pred = lambda e, f: f"refused ({f})" if isinstance(f, str) else show(e)  # noqa: E731
            out.append({"id": r.id, "category": r.category_base,
                        "gold": "refuse" if r.category_base not in ANSWERABLE else r.gold_eligibility_base,
                        "base": pred(r.pred_eligibility_base, r.fallback_base),
                        "lora": pred(r.pred_eligibility_lora, r.fallback_lora),
                        "change": "fixed by LoRA" if l else "broken by LoRA", "question": r.question_base})
    return pd.DataFrame(out)


def mcnemar_p(fixed, broken):
    """Exact two-sided McNemar test on the discordant questions (binomial, p = 0.5)."""
    from math import comb
    n, k = fixed + broken, min(fixed, broken)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def by_category(dfs):
    rows = []
    for name, df in dfs.items():
        g = outcome(df).groupby("category").outcome_correct.agg(["sum", "count"])
        for cat, r in g.iterrows():
            what = "eligibility" if cat in ANSWERABLE else "correct refusal"
            rows.append({"run": name, "category": f"{cat} ({what})", "v": f"{int(r['sum'])}/{int(r['count'])}"})
    return pd.DataFrame(rows).pivot(index="category", columns="run", values="v")


def by_gold_label(dfs):
    rows = []
    for name, df in dfs.items():
        a = df[df.category.isin(ANSWERABLE)]
        for lab in LABELS:
            sub = a[a.gold_eligibility == lab]
            if len(sub):
                rows.append({"run": name, "gold label": lab, "v": f"{int(sub.elig_correct.sum())}/{len(sub)}"})
    return pd.DataFrame(rows).pivot(index="gold label", columns="run", values="v").reindex(
        [l for l in LABELS if l in {r["gold label"] for r in rows}])


def n_verified():
    f = ROOT / "phase3_peft" / "data" / "val.jsonl"
    return sum(bool(json.loads(l).get("verified")) for l in open(f)) if f.exists() else 0


def judge_section(base, lora):
    """Paired Wilcoxon signed-rank test on judge scores (same answers, same judge model)."""
    fb, fl = RES / base / "judge_cache.json", RES / lora / "judge_cache.json"
    if not (fb.exists() and fl.exists()):
        return []
    b, l = json.loads(fb.read_text()), json.loads(fl.read_text())
    ids = sorted(i for i in set(b) & set(l) if b[i]["model"] == l[i]["model"])
    if len(ids) < 5:
        return []
    from scipy.stats import wilcoxon
    x, y = [b[i]["score"] for i in ids], [l[i]["score"] for i in ids]
    up, down = sum(Y > X for X, Y in zip(x, y)), sum(Y < X for X, Y in zip(x, y))
    p = wilcoxon(x, y).pvalue if up + down else 1.0
    return ["", f"## LLM-judge faithfulness ({b[ids[0]]['model']}, {len(ids)} paired answers)", "",
            f"Mean {sum(x) / len(x):.2f} (base) vs {sum(y) / len(y):.2f} (LoRA); LoRA scored higher on {up} answers, "
            f"lower on {down}. Wilcoxon signed-rank p = {p:.3f}"
            + (" (not significant at 5%)." if p >= 0.05 else " (significant at 5%).")]


def val_split_section():
    """Adds phase3_peft/eval_val.py results (held-out val split, adapter on/off) if they exist."""
    f = RES / "val_split_eval.json"
    if not f.exists():
        return []
    d = json.loads(f.read_text())
    if not {"base", "lora"} <= set(d["runs"]):
        return []
    b, l = d["runs"]["base"], d["runs"]["lora"]
    ok_b = {p["id"]: p["pred"] == p["gold"] for p in b["predictions"]}
    ok_l = {p["id"]: p["pred"] == p["gold"] for p in l["predictions"]}
    fixed = sum(ok_l[i] and not ok_b[i] for i in ok_b)
    broken = sum(ok_b[i] and not ok_l[i] for i in ok_b)
    rows = [{"gold label": k, "base": b["per_label"][k], "lora": l["per_label"].get(k, "-")} for k in b["per_label"]]
    rows.append({"gold label": "**all**", "base": f"{b['accuracy']:.3f}", "lora": f"{l['accuracy']:.3f}"})
    return ["", f"## Held-out Phase 3 val split ({d['n']} examples, same prompts as training, adapter on vs off)", "",
            "Retrieval is fixed (each example stores its pipeline prompt), so this isolates the generator. "
            f"Labels are LLM-drafted and cross-checked; {n_verified()} of {d['n']} hand-verified "
            "(`phase3_peft/review_val.py`).", "",
            pd.DataFrame(rows).to_markdown(index=False), "",
            f"Flips: {fixed} fixed, {broken} broken; exact McNemar p = {mcnemar_p(fixed, broken):.4f}."]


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
    p = mcnemar_p(fixed, broken)
    lab = by_gold_label(dfs)
    run_list = ", ".join(f"`{r}` (adapter: {summaries[r].get('adapter')})" for r in runs)
    md = ["# Base vs QLoRA", "",
          f"Runs: {run_list}. "
          "Same retriever, chunks, k and threshold; only the generator weights differ.", "",
          df.to_markdown(index=False, floatfmt=".3f"), "",
          "## Correct outcome by question category", "",
          "Answerable questions (normal, edge) are scored on the eligibility label; out-of-scope and "
          "unanswerable questions on whether the system refused.", "", cat.to_markdown(), "",
          "## Eligibility accuracy by gold label (answerable questions)", "", lab.to_markdown(), "",
          f"## Per-question flips ({fixed} fixed by LoRA, {broken} broken by LoRA)", "",
          f"Exact McNemar test on the {fixed + broken} questions whose outcome changed: p = {p:.3f}. "
          + ("With this few flips the difference in outcomes is **not statistically significant**; "
             "treat the accuracy deltas as indicative only." if p >= 0.05 else
             "The difference in outcomes is significant at the 5% level."), "",
          fl.to_markdown(index=False) if len(fl) else "No outcome flips.", "",
          "![bars](../../docs/figures/base_vs_lora.png)", "",
          "![confusion](../../docs/figures/base_vs_lora_confusion.png)"]
    md += judge_section(args.base, args.lora)
    md += val_split_section()
    (RES / "base_vs_lora.md").write_text("\n".join(md) + "\n")
    print(df.to_string(index=False))
    print(f"\nflips: {fixed} fixed, {broken} broken, McNemar p = {p:.3f} -> eval/results/base_vs_lora.md, docs/figures/base_vs_lora*.png")


if __name__ == "__main__":
    main()
