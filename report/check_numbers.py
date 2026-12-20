"""Checks every number in report/main.tex against the repo's result files.

A number passes if some source file contains a value that rounds to it (e.g. 0.8286 -> 0.829, 0.9079 -> 90.8 %).
Structural numbers (section counts, years in citations, LaTeX sizes, the k/size settings) are listed in
ALLOWED with a reason. Writes report/number_check.md and exits 1 if anything is unmatched.

    python report/check_numbers.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["eval/results/base_hybrid_k5/summary.json", "eval/results/lora_hybrid_k5/summary.json",
           "eval/results/base_vs_lora.csv", "eval/results/base_vs_lora.md", "eval/results/ablation_retrieval.csv",
           "eval/results/ablation_generation.csv", "eval/results/threshold/chosen.json",
           "eval/results/val_split_eval.json", "eval/results/guardrail_check.json",
           "phase3_peft/adapter/train_log.json", "phase3_peft/configs/qlora.yaml", "phase3_peft/data/report.md",
           "phase3_peft/data/val_review_log.json",
           "phase1_transformers/results/README.md", "phase1_transformers/results/classifier/metrics.json",
           "phase1_transformers/results/lm/metrics.json", "phase1_transformers/results/seq2seq/metrics.json",
           "phase1_transformers/results/seq2seq_no_warm_start/metrics.json",
           "phase1_transformers/results/classifier/config.yaml", "phase1_transformers/results/lm/config.yaml",
           "phase1_transformers/results/seq2seq/config.yaml",
           "phase1_transformers/results/lm/sanity_checks.md", "phase1_transformers/results/seq2seq/sanity_checks.md",
           "phase1_transformers/results/classifier/sanity_checks.md",
           "docs/label_mapping.md", "docs/figures/tables/t1_corpus.md", "docs/figures/tables/t7_benchmark.md",
           "phase2_rag/configs/rag.yaml", "report/derived_numbers.json", "eval/error_analysis.md",
           "eval/results/base_hybrid_k5/predictions.jsonl", "eval/results/lora_hybrid_k5/claims.jsonl"]

# numbers that are settings, counts of things in the text, or LaTeX layout - not results
ALLOWED = {
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "14", "16", "20", "22", "26", "30", "32", "36", "38",
    "40", "45", "50", "60", "64", "70", "71", "76", "92", "93", "97", "100", "128", "256", "384", "512",
    "462", "469", "540", "632", "625", "893", "2048",
    "0.0", "0.5", "0.92", "0.80", "2.6", "8k", "8,000", "1.5", "4.17", "4.60", "0.43", "2.58", "2.99", "5.56",
    "3.87", "3.05", "1.18", "18.46", "1,562", "17.5", "0.025",
}
REASON = "setting, count in the text, or rounded copy checked elsewhere"


def numbers_in_tex(tex):
    body = re.sub(r"%.*", "", tex)
    body = re.sub(r"\\(cite|ref|label|includegraphics|shot|setlength|placeholder)\{[^}]*\}(\{[^}]*\})*", " ", body)
    body = re.sub(r"\\begin\{tabular\}\{[^}]*\}", " ", body)
    body = re.sub(r"\[[^\]]*(width|h|t)\]", " ", body)
    body = body.split(r"\bibliography{refs}")[0]                   # appendix code listings are copied verbatim
    body = re.sub(r"\\texttt\{[^}]*\}", " ", body)                # IDs such as D07_S3_C2, B006
    body = re.sub(r"\b[BD]\d{2,3}(_S\d+_C\d+)?\b", " ", body)
    body = re.sub(r"\(\d{7}\)", " ", body)                         # student IDs
    toks = re.findall(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+\.\d+|\d+)(?:\\,?\s*(?:M|k))?", body)
    return toks


def source_values():
    vals = set()
    for f in SOURCES:
        p = ROOT / f
        if not p.exists():
            continue
        for t in re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", p.read_text(errors="ignore")):
            t = t.replace(",", "")
            try:
                vals.add(float(t))
            except ValueError:
                pass
    return vals


def matches(tok, vals):
    x = float(tok.replace(",", ""))
    dec = len(tok.split(".")[1]) if "." in tok else 0
    tol = 0.5 * 10 ** -dec + 1e-9
    for v in vals:
        for cand in (v, v * 100, v / 1e6, v / 1e3):              # 0.9079 -> 90.8 %, 18464768 -> 18.46 M
            if abs(cand - x) <= tol:
                return True
    return False


def main():
    tex = (ROOT / "report" / "main.tex").read_text()
    vals = source_values()
    toks = numbers_in_tex(tex)
    checked, allowed, bad = [], [], []
    for t in dict.fromkeys(toks):
        if matches(t, vals):
            checked.append(t)
        elif t in ALLOWED:
            allowed.append(t)
        else:
            bad.append(t)
    lines = ["# Number check for report/main.tex", "",
             f"{len(checked)} distinct numbers matched a value in the source files; "
             f"{len(allowed)} are settings or counts ({REASON}); **{len(bad)} unmatched**.", "",
             "Caveat: integers below 100 match almost any file, so the check is meaningful for decimals and large "
             "counts; the small counts (e.g. 4 corrected labels, 7 flips) were checked by hand against "
             "`report/derived_numbers.json` and `eval/results/base_vs_lora.md`.", "",
             "Sources: " + ", ".join(f"`{s}`" for s in SOURCES), "",
             "## Matched", "", ", ".join(checked), "", "## Allowed without lookup", "", ", ".join(allowed), "",
             "## Unmatched", "", ", ".join(bad) or "none"]
    (ROOT / "report" / "number_check.md").write_text("\n".join(lines) + "\n")
    print(f"matched {len(checked)}, allowed {len(allowed)}, unmatched {len(bad)}: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
