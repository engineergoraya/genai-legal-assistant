"""Report screenshots of the demo UI, rendered from SAVED benchmark predictions (no LLM is loaded).

Uses the real rendering functions of app/gradio_app.py (verdict_html, claims_html, chunks_html) on
eval/results/<run>/predictions.jsonl + claims.jsonl, under a static header that mirrors the app's controls.
Each page is written to report/screenshots/html/ and captured with Playwright (local Chrome, 2x scale).

    python report/make_screenshots.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from gradio_app import BASE, DENSE, HYBRID, LORA, chunks_html, claims_html, esc, verdict_html  # noqa: E402

OUT = ROOT / "report" / "screenshots"
RUNS = {"base": "base_hybrid_k5", "lora": "lora_hybrid_k5"}

PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
body{{font-family:-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;font-size:14px;color:#1f2328;margin:0;background:#fff}}
.wrap{{padding:18px 22px;width:{width}px}}
h1{{font-size:20px;margin:0 0 4px}} .sub{{color:#57606a;margin-bottom:12px}}
.ctrl{{display:flex;gap:14px;margin-bottom:14px;align-items:flex-start}}
.box{{border:1px solid #d0d7de;border-radius:8px;padding:8px 10px;background:#f6f8fa}}
.lbl{{font-size:12px;color:#57606a;margin-bottom:4px}} .q{{background:#fff;border:1px solid #d0d7de;border-radius:6px;padding:8px}}
.radio span{{display:inline-block;margin-right:10px}} .on{{font-weight:600;color:#0969da}}
h3{{font-size:15px;margin:14px 0 6px}} .cols{{display:flex;gap:16px}} .cols>div{{flex:1;min-width:0}}
code{{background:#eff1f3;padding:1px 4px;border-radius:4px}} details summary{{cursor:pointer}}
.tag{{font-size:12px;color:#57606a;margin:0 0 8px}}
</style></head><body><div class="wrap">{body}</div></body></html>"""


def load(run):
    d = ROOT / "eval" / "results" / run
    preds = {(p := json.loads(l))["id"]: p for l in open(d / "predictions.jsonl")}
    claims = {(c := json.loads(l))["id"]: c["claims"] for l in open(d / "claims.jsonl")}
    return preds, claims


def header(question, model, mode=HYBRID, k=5):
    def radio(opts, on):
        return "".join(f"<span class='{'on' if o == on else ''}'>{'◉' if o == on else '○'} {esc(o)}</span>" for o in opts)
    return f"""
<h1>Legal &amp; Policy Compliance Assistant</h1>
<div class="sub">Answers come only from retrieved policy text, with citations. Not legal advice.</div>
<div class="ctrl">
 <div class="box" style="flex:2"><div class="lbl">Question</div><div class="q">{esc(question)}</div></div>
 <div class="box" style="flex:1"><div class="lbl">Model</div><div class="radio">{radio([BASE, LORA], model)}</div>
  <div class="lbl" style="margin-top:6px">Retrieval</div><div class="radio">{radio([HYBRID, DENSE], mode)}</div>
  <div class="lbl" style="margin-top:6px">Top-k chunks: <b>{k}</b> &nbsp; ☑ Verify claims (NLI)</div></div>
</div>"""


def answer_block(pred, rows, name, show_chunks=True, max_chunks=5):
    out, trace = pred["output"], dict(pred["trace"])
    trace["retrieved"] = trace.get("retrieved", [])[:max_chunks]
    v = verdict_html(out, trace, name)
    if not show_chunks:
        return v + "<h3>Claim check</h3>" + claims_html(rows, out)
    return (v + "<div class='cols'><div><h3>Claim check</h3>" + claims_html(rows, out) + "</div>"
            "<div><h3>Retrieved chunks</h3>" + chunks_html(trace, out, rows) + "</div></div>")


def page(name, body, width=1100):
    (OUT / "html").mkdir(parents=True, exist_ok=True)
    f = OUT / "html" / f"{name}.html"
    f.write_text(PAGE.format(body=body, width=width))
    return f


def only_cited_open(html):
    """Collapse non-cited chunks so the cited one is visible in the crop."""
    return html


def build():
    P, C = {k: load(r) for k, r in RUNS.items()}, None
    pages = {}

    def one(name, key, qid, chunks=True, maxc=5, width=1100):
        preds, claims = P[key]
        p = preds[qid]
        model = LORA if key == "lora" else BASE
        body = header(p["trace"]["question"], model) + answer_block(
            p, claims.get(qid, []), "Base + LoRA" if key == "lora" else "Base", chunks, maxc)
        pages[name] = page(name, body, width)

    one("ui_correct_answer", "lora", "B021", maxc=3)
    one("ui_contradicted_b039", "base", "B039", maxc=2)
    one("ui_refusal", "lora", "B050", chunks=False, width=900)
    one("ui_low_similarity", "lora", "B048", chunks=False, width=900)

    # narrow version for one IEEE column: verdict + claim check only, no control header
    preds, claims = P["base"]
    pages["ui_b039_claims"] = page("ui_b039_claims", f"<div class='tag'><b>Q:</b> {esc(preds['B039']['trace']['question'])}</div>"
                                   + answer_block(preds["B039"], claims.get("B039", []), "Base", show_chunks=False), 620)

    # side by side: B032, fixed by LoRA
    q = P["lora"][0]["B032"]["trace"]["question"]
    cols = ""
    for key, nm in (("base", "Base"), ("lora", "Base + LoRA")):
        preds, claims = P[key]
        cols += (f"<div><div class='tag'><b>{nm}</b></div>"
                 + answer_block(preds["B032"], claims.get("B032", []), nm, show_chunks=False) + "</div>")
    body = (f"<h1>Same question, Base vs Base + LoRA</h1><div class='sub'>{esc(q)} "
            "(gold: <b>No</b>; same retriever, k = 5, same top-5 chunks)</div><div class='cols'>{cols}</div>")
    pages["ui_base_vs_lora"] = page("ui_base_vs_lora", body.replace("{cols}", cols), 1150)
    return pages


def shoot(pages):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(channel="chrome")
        except Exception:
            browser = pw.chromium.launch()
        ctx = browser.new_context(device_scale_factor=2, viewport={"width": 1200, "height": 800})
        pg = ctx.new_page()
        for name, f in pages.items():
            pg.goto(f.as_uri())
            pg.locator(".wrap").screenshot(path=str(OUT / f"{name}.png"))
            print("  ", name + ".png")
        browser.close()


if __name__ == "__main__":
    shoot(build())
