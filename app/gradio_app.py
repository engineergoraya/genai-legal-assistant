"""Gradio demo: Legal & Policy Compliance Assistant.

Controls: model (Base / Base + LoRA), retrieval (Hybrid BM25+dense / Dense only), top-k slider,
          claim verification (NLI) on/off.
Shows:    verdict card, claim-by-claim check, retrieved chunks (cited ones highlighted, evidence sentences marked),
          raw JSON + pipeline trace.

One copy of Qwen is loaded. If phase3_peft/adapter exists it is attached once, and "Base" simply switches the
LoRA update off (peft disable_adapter) -> same weights, no second model in memory.

Run:  python app/gradio_app.py                 # http://127.0.0.1:7860
      python app/gradio_app.py --share         # public link (Colab)
      python app/gradio_app.py --adapter phase3_peft/adapter_r8
"""
import argparse
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase2_rag"))
import compat  # noqa: E402,F401
import gradio as gr  # noqa: E402

from generate import Generator  # noqa: E402
from pipeline import RAG, load_cfg  # noqa: E402

BASE, LORA = "Base (Qwen2.5-1.5B-Instruct)", "Base + LoRA (fine-tuned)"
HYBRID, DENSE = "Hybrid (BM25 + dense, RRF)", "Dense only (bge-small)"
EXAMPLES = [
    "Can I return opened software to Apple?",
    "Can I get a refund if I cancel my foodpanda order after the vendor has accepted it?",
    "Is accidental damage covered by the Samsung mobile warranty?",
    "Can Spotify always fulfill a request to delete my personal data?",
    "Can I exchange an item at Hush Puppies if the color looks different due to screen lighting?",
    "How do I return a mattress to IKEA in Germany?",
    "Do I have grounds to sue Uber over surge pricing?",
    "What is the capital of Australia?",
]
COLORS = {"Yes": "#1a7f37", "No": "#cf222e", "Conditional": "#bf8700", "Insufficient evidence": "#6e7781"}
CLAIM_COLORS = {"supported": "#1a7f37", "contradicted": "#cf222e", "unsupported": "#bf8700",
                "supported_by_uncited": "#8250df"}
CLAIM_TEXT = {"supported": "supported", "contradicted": "contradicted", "unsupported": "not supported",
              "supported_by_uncited": "supported, but by an uncited chunk"}


class State:
    """Lazily loaded heavy objects, shared by all requests."""

    def __init__(self, adapter):
        self.cfg = load_cfg()
        self.adapter = adapter if adapter and (ROOT / adapter).exists() else None
        self.gen = None
        self.retrievers = {}
        self.verifier = None

    def rag(self, mode, k, use_lora):
        if self.gen is None:
            self.gen = Generator(self.cfg["llm"], str(ROOT / self.adapter) if self.adapter else None)
        self.gen.adapter_on = bool(use_lora and self.adapter)
        if mode not in self.retrievers:                     # one RAG (index + embedder) per retrieval mode
            self.retrievers[mode] = RAG(mode=mode, generator=self.gen)
        r = self.retrievers[mode]
        r.k = k
        return r

    def claims(self):
        if self.verifier is None:
            from verify_claims import ClaimVerifier
            self.verifier = ClaimVerifier()
        return self.verifier


# ------------------------------------------------------------------ rendering
def esc(s):
    return html.escape(str(s))


def verdict_html(out, trace, model_name):
    col = COLORS.get(out["eligibility"], "#6e7781")
    conds = "".join(f"<li>{esc(c)}</li>" for c in out.get("conditions", []))
    cites = " ".join(f"<code>{esc(c)}</code>" for c in out.get("citations", [])) or "<i>none</i>"
    note = ""
    if trace.get("fallback"):
        why = {"personal_legal_advice": "refused before retrieval: personal legal advice",
               "low_similarity": f"no chunk similar enough (best {trace.get('best_score')} &lt; threshold "
                                 f"{trace.get('threshold')}), model not called",
               "invalid_json": "model output was not valid JSON after one repair"}.get(trace["fallback"], trace["fallback"])
        note = f"<div style='margin-top:8px;color:#6e7781'>Guardrail: {why}</div>"
    flags = f"<div style='color:#6e7781'>flags: {esc(', '.join(trace['flags']))}</div>" if trace.get("flags") else ""
    return f"""
<div style="border:1px solid #d0d7de;border-radius:10px;padding:16px">
  <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
    <span style="background:{col};color:white;padding:4px 12px;border-radius:14px;font-weight:600">{esc(out['eligibility'])}</span>
    <span style="color:#57606a">intent: {esc(out['question_intent'])}</span>
    <span style="color:#57606a">· {esc(model_name)} · {trace.get('latency_s', '?')} s</span>
  </div>
  <p style="font-size:1.05em;margin:12px 0">{esc(out['answer'])}</p>
  {'<b>Conditions / exceptions</b><ul>' + conds + '</ul>' if conds else ''}
  <div><b>Citations:</b> {cites}</div>
  {note}{flags}
  <div style="margin-top:10px;font-size:.85em;color:#6e7781">{esc(out.get('disclaimer', ''))}</div>
</div>"""


def claims_html(rows, out):
    if not rows:
        reason = ("no claims to check (refusal / insufficient evidence)" if out["eligibility"] == "Insufficient evidence"
                  or not out.get("citations") else "no checkable sentences")
        return f"<div style='color:#6e7781'>{reason}</div>"
    n_ok = sum(r["label"] == "supported" for r in rows)
    head = (f"<div style='margin-bottom:6px'><b>{n_ok}/{len(rows)} claims supported by the cited text</b> "
            f"(NLI: cross-encoder/nli-deberta-v3-base)</div>")
    body = ""
    for r in rows:
        c = CLAIM_COLORS[r["label"]]
        ev = (f"<div style='font-size:.85em;color:#57606a;margin-top:2px'>{esc(r['chunk'])}: “{esc(r['evidence'][:260])}”</div>"
              if r.get("evidence") else "")
        body += (f"<div style='border-left:4px solid {c};padding:4px 10px;margin:6px 0'>"
                 f"<span style='color:{c};font-weight:600'>{CLAIM_TEXT[r['label']]}</span> "
                 f"<span style='color:#6e7781;font-size:.85em'>(entail {r['entail']:.2f}, contra {r['contra']:.2f})</span>"
                 f"<div>{esc(r['claim'])}</div>{ev}</div>")
    return head + body


def chunks_html(trace, out, claim_rows):
    if not trace.get("retrieved"):
        return "<div style='color:#6e7781'>No retrieval (refused before search).</div>"
    cited = set(out.get("citations", []))
    marks = {}                                              # chunk_id -> evidence snippets to highlight
    for r in claim_rows or []:
        if r.get("evidence") and r.get("chunk") and len(r["evidence"]) < 600:
            marks.setdefault(r["chunk"], []).append((r["evidence"], CLAIM_COLORS[r["label"]]))
    parts = []
    for rank, h in enumerate(trace["retrieved"], 1):
        text = esc(" ".join(h["text"].split()))            # same whitespace as the NLI premises
        for ev, col in marks.get(h["chunk_id"], []):
            e = esc(" ".join(ev.split()))
            if e in text:
                text = text.replace(e, f"<mark style='background:{col}22;border-bottom:2px solid {col}'>{e}</mark>")
        border = "2px solid #0969da" if h["chunk_id"] in cited else "1px solid #d0d7de"
        tag = " <span style='color:#0969da;font-weight:600'>· cited</span>" if h["chunk_id"] in cited else ""
        parts.append(f"""
<details {'open' if h['chunk_id'] in cited else ''} style="border:{border};border-radius:8px;padding:8px 12px;margin:6px 0">
  <summary><b>#{rank} {esc(h['chunk_id'])}</b>{tag} — {esc(h['company'])} · {esc(h['section_title'])}
    <span style="color:#6e7781">(rrf {h['score']:.4f}, cosine {h['dense_score']:.3f})</span></summary>
  <div style="margin-top:8px;line-height:1.5">{text}</div>
</details>""")
    return "".join(parts)


# ------------------------------------------------------------------ app
def build(state):
    lora_ok = state.adapter is not None

    def run(question, model, mode, k, verify):
        if not question.strip():
            return "", "", "", {}
        use_lora = model == LORA
        rag = state.rag("hybrid" if mode == HYBRID else "dense", int(k), use_lora)
        res = rag.answer(question.strip())
        out, trace = res["output"], res["trace"]
        rows = state.claims().verify(out, trace["retrieved"]) if verify else []
        name = "Base + LoRA" if use_lora else "Base"
        raw = {"output": out, "claims": rows,
               "trace": {k_: v for k_, v in trace.items() if k_ != "retrieved"} |
                        {"retrieved": [r["chunk_id"] for r in trace["retrieved"]]}}
        claims = claims_html(rows, out) if verify else "<div style='color:#6e7781'>Claim check off.</div>"
        return verdict_html(out, trace, name), claims, chunks_html(trace, out, rows), raw

    with gr.Blocks(title="Policy Compliance Assistant") as demo:
        gr.Markdown("# Legal & Policy Compliance Assistant\n"
                    "Ask about refunds, warranties, privacy or terms of service of the 26 policies in the corpus. "
                    "Answers come **only** from retrieved policy text, with citations. *Not legal advice.*")
        with gr.Row():
            with gr.Column(scale=2):
                q = gr.Textbox(label="Question", lines=2, placeholder="e.g. Can I return opened software to Apple?")
                gr.Examples(EXAMPLES, inputs=q, label="Examples")
                btn = gr.Button("Ask", variant="primary")
            with gr.Column(scale=1):
                model = gr.Radio([BASE, LORA] if lora_ok else [BASE], value=LORA if lora_ok else BASE, label="Model",
                                 info=None if lora_ok else "No adapter found at phase3_peft/adapter "
                                                           "(train it in notebooks/phase3_colab.ipynb).")
                mode = gr.Radio([HYBRID, DENSE], value=HYBRID, label="Retrieval")
                k = gr.Slider(1, 10, value=state.cfg["top_k"], step=1, label="Top-k chunks")
                verify = gr.Checkbox(value=True, label="Verify each claim against the cited text (NLI)")
        verdict = gr.HTML()
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Claim check")
                claims = gr.HTML()
            with gr.Column():
                gr.Markdown("### Retrieved chunks")
                chunks = gr.HTML()
        with gr.Accordion("Raw JSON + pipeline trace", open=False):
            raw = gr.JSON()
        ins, outs = [q, model, mode, k, verify], [verdict, claims, chunks, raw]
        btn.click(run, ins, outs)
        q.submit(run, ins, outs)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="phase3_peft/adapter")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    st = State(a.adapter)
    print("LoRA adapter:", st.adapter or "none (Base only)")
    build(st).launch(server_port=a.port, share=a.share)
