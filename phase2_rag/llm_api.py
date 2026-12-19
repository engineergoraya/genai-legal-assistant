"""Small helper for a *drafting* LLM behind an API (benchmark drafts, dev questions, optional judge).

This is NOT the answer model of the assistant (that is Qwen2.5-1.5B in generate.py).
Key lives in .env:  GEMINI_API_KEY=...   (or ANTHROPIC_API_KEY=... for Claude).
"""
import json
import os
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
CLAUDE_MODEL = "claude-opus-5-5"


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    # a Google key pasted as LLM_API_KEY is treated as a Gemini key
    if "GEMINI_API_KEY" not in os.environ and os.environ.get("LLM_API_KEY", "").startswith(("AQ.", "AIza")):
        os.environ["GEMINI_API_KEY"] = os.environ["LLM_API_KEY"]


def provider():
    load_env()
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return None


def _gemini(prompt, temperature, max_tokens, json_mode):
    # Google "Interactions API" (older generateContent models are closed to new keys)
    body = {"model": GEMINI_MODEL, "input": prompt,
            "generation_config": {"temperature": temperature, "max_output_tokens": max_tokens}}
    if json_mode:
        body["input"] = prompt + "\n\nReturn only valid JSON, no markdown fences."
    r = requests.post("https://generativelanguage.googleapis.com/v1beta/interactions", json=body,
                      headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=300)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    out = r.json()
    if out.get("status") != "completed":
        raise RuntimeError(f"interaction status {out.get('status')}")
    return "".join(c.get("text", "") for st in out["steps"] if st["type"] == "model_output"
                   for c in st.get("content", []) if c.get("type") == "text")


def _anthropic(prompt, max_tokens):
    import anthropic
    client = anthropic.Anthropic()
    resp = client.beta.messages.create(
        model=CLAUDE_MODEL, max_tokens=max_tokens,
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        messages=[{"role": "user", "content": prompt}])
    if resp.stop_reason == "refusal":
        raise RuntimeError("model refused")
    return "".join(b.text for b in resp.content if b.type == "text")


MIN_INTERVAL = float(os.environ.get("LLM_MIN_INTERVAL", "4.2"))   # free Gemini tier: 15 requests / minute
_last_call = [0.0]


def complete(prompt, temperature=0.4, max_tokens=8192, json_mode=False, retries=6):
    """Return the model's text. Throttled; retries on rate limits / transient errors."""
    p = provider()
    if p is None:
        raise RuntimeError("No API key: put GEMINI_API_KEY=... (or ANTHROPIC_API_KEY=...) in .env")
    for attempt in range(retries):
        wait = _last_call[0] + MIN_INTERVAL - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        try:
            if p == "gemini":
                return _gemini(prompt, temperature, max_tokens, json_mode)
            return _anthropic(prompt, max_tokens)
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            wait = 5 * 2 ** attempt
            print(f"  API error ({type(e).__name__}: {str(e)[:120]}), retry in {wait}s")
            time.sleep(wait)


def parse_json(text):
    """Parse JSON even if wrapped in ```json fences."""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    return json.loads(text)


if __name__ == "__main__":
    print("provider:", provider())
    print(complete('Return JSON {"ok": true, "model_says": "<one short word>"}', json_mode=True, max_tokens=2048))
