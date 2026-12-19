"""Generation with an open-weights LLM (Qwen2.5-1.5B-Instruct) from retrieved context only.

The prompt gives the model the numbered context chunks and asks for ONE JSON object:
  {question_intent, eligibility, answer, conditions, citations, disclaimer}
Greedy decoding (do_sample=False) so runs are reproducible.

`--adapter path` loads a LoRA adapter on top of the base model (Phase 3).
"""
import time

import torch

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DISCLAIMER = "This is general information from the company's published policy, not legal advice."

SYSTEM_PROMPT = f"""You are a consumer-policy assistant. You answer questions about refund/return policies, \
warranties, privacy policies and terms of service, using ONLY the policy excerpts given in the user message.

Rules:
1. Use only the excerpts. Never use outside knowledge. If the excerpts do not answer the question, \
set "eligibility" to "Insufficient evidence" and "citations" to [].
2. "eligibility" must be one of:
   - "Yes": the policy clearly allows it / the statement is true.
   - "No": the policy clearly does not allow it / the statement is false.
   - "Conditional": it is allowed only under conditions, time limits or exceptions; list them in "conditions".
   - "Insufficient evidence": the excerpts do not say.
3. "citations" lists the IDs (like D07_S3_C2) of the excerpts that support the answer. Copy IDs exactly; \
cite only IDs shown in the excerpts.
4. "conditions" lists every condition, time limit or exception from the excerpts that applies (empty list if none).
5. "question_intent" is one of: Refund, Privacy, Warranty, Liability, Other.
6. Keep "answer" short (1-3 sentences), in plain English, and name the company.
7. Reply with ONE JSON object and nothing else, exactly with these keys:
{{"question_intent": "...", "eligibility": "...", "answer": "...", "conditions": ["..."], "citations": ["..."], \
"disclaimer": "{DISCLAIMER}"}}"""


def format_context(hits):
    blocks = []
    for h in hits:
        blocks.append(f'[{h["chunk_id"]}] {h["company"]} - {h["doc_type"]} ({h["country"]}) - '
                      f'{h["section_title"]}\n{h["text"]}')
    return "\n\n".join(blocks)


def build_messages(question, hits):
    user = f"Policy excerpts:\n\n{format_context(hits)}\n\nQuestion: {question}\n\nReturn the JSON object."
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32          # MPS is broken on this macOS (see README); CPU works everywhere


class Generator:
    def __init__(self, model_name=MODEL_NAME, adapter=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device, dtype = pick_device()
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.has_adapter = bool(adapter)
        self.adapter_on = bool(adapter)          # demo toggle: False -> same weights without the LoRA update
        self.name = model_name + (f" + LoRA({adapter})" if adapter else "")
        print(f"loaded {self.name} on {self.device} in {time.time() - t0:.0f}s")

    @torch.no_grad()
    def chat(self, messages, max_new_tokens=400):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt").to(self.device)          # input_ids (1, T)
        if self.has_adapter and not self.adapter_on:
            with self.model.disable_adapter():                              # h = W x  (B A switched off)
                out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.eos_token_id)
        else:
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)   # (1, T + new)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
