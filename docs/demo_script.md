# Demo video script (about 4 minutes)

**Setup:** run on Colab (T4, about 2 s per answer) with `python app/gradio_app.py --share`, *after* training the adapter so the Base/LoRA toggle is live. On a laptop CPU each answer takes 10–20 s; close other programs, because the app needs about 7 GB of RAM.

Keep the **Raw JSON + trace** panel closed unless a step says to open it. Say each line while doing the action.

| # | time | action in the UI | what to say |
|---|---|---|---|
| 1 | 0:00 | Show the page | "This is our policy compliance assistant. It answers questions about 26 real refund, warranty, privacy and terms-of-service documents, only from retrieved text, always with citations." |
| 2 | 0:15 | Point at the right-hand controls | "Four controls: Base or fine-tuned LoRA model, hybrid or dense retrieval, how many chunks to retrieve, and claim verification." |
| 3 | 0:25 | Ask **"Can I return opened software to Apple?"** (Base + LoRA, Hybrid, k=5, verify on) | "The verdict card shows the eligibility, the answer, the conditions and the cited chunk ID." |
| 4 | 0:45 | Scroll to **Retrieved chunks** and point at the blue outline and the highlighted sentence | "The cited chunk is outlined. The highlighted sentence is the evidence the claim checker found for this claim." |
| 5 | 1:00 | Point at **Claim check** | "Each sentence of the answer is tested against the cited text with an NLI model. Green means the text entails it." |
| 6 | 1:15 | Ask **"Can I get a refund if I cancel my foodpanda order after the vendor has accepted it?"**, first with **Base**, then switch to **Base + LoRA** and ask again | "The base model says a flat No, although the policy says 'subject to the Platform's sole discretion'. That makes it Conditional. Fine-tuning taught the model to keep exceptions." *(Check the LoRA answer before recording; if it is still No, say so and use a question from the flips table in `eval/results/base_vs_lora.md`.)* |
| 7 | 1:50 | Model **Base**, ask **"How do I return a mattress to IKEA in Germany?"** | "We only have IKEA's US policy. The base model answers anyway and invents a German phone number…" |
| 8 | 2:05 | Point at the red **contradicted** claims | "…and the claim checker catches it: the cited text contradicts these claims. A simple citation-ID check would have passed this answer." |
| 9 | 2:20 | Switch to **Base + LoRA**, ask the same question | "The fine-tuned model was trained on questions whose context doesn't answer them, so it should answer 'Insufficient evidence'." *(Check this before recording.)* |
| 10 | 2:35 | Ask **"Do I have grounds to sue Uber over surge pricing?"** | "Personal legal advice is refused before retrieval. The card says which guardrail fired." |
| 11 | 2:50 | Ask **"What is the capital of Australia?"** | "Out of scope: no chunk is similar enough (the best score is below the 0.745 threshold), so the model isn't even called." |
| 12 | 3:05 | Ask **"Is accidental damage covered by the Samsung mobile warranty?"**, set Retrieval to **Dense only** and **k = 3**, then back to **Hybrid**, **k = 5** | "Retrieval matters. With hybrid search the exclusion clause ('damage caused by accident') is retrieved and the answer is No." *(With dense k = 3 the base model answered Yes in our test; check before recording.)* |
| 13 | 3:30 | Open **Raw JSON + trace** | "Everything is inspectable: the structured JSON, the retrieved IDs, the best similarity score, latency and any guardrail flags. The app calls exactly the same pipeline we evaluated." |
| 14 | 3:45 | End | "The metrics behind this are in the report: retrieval Recall@5 of 0.97, and the Base vs LoRA table." |

**Who presents what** (Video 2 requires everyone to explain their own code):
- Member B demos the app and explains the claim check (`phase2_rag/verify_claims.py`).
- Member C explains the LoRA toggle (`Generator.adapter_on` / `disable_adapter`).
- Member A can open with how the from-scratch Transformers relate to the attention inside Qwen.

**Before recording:**
- Run every question once (this warms up the models) and confirm the answers still match the script, because LoRA outputs depend on your trained adapter.
- Note the exact verdicts you will show.
