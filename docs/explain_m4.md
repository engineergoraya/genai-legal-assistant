# Milestone 4: demo app and claim-level citation check, explained

**Owner:** Member B (app), with C (LoRA toggle)
**Code:** `app/gradio_app.py`, `phase2_rag/verify_claims.py`, the `adapter_on` switch in `phase2_rag/generate.py`
**Bonus marks targeted:** hybrid BM25 search (+4, done in M2), Gradio UI (+3), claim-level citation check (+3)

## 1. What the app does

```
question ─► [guardrail: legal advice?] ─► retrieve top-k (Hybrid or Dense) ─► [guardrail: best cosine ≥ 0.745?]
         ─► Qwen2.5-1.5B (Base, or Base + LoRA) ─► JSON verdict ─► pydantic + citation check
         ─► NLI claim check (optional) ─► UI: verdict card │ claim-by-claim table │ retrieved chunks │ raw trace
```

The app adds **no new answering logic**. It calls the same `RAG.answer()` used by the evaluation, so what you see in the demo is exactly what was measured. Controls:

| control | what changes in the code |
|---|---|
| Model: Base / Base + LoRA | `Generator.adapter_on`. One Qwen is loaded with the adapter attached; Base runs inside `model.disable_adapter()`, so the LoRA update B·A is switched off |
| Retrieval: Hybrid / Dense | uses a different `RAG` object (one per mode, built once and cached) |
| Top-k slider (1–10) | `rag.k` |
| Verify claims | runs `ClaimVerifier.verify(output, retrieved)` after the answer |

Why we don't load two models: Base and LoRA share 1.54B frozen weights and differ only in the 18M LoRA parameters. Toggling the adapter gives an exact Base vs LoRA comparison on identical weights, and halves the memory (about 6 GB instead of 12 GB in fp32 on a laptop CPU).

**What the UI shows:**
- **Verdict card:** a coloured eligibility badge, the answer, the conditions, the citations and the disclaimer. If a guardrail fired, it says which one and why, for example "best 0.729 < threshold 0.745, model not called".
- **Claim check:** each claim with its label, entailment and contradiction scores, and the evidence sentence.
- **Retrieved chunks:** rank, RRF score and cosine. Cited chunks are outlined in blue and expanded; the evidence sentence the NLI model used is highlighted in the claim's colour.
- **Raw JSON plus the trace:** latency, best score, flags and the retrieved IDs.

## 2. Why a claim-level check is needed

The Phase 2 citation check only verifies that each cited ID was among the retrieved chunks. That catches made-up IDs but not made-up *content*. The error analysis has two clear examples:

- **B032 (Hush Puppies):** the answer says "Yes, you can exchange…", citing the right chunk, which says "products cannot be exchanged for this reason". The ID check passes.
- **B039 (IKEA Germany):** the answer invents a phone number and cites D06_S4_C1, which contains no phone number. The ID check passes.

A claim check asks a different question: **does the cited text actually entail each sentence of the answer?**

## 3. How `verify_claims.py` works

1. **Split the answer into claims:** each sentence of `answer` (split at `. ! ? ;`), plus each item of `conditions`. Each claim is cleaned first: a leading Yes/No, chunk IDs and "According to the policy," are removed. Refusals and "Insufficient evidence" answers have nothing to verify.
2. **Build premises from every cited chunk:** the whole chunk, each sentence, and each pair of consecutive sentences. Sentences are split after `. ! ? ;` and before list markers such as `(a)` and `(iv)`, because warranty exclusion lists are otherwise one long sentence.
   - Short premises give sharper NLI scores.
   - The whole chunk handles claims that combine information from across the chunk.
3. **Score every (premise, claim) pair** with the NLI cross-encoder `cross-encoder/nli-deberta-v3-base`, which outputs P(entailment), P(contradiction) and P(neutral) and was trained on SNLI + MultiNLI. Take the maximum over premises.
4. **Label each claim:**
   - **contradicted** (answer sentences only): a *whole* cited chunk gives P(contradiction) ≥ 0.5, higher than that chunk's P(entail)
   - **supported:** otherwise, max P(entail) ≥ 0.5 over the cited premises; the best single sentence is shown as evidence
   - **supported_by_uncited:** not supported by the cited chunks, but entailed by another retrieved chunk. The fact is grounded, but the *citation* is wrong.
   - **unsupported:** none of the above (a possible hallucination)

**Metrics** (`--run <name>` adds them to that run's `summary.json`):
- `claim_supported_rate`, `claim_contradicted_rate`, `claim_unsupported_rate`, `claim_wrong_citation_rate`: each is a share of all claims.
- `answers_fully_supported`: the share of checked answers whose claims are *all* supported.

### How the labelling rule was chosen (tuned on the base run, then fixed)

Our first rule checked "supported" first, using any premise, so B032 passed: the *general* clause "products can be exchanged within 15 days" entails the answer. Letting contradiction win instead, over any premise, made things much worse. 53% of all claims and **12 of 19 correctly answered questions** were flagged, because single sentences about *another* detail of the same policy look contradictory to an NLI model.

We compared five rules on the base run (58 claims from 38 answers). As a rough proxy we used whether the answer's eligibility was correct. The final rule:

- **Contradiction is judged on whole chunks only.** Sentence windows are used only to find *support*.
- **Conditions can only be supported or unsupported.** They are noun phrases like "(i) the use of a third-party charger…", not statements.
- **Claims are cleaned first:** "No, according to the policy [D02_S2_C1], you cannot…" becomes "You cannot…".

**Results on `base_hybrid_k5`** (`eval/results/base_hybrid_k5/claims.jsonl`, metrics in `summary.json`):

| | value |
|---|---|
| claims checked (38 answers) | 58 |
| supported | 62.1 % (33 of 36 with a single highlighted sentence as evidence) |
| contradicted | 10.3 % |
| unsupported | 27.6 % (including 3.4 % supported only by an uncited chunk) |
| answers with every claim supported | 52.6 % |
| answers flagged: wrongly answered / negative questions | 13 / 19 |
| answers flagged: correctly answered questions | 5 / 19 |

**Answers flagged "contradicted"** (3):
- **B039 (IKEA Germany):** the invented phone number gets contradiction 1.00. A real catch.
- **B034 (Airbnb fees):** "you can typically get a refund", where the gold label is Conditional. A real catch.
- **B031 (Daraz):** a false positive.

**Misses and false flags we report honestly:**
- **B032 is not caught.** The whole chunk entails the general rule (0.96) and its contradiction score is low, so the exception sentence is drowned out.
- **B002** ("can't return after 20 days" vs "within 14 days") is *unsupported*, not contradicted, because NLI does no arithmetic.
- **B001** is unsupported, because the button wording is paraphrased.

**Takeaway:** the checker is a **flagging aid** for a human reviewer. 72% of flagged answers were wrong vs 30% of unflagged ones, so a flag makes an error about 2.4× more likely; it is not a judge.

**Why a cross-encoder rather than embeddings?** Cosine similarity says two texts are *about* the same thing. "You can exchange it" and "you cannot exchange it" are almost identical in embedding space. An NLI cross-encoder reads both texts together with full attention between them, so it can see the negation. That difference is exactly what B032 needs.

**Known limits** (say these in the viva):
- **Paraphrase and implied conditions:** "within 14 days" in the answer vs "fourteen calendar days" in the text usually works. A claim that combines two facts from different chunks can come out as *unsupported* even when it is true.
- **Truncation:** inputs are capped at 512 tokens, but our chunks are about 256 bge tokens, so whole-chunk premises fit.
- **Threshold:** 0.5 is the natural decision boundary of a softmax classifier, not a tuned value.
- **The checker only reports.** It flags problems but does not rewrite the answer. A production system could drop or regenerate unsupported claims.

## 4. Commands

```bash
python app/gradio_app.py                          # http://127.0.0.1:7860 (Base only until phase3_peft/adapter exists)
python app/gradio_app.py --share                  # public link (Colab)
python phase2_rag/verify_claims.py --demo         # B032, B039, B001 from the base run
python phase2_rag/verify_claims.py --run base_hybrid_k5     # claim metrics for a whole run
python phase2_rag/verify_claims.py --run lora_hybrid_k5     # after the Colab run, then:
python eval/compare_base_vs_lora.py                         # table now includes the NLI claim rows
```

The first question takes about 20 s on a laptop CPU, because Qwen, the index and the NLI model load on demand. After that, each answer takes about 8–15 s on CPU and about 2 s on a T4.

## 5. Viva questions

**Q1. Why is the Base/LoRA switch done with `disable_adapter()` instead of loading two models?**
Both share the same frozen weights; LoRA only adds (α/r)·B·A x. Switching the adapter off gives exactly the base model's output with one copy in memory, and it guarantees the comparison differs only in the adapter.

**Q2. What is the difference between the ID citation check and the claim check?**
- The ID check is a set test: cited ⊆ retrieved. It catches invented chunk IDs.
- The claim check is semantic: does the cited *text* entail each claim? It catches wrong polarity (B032), invented facts (B039) and citations pointing at the wrong chunk.

**Q3. Why NLI and not cosine similarity for verification?**
Cosine similarity measures topic overlap. A sentence and its negation have nearly the same embedding. NLI is trained to tell entailment, contradiction and neutral apart, and the cross-encoder lets every token of the claim attend to every token of the premise.

**Q4. Why split chunks into sentence windows?**
An NLI model's confidence drops when the premise is long and mostly irrelevant. One or two sentences that contain the fact give a sharp entailment score; the whole chunk is kept as a premise for claims that need more context.

**Q5. What does "supported_by_uncited" tell you?**
The claim is true according to a chunk the system retrieved, but the model cited a different chunk. The answer is grounded, but the citation is wrong, which is a citation-precision error rather than a hallucination.

**Q6. Where can the claim checker be wrong?**
- False "unsupported" when a claim paraphrases heavily or merges facts from several chunks.
- False "supported" when the NLI model over-generalises, for example "30 days" vs "30 business days".
- It also trusts the corpus text: if the policy itself is ambiguous, the checker can't settle that.
