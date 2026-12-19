# Error analysis

All cases below come from the default Phase 2 run `base_hybrid_k5`: Qwen2.5-1.5B-Instruct, hybrid retrieval, k = 5, threshold 0.745, run on CPU. Predictions are in `eval/results/base_hybrid_k5/predictions.jsonl`, with per-question scores in `per_question.csv`. Retrieval scores are bge cosine similarities.

Where the errors are, out of 50 questions:

| | count | where |
|---|---|---|
| Answerable questions with the wrong eligibility | 19 / 38 | 18 are edge questions, 1 is normal |
| Gold Conditional, predicted Yes or No | 14 / 14 | the base model never outputs Conditional |
| Negative questions answered instead of refused | 3 / 12 | B039, B041, B042 (all unanswerable) |
| Answerable questions refused (false fallback) | 3 / 38 | B007, B027, B030 (best score 0.72–0.73) |

Retrieval itself is strong: Recall@5 is 0.974, and in 16 of the 19 eligibility errors the gold chunk was ranked first. **Most failures happen in generation, not retrieval.** That is why Phase 3 fine-tunes the generator rather than the retriever.

---

## Case 1: exceptions flattened to a hard "No" (B023; the same pattern in B017, B011, B016, B022)

**Question:** "Can I get a refund if I cancel my foodpanda order after the vendor has accepted it?"
**Gold:** `Conditional`. In general no, but foodpanda may refund "subject to the Platform's sole discretion".
**Retrieved:** D23_S9_C4 (gold, rank 1, cosine 0.880), D23_S9_C3, D23_S9_C2, D04_S3_C1, D23_S15_C5.

**Output:**
```json
{"eligibility": "No",
 "answer": "... if you cancel an Order after it has been accepted by the Vendor, you understand that no refunds will be issued to you, subject to the Platform's sole discretion.",
 "conditions": [], "citations": ["D23_S9_C4"]}
```

**What went wrong:** the answer text quotes the exception ("subject to the Platform's sole discretion"), yet the label is `No` and `conditions` is empty. B017 (Spotify data deletion) is the same: the policy lists four situations in which deletion is refused, and the model outputs `No` with only one of them as a condition. The missed-exception rate (0.588) comes almost entirely from this pattern.

**Root cause:** the generator, not retrieval or prompting.
- A 1.5B instruct model maps the yes/no wording of the question onto a yes/no label.
- The system prompt defines Conditional ("allowed only if conditions are met"), but the model never chose it in 14 cases.
- A key-order experiment (reasoning first) made the JSON worse, not the labels.
- This is a behaviour gap that examples can teach and instructions alone could not. Phase 3 therefore gives the training set a 30% share of conditional questions, each target listing every condition.

## Case 2: polarity inversion despite perfect retrieval (B032)

**Question:** "Can I exchange an item at Hush Puppies if the color looks slightly different in person due to screen lighting?"
**Gold:** `No`. The chunk says: "...the exact color or texture of the final item may slightly vary from what is seen on screen, therefore **products cannot be exchanged for this reason**."
**Retrieved:** D04_S1_C1 (gold, rank 1, cosine 0.798).

**Output:**
```json
{"eligibility": "Yes",
 "answer": "Yes, you can exchange an item at Hush Puppies if the color looks slightly different in person due to screen lighting.",
 "citations": ["D04_S1_C1"]}
```

**What went wrong:** the answer restates the question as a statement and says the opposite of the cited text. The citation is "correct" (it is the gold chunk), so citation precision does not catch this error. Only eligibility accuracy, the LLM judge and an NLI claim check would.

**Root cause:**
- The small model copies the question's wording.
- The chunk mentions "exchanged" in two places, and the general clause ("can be exchanged ... within 15 days") comes before the specific exception.
- The model follows the general rule and misses the specific override.

**Fixes:**
- Phase 3 multi-clause training examples, where the answer depends on an exception later in the chunk.
- The claim-level NLI check in Milestone 4, which would flag "you can exchange" as contradicted by D04_S1_C1.

## Case 3: false fallback, where the answer was split across a chunk boundary (B007)

**Question:** "Can I return a damaged J. item if I submit photos after four days?"
**Gold:** `No`. Evidence of damage must be provided "within 03 days of delivery" (in D07_S1_C2).
**Retrieved:** D07_S1_C1 (0.729), D01_S14_C1, D09_S35_C1, D01_S17_C1, D01_S1_C1. **The gold chunk D07_S1_C2 is not in the top 5.**
**Output:** the safe fallback, `Insufficient evidence` (flag `low_similarity`: best score 0.729 < 0.745).

**What went wrong:** the system refused a question the corpus answers.

**Root causes (retrieval and guardrail, not the generator):**
1. **Chunking.** The J. page's return rules fell into chunk C1 and the damaged-item note ("Please Note: ... images or videos ... within 03 days") into C2. C2 opens with an exclusions list about inner-wear and wooden boxes, which dilutes its embedding.
2. **Vocabulary mismatch.** The question says "photos" and "four days". The text says "images or videos" and "03 days". BM25 cannot match "03" with "four", and the dense score is pulled down too.
3. **One global threshold.** 0.745 was tuned on the dev split to balance false fallbacks against false answers. B007, B027 and B030 all sit at 0.72–0.73, just below it.

**What would fix it:** smaller or overlapping chunks for short FAQ-style pages, query expansion, or a threshold on the hybrid score instead of the dense score. Fine-tuning cannot fix it, because the model never sees the question. This case should look the same in the base and LoRA runs. That makes it a good viva example of why errors must be attributed to the right component.

## Case 4: hallucinated contact details on an unanswerable question (B039)

**Question:** "How do I return a mattress to IKEA in Germany?"
**Gold:** `Insufficient evidence`. The corpus only has IKEA's **US** return policy.
**Retrieved:** D06_S4_C1 (0.764), D06_S4_C2, D06_S2_C1, D06_S1_C1, D06_S3_C1. All are IKEA US.

**Output:**
```json
{"eligibility": "Yes",
 "answer": "To return a mattress to IKEA in Germany, follow these steps:\n\n1. Contact IKEA Customer Support at +49 30 20 20 20 20.\n2. Provide your order number and proof of purchase. ...",
 "citations": ["D06_S4_C1"]}
```

**What went wrong:** the phone number "+49 30 20 20 20 20" appears nowhere in the corpus; the model invented it. It still cites D06_S4_C1, so the citation check passes, because that check only verifies that the cited ID was in the context. B041 (foodpanda Singapore) and B042 (Zong roaming refunds) are the same kind of failure: the topic is right but the jurisdiction or scope is wrong.

**Root causes:**
1. **The similarity guardrail measures topic, not jurisdiction.** "IKEA mattress return" matches the US policy well (0.764 > 0.745), so the question passes.
2. **Nothing in the pipeline checks the country.** Each chunk's metadata has `country` = US, but nothing compares it with the "Germany" in the question.
3. **The generator fills gaps from its pre-training** instead of saying the context doesn't cover the question.

**Fixes:**
- Phase 3 trains on unanswerable questions (20% of the set) whose retrieved context is related but does not answer them. The target is `Insufficient evidence`.
- Milestone 4's claim-level NLI check would mark the phone-number claim as unsupported.
- A country-metadata filter would be a cheap rule-based extra.

## Case 5: the label disagrees with the answer text (B019)

**Question:** "Are service and experience bookings on Airbnb governed by the standard cancellation policy for homes?"
**Gold:** `No`. "Services and Experiences Reservations are governed by the Refund Policy for Services and Experiences" (D19_S8_C1).
**Retrieved:** D19_S1_C2, D19_S22_C2, D19_S8_C1 (gold, rank 3), D19_S22_C1, D19_S35_C2.

**Output:**
```json
{"eligibility": "Yes",
 "answer": "Service and Experience listings are governed by their own specific cancellation policies, which differ from those for home listings.",
 "citations": ["D19_S22_C2"]}
```

**What went wrong:** the answer text is correct; it says they have their own policies. The label `Yes` answers a different question, something like "is there a policy for them?". The citation is also not the gold chunk, although D19_S22_C2 does support the statement.

**Root cause:**
- `eligibility` is meant to answer *the user's question*, but the base model reads it as a confidence or "found it" flag.
- Questions of the form "Is X governed by Y?" invite this confusion.

**Fix:** fine-tuning targets in which the label and the answer text always agree. Phase 3's cross-check stage drops any target whose label an independent second pass disagrees with.

---

## Fixed during Milestone 2 (kept for the record)

**B013, a repair that changed the content.** Qwen's first output had a JSON syntax error (an unescaped quote). The original repair prompt ("fix this JSON") made the model regenerate the answer, and the regenerated answer had a different eligibility. Fix:
- `light_repair` now fixes trailing commas and smart quotes without calling the model.
- The LLM repair prompt says "Return the SAME answer with the syntax fixed".
- All four generation runs were re-run after the fix.
- First-try JSON compliance is now 1.0, so the repair path no longer fires.

---

## After fine-tuning (to fill in from the Colab run)

`eval/compare_base_vs_lora.py` writes `eval/results/base_vs_lora_flips.csv`, which lists every question whose eligibility became correct or wrong after LoRA. Add 1–2 LoRA cases here using the same template (question → retrieved chunks → output → what went wrong → root cause):

- one question **fixed** by LoRA (expected: a Case 1 question, Conditional now predicted)
- one question **broken** by LoRA, or still wrong (for example over-predicting Conditional, or Case 3, which LoRA cannot fix)
