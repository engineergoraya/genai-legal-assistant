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

## After fine-tuning: what changed with the LoRA adapter

Both runs were made on the same Colab T4 with the same retriever, chunks, k = 5 and threshold, so only the generator weights differ. `eval/results/base_vs_lora_flips.csv` lists every question whose outcome changed: **5 fixed and 2 broken**. An exact McNemar test on those 7 gives p = 0.45, so with 50 questions the overall improvement is **suggestive, not statistically significant**.

### Case 6 (fixed): no more invented details on unanswerable questions (B039, and the same for B042)

Case 4 above was the base model inventing a German IKEA phone number. The LoRA model, given the same five IKEA US chunks, answers:

```json
{"eligibility": "Insufficient evidence", "answer": "The provided IKEA excerpts do not contain information about returning mattresses.", "citations": []}
```

B042 (Zong roaming refunds) changed the same way: from a bare "No." to `Insufficient evidence`. Correct refusals on unanswerable questions went from **4/7 to 6/7**, and fallback accuracy from 0.75 to 0.92.

**Why fine-tuning helped:** 143 of the 469 training targets (30%) were `Insufficient evidence` answers to questions whose retrieved context was related but did not answer them. That is exactly this situation. The model learned that a topical match is not an answer.

**Still wrong:** B041 (foodpanda privacy in Singapore). The LoRA model still answers `Yes`, citing an unrelated sweepstakes-consent clause. The corpus has foodpanda's Pakistan policy; nothing in the pipeline compares countries, which is Case 4's root cause 2. A metadata check on `country` is still the right fix.

### Case 7 (fixed): label and answer text now agree (B019, B032)

Case 5 (B019) and Case 2 (B032) were both answers whose text was roughly right while the label said the opposite. Both are now labelled `No`:
- B019: "Service and experience bookings on Airbnb are governed by their own specific cancellation policies." → `No`
- B032: "products cannot be exchanged if they look slightly different in person due to screen lighting." → `No`

This is the effect of the dataset's cross-check stage, which dropped any target whose label a second, independent pass disagreed with. So the training set never showed the model a label that contradicts its own answer.

### Case 8 (broken): a satisfied condition read as a refusal (B006)

**Question:** "Will IKEA accept a return on an opened product if I bring it back within 90 days with my proof of purchase?"
**Gold:** `Yes`. "You may also return open products within 180 days, with your proof of purchase, for a full refund" (D06_S1_C1, retrieved at rank 1 in both runs).

| run | output |
|---|---|
| base | `Yes`: "IKEA accepts returns of opened products within 180 days with proof of purchase." |
| LoRA | `No`: "IKEA states that they will not accept a return on an opened product **unless** you bring it back within 180 days." Condition: "Must be returned within 180 days" |

**What went wrong:** the LoRA model found the right rule (180 days) but did not check it against the user's facts (90 days, which is inside 180). It rewrote the permission as a prohibition with an "unless" clause, and that framing pushed the label to `No`.

**Root cause:** in the training data, rules phrased as "only if X" or "unless X" are common targets for `No` and `Conditional`. The adapter picked up the surface pattern "time limit present → not a plain Yes" without learning to compare the user's number with the limit. Fine-tuning shifted the model's decisions toward caution. It rarely broke things (Yes accuracy fell from 10/10 to 9/10), but this is the cost of that shift.

**Caught by Milestone 4:** the claim checker labels the LoRA answer **contradicted** (P(contradiction) = 0.999 against D06_S1_C1), so the demo app shows a red warning on it. This is a good viva example of the two layers complementing each other. Fine-tuning made the model more cautious, and the NLI check catches the cases where caution turns into a misreading.

**Fix:** training targets that state the user's facts against the rule ("90 days is within the 180-day window, so yes"), i.e. a short reasoning field before the label.

### Case 9 (broken, and arguably a label problem): B031, Daraz defective delivery

**Gold:** `No`. "...if you see the product delivered is defective... you should still accept the delivery and follow daraz return policy."
**LoRA:** `Conditional`, with the condition "For deliveries, you must still accept the delivery and follow the return policy."

The LoRA answer states the right rule. Calling it `Conditional` (you can't refuse, but the return policy then applies) is defensible, and the base model's `No` is what the gold expects. This is why every benchmark item needs Member C's hand check: when the gold label itself is borderline, one flip either way is noise, not a model change.

### What fine-tuning did *not* fix

- **B007 (Case 3):** still refused by the similarity guardrail before the model runs, identically in both runs. As predicted, fine-tuning cannot fix a retrieval or threshold error.
- **Conditional questions:** **0/14 → 1/14**. Only B017 (Spotify deletion) is fixed. The LoRA model now lists the conditions much more fully; B017 has six of them, all from the policy. Yet on B023 (foodpanda refund "subject to the Platform's sole discretion") it still says `No` with no conditions. See the next section for why.

### Why Conditional is still missed: a learning gap, not only a benchmark mismatch

`phase3_peft/eval_val.py` runs the 71 held-out val examples with the adapter on and off. Each example holds its exact pipeline prompt, so retrieval is fixed and only the generator is compared:

| gold label | base | LoRA |
|---|---|---|
| Yes | 24/28 | 25/28 |
| No | 8/10 | 10/10 |
| Insufficient evidence | 10/23 | **21/23** |
| Conditional | 0/10 | **2/10** |
| **overall** | 0.59 | **0.82** |

LoRA fixed 17 questions and broke 1 (exact McNemar p = 0.0001). On questions like its training data, the adapter is clearly and significantly better. Most of the gain is in refusing when the excerpts don't answer, and in `No`.

Conditional, however, stays at 2/10 here too, so the benchmark is not simply asking a different kind of question: the adapter did not learn the label. 8 of 10 val Conditional examples become `Yes`, and on the benchmark the misses split 6 `Yes` and 7 `No`. Likely reasons, most likely first:

1. **The label is about 1 token out of about 92.** The loss covers the whole answer JSON, so getting `"Conditional"` wrong instead of `"Yes"` costs about 1% of an example's loss. Copying the answer text accounts for almost all of it. That is why the train loss fell to 0.16 while the label decision barely moved.
2. **The label comes before the reasoning.** `eligibility` is the second key, generated before `answer` and `conditions`. The model must commit to "Conditional" before it has written the conditions that would justify it. In B017 the LoRA model wrote six conditions *after* choosing the label.
3. **Conditional vs Yes is the subtlest boundary.** In the build, 96 of the 155 label disagreements between the draft and the independent cross-check were Conditional vs Yes. The tie-break kept 46 of the 155 disputed items and dropped 106. Some Conditional targets are borderline, so the training signal for this label is the noisiest.
4. **Two epochs.** Val loss flattened after step 40 (0.227 → 0.226), so more epochs alone would mostly over-fit (point 1 again).

**What would fix it (future work, not done):** put `conditions` before `eligibility` in the target JSON; up-weight the loss on the label tokens, or oversample Conditional; and have Member C hand-verify the Conditional targets first.
