# Base vs QLoRA

Runs: `base_hybrid_k5` (adapter: None), `lora_hybrid_k5` (adapter: phase3_peft/adapter). Same retriever, chunks, k and threshold; only the generator weights differ.

| metric                         |   base_hybrid_k5 |   lora_hybrid_k5 |   delta (lora-base) | better   |
|:-------------------------------|-----------------:|-----------------:|--------------------:|:---------|
| Format compliance (1st try)    |            1.000 |            1.000 |               0.000 | =        |
| Eligibility accuracy           |            0.500 |            0.526 |               0.026 | LoRA     |
| Citation precision             |            0.829 |            0.914 |               0.086 | LoRA     |
| Citation recall                |            0.750 |            0.803 |               0.053 | LoRA     |
| Missed-exception rate          |            0.588 |            0.529 |              -0.059 | LoRA     |
| Fallback accuracy              |            0.750 |            0.917 |               0.167 | LoRA     |
| False-fallback rate            |            0.079 |            0.079 |               0.000 | =        |
| ROUGE-L                        |            0.438 |            0.475 |               0.037 | LoRA     |
| BERTScore F1                   |            0.505 |            0.535 |               0.030 | LoRA     |
| Claims supported (NLI)         |            0.632 |            0.644 |               0.013 | LoRA     |
| Answers fully supported (NLI)  |            0.553 |            0.667 |               0.114 | LoRA     |
| Claims contradicted (NLI) rate |            0.105 |            0.022 |              -0.083 | LoRA     |
| Judge faithfulness (1-5)       |            4.171 |            4.600 |               0.429 | LoRA     |
| Mean latency (s)               |            2.987 |            5.564 |               2.577 | base     |

## Correct outcome by question category

Answerable questions (normal, edge) are scored on the eligibility label; out-of-scope and unanswerable questions on whether the system refused.

| category                       | base_hybrid_k5   | lora_hybrid_k5   |
|:-------------------------------|:-----------------|:-----------------|
| edge (eligibility)             | 4/22             | 5/22             |
| normal (eligibility)           | 15/16            | 15/16            |
| out_of_scope (correct refusal) | 5/5              | 5/5              |
| unanswerable (correct refusal) | 4/7              | 6/7              |

## Eligibility accuracy by gold label (answerable questions)

| gold label   | base_hybrid_k5   | lora_hybrid_k5   |
|:-------------|:-----------------|:-----------------|
| Yes          | 10/10            | 9/10             |
| No           | 9/14             | 10/14            |
| Conditional  | 0/14             | 1/14             |

## Per-question flips (5 fixed by LoRA, 2 broken by LoRA)

Exact McNemar test on the 7 questions whose outcome changed: p = 0.453. With this few flips the difference in outcomes is **not statistically significant**; treat the accuracy deltas as indicative only.

| id   | category     | gold        | base   | lora                  | change         | question                                                                                                       |
|:-----|:-------------|:------------|:-------|:----------------------|:---------------|:---------------------------------------------------------------------------------------------------------------|
| B006 | normal       | Yes         | Yes    | No                    | broken by LoRA | Will IKEA accept a return on an opened product if I bring it back within 90 days with my proof of purchase?    |
| B017 | edge         | Conditional | No     | Conditional           | fixed by LoRA  | Can Spotify always fulfill a request to delete my personal data?                                               |
| B019 | normal       | No          | Yes    | No                    | fixed by LoRA  | Are service and experience bookings on Airbnb governed by the standard cancellation policy for homes?          |
| B031 | edge         | No          | No     | Conditional           | broken by LoRA | Can I refuse delivery of a product on Daraz if I notice it is defective upon arrival?                          |
| B032 | edge         | No          | Yes    | No                    | fixed by LoRA  | Can I exchange an item at Hush Puppies if the color looks slightly different in person due to screen lighting? |
| B039 | unanswerable | refuse      | Yes    | Insufficient evidence | fixed by LoRA  | How do I return a mattress to IKEA in Germany?                                                                 |
| B042 | unanswerable | refuse      | No     | Insufficient evidence | fixed by LoRA  | Does Zong provide international roaming refunds under its privacy policy?                                      |

![bars](../../docs/figures/base_vs_lora.png)

![confusion](../../docs/figures/base_vs_lora_confusion.png)

## LLM-judge faithfulness (gemini-3.1-flash-lite, 35 paired answers)

Mean 4.17 (base) vs 4.60 (LoRA); LoRA scored higher on 7 answers, lower on 4. Wilcoxon signed-rank p = 0.085 (not significant at 5%).

## Held-out Phase 3 val split (71 examples, same prompts as training, adapter on vs off)

Retrieval is fixed (each example stores its pipeline prompt), so this isolates the generator. Labels are LLM-drafted and cross-checked; 71 of 71 hand-verified (`phase3_peft/review_val.py`).

| gold label            | base   | lora   |
|:----------------------|:-------|:-------|
| Conditional           | 0/9    | 2/9    |
| Insufficient evidence | 10/24  | 21/24  |
| No                    | 8/11   | 10/11  |
| Yes                   | 24/27  | 25/27  |
| **all**               | 0.592  | 0.817  |

Flips: 17 fixed, 1 broken; exact McNemar p = 0.0001.
