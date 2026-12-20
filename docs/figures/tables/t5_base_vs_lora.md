**Base vs QLoRA on the 50-question benchmark (Colab T4, same retriever, k = 5)**

| metric                         |   base_hybrid_k5 |   lora_hybrid_k5 |   delta (lora-base) | better   |
|:-------------------------------|-----------------:|-----------------:|--------------------:|:---------|
| Format compliance (1st try)    |            1     |            1     |               0     | =        |
| Eligibility accuracy           |            0.5   |            0.526 |               0.026 | LoRA     |
| Citation precision             |            0.829 |            0.914 |               0.086 | LoRA     |
| Citation recall                |            0.75  |            0.803 |               0.053 | LoRA     |
| Missed-exception rate          |            0.588 |            0.529 |              -0.059 | LoRA     |
| Fallback accuracy              |            0.75  |            0.917 |               0.167 | LoRA     |
| False-fallback rate            |            0.079 |            0.079 |               0     | =        |
| ROUGE-L                        |            0.438 |            0.475 |               0.037 | LoRA     |
| BERTScore F1                   |            0.505 |            0.535 |               0.03  | LoRA     |
| Claims supported (NLI)         |            0.632 |            0.644 |               0.013 | LoRA     |
| Answers fully supported (NLI)  |            0.553 |            0.667 |               0.114 | LoRA     |
| Claims contradicted (NLI) rate |            0.105 |            0.022 |              -0.083 | LoRA     |
| Judge faithfulness (1-5)       |            4.171 |            4.6   |               0.429 | LoRA     |
| Mean latency (s)               |            2.987 |            5.564 |               2.577 | base     |

*Source: `eval/results/base_vs_lora.csv`*
