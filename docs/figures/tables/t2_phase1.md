**Phase 1 from-scratch Transformers (seed 42)**

| model                    | task                    | metric              | value                 |
|:-------------------------|:------------------------|:--------------------|:----------------------|
| Encoder classifier       | 5-way clause intent     | test acc / macro-F1 | 0.925 / 0.930         |
| Decoder LM (5.21 M)      | next token              | val perplexity      | 27.8                  |
| Enc-dec, warm start      | clause to plain English | test ROUGE-1/2/L    | 0.241 / 0.100 / 0.215 |
| Enc-dec, random init     | clause to plain English | test ROUGE-1/2/L    | 0.169 / 0.048 / 0.164 |
| Baseline: first 15 words | clause to plain English | test ROUGE-1/2/L    | 0.268 / 0.082 / 0.219 |

*Source: `phase1_transformers/results/*/metrics.json`*
