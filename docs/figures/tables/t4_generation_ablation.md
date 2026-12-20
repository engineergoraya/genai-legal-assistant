**Generation ablation, base model, 50 questions (top-k and dense vs hybrid; laptop CPU latency)**

| run            |   elig. acc |   cite P |   cite R |   missed exc. |   fallback acc |   ROUGE-L |   latency (s) |
|:---------------|------------:|---------:|---------:|--------------:|---------------:|----------:|--------------:|
| base_hybrid_k3 |       0.474 |    0.871 |    0.776 |         0.75  |          0.75  |     0.45  |           7   |
| base_hybrid_k5 |       0.5   |    0.829 |    0.75  |         0.588 |          0.75  |     0.437 |           9   |
| base_hybrid_k8 |       0.474 |    0.809 |    0.697 |         0.632 |          0.75  |     0.46  |          11.1 |
| base_dense_k5  |       0.474 |    0.781 |    0.724 |         0.574 |          0.833 |     0.415 |           8.6 |

*Source: `eval/results/ablation_generation.csv`*
