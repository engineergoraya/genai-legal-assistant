**Held-out Phase 3 val split (71 examples), adapter off vs on**

| gold label            | base   | LoRA   |
|:----------------------|:-------|:-------|
| Conditional           | 0/9    | 2/9    |
| Insufficient evidence | 10/24  | 21/24  |
| No                    | 8/11   | 10/11  |
| Yes                   | 24/27  | 25/27  |
| overall accuracy      | 0.592  | 0.817  |

*Source: `eval/results/val_split_eval.json`*
