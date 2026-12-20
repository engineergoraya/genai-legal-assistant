**Held-out Phase 3 val split (71 examples), adapter off vs on**

| gold label            | base   | LoRA   |
|:----------------------|:-------|:-------|
| Conditional           | 0/10   | 2/10   |
| Insufficient evidence | 10/23  | 21/23  |
| No                    | 8/10   | 10/10  |
| Yes                   | 24/28  | 25/28  |
| overall accuracy      | 0.592  | 0.817  |

*Source: `eval/results/val_split_eval.json`*
