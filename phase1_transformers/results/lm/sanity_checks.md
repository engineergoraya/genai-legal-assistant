# Decoder LM — sanity checks

Validation perplexity **27.82** (uniform guessing would be 8000).

## 1. Generations (temperature 0.8, top-k 40)

- **Prompt:** `you may return an item within`
  **Continuation:** thirty (30) days after mailing a counterpart to any person (or the extent such signature page) will be deemed a waiver thereof; provided , however , however , that the party may in any way be required to be a waiver of such action or

- **Prompt:** `we may share your personal information with`
  **Continuation:** respect to any person without posting the failure of a claim on the part of the services and the transactions contemplated by this agreement; provided , that the foregoing covenant contained herein shall be construed and enforced in any manner that the manner set forth in this agreement shall

- **Prompt:** `this warranty does not cover`
  **Continuation:** any and/or affect the validity of this agreement.

## 2. Causal mask check (no peeking at the future)

Changing only the last input token changes the logits at earlier positions by **0.00e+00** (PASS) and at the last position by 4.81. Earlier predictions cannot see later tokens.

## 3. Real clause vs. shuffled words

| Text | Perplexity |
|---|---|
| you may return most new and unopened items within 30 days of delivery for a full refund. | 338.9 |
| return a most refund. days may 30 and of full unopened items within new you for delivery | 2243.4 |

PASS: the model finds the grammatical clause 6.6x less surprising, so it learned word order, not just word frequency.
