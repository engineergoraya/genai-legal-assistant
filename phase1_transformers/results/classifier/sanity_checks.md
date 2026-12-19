# Encoder classifier — sanity checks

## 1. Consumer questions (never seen: training data is policy clauses, not questions)

| Question | Predicted | Confidence | Top-2 |
|---|---|---|---|
| Can I get my money back if the shoes I ordered online don't fit? | **Other** | 0.89 | Privacy (0.11) |
| Does the company sell my personal data to advertisers? | **Privacy** | 0.99 | Other (0.00) |
| My phone screen stopped working after 3 months, will they fix it for free? | **Privacy** | 0.81 | Other (0.17) |
| Is the company responsible if their app causes me to lose money? | **Liability** | 0.92 | Other (0.07) |
| How do I change the email address on my account? | **Privacy** | 0.85 | Other (0.14) |

## 2. Padding invariance

Max |logit difference| after appending 20 [PAD] tokens: **0.00e+00** (PASS: the padding mask makes padding invisible).

## 3. Attention on padding keys

Total attention weight that any query puts on the 20 padding keys (layer 1, all heads): **0.00e+00** (PASS).

## 4. Test-set mistakes (first 5)

| Text | True | Predicted |
|---|---|---|
| Apple may request that you replace certain user-installable parts or Apple Products. A replacement part or Apple Product, including a user-i... | Refund | Warranty |
| BORROWER, ON BEHALF OF ITSELF AND EACH OTHER LOAN PARTY, ALL LENDERS, AND ADMINISTRATIVE AGENT SHALL HAVE NO LIABILITY WITH RESPECT TO, AND ... | Other | Liability |
| Purchase Sharing: Family Sharing’s Purchase Sharing feature allows eligible Content to be shared among up to six (6) members of a Family. Th... | Refund | Other |
| In addition to, and notwithstanding, any other rights we may have under these Terms, we reserve the right to terminate a Paid Subscription a... | Other | Privacy |
| We do not at any point of time during any transaction as entered into by you with a third party on our Site, gain title to or have any right... | Other | Liability |

Test accuracy 0.925, macro-F1 0.930. See confusion_matrix.png and loss_curve.png.
