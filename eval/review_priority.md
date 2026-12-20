# Which labels to check first

Every row still has to be checked by hand; this list only sets the **order**. It is built from the saved runs, with no API calls: `eval/results/*/per_question.csv` and `eval/results/val_split_eval.json`.

- **A:** both models disagree with the gold label. Either the label is wrong, or it is a genuinely hard case. Check these first, against the cited text.
- **B:** the models disagree with the gold label and with each other.
- **C** (val only): gold is Conditional, the label the drafting LLM and the cross-check disagreed on most (96 of 155 disputes).

The rest are rows where the models agree with the gold label. Still check them, but quickly.

**How to check a row:** read the question, then the cited text (the `gold_evidence` / `cited_text` column).
- Ask: does the text alone justify this label?
- Ask: is every exception that changes the answer mentioned?
- If yes to both, mark `verified = TRUE`. If no, fix the label or answer in the sheet and note why.

## Benchmark (17 of 50 to look at first)
Sheet: `python eval/review_benchmark.py --export` → `eval/benchmark_review.csv`; after editing, run `--import`.

| priority | id | gold | models | question |
|---|---|---|---|---|
| A | B004 | Conditional | both models say Yes | Will Hush Puppies grant a refund for my purchase if the item I ordered is out of stock? |
| A | B007 | No | both models say Insufficient evidence | Can I return a damaged J. item if I submit photos after four days? |
| A | B011 | Conditional | both models say No | Can I get warranty service for my iPhone in any country without restrictions? |
| A | B013 | Conditional | both models say Yes | Can I get battery warranty service from Samsung if my phone battery capacity drops below 80%? |
| A | B014 | Conditional | both models say Yes | Will Daraz transfer my personal data outside my home country? |
| A | B016 | Conditional | both models say No | Will SadaPay keep my personal information indefinitely after my account is closed? |
| A | B018 | Conditional | both models say No | Can Zong share my personal details with external parties without my consent? |
| A | B022 | Conditional | both models say No | Can I use a promotional voucher on Daraz during a special sale promotion? |
| A | B023 | Conditional | both models say No | Can I get a refund if I cancel my foodpanda order after the vendor has accepted it? |
| A | B026 | Conditional | both models say No | Can I allow someone under the age of 18 to use Uber to receive transportation services without me? |
| A | B027 | No | both models say Insufficient evidence | Will Amazon compensate me if a product purchased from a third-party seller through their platform is defective? |
| A | B028 | Conditional | both models say Yes | Can I withdraw my consent for SadaPay to use my personal information at any time? |
| A | B030 | No | both models say Insufficient evidence | Can I return a digital textbook bought on Amazon that I have already downloaded? |
| A | B033 | Conditional | both models say Yes | Can I request the deletion of my personal information from SadaPay at any time? |
| A | B034 | Conditional | both models say Yes | Can I get a refund for Airbnb service fees if I decide to cancel my booking? |
| A | B035 | Conditional | both models say No | Can a host on Airbnb collect extra fees or charges from guests outside of the platform? |
| A | B041 | refuse | both models answered | What is the privacy policy for foodpanda customers in Singapore? |

## Phase 3 val split (15 of 71 to look at first)
Sheet: `phase3_peft/data/val_review.csv`; after editing, run `python phase3_peft/review_val.py`.

| priority | id | gold | models | question |
|---|---|---|---|---|
| A | val0003 | Conditional | both models say Yes | Will Airbnb pay my share of arbitrator fees if I cannot afford them? |
| A | val0007 | Yes | both models say No | Can I receive tailored ads on Spotify if I have opted out of them? |
| A | val0013 | Conditional | base No, LoRA Yes | Can foodpanda receive all the profile information stored in my Facebook account when I use Single Sign-on? |
| A | val0022 | Insufficient evidence | base Yes, LoRA No | Does IKEA charge a restocking fee if I return furniture without its original box? |
| A | val0023 | Conditional | both models say Yes | What happens if a product sold directly by Amazon is mispriced and the correct price is higher? |
| A | val0027 | Conditional | both models say Yes | Who pays the administrative and arbitrator fees if an arbitration proceeding is initiated? |
| A | val0029 | Yes | both models say No | Can a seller cancel my order on Daraz after I have received an order update? |
| A | val0031 | Conditional | both models say Yes | What happens to confirmed guest bookings if a guest decides to terminate their Airbnb account? |
| A | val0043 | Conditional | both models say Yes | If an account owner decides to remove the extra member feature, how long does the extra member keep access, and who gets charged for the subscription fees? |
| A | val0049 | Insufficient evidence | both models say No | Are gift card balances eligible for a cash payout if my Amazon account is closed? |
| A | val0052 | Conditional | both models say Yes | Can foodpanda share my personal data with an acquiring company during a business merger? |
| A | val0067 | Conditional | both models say Yes | If Gul Ahmed agrees to issue a refund on my card, what specific situation triggers it and how many days will the credit take to show up? |
| B | val0064 | Yes | LoRA says Conditional | What specific enforcement actions can Daraz take if I violate their rules, and do they have to give me prior warning? |
| C | val0055 | Conditional | Conditional: the most disputed label | Will foodpanda charge me a delivery fee if I have a valid discount voucher? |
| C | val0066 | Conditional | Conditional: the most disputed label | Will SadaPay erase all the personal information they hold about me whenever I request it? |
