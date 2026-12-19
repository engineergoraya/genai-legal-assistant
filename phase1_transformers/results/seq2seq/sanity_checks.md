# Seq2Seq simplifier — sanity checks

Test ROUGE (n=45, human-written references): model {'rouge1': 0.2415, 'rouge2': 0.1004, 'rougeL': 0.215} | lead-15-words baseline {'rouge1': 0.2681, 'rouge2': 0.0817, 'rougeL': 0.2191}

## 1. Test examples

- **Clause:** if you include our social plugins such as the share or like buttons on your website the following additional terms apply to you we give you permission to use facebook s social plugins so that users can post links or content from your website on facebook. you give us permission to use and allow other
  - **Reference:** you can t use facebook plugins on your own pages if stuff on those pages violates these terms.
  - **Model:** you can delete your account without prior notice and without a reason.

- **Clause:** cancelling your account. to cancel your account email deleteaccount foxnews com subject delete my account and include the email address that you registered your account with if different from the email address you re sending the email from.
  - **Reference:** you can delete your content from this service.
  - **Model:** the service can delete your account for more of personal information without a reason.

- **Clause:** we will have in place an agreement with our service providers which will restrict how they are able to process your personal information.
  - **Reference:** third parties used by the service are bound by confidentiality obligations.
  - **Model:** the service can delete your personal information without a reason.

## 2. A clause from our own policy corpus (out of distribution)

- **Clause:** Items purchased on sale or with a discount code are not eligible for return or exchange, and refunds will be issued only as store credit.
  - **Model:** the service does not guarantee regarding a user information.

## 3. Source padding is invisible to the decoder

Max |logit difference| with 15 extra [PAD] tokens on the source: **0.00e+00** (PASS: the cross-attention memory mask hides source padding).

## 4. The output depends on the source (cross-attention is used)

Same decoder input, different source clause -> max logit change at the last position **1.73** (PASS: predictions are conditioned on the encoder output).
