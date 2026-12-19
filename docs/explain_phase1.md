# Phase 1 — Three Transformers from scratch (explainer)

Owner: Member A. Everything in `phase1_transformers/` is our own PyTorch code. We do **not** use
`nn.Transformer`, `nn.TransformerEncoder`, `nn.MultiheadAttention` or any Hugging Face model.
The `tokenizers` library is only used to *run the BPE training algorithm* on our own text.
Structure follows Karpathy's minGPT and Harvard's Annotated Transformer (cited in the README).

## 1. Files

| File | What it does | Key functions / classes |
|---|---|---|
| `build_datasets.py` | Builds all three datasets from LexGLUE, OPP-115, Manor & Li and our 26 policies; writes `docs/label_mapping.md` | `keyword_label`, `build_intent`, `build_lm`, `build_simplify` |
| `make_simplification_pairs.py` | *Optional*: extra clause→plain-English pairs from Claude, saved for human review (train only) | `simplify`, `pick_clauses` |
| `tokenizer.py` | Trains our byte-level BPE (8,000 tokens) on the TRAIN splits only | `train_tokenizer`, `LegalTokenizer.encode/decode` |
| `masks.py` | Padding mask, causal mask, combined decoder mask + toy test | `make_padding_mask`, `make_causal_mask`, `make_decoder_self_mask` |
| `layers.py` | Embedding, sinusoidal PE, multi-head attention, FFN, encoder block, decoder block | `MultiHeadAttention.forward` |
| `models.py` | `EncoderClassifier`, `DecoderLM`, `Seq2Seq` | `forward`, `generate`, `greedy_decode` |
| `train_utils.py` | One shared training loop: AdamW, warmup + cosine LR, grad clipping, early stopping, checkpoints, loss plot | `fit`, `warmup_cosine` |
| `train_classifier.py` / `train_lm.py` / `train_seq2seq.py` | Train + evaluate + write sanity checks for each model | `loss_fn`, sanity-check sections |
| `configs/*.yaml` | All hyperparameters | |

## 2. The building blocks (layers.py)

**Token embedding** — `nn.Embedding(V, d)` lookup, multiplied by `sqrt(d)` so token vectors (initialised with std 0.02) are not drowned by the positional encoding (values in [-1, 1]).

**Sinusoidal positional encoding** — attention is order-blind (it is a weighted sum over a *set*), so position must be added:
`PE[pos, 2i] = sin(pos / 10000^(2i/d))`, `PE[pos, 2i+1] = cos(pos / 10000^(2i/d))`.
Each dimension pair is a sine wave of a different wavelength, so every position gets a unique pattern and relative offsets are linear functions of the encoding. It is a fixed buffer (not trained), shape `(1, max_len, d)`, added to `(B, T, d)` by broadcasting.

**Multi-head attention** (the core, `MultiHeadAttention.forward`):
```
x_q (B,T_q,d), x_kv (B,T_k,d)
q = W_q x_q -> split -> (B,H,T_q,d_k)      d_k = d/H
k = W_k x_kv -> split -> (B,H,T_k,d_k)
v = W_v x_kv -> split -> (B,H,T_k,d_k)
scores = q @ kᵀ / sqrt(d_k)              -> (B,H,T_q,T_k)
scores[mask == False] = -inf
attn = softmax(scores, dim=-1)           -> (B,H,T_q,T_k), rows sum to 1
out = attn @ v                           -> (B,H,T_q,d_k)
merge heads (transpose + view)           -> (B,T_q,d)
return W_o out                           -> (B,T_q,d)
```
* **Why divide by sqrt(d_k)?** For random q, k with unit variance, q·k has variance d_k. Large scores push softmax into a near one-hot region where gradients vanish. Dividing keeps the variance ≈ 1.
* **Why -inf, not 0?** softmax(−inf) = exp(−inf)/Σ = 0 exactly, so a blocked key gets zero weight and the remaining weights still sum to 1. Setting a score to 0 would still give it weight exp(0)=1.
* **Why multiple heads?** Each head has its own W_q/W_k/W_v slice and can attend to a different relation (e.g. one head to the negation "not", another to the object). Total compute equals one big head because d_k = d/H.
* **No NaNs:** a row of all −inf would give 0/0. It cannot happen here: keys are only blocked for padding/future, and position 0 ([CLS] or [BOS]) is never padding, so every query row has at least one allowed key.

**FFN** — `Linear(d→4d) → GELU → Dropout → Linear(4d→d)`, applied to each position independently. Attention mixes information *between* tokens; the FFN transforms each token's vector.

**Residual + LayerNorm, pre-LN** — `x = x + Sublayer(LayerNorm(x))`. We chose **pre-LN** because the residual path is an untouched identity from input to output, so gradients reach early layers directly and small models train stably without a carefully tuned warmup. Post-LN (original 2017 paper) normalises *after* the residual add and is known to diverge without warmup. Pre-LN needs one final `LayerNorm` after the last block (`ln_f` in models.py).

**EncoderBlock** = self-attention (padding mask) + FFN. **DecoderBlock** = masked self-attention (causal + padding) → cross-attention (queries from the decoder, keys/values from the encoder output, source padding mask) → FFN. With `cross_attention=False` the decoder block is a GPT block.

## 3. Masks (masks.py)

Convention: `True` = may attend.

| Mask | Shape | Used in |
|---|---|---|
| `make_padding_mask(ids)` = `ids != PAD` | `(B,1,1,T_k)` | encoder self-attn; cross-attn (source padding) |
| `make_causal_mask(T)` = lower-triangular | `(1,1,T,T)` | — |
| `make_decoder_self_mask(ids)` = padding & causal | `(B,1,T,T)` | decoder self-attn |

The singleton dimensions let one mask broadcast over all heads (H) and all query rows. Run `python phase1_transformers/masks.py` to print them for a toy batch.

## 4. Forward-pass walk-throughs (with our config values)

### 4.1 EncoderClassifier (B=32, T=128, d=128, H=4, d_k=32, 5 classes)
```
ids                       (32, 128)       [CLS] tok1 ... tokN [PAD]...
pad_mask                  (32, 1, 1, 128)
embed * sqrt(128)         (32, 128, 128)
+ PE[:128]                (32, 128, 128)
2 x EncoderBlock          (32, 128, 128)  attention scores inside: (32, 4, 128, 128)
ln_f                      (32, 128, 128)
pool: x[:, 0]  ([CLS])    (32, 128)
dropout + Linear(128→5)   (32, 5)          logits
loss: cross_entropy(logits, y (32,), weight=class_weights)
```
Why [CLS]: it is a token with no meaning of its own, so after self-attention its vector is a learned summary of the whole sequence. (Option `pool: mean` averages the non-pad tokens instead.)

### 4.2 DecoderLM (B=64, T=128, d=256, H=4, d_k=64, V=8000)
```
block                     (64, 129)        a 129-token window from the token stream
x = block[:, :-1]         (64, 128)
y = block[:, 1:]          (64, 128)        target = input shifted left by one
mask (causal & padding)   (64, 1, 128, 128)
embed + PE                (64, 128, 256)
4 x DecoderBlock (no cross-attn)  (64, 128, 256)   scores: (64, 4, 128, 128)
ln_f + lm_head            (64, 128, 8000)
loss: cross_entropy over (64*128, 8000) vs (64*128,)
```
Every position predicts the next token at once (teacher forcing on a single sequence); the causal mask makes sure position t only sees tokens ≤ t. `lm_head.weight` is **tied** to the embedding matrix (same `V×d` matrix used to read and write tokens), which saves 2 M parameters and usually helps small models.
Generation (`generate`): run the model on the prompt, take logits at the last position `(1, V)`, divide by temperature, keep the top-k, sample, append, repeat.

### 4.3 Seq2Seq (B=16, S≤256, T≤63, d=256, H=4, V=8000)
```
src                       (16, S)          clause tokens + [EOS] + [PAD]...
tgt                       (16, T+1)        [BOS] summary [EOS] [PAD]...
tgt_in  = tgt[:, :-1]     (16, T)          [BOS] y1 ... 
tgt_out = tgt[:, 1:]      (16, T)          y1 ... [EOS]
ENCODER: embed+PE (16,S,256) -> 3 x EncoderBlock -> ln_enc -> memory (16, S, 256)
src_mask                  (16, 1, 1, S)
DECODER: embed+PE (16,T,256)
  self-attn mask (causal & pad)  (16, 1, T, T)
  cross-attn: Q from decoder (16,4,T,64), K,V from memory (16,4,S,64)
              scores (16, 4, T, S), masked with src_mask
  3 x DecoderBlock        (16, T, 256)
ln_dec + lm_head          (16, T, 8000)
loss: cross_entropy(ignore_index=PAD) vs tgt_out
```
**Teacher forcing:** during training the decoder receives the *gold* previous tokens, not its own predictions, so all T positions are trained in parallel. At test time (`greedy_decode`) the encoder runs once, then the decoder is re-run on its own growing output, taking the argmax each step until [EOS]. We block repeated 3-grams (`no_repeat_ngram=3`) because tiny models tend to loop.

## 5. Training setup (train_utils.py)
* **AdamW** (Adam with decoupled weight decay), betas (0.9, 0.98).
* **LR schedule:** linear warmup from 0 to the peak LR over the first 5–10 % of steps, then cosine decay to 10 % of the peak. Warmup avoids huge early updates while Adam's moment estimates are still noisy.
* **Gradient clipping** at norm 1.0.
* **Early stopping** on validation loss (patience 3–10 epochs); the best checkpoint is restored before evaluation.
* **Seeds** fixed (42) for Python, NumPy and PyTorch; configs, histories, metrics and plots are all saved in `phase1_transformers/results/<model>/`.
* **Device:** CUDA → MPS → CPU. On our Mac (macOS 14) the current PyTorch MPS kernels fail, so `get_device()` tests MPS once and falls back to CPU.

## 6. Data and labels
See `docs/label_mapping.md` for the full mapping table and class balance. Summary:
* Intent: 3,441 examples (Refund 353, Privacy 800, Warranty 688, Liability 800, Other 800), stratified 80/10/10. Refund is the rarest class, so the loss uses inverse-frequency class weights (Refund ≈ 1.95).
* LM: ~18.9k clauses (our corpus + unfair_tos + 12k LEDGAR), ~1.8 M BPE tokens.
* Simplification: 396 human pairs after removing degenerate ones ("hi."); test = 45 human pairs, never touched by synthetic data.

## 7. Results
Full tables: `phase1_transformers/results/README.md`.

| Model | Params | Result | Time (M3 Pro CPU) |
|---|---|---|---|
| EncoderClassifier | 1.42 M | test accuracy 0.925, macro-F1 0.930 | 92 s |
| DecoderLM | 5.21 M | val perplexity 27.8 | 17.5 min |
| Seq2Seq (warm start) | 7.58 M | test ROUGE-L 0.215 (copy-15-words baseline 0.219) | 132 s |

What the results teach us (good material for the video and viva):
* **Masks provably work.** Padding changes logits by exactly 0 in the classifier and seq2seq; changing a future token changes earlier LM logits by exactly 0.
* **Classifier domain shift.** 92.5 % on held-out *clauses* but 2/5 on consumer *questions*: the model learned clause-style cues (and partly the keyword rules used to label the data).
* **LM data mix matters.** LEDGAR is 63 % of the LM text, so generations sound like corporate contracts ("counterpart", "waiver thereof") and a consumer refund sentence still has perplexity 339.
* **Seq2seq with 260 pairs collapses** to one stock sentence when trained from scratch. Capping duplicated summaries alone does not fix it (ROUGE-L 0.164); **warm-starting the encoder and decoder from our own LM** does (0.215, val loss 3.87 → 3.05). This is the same idea as initialising seq2seq models from pretrained checkpoints (Rothe et al., 2020), but using our own Phase 1 LM.
* **Overfitting is visible** in every curve: train loss keeps falling while validation loss flattens; early stopping restores the best epoch.

## 8. Likely viva questions

1. **What is the shape of the attention score matrix in the encoder, and why?** `(B, H, T, T)`: for every sequence and head, one score per (query position, key position) pair. In cross-attention it is `(B, H, T_tgt, S_src)`.
2. **What happens if you remove the causal mask from the LM?** Training loss drops almost to zero because position t can read token t+1 (the answer) directly, but generation is garbage because at inference the future does not exist. Our sanity check proves the mask works: changing the last token changes earlier logits by 0.
3. **What if you forget the padding mask in the classifier?** Real tokens attend to [PAD] vectors, so the prediction changes with how much padding the batch needs. Our check shows logits are identical with and without 20 extra pads.
4. **Why divide by sqrt(d_k)?** See §2: keeps the dot-product variance ≈ 1 so softmax is not saturated and gradients do not vanish.
5. **Pre-LN vs post-LN?** Pre-LN: `x + F(LN(x))`, stable gradients, needs a final LN. Post-LN: `LN(x + F(x))`, original paper, needs warmup. We use pre-LN.
6. **Why does the seq2seq decoder need cross-attention, and what are Q, K, V there?** Q comes from the decoder states (what am I generating now?), K and V come from the encoder output (where in the clause is the relevant information?). Without it the decoder would be an unconditional LM. Our check 4 shows that a different source clause changes the output.
7. **What is teacher forcing and its downside?** Feeding gold previous tokens in training. Downside: exposure bias, because at test time the model sees its own (possibly wrong) tokens, which it never saw in training, so errors compound.
8. **Why is perplexity = exp(loss)?** Cross-entropy is the average negative log-probability of the correct next token; exp of it is the effective number of tokens the model is "choosing between". Uniform guessing over 8,000 tokens gives perplexity 8,000.
9. **Why weight tying?** Input embedding and output projection both map between token ids and d-dimensional vectors; sharing them halves those parameters and regularises the small model.
10. **Why does the classifier fail on consumer questions despite 92 % test accuracy?** Domain shift: it was trained on policy *clauses* (and partly keyword-labelled), not *questions*, so it learned clause-style cues. That is an honest limitation we report.
11. **How does the seq2seq warm start work?** `warm_start_from_lm` copies the LM's embedding and, for each layer i, its self-attention, FFN and LayerNorm weights into encoder block i and decoder block i (same shapes because d_model, d_ff and heads match). Only cross-attention has no source and starts random: 6.79 M of 7.58 M parameters are copied.
12. **Why does the seq2seq model output the same sentence for every input when trained from scratch?** With ~300 pairs and a few summaries repeated up to 9 times, predicting the most frequent summary is the cheapest way to lower the loss, so the decoder learns to ignore the encoder (mode collapse).
