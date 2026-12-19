"""The three Phase 1 models, built only from our own layers in layers.py.

EncoderClassifier  (BERT-style)   : [CLS] x1..xT -> encoder -> pool -> Linear -> class logits
DecoderLM          (GPT-style)    : x1..xT -> causal decoder -> logits for x2..xT+1
Seq2Seq            (T5/BART-style): source -> encoder -> memory; target -> causal decoder + cross-attn -> logits
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import DecoderBlock, EncoderBlock, SinusoidalPositionalEncoding, TokenEmbedding
from masks import make_decoder_self_mask, make_padding_mask


def init_weights(module: nn.Module) -> None:
    """Small normal init as in GPT-2 / minGPT."""
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class EncoderClassifier(nn.Module):
    def __init__(self, vocab_size, n_classes, d_model=128, n_layers=2, n_heads=4, d_ff=512,
                 max_len=128, dropout=0.1, pad_id=0, pool="cls"):
        super().__init__()
        self.pad_id, self.pool = pad_id, pool
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))
        self.apply(init_weights)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        pad_mask = make_padding_mask(ids, self.pad_id)       # (B, 1, 1, T)
        x = self.pos(self.embed(ids))                        # (B, T, d)
        for block in self.blocks:
            x = block(x, pad_mask)                           # (B, T, d)
        x = self.ln_f(x)                                     # (B, T, d)
        if self.pool == "cls":
            pooled = x[:, 0]                                 # [CLS] is position 0 -> (B, d)
        else:  # mean over real (non-pad) tokens
            keep = (ids != self.pad_id).unsqueeze(-1).float()  # (B, T, 1)
            pooled = (x * keep).sum(1) / keep.sum(1)         # (B, d)
        return self.head(pooled)                             # (B, n_classes)


class DecoderLM(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_layers=4, n_heads=4, d_ff=1024,
                 max_len=128, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id, self.max_len = pad_id, max_len
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.blocks = nn.ModuleList([DecoderBlock(d_model, n_heads, d_ff, dropout, cross_attention=False)
                                     for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(init_weights)
        self.lm_head.weight = self.embed.emb.weight  # weight tying: same matrix for input and output tokens

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = make_decoder_self_mask(ids, self.pad_id)      # (B, 1, T, T) causal & padding
        x = self.pos(self.embed(ids))                        # (B, T, d)
        for block in self.blocks:
            x = block(x, mask)                               # (B, T, d)
        return self.lm_head(self.ln_f(x))                    # (B, T, V)

    @torch.no_grad()
    def generate(self, ids: torch.Tensor, max_new_tokens=40, temperature=0.8, top_k=40, eos_id=None):
        """Autoregressive sampling. ids: (1, T0) -> (1, T0 + new)"""
        self.eval()
        for _ in range(max_new_tokens):
            ctx = ids[:, -self.max_len:]                             # crop to context window, (1, <=max_len)
            logits = self(ctx)[:, -1, :] / temperature               # last position, (1, V)
            if top_k:
                kth = torch.topk(logits, top_k).values[:, -1, None]  # (1, 1)
                logits = logits.masked_fill(logits < kth, float("-inf"))
            next_id = torch.multinomial(F.softmax(logits, -1), 1)    # (1, 1)
            ids = torch.cat([ids, next_id], dim=1)                   # (1, T+1)
            if eos_id is not None and next_id.item() == eos_id:
                break
        return ids


class Seq2Seq(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_enc_layers=3, n_dec_layers=3, n_heads=4, d_ff=1024,
                 max_src_len=256, max_tgt_len=64, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id, self.max_tgt_len = pad_id, max_tgt_len
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)  # shared by encoder and decoder (same tokenizer)
        self.pos = SinusoidalPositionalEncoding(d_model, max(max_src_len, max_tgt_len), dropout)
        self.enc_blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_enc_layers)])
        self.dec_blocks = nn.ModuleList([DecoderBlock(d_model, n_heads, d_ff, dropout, cross_attention=True)
                                         for _ in range(n_dec_layers)])
        self.ln_enc, self.ln_dec = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(init_weights)
        self.lm_head.weight = self.embed.emb.weight

    def encode(self, src: torch.Tensor):
        src_mask = make_padding_mask(src, self.pad_id)       # (B, 1, 1, S)
        x = self.pos(self.embed(src))                        # (B, S, d)
        for block in self.enc_blocks:
            x = block(x, src_mask)                           # (B, S, d)
        return self.ln_enc(x), src_mask                      # memory (B, S, d)

    def decode(self, tgt_in: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        self_mask = make_decoder_self_mask(tgt_in, self.pad_id)  # (B, 1, T, T)
        y = self.pos(self.embed(tgt_in))                         # (B, T, d)
        for block in self.dec_blocks:
            y = block(y, self_mask, memory, src_mask)            # cross-attn mask (B,1,1,S) hides source padding
        return self.lm_head(self.ln_dec(y))                      # (B, T, V)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        """Teacher forcing: tgt_in = [BOS] y1..y(n-1); the loss compares the output with y1..yn [EOS]."""
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)             # (B, T, V)

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, bos_id: int, eos_id: int, max_len=None, no_repeat_ngram=3):
        """src: (1, S) -> generated ids (list). Encoder runs once; decoder re-runs on the growing prefix."""
        self.eval()
        memory, src_mask = self.encode(src)                  # (1, S, d)
        out = [bos_id]
        for _ in range(max_len or self.max_tgt_len - 1):
            logits = self.decode(torch.tensor([out], device=src.device), memory, src_mask)[0, -1]  # (V,)
            if no_repeat_ngram and len(out) >= no_repeat_ngram:  # block repeating any 3-gram (tiny models loop)
                prefix = tuple(out[-(no_repeat_ngram - 1):])
                for i in range(len(out) - no_repeat_ngram + 1):
                    if tuple(out[i:i + no_repeat_ngram - 1]) == prefix:
                        logits[out[i + no_repeat_ngram - 1]] = float("-inf")
            nxt = int(logits.argmax())
            if nxt == eos_id:
                break
            out.append(nxt)
        return out[1:]
