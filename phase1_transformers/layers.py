"""Transformer building blocks, written from scratch (no nn.Transformer / nn.MultiheadAttention).

Structure follows Karpathy's minGPT and Harvard's Annotated Transformer (cited in README).
We use PRE-LayerNorm blocks:  x = x + Sublayer(LayerNorm(x)).
Why pre-LN: the residual path stays an identity from input to output, so gradients flow
directly and training is stable for small models without a long, careful warmup
(post-LN, as in the original 2017 paper, often diverges without it). GPT-2 and minGPT
also use pre-LN. Pre-LN needs one final LayerNorm after the last block (done in models.py).

Shape names: B = batch, T = sequence length, S = source length (seq2seq),
d = d_model, H = heads, d_k = d / H.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenEmbedding(nn.Module):
    """Lookup table id -> vector, scaled by sqrt(d) so it is on a similar scale to the positional encoding."""

    def __init__(self, vocab_size: int, d_model: int, pad_id: int = 0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.scale = math.sqrt(d_model)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.emb(ids) * self.scale  # (B, T) -> (B, T, d)


class SinusoidalPositionalEncoding(nn.Module):
    """PE[pos, 2i] = sin(pos / 10000^(2i/d)),  PE[pos, 2i+1] = cos(pos / 10000^(2i/d)).
    Fixed (not learned); added to the token embeddings."""

    def __init__(self, d_model: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)                                     # (max_len, 1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))  # (d/2,)
        pe = torch.zeros(max_len, d_model)                                           # (max_len, d)
        pe[:, 0::2] = torch.sin(pos * div)                                           # even dims
        pe[:, 1::2] = torch.cos(pos * div)                                           # odd dims
        self.register_buffer("pe", pe.unsqueeze(0))                                  # (1, max_len, d), saved, not trained
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(x + self.pe[:, : x.size(1)])  # (B, T, d) + (1, T, d) -> (B, T, d)


class MultiHeadAttention(nn.Module):
    """Scaled dot-product multi-head attention.
    Self-attention: x_q = x_kv = x.  Cross-attention: x_q = decoder states, x_kv = encoder output."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.d_k = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.last_attn = None  # kept for visualisation / sanity checks

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.d_k).transpose(1, 2)  # (B, T, d) -> (B, H, T, d_k)

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T_q, d = x_q.shape
        q = self.split_heads(self.w_q(x_q))    # (B, H, T_q, d_k)
        k = self.split_heads(self.w_k(x_kv))   # (B, H, T_k, d_k)
        v = self.split_heads(self.w_v(x_kv))   # (B, H, T_k, d_k)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)  # (B, H, T_q, T_k)
        if mask is not None:  # mask broadcasts to (B, H, T_q, T_k); False = blocked
            scores = scores.masked_fill(~mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)       # (B, H, T_q, T_k), each row sums to 1
        self.last_attn = attn.detach()
        attn = self.attn_drop(attn)

        out = attn @ v                         # (B, H, T_q, T_k) @ (B, H, T_k, d_k) -> (B, H, T_q, d_k)
        out = out.transpose(1, 2).contiguous().view(B, T_q, d)  # merge heads -> (B, T_q, d)
        return self.w_o(out)                   # (B, T_q, d)


class FeedForward(nn.Module):
    """Position-wise FFN: Linear(d -> d_ff) -> GELU -> Linear(d_ff -> d), applied to each token separately."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # (B, T, d) -> (B, T, d_ff) -> (B, T, d)


class EncoderBlock(nn.Module):
    """Pre-LN encoder block: self-attention (bidirectional, padding mask) + FFN, each with a residual."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)                                    # (B, T, d)
        x = x + self.drop(self.attn(h, h, pad_mask))      # residual, (B, T, d)
        x = x + self.drop(self.ffn(self.ln2(x)))          # residual, (B, T, d)
        return x


class DecoderBlock(nn.Module):
    """Pre-LN decoder block: masked self-attention -> cross-attention -> FFN.
    With cross_attention=False it is a GPT-style block (used by DecoderLM)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, cross_attention: bool = True):
        super().__init__()
        self.ln1, self.ln3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout) if cross_attention else None
        self.ln2 = nn.LayerNorm(d_model) if cross_attention else None
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, y: torch.Tensor, self_mask: torch.Tensor,
                memory: torch.Tensor | None = None, memory_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.ln1(y)                                                      # (B, T, d)
        y = y + self.drop(self.self_attn(h, h, self_mask))                   # causal self-attn, (B, T, d)
        if self.cross_attn is not None:
            # queries from the decoder (B, T, d); keys/values from encoder memory (B, S, d)
            y = y + self.drop(self.cross_attn(self.ln2(y), memory, memory_mask))  # (B, T, d)
        y = y + self.drop(self.ffn(self.ln3(y)))                             # (B, T, d)
        return y
