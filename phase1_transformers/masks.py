"""Attention masks. Convention: True = "may attend", False = "blocked".

All masks are shaped to broadcast against attention scores of shape (B, H, T_q, T_k).

Run the toy test:  python phase1_transformers/masks.py
"""
import torch


def make_padding_mask(ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """Block attention TO padding keys.  ids: (B, T) -> mask: (B, 1, 1, T)"""
    return (ids != pad_id)[:, None, None, :]  # (B, 1, 1, T_k)


def make_causal_mask(T: int, device=None) -> torch.Tensor:
    """Position i may attend to positions <= i only.  -> (1, 1, T, T) lower-triangular"""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None, :, :]  # (1, 1, T, T)


def make_decoder_self_mask(ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """Causal AND padding, for decoder self-attention.  ids: (B, T) -> (B, 1, T, T)"""
    return make_padding_mask(ids, pad_id) & make_causal_mask(ids.size(1), ids.device)  # (B,1,1,T)&(1,1,T,T)->(B,1,T,T)


if __name__ == "__main__":
    PAD = 0
    batch = torch.tensor([[5, 6, 7, 8],      # full sequence
                          [5, 6, PAD, PAD]])  # length 2 + 2 padding
    print("toy batch (0 = PAD):\n", batch, "\n")

    pm = make_padding_mask(batch, PAD)
    print("padding mask", tuple(pm.shape), "(1 = key can be attended):\n", pm.int().squeeze(1).squeeze(1), "\n")

    cm = make_causal_mask(4)
    print("causal mask", tuple(cm.shape), "(row = query position, col = key position):\n", cm.int()[0, 0], "\n")

    dm = make_decoder_self_mask(batch, PAD)
    print("decoder self-attention mask for sequence 2", tuple(dm.shape), ":\n", dm.int()[1, 0], "\n")

    # what the model does with it: scores -> -inf where blocked -> softmax
    scores = torch.zeros(2, 1, 4, 4)                       # (B, H, T_q, T_k) all-equal scores
    weights = scores.masked_fill(~dm, float("-inf")).softmax(-1)
    print("attention weights for sequence 2 (uniform scores, after mask + softmax):\n", weights[1, 0].round(decimals=2))
    assert torch.allclose(weights.sum(-1), torch.ones(2, 1, 4)), "rows must sum to 1"
    assert (weights[1, 0, :, 2:] == 0).all(), "padding keys must get zero weight"
    assert (weights[0, 0].triu(1) == 0).all(), "future keys must get zero weight"
    print("\nall mask checks passed")
