"""transformer.py — a tiny GPT. Gate A.

Graded by probe_loss_at_init (loss@init ≈ ln(vocab)) and, together with train.py,
probe_overfit_one_batch (must reach ~0 on a fixed batch). The classic silent bugs
this catches: forgetting +position_embedding, dropping a residual add, and not
shifting targets by +1.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class GPT(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, n_layer: int = 2,
                 n_head: int = 4, max_T: int = 64):
        """Build: token embedding, positional embedding, n_layer transformer blocks
        (attention + MLP, each with a residual and a pre-LayerNorm), final LayerNorm,
        and an unembedding to vocab logits. You may reuse src/attention.py.
        """
        super().__init__()
        raise NotImplementedError("build the GPT module")

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: [B,T] int64 token ids.  Return logits [B,T,vocab_size].

        h = tok_emb(idx) + pos_emb(positions)      <- the '+pos' that is easy to forget
        for block in blocks: h = h + block(h)      <- the residual that is easy to drop
        return unembed(final_ln(h))
        """
        raise NotImplementedError("type the forward pass")
