"""attention.py — scaled dot-product attention. Gate A.

Graded by probe_mask_leakage: if your causal mask is multiplicative (mult by 0)
instead of additive (-inf before softmax), or off-by-one, a FUTURE token will
change a PAST output and the probe catches it exactly.
"""
from __future__ import annotations
import torch


def attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, causal: bool = True):
    """Q,K,V: [B, H, T, d].  Return (out [B,H,T,d], weights [B,H,T,T]).

    scores = Q @ K^T / sqrt(d)                 <- derive the 1/sqrt(d) from Var
    if causal: set scores[i,j]=-inf for j>i    <- ADDITIVE -inf, then softmax
    weights = softmax(scores, dim=-1)          <- numerically stable (subtract max)
    out = weights @ V

    Pitfall the grader hunts: masking by multiplying softmax output by a 0/1 matrix
    leaks probability mass (rows no longer sum to 1) AND lets exp(0)=1 contribute.
    """
    raise NotImplementedError("type scaled dot-product attention with an additive causal mask")
