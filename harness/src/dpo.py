"""dpo.py — the DPO loss. Gate B.

Graded by probe_dpo_ref_invariance: the loss must be invariant to a constant shift
of the reference log-probs (the partition function Z(x) cancels in the pairwise
Bradley-Terry ratio) AND must decrease when the chosen response's log-prob rises.

Derivation you are encoding (see theory atlas Ch 12):
  KL-regularised optimum:  π*(y|x) ∝ π_ref(y|x) exp(r(x,y)/β)
  invert:                  r(x,y) = β log(π*/π_ref) + β log Z(x)
  plug into Bradley-Terry:  Z(x) cancels in r(chosen)-r(rejected)
  => loss = -log σ( β[(logπ_c - logπ_ref_c) - (logπ_r - logπ_ref_r)] )
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def dpo_loss(pi_c: torch.Tensor, pi_r: torch.Tensor,
             ref_c: torch.Tensor, ref_r: torch.Tensor, beta: float) -> torch.Tensor:
    """All args are sequence log-probs (summed over tokens), shape [batch].
    Return the scalar mean DPO loss.

    logits = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    loss   = -logsigmoid(logits).mean()
    """
    raise NotImplementedError("type the DPO loss (note where ref cancels)")
