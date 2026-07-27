"""manual_backprop.py — YOUR hand-derived backward pass. NO autograd here.

This is Gate A's foundation. You derive d loss / d param by hand and type it.
The grader (tests/gradcheck.py) checks it against finite differences. If your
chain rule is wrong, worst_rel_err will be O(1) instead of O(1e-7).

Network: x -> h = relu(W1 x + b1) -> logits = W2 h + b2 -> softmax CE loss vs target.
params keys: 'W1','b1','W2','b2'.  x is a dict {'x': [d_in], 'y': int target class}.

FORBIDDEN: torch, jax, any .backward(), autograd.grad. Pure numpy only.
"""
from __future__ import annotations
import numpy as np


def mlp_forward(params: dict, x: dict):
    """Return (loss: float, cache).  cache is whatever your backward needs.

    Steps you must implement:
      z1 = W1 @ x + b1 ; h = relu(z1)
      z2 = W2 @ h + b2 ; p = softmax(z2)
      loss = -log p[y]     (cross-entropy for a single target class y)
    Return the scalar loss and a cache dict with the intermediates.
    """
    raise NotImplementedError("derive and type the forward pass")


def mlp_backward(params: dict, cache, x: dict) -> dict:
    """Return grads dict with the SAME keys/shapes as params: dW1,db1,dW2,db2.

    Derive these by hand:
      dz2 = p - onehot(y)          <- the clean softmax+CE gradient (prove it)
      dW2 = outer(dz2, h) ; db2 = dz2
      dh  = W2.T @ dz2
      dz1 = dh * (z1 > 0)          <- relu' is the indicator
      dW1 = outer(dz1, x) ; db1 = dz1
    """
    raise NotImplementedError("derive and type the backward pass")
