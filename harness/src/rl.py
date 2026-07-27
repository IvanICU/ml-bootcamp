"""rl.py — the score-function (REINFORCE) estimator. Gate B.

This is the whole of Regime B in one toy. Graded by:
  probe_score_function_unbiased    — MC estimate must equal the closed-form ∇E[r]
  probe_baseline_reduces_variance  — a constant baseline cuts variance, keeps the mean

Toy MDP (one step, no state): 2-action softmax policy π(a)=softmax(θ)[a],
reward r=[1.0, 0.0]. You must estimate ∇_θ E_{a~π}[r(a)] WITHOUT differentiating
through the sampled action (you can't — it's discrete). Use the score-function
identity ∇E[r] = E[ r · ∇log π(a) ].
"""
from __future__ import annotations
import torch


def score_function_estimate(theta: torch.Tensor, n_samples: int, seed: int,
                            baseline: float = 0.0):
    """Return a length-2 tensor: the Monte-Carlo estimate of ∇_θ E[r].

    g = torch.Generator().manual_seed(seed)
    for each of n_samples:
        sample a ~ Categorical(softmax(theta))          <- torch.multinomial
        logp = log softmax(theta)[a]
        grad_logp = ∇_θ logp        = onehot(a) - softmax(theta)   (derive this)
        contribution = (r[a] - baseline) * grad_logp    <- baseline subtracted here
    return the MEAN contribution over samples.

    For probe_baseline_reduces_variance you must ALSO be callable to return the
    per-sample matrix [n_samples, 2] (see the probe) — return the stacked
    contributions when the grader needs the variance, the mean otherwise.
    Simplest: always return the [n_samples,2] stack; the unbiased probe means it.
    """
    raise NotImplementedError("type the score-function estimator")
