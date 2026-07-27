"""train.py — the training step + exact-resume machinery. Gate A.

train_step is graded by probe_overfit_one_batch.
run_fn/ckpt_fn/resume_fn are graded by probe_exact_resume: a run interrupted and
resumed must reproduce the uninterrupted run BIT-FOR-BIT. That forces you to
checkpoint everything stateful: model params, optimizer moments, RNG state, and
the data-iterator position.
"""
from __future__ import annotations
import torch


def train_step(model, opt, idx: torch.Tensor) -> float:
    """One optimizer step on a batch idx [B,T]. Return the scalar loss (float).

    logits = model(idx[:, :-1])            <- inputs are all but last
    targets = idx[:, 1:]                   <- targets are shifted by +1 (THE bug to avoid)
    loss = cross_entropy(logits.reshape(-1,V), targets.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    """
    raise NotImplementedError("type the train step (mind the +1 target shift)")


# ── exact resume: implement these three so probe_exact_resume passes ──

def run_fn(total_steps: int, seed: int) -> torch.Tensor:
    """Fresh model+opt seeded by `seed`; train total_steps on RNG-generated batches;
    return a flat tensor of all model parameters (the final state vector)."""
    raise NotImplementedError("uninterrupted reference run")


def ckpt_fn(at_step: int, seed: int):
    """Same run as run_fn but STOP after at_step; return an opaque checkpoint object
    capturing model state, optimizer state, RNG state, and the step counter."""
    raise NotImplementedError("checkpoint after at_step")


def resume_fn(ckpt, remaining_steps: int) -> torch.Tensor:
    """Restore everything from ckpt and train remaining_steps more; return the final
    state vector. Must equal run_fn(at_step+remaining_steps, seed) bit-for-bit."""
    raise NotImplementedError("resume from checkpoint")
