"""Gate A — pretraining core. Green = you can build a correct tiny LM from scratch."""
import numpy as np
import torch
import pytest
from conftest import run_or_skip, assert_probe
import probes
import gradcheck


# ── A1: hand-derived backward matches finite differences ──────────────────────
def test_manual_backprop_gradcheck():
    from src import manual_backprop as mb
    rng = np.random.default_rng(0)
    d_in, d_hid, d_out = 4, 5, 3
    params = {
        "W1": rng.standard_normal((d_hid, d_in)) * 0.5,
        "b1": np.zeros(d_hid),
        "W2": rng.standard_normal((d_out, d_hid)) * 0.5,
        "b2": np.zeros(d_out),
    }
    x = {"x": rng.standard_normal(d_in), "y": 2}
    # skip if forward stub not done
    run_or_skip(mb.mlp_forward, params, x)
    res = gradcheck.check_backward(mb.mlp_forward, mb.mlp_backward, params, x, tol=1e-5)
    assert res["ok"], f"hand backward disagrees with finite diff: {res}"


# ── A2: causal mask does not leak the future ─────────────────────────────────
def test_attention_no_mask_leak():
    from src.attention import attention
    run_or_skip(attention, torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2))
    assert_probe(probes.probe_mask_leakage(attention))


# ── A2b: attention VALUES match the reference (1/sqrt(d) scale, no Q/K swap) ──
def test_attention_matches_reference():
    from src.attention import attention
    run_or_skip(attention, torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2))
    assert_probe(probes.probe_attention_matches_reference(attention))


# ── A2c: the GPT itself is causal end-to-end (not just the bare attention fn) ─
def test_model_is_causal():
    from src.transformer import GPT
    V = 50
    model = run_or_skip(GPT, V)
    assert_probe(probes.probe_model_is_causal(model, V))


# ── A2d: the model actually uses positional information ──────────────────────
def test_uses_position():
    from src.transformer import GPT
    V = 50
    model = run_or_skip(GPT, V)
    assert_probe(probes.probe_uses_position(model, V))


# ── A3: loss at init ≈ ln(vocab) ─────────────────────────────────────────────
def test_loss_at_init():
    from src.transformer import GPT
    V = 50
    model = run_or_skip(GPT, V)
    assert_probe(probes.probe_loss_at_init(model, V))


# ── A4: can overfit one batch to ~0 (end-to-end grad flow) ───────────────────
def test_overfit_one_batch():
    from src.transformer import GPT
    from src.train import train_step
    V = 50
    model = run_or_skip(GPT, V)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    # probe if train_step stub is done
    run_or_skip(train_step, model, opt, torch.randint(0, V, (2, 8)))
    assert_probe(probes.probe_overfit_one_batch(train_step, model, opt, V))


# ── A4b: model learns NEXT-token, not SELF (catches the +1 target-shift bug) ──
def test_predicts_next_not_self():
    from src.transformer import GPT
    from src.train import train_step
    V = 50
    model = run_or_skip(GPT, V)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    run_or_skip(train_step, model, opt, torch.randint(0, V, (1, 12)))
    assert_probe(probes.probe_predicts_next(train_step, model, opt, V))


# ── A4c: train_step's own loss is cross-entropy, not MSE-on-probs ────────────
def test_trainstep_is_cross_entropy():
    from src.transformer import GPT
    from src.train import train_step
    V = 50
    model = run_or_skip(GPT, V)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    run_or_skip(train_step, model, opt, torch.randint(0, V, (2, 8)))
    # fresh model so the "first loss ≈ ln(V)" reading is at initialization
    model2 = GPT(V)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=3e-3)
    assert_probe(probes.probe_trainstep_is_cross_entropy(train_step, model2, opt2, V))


# ── A5: interrupted+resumed run == uninterrupted run, bit for bit ────────────
def test_exact_resume():
    from src.train import run_fn, ckpt_fn, resume_fn
    run_or_skip(run_fn, 2, 0)
    assert_probe(probes.probe_exact_resume(run_fn, ckpt_fn, resume_fn))
    # and the seed must actually be used: different seeds => different runs
    a = run_fn(20, 0)
    b = run_fn(20, 1)
    assert (a - b).abs().max().item() > 1e-6, "run_fn ignores its seed argument (seed=0 == seed=1)"
