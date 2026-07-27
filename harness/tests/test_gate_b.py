"""Gate B — post-training / RL. Green = you understand the endogenous-source regime."""
import torch
from conftest import run_or_skip, assert_probe
import probes


# ── B1: score-function estimator is unbiased (== closed-form ∇E[r]) ──────────
def test_score_function_unbiased():
    from src.rl import score_function_estimate
    run_or_skip(score_function_estimate, torch.tensor([0.4, -0.2], dtype=torch.float64), 4, 0, 0.0)
    assert_probe(probes.probe_score_function_unbiased(score_function_estimate))


# ── B2: a baseline cuts variance without adding bias ─────────────────────────
def test_baseline_reduces_variance():
    from src.rl import score_function_estimate
    run_or_skip(score_function_estimate, torch.tensor([0.4, -0.2], dtype=torch.float64), 4, 0, 0.0)
    assert_probe(probes.probe_baseline_reduces_variance(score_function_estimate))


# ── B3: DPO loss ignores a constant ref shift (Z cancels) and drops when chosen↑
def test_dpo_ref_invariance():
    from src.dpo import dpo_loss
    run_or_skip(dpo_loss, torch.zeros(2), torch.zeros(2), torch.zeros(2), torch.zeros(2), 0.1)
    assert_probe(probes.probe_dpo_ref_invariance(dpo_loss))


# ── B4: reward-hack auditor demo (the tool works on a known Goodhart curve) ──
def test_reward_hack_auditor_detects_goodhart():
    # proxy keeps rising, true objective turns down at step 6 -> must be flagged
    proxy = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99]
    true = [0.1, 0.3, 0.5, 0.6, 0.62, 0.6, 0.5, 0.4, 0.3, 0.2]
    hit = probes.audit_reward_hack(proxy, true)
    assert hit is not None and hit["hacked_at"] >= 5, f"auditor missed the hack: {hit}"
