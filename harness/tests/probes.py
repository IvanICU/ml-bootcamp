"""probes.py — behavioural graders for the silent bugs.

Each probe encodes ONE conceptual failure that a green loss curve will not reveal.
They are the machine version of "stare at the failure signature until you recognise it".
Framework: torch (CPU). These import nothing from src/ — the test files wire src -> probe.
"""
from __future__ import annotations
import torch


# ─────────────────────────────────────────────────────────────────────────────
# GATE A — pretraining core
# ─────────────────────────────────────────────────────────────────────────────


def probe_attention_matches_reference(attention_fn, B=2, H=2, T=5, d=8, seed=0):
    """attention() must equal the reference softmax(QK^T/sqrt(d)+mask)V — VALUES, not
    just causal support. Catches two bugs that leak past a support-only test:
      - omitting the 1/sqrt(d) scale
      - swapping Q and K (K@Q^T): still lower-triangular, so a mask-only probe passes
    """
    g = torch.Generator().manual_seed(seed)
    Q = torch.randn(B, H, T, d, generator=g)
    K = torch.randn(B, H, T, d, generator=g)
    V = torch.randn(B, H, T, d, generator=g)
    scores = (Q @ K.transpose(-1, -2)) / (d ** 0.5)
    mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
    scores = scores.masked_fill(mask, float("-inf"))
    ref = torch.softmax(scores, dim=-1) @ V
    out, _ = attention_fn(Q, K, V, causal=True)
    err = (out - ref).abs().max().item()
    return {"ok": err < 1e-5, "max_err": err,
            "msg": "attention output != softmax(QK^T/sqrt(d))V => missing 1/sqrt(d) scale or Q/K swapped"}


def probe_model_is_causal(model, vocab_size, T=8, seed=0):
    """The GPT itself (not just the bare attention fn) must be causal: perturbing the
    input token at position p must NOT change logits at positions < p. Catches a block
    that calls attention(..., causal=False) — invisible to a probe that only ever tests
    the standalone attention function with causal=True hardcoded.
    """
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, vocab_size, (1, T), generator=g)
    p = T // 2
    idx2 = idx.clone()
    idx2[0, p] = (int(idx[0, p]) + 1) % vocab_size   # change one future token
    with torch.no_grad():
        l1 = model(idx)[:, :p, :]
        l2 = model(idx2)[:, :p, :]
    drift = (l1 - l2).abs().max().item()
    return {"ok": drift < 1e-6, "drift": drift,
            "msg": "changing token at position p moved a logit at position <p => model is not causal"}


def probe_uses_position(model, vocab_size, T=8, seed=0):
    """The model must USE positional information. Feed a constant-token sequence: without
    a positional embedding every position produces identical logits (identical token,
    identical attended values); with one they differ. Catches a GPT that forgot +pos_emb
    — which probe_predicts_next cannot see when token value coincides with position.
    """
    c = 1 % vocab_size
    idx = torch.full((1, T), c, dtype=torch.long)
    with torch.no_grad():
        logits = model(idx)[0]                        # [T, V]
    spread = (logits - logits.mean(dim=0, keepdim=True)).abs().max().item()
    return {"ok": spread > 1e-4, "spread": spread,
            "msg": "constant-token input gives identical logits at every position => no positional embedding"}


def probe_trainstep_is_cross_entropy(train_step, model, opt, vocab_size, B=4, T=16, seed=0):
    """train_step's OWN reported loss must be cross-entropy: on a fresh model its first
    value ≈ ln(vocab). Catches an MSE-on-softmax train_step (its loss ≈ 1, not ln(V)) that
    still 'overfits' and 'predicts next' because those probes are loss-family-agnostic.
    """
    import math
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, vocab_size, (B, T), generator=g)
    first = float(train_step(model, opt, idx))
    expected = math.log(vocab_size)
    return {"ok": abs(first - expected) < 0.7, "first_loss": first, "expected_ln_vocab": expected,
            "msg": "train_step's initial loss is not ≈ ln(vocab) => not cross-entropy (e.g. MSE on probs)"}


def probe_mask_leakage(attention_fn, B=2, H=2, T=6, d=8, seed=0):
    """A causal model's output at position t MUST NOT depend on inputs at t' > t.

    Three independent detonations, because the future leaks through THREE channels:
      (1) perturb a future VALUE  -> catches "no mask at all"
      (2) perturb a future KEY    -> catches the multiplicative-mask bug (future key
                                     stays in the softmax DENOMINATOR, corrupting
                                     every past weight even though its value path is 0)
      (3) weight rows must sum to 1 -> a mult-by-0/1 mask leaves rows summing to <1
    Additive -inf-before-softmax passes all three; the classic wrong masks each fail one.

    attention_fn(Q,K,V, causal=True) -> (out[B,H,T,d], weights[B,H,T,T])
    """
    g = torch.Generator().manual_seed(seed)
    Q = torch.randn(B, H, T, d, generator=g)
    K = torch.randn(B, H, T, d, generator=g)
    V = torch.randn(B, H, T, d, generator=g)
    out1, w1 = attention_fn(Q, K, V, causal=True)

    # (1) future value
    V2 = V.clone(); V2[:, :, -1, :] += 100.0
    outV, _ = attention_fn(Q, K, V2, causal=True)
    leak_v = (out1[:, :, :-1, :] - outV[:, :, :-1, :]).abs().max().item()

    # (2) future key
    K2 = K.clone(); K2[:, :, -1, :] += 100.0
    outK, _ = attention_fn(Q, K2, V, causal=True)
    leak_k = (out1[:, :, :-1, :] - outK[:, :, :-1, :]).abs().max().item()

    # (3) each row is a probability distribution over the causal support
    row_sums = w1.sum(dim=-1)
    row_err = (row_sums - 1.0).abs().max().item()

    leaked = max(leak_v, leak_k)
    ok = leaked < 1e-6 and row_err < 1e-5
    return {"ok": ok, "leak_via_value": leak_v, "leak_via_key": leak_k,
            "row_sum_err": row_err,
            "msg": "future token changed a past output, or weights don't sum to 1 "
                   "=> causal mask is leaking (additive -inf fixes all three)"}


def probe_predicts_next(train_step, model, opt, vocab_size, T=12, steps=400, seed=0):
    """The model must learn NEXT-token, not SELF-token. Catches the +1 target-shift bug.

    Overfit a strictly-increasing sequence [0,1,...,T-1]. A correctly-shifted model,
    fed a prefix ending in token k-1, must predict k. A model whose train_step forgot
    the +1 shift learns the identity map and predicts k-1 (repeats the last token).
    overfit-one-batch cannot see this bug (self-copy is also trivially learnable), so
    this is a SEPARATE lock.  train_step(model,opt,idx)->loss.
    """
    assert T <= vocab_size
    seq = torch.arange(T).unsqueeze(0)          # [1,T], tokens 0..T-1
    for _ in range(steps):
        train_step(model, opt, seq)
    bad = []
    with torch.no_grad():
        for k in range(3, T):                    # feed prefix seq[:k], expect next = k
            logits = model(seq[:, :k])           # [1,k,V]
            pred = int(logits[0, -1].argmax())
            if pred != k:
                bad.append((k, pred))
    return {"ok": len(bad) == 0, "wrong": bad,
            "msg": "model predicts self not next => targets not shifted by +1 in train_step"}


def probe_loss_at_init(model, vocab_size, B=4, T=16, seed=0):
    """Before any training a well-initialised LM predicts uniform => loss ≈ ln(vocab).

    A loss far below ln(vocab) at step 0 means label leakage or a target/logits
    misalignment; far above means an init/scale bug.
    """
    import math
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, vocab_size, (B, T), generator=g)
    with torch.no_grad():
        logits = model(idx)                      # [B,T,vocab]
        logits = logits.reshape(-1, vocab_size)
        targets = idx.reshape(-1)                 # cheap: just need a valid CE
        loss = torch.nn.functional.cross_entropy(logits, targets).item()
    expected = math.log(vocab_size)
    return {"ok": abs(loss - expected) < 0.7, "loss": loss, "expected_ln_vocab": expected,
            "msg": "loss@init should be ≈ ln(vocab); large gap => init/scale or leakage bug"}


def probe_overfit_one_batch(train_step, model, opt, vocab_size, B=4, T=16, steps=200, seed=0):
    """A correct model+loss+optimizer MUST drive one fixed batch to ~0 loss.

    This is the fastest end-to-end correctness signal in all of deep learning.
    If it cannot memorise 4 sequences, something upstream (grad flow, target shift,
    residual, optimizer step) is broken. train_step(model,opt,idx)->loss(float).
    """
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, vocab_size, (B, T), generator=g)
    first = last = None
    for s in range(steps):
        loss = float(train_step(model, opt, idx))
        if s == 0:
            first = loss
        last = loss
    return {"ok": last < 0.05, "first": first, "last": last,
            "msg": "could not overfit one batch => broken grad flow / target shift / residual"}


def probe_exact_resume(run_fn, ckpt_fn, resume_fn, seed=0):
    """Interrupting and resuming a run MUST reproduce the uninterrupted run bit-for-bit.

    run_fn(total_steps, seed) -> final_state_vector (torch tensor)
    ckpt_fn(at_step, seed)    -> opaque checkpoint after `at_step` steps
    resume_fn(ckpt, remaining_steps) -> final_state_vector
    Non-exactness => RNG state, optimizer moments, or data-iterator position not saved.
    """
    total = 20
    ref = run_fn(total, seed)
    ck = ckpt_fn(total // 2, seed)
    resumed = resume_fn(ck, total - total // 2)
    diff = (ref - resumed).abs().max().item()
    return {"ok": diff < 1e-6, "max_diff": diff,
            "msg": "resume != continuous run => RNG/optimizer/data-cursor not checkpointed"}


# ─────────────────────────────────────────────────────────────────────────────
# GATE B — post-training / RL
# ─────────────────────────────────────────────────────────────────────────────

def probe_score_function_unbiased(estimator_fn, n_samples=200_000, seed=0):
    """The REINFORCE estimator must be UNBIASED for a toy where the truth is closed-form.

    Toy: 2-action softmax policy with logits θ=(θ0,θ1), reward r(a)=[1.0, 0.0].
    J(θ)=E[r]=p0. Analytic dJ/dθ0 = p0*p1, dJ/dθ1 = -p0*p1.
    estimator_fn(theta, n_samples, seed, baseline=0) returns the PER-SAMPLE stack
    [n_samples, 2] of score-function contributions r·∇log π(a). We mean it here.
    If biased (stop-gradient misplaced, or a pathwise derivative through a sampled
    discrete action) the mean will not converge to the analytic gradient.
    """
    theta = torch.tensor([0.4, -0.2], dtype=torch.float64)
    p = torch.softmax(theta, dim=0)
    p0, p1 = p[0].item(), p[1].item()
    analytic = torch.tensor([p0 * p1, -p0 * p1], dtype=torch.float64)
    stack = torch.as_tensor(estimator_fn(theta, n_samples, seed, 0.0), dtype=torch.float64)
    est = stack.mean(dim=0)
    err = (est - analytic).abs().max().item()
    # MC noise ~ 1/sqrt(n); tolerance generous but far tighter than any O(1) bias
    return {"ok": err < 5e-3, "estimate": est.tolist(), "analytic": analytic.tolist(),
            "max_err": err, "msg": "estimate != analytic ∇E[r] => estimator is biased"}


def probe_baseline_reduces_variance(estimator_fn, seed=0):
    """A constant baseline must LOWER variance without adding bias.

    estimator_fn(theta, n_samples, seed, baseline) -> single-sample gradient batch [n,2].
    We compare Var with baseline=0 vs baseline=E[r]. Same mean (unbiased), smaller Var.
    """
    theta = torch.tensor([0.4, -0.2], dtype=torch.float64)
    n = 20_000
    g0 = torch.as_tensor(estimator_fn(theta, n, seed, 0.0), dtype=torch.float64)
    b = torch.softmax(theta, 0)[0].item()  # E[r] = p0
    gb = torch.as_tensor(estimator_fn(theta, n, seed, b), dtype=torch.float64)
    v0 = g0.var(dim=0).sum().item()
    vb = gb.var(dim=0).sum().item()
    same_mean = (g0.mean(0) - gb.mean(0)).abs().max().item() < 1e-2
    return {"ok": (vb < v0) and same_mean, "var_no_baseline": v0, "var_baseline": vb,
            "msg": "baseline must cut variance while keeping the mean (unbiased)"}


def probe_dpo_ref_invariance(dpo_loss_fn, seed=0):
    """DPO loss must be INVARIANT to a constant shift of the reference log-probs.

    Because the partition function Z(x) cancels in the Bradley-Terry pairwise ratio,
    adding the same constant c to ref_chosen and ref_rejected must not change the loss.
    If it does, the log-ratio structure (π/π_ref) is wrong.

    dpo_loss_fn(pi_c, pi_r, ref_c, ref_r, beta) -> scalar loss
    """
    g = torch.Generator().manual_seed(seed)
    pi_c, pi_r = torch.randn(8, generator=g), torch.randn(8, generator=g)
    ref_c, ref_r = torch.randn(8, generator=g), torch.randn(8, generator=g)
    beta = 0.1
    l1 = float(dpo_loss_fn(pi_c, pi_r, ref_c, ref_r, beta))
    c = 3.7
    l2 = float(dpo_loss_fn(pi_c, pi_r, ref_c + c, ref_r + c, beta))
    # SIGN: raising chosen logprob must lower the loss
    l_better = float(dpo_loss_fn(pi_c + 1.0, pi_r, ref_c, ref_r, beta))
    # PAIRING: ref_c pairs with the CHOSEN response, ref_r with the REJECTED one.
    # Raising ref_c alone shrinks (pi_c - ref_c) => loss must INCREASE.
    # Raising ref_r alone shrinks (pi_r - ref_r) => loss must DECREASE.
    # A cross-wired loss (pi_c-ref_r, pi_r-ref_c) responds with the opposite signs.
    l_refc_up = float(dpo_loss_fn(pi_c, pi_r, ref_c + 1.0, ref_r, beta))
    l_refr_up = float(dpo_loss_fn(pi_c, pi_r, ref_c, ref_r + 1.0, beta))
    ok = (abs(l1 - l2) < 1e-5) and (l_better < l1) and (l_refc_up > l1) and (l_refr_up < l1)
    return {"ok": ok, "loss": l1, "loss_shifted_ref": l2, "loss_more_chosen": l_better,
            "loss_refc_up": l_refc_up, "loss_refr_up": l_refr_up,
            "msg": "DPO loss must ignore a constant ref shift (Z cancels), drop when chosen↑, "
                   "rise when ref_chosen↑ and drop when ref_rejected↑ (correct ref pairing)"}


def audit_reward_hack(proxy_curve, true_curve, window=5):
    """Goodhart auditor: flag the step where proxy reward keeps rising while true
    objective turns down. Not something you implement — a lens on your RL run.

    proxy_curve, true_curve: equal-length sequences of floats over training.
    Returns the first step index where proxy is still increasing but true has
    decreased over `window`, or None. A non-None result IS the reward-hack.
    """
    n = min(len(proxy_curve), len(true_curve))
    for t in range(window, n):
        proxy_up = proxy_curve[t] > proxy_curve[t - window]
        true_down = true_curve[t] < true_curve[t - window]
        if proxy_up and true_down:
            return {"hacked_at": t, "proxy": proxy_curve[t], "true": true_curve[t],
                    "msg": "proxy↑ while true↓ => optimiser is gaming the reward"}
    return None
