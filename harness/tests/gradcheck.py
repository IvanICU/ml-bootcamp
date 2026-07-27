"""gradcheck.py — the single most important grader in the whole bootcamp.

WHY THIS EXISTS
    Backprop is the one thing you cannot eyeball. A wrong hand-derived gradient
    still runs, still produces a plausible-looking loss curve, and silently
    learns the wrong thing. The ONLY external judge is the definition of the
    derivative itself:  df/dx ≈ (f(x+eps) - f(x-eps)) / (2 eps).

    So: you write the analytic backward BY HAND (no autograd). This tool perturbs
    every parameter, measures the true numerical gradient, and reports the worst
    relative disagreement. If your backward is wrong, this number is O(1), not O(eps^2).

CONTRACT (what you implement to be graded)
    A "differentiable function" is a pair:
        forward(params: dict[str, np.ndarray], x) -> (loss: float, cache)
        backward(params, cache, x) -> grads: dict[str, np.ndarray]   # same keys/shapes as params
    `loss` must be a scalar. `grads[k]` must be d loss / d params[k].

This module is a GRADER. It imports nothing from src/. Pure numpy.
"""
from __future__ import annotations
import numpy as np


def numeric_grad(f, params: dict, x, eps: float = 1e-5) -> dict:
    """Central-difference gradient of scalar f(params, x) wrt every element of every param.

    f: (params, x) -> scalar loss   (must NOT mutate params)
    Returns dict of same shapes as params.
    """
    g = {}
    for k, p in params.items():
        p = np.asarray(p, dtype=np.float64)
        gk = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"], op_flags=["readonly"])
        while not it.finished:
            idx = it.multi_index
            orig = p[idx]
            p[idx] = orig + eps
            params[k] = p
            fp = float(f(params, x))
            p[idx] = orig - eps
            params[k] = p
            fm = float(f(params, x))
            p[idx] = orig
            params[k] = p
            gk[idx] = (fp - fm) / (2 * eps)
            it.iternext()
        g[k] = gk
    return g


def rel_error(a: np.ndarray, b: np.ndarray, atol: float = 1e-9) -> float:
    """Symmetric relative error, robust near zero. 0 = identical, ~1 = totally wrong.

    Elements where BOTH |a| and |b| are below the finite-difference noise floor `atol`
    are treated as matching (rel 0). Without this, a genuinely-zero analytic gradient
    (e.g. an inactive ReLU unit) compared against ~1e-10 numeric rounding noise reports
    rel_error ≈ 1 — a false FAIL on a 100%-correct backward.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = np.abs(a - b)
    denom = np.maximum(np.abs(a) + np.abs(b), 1e-12)
    rel = diff / denom
    rel = np.where((np.abs(a) < atol) & (np.abs(b) < atol), 0.0, rel)  # both tiny => match
    return float(np.max(rel))


def check_backward(forward, backward, params: dict, x, eps: float = 1e-5,
                   tol: float = 1e-5, verbose: bool = True) -> dict:
    """Grade a hand-written backward against finite differences.

    forward:  (params, x) -> (loss, cache)
    backward: (params, cache, x) -> grads dict
    Returns {'ok': bool, 'max_rel_error': float, 'per_param': {k: rel_err}}.
    'ok' is True iff every parameter's gradient matches to `tol`.
    """
    def loss_only(p, x):
        return forward(p, x)[0]

    loss, cache = forward(params, x)
    analytic = backward(params, cache, x)
    numeric = numeric_grad(loss_only, {k: np.array(v, dtype=np.float64) for k, v in params.items()}, x, eps)

    per = {}
    for k in params:
        if k not in analytic:
            per[k] = float("inf")  # you forgot to return a gradient for this param
            continue
        per[k] = rel_error(analytic[k], numeric[k])
    worst = max(per.values()) if per else float("inf")
    ok = worst < tol
    if verbose:
        print(f"[gradcheck] loss={loss:.6f}  worst_rel_err={worst:.2e}  tol={tol:.0e}  {'PASS' if ok else 'FAIL'}")
        for k, e in sorted(per.items(), key=lambda kv: -kv[1]):
            flag = "  <-- WRONG" if e >= tol else ""
            print(f"    {k:20s} rel_err={e:.2e}{flag}")
    return {"ok": ok, "max_rel_error": worst, "per_param": per}
