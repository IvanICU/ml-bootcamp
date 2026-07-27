# ml_bootcamp — the cumulative build repo (machine-graded)

**The rule:** *I derive the theory for you without limit. You type every line of graded code yourself.*
I never write your `src/`, never hand you a patch, never silently fix. After you've tried, I point at the
one suspect line — no more. The gates below are the only judge that matters; a green loss curve is not.

## Layout
```
theory/      the proof-grade atlas (read-only input to your head)
src/         YOU fill these. Each starts as a contract + NotImplementedError.
tests/       MY graders. gradcheck.py + probes.py = the exam. Do not edit to pass.
configs/     tiny.json — CPU-tiny by design
evals/ reports/   your run outputs, failure-signature screenshots
```

## Run the gates
```bash
./run_gates.sh              # or: -k mask   to run one
```
Every test SKIPS while its `src/` stub is unfilled, and turns green the moment your
implementation is correct. Mastery = the gate is green **and** you can re-derive why.

## Gate A — pretraining core (fill in this order)
| test | src file | the bug it catches |
|---|---|---|
| `manual_backprop_gradcheck` | `src/manual_backprop.py` | wrong hand-derived chain rule (vs finite differences) |
| `attention_no_mask_leak` | `src/attention.py` | causal mask leaks the future (value **and** key channel; rows must sum to 1) |
| `attention_matches_reference` | `src/attention.py` | attention **values** wrong — missing 1/√d scale, or Q/K swapped (both survive a mask-only test) |
| `model_is_causal` | `src/transformer.py` | the GPT itself isn't causal end-to-end (a block calling `causal=False`) |
| `uses_position` | `src/transformer.py` | forgot the positional embedding (constant-token input ⇒ identical logits everywhere) |
| `loss_at_init` | `src/transformer.py` | init/scale wrong — loss@init must ≈ ln(vocab) |
| `overfit_one_batch` | `+ src/train.py` | broken grad flow / dropped residual / dead optimizer |
| `predicts_next_not_self` | `src/train.py` | forgot the **+1 target shift** (model learns identity) |
| `trainstep_is_cross_entropy` | `src/train.py` | loss isn't CE (e.g. MSE-on-probs — overfit/predicts-next can't see it) |
| `exact_resume` | `src/train.py` | resume ≠ continuous run — RNG/optimizer/data-cursor not checkpointed; **seed** must be used |

## Gate B — post-training / RL
| test | src file | the bug it catches |
|---|---|---|
| `score_function_unbiased` | `src/rl.py` | biased estimator (missing the `-p` score term / pathwise through a discrete sample) |
| `baseline_reduces_variance` | `src/rl.py` | baseline that changes the mean (not just the variance) |
| `dpo_ref_invariance` | `src/dpo.py` | log-ratio structure wrong — a constant ref shift must cancel (Z(x)); loss must drop when chosen↑ |
| `reward_hack_auditor` | (tool demo) | Goodhart: proxy↑ while true↓ |

## Why you can trust the graders
Every probe is **positive-controlled** (a hidden correct reference passes all of them) and
**negative-controlled** (each planted bug is actually caught). The reference impls live in scratchpad,
never in this repo, so they never spoil your exercises. An adversarial pass then attacked the graders
themselves with wrong-but-plausible code and found **7 false-passes** — a non-causal, unscaled, no-position
"GPT" once cleared the whole gate; an MSE loss and a Q/K swap slipped through. Those holes are now closed
by the `attention_matches_reference`, `model_is_causal`, `uses_position`, and `trainstep_is_cross_entropy`
probes and the DPO ref-pairing checks (13 bugs planted, all 13 caught).
