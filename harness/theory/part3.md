# Part 3 — Autoregressive Modeling, Attention, the Transformer Block, and Decoding

_Covers source chapters 5–8. Predecessors: Ch.1 (risk / ERM), Ch.2 (KL / MLE / cross-entropy), Ch.3
(reverse-mode differentiation), Ch.4 (stochastic optimization). Successors: Ch.9 (endogenous-source
score-function identity), Ch.10–11 (baselines, advantage, PPO), Ch.12 (DPO), Ch.13 (group-relative
updates, reward hacking) — those chapters change the SOURCE/SCORE/UPDATE slots that act on the same
REPRESENT object built here._

Epistemic tags follow the atlas's own hygiene contract (Design §4 P4): **[D]** = follows from stated
assumptions by explicit derivation; **[C]** = requires construction/testing/profiling to confirm;
**[E]** = depends on model, scale, data, or measurement protocol; **[R]** = convention, API shape, or
calibrated operational fact. Untagged sentences are structural bookkeeping (definitions, notation).

Each core object below is presented through the fifteen-heading dossier (0–14) fixed by the Design
Contract §5. Closely related quantities that do not rise to the level of an independent object
(teacher forcing, shifted-tensor packing) are folded into the dossier of the object they serve, in the
sections where the dossier explicitly calls for that content (Construction, Executable consequences).

---

# 5. Autoregressive Modeling: From the Chain Rule of Probability to the Next-Token Loss

## 5.A The Autoregressive Factorization and the Next-Token NLL

### 0. Roadmap coordinate

This is the REPRESENT + SCORE pairing for the fixed-source regime (Ch.1, Ch.3.1) specialized to
sequence data: REPRESENT = a conditional density over the next token given a prefix; SCORE = the
likelihood criterion whose population form is forward-KL / MLE, established in Ch.2.2. Chapter 5
answers a narrower question than Ch.2: not "why does likelihood scoring correspond to forward KL" but
"how does a sequence joint distribution decompose into a trainable per-token loss at all." Chapters 6–7
supply the parametric family \(p_\theta\) (attention + transformer block); Chapter 8 supplies the ACT
map that turns \(p_\theta\) into emitted tokens.

### 1. Ontological type

An identity, not a design choice: the chain rule of probability applied to a joint law over an ordered
tuple of random variables \(x_1,\dots,x_T\). The learned object is a **family of conditional densities**
\(\{p_\theta(\cdot\mid x_{<t})\}_{t=1}^T\), realized in practice as one parameter-shared function of a
variable-length prefix. The loss built from it, the next-token NLL, is a **functional on trajectories**:
it maps a sequence and a model to a scalar.

### 2. The obstruction

A joint law \(p_\theta(x_{1:T})\) over long discrete sequences cannot be tabulated (the sample space is
exponential in \(T\)) and cannot be scored by a single undifferentiated network output — there is no
way to read off "the probability of a whole sentence" from one forward pass without some way to combine
\(T\) local judgments. The obstruction is: **how do you turn a joint-probability estimation problem
into a sequence of problems small enough to parametrize and to supervise with dense per-position
signal?** The chain rule of probability is the resolution: it is a re-expression of the *same* joint,
not an approximation of it, so nothing is lost in the decomposition.

### 3. Primitive data

- A vocabulary \(\mathcal V\) and a sequence \(x_{1:T}\in\mathcal V^T\) (post-tokenization).
- A parametric conditional \(p_\theta(x_t\mid x_{<t})\), realized by a shared network evaluated with a
  causal information constraint (Ch.6–7 supply this network; here it is treated as a black box that
  outputs a distribution over \(\mathcal V\) at every position from a single forward pass).
- A base measure: since \(\mathcal V\) is finite and discrete, all "densities" below are probability
  mass functions and "differentiability under the integral" reduces to ordinary finite-sum algebra.

### 4. Assumptions

- The chain rule of probability holds unconditionally for any joint law with well-defined
  conditionals — this needs no regularity assumption beyond the conditionals being well-defined
  (no zero-measure conditioning events). **[D]**
- \(p_\theta(x_t\mid x_{<t})\) is modeled as depending on the *realized* prefix \(x_{<t}\), which is
  exactly the historical trajectory, not a summary or a fixed-order Markov window — this is a modeling
  choice about the parametric family, not a further probabilistic assumption. **[R]**
- Training assumes access to the *ground-truth* prefix at every position (teacher forcing, §5.A.6
  below); this is a computational convenience whose correctness as a training procedure needs a
  separate argument (below), not a probabilistic axiom.

### 5. Construction

**Step 1 — the identity.** For any joint law over \(x_{1:T}\),
\[
p(x_{1:T}) = p(x_1)\prod_{t=2}^T p(x_t\mid x_{1:t-1}),
\]
written uniformly with the convention \(x_{<1}=\varnothing\) as
\[
p_\theta(x_{1:T}) = \prod_{t=1}^T p_\theta(x_t\mid x_{<t}).
\]
This is the chain rule of probability: \(p(A\cap B) = p(A)\,p(B\mid A)\) applied recursively along the
sequence index. It holds for *every* joint distribution over an ordered tuple, autoregressive or not —
autoregressive *modeling* is the choice to parametrize the right-hand side directly with a shared
network rather than to parametrize the left-hand side and marginalize.

**Step 2 — negative log-likelihood.** Taking \(-\log\) of a product of positive numbers converts it into
a sum (this needs only \(p_\theta(x_t\mid x_{<t}) > 0\) for the sequence actually observed, so that
\(\log\) is defined):
\[
-\log p_\theta(x_{1:T}) = -\sum_{t=1}^T \log p_\theta(x_t\mid x_{<t}).
\]

**Step 3 — identify with cross-entropy.** Each summand \(-\log p_\theta(x_t\mid x_{<t})\) is exactly the
categorical cross-entropy / NLL term of Ch.2.4, evaluated at the one-hot target \(x_t\), with the model
distribution *conditioned on the realized history*. So next-token loss is not a separate design choice
made "because it works" — it is what Ch.2's categorical NLL becomes once the population point \(z\) is
itself a full sequence and is unpacked one coordinate at a time. **[D]**

**Step 4 — teacher forcing.** Training substitutes the *ground-truth* prefix \(x_{<t}\) (from the
dataset) into every conditional term, not the model's own greedy/sampled continuation. Two
consequences, both direct: (a) all \(T\) conditional terms can be scored from **one** forward pass, given
a network architecture whose computation at position \(t\) is constrained to depend only on
\(x_{\le t}\) (the causal mask of Ch.6.4 is exactly this constraint, enforced structurally rather than
by \(T\) separate forward passes); (b) because training conditions on ground truth while generation
(Ch.8) conditions on the model's own rollout, the distribution of prefixes seen at train time and at
generation time can diverge — this mismatch is called *exposure bias*. Whether it is a first-order
practical bottleneck, and what mitigates it, is an empirical question the source text explicitly
declines to settle. **[E]**

**Step 5 — batched, masked mean.** Given the raw sequence \([x_1,\dots,x_T]\), define
\[
X = [x_1,\dots,x_{T-1}], \qquad Y = [x_2,\dots,x_T],
\]
i.e. the input tensor and the target tensor are the *same* sequence shifted by one position — position
\(t\) of \(X\) predicts position \(t\) of \(Y\), which is position \(t+1\) of the original sequence. For
a batch, logits have shape `[B,T,V]` (**[R]**, framework convention) and a standard cross-entropy API
expects a 2-D input, so both tensors are flattened:
\[
[B,T,V]\to[BT,V],\qquad [B,T]\to[BT].
\]
Padding tokens must be excluded, since they are not real supervision signal. With a binary mask
\(m_{bt}\in\{0,1\}\) (1 = real token, 0 = pad), the trained quantity is the mask-weighted mean NLL:
\[
L = \frac{\displaystyle\sum_{b,t} m_{bt}\left[-\log p_\theta(y_{bt}\mid x_{b,<t})\right]}
       {\displaystyle\sum_{b,t} m_{bt}}.
\]
This is not a new loss; it is the Step-2 sum restricted to valid positions and renormalized by the valid
count rather than by \(BT\), so that batches with different amounts of padding remain comparable.

### 6. Step-by-step derivation (of the claim: NLL is exact, not heuristic)

Claim: \(-\log p_\theta(x_{1:T}) = \sum_{t=1}^T \ell_{\mathrm{CE}}(t)\) where \(\ell_{\mathrm{CE}}(t)\) is
the ordinary categorical cross-entropy loss at position \(t\) — i.e. next-token prediction trained with
per-position cross-entropy summed over positions is *exactly* full-sequence MLE, with no approximation
error introduced by the decomposition.

1. Fix a sequence \(x_{1:T}\) with \(p_\theta(x_{1:T})>0\).
2. By the chain rule (Step 1), \(p_\theta(x_{1:T}) = \prod_{t=1}^T p_\theta(x_t\mid x_{<t})\); every
   factor on the right is strictly positive because the product is (a finite product of nonnegative
   numbers is positive iff every factor is positive).
3. \(\log\) is a strictly increasing bijection on \((0,\infty)\), so it commutes with products via
   \(\log(ab) = \log a + \log b\); apply this \(T-1\) times to the \(T\)-fold product:
   \(\log p_\theta(x_{1:T}) = \sum_{t=1}^T \log p_\theta(x_t\mid x_{<t})\).
4. Negate both sides: \(-\log p_\theta(x_{1:T}) = \sum_{t=1}^T \bigl[-\log p_\theta(x_t\mid x_{<t})\bigr]\).
5. By definition (Ch.2.4), \(-\log p_\theta(x_t\mid x_{<t})\) evaluated at the true label \(x_t\) *is*
   the categorical cross-entropy loss \(\ell_{\mathrm{CE}}(t)\) of a |\(\mathcal V\)|-way classifier whose
   input is the prefix \(x_{<t}\).
6. Summing over \(t\) reproduces exactly the population NLL of the sequence; no term was dropped,
   approximated, or reweighted. \(\blacksquare\) **[D]**

The only place empirical judgment enters is *outside* this identity: whether teacher forcing (Step 4)
degrades what is learned relative to the exact sequence-level objective the identity describes, because
training and generation condition on different-provenance prefixes.

### 7. Equivalent forms

- Sum-of-per-position-CE form (Step 2/5), used for the loss actually implemented.
- Product-of-conditionals form (Step 1), used for exact-likelihood reasoning (e.g. rescoring a
  candidate sequence, comparing two sequences' likelihoods).
- Exponentiated mean form (perplexity, §5.B) — a monotone reparametrization of the *mean* per-token NLL,
  not of the sequence-level NLL.

### 8. Invariances and symmetries

- The identity of Step 1–4 is invariant to *how* \(p_\theta(x_t\mid x_{<t})\) is parametrized — it holds
  whether the conditional is realized by an RNN, a causally-masked transformer, or a hand-built n-gram
  table. What Ch.6–7 contribute is a *specific, efficient, differentiable* realization, not a
  modification of this identity.
- The masked-mean loss (Step 5) is invariant to batch composition only in expectation, not per-batch:
  the loss value for one minibatch depends on how much padding it contains relative to another
  minibatch of the same nominal size, unless the normalization uses the *global* valid-token count
  rather than a per-batch one — a common source of subtly different effective learning rates across
  batches if unnoticed. **[E]** (an implementation/protocol fact, not a mathematical necessity)

### 9. Geometry / probability / computation

Probabilistically, the identity is exact measure-theoretic bookkeeping (a finite discrete sample space
needs no measure-theoretic machinery beyond conditional probability's definition). Computationally, the
identity is what licenses training in **one parallel forward pass per sequence**: because the *target*
computation is a sum of \(T\) independent-looking terms, and because a causally-masked architecture can
produce all \(T\) conditionals from one pass, the \(O(T)\)-term sum in Step 2 is not an \(O(T)\)-pass
training loop.

### 10. Boundary of validity

- The chain rule itself has no boundary — it is a probability identity, unconditionally true for any
  joint law with well-defined conditionals.
- What *can* fail: (a) if any true conditional term along the observed sequence is assigned probability
  exactly 0 by the model, \(\log p_\theta(x_t\mid x_{<t}) = -\infty\) and the sum is not a real number —
  in practice this is why models are never trained to emit hard zeros (softmax with finite logits
  cannot); (b) teacher forcing's parallelism assumption requires the causal constraint to be enforced
  *structurally* by the architecture (Ch.6.4's mask) — if it is not, position \(t\)'s prediction can leak
  information from \(x_{>t}\), silently invalidating the "one pass = \(T\) independent conditionals"
  claim (§5.A.13 gives a direct test for this failure).

### 11. Counterexample / failure signature

A model trained with next-token CE can achieve low training loss while still producing degenerate
generations (repetition loops, incoherent long-range structure) because the NLL identity says nothing
about the *rollout* distribution induced by feeding the model's own samples back in — that is precisely
the exposure-bias gap flagged in Step 4, and it is a property of the *training protocol*, not a flaw in
the chain-rule identity itself.

### 12. Neighboring objects

- Ch.2.4 categorical cross-entropy — the per-position term this chapter sums.
- Ch.6 attention — the mechanism realizing \(p_\theta(x_t\mid x_{<t})\) with a causal constraint.
- Ch.9 score-function identity — the analogous decomposition for a *trajectory* return under an
  endogenous (policy-dependent) source law; note the type difference: here \(x_{1:T}\sim\) a fixed
  target law \(q\) that \(\theta\) does not influence (fixed-source regime, Ch.1/Ch.3.1); in Ch.9,
  \(\tau\sim p_\theta\) itself, which is exactly the boundary the Design Contract §3.3 insists on
  restating at every bridge.

### 13. Executable consequences

Shape and masking are where this identity is silently violated in code. Two checks:

```python
# --- (a) shape assertion for the shift + flatten pipeline ---
def check_shift_and_flatten(x, logits, pad_id):
    B, T = x.shape
    assert logits.shape == (B, T - 1, logits.shape[-1]) or logits.shape == (B, T, logits.shape[-1]), \
        "logits must align 1:1 with either the T-1 input or the full T sequence before shifting"
    X = x[:, :-1]
    Y = x[:, 1:]
    assert X.shape == Y.shape == (B, T - 1)
    mask = (Y != pad_id).float()
    flat_logits = logits[:, :T-1, :].reshape(B * (T - 1), -1)
    flat_targets = Y.reshape(B * (T - 1))
    flat_mask = mask.reshape(B * (T - 1))
    assert flat_logits.shape[0] == flat_targets.shape[0] == flat_mask.shape[0]
    return flat_logits, flat_targets, flat_mask

# --- (b) exact-identity numerical check: sum of per-position CE == sequence NLL ---
def check_nll_identity(model, x, pad_id):
    # x: [T] single unpadded sequence
    logp_sum = 0.0
    for t in range(1, len(x)):
        logits_t = model(x[:t])[-1]          # depends only on prefix x[:t]
        logp_t = log_softmax(logits_t)[x[t]]
        logp_sum += logp_t.item()
    logp_batched = -masked_mean_ce(model_all_positions(x), x[1:], mask=ones_like(x[1:])) * (len(x) - 1)
    assert abs(logp_sum - logp_batched) < 1e-4, "teacher-forced batched loss must equal the sum of sequential conditionals"
```
Check (b) is the direct executable form of §5.A.6: if the causal mask leaks future tokens, the
single-pass batched computation will silently disagree with the strictly-sequential recomputation,
because the batched forward pass would be using information the sequential one structurally cannot see.

### 14. Oral examination prompts

1. Why is next-token cross-entropy an *identity* rather than a *design choice* — what would it mean for
   an alternative sequence loss to also be "exact" MLE?
2. If a model were trained with teacher forcing but the architecture allowed position \(t\) to attend to
   \(x_{t+1}\), which step of the derivation (6.2–6.5) breaks, and what does the loss value then
   measure?
3. Construct a joint distribution over 3 tokens for which the chain-rule factorization holds but a
   *fixed-order Markov* approximation (conditioning only on \(x_{t-1}\)) provably does not — what
   invariant of your example forces the failure?

---

## 5.B Perplexity — the Exponentiated Mean NLL

### 0. Roadmap coordinate

An evaluation functional built on top of §5.A, not an independent training object — it belongs to the
EVALUATE slot of the typed design grammar (Design §4), not REPRESENT or SCORE.

### 1. Ontological type

A monotone reparametrization of a *mean* negative log-likelihood: a positive real number, not a
probability and not a count.

### 2. The obstruction

Raw mean NLL is in nats (or bits), a log-scale quantity with no immediate intuitive size. Perplexity
maps it back to a number with a naive "effective branching factor" reading, at the cost of that reading
being only approximately literal.

### 3. Primitive data

A sequence (or corpus) of \(N\) scored positions and the per-position NLL values
\(-\log p(x_i\mid x_{<i})\) from §5.A.

### 4. Assumptions

- The average is taken with natural-log NLL (the source is explicit about this — perplexity built from
  a log base other than \(e\) requires the matching exponential base). **[R]**
- All \(N\) positions are commensurable, i.e. scored under the *same tokenizer* (see Boundary below).

### 5. Construction

\[
\bar L = -\frac1N\sum_{i=1}^N \log p(x_i\mid x_{<i}), \qquad \operatorname{PPL} = e^{\bar L}.
\]

### 6. Step-by-step derivation

1. \(\bar L\) is the arithmetic mean of the per-position NLL terms already derived in §5.A.6 — no new
   probabilistic content.
2. Exponentiating: \(e^{\bar L} = e^{-\frac1N\sum_i \log p_i} = \prod_i p_i^{-1/N}\), i.e. the
   **geometric mean of the reciprocals** of the per-position probabilities (using
   \(e^{\sum_i a_i} = \prod_i e^{a_i}\) and \(e^{-\frac1N\log p_i}= p_i^{-1/N}\)).
3. If every \(p_i\) were exactly \(1/k\) for a fixed integer \(k\) (a hypothetical uniform-over-\(k\)-
   choices model), then \(\operatorname{PPL} = \prod_i k^{1/N} = k\) exactly — this is the source of the
   "effective branching factor" intuition.
4. In the general (non-uniform) case, PPL is a geometric-mean statistic of reciprocal probabilities; it
   equals \(k\) only in that degenerate uniform case, so calling it "the number of choices the model is
   really considering" is a heuristic reading of Step 3's special case, not a literal count for a real,
   non-uniform, trained model. **[D]** for the algebra, **[E]** for the "effective branching factor"
   *interpretation* as a description of real model behavior.

### 7. Equivalent forms

\(\operatorname{PPL}=e^{\bar L}\); \(\bar L = \log \operatorname{PPL}\); geometric-mean-of-reciprocal
form (Step 2).

### 8. Invariances and symmetries

None with respect to tokenization — see Boundary.

### 9. Geometry / probability / computation

A single scalar summary; computationally just `exp(mean(nll))` over the masked positions of §5.A.5.

### 10. Boundary of validity

- **Not comparable across tokenizers.** If model A uses a tokenizer with a larger average token length
  (fewer, denser tokens per unit text) than model B, A's per-token NLL is computed over "bigger" units of
  information, and a lower PPL under A does not mean A models the underlying text better —
  tokenization changed what "per position" means. **[D]** (direct consequence of Step 2's geometric-mean
  form being taken per *token*, and tokens not being a fixed unit across tokenizers.)
- Perplexity says nothing about calibration, generation quality, or exposure bias (§5.A.11) — it is
  purely a likelihood summary on teacher-forced, ground-truth-conditioned prefixes.

### 11. Counterexample

Two models with identical PPL under their own tokenizers can have very different held-out log-likelihood
per *character* or per *byte* — the standard fix is to report bits-per-byte or bits-per-character
instead of per-token PPL when comparing across tokenizers. **[R]**

### 12. Neighboring objects

§5.A NLL (the quantity averaged); Ch.2 KL/MLE (the population objective this scalar summarizes empirically).

### 13. Executable consequences

```python
def perplexity(model, sequences, pad_id):
    total_nll, total_count = 0.0, 0
    for x in sequences:
        Y = x[1:]
        logits = model(x[:-1])
        nll = cross_entropy(logits, Y, reduction="none")
        mask = (Y != pad_id).float()
        total_nll += (nll * mask).sum().item()
        total_count += mask.sum().item()
    mean_nll = total_nll / total_count
    return math.exp(mean_nll)

# Boundary-of-validity regression test: same text, two tokenizers, PPL must NOT be compared raw.
def test_ppl_not_tokenizer_invariant(model_a, tok_a, model_b, tok_b, text):
    ppl_a = perplexity(model_a, [tok_a.encode(text)], tok_a.pad_id)
    ppl_b = perplexity(model_b, [tok_b.encode(text)], tok_b.pad_id)
    bpb_a = ppl_to_bits_per_byte(ppl_a, tok_a, text)
    bpb_b = ppl_to_bits_per_byte(ppl_b, tok_b, text)
    # only bpb_a vs bpb_b is a licensed comparison; ppl_a vs ppl_b is not.
```

### 14. Oral examination prompts

1. Derive the geometric-mean-of-reciprocals form of PPL from the definition, and state exactly the
   condition under which PPL equals a literal branching factor.
2. Two tokenizers segment the same corpus into a different number of tokens. Explain, from Step 2's
   formula, why the resulting PPL values are not on the same scale, and what quantity *is* comparable.

---

# 6. Attention: From Learnable Retrieval to the Matrix Formula

## 6.A Scaled Dot-Product Attention

### 0. Roadmap coordinate

Attention is the REPRESENT-slot mechanism that realizes \(p_\theta(x_t\mid x_{<t})\) from §5.A with a
**content-dependent**, rather than fixed-topology, communication pattern between positions. It is
trained by backprop (Ch.3) and optimized by Ch.4's methods; it is wrapped by the residual/normalization
scaffold of Ch.7; its inference-time cost structure is analyzed in Ch.8.4 (KV cache).

### 1. Ontological type

A **data-dependent convex combination operator**: for each query position, a set of nonnegative weights
summing to 1 (produced by softmax over similarity scores) that linearly combines a set of value vectors.
It is not a lookup table and not a fixed linear map — the *coefficients themselves* are functions of the
input.

### 2. The obstruction

Convolution and recurrence commit, at model-definition time, to a fixed local (or fixed-recency)
communication structure between sequence positions: which positions can influence which is decided by
architecture, not by content. But the positions relevant to predicting a given token are content-
dependent and can be arbitrarily far away. The obstruction is: **construct a differentiable, learnable
mechanism where the read pattern between positions is chosen by the content itself, not baked into the
architecture's topology.**

### 3. Primitive data

- Key–value pairs \((k_j,v_j)_{j=1}^T\).
- A query \(q_i\) for each position \(i\) that will read from the keys/values.
- A similarity scoring function \(s(q_i,k_j)\), here specialized to the dot product.
- An input matrix \(X\in\mathbb R^{T\times d_{\mathrm{model}}}\) and three learned linear maps
  \(W_Q,W_K\in\mathbb R^{d_{\mathrm{model}}\times d_k}\), \(W_V\in\mathbb R^{d_{\mathrm{model}}\times d_v}\).

### 4. Assumptions

- At initialization, the coordinates \(q_r,k_r\) of a query/key pair are treated as random variables
  with \(\mathbb E[q_r]=\mathbb E[k_r]=0\), \(\operatorname{Var}(q_r)=\operatorname{Var}(k_r)=1\),
  \(q_r\perp k_r\) for each coordinate \(r\), and the \(d_k\) coordinate-pairs \((q_r,k_r)\) mutually
  **independent** across \(r\) — this last clause is needed (see §6.A.6) for variance to add across the sum.
  Note it must be genuine independence of the *pairs*, not mere uncorrelatedness of the raw \(q_r,k_r\):
  uncorrelated coordinates can still have \(\operatorname{Cov}(q_rk_r,q_sk_s)\ne0\), which would break the
  sum. This is exactly what "independent" is doing work for
  in the derivation. This is a **statement about initialization statistics**, not a claim that hold
  after training. **[D]** given the stated assumptions; **[E]** as a description of a trained network.

### 5. Construction

\[
Q = XW_Q,\quad K = XW_K,\quad V = XW_V, \qquad S = QK^\top \in \mathbb R^{T\times T}, \quad S_{ij}=q_i^\top k_j.
\]
\[
A = \operatorname{softmax}_{\text{row-wise}}(S), \qquad O = AV.
\]
This is exactly the abstract form of §6.A.1 specialized to \(s(q_i,k_j)=q_i^\top k_j\), computed for all
\((i,j)\) pairs simultaneously as one matrix product.

### 6. Step-by-step derivation

**(a) The \(1/\sqrt{d_k}\) scaling — full variance derivation.**

Claim: under §6.A.4's assumptions, \(\operatorname{Var}(q^\top k) = d_k\), hence
\(\operatorname{Var}(q^\top k/\sqrt{d_k}) = 1\).

1. \(q^\top k = \sum_{r=1}^{d_k} q_r k_r\) by definition of the dot product.
2. \(\mathbb E[q_r k_r] = \mathbb E[q_r]\,\mathbb E[k_r] = 0\cdot 0 = 0\), using \(q_r\perp k_r\) and both
   means zero.
3. \(\operatorname{Var}(q_r k_r) = \mathbb E[(q_r k_r)^2] - (\mathbb E[q_r k_r])^2 = \mathbb E[q_r^2 k_r^2] - 0\).
4. Since \(q_r \perp k_r\), the functions \(q_r^2\) and \(k_r^2\) of independent variables are themselves
   independent, so \(\mathbb E[q_r^2 k_r^2] = \mathbb E[q_r^2]\,\mathbb E[k_r^2]\).
5. \(\mathbb E[q_r^2] = \operatorname{Var}(q_r) + \mathbb E[q_r]^2 = 1 + 0 = 1\); identically
   \(\mathbb E[k_r^2]=1\). Hence \(\operatorname{Var}(q_r k_r) = 1\cdot 1 = 1\) for every \(r\).
6. \(\operatorname{Var}(q^\top k) = \operatorname{Var}\!\left(\sum_r q_r k_r\right) = \sum_r
   \operatorname{Var}(q_r k_r) + \sum_{r\ne s}\operatorname{Cov}(q_r k_r, q_s k_s)\). The
   cross-covariance terms \(\operatorname{Cov}(q_rk_r,q_sk_s)\) vanish by the pair-**independence** clause of §6.A.4, leaving
   \(\operatorname{Var}(q^\top k) = \sum_{r=1}^{d_k} 1 = d_k\).
7. Standard deviation of the raw dot product is therefore \(\sqrt{d_k}\), which **grows without bound**
   as \(d_k\) grows; feeding an unbounded-variance logit into softmax drives the row toward a one-hot
   vector regardless of which position is "really" most relevant (softmax saturates), and the gradient
   of softmax with respect to its input vanishes in that saturated regime.
8. Dividing by \(\sqrt{d_k}\): \(\operatorname{Var}(q^\top k/\sqrt{d_k}) =
   \operatorname{Var}(q^\top k)/d_k = d_k/d_k = 1\), restoring an \(O(1)\) variance regardless of
   \(d_k\), i.e. the scaling is exactly the factor that cancels the Step 6 growth. \(\blacksquare\)
   **[D]**, conditional on the initialization assumptions of §6.A.4; the qualitative saturation argument
   in Step 7 continues to apply *approximately* mid-training, which is why the scaling is kept
   permanently rather than only at step 0 — but that persistence is an empirical, not derived, fact.
   **[E]**

**(b) Causal masking must be additive \(-\infty\), not multiplicative zero.**

Goal: forbid query \(i\) from attending to key \(j\) whenever \(j>i\).

*Wrong construction.* Zero out the forbidden logits: \(S'_{ij}=0\) for \(j>i\), \(S'_{ij}=S_{ij}\)
otherwise. Concretely, for \(T=3\), query \(i=1\), suppose \(S_{11}=2\) and forbid \(j=2,3\):
\(S' = [2,\,0,\,0]\). Since \(e^0=1\), softmax gives
\[
A_{1,:} = \frac{[e^2, e^0, e^0]}{e^2+e^0+e^0} = \frac{[e^2,1,1]}{e^2+2} \approx [0.786,\,0.107,\,0.107],
\]
which places roughly 21% of the attention mass on the two forbidden positions — **not zero**. The bug is
structural, not a rounding issue: setting a *logit* to 0 does not set its *softmax probability* to 0,
because \(\exp(0)=1\) is a substantial, not negligible, positive contribution to the softmax denominator
and numerator, and the amount of leaked mass depends on the unmasked logit's own scale (a larger
\(S_{11}\) leaks less, a smaller one leaks more — the leak is not controlled at all).

*Correct construction.* Add \(-\infty\) to forbidden logits before the softmax:
\[
S'_{ij} = \begin{cases} S_{ij}, & j\le i \\ -\infty, & j>i\end{cases}.
\]
For the same numeric example: \(S' = [2,\,-\infty,\,-\infty]\), and since \(e^{-\infty}=0\),
\[
A_{1,:} = \frac{[e^2,\,0,\,0]}{e^2+0+0} = [1,\,0,\,0],
\]
exactly the intended hard exclusion, for *any* value of \(S_{11}\). In finite-precision arithmetic
\(-\infty\) is realized as a sufficiently negative finite value (e.g. the dtype's minimum representable
value or a large negative constant); two care points follow directly: the constant must be negative
enough, relative to the dtype's exponent range, that its exponential underflows to exactly 0 rather than
a small nonzero number that still perturbs the normalization; and a row that is *entirely* masked (every
entry \(-\infty\)) makes the softmax denominator 0, producing \(0/0\) — a real failure mode, not a
hypothetical one, whenever a masking scheme (e.g. combining a causal mask with a padding mask) can
zero out an entire row.

**(c) Numerically stable softmax and logsumexp.**

1. Definition: \(\operatorname{softmax}(a)_i = e^{a_i}/\sum_j e^{a_j}\).
2. Shift invariance: for any constant \(c\),
   \(\dfrac{e^{a_i-c}}{\sum_j e^{a_j-c}} = \dfrac{e^{-c}e^{a_i}}{e^{-c}\sum_j e^{a_j}} =
   \dfrac{e^{a_i}}{\sum_j e^{a_j}}\) — the \(e^{-c}\) factor cancels between numerator and denominator
   for *any* \(c\), so softmax is invariant to a constant shift of all logits in a row. This is an exact
   algebraic identity, not an approximation.
3. Set \(c=m:=\max_j a_j\). Then every shifted exponent \(a_i-m\le 0\), so every \(e^{a_i-m}\in(0,1]\),
   with the maximizing term hitting exactly \(e^0=1\) — this eliminates overflow (the largest possible
   exponentiated term is bounded by 1) while leaving the mathematical value of softmax unchanged by
   Step 2.
4. \(\log\)-sum-exp uses the identical shift trick on the log-normalizer:
   \(\log\sum_j e^{a_j} = \log\left(e^m\sum_j e^{a_j-m}\right) = m + \log\sum_j e^{a_j-m}\), again exact
   by \(e^{a_j}=e^m e^{a_j-m}\) and \(\log(e^m\cdot X)=m+\log X\). This is the numerically stable way to
   compute the *log*-normalizer directly (needed e.g. for the exact-NLL check in §5.A.13) without ever
   forming the possibly-huge unshifted sum. **[D]** — pure algebra, exact under real-number arithmetic;
   what changes under finite precision is only which intermediate quantities can overflow/underflow, not
   the mathematical identity itself.

### 7. Equivalent forms

- \(O = \operatorname{softmax}(QK^\top/\sqrt{d_k}+M)V\), \(M\) the additive mask (§6.A.6b), unifies
  causal and non-causal attention as the special/general case of the same formula.
- Row-wise: \(o_i = \sum_j \alpha_{ij}v_j\), \(\alpha_{ij}=\exp(s_{ij}-m_i)/\sum_\ell \exp(s_{i\ell}-m_i)\)
  (the stabilized form of §6.A.6c), the "retrieval" reading of §6.A.1.

### 8. Invariances and symmetries

- Softmax's shift invariance (§6.A.6c Step 2) means attention weights are unchanged by adding any
  constant to an entire row of scores — this is what licenses the stabilization trick without changing
  the model's function.
- Attention is **not** permutation-equivariant in position *index* once positional information is
  injected elsewhere in the model (positional encodings, or causal masking itself, which is explicitly
  position-dependent) — the bare dot-product-softmax-aggregate formula, absent any positional signal or
  mask, *is* permutation-equivariant in the key/value set: permuting the \((k_j,v_j)\) pairs identically
  permutes which value gets which weight but leaves the output the same, since summation is
  commutative — the causal mask \(M\) is precisely the object that breaks this symmetry by making the
  weight structure depend on position order.

### 9. Geometry / probability / computation

Row \(i\) of \(A\) is a point on the probability simplex \(\Delta^{T-1}\) — attention output \(o_i\) is
therefore a point in the convex hull of \(\{v_j\}\), never outside it. Computationally, \(S=QK^\top\) is
one \(T\times d_k\) by \(d_k\times T\) matrix product, softmax is a row-wise \(O(T^2)\) elementwise-plus-
reduction operation, and \(O=AV\) is a \(T\times T\) by \(T\times d_v\) product — the dominant cost is
\(O(T^2 d_k + T^2 d_v)\) per attention layer for a sequence of length \(T\) processed in full (non-cached)
parallel form.

### 10. Boundary of validity

- The variance derivation of §6.A.6a is an *initialization-time* statistical statement; nothing in the
  identity guarantees post-training \(q,k\) remain zero-mean, unit-variance, or independent — the fixed
  \(1/\sqrt{d_k}\) constant is kept as a permanently useful normalization even though its exact
  justification is only exact at step 0. **[E]**
- All-masked rows (softmax over an empty support) are undefined (§6.A.6b) and must be special-cased by
  the implementation, not handled by the mathematics.
- Dot-product similarity is one choice of \(s(q_i,k_j)\) among others (additive/MLP attention,
  multiplicative with a learned bilinear form); the scaling argument is specific to the dot-product form
  and does not automatically transfer to a differently-shaped scoring function.

### 11. Counterexample

Setting the mask via multiplication rather than addition (§6.A.6b) is not a hypothetical mistake — it is
a genuine, reproducible bug class: a causally-masked model built this way passes any test that checks
"the output shape is right" or "the loss goes down," while silently leaking future-token information
into earlier positions, producing an artificially easy training loss that does not reflect the true
causal generative task; §6.B.13 gives the direct executable test.

### 12. Neighboring objects

§5.A (attention supplies the \(p_\theta\) it needs); §6.B multi-head attention (this section is a single
head); Ch.7 residual/LayerNorm (the scaffold this block sits inside); Ch.8.4 KV cache (the inference-time
reuse of \(K,V\)); Ch.11 importance ratios (a different, unrelated use of "weighting by a ratio," worth
distinguishing by type from attention weights, which sum to 1 by construction while importance ratios do
not).

### 13. Executable consequences

```python
def mask_leakage_test(model, x, causal_positions_to_check):
    """Perturbing a future token must not change logits at earlier positions."""
    T = x.shape[0]
    logits_base = model(x)  # [T, V]
    for t in causal_positions_to_check:
        x_perturbed = x.clone()
        future = torch.randint(0, model.vocab_size, (1,))
        # perturb strictly after position t
        idx = t + 1 + torch.randint(0, max(T - t - 1, 1), (1,))
        if idx >= T:
            continue
        x_perturbed[idx] = future
        logits_pert = model(x_perturbed)
        assert torch.allclose(logits_base[:t+1], logits_pert[:t+1], atol=1e-5), \
            f"leakage detected: position {t} logits changed after perturbing position {idx.item()}"

def scaling_variance_sanity(d_k, n_trials=10000):
    """Empirical confirmation of the Var(q^T k) = d_k derivation, at init statistics."""
    q = torch.randn(n_trials, d_k)
    k = torch.randn(n_trials, d_k)
    dots = (q * k).sum(-1)
    empirical_var = dots.var().item()
    assert abs(empirical_var - d_k) / d_k < 0.05, f"expected Var≈{d_k}, got {empirical_var}"
    scaled = dots / (d_k ** 0.5)
    assert abs(scaled.var().item() - 1.0) < 0.05
```

### 14. Oral examination prompts

1. Walk through why \(\mathbb E[q_r^2 k_r^2] = \mathbb E[q_r^2]\mathbb E[k_r^2]\) requires independence,
   not just zero covariance, of \(q_r\) and \(k_r\) — construct a toy joint distribution with
   \(\operatorname{Cov}(q_r,k_r)=0\) but \(\mathbb E[q_r^2 k_r^2]\ne \mathbb E[q_r^2]\mathbb E[k_r^2]\).
2. Why does multiplying by a 0/1 mask fail specifically *because* of \(\exp(0)=1\), and what property
   would the activation function need for a multiplicative mask to work correctly?
3. Prove the shift-invariance identity of softmax directly from the definition of \(\exp\), without
   invoking numerical stability as motivation — then explain why that pure identity is what *licenses*
   the numerically-motivated shift by \(\max_j a_j\).
4. If the value vectors \(\{v_j\}\) all lie on a hyperplane not containing the origin, describe the
   geometric region that \(o_i\) is confined to, and relate it to §6.A.9's convex-hull statement.

---

## 6.B Multi-Head Attention

### 0. Roadmap coordinate

A direct extension of §6.A: runs \(h\) independent instances of scaled dot-product attention in parallel
subspaces, then remixes their outputs with a learned projection \(W_O\) before returning to the residual
stream of Ch.7.

### 1. Ontological type

A **parallel ensemble of attention heads followed by a learned linear recombination** — not merely "run
attention \(h\) times and stack," because the final \(W_O\) projection allows information to move across
heads after they have separately aggregated, which a bare stack/concat without \(W_O\) would not permit.

### 2. The obstruction

A single attention head computes one similarity function and one aggregation over one \(d_k\)/\(d_v\)-
dimensional subspace per query. Different kinds of relevant relationships between positions (e.g.
syntactic adjacency vs. long-range coreference) may require *different* similarity geometries
simultaneously. The obstruction: **let the model learn several distinct attention "lenses" at once,
without them being forced to share one score function or one value subspace.**

### 3. Primitive data

Head count \(h\); per-head dimensions \(d_k=d_v=d_{\mathrm{model}}/h\) (**[R]**, the common convention,
not a mathematical necessity — \(d_k\) and \(d_v\) need not equal \(d_{\mathrm{model}}/h\) in general);
per-head projections \(W_Q^{(r)},W_K^{(r)},W_V^{(r)}\) for \(r=1,\dots,h\); an output projection
\(W_O\in\mathbb R^{hd_v\times d_{\mathrm{model}}}\).

### 4. Assumptions

None beyond §6.A's per head; the construction is otherwise purely definitional (how outputs are
combined).

### 5. Construction

\[
O^{(r)} = \operatorname{softmax}\!\left(\frac{Q^{(r)}K^{(r)\top}}{\sqrt{d_k}} + M\right)V^{(r)},
\qquad r=1,\dots,h,
\]
\[
O_{\mathrm{cat}} = \operatorname{Concat}(O^{(1)},\dots,O^{(h)}) \in \mathbb R^{T\times hd_v}, \qquad
O = O_{\mathrm{cat}}W_O.
\]

### 6. Step-by-step derivation (why \(W_O\) is not optional bookkeeping)

1. Each \(O^{(r)}\in\mathbb R^{T\times d_v}\) is a convex combination of *that head's own* value vectors
   only (§6.A.9); concatenation places these \(h\) separately-computed blocks side by side in a single
   row vector of width \(hd_v\), with **no arithmetic mixing across heads** — concatenation is a purely
   structural (indexing) operation, not a linear combination.
2. Without a further linear map, a downstream consumer of \(O_{\mathrm{cat}}\) that itself is a per-
   coordinate operation (e.g. LayerNorm, Ch.7.2) would treat the \(h\) blocks as \(h\) disjoint feature
   groups forever — nothing in the architecture would ever let head \(r\)'s output influence a
   coordinate that "belongs" to head \(s\ne r\)'s block.
3. Left-multiplying by \(W_O\in\mathbb R^{hd_v\times d_{\mathrm{model}}}\) computes, for each output
   coordinate \(k\le d_{\mathrm{model}}\), a weighted sum
   \(O_k = \sum_{r=1}^h \sum_{c=1}^{d_v} (O^{(r)})_c \,(W_O)_{(r,c),k}\) over **every** head's every
   coordinate — this is exactly a learned recombination across heads, injective in principle in exactly
   the same sense any linear map with full column rank is.
4. Hence multi-head attention is not "several independent attentions bolted together": it is several
   independently-aggregated readouts followed by one more learned mixing step that determines how the
   heads' findings recombine before re-entering the residual stream. \(\blacksquare\) **[D]**, a direct
   consequence of matrix multiplication's definition applied to the concatenated block structure.

### 7. Equivalent forms

\(O = O_{\mathrm{cat}} W_O = \sum_{r=1}^h O^{(r)} W_O^{(r)}\) where \(W_O\) is partitioned by row-blocks
into \(W_O^{(r)}\in\mathbb R^{d_v\times d_{\mathrm{model}}}\) — the concatenate-then-project form is
identical to a sum of per-head projections, by the block structure of matrix multiplication; this
equivalent form makes explicit that \(W_O\) can be understood as \(h\) separate "how much does head
\(r\)'s output matter, and along which output coordinates" maps, summed.

### 8. Invariances and symmetries

Permuting the \(h\) heads (relabeling \(r\)) together with the corresponding row-blocks of \(W_O\) leaves
the output \(O\) exactly unchanged — heads are not ordered in any way that matters to the function
computed, only to which parameters get associated with which learned behavior during training.

### 9. Geometry / probability / computation

Splitting \(d_{\mathrm{model}}\) into \(h\) heads of size \(d_{\mathrm{model}}/h\) rather than running one
head at the full width holds total parameter count for \(Q,K,V\) projections roughly fixed while trading
one high-dimensional similarity computation for \(h\) lower-dimensional ones computed in parallel — this
is a computational/representational trade-off (**[E]**, its benefit is empirical), not forced by any
identity in §6.A or §6.B.

### 10. Boundary of validity

The derivation in §6.B.6 assumes concatenation followed by a *single* linear map; architectures that omit
\(W_O\) (rare, but possible in ablations) lose the cross-head mixing property proven there — this is a
direct, checkable structural consequence, not a matter of degree.

### 11. Counterexample

An ablated model with \(W_O\) fixed to a block-diagonal identity-like structure (each head's output
routed only to its own disjoint output coordinates) recovers the "independent attentions bolted
together" model exactly — demonstrating that the cross-head mixing property of §6.B.6 is a genuine
consequence of \(W_O\)'s *generic* (non-block-diagonal) structure, not an automatic property of having
multiple heads at all.

### 12. Neighboring objects

§6.A (the per-head object); Ch.7.1 residual stream (receives \(O\) as the sublayer's output \(F_l(x_l)\)).

### 13. Executable consequences — shape map and the transpose/view bug

```text
X:                    [B, T, D]
QKV projection:       [B, T, 3D]
reshape:              [B, T, 3, H, Dh]         where D = H * Dh
permute:              Q, K, V: [B, H, T, Dh]
scores:               [B, H, T, T]
weights (softmax):    [B, H, T, T]
head output:          [B, H, T, Dh]
transpose back:       [B, T, H, Dh]
merge heads:          [B, T, D]                 <- the dangerous step
```
The danger: `.permute`/`.transpose` change a tensor's *stride metadata* (which memory offsets correspond
to which logical index) without moving any data. A `[B,H,T,Dh]` tensor transposed to `[B,T,H,Dh]` is
generally **not contiguous** in the new logical order — a naive concrete example: a `2x3` tensor with
strides `(3,1)` transposed to `3x2` has strides `(1,3)`; a `.view` call demands the target shape be
expressible via a single contiguous stride pattern, which this generally is not. Two distinct failure
modes follow:
1. `.view()` on the non-contiguous transposed tensor **raises a `RuntimeError`** — a loud, fail-fast bug,
   annoying but immediately caught.
2. `.reshape()` (which silently copies data when necessary) or a coincidentally-still-contiguous shape
   **succeeds without error** but merges head and time-step coordinates using memory strides that do not
   correspond to the *logical* `[B,T,H,Dh]→[B,T,D]` merge the code intended — this is the genuinely
   **silent** bug: shape-legal, runs without complaint, produces numerically wrong (permuted) attention
   outputs.

```python
def check_multihead_shapes(B, T, D, H):
    Dh = D // H
    assert D % H == 0, "d_model must be divisible by num_heads"
    x = torch.randn(B, T, D)
    qkv = torch.randn(B, T, 3 * D)
    qkv = qkv.view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)  # [3, B, H, T, Dh]
    q, k, v = qkv[0], qkv[1], qkv[2]
    assert q.shape == (B, H, T, Dh)
    scores = torch.einsum("bhtd,bhsd->bhts", q, k) / (Dh ** 0.5)
    assert scores.shape == (B, H, T, T)
    weights = scores.softmax(-1)
    out = torch.einsum("bhts,bhsd->bhtd", weights, v)
    assert out.shape == (B, H, T, Dh)
    merged = out.transpose(1, 2)                 # [B, T, H, Dh] — NOT contiguous
    assert not merged.is_contiguous()
    try:
        merged.view(B, T, D)
        raise AssertionError("expected RuntimeError on non-contiguous view")
    except RuntimeError:
        pass
    merged_correct = merged.contiguous().view(B, T, D)  # or merged.reshape(B, T, D)
    assert merged_correct.shape == (B, T, D)
```

### 14. Oral examination prompts

1. Show, by expanding the block-matrix product, that concatenate-then-project equals a sum of per-head
   projections — under what condition on \(W_O\) does this reduce to \(h\) independent attentions with no
   cross-head mixing?
2. Construct a `[B,H,T,Dh]` tensor and a *wrong* reshape sequence that succeeds without raising an error
   but silently swaps which timestep's head-outputs get merged — what stride relationship makes the
   wrong reshape "accidentally" legal?

---

# 7. The Transformer Block: Residual, Normalization, and MLP

## 7.A The Residual Stream

### 0. Roadmap coordinate

The scaffold that turns attention (§6) and the MLP (§7.D) into a stackable, trainable deep network. This
is where Ch.3's reverse-mode machinery meets architecture: the object under analysis here is the
*Jacobian of one residual step* and what it implies for backpropagated gradients across many stacked
layers.

### 1. Ontological type

An additive update rule \(x_{l+1}=x_l+F_l(x_l)\) together with the **persistent-state reading**: the
"residual stream" is a running representation that every sublayer *reads from and writes an increment
to*, rather than a pipeline where each layer fully overwrites its input.

### 2. The obstruction

Stacking many nonlinear layers directly (\(x_{l+1}=F_l(x_l)\), no shortcut) forces every unit of gradient
signal reaching layer \(l\) to have passed through the Jacobian of every layer between \(l\) and the loss;
if those Jacobians are contractive (small operator norm) on average, the gradient vanishes exponentially
in depth. The obstruction: **give gradient a path back to any layer that does not necessarily pass
through every intervening nonlinearity's Jacobian.**

### 3. Primitive data

A sublayer function \(F_l\) (here: multi-head attention, §6.B, or the gated MLP, §7.D) and the residual
stream state \(x_l\in\mathbb R^{d_{\mathrm{model}}}\) at layer \(l\) (per token position, suppressed in
the notation).

### 4. Assumptions

\(F_l\) is differentiable in \(x_l\), with Jacobian \(J_{F_l}(x_l)\), so that the total derivative of a
sum is computable coordinatewise by ordinary multivariable calculus — no further structural assumption on
\(F_l\) is needed for the identity below.

### 5. Construction

\[
x_{l+1} = x_l + F_l(x_l).
\]

### 6. Step-by-step derivation

**(a) Forward Jacobian.**
1. Differentiate both sides of Step 5 with respect to \(x_l\): the map \(x_l\mapsto x_l\) has Jacobian
   \(I\) (the identity matrix), and the map \(x_l\mapsto F_l(x_l)\) has Jacobian \(J_{F_l}(x_l)\) by
   definition.
2. By linearity of differentiation, the Jacobian of a sum is the sum of Jacobians:
   \(\dfrac{\partial x_{l+1}}{\partial x_l} = I + J_{F_l}(x_l)\). \(\blacksquare\) **[D]**

**(b) Backward (reverse-mode) equation.**
1. Let \(L\) be the scalar training loss and define the cotangent \(\bar x_l := \partial L/\partial x_l\)
   (Ch.3's reverse-mode convention: a row/column vector of partials, matching \(x_l\)'s shape).
2. The multivariable chain rule for a scalar function of \(x_{l+1}(x_l)\) gives
   \(\bar x_l = \left(\dfrac{\partial x_{l+1}}{\partial x_l}\right)^{\!\top} \bar x_{l+1}\) — this is
   exactly the vector–Jacobian product that defines reverse-mode automatic differentiation (Ch.3.2).
3. Substitute the forward Jacobian from (a): \(\bar x_l = (I+J_{F_l})^\top \bar x_{l+1}\).
4. Transpose distributes over sums, \((I+J_{F_l})^\top = I^\top + J_{F_l}^\top = I + J_{F_l}^\top\) (the
   identity matrix is its own transpose), so
   \(\bar x_l = \bar x_{l+1} + J_{F_l}^\top \bar x_{l+1}\). \(\blacksquare\) **[D]**

**(c) Reading of (b).** The gradient arriving at layer \(l\) splits into two additive contributions: the
term \(\bar x_{l+1}\), an **exact, unmodified copy** of the downstream gradient (the "identity" or
"highway" contribution — it passed through no matrix multiplication at all), and the term
\(J_{F_l}^\top \bar x_{l+1}\), the sublayer's own correction. This is the precise sense in which the
residual connection "provides a direct gradient path": one additive term in the exact backward equation
is literally the identity map applied to \(\bar x_{l+1}\).

**(d) Stacking \(L\) layers — the telescoping product, and why it does not guarantee good conditioning.**
1. Apply (b) repeatedly, once per layer, from the output layer \(L\) back to layer 0:
   \(\bar x_0 = (I+J_{F_0})^\top(I+J_{F_1})^\top\cdots(I+J_{F_{L-1}})^\top \bar x_L\), i.e. a product of
   \(L\) matrices each of the form \(I+J_{F_l}^\top\), applied in sequence to \(\bar x_L\).
2. This product is **not**, in general, equal to \(I + \sum_l J_{F_l}^\top\) — expanding the product of
   \(L\) binomial-like factors produces \(2^L\) terms (choose, at each layer, either the \(I\) or the
   \(J_{F_l}^\top\) factor), including cross terms like \(J_{F_0}^\top J_{F_2}^\top\) that a naive
   "gradients just add" reading would miss. The presence of an identity summand in *each individual*
   factor does not imply the identity summand dominates, or even survives non-negligibly, in the full
   \(L\)-fold product.
3. Two boundary cases make this precise. If every \(J_{F_l}=0\) (sublayers locally insensitive to their
   input at the current point), the product collapses to \(I^L=I\): perfect, undamped gradient
   preservation — the best case, and exactly what "identity path" suggests. But if instead every
   \(J_{F_l}=-I\) (a deliberately adversarial case, not realistic but valid algebra), each factor becomes
   \(I+(-I)=0\), and the entire product is the zero matrix regardless of how many identity summands were
   present at each individual step — gradient vanishes completely, in spite of the residual connection.
4. Conclusion: the residual identity term guarantees a literal, zero-cost path for gradient at *each
   individual layer* (Step (c)), but stacking \(L\) such layers multiplies \(L\) matrices together, and a
   product of matrices each having a "large" identity component is not thereby guaranteed to be
   well-conditioned — exploding or vanishing gradients across depth remain possible in principle.
   **[D]** for the algebra of Steps 1–3; **[E]** for how close real trained networks come to either
   boundary case in practice.

### 7. Equivalent forms

\(\bar x_l = \bar x_{l+1} + J_{F_l}^\top \bar x_{l+1}\) (additive split, §7.A.6b) is equivalent to
\(\bar x_l = (I+J_{F_l}^\top)\bar x_{l+1}\) (single-matrix form, §7.A.6a transposed) — the two are the
same statement, factored vs. distributed.

### 8. Invariances and symmetries

None beyond ordinary linearity of differentiation; the residual identity holds for *any* differentiable
\(F_l\), regardless of its internal architecture (attention, MLP, or otherwise) — this is what makes it a
reusable scaffold rather than something specific to attention.

### 9. Geometry / probability / computation

Geometrically, \(x_{l+1}\) is \(x_l\) displaced by the vector \(F_l(x_l)\) — the residual stream is a
piecewise-linear-in-the-large-step, locally-nonlinear trajectory through \(\mathbb R^{d_{\mathrm{model}}}\)
as \(l\) increases, with each sublayer contributing one displacement.

### 10. Boundary of validity

The forward and backward identities (a)–(b) are exact and unconditional (only differentiability of
\(F_l\) is needed). What is *not* guaranteed by them: bounded operator norm of the \(L\)-fold product
(Step (d)), and therefore not a guarantee against vanishing/exploding gradients at large depth purely
from the presence of residual connections.

### 11. Counterexample

The \(J_{F_l}=-I\) construction in §7.A.6d.3 is an explicit, fully worked counterexample to "residual
connections prevent vanishing gradients": it satisfies every assumption of the derivation, produces a
mathematically valid Jacobian sequence, and yields exact total vanishing of the backpropagated gradient
after \(L\) layers.

### 12. Neighboring objects

§6.B (a common instantiation of \(F_l\)); §7.B LayerNorm and §7.C pre/post-norm placement (where the
identity path does or does not stay clean of an additional Jacobian factor); Ch.3.2 reverse-mode
differentiation (the general machinery this is a specific instance of); Ch.4 (the optimizer that
consumes the resulting \(\bar\theta\) gradients).

### 13. Executable consequences

```python
def gradient_highway_check(F_layers, x0, loss_fn):
    """Verify the additive split bar{x}_l = bar{x}_{l+1} + J_F^T bar{x}_{l+1} numerically."""
    x = x0.clone().requires_grad_(True)
    xs = [x]
    for F in F_layers:
        x = x + F(x)
        x.retain_grad()          # x is non-leaf; .grad is dropped after backward() without this
        xs.append(x)
    L = loss_fn(xs[-1])
    L.backward()
    # xs[-1].grad is bar{x}_L by construction of autograd; compare the identity-term prediction
    # against a manual vector-Jacobian product for one layer.
    grads = [xi.grad.clone() for xi in xs]
    for l in range(len(F_layers) - 1, -1, -1):
        x_l = xs[l].detach().requires_grad_(True)
        F_out = F_layers[l](x_l)
        vjp = torch.autograd.grad(F_out, x_l, grad_outputs=grads[l+1], retain_graph=True)[0]
        predicted = grads[l+1] + vjp
        assert torch.allclose(predicted, grads[l], atol=1e-4), f"identity-split mismatch at layer {l}"
```

### 14. Oral examination prompts

1. Derive \(\partial x_{l+1}/\partial x_l = I + J_{F_l}\) from first principles, then derive the backward
   equation from it via the chain rule — do not skip the transpose step.
2. Construct a two-layer toy example (explicit small matrices for \(J_{F_0}, J_{F_1}\)) where the
   two-layer product \((I+J_{F_1}^\top)(I+J_{F_0}^\top)\) has a much smaller operator norm than either
   individual factor — what does this say about "residual connections guarantee gradient flow" as a
   blanket claim?

---

## 7.B LayerNorm

### 0. Roadmap coordinate

A per-token normalization map, composed with the residual stream (§7.A) in one of two orders analyzed in
§7.C.

### 1. Ontological type

A deterministic, per-token, per-feature-vector normalizing map \(\mathbb R^d\to\mathbb R^d\), followed by
a learned affine reparametrization.

### 2. The obstruction

Activation scale can drift across layers and across training as parameters change, which destabilizes
optimization (large or wildly varying activation magnitudes interact badly with fixed learning rates).
The obstruction: **normalize each token's feature vector to a controlled scale, without mixing
information across different tokens or different batch elements** (mixing across the batch, as
BatchNorm does, is unusable when batch composition or batch size varies, and is awkward for the
variable-length, single-token-at-a-time inference setting of Ch.8).

### 3. Primitive data

A single token's feature vector \(x\in\mathbb R^d\); a small constant \(\epsilon>0\); learned per-
coordinate scale \(\gamma\in\mathbb R^d\) and shift \(\beta\in\mathbb R^d\).

### 4. Assumptions

None beyond \(d\ge 1\) and \(\epsilon>0\) (needed so the denominator below is never exactly zero even if
\(\sigma^2=0\), e.g. a constant feature vector).

### 5. Construction

\[
\mu=\frac1d\sum_i x_i, \qquad \sigma^2=\frac1d\sum_i (x_i-\mu)^2, \qquad
\widehat x_i = \frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}, \qquad y_i=\gamma_i\widehat x_i+\beta_i.
\]

### 6. Step-by-step derivation (the invariance LayerNorm removes, and what restores it)

Claim: \(\widehat x\) (before the affine step) is invariant, up to sign, to replacing \(x\) with
\(x'=ax+b\mathbf 1\) for any scalar \(a\ne0\) and \(b\in\mathbb R\), in the limit \(\epsilon\to0\).

1. \(\mu' := \frac1d\sum_i x_i' = \frac1d\sum_i(ax_i+b) = a\mu+b\), by linearity of the sum.
2. \(x_i'-\mu' = (ax_i+b)-(a\mu+b) = a(x_i-\mu)\) — the shift \(b\) cancels exactly.
3. \(\sigma'^2 := \frac1d\sum_i(x_i'-\mu')^2 = \frac1d\sum_i a^2(x_i-\mu)^2 = a^2\sigma^2\), using Step 2.
4. \(\widehat x_i' = \dfrac{x_i'-\mu'}{\sqrt{\sigma'^2+\epsilon}} = \dfrac{a(x_i-\mu)}{\sqrt{a^2\sigma^2+\epsilon}}\).
5. In the idealized case \(\epsilon=0\): \(\widehat x_i' = \dfrac{a(x_i-\mu)}{|a|\sqrt{\sigma^2}} =
   \operatorname{sign}(a)\,\widehat x_i\), i.e. exactly invariant up to an overall sign flip if \(a<0\),
   and exactly invariant if \(a>0\). \(\blacksquare\) **[D]** at \(\epsilon=0\).
6. With \(\epsilon>0\) strictly, Step 5's cancellation is only approximate. Carrying \(\epsilon\) through the
   *actually-computed* normalizer \(\widehat x_i=(x_i-\mu)/\sqrt{\sigma^2+\epsilon}\) (the construction's own
   definition), the exact relation is
   \(\widehat x_i' = \operatorname{sign}(a)\,\widehat x_i \cdot
   \sqrt{\dfrac{a^2(\sigma^2+\epsilon)}{a^2\sigma^2+\epsilon}}\), which equals \(\operatorname{sign}(a)\widehat x_i\)
   exactly only when \(a^2=1\) or \(\epsilon=0\) — so the translate-and-positively-rescale invariance is *exact*
   only in the idealized zero-\(\epsilon\) limit (or unit rescale), and is mildly broken by the numerical-stability
   constant precisely when \(a\) is small, a fact the informal statement of the invariance does not usually make
   explicit. (The tidier \(\sqrt{\sigma^2/(\sigma^2+\epsilon/a^2)}\) is what you get only if \(\widehat x_i\) on
   the right denotes the idealized \(\epsilon=0\) quantity of Step 5 rather than the \(\epsilon\)-baked value the
   layer computes — a symbol clash, flagged.) This is a direct algebraic consequence of Step 4, not an added
   empirical claim.
7. The subsequent learned affine map \(y_i=\gamma_i\widehat x_i+\beta_i\) reintroduces exactly the two
   degrees of freedom (an overall scale per coordinate, an overall shift per coordinate) that
   normalization just removed — but now as *learned, trainable* parameters rather than as whatever scale
   and offset the raw pre-activation happened to have.

### 7. Equivalent forms

\(\widehat x = (x-\mu\mathbf 1)/\sqrt{\sigma^2+\epsilon}\) (vector form); the affine step can be folded
into an adjacent linear layer's weight/bias at inference time in some implementations, since
\(\gamma_i\widehat x_i+\beta_i\) is itself an affine map of \(\widehat x\).

### 8. Invariances and symmetries

Exact translation-and-positive-scale invariance of \(\widehat x\) at \(\epsilon=0\) (§7.B.6, Steps 1–5);
approximately so for \(\epsilon>0\) and \(a\) not too small (Step 6).

### 9. Geometry / probability / computation

\(\widehat x\) lies on the sphere of radius \(\sqrt d\) centered appropriately (since
\(\sum_i \widehat x_i^2 \approx d\) when \(\epsilon\) is negligible, as \(\sigma^2=\frac1d\sum(x_i-\mu)^2\)
and dividing by \(\sqrt{\sigma^2}\) normalizes the sum of squares of \(x_i-\mu\) to exactly \(d\)) —
LayerNorm is a projection onto (a scaled, shifted copy of) a sphere of fixed radius in the
\((d-1)\)-dimensional subspace orthogonal to \(\mathbf 1\) (mean-zero directions), followed by restoring
learned scale/shift.

### 10. Boundary of validity

The invariance of §7.B.6 requires the *same* \(a,b\) to act on every coordinate of a *single token's*
feature vector — LayerNorm normalizes per-token, so it says nothing about invariance to transformations
that act differently on different tokens in a sequence, or that mix across the batch dimension (which is
BatchNorm's domain, not LayerNorm's).

### 11. Counterexample

A feature vector with \(\sigma^2\) very small relative to \(\epsilon\) (near-constant activations) shows
the invariance breakdown of Step 6 directly: two inputs \(x\) and \(x'=0.01x\) that would be treated as
"the same direction, different scale" by the idealized invariance instead produce measurably different
\(\widehat x\) because \(\epsilon\) no longer negligible relative to \(\sigma'^2=0.0001\sigma^2\).

### 12. Neighboring objects

§7.A residual stream (LayerNorm is composed with it, ordering matters — §7.C); Ch.1's ERM framing (an
input-scale-normalization step is a common component of empirical risk minimization pipelines generally,
not unique to transformers).

### 13. Executable consequences

```python
def layernorm_invariance_test(x, gamma, beta, eps=1e-5, a=3.0, b=-7.0):
    def ln(v):
        mu = v.mean(-1, keepdim=True)
        var = v.var(-1, unbiased=False, keepdim=True)
        xhat = (v - mu) / torch.sqrt(var + eps)
        return gamma * xhat + beta
    y1 = ln(x)
    y2 = ln(a * x + b)
    # exact only as eps -> 0; assert approximate equality and quantify the eps-induced gap
    gap = (y1 - y2).abs().max().item()
    predicted_gap_order = eps / (a ** 2 * x.var(unbiased=False).item() + eps)
    assert gap < 0.05 or predicted_gap_order > 0.01, "unexpected invariance breakdown scale"
```

### 14. Oral examination prompts

1. Derive the exact scale factor by which \(\widehat x\) fails to be invariant under \(x\mapsto ax+b\)
   when \(\epsilon>0\), and identify the regime (in terms of \(a\) and \(\sigma^2\)) where this failure
   becomes non-negligible.
2. Why does LayerNorm operate per-token rather than per-batch in a transformer, given that BatchNorm
   normalizes across the batch — connect your answer to variable-length sequences and single-token
   autoregressive decoding (Ch.8).

---

## 7.C Pre-Norm vs. Post-Norm Placement

### 0. Roadmap coordinate

A placement choice combining §7.A (residual) and §7.B (LayerNorm) — not a new primitive object, but a
genuinely distinct *composition*, with a distinct Jacobian structure, hence its own dossier.

### 1. Ontological type

Two inequivalent orderings of the same two maps (a sublayer \(F_l\) and a normalization \(\operatorname{LN}\))
around a residual addition.

### 2. Construction

\[
\text{Pre-norm:}\quad x_{l+1}=x_l+F_l(\operatorname{LN}(x_l)), \qquad
\text{Post-norm:}\quad x_{l+1}=\operatorname{LN}(x_l+F_l(x_l)).
\]

### 3–5. Primitive data / assumptions

Same as §7.A and §7.B individually; the only new ingredient is composition order, so differentiability of
\(F_l\) and of \(\operatorname{LN}\) (a.e., since \(\sigma^2+\epsilon>0\) always) suffices.

### 6. Step-by-step derivation (the Jacobians, in full, and their consequence for the identity path)

**Pre-norm.**
1. \(x_{l+1}=x_l+F_l(\operatorname{LN}(x_l))\); differentiate via the chain rule applied to the composite
   \(x_l\mapsto F_l(\operatorname{LN}(x_l))\):
   \(\dfrac{\partial}{\partial x_l}F_l(\operatorname{LN}(x_l)) = J_{F_l}(\operatorname{LN}(x_l))\cdot
   J_{\operatorname{LN}}(x_l)\) (ordinary Jacobian chain rule for a composition of two differentiable
   maps).
2. Adding the identity contribution from \(x_l\) itself (as in §7.A.6a):
   \(\dfrac{\partial x_{l+1}}{\partial x_l} = I + J_{F_l}(\operatorname{LN}(x_l))\,J_{\operatorname{LN}}(x_l)\).
3. Crucially, \(J_{\operatorname{LN}}\) appears **only inside the correction term**, multiplied against
   \(J_{F_l}\); the leading \(I\) is untouched by any LayerNorm Jacobian.
4. Backward (as in §7.A.6b, with \(\tilde J_l := J_{F_l}(\operatorname{LN}(x_l))J_{\operatorname{LN}}(x_l)\)):
   \(\bar x_l = \bar x_{l+1} + \tilde J_l^\top \bar x_{l+1}\) — the identity summand is *exactly* the raw
   downstream gradient \(\bar x_{l+1}\), unscaled by any normalization Jacobian, for every layer \(l\).

**Post-norm.**
1. \(x_{l+1}=\operatorname{LN}(x_l+F_l(x_l))\); let \(u_l := x_l+F_l(x_l)\) (exactly §7.A's plain
   residual sum, computed *before* normalization). Then \(x_{l+1}=\operatorname{LN}(u_l)\).
2. Chain rule: \(\dfrac{\partial x_{l+1}}{\partial x_l} =
   J_{\operatorname{LN}}(u_l)\cdot\dfrac{\partial u_l}{\partial x_l} =
   J_{\operatorname{LN}}(u_l)\,(I+J_{F_l}(x_l))\), using §7.A.6a for \(\partial u_l/\partial x_l\).
3. Here \(J_{\operatorname{LN}}\) multiplies the **entire** sum \(I+J_{F_l}\), including the identity
   term — there is no factor of the backward map that is exempt from a LayerNorm Jacobian.
4. Backward: \(\bar x_l = (I+J_{F_l})^\top J_{\operatorname{LN}}(u_l)^\top \bar x_{l+1}\); unlike the
   pre-norm case, even the "identity contribution" \(\bar x_{l+1}\) is first passed through
   \(J_{\operatorname{LN}}(u_l)^\top\) before it reaches layer \(l\) at all — every layer's LayerNorm
   Jacobian sits, unavoidably, in the path of *all* backpropagated gradient, not only the sublayer's own
   correction term.
5. \(\blacksquare\) **[D]** — both derivations are exact chain-rule algebra given differentiability;
   what they establish is a *structural* difference in where \(J_{\operatorname{LN}}\) enters the
   backward computation, not a claim about which is empirically better.

### 7. Reading

Pre-norm keeps a literal, LayerNorm-Jacobian-free path along the residual stream, identical in structure
to plain residual (§7.A.6c) — stacking \(L\) pre-norm layers reproduces exactly the telescoping-product
analysis of §7.A.6d with \(J_{F_l}\) replaced by \(\tilde J_l\), and the identity summand at each factor
survives untouched by normalization. Post-norm multiplies the *entire* backward signal, at every single
layer, by that layer's \(J_{\operatorname{LN}}^\top\) — over \(L\) layers this compounds \(L\) additional
normalization-Jacobian factors into the product, a strictly different (and structurally worse-conditioned
in the worst case) composition than pre-norm's.

### 8. Boundary of validity

Both derivations are exact; what is **not** established by either is a universal ranking. The source is
explicit: "Pre-LN is always better" is not a theorem — depth, initialization, residual scaling, and other
architecture-recipe choices change the empirical outcome. **[E]**

### 9–11. Invariances / geometry / counterexample

The structural difference identified in Step 6 (whether \(J_{\operatorname{LN}}\) multiplies only the
correction term or the entire backward signal) is itself the counterexample to any claim that pre-norm
and post-norm are "basically the same up to where you put the normalization" — they induce provably
different backward Jacobian factorizations, which is exactly why their trainability at large depth
differs empirically.

### 12. Neighboring objects

§7.A (plain residual, the \(J_{\operatorname{LN}}=I\) degenerate case of both formulas above); §7.B
(the per-step Jacobian \(J_{\operatorname{LN}}\) whose placement is being contrasted).

### 13. Executable consequences

```python
def compare_pre_post_norm_gradient_norms(F, LN, x0, n_layers, mode):
    x = x0.clone().requires_grad_(True)
    h = x
    for _ in range(n_layers):
        if mode == "pre":
            h = h + F(LN(h))
        elif mode == "post":
            h = LN(h + F(h))
    loss = h.pow(2).sum()
    loss.backward()
    return x.grad.norm().item()

# Executable consequence of Step 6: track how each mode's identity-term contribution
# to bar{x}_0 is or is not scaled by a LayerNorm Jacobian, by comparing gradient norm decay
# across n_layers in {1,2,4,8,16,32} for both modes on the same F, LN, x0.
```

### 14. Oral examination prompts

1. In the post-norm backward equation, identify precisely which term corresponds to "the identity
   contribution" from §7.A, and show algebraically why it is *not* exempt from \(J_{\operatorname{LN}}\)
   the way it is in pre-norm.
2. If \(J_{\operatorname{LN}}\) had operator norm exactly 1 at every layer (a hypothetical, not a
   guaranteed property), would the pre-norm/post-norm distinction still matter for gradient
   conditioning? Justify from the derivation, not from empirical folklore.

---

## 7.D Gated MLP (FFN / SwiGLU)

### 0. Roadmap coordinate

The other sublayer occupant of \(F_l\) in §7.A, alternating with attention (§6.B) in a standard block.

### 1. Ontological type

A position-wise (no cross-token mixing) parametrized nonlinear map \(\mathbb R^{d_{\mathrm{model}}}\to
\mathbb R^{d_{\mathrm{model}}}\), applied identically and independently to every token's feature vector.

### 2. The obstruction

Attention (§6) mixes information *across* token positions but, per position, applies only a linear
recombination of values (§6.A.5, \(O=AV\) is linear in \(V\) for fixed weights \(A\)); the network needs
some sublayer that adds per-position *nonlinear* representational capacity, independent of cross-token
mixing.

### 3. Primitive data

Weights \(W_1,W_2\) (and biases) for the plain form; weights \(W_g,W_v,W_o\) for the gated form; a
nonlinearity \(\phi\) (plain form) or \(\operatorname{SiLU}\) (gated form).

### 5. Construction

Plain feed-forward:
\[
\operatorname{FFN}(x) = W_2\,\phi(W_1x+b_1) + b_2.
\]
Gated (SwiGLU):
\[
\operatorname{SwiGLU}(x) = W_o\bigl[\operatorname{SiLU}(W_gx)\odot(W_vx)\bigr].
\]

### 6. Step-by-step derivation

The plain FFN is a two-layer MLP; its only structural content is that the nonlinearity \(\phi\) is
applied after a linear expansion (commonly to a wider intermediate dimension) and before a linear
projection back to \(d_{\mathrm{model}}\) — no further derivation is needed beyond composition of two
linear maps and one pointwise nonlinearity. SwiGLU's added structure is the elementwise product
\(\odot\) between two *separate* linear projections of the same input, one passed through
\(\operatorname{SiLU}\) (acting as a learned, content-dependent gate) and one left linear (the
"value" branch) — this multiplicative interaction is a strictly larger function class at fixed output
width than a single-branch pointwise nonlinearity, since the gate values themselves depend on the input
through their own learned linear map, not through a fixed pointwise function shape. **[D]** for the
structural comparison; whether this added expressivity is what makes SwiGLU-based models perform better
in practice is an empirical fact the source explicitly flags as such. **[E]**

### 7–12. Equivalent forms / invariances / geometry / boundary / counterexample / neighbors

\(\operatorname{SwiGLU}\) reduces to a plain gated-linear-unit (GLU) family member if \(\operatorname{SiLU}\)
is replaced by another elementwise nonlinearity (ReGLU, GEGLU, etc.) — the *family* is defined by the
gate-times-value structure, and \(\operatorname{SiLU}\) is one specific, currently common choice within
it. **[R]** Boundary: nothing in the construction bounds output magnitude — as with any unbounded
elementwise gate, extreme pre-activation values can produce large gated outputs, same numerical-range
concerns as any unnormalized nonlinear sublayer, mitigated by the surrounding LayerNorm (§7.B) and
residual scaling (§7.A), not by the FFN itself. Neighbors: §6.B (the other \(F_l\) occupant, alternating
per block); §7.A (the residual sum this sublayer's output feeds into).

### 13. Executable consequences

```python
def check_ffn_shapes(x, W1, b1, W2, b2, phi):
    d_model, d_ff = W1.shape[1], W1.shape[0]
    assert x.shape[-1] == d_model
    h = phi(x @ W1.T + b1)
    assert h.shape[-1] == d_ff
    out = h @ W2.T + b2
    assert out.shape[-1] == d_model

def check_swiglu_shapes(x, Wg, Wv, Wo):
    d_model = x.shape[-1]
    gate = torch.nn.functional.silu(x @ Wg.T)
    value = x @ Wv.T
    assert gate.shape == value.shape
    gated = gate * value
    out = gated @ Wo.T
    assert out.shape[-1] == d_model
```

### 14. Oral examination prompts

1. Express the plain FFN and SwiGLU in a common notation that makes clear SwiGLU is a strict
   generalization at matched output width (i.e., what does SwiGLU reduce to if \(W_v\) is fixed to the
   identity, or if \(\operatorname{SiLU}\) is replaced by the constant function 1)?
2. Why is the FFN sublayer described as "position-wise" — what property of its construction (as opposed
   to attention's) makes this description exact rather than approximate?

---

# 8. Sampling, Search, and the KV Cache

## 8.A The Sampling Map (Temperature, Top-k, Top-p)

### 0. Roadmap coordinate

The ACT slot (Design §4) for the autoregressive model of §5.A once trained: a map from the model's output
distribution at one position to an emitted token (or a truncated/reweighted distribution to sample from).

### 1. Ontological type

A family of deterministic transformations of a categorical distribution (parametrized by logits) into
another categorical distribution with the same or smaller support, from which a token is then drawn (or
selected by argmax).

### 2. The obstruction

Always taking \(\arg\max_i p_\theta(i\mid x_{<t})\) is a deterministic map and produces degenerate,
repetitive generations for many tasks; always sampling exactly from \(p_\theta\) can place non-trivial
probability on low-quality tokens in the distribution's tail. The obstruction: **construct a family of
controllable transformations of the output distribution trading off diversity against tail risk,
without retraining the model.**

### 3. Primitive data

Logits \(a_i\) at one decoding position; a temperature \(\tau>0\); an integer \(k\) (top-k); a
probability threshold \(p_0\in(0,1]\) (top-p).

### 5. Construction

**Temperature.**
\[
p_\tau(i) = \frac{\exp(a_i/\tau)}{\sum_j \exp(a_j/\tau)}.
\]
**Top-k.** Let \(\mathcal K\) be the index set of the \(k\) largest \(a_i\); set \(a_i'=a_i\) for
\(i\in\mathcal K\), \(a_i'=-\infty\) otherwise (exactly the additive-masking device of §6.A.6b, applied
to the output distribution rather than to attention scores), then renormalize via softmax.
**Top-p / nucleus.** Sort probabilities descending; let \(\mathcal S\) be the smallest prefix set with
\(\sum_{i\in\mathcal S}p_i \ge p_0\); renormalize over \(\mathcal S\).

### 6. Step-by-step derivation

**(a) Temperature limits.** As \(\tau\to0^+\), for the (assumed unique) maximizing index
\(i^\star=\arg\max_i a_i\): write \(a_i/\tau = a_{i^\star}/\tau + (a_i-a_{i^\star})/\tau\); for
\(i\ne i^\star\), \(a_i - a_{i^\star} < 0\) strictly, so \((a_i-a_{i^\star})/\tau \to -\infty\) as
\(\tau\to0^+\), hence \(\exp((a_i-a_{i^\star})/\tau)\to0\) for every non-maximizing \(i\); dividing
numerator and denominator of \(p_\tau\) by \(\exp(a_{i^\star}/\tau)\) (allowed, since it is a common
positive factor — exactly the shift-invariance identity of §6.A.6c applied in the \(\tau\)-scaled
logit space) gives \(p_\tau(i^\star)\to1\) and \(p_\tau(i)\to0\) for all other \(i\): temperature-to-zero
sampling converges to argmax. **[D]** As \(\tau\to\infty\), for finite logits \(a_i/\tau\to0\) for every
\(i\), so every \(\exp(a_i/\tau)\to1\) and \(p_\tau(i)\to1/|\mathcal V|\): the uniform distribution.
**[D]** Temperature does not change which tokens the model considers possible (the support is unchanged
except at the literal limits); it only redistributes probability mass among the tokens already assigned
positive probability by the trained model — it cannot inject knowledge the model does not have.
1. \(\arg\max_i a_i/\tau = \arg\max_i a_i\) for any \(\tau>0\), since dividing by a positive constant
   preserves order — so top-1 (greedy) decoding is temperature-invariant; only the *shape* of the
   distribution around that mode changes.

**(b) Top-k support.** Fixed cardinality \(|\mathcal K|=k\) regardless of the underlying distribution's
sharpness, but the *total probability mass retained* varies: for a sharply peaked distribution (a few
tokens with almost all the mass), the top-\(k\) set may already contain \(\approx100\%\) of the mass and
truncation barely alters the distribution; for a flat/uncertain distribution, top-\(k\) can discard a
large fraction of total mass, forcibly injecting a level of confidence into the truncated distribution
that the untruncated model did not itself express — a fixed-\(k\) rule is not adaptive to model
uncertainty. **[D]**, a direct consequence of \(k\) being fixed independent of the \(p_i\) values.

**(c) Top-p support.** By construction, the retained set \(\mathcal S\) always satisfies
\(\sum_{i\in\mathcal S}p_i\ge p_0\) with \(|\mathcal S|\) as small as possible subject to that constraint
— hence \(|\mathcal S|\) automatically shrinks for peaked distributions (few tokens already exceed
\(p_0\)) and grows for flat distributions (many tokens needed to reach \(p_0\)); this is exactly the
adaptivity §8.A.6b identifies as missing from fixed-\(k\) truncation, and follows directly from the
threshold being stated on cumulative *probability* rather than on a token *count*. **[D]**

### 7. Equivalent forms

Top-\(k\) and top-\(p\) are both instances of "renormalize a masked subset of the categorical
distribution," structurally identical to the additive-\(-\infty\)-then-softmax device of §6.A.6b, applied
here to the final output logits rather than to attention scores.

### 8. Invariances and symmetries

Greedy decoding (\(\tau\to0\)) is invariant to any strictly monotone rescaling of the logits that
preserves \(\arg\max\) (e.g., any positive affine transform); top-\(p\), by construction on
probabilities, is invariant to any relabeling of tokens that preserves the multiset of probability
values, whereas top-\(k\) depends only on rank order, not on the magnitude gaps between ranks.

### 9. Geometry / probability / computation

All three live on the probability simplex \(\Delta^{|\mathcal V|-1}\) (temperature) or a face of it
(top-\(k\)/top-\(p\), which zero out some coordinates); computing top-\(k\) or the cumulative sum for
top-\(p\) requires a sort or a selection algorithm over \(|\mathcal V|\) logits, an \(O(|\mathcal V|\log
|\mathcal V|)\) (sort-based) per-step cost layered on top of the model's own forward-pass cost.

### 10. Boundary of validity

None of these transformations is licensed by any probabilistic argument about the *true* data-generating
process — they are heuristic reshapings of a trained model's output distribution motivated by observed
generation quality, not derived quantities with a correctness proof; the source is explicit that
temperature "does not increase the model's knowledge," it only changes the ACT slot's randomness.

### 11. Counterexample

A model whose true (population) next-token distribution is genuinely bimodal with two well-separated,
comparably-likely continuations can have its top-\(p\) nucleus, for a poorly chosen \(p_0\), retain only
one mode's tokens if that mode alone exceeds \(p_0\) — silently collapsing genuine ambiguity the trained
distribution correctly represented into an artificially narrowed choice set.

### 12. Neighboring objects

§6.A.6c stable softmax (reused directly for renormalization here); §8.B KV cache (the mechanism making
repeated calls to this ACT map, one per generated token, computationally tractable); Ch.9's stochastic
policy \(p_\theta(\tau)\) (endogenous-source sampling during RL rollouts reuses this same ACT machinery,
but now the sampled action feeds back into the SOURCE law itself, the type distinction the Design
Contract §3.3 insists on).

### 13. Executable consequences

```python
def top_k_filter(logits, k):
    values, indices = torch.topk(logits, k)
    filtered = torch.full_like(logits, float('-inf'))
    filtered.scatter_(-1, indices, values)
    return filtered

def top_p_filter(logits, p0):
    probs = logits.softmax(-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_probs, dim=-1)
    cutoff = (cum >= p0).float().argmax(dim=-1)  # first index where cumulative mass reaches p0
    mask = torch.arange(sorted_probs.shape[-1]) <= cutoff.unsqueeze(-1)
    filtered_sorted = torch.where(mask, sorted_probs, torch.zeros_like(sorted_probs))
    filtered = torch.zeros_like(probs).scatter_(-1, sorted_idx, filtered_sorted)
    return filtered / filtered.sum(-1, keepdim=True)

def temperature_limit_test(logits, taus=(1.0, 0.1, 0.01, 0.001)):
    argmax = logits.argmax(-1)
    for tau in taus:
        p = (logits / tau).softmax(-1)
        # as tau shrinks, mass on argmax must monotonically increase toward 1
        assert p[argmax] >= (logits / (tau * 10)).softmax(-1)[argmax] - 1e-6 or tau == taus[0]
```

### 14. Oral examination prompts

1. Prove \(\lim_{\tau\to0^+} p_\tau(i^\star)=1\) rigorously, being explicit about where uniqueness of the
   maximizer is used — what happens at \(\tau\to0^+\) if two logits are exactly tied for the maximum?
2. Give a concrete logit vector where top-\(k\) with \(k=5\) retains dramatically more or less
   probability mass than top-\(p\) with \(p_0=0.9\) — use it to argue which failure mode (§8.A.6b vs the
   fixed-count problem) each method is more prone to.

---

## 8.B KV-Cache Complexity

### 0. Roadmap coordinate

An inference-time computational-cost analysis of repeatedly evaluating the attention mechanism of §6
under the strictly-sequential decoding regime that §5.A's autoregressive factorization and §8.A's ACT
map jointly imply (one new token per step, each conditioned on all previous tokens).

### 1. Ontological type

A **complexity claim about a caching optimization**, not a new probabilistic or architectural object:
KV-cache changes *how* an already-fixed function (§6.A's attention) is computed across \(T\) sequential
calls, not *what* it computes.

### 2. The obstruction

Naive autoregressive decoding, applied literally, recomputes the *entire* forward pass — including
attention over the entire prefix — at every generation step, even though the keys and values for all
previously-generated positions are unchanged from one step to the next (nothing about position \(j<t\)'s
key/value depends on tokens generated after \(j\), under a causal architecture, by §6.A.6b's masking).
The obstruction: **avoid recomputing unchanged quantities on every step, without changing what the model
computes.**

### 3. Primitive data

Sequence length at generation completion \(T\); per-layer hidden width \(d\); number of KV heads
\(H_{\mathrm{kv}}\) (possibly \(<\) the number of query heads \(h\) of §6.B, under
grouped-query/multi-query attention); batch size \(B\); bytes-per-element of the stored cache.

### 4. Assumptions

Standard dense (non-sparse, non-local-window) causal attention: at step \(t\), the query attends to all
\(t\) previously-cached key/value pairs plus its own — no assumption of a bounded attention window.

### 5. Construction

**Naive (no cache).** At step \(t\), re-run attention over the full length-\(t\) prefix from scratch;
attention score computation costs \(O(t^2 d)\) at that step (a \(t\times t\) score matrix, each entry an
\(O(d)\) dot product — cf. §6.A.9's \(O(T^2 d)\) per-layer cost, here with \(T\) replaced by the
step-dependent prefix length \(t\)).

**With KV cache.** At step \(t\), only the new token's query/key/value are computed; the new query
attends to the \(t\) cached keys (the \(t-1\) previous ones, unchanged, plus the 1 new one just computed
and appended), costing \(O(td)\) (one query dotted against \(t\) keys, each dot product \(O(d)\)).

### 6. Step-by-step derivation (the exact cumulative complexity, both regimes)

**(a) Naive cumulative cost.**
1. Per-step cost at step \(t\): \(O(t^2 d)\) (Construction, naive).
2. Total across all \(T\) steps: \(\sum_{t=1}^T O(t^2d) = O\!\left(d\sum_{t=1}^T t^2\right)\).
3. The exact closed form \(\sum_{t=1}^T t^2 = \dfrac{T(T+1)(2T+1)}{6}\) is a standard finite-sum identity;
   its leading term in \(T\) is \(\dfrac{2T^3}{6}=\dfrac{T^3}{3}\), so
   \(\sum_{t=1}^T t^2 = \Theta(T^3)\).
4. Hence total naive cumulative attention cost is \(O(T^3 d)\). \(\blacksquare\) **[D]**

**(b) KV-cached cumulative cost.**
1. Per-step cost at step \(t\): \(O(td)\) (Construction, cached).
2. Total across all \(T\) steps: \(\sum_{t=1}^T O(td) = O\!\left(d\sum_{t=1}^T t\right)\).
3. Exact closed form \(\sum_{t=1}^T t = \dfrac{T(T+1)}{2} = \Theta(T^2)\).
4. Hence total KV-cached cumulative attention cost is \(O(T^2d)\). \(\blacksquare\) **[D]**

**(c) The precise statement, and the misconception it rules out.**
Comparing (a) and (b): KV-caching reduces cumulative attention compute from cubic to quadratic in \(T\)
— **it does not make the total cost linear in \(T\)**. The source of the common misreading: looking only
at the *per-step* cost \(O(td)\) at a *single*, typically late, step and mistaking a linear-in-\(t\)
*per-step* cost for a linear-in-\(T\) *total* cost — but the per-step cost itself grows with \(t\)
(attending to an ever-larger cache), and summing a quantity that grows linearly in the step index, over
\(T\) steps, is quadratic in \(T\), not linear, by the elementary arithmetic-series identity in Step
(b).3. **A precise, checkable statement:** "KV cache removes the *redundant re-encoding of the fixed
prefix* at every step (the cubic-to-quadratic reduction of (a)→(b)); it does not eliminate the
*intrinsically growing* per-step cost of attending to an ever-larger cache, and total generation cost
over a full sequence remains \(\Theta(T^2d)\) for standard dense causal attention, not \(\Theta(Td)\).**
**[D]**

**(d) Cache memory.** Per layer, per token, the cache stores one key vector and one value vector of
width \(d_h\) (per KV head) for \(H_{\mathrm{kv}}\) heads, in some storage dtype; across a batch of size
\(B\) and sequence length \(T\):
\[
\text{cache bytes per layer} = 2\times B\times T\times H_{\mathrm{kv}}\times d_h \times \text{bytes/element},
\]
where the factor 2 accounts for storing both \(K\) and \(V\) (Construction: each cached position
contributes one key vector and one separate value vector, and nothing in the cache construction shares
storage between them). Reducing \(H_{\mathrm{kv}}\) below the number of query heads \(h\) — grouped-query
attention (GQA) shares one KV head across a group of query heads; multi-query attention (MQA) is the
\(H_{\mathrm{kv}}=1\) extreme — reduces this memory linearly in \(H_{\mathrm{kv}}\), independent of the
\(T^2d\) compute-complexity statement of (c), which concerns FLOPs, not bytes stored. **[D]** for the
memory formula's algebra; **[R]** for GQA/MQA being the standard names for these particular
\(H_{\mathrm{kv}}\)-reduction choices.

### 7. Equivalent forms

The KV-cached per-step cost \(O(td)\) can equivalently be read as "one row of the naive full \(T\times T\)
score matrix" (§6.A.9), computed exactly once, at exactly the step where that row first becomes
determinable — the cached algorithm is, in this sense, a reordering of exactly the same set of
\((i,j)\) score computations that full non-causal, non-cached, batched attention would perform in one
shot (§6.A.9's \(O(T^2d)\) for a single forward pass over a complete sequence), not a reduction in the
*number* of pairwise score computations needed relative to one full batched forward pass.

### 8. Invariances and symmetries

The mathematical function computed — the attention output at every position — is identical whether
computed via the naive recompute-everything loop, the KV-cached sequential loop, or one full
non-causal-masked batched pass over a complete sequence (given the same weights and the same realized
tokens): KV-caching is purely a computational reorganization, licensed by §6.A.6b's causal masking
guaranteeing that position \(j\)'s key/value never depends on any token generated after \(j\). This
invariance is precisely what the executable check in §8.B.13 tests.

### 9. Geometry / probability / computation

Purely a computational-complexity object; no probabilistic or geometric content beyond what §6.A already
established for a single attention evaluation.

### 10. Boundary of validity

- The \(\Theta(T^2d)\) cached total and \(\Theta(T^3d)\) naive total both assume **dense** causal
  attention over the full growing prefix, with no bounded window, no sparsity, and no
  sub-quadratic-attention approximation — those are separate architectural modifications with their own
  complexity analyses, out of scope for this dossier (the source restricts the claim to "standard
  full-attention").
- The cache-memory formula (§8.B.6d) assumes no eviction policy (nothing is ever dropped from the
  cache) — a sliding-window or eviction scheme would change the memory formula's \(T\)-dependence, which
  again is a distinct construction not covered here.

### 11. Counterexample (to the linear-total misconception, made maximally explicit)

Take \(d\) fixed and compare \(T=1000\) against \(T=2000\) under the cached regime: Step (b).3 predicts
total cost scales as \(T^2\), i.e. a **4×** increase (not 2×) in cumulative attention compute for a **2×**
increase in sequence length — a linear-total model would (wrongly) predict only 2×. This is a directly
falsifiable, checkable numeric prediction distinguishing the correct \(\Theta(T^2d)\) claim from the
"KV cache makes decoding \(O(T)\)" misconception.

### 12. Neighboring objects

§6.A (the per-call attention function being cached, unchanged); §5.A (the strictly sequential,
one-token-at-a-time structure that makes step-by-step caching meaningful in the first place — a
non-autoregressive or fully-parallel-decode model would not have this cache/no-cache distinction);
§8.A (the ACT map invoked once per cached step); GQA/MQA (a memory-only refinement layered on top of the
compute-complexity result derived here, not a modification of it).

### 13. Executable consequences

```python
import math

def cumulative_attention_flops(T, d, cached: bool):
    if cached:
        return sum(t * d for t in range(1, T + 1))       # Theta(T^2 d)
    else:
        return sum((t ** 2) * d for t in range(1, T + 1)) # Theta(T^3 d)

def check_complexity_scaling(d=64):
    T1, T2 = 1000, 2000
    cached_1, cached_2 = cumulative_attention_flops(T1, d, True), cumulative_attention_flops(T2, d, True)
    naive_1, naive_2 = cumulative_attention_flops(T1, d, False), cumulative_attention_flops(T2, d, False)
    ratio_cached = cached_2 / cached_1
    ratio_naive = naive_2 / naive_1
    # doubling T: cached total should scale ~4x (quadratic), naive ~8x (cubic) -- NOT 2x for either
    assert 3.8 < ratio_cached < 4.2, f"cached scaling {ratio_cached} is not ~4x (quadratic) — reject any O(T) claim"
    assert 7.5 < ratio_naive < 8.5, f"naive scaling {ratio_naive} is not ~8x (cubic)"

def kv_cache_memory_bytes(B, T, H_kv, d_h, bytes_per_elem, n_layers):
    per_layer = 2 * B * T * H_kv * d_h * bytes_per_elem
    return per_layer * n_layers

def check_cached_vs_naive_output_equivalence(model_naive_forward, model_cached_step, x):
    """The cache must not change *what* is computed, only how -- an invariance test (Dossier §8)."""
    T = x.shape[0]
    logits_naive = [model_naive_forward(x[:t+1])[-1] for t in range(T)]  # recompute full prefix each time
    cache = model_cached_step.init_cache()
    logits_cached = []
    for t in range(T):
        out, cache = model_cached_step(x[t:t+1], cache)
        logits_cached.append(out)
    for t in range(T):
        assert torch.allclose(logits_naive[t], logits_cached[t], atol=1e-4), \
            f"cached and naive decoding disagree at step {t} -- cache is not a pure reorganization"
```

### 14. Oral examination prompts

1. Derive \(\sum_{t=1}^T t = T(T+1)/2\) and \(\sum_{t=1}^T t^2 = T(T+1)(2T+1)/6\) (or cite and verify
   them by induction), and use them to state the *exact* leading-order cumulative complexity of both the
   naive and the cached decoding loop — do not stop at "cached is faster," produce the two \(\Theta\)
   expressions.
2. A colleague claims "with KV cache, generating \(T\) tokens costs \(O(T)\)." Using only §8.B.6, name
   the precise step of their reasoning that is invalid, and give the numeric counterexample of §8.B.11
   in your own words.
3. Explain, from the causal-masking guarantee of §6.A.6b, *why* it is even valid to treat cached keys and
   values as unchanged across steps — what property would need to fail for KV-caching to silently produce
   wrong outputs?
4. Derive the cache memory formula from primitive data alone (one key vector and one value vector per
   cached position per KV head, per layer) and explain exactly which factor GQA/MQA changes and which
   factor(s) they leave untouched.

---

## Cross-references forward

Chapters 9–13 (not covered here) change which slot of the typed design grammar (Design §4) is active
around the objects built in this part: Ch.9 makes the SOURCE law \(\theta\)-dependent (the trajectory
distribution \(p_\theta(\tau)\) that samples using exactly §8.A's ACT map now feeds back into what data
is seen next — the fixed-source/endogenous-source type distinction the Design Contract §3.3 insists is
restated at every such bridge); Ch.10–11 build CREDIT and REGULATE machinery (baselines, advantage, PPO
clipping) on top of that endogenous-source law; Ch.12 (DPO) and Ch.13 (group-relative updates) return to
an offline, fixed-source SCORE built from the same next-token architecture of §5–7, now scoring pairwise
preferences or verifier-graded groups rather than ground-truth next tokens. None of those chapters modify
the objects dossiered in this part; they change what SOURCE, SCORE, and ACT surround them.
