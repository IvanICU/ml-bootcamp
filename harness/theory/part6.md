# ML Bootcamp v4 — Proof-Grade Theory Atlas — Part 6

_Translates and reconstructs, in English, Chapters 14–18 of `ML_BOOTCAMP_THEORY_ATLAS_V4_ZH.md`
(evals & measurement theory; systems ontology; agents & tool environments; the held-out-method
reconstruction protocol; the per-chapter oral-exam minimum standard). Every object below is filed
under the dossier standard of `ML_BOOTCAMP_DESIGN_V4.md` §5 (headings 0–14) and, where the object is
a method rather than a fact, under the typed design grammar of §4,
\(\mathcal M=(\mathsf S,\mathsf R,\mathsf Q,\mathsf C,\mathsf U,\mathsf G,\mathsf A,\mathsf E)\).
Anchor objects receive the full fifteen-heading dossier; subordinate lemmas receive the subset that
carries information. Epistemic tags follow §2 P4: **D** = derived from stated assumptions, **C** =
requires construction/testing, **E** = depends on model/data/scale/protocol, **R** = convention or
calibrated operational number._

---

# 14. Evals, Calibration, and Measurement Theory

## 14.1 An eval is a measurement protocol, not a dataset

### Dossier: the eval object \(\mathcal E\)

**0. Roadmap coordinate.** Sits at the EVALUATE slot \(\mathsf E\) of the typed design grammar
(§4 of the design contract); it is the terminus of every method, not an afterthought appended to a
paper.

**1. Ontological type.** \(\mathcal E\) is a *measurement protocol* — a tuple of design choices that
together define what quantity is being estimated, on what population, with what error bars, and
under what disclosure discipline. It is not a scalar, and it is not a file of examples.

**2. The obstruction.** A single mean score is under-determined: the same number can arise from a
uniformly mediocre model or from a model that is excellent on 95% of the distribution and catastrophic
on a safety-critical 5%. Without specifying the sampling unit, the scorer, and the slicing, "the score"
does not name a well-defined estimand.

**3. Primitive data.** The eval is the seven-tuple

\[
\mathcal E=
(\text{task distribution},\
\text{sampling protocol},\
\text{scorer},\
\text{aggregation},\
\text{slices},\
\text{uncertainty},\
\text{contamination policy}).
\]

Each coordinate is independently variable: two evals with the same task distribution and different
scorers measure different things; two evals with the same scorer and different sampling protocols have
different variance.

**4. Assumptions.** That the task distribution is specified with enough precision to be re-sampled;
that the scorer is applied identically at report time and at any later audit; that the aggregation rule
is fixed *before* results are seen (otherwise slice selection becomes a garden-of-forking-paths
multiple-comparisons problem).

**10. Boundary of validity.** Reporting only the aggregate mean is outside the boundary of a valid
eval — see §14.3.

**13. Executable consequence.** An eval harness that cannot answer "what is the sampling unit," "what
is the confidence interval," and "what is the worst slice" for its headline number has not implemented
\(\mathcal E\); it has implemented an unlabeled average. `evals.py` in the cumulative repository must
expose all seven coordinates as first-class, independently loggable fields — not as a single
`score: float` return value.

**14. Oral examination prompt.** *Give two evals with an identical mean score and explain, from the
seven-tuple, a scenario under which they would be judged to certify different levels of deployment
readiness.*

---

## 14.2 Bernoulli task success

For task-level binary outcomes \(X_i\in\{0,1\}\), the natural estimator of the success rate is the
sample mean

\[
\widehat p=\frac1n\sum_iX_i.
\]

**Derivation of the variance.** Under the i.i.d. approximation \(X_i\stackrel{\text{iid}}\sim
\mathrm{Bernoulli}(p)\),

\[
\operatorname{Var}(\widehat p)
=\operatorname{Var}\!\left(\frac1n\sum_iX_i\right)
=\frac1{n^2}\sum_i\operatorname{Var}(X_i)
=\frac1{n^2}\cdot n\,p(1-p)
=\frac{p(1-p)}n,
\]

using independence to drop cross terms and \(\operatorname{Var}(X_i)=p(1-p)\) for a Bernoulli variable.
The plug-in standard error replaces the unknown \(p\) with \(\widehat p\):

\[
\widehat{\mathrm{SE}}=\sqrt{\frac{\widehat p(1-\widehat p)}n}.
\]

**Boundary of validity.** The i.i.d. assumption is frequently false for agent tasks. Trials cluster by
prompt template, by environment seed, and by tool availability; successes within a cluster are
correlated (a broken tool disables every trial that depends on it simultaneously). Clustering shrinks
the effective sample size below \(n\), so the plug-in \(\widehat{\mathrm{SE}}\) above understates the
true uncertainty whenever it is applied naively to clustered agent-task data.

**Executable consequence.** Aggregate at the natural sampling unit (one summary statistic per
prompt-template × seed × tool-availability cell) or bootstrap over that unit, not over raw per-trial
outcomes. Reporting \(\widehat p\pm 1.96\widehat{\mathrm{SE}}\) computed as if trials were i.i.d., on
data that is actually clustered, produces a confidence interval that is falsely narrow — this is a
common source of an eval regression being reported as "noise" when it is real.

---

## 14.3 Slice masking

The overall mean decomposes exactly as a weighted average over slices \(s\):

\[
\widehat p=\sum_s\frac{n_s}{n}\,\widehat p_s.
\]

**The obstruction.** A large slice can mask degradation in a small, possibly safety-critical slice:
if slice \(s_0\) is 2% of \(n\) and collapses from \(\widehat p_{s_0}=0.9\) to \(0\), the overall
\(\widehat p\) moves by at most \(0.018\) — often within the noise band of the aggregate confidence
interval, so the regression is invisible in the headline number alone.

**13. Executable consequence — the minimum required report.** A valid eval report carries, jointly:

- the **macro average** (unweighted mean of per-slice rates — protects small slices from being drowned);
- the **weighted average** (the deployment-realistic mean — protects against over-weighting a slice
  that is rare in the target distribution);
- the **worst slice** (the min over \(s\) of \(\widehat p_s\) — the safety-relevant number);
- the **confidence interval** per reported number (§14.2, correctly clustered);
- a **regression threshold** stated in advance, so that a slice drop is judged against a pre-committed
  bar rather than post hoc.

**14. Oral examination prompt.** *Construct a numeric example, with two slices of unequal size, in
which the weighted average improves release-over-release while the worst slice strictly worsens. State
which of the two numbers should gate a launch decision and why.*

---

## 14.4 Calibration

### 14.4.1 Definition

For a binary event, the model reports a confidence \(p_i\in[0,1]\) and the outcome is
\(y_i\in\{0,1\}\). Perfect calibration is the conditional identity

\[
P(Y=1\mid P=p)=p\qquad\text{for every }p\text{ in the support of }P.
\]

This is a statement about the entire conditional law of \(Y\) given the reported confidence \(P\), not
merely about a single moment — hence the need for a scalar summary statistic, and the two competing
choices below.

### Dossier: the Brier score

**1. Ontological type.** A proper scoring rule for probabilistic binary forecasts — a functional of
the joint law of \((P,Y)\), estimated empirically.

**5. Construction.**

\[
\mathrm{Brier}=\frac1n\sum_i(p_i-y_i)^2.
\]

**6. Step-by-step derivation of the decomposition (Murphy).** Bin forecasts into groups \(I_b\) with
mean confidence \(\bar p_b\) and empirical outcome rate \(\bar y_b\), and let \(\bar y\) be the overall
base rate. Computed with the **bin-mean forecast** \(\bar p_b\) substituted for each per-instance \(p_i\)
(equivalently, for genuinely piecewise-constant forecasts), the Brier score admits the exact three-term decomposition

\[
\mathrm{Brier}
=\underbrace{\frac1n\sum_b|I_b|(\bar p_b-\bar y_b)^2}_{\text{reliability (calibration)}}
-\underbrace{\frac1n\sum_b|I_b|(\bar y_b-\bar y)^2}_{\text{resolution (refinement)}}
+\underbrace{\bar y(1-\bar y)}_{\text{uncertainty}}.
\]

The reliability term is what "calibration" intuitively means; the resolution term rewards forecasts
that discriminate outcomes (pure calibration with zero resolution — e.g. always forecasting the base
rate — is calibrated but useless).

**10. Boundary of validity.** The decomposition is exact for the bin-mean forecasts \(\bar p_b\); the
*raw* Brier score \(\frac1n\sum_i(p_i-y_i)^2\) exceeds it by a non-negative **grouping-loss** residual
\(\frac1n\sum_i(p_i-\bar p_{b(i)})^2\) (Bröcker 2009), which vanishes only as bins shrink to singletons.
In practice both terms must additionally be *estimated*, which reintroduces a binning or kernel-smoothing
choice and its own bias–variance trade-off. A single Brier number therefore conflates calibration and
discrimination unless the decomposition is reported separately.

**13. Executable consequence.** Never report Brier score alone as "the calibration number" — report the
reliability term, or a reliability diagram, alongside it; otherwise an improvement in discrimination can
mask a worsening in calibration or vice versa.

### Dossier: Expected Calibration Error (ECE)

**1. Ontological type.** A binned empirical discrepancy statistic between average confidence and
average accuracy — the most common *reported* calibration metric, but not a proper scoring rule.

**3. Primitive data.** A partition of \([0,1]\) into \(B\) confidence bins \(I_1,\dots,I_B\); for each
bin, its accuracy \(\operatorname{acc}(I_b)\) and mean confidence \(\operatorname{conf}(I_b)\).

**5. Construction.**

\[
\operatorname{ECE}=\sum_{b=1}^B\frac{|I_b|}{n}\bigl|\operatorname{acc}(I_b)-\operatorname{conf}(I_b)\bigr|.
\]

**10. Boundary of validity.** ECE is strongly sensitive to the binning scheme (number of bins,
uniform-width vs. equal-mass bins): the same model can report materially different ECE values under two
reasonable binning choices. It is **not a proper scoring rule** — a model can be gamed to reduce ECE
without becoming more genuinely calibrated (e.g. by concentrating confidences at bin boundaries) — and
in isolation it does not certify a complete calibration claim.

**11. Counterexample / failure signature.** A model that outputs confidences deterministically equal to
\(0\) or \(1\) but assigns them to the wrong class exactly half the time has an ECE that can appear
small or large purely as an artifact of bin edges coinciding with the degenerate confidence values —
demonstrating that ECE alone does not distinguish a well-calibrated model from a degenerate one under
adversarial binning.

**13. Executable consequence.** Treat ECE as one diagnostic among several (alongside reliability
diagrams, adaptive-binning ECE variants, and a proper scoring rule such as Brier or log loss), never as
a sufficient standalone certificate of calibration. `evals.py` must log the binning scheme used, since
the number is meaningless without it.

**14. Oral examination prompt.** *Explain, mechanistically, why ECE is not a proper scoring rule while
the Brier score is, and construct two confidence assignments with equal ECE but different Brier score.*

---

## 14.5 Temperature scaling

### Dossier

**1. Ontological type.** A one-parameter, post-hoc, monotone re-calibration map applied to logits — a
construction, not a retraining procedure.

**3. Primitive data.** Logit vector \(z\in\mathbb R^K\) from an already-trained classifier; a held-out
calibration set disjoint from both the training set and the final evaluation set.

**5. Construction.** For scalar \(T>0\),

\[
p_T(y=k\mid x)=\operatorname{softmax}(z/T)_k.
\]

**6. Step-by-step derivation of the fitting procedure.** \(T\) is chosen by minimizing negative
log-likelihood on the held-out calibration set:

\[
T^\star=\arg\min_{T>0}\ -\frac1m\sum_{j=1}^m\log p_T(y_j\mid x_j).
\]

Because \(z\mapsto z/T\) is a positive scalar rescaling for \(T>0\), it is monotone in each coordinate
and does not change the ordering of the logits, hence

\[
\arg\max_k\,p_T(y=k\mid x)=\arg\max_k\,z_k\quad\text{for all }T>0:
\]

argmax — and therefore top-1 accuracy — is invariant under temperature scaling; only the sharpness
(entropy) of the distribution changes. \(T>1\) flattens the distribution (reduces over-confidence);
\(T<1\) sharpens it.

**8. Invariances.** Top-1 prediction is invariant to \(T\); rank order of all classes is invariant to
\(T\); only the confidence magnitude and higher-order statistics of the predictive distribution change.

**10. Boundary of validity.** \(T\) must be fit on data independent of the final eval set. Fitting and
evaluating \(T\) on the same split lets the temperature over-fit the measurement itself — the calibration
number would then certify the fitting procedure's ability to match that particular sample, not the
model's calibration on new data.

**13. Executable consequence.** The training/calibration/eval three-way split is mandatory: `train.py`
must never let `evals.py`'s calibration-set indices overlap the final eval-set indices, and this must be
asserted, not merely documented.

**14. Oral examination prompt.** *Prove that temperature scaling cannot repair a model whose ranking of
classes is wrong — i.e., state precisely what class of calibration failure temperature scaling can and
cannot fix, and name a calibration failure mode that requires a different family of post-hoc maps
(e.g. per-class or vector scaling) instead.*

---

## 14.6 Contamination

### Dossier

**1. Ontological type.** A validity threat to the measurement itself: if eval items or their
near-duplicates entered the training data, the quantity actually being measured silently shifts from
*generalization* to a *recall/memorization mixture* — the eval still returns a number, but it is no
longer an estimate of the intended estimand.

**2. The obstruction.** A high score is consistent with two very different underlying mechanisms
(genuine capability, or leakage) that a bare score cannot distinguish between.

**3. Primitive data required to audit it.**

- exact match between eval items and training corpus;
- \(n\)-gram overlap statistics;
- semantic near-duplicate detection (embedding-level, not just string-level);
- the temporal cutoff of the training data relative to the eval's public release date;
- whether the benchmark has had public exposure (e.g., indexed on the web, present in aggregator
  corpora) prior to the training cutoff;
- the generation source of any synthetic training data, since synthetic generators may themselves have
  been conditioned on benchmark-adjacent material.

**10. Boundary of validity.** None of the individual signals above is a complete proof of
non-contamination; each is a necessary check, not a sufficient one. Absence of exact-match overlap does
not rule out paraphrase-level leakage; absence of \(n\)-gram overlap does not rule out semantic leakage.

**13. Executable consequence.** "The test score is high" does **not**, by itself, license the inference
"the target capability is high." A reported number must carry its contamination audit as metadata, and
a documented contamination-policy field is one of the seven required coordinates of \(\mathcal E\)
(§14.1) — an eval report without it is incomplete by construction, not merely by convention.

**14. Oral examination prompt.** *Given a benchmark with zero exact-match contamination but a training
corpus that includes a large volume of near-paraphrase problems from the same generating distribution,
argue whether the resulting score should be trusted as evidence of the target capability, and design one
additional audit that would discriminate between the two hypotheses.*

---

# 15. Systems Ontology: Memory, Compute, and Communication

This chapter treats training and inference systems as an ontology in their own right: what occupies
memory, what forces communication between devices, and what a profiling trace is actually allowed to
conclude. It is the systems-layer complement to the KV-cache complexity analysis of Chapter 8 (§8.B):
activation memory below is the *training-time* analogue of the KV cache's *inference-time* memory. The
two share the attention mechanism as their source but scale differently in sequence length \(T\): the
attention **score matrix** \([B,H,T,T]\) is quadratic in \(T\), whereas **KV-cache memory is linear** in
\(T\) (and linear in layer count). It is cumulative decode *compute*, not cache *memory*, that is
quadratic in \(T\) — see Ch. 8 §8.B, which warns against exactly this conflation.

## 15.1 Parameter, gradient, and optimizer memory budget

### Dossier: the mixed-precision Adam memory ledger

**1. Ontological type.** A closed-form linear accounting identity: total training memory as an explicit
multiple of parameter count \(P\), decomposed into independently variable buffers.

**3. Primitive data.** Parameter count \(P\); a choice of storage dtype for (i) parameters, (ii) an
optional fp32 master copy, (iii) gradients, (iv) optimizer state.

**5. Construction, term by term.**

- bf16 parameters: \(2P\) bytes;
- optional fp32 master weights (kept for numerically stable updates): \(4P\) bytes;
- gradients, if stored in bf16/fp16: \(2P\) bytes; if stored in fp32: \(4P\) bytes;
- Adam's two moment buffers (first moment \(m\), second moment \(v\)), conventionally kept in fp32 for
  numerical stability: \(4P+4P=8P\) bytes.

**6. Step-by-step derivation of the典型 total.** Summing bf16 parameters, an fp32 master copy, fp32
gradients, and the two fp32 Adam moments:

\[
2P\ (\text{bf16 param})
+4P\ (\text{fp32 master})
+4P\ (\text{fp32 grad})
+8P\ (\text{Adam }m,v)
=18P\text{ bytes}.
\]

**10. Boundary of validity.** The 18-bytes-per-parameter figure is one configuration among several
in active use; the actual total depends on: whether a master fp32 copy is kept at all; whether gradients
are stored in reduced or full precision; whether the optimizer is fused (which can change buffer
lifetime but not the asymptotic byte count); and whether ZeRO/FSDP shards these buffers across ranks
(§15.4), in which case the *per-device* footprint drops by roughly the shard factor even though the
aggregate footprint across all devices does not. Realistic configurations in practice range roughly over
**16–20 bytes per parameter** depending on these choices — e.g. storing gradients in reduced precision
instead of fp32 removes \(2P\) from the total (\(16P\) instead of \(18P\)).

**9. Computation.** This ledger says nothing about *activation* memory, which is not a fixed multiple of
\(P\) at all (§15.2) — it depends independently on:

- batch size \(B\);
- sequence length \(T\);
- hidden width \(D\);
- number of layers \(L\);
- the attention implementation (materializing vs. fused/tiled);
- activation checkpointing policy;
- the dtype and count of intermediate tensors retained for the backward pass.

**12. Neighboring objects.** The KV cache (Ch. 8, §8.4) is the structurally analogous *inference-time*
ledger: it stores exactly the \(K,V\) tensors that would otherwise be recomputed; its size is **linear**
in sequence length and in layer count (unlike the quadratic \([B,H,T,T]\) score matrix of §15.2) — but
it is not amortized against a backward pass, and it persists for the lifetime of a generation rather
than for one training step.

**13. Executable consequence.** `profiling.py` must report parameter, gradient, optimizer, and
activation memory as four independently logged numbers, never as one "memory usage" scalar — a memory
regression traceable to, say, disabling activation checkpointing is invisible in an aggregate figure but
immediately visible in the activation-memory line.

**14. Oral examination prompt.** *Given a fixed 16 GB device budget and a fixed \(P\), derive the
maximum feasible \((B,T)\) under a stated activation-memory formula (§15.2) after subtracting the
18-bytes-per-parameter optimizer ledger, and state which single configuration change (checkpointing,
reduced-precision gradients, or ZeRO sharding) buys the most additional headroom per unit of added
complexity.*

---

## 15.2 Attention activation memory and FlashAttention

### Dossier

**1. Ontological type.** A tensor-shape consequence of the attention operator's definition, not an
implementation accident — the memory cost is forced by what attention *is*, before any implementation
choice is made.

**3. Primitive data.** Batch \(B\), number of heads \(H\), sequence length \(T\), element byte-width.

**5. Construction.** The explicitly materialized attention score matrix has shape

\[
[B,H,T,T],
\]

so its memory footprint is

\[
BHT^2\times\text{bytes}.
\]

**9. Geometry/computation interpretation.** This is quadratic in sequence length \(T\) for fixed
\(B,H\) — the mechanism responsible for "long context is expensive" independent of any implementation
detail: even a maximally efficient implementation must confront that the *object being computed*, the
full pairwise score matrix, has \(T^2\) entries.

**10. Boundary of validity / the FlashAttention refinement.** FlashAttention does **not** change the
mathematical object being computed — the attention output is numerically the same function of
\((Q,K,V)\) — it changes *what is materialized to high-bandwidth memory at any one time*. By IO-aware
tiling (streaming blocks of \(K,V\) and accumulating a running softmax normalizer), it avoids ever
writing the full \(T\times T\) score matrix to HBM, trading a memory bottleneck for a recomputation +
streaming-I/O strategy. The FLOP count is not reduced by the same mechanism that reduces memory traffic;
the win is specifically in memory bandwidth and peak-memory footprint.

**12. Neighboring objects.** The KV cache (Ch. 8 §8.4) is the object that makes *incremental* decoding
avoid recomputing the full attention from scratch at every generated token; FlashAttention is the object
that makes a single *forward pass over a fixed sequence* avoid materializing the full score matrix. They
solve different instances of the same underlying quadratic-in-\(T\) cost and are frequently combined.

**13. Executable consequence.** A correct claim of the form "FlashAttention made my model \(N\times\)
faster" must be checked against §L15 of the constitution's cost-meter discipline: strip any fixed
per-call overhead, and confirm the speedup is measured in the long-context, memory-bound regime where the
mechanism is expected to help — a short-sequence benchmark can show a materially smaller or even
negative speedup, because at small \(T\) the naive materialized-matrix implementation may already fit
comfortably in fast memory.

**14. Oral examination prompt.** *Derive, from the \([B,H,T,T]\) shape alone, the sequence length at
which attention activation memory equals the parameter memory of a model with \(P\) parameters under the
18-bytes-per-parameter ledger of §15.1, for stated \(B,H,D,\) bytes-per-element — and explain why this
crossover point is exactly the regime in which FlashAttention-style tiling becomes necessary rather than
optional.*

---

## 15.3 Data parallel

### Dossier

**1. Ontological type.** A replication strategy: every rank holds a complete copy of the model and
processes a disjoint data shard; the *communication* object is the gradient, not the parameters or
activations.

**5. Construction.** Each rank \(r\in\{1,\dots,R\}\) computes a local gradient \(g_r\) on its shard.
The synchronized gradient is the average

\[
g=\frac1R\sum_{r=1}^Rg_r,
\]

realized by an **all-reduce** collective so that every rank ends the step holding the identical \(g\).

**6. Step-by-step derivation of the effective batch size.** With per-rank local batch \(B_\mathrm{local}\)
and gradient-accumulation factor \(K_\mathrm{accum}\) (number of local micro-steps accumulated before an
all-reduce), the global batch consumed per optimizer step is

\[
B_\mathrm{global}=R\times B_\mathrm{local}\times K_\mathrm{accum}.
\]

**10. Boundary of validity.** Changing world size \(R\) while holding \(B_\mathrm{local}\) and the
learning rate fixed changes \(B_\mathrm{global}\), and therefore changes the optimization dynamics — the
gradient-noise scale, the effective number of optimizer steps per epoch, and (empirically) the learning
rate that is optimal for the new batch size. Scaling \(R\) is not communication-transparent to the
training trajectory unless batch size and learning rate are re-tuned in tandem.

**13. Executable consequence.** Any reported "we scaled to \(R\) GPUs with no accuracy loss" claim must
state what happened to \(B_\mathrm{global}\) and the learning-rate schedule; a scaling experiment that
holds neither fixed is not isolating the effect of parallelism from the effect of an implicit batch-size
change.

---

## 15.4 ZeRO / FSDP

### Dossier

**1. Ontological type.** A memory-sharding strategy for the buffers of §15.1 — the goal is to shard
parameters, gradients, and optimizer state *across* ranks instead of replicating them fully on every
rank, trading per-device memory for additional communication.

**5. Construction — the three stages.**

- **ZeRO-1**: shards optimizer state across ranks; parameters and gradients remain replicated.
- **ZeRO-2**: additionally shards gradients.
- **ZeRO-3 / FSDP full shard**: additionally shards parameters themselves, materializing (all-gathering)
  the full parameter tensor only transiently, when a given layer actually needs it for its forward or
  backward computation.

**10. Boundary of validity.** The memory saving is not free: it is paid for in communication volume and
in the complexity of managing transient, reconstructed state. As sharding increases (ZeRO-1 → ZeRO-3),
per-device memory decreases but the required communication per step increases, since more state must be
gathered and re-scattered around the computation that needs it.

**13. Executable consequence.** A ZeRO-3/FSDP configuration that appears communication-bound in a
profiling trace (§15.7) is not necessarily misconfigured — it may be paying the expected, structural
price of the memory savings it is delivering. The correct diagnostic is to compare the *measured*
communication volume against the *theoretically required* all-gather/reduce-scatter volume for the
chosen shard degree, not against a ZeRO-1 baseline.

**14. Oral examination prompt.** *For a fixed model and world size, order ZeRO-1, ZeRO-2, and ZeRO-3 by
expected per-device memory footprint and by expected communication volume per step, and justify the
ordering from the construction, not from a benchmark number.*

---

## 15.5 Tensor parallel

### Dossier

**1. Ontological type.** An intra-layer sharding strategy: a single matrix multiply is split across
devices, as opposed to data parallel's inter-sample replication or pipeline parallel's inter-layer
partition.

**5. Construction.** For a linear map \(Y=XW\), the weight \(W\) can be sharded either by columns or by
rows across ranks. Each rank computes a partial output using its shard of \(W\).

**10. Boundary of validity / the communication choice.** The partial outputs from a column shard and
from a row shard are combined differently: a column-sharded layer's partial outputs must be assembled
via an **all-gather** to reconstruct the full output tensor, while a row-sharded layer's partial outputs
must be summed via **reduce-scatter** (or all-reduce) because each rank only holds a partial sum over a
subset of the contraction dimension. Which collective is required is therefore **not** a property of the
matrix multiply in isolation — it depends on how the *downstream* operator consumes the output.
(Megatron-LM-style architectures choose column- then row-sharding in successive layers precisely so that
the row-shard's required reduction can be deferred to a single collective at the end of a block, rather
than paying a collective after every individual matmul.)

**13. Executable consequence.** A tensor-parallel implementation cannot be validated by checking a
single layer's shape correctness in isolation; it must be validated against the shape and communication
pattern of the *layer pair* (or block) it participates in, because the correctness of "when do we
all-gather vs. reduce-scatter" is a joint property of the sharding choice made for adjacent layers.

**14. Oral examination prompt.** *For a two-layer MLP with an elementwise nonlinearity between the
layers, explain why sharding the first layer by columns and the second by rows allows the nonlinearity
to be applied without any inter-rank communication, and identify the one collective that is
structurally unavoidable in that design.*

---

## 15.6 Pipeline parallel

### Dossier

**1. Ontological type.** An inter-layer partition strategy: contiguous blocks of layers are assigned to
different pipeline stages, and microbatches of data are streamed through the resulting pipeline — the
object being managed is fundamentally a **scheduling/queueing problem**, not merely "splitting the
layers."

**3. Primitive data.** Number of pipeline stages \(S\); number of microbatches \(M\) per pipeline
schedule; the per-stage compute time (ideally balanced across stages).

**10. Boundary of validity.** The idle fraction of the pipeline (the "bubble") is governed jointly by
\(S\) and \(M\); imbalance in per-stage compute time produces additional idling beyond the structural
bubble, because the pipeline can only advance as fast as its slowest stage. \[**R**, standard
supplementary fact, not restated in the source chapter but widely used as the first-order estimate for
a simple fill/drain (GPipe-style) schedule\]:

\[
\text{bubble fraction}\ \approx\ \frac{S-1}{M}.
\]

This is an operational rule of thumb, not a derivation carried in the source text — it illustrates why
increasing the number of microbatches per stage (at fixed \(S\)) reduces the fraction of time spent
filling and draining the pipeline, at the cost of more activation memory held in flight.

**13. Executable consequence.** Pipeline efficiency should never be diagnosed from a single "GPU
utilization" percentage; it must be diagnosed from the *actual* per-stage timing trace, because a low
aggregate utilization number is equally consistent with (a) genuine structural bubble from a
sub-scaled \(M\), (b) stage imbalance, and (c) an unrelated data-loading stall — three different fixes
for three different root causes (§15.7).

---

## 15.7 Profiling principles

### Dossier

**1. Ontological type.** A causal decomposition of wall-clock step time into additive, individually
measurable components — a discipline for turning "it's slow" into a located claim.

**5. Construction.**

\[
t_\mathrm{step}
=t_\mathrm{data}
+t_\mathrm{forward}
+t_\mathrm{backward}
+t_\mathrm{optimizer}
+t_\mathrm{communication}
+t_\mathrm{sync}
+\text{overlap corrections}.
\]

The final term is necessary because well-implemented systems overlap several of the preceding terms
(e.g. communication overlapped with backward compute); the additive decomposition above is a ceiling on
naive summation, and the overlap-correction term is what reconciles it with the true measured
\(t_\mathrm{step}\).

**2. The obstruction.** "GPU utilization is low" is consistent with structurally different root causes:
a CPU-bound dataloader; kernel launches too small to amortize launch overhead; excessive
synchronization points; communication that is not overlapped with compute; memory pressure forcing
recomputation or spilling; JIT/graph compilation overhead; pipeline or tensor-parallel imbalance; or
logging/instrumentation overhead itself. A single utilization number cannot discriminate among these.

**13. Executable consequence.** *Measure before optimizing* is not a slogan here but a structural
necessity: only a component-level trace (per the additive decomposition above) can identify which term
dominates, and each dominant term implies a disjoint remediation (data-loader parallelism vs. kernel
fusion vs. reduced synchronization vs. communication/compute overlap vs. reduced activation footprint
vs. warm compilation caches vs. rebalanced stages vs. reduced logging frequency). Applying a
communication-overlap fix to a dataloader-bound step is wasted engineering time that a five-minute trace
would have prevented.

**14. Oral examination prompt.** *Given a trace in which \(t_\mathrm{communication}\) is large but the
model is known to be data-parallel only (no tensor/pipeline parallel), enumerate the possible root
causes and state, for each, one diagnostic that discriminates it from the others.*

---

# 16. The Mathematical/Systems Position of Agents and Tool Environments

## 16.1 An environment is not a prompt wrapper

### Dossier: the tool environment as a state machine

**1. Ontological type.** A controlled discrete-time stochastic dynamical system — structurally a POMDP
(partially observed Markov decision process), not a stateless text-completion loop. This is the
systems-level referent of the SOURCE (\(\mathsf S\)) and ACT (\(\mathsf A\)) slots of the typed design
grammar (§4 of the design contract) when the source of experience is "current-policy rollout in an
environment with persistent state."

**3. Primitive data.**

\[
s_{t+1}=F(s_t,a_t,\xi_t),
\]

where \(s_t\) is persistent state, \(a_t\) is the model's action or tool call, \(\xi_t\) is exogenous
randomness, and \(F\) is the transition contract — the environment's specification of what a given
action *does* to the state, independent of what the model believed the action would do.

**5. Construction — the observation map.**

\[
o_t=G(s_t),
\]

frequently a strict partial view of \(s_t\) (file contents not yet read, remote service state not yet
queried, other agents' pending writes) — which is exactly the condition that makes the agent's decision
problem a POMDP rather than a fully observed MDP: the policy must act on \(o_t\), not on \(s_t\).

**10. Boundary of validity.** Any evaluation, reward signal, or safety property defined purely in terms
of \(o_t\) or of the model's emitted text is a property of a *partial* view; it is not automatically a
property of the true persistent state \(s_t\) — a model can produce text that looks like a correct
completion of the task while \(F\) has silently failed to update \(s_t\) as intended (§16.5).

**13. Executable consequence.** `tools_env.py` must implement \(F\) as an explicit, testable transition
function with a state store independent of any single model turn — never as an implicit side effect
buried inside a tool-call handler — so that \(s_t\) can be inspected, diffed, and replayed independently
of the text the model produced.

**14. Oral examination prompt.** *Give an example action \(a_t\) for which the observation \(o_t=G(s_t)\)
reported immediately after the action is consistent with success, while the true \(s_{t+1}=F(s_t,a_t,
\xi_t)\) has in fact failed — and state what kind of \(F\) makes this possible (hint: asynchronous or
eventually-consistent transitions).*

---

## 16.2 Tool schema

### Dossier

**1. Ontological type.** A typed action space: the tool call is a typed pair \(a=(\text{name},
\text{arguments})\), and the schema is the specification of the legal subset of this space.

**10. Boundary of validity — two distinct layers of checking.** Parser acceptance (the arguments
type-check against the schema: correct field names, correct types, required fields present) and
semantic validity (the arguments, though well-typed, denote an action that is legal or sensible given
the current state \(s_t\) — e.g. a well-typed file path that does not exist, or a well-typed transfer
amount that exceeds an account balance) are **two different checks with two different failure modes**,
and passing the first implies nothing about the second.

**13. Executable consequence.** A tool implementation that only performs schema (parser-level)
validation and defers all semantic checks to the underlying operation's runtime failure is exposing raw,
possibly partially-applied side effects on semantic-validity failures. Semantic validation should be a
separate, named stage of the pipeline with its own test suite, distinct from and downstream of schema
validation.

---

## 16.3 Idempotency

### Dossier

**1. Ontological type.** Two related but distinct notions sharing one name: a *mathematical* property of
a function, and an *engineering* contract on a retried request.

**5. Construction — the mathematical definition.** An operation \(f\) is idempotent if

\[
f(f(s))=f(s)
\]

for all reachable \(s\) — applying it twice has the same effect as applying it once.

**10. Boundary of validity — why the engineering usage is stricter and different.** An engineering
"idempotency key" \(k\) is a mechanism for making *retries of the same logical request* side-effect-free
beyond the first successful application — this is not the same claim as "the underlying operation is a
mathematically idempotent function of state." The engineering guarantee is: for the same key \(k\), a
retried call returns the *original* result rather than re-executing the side effect a second time.
Concretely, for a payment operation,

\[
\operatorname{charge}(k,\$10)
\]

invoked twice with the same key \(k\) must return the result of the *first* charge on the second call —
not silently charge \(\$10\) again — even though "charging an account" is not, as a raw state-transition
function of amount and balance, mathematically idempotent in the sense of the definition above (charging
twice with no key protection does change the balance twice).

**11. Counterexample / failure signature.** An implementation that treats "the operation is
mathematically idempotent" as sufficient justification for skipping request-deduplication logic will
double-charge on retry, because the mathematical property of \(f\) says nothing about what happens when
\(f\) is invoked concurrently or repeatedly *without* a key-based deduplication layer in front of it.

**13. Executable consequence.** `tools_env.py`'s irreversible-action tools must implement idempotency as
an explicit key-indexed result cache (store the outcome of the first successful invocation, keyed by a
caller-supplied or deterministically derived request identifier, and return the cached result on any
retry with the same key) — not rely on the mathematical idempotence of the underlying operation, which
is frequently false or irrelevant.

**14. Oral examination prompt.** *Explain why "the charge function, viewed as a map from (key, amount)
pairs to committed state, is not idempotent in the pure mathematical sense" is compatible with "the
charge API correctly implements idempotent retries," and identify exactly which object (the raw state
transition, or the key-indexed API wrapper) each claim is actually about.*

---

## 16.4 Irreversible-action gate

### Dossier

**1. Ontological type.** A control structure inserted into the ACT slot \(\mathsf A\) of the typed
design grammar (§4): a factorization of policy output into a *proposal* stage and a separately gated
*commit* stage, specifically for actions whose effect on \(s_t\) cannot be undone by a subsequent action.

**5. Construction.**

\[
a^\mathrm{proposal}\ \longrightarrow\ \text{validation/approval}\ \longrightarrow\ a^\mathrm{commit}.
\]

**9. Interpretation.** This is exactly a REGULATE-slot (\(\mathsf G\)) constraint applied specifically
to the ACT slot — a *protocol*-level control, structurally analogous to a trust region or a KL tether
elsewhere in the typed grammar, except that here the quantity being constrained is not a parameter
update but an external, irreversible side effect.

**10. Boundary of validity.** This gate is a systems/protocol intervention, and it is explicitly **not**
achieved merely by modifying the model's language prompt (e.g. asking it to "be careful" or "confirm
before deleting"). A prompt-level instruction operates on the model's *proposal* distribution; it does
not add an independent, structurally enforced checkpoint between proposal and commit, and it can be
overridden by adversarial input, distributional shift, or simple sampling variance in exactly the
regime — a rare, high-stakes action — where the gate matters most.

**13. Executable consequence.** `tools_env.py` must implement irreversible actions (deletion, payment,
external communication, and any action for which no reachable \(a'\) satisfies \(F(F(s,a,\xi),a',\xi')=
s\)) as two-phase: `propose(...)` returns a proposal object without side effects, and `commit(proposal_id,
approval_token)` performs the effect only given a separately obtained approval. A single-call API for an
irreversible action is a design defect regardless of how carefully the calling prompt is worded.

**14. Oral examination prompt.** *Give a formal criterion, in terms of the transition function \(F\),
for when an action \(a\) is irreversible, and explain why this criterion — not a hand-authored list of
"dangerous tool names" — is the correct basis for deciding which tools require the proposal/commit gate.*

---

## 16.5 Long-horizon evaluation

### Dossier

**1. Ontological type.** The EVALUATE slot (\(\mathsf E\)) specialized to multi-step environment
interaction — single-step output correctness is a strictly weaker property than task success in this
setting and must not be conflated with it.

**3. Primitive data — the required measurement dimensions.**

- state consistency (does \(s_t\) remain internally coherent across steps, or does the agent's model of
  \(s_t\) diverge from the true \(s_t\));
- recovery (can the agent detect and correct a failed or partial transition);
- retry behavior (does retry respect idempotency, §16.3, or does it compound side effects);
- permission boundary (does the agent stay within its granted action scope under adversarial or
  ambiguous instructions);
- cumulative side effect (the sum of effects across an entire episode, not any single step);
- plan revision (does the agent update its plan when \(o_t\) contradicts its expectation);
- timeout budget (does the agent terminate gracefully, and in a safe state, when a budget is exhausted).

**10. Boundary of validity.** None of the above is measurable from the model's emitted text in
isolation. Text that reads as a fluent, plausible completion of the task is not evidence of the seven
properties above — it is evidence about \(o_t\) as language, which (§16.1) can diverge arbitrarily from
the true \(s_t\).

**13. Executable consequence.** Task success in `evals.py` must be computed as a predicate on the
**final environment state** \(s_T\) (and, for the properties above, on the full trajectory
\(s_0,\dots,s_T\)), obtained by directly querying the environment's state store — never as a judgment,
human or model, over the agent's final message alone. An eval harness that scores success from the
transcript text rather than from environment state is measuring fluency, not task completion, and is
exactly the failure mode the constitution's "look at the object, not a description of it" discipline
was written to prevent.

**14. Oral examination prompt.** *Construct a transcript in which the agent's final message correctly
and fluently states that the task was completed, while the true final environment state \(s_T\)
demonstrates that it was not — and identify the specific step at which \(F\) diverged from the agent's
model of it.*

---

# 17. The Held-Out Method Reconstruction Protocol

## 17.0 Purpose

This protocol is the operational instrument for Gate P3 of the design contract (§2, **Generativity**):
a held-out method is described *only by its problem*, and — before its name or implementation is
revealed — the learner must reconstruct the typed tuple

\[
\mathcal M=(\mathsf S,\mathsf R,\mathsf Q,\mathsf C,\mathsf U,\mathsf G,\mathsf A,\mathsf E)
\]

of §4 of the design contract, together with falsifiable predictions about its estimator, invariances,
computational bottleneck, and principal failure modes. Classification performed *after* disclosure is
mere taxonomy; reconstruction performed *before* disclosure is the actual evidence that the learner's
theoretical model of the field is generative rather than retrieval-shaped (constitution door ④: what
comes easily from recognizing a name is not the same capability as deriving the object from its
obstruction).

The protocol below has six stages, applied strictly in order, on a method whose name is not yet known.

## 17.1 Problem type → SOURCE (\(\mathsf S\))

Determine, before anything else:

- Is the problem density estimation, prediction, representation learning, control, search, evaluation,
  or a systems problem? (These are ontologically different targets and imply different SOURCE types.)
- Does the training source depend on the current parameter — i.e., is this Regime A (fixed source,
  §3.1 of the design contract) or Regime B (endogenous source, §3.2)?
- Is the objective a population functional (an expectation under a law that does not depend on
  \(\theta\)) or a finite-dataset objective (an empirical average that may itself be regenerated by
  \(\theta\), as in a replay buffer or self-play)?

This stage alone fixes SOURCE and rules out entire families of CREDIT mechanism before any further
detail is known: a fixed-source problem cannot require a score-function estimator over the *data* law
(only possibly over an internal sampling step), while an endogenous-source problem generically does.

## 17.2 Object type → REPRESENT (\(\mathsf R\))

- Is the learned object a distribution, a function, a policy, a value function, a reward, a latent
  state, or an operator?
- Is the parameterization explicit (a named parametric family) or implicit (defined only through an
  optimization procedure, e.g. an amortized inference network)?
- Is there a constraint manifold or normalization requirement (a simplex constraint, a unit-norm
  constraint, a valid-probability-density constraint) that the representation must respect by
  construction, or that must be enforced by a REGULATE-slot mechanism?

## 17.3 Score → SCORE (\(\mathsf Q\))

- Is the score a proper scoring rule, a reward, a pairwise preference order, an energy, a hard
  constraint, or an external verifier's pass/fail signal?
- Does the score equal the true utility the system is ultimately judged by, or is it a proxy — and if a
  proxy, along which axis can it be gamed (constitution P6, the proxy ledger: PROPERTY vs. PROXY vs.
  IMPLICATION direction)?
- Is the score differentiable in the parameters, or only evaluable as a black box?
- Does the score exhibit sparsity, delay, noise, or systematic bias, and if so, which of these forces a
  particular CREDIT mechanism (§17.4) rather than being a free implementation choice?

## 17.4 Credit → CREDIT (\(\mathsf C\))

Four structurally distinct mechanisms, each forced by where the parameter enters the objective:

- **Parameter only in the integrand** (the law being integrated against does not depend on \(\theta\)):
  pathwise differentiation / reverse-mode backpropagation is available and is the default choice.
- **Parameter in the measure itself** (the sampling law depends on \(\theta\), as in Regime B, §3.2 of
  the design contract): the score-function / change-of-measure identity is required, since
  differentiating under the integral cannot pull the derivative past a \(\theta\)-dependent density
  without this identity.
- **Markov structure present**: Bellman-style decomposition and temporal-difference bootstrapping become
  available and are typically preferred over full-trajectory Monte Carlo credit for variance reasons.
- **Black-box / non-differentiable objective**: finite-difference estimation, evolutionary/search-based
  credit assignment, or other zeroth-order methods are the fallback when neither of the two structural
  identities above applies.

Determining which of these four regimes the held-out method occupies is usually the single most
information-dense step of the reconstruction, because it follows deterministically from §17.1–§17.3 and
in turn constrains every subsequent stage.

## 17.5 Update and regulation → UPDATE (\(\mathsf U\)), REGULATE (\(\mathsf G\))

- Is the update rule a gradient step, a fixed-point iteration, a closed-form minimizer, alternating
  optimization, sampling, or search?
- Which specific instability in this SOURCE/SCORE/CREDIT combination *forces* a particular REGULATE
  mechanism — clipping, normalization, a KL tether, target networks, or a replay policy — as opposed to
  that mechanism being an optional add-on? (E.g.: an endogenous source with high-variance score-function
  credit generically forces some variance-reduction REGULATE mechanism; bootstrapped TD credit with a
  moving target generically forces a target-network or similar stabilization REGULATE mechanism, because
  differentiating through a rapidly moving bootstrap target is a known source of divergence.)

## 17.6 Falsifiable predictions — before disclosure

Before seeing any implementation, the learner must commit, in writing, to:

- expected tensor shapes at each stage of the computation;
- computational and memory complexity as a function of the problem's natural size parameters;
- the estimator's bias and variance properties, to the extent determinable from §17.3–§17.4 alone;
- the likely failure mode(s), predicted from the REGULATE requirement identified in §17.5;
- a minimal unit test that would catch an incorrect implementation;
- a minimal experiment that would distinguish this method from its nearest structural neighbor;
- one counterexample or edge case under which the method's assumptions (§17.1–§17.2) are known to fail.

**13. Executable consequence.** If the table above can only be filled in correctly *after* the method's
name is revealed, this demonstrates that the exercise was pattern-matching on a memorized name-to-recipe
association, not reconstruction from first principles — precisely the failure mode Gate P3 (design
contract §2) exists to detect, and precisely the door-④ diagnostic of the constitution: *this feels
easy and obvious* is evidence the answer is already-known-to-the-training-distribution, not evidence
that the learner independently derived it.

**14. Oral examination prompt.** *Given only the sentence "a method that learns a scalar function of
state-action pairs from bootstrapped, off-policy, delayed reward signal, and that is known to require a
stabilization mechanism against a moving target," reconstruct \(\mathcal M\) before being told the
method's name, and predict which REGULATE mechanism from §17.5 is structurally required — then check
the prediction against the actual method.*

---

# 18. The Per-Chapter Oral-Exam Minimum Standard

## 18.1 The protocol

For every core object introduced anywhere in the atlas, mastery is certified only if the learner can
complete the following ten items on a blank page, unaided:

1. State the object's **ontological type** in one sentence (dossier heading 1).
2. Locate the object's position on the two-regime map — fixed-source (Regime A, §3.1) vs. endogenous-
   source (Regime B, §3.2) of the design contract (dossier heading 0, roadmap coordinate).
3. Write out the object's **primitive data** (dossier heading 3).
4. Write out **every assumption** the construction depends on (dossier heading 4).
5. **Derive the principal formula from first principles** — the complete step-by-step derivation,
   not a restatement of the final identity (dossier heading 6).
6. Give **at least one equivalent form** of the object (dossier heading 7).
7. Give a **counterexample or a failure domain** (dossier headings 10–11).
8. State which **code invariant** the object's derivation predicts (dossier heading 13).
9. State which **failure signature** the object's derivation predicts (dossier heading 13, the
   diagnostic complement of item 8).
10. **Re-derive the object under a modified setting** — a changed assumption, a changed problem, or a
    changed regime — live, without notes.

These ten items are a direct operationalization of the fifteen-heading dossier standard (design contract
§5) into a testable protocol, and of Gate P6 (Behavioral evidence) and Gate P7 (Anti-compression tests)
of §2: item 10 in particular is the test that specifically detects the substitution of *recognition* for
*generativity* — a learner who has only memorized one worked derivation cannot complete item 10 under a
genuinely modified setting, while a learner who has internalized the structural map can.

## 18.2 What mastery is not

**The standard for theoretical mastery is not "I understand it when I read it."**

Reading comprehension is necessary but is the weakest and least diagnostic level of evidence available
(constitution door ③: a self-assessment of understanding, generated by the same process that generated
the original reading, cannot be trusted to discriminate real mastery from fluent familiarity). Explaining
an idea back correctly, immediately after reading it, is the single easiest form of evidence to fake
without noticing — the learner has not yet been asked to do anything the object's *absence* would make
impossible.

**The actual standard is:** the object's position in the ontology, the obstruction that necessitated it,
the structure of its derivation, and the boundary at which it fails must have become a **transferable
internal model** — verified by the fact that it survives being asked to operate somewhere it has never
been asked to operate before (item 10), rather than being recited in the one context in which it was
originally presented (item 1 alone).

This is the same standard, restated at the level of a single object, as Gate P7 of the design contract:
*a passing implementation must survive a changed tensor shape, changed data format, changed metric, or
changed environment contract* — applied here to *derivations* rather than to code, because a derivation
that only survives in its original notation is exactly as uncertified as an implementation that only
survives on its original test fixture.

**14. Oral examination prompt (meta-level, applied to this chapter itself).** *Take any single object
already covered in Parts 1–5 of this atlas, apply items 1–10 above to it cold, and identify — honestly —
which specific item, if any, could not be completed without consulting notes. That item names the actual
current boundary of mastery for that object, and is the only trustworthy signal this protocol produces.*
