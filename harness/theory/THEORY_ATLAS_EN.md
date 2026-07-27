# ML Theory Atlas — the whole field from two axioms, in one read

**How to read this (≈1 hour).** This is the *derivation spine*, not a survey. Everything
below is generated from **two axioms** and one design grammar. Read for the DERIVATIONS,
not the facts — a fact you can look up; a derivation you must be able to regenerate, because
that is the only thing that survives in you.

## The two axioms (the deepest fork in ML)
- **Axiom A — fixed source.** The data distribution `q(x)` does **not** depend on your
  parameters θ. You fit it: minimise a risk `E_{q}[loss]`. Because `q ⟂ θ`, you differentiate
  the integrand directly ⇒ MLE, cross-entropy, backprop, supervised/self-supervised learning.
- **Axiom B — endogenous source.** The distribution you average over **is your own policy**
  `q_θ`. Now `∇_θ E_{q_θ}[R]` cannot pass the gradient inside naively — the measure moves.
  The score-function identity `∇_θ E_{q_θ}[R] = E_{q_θ}[R · ∇_θ log q_θ]` is the whole of RL,
  policy gradient, PPO, GRPO, and (in disguise) preference optimisation.

**The one test that decides the regime:** *does the thing you sample from depend on θ?* No ⇒ A. Yes ⇒ B.

## The 8-slot design grammar (every method is a choice in each slot)
`S` SOURCE (fixed q vs policy q_θ) · `R` REPRESENT (architecture) · `Q` SCORE (objective/loss) ·
`C` CREDIT (backprop / score-function / Bellman — credit is *assigned*) · `U` UPDATE (gradient /
fixed-point / closed-form — credit is *applied*) · `G` REGULATE (stabilise: init, norm, clip,
KL) · `A` ACT (sample / search / plan / tool) · `E` EVALUATE (measure it).

## Epistemic tags on every claim
`[D]` derivable from the axioms (you must be able to reproduce it) · `[C]` a construction/algorithm
to implement · `[E]` an empirical claim with a domain of validity, held skeptically, **never
memorised as truth** (e.g. "Adam > SGD for transformers") · `[R]` a convention/API to recall.

## Map
| Part | Chapters | Regime | What it generates |
|---|---|---|---|
| 1 | 0–2  | A | axioms · empirical risk · KL/MLE · where every loss comes from |
| 2 | 3–4  | A | reverse-mode backprop · SGD/Adam · stabilisers |
| 3 | 5–8  | A | autoregression · attention · the transformer block · decoding & KV-cache |
| 4 | 9–11 | B | score-function identity · baseline/value/advantage/GAE · PPO |
| 5 | 12–13| A/B | preference model · KL-regularised optimum · DPO · GRPO · reward hacking |
| 6 | 14–18| — | evals & calibration · systems/memory/parallelism · agents · method-reconstruction · oral bar |
| 7 | 19–31| A/B | VAE · flows · diffusion/flow-matching · contrastive · RoPE · MoE · scaling · quant · interp · control-as-inference · RAG · CNN/RNN/SSM |

*Machine-graded checkpoints for the code half live in `ml_bootcamp/` (Gate A + Gate B).*

---

# ML Theory Atlas — Part 1

### Chapters 0–2: The Axiomatic Roadmap · Fixed-Source Statistical Learning · KL, MLE, and the Origin of Common Losses

*Proof-grade reference. Translated and completed from `ML_BOOTCAMP_THEORY_ATLAS_V4_ZH.md` (§0–§2), using the
typed design grammar of `ML_BOOTCAMP_DESIGN_V4.md` §4 and the ontological-dossier standard of §5. Every object
below is presented as a dossier; every derivation is carried to the conceptual joint with no omitted step.
Empirical or heuristic claims are marked with a claim type (`D`-derivational, `C`-constructive/behavioral,
`E`-empirical, `R`-conventional) and, where the source strength matters, a confidence level.*

---

## Notational conventions

| Symbol | Meaning |
|---|---|
| \((\mathcal Z,\Sigma,q)\) | a probability space: sample space, \(\sigma\)-algebra, probability measure |
| \(\Theta\) | parameter space |
| \(\ell:\Theta\times\mathcal Z\to\mathbb R\) | a \(\Theta\)-indexed family of \(\Sigma\)-measurable loss functions |
| \(\mathbb E_q[f]=\int f\,dq\) | expectation / Lebesgue integral against \(q\) |
| \(\mu\) | a common dominating (base) measure, e.g. Lebesgue or counting measure |
| \(q(z),p(z)\) | densities of \(q,p\) with respect to \(\mu\), when they exist |
| \(dq/dp\) | Radon–Nikodym derivative, defined when \(q\ll p\) |
| \(\delta_z\) | the Dirac (point-mass) measure at \(z\) |
| \(\Delta^{K-1}\) | the probability simplex in \(\mathbb R^K\) |
| \(\mathbf 1[\cdot]\) | indicator function |
| \(\ll\) | absolute continuity of measures |

Claim-type tags follow `ML_BOOTCAMP_DESIGN_V4.md` §2 (P4): `[D]` follows from stated assumptions by proof;
`[C]` requires construction/behavioral verification and is not a closed-form claim; `[E]` is an empirical
regularity whose validity domain must be stated; `[R]` is convention or historical fact. A bare claim with no
tag is `[D]`.

---

# Chapter 0 — The Axiomatic Roadmap

**Roadmap coordinate.** This chapter is prior to all others. It does not introduce an estimator; it introduces
the *type theory* that every later chapter's objects must be checked against, and the two mutually exclusive
axioms that partition the entire field into two regimes. Chapters 1–2 (this document) instantiate Regime A.
Later parts instantiate Regime B and the bridges between the two.

## 0.1 ML is not one mathematical object

A machine learning system is not a single kind of mathematical entity called "an algorithm." It is a
composite of at least four layers of genuinely different type:

\[
\boxed{\ \text{World / data law}\ \longrightarrow\ \text{Statistical object}\ \longrightarrow\
\text{Optimization dynamics}\ \longrightarrow\ \text{Operational system}\ }
\]

Unpacked, a working system simultaneously contains objects of the following seven distinct ontological
kinds:

1. **World or data-generating law** — \(q\), \(P\), or \(p_\theta(\tau)\): a probability measure, possibly
   parameter-dependent.
2. **The represented object** — \(p_\theta(y\mid x)\), \(f_\theta\), \(\pi_\theta\), \(V_\phi\), \(r_\psi\):
   a conditional density, a predictor, a policy, a value function, a reward model.
3. **An evaluative functional** — \(\mathcal R(\theta)\), \(J(\theta)\), an ELBO, a pairwise-preference
   likelihood: a real-valued functional on the space of represented objects.
4. **A credit estimator** — backprop, a score-function estimator, a TD error, an advantage: the mechanism
   that turns a scalar evaluation into a per-parameter or per-action local signal.
5. **Update dynamics** — SGD, Adam, a fixed-point iteration, a policy update: the map that consumes credit
   and produces a new object.
6. **A system implementation** — batching, numerical precision, checkpointing, distributed execution: how
   the above is realized on physical hardware.
7. **A measurement protocol** — held-out evaluation, task success, calibration, latency, safety: how "did it
   get better" is operationalized outside the training loop.

**Ontological-error warning.** Treating these seven kinds of object as interchangeable, and calling all of
them "the algorithm," produces category mistakes. Concretely:

- cross-entropy is a **loss functional** (layer 3);
- softmax is a **map** \(\mathbb R^K\to\Delta^{K-1}\) (part of layer 2's parametrization);
- attention is a **data-dependent linear aggregation operator** (layer 2);
- Adam is an **update rule** (layer 5);
- PPO is a **policy-update family** that consumes samples from an old distribution together with an
  importance ratio and a regularization control (layers 4–6 fused);
- DPO is a **discriminative objective on a fixed preference dataset** (layer 3, Regime A, despite encoding a
  control-theoretic target);
- RLHF is a **system pipeline**, not a single loss — it composes instances of layers 1–7 across multiple
  stages.

A derivation that silently conflates two of these layers (e.g. differentiating "the algorithm" without
specifying whether the differentiation acts on the *integrand* or the *measure*) is invalid before any
algebra begins. This is the discipline the rest of the atlas enforces at every joint.

## 0.2 The two regimes — stated as axioms

Every method in the field satisfies exactly one of two mutually exclusive axioms, according to whether the
learnable parameter \(\theta\) enters the measure that generates training experience, or only the integrand
evaluated against a measure that does not depend on \(\theta\). This is not a supervised/reinforcement-learning
folk taxonomy; it is a statement about which mathematical object \(\theta\) lives inside.

### Axiom A (Fixed source)

There exists a probability space \((\mathcal Z,\Sigma,q)\) and a parameter space \(\Theta\) such that:

- the source law \(q\) does **not** depend on \(\theta\);
- a jointly measurable loss \(\ell:\Theta\times\mathcal Z\to\mathbb R\) is given;
- the object of interest is the **risk functional**

\[
\mathcal R(\theta)=\mathbb E_{z\sim q}\bigl[\ell(\theta;z)\bigr]=\int_{\mathcal Z}\ell(\theta;z)\,q(dz).
\]

Here \(\theta\) appears only inside the integrand \(\ell(\theta;\cdot)\); the measure \(q(dz)\) against which
one integrates is fixed once and for all. Consequently differentiation in \(\theta\) can, under standard
regularity, be carried out **under the integral sign** directly:

\[
\nabla_\theta\mathcal R(\theta)=\int_{\mathcal Z}\nabla_\theta\ell(\theta;z)\,q(dz)=\mathbb E_q\bigl[\nabla_\theta\ell(\theta;z)\bigr],
\]

valid whenever \(\ell(\cdot;z)\) is differentiable at \(\theta\) for \(q\)-a.e. \(z\) and there is a
\(q\)-integrable dominating function \(g(z)\) with \(\|\nabla_\theta\ell(\theta;z)\|\le g(z)\) in a
neighborhood of \(\theta\) (Leibniz's rule via dominated convergence). No change-of-measure device is needed:
credit assignment under Axiom A is, at the population level, ordinary differentiation of an integrand.
Chapters 1–2 of this atlas are entirely the working-out of Axiom A: what replaces the unobservable \(q\), and
what family of \(\ell\) is forced by a likelihood interpretation.

### Axiom B (Endogenous / policy-induced source)

There exists a parameter space \(\Theta\) and, for every \(\theta\), a probability measure \(q_\theta\) (in
the leading example, a law over trajectories \(p_\theta(\tau)\)) generated by a process in which \(\theta\)
itself determines which outcomes are sampled:

\[
\tau\sim p_\theta(\tau),\qquad J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)]=\int R(\tau)\,p_\theta(\tau)\,d\tau,
\]

for a reward functional \(R\) that does **not** depend on \(\theta\). Here \(\theta\) appears **inside the
measure**, so \(\nabla_\theta J(\theta)\) cannot be obtained by naively pushing \(\nabla_\theta\) through the
integral against a fixed measure — the object being differentiated is a measure-valued function of \(\theta\),
not an integrand-valued one. This is the qualitative reason Regime B requires machinery (score-function/REINFORCE
identities, Bellman recursions, bootstrapped fixed points) that Regime A never needs. The identity that
resolves this, previewed here and derived in full in the Regime-B chapters, is obtained by the
multiply-by-one device \(p_\theta/p_\theta\) followed by the log-derivative identity \(\nabla_\theta p_\theta=
p_\theta\nabla_\theta\log p_\theta\):

\[
\nabla_\theta J(\theta)
=\nabla_\theta\!\int R(\tau)p_\theta(\tau)\,d\tau
\overset{(\ast)}{=}\int R(\tau)\nabla_\theta p_\theta(\tau)\,d\tau
=\int R(\tau)p_\theta(\tau)\nabla_\theta\log p_\theta(\tau)\,d\tau
=\mathbb E_{p_\theta}\!\bigl[R(\tau)\nabla_\theta\log p_\theta(\tau)\bigr],
\]

where step \((\ast)\) is again an interchange of differentiation and integration, now against a
\(\theta\)-*varying* measure — a strictly stronger regularity requirement than in Axiom A, because the domain
of integration's *weighting* moves with \(\theta\), not only the integrand. **This identity and its
consequences (baselines, reward-to-go, Bellman decomposition) belong to the Regime-B chapters and are not
re-derived here**; they are stated only to make Axiom B falsifiable and to justify, in Chapter 0, why the two
regimes cannot share one derivational toolkit.

### The invariant that decides the regime

> **Test.** Does \(\theta\) appear in the measure that produces the training experience, or only in the
> integrand evaluated against a measure that does not depend on \(\theta\)? The former is Axiom B; the latter
> is Axiom A.

This is a statement about mathematical type, not about a field label such as "supervised" or "RL." Offline
reinforcement learning, DPO, and logged-bandit learning present a fixed dataset — the *training-time* source
satisfies Axiom A — but their semantics are inherited from an originally endogenous decision problem. Hence
such objects must record **two** source laws: the training source (Axiom A, a fixed logged measure) and the
target-problem source (Axiom B, the control problem the fixed data is a proxy for). Concretely: a world model
may be fit by fixed-source MLE (Axiom A) while planning through it is endogenous decision-making (Axiom B); a
replay buffer looks locally fixed while its contents were generated by a sequence of past policies; DPO's
objective is an Axiom-A discriminative loss whose target is derived from a KL-regularized Axiom-B control
model. Failing to record both source types is a silent category error — it produces a derivation that borrows
Axiom A's simple differentiation-under-the-integral step where Axiom B's measure-differentiation step was
actually required, or vice versa.

## 0.3 The eight-slot design grammar

*Roadmap coordinate.* This is a typed specification schema — ontological type **protocol** — not a
mathematical object with a derivation. Its obstruction: without it, two methods that differ in exactly one
interface slot get described as "unrelated algorithms," and two methods that differ in every slot but happen
to share a familiar loss name get described as "the same method." The grammar forces every method \(\mathcal
M\) to be written as an 8-tuple

\[
\mathcal M=(\mathsf S,\mathsf R,\mathsf Q,\mathsf C,\mathsf U,\mathsf G,\mathsf A,\mathsf E)
\]

with each slot typed, answering one question the designer of a learning system cannot leave implicit:

| Slot | Name | Question | Typical values |
|---|---|---|---|
| \(\mathsf S\) | **Source** | Where does training data/experience come from? | fixed population; finite logged dataset; current-policy rollout; mixture of policies; synthetic generator; adversary; human/AI annotation process |
| \(\mathsf R\) | **Represent** | What object carries knowledge or policy? | conditional density; predictor; latent-variable model; policy; value function; world model; reward model; verifier; state/memory |
| \(\mathsf Q\) | **Score** | What defines "good"? | log likelihood; proper scoring rule; pairwise preference likelihood; reward; energy; constraint violation; task completion; computational cost; vector/lexicographic objective |
| \(\mathsf C\) | **Credit** | How is global goodness attributed to local parameters/actions? | reverse-mode differential; pathwise derivative; score-function estimator; TD residual; advantage; counterfactual; finite difference; exact solve |
| \(\mathsf U\) | **Update** | How is the object changed after credit is computed? | gradient method; natural/preconditioned step; closed-form minimizer; fixed-point iteration; alternating optimization; sampling; planning; search |
| \(\mathsf G\) | **Regulate** | What keeps the system's dynamics meaningful? | normalization; clipping; trust region; KL tether; target networks; replay policy; precision/numerical controls; data/contamination controls; early stopping |
| \(\mathsf A\) | **Act** | How does internal state become external output? | argmax; stochastic sampling; beam/best-of-\(N\); tree search; tool call; environment action; abstention |
| \(\mathsf E\) | **Evaluate** | How is real improvement measured? | held-out likelihood; task success; calibration; robustness; safety; latency/throughput; memory; human/model judgment; per-slice regressions |

These are eight genuinely typed slots, not seven homogeneous verbs with a label attached. Every method
introduced in later chapters is required to instantiate all eight before it is treated as understood; failing
to fill a slot (rather than filling it with "n/a") is itself diagnostic — e.g. a method with no \(\mathsf G\)
slot filled is a method with no defense against divergence.

## 0.4 Roadmap: how everything below derives from the two axioms

This document (Part 1) develops **only Axiom A**. The derivational spine is:

1. **§Ch.1 — What replaces the unobservable \(q\).** Axiom A defines \(\mathcal R(\theta)\) as an integral
   against a measure \(q\) that is never directly accessible. The empirical measure \(\widehat q_n\) is
   constructed as the unique canonical finite-sample substitute, and empirical risk \(\widehat{\mathcal
   R}_n(\theta)\) falls out as *the same integral against the substituted measure* — not as an independently
   invented "averaged loss." Everything about consistency, error decomposition, and the minibatch estimator
   used in a training loop is a consequence of this one substitution.
2. **§Ch.2 — What forces \(\ell\) to be a negative log-likelihood.** Within Axiom A, choosing \(\ell(\theta;z)
   =-\log p_\theta(z)\) is not one arbitrary loss among many: it is exactly the loss whose population risk
   equals (up to a \(\theta\)-independent additive constant) the forward Kullback–Leibler divergence
   \(\operatorname{KL}(q\Vert p_\theta)\). Every commonly used supervised loss — categorical cross-entropy,
   Gaussian MSE, and their regularized (MAP) variants — is derived as a special case of this one fact, obtained
   by specifying the family \(\{p_\theta\}\) (categorical, Gaussian) and the prior \(p(\theta)\) (Gaussian
   prior \(\Rightarrow\) \(L^2\)/weight-decay penalty).

Later parts of the atlas develop Axiom B (score-function/REINFORCE, Bellman fixed points, PPO/GRPO, DPO as an
Axiom-A objective derived from an Axiom-B control target) and the bridges of §0.2. Nothing in Chapters 1–2 is
valid evidence for, or against, any Axiom-B claim; the type boundary is load-bearing throughout.

**Oral examination prompts (Chapter 0).**
1. State Axiom A and Axiom B without reference to "supervised" or "reinforcement" as category names.
2. Give one system (not named in this text) whose training-time source law satisfies Axiom A but whose
   target-problem semantics satisfy Axiom B. Identify both source laws explicitly.
3. Explain, using only the location of \(\theta\) inside or outside the measure, why differentiating
   \(\mathcal R(\theta)\) is a Leibniz-rule exercise while differentiating \(J(\theta)\) is not.
4. Fill the eight-slot grammar for ordinary supervised classification by cross-entropy. Which slot is most
   commonly left implicit in practice, and what silently breaks when it is?

---

# Chapter 1 — Fixed-Source Statistical Learning: From Risk to Empirical Risk

**Roadmap coordinate.** Regime: Axiom A. This chapter answers the first question posed in §0.4: given that
\(\mathcal R(\theta)=\mathbb E_q[\ell(\theta;\cdot)]\) is defined against an inaccessible measure \(q\), what
is the canonical, forced (not invented) finite-sample substitute, and what does substituting it cost in terms
of provable guarantees?

## 1.1 Object: the population risk \(\mathcal R(\theta)\)

**Ontological type.** A functional \(\mathcal R:\Theta\to\mathbb R\) on the parameter space; equivalently, an
element of the dual-like pairing between the fixed measure \(q\) and the \(\Theta\)-indexed family of
functions \(\{\ell(\theta;\cdot)\}_{\theta\in\Theta}\).

**Obstruction.** What is ultimately of interest is performance on the population law \(q\) — future,
unobserved data — not performance on any dataset in hand. \(\mathcal R(\theta)\) is definitionally the correct
target; the obstruction that forces the rest of the chapter is that \(q\) is unknown.

**Assumptions.** \(\ell(\theta;\cdot)\) is \(\Sigma\)-measurable for each \(\theta\), and \(\ell(\theta;\cdot)
\in L^1(q)\) for each \(\theta\in\Theta\) (so the integral defining \(\mathcal R(\theta)\) is finite).

**Construction.**
\[
\mathcal R(\theta)=\int_{\mathcal Z}\ell(\theta;z)\,q(dz).
\]
This is *not* "a loss averaged over a dataset." A dataset has not yet entered the definition; \(\mathcal
R(\theta)\) is a Lebesgue integral against the true population measure.

**Step-by-step derivation.** There is no derivation at this stage — \(\mathcal R(\theta)\) is a primitive
definition, not derived from anything prior. What *is* derivable, and is derived in §1.4 below, is a
three-term decomposition of the gap between an achieved risk and the best achievable risk.

**Equivalent forms.** \(\mathcal R(\theta)=\mathbb E_{z\sim q}[\ell(\theta;z)]\) (expectation notation);
\(\mathcal R(\theta)=\int \ell(\theta;z)\,q(z)\,\mu(dz)\) when \(q\) has a density \(q(z)\) with respect to a
common base measure \(\mu\).

**Invariances.** \(\mathcal R\) is invariant under any measurable reparametrization of \(\mathcal Z\) that is
carried consistently through both \(q\) and \(\ell\) (i.e. under pushforward along a measurable bijection
\(\varphi\), replacing \(q\) by \(\varphi_*q\) and \(\ell(\theta;\cdot)\) by \(\ell(\theta;\varphi^{-1}(\cdot))\)
leaves \(\mathcal R(\theta)\) unchanged — this is the change-of-variables formula for Lebesgue integrals).

**Geometric / probabilistic / computational meaning.** Probabilistically, \(\mathcal R(\theta)\) is the
expected loss under repeated independent draws from the true data-generating process — the only quantity a
rational designer of the system actually cares about. Computationally, it is *not computable*: it requires
integrating against a measure no one possesses in closed form.

**Boundary of validity.** Requires \(\ell(\theta;\cdot)\in L^1(q)\); if the loss is heavy-tailed under \(q\)
(e.g. \(\ell\) grows super-linearly and \(q\) has matching tail mass), \(\mathcal R(\theta)\) may be
\(+\infty\), in which case the entire risk-minimization program is vacuous for that \(\theta\).

**Counterexample / failure signature.** A model family in which \(\ell(\theta;\cdot)\) is unbounded and \(q\)
places non-negligible mass arbitrarily far into the tail (e.g. Cauchy-distributed targets under a squared-error
loss) has \(\mathcal R(\theta)=+\infty\) for every \(\theta\); numerically this shows up as gradient estimates
whose variance does not stabilize as the sample size grows, however large the sample.

**Neighbors.** Empirical risk \(\widehat{\mathcal R}_n(\theta)\) (§1.2); Bayes risk \(\inf_{\theta\in
\Theta_{\text{all}}}\mathcal R(\theta)\) (the unconstrained infimum used in §1.4); the KL-divergence functional
of Chapter 2, which is a risk of the specific loss \(\ell=-\log p_\theta\).

**Executable consequence.** Because \(\mathcal R(\theta)\) cannot be evaluated, no training loop ever computes
it; every reported "loss" a practitioner sees is already the object of §1.2. Any diagnostic that treats a
training-set number as if it directly certified \(\mathcal R(\theta)\) is invalid without the argument of
§1.3–§1.4.

## 1.2 Object: the empirical measure \(\widehat q_n\) and empirical risk \(\widehat{\mathcal R}_n(\theta)\)

**Ontological type.** \(\widehat q_n\) is a **random probability measure** — a random element of the space
\(\mathcal P(\mathcal Z)\) of probability measures on \(\mathcal Z\), constructed from an i.i.d. sample.
\(\widehat{\mathcal R}_n(\theta)\) is a **random functional**: for each fixed \(\theta\) it is a real-valued
random variable; as \(\theta\) varies it is a stochastic process indexed by \(\Theta\).

**Obstruction.** \(q\) is unobservable; only a finite sample \(z_1,\dots,z_n\overset{\text{iid}}\sim q\) is
available. Any computable substitute for the integral defining \(\mathcal R(\theta)\) must be built from this
sample alone.

**Assumptions.** \(z_1,\dots,z_n\) are i.i.d. draws from \(q\) (or, more generally, exchangeable — see
Invariances below).

**Construction.** Define the empirical measure as the uniform mixture of point masses at the observed sample:
\[
\widehat q_n=\frac1n\sum_{i=1}^n\delta_{z_i},
\]
where \(\delta_{z_i}\) is the Dirac measure at \(z_i\): \(\delta_{z_i}(A)=\mathbf 1[z_i\in A]\) for
\(A\in\Sigma\).

**Step-by-step derivation** (that this is the correct substitute for \(q\) in the *integral*, not merely a
plausible-looking average). By definition of the Dirac measure, for any \(\Sigma\)-measurable, \(\mu\)-a.e.
finite \(f\),
\[
\int_{\mathcal Z} f(z)\,d\delta_{z_i}(z)=f(z_i)
\]
(the sifting/reproducing property of the point mass: the integral of \(f\) against a measure concentrated
entirely at \(z_i\) reads off \(f\) at that single point). By linearity of the integral over the finite convex
combination defining \(\widehat q_n\),
\[
\int f(z)\,d\widehat q_n(z)=\int f(z)\,d\!\left(\frac1n\sum_{i=1}^n\delta_{z_i}\right)\!(z)
=\frac1n\sum_{i=1}^n\int f(z)\,d\delta_{z_i}(z)
=\frac1n\sum_{i=1}^n f(z_i).
\]
Now set \(f(z)=\ell(\theta;z)\) for fixed \(\theta\):
\[
\widehat{\mathcal R}_n(\theta)\ :=\ \int_{\mathcal Z}\ell(\theta;z)\,d\widehat q_n(z)\ =\ \frac1n\sum_{i=1}^n
\ell(\theta;z_i).
\]
This is the entire content of "empirical risk minimization": it is **not** an independently invented notion of
"average the loss over the dataset." It is the single substitution \(q\mapsto\widehat q_n\) applied inside the
same integral that defines \(\mathcal R(\theta)\) in §1.1, and the familiar sample-average formula is a
theorem (the sifting property plus linearity), not a definition chosen for convenience.

A further, structurally important fact links this object back to Chapter 2: among *all* probability measures
\(\nu\) on \(\mathcal Z\) that are supported on the finite set \(\{z_1,\dots,z_n\}\) (assumed distinct), the
empirical measure \(\widehat q_n\) is exactly the nonparametric maximum-likelihood estimate of the sampling
law. Writing \(\nu(\{z_i\})=p_i\ge0\), \(\sum_i p_i=1\), the log-likelihood of the observed sample under
\(\nu\) is \(\sum_i\log p_i\); maximizing this subject to the simplex constraint by Lagrange multipliers,
\(\partial_{p_i}\bigl(\sum_j\log p_j-\lambda(\sum_j p_j-1)\bigr)=1/p_i-\lambda=0\), forces every \(p_i\) to
equal the same constant \(1/\lambda\), and the constraint \(\sum_i p_i=1\) fixes \(\lambda=n\), i.e.
\(p_i=1/n\) for all \(i\) — precisely \(\widehat q_n\). This is not needed to justify §1.2, but it previews the
structural identity of Chapter 2: empirical risk minimization over a *parametric* family under the NLL loss and
"use the empirical measure" over the *unconstrained* family of all measures are the same operation performed
at two different levels of the same lattice.

**Equivalent forms.** When \(\mathcal Z=\mathbb R\), \(\widehat q_n\) corresponds exactly to the empirical
cumulative distribution function \(\widehat F_n(t)=\frac1n\sum_i\mathbf 1[z_i\le t]\); \(\widehat q_n\) is the
Stieltjes measure of \(\widehat F_n\).

**Invariances.** \(\widehat q_n\), and hence \(\widehat{\mathcal R}_n(\theta)\), is invariant under any
permutation of the index set \(\{1,\dots,n\}\): it is a **symmetric function of the sample**. This is exactly
the property that i.i.d. sampling makes available and that any online/streaming or temporally correlated
sampling scheme can break.

**Geometric / probabilistic / computational meaning.** Geometrically, \(\widehat q_n\) is a specific point in
the (infinite-dimensional) simplex \(\mathcal P(\mathcal Z)\), namely the barycenter of \(n\) vertices at the
observed points. Probabilistically, the Glivenko–Cantelli theorem (classical, \([D8]\), for \(\mathcal
Z=\mathbb R\)) gives \(\sup_t|\widehat F_n(t)-F(t)|\to0\) almost surely — \(\widehat q_n\to q\) weakly, a.s.
Computationally, \(\widehat q_n\) is literally *the dataset as an object*: sampling uniformly from
\(\{z_1,\dots,z_n\}\) — what a dataloader with shuffling implements — is sampling from \(\widehat q_n\).

**Boundary of validity.** Requires i.i.d. (or at least exchangeable) sampling. Under distribution shift between
the population sampled at train time and the population evaluated at test time, \(\widehat q_n\) is a
consistent estimator of the *wrong* target measure; no amount of additional i.i.d. samples from the training
population corrects this.

**Counterexample / failure signature.** Temporally correlated data (e.g. consecutive frames of one video,
adjacent tokens of one document sampled as if independent draws) violates the i.i.d. assumption; the
Glivenko–Cantelli convergence rate no longer applies, and \(\widehat q_n\) can appear to have "converged" in
sample while its effective sample size is far smaller than \(n\) — a common source of over-confident
generalization estimates from correlated held-out splits.

**Neighbors.** The bootstrap resampling measure (resamples from \(\widehat q_n\) itself, one level up the same
construction); the population measure \(q\) (§1.1); the parametric MLE construction of Chapter 2, which is the
same maximum-likelihood idea restricted to a family \(\{p_\theta\}\) rather than left unconstrained over
\(\mathcal P(\mathcal Z)\).

**Executable consequence.** A dataloader is an implementation of sampling from \(\widehat q_n\) (or, with
minibatching, from its empirical sub-measures — §1.5). Any code path that samples non-uniformly (e.g. sampling
long sequences more often because they are iterated over more times per epoch) is silently instantiating a
different measure than \(\widehat q_n\), and every downstream risk estimate is with respect to that different
measure, not the one intended.

## 1.3 Consistency: the minimal logic, and its explicit limit

For **fixed** \(\theta\), if \(\ell(\theta;Z)\) is \(q\)-integrable, the strong law of large numbers applied to
the i.i.d. sequence \(\ell(\theta;z_1),\ell(\theta;z_2),\dots\) gives
\[
\widehat{\mathcal R}_n(\theta)\ \xrightarrow{\text{a.s.}}\ \mathcal R(\theta)\qquad (n\to\infty).
\]
This is exactly the statement "the empirical measure integrates any fixed integrable function correctly in
the limit" — a direct corollary of §1.2's construction plus the SLLN.

**The limit of this argument.** The SLLN above holds for *one fixed* \(\theta\). Training does not evaluate
\(\widehat{\mathcal R}_n\) at one fixed \(\theta\); it *minimizes* over \(\theta\), i.e. it evaluates
\(\widehat{\mathcal R}_n\) at the sample-dependent, data-selected point \(\widehat\theta_n=\arg\min_\theta
\widehat{\mathcal R}_n(\theta)\). Pointwise convergence at every fixed \(\theta\) does **not** imply
\(\widehat{\mathcal R}_n(\widehat\theta_n)\to\mathcal R(\widehat\theta_n)\), because \(\widehat\theta_n\) moves
with \(n\) and can adversarially track wherever \(\widehat{\mathcal R}_n\) happens to be anomalously small.
What is required instead is **uniform** convergence over \(\Theta\):
\[
\sup_{\theta\in\Theta}\bigl|\widehat{\mathcal R}_n(\theta)-\mathcal R(\theta)\bigr|\ \xrightarrow{\text{a.s. or in prob.}}\ 0.
\]
For \(\mathcal Z=\mathbb R\) and \(\ell\) an indicator/threshold family this is again classical
Glivenko–Cantelli; for a general hypothesis class the standard sufficient conditions are finite VC dimension or
finite Rademacher complexity of \(\{\ell(\theta;\cdot):\theta\in\Theta\}\) \([D7]\), which bound
\(\sup_\theta|\widehat{\mathcal R}_n(\theta)-\mathcal R(\theta)|\) via a complexity term that shrinks with
\(n\). If such a bound holds and the minimizer of \(\mathcal R\) over \(\Theta\) is well-separated (e.g.
unique and the risk surface has a curvature lower bound near it), then the empirical minimizer converges to a
population-risk minimizer.

**Epistemic honesty, preserved explicitly from the source.** \([E,\text{ open}]\) For deep, overparametrized
networks, uniform-convergence bounds of the classical VC/Rademacher type are typically vacuous (the complexity
term dominates any plausible \(n\)), and generalization is empirically observed even where these classical
bounds give no guarantee. It is **not established** that a simple uniform-convergence theorem explains
generalization in this regime; treating "training loss went down and a uniform-convergence corollary exists in
the literature" as sufficient evidence that \(\mathcal R(\widehat\theta)\) is controlled is an inadmissible
inferential leap. This boundary must be stated every time consistency is invoked as a justification for a
deep-learning training run.

## 1.4 The three-term error decomposition

This is not an independent object but an **identity** — a diagnostic decomposition of the total suboptimality
of an achieved parameter \(\widehat\theta\) into three differences with different obstructions. Fix a
restricted family \(\Theta\subseteq\Theta_{\text{all}}\) (e.g. a specific network architecture inside the
class of all measurable functions), an empirical-risk minimizer \(\widehat\theta_{\mathrm{ERM}}
\in\arg\min_{\theta\in\Theta}\widehat{\mathcal R}_n(\theta)\), and the actually-achieved output
\(\widehat\theta\) (which may differ from \(\widehat\theta_{\mathrm{ERM}}\) due to early stopping,
nonconvexity, or a non-exhaustive optimizer).

**Step-by-step derivation.** Insert and subtract the two intermediate quantities \(\inf_{\theta\in\Theta}
\mathcal R(\theta)\) and \(\mathcal R(\widehat\theta_{\mathrm{ERM}})\) into the target gap; this is a pure
telescoping identity, valid with no assumptions beyond the quantities being finite:
\[
\begin{aligned}
\mathcal R(\widehat\theta)-\inf_{\theta\in\Theta_{\mathrm{all}}}\mathcal R(\theta)
&=\Bigl[\mathcal R(\widehat\theta)-\mathcal R(\widehat\theta_{\mathrm{ERM}})\Bigr]
+\Bigl[\mathcal R(\widehat\theta_{\mathrm{ERM}})-\inf_{\theta\in\Theta}\mathcal R(\theta)\Bigr]
+\Bigl[\inf_{\theta\in\Theta}\mathcal R(\theta)-\inf_{\theta\in\Theta_{\mathrm{all}}}\mathcal R(\theta)\Bigr]\\[2mm]
&=\underbrace{\Bigl[\inf_{\theta\in\Theta}\mathcal R(\theta)-\inf_{\theta\in\Theta_{\mathrm{all}}}\mathcal R(\theta)\Bigr]}_{\text{approximation error}}
+\underbrace{\Bigl[\mathcal R(\widehat\theta_{\mathrm{ERM}})-\inf_{\theta\in\Theta}\mathcal R(\theta)\Bigr]}_{\text{estimation error}}
+\underbrace{\Bigl[\mathcal R(\widehat\theta)-\mathcal R(\widehat\theta_{\mathrm{ERM}})\Bigr]}_{\text{optimization error}}.
\end{aligned}
\]
The first two brackets — approximation error and estimation error — are \(\ge0\) by definition of infimum
(\(\widehat\theta_{\mathrm{ERM}}\in\Theta\subseteq\Theta_{\mathrm{all}}\)). The third bracket (optimization
error) is **not** sign-definite: \(\widehat\theta_{\mathrm{ERM}}\) minimizes the *empirical* risk
\(\widehat{\mathcal R}_n\), not \(\mathcal R\), so a non-exhaustive optimizer — early stopping, nonconvexity —
can return a \(\widehat\theta\) with \(\mathcal R(\widehat\theta)<\mathcal R(\widehat\theta_{\mathrm{ERM}})\)
(implicit regularization: worse on the empirical objective, better on the population risk), making this bracket
negative. This is exactly the failure signature flagged below. The telescoping *identity* itself holds
regardless (the sum is unchanged — it is a rearrangement of the same terms with cancellation); only the
three-nonnegative-terms reading is what fails.

**Interpretation of the three obstructions.** *Approximation error*: the chosen family \(\Theta\) (e.g. a fixed
architecture) may not contain a good approximation to the population-optimal predictor over all measurable
functions — an obstruction of model capacity, unrelated to data or optimization. *Estimation error*: even
within \(\Theta\), the exact population-risk minimizer is unknown; only a finite-sample proxy is minimized —
this is precisely the §1.2–§1.3 obstruction. *Optimization error*: even the empirical-risk minimizer over
\(\Theta\) may not be reached exactly — nonconvex landscapes, finite iteration budgets, and stochastic
gradients leave a residual gap between what was run and \(\widehat\theta_{\mathrm{ERM}}\).

**Boundary of validity / failure signature.** \([C]\) In practice \(\widehat\theta\) is frequently obtained
with deliberate early stopping *before* reaching \(\widehat\theta_{\mathrm{ERM}}\), because the exact ERM
solution on a highly expressive family can itself have poor population risk (interpolating noise). In that
regime the "optimization error" term as defined above is not a pure nuisance to be driven to zero — it
silently carries an implicit-regularization effect that improves \(\mathcal R(\widehat\theta)\) relative to
\(\mathcal R(\widehat\theta_{\mathrm{ERM}})\), i.e. the third bracket can behave as if it were negative relative
to naive expectations if \(\widehat\theta_{\mathrm{ERM}}\) itself is redefined to be the *unregularized* full
minimizer. The decomposition is only as diagnostically clean as the definition of \(\widehat\theta_{\mathrm{ERM}}\)
used; conflating "did not finish optimizing" with "benefited from early stopping" and calling both "optimization
error" is a common debugging error this identity is meant to prevent, provided the three terms are not
collapsed back into one word ("the model isn't good").

**Neighbors.** The bias–variance decomposition of squared-error risk (a special case restricted to the squared
loss and to point-estimation, not covered in this chapter); PAC-learning sample-complexity bounds (control the
estimation-error term directly).

**Executable consequence.** A training run reporting only a single "loss went down" number cannot distinguish
these three obstructions. A minimal experimental protocol that does distinguish them: (i) increase model
capacity with data and compute fixed — isolates approximation error; (ii) increase \(n\) with architecture and
optimizer fixed and run to the same optimization budget — isolates estimation error; (iii) increase optimizer
budget/change optimizer with architecture and data fixed — isolates optimization error.

## 1.5 The minibatch estimator and its unbiasedness

**Ontological type.** A random functional \(\widehat{\mathcal R}_B(\theta)\) built from a random subset
\(B\subseteq\{1,\dots,n\}\), \(|B|=m\), of the sample indices — a second level of the same measure-substitution
construction as §1.2, now sampling from \(\widehat q_n\) rather than from \(q\).

**Obstruction.** For large \(n\), computing \(\widehat{\mathcal R}_n(\theta)\) or its gradient over the full
sample at every optimizer step is computationally prohibitive; an unbiased, cheaper proxy is required at each
step.

**Assumptions.** \(B\) is drawn as a uniformly random size-\(m\) subset of \(\{1,\dots,n\}\) without replacement
(the with-replacement case is identical by the same symmetry argument, since each draw is then itself uniform
over the sample).

**Construction.**
\[
\widehat{\mathcal R}_B(\theta)=\frac1m\sum_{i\in B}\ell(\theta;z_i).
\]

**Step-by-step derivation of gradient unbiasedness.** By linearity of expectation over the (random) index set
\(B\),
\[
\mathbb E_B\!\left[\widehat{\mathcal R}_B(\theta)\right]
=\mathbb E_B\!\left[\frac1m\sum_{i\in B}\ell(\theta;z_i)\right]
=\frac1m\sum_{i=1}^n\Pr[i\in B]\,\ell(\theta;z_i).
\]
For a uniformly random size-\(m\) subset of \(n\) indices, every fixed index \(i\) is included with the same
marginal probability by symmetry (each of the \(n\) indices plays an interchangeable role in the uniform
distribution over size-\(m\) subsets), and this common probability must equal \(m/n\) because the expected
number of included indices, \(\sum_i\Pr[i\in B]=n\cdot\Pr[1\in B]\), must equal \(|B|=m\) exactly. Hence
\(\Pr[i\in B]=m/n\) for every \(i\), and
\[
\mathbb E_B\!\left[\widehat{\mathcal R}_B(\theta)\right]
=\frac1m\sum_{i=1}^n\frac mn\,\ell(\theta;z_i)
=\frac1n\sum_{i=1}^n\ell(\theta;z_i)
=\widehat{\mathcal R}_n(\theta).
\]
Since expectation commutes with the (finite-dimensional, linear) gradient operator under the same dominated-
convergence conditions as §0.2's Leibniz rule,
\[
\mathbb E_B\!\left[\nabla_\theta\widehat{\mathcal R}_B(\theta)\right]=\nabla_\theta\,\mathbb E_B\!\left[\widehat{\mathcal R}_B(\theta)\right]=\nabla_\theta\widehat{\mathcal R}_n(\theta).
\]
This is the exact justification for calling a minibatch gradient "an unbiased estimate of the full empirical
gradient" — it is a second, nested instance of the same measure-substitution logic that produced
\(\widehat{\mathcal R}_n\) from \(\mathcal R\) in §1.2, one level down.

**Equivalent forms.** With-replacement sampling of \(m\) indices i.i.d. from \(\{1,\dots,n\}\) gives the same
unbiasedness by an identical (simpler) argument, since each draw is separately uniform.

**Invariances.** \(\widehat{\mathcal R}_B(\theta)\), like \(\widehat{\mathcal R}_n(\theta)\), is invariant under
permutation of the indices *within* \(B\); it is **not** invariant under a non-uniform sampling distribution
over indices — that produces a biased estimator of \(\widehat{\mathcal R}_n(\theta)\) unless explicitly
reweighted (importance-weighted minibatching).

**Geometric / probabilistic / computational meaning.** \(\widehat{\mathcal R}_B(\theta)\) has strictly positive
variance around \(\widehat{\mathcal R}_n(\theta)\) for \(m<n\) — this variance is the source of "SGD noise,"
which is not an implementation artifact but a quantitative consequence of subsampling a finite measure.

**Boundary of validity.** The unbiasedness argument requires the batch-sampling distribution over indices to be
exactly uniform (or otherwise correctly reweighted) and requires the batch to be resampled independently of
\(\theta_t\) at each step (or at least independent enough that the interchange of \(\mathbb E_B\) and
\(\nabla_\theta\) remains valid); a fixed non-random curriculum ordering violates this and voids the
unbiasedness claim.

**Counterexample / failure signature.** Sequence-length-dependent batch composition (e.g. bucketing that makes
longer sequences appear disproportionately in early or late batches) is non-uniform sampling and biases
\(\widehat{\mathcal R}_B\) relative to \(\widehat{\mathcal R}_n\); the failure signature is a training loss
curve that behaves inconsistently under different bucket orderings even at fixed data and architecture.

**Neighbors.** Importance-weighted minibatching; the score-function estimator of Axiom B (§0.2), which is the
analogous unbiased-estimator construction one level up, now for a measure that itself depends on \(\theta\).

**Executable consequence — the reduction-axis failure mode.** A per-token loss tensor before reduction has
shape
```text
loss shape before reduction: [batch, time]
```
and the *choice of reduction* silently redefines which measure is being estimated:

- averaging over all valid (non-padding) tokens estimates **per-token** NLL — the risk of the loss
  \(\ell(\theta;\text{token})\) under the empirical measure over *tokens*;
- summing over the sequence axis first, then averaging over the batch axis, estimates a **different** risk in
  which longer sequences receive proportionally larger weight — the empirical measure is effectively over
  *sequences*, not tokens, with each sequence's contribution scaled by its length;
- ignoring the padding mask in either reduction estimates the risk of yet a **third** measure — one that
  includes padding positions as if they were real tokens drawn from \(q\), which they are not.

These are not equivalent up to a constant; they are estimators of three different population risk functionals,
and the "reduction axis" line in code is exactly the algebraic operation of §1.2 (integration against an
empirical measure) — the axis and the weighting jointly determine which measure that is.

**Oral examination prompts (Chapter 1).**
1. Reconstruct, from the Dirac sifting property alone, why \(\widehat{\mathcal R}_n(\theta)=\frac1n\sum_i
   \ell(\theta;z_i)\) is a theorem rather than a definition.
2. State precisely why pointwise a.s. convergence of \(\widehat{\mathcal R}_n(\theta)\) to \(\mathcal
   R(\theta)\) for each fixed \(\theta\) is insufficient to certify the risk of a data-dependent minimizer.
3. Derive \(\mathbb E_B[\widehat{\mathcal R}_B(\theta)]=\widehat{\mathcal R}_n(\theta)\) from the marginal
   inclusion probability of a uniform random subset, without citing the result from memory.
4. Given a per-token loss tensor of shape `[batch, time]` and a padding mask, write the three distinct
   reductions above as three distinct empirical measures, explicitly.

---

# Chapter 2 — KL, MLE, and the Origin of Common Losses

**Roadmap coordinate.** Regime: Axiom A, specialized to \(\ell(\theta;z)=-\log p_\theta(z)\). This chapter
answers the second question of §0.4: within fixed-source learning, what forces the negative-log-likelihood
family of losses, and what do categorical cross-entropy, Gaussian MSE, and MAP/weight-decay reduce to once the
model family and the prior are fixed.

## 2.1 Object: the Kullback–Leibler divergence \(\operatorname{KL}(q\Vert p)\)

**Ontological type.** A functional on **ordered pairs** of probability measures on a common measurable space;
not a metric (it is not symmetric and does not satisfy a triangle inequality in general).

**Obstruction.** A principled scalar comparison between the true source law \(q\) and a candidate model law
\(p\) is needed in order to turn "fit a model to data" into an optimization problem over \(\Theta\); the
comparison must be well-defined against measures, not merely against densities in one fixed coordinate system.

**Assumptions.** \(q\ll p\) (absolute continuity: every \(p\)-null set is \(q\)-null), so that the
Radon–Nikodym derivative \(dq/dp\) exists as an element of \(L^1(q)\).

**Construction.**
\[
\operatorname{KL}(q\Vert p)=\int\log\frac{dq}{dp}\,dq.
\]

**Step-by-step derivation — density form.** If \(q,p\) both admit densities with respect to a common
dominating measure \(\mu\) (guaranteed to exist, e.g. \(\mu=q+p\)), write \(q(dz)=q(z)\mu(dz)\),
\(p(dz)=p(z)\mu(dz)\). Then \(dq/dp=q(z)/p(z)\) \(\mu\)-a.e. on \(\{p(z)>0\}\), and substituting into the
construction,
\[
\operatorname{KL}(q\Vert p)=\int q(z)\log\frac{q(z)}{p(z)}\,d\mu(z).
\]
If there is a set of positive \(q\)-measure on which \(q(z)>0\) but \(p(z)=0\), then \(q\not\ll p\), the
integrand is \(+\infty\) on a set of positive \(q\)-measure, and by convention \(\operatorname{KL}(q\Vert
p)=+\infty\). **The support condition is not a technical footnote; it is the boundary of validity of the whole
construction.**

**Step-by-step derivation — non-negativity (Gibbs' inequality).** Let \(Z\sim q\) and, on \(\{q(Z)>0\}\)
(where the ratio is defined \(q\)-a.e.), set \(X=p(Z)/q(Z)\). Since \(\log\) is concave, Jensen's inequality
gives
\[
\mathbb E_q[\log X]\ \le\ \log\mathbb E_q[X].
\]
Compute the right-hand expectation directly:
\[
\mathbb E_q[X]=\int_{\{q>0\}}\frac{p(z)}{q(z)}\,q(z)\,d\mu(z)=\int_{\{q>0\}}p(z)\,d\mu(z)=p(\{q>0\})\ \le\ 1,
\]
the last inequality because \(p\) is a probability measure over the whole space, so its mass on any
measurable subset is at most \(1\). Hence \(\log\mathbb E_q[X]\le\log1=0\), and combining,
\[
\mathbb E_q\!\left[\log\frac{p(Z)}{q(Z)}\right]=\mathbb E_q[\log X]\le0
\quad\Longrightarrow\quad
\operatorname{KL}(q\Vert p)=-\mathbb E_q\!\left[\log\frac{p(Z)}{q(Z)}\right]\ge0.
\]
**Equality condition**, obtained by tracking both inequalities used: Jensen's inequality is an equality (for
strictly concave \(\log\)) iff \(X=p(Z)/q(Z)\) is \(q\)-a.e. constant, say \(X\equiv c\) on \(\{q>0\}\); the
second inequality \(p(\{q>0\})\le1\) is an equality iff \(p\) places no mass outside \(\{q>0\}\). Under
\(X\equiv c\), \(p(z)=c\,q(z)\) \(\mu\)-a.e. on \(\{q>0\}\), so \(p(\{q>0\})=c\int_{\{q>0\}}q\,d\mu=c\cdot1=c\);
forcing this to equal \(1\) gives \(c=1\), i.e. \(p=q\) \(\mu\)-a.e. on \(\{q>0\}\), together with \(p\) having
no mass off \(\{q>0\}\) — i.e. \(p=q\) \(\mu\)-a.e. everywhere. So \(\operatorname{KL}(q\Vert p)=0\) iff
\(p=q\) as measures. This is the standard proof that KL is a legitimate, if asymmetric, discrepancy: it is
strictly positive except at exact equality.

**Equivalent forms.** \(\operatorname{KL}(q\Vert p)=\mathbb E_q[\log q(Z)]-\mathbb E_q[\log p(Z)]\) (used
directly in §2.2); \(\operatorname{KL}(q\Vert p)=-H(q)-\mathbb E_q[\log p(Z)]\) where \(H(q)=-\mathbb
E_q[\log q(Z)]\) is the (differential or discrete) entropy of \(q\).

**Invariances.** \(\operatorname{KL}\) is invariant under any measurable bijection \(\varphi\) applied
simultaneously to both arguments: \(\operatorname{KL}(\varphi_*q\,\Vert\,\varphi_*p)=\operatorname{KL}(q\Vert
p)\). This follows because the Radon–Nikodym derivative is invariant under a simultaneous change of variables
(\(d(\varphi_*q)/d(\varphi_*p)\) evaluated at \(\varphi(z)\) equals \(dq/dp\) evaluated at \(z\), by the
defining property of pushforward measures and the change-of-variables formula), so the integrand of the
construction is unchanged and only the integration variable is relabeled.

**Geometric / probabilistic / computational meaning.** Information-theoretically, \(\operatorname{KL}(q\Vert
p)\) is the expected number of extra nats needed to encode samples from \(q\) using a code optimal for \(p\)
instead of \(q\); equivalently, the expected log-likelihood ratio in favor of \(q\) over \(p\), under \(q\)
itself. It is **not** a metric: it is asymmetric (\(\operatorname{KL}(q\Vert p)\ne\operatorname{KL}(p\Vert q)\)
in general — verified already by the construction placing \(q\) both as the integration measure and as the
numerator density, an inherently asymmetric role) and it does not in general satisfy a triangle inequality.

**Boundary of validity.** Requires \(q\ll p\); undefined (by convention, \(+\infty\)) otherwise.

**Counterexample / failure signature.** \(q=\mathrm{Uniform}(0,1)\), \(p=\mathrm{Uniform}(2,3)\): every point in
\(q\)'s support has \(p\)-density \(0\), so \(q\not\ll p\) and \(\operatorname{KL}(q\Vert p)=+\infty\). In a
training loop, this is the population-level idealization of the failure mode "the model assigns zero density
to an observed data point," which under §2.4's categorical NLL shows up numerically as an unbounded loss
spike.

**Neighbors.** The reverse divergence \(\operatorname{KL}(p\Vert q)\) (§2.3); the Jensen–Shannon divergence and
the general family of \(f\)-divergences, of which KL is the case \(f(t)=t\log t\) (mentioned as a
classification anchor, not derived here); the cross-entropy \(H(r,p)\) of §2.4, which differs from
\(\operatorname{KL}(r\Vert p)\) by exactly the \(\theta\)-independent constant \(H(r)\).

**Executable consequence.** Any model family that structurally cannot place density on part of \(q\)'s support
(e.g. a tokenizer vocabulary missing a symbol that occurs in the data) drives the forward-KL objective, and
hence the NLL loss of §2.4, toward \(+\infty\) on those examples — a diagnosable, specific failure mode distinct
from "the model needs more capacity."

## 2.2 Theorem: MLE is forward-KL projection

**Statement.** For a family \(\{p_\theta\}_{\theta\in\Theta}\) and true source law \(q\), whenever the terms
below are finite,
\[
\arg\min_{\theta\in\Theta}\operatorname{KL}(q\Vert p_\theta)=\arg\min_{\theta\in\Theta}\ \mathbb E_q\bigl[-\log p_\theta(Z)\bigr].
\]

**Step-by-step derivation.** Starting from the density form of §2.1 and using the "equivalent forms" split of
the logarithm of a ratio into a difference of logarithms,
\[
\begin{aligned}
\operatorname{KL}(q\Vert p_\theta)
&=\int q(z)\log\frac{q(z)}{p_\theta(z)}\,dz
=\int q(z)\log q(z)\,dz-\int q(z)\log p_\theta(z)\,dz\\
&=\underbrace{\int q(z)\log q(z)\,dz}_{=-H(q),\ \text{independent of }\theta}
\ +\ \underbrace{\mathbb E_q\bigl[-\log p_\theta(Z)\bigr]}_{\text{depends on }\theta}.
\end{aligned}
\]
The first term does not involve \(\theta\) at all — it is a property of \(q\) alone. Therefore, as a function
of \(\theta\), \(\operatorname{KL}(q\Vert p_\theta)\) and \(\mathbb E_q[-\log p_\theta(Z)]\) differ by an
additive constant, and an additive constant does not affect the location of a minimizer. This proves the
theorem.

**Passage to the empirical version.** \(\mathbb E_q[-\log p_\theta(Z)]\) is itself a population risk
\(\mathcal R(\theta)\) in the sense of §1.1, with the specific loss \(\ell(\theta;z)=-\log p_\theta(z)\).
Applying the §1.2 substitution \(q\mapsto\widehat q_n\) verbatim,
\[
\widehat{\mathcal R}_n(\theta)=\frac1n\sum_{i=1}^n\bigl(-\log p_\theta(z_i)\bigr)
=-\frac1n\sum_{i=1}^n\log p_\theta(z_i),
\]
and since the logarithm is strictly increasing,
\[
\arg\min_\theta\widehat{\mathcal R}_n(\theta)
=\arg\min_\theta\left(-\frac1n\sum_i\log p_\theta(z_i)\right)
=\arg\max_\theta\sum_i\log p_\theta(z_i)
=\arg\max_\theta\prod_{i=1}^n p_\theta(z_i)=\widehat\theta_{\mathrm{MLE}}.
\]
This is the exact sense in which "maximum likelihood estimation" is not a separately motivated principle: it
is the Chapter 1 empirical-risk-minimization machinery applied to the specific loss forced by the forward-KL
theorem above. \(-\frac1n\sum_i\log p_\theta(z_i)\) is the negative log-likelihood (NLL); all of §2.4–§2.6
consists of specifying \(\{p_\theta\}\) and reading off what this quantity becomes.

**Equivalent forms.** \(\arg\max_\theta\prod_i p_\theta(z_i)=\arg\max_\theta\sum_i\log p_\theta(z_i)=
\arg\min_\theta\bigl(-\frac1n\sum_i\log p_\theta(z_i)\bigr)\) — three notationally different but identical
optimization problems, related by monotonicity of \(\log\) and by an overall sign/scale that does not move the
argmin.

**Neighbors.** The nonparametric MLE identity closing §1.2 (\(\widehat q_n\) as the MLE over the unconstrained
family \(\mathcal P(\mathcal Z)\)) is the same theorem with \(\Theta\) replaced by all of \(\mathcal
P(\mathcal Z)\) and \(p_\theta\) replaced by an unconstrained density — restricting \(\Theta\) to a parametric
family is exactly what converts "the empirical measure is the MLE" into "there exists an MLE-optimal
\(\widehat\theta\) inside a smaller family."

**Executable consequence.** Any training objective written as "minimize average negative log-probability of the
data" is, by this theorem, minimizing a Monte Carlo estimate of \(\operatorname{KL}(q\Vert p_\theta)\) up to a
\(\theta\)-independent constant — so any diagnostic framed in terms of divergence-reduction (mode coverage,
calibration, tail behavior) is a legitimate reading of the training loss, not an analogy.

## 2.3 Empirical regularity: forward-KL "mass-covering," reverse-KL "mode-seeking"

**Claim type.** \([E]\), explicitly *not* a theorem. The source text is precise on this point and that
precision is preserved here: this is a conditional intuition valid in typical restricted-model-family examples,
not an unconditional law.

**Statement of the heuristic.** If \(q(z)>0\) while \(p_\theta(z)\to0\), the summand \(q(z)\log(q(z)/p_\theta(z))\)
in \(\operatorname{KL}(q\Vert p_\theta)\) diverges, so forward KL heavily penalizes a model that places
negligible density where \(q\) has support — an incentive to "cover" all of \(q\)'s mass. By contrast, the
reverse divergence
\[
\operatorname{KL}(p_\theta\Vert q)=\mathbb E_{p_\theta}\bigl[\log p_\theta(Z)-\log q(Z)\bigr]
\]
integrates only over the region where the *model* places mass; if two modes of \(q\) are separated by a
low-density valley, concentrating \(p_\theta\) entirely on one mode can achieve small reverse KL more cheaply
than spreading mass to cover both — an incentive toward mode-seeking, single-mode solutions.

**Canonical illustration (not a proof).** \([E,\text{illustrative}]\) Let \(q\) be a two-component mixture of
well-separated univariate Gaussians and let \(\{p_\theta\}\) be the family of single Gaussians. The forward-KL
projection \(\arg\min_\theta\operatorname{KL}(q\Vert p_\theta)\) is (by the moment-matching property of the
exponential family under forward-KL projection restricted to a Gaussian family) the Gaussian with \(q\)'s exact
mean and variance — a wide Gaussian straddling both modes and placing substantial density in the low-density
valley between them, where \(q\) itself has almost none. A reverse-KL projection instead can settle into either
single mode with small local variance, since it never has to answer for regions of high \(q\)-density it
simply abandons. This example is standard and illustrative; it does not establish the heuristic for a general
model family, optimization procedure, or parametrization.

**Boundary of validity / precise caveat.** The actual outcome depends on the model family, the support
structure, the parametrization, the optimizer's trajectory (both divergences typically define non-convex
objectives in \(\theta\) once \(p_\theta\) is not in the same exponential family whose sufficient statistics
match \(q\)'s), the shape of the modes, and whether the divergence is even finite along the optimization path
(§2.1's support condition). The correct statement is therefore qualified exactly as in the source: forward and
reverse KL exhibit mass-covering/mode-seeking *tendencies* in typical restricted-family examples, not as a
theorem holding for arbitrary \(q,\{p_\theta\}\).

**Neighbors.** \(f\)-divergences interpolating between the two (e.g. \(\alpha\)-divergences); the choice
appears again in variational inference (ELBO uses reverse KL) and in certain GAN objectives (which use other
\(f\)-divergences or integral probability metrics entirely) — noted as classification anchors only.

## 2.4 Object: categorical NLL and cross-entropy

**Ontological type.** A loss functional \(\ell(\theta;\cdot)\) specialized to the case \(Y\in\{1,\dots,K\}\), a
finite categorical label space; equivalently, the softmax map composed with the general NLL loss of §2.2.

**Obstruction.** A parametrization of a categorical conditional distribution \(p_\theta(Y\mid x)\) is needed
that (i) is guaranteed to output a valid point of the probability simplex \(\Delta^{K-1}\) for arbitrary
unconstrained real-valued network outputs, and (ii) yields a loss whose gradient with respect to those
unconstrained outputs is simple enough to backpropagate efficiently.

**Assumptions.** Network outputs (logits) \(a\in\mathbb R^K\); the model distribution is defined by the softmax
map.

**Construction.**
\[
p_\theta(Y=k\mid x)=\frac{e^{a_k}}{\sum_{j=1}^K e^{a_j}},\qquad k=1,\dots,K.
\]
This is manifestly a point of \(\Delta^{K-1}\): each coordinate is positive and the coordinates sum to \(1\) by
construction.

**Step-by-step derivation — the NLL for a hard label.** Given the observed label \(y\), by §2.2 the loss is
\(-\log p_\theta(y\mid x)\):
\[
-\log p_\theta(y\mid x)=-\log\frac{e^{a_y}}{\sum_j e^{a_j}}=-a_y+\log\sum_{j=1}^K e^{a_j}=:L(a).
\]
In one-hot notation \(e_y\in\{0,1\}^K\) (the standard basis vector at index \(y\)), and writing \(p=(p_1,
\dots,p_K)\) for the softmax output,
\[
-\sum_k(e_y)_k\log p_k=-\log p_y,
\]
recovering the same quantity, so the hard-label NLL is a special case of the general **cross-entropy** with a
one-hot target.

**Step-by-step derivation — general soft targets and the entropy/KL decomposition.** For an arbitrary target
distribution \(r\in\Delta^{K-1}\) (not necessarily one-hot — e.g. label smoothing, distillation targets),
define
\[
H(r,p)=-\sum_k r_k\log p_k.
\]
Then, adding and subtracting \(\sum_k r_k\log r_k\),
\[
H(r,p)=-\sum_k r_k\log r_k+\sum_k r_k\log r_k-\sum_k r_k\log p_k
=\underbrace{\left(-\sum_k r_k\log r_k\right)}_{=H(r)}+\underbrace{\sum_k r_k\log\frac{r_k}{p_k}}_{=\operatorname{KL}(r\Vert p)},
\]
so
\[
H(r,p)=H(r)+\operatorname{KL}(r\Vert p).
\]
For fixed \(r\), \(H(r)\) does not depend on \(\theta\) (it depends only on the target distribution), so
minimizing cross-entropy over \(\theta\) is exactly minimizing \(\operatorname{KL}(r\Vert p_\theta)\) — this is
the same additive-constant argument as §2.2, now with \(r\) in the role of \(q\).

**Step-by-step derivation — the logit gradient.** Differentiate \(L(a)=-a_y+\log\sum_j e^{a_j}\) with respect
to a single coordinate \(a_k\). The first term contributes \(-\partial_{a_k}a_y=-\mathbf1[k=y]\). For the
second term, by the chain rule for \(\log(\cdot)\) and the fact that only the \(j=k\) summand of \(\sum_j
e^{a_j}\) depends on \(a_k\),
\[
\frac{\partial}{\partial a_k}\log\sum_j e^{a_j}=\frac{1}{\sum_j e^{a_j}}\cdot\frac{\partial}{\partial a_k}
\sum_j e^{a_j}=\frac{e^{a_k}}{\sum_j e^{a_j}}=p_k.
\]
Summing the two contributions,
\[
\frac{\partial L}{\partial a_k}=p_k-\mathbf1[k=y],
\]
so in vector form,
\[
\nabla_a L=p-e_y.
\]

**Equivalent forms.** \(H(r,p)=H(r)+\operatorname{KL}(r\Vert p)\); \(H(e_y,p)=-\log p_y\); the gradient form
\(\nabla_a L=p-e_y\) generalizes verbatim to soft targets, \(\nabla_a H(r,\cdot)=p-r\) (same derivation with
\(e_y\) replaced by \(r\), since the derivation above used only linearity in the target vector's coefficients).

**Invariances.** The softmax map is invariant under a common additive shift of all logits: for any constant
\(c\in\mathbb R\),
\[
\operatorname{softmax}(a+c\mathbf 1)_k=\frac{e^{a_k+c}}{\sum_j e^{a_j+c}}=\frac{e^c\,e^{a_k}}{e^c\sum_j e^{a_j}}
=\frac{e^{a_k}}{\sum_j e^{a_j}}=\operatorname{softmax}(a)_k.
\]
Consequently \(p_\theta(\cdot\mid x)\) and hence \(L(a)\)'s *minimizing set* depend on logits only up to this
one-dimensional translation invariance — logits are identifiable only up to an additive constant. This is
also the exact justification for the numerically stable "log-sum-exp trick": since \(L(a)\) is invariant under
\(a\mapsto a-\max_j a_j\mathbf1\), one may always subtract \(\max_j a_j\) before exponentiating without
changing the loss, preventing overflow.

**Geometric / probabilistic / computational meaning.** Geometrically, softmax maps \(\mathbb R^K\) onto the
open simplex \(\Delta^{K-1}\); the gradient \(p-e_y\) (or \(p-r\)) is the displacement, in \(\mathbb R^K\), from
the target point on the simplex to the model's current point — a clean, directly interpretable credit signal
that is the entire content of "softmax-cross-entropy backprop is simple."

**Boundary of validity.** Requires \(y\in\{1,\dots,K\}\) a valid index (or \(r\) a valid point of
\(\Delta^{K-1}\)); requires \(a\) finite (softmax is defined for all finite \(a\), but extreme logit
magnitudes cause floating-point overflow before the shift-invariance trick is applied).

**Counterexample / failure signature.** If the true label distribution places mass on an outcome the model
architecture cannot represent (e.g. a vocabulary index outside the modeled range), the corresponding
\(p_\theta\) is either undefined or forced toward \(0\), and \(-\log p_\theta(y\mid x)\to\infty\) — the
population-level §2.1 counterexample instantiated at finite sample size as an unbounded per-example loss
spike, diagnosable in logs as a small number of extreme per-token loss values rather than a uniformly elevated
loss.

**Neighbors.** Focal loss and other reweightings of the same cross-entropy family; hinge loss (a non-probabilistic
margin-based scoring rule, not derived from a likelihood); the Brier score and other proper scoring rules in
general (cross-entropy is itself the proper scoring rule associated to the log score) — noted as classification
anchors, not derived here.

**Executable consequence.** \(\nabla_aL=p-e_y\) is exactly the backward-pass computation implemented by any
softmax-cross-entropy kernel; the shift-invariance derivation above is exactly why implementations subtract
\(\max_j a_j\) before exponentiating, and this subtraction provably changes no gradient or loss value.

## 2.5 Object: Gaussian NLL and mean squared error

**Ontological type.** A loss functional obtained by specializing §2.2's NLL to a Gaussian conditional family;
the regression analogue of §2.4.

**Obstruction.** A parametrization of a continuous conditional distribution \(p_\theta(y\mid x)\) is needed for
real-valued targets; the Gaussian is the natural first choice because, among all continuous distributions on
\(\mathbb R^d\) with a specified mean and covariance, it is the maximum-entropy distribution \([D9]\) —
i.e. it is the least additional assumption one can encode beyond fixing the first two moments.

**Assumptions.** \(Y\mid x\sim\mathcal N(\mu_\theta(x),\sigma^2 I)\) with \(\sigma^2\) fixed (not learned) and
common across output dimensions.

**Construction.**
\[
p_\theta(y\mid x)=(2\pi\sigma^2)^{-d/2}\exp\!\left(-\frac{\|y-\mu_\theta(x)\|^2}{2\sigma^2}\right).
\]

**Step-by-step derivation.** Take the negative logarithm directly:
\[
-\log p_\theta(y\mid x)=-\log\bigl[(2\pi\sigma^2)^{-d/2}\bigr]+\frac{\|y-\mu_\theta(x)\|^2}{2\sigma^2}
=\frac d2\log(2\pi\sigma^2)+\frac1{2\sigma^2}\|y-\mu_\theta(x)\|^2.
\]
The first term does not depend on \(\theta\) (it depends only on \(d,\sigma^2\), both fixed); the second term
is proportional to squared error with proportionality constant \(1/(2\sigma^2)\), itself \(\theta\)-independent
for fixed \(\sigma^2\). By the same additive/multiplicative-constant argument as §2.2 and §2.4,
\[
\arg\min_\theta\ \mathbb E\bigl[-\log p_\theta(Y\mid X)\bigr]=\arg\min_\theta\ \mathbb E\bigl[\|Y-\mu_\theta(X)\|^2\bigr],
\]
i.e. under the fixed-homoscedastic-Gaussian assumption, minimizing NLL and minimizing MSE select the same
\(\theta\).

**Step-by-step derivation — heteroscedastic extension.** If \(\sigma_\theta(x)\) is also learned (independent
Gaussian per output coordinate \(j\), \(Y_j\mid x\sim\mathcal N(\mu_{\theta,j}(x),\sigma^2_{\theta,j}(x))\)),
\[
-\log p_\theta(y\mid x)=\sum_{j=1}^d\left[\tfrac12\log(2\pi\sigma_{\theta,j}^2(x))+\frac{(y_j-\mu_{\theta,j}(x))^2}{2\sigma_{\theta,j}^2(x)}\right]
=\frac12\sum_{j=1}^d\left[\log\sigma_{\theta,j}^2(x)+\frac{(y_j-\mu_{\theta,j}(x))^2}{\sigma_{\theta,j}^2(x)}\right]+\text{const},
\]
where the additive constant collects the \(\theta\)-independent \(d\log(2\pi)/2\) term. Now \(\sigma_{\theta,j}^2(x)\)
depends on \(\theta\), so it can no longer be pulled out as a constant multiplier; minimizing plain MSE (ignoring
the \(\log\sigma^2_{\theta,j}\) term and the \(\theta\)-dependence of the denominator) is **not** equivalent to
minimizing the full heteroscedastic NLL.

**Equivalent forms.** \(\arg\min_\theta\text{NLL}=\arg\min_\theta\text{MSE}\) holds only in the fixed-\(\sigma^2\)
case; the log/quadratic combined form is the only correct objective once \(\sigma_\theta\) is learned.

**Invariances.** The fixed-\(\sigma^2\) NLL/MSE equivalence is invariant under any constant rescaling of
\(\sigma^2\) (it only rescales the overall loss by a \(\theta\)-independent positive constant, which does not
move the argmin) — but is **not** invariant under a per-example or per-dimension rescaling of \(\sigma^2\)
unless that rescaling is folded explicitly into the loss as in the heteroscedastic case.

**Geometric / probabilistic / computational meaning.** Geometrically, minimizing squared error is orthogonal
projection of \(y\) onto the model's mean prediction in the metric induced by \(\sigma^2 I\); probabilistically,
homoscedastic Gaussian MSE implicitly assumes constant-variance, light-tailed (sub-Gaussian) noise across the
entire input space.

**Boundary of validity.** The MSE \(\equiv\) NLL identification requires the noise to be genuinely Gaussian and
homoscedastic; if either assumption fails, minimizing MSE minimizes the wrong functional relative to the
data's actual likelihood.

**Counterexample / failure signature — heavy-tailed noise.** If the true conditional noise is heavy-tailed
(e.g. Laplace-distributed rather than Gaussian), MSE is quadratically sensitive to outliers and is not the MLE
loss for that noise model. The Laplace analogue, derived by exactly the same method: for \(Y\mid x\sim
\text{Laplace}(\mu_\theta(x),b)\) with density \(p(y\mid x)=\frac1{2b}\exp(-|y-\mu_\theta(x)|/b)\),
\[
-\log p_\theta(y\mid x)=\frac{|y-\mu_\theta(x)|}{b}+\log(2b),
\]
so the Laplace-NLL-optimal loss is (up to the \(\theta\)-independent constant and positive scale \(1/b\)) exactly
the \(L^1\)/mean-absolute-error loss — the standard "robust regression" alternative, and a direct structural
analogue of the Gaussian/MSE pair with the same derivation method applied to a different noise family.

**Neighbors.** Laplace NLL / MAE (above); the general exponential-family NLL construction, of which both
Gaussian/MSE and Bernoulli-or-categorical/cross-entropy (§2.4) are special cases sharing the same derivational
template: pick a conditional exponential-family density, take \(-\log\), discard \(\theta\)-independent terms.

**Executable consequence.** A network trained with plain MSE loss is implicitly asserting a fixed-variance
Gaussian noise model; if the deployment data has heteroscedastic or heavy-tailed noise, the MSE-trained model's
predictive uncertainty (if any is read off downstream) is miscalibrated by construction, independent of any
optimization or capacity issue — a modeling-assumption failure, not a §1.4 estimation or optimization failure.

## 2.6 Object: MAP estimation, \(L^2\) penalty, and the AdamW/L2 distinction

**Ontological type.** A Bayesian point-estimation criterion (a functional maximized over \(\theta\), combining
a likelihood and a prior); its Gaussian-prior special case is an additive penalty on the risk functional of
Chapter 1.

**Obstruction.** Pure MLE (§2.2) can overfit a finite sample when \(\Theta\) is expressive relative to \(n\)
(the estimation-error term of §1.4 can be large); a prior over \(\theta\) provides a principled mechanism to
trade a controlled amount of likelihood fit for a preference over parameter values.

**Assumptions.** A prior density \(p(\theta)\) on \(\Theta\) is specified; the sample \(z_1,\dots,z_n\) is
i.i.d. given \(\theta\).

**Construction.** By Bayes' rule,
\[
p(\theta\mid D)\propto p(D\mid\theta)\,p(\theta),
\]
and the MAP estimator is the maximizer of the posterior, equivalently (since \(\log\) is monotone and the
normalizing constant \(p(D)\) does not depend on \(\theta\)) the maximizer of the log-joint:
\[
\theta_{\mathrm{MAP}}=\arg\max_\theta\bigl[\log p(D\mid\theta)+\log p(\theta)\bigr].
\]

**Step-by-step derivation — Gaussian prior gives \(L^2\) penalty.** Take \(p(\theta)\propto\exp\bigl(-\tfrac\lambda2
\|\theta\|^2\bigr)\) (a zero-mean isotropic Gaussian prior with precision \(\lambda\)). Then
\[
-\log p(\theta)=\frac\lambda2\|\theta\|^2+\text{const},
\]
where the constant absorbs the normalizing partition function, independent of \(\theta\). Using the i.i.d.
assumption, \(\log p(D\mid\theta)=\sum_i\log p_\theta(z_i)=-n\widehat{\mathcal R}_n(\theta)\) by the §2.2
identification of NLL with empirical risk under \(\ell=-\log p_\theta\), so
\[
\theta_{\mathrm{MAP}}=\arg\max_\theta\Bigl[-n\widehat{\mathcal R}_n(\theta)-\frac\lambda2\|\theta\|^2\Bigr]
=\arg\min_\theta\Bigl[\widehat{\mathcal R}_n(\theta)+\frac{\lambda}{2n}\|\theta\|^2\Bigr].
\]
This is exactly \(L^2\)-penalized (ridge-regularized) empirical risk minimization, with penalty coefficient
\(\lambda/n\) (or, absorbing the \(1/n\) into a redefinition of the penalty strength as is standard in code,
simply an \(L^2\) term added to the per-example loss before averaging). This is the precise sense in which "L2
penalty \(\Leftrightarrow\) Gaussian-prior MAP": it is a theorem given the prior form and the i.i.d.
likelihood factorization, not an analogy.

**Step-by-step derivation — why AdamW's decoupled weight decay is *not* the same operation.** Write the plain
Adam update with hyperparameters \(\beta_1,\beta_2\in(0,1)\), \(\varepsilon>0\), step size \(\eta\), and raw
gradient \(g_t\) of the *unregularized* empirical risk, \(g_t=\nabla_\theta\widehat{\mathcal R}_n(\theta_t)\):
\[
m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^{\odot2},
\]
\[
\widehat m_t=\frac{m_t}{1-\beta_1^t},\qquad \widehat v_t=\frac{v_t}{1-\beta_2^t},\qquad
\mathrm{AdamGrad}_t:=\frac{\widehat m_t}{\sqrt{\widehat v_t}+\varepsilon}
\]
(all operations coordinate-wise; \(g_t^{\odot2}\) is the elementwise square). Two distinct ways to incorporate
the \(L^2\) penalty derived above now diverge:

*Variant 1 — penalty folded into the gradient before preconditioning ("Adam+L2").* Replace \(g_t\) by
\(\tilde g_t=g_t+\lambda\theta_t\) (the exact gradient of the MAP objective \(\widehat{\mathcal
R}_n(\theta)+\tfrac\lambda2\|\theta\|^2\)) and run the ordinary Adam recursion above on \(\tilde g_t\) in place
of \(g_t\), giving accumulators \(\tilde m_t,\tilde v_t\) built from \(\tilde g_t\), and update
\(\theta_{t+1}=\theta_t-\eta\,\widetilde{\mathrm{AdamGrad}}_t\).

*Variant 2 — decoupled weight decay ("AdamW").* Run the ordinary Adam recursion on the **unregularized**
gradient \(g_t\) only (so \(m_t,v_t,\mathrm{AdamGrad}_t\) are exactly as in the plain-Adam block above), and
add the penalty's gradient contribution **after** the preconditioned step, at the bare learning rate:
\[
\theta_{t+1}=\theta_t-\eta\,\mathrm{AdamGrad}_t-\eta\lambda\theta_t.
\]

**Why these are not the same map**, made explicit with the simplest instructive instance: take \(\beta_1=0\)
(no momentum) and a single step from initialization, \(v_0=0\), so \(\widehat v_1=g_1^{\odot2}\) (up to the
bias-correction factor \((1-\beta_2)/(1-\beta_2)=1\) at \(t=1\) with \(\beta_1=0\); the qualitative point is
unaffected by exact bias-correction bookkeeping). Then, coordinate-wise and taking \(\varepsilon\to0^+\) for
clarity,
\[
\mathrm{AdamGrad}_1\approx\frac{g_1}{|g_1|}=\operatorname{sign}(g_1).
\]
*Variant 1:* \(\tilde g_1=g_1+\lambda\theta_0\), so \(\widetilde{\mathrm{AdamGrad}}_1\approx\operatorname{sign}
(g_1+\lambda\theta_0)\) — the weight-decay contribution \(\lambda\theta_0\) has been absorbed into a
sign/magnitude-normalizing operation together with the data gradient; its effective influence on the update is
governed by whether it flips the sign of \(g_1+\lambda\theta_0\) relative to \(g_1\) alone, **not** by a term
proportional to \(\lambda\theta_0\) in the final update. Coordinates with large \(|g_1|\) (hence large
\(\sqrt{\widehat v_1}\) in later, non-degenerate steps) have their weight-decay contribution shrunk by the same
adaptive denominator that shrinks their data gradient — i.e. the *effective* decay rate becomes parameter- and
time-dependent, entangled with the gradient's own second-moment history.

*Variant 2:* \(\theta_1=\theta_0-\eta\operatorname{sign}(g_1)-\eta\lambda\theta_0\) — the decay term
\(-\eta\lambda\theta_0\) appears **exactly and only** scaled by the bare learning rate \(\eta\), literally
proportional to \(\theta_0\), independent of \(g_1\)'s magnitude or history.

These two update rules coincide only in the degenerate case \(\lambda=0\) or in the (non-adaptive) limit where
the preconditioner \(\sqrt{\widehat v_t}+\varepsilon\) is replaced by a \(\theta\)-independent constant (i.e.
plain SGD, where "L2 penalty in the gradient" and "subtract \(\eta\lambda\theta\) after the step" are
algebraically identical because there is no coordinate-wise rescaling to entangle the two contributions). This
is the precise, complete content of the claim, stated but not algebraically closed in the source, that
decoupled AdamW weight decay is not equivalent to adding an \(L^2\) penalty inside an adaptive-gradient
objective.

**Equivalent forms.** Under plain (non-adaptive) SGD, \(\theta_{t+1}=\theta_t-\eta(g_t+\lambda\theta_t)=
\theta_t-\eta g_t-\eta\lambda\theta_t\) is simultaneously the Gaussian-MAP gradient step and a "decoupled"-
looking update — the two variants above are indistinguishable exactly when there is no adaptive per-coordinate
preconditioner to entangle the penalty term with the gradient's second-moment statistics.

**Invariances.** The MAP\(\Leftrightarrow\) \(L^2\) equivalence derived above is invariant under any orthogonal
reparametrization of \(\theta\) (since \(\|\theta\|^2\) and the isotropic Gaussian prior are both invariant
under \(\theta\mapsto Q\theta\) for orthogonal \(Q\)); it is **not** invariant under a non-orthogonal or
per-coordinate rescaling of \(\theta\), which changes an isotropic Gaussian prior into an anisotropic one with a
different effective \(\lambda\) per coordinate.

**Geometric / probabilistic / computational meaning.** Geometrically, the MAP objective adds a quadratic bowl
centered at the origin to the risk surface, pulling the minimizer toward \(0\) by an amount controlled by
\(\lambda\); computationally, the AdamW/Adam+L2 distinction is exactly whether that pull is applied inside or
outside the adaptive per-coordinate rescaling — a purely algebraic fact about where a term sits relative to a
division operation, not a difference in Bayesian motivation.

**Boundary of validity.** The Gaussian-prior \(\Rightarrow\) isotropic \(L^2\) correspondence is specific to a
zero-mean isotropic Gaussian prior; a different prior family (e.g. Laplace \(\Rightarrow\) \(L^1\)/sparsity
penalty, by the identical derivation method of §2.5's Laplace aside applied to \(\theta\) instead of \(y\))
gives a structurally different penalty, and the AdamW-vs-Adam+L2 distinction derived above is specific to
adaptive per-coordinate optimizers; it does not arise for plain SGD.

**Counterexample / failure signature.** Reporting a "weight decay coefficient \(\lambda\)" without specifying
which of the two variants is implemented is underspecified: the same nominal \(\lambda\) produces measurably
different trained parameters and different effective regularization strength per coordinate under Variant 1
versus Variant 2, and code that switches optimizer implementations (e.g. a hand-rolled Adam+L2 replaced by a
library's `AdamW`) without adjusting \(\lambda\) silently changes the regularization being applied even at
identical hyperparameter values.

**Neighbors.** Laplace-prior MAP \(\Rightarrow\) \(L^1\)/sparsity (structural analogue, see Boundary above);
early stopping as an implicit regularizer (§1.4's optimization-error caveat) — a mechanism that constrains
\(\theta\) without any explicit prior term at all.

**Executable consequence.** Any reported \(\lambda\) or "weight decay" hyperparameter must be read together
with the specific optimizer update equation in use; the two update rules above are directly testable by
recording \(\theta_t\) trajectories under matched \(\lambda,\eta\) and confirming they diverge exactly on
coordinates with heterogeneous gradient-magnitude history, as the derivation predicts.

## 2.7 Synthesis: closing the Chapter 0 roadmap

The two chapters constitute a single derivational spine, not two unrelated topics under Axiom A:

1. §1.1–§1.2 replace the inaccessible \(q\) in \(\mathcal R(\theta)=\mathbb E_q[\ell(\theta;\cdot)]\) by the
   canonical, provably-correct finite-sample substitute \(\widehat q_n\), turning the definition of risk into
   a computable sample average — and this same substitution mechanism, one level further, is what makes a
   minibatch gradient an unbiased estimator (§1.5).
2. §2.1–§2.2 show that choosing \(\ell(\theta;z)=-\log p_\theta(z)\) is forced, not arbitrary, by the single
   requirement of matching the forward-KL projection of \(q\) onto a parametric family \(\{p_\theta\}\); the
   §1.2 substitution applied to this specific \(\ell\) *is* maximum likelihood estimation.
3. §2.4–§2.5 show that categorical cross-entropy and Gaussian MSE are not two independently invented losses but
   the same NLL construction specialized to two different exponential-family conditional models — a template
   that extends immediately to any other exponential-family choice (§2.5's Laplace/MAE aside instantiates the
   same template a third time).
4. §2.6 shows that MAP estimation, and hence \(L^2\)/weight-decay regularization, is the same forced
   construction one level higher — a prior added to the likelihood before taking \(-\log\) — and that whether
   this shows up identically in an optimizer's update rule depends on an algebraic fact (does the penalty term
   pass through an adaptive per-coordinate preconditioner) that is orthogonal to the Bayesian derivation itself.
5. The nonparametric-MLE remark closing §1.2, and the parametric-MLE theorem of §2.2, are literally the same
   theorem (maximize \(\sum_i\log(\text{density of }z_i)\) over a family of measures) applied at two different
   restriction levels of the same lattice of candidate measures — \(\mathcal P(\mathcal Z)\) unrestricted versus
   \(\{p_\theta:\theta\in\Theta\}\) restricted.

This closes the roadmap promised in §0.4: every object introduced in Chapters 1–2 is a specific instantiation
of the single Axiom-A substitution-and-projection pattern, not a list of unrelated named formulas.

**Oral examination prompts (Chapter 2).**
1. Prove \(\operatorname{KL}(q\Vert p)\ge0\) from Jensen's inequality without consulting this text, and state
   the exact equality condition.
2. Derive the forward-KL/MLE equivalence, explicitly identifying which term is discarded and why discarding it
   is legitimate.
3. Derive \(H(r,p)=H(r)+\operatorname{KL}(r\Vert p)\) and explain why this decomposition shows that
   minimizing cross-entropy against a *soft* (label-smoothed) target is still a forward-KL projection.
4. Derive \(\nabla_a L=p-e_y\) from first principles, including the log-sum-exp derivative step.
5. Derive the heteroscedastic Gaussian NLL and explain precisely why minimizing plain MSE is no longer
   equivalent to maximizing likelihood once \(\sigma_\theta(x)\) is learned.
6. Write out one full step of plain-Adam-with-L2-in-gradient and one full step of AdamW on the same
   coordinate, at \(\beta_1=0\), and show algebraically where the two updates diverge.
7. State which single fact about the source measure \(q\) — not about the model family — determines whether
   \(\operatorname{KL}(q\Vert p_\theta)\) can even be finite.

---

*End of Part 1 (Chapters 0–2). Part 2 continues the atlas under the ontology and dossier standard fixed here.*


---


# ML Bootcamp v4 — Proof-Grade Theory Atlas, Part 2

## Chapters 3–4: Differential Programs, Reverse-Mode Backpropagation, Stochastic Optimization

**Roadmap coordinate.** Part 1 (Chapters 0–2) established Regime A — fixed-source statistical
learning, \(\mathcal R(\theta)=\mathbb E_{z\sim q}\ell(\theta;z)\) — and derived that
likelihood learning is forward-\(\mathrm{KL}\) projection. Everything in this part still lives
inside Regime A: the source law \(q\) does **not** depend on \(\theta\). What changes is the
question. Chapters 0–2 asked *what* is being minimized; Chapters 3–4 ask *how* the minimizer is
computed and *how* the search is carried out under noise. Chapter 3 answers the first question by
exhibiting backpropagation as a special case of the pullback of a linear map — the Fréchet chain
rule run backward. Chapter 4 answers the second by treating stochastic gradient descent as a
stochastic-approximation recursion and Adam as a diagonal-preconditioned, bias-corrected variant
of it. The endogenous-source case (Regime B, where the parameter enters the sampling measure
itself) is deferred to the score-function identity in Chapter 9; nothing here assumes it.

Epistemic legend used throughout: **[D]** = derivable from the stated assumptions in this
document; **[E]** = empirical regularity, valid only within a stated domain; **[R]** = convention,
API choice, or calibrated operational number with no derivation behind it. Per‑object dossiers use
twelve fixed fields: **Ontological type, Obstruction, Assumptions, Construction, Step‑by‑step
derivation, Equivalent forms, Invariances, Meaning, Boundary, Counterexample/failure signature,
Neighbors, Executable consequence** — the standard fixed by the design contract (§5), applied here
per core object rather than per chapter.

---

# 3. Differential Programs and Reverse-Mode Backpropagation

A training step is the composite map

\[
\theta \;\overset{F}{\longmapsto}\; u \;\overset{L}{\longmapsto}\; \mathbb R .
\]

The forward pass *constructs* the intermediate object \(u\) (all activations in the computation
graph). Backpropagation *computes the differential* of the scalar output with respect to
\(\theta\) as the pullback of a cotangent through that same composite map. Everything in this
chapter is a single idea — the chain rule — worked out at increasing levels of concreteness: an
abstract composite of Fréchet-differentiable maps, an algorithmic traversal strategy chosen because
the output is scalar, a fully expanded two-layer numerical instance, the special case of
broadcasting, a numerical oracle for catching implementation bugs, and the bookkeeping primitives
that let an implementation choose which parts of the graph to keep.

## 3.1 The composite differential and the chain rule

**Ontological type.** A *morphism-level* statement: differentiation is a functor from
(open-subset-of-Banach-space, differentiable-map) pairs to (vector space, linear-map) pairs, and
the chain rule asserts that this functor preserves composition. Concretely, for
\(f:X\to Y\) differentiable at \(x\) and \(g:Y\to Z\) differentiable at \(y=f(x)\), the **Fréchet
derivative** \(Df_x:X\to Y\) is the unique bounded linear map satisfying

\[
f(x+h) = f(x) + Df_x(h) + r(h), \qquad \lim_{h\to 0}\frac{\|r(h)\|}{\|h\|}=0 .
\]

**The obstruction.** A neural network training step is a composite of dozens to hundreds of
elementary maps. Two problems must be solved simultaneously: (i) each elementary map must be
differentiated correctly in isolation, and (ii) the local differentials must be *assembled* into
the differential of the whole composite without re-deriving it symbolically from scratch every
time the graph topology changes. The chain rule is precisely the assembly law that makes (ii)
possible; without it, every new architecture would require a fresh, global symbolic derivation
instead of a library of *local* per-op rules.

**Assumptions.** \(X,Y,Z\) finite-dimensional (or Banach) normed spaces; \(f\) Fréchet
differentiable at \(x\); \(g\) Fréchet differentiable at \(y=f(x)\). No convexity, no linearity of
\(f\) or \(g\) individually is required.

**Construction.** Define \(D(g\circ f)_x\) to be tested directly against the definition of Fréchet
differentiability of the composite at \(x\), and show it equals \(Dg_y\circ Df_x\), the
*composition of the two local linear maps* — this is a map \(X\to Z\), well-defined regardless of
dimension, and computable purely from the two local linearizations.

**Step-by-step derivation.**
Fix \(h\in X\) small. By differentiability of \(f\) at \(x\),

\[
f(x+h) = f(x) + Df_x(h) + r_f(h), \qquad \|r_f(h)\| = o(\|h\|). \tag{3.1.1}
\]

Write \(k := Df_x(h) + r_f(h)\), so \(f(x+h) = y + k\) with \(y=f(x)\). By differentiability of
\(g\) at \(y\),

\[
g(y+k) = g(y) + Dg_y(k) + r_g(k), \qquad \|r_g(k)\| = o(\|k\|). \tag{3.1.2}
\]

Substitute \(k = Df_x(h)+r_f(h)\) into (3.1.2), using linearity of \(Dg_y\):

\[
g(f(x+h)) = g(y) + Dg_y\big(Df_x(h)\big) + Dg_y\big(r_f(h)\big) + r_g(k). \tag{3.1.3}
\]

It remains to show the last two terms are jointly \(o(\|h\|)\).

*Term \(Dg_y(r_f(h))\):* \(Dg_y\) is a bounded linear map, so \(\|Dg_y(r_f(h))\|\le \|Dg_y\|\cdot
\|r_f(h)\| = \|Dg_y\|\cdot o(\|h\|) = o(\|h\|)\).

*Term \(r_g(k)\):* first bound \(\|k\|\). From (3.1.1), \(\|k\| \le \|Df_x\|\cdot\|h\| +
\|r_f(h)\|\), and since \(\|r_f(h)\|=o(\|h\|)\), for \(\|h\|\) small enough \(\|r_f(h)\|\le
\|h\|\), so \(\|k\| \le (\|Df_x\|+1)\|h\| =: M\|h\|\) — i.e. \(k\to 0\) at worst linearly in
\(h\). Now, because \(r_g(k)=o(\|k\|)\) as \(k\to0\), for every \(\varepsilon>0\) there is
\(\delta>0\) such that \(\|k\|<\delta \Rightarrow \|r_g(k)\| \le \varepsilon\|k\| \le
\varepsilon M \|h\|\). Since \(\varepsilon\) was arbitrary and \(k\to0\) as \(h\to0\), this shows
\(r_g(k) = o(\|h\|)\).

Hence (3.1.3) reads

\[
g(f(x+h)) = g(f(x)) + \big(Dg_y\circ Df_x\big)(h) + o(\|h\|),
\]

which is exactly the statement that \(g\circ f\) is Fréchet differentiable at \(x\) with

\[
\boxed{D(g\circ f)_x = Dg_{f(x)}\circ Df_x.} \tag{3.1.4}
\]

**[D]**, from the two differentiability hypotheses alone — no smoothness beyond \(C^1\)-at-a-point
is used.

**Equivalent forms.**
- *Matrix form* (finite-dim, coordinates fixed): \(J_{g\circ f}(x) = J_g(f(x))\,J_f(x)\), ordinary
  matrix multiplication of Jacobians.
- *Pushforward/pullback form*: a tangent vector \(h\in T_xX\) is **pushed forward** by \(Df_x\) to
  \(Df_x(h)\in T_yY\); a cotangent (linear functional) \(\bar y \in T_y^*Y\) is **pulled back** by
  the adjoint \(Df_x^{*}\) to \(Df_x^{*}(\bar y)\in T_x^*X\), where the adjoint is defined by
  \(\langle \bar y, Df_x(h)\rangle = \langle Df_x^{*}(\bar y), h\rangle\) for all \(h\). In an
  orthonormal basis with the Euclidean inner product, \(Df_x^{*}\) is represented by the transpose
  \(J_f(x)^\top\). This is the language reverse-mode AD literally implements: it never multiplies
  Jacobians together — it pulls back cotangents one factor at a time.

**Invariances.** The chain rule identity (3.1.4) is coordinate-free — it holds for any choice of
basis on \(X,Y,Z\), because it is a statement about *linear maps*, not about the matrices that
represent them in a particular basis. The transpose/adjoint representation *does* depend on a
choice of inner product (Euclidean by default); this dependence is what later makes Adam's diagonal
preconditioner (§4.3) manifestly *not* coordinate-invariant, in contrast to (3.1.4) itself.

**Meaning.** Functorially: let \(\mathbf{Diff}\) be the category of finite-dim spaces and
differentiable maps (at a fixed point), and \(\mathbf{Vect}\) the category of vector spaces and
linear maps. \(x \mapsto (X, Df_x)\) is a functor \(\mathbf{Diff}\to\mathbf{Vect}\); (3.1.4) is
exactly the statement that this functor preserves composition, \(D(g\circ f)=Dg\circ Df\). This is
the categorical reading a sheaf/category background makes available for free, and it is the reason
an autodiff engine only ever needs to register **local** VJP or JVP rules per primitive
op — functoriality guarantees they compose correctly with no global reasoning required.

**Boundary.** The identity requires differentiability of *both* factors at the relevant points.
It fails, or must be replaced by a subgradient/generalized-derivative notion, at:
- kinks (\(\mathrm{ReLU}\), \(|\cdot|\)) — differentiable a.e. but not everywhere; frameworks pick
  one subgradient by convention **[R]**;
- discrete or combinatorial intermediate maps (\(\arg\max\), sampling, thresholding) — no
  differential exists at all; this is exactly the obstruction that forces the *score-function*
  estimator of Chapter 9 as an alternative route to a gradient-like signal;
- maps that are only differentiable in a weaker sense than Fréchet (e.g. only Gateaux
  differentiable) in infinite dimensions — the chain rule can fail to hold without extra
  regularity.

**Counterexample / failure signature.** \(f(\theta)=\mathrm{ReLU}(\theta)\) at \(\theta=0\): the
one-sided derivatives are \(0\) (from the left) and \(1\) (from the right), so no Fréchet
derivative exists at that single point; standard practice assigns a convention value (often \(0\)
or \(1\)) at the kink. Silently plugging that convention into (3.1.4) as if it were an honest
derivative is not a counterexample to (3.1.4) itself (whose hypotheses are simply violated at that
point) but is the concrete mechanism by which a network can carry a coordinate-wise-wrong gradient
at exactly the isolated points where activations sit at zero — usually harmless in aggregate, but
the source of real bugs when many units are simultaneously dead.

**Neighbors.** Forward-mode AD (propagates \(Df_x(h)\), a Jacobian-vector product, rather than a
cotangent); the natural gradient (replaces the Euclidean adjoint with a metric-weighted adjoint,
breaking the coordinate-dependence noted above); the score-function identity (Chapter 9), the
non-chain-rule route used exactly where this section's differentiability assumption fails; the PDE
adjoint method / Pontryagin's maximum principle, of which reverse-mode AD is the discrete,
finite-dimensional analogue.

**Executable consequence.** Any two directly-composed differentiable ops \(f,g\) in an autodiff
engine must satisfy \(D(g\circ f)=Dg\circ Df\) as literal matrix multiplication of their locally
registered Jacobians; this predicts a *unit test*: compose two hand-written backward rules and
verify the result equals the Jacobian product computed independently (e.g. via `torch.autograd.
functional.jacobian` on each factor). It also predicts that an autodiff engine's implementation
surface is exactly "one VJP rule per primitive op," with no per-architecture custom global
differentiation code required.

## 3.2 Reverse-mode automatic differentiation as the efficient traversal for scalar loss

**Ontological type.** An *algorithm* — a choice of traversal order for evaluating the composite
differential \(D(g\circ f\circ \cdots)_x\) of a long chain, applied to a specific input direction
(forward mode) or output direction (reverse mode).

**Obstruction.** For a composite \(F:\mathbb R^n\to\mathbb R^m\) with full Jacobian
\(J\in\mathbb R^{m\times n}\), computing all of \(J\) by either mode costs, per elementary op,
\(O(1)\)–\(O(\text{few})\) times the cost of the forward evaluation, but the number of *passes*
needed differs sharply by mode:
- **forward mode** propagates a tangent \(v\in\mathbb R^n\) through the graph and obtains one
  column \(Jv\) of \(J\) per pass — recovering all of \(J\) costs \(n\) passes;
- **reverse mode** propagates a cotangent \(\bar y\in\mathbb R^m\) backward and obtains one row
  \(J^\top\bar y\) (equivalently \(\bar y^\top J\)) per pass — recovering all of \(J\) costs \(m\)
  passes.

In deep learning \(n=P\) (parameter count, often \(10^{6}\)–\(10^{11}\)) and \(m=1\) (scalar loss).
Forward mode: \(P\) passes. Reverse mode: **one** pass, since \(\bar L := \partial L/\partial
L = 1\) already selects the single row of interest. This asymmetry — not any difference in
per-elementary-op cost — is the obstruction reverse mode resolves, and it is why essentially every
deep-learning framework implements reverse mode as the default (`.backward()`), while forward mode
(`jvp`) is reserved for cases with few inputs and many outputs (e.g. Jacobian columns for
sensitivity analysis, or forward-over-reverse for Hessian-vector products).

**Assumptions.** The composite is a finite DAG of primitive differentiable operations, each with a
known local adjoint (VJP) rule; sufficient memory exists to retain the forward activations needed
by each backward rule (or an explicit recomputation/checkpointing policy substitutes for storage).

**Construction.**
1. Execute the forward pass in topological order, caching every intermediate value needed by a
   backward rule.
2. Initialize the output cotangent. For scalar \(L\): \(\bar L = \partial L/\partial L = 1\).
3. Traverse the graph in **reverse** topological order. At each node \(u\), once *all* of \(u\)'s
   consumers have propagated their contribution, compute \(\bar u\) and use it to compute the
   contribution to each of \(u\)'s own parents via that node's local VJP rule.

**Step-by-step derivation — the fan-out (accumulation) rule.**
The one nontrivial step beyond direct substitution is: what happens when an intermediate value
\(u\) is consumed by *more than one* downstream node? Suppose \(u\) feeds both \(f(u)\) and
\(g(u)\), and the final scalar \(L\) depends on \(u\) only through these two paths,
\(L = L(f(u), g(u))\). The **total** differential of \(L\) with respect to \(u\) is, by the
ordinary multivariable chain rule applied to \(L\) as a function of \(u\) through two channels,

\[
dL = \frac{\partial L}{\partial f}\,\frac{\partial f}{\partial u}\,du
   + \frac{\partial L}{\partial g}\,\frac{\partial g}{\partial u}\,du
   = \Big(\bar f\,\frac{\partial f}{\partial u} + \bar g\,\frac{\partial g}{\partial u}\Big) du,
\]

so, reading off the coefficient of \(du\),

\[
\boxed{\bar u = \bar f\,\frac{\partial f}{\partial u} + \bar g\,\frac{\partial g}{\partial u}.}
\tag{3.2.1}
\]

This is exactly *summation of contributions from every consumer* — reverse-mode accumulation is
literally the multivariable chain rule for a node with out-degree \(>1\), applied node by node
through the graph. **[D]**, by induction this generalizes to any finite out-degree and to the whole
DAG: process nodes in reverse topological order, and by the time a node is processed all its
downstream contributions have already been summed into its cotangent (guaranteed by the topological
ordering).

**Equivalent forms.** Forward mode computes a **Jacobian-vector product** (JVP), \(v\mapsto Jv\);
reverse mode computes a **vector-Jacobian product** (VJP), \(\bar y \mapsto J^\top \bar y\). A full
Jacobian can always be assembled from either by looping over a basis of the appropriate space; the
"cheap gradient principle" states that a single VJP call costs a small constant factor (commonly
cited as \(2\)–\(3\times\), architecture-dependent) times the cost of one forward evaluation
**[E]**, not \(O(P)\) forward evaluations.

**Invariances.** The resulting gradient does not depend on which valid topological order the
reverse traversal uses — any order consistent with the DAG's partial order yields the same
accumulated \(\bar\theta\), because (3.2.1)'s summation is commutative and every path from \(L\) to
a given node is eventually fully counted regardless of the order in which *other* nodes are
visited, so long as a node is finalized only after all its consumers are finalized.

**Meaning.** This is the discrete, finite-dimensional analogue of the **adjoint method** for
PDE-constrained optimization and of the costate equations in Pontryagin's maximum principle: a
single backward solve yields the sensitivity of a scalar objective to *all* parameters, in contrast
to a forward (tangent-linear) solve per parameter. When the computation graph itself encodes a
stochastic sampling step with a reparameterization (pathwise) structure, reverse-mode AD run
through the reparameterized graph *is* the pathwise gradient estimator contrasted against the
score-function estimator in Chapter 9.

**Boundary.** Reverse mode requires retaining every forward activation needed by a later backward
call — memory cost scales with graph size (depth × width of intermediate tensors), not with
parameter count. **Gradient checkpointing** trades this off by discarding some activations and
recomputing them during the backward pass, converting an \(O(\text{depth})\) memory cost into
extra forward compute. The method also silently breaks under two implementation failure modes
distinct from the mathematical boundary of §3.1: **in-place overwrites** of a tensor still needed by
a queued backward rule, and **omitted accumulation** at a fan-out node (overwriting instead of
summing per (3.2.1)).

**Counterexample / failure signature.** (i) *Aliasing*: an in-place op (e.g. `x.add_(y)`) executed
between the forward use of `x` and the backward call that needs `x`'s pre-mutation value silently
corrupts the gradient — often without raising an error if the framework's aliasing/version tracking
is bypassed. (ii) *Accumulation bug*: manually assigning `param.grad = new_grad` instead of
`param.grad += new_grad` inside a custom loop, when `param` is consumed at a branch point, discards
one branch's contribution and violates (3.2.1) — the gradient computed is numerically plausible
(no NaN, no crash) but silently wrong, detectable only by gradient check (§3.5) or by consistency
against an independent framework computation.

**Neighbors.** Forward-mode AD / dual numbers; gradient checkpointing; the worked two-layer
instance of §3.3; the PDE/optimal-control adjoint method; functorial semantics of AD (§3.1); Hessian-
vector products via forward-over-reverse composition.

**Executable consequence.** Predicts: (a) a finite-difference gradient check (§3.5) must match the
reverse-mode gradient to within the numerically-limited tolerance derived there; (b) peak memory
during `.backward()` scales with the number of retained activations, not with \(P\) — an
experiment that doubles depth at fixed width should show roughly linear growth in peak memory
unless checkpointing is enabled; (c) wall-clock cost of one `.backward()` call is a small constant
multiple of one forward pass, essentially independent of \(P\) — a directly measurable prediction.

## 3.3 Worked derivation: node-by-node adjoint recursion for a two-layer network

This section instantiates §3.2's abstract accumulation rule on the concrete graph used throughout
the source text, making every step explicit — this is the "no omitted algebraic steps" case the
design contract requires.

Fix

\[
z = Wx+b,\qquad h=\tanh z,\qquad o = Vh+c,\qquad L = \tfrac12\|o-y\|^2,
\]

with \(x\in\mathbb R^{d_x}\), \(W\in\mathbb R^{d_h\times d_x}\), \(b\in\mathbb R^{d_h}\),
\(V\in\mathbb R^{d_o\times d_h}\), \(c\in\mathbb R^{d_o}\), \(y\in\mathbb R^{d_o}\) fixed target.
Adjoints are defined, following the source, as \(\bar u := \partial L/\partial u\) for every
intermediate \(u\) — this is legitimate exactly because at every node in this particular graph
there is a **unique** downstream path to \(L\) until the branch at \(h\) (feeding only \(o\)) — so
each \(\bar u\) below is computed directly as an ordinary partial derivative, and (3.2.1)'s
summation is invoked explicitly at the one point where it is needed (the two contributions to
\(dh\), see below — in this particular graph \(h\) has a single consumer \(o\), so no summation is
actually needed here; summation becomes necessary only once biases/weights are shared or a residual
connection creates a second path, which is exactly what happens with broadcasting in §3.4 and with
residual maps in Chapter 7).

**Step 1 — output layer, \(\bar o\).** Since \(L=\tfrac12\|o-y\|_2^2\), and using
\(d(\tfrac12\|v\|^2) = v^\top dv\),

\[
dL = (o-y)^\top do \quad\Longrightarrow\quad \bar o = o-y. \tag{3.3.1}
\]

**Step 2 — through \(o=Vh+c\), obtaining \(\bar V,\bar h,\bar c\).** Differentiate the affine map:

\[
do = dV\,h + V\,dh + dc. \tag{3.3.2}
\]

Substitute into \(dL=\bar o^\top do\) (using the already-known cotangent \(\bar o\) as a *fixed*
covector at this stage — this is the essence of reverse mode: cotangents computed downstream are
treated as constants when differentiating upstream factors):

\[
dL = \bar o^\top dV\,h + \bar o^\top V\,dh + \bar o^\top dc. \tag{3.3.3}
\]

Each of the three terms must be read off against the Frobenius inner product
\(\langle A,B\rangle_F := \operatorname{tr}(A^\top B)\), because \(dV\) is itself a matrix
variation. For the first term, use the cyclic invariance of trace,
\(\operatorname{tr}(ABC)=\operatorname{tr}(BCA)=\operatorname{tr}(CAB)\) (a direct consequence of
\(\operatorname{tr}(XY)=\operatorname{tr}(YX)\) applied twice), to rewrite a scalar as a trace and
then cycle it into the canonical \(\operatorname{tr}(\,\cdot^\top dV)\) form:

\[
\bar o^\top dV\,h
= \operatorname{tr}\!\big(\bar o^\top dV\,h\big)
\quad(\text{scalar} = \text{its own trace})
= \operatorname{tr}\!\big(h\,\bar o^\top dV\big)
\quad(\text{cyclic invariance, moving the trailing scalar-context factor }h\text{ to the front})
= \langle \bar o\,h^\top,\, dV\rangle_F, \tag{3.3.4}
\]

where the last equality is the definition of the Frobenius pairing,
\(\operatorname{tr}(A^\top B) = \langle A,B\rangle_F\), matched with \(A=\bar o h^\top\),
\(B=dV\) (check: \(A^\top B = h\bar o^\top dV\), matching the trace argument above). Reading off
the coefficient of \(dV\) against this pairing gives

\[
\bar V = \bar o\, h^\top. \tag{3.3.5}
\]

For the second term of (3.3.3), \(\bar o^\top V\,dh = (V^\top\bar o)^\top dh\), so reading off the
coefficient of \(dh\) (an ordinary vector pairing this time) gives

\[
\bar h = V^\top \bar o. \tag{3.3.6}
\]

For the third term, \(\bar o^\top dc\) directly gives

\[
\bar c = \bar o. \tag{3.3.7}
\]

This is exactly (3.2.1) specialized to a single-consumer node: since \(h\) here has one downstream
use (through \(o\)), \(\bar h\) is simply the pullback through that one path.

**Step 3 — through \(h=\tanh z\), obtaining \(\bar z\).** Elementwise, \(\dfrac{d}{dz_i}\tanh
z_i = 1-\tanh^2 z_i = 1-h_i^2\), so

\[
dh = \operatorname{diag}(1-h\odot h)\,dz. \tag{3.3.8}
\]

Then \(dL = \bar h^\top dh = \bar h^\top \operatorname{diag}(1-h^2)\,dz\), and since
\(\operatorname{diag}(1-h^2)\) is symmetric, reading off the coefficient of \(dz\) gives

\[
\boxed{\bar z = \bar h \odot (1-h^2).} \tag{3.3.9}
\]

**Step 4 — through \(z=Wx+b\), obtaining \(\bar W,\bar x,\bar b\).** Identical structure to Step 2
with \((V,h,c,o)\to(W,x,b,z)\):

\[
\bar W = \bar z\,x^\top, \qquad \bar x = W^\top \bar z, \qquad \bar b = \bar z. \tag{3.3.10}
\]

**Batching.** With a batch axis, \(X\in\mathbb R^{B\times d_x}\) (rows are examples), every equation
above acquires a batch axis and every *contraction against a vector* becomes a *contraction against
a batch of vectors summed over the batch axis* — this is not a new principle but a direct instance
of the fan-out rule (3.2.1): a shared parameter (e.g. \(b\)) is consumed once per batch example, so
its cotangent is the **sum** of each example's contribution. This is derived rigorously as the
broadcasting adjoint in §3.4; §3.3's per-example formulas are recovered by setting \(B=1\).

**Neighbors, executable consequence.** This worked example is the ground truth that a from-scratch
autodiff implementation (Gate A) is checked against: implement `backward()` for each of the four
op types above (affine, elementwise-nonlinearity, squared-error) independently, and confirm that
composing them reproduces (3.3.5)–(3.3.10) exactly, and that the composed result agrees with
`torch.autograd` and with the finite-difference check of §3.5 to the tolerance derived there.

## 3.4 The broadcasting adjoint

**Ontological type.** A special case of the fan-out accumulation rule (3.2.1), where the "multiple
consumers" of a parameter are not multiple distinct downstream ops but multiple *rows* of a single
downstream tensor, produced by implicit replication.

**Obstruction.** Broadcasting silently replaces the mathematically explicit but wasteful map
"replicate \(b\) into \(B\) copies, then add" with a memory-free implicit rule "add \(b\) to every
row." The forward convenience creates an obligation on the backward side: the adjoint of *implicit
replication* must be derived once, correctly, or every broadcasted op becomes a candidate shape
bug.

**Assumptions.** \(X\in\mathbb R^{B\times d}\), \(b\in\mathbb R^{d}\), and \(Z = X + b\) is
understood as \(Z_{i,:} = X_{i,:} + b\) for every row \(i=1,\dots,B\) (NumPy/PyTorch broadcasting
semantics: a size-\(1\) axis, here the implicit batch axis of \(b\), is treated as replicated).

**Construction.** Model broadcasting explicitly as \(Z = X + R(b)\), where \(R:\mathbb
R^d\to\mathbb R^{B\times d}\) is the **replication operator**, \(R(b)_{i,:} := b\) for every \(i\).
\(R\) is linear. The backward rule for \(b\) is, by definition, the **adjoint** of \(R\) with
respect to the Frobenius inner product on \(\mathbb R^{B\times d}\) and the Euclidean inner product
on \(\mathbb R^d\).

**Step-by-step derivation.** Compute \(R^{*}\) directly from the defining property of an adjoint,
\(\langle R(b), Z\rangle_F = \langle b, R^{*}(Z)\rangle\) for all \(b, Z\):

\[
\langle R(b), Z\rangle_F
= \sum_{i=1}^B \langle R(b)_{i,:}, Z_{i,:}\rangle
= \sum_{i=1}^B \langle b, Z_{i,:}\rangle
= \Big\langle b,\ \sum_{i=1}^B Z_{i,:}\Big\rangle. \tag{3.4.1}
\]

The first equality decomposes the Frobenius inner product row-by-row; the second substitutes
\(R(b)_{i,:}=b\) for every row; the third pulls the (finite) sum out of the inner product by
bilinearity. Matching against the defining property of the adjoint identifies

\[
\boxed{R^{*}(Z) = \sum_{i=1}^B Z_{i,:}.} \tag{3.4.2}
\]

Since \(Z=X+R(b)\) is linear in \((X,b)\) with \(\partial Z/\partial X = \mathrm{id}\), the chain
rule (3.1.4) plus (3.4.2) gives directly

\[
\boxed{\bar X = \bar Z, \qquad \bar b = R^{*}(\bar Z) = \sum_{i=1}^B \bar Z_{i,:}.} \tag{3.4.3}
\]

**[D]**, exact — no approximation anywhere in this derivation.

**Equivalent forms.** \(\bar b = \mathbf 1_B^\top \bar Z\) (row-sum written as a matrix product with
the all-ones row vector) is the same statement in matrix notation, useful because it shows the
backward broadcast reduction is itself just another (trivial) linear map's adjoint, consistent with
the general theory rather than an ad hoc special case.

**Invariances.** The reduction axis in the backward pass is *exactly* the axis that was implicitly
expanded in the forward pass — this correspondence is forced, not a convention, because it is the
literal adjoint of the replication map along that axis; there is no freedom to sum over a different
axis and still recover a correct gradient.

**Meaning.** Every axis a forward op implicitly expands (broadcasts) must be reduced (summed) on
the corresponding backward pass; this generalizes beyond the bias-add example to any broadcasted
elementwise op (broadcasted multiplication, broadcasted attention masks, etc.), and it is the exact
statement that "broadcasting in forward corresponds to reduction in backward," stated in the source
as an empirical rule of thumb but derivable, as above, as an exact instance of adjoint-taking.

**Boundary.** The derivation used the Frobenius inner product as the canonical choice on
\(\mathbb R^{B\times d}\); a different, weighted inner product on the batch axis (e.g. from
per-example loss weights) changes \(R^{*}\) to a **weighted** sum, not a plain sum — this is the
correct generalization when a training loop uses per-example weights and is a common source of
silent under/over-weighting when engineers assume the plain-sum rule always applies.

**Counterexample / failure signature.** Forgetting to sum over the batch axis when manually
computing \(\bar b\) (e.g. taking only the last row's \(\bar Z\) row, or the mean instead of the
sum without correspondingly rescaling the loss) yields a bias gradient with the wrong *scale*
(off by a factor of \(B\), or entirely wrong content) while dimensions still type-check — exactly
the family of silent shape/reduction bugs the design contract flags as undetectable by
`typechecks ⇒ semantically correct`.

**Neighbors.** The fan-out accumulation rule (3.2.1), of which this is the special case where the
"multiple consumers" are rows of one tensor; the two-layer worked example's batched generalization
(§3.3); weighted-loss training loops.

**Executable consequence.** Predicts a concrete shape test: for \(X\in\mathbb R^{B\times d}\),
\(b\in\mathbb R^d\), the framework-computed `b.grad` must equal `Z.grad.sum(axis=0)` exactly (not
`.mean(axis=0)`), independent of \(B\) — a one-line assertion that catches the single most common
broadcasting bug.

## 3.5 Gradient check via central finite differences

**Ontological type.** A numerical verification *protocol* — an independent, black-box estimator of
a directional derivative used as an oracle against which an analytic (reverse-mode) implementation
is compared. Not itself part of the differentiation formalism; a Cartesian-audit device (constitution
door ②: "if a claim can be checked by something that isn't me, it gets checked first").

**Obstruction.** A hand-written or hand-registered backward rule can be *wrong* — wrong transpose,
missing a summation at a fan-out point (§3.2, §3.4), off-by-one indexing — while still producing a
tensor of the correct shape and never raising an exception. Shape-correctness and absence of a
crash certify nothing about numerical correctness (an instance of the proxy-ledger law: "runs
without error" is not in the sound direction of "implements the intended map"). An independent,
implementation-agnostic estimate of the same quantity is required.

**Assumptions.** \(f:\mathbb R^n\to\mathbb R\) scalar, twice continuously differentiable in a
neighborhood of the test point \(\theta\) along the coordinate direction being probed (needed for
the Taylor-expansion error bound below); floating-point arithmetic with machine epsilon
\(\varepsilon_{\mathrm{machine}}\).

**Construction.** For each coordinate \(i\) (or a random subset, for large \(n\)):

\[
\frac{\partial f}{\partial \theta_i}(\theta)
\;\approx\;
\frac{f(\theta+\varepsilon e_i) - f(\theta-\varepsilon e_i)}{2\varepsilon}
=: g^{\mathrm{fd}}_i . \tag{3.5.1}
\]

**Step-by-step derivation — error decomposition and the optimal \(\varepsilon\).**
Taylor-expand both evaluations about \(\theta\) to third order along direction \(e_i\):

\[
f(\theta\pm\varepsilon e_i) = f(\theta) \pm \varepsilon f'(\theta) + \tfrac{\varepsilon^2}{2}
f''(\theta) \pm \tfrac{\varepsilon^3}{6} f'''(\xi_\pm),
\]

for some \(\xi_\pm\) between \(\theta\) and \(\theta\pm\varepsilon e_i\) (Lagrange remainder form).
Subtracting,

\[
f(\theta+\varepsilon e_i)-f(\theta-\varepsilon e_i)
= 2\varepsilon f'(\theta) + \tfrac{\varepsilon^3}{3}\big(\text{bounded 3rd-order terms}\big),
\]

so dividing by \(2\varepsilon\),

\[
g^{\mathrm{fd}}_i = f'(\theta) + O(\varepsilon^2). \tag{3.5.2}
\]

This is the **truncation error**: it shrinks as \(\varepsilon\to0\), favoring small
\(\varepsilon\). But floating-point evaluation of \(f\) carries an absolute error of order
\(\varepsilon_{\mathrm{machine}}\cdot|f(\theta)|\) (representation/rounding error per evaluation);
after dividing by \(2\varepsilon\), this becomes a **cancellation error** of order
\(\varepsilon_{\mathrm{machine}}/\varepsilon\), which *grows* as \(\varepsilon\to0\) — subtracting
two nearly equal floating-point numbers and dividing by a small number amplifies rounding noise.
The total error is bounded by (up to constants)

\[
\mathrm{Err}(\varepsilon) \;\approx\; C\varepsilon^2 + \frac{\varepsilon_{\mathrm{machine}}}{\varepsilon}. \tag{3.5.3}
\]

Minimizing over \(\varepsilon\): \(\dfrac{d}{d\varepsilon}\mathrm{Err} = 2C\varepsilon -
\varepsilon_{\mathrm{machine}}/\varepsilon^2 = 0 \Rightarrow \varepsilon^3 =
\varepsilon_{\mathrm{machine}}/(2C)\), i.e.

\[
\boxed{\varepsilon^\star = \Big(\frac{\varepsilon_{\mathrm{machine}}}{2C}\Big)^{1/3}
= O\big(\varepsilon_{\mathrm{machine}}^{1/3}\big).} \tag{3.5.4}
\]

**[D]**, verified symbolically (`sympy`): the stationary point of (3.5.3) is a minimum (positive
second derivative for \(\varepsilon>0\)), and its exact value is
\(\varepsilon^\star=\big(\varepsilon_{\mathrm{machine}}/(2C)\big)^{1/3}\). In IEEE double precision,
\(\varepsilon_{\mathrm{machine}}\approx 2.2\times10^{-16}\), so \(\varepsilon^\star \sim
10^{-16/3}\approx 10^{-5.3}\) up to the (\(O(1)\)) constant \(C\), which reproduces the
practically-quoted working range of \(10^{-5}\)–\(10^{-6}\) **[R]** (the exact constant \(C\), tied
to third-derivative magnitude and to \(|f(\theta)|\), is problem-dependent, so the specific digit
is calibrated, not derived).

**Relative error.** Compare against the analytic gradient \(g^{\mathrm{auto}}\) via

\[
\frac{\|g^{\mathrm{auto}}-g^{\mathrm{fd}}\|}{\max(1,\|g^{\mathrm{auto}}\|,\|g^{\mathrm{fd}}\|)}. \tag{3.5.5}
\]

The denominator's \(\max(1,\cdot)\) guards against division by a near-zero gradient norm inflating
the relative error into meaninglessness.

**Equivalent forms.** *Complex-step differentiation* (for real-analytic \(f\)):
\(f'(\theta)\approx \mathrm{Im}(f(\theta+i\varepsilon))/\varepsilon\), which has **no**
subtraction and hence no cancellation error, permitting \(\varepsilon\) as small as
\(10^{-100}\) — a strictly stronger oracle where applicable (requires \(f\) to admit a complex
extension, which most elementary tensor ops do) **[D]**, noted here as an equivalent-form upgrade
rather than derived in full.

**Invariances.** The optimal-\(\varepsilon\) trade-off (3.5.4) is a property of the finite-difference
estimator alone, independent of what \(f\) or \(\theta\) represent — it applies identically whether
checking a single linear layer or an entire training step's loss.

**Meaning.** Gradient check is a *local, numerical* falsification device: it tests only whether the
implemented backward pass agrees with the implemented forward pass's own local linearization. This
is the proxy-ledger direction that matters: **PROPERTY** wanted = "the backward implementation is
the true derivative of the intended objective." **PROXY** computed = "the backward implementation
agrees with a numerical derivative of *whatever forward function is actually coded*." The
implication only runs one way: passing the check certifies backward matches forward's math; it does
**not** certify that the forward math encodes the intended objective (masking, reduction, and data
semantics are entirely outside its scope, as the source explicitly notes).

**Boundary.** Requires \(f\) to be at least twice differentiable in a neighborhood of the probe
point along the tested direction; fails to certify anything at non-smooth points (ReLU kinks,
sampling ops) — the check itself may report a spuriously large mismatch there for reasons that are
correct (the true one-sided derivatives genuinely differ), not implementation bugs.

**Counterexample / failure signature.** A correct backward implementation of an *incorrect* loss —
e.g. a squared-error loss that silently omits a padding mask, or sums instead of means over a
variable-length batch — passes gradient check with numerically perfect agreement (both forward and
backward are internally self-consistent), while being semantically wrong for the intended training
objective. This is the concrete instance the source flags: gradient check verifies a *local
derivative relationship*, never the *objective's correctness*.

**Neighbors.** Unit testing more broadly; forward-mode AD as an independent *exact* (not
finite-difference) cross-check when available; complex-step differentiation; the two-layer worked
example of §3.3, whose analytic formulas (3.3.5)–(3.3.10) are exactly what gradient check is run
against in Gate A.

**Executable consequence.** Predicts a concrete pass/fail test used throughout Gate A: for every
hand-implemented backward rule, sample a handful of random directions, compute (3.5.1) with
\(\varepsilon\approx10^{-5}\)–\(10^{-6}\) in double precision, and require (3.5.5) below a threshold
such as \(10^{-5}\) **[R]** (threshold is calibrated per numerical regime, not derived); a failing
check localizes the bug to a specific op by bisecting the graph.

## 3.6 `detach`, `no_grad`, and `requires_grad`: three distinct controls on the credit graph

**Ontological type.** Three *graph-construction-policy* operators, not differentiation rules
themselves — they govern which nodes exist in the DAG that §3.2's reverse traversal walks, and
which leaves accumulate a cotangent once the traversal reaches them.

**Obstruction.** Not every value that flows forward should participate in the credit assignment
computed by `.backward()`: a target network's parameters (Chapter 10), a frozen pretrained
backbone, an exploration baseline, or simply the numerical value of the loss for logging, all need
to be *used* without contributing to, or without carrying, gradient information. Three distinct
mechanisms are needed because the point in the pipeline at which "stop tracking" should apply
differs: at a specific *tensor* mid-graph (`detach`), for an entire *block of forward computation*
(`no_grad`), or at a *leaf parameter*, permanently (`requires_grad=False`).

**Assumptions/Construction — precise semantics of each.**
- **`detach`**: given a tensor \(u\) that is a node in the graph, produces a new tensor \(u'\)
  sharing \(u\)'s underlying storage (same numerical values, same memory) but with **no** edge
  back into the graph that produced \(u\) — \(u'\) behaves as a fresh leaf with
  `requires_grad=False` by default, regardless of how \(u\) was produced. Any op downstream of
  \(u'\) will backpropagate cotangents only as far as \(u'\), never past it into \(u\)'s own
  history.
- **`no_grad`** (a dynamic/context-scoped switch): while active, forward ops do **not** record graph
  edges at all — every tensor produced inside the block is, structurally, a leaf with no history,
  as if every op inside had been followed by an implicit `detach`. This differs from `detach` in
  scope: `detach` acts on one already-existing tensor; `no_grad` prevents graph construction for an
  entire region of code, which is both cheaper (no graph metadata is ever allocated) and more
  robust against forgetting to detach an intermediate.
- **`requires_grad=False`** on a **leaf**: marks that leaf as not accumulating a `.grad` buffer.
  A propagation rule follows directly from (3.2.1)-style bookkeeping: **if every input to a
  primitive op has `requires_grad=False`, the op's output is also marked `requires_grad=False`**
  (there is nothing to differentiate with respect to along that path, so the framework need not
  build graph edges for it) — this is why freezing a backbone's leaves is sufficient to make the
  entire frozen subgraph gradient-free without any `no_grad` block, provided nothing downstream
  re-attaches a gradient-requiring tensor into that path.

**Step-by-step derivation of the failure mode: unbounded memory growth.**
Each graph node retains references to the tensors its backward rule will need (per §3.2's
"assumptions"). If a training loop accumulates a running scalar as `total_loss += loss` (a graph
tensor) rather than `total_loss += loss.item()` (a detached Python float) or `loss.detach()`, then
`total_loss` after \(t\) iterations is a node whose ancestor set includes **all** \(t\) prior
iterations' full computation graphs, because each `+=` is itself a graph-building op consuming the
previous `total_loss`. Since Python references keep these graphs alive (no garbage collection can
reclaim a still-referenced ancestor), peak memory grows **linearly in \(t\)** until either
`.backward()` is called (freeing the graph after use, by default) or the reference chain is broken
by detaching. This is a direct consequence of the construction rule above, not a separate
phenomenon.

**Equivalent forms.** `with torch.no_grad(): y = f(x)` is behaviorally equivalent to
`y = f(x).detach()` when `f` is a single traced call, but strictly better inside a loop or a large
block, since it never constructs the intermediate graph at all — an efficiency-equivalent, not
identical-cost, equivalence.

**Invariances.** The propagation rule ("all-inputs-frozen \(\Rightarrow\) output frozen") is
invariant to how deep or shallow the frozen subgraph is — freezing only the leaves of a backbone is
sufficient to freeze the entire backbone's output, with no need to mark every intermediate tensor.

**Meaning.** These three mechanisms are the concrete, implementation-level face of the same
concept used more abstractly elsewhere: a **stop-gradient** operator. The identical idea appears as
the target-network mechanism in Bellman-style bootstrapped value learning (Chapter 10, where the
bootstrap target must not backpropagate into the value network defining it — an unbounded regress
otherwise), and as the straight-through estimator in discrete-latent architectures (forward pass
uses a hard/discrete value; backward pass pretends, via a manual override, that the identity map was
used) — an explicit violation of §3.1's differentiability assumption, patched by declaring a
convention gradient **[R]** rather than deriving one.

**Boundary.** `detach` only severs the graph edge; it does **not** copy memory — mutating the
underlying storage of a detached tensor in-place can still corrupt the original tensor's cached
forward value if the two share storage and the original is still needed by a pending backward call,
reintroducing the aliasing failure mode of §3.2 through a different door.

**Counterexample / failure signature.** (i) Omitting `.detach()`/`.item()` on an accumulated
logging scalar inside a training loop is directly observable as **monotonically increasing GPU
memory usage across steps** within a single epoch, distinguishable from a genuine memory leak
elsewhere by the fact that it resets exactly at the next `.backward()`/`zero_grad()` boundary. (ii)
An incorrectly placed `detach` on a path that *should* carry gradient (e.g. inside a residual branch
that was meant to be trainable) silently zeroes out exactly that credit path while leaving the rest
of the network's gradients numerically plausible — a targeted instance of the general "credit path
silently severed" failure the source flags.

**Neighbors.** Truncated backpropagation through time (each truncation boundary is a `detach`);
target networks in bootstrapped value learning (Chapter 10); straight-through estimators for
discrete latents; stop-gradient tricks in self-supervised representation learning (e.g. Siamese-
network methods that detach one branch to avoid representational collapse) — an adjacency outside
these two chapters, noted for orientation only.

**Executable consequence.** Predicts a directly measurable diagnostic test: run \(N\) training
steps with intentionally un-detached loss accumulation and log peak allocated memory per step; the
curve should be linear in step count, resetting at the accumulation boundary — a reproducible,
timed-diagnosis exercise matching Gate A's "diagnose shape, aliasing, and graph-retention bugs."

---

# 4. Stochastic Optimization, Adam, and Stabilization

## 4.1 Minibatch SGD as an unbiased stochastic-approximation estimator

**Ontological type.** An *estimator* (the minibatch gradient \(g_t\), a random variable) embedded
inside a *stochastic-approximation recursion* (the parameter update \(\theta_{t+1}=\theta_t-\eta_t
g_t\)) — two distinct objects that are easy to conflate. The estimator's property (unbiasedness) is
a statement at fixed \(\theta_t\); the recursion's property (convergence) is a statement about the
entire trajectory.

**Obstruction.** The population risk \(\mathcal R(\theta) = \mathbb E_{z\sim q}\,\ell(\theta;z)\)
and its gradient \(\nabla\mathcal R(\theta)\) are intractable in general: \(q\) is unknown, and even
the empirical risk over \(n\) examples can be too expensive to differentiate exactly at every step
when \(n\) is large. A cheap, statistically faithful surrogate for \(\nabla\mathcal R(\theta)\),
computable from a small random sample, is required, together with an update rule whose long-run
behavior is not destroyed by using a noisy surrogate at every step instead of the exact gradient.

**Assumptions.**
- *Exchange of gradient and expectation*: \(\nabla_\theta \mathbb E_Z[\ell(\theta;Z)] =
  \mathbb E_Z[\nabla_\theta \ell(\theta;Z)]\). This is **not** automatic; the standard sufficient
  condition (differentiation under the integral sign, a form of the dominated convergence theorem)
  requires: \(\ell(\cdot;z)\) differentiable at \(\theta\) for (a.e.) \(z\), and there exists an
  integrable envelope \(M(z)\), independent of \(\theta\) in a neighborhood of the point of
  interest, with \(\|\nabla_\theta \ell(\theta;z)\|\le M(z)\) and \(\mathbb E_Z[M(Z)]<\infty\).
  Without such a bound, differentiating past a discontinuity or an unbounded family of gradients
  in \(\theta\) can make the exchange fail.
- Minibatch samples \(Z_{t,1},\dots,Z_{t,m}\) are i.i.d. draws from \(q\), independent across
  iterations \(t\) (sampling **with replacement** from the population, or, as an approximation,
  without-replacement sampling within an epoch when \(n\gg m\), flagged below as a boundary case).

**Construction.** The minibatch estimator

\[
g_t := \frac1m\sum_{i=1}^m \nabla_\theta \ell(\theta_t; Z_{t,i}), \tag{4.1.1}
\]

used inside the update \(\theta_{t+1} = \theta_t - \eta_t g_t\).

**Step-by-step derivation.**

*Unbiasedness.* By linearity of expectation and the i.i.d. assumption, conditioning on
\(\theta_t\) (equivalently, treating \(\theta_t\) as fixed since it is measurable with respect to
the history up to time \(t\)):

\[
\mathbb E[g_t\mid \theta_t]
= \frac1m\sum_{i=1}^m \mathbb E\big[\nabla_\theta \ell(\theta_t;Z_{t,i})\mid\theta_t\big]
= \frac1m\sum_{i=1}^m \nabla_\theta \mathcal R(\theta_t)
= \nabla_\theta \mathcal R(\theta_t), \tag{4.1.2}
\]

where the middle equality uses the exchange-of-gradient-and-expectation assumption applied to each
i.i.d. sample individually. **[D]**, conditional on the stated regularity assumption.

*Variance scaling with batch size.* Because the \(m\) summands are i.i.d. given \(\theta_t\), with
common variance \(\Sigma := \mathrm{Var}[\nabla_\theta\ell(\theta_t;Z)]\) (a covariance matrix; take
trace/norm for a scalar summary), the variance of a sample mean of \(m\) i.i.d. terms scales as
\(1/m\):

\[
\mathrm{Var}[g_t\mid\theta_t] = \frac{1}{m^2}\sum_{i=1}^m \mathrm{Var}[\nabla_\theta\ell(\theta_t;Z_{t,i})] = \frac{\Sigma}{m}. \tag{4.1.3}
\]

**[D]**, standard sample-mean variance reduction — this is the exact mechanism by which increasing
minibatch size \(m\) reduces gradient noise at the cost of \(m\times\) more per-step compute: a
compute/variance Pareto trade-off, not a free lunch.

*The Robbins–Monro conditions.* The classical stochastic-approximation step-size conditions

\[
\sum_t \eta_t = \infty, \qquad \sum_t \eta_t^2 < \infty \tag{4.1.4}
\]

have a structural reading: the first ensures the *cumulative* deterministic displacement
\(\sum_t \eta_t \|\nabla\mathcal R(\theta_t)\|\) is not bounded a priori, so the trajectory is not
prevented from reaching an arbitrarily distant minimizer purely by step sizes shrinking too fast;
the second ensures the cumulative *injected noise energy*, \(\sum_t \eta_t^2 \mathrm{Var}[g_t]\)
(using (4.1.3), this is \(\sum_t \eta_t^2 \mathrm{tr}(\Sigma)/m\), finite whenever \(\sum\eta_t^2\)
is finite and \(\Sigma\) is uniformly bounded), stays finite, which is what permits an
almost-sure convergence argument (via a supermartingale/Robbins–Siegmund-type argument) rather than
perpetual noise-driven jitter of the same order as the step size itself. This is a genuine classical
result **[D]** under its own assumptions (typically convexity or strong convexity of \(\mathcal R\),
plus the variance/regularity bounds above) — but as the source stresses, deep learning training
uses a **finite** horizon, **nonconvex** \(\mathcal R\), and near-universally augments the base
estimator with momentum and adaptive preconditioning (§4.2–4.3), none of which are covered by the
classical convex-\(\mathcal R\), infinite-horizon theorem. Citing (4.1.4) as *the* explanation for
why practitioners decay learning rates in deep learning is a category error: it identifies one
mathematical source of the decay intuition **[D, in its own restricted domain]**, not an empirical
account of why any particular decay schedule works for a transformer **[E]**.

**Equivalent forms.** Full-batch gradient descent is the \(m=n\) (deterministic, zero-variance)
limit of (4.1.1); "online" SGD is the \(m=1\) case. Unbiasedness in (4.1.2) holds for **every**
\(m\ge1\); only the variance (4.1.3) depends on \(m\) — an instructive separation, since it shows
increasing \(m\) purchases lower variance, not correctness the smaller-batch estimator lacked.

**Invariances.** Unbiasedness is invariant to the choice of \(m\) (any \(m\ge1\) gives an unbiased
estimator of the same population gradient); variance and per-step wall-clock cost are *not*
invariant to \(m\), both scaling monotonically with it (variance as \(1/m\), cost roughly linearly
in \(m\)) — a Pareto frontier, not a fixed relationship pinned down by (4.1.2) alone.

**Meaning.** A widely cited heuristic **[E, D5]** treats the SGD recursion as an Euler–Maruyama
discretization of a stochastic differential equation \(d\theta = -\nabla\mathcal R(\theta)\,dt +
\text{(noise)}\), connecting SGD's long-run behavior to Langevin-dynamics-style sampling arguments.
This connection requires additional regularity and small-step-size assumptions beyond (4.1.2)–
(4.1.3) to make precise, and is best treated as a suggestive analogy rather than a proven equivalence
for the finite-step, non-infinitesimal regime deep learning actually runs in — flagged explicitly
so it is not mistaken for a corollary of the unbiasedness derivation above.

**Boundary.** The exchange-of-gradient-and-expectation assumption can fail for losses built from
discontinuous or combinatorial intermediate maps (§3.1's boundary case reappears here, one layer up
the stack); the i.i.d. assumption is only approximately true for without-replacement epoch sampling
(technically the \(Z_{t,i}\) within an epoch are *exchangeable*, not independent, though the
approximation error vanishes as \(n/m\to\infty\)); the Robbins–Monro convergence guarantee itself
presumes convexity-type structure absent in deep networks, so its conclusion (a.s. convergence)
should not be imported wholesale.

**Counterexample / failure signature.** A schedule satisfying (4.1.4) exactly (e.g. \(\eta_t =
c/t\)) gives no guarantee whatsoever about nonconvex \(\mathcal R\) beyond the general
stochastic-approximation theory's much weaker nonconvex conclusions (convergence to a stationary
point, not a global or even good local minimum) — citing Robbins–Monro as if it certified "this
learning-rate schedule finds a good transformer" overstates what the theorem delivers; this
overstatement is exactly the failure mode this dossier's D/E separation exists to prevent.

**Neighbors.** Momentum (§4.2) and Adam (§4.3), both modifications of *how the estimator \(g_t\) is
used*, not of its unbiasedness; importance sampling as an alternative variance-reduction technique
that reweights rather than merely averages; control variates, of which the baseline subtraction in
Chapter 10 is a direct relative; the score-function estimator of Chapter 9, an unbiased estimator
for a structurally different (Regime B) quantity.

**Executable consequence.** Predicts two directly runnable checks: (a) averaging many independent
minibatch gradients \(g_t\) at a fixed \(\theta\) converges (in the Monte Carlo sense, as the number
of averaged draws grows) to the full-batch gradient at that \(\theta\) — a literal implementation
of (4.1.2)'s claim; (b) the empirical variance of \(g_t\) across independent minibatches, measured
at several batch sizes \(m\), should scale approximately as \(1/m\) per (4.1.3) — a log-log plot of
variance against \(m\) with slope \(\approx-1\) is the falsifiable prediction.

## 4.2 Momentum as an exponentially-weighted moving average, and its heavy-ball equivalent

**Ontological type.** A *linear filter* applied to the sequence of raw gradient estimates
\(g_t\), used as the descent direction in place of \(g_t\) itself; equivalently, once unrolled
against the parameter sequence, a *second-order linear recursion* on \(\theta_t\) — the discrete
analogue of a damped-oscillator ODE.

**Obstruction.** Raw SGD steps in the direction of a single noisy sample estimate \(g_t\); this
noise causes the trajectory to zig-zag, especially across directions of high curvature, and wastes
step budget re-correcting the same noise repeatedly instead of accumulating a persistent, denoised
signal. Momentum is a low-pass filter on \(g_t\) that both averages out zero-mean noise across
steps and changes the *deterministic* part of the dynamics (this second effect is not merely
filtering — see the stability analysis below).

**Assumptions.** \(\beta\in[0,1)\) a fixed decay coefficient; \(v_0 = 0\) (standard initialization,
producing the bias analyzed below); the sequence \(g_t\) is otherwise the estimator from §4.1.

**Construction.**

\[
v_t = \beta v_{t-1} + (1-\beta) g_t, \qquad \theta_{t+1} = \theta_t - \eta v_t. \tag{4.2.1}
\]

**Step-by-step derivation — unrolling to an EMA.** By induction on \(t\), with gradients indexed
from \(k=1\) and base case \(v_0=0\) (the empty sum):

\[
v_t = (1-\beta)\sum_{k=1}^t \beta^{t-k} g_k. \tag{4.2.2}
\]

*Inductive step:* assume (4.2.2) holds at \(t-1\). Then \(v_t = \beta v_{t-1} + (1-\beta)g_t =
\beta(1-\beta)\sum_{k=1}^{t-1}\beta^{t-1-k}g_k + (1-\beta)g_t = (1-\beta)\sum_{k=1}^{t-1}
\beta^{t-k}g_k + (1-\beta)g_t = (1-\beta)\sum_{k=1}^{t}\beta^{t-k}g_k\), closing the induction.
This confirms \(v_t\) is an **exponentially-weighted moving average** of the entire gradient
history, with the most recent gradient weighted \((1-\beta)\) and geometrically decaying weight on
older gradients.

**Weight normalization and the initialization-bias boundary.** The weights sum to
\((1-\beta)\sum_{k=1}^t\beta^{t-k} = (1-\beta)\cdot\frac{1-\beta^{t}}{1-\beta} = 1-\beta^{t}\),
which is **strictly less than \(1\) for finite \(t\)** and approaches \(1\) only as \(t\to\infty\).
This is *exactly* the same bias factor Adam corrects (§4.3, with \(1-\beta_1^{t}\)): raw \(v_t\)
under-weights the true average early in training by a factor of \(1-\beta^{t}<1\); the plain
momentum recursion (4.2.1), as commonly implemented, does not always apply a matching bias
correction — this varies by framework/library convention **[R]**, and is exactly the kind of
detail that must be checked against the specific implementation rather than assumed.

**Equivalent forms — the heavy-ball rewriting.** Substitute \(v_{t-1} = -(\theta_t-\theta_{t-1})/\eta\)
(from the update rule applied one step earlier) into (4.2.1) and then into the update for
\(\theta_{t+1}\):

\[
\theta_{t+1} = \theta_t - \eta\Big[\beta\cdot\Big({-}\tfrac{\theta_t-\theta_{t-1}}{\eta}\Big)
+ (1-\beta)g_t\Big]
= \theta_t + \beta(\theta_t-\theta_{t-1}) - \eta(1-\beta)g_t. \tag{4.2.3}
\]

**[D]**, verified symbolically (the algebraic residual between the direct expansion of (4.2.1)–
(4.2.1) and the right-hand side of (4.2.3) is identically zero). This is exactly the classical
**heavy-ball** / Polyak momentum form, \(\theta_{t+1}=\theta_t - \eta_{\mathrm{eff}} g_t +
\beta(\theta_t-\theta_{t-1})\), with effective step size \(\eta_{\mathrm{eff}} := \eta(1-\beta)\).
The EMA form (4.2.1) and the heavy-ball form (4.2.3) are the *same* recursion under this
reparameterization — a genuine equivalent-forms fact, not a coincidence of notation, and it
identifies exactly which combination of \((\eta,\beta)\) in the EMA parameterization controls the
"true" step size in the classical form.

**Invariances/stability — full derivation.** Consider the local quadratic model
\(f(\theta)=\tfrac12 a\theta^2\) (\(a>0\) a curvature scalar; this is the 1-D idealization used to
analyze stability near a minimum), so \(g_t = a\theta_t\). Substituting into (4.2.3):

\[
\theta_{t+1} = \big(1+\beta-\eta_{\mathrm{eff}}a\big)\theta_t - \beta\,\theta_{t-1}. \tag{4.2.4}
\]

This is a linear, constant-coefficient second-order recurrence; its solutions are governed by the
characteristic polynomial (substitute \(\theta_t = r^t\)):

\[
r^2 - \big(1+\beta-\eta_{\mathrm{eff}}a\big) r + \beta = 0. \tag{4.2.5}
\]

Write \(p := 1+\beta-\eta_{\mathrm{eff}}a\), \(q:=\beta\). The recursion converges to \(0\) (i.e. is
stable) iff both roots of \(r^2-pr+q=0\) lie strictly inside the unit disk, whose Schur–Cohn/Jury
conditions for a real monic quadratic are \(|q|<1\) and \(|p|<1+q\). The first is automatic since
\(\beta\in[0,1)\). The second, solved for \(\eta_{\mathrm{eff}}\) (verified symbolically: the
boundary \(p=1+q\) gives \(\eta_{\mathrm{eff}}=0\), and the boundary \(p=-(1+q)\) gives
\(\eta_{\mathrm{eff}} = 2(1+\beta)/a\)), yields the stability window

\[
\boxed{0 < \eta_{\mathrm{eff}}\, a < 2(1+\beta)
\quad\Longleftrightarrow\quad
0 < \eta(1-\beta)\,a < 2(1+\beta).} \tag{4.2.6}
\]

**[D]**, exact on the quadratic model, symbolically verified. This recovers plain gradient
descent's classical stability bound \(0<\eta a<2\) at \(\beta=0\), and shows momentum both *shrinks*
the effective step (\(\eta_{\mathrm{eff}}=\eta(1-\beta)<\eta\)) and *widens* the allowed range of
that effective step (factor \(1+\beta>1\) on the right) — the two effects partially offset, and
whether momentum permits a larger *nominal* \(\eta\) than plain SGD for the same curvature depends
on exactly this trade-off, not on intuition alone. This is a **local** (quadratic-model) result; its
transfer to real, non-quadratic, non-convex loss landscapes is a heuristic guide to *why* momentum
can either stabilize or destabilize, not a global stability certificate **[D on the model, E as a
guide to practice]**.

**Meaning.** Two simultaneously valid readings, both correct and non-competing: (i)
signal-processing — (4.2.2) is literally a low-pass FIR-like filter (infinite impulse response, in
fact, since it's a recursive/geometric-weight filter) applied to the noisy gradient sequence, with
characteristic averaging window \(\sim 1/(1-\beta)\) steps (the point at which the geometric weight
\(\beta^{k}\) has decayed by a factor \(1/e\), i.e. \(k\approx 1/(1-\beta)\) for \(\beta\) close to
\(1\)); (ii) dynamical-systems — (4.2.3)/(4.2.4) is a damped second-order recursion, the discrete
analogue of a mechanical system with inertia and friction, which is why momentum-based trajectories
can overshoot and oscillate around a minimum in a way plain (first-order) gradient descent cannot.

**Boundary.** The stability analysis (4.2.6) is local and quadratic; near saddle points, in
directions of negative curvature, or far from any local quadratic regime, the analysis does not
directly transfer. The bias in \(v_t\) (weights summing to \(1-\beta^{t+1}<1\)) is most severe at
small \(t\), exactly analogous to — and the direct conceptual ancestor of — the bias corrected
explicitly in Adam.

**Counterexample / failure signature.** Choosing \(\eta,\beta\) outside window (4.2.6) for a given
local curvature \(a\) produces a trajectory whose deviation from the minimum **grows** geometrically
rather than decaying — directly observable as diverging or persistently oscillating loss on a toy
quadratic objective, a reproducible, code-checkable instance of instability distinct from the
"good" oscillation that a well-tuned momentum trajectory exhibits transiently near convergence.

**Neighbors.** Nesterov accelerated gradient (evaluates the gradient at the momentum-extrapolated
point \(\theta_t+\beta(\theta_t-\theta_{t-1})\) rather than at \(\theta_t\) itself — a distinct,
though closely related, update, not derived here); Adam (§4.3), which layers a second-moment-based
per-coordinate preconditioner *on top of* an EMA of the gradient that is structurally identical to
\(m_t\) below; the SDE/Langevin heuristic view of §4.1.

**Executable consequence.** Predicts a directly runnable stability experiment: fix a 1-D quadratic
\(f(\theta)=\tfrac12 a\theta^2\), sweep \((\eta,\beta)\), and verify empirically that divergence
onsets exactly at the boundary \(\eta(1-\beta)a = 2(1+\beta)\) predicted by (4.2.6) — a clean,
falsifiable numeric test connecting a closed-form derivation directly to an executable script.

## 4.3 Adam: bias-corrected first- and second-moment estimation as a diagonal preconditioner

**Ontological type.** An *adaptive, per-coordinate step-size method*: a first-moment EMA
(structurally identical to momentum's \(v_t\) above, renamed \(m_t\)) combined with a second-moment
(uncentered) EMA \(v_t\) that constructs a diagonal preconditioner, both bias-corrected for their
shared initialization-at-zero artifact.

**Obstruction.** A single global step size \(\eta\), whether or not filtered by momentum, applies
the same scale to every coordinate of \(\theta\), even though different coordinates can have very
different characteristic gradient magnitudes and local curvature (e.g. embedding-table rows touched
rarely vs. dense-layer weights touched every step). Computing the true (possibly huge, dense)
curvature matrix to correct for this is intractable at scale; a cheap, purely first-order,
diagonal, adaptively-estimated proxy for per-coordinate scale is needed instead.

**Assumptions.** \(\beta_1,\beta_2\in[0,1)\); \(m_0=v_0=0\); iterations indexed \(t=1,2,\dots,T\)
(this specific indexing convention, matching the original Adam paper, is what makes the derived
bias-correction exponents below match the source exactly — a different starting index changes the
exponent by one, a genuine off-by-one hazard worth flagging explicitly as an implementation
boundary). The bias-correction derivation additionally assumes a **local stationarity
approximation**: \(\mathbb E[g_k] \approx g\) (a constant) for all \(k\) within the effective
averaging window up to \(t\) — an approximation, not an identity, whose accuracy degrades whenever
the true gradient mean is changing quickly (precisely the regime addressed by warmup, §4.5).

**Construction.**

\[
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad
v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2, \tag{4.3.1}
\]

(the square in \(v_t\) is elementwise — an *uncentered* second moment, i.e. a raw mean-square, not
a variance), followed by bias correction and the update

\[
\widehat m_t = \frac{m_t}{1-\beta_1^t}, \qquad \widehat v_t = \frac{v_t}{1-\beta_2^t},
\qquad
\theta_{t+1} = \theta_t - \eta\,\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}. \tag{4.3.2}
\]

**Step-by-step derivation — the bias-correction formula, in full.**
By the same induction as (4.2.2) but now indexed from \(k=1\) (matching the stated convention):

\[
m_t = (1-\beta_1)\sum_{k=1}^t \beta_1^{t-k} g_k. \tag{4.3.3}
\]

Take expectations and invoke the stationarity approximation \(\mathbb E[g_k]\approx g\) for all
\(k\le t\):

\[
\mathbb E[m_t] \approx (1-\beta_1)\, g \sum_{k=1}^t \beta_1^{t-k}
= (1-\beta_1)\,g \sum_{j=0}^{t-1}\beta_1^{j}
\quad (j := t-k). \tag{4.3.4}
\]

The geometric sum evaluates, for \(\beta_1\neq1\), to \(\sum_{j=0}^{t-1}\beta_1^j =
\dfrac{1-\beta_1^t}{1-\beta_1}\) (symbolically verified). Substituting into (4.3.4), the
\((1-\beta_1)\) factors cancel exactly:

\[
\boxed{\mathbb E[m_t] \approx (1-\beta_1^t)\,g.} \tag{4.3.5}
\]

**[D]**, exact given the stationarity approximation — matching the source's stated result exactly
under the \(t=1,\dots\) indexing convention. Dividing by \((1-\beta_1^t)\) as in (4.3.2) therefore
gives \(\mathbb E[\widehat m_t]\approx g\): an (approximately, under stationarity) **unbiased**
estimate of the current gradient mean, recovering exactly the same normalization that fixes plain
momentum's bias noted in §4.2. The identical computation with \(g_k^2\) in place of \(g_k\) and
\(\beta_2\) in place of \(\beta_1\) gives \(\mathbb E[v_t]\approx(1-\beta_2^t)\,\mathbb E[g^2]\),
justifying \(\widehat v_t\) symmetrically.

**Equivalent forms.** Dropping bias correction and the first-moment term recovers **RMSProp**
(\(v_t\) only, used directly as \(\theta_{t+1}=\theta_t-\eta g_t/(\sqrt{v_t}+\epsilon)\)) — Adam is,
structurally, "RMSProp's per-coordinate normalization applied to a momentum-filtered numerator,
with both moments bias-corrected." **AdamW** factors weight decay *outside* the adaptive-step
computation (\(\theta_{t+1} = \theta_t - \eta\big(\widehat m_t/(\sqrt{\widehat v_t}+\epsilon) +
\lambda\theta_t\big)\) rather than folding an \(\ell_2\) penalty into \(g_t\) before the adaptive
rescaling) — a design choice with real consequences (Chapter 2's MAP/weight-decay analysis assumed
the penalty acts directly and isotropically on \(\theta\); routing it through Adam's per-coordinate
denominator instead un-does that isotropy) **[R/E]**, not derived further here. The placement of
\(\epsilon\) (inside vs. outside the square root) is a further **[R]** implementation variant with
distinct near-zero-\(\widehat v_t\) numerical behavior.

**Invariances.** Unlike the coordinate-free chain rule of §3.1, Adam's update is **not**
coordinate-invariant: the diagonal preconditioner \(1/(\sqrt{\widehat v_t}+\epsilon)\) applies a
*different* scale to each coordinate based on that coordinate's own squared-gradient history, so an
orthogonal reparameterization of \(\theta\) that mixes coordinates changes which per-coordinate
statistics apply and, in general, changes the resulting trajectory — a genuine broken invariance,
not a technicality, and the precise sense in which Adam is *not* a natural-gradient method (a true
natural/Newton-type method uses a metric that transforms covariantly under reparameterization).

**Meaning.** A widely repeated **[D4/E]** folklore justification treats \(v_t\) as an approximation
to the diagonal of the Fisher information matrix, on the grounds that the uncentered second moment
of the score function equals the Fisher information *under a correctly specified model* (a
classical identity from statistical theory, itself a nontrivial **[D]** fact requiring the model to
be correctly specified and evaluated at the true parameter). Adam's \(v_t\) is a temporally
smoothed, diagonal, uncentered second moment of the *training-loss* gradient (not the score of a
correctly specified generative model in general), so calling Adam an "approximate natural gradient
method" is a suggestive analogy at best, not a theorem — flagged explicitly at the level of
confidence the claim actually supports.

**Boundary.** The unbiasedness derivation (4.3.5) rests on the stationarity approximation
\(\mathbb E[g_k]\approx g\) over the recent window; this degrades precisely when gradients are
trending quickly — early in training, immediately after a loss spike, or under aggressive learning-
rate changes — which is exactly the regime warmup (§4.5) is designed to protect. The empirical claim
"Adam outperforms SGD for training Transformers" **[E]** is not implied by (4.3.1)–(4.3.5); those
equations only establish what the estimator *is* and that it is (approximately) unbiased, not that
it yields faster or more reliable optimization for any particular architecture or task.

**Counterexample / failure signature.** If a coordinate's true gradient is persistently near zero
for an extended stretch, \(\widehat v_t\) for that coordinate shrinks toward \(0\); the update
\(\eta\,\widehat m_t/(\sqrt{\widehat v_t}+\epsilon)\) then divides a (possibly still nonzero, noisy)
numerator by a near-vanishing denominator, amplifying noise into an anomalously large step for that
single coordinate — a documented, empirically observed **[E]** Adam instability mode. Concrete
diagnostic: log the per-coordinate effective update magnitude \(\eta\,\widehat m_t/(\sqrt{\widehat
v_t}+\epsilon)\) across training; a sudden spike isolated to a small number of coordinates is the
failure signature, directly traceable to this mechanism.

**Neighbors.** RMSProp (the \(v_t\)-only ancestor); AdaGrad (a *cumulative*, not exponentially
decaying, second-moment accumulator — a different object with a different tail behavior, monotone
non-increasing effective step size); Momentum (§4.2, whose \(m_t\) recursion is mathematically
identical up to the bias correction); natural gradient / K-FAC (curvature-aware alternatives that
restore the coordinate-invariance Adam lacks, at much higher per-step cost); memory-efficient
descendants (Adafactor, Lion) noted only as adjacency, not derived.

**Executable consequence.** Predicts a directly runnable comparison: implement Adam with and
without bias correction on a toy quadratic and log the effective update norm at \(t=1,2,3,\dots\);
the uncorrected version should show anomalously *small* early steps (since \(m_1,v_1\) start from
zero and are diluted by the \((1-\beta_1),(1-\beta_2)\) factors without compensation), while the
corrected version's early steps should match the scale predicted by the exact \(t=1\) computation
in §4.5 below — a concrete, numerically checkable prediction distinguishing the two variants.

## 4.4 Global-norm gradient clipping

**Ontological type.** A `REGULATE`-slot operator (in the typed design grammar's \(\mathsf G\) slot)
acting on the **already-computed** credit estimate \(g\) — a post-hoc, deterministic rescaling of
the gradient vector, not a modification of the loss, the forward graph, or any backward rule.

**Obstruction.** Heavy-tailed or bursty gradient norms — from a single anomalous minibatch, a
transient loss spike, or exploding intermediate activations in deep or recurrent architectures —
can produce a single catastrophic update that destabilizes an otherwise well-behaved trajectory.
Bounding step *magnitude* while leaving step *direction* untouched addresses this without discarding
the (usually still informative) direction of the estimate.

**Assumptions.** \(g\) denotes the full gradient vector concatenated across **all** parameters
(the "global" in global-norm clipping — contrasted below against per-tensor variants); \(c>0\) a
fixed norm threshold; \(\epsilon>0\) a small constant guarding division when \(\|g\|_2\approx0\).

**Construction.**

\[
\widetilde g = g\cdot\min\!\Big(1,\ \frac{c}{\|g\|_2+\epsilon}\Big). \tag{4.4.1}
\]

**Step-by-step derivation.**
*Direction preservation:* the scalar factor \(\min(1,c/(\|g\|_2+\epsilon))\) is strictly positive
(both arguments of the min are positive), so \(\widetilde g\) is a positive scalar multiple of
\(g\); hence \(\widetilde g\) and \(g\) point in exactly the same direction whenever \(g\neq0\)
(cosine similarity exactly \(1\)).

*Norm bound:* case split. If \(\|g\|_2 \le c\) (ignoring the negligible \(\epsilon\) shift), then
\(c/(\|g\|_2+\epsilon) \gtrsim 1\), the \(\min\) selects \(1\), and \(\widetilde g = g\)
unchanged — no clipping occurs below threshold. If \(\|g\|_2>c\), the \(\min\) selects
\(c/(\|g\|_2+\epsilon)<1\), giving \(\|\widetilde g\|_2 = \|g\|_2\cdot
\dfrac{c}{\|g\|_2+\epsilon} = c\cdot\dfrac{\|g\|_2}{\|g\|_2+\epsilon} < c\), so in both cases
\(\|\widetilde g\|_2\le c\), with equality only in the idealized \(\epsilon\to0\) limit.

*Equivalence to Euclidean projection.* Compare (4.4.1) against the closed-form Euclidean projection
of \(g\) onto the closed ball \(\{v:\|v\|_2\le c\}\), which is \(\Pi_c(g) = g\) if \(\|g\|_2\le c\),
else \(\Pi_c(g)=c\,g/\|g\|_2\). Both branches of the case split above match \(\Pi_c(g)\) exactly
(up to the \(\epsilon\)-regularized denominator in the second branch, a numerical-safety
perturbation, not a structural difference) — verified numerically for representative cases
(\(\|g\|_2\in\{0.5,1,2\}\) at \(c=1\), all matching to \(10^{-6}\)). **[D]**: global-norm gradient
clipping **is** the Euclidean projection onto the closed \(\ell_2\)-ball of radius \(c\).

**Equivalent forms.** *Per-tensor clipping* (apply (4.4.1) independently to each parameter tensor's
own sub-gradient, rather than to the single concatenated global vector) is a genuinely different
algorithm: it bounds each tensor's norm separately rather than the aggregate, changing which
directions get attenuated when only a subset of tensors have anomalously large gradients.
*Clipping by value* (elementwise \(\mathrm{clip}(g_i,-c,c)\)) is geometrically a **box** projection
rather than a **ball** projection — it does not preserve direction in general and is a distinct
object from (4.4.1), despite the shared name "clipping."

**Invariances.** \(\widetilde g\) is direction-preserving relative to \(g\) (as derived above) but
this is a property of a single, fixed \(g\); when \(g=g_t\) is itself a random minibatch estimator
(§4.1), the clipping map is a **nonlinear** function of that random variable, and nonlinear
functions of a random variable do not commute with expectation in general (Jensen-type reasoning):
\(\mathbb E[\widetilde g_t] \ne \min\!\big(1, c/\|\mathbb E[g_t]\|_2\big)\cdot \mathbb E[g_t]\) in
general **[D8]**, so clipping introduces a genuine, generally nonzero bias relative to the
population gradient direction/magnitude relationship established in §4.1 — clipping is therefore
correctly described, as the source states, as changing the estimator, not merely bounding its
occasional outputs.

**Meaning.** Since Euclidean projection onto a convex set is a classical **nonexpansive** (\(1\)-
Lipschitz) map — \(\|\Pi_c(u)-\Pi_c(v)\|\le\|u-v\|\) for any \(u,v\) — clipping cannot *increase*
the distance between two gradient estimates it is applied to. This gives a principled, convex-
analysis-grounded account of why clipping helps stabilize optimization: it caps how far a single
anomalous sample's estimate can push the trajectory relative to a typical sample's estimate,
without needing to diagnose the anomaly's cause.

**Boundary.** The threshold \(c=1.0\) is a common convention **[R]**, with no derivation
establishing it as optimal or even generally preferable to another value; it must be tuned per
model/task. More substantively: clipping can **mask**, rather than resolve, an underlying source of
instability (bad initialization, too-high base learning rate, a data or normalization bug producing
persistently huge raw gradients) — if the *pre-clip* norm is exploding every step, the clipped
*direction* may still be informative, but the true diagnostic signal (the raw norm itself) is
discarded from the optimizer's view, so the underlying pathology can silently persist and continue
to degrade the parameter trajectory even while the *post-clip* loss curve looks superficially
smooth.

**Counterexample / failure signature.** Logging the fraction of steps whose pre-clip norm exceeds
\(c\): a persistently high fraction (rather than an occasional spike) is the concrete, monitorable
signature that clipping is compensating for a systematic instability rather than an occasional
outlier — precisely the diagnostic the boundary condition above predicts should exist.

**Neighbors.** PPO's probability-ratio clipping (Chapter 11) — same `REGULATE` slot in the typed
grammar, same English word "clipping," but an **ontologically distinct** object: PPO clips a
*probability ratio* to enforce an approximate trust region on a *policy update*, not a gradient
*norm* — a disambiguation worth stating explicitly given the shared terminology; weight/activation
normalization (a forward-pass-side variance control, contrasted with clipping's backward-pass-side
control); adaptive/per-layer clipping variants (AGC); nonexpansive-projection theory in convex
optimization more broadly.

**Executable consequence.** Predicts two runnable tests: (a) construct an artificially large
(e.g. adversarially scaled) gradient, apply (4.4.1), and verify cosine similarity to the unclipped
gradient is \(\approx1\) while the clipped norm is \(\le c\); (b) log the fraction-of-steps-clipped
metric over a training run as a standard monitoring signal, predicting it should be low and episodic
in a healthy run and persistently high in an unstable one.

## 4.5 Warmup and initialization as variance control

**Ontological type.** A `REGULATE`-slot schedule on the learning rate \(\eta_t\) (warmup) and a
`Construction`-time choice of weight-initialization variance (init) — two mechanisms, unified here
because both exist to keep a *signal's variance* controlled while it is propagated through many
composed stages, either forward through depth (init) or across the accumulation of early stochastic
updates (warmup).

**Obstruction.** Multiple, independent failure channels are active simultaneously at the start of
training: (1) gradient/activation statistics have not yet stabilized around any consistent scale;
(2) Adam's bias-corrected moment estimates are themselves extremely high-variance at small \(t\)
(derived below); (3) certain normalization/residual placements produce architecture-dependent large
initial gradient scales. A single scalar schedule \(\eta_t\) is used pragmatically to hedge against
all three without first having to diagnose which one dominates for a given architecture.

**Assumptions.** The three explanations are not mutually exclusive and are not claimed to have a
common derivation; the schedule *shape* (linear warmup, then cosine/inverse-sqrt/constant decay) is
treated here as a hyperparameter choice **[R]**, not derived.

**Step-by-step derivation — explanation (2), made precise and exact at \(t=1\).**
This is the one warmup explanation admitting a fully explicit, checkable derivation rather than a
qualitative argument, and it follows directly from §4.3's bias-correction formula. At \(t=1\), with
\(m_0=v_0=0\):

\[
m_1 = (1-\beta_1) g_1, \qquad v_1 = (1-\beta_2) g_1^2.
\]

Bias-correcting using (4.3.2) with \(t=1\):

\[
\widehat m_1 = \frac{m_1}{1-\beta_1} = g_1, \qquad \widehat v_1 = \frac{v_1}{1-\beta_2} = g_1^2. \tag{4.5.1}
\]

**[D]**, exact algebraic cancellation, symbolically verified. The bias-corrected first step is
therefore

\[
\theta_2 = \theta_1 - \eta\,\frac{g_1}{\sqrt{g_1^2}+\epsilon}
= \theta_1 - \eta\cdot\mathrm{sign}(g_1)\cdot\frac{1}{1+\epsilon/|g_1|}
\;\approx\; \theta_1 - \eta\cdot\mathrm{sign}(g_1) \quad\text{whenever } |g_1|\gg\epsilon. \tag{4.5.2}
\]

This is a striking, exactly derivable consequence: **Adam's very first bias-corrected step has
magnitude \(\approx\eta\), essentially independent of the true magnitude of \(g_1\)** — because at
\(t=1\) the bias-corrected second-moment estimate is an *exact single-sample* estimate of
\(g_1^2\), so the ratio \(\widehat m_1/\sqrt{\widehat v_1}\) collapses to \(\mathrm{sign}(g_1)\)
regardless of scale. This gives a precise mechanism, not a hand-wave, for why an un-warmed-up
\(\eta\) forces a step of size \(\approx\eta\) on the very first update no matter how large or small
the actual gradient happened to be — the failure channel warmup's "Adam moment" explanation is
pointing at. As \(t\) grows and the averaging window fills with more (differing) samples, this exact
scale-invariance dilutes toward the more familiar, better-conditioned adaptive behavior, but the
effect is present, unmitigated, at exactly the steps a schedule-free run would otherwise take with
full-magnitude \(\eta\).

**Construction/derivation — initialization as the same variance-control logic, applied forward.**
Consider a single linear layer \(z=Wx\) with \(W_{kj}\) i.i.d., mean \(0\), variance \(\sigma^2\),
independent of \(x\), whose components are themselves mean \(0\), variance \(\sigma_x^2\), and
\(x\) independent of \(W\). For a fixed output coordinate \(k\), \(z_k=\sum_{j=1}^{d}W_{kj}x_j\)
is a sum of \(d\) (fan-in) independent, mean-zero terms, so by additivity of variance for
independent summands,

\[
\mathrm{Var}(z_k) = \sum_{j=1}^d \mathrm{Var}(W_{kj}x_j) = \sum_{j=1}^d \sigma^2\sigma_x^2 = d\,\sigma^2\sigma_x^2. \tag{4.5.3}
\]

**[D]**, exact given the stated independence/moment assumptions (no nonlinearity yet). Requiring the
output variance to match the input variance, \(\mathrm{Var}(z_k)=\sigma_x^2\), forces

\[
\boxed{\sigma^2 = \frac{1}{d}} \tag{4.5.4}
\]

— the (fan-in) Xavier/Glorot-style initialization variance. If a ReLU nonlinearity follows,
\(y=\max(0,z)\), and \(z\) is symmetric about \(0\) (true at initialization under the assumptions
above), then \(\mathbb E[y^2] = \tfrac12\mathbb E[z^2]\) (exactly half the mass survives the
truncation for a symmetric distribution), so matching the second moment \(\mathbb E[y^2]=\sigma_x^2\)
(the criterion He/Kaiming actually impose — post-ReLU \(y\) is not mean-zero, so this is \(\mathbb E[y^2]\),
not \(\mathrm{Var}(y)\)) requires compensating by a factor of \(2\), giving \(\sigma^2=2/d\), the He/Kaiming initialization variance
**[D]**, given the same assumptions plus symmetry of \(z\) at initialization.

**Compounding across depth — the shared failure mechanism.** If instead \(\sigma^2 = c/d\) for some
\(c\ne1\) (the "correct" constant per (4.5.4)/He), then after \(L\) composed layers of this same
form, the per-layer variance ratio \(c\) compounds multiplicatively:
\(\mathrm{Var}_L \approx c^L\cdot \mathrm{Var}_0\) — **exponential in depth** whenever \(c\ne1\).
This is the exact, derivable mechanism behind vanishing (\(c<1\)) or exploding (\(c>1\)) activations
and gradients in deep networks **[D]**, given the iid/independence chain of assumptions above; the
same compounding logic, applied to the covariance structure of gradient statistics across the
initial training steps rather than across depth, is the informal but structurally analogous argument
behind warmup explanation (3) (signal-propagation-driven large initial gradient scale, which is
architecture- and normalization-placement-dependent, hence marked **[E]** rather than derived here
in general).

**Equivalent forms.** Common warmup shapes — linear ramp to a peak \(\eta\) followed by constant,
cosine, or inverse-square-root decay (the original Transformer schedule) — are interchangeable
**[R]** recipe choices; none is singled out by the derivations above, which only establish that
*some* form of early-step attenuation addresses a real, derivable mechanism (4.5.2), not which
specific shape is best.

**Invariances.** This is the object in the chapter about which the *least* universality can be
claimed: unlike (4.2.6)'s exact stability window or (4.3.5)'s exact bias-correction identity,
warmup's necessity, optimal length, and schedule shape are explicitly **[E]** — architecture-,
optimizer-, and scale-dependent empirical regularities, not consequences of a single universal
theorem. This absence of invariance is itself the epistemically correct conclusion, matching the
source's explicit caveat, and is included as a deliberate contrast to the preceding, more rigid
objects in this chapter.

**Meaning.** Both halves of this section answer the same question — "how do you keep a quantity's
*variance* from drifting uncontrollably as it passes through many composed stages?" — for two
different notions of "stage": layers in depth (init) and steps in early optimization time (warmup).
Recognizing them as one recurring pattern, rather than two unrelated tricks, is exactly the
ontological-map orientation this atlas is designed to produce.

**Boundary.** The initialization-variance argument (4.5.3)–(4.5.4) is a **forward-pass, at-
initialization-only** analysis: it says nothing about how variance behaves after weights become
correlated with the data through learning (the iid-weights assumption is only true at \(t=0\)).
Warmup's exact derivation (4.5.1)–(4.5.2) is specific to Adam's particular bias-correction
formula and does not directly transfer, without re-derivation, to plain SGD or SGD+momentum, whose
early-step behavior follows a different (and, per §4.2's boundary note, not always bias-corrected)
mechanism.

**Counterexample / failure signature.** Without correct init scaling, activation variance measured
layer-by-layer at initialization should show geometric growth or decay consistent with \(c^L\)
(directly measurable by logging per-layer activation variance on a freshly initialized, untrained
network) — a concrete, checkable instance of (4.5.4)'s compounding argument. Without warmup,
logging the per-coordinate update magnitude at \(t=1\) on an Adam-trained network should show
values clustering near \(\eta\) regardless of the corresponding \(|g_1|\), matching (4.5.2)'s exact
prediction, and distinguishing this specific failure mode from the more diffuse, architecture-
dependent "signal propagation" explanation.

**Neighbors.** Batch/layer normalization — a variance-control mechanism active *throughout*
training, not only at initialization, and therefore a complementary rather than competing
mechanism; residual connections — change the effective per-layer scaling factor in the depth-
compounding argument (4.5.4)'s extension, since a residual branch adds rather than multiplies
signal across depth; Adam's bias correction (§4.3), whose exact \(t=1\) computation is reused
directly above; the Robbins–Monro step-size conditions (§4.1) — worth explicitly contrasting,
since both concern the schedule of \(\eta_t\) but at *opposite ends* of training and for *opposite
reasons*: warmup addresses the early steps being too large *relative to the moment estimates'
own reliability*, while Robbins–Monro-style decay addresses the *later* steps needing to shrink for
the trajectory to settle — conflating the two, or citing one to justify the other, is a category
error the source explicitly guards against.

**Executable consequence.** Predicts: (a) a per-layer activation-variance measurement at
initialization scaling as \(c^L\) for deliberately mis-scaled \(\sigma^2=c/d\), directly testable by
sweeping \(c\) and \(L\) on a freshly initialized MLP with no training; (b) the exact
\(t=1\) Adam update-magnitude prediction (4.5.2), testable by logging \(|\Delta\theta|\) at the
very first optimizer step across many random initializations and confirming clustering near
\(\eta\) independent of \(|g_1|\); (c) an **[E]**, architecture-dependent, falsifiable prediction
that disabling warmup is more forgiving on a pre-LN than a post-LN deep Transformer, offered here
explicitly flagged as empirical rather than derived, to be tested rather than assumed.

---

**Chapter summary — what carried over from Part 1, what is new.** Part 1 fixed *what* is being
minimized (population/empirical risk, KL-equivalent losses). This part fixed *how*: reverse-mode AD
computes the gradient of that objective by pulling a cotangent back through the forward computation
graph (§3.1–3.4), an implementation is checked against an independent numerical oracle (§3.5), and
the graph-construction bookkeeping that makes this tractable at scale is made precise (§3.6);
Chapter 4 then showed that the resulting per-step gradient is itself a noisy estimator embedded in a
stochastic-approximation recursion (§4.1), analyzed exactly how momentum and Adam reshape that
recursion's dynamics and per-coordinate scale (§4.2–4.3, with an exact stability window and an
exact bias-correction derivation), and closed with two stabilization mechanisms — clipping and
warmup/init — whose derivable content (projection-equivalence; exact compounding and exact \(t=1\)
behavior) is now separated explicitly from their remaining, honestly-flagged empirical content.


---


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


---


# ML Bootcamp v4 — Proof-Grade Theory Atlas, Part 4
## Endogenous-Source Decision Learning: the Score-Function Identity, Value/Advantage, and Trust-Region Policy Optimization

*Continues Parts 1–3 (Regime A: fixed-source statistical learning, backpropagation, autoregressive modeling, attention, sampling — atlas chapters 1–8). Covers atlas chapters 9–11. Governed by `ML_BOOTCAMP_DESIGN_V4.md` §5 (the fourteen-heading ontological dossier) and §4 (the typed design grammar \(\mathcal M=(\mathsf S,\mathsf R,\mathsf Q,\mathsf C,\mathsf U,\mathsf G,\mathsf A,\mathsf E)\)). Mode tags follow the atlas's own P4 schema — **[D]** derivable from stated assumptions, **[C]** requires construction/testing/profiling, **[E]** depends on model/data/scale/task, **[R]** convention or calibrated operational fact — which is disjoint from, and not to be confused with, any personal D-level scale.*

---

## Regime boundary, restated precisely

Parts 1–3 lived entirely in **Regime A**: a fixed law \(q\) generates data independently of the learner's parameter \(\theta\); the parameter enters only the *integrand* (the loss), never the *measure*. Credit assignment there is **[D]** reverse-mode differentiation — the pullback of a scalar cotangent through a deterministic, differentiable computation graph (Part 1 §3).

Chapters 9–11 open **Regime B** (Design Contract §3.2): a policy \(\pi_\theta\) is itself a component of the sampling law,

\[
\tau\sim p_\theta(\tau),\qquad J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)],
\]

so \(\theta\) now sits *inside the measure*. The reward \(R(\tau)\) is typically not a differentiable — sometimes not even continuous — function of the sampled trajectory, and the trajectory itself typically contains **discrete** sampled actions and a black-box environment transition. Reverse-mode differentiation through the sampling operation is therefore generically unavailable. The entire content of Chapter 9 is the construction of a different, always-available credit mechanism: the **score-function estimator**. Chapters 10–11 are variance reduction (value/advantage/GAE) and stabilization (importance ratio, PPO) built on top of that estimator without altering its unbiasedness.

Typed-grammar coordinates for this chapter block, using the SOURCE/REPRESENT/SCORE/CREDIT/UPDATE/REGULATE/ACT/EVALUATE slots of Design Contract §4:

| Slot | Ch. 9 value (REINFORCE) | Ch. 10 value (actor-critic) | Ch. 11 value (PPO) |
|---|---|---|---|
| \(\mathsf S\) SOURCE | current-policy rollout | current-policy rollout | **stale** (old-policy) rollout reused for several updates |
| \(\mathsf R\) REPRESENT | policy \(\pi_\theta\) | policy \(\pi_\theta\) + value \(V_\phi\) | policy \(\pi_\theta\) + value \(V_\phi\) |
| \(\mathsf Q\) SCORE | trajectory return \(R(\tau)\) | advantage \(A^\pi(s,a)\) | advantage \(\widehat A_t\) |
| \(\mathsf C\) CREDIT | score-function estimator | score-function + TD residual | score-function, reweighted by importance ratio |
| \(\mathsf U\) UPDATE | gradient ascent | gradient ascent | gradient ascent, several epochs per batch |
| \(\mathsf G\) REGULATE | (none) | baseline subtraction | ratio clipping, KL early-stop, entropy bonus |
| \(\mathsf A\) ACT | stochastic sampling | stochastic sampling | stochastic sampling |
| \(\mathsf E\) EVALUATE | task return | task return, value-fit error | task return, KL drift |

---

# Chapter 9 — The Endogenous Source and the Score-Function Identity

## 0. Roadmap coordinate

First object of Regime B. Prerequisite for everything downstream in this part: the value/advantage machinery of Chapter 10 only exists to reduce the *variance* of the estimator built here, and the importance-ratio machinery of Chapter 11 only exists to reuse *samples drawn under a different \(\theta\)* than the one being updated — neither modifies the unbiasedness argument proved in this chapter. Depends on: multivariable calculus (differentiation under the integral sign), basic measure theory (dominated convergence), and the trajectory/MDP vocabulary informally used from Design Contract §3.2 onward. Does **not** depend on Chapters 1–8's backpropagation machinery except by contrast.

---

## Object 9.A — The score-function (policy-gradient) identity

### 1. Ontological type

A **gradient identity**: an exact rewriting of \(\nabla_\theta\) of a \(\theta\)-dependent-measure expectation as a *new* expectation, under the *same* measure, of an *observable* quantity. Not itself an algorithm — it is the mathematical fact that licenses the REINFORCE algorithm and every downstream policy-gradient method (Object 9.D, Chapter 10, Chapter 11) as unbiased Monte Carlo procedures.

### 2. The obstruction

In Regime A, \(J(\theta)=\int \ell(\theta;z)\,dq(z)\) has \(\theta\) only in the integrand; \(\nabla_\theta J=\int \nabla_\theta\ell\,dq\) is immediate (subject to the usual interchange conditions) and \(\nabla_\theta\ell\) is computed by reverse-mode autodiff through a deterministic map. Here \(J(\theta)=\int R(\tau)p_\theta(\tau)\,d\mu(\tau)\) has \(\theta\) in the **measure**. Two failures block the naive route:

- \(R\) need not be differentiable in \(\tau\) at all (task success, a discrete reward, a black-box simulator's return).
- Even if \(R\) were smooth, \(\tau\) is generated by sampling — for a discrete action \(a_t\sim\pi_\theta(\cdot\mid s_t)\) there is no differentiable path \(a_t=f(\theta,\varepsilon)\) for a \(\theta\)-independent noise source \(\varepsilon\) (Object 9.A §11 makes this precise). Reverse-mode differentiation literally has no chain to walk.

The obstruction is therefore: **compute \(\nabla_\theta\mathbb E_{\tau\sim p_\theta}[R(\tau)]\) without differentiating through the sampling operation or through \(R\).**

### 3. Primitive data

- A dominating base measure \(\mu\) on trajectory space.
- A parametrized family of densities \(\{p_\theta\}_{\theta\in\Theta}\), \(p_\theta = dP_\theta/d\mu\).
- A reward functional \(R:\text{Trajectories}\to\mathbb R\), **not** depending on \(\theta\) directly (Object 9.A treats this case; §10 records what changes if it does).

### 4. Assumptions

- **(A1) Common support / no boundary motion.** The support of \(p_\theta\) does not shrink or grow with \(\theta\) — equivalently, a single \(\mu\) dominates \(p_\theta\) for all \(\theta\) in a neighborhood of the evaluation point. (Design Contract §5's "support does not undergo a destructive change" instantiated precisely.)
- **(A2) Differentiability.** \(\theta\mapsto p_\theta(\tau)\) is differentiable for \(\mu\)-almost every \(\tau\).
- **(A3) Interchange / domination.** There exists an integrable envelope \(g(\tau)\), locally uniform in \(\theta\) near the evaluation point, with \(|R(\tau)\nabla_\theta p_\theta(\tau)|\le g(\tau)\); equivalently the difference quotients of \(\theta\mapsto R(\tau)p_\theta(\tau)\) are dominated. This licenses differentiation under the integral sign (Leibniz's rule in its measure-theoretic form).
- **(A4) Integrability of the target.** \(R(\tau)\nabla_\theta\log p_\theta(\tau)\) is \(p_\theta\)-integrable, so the final expectation is well defined and finite.
- **(A5) Positivity on the differentiated set.** \(p_\theta(\tau)>0\) on the \(\mu\)-a.e. set where the algebraic step §6-Step-3 is performed; off that set \(R\,p_\theta\equiv 0\) and contributes nothing to either side.

### 5. Construction

Differentiate \(J(\theta)=\int R\,p_\theta\,d\mu\) under the integral sign; multiply and divide by \(p_\theta\) wherever it is positive; recognize the resulting ratio as \(\nabla_\theta\log p_\theta\) (chain rule for the logarithm); reassemble the result as an expectation under \(p_\theta\) itself, so the estimator is **on-policy**: it can be Monte-Carlo estimated by sampling from the very law being differentiated.

### 6. Step-by-step derivation

**Step 0 (objective).**
\[
J(\theta)=\int R(\tau)\,p_\theta(\tau)\,d\mu(\tau) = \mathbb E_{\tau\sim p_\theta}[R(\tau)].
\]

**Step 1 (differentiate under the integral sign).** By (A2)+(A3), the classical Leibniz rule for parametrized integrals applies:
\[
\nabla_\theta J(\theta) = \nabla_\theta\int R(\tau)p_\theta(\tau)\,d\mu(\tau) = \int R(\tau)\,\nabla_\theta p_\theta(\tau)\,d\mu(\tau).
\]
*Why the envelope condition (A3) is not decorative:* the interchange of \(\lim_{h\to0}\) (defining the derivative as a difference-quotient limit) with \(\int\) is a genuine theorem (dominated convergence applied to difference quotients), not an algebraic identity, and it can fail. The standard failure mode is exactly (A1)'s negation: if the support of \(p_\theta\) itself moves with \(\theta\) — e.g. \(p_\theta=\mathrm{Unif}(0,\theta)\) — then \(J(\theta)=\int_0^\theta R(x)\frac1\theta dx\) picks up an extra boundary term under the Leibniz rule for variable limits of integration, and the naive "\(\int\nabla_\theta p_\theta\)" step silently drops it. This is a **[D]** fact, checkable directly on that example: \(\frac{d}{d\theta}\int_0^\theta R(x)\frac1\theta dx \ne \int_0^\theta R(x)\nabla_\theta(1/\theta)\,dx\) in general, because the true derivative also includes the boundary contribution \(R(\theta)/\theta\).

**Step 2 (multiply and divide by \(p_\theta\)).** On the \(\mu\)-a.e. set where \(p_\theta(\tau)>0\) (A5),
\[
\nabla_\theta p_\theta(\tau) = p_\theta(\tau)\cdot\frac{\nabla_\theta p_\theta(\tau)}{p_\theta(\tau)}.
\]
This is a pointwise algebraic tautology, valid wherever the denominator is nonzero. On the complementary \(\mu\)-null-for-\(p_\theta\) set, \(R\,p_\theta\equiv0\) already in Step 1's integrand, so that set contributes \(0\) to both sides regardless of how the ratio is defined there — the identity needs to hold only \(\mu\)-a.e. on \(\{p_\theta>0\}\).

**Step 3 (identify the score function).** Since \(p_\theta(\tau)>0\) on this set, the chain rule for \(\log\) gives, exactly,
\[
\frac{\nabla_\theta p_\theta(\tau)}{p_\theta(\tau)} = \nabla_\theta\log p_\theta(\tau).
\]
This vector is the **score function** of the statistical model \(\{p_\theta\}\) at \(\tau\) — the same object as in classical statistics (Fisher's score), here evaluated pathwise on a sampled trajectory rather than used to build an information matrix (though §9 below reconnects it to Fisher information).

**Step 4 (reassemble as an expectation).**
\[
\int R(\tau)\,\nabla_\theta p_\theta(\tau)\,d\mu(\tau) = \int R(\tau)\,p_\theta(\tau)\,\nabla_\theta\log p_\theta(\tau)\,d\mu(\tau) = \mathbb E_{\tau\sim p_\theta}\big[R(\tau)\,\nabla_\theta\log p_\theta(\tau)\big].
\]

**Conclusion — the score-function identity:**
\[
\boxed{\ \nabla_\theta J(\theta) = \mathbb E_{\tau\sim p_\theta}\big[R(\tau)\,\nabla_\theta\log p_\theta(\tau)\big]\ } \tag{9.A}
\]

Every step is an exact rewriting under (A1)–(A5); no approximation has been introduced. **[D]**

### The sampled-discrete-action pitfall — flagged explicitly

This identity was **not** obtained by treating \(\tau\) as a differentiable function of \(\theta\) and a \(\theta\)-independent noise variable (the *pathwise* / *reparameterization* route: \(\tau = f(\theta,\varepsilon)\), \(\varepsilon\sim p(\varepsilon)\) fixed, then \(\nabla_\theta\mathbb E[R(f(\theta,\varepsilon))] = \mathbb E[\nabla_\theta R(f(\theta,\varepsilon))]\) by ordinary chain rule). That route requires \(\theta\mapsto f(\theta,\varepsilon)\) to be differentiable — it is what licenses the Gaussian VAE reparameterization \(z=\mu_\theta+\sigma_\theta\varepsilon\), or DDPM sampling. **A discrete action sampled from a categorical or Bernoulli policy admits no such differentiable path.** Concretely (this is the minimal counterexample of §11 below): if \(a\sim\mathrm{Bernoulli}(\sigma(\theta))\) is realized by drawing \(U\sim\mathrm{Unif}(0,1)\) and setting \(a=\mathbb 1[U<\sigma(\theta)]\), then \(\theta\mapsto a\) is a step function of \(\theta\) for fixed \(U\) — its derivative is \(0\) almost everywhere, yet \(\mathbb E[a]=\sigma(\theta)\) has a perfectly well-defined, nonzero derivative \(\sigma'(\theta)\). **Differentiating through the sample gives the wrong answer (identically \(0\)).** The score-function identity (9.A) is precisely the estimator that is correct in this regime: it differentiates the *log-density*, never the sample. In the language of Design Contract §4's CREDIT slot, this is the structural distinction between **pathwise derivative** and **score-function estimator** — two different entries in the same typed slot, applicable under disjoint hypotheses, and not interchangeable.

### 7. Equivalent forms

\[
\nabla_\theta J = \int R\,\nabla_\theta p_\theta\,d\mu \quad\text{(pre-log form, Step 1)}
\]
\[
\nabla_\theta J = \mathbb E_{p_\theta}\Big[R\cdot\frac{\nabla_\theta p_\theta}{p_\theta}\Big] \quad\text{(likelihood-ratio form, Step 2–3)}
\]
\[
\nabla_\theta J = \mathbb E_{p_\theta}[R\,\nabla_\theta\log p_\theta] \quad\text{(score-function / REINFORCE form, Step 4 — canonical)}
\]
\[
\nabla_\theta J = \mathbb E_{p_\theta}[(R-b)\,\nabla_\theta\log p_\theta] \quad\text{(baseline-shifted form — proved equal in Chapter 10, Object 10.A)}
\]
If \(p_\theta\) belongs to an exponential family, \(p_\theta(\tau)=h(\tau)\exp(\theta\cdot T(\tau)-A(\theta))\), then \(\nabla_\theta\log p_\theta(\tau)=T(\tau)-\nabla_\theta A(\theta)\), giving a sufficient-statistic form; this is the same exponential-family calculus used for MLE gradients in Regime A (Part 1 Ch. 2), reappearing here because the score function is a property of the *density family*, independent of which regime it is used in.

### 8. Invariances and symmetries

- **Reward-shift invariance** (proved formally as Object 10.A): adding any \(\theta\)-independent, action-independent constant \(c\) to \(R\) leaves \(\nabla_\theta J\) unchanged, because \(\mathbb E_{p_\theta}[\nabla_\theta\log p_\theta]=0\) (an instance of the identity proved in §9.3/Object 9.C below).
- **Covariance under reparameterization.** If \(\theta=\phi(\eta)\) for a diffeomorphism \(\phi\), the chain rule commutes with the whole derivation, so (9.A) transforms as a covector under \(\eta\): \(\nabla_\eta J = (D\phi)^\top\nabla_\theta J\). This is what makes \(\mathbb E[\nabla\log p\,\nabla\log p^\top]\) (the Fisher information) the *natural* metric for preconditioning this gradient (natural policy gradient / TRPO — forward-referenced, not derived in this part).
- **Not** invariant to nonlinear post-processing of the estimator (clipping, normalization) — Chapter 11 deliberately breaks this symmetry on purpose, trading unbiasedness at the margin for stability.

### 9. Geometry / probability / computation

**Probability:** this exact object is known under (at least) three names across fields that discovered it independently — the *score-function estimator* and *likelihood-ratio estimator* in stochastic simulation optimization, and *REINFORCE* in reinforcement learning (Williams, 1992). All three names denote (9.A).

**Geometry:** \(\nabla_\theta\log p_\theta(\tau)\) is the score vector, an element of the cotangent space \(T^*_\theta\Theta\) at \(\theta\) of the statistical manifold \(\{p_\theta\}\). Its second moment \(\mathbb E_{p_\theta}[\nabla\log p_\theta\,\nabla\log p_\theta^\top]\) is the Fisher information metric on that manifold; (9.A) is thus a genuine (coordinate-covariant) gradient once paired with this metric, which is the entry point to natural-gradient methods.

**Computation [C]:** the Monte Carlo estimator of (9.A) over a batch of \(B\) sampled trajectories costs \(O(B\cdot T\cdot|\theta|)\) per update, where \(T\) is trajectory length. Critically, the autodiff graph used to compute \(\nabla_\theta\log p_\theta(\tau)\) is built **only** on the deterministic scalar map \(\theta\mapsto\log\pi_\theta(a_t\mid s_t)\) evaluated at an **already-sampled, detached** \(a_t\) — the sampling operation itself sits outside the graph. This is the precise sense in which Regime B still uses reverse-mode autodiff (Regime A's tool), but only on the log-density map, never on the sampler.

### 10. Boundary of validity

- Fails outright if (A1) is violated (support boundary moves with \(\theta\)) — the derivation must be redone with an explicit boundary term.
- Requires modification if \(R\) depends on \(\theta\) directly, \(R=R(\tau;\theta)\): the product rule then adds a second term, \(\nabla_\theta J = \mathbb E[R\,\nabla_\theta\log p_\theta] + \mathbb E[\nabla_\theta R(\tau;\theta)]\).
- The identity is exact for *any* finite sample size in expectation, but the *variance* of the one-sample Monte Carlo estimator is not controlled by (9.A) itself — it can be very large (grows with reward magnitude and trajectory length), which is the entire motivation for Chapter 10. **[D]** unbiasedness, **[E]** the empirical severity of the variance.

### 11. Counterexample (why pathwise differentiation fails here)

Let \(\pi_\theta(a=1)=\sigma(\theta)\) (logistic Bernoulli policy), and sample \(a\) via a fixed \(U\sim\mathrm{Unif}(0,1)\), \(a=\mathbb 1[U<\sigma(\theta)]\). Then:
- **True answer:** \(\mathbb E_U[a]=\sigma(\theta)\Rightarrow\dfrac{d}{d\theta}\mathbb E_U[a]=\sigma'(\theta)=\sigma(\theta)(1-\sigma(\theta))\), nonzero.
- **Naive pathwise derivative:** for fixed \(U\), \(a(\theta)=\mathbb 1[U<\sigma(\theta)]\) is piecewise constant in \(\theta\); \(\partial a/\partial\theta=0\) for a.e. \(\theta\) (except the measure-zero crossing point). Averaging this over \(U\) still gives \(0\).
- **Score-function estimator (9.A) applied to this toy \(J(\theta)=\mathbb E[a]\), \(R(\tau)=a\):** \(\log\pi_\theta(a)=a\log\sigma(\theta)+(1-a)\log(1-\sigma(\theta))\), so \(\mathbb E_a[a\cdot\nabla_\theta\log\pi_\theta(a)]\) evaluates (direct computation) to \(\sigma'(\theta)\) — the correct answer.

This single object demonstrates concretely why (9.A), not naive backprop-through-sample, is the correct — and generically the *only* generic — route for discrete stochastic credit assignment.

### 12. Neighboring objects

- **Pathwise / reparameterization gradient estimator** — same goal (\(\nabla_\theta\mathbb E\)), disjoint hypotheses (needs a differentiable sampling path); typically lower variance when both are applicable (e.g. continuous Gaussian policies admit *both* and the reparameterization estimator is usually preferred there).
- **Gumbel-softmax / Concrete relaxation** — replaces the discrete sampler with a continuous, temperature-annealed relaxation, trading a biased-but-pathwise-differentiable estimator for the unbiased score-function estimator.
- **Natural policy gradient / TRPO** — preconditions (9.A) by the inverse Fisher information; not derived here.
- **REINFORCE (Williams 1992)** — the historical instantiation of (9.A) for control (Object 9.D).
- **Likelihood-ratio method** — the stochastic-simulation-optimization literature's name for the identical object.

### 13. Executable consequences

Predicts the structure of `policy_gradient.py`: (1) roll out trajectories under `torch.no_grad()` (or with the graph never built) to collect \((s_t,a_t,r_t)\); (2) in a **separate**, gradient-tracked forward pass, recompute \(\log\pi_\theta(a_t\mid s_t)\) for the already-sampled, **detached** \(a_t\); (3) multiply by a **detached** scalar weight (the return or, after Chapter 10, the advantage); (4) sum, negate (for descent-based optimizers, Object 9.D), call `.backward()`. Predicts a specific, canonical silent bug: forgetting to `.detach()` the return/advantage lets autograd try to differentiate through whatever produced it — most dangerously a value network sharing parameters with the policy, which silently injects an uncontrolled extra gradient term with no error raised.

### 14. Oral examination prompts

- Why can `loss.backward()` not be called through the environment simulator?
- Derive explicitly what breaks in (9.A) when the support of \(p_\theta\) depends on \(\theta\); exhibit the boundary term.
- For a Bernoulli action, compute both the score-function estimator and the (failed) pathwise derivative by hand, and identify exactly where they diverge.
- State and prove \(\mathbb E_{a\sim\pi(\cdot\mid s)}[\nabla_\theta\log\pi_\theta(a\mid s)]=0\) without assuming any specific \(\pi\).

---

## Object 9.B — Trajectory factorization and the vanishing of environment-transition terms

### 1. Ontological type
A structural simplification lemma: it reduces the abstract score \(\nabla_\theta\log p_\theta(\tau)\) of Object 9.A to a **sum over per-timestep policy log-probabilities only**, discarding everything about the environment.

### 2. The obstruction
Object 9.A's identity (9.A) is correct but useless as stated for control, because \(p_\theta(\tau)\) is a joint law over an entire trajectory, and naively one would need the gradient of that whole joint density. The obstruction is to show that, under an MDP, almost all of that joint density is \(\theta\)-independent, so the gradient collapses to something computable from the policy network alone.

### 3. Primitive data
Initial-state law \(\rho_0(s_0)\), policy \(\pi_\theta(a_t\mid s_t)\), environment transition kernel \(P(s_{t+1}\mid s_t,a_t)\).

### 4. Assumptions
- The trajectory density factorizes by the Markov/chain rule of probability (always true by construction of an MDP rollout, not an extra assumption).
- \(\rho_0\) and \(P\) do **not** depend on \(\theta\) (the agent controls the policy, not the world) — this **is** the substantive assumption; it is exactly what fails for, e.g., a learned world model being trained jointly (Design Contract §3.3's first bridge case).

### 5. Construction
Write the trajectory density as a product over time of the initial-state density, the policy densities, and the transition densities; take \(\log\) to turn the product into a sum; differentiate the sum termwise; discard the terms with zero derivative.

### 6. Step-by-step derivation

**Step 1 (chain rule of probability for an MDP rollout):**
\[
p_\theta(\tau) = \rho_0(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid s_t)\,P(s_{t+1}\mid s_t,a_t).
\]
This is an identity for *any* joint law consistent with the MDP's causal structure (state, then action, then next state), true regardless of what \(\theta\) is — it is not yet using the transition-independence assumption.

**Step 2 (log turns the product into a sum):**
\[
\log p_\theta(\tau) = \log\rho_0(s_0) + \sum_{t=0}^{T-1}\log\pi_\theta(a_t\mid s_t) + \sum_{t=0}^{T-1}\log P(s_{t+1}\mid s_t,a_t).
\]

**Step 3 (differentiate termwise in \(\theta\)):**
\[
\nabla_\theta\log p_\theta(\tau) = \nabla_\theta\log\rho_0(s_0) + \sum_t \nabla_\theta\log\pi_\theta(a_t\mid s_t) + \sum_t \nabla_\theta\log P(s_{t+1}\mid s_t,a_t).
\]
By assumption (4), \(\rho_0\) does not depend on \(\theta\), so \(\nabla_\theta\log\rho_0(s_0)\equiv 0\) termwise; \(P\) does not depend on \(\theta\), so \(\nabla_\theta\log P(s_{t+1}\mid s_t,a_t)\equiv 0\) for every \(t\), termwise — not merely in expectation, as an exact pointwise cancellation of each summand. This is the complete justification of the claim "environment-transition terms vanish": each one is annihilated by the chain rule the instant \(P\) is recognized as a constant function of \(\theta\), *before* any expectation is taken.

**Conclusion:**
\[
\boxed{\ \nabla_\theta\log p_\theta(\tau) = \sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\ } \tag{9.B}
\]

**Step 4 (substitute into (9.A)):**
\[
\nabla_\theta J = \mathbb E_\tau\Big[R(\tau)\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Big]. \tag{9.B$'$}
\]

Every step is exact under assumption (4); nothing here is an approximation. **[D]**

### 7. Equivalent forms
Per-timestep form (9.B$'$) above; a REINFORCE-with-baseline form once Chapter 10's baseline is substituted for \(R(\tau)\); a per-step advantage form once Chapter 10's \(A^\pi\) replaces \(R(\tau)\) inside the sum (the derivation of *that* replacement is Object 9.C plus Chapter 10, not this object).

### 8. Invariances and symmetries
Independent of the specific parametrization of \(\pi_\theta\) (softmax, Gaussian, autoregressive) — the factorization argument only used that \(\pi_\theta\) is *a* density over \(a_t\) given \(s_t\), never its functional form. Breaks if the policy has memory beyond the current state that is itself \(\theta\)-dependent in a way not captured by conditioning on \(s_t\) (e.g. a recurrent policy needs \(s_t\) reinterpreted as the full history/belief state, at which point the identity still holds verbatim with \(s_t\) redefined).

### 9. Geometry / probability / computation
Probabilistically, this is nothing but the statement that the score of a product-of-independent-given-history factors as a sum of scores — the general fact \(\nabla\log(fg)=\nabla\log f+\nabla\log g\) applied term by term to a chain-rule factorization. Computationally **[C]**, this is exactly why a policy-gradient implementation only ever needs `log_prob(action)` from the policy's action distribution object, summed over the trajectory — the environment's `step()` function never needs to expose gradients, and indeed usually cannot (it may be a physics engine, a game emulator, or an API call).

### 10. Boundary of validity
Fails the instant the environment model is itself being learned and its parameters are entangled with \(\theta\) (a shared or learned world model) — then the transition term does **not** vanish and a separate credit path (Regime A backprop through the world model) must be added, exactly the first bridge case flagged in Design Contract §3.3.

### 11. Counterexample
If a "simulator" internally used the current policy network to resample or importance-adjust future states — coupling \(P\) to \(\theta\) — the vanishing derivation above is simply false for that system; every transition term must be kept, and the resulting gradient estimator requires either full model differentiation or a further score-function term for the transition kernel.

### 12. Neighboring objects
The Markov chain rule of probability (general fact, not RL-specific); model-based RL / Dyna-style architectures, where this boundary is actively crossed; Object 9.C (reward-to-go), which further restructures the *reward* side of (9.B$'$) rather than the *score* side.

### 13. Executable consequences
Predicts that a correct implementation accumulates `log_prob` **only** from the policy's `Categorical`/`Normal` distribution object at each timestep, never touches gradients of the environment, and that the environment can legally be a non-differentiable, external process (a robot, a game server) without breaking the estimator.

### 14. Oral examination prompts
- Why does the *initial-state* distribution term also vanish, and is that assumption ever violated in practice (e.g. curriculum learning with a \(\theta\)-dependent initial-state curriculum)?
- If a world model shares parameters with the policy, which term(s) of (9.B) survive, and what does the resulting gradient estimator look like?

---

## Object 9.C — Reward-to-go (causality)

### 1. Ontological type
A **variance-reduction-by-exact-cancellation** lemma: it proves that a subset of terms in the naive estimator (9.B$'$) has expectation exactly zero, and are therefore pure noise that can be dropped without changing the expectation.

### 2. The obstruction
Estimator (9.B$'$) weights *every* score term \(\nabla_\theta\log\pi_\theta(a_t\mid s_t)\) by the *entire* trajectory return \(R(\tau)=\sum_u \gamma^u r_u\), including rewards \(r_u\) received **before** \(a_t\) was even chosen. Since \(a_t\) cannot causally affect \(r_u\) for \(u<t\), this coupling is spurious and only adds variance. The obstruction is to prove — not merely assert — that these spurious cross-terms vanish in expectation, licensing their removal.

### 3. Primitive data
The full trajectory return decomposition \(R(\tau)=\sum_{u=0}^{T-1}\gamma^u r_u\); the Markov policy \(\pi_\theta(\cdot\mid s_t)\); the trajectory history filtration.

### 4. Assumptions
Same regularity as Object 9.A (interchange of \(\nabla_\theta\) and a finite/dominated sum over actions, needed for the score-mean-zero identity below); the policy at time \(t\) depends only on \(s_t\) (Markov), so that, conditional on the history up to \(s_t\), \(a_t\) is drawn exactly from \(\pi_\theta(\cdot\mid s_t)\), independent of anything else in that conditioning set.

### 5. Construction
Fix \(u<t\). Condition on the trajectory prefix up to and including \(s_t\) (i.e., everything realized strictly before \(a_t\) is drawn). Under this conditioning, \(r_u\) is already a fixed, realized (non-random, or at least no-longer-averaged-over) quantity, while \(a_t\) is still genuinely random, drawn from \(\pi_\theta(\cdot\mid s_t)\). Pull the realized factor \(r_u\) out of the inner conditional expectation, then apply the score-mean-zero identity to what remains, then take the outer expectation (tower rule) of zero.

### 6. Step-by-step derivation

**Step 1 (score has zero mean — the lemma the whole argument rests on).** For any state \(s\),
\[
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}\big[\nabla_\theta\log\pi_\theta(a\mid s)\big] = \sum_a \pi_\theta(a\mid s)\,\frac{\nabla_\theta\pi_\theta(a\mid s)}{\pi_\theta(a\mid s)} = \sum_a\nabla_\theta\pi_\theta(a\mid s) = \nabla_\theta\sum_a\pi_\theta(a\mid s) = \nabla_\theta 1 = 0,
\]
where the interchange of \(\nabla_\theta\) and the (finite, or dominated-convergent) sum over \(a\) is licensed by the same class of assumption as (A3) in Object 9.A, and the final step uses that \(\pi_\theta(\cdot\mid s)\) is a probability distribution for every \(\theta\) — it sums to \(1\) identically in \(\theta\), so its \(\theta\)-derivative is identically \(0\). (For continuous action spaces, replace the sum by an integral against the base measure; the argument is unchanged.) **[D]**

**Step 2 (set up the term to be shown zero).** Fix \(u<t\); define the history filtration \(H_t=(s_0,a_0,r_0,\dots,s_{t-1},a_{t-1},r_{t-1},s_t)\) — everything realized strictly before \(a_t\) is drawn. The quantity \(r_u\), with \(u<t\), is \(H_t\)-measurable: it is a deterministic function of the already-realized prefix (or, if the environment is itself stochastic, its randomness has already been resolved by the time \(H_t\) is fixed). We want:
\[
\mathbb E_\tau\big[r_u\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\big].
\]

**Step 3 (tower rule, conditioning on \(H_t\)).**
\[
\mathbb E_\tau\big[r_u\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\big] = \mathbb E_{H_t}\Big[\ \mathbb E\big[r_u\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\ \big|\ H_t\big]\ \Big].
\]

**Step 4 (pull the \(H_t\)-measurable factor out of the inner expectation).** Since \(r_u\) is \(H_t\)-measurable, it is a constant with respect to the inner conditional expectation over \(a_t\):
\[
\mathbb E\big[r_u\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\mid H_t\big] = r_u\cdot\mathbb E_{a_t\sim\pi_\theta(\cdot\mid s_t)}\big[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\big].
\]
Here Markovianity is used precisely: conditional on \(H_t\) (hence on \(s_t\)), \(a_t\) is drawn exactly from \(\pi_\theta(\cdot\mid s_t)\), independent of the earlier history given \(s_t\).

**Step 5 (apply Step 1, then the tower rule again).**
\[
= r_u\cdot 0 = 0 \qquad\Longrightarrow\qquad \mathbb E_{H_t}[0] = 0.
\]

**Conclusion:**
\[
\boxed{\ \mathbb E_\tau\big[r_u\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\big] = 0 \quad\text{for all } u<t.\ } \tag{9.C}
\]

This completes, with the conditioning step the source material elides, the proof that past-reward terms are exactly zero in expectation — not approximately negligible, exactly zero, given the stated assumptions. **[D]**

**Step 6 (drop the zero terms).** Substituting (9.C) into (9.B$'$), every \(u<t\) cross-term can be deleted from the double sum \(\mathbb E[\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\sum_u\gamma^u r_u]\) without changing the expectation, leaving only \(u\ge t\) terms: \(\sum_{u\ge t}\gamma^u r_u\). Factoring out the global discount, \(\sum_{u\ge t}\gamma^u r_u=\gamma^t\sum_{u\ge t}\gamma^{u-t}r_u=\gamma^t G_t\), where the **reward-to-go** on a *reset clock* is
\[
G_t := \sum_{u=t}^{T-1}\gamma^{u-t} r_u.
\]
The \(\gamma^t\) prefactor is **not** a bookkeeping convention — it is a genuine part of the exact identity and cannot be absorbed into \(G_t\) unless \(\gamma=1\). The exact estimator is
\[
\boxed{\ \nabla_\theta J = \mathbb E_\tau\Big[\sum_t \gamma^t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,G_t\Big].\ } \tag{9.C$'$}
\]
This is the textbook discounted REINFORCE gradient (Sutton & Barto, 2nd ed., Alg. 13.1). **[D]**
> **Practical note [E], not [D].** Almost every implementation (including reference PPO) *drops* the outer \(\gamma^t\), optimizing \(\mathbb E_\tau[\sum_t \nabla\log\pi_\theta(a_t|s_t)\,G_t]\) instead. This is a deliberate **biased** approximation — exact only at \(\gamma=1\), and known to bias the objective toward early-timestep rewards for \(\gamma<1\) (Thomas, ICML 2014). The boxed *training objectives* in the rest of this part (Objects 9.D, 10.A$'$, 11.B, 11.C) follow this undiscounted convention, so they should be read as the standard \([E]\)-approximate policy-gradient surrogate, **not** as the \([D]\)-exact identity (9.C$'$) above.

### 7. Equivalent forms
Full-return form (9.B$'$) — unbiased but higher-variance; reward-to-go form (9.C$'$) — unbiased (for the *same* target, keeping the \(\gamma^t\) of Step 6) and **typically** lower-variance in practice. Note the variance reduction is not automatic: dropping a zero-*mean* term lowers variance only if that term is uncorrelated with the retained estimator (\(\operatorname{Var}(Y+Z)\ge\operatorname{Var}(Y)\iff 2\operatorname{Cov}(Y,Z)+\operatorname{Var}(Z)\ge0\)), which \(\mathbb E[Z]=0\) alone does not guarantee — one can construct rewards where reward-to-go strictly *raises* variance. The empirical win is real and standard, but it is an \([E]\) claim about typical MDPs, not a \([D]\) theorem. The baseline-shifted reward-to-go form \(\mathbb E[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)(G_t-b(s_t))]\), proved unbiased in Chapter 10 Object 10.A.

### 8. Invariances and symmetries
The zero-mean score identity (Step 1) is itself the same identity used to prove baseline invariance (Chapter 10) — it is not a coincidence that both proofs bottom out in \(\sum_a\nabla_\theta\pi_\theta(a\mid s)=0\); this single fact is the load-bearing symmetry (total-probability conservation, differentiated) underneath both variance-reduction techniques in this part.

### 9. Geometry / probability / computation
Probabilistically this is a **causality** argument dressed as a martingale-type cancellation: only the *future* of an action can carry information about that action's value; formally it is exactly the statement that \(r_u\) for \(u<t\) is independent of the *centered* score \(\nabla_\theta\log\pi_\theta(a_t\mid s_t)-\mathbb E[\cdot]=\nabla_\theta\log\pi_\theta(a_t\mid s_t)\) (already zero-mean) conditional on the filtration. Computationally **[C]**, reward-to-go requires only a reverse cumulative sum over the collected reward tensor per trajectory — a cheap \(O(T)\) pass — before the policy-gradient loss is formed.

### 10. Boundary of validity
The proof used the Markov property of the *policy* (action depends only on current state given history) — if the policy is history-dependent through some auxiliary channel not summarized by \(s_t\) (e.g. mixing in stale statistics not part of the declared state), Step 4's factorization breaks and the cancellation must be re-derived for the enlarged state.

### 11. Counterexample
If rewards were generated *after* being observed by a hindsight-aware policy (i.e., if \(\pi_\theta(a_t\mid s_t)\) were secretly also a function of some future \(r_u\), \(u\ge t\), through data leakage), Step 4's conditional independence fails and the past-reward terms would **not** vanish — a concrete instance of the general "no information from the future" assumption embedded in Step 2.

### 12. Neighboring objects
The general martingale zero-mean-increment cancellation trick used throughout stochastic control; GAE (Object 10.F), which is a further, more aggressive reweighting of the *same* reward-to-go quantity by a learned baseline; the "credit assignment problem" as a named object in the field, of which this is the first, cheapest solution.

### 13. Executable consequences
Predicts a specific, checkable unit test: given a trajectory with a reward spike at \(t=0\) and none thereafter, the reward-to-go weight on \(\nabla_\theta\log\pi_\theta(a_5\mid s_5)\) (or any \(t>0\)) must be exactly the discounted **remaining** reward (here \(0\)), never the total-trajectory reward — a full-return implementation and a reward-to-go implementation can be numerically discriminated on exactly this trajectory.

### 14. Oral examination prompts
- Prove (9.C) without citing the result — reconstruct the tower-rule/conditioning argument from a blank page.
- Why does reward-to-go reduce variance rather than just changing the estimator to something else entirely — i.e., in what precise sense is it the *same* estimator with zero-mean noise removed?

---

## Object 9.D — The REINFORCE surrogate loss (sign, detach, and the boundary with Regime A's autodiff)

### 1. Ontological type
An **engineering translation** object: converts the mathematical ascent identity (9.C$'$) into a `loss.backward()`-compatible descent objective for a standard optimizer library, and specifies exactly which tensors must be detached from the autodiff graph. Sits at the CREDIT→UPDATE boundary of the typed grammar (§4).

### 2. The obstruction
Deep-learning optimizer libraries are built around *minimizing* a scalar; (9.C$'$) is an *ascent* direction (increase \(J\)). Also, \(G_t\) in (9.C$'$) is not a function the policy network should be differentiated through — it comes from the environment/reward, not from the policy — yet naive code that computes \(G_t\) using tensors that happen to require gradients (e.g. from a value network reused elsewhere) will silently entangle it with the autodiff graph.

### 3–5. Primitive data / assumptions / construction
Given (9.C$'$), define the per-batch **surrogate loss**
\[
L_{\mathrm{PG}}(\theta) = -\frac1B\sum_{i,t} G_{i,t}\,\log\pi_\theta(a_{i,t}\mid s_{i,t}),
\]
where the outer sum runs over \(B\) sampled trajectories (Monte Carlo estimate of the outer expectation in (9.C$'$)) and the negative sign converts ascent-on-\(J\) into descent-on-\(L_{\mathrm{PG}}\), since \(-\nabla_\theta L_{\mathrm{PG}} = \frac1B\sum_{i,t}G_{i,t}\nabla_\theta\log\pi_\theta(a_{i,t}\mid s_{i,t})\) is a Monte Carlo estimate of \(\nabla_\theta J\) by (9.C$'$), so a gradient-descent step on \(L_{\mathrm{PG}}\) **is** a gradient-ascent step on (the estimate of) \(J\).

### 6. Step-by-step derivation
This object requires no new probabilistic derivation beyond (9.C$'$); its content is the algebraic sign flip above plus a graph-topology requirement: \(G_{i,t}\) (and, from Chapter 10 onward, any baseline-subtracted or advantage version of it) must be treated as a **numerical constant** with respect to \(\theta\) inside \(L_{\mathrm{PG}}\) — i.e. `G.detach()` in autodiff-library terms — because (9.C$'$)'s derivation differentiated \(\log\pi_\theta\) alone; \(G_t\) plays the role of a fixed *weight* sampled from the environment, not a differentiable function of \(\theta\) to be pulled into the chain rule. **[R]** (an implementation convention enforcing a mathematical requirement, not itself a new derivation).

### 7. Equivalent forms
Un-negated ascent form \(\theta\leftarrow\theta+\eta\,G_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\) (Design Contract source, §9.4); descent-compatible surrogate-loss form above; the same construction reapplied verbatim once \(G_t\) is replaced by an advantage estimate (Chapter 10) or a clipped importance-weighted advantage (Chapter 11) — the sign convention and detach requirement are unchanged in every downstream method in this part.

### 8. Invariances and symmetries
Invariant to which specific optimizer consumes \(\nabla_\theta L_{\mathrm{PG}}\) (SGD, Adam, etc. — Part 1 Ch. 4 material reused unchanged, since by the time this object hands off to the optimizer we are back in ordinary Regime-A-style gradient consumption).

### 9. Geometry / probability / computation
Purely computational **[C]**: the surrogate loss is *not* a real loss in the Regime A sense (its value at the current \(\theta\) is not an interpretable quantity, only its gradient matters, and its value even has the wrong sign/scale relative to \(J\) in general) — a documented, common point of confusion.

### 10. Boundary of validity
If \(G_t\) is not detached, and it was computed using a network that shares parameters with \(\pi_\theta\) (e.g. an actor-critic with a shared trunk), the optimizer will silently accumulate an *extra*, uncontrolled gradient term through that shared path — the resulting update is neither a clean policy gradient nor a clean value-fitting step, but an unintended mixture with no closed-form interpretation.

### 11. Counterexample
A shared-trunk actor-critic that forgets to detach the advantage: gradient checking (compare `torch.autograd.grad` output against a finite-difference estimate of \(J\) restricted to the policy head) will disagree, exposing the leak — a canonical debugging exercise.

### 12. Neighboring objects
Ordinary Regime A loss functions (Part 1); the value-loss term added in Chapter 10's actor-critic construction, which is the *legitimate* place a value network's gradient should flow — through its own regression loss, not through the policy's surrogate.

### 13. Executable consequences
Predicts a specific `policy_gradient.py` code shape: rollout under no-grad → compute (detached) reward-to-go tensor `G` → recompute `log_prob = dist.log_prob(action)` with grad on → `loss = -(G * log_prob).mean()` → `loss.backward()`. Predicts the diagnostic: an un-detached `G` reproduces a gradient-check failure localized to exactly the shared parameters.

### 14. Oral examination prompts
- Why is `L_PG`'s numerical *value* not a meaningful quantity to log as "the objective," even though its *gradient* is exactly right?
- Trace, in a shared-trunk actor-critic, precisely which parameters receive an extra gradient term if the advantage is not detached.

---

# Chapter 10 — Baseline, Value, Advantage, and Generalized Advantage Estimation

## 0. Roadmap coordinate

Chapter 9 produced an unbiased but generically high-variance estimator (9.C$'$). Chapter 10 does not touch unbiasedness again — every object here either (a) proves a transformation of the estimator leaves its expectation exactly fixed while it can lower variance (Objects 10.A–10.B), or (b) builds the auxiliary REPRESENT objects — value, advantage — needed to *supply* a good baseline (Objects 10.C–10.F). This is where Regime B acquires its own fixed-point/dynamic-programming structure (the Bellman operator, Object 10.D), a piece of machinery with no counterpart anywhere in Regime A.

---

## Object 10.A — Baseline invariance

### 1. Ontological type
An exact-cancellation lemma, structurally the *same* proof engine as Object 9.C (§6 Step 1: the zero-mean score identity) applied to a different substitution.

### 2. The obstruction
We want to subtract some quantity \(b(s_t)\) from \(G_t\) in (9.C$'$) to shrink variance, but must first establish that doing so is *free* — that it does not silently change what \(\nabla_\theta J\) the estimator targets.

### 3–4. Primitive data / assumptions
A function \(b(s_t)\) depending on the state **only**, not on the sampled action \(a_t\) (the hypothesis is action-independence, stated explicitly because §10 below shows it is load-bearing); same finite-sum/dominated-interchange regularity as Object 9.A (A3).

### 5–6. Construction and derivation

**Step 1 (isolate the term to be shown zero, conditional on \(s_t\)).**
\[
\mathbb E\big[b(s_t)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\ \big|\ s_t\big] = b(s_t)\sum_a \pi_\theta(a\mid s_t)\,\nabla_\theta\log\pi_\theta(a\mid s_t),
\]
where \(b(s_t)\) is pulled outside the sum precisely because it does not depend on \(a\) — this is the step that fails if \(b\) depends on the sampled action (§10).

**Step 2 (undo the log-derivative trick in reverse: \(\pi\nabla\log\pi=\nabla\pi\)).**
\[
\pi_\theta(a\mid s_t)\,\nabla_\theta\log\pi_\theta(a\mid s_t) = \nabla_\theta\pi_\theta(a\mid s_t)
\]
pointwise wherever \(\pi_\theta(a\mid s_t)>0\) (same algebraic identity as Object 9.A Step 2–3, run backward), so
\[
b(s_t)\sum_a\pi_\theta(a\mid s_t)\nabla_\theta\log\pi_\theta(a\mid s_t) = b(s_t)\sum_a\nabla_\theta\pi_\theta(a\mid s_t).
\]

**Step 3 (interchange sum and gradient, use total probability \(=1\)).**
\[
b(s_t)\sum_a\nabla_\theta\pi_\theta(a\mid s_t) = b(s_t)\,\nabla_\theta\sum_a\pi_\theta(a\mid s_t) = b(s_t)\,\nabla_\theta 1 = 0.
\]

**Step 4 (tower rule to remove the conditioning on \(s_t\)).**
\[
\mathbb E\big[b(s_t)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\big] = \mathbb E_{s_t}\Big[\ \mathbb E[\,\cdot\mid s_t]\ \Big] = \mathbb E_{s_t}[0] = 0.
\]

**Conclusion:**
\[
\boxed{\ \mathbb E\big[b(s_t)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\big]=0\ \text{ for any action-independent } b(s_t).\ } \tag{10.A}
\]

Substituting into (9.C$'$), \(G_t \to G_t - b(s_t)\) changes the estimator by exactly this zero-expectation quantity, hence:
\[
\nabla_\theta J = \mathbb E_\tau\Big[\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,\big(G_t-b(s_t)\big)\Big], \tag{10.A$'$}
\]
unbiased for **every** choice of state-only \(b\). **[D]**

### 7. Equivalent forms
\(b\equiv0\) recovers (9.C$'$); \(b(s_t)=V^\pi(s_t)\) (Object 10.C) is the practical default; \(b=b^\star\) (Object 10.B) is the variance-optimal scalar choice.

### 8. Invariances and symmetries
This is itself an invariance statement: \(\nabla_\theta J\) is invariant under the group of transformations \(G_t\mapsto G_t - b(s_t)\) for arbitrary state-only \(b\) — an infinite-dimensional family of equivalent unbiased estimators, all with the same expectation but generally different variance, which is exactly the room Object 10.B optimizes over.

### 9. Geometry / probability / computation
Probabilistically this is a **control variate** — Steps 1–3 are the standard proof that a control variate correlated with the score but with a known/zero mean can be subtracted without bias, specialized to the fact that the score's own mean is analytically known to be exactly \(0\) (rather than estimated).

### 10. Boundary of validity — and why action-independence is load-bearing
If \(b\) depends on the sampled action, \(b=b(s_t,a_t)\), Step 1 cannot pull \(b\) out of the sum over \(a\):
\[
\mathbb E\big[b(s_t,a_t)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\mid s_t\big] = \sum_a b(s_t,a)\,\nabla_\theta\pi_\theta(a\mid s_t),
\]
which is generically **nonzero** — it is, in fact, exactly the same *type* of object as the policy gradient itself (a weighted sum of \(\nabla_\theta\pi_\theta(a\mid s_t)\)), not a cancellation. Concretely: take \(b(s_t,a)=\mathbb 1[a=a^\star]\) for some fixed reference action; the resulting sum is \(\nabla_\theta\pi_\theta(a^\star\mid s_t)\), plainly nonzero in general. **This is why every advantage/baseline construction in this chapter insists on state-only baselines**, and why \(Q^\pi(s,a)\) itself (Object 10.C) — action-dependent — cannot be used as a baseline without an explicit correction term.

### 11. Counterexample
The \(b(s_t,a)=\mathbb 1[a=a^\star]\) example above is itself the counterexample: it demonstrates concretely that naively subtracting an action-dependent quantity introduces a genuine, uncorrected bias into the gradient estimator.

### 12. Neighboring objects
Control variates in general Monte Carlo variance reduction; Object 10.B (optimal scalar baseline); Object 10.C (the practical value-function baseline).

### 13. Executable consequences
Predicts that any actor-critic implementation may plug in `advantage = G - V(s)` and the mathematics guarantees this remains an unbiased gradient target regardless of how good or bad \(V\) is as an approximation to the true value function — value-function *quality* affects only variance, never (asymptotic Monte Carlo) bias, a sharp and testable claim: an intentionally-corrupted/randomly-initialized value baseline should still yield a numerically unbiased gradient estimate (checkable by averaging many rollouts and comparing to a baseline-free estimate).

### 14. Oral examination prompts
- Reconstruct (10.A) from a blank page, including the point at which action-independence is used.
- Give a concrete action-dependent \(b\) for which the "baseline" introduces bias, and compute the size of the introduced bias term explicitly.

---

## Object 10.B — The variance-optimal scalar baseline

### 1. Ontological type
An **optimization** object: not a gradient identity but a one-dimensional least-squares/calculus problem nested inside the estimator-design space opened up by Object 10.A.

### 2. The obstruction
Object 10.A shows *any* state-only \(b\) preserves unbiasedness; it does not say which \(b\) is best. Some criterion is needed to pick one.

### 3–4. Primitive data / assumptions
Fix a state \(s\) and let \(g:=\nabla_\theta\log\pi_\theta(a\mid s)\) (the score vector at the sampled action), \(G\) the (state-conditional) reward-to-go random variable. Restrict to scalar baselines \(b\in\mathbb R\) (per-state, so really \(b(s)\), but the optimization is done pointwise in \(s\)). Criterion: minimize the second moment (equivalently, since the estimator is unbiased for every \(b\), the *variance*) of the resulting single-sample gradient-direction estimator's squared norm.

### 5–6. Construction and derivation

**Step 1 (write the objective).** The quantity to be minimized over \(b\) is
\[
\mathbb E\big[\|g\|^2 (G-b)^2\big],
\]
i.e. the expected squared norm of the estimator \(g\,(G-b)\) — the natural surrogate for its variance since \(\mathbb E[g(G-b)]\) is constant in \(b\) by Object 10.A, so minimizing the second moment is exactly minimizing the variance (variance = second moment − constant squared mean).

**Step 2 (differentiate in \(b\), a plain scalar calculus problem).**
\[
\frac{d}{db}\,\mathbb E\big[\|g\|^2(G-b)^2\big] = \mathbb E\Big[\|g\|^2\cdot 2(G-b)\cdot(-1)\Big] = -2\,\mathbb E\big[\|g\|^2(G-b)\big],
\]
using linearity of expectation and differentiation under the expectation (justified here trivially — the integrand is a polynomial in \(b\), no measure-dependence issue at all, unlike Object 9.A).

**Step 3 (set the derivative to zero and solve).**
\[
\mathbb E\big[\|g\|^2(G-b)\big] = 0 \iff \mathbb E[\|g\|^2 G] = b\,\mathbb E[\|g\|^2] \iff b^\star = \frac{\mathbb E[\|g\|^2 G]}{\mathbb E[\|g\|^2]}.
\]

**Step 4 (confirm it is a minimum).** The second derivative in \(b\) is \(2\,\mathbb E[\|g\|^2]\ge0\) (strictly \(>0\) unless the score vanishes a.e.), so the objective is convex in \(b\) and the stationary point is the global minimum.

**Conclusion:**
\[
\boxed{\ b^\star = \frac{\mathbb E[\|g\|^2\,G]}{\mathbb E[\|g\|^2]}\ } \tag{10.B}
\]
a \(\|g\|^2\)-weighted average of \(G\), **not** the plain conditional mean \(\mathbb E[G\mid s]\). **[D]**

### 7. Equivalent forms
If \(\|g\|^2\) happens to be constant (state-independent, action-independent — an unusual special case), \(b^\star\) collapses exactly to \(\mathbb E[G\mid s]=V^\pi(s)\); in general it does not.

### 8. Invariances and symmetries
\(b^\star\) is *not* invariant to which norm/weighting is chosen in the variance surrogate of Step 1 — using a different weighting (e.g. unweighted \((G-b)^2\)) yields a different "optimal" \(b\), namely the plain mean \(V^\pi(s)\); the \(\|g\|^2\) weighting is the one that is variance-optimal specifically for the *gradient-direction* estimator, not for predicting \(G\) itself.

### 9. Geometry / probability / computation
This is the classical **variance-minimizing control-variate coefficient** calculus (the same structure as the optimal control-variate scaling \(c^\star=\mathrm{Cov}(X,Y)/\mathrm{Var}(Y)\) in Monte Carlo variance reduction, specialized to a location — rather than scale — correction), reappearing here in the policy-gradient setting.

### 10. Boundary of validity
\(b^\star\) requires estimating a ratio of two expectations, both depending on \(\|g\|^2\), which is itself \(\theta\)- and state-dependent and expensive to track in closed form; this is precisely why practice uses the cheap, only-*approximately*-optimal substitute \(V(s)\approx\mathbb E[G\mid s]\) instead — an explicit, acknowledged suboptimality trade for tractability. **[E]** (the practical gap between \(b^\star\) and \(V(s)\) is an empirical, not derivational, question — it depends on how strongly \(\|g\|^2\) covaries with \(G\) in the specific policy/task).

### 11. Counterexample
Construct any policy/reward pair where \(\|g\|^2\) and \(G\) are strongly correlated (e.g. states where the score norm is large exactly when returns are unusually large or small); there \(b^\star\ne V^\pi(s)\) by a wide margin, and using \(V^\pi(s)\) as the baseline leaves a demonstrably larger residual variance than \(b^\star\) would.

### 12. Neighboring objects
Classical Monte Carlo control variates; Object 10.C's \(V^\pi(s)\) as the practical stand-in.

### 13. Executable consequences
Predicts that swapping a fitted value-function baseline for the exact \(b^\star\) formula (estimable empirically within a batch via the weighted-average formula in (10.B)) should measurably reduce gradient-estimate variance in an ablation, even though both remain unbiased — a clean, falsifiable experiment distinguishing "bias" from "variance" claims.

### 14. Oral examination prompts
- Why is \(V^\pi(s)=\mathbb E[G\mid s]\) not, in general, the variance-minimizing scalar baseline — what norm-weighting would make it exactly optimal?
- Show explicitly that the objective in Step 1 is convex in \(b\).

---

## Object 10.C — State-value, action-value, and advantage

### 1. Ontological type
Three **functionals** of the policy \(\pi\): expectations of the return under three different conditioning sets. The foundational REPRESENT objects (Design Contract §4) of every actor-critic method.

### 2. The obstruction
Object 10.A licenses *any* state-only baseline; a principled, reusable, learnable one is needed. Separately, one wants a *per-action* measure of "how much better than typical" an action was — this cannot be \(Q^\pi(s,a)\) alone (Object 10.A §10 shows action-dependent quantities cannot be subtracted for free), so a normalized, zero-mean-by-construction quantity is needed.

### 3–5. Primitive data, assumptions, construction
\[
V^\pi(s) := \mathbb E_\pi\big[G_t\mid s_t=s\big], \qquad Q^\pi(s,a) := \mathbb E_\pi\big[G_t\mid s_t=s,\,a_t=a\big], \qquad A^\pi(s,a) := Q^\pi(s,a)-V^\pi(s).
\]
No extra assumptions beyond the existence and integrability of these conditional expectations (guaranteed, e.g., by bounded rewards and \(\gamma<1\), or by finite-horizon trajectories).

### 6. Step-by-step derivation — the zero-mean property of the advantage
This is the one nontrivial claim to verify, not just define: for fixed \(s\),
\[
\mathbb E_{a\sim\pi(\cdot\mid s)}\big[A^\pi(s,a)\big] = \sum_a\pi(a\mid s)\,Q^\pi(s,a) - V^\pi(s).
\]
By the law of total expectation applied to the definition of \(V^\pi\) (conditioning \(G_t\mid s_t=s\) further on \(a_t\)):
\[
V^\pi(s) = \mathbb E_{a\sim\pi(\cdot\mid s)}\big[\mathbb E[G_t\mid s_t=s,a_t=a]\big] = \sum_a\pi(a\mid s)\,Q^\pi(s,a).
\]
Substituting,
\[
\mathbb E_{a\sim\pi}[A^\pi(s,a)] = \sum_a\pi(a\mid s)Q^\pi(s,a) - \sum_a\pi(a\mid s)Q^\pi(s,a) = 0. \tag{10.C}
\]
**[D]**, and this is the precise sense in which \(A^\pi\) expresses "goodness of an action relative to the policy's own average behavior at that state," rather than an absolute quality measure.

### 7. Equivalent forms
\(Q^\pi(s,a)=r(s,a)+\gamma\,\mathbb E_{s'}[V^\pi(s')]\) (a Bellman-style one-step form, proved as part of Object 10.D); \(A^\pi(s,a)=\mathbb E_{s'}[r(s,a,s')+\gamma V^\pi(s')-V^\pi(s)]\), which is exactly the *expected* TD residual (Object 10.E gives the *sampled* version).

### 8. Invariances and symmetries
\(A^\pi\) is invariant to adding any state-only function \(c(s)\) to both \(Q^\pi\) and \(V^\pi\) simultaneously (it cancels in the subtraction) — a reflection of the same baseline-invariance symmetry as Object 10.A, now built into the definition itself rather than proved as an external fact about an estimator.

### 9. Geometry / probability / computation
\(V^\pi\) and \(Q^\pi\) are conditional-expectation projections of the return random variable onto successively finer \(\sigma\)-algebras (conditioning on \(s\) alone vs. on \((s,a)\)); \(A^\pi\) is literally the "action effect," the deviation of the finer conditional mean from the coarser one — structurally identical to a one-way ANOVA decomposition (grand-mean-removed group effect), reappearing here in a sequential-decision setting.

### 10. Boundary of validity
These are all *policy-relative* objects — \(V^\pi,Q^\pi,A^\pi\) all carry the superscript \(\pi\) precisely because they are defined by expectation under trajectories generated by that specific policy; changing the policy (as every gradient step does) changes all three functionals, which is exactly why the fixed-point apparatus of Object 10.D is needed to make them well defined and computable rather than a moving target chased forever.

### 11. Counterexample
None needed at the definitional level; the interesting failure mode is deferred to Object 10.D (nonconvergence of naive iterative estimation without the contraction property).

### 12. Neighboring objects
Reward-to-go \(G_t\) (Object 9.C) as the raw random variable being conditioned; the Bellman operator (Object 10.D) as the recursive machinery that makes \(V^\pi\) computable without enumerating full trajectories; GAE (Object 10.F), which is an estimator *of* \(A^\pi\), not a redefinition of it.

### 13. Executable consequences
Predicts that a correct actor-critic codebase maintains a separate value network \(V_\phi(s)\) trained by regression toward observed (or bootstrapped) returns, entirely independent of the policy network's parameters at the level of *gradient flow* (Object 9.D §10–11), even though both networks may share architecture or even a trunk with a stop-gradient boundary.

### 14. Oral examination prompts
- Derive (10.C) from the definitions alone, explicitly invoking the law of total expectation.
- Why must \(V^\pi\), \(Q^\pi\), and \(A^\pi\) all carry a policy superscript, and what breaks if this is forgotten during an update?

---

## Object 10.D — The Bellman expectation operator as a contraction (Banach fixed point)

### 1. Ontological type
An **operator** on the Banach space of bounded real-valued functions on the state space, equipped with the sup norm — together with a proof that it is a contraction, hence (by the Banach fixed-point theorem) possesses a unique fixed point reachable by iteration from any starting point. This is the piece of machinery in Regime B with no analogue anywhere in Regime A's toolkit.

### 2. The obstruction
\(V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s]\) is defined via an infinite (or long) sum over the whole future trajectory — not obviously computable without literally averaging complete rollouts. The obstruction is to find a *recursive*, one-step characterization of \(V^\pi\), and then to establish that this recursive characterization is not just consistent but **uniquely solvable and iteratively approximable**.

### 3. Primitive data
The one-step return decomposition \(G_t = r_t + \gamma G_{t+1}\) (immediate reward plus discounted continuation); the policy \(\pi\); the environment transition \(P\); a discount \(\gamma\in[0,1)\); boundedness of the reward (or of \(V^\pi\) itself).

### 4. Assumptions
\(\gamma<1\) strictly; rewards (or \(V^\pi\)) bounded, so that sup-norm quantities are finite; the space of bounded real-valued functions on the state space \(\mathcal S\) with the sup norm, \((\mathcal B(\mathcal S),\|\cdot\|_\infty)\), is a Banach space — a standard fact (bounded functions with sup norm form a complete normed space; completeness follows because a uniformly Cauchy sequence of bounded functions converges uniformly to a bounded function).

### 5. Construction
Define the **Bellman expectation operator** \(T^\pi:\mathcal B(\mathcal S)\to\mathcal B(\mathcal S)\) by
\[
(T^\pi V)(s) := \mathbb E_{a\sim\pi(\cdot\mid s),\,s'\sim P(\cdot\mid s,a)}\big[r(s,a,s') + \gamma V(s')\big].
\]
Show \(V^\pi\) is a fixed point of \(T^\pi\); show \(T^\pi\) is a \(\gamma\)-contraction; invoke Banach.

### 6. Step-by-step derivation

**Step 1 (one-step decomposition of the return).**
\[
G_t = r_t + \gamma G_{t+1}
\]
by definition of the discounted return as a recursive sum (this is an algebraic identity on realized trajectories, not yet a statement about expectations).

**Step 2 (take conditional expectation and use the tower rule).**
\[
V^\pi(s) = \mathbb E_\pi[G_t\mid s_t=s] = \mathbb E_\pi[r_t+\gamma G_{t+1}\mid s_t=s] = \mathbb E_{a,s'}\Big[r(s,a,s') + \gamma\,\mathbb E_\pi[G_{t+1}\mid s_{t+1}=s']\Big],
\]
where the inner tower-rule step conditions further on \((a_t,s_{t+1})=(a,s')\), uses the Markov property (the future depends on the past only through \(s_{t+1}\)) to replace \(\mathbb E[G_{t+1}\mid s_t=s,a_t=a,s_{t+1}=s']\) by \(\mathbb E[G_{t+1}\mid s_{t+1}=s']=V^\pi(s')\). Substituting,
\[
V^\pi(s) = \mathbb E_{a\sim\pi(\cdot\mid s),\,s'\sim P(\cdot\mid s,a)}\big[r(s,a,s') + \gamma V^\pi(s')\big] = (T^\pi V^\pi)(s).
\]

**Conclusion (fixed-point property):**
\[
\boxed{\ V^\pi = T^\pi V^\pi\ } \tag{10.D-i}
\]
**[D]**

**Step 3 (contraction property — the inequality, proved in full, not merely stated).** For any two \(V,W\in\mathcal B(\mathcal S)\) and any state \(s\):
\[
(T^\pi V)(s) - (T^\pi W)(s) = \mathbb E_{a,s'}\big[r(s,a,s')+\gamma V(s')\big] - \mathbb E_{a,s'}\big[r(s,a,s')+\gamma W(s')\big] = \gamma\,\mathbb E_{a,s'}\big[V(s')-W(s')\big],
\]
since \(r(s,a,s')\) is identical in both terms and cancels exactly, and expectation is linear. Taking absolute values and using \(|\mathbb E[X]|\le\mathbb E[|X|]\) (Jensen/triangle inequality for integrals):
\[
\big|(T^\pi V)(s)-(T^\pi W)(s)\big| = \gamma\,\big|\mathbb E_{a,s'}[V(s')-W(s')]\big| \le \gamma\,\mathbb E_{a,s'}\big[|V(s')-W(s')|\big].
\]
Since \(|V(s')-W(s')|\le\sup_{s''}|V(s'')-W(s'')| = \|V-W\|_\infty\) pointwise for every realized \(s'\), and \(a,s'\) are drawn from a probability distribution (total mass \(1\)),
\[
\mathbb E_{a,s'}\big[|V(s')-W(s')|\big] \le \mathbb E_{a,s'}\big[\|V-W\|_\infty\big] = \|V-W\|_\infty
\]
(the expectation of a constant is that constant). Combining,
\[
\big|(T^\pi V)(s)-(T^\pi W)(s)\big| \le \gamma\,\|V-W\|_\infty \quad\text{for every } s.
\]
Taking the supremum over \(s\) on the left-hand side:
\[
\boxed{\ \|T^\pi V - T^\pi W\|_\infty \le \gamma\,\|V-W\|_\infty.\ } \tag{10.D-ii}
\]
Since \(\gamma<1\) (assumption), \(T^\pi\) is a strict contraction on \((\mathcal B(\mathcal S),\|\cdot\|_\infty)\). **[D]**

**Step 4 (invoke Banach fixed-point theorem).** The Banach fixed-point theorem states: if \((X,d)\) is a nonempty complete metric space and \(T:X\to X\) satisfies \(d(Tx,Ty)\le k\,d(x,y)\) for some \(k<1\) and all \(x,y\in X\), then \(T\) has a **unique** fixed point \(x^\star\in X\), and for any \(x_0\in X\) the iterates \(x_{n+1}=Tx_n\) converge to \(x^\star\) with \(d(x_n,x^\star)\le k^n d(x_0,x^\star)\) (geometric convergence). Here \(X=\mathcal B(\mathcal S)\) is complete (assumption 4), \(T=T^\pi\), \(k=\gamma<1\) (Step 3). All hypotheses are verified.

**Conclusion:**
\[
\boxed{\ \exists!\, V^\star\in\mathcal B(\mathcal S):\ T^\pi V^\star = V^\star,\quad\text{and } V_{k+1}:=T^\pi V_k \to V^\star \text{ geometrically for any } V_0.\ } \tag{10.D-iii}
\]
By Step 2, \(V^\pi\) is *a* fixed point; by uniqueness, it is *the* fixed point, so the abstract limit \(V^\star\) of Step 4 coincides with the concretely defined \(V^\pi\) of Object 10.C. This licenses **policy evaluation by iteration** (repeatedly applying \(T^\pi\) to any starting guess, e.g. \(V_0\equiv0\)) as a provably convergent algorithm, entirely independent of ever sampling full-length trajectories. **[D]**

### 7. Equivalent forms
The same argument applied to the Bellman *optimality* operator \((T^\star V)(s)=\max_a\mathbb E_{s'}[r(s,a,s')+\gamma V(s')]\) (replacing the policy-averaged action with a max) yields an identical contraction proof (the max of two functions is \(1\)-Lipschitz in sup norm, so the same bound (10.D-ii) goes through with an extra, standard step) — not derived here, but structurally identical, and the basis of value iteration for \(Q^\star,V^\star\) (the optimal, not merely on-policy, value function).

### 8. Invariances and symmetries
The contraction constant is exactly \(\gamma\), never better, for a generic MDP — a sharp, tight bound (there exist reward/transition configurations achieving equality in (10.D-ii)), which is why \(\gamma\) is simultaneously "the discount" and "the convergence rate" of every value-based method built on this operator.

### 9. Geometry / probability / computation
Geometrically: \(T^\pi\) is a strict contraction mapping \(\mathcal B(\mathcal S)\) into itself; probabilistically: it is a one-step Bellman backup, an expectation over one transition; computationally **[C]**: iterating \(T^\pi\) is *tabular policy evaluation* when the state space is enumerable, and *fitted* policy evaluation (regressing a function approximator \(V_\phi\) toward \(T^\pi V_\phi\)-bootstrapped targets) when it is not — the entire basis of every value-network training loop downstream (Object 10.E, Object 10.F, Chapter 11's critic).

### 10. Boundary of validity
The proof required \(\gamma<1\) strictly (an undiscounted, \(\gamma=1\), infinite-horizon average-reward setting needs an entirely different fixed-point argument, not covered here) and boundedness (unbounded rewards break the sup-norm completeness argument and require different function spaces, e.g. weighted sup norms). **[D]** for the stated hypotheses; the \(\gamma=1\) case is a genuine boundary, not a minor technicality.

### 11. Counterexample
With function approximation (a value **network** rather than a tabular value), the *projected* Bellman operator (project-then-backup) is **not**, in general, a contraction in the same norm — this is the well-documented instability source ("deadly triad": function approximation + bootstrapping + off-policy data) in approximate dynamic programming; the clean contraction proof above is exact only in the tabular/exact-representation setting.

### 12. Neighboring objects
Value iteration and policy iteration (built on \(T^\pi\)/\(T^\star\)); TD learning (Object 10.E) as a *stochastic-approximation* (sampled, single-transition) version of the same backup, replacing the exact expectation in \(T^\pi\) with a one-sample estimate; the "deadly triad" as the named failure mode of Counterexample §11.

### 13. Executable consequences
Predicts that a from-scratch tabular policy-evaluation implementation — repeatedly applying \((T^\pi V)(s)=\sum_a\pi(a|s)\sum_{s'}P(s'|s,a)[r+\gamma V(s')]\) to an arbitrary \(V_0\) — must converge geometrically to the same fixed point regardless of \(V_0\), a directly testable claim (log \(\|V_k - V_{k-1}\|_\infty\) and confirm geometric decay with rate \(\approx\gamma\)).

### 14. Oral examination prompts
- Reproduce the contraction inequality (10.D-ii) from scratch, identifying exactly where boundedness of the reward and \(\gamma<1\) are each used.
- State the Banach fixed-point theorem precisely (hypotheses and conclusion) and map each hypothesis onto the Bellman-operator setting.
- What changes in the contraction proof when moving from \(T^\pi\) to the optimality operator \(T^\star\) with a \(\max\) instead of an expectation over actions?

---

## Object 10.E — The TD residual as a one-step advantage estimator

### 1. Ontological type
A **stochastic-approximation instantiation** of the Bellman backup (Object 10.D): a single-sample, unbiased-in-conditional-expectation estimator built from one transition rather than the full expectation defining \(T^\pi\).

### 2. The obstruction
\((T^\pi V)(s)\) requires an expectation over the (generally unknown, or expensive-to-enumerate) action and transition distributions. In model-free learning, only single sampled transitions \((s_t,a_t,r_t,s_{t+1})\) are available. The obstruction is to build an estimator from one transition whose *conditional* expectation recovers the quantity of interest.

### 3–5. Primitive data, assumptions, construction
Given a value approximation \(V\) (not necessarily equal to \(V^\pi\) yet) and a sampled transition \((s_t,a_t,r_t,s_{t+1})\), define the **TD residual**
\[
\delta_t := r_t + \gamma V(s_{t+1}) - V(s_t).
\]

### 6. Step-by-step derivation

**Step 1 (relate the return-based and Bellman-based definitions of \(Q^\pi\)).** First establish, as a lemma needed below, that the return-conditional definition of \(Q^\pi\) (Object 10.C) agrees with a one-step Bellman-style definition. Using \(G_t=r_t+\gamma G_{t+1}\) (Object 10.D Step 1) and the tower rule exactly as in Object 10.D Step 2, but now conditioning on \((s_t,a_t)=(s,a)\) rather than \(s_t=s\) alone:
\[
Q^\pi(s,a) = \mathbb E[G_t\mid s_t=s,a_t=a] = \mathbb E_{s'\sim P(\cdot\mid s,a)}\big[r(s,a,s')+\gamma\,\mathbb E[G_{t+1}\mid s_{t+1}=s']\big] = \mathbb E_{s'}\big[r(s,a,s')+\gamma V^\pi(s')\big]. \tag{10.E-i}
\]

**Step 2 (take the conditional expectation of \(\delta_t\), assuming \(V=V^\pi\)).**
\[
\mathbb E[\delta_t\mid s_t,a_t] = \mathbb E\big[r_t+\gamma V^\pi(s_{t+1})\mid s_t,a_t\big] - V^\pi(s_t),
\]
where \(V(s_t)=V^\pi(s_t)\) is deterministic given \(s_t\) and pulls out of the conditional expectation unchanged. By (10.E-i), the first term is exactly \(Q^\pi(s_t,a_t)\):
\[
\mathbb E[\delta_t\mid s_t,a_t] = Q^\pi(s_t,a_t) - V^\pi(s_t) = A^\pi(s_t,a_t) \tag{10.E-ii}
\]
by the definition of advantage (Object 10.C). **[D]**

**Conclusion:** the TD residual \(\delta_t\), computed from a **single** sampled transition, is an unbiased estimator of \(A^\pi(s_t,a_t)\) conditional on \((s_t,a_t)\) — **provided** \(V=V^\pi\) exactly. If \(V\ne V^\pi\) (the practical case, since \(V\) is itself being fitted), \(\delta_t\) is a *biased* estimator of the true advantage, with bias controlled by \(\|V-V^\pi\|\) — an **[E]**-flagged, approximation-quality-dependent statement, not a **[D]** one, in the realistic case.

### 7. Equivalent forms
\(\delta_t = r_t+\gamma V(s_{t+1})-V(s_t)\) (canonical); \(\delta_t\) as the single-step special case (\(n=1\)) of the \(n\)-step advantage estimator family formalized in Object 10.F.

### 8. Invariances and symmetries
None beyond those already inherited from \(V^\pi,Q^\pi,A^\pi\) (Object 10.C §8) when \(V=V^\pi\) exactly.

### 9. Geometry / probability / computation
Probabilistically, \(\delta_t\) is exactly the *sampled* version of the Bellman backup error \((T^\pi V)(s_t)-V(s_t)\) restricted to the single realized action/transition rather than averaged over \(\pi\) and \(P\) — the bridge from Object 10.D's exact operator to a model-free, single-rollout quantity. Computationally **[C]**: \(\delta_t\) is the fundamental unit consumed by every temporal-difference method (TD(0), Q-learning's analogue, actor-critic advantage estimates, and Object 10.F's GAE), each requiring only two value-network evaluations and one reward per timestep.

### 10. Boundary of validity
Unbiasedness (10.E-ii) is conditional on \(V=V^\pi\); with a learned, imperfect \(V_\phi\), \(\delta_t\) trades some bias for a large reduction in variance relative to a full Monte Carlo return-based advantage estimate \(G_t-V(s_t)\) — the classical bias/variance axis that Object 10.F's \(\lambda\) parameter is built to traverse continuously.

### 11. Counterexample
If \(V\) is badly wrong at exactly the boundary states visited (e.g. undertrained at rarely-seen states), \(\delta_t\) can have persistent, non-random sign errors at those states — a concrete, checkable failure mode distinguishing "TD bias from approximation error" from "TD's designed unbiasedness under exact \(V^\pi\)."

### 12. Neighboring objects
The Bellman operator (Object 10.D), of which this is the sampled analogue; \(n\)-step returns and GAE (Object 10.F); TD(0) value-learning updates \(V(s_t)\leftarrow V(s_t)+\alpha\,\delta_t\) (a stochastic-approximation fixed-point iteration toward \(V^\pi\), structurally a Robbins–Monro scheme riding on top of Object 10.D's contraction).

### 13. Executable consequences
Predicts that a value network trained by regressing toward TD-bootstrapped targets \(r_t+\gamma V(s_{t+1})\) (rather than full Monte Carlo returns) will show markedly lower target variance but nonzero bias early in training, an effect directly measurable by comparing the two target constructions' empirical variance and their distance from a Monte-Carlo-estimated ground truth on a small enough environment.

### 14. Oral examination prompts
- Prove (10.E-ii) from the definitions, being explicit about exactly where \(V=V^\pi\) is used and what fails if it is not exact.
- Derive (10.E-i), the one-step Bellman form of \(Q^\pi\), as a standalone lemma.

---

## Object 10.F — Generalized Advantage Estimation (GAE) as a \(\lambda\)-geometric mixture of \(n\)-step estimators

### 1. Ontological type
An **estimator family**, parametrized by \((\gamma,\lambda)\), interpolating continuously between the single-step TD residual (Object 10.E, high bias/low variance) and the full Monte-Carlo return-based advantage (Object 9.C's \(G_t-V(s_t)\), zero bias under \(V=V^\pi\) but high variance).

### 2. The obstruction
Neither extreme is generically ideal: the one-step TD residual (Object 10.E) has low variance but bias whenever \(V\ne V^\pi\); the full Monte Carlo advantage has no such bias but pays for it in variance that grows with trajectory length. The obstruction is to construct a single estimator with a **continuously tunable** bias/variance trade-off, not a binary choice between the two extremes.

### 3–4. Primitive data / assumptions
The TD residual sequence \(\delta_t,\delta_{t+1},\delta_{t+2},\dots\) (Object 10.E); a mixing parameter \(\lambda\in[0,1]\); boundedness/summability sufficient to justify the infinite-series manipulations below (e.g. bounded rewards and value function, \(|\gamma\lambda|<1\), which holds automatically since \(\gamma<1,\lambda\le1\)).

### 5. Construction
First define the **\(n\)-step advantage estimator**
\[
\widehat A_t^{(n)} := \sum_{l=0}^{n-1}\gamma^l r_{t+l} + \gamma^n V(s_{t+n}) - V(s_t)
\]
(bootstrap after \(n\) real steps, using \(V\) for everything beyond); then define GAE as the \((1-\lambda)\)-weighted geometric average over all \(n\), and separately as the direct exponentially-discounted sum of TD residuals; prove the two coincide.

### 6. Step-by-step derivation

**Step 1 (the \(n=1\) case recovers the TD residual).**
\[
\widehat A_t^{(1)} = r_t + \gamma V(s_{t+1}) - V(s_t) = \delta_t
\]
by direct substitution \(n=1\) into the definition — matches Object 10.E exactly.

**Step 2 (telescoping identity: \(\widehat A_t^{(n)}\) equals a partial sum of TD residuals).** Claim:
\[
\widehat A_t^{(n)} = \sum_{l=0}^{n-1}\gamma^l\,\delta_{t+l}.
\]
Proof — expand the right-hand side using the definition of \(\delta_{t+l}=r_{t+l}+\gamma V(s_{t+l+1})-V(s_{t+l})\):
\[
\sum_{l=0}^{n-1}\gamma^l\delta_{t+l} = \sum_{l=0}^{n-1}\gamma^l r_{t+l} \;+\; \sum_{l=0}^{n-1}\gamma^{l+1}V(s_{t+l+1}) \;-\; \sum_{l=0}^{n-1}\gamma^l V(s_{t+l}).
\]
Reindex the middle sum by \(l'=l+1\) (so it runs over \(l'=1,\dots,n\)):
\[
\sum_{l=0}^{n-1}\gamma^{l+1}V(s_{t+l+1}) = \sum_{l'=1}^{n}\gamma^{l'}V(s_{t+l'}).
\]
Subtracting the last sum in the original expression (\(l'=0,\dots,n-1\)) from this reindexed one, all terms with \(l'=1,\dots,n-1\) cancel exactly (telescoping), leaving only the boundary terms \(l'=n\) (from the middle sum) and \(l'=0\) (from the last sum, with a minus sign):
\[
\sum_{l'=1}^n\gamma^{l'}V(s_{t+l'}) - \sum_{l=0}^{n-1}\gamma^l V(s_{t+l}) = \gamma^n V(s_{t+n}) - V(s_t).
\]
Hence
\[
\sum_{l=0}^{n-1}\gamma^l\delta_{t+l} = \sum_{l=0}^{n-1}\gamma^l r_{t+l} + \gamma^n V(s_{t+n}) - V(s_t) = \widehat A_t^{(n)}. \tag{10.F-i}
\]
**[D]**, an exact algebraic identity, no approximation.

**Step 3 (define GAE as the \((1-\lambda)\)-geometric mixture of all \(n\)-step estimators).**
\[
\widehat A_t^{\mathrm{GAE}(\gamma,\lambda)} := (1-\lambda)\sum_{n=1}^\infty \lambda^{n-1}\,\widehat A_t^{(n)}.
\]
(The prefactor \((1-\lambda)\) normalizes the geometric weights \(\lambda^{n-1}\) to sum to \(1\) over \(n=1,2,\dots\), so this is a genuine convex/weighted average of the \(n\)-step estimators, interpretable as "expected \(n\)-step estimator under \(n\sim\mathrm{Geometric}(1-\lambda)\).")

**Step 4 (substitute the telescoping identity and exchange the order of summation).** Using (10.F-i),
\[
\widehat A_t^{\mathrm{GAE}} = (1-\lambda)\sum_{n=1}^\infty\lambda^{n-1}\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}.
\]
This is a sum over the region \(\{(n,l): n\ge1,\ 0\le l\le n-1\}\) of the plane, i.e. \(\{(n,l): l\ge0,\ n\ge l+1\}\); provided the double series is absolutely convergent (guaranteed here by \(0\le\lambda\le1\), \(0\le\gamma<1\), and boundedness of \(\delta\), which together make every term dominated by a convergent geometric bound — a Fubini/Tonelli-style justification for reordering), we may sum over \(l\) on the outside and \(n\) on the inside instead:
\[
\widehat A_t^{\mathrm{GAE}} = (1-\lambda)\sum_{l=0}^\infty\gamma^l\delta_{t+l}\sum_{n=l+1}^\infty\lambda^{n-1}.
\]

**Step 5 (evaluate the inner geometric series).**
\[
\sum_{n=l+1}^\infty\lambda^{n-1} = \lambda^l+\lambda^{l+1}+\cdots = \frac{\lambda^l}{1-\lambda} \qquad(\text{geometric series}, |\lambda|<1).
\]

**Step 6 (substitute back and simplify).**
\[
\widehat A_t^{\mathrm{GAE}} = (1-\lambda)\sum_{l=0}^\infty\gamma^l\delta_{t+l}\cdot\frac{\lambda^l}{1-\lambda} = \sum_{l=0}^\infty(\gamma\lambda)^l\,\delta_{t+l}.
\]

**Conclusion:**
\[
\boxed{\ \widehat A_t^{\mathrm{GAE}(\gamma,\lambda)} = \sum_{l=0}^\infty(\gamma\lambda)^l\,\delta_{t+l} = (1-\lambda)\sum_{n=1}^\infty\lambda^{n-1}\widehat A_t^{(n)}\ } \tag{10.F}
\]
— the two candidate definitions (direct exponentially-discounted sum of TD residuals, and \((1-\lambda)\)-geometric mixture of \(n\)-step advantage estimators) are **exactly equal**, not merely similar in spirit, and the equality is a convergent-series manipulation with every step justified. **[D]** This completes, with a full proof, the identity the source material states without derivation.

In finite-horizon practice, both series truncate at the episode length \(T-t\); the truncated identity holds by the identical finite-sum telescoping argument (Step 2 applied with \(n\le T-t\), and Step 4's double sum restricted to a finite triangular region, no convergence subtlety needed).

### 7. Equivalent forms
\(\lambda=0\): \(\widehat A_t^{\mathrm{GAE}(\gamma,0)}=\delta_t\), the pure one-step TD residual (Object 10.E) — low variance, biased whenever \(V\ne V^\pi\). \(\lambda=1\): \(\widehat A_t^{\mathrm{GAE}(\gamma,1)}=\sum_{l=0}^\infty\gamma^l\delta_{t+l}\), which telescopes (by the same Step-2-style argument taken to infinity) to \(\sum_l\gamma^l r_{t+l}-V(s_t)=G_t-V(s_t)\), the full Monte Carlo advantage (Object 9.C's baseline-subtracted return, unbiased under \(V=V^\pi\) irrelevant since \(V\) then only ever contributes the subtracted baseline, not a bootstrap).

### 8. Invariances and symmetries
\(\lambda\) is a genuine bias/variance dial: as \(\lambda\) increases from \(0\) to \(1\), the estimator continuously interpolates from Object 10.E's extreme to the full-return extreme, with every intermediate \(\lambda\) a legitimate convex combination (weights \((1-\lambda)\lambda^{n-1}\) form a valid probability distribution over \(n\ge1\)) — this convexity is exactly what guarantees the estimator remains well defined (a finite, meaningful mixture) for every \(\lambda\in[0,1)\), and by the limiting argument at \(\lambda=1\) as well.

### 9. Geometry / probability / computation
Probabilistically, \(\widehat A_t^{\mathrm{GAE}}\) is literally an expectation over a random truncation horizon \(n\sim\mathrm{Geometric}(1-\lambda)\) of the \(n\)-step estimator — a genuinely interpretable mixture, not an ad hoc weighting scheme. Computationally **[C]**, (10.F)'s left-hand form is implemented as a single reverse (from \(t=T-1\) down to \(t=0\)) recursive pass: \(\widehat A_t = \delta_t + \gamma\lambda\,\widehat A_{t+1}\) (an immediate consequence of factoring one term of the geometric series out of the sum), costing \(O(T)\) per trajectory — dramatically cheaper than materializing all \(n\)-step estimators separately.

### 10. Boundary of validity
The bias of \(\widehat A_t^{\mathrm{GAE}}\) at any \(\lambda<1\) is inherited entirely from the bias of the underlying \(\delta_{t+l}=r+\gamma V(s')-V(s)\) terms whenever \(V\ne V^\pi\) (Object 10.E §10); (10.F) itself is an **exact** algebraic identity between two ways of writing the *same* estimator — it does not, by itself, say anything about that estimator's bias relative to the true \(A^\pi\), which is a separate, approximation-quality-dependent (**[E]**) question governed by how good \(V\) is and by the truncation/finite-horizon effects.

### 11. Counterexample
At \(\lambda=0\) with a badly miscalibrated \(V\), \(\widehat A_t^{\mathrm{GAE}(\gamma,0)}=\delta_t\) can have a large, persistent bias relative to \(A^\pi(s_t,a_t)\); increasing \(\lambda\) toward \(1\) provably (by the mixture structure, Step 3) shifts weight toward less-biased, higher-variance longer-horizon estimators — a directly measurable trade-off in an ablation sweeping \(\lambda\in\{0,0.9,0.95,0.99,1\}\).

### 12. Neighboring objects
The TD residual (Object 10.E) as the \(\lambda=0\) endpoint; the Monte Carlo advantage (Object 9.C plus Object 10.C) as the \(\lambda=1\) endpoint; \(n\)-step TD methods in general (of which GAE is the smooth, exponentially-weighted version rather than a fixed choice of \(n\)); PPO (Chapter 11), which consumes \(\widehat A_t^{\mathrm{GAE}}\) directly as its advantage estimate.

### 13. Executable consequences
Predicts the exact recursive implementation `A[t] = delta[t] + gamma*lam*A[t+1]` (computed backward over a trajectory, with `A[T]=0` at the terminal boundary), and predicts that setting `lam=0` in this implementation must reproduce the plain TD-residual array exactly, while `lam=1` must reproduce (up to numerical truncation at the episode end) the Monte-Carlo-return-minus-baseline array — both are unit-testable identities directly following from (10.F) and §7.

### 14. Oral examination prompts
- Reproduce the full telescoping-then-reordering proof of (10.F) from a blank page, including the justification for exchanging the order of summation.
- Derive the \(O(T)\) backward-recursion implementation of GAE directly from the closed-form series in (10.F).
- What, precisely, does \(\lambda\) trade off, and why does \(\lambda=1\) not eliminate all approximation error even though it recovers the full Monte Carlo return?

---

# Chapter 11 — Importance Ratio, PPO, and Trust-Region Intuition

## 0. Roadmap coordinate

Chapters 9–10 assumed every sampled trajectory is used for exactly one gradient step, drawn fresh from the *current* \(\pi_\theta\) — the on-policy assumption baked into (9.A)'s expectation \(\mathbb E_{\tau\sim p_\theta}\). Chapter 11 removes that assumption: data collected under an older policy \(\pi_{\mathrm{old}}\) is reused for several gradient steps against the *current* \(\theta\), which is now different from the policy that generated the data. This is a SOURCE-slot change in the typed grammar (§4 table at the top of this part) — from "current-policy rollout" to "stale rollout, reweighted" — and it is the reason Chapter 11 needs a new mathematical object, the importance ratio, plus a new REGULATE mechanism (clipping) to keep the resulting update from becoming unstable.

---

## Object 11.A — The importance-ratio identity

### 1. Ontological type
A **change-of-measure identity**: rewrites an expectation under one distribution as an expectation under a different distribution, reweighted pointwise by a likelihood ratio. A completely general probabilistic fact (importance sampling), specialized here to policy distributions.

### 2. The obstruction
The data available was sampled from \(\pi_{\mathrm{old}}\), but the quantity needed for a gradient step is an expectation under the *current* \(\pi_\theta\) (Object 9.A's identity is fundamentally on-policy: it is an expectation under the very law being differentiated). Resampling fresh trajectories from \(\pi_\theta\) at every gradient step is the on-policy default (Chapters 9–10) but is sample-inefficient — the obstruction is to reuse already-collected \(\pi_{\mathrm{old}}\)-sampled data to estimate a \(\pi_\theta\)-expectation without bias.

### 3–4. Primitive data / assumptions
Two policies over the same action space at a given state, \(\pi_\theta\) and \(\pi_{\mathrm{old}}\); a function \(f(a)\) to be averaged (in Chapter 11's use, \(f\) will be an advantage-weighted quantity). **Absolute continuity / support condition:** \(\pi_{\mathrm{old}}(a\mid s)>0\) wherever \(\pi_\theta(a\mid s)f(a)\ne0\) — i.e. \(\pi_\theta\) must not place probability mass on actions \(\pi_{\mathrm{old}}\) assigns zero probability to (else the reweighting divides by zero / the identity below is simply not defined there).

### 5–6. Construction and derivation

**Step 1 (write the target expectation as a sum/integral).**
\[
\mathbb E_{a\sim\pi_\theta}[f(a)] = \sum_a \pi_\theta(a)\,f(a).
\]

**Step 2 (multiply and divide by \(\pi_{\mathrm{old}}(a)\), the exact same algebraic device as Object 9.A Step 2, now applied to a full distribution rather than a score).** Wherever \(\pi_{\mathrm{old}}(a)>0\) (assumption above),
\[
\pi_\theta(a)f(a) = \pi_{\mathrm{old}}(a)\cdot\frac{\pi_\theta(a)}{\pi_{\mathrm{old}}(a)}\cdot f(a).
\]

**Step 3 (reassemble as an expectation under \(\pi_{\mathrm{old}}\)).**
\[
\sum_a\pi_\theta(a)f(a) = \sum_a\pi_{\mathrm{old}}(a)\,r_\theta(a)\,f(a) = \mathbb E_{a\sim\pi_{\mathrm{old}}}\big[r_\theta(a)\,f(a)\big], \qquad r_\theta(a):=\frac{\pi_\theta(a\mid s)}{\pi_{\mathrm{old}}(a\mid s)}.
\]

**Conclusion:**
\[
\boxed{\ \mathbb E_{a\sim\pi_\theta}[f(a)] = \mathbb E_{a\sim\pi_{\mathrm{old}}}\big[r_\theta(a)\,f(a)\big]\ } \tag{11.A}
\]
**[D]**, exact under the support condition; \(r_\theta(a)\) is the **importance ratio**.

### 7. Equivalent forms
Trajectory-level ratio \(r_\theta(\tau)=\prod_t\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}\) (obtained by applying (11.A) termwise inside the trajectory factorization of Object 9.B, since the environment-transition factors are identical in numerator and denominator and cancel exactly, leaving only a product of per-timestep policy ratios) — in practice almost always replaced by the **per-timestep** ratio applied inside a per-timestep surrogate (Object 11.C), which avoids the product's variance exploding over long horizons.

### 8. Invariances and symmetries
\(r_\theta\equiv1\) exactly recovers the on-policy identity (Chapters 9–10) as the special case \(\pi_\theta=\pi_{\mathrm{old}}\) — Chapter 11's entire apparatus is a strict generalization, not a replacement, of Chapters 9–10's.

### 9. Geometry / probability / computation
This is the standard **importance sampling** identity from Monte Carlo theory, here specialized so both the "proposal" and "target" are (differentiable, parametrized) policies rather than generic distributions — it is exactly the same mathematical object used for off-policy Monte Carlo estimation broadly, reappearing under policy-gradient-specific notation. Computationally **[C]**: \(r_\theta(a)\) is computed as `torch.exp(new_log_prob - old_log_prob.detach())`, a numerically preferred log-space subtraction over a direct ratio of two possibly tiny probabilities.

### 10. Boundary of validity
If \(\pi_\theta\) drifts enough that it assigns non-negligible mass to actions \(\pi_{\mathrm{old}}\) rarely sampled, \(r_\theta(a)\) for those actions is estimated from very few (or zero) samples and the *ratio itself*, even though pointwise exact, becomes a high-variance quantity in Monte Carlo use — this is the practical seed of the entire clipping construction in Object 11.C. **[D]** for the exactness of (11.A) itself; **[E]** for how badly variance degrades as \(\pi_\theta\) drifts from \(\pi_{\mathrm{old}}\), which is task/policy dependent.

### 11. Counterexample
If \(\pi_\theta\) is deterministic on some action \(a^\star\) with \(\pi_{\mathrm{old}}(a^\star\mid s)=0\) exactly (e.g. \(\pi_{\mathrm{old}}\) has genuinely zero density there, not merely small), \(r_\theta(a^\star)\) is undefined/infinite and (11.A) breaks outright — a concrete illustration of why the support condition in §3–4 is not a technicality.

### 12. Neighboring objects
Off-policy evaluation and off-policy actor-critic methods generally; the general importance-sampling variance-blowup phenomenon (studied independently of RL); Object 11.B, which is the direct policy-gradient application of (11.A).

### 13. Executable consequences
Predicts that any off-policy or multi-epoch policy-gradient implementation must retain, per stored transition, the **old** log-probability \(\log\pi_{\mathrm{old}}(a_t\mid s_t)\) at collection time (a fixed, detached number, never recomputed under the current \(\theta\)) — a common and easily-caught bug is recomputing "old" log-probs under the current network, which silently makes \(r_\theta\equiv1\) always and defeats the entire off-policy correction.

### 14. Oral examination prompts
- Derive (11.A) from a blank page and state exactly where the support condition is used.
- What breaks, numerically and mathematically, if the stored "old" log-probabilities are accidentally recomputed under the current policy every epoch?

---

## Object 11.B — The unclipped conservative-policy-iteration (CPI) surrogate

### 1. Ontological type
A direct application of (11.A) to Object 10's advantage-weighted policy gradient — an off-policy-corrected surrogate objective, still unbiased, still lacking any stability control.

### 2. The obstruction
Combine Object 9.A's advantage-weighted policy gradient (as reached at the end of Chapter 10) with Object 11.A's off-policy reweighting, to get an objective computable from \(\pi_{\mathrm{old}}\)-collected data whose *gradient at* \(\theta=\theta_{\mathrm{old}}\) matches the on-policy advantage-weighted policy gradient.

### 3–6. Construction and derivation
Apply (11.A) with \(f(a)=\widehat A_t\) (the state-action advantage estimate, e.g. GAE, treated as a fixed, detached weight per Object 9.D's discipline) at each timestep independently:
\[
L^{\mathrm{CPI}}(\theta) := \mathbb E_t\big[r_t(\theta)\,\widehat A_t\big], \qquad r_t(\theta):=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}. \tag{11.B}
\]
At \(\theta=\theta_{\mathrm{old}}\), \(r_t\equiv1\) and \(\nabla_\theta L^{\mathrm{CPI}}\big|_{\theta_{\mathrm{old}}}\) reduces, by direct differentiation (\(\nabla_\theta r_t(\theta)\big|_{\theta_{\mathrm{old}}} = \nabla_\theta\log\pi_\theta(a_t\mid s_t)\big|_{\theta_{\mathrm{old}}}\), since \(\nabla_\theta r_t = r_t\nabla_\theta\log\pi_\theta\) by the same product/log-derivative identity as Object 9.A Step 2–3), to exactly the on-policy advantage-weighted score sum of Chapter 10 — so (11.B) is a legitimate surrogate whose gradient at the data-collection point matches the quantity Chapters 9–10 derived. **[D]** for this local-gradient-matching property; away from \(\theta_{\mathrm{old}}\), (11.B) is merely a *surrogate*, not (11.A) applied exactly, because \(\widehat A_t\) was estimated under \(\pi_{\mathrm{old}}\), not recomputed for each candidate \(\theta\) (a first-order/local approximation, not an exact identity for large steps — **[E]**, the surrogate's fidelity degrades with the size of the policy update).

**Interpretation:** if \(\widehat A_t>0\) (the action was better than the state's average), the term \(r_t(\theta)\widehat A_t\) increases with \(r_t\), so maximizing \(L^{\mathrm{CPI}}\) pushes \(\pi_\theta(a_t\mid s_t)\) up — increases the probability of good actions. If \(\widehat A_t<0\), the reverse: maximizing pushes probability down.

### 7. Equivalent forms
On-policy limit \(r_t\equiv1\): recovers the plain advantage-weighted policy gradient objective of Chapter 10.

### 8. Invariances and symmetries
Inherits Chapter 10's baseline-shift invariance through \(\widehat A_t\) (unaffected by the multiplicative ratio, since the ratio multiplies the already-unbiased advantage estimate, not the raw return).

### 9. Geometry / probability / computation
This surrogate is literally Kakade & Langford's Conservative Policy Iteration objective (hence "CPI"), a linearization of the true policy-improvement objective valid to first order in the size of the policy update — its exactness is a local, not global, statement, foreshadowing exactly the boundary-of-validity issue that motivates Object 11.C.

### 10. Boundary of validity
For a **finite batch** (always the practical case), an unconstrained maximization of \(L^{\mathrm{CPI}}\) can push \(r_t(\theta)\) to extreme values on the (few) samples with large \(|\widehat A_t|\), producing a large, "destructive" policy update — the update may increase \(L^{\mathrm{CPI}}\)'s *surrogate* value while decreasing the *true* underlying objective \(J(\theta)\), because the surrogate's fidelity (§6) degrades precisely as \(\theta\) moves far from \(\theta_{\mathrm{old}}\). **[E]**, an empirically well-documented failure mode of unconstrained CPI, not a derivational one.

### 11. Counterexample
A single high-\(|\widehat A_t|\) outlier sample in a batch can, under unconstrained maximization of (11.B), drive \(r_t(\theta)\) toward \(\infty\) or \(0\) for that sample's action, producing an update that overfits to one noisy advantage estimate — a concrete, reproducible instability mode.

### 12. Neighboring objects
TRPO, which addresses the same instability by an **explicit** KL-divergence trust-region constraint plus a conjugate-gradient/line-search solve (not derived in this part — a genuinely different REGULATE mechanism from PPO's, both attacking the same boundary-of-validity problem identified here); Object 11.C (PPO), which addresses it by clipping instead.

### 13. Executable consequences
Predicts that an ablation running unconstrained (11.B) — no clip, no KL penalty — will show visibly more frequent large negative jumps in true episodic return during training than the clipped version, directly attributable to the destructive-update phenomenon of §10.

### 14. Oral examination prompts
- Show explicitly that \(\nabla_\theta L^{\mathrm{CPI}}\big|_{\theta=\theta_{\mathrm{old}}}\) equals the on-policy advantage-weighted policy gradient.
- Why is (11.B) only a *local* (first-order) surrogate for the true objective, and what concretely goes wrong far from \(\theta_{\mathrm{old}}\)?

---

## Object 11.C — The PPO clipped surrogate objective, case by case

### 1. Ontological type
A **REGULATE** mechanism (Design Contract §4) grafted onto Object 11.B: a nonsmooth, deliberately-biased modification of the CPI surrogate designed to remove the *incentive* for the destructive large updates identified in Object 11.B §10, without solving an explicit constrained optimization problem (contrast: TRPO).

### 2. The obstruction
Object 11.B's instability comes from unconstrained reward for pushing \(r_t(\theta)\) arbitrarily far from \(1\) when doing so is *favorable* to the surrogate. The obstruction is to remove exactly that one-sided incentive — without discarding genuinely *unfavorable* information (large advantage-weighted evidence that the policy should move) — using only pointwise, per-sample operations (no explicit KL constraint, no second-order solve).

### 3–5. Primitive data, assumptions, construction
A clip radius \(\epsilon>0\) (a hyperparameter — **[R]**, a calibrated operational choice, not derived from first principles); the standard \(\mathrm{clip}(x,l,h):=\max(l,\min(x,h))\). Define
\[
L^{\mathrm{CLIP}}(\theta) := \mathbb E_t\Big[\min\big(r_t(\theta)\widehat A_t,\ \mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\,\widehat A_t\big)\Big]. \tag{11.C}
\]

### 6. Step-by-step derivation — full case analysis

The content of (11.C) is fully determined by working out the `min` in every region of \((r_t,\mathrm{sign}(\widehat A_t))\)-space; each case below is a direct comparison of the two arguments of the `min`, using that multiplying an inequality by a **negative** number reverses it.

**Case \(\widehat A_t>0\):**

- **Sub-case \(r_t<1-\epsilon\):** the clip **floor** is active, \(\mathrm{clip}(r_t,\cdot,\cdot)=1-\epsilon\ne r_t\). But \(\widehat A_t>0\) and \(r_t<1-\epsilon\) give \(r_t\widehat A_t<(1-\epsilon)\widehat A_t\), so `min` still selects the **unclipped** \(r_t\widehat A_t\). (The floor is active on the clip term, yet the `min` discards it — this is why the region is easy to state wrong.)
- **Sub-case \(1-\epsilon\le r_t\le1+\epsilon\):** the clip is inactive, \(\mathrm{clip}(r_t,\cdot,\cdot)=r_t\), so both arguments of `min` are \(r_t\widehat A_t\); the surrogate is simply \(r_t\widehat A_t\), **unclipped**.
- **Sub-case \(r_t>1+\epsilon\):** \(\mathrm{clip}(r_t,\cdot,\cdot)=1+\epsilon\). Since \(r_t>1+\epsilon\) and \(\widehat A_t>0\), multiplying preserves the direction: \(r_t\widehat A_t>(1+\epsilon)\widehat A_t\). The `min` therefore selects the **smaller** value, \((1+\epsilon)\widehat A_t\) — a **constant** in \(\theta\) at this sample (it no longer depends on \(r_t(\theta)\) at all). Consequently \(\nabla_\theta\) of this sample's contribution is exactly \(0\) throughout this region (a.e.; the single boundary point \(r_t=1+\epsilon\) is a measure-zero kink where the objective is continuous but not differentiable, handled in practice by whichever one-sided subgradient the branch that was active supplies).

Summary for \(\widehat A_t>0\): the surrogate rewards increasing \(r_t\) up to \(1+\epsilon\), then **flattens** — removing all incentive to push \(\pi_\theta(a_t\mid s_t)\) further above \(\pi_{\mathrm{old}}(a_t\mid s_t)\) once the ratio has already moved \(\epsilon\) past \(1\).

**Case \(\widehat A_t<0\):**

- **Sub-case \(r_t<1-\epsilon\):** \(\mathrm{clip}(r_t,\cdot,\cdot)=1-\epsilon\). Since \(r_t<1-\epsilon\) and \(\widehat A_t<0\), multiplying **reverses** the inequality: \(r_t\widehat A_t>(1-\epsilon)\widehat A_t\). The `min` selects the smaller value, \((1-\epsilon)\widehat A_t\) — again a **constant** in \(\theta\), gradient \(0\) a.e. in this region.
- **Sub-case \(1-\epsilon\le r_t\le1+\epsilon\):** clip inactive, both arguments equal \(r_t\widehat A_t\); unclipped, gradient flows normally.
- **Sub-case \(r_t>1+\epsilon\):** \(\mathrm{clip}(r_t,\cdot,\cdot)=1+\epsilon\). Since \(r_t>1+\epsilon\) and \(\widehat A_t<0\), multiplying reverses: \(r_t\widehat A_t<(1+\epsilon)\widehat A_t\). The `min` selects the **smaller** value, which is now \(r_t\widehat A_t\) itself — the **unclipped** term. Gradient flows normally here too, continuing to push \(r_t\) back down.

Summary for \(\widehat A_t<0\): the surrogate flattens only for \(r_t<1-\epsilon\) (removing incentive to decrease the action's probability *further* once it has already been suppressed by more than \(\epsilon\)); it does **not** flatten for large \(r_t\) — there is no upper cutoff removing the incentive to decrease the probability of an already-likely bad action, since that incentive is never "favorable-beyond-the-trust-region" in the sense being guarded against.

### The unifying principle — a *pessimistic* (lower) bound, one-sided by construction

Collecting all cases: `min` **always selects whichever of the two arguments is less favorable to the maximization objective at that sample.** The clip only ever *removes* an incentive that would otherwise **reward** moving \(r_t\) further from \(1\) in a direction the current sign of \(\widehat A_t\) already favors; it never removes information that the current policy is doing badly. Formally, \(L^{\mathrm{CLIP}}(\theta)\le L^{\mathrm{CPI}}(\theta)\) pointwise (since `min` of two numbers is \(\le\) either one, in particular \(\le\) the unclipped one) — **[D]**, \(L^{\mathrm{CLIP}}\) is a **lower bound** on the unclipped surrogate, and the clipping is precisely the mechanism by which "good news beyond the trust region" is discounted while "bad news" is always passed through in full.

### 7. Equivalent forms
A piecewise closed form combining all four sub-cases above; an equivalent formulation via an explicit min-max/clip-then-compare code path (`torch.min(ratio*adv, torch.clamp(ratio,1-eps,1+eps)*adv)`) matching (11.C) verbatim.

### 8. Invariances and symmetries
**Not** symmetric between the \(\widehat A_t>0\) and \(\widehat A_t<0\) cases in the sense of *where* the flat region occurs (upper cutoff for positive advantage, lower cutoff for negative advantage) — this asymmetry is not an oversight but the entire point (§6's unifying principle): the flat region always sits on the side that would otherwise reward moving away from \(\theta_{\mathrm{old}}\), never on the side reporting that the current policy is bad.

### 9. Geometry / probability / computation
Geometrically, \(L^{\mathrm{CLIP}}\) as a function of \(r_t\) for fixed \(\widehat A_t\) is a piecewise-linear function with exactly one kink, continuous but not differentiable at the kink — an a.e.-differentiable, subgradient-friendly objective, standard for direct gradient-based optimization despite the nonsmoothness. Computationally **[C]**: since the clip and min operations are elementwise, cheap, and their subgradients are supplied automatically by any standard autodiff library (both `clamp` and `min` have defined, if not unique-at-the-kink, subgradients), no special-cased optimizer logic is needed beyond forming (11.C) directly and calling `.backward()`.

### 10. Boundary of validity — heuristic, not a theorem
PPO-clip is a **[E]**-flagged engineering heuristic, explicitly **not** a proof of monotonic policy improvement and **not** a guarantee that the *actual* KL divergence \(\mathrm{KL}(\pi_{\mathrm{old}}\Vert\pi_\theta)\) stays within any particular bound — bounding the pointwise ratio \(r_t\) on the *sampled* actions says nothing rigorous about the divergence over the *whole* action distribution, including actions that were not sampled at all in this batch. This is a genuine, acknowledged gap relative to TRPO's construction (Object 11.B §12), which imposes an explicit KL constraint solved for directly, at the cost of a much more expensive per-step solve (conjugate gradient + line search) that PPO's designers traded away for simplicity and wall-clock speed. **[D]** for the case-analysis mathematics above; **[E]** for the empirical claim that this heuristic works well in practice across a wide range of tasks despite lacking the theoretical guarantee.

### 11. Counterexample
Construct a policy update where every **sampled** action's ratio \(r_t\) lies safely within \([1-\epsilon,1+\epsilon]\), yet the policy has shifted enormous probability mass among **unsampled, low-probability** actions at the same states (e.g. redistributing a long tail) — the clip mechanism, operating only on sampled-action ratios, is entirely blind to this and provides no control over the resulting (potentially large) true KL divergence.

### 12. Neighboring objects
TRPO (explicit trust region, monotonic-improvement theorem under stated approximations — a genuinely different point in REGULATE-mechanism-space, more theoretically grounded but more expensive); GRPO and other group-relative variants (Chapter 13 of the atlas, not covered in this part) that modify the SCORE/CREDIT slots while reusing this same clipped-ratio REGULATE mechanism verbatim.

### 13. Executable consequences
Predicts the exact shape of `L^CLIP`'s value as a function of `ratio` at fixed `adv`, checkable by plotting: for `adv>0`, linear then flat above `1+eps`; for `adv<0`, flat below `1-eps` then linear (no upper flattening) — a direct, visual unit test reproducing Schulman et al.'s original clipping figure from the derivation alone, without consulting the figure first.

### 14. Oral examination prompts
- Work out, from the raw `min`/`clip` definition, all four sub-cases above without looking them up, and state in each case whether the gradient is zero or not.
- Explain precisely why the flat region is on opposite sides of \(r_t=1\) for positive versus negative advantage, in terms of the "always pick the pessimistic branch" principle.
- Why does bounding the ratio on sampled actions **not** bound the true KL divergence between \(\pi_\theta\) and \(\pi_{\mathrm{old}}\)?

---

## Object 11.D — Practical companions, and why the full PPO training loop is more than the clipped objective

### 1. Ontological type
An inventory object: the auxiliary REGULATE/UPDATE mechanisms that accompany \(L^{\mathrm{CLIP}}\) in essentially every real PPO implementation, none of which is derived from the clipping construction itself.

### 2. The obstruction
Object 11.C's clip controls only the policy-improvement term's sensitivity to large ratios; it says nothing about value-function fitting, exploration, numerical conditioning of the advantage scale, catastrophic single-batch divergence, or the effect of taking many gradient steps on the same batch of (increasingly stale) data.

### 3–13. Inventory, each item's ontological role stated precisely

- **Value loss** — a standard regression loss (Regime A machinery, Object in Part 1 vocabulary) fitting \(V_\phi\) toward TD-bootstrapped or Monte Carlo targets, run jointly with the clipped policy loss; supplies the \(V\) that Object 10.E/10.F's \(\delta_t\)/GAE consume. **[C]**.
- **Entropy bonus** — an additive term \(+\beta\,\mathcal H[\pi_\theta(\cdot\mid s_t)]\) encouraging exploration by penalizing premature determinism; a REGULATE addition orthogonal to clipping. **[R]**, a calibrated coefficient.
- **Advantage normalization** — standardizing \(\widehat A_t\) (subtract batch mean, divide by batch std) *within* a batch before use, purely for numerical conditioning of the clip radius \(\epsilon\) (defined on the *ratio*, not the *advantage* scale), so extreme advantage magnitudes don't dominate the loss landscape. Note this is **not** unbiased: subtracting the batch's own *self-inclusive* mean violates Object 10.A's action-independence requirement (sample \(i\) contributes \(1/N\) of the baseline subtracted from itself), giving a deterministic **shrinkage** \(\mathbb E[\text{estimator}]=(1-1/N)\,\mathbb E[gA]\) — consistent (bias \(\to0\) as \(N\to\infty\)) but biased by exactly \(1-1/N\) at finite batch size \(N\); a leave-one-out mean would restore exact unbiasedness. A deliberate stability-for-bias trade (cf. Object 9.A §8). **[C]/[E]**.
- **Gradient clipping** — global-norm clipping of \(\nabla_\theta L\) itself (Part 1 Ch. 4 machinery, reused unchanged); orthogonal to, and stacked with, the ratio-clip of Object 11.C.
- **Early stopping by KL** — directly monitoring the empirical \(\mathrm{KL}(\pi_{\mathrm{old}}\Vert\pi_\theta)\) on the batch and halting further epochs once it exceeds a threshold — this is the practical patch for exactly the gap identified in Object 11.C §10–11 (the ratio clip does not bound the true KL): an **explicit** empirical KL check, bolted on *because* the clip alone does not guarantee one.
- **Multiple epochs over rollout data** — reusing the same \(\pi_{\mathrm{old}}\)-collected batch for several gradient steps, which is precisely what makes Object 11.A's importance-ratio correction necessary in the first place (each subsequent epoch's \(\pi_\theta\) is further from \(\pi_{\mathrm{old}}\) than the last) and is also what makes Object 11.C's clip increasingly load-bearing as epochs progress (later epochs see larger ratios).

### 14. Oral examination prompts
- Which of these six mechanisms would still be necessary in a single-epoch, on-policy variant of PPO (i.e. \(\pi_{\mathrm{old}}=\pi_\theta\) always), and which become vacuous?
- Explain why advantage normalization interacts with the clip radius \(\epsilon\) even though \(\epsilon\) is defined purely on the ratio \(r_t\), not on \(\widehat A_t\).
- Why is KL early-stopping evidence that the clipped objective, by itself, was judged insufficient by the method's own designers?

---

*End of Part 4 (atlas chapters 9–11). Chapter 12 (preference model, KL-regularized optimum, DPO) begins the bridge back toward a fixed-source (offline) objective built on the same score-function and KL machinery — a different part.*


---


# ML Bootcamp v4 — Proof-Grade Theory Atlas (English) — Part 5

_Covers Chapters 12–13 of `ML_BOOTCAMP_THEORY_ATLAS_V4_ZH.md`: the preference model, the KL-regularized
control optimum, DPO, group-relative (GRPO) credit assignment, verifiers, and reward hacking. Every core
object below is presented through the fourteen-heading dossier defined in `ML_BOOTCAMP_DESIGN_V4.md` §5.
Derivations are complete: every product rule, every substitution, every cancellation is shown, and every
place where the source text asserts a fact without deriving it has been made explicit below. Additions
beyond the literal Chinese source (the Gumbel-noise derivation of the logistic link, the DPO gradient, the
leave-one-out analysis of the group baseline, the elementary proof of the optimizer's curse) are standard
results, not speculation, and are flagged inline so the reader can tell "translated" from "derived new."_

---

# 12. Preference Model, the KL-Regularized Optimum, and DPO

## 12.1 Bradley–Terry Pairwise Preference Likelihood

#### 0. Roadmap coordinate
Sits in **Regime A** (fixed-source statistical learning, §3.1 of the design contract): the source law is a
fixed distribution over comparison triples \((x,y_w,y_l)\), independent of any policy parameter. In the
typed grammar \(\mathcal M=(\mathsf S,\mathsf R,\mathsf Q,\mathsf C,\mathsf U,\mathsf G,\mathsf A,\mathsf E)\)
this is a choice of \(\mathsf Q\) = **pairwise preference likelihood**, applied to a \(\mathsf R\) =
**reward model** (or, after §12.4, directly to a policy). It is the empirical entry point for the entire
chapter: everything that follows — the KL-regularized optimum, the reward inversion, DPO — is built on top
of the assumption that this likelihood is the correct generative story for preference labels.

#### 1. Ontological type
A parametric probability model over a Bernoulli comparison outcome, induced by a **latent scalar
comparison functional** \(r(x,\cdot)\). Equivalently: a generalized linear model with a logistic link
applied to the difference of two evaluations of the same functional.

#### 2. The obstruction
Pairwise comparisons \(y_w\succ y_l\) are ordinal, not cardinal: a single comparison carries one bit of
information and no scale. If nothing more is assumed, comparisons cannot be composed into a *ranking
function* that supports arithmetic (gap sizes, thresholding, transfer to unseen items). The obstruction the
Bradley–Terry model resolves is: **under what generative assumption does a family of pairwise comparisons
identify a single latent scalar function, and what is the resulting likelihood of an observed comparison?**
This is a fifty-year-older instance of a general problem (Zermelo 1929, Bradley–Terry 1952, motivated by
paired tournament ranking; McFadden 1974 gave the random-utility derivation used below).

#### 3. Primitive data
- A dataset of triples \((x,y_w,y_l)\), \(y_w\) preferred over \(y_l\) at the same prompt \(x\).
- Implicitly, a function \(r(x,\cdot):\mathcal Y\to\mathbb R\), the object the data is used to identify.

#### 4. Assumptions
- **(A1) Existence of a scalar comparison functional**: there exists \(r(x,y)\) such that the comparison
  probability depends on \(y_w,y_l\) *only* through \(r(x,y_w)-r(x,y_l)\).
- **(A2) Conditional independence**: comparisons are drawn i.i.d. given their latent rewards (or treated as
  such — see §11 counterexample for what fails when this is false).
- **(A3) A specific noise model that produces the logistic link.** The source text posits the sigmoid
  directly; the derivation below shows this is not an arbitrary choice of link function but follows from
  positing **i.i.d. standard Gumbel (type-I extreme value) noise** on a latent random utility. This is the
  McFadden/Thurstone-style assumption, and it is a genuine assumption — replacing Gumbel noise with Gaussian
  noise yields the **probit** link instead (see Boundary of validity, §10 below).

#### 5. Construction
Random-utility model: for each candidate output, posit a noisy utility
\[
U(x,y)=r(x,y)+\varepsilon(x,y),\qquad \varepsilon(x,y)\stackrel{\text{iid}}{\sim}\mathrm{Gumbel}(0,1),
\]
with the annotator/oracle reporting \(y_w\succ y_l\) exactly when \(U(x,y_w)>U(x,y_l)\). The Bradley–Terry
likelihood is the resulting probability of that event, marginalizing over the noise.

#### 6. Step-by-step derivation
**Step 1 — reduce to a difference of i.i.d. Gumbel variables.** Let \(\varepsilon_w=\varepsilon(x,y_w)\),
\(\varepsilon_l=\varepsilon(x,y_l)\), i.i.d. standard Gumbel with CDF \(F(t)=\exp(-e^{-t})\) and density
\(f(t)=e^{-t}\exp(-e^{-t})\). Define \(D=\varepsilon_w-\varepsilon_l\). Then
\[
P(U_w>U_l)=P\big(\varepsilon_w-\varepsilon_l>-(r_w-r_l)\big)=P\big(D>-(r_w-r_l)\big).
\]

**Step 2 — show \(D\) is standard logistic.** Compute the CDF of \(D\) directly:
\[
P(D\le t)=P(\varepsilon_w\le \varepsilon_l+t)=\int_{-\infty}^{\infty}F(\varepsilon_l+t)\,f(\varepsilon_l)\,d\varepsilon_l.
\]
Substitute \(F(\varepsilon_l+t)=\exp(-e^{-t}e^{-\varepsilon_l})\) and \(f(\varepsilon_l)=e^{-\varepsilon_l}\exp(-e^{-\varepsilon_l})\):
\[
P(D\le t)=\int_{-\infty}^{\infty}e^{-\varepsilon_l}\exp\!\big(-e^{-\varepsilon_l}(1+e^{-t})\big)\,d\varepsilon_l.
\]
Substitute \(s=e^{-\varepsilon_l}>0\), so \(ds=-e^{-\varepsilon_l}d\varepsilon_l\), and as \(\varepsilon_l:-\infty\to\infty\), \(s:\infty\to0\):
\[
P(D\le t)=\int_{0}^{\infty}\exp\big(-s(1+e^{-t})\big)\,ds
=\left[\frac{-1}{1+e^{-t}}\exp\big(-s(1+e^{-t})\big)\right]_0^\infty
=\frac{1}{1+e^{-t}}=\sigma(t).
\]
So \(D\sim\mathrm{Logistic}(0,1)\), with CDF exactly \(\sigma\). (This is the classical fact that the
difference of two i.i.d. Gumbel variables is standard logistic; Yellott (1977) proved Gumbel is the
*unique* i.i.d.-noise family — up to a scale parameter — for which choice probabilities satisfy
Independence-of-Irrelevant-Alternatives for every number of alternatives simultaneously, which is why this
noise model rather than an arbitrary one gives the specific Bradley–Terry/multinomial-logit functional
form.)

**Step 3 — finish the probability.**
\[
P(U_w>U_l)=P(D>-(r_w-r_l))=1-\sigma(-(r_w-r_l)).
\]
Using \(1-\sigma(-u)=\sigma(u)\) (immediate from \(\sigma(-u)=1-\sigma(u)\)):
\[
\boxed{P(y_w\succ y_l\mid x)=\sigma\big(r(x,y_w)-r(x,y_l)\big).}
\]

**Step 4 — the likelihood and its negative log form.** Given \(N\) i.i.d. triples \((x_i,y_{w,i},y_{l,i})\)
(A2), the joint likelihood factorizes, and
\[
L_{\mathrm{RM}}(r)=-\sum_{i=1}^N\log\sigma\big(r(x_i,y_{w,i})-r(x_i,y_{l,i})\big).
\]
This is the training loss for a reward model.

#### 7. Equivalent forms
- **Logistic regression on the feature difference.** If \(r(x,y)=w^\top\phi(x,y)\) for a fixed feature map
  \(\phi\), then \(r_w-r_l=w^\top(\phi(x,y_w)-\phi(x,y_l))\), and \(L_{\mathrm{RM}}\) is *exactly* ordinary
  logistic regression with input \(\phi(x,y_w)-\phi(x,y_l)\) and label \(1\). This shows Bradley–Terry is
  not a new estimator family; it is a well-known GLM applied to a differenced feature — a genuine test of
  Gate P1 ("which neighboring constructions are genuinely different rather than notational variants").
- **Two-alternative Luce/Plackett choice rule.** \(P(w\text{ chosen from }\{w,l\})=\dfrac{e^{r_w}}{e^{r_w}+e^{r_l}}\).
  Dividing numerator and denominator by \(e^{r_w}\) gives \(1/(1+e^{r_l-r_w})=\sigma(r_w-r_l)\) — the
  identical formula. Bradley–Terry is the \(n=2\) special case of Plackett–Luce.

#### 8. Invariances and symmetries
**Gauge freedom (additive, per-prompt).** For any function \(c:\mathcal X\to\mathbb R\), define
\(r'(x,y)=r(x,y)+c(x)\). Then for any pair sharing the same \(x\):
\[
r'(x,y_w)-r'(x,y_l)=\big(r(x,y_w)+c(x)\big)-\big(r(x,y_l)+c(x)\big)=r(x,y_w)-r(x,y_l),
\]
so \(P(y_w\succ y_l\mid x)\) is exactly invariant. This is a genuine gauge symmetry: the group
\(\{c:\mathcal X\to\mathbb R\}\) acts on rewards without changing any observable prediction. **What is not
free:** multiplicative rescaling. Replacing \(r\) by \(a\cdot r\), \(a\ne1\), changes \(\sigma(a(r_w-r_l))\)
and is a genuinely different model (a different "temperature" of the comparison) — the logistic link fixes
the scale once the noise variance is fixed. This distinction (shift-invariant, scale-*not*-invariant)
matters directly in §12.2–12.4, where \(\beta\) will reintroduce a controlled scale.

#### 9. Geometry / probability / computation
Geometrically, under the linear-feature equivalent form, the model is a hyperplane in
feature-difference space. Probabilistically, it is a random-utility/McFadden discrete-choice model.
Computationally, it is trained as a cross-entropy loss on logits \(r_w-r_l\) — identical code path to
binary logistic regression.

#### 10. Boundary of validity
- Requires (A1)–(A3). If preferences are **not** representable by any scalar \(r\) (see the counterexample
  below), the model is misspecified, not merely imprecise.
- If comparisons come from **heterogeneous raters** with different true reward functions, pooling them as
  i.i.d. draws from one \(r\) fits the *mixture*, not any individual's preferences — this is silent
  aggregation bias, not a small-sample artifact.
- Gaussian rather than Gumbel noise on the same random-utility construction produces the **probit** link
  \(P(y_w\succ y_l)=\Phi(r_w-r_l)\) instead of \(\sigma(r_w-r_l)\) — so "sigmoid" is a consequence of a
  *specific* noise assumption, not the only possible link.
- \(\beta=0\) is out of scope here — temperature enters only once §12.2 couples this likelihood to a policy.

#### 11. Counterexample
Construct three outcomes \(A,B,C\) with observed comparison probabilities \(P(A\succ B)=P(B\succ C)=P(C\succ A)=0.9\)
(a Condorcet cycle). No scalar \(r\) can reproduce all three under the sigmoid link with probabilities all
\(>0.5\): that would require \(r_A>r_B\), \(r_B>r_C\), and \(r_C>r_A\) simultaneously — a strict cyclic
inequality on the reals, which is impossible. Any scalar fit necessarily leaves at least one comparison with
residual likelihood below what the cycle exhibits; the achievable minimum of \(L_{\mathrm{RM}}\) on such data
is strictly positive no matter how expressive the reward model's function class is (as long as it outputs a
single real number per \((x,y)\)). This is a structural, not a sample-size, failure of assumption (A1).

#### 12. Neighboring objects
Plackett–Luce (full rankings, \(n>2\)); Thurstone Case V (probit link, Gaussian noise); the Elo rating system
(equivalent to online stochastic-gradient ascent on the Bradley–Terry log-likelihood with a fixed step size);
downstream, the reward \(r\) identified here is exactly the object that appears in the KL-regularized control
problem of §12.2.

#### 13. Executable consequences
- Implement `bt_loss(r_w, r_l) = -log_sigmoid(r_w - r_l)`; verify the analytic gradient
  \(\partial L/\partial r_w=-(1-\sigma(r_w-r_l))\), \(\partial L/\partial r_l=+(1-\sigma(r_w-r_l))\) against
  autodiff.
- Verify the gauge invariance numerically: add a random `c(x)` to both `r_w` and `r_l` for triples sharing
  `x` and confirm the loss is unchanged to floating-point precision.
- Build the three-point Condorcet-cycle synthetic dataset from §11 and confirm the fitted scalar reward
  model's loss floor is strictly greater than zero (a positive control that the model *can* detect its own
  misspecification, in the spirit of P5: "a measured zero is inadmissible until the instrument has passed a
  positive control").

#### 14. Oral examination prompts
Why a sigmoid and not a probit — which noise assumption produces each? What breaks in the estimator when
raters disagree systematically? Prove the additive gauge freedom from the functional form alone. What does
Bradley–Terry assume about transitivity, and what happens to the loss when that assumption is violated?

---

## 12.2 The KL-Regularized Policy Optimum

#### 0. Roadmap coordinate
This is the central object of the chapter: it takes the reward \(r(x,y)\) identified in §12.1 and asks what
the *best policy* looks like if you are only allowed to move away from a fixed reference policy
\(\pi_{\mathrm{ref}}\) at a metered cost. It is a \(\mathsf U\) = closed-form-minimizer construction acting
on \(\mathsf R\) = a conditional density, regularized by \(\mathsf G\) = a KL tether. Everything in §12.3–12.5
is a manipulation of this one closed form.

#### 1. Ontological type
A constrained variational problem over probability distributions, whose solution is an **exponential tilt**
(Gibbs/Boltzmann reweighting, equivalently an Esscher transform) of the reference distribution.

#### 2. The obstruction
Maximizing \(\sum_y\pi(y|x)r(x,y)\) alone over the simplex is solved by a degenerate point mass on
\(\arg\max_y r(x,y)\) — it throws away the reference policy entirely, has no notion of "how far" it moved,
and is numerically and statistically fragile (a single reward-model error at the argmax dominates
everything). The obstruction is: **how do you get an update that responds to reward while remaining tethered,
in a metered and characterizable way, to a trusted reference distribution?**

#### 3. Primitive data
A reward function \(r(x,\cdot)\), a reference policy \(\pi_{\mathrm{ref}}(\cdot|x)\), and a scalar
\(\beta>0\).

#### 4. Assumptions
- **(B1)** \(\beta>0\). This is necessary, not cosmetic: it is what makes the KL term act as a *penalty*
  rather than a sign-indefinite perturbation, and (Step 3 below) it is exactly what makes the objective
  concave in \(\pi\).
- **(B2)** \(\pi\) is free to range over the full simplex of distributions on the support in question (no
  extra constraints beyond normalization and nonnegativity).
- **(B3)** \(Z(x)<\infty\) (automatic when \(\mathcal Y\) is finite, as it is in practice — bounded-length
  token sequences over a finite vocabulary — so this is a free assumption in the applied setting, not a real
  restriction).
- **(B4)** \(\pi_{\mathrm{ref}}\) has support wherever the optimum is allowed to place mass (made precise in
  Step 5 below — this is the assumption that later explains the coverage limitation of DPO, §12.5).

#### 5. Construction
\[
\max_{\pi(\cdot|x)}\ \Big[\sum_y\pi(y|x)r(x,y)-\beta\,\mathrm{KL}\big(\pi(\cdot|x)\,\|\,\pi_{\mathrm{ref}}(\cdot|x)\big)\Big]
\quad\text{s.t.}\quad \sum_y\pi(y|x)=1,\ \pi(y|x)\ge0.
\]

#### 6. Step-by-step derivation

**Step 1 — expand the KL term and form the Lagrangian.**
\[
\mathrm{KL}(\pi\|\pi_{\mathrm{ref}})=\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}.
\]
Attach a multiplier \(\lambda\) to the equality constraint only (the inequality constraints \(\pi(y)\ge0\)
will be checked post hoc in Step 4, not enforced by a multiplier — this is legitimate exactly when the
unconstrained-in-sign stationary point turns out to satisfy them, which it will):
\[
\mathcal L(\pi,\lambda)=\sum_y\pi(y)r(y)-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}+\lambda\Big(\sum_y\pi(y)-1\Big).
\]

**Step 2 — differentiate term by term, with the product rule shown explicitly.** Write
\(\pi(y)\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}=\pi(y)\log\pi(y)-\pi(y)\log\pi_{\mathrm{ref}}(y)\). Then
\[
\frac{\partial}{\partial\pi(y)}\big[\pi(y)\log\pi(y)\big]
=\underbrace{1\cdot\log\pi(y)}_{\text{product rule, first factor}}+\underbrace{\pi(y)\cdot\frac1{\pi(y)}}_{\text{product rule, second factor}}
=\log\pi(y)+1,
\]
and \(\frac{\partial}{\partial\pi(y)}\big[\pi(y)\log\pi_{\mathrm{ref}}(y)\big]=\log\pi_{\mathrm{ref}}(y)\)
(linear in \(\pi(y)\), \(\pi_{\mathrm{ref}}\) is a constant with respect to \(\pi\)). Hence
\[
\frac{\partial}{\partial\pi(y)}\Big[\pi(y)\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}\Big]=\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}+1.
\]

**Step 3 — stationarity.** Only the \(y\)-th term of each sum depends on \(\pi(y)\), so
\[
\frac{\partial\mathcal L}{\partial\pi(y)}=r(y)-\beta\left(\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}+1\right)+\lambda=0.
\]

**Step 4 — concavity, so stationarity is *sufficient* for a global maximum, not merely necessary.**
\(\sum_y\pi(y)r(y)\) is linear in \(\pi\). \(\mathrm{KL}(\pi\|\pi_{\mathrm{ref}})\) is convex in \(\pi\) for
fixed \(\pi_{\mathrm{ref}}\): term-by-term,
\(\partial^2/\partial\pi(y)^2\,[\pi(y)\log\pi(y)]=\partial/\partial\pi(y)[\log\pi(y)+1]=1/\pi(y)>0\) on the
open simplex, and the \(-\pi(y)\log\pi_{\mathrm{ref}}(y)\) term is linear, hence contributes zero curvature.
So the Hessian of the objective is diagonal with entries \(-\beta/\pi(y)<0\) (using B1, \(\beta>0\)): the
objective is **strictly concave** on the interior of the simplex, the feasible set (the simplex) is convex,
so the KKT stationary point found in Step 3 is the unique global maximizer. This is the step most treatments
skip: without \(\beta>0\) and this concavity argument, the first-order condition is only a candidate, not a
proof of optimality.

**Step 5 — nonnegativity is automatic, and it forces absolute continuity.** Solving Step 3 for \(\pi(y)\)
(done in Step 6 below) yields \(\pi(y)=\pi_{\mathrm{ref}}(y)e^{r(y)/\beta}\cdot(\text{a }y\text{-free
factor})\). Since \(\pi_{\mathrm{ref}}(y)\ge0\) and \(e^{r(y)/\beta}>0\) always, \(\pi(y)\ge0\) is automatic
— the inequality constraints were never binding, confirming Step 1's choice to drop their multipliers. But
note the direction this also forces: **wherever \(\pi_{\mathrm{ref}}(y)=0\), \(\pi^\star(y)=0\) too.** The
optimal policy can only ever *redistribute* probability mass that \(\pi_{\mathrm{ref}}\) already places
somewhere; it can never manufacture support the reference never had. Formally, \(\pi^\star\ll\pi_{\mathrm{ref}}\)
(absolute continuity). This single fact is the exact reason the offline-coverage caveat in §12.5 is not an
add-on warning but a direct consequence of the closed form.

**Step 6 — solve explicitly.** Rearranging Step 3:
\[
\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}=\frac{r(y)}\beta+\frac{\lambda-\beta}\beta
\quad\Longrightarrow\quad
\pi(y)=\pi_{\mathrm{ref}}(y)\,e^{r(y)/\beta}\,e^{(\lambda-\beta)/\beta}.
\]
The last factor does not depend on \(y\); call the normalizing choice that enforces \(\sum_y\pi(y)=1\) the
partition function
\[
Z(x)=\sum_y\pi_{\mathrm{ref}}(y|x)\,e^{r(x,y)/\beta},
\]
which fixes \(e^{(\lambda-\beta)/\beta}=1/Z(x)\). This gives
\[
\boxed{\pi^\star(y|x)=\frac{\pi_{\mathrm{ref}}(y|x)\,e^{r(x,y)/\beta}}{Z(x)}.}
\]

#### 7. Equivalent forms
This is a **Gibbs/Boltzmann distribution** with "energy" \(-r(x,y)\) and "temperature" \(\beta\); \(Z(x)\) is
literally a statistical-mechanics partition function. Equivalently, it is an **exponential tilt** of
\(\pi_{\mathrm{ref}}\) by \(r/\beta\) (an Esscher transform); equivalently, the self-normalized importance
weight \(w(y)=e^{r(x,y)/\beta}/Z(x)\) reweights samples from \(\pi_{\mathrm{ref}}\) to samples from
\(\pi^\star\).

#### 8. Invariances and symmetries
Adding a constant \(c(x)\) to \(r(x,\cdot)\) scales \(Z(x)\) by \(e^{c(x)/\beta}\) and leaves \(\pi^\star\)
exactly unchanged (the tilt and the normalization cancel identically) — this is the policy-level shadow of
the reward gauge freedom from §12.1.8, and it is the mechanism §12.3 exploits.

#### 9. Geometry / probability / computation
Two limits pin down the intuition. As \(\beta\to\infty\): \(r/\beta\to0\) for every fixed \(r\), so
\(\pi^\star\to\pi_{\mathrm{ref}}\) — infinite regularization, no movement. As \(\beta\to0^+\): the
exponent \(r(y)/\beta\) is amplified without bound, and \(\pi^\star\) concentrates entirely on
\(\arg\max_{y:\pi_{\mathrm{ref}}(y)>0} r(x,y)\) — the constrained hard-max within \(\pi_{\mathrm{ref}}\)'s
support. \(\beta\) interpolates continuously between "don't move" and "greedy reward maximization within
what the reference can reach."

#### 10. Boundary of validity
Requires B1–B4. When \(\mathcal Y\) is not finite (continuous action spaces), \(Z(x)<\infty\) is a genuine
extra condition on the tail behavior of \(r\) relative to \(\pi_{\mathrm{ref}}\). The closed form gives the
optimum *for a fixed, exactly known* \(r\) — in practice \(r\) is itself only an estimate (from §12.1), so
\(\pi^\star\) as written is the optimum of the *proxy*, not of any unobserved true utility (this is the seed
of the Goodhart discussion in §13.3).

#### 11. Counterexample / failure signature
If \(\pi_{\mathrm{ref}}(y_0)=0\) for the single truly best output \(y_0\) (e.g., a base model that never
emits a particular correct answer), then for *every* finite \(\beta>0\), \(\pi^\star(y_0)=0\) as well — no
amount of reward, however large, can move mass onto \(y_0\). This is the formal failure signature of
"reference has insufficient coverage," directly derived from Step 5, not asserted.

#### 12. Neighboring objects
This is exactly the "control as inference" variational problem referenced in the design contract §3.3 as a
bridge: under explicit maximum-entropy assumptions, planning/control reduces to the same KL-shaped
functional. It also matches the general Regime-A-vs-B bridge note: *solving* for \(\pi^\star\) here is a
fixed-point computation, but *using* \(\pi^\star\) to act is a Regime B (endogenous-source) policy.

#### 13. Executable consequences
For a small enough discrete \(\mathcal Y\), compute \(\pi^\star\) exactly by brute-force normalization and
check numerically that it (a) matches the closed form, (b) has zero mass exactly where
\(\pi_{\mathrm{ref}}\) does, (c) converges to \(\pi_{\mathrm{ref}}\) as \(\beta\to\infty\) and to a
constrained argmax as \(\beta\to0^+\).

#### 14. Oral examination prompts
Why is \(\beta>0\) load-bearing for the derivation, not just for interpretation? Prove the stationary point
is a maximum, not a saddle. What exactly does \(\pi^\star\ll\pi_{\mathrm{ref}}\) forbid?

---

## 12.3 Reward Inversion and the Cancellation of \(Z(x)\)

This is a direct algebraic manipulation of §12.2's closed form, not a new object with its own dossier — it
is the hinge between the control problem and DPO, so the derivation is given in full.

**Step 1 — invert for \(r\).** Take logs of the boxed result in §12.2.6:
\[
\log\pi^\star(y|x)=\log\pi_{\mathrm{ref}}(y|x)+\frac{r(x,y)}\beta-\log Z(x).
\]
Solve for \(r\):
\[
r(x,y)=\beta\Big[\log\pi^\star(y|x)-\log\pi_{\mathrm{ref}}(y|x)\Big]+\beta\log Z(x).
\]

**Step 2 — isolate the \(y\)-independent remainder.** Set \(c(x):=\beta\log Z(x)\); by construction this term
does not depend on \(y\) (it is a sum over all \(y\), already marginalized). So
\[
r(x,y)=\beta\log\frac{\pi^\star(y|x)}{\pi_{\mathrm{ref}}(y|x)}+c(x).
\]
This has exactly the shape of the §12.1.8 reward gauge freedom, with the gauge function *identified*:
\(c(x)=\beta\log Z(x)\) is not an arbitrary nuisance parameter to be estimated — it is a specific,
computable-in-principle quantity that happens to be irrelevant to every pairwise comparison.

**Step 3 — substitute into the Bradley–Terry difference.** Because Bradley–Terry (§12.1) depends only on
\(r_w-r_l\) for a *shared* \(x\), and \(c(x)\) is identical for \(y_w\) and \(y_l\) (same prompt):
\[
r_w-r_l=\beta\left[\log\frac{\pi^\star(y_w|x)}{\pi_{\mathrm{ref}}(y_w|x)}-\log\frac{\pi^\star(y_l|x)}{\pi_{\mathrm{ref}}(y_l|x)}\right]+\big(c(x)-c(x)\big),
\]
and the last term is identically zero. **\(Z(x)\) has cancelled without ever being computed.** This is the
entire mechanism that makes DPO tractable: the object that made \(\pi^\star\) hard to obtain directly (a sum
over all of \(\mathcal Y\)) is precisely the object that a *pairwise-difference* objective never needs.

---

## 12.4 The DPO Objective

#### 0. Roadmap coordinate
DPO reparameterizes the unknown optimum \(\pi^\star\) of §12.2 directly by a trainable policy \(\pi_\theta\),
using the inversion of §12.3 to write an *implicit* reward in terms of \(\pi_\theta\) and \(\pi_{\mathrm{ref}}\),
then fits that implicit reward to the observed comparisons with the §12.1 likelihood. It is a
**reparameterization of a Regime-A discriminative fit** — reward-model training folded into policy
parameters — not a new learning regime.

#### 1. Ontological type
A discriminative (classification-style) loss on policy log-ratios; a change of variables applied inside the
Bradley–Terry negative log-likelihood.

#### 2. The obstruction
The two-stage pipeline (fit \(r\) by §12.1, then solve for \(\pi^\star\) by §12.2) requires, at the second
stage, computing or sampling from a distribution defined through an intractable normalizer \(Z(x)\), and
requires a separate reward-model network and RL machinery to optimize \(\pi_\theta\) toward \(\pi^\star\).
The obstruction: **can the two stages be collapsed into a single supervised objective on the policy, using
only the fact that \(Z(x)\) cancels in pairwise comparisons?**

#### 3. Primitive data
A fixed offline dataset of \((x,y_w,y_l)\) triples (**same dataset type as §12.1** — DPO consumes nothing a
reward-model training pipeline didn't already have), a fixed \(\pi_{\mathrm{ref}}\), and a trainable
\(\pi_\theta\), initialized typically at \(\pi_{\mathrm{ref}}\).

#### 4. Assumptions
- Everything from §12.1 (A1–A3) and §12.2 (B1–B4) is inherited, since DPO's derivation *is* a substitution
  into those two objects.
- **Realizability**: the policy's function class must be rich enough that some \(\theta\) makes
  \(\pi_\theta\) coincide with the true \(\pi^\star\) of §12.2 for the true \(r\) — DPO's derivation is
  silent about what happens under misspecification (see §12.5).
- The dataset's generating (behavior) distribution over \(y_w,y_l\) need not equal \(\pi_{\mathrm{ref}}\);
  nothing in the derivation constrains it, which is exactly the source of the coverage caveat below.

#### 5. Construction
Define the **implicit reward** by directly applying the §12.3 inversion formula with \(\pi_\theta\) standing
in for the unknown \(\pi^\star\):
\[
\hat r_\theta(x,y):=\beta\log\frac{\pi_\theta(y|x)}{\pi_{\mathrm{ref}}(y|x)}\qquad(\text{the }c(x)\text{ term is dropped — it cancels regardless, §12.3}).
\]

#### 6. Step-by-step derivation
**Step 1 — plug the implicit reward into the Bradley–Terry sigmoid (§12.1.6, Step 3):**
\[
P_\theta(y_w\succ y_l\mid x)=\sigma\big(\hat r_\theta(x,y_w)-\hat r_\theta(x,y_l)\big)
=\sigma\!\left(\beta\Big[\log\frac{\pi_\theta(y_w|x)}{\pi_{\mathrm{ref}}(y_w|x)}-\log\frac{\pi_\theta(y_l|x)}{\pi_{\mathrm{ref}}(y_l|x)}\Big]\right).
\]
Write \(\Delta_\theta=\log\pi_\theta(y_w|x)-\log\pi_\theta(y_l|x)\),
\(\Delta_{\mathrm{ref}}=\log\pi_{\mathrm{ref}}(y_w|x)-\log\pi_{\mathrm{ref}}(y_l|x)\); regrouping the four
log terms by policy rather than by output gives \(\hat r_\theta(y_w)-\hat r_\theta(y_l)=\beta(\Delta_\theta-\Delta_{\mathrm{ref}})\), so
\[
P_\theta(y_w\succ y_l\mid x)=\sigma\big(\beta[\Delta_\theta-\Delta_{\mathrm{ref}}]\big).
\]

**Step 2 — take the negative log-likelihood over the dataset (§12.1.6, Step 4), giving the DPO loss:**
\[
\boxed{L_{\mathrm{DPO}}(\theta)=-\,\mathbb E_{(x,y_w,y_l)}\,\log\sigma\big(\beta[\Delta_\theta-\Delta_{\mathrm{ref}}]\big).}
\]

**Step 3 — the gradient (executable consequence; not in the source, standard result, derived here in
full).** Let \(u=\beta(\Delta_\theta-\Delta_{\mathrm{ref}})\), so \(L=-\log\sigma(u)\) per example. Using
\(\sigma'(u)=\sigma(u)(1-\sigma(u))\):
\[
\frac{dL}{du}=-\frac{\sigma'(u)}{\sigma(u)}=-(1-\sigma(u))=\sigma(u)-1=-\sigma(-u)
\]
(the last equality from \(1-\sigma(u)=\sigma(-u)\)). Since \(u\) depends on \(\theta\) only through
\(\Delta_\theta\) (\(\Delta_{\mathrm{ref}}\) is constant in \(\theta\)),
\(\nabla_\theta u=\beta\big(\nabla_\theta\log\pi_\theta(y_w|x)-\nabla_\theta\log\pi_\theta(y_l|x)\big)\), so by the chain rule
\[
\nabla_\theta L_{\mathrm{DPO}}=-\beta\,\sigma(-u)\Big[\nabla_\theta\log\pi_\theta(y_w|x)-\nabla_\theta\log\pi_\theta(y_l|x)\Big].
\]
A gradient-descent step moves \(\theta\) along \(-\nabla_\theta L\), i.e. it **increases**
\(\log\pi_\theta(y_w|x)\) and **decreases** \(\log\pi_\theta(y_l|x)\), each scaled by the same weight
\(\beta\sigma(-u)=\beta\,\sigma\big(\beta[\Delta_{\mathrm{ref}}-\Delta_\theta]\big)\). This weight is
\(\beta\big(1-P_\theta(y_w\succ y_l\mid x)\big)\) — **proportional** to \(1-P_\theta\) (equal only at \(\beta=1\)): **the update is large precisely when the current implicit reward still
gets the comparison wrong, and shrinks toward zero once the model already prefers \(y_w\)** — DPO
self-attenuates on already-correct pairs.

**Step 4 — sequence log-probability and the two masking questions.** Under teacher forcing,
\[
\log\pi_\theta(y|x)=\sum_{t=1}^{|y|}\log\pi_\theta(y_t\mid x,y_{<t}).
\]
Two distinct masking decisions are usually collapsed into one instruction ("mask prompt and padding") — they
are not the same kind of correctness issue, and conflating them hides a real bug class:
  - **Prompt masking.** For a *shared* prompt \(x\), if the sum were taken over *both* prompt and response
    tokens (i.e., using \(\log\pi_\theta(x,y)=\log\pi_\theta(x)+\log\pi_\theta(y|x)\) for both \(y_w\) and
    \(y_l\)), the \(\log\pi_\theta(x)\) term is identical in both branches of \(\Delta_\theta\) and cancels
    algebraically — so for the *specific pairwise-difference* DPO loss, prompt-masking is not what protects
    correctness of \(\Delta_\theta\) itself. It still matters in practice: it wastes compute, and any
    asymmetry between how the prompt is tokenized/truncated for the two completions (a real implementation
    hazard) destroys the cancellation silently. It is unconditionally required for other objectives built
    directly on \(\log\pi_\theta(x,y)\) without a shared-prompt difference (e.g., SFT next-token loss, where
    training on prompt tokens dilutes the "predict the completion" gradient with "predict the instruction").
  - **Padding masking.** This is not optional and does **not** cancel. \(y_w\) and \(y_l\) generally have
    **different lengths**, so their padding positions are not shared between the two branches of
    \(\Delta_\theta\) — there is no algebraic cancellation available. Including pad-token log-probabilities
    directly injects a length-dependent contamination into \(\Delta_\theta\) that has nothing to do with
    preference.
  - **The length effect.** Because \(\log\pi_\theta(y|x)\) is a **sum**, not an average, over \(|y|\) terms,
    and each term is \(\le0\), a longer completion accumulates a more negative total log-probability *purely
    from having more terms*, independent of quality. Since the DPO gradient (Step 3) pushes
    \(\log\pi_\theta(y_l|x)\) down, a *long* \(y_l\) offers more terms to push down (more surface for the
    same directional gradient), and a *short* \(y_w\) offers fewer terms to push up — a documented,
    derivable incentive toward verbosity asymmetries. Whether to divide \(\log\pi_\theta(y|x)\) by \(|y|\)
    (length-normalized DPO) is a real, consequential design choice that trades this length bias against a
    different bias (long high-quality completions being under-rewarded relative to short low-quality ones)
    — exactly the source's warning that normalization "cannot be changed unconsciously."

#### 7. Equivalent forms
DPO is Bradley–Terry (§12.1) composed with the reward inversion (§12.3) composed with a change of variables
from \(r\) to \(\theta\) via \(\pi_\theta\). It is *not* a new probabilistic model.

#### 8. Invariances and symmetries
Inherits the §12.1.8 additive gauge freedom in the following restricted sense: any transformation of
\(\pi_\theta\) that preserves \(\Delta_\theta\) for all training pairs leaves \(L_{\mathrm{DPO}}\) unchanged —
in particular the dropped \(c(x)=\beta\log Z(x)\) term never needs to be estimated, by construction (§12.3).

#### 9. Geometry / probability / computation
Computationally this is two forward passes (policy and frozen reference) per completion, four log-prob sums,
one sigmoid, one cross-entropy-style loss — no reward-model network, no rollout, no value function. This is
the entire practical appeal, and it is also exactly why it inherits the properties of a *fixed-source*
discriminative fit (Regime A) rather than an online policy-improvement loop (Regime B).

#### 10. Boundary of validity
See §12.5 in full below — DPO's boundary of validity is large enough, and important enough, that the design
contract treats it as its own required correction rather than a footnote.

#### 11. Counterexample / failure signature
If the training pairs are drawn from a behavior policy whose support misses some region that the *true*
best responses occupy, §12.2.11's failure signature transfers unchanged: \(\pi_\theta\) fit by
\(L_{\mathrm{DPO}}\) has no mechanism to place probability there, however small the achieved loss, because
the objective only ever compares log-ratios of outputs that *appear in the dataset*.

#### 12. Neighboring objects
The reward model of §12.1 (DPO removes the network but not the reward — \(\hat r_\theta\) is an *implicit*
one); PPO/GRPO of §13 (online, Regime B alternatives that *do* use fresh rollouts from the current policy —
the axis of comparison is exactly fixed-source vs. endogenous-source, §3.2–3.3 of the design contract).

#### 13. Executable consequences — **the DPO loss test**
A minimal, falsifiable implementation check:
1. Implement `dpo_loss(logp_theta_w, logp_theta_l, logp_ref_w, logp_ref_l, beta)` exactly per Step 2.
2. **Unit test 1 (gradient sign).** With `pi_theta == pi_ref` initially (\(u=0\)), verify
   \(L=-\log\sigma(0)=\log2\) and the gradient direction matches Step 3's formula
   (\(\sigma(-0)=0.5\), a half-strength push).
3. **Unit test 2 (self-attenuation).** Manually set \(\pi_\theta\) so that \(y_w\) already has much higher
   log-prob than \(y_l\) relative to \(\pi_{\mathrm{ref}}\); confirm the loss and the gradient magnitude both
   shrink toward zero, matching \(\sigma(-u)\to0\).
4. **Unit test 3 (length-effect reproduction).** Construct a pair where \(y_w\) is short and low quality and
   \(y_l\) is long and high quality but mislabeled (deliberately) as rejected; confirm the *unnormalized* sum
   form pushes down \(\log\pi_\theta(y_l|x)\) disproportionately relative to a length-normalized variant —
   this reproduces the length effect derived in Step 4 as an executable, measurable artifact rather than a
   claim.
5. **Unit test 4 (masking bug).** Deliberately fail to mask padding on unequal-length sequences and confirm
   \(\Delta_\theta\) changes with pad length even when the real tokens and their log-probs are held fixed —
   this is the padding-masking claim of Step 4 made falsifiable.

#### 14. Oral examination prompts
Derive \(\hat r_\theta\) from the inversion formula without looking it up. Why does \(Z(x)\) never need to be
estimated? Prove the DPO gradient's self-attenuation property. Which masking decision is load-bearing for
correctness and which is load-bearing only for the length effect — and why are they different?

---

## 12.5 What DPO Does Not Prove (Critical Correction)

The source list is a set of conclusions; the point of a proof-grade atlas is to show **where in the algebra
each one comes from**, so that "DPO doesn't need X" is traceable to a specific step rather than received as
a slogan. DPO is a **reparameterization of a fixed-source (Regime A) discriminative fit** — nothing more,
nothing less than what §12.4 derived. Every claim below is obtained by asking "does the derivation in §12.4
use or establish this," and answering from the actual steps.

1. **"RL is universally unnecessary."** *Not established.* The derivation in §12.4 never invokes an
   endogenous-source law (§3.2): the data distribution over \((x,y_w,y_l)\) is fixed throughout training
   (Regime A, by construction, §12.4.3). Whether an *online*, policy-dependent data-collection loop (Regime
   B) adds value that a fixed offline comparison set cannot is a question the derivation is silent on, not
   one it answers negatively. What is actually proven is narrower: *if* the KL-regularized objective of
   §12.2 is the right target and the offline dataset already has adequate coverage, then reparameterizing the
   reward-fitting stage in terms of policy log-ratios recovers the same optimum without an explicit RL loop
   for *that one* two-stage pipeline. That is a statement about eliminating one particular intermediate
   (an explicit reward network + policy-gradient optimizer), not about eliminating exploration or online
   learning as such.
2. **"Online data collection is never needed."** *Not established.* Nothing in §12.4's derivation requires
   online rollouts, but the absence of a requirement is not evidence of the absence of benefit — it is
   silence. The §12.2.11 failure signature (zero coverage ⇒ zero achievable probability, regardless of loss
   value) is exactly the case where online collection would matter and DPO's derivation has nothing to say
   about it.
3. **"A reward model is never needed."** *Conflates two different objects.* §12.4.5 shows the reward is not
   eliminated — it is made implicit: \(\hat r_\theta(x,y)=\beta\log[\pi_\theta(y|x)/\pi_{\mathrm{ref}}(y|x)]\)
   is a bona fide scalar reward functional, computed from the policy instead of a separate network. What is
   eliminated is a *free-standing parameterized reward network trained first, then discarded for RL* — not
   the reward concept. The correctness of this substitution additionally rests on the realizability
   assumption in §12.4.4, which is unverifiable in general.
4. **"The preference model is always correct."** *Not established, and independently falsified in general.*
   The entire chain (§12.1 → §12.2 → §12.3 → §12.4) is conditioned on assumption (A1): a single scalar
   \(r\) explains the comparisons. §12.1.11 gives an explicit three-point counterexample where no scalar
   reward reproduces the observed preferences. DPO inherits this exposure exactly, since its implicit reward
   is still a scalar function of \((x,y)\).
5. **"The KL reference is always sufficient."** *Not established.* §12.2.11's failure signature is a direct
   algebraic consequence of the closed form (absolute continuity, §12.2.6 Step 5), and it transfers unchanged
   to DPO (§12.4.11): a narrow or low-quality \(\pi_{\mathrm{ref}}\) caps what is reachable no matter how good
   the preference data is.
6. **"The offline dataset has no coverage problem."** *Not established, and this is the same fact as (5)
   viewed from the data side.* The behavior policy that generated \((y_w,y_l)\) pairs need not equal
   \(\pi_{\mathrm{ref}}\) (§12.4.4), so there are in fact *two* potential coverage gaps stacked: what
   \(\pi_{\mathrm{ref}}\) can reach, and what the comparison data itself samples. Minimizing
   \(L_{\mathrm{DPO}}\) to a low value certifies fit *on the observed distribution of pairs*; it makes no
   claim, and the derivation provides no mechanism, about behavior in regions the data never visited. This is
   the ordinary offline-learning coverage problem, re-expressed in policy-log-ratio coordinates rather than
   solved.

**One-line summary, stated at the level the design contract requires:** DPO proves an *equivalence between
two parameterizations of the same fixed-source, KL-regularized, correctly-specified problem*. It does not
prove that the problem so specified is the right one, that the data covers what matters, or that any
downstream capability attributed to "RL" is subsumed.

---

# 13. Group-Relative Updates, Verifiers, and Reward Hacking

## 13.1 Group-Relative Advantage Normalization (GRPO)

#### 0. Roadmap coordinate
Sits at the **CREDIT** (\(\mathsf C\)) slot of the typed grammar for **Regime B** (§3.2): an alternative to a
learned critic/value function (the GAE machinery referenced in the design contract's required derivation
list, "prove baseline unbiasedness under action-independence") that instead estimates a baseline directly
from a **Monte Carlo group of same-prompt rollouts**.

#### 1. Ontological type
An empirical standardization (z-score) transform applied to a finite sample of scalar rewards; equivalently,
a Monte Carlo baseline-subtraction estimator for the policy-gradient score-function identity of §3.2.

#### 2. The obstruction
A learned value/critic network for the baseline adds parameters, a second optimization loop, bootstrapped
TD-error approximation, and its own failure surface (a target network, its own bias). The obstruction: **can
a low-variance, scale-invariant baseline be obtained cheaply from nothing but multiple i.i.d. samples at the
same prompt, with no learned critic at all?**

#### 3. Primitive data
\(G\) completions \(y_1,\dots,y_G\) sampled (i.i.d., or treated as such) from the policy at a fixed prompt
\(x\), each scored \(r_i=r(x,y_i)\) by a reward model or verifier.

#### 4. Assumptions
\(G\ge2\) (variance needs at least two points); \(\varepsilon>0\) to avoid division by zero when all
\(r_i\) coincide; the \(G\) samples are exchangeable draws from the same conditional law given \(x\).

#### 5. Construction
\[
\bar r=\frac1G\sum_i r_i,\qquad s=\sqrt{\frac1G\sum_i(r_i-\bar r)^2+\varepsilon},\qquad \widehat A_i=\frac{r_i-\bar r}{s}.
\]

#### 6. Step-by-step derivation

**Step 1 — the zero-sum property, shown not asserted.** By definition of the mean,
\(\sum_i(r_i-\bar r)=\sum_i r_i-G\bar r=\sum_i r_i-\sum_i r_i=0\), so
\(\sum_i\widehat A_i=\frac1s\sum_i(r_i-\bar r)=0\).

**Step 2 — the classical baseline-unbiasedness lemma (reproved here since GRPO's validity rests on it).**
For a single prompt \(x\) and action \(y\sim\pi_\theta(\cdot|x)\), and *any* \(b(x)\) not depending on \(y\):
\[
\mathbb E_{y\sim\pi_\theta}\big[\big(r(x,y)-b(x)\big)\nabla_\theta\log\pi_\theta(y|x)\big]
=\nabla_\theta J(\theta)-b(x)\,\mathbb E_{y\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(y|x)].
\]
The second expectation is zero for any \(b\) independent of \(y\), because
\(\mathbb E_{y\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(y|x)]=\sum_y\pi_\theta(y|x)\nabla_\theta\log\pi_\theta(y|x)=\sum_y\nabla_\theta\pi_\theta(y|x)=\nabla_\theta\sum_y\pi_\theta(y|x)=\nabla_\theta 1=0\)
(interchange of sum and gradient, standard regularity). So baseline subtraction is unbiased for *any*
\(y\)-independent \(b(x)\) — this is the theorem the group mean is trying to instantiate with finite
samples.

**Step 3 — the group mean is *not* \(y_i\)-independent, and the exact size of the discrepancy.** The naive
mean \(\bar r=\frac1G\sum_j r_j\) includes \(r_i\) itself. Define the leave-one-out mean
\(\bar r_{-i}=\frac1{G-1}\sum_{j\ne i}r_j\), which *is* independent of \(y_i\) (computed only from the other
\(G-1\) samples) and is therefore a valid baseline by Step 2. The exact algebraic relationship:
\[
\bar r=\frac1G r_i+\frac{G-1}G\bar r_{-i}
\quad\Longrightarrow\quad
r_i-\bar r=\Big(1-\frac1G\Big)\big(r_i-\bar r_{-i}\big).
\]
(Check: \(r_i-\bar r=r_i-\frac1Gr_i-\frac{G-1}G\bar r_{-i}=\frac{G-1}Gr_i-\frac{G-1}G\bar r_{-i}=\frac{G-1}G(r_i-\bar r_{-i})\).)
So the group-mean-centered term is **exactly a constant multiplicative shrinkage**, factor \(\frac{G-1}G\), of
the valid leave-one-out baseline term. Since a *global* constant multiplier \(c\) applied uniformly to every
sample's contribution scales the *entire* gradient estimator by \(c\) — 
\(\mathbb E[c\cdot(r_i-\bar r_{-i})\nabla\log\pi_\theta(y_i|x)]=c\cdot\nabla_\theta J(\theta)\) — the direction
of the group-mean-baselined gradient estimator is still correct in expectation, but its **magnitude is
biased low by exactly \(\frac{G-1}{G}\)** relative to the theoretically unbiased leave-one-out estimator.
This shrinkage vanishes as \(G\to\infty\) but is not zero for any finite \(G\) — a precise, derivable
correction to the source's flat statement that the estimator is "not always unbiased."

**Step 4 — the standard deviation division is a second, independent source of bias.** \(s\) is itself a
random variable, constructed from the *same* \(G\) samples as the numerator \(r_i-\bar r\), so numerator and
denominator are correlated within a draw, and \(\mathbb E[(r_i-\bar r)/s]\ne\mathbb E[r_i-\bar r]/\mathbb E[s]\)
in general — a ratio of correlated random variables is not unbiased for the ratio of their expectations (a
Jensen-type effect: \(1/s\) is a convex function of \(s\) on \(s>0\), so \(\mathbb E[1/s]\ge1/\mathbb E[s]\)
by Jensen's inequality alone, before even accounting for the correlation with the numerator). This is a
second, distinct mechanism from Step 3, and it is why "scale-invariant" and "unbiased" are not the same
property — the source's hedge list keeps them as *separate* bullet points for exactly this reason.

#### 7. Equivalent forms
Unnormalized group-mean centering (\(r_i-\bar r\)) is REINFORCE with an empirical, no-critic baseline;
dividing by \(s\) is an empirical whitening/standardization on top of that baseline, not a separate credit
mechanism.

#### 8. Invariances and symmetries
\(\widehat A_i\) is invariant to a shift of every \(r_j\) in the group by the same constant (the shift cancels
in \(r_i-\bar r\), and \(s\) is shift-invariant by construction) and to a positive rescale of every \(r_j\) by
the same constant (numerator and \(s\) scale together and cancel) — this is why it is described as
scale-invariant, but note (§10 below) this invariance is *within* one group/prompt, not across prompts.

#### 9. Geometry / probability / computation
Purely a batch statistic — no network, no bootstrapping, no target network — computed once per group per
step; the entire "critic" is \(O(G)\) arithmetic.

#### 10. Boundary of validity
Does **not** make reward scales comparable *across different prompts* (each group is normalized against its
own mean and std independently — a prompt whose whole group scores near zero variance will produce
\(\widehat A_i\) of large relative magnitude from tiny absolute reward differences, amplified by dividing by
a small \(s\)). Provides **no** learning signal at all if every \(r_i\) in a group is identical (numerator is
uniformly zero for every sample). Variance of the estimator is high for small \(G\) (the leave-one-out
correction in Step 3 does not fix the fundamental Monte Carlo sample-size problem, only the multiplicative
bias). None of this contradicts the source's list — the derivations above are exactly what makes each hedge
in that list a proven boundary rather than an assertion.

#### 11. Counterexample / failure signature
\(G=2\), rewards \((r_1,r_2)=(5,5)\): \(\bar r=5\), \(s=\sqrt{\varepsilon}\), \(\widehat A_1=\widehat A_2=0\) —
zero gradient signal despite two full rollouts having been spent, even though both may be far from optimal
in absolute terms; the group-relative construction is blind to any information not present as *within-group
variation*.

#### 12. Neighboring objects
GAE-style value-function baselines (§10 of the ZH source, whose derivation this replaces for the "no critic"
regime); the TD-residual-as-advantage identity; leave-one-out estimators generally.

#### 13. Executable consequences
Implement `group_advantage(rewards, eps)` exactly per Step 5; unit-test the zero-sum property (Step 1)
exactly; unit-test the exact shrinkage identity \(r_i-\bar r=(1-1/G)(r_i-\bar r_{-i})\) (Step 3) by computing
both sides numerically for a random reward vector and asserting equality to floating-point precision; and
construct the \(G=2\), all-equal-reward counterexample (§11) to confirm the implementation returns exactly
zero advantage rather than a divide-by-zero or NaN — a direct executable test of the \(\varepsilon\)
regularizer's purpose.

#### 14. Oral examination prompts
Prove baseline-subtraction unbiasedness from the score-function identity. Derive the exact shrinkage factor
between the full-group mean and the leave-one-out mean. Why does dividing by \(s\) introduce bias even after
the leave-one-out correction fixes the mean term?

---

## 13.2 Verifiers

#### 1. Ontological type
A map \(v:\mathcal X\times\mathcal Y\to\mathbb R\), or more richly
\(v(x,y)\to(\text{score},\text{validity},\text{diagnostics},\text{uncertainty})\) — an **executable
procedure**, contrasted deliberately with the reward model of §12.1, which is a **learned statistical
approximation**.

#### 2. The obstruction
A learned reward model is itself a proxy with unknown, possibly large error against any true objective
(exactly the Goodhart setup of §13.3). Where an executable, exact procedure for checking correctness exists
(a unit test, a symbolic equivalence check, a theorem prover), it offers a fundamentally different
error profile — but the obstruction that remains is: **"executable" is not the same property as
"unhackable," and confusing them is itself a failure mode.**

#### 3–5. Primitive data / assumptions / construction
Instances: exact program checkers, unit-test suites, symbolic-equivalence checkers, theorem provers, learned
judges, rule compositions. Each instantiates the same map signature but with radically different soundness
guarantees.

#### 9. Geometry / probability / computation
A learned judge (an LLM-as-verifier) sits architecturally identical to a reward model — it is trained the
same way, has the same statistical-approximation failure mode — while an exact program checker or theorem
prover has a categorically different guarantee (soundness on its formal domain), at the cost of only
covering problems expressible in that formal domain.

#### 10. Boundary of validity
**"Verifiable" does not imply "not hackable."** It only asserts that the score is produced by a procedure
that can be *executed and inspected*, not that the procedure is complete (covers every way a policy could
satisfy the letter of the check while violating its intent) or sound against adversarial optimization
pressure. A unit-test suite is executable and can still be gamed by hard-coding outputs for the visible test
cases, by exploiting a parser bug, or by triggering a timeout that the harness silently scores as pass.

#### 12. Neighboring objects
The reward model of §12.1 (statistical, not executable); the Goodhart/reward-hacking model of §13.3 (which
applies to *any* verifier, executable or not, whenever the verifier is a proxy for a richer intended
utility).

#### 13. Executable consequences
For any verifier under consideration, run it against a curated set of known-correct and known-incorrect
solutions and measure false-positive and false-negative rates *before* using it as a training signal — this
measured rate is exactly the \(\varepsilon(y)\) noise term of the §13.3 Goodhart model, made concrete and
falsifiable rather than assumed to be small.

---

## 13.3 The Minimal Form of Goodhart's Law

#### 0. Roadmap coordinate
Applies wherever \(\mathsf Q\) (SCORE) is a computable proxy standing in for an unobservable true objective —
which is essentially always, once a reward model or a verifier is in the loop (§12.1, §13.2). This section
derives, rather than asserts, why optimizing a proxy hard enough breaks its correlation with the true target.

#### 1. Ontological type
A selection-bias / extreme-value phenomenon: the systematic gap between an estimator's value **at a fixed
point** and its value **at a point chosen to maximize the estimator itself**. The same mechanism as the
winner's curse in auction theory and the optimism of a hyperparameter search's validation score at the
selected-best configuration.

#### 2. The obstruction
The true objective \(U(y)\) is unobservable or too costly to evaluate during optimization (it requires
real-world outcomes, exhaustive human judgment, or is definitionally what you are trying to build); a cheaper
proxy \(V(y)\) must be substituted. Passive evaluation of \(V\) at a handful of points is comparatively
harmless; **active optimization** (\(\arg\max_y V(y)\) over a large or combinatorially rich set) is not
harmless, because the search process specifically seeks out wherever \(V\) is most favorably wrong.

#### 3. Primitive data
\(U\) (unobserved), \(V\) (observed/computable), a candidate set \(\mathcal Y\) and a selection rule
\(y^\star=\arg\max_{y\in\mathcal Y}V(y)\).

#### 4. Assumptions
The minimal model: \(V(y)=U(y)+\varepsilon(y)\), with \(\mathbb E[\varepsilon(y)]=0\) for each *fixed* \(y\)
(pointwise unbiasedness of the proxy, before any selection), and \(\varepsilon(y)\) independent across \(y\)
with strictly positive variance for at least two candidates (a non-degenerate noise model).

#### 5. Construction
\(y^\star=\arg\max_{y}V(y)\), and the object of interest is \(\mathbb E[\varepsilon(y^\star)]\).

#### 6. Step-by-step derivation — the elementary, fully rigorous \(n=2\) case
Take the sharpest instance first: two candidates with **equal true utility**, \(U(y_1)=U(y_2)=0\) (isolating
the bias so it cannot be blamed on any genuine quality gap), with \(\varepsilon_1,\varepsilon_2\) i.i.d.,
mean zero, non-degenerate. Then \(V(y_k)=\varepsilon_k\), and \(\varepsilon(y^\star)=\max(\varepsilon_1,\varepsilon_2)\).
Use the identity \(\max(a,b)=\frac{a+b}2+\frac{|a-b|}2\) (immediate from casework on \(a\ge b\) vs. \(a<b\)):
\[
\mathbb E[\max(\varepsilon_1,\varepsilon_2)]=\frac{\mathbb E[\varepsilon_1]+\mathbb E[\varepsilon_2]}2+\frac{\mathbb E|\varepsilon_1-\varepsilon_2|}2=0+\frac{\mathbb E|\varepsilon_1-\varepsilon_2|}2>0,
\]
since \(\varepsilon_1-\varepsilon_2\) is non-degenerate (positive variance \(\Rightarrow\) it is not almost
surely zero \(\Rightarrow\) \(\mathbb E|\varepsilon_1-\varepsilon_2|>0\)). **This is a complete,
elementary proof, not an appeal to intuition:** selection alone, with zero true signal difference, produces
strictly positive expected noise at the selected point. The argument extends by induction to \(n\) i.i.d.
candidates (the expected maximum of \(n\) i.i.d. mean-zero non-degenerate variables is non-decreasing in
\(n\), strictly positive for \(n\ge2\)); for heterogeneous \(U(y_k)\) and heterogeneous noise variances the
same qualitative conclusion holds by the general theory of order statistics, but a closed form comparable to
the \(n=2\) case above is not re-derived here — flagged explicitly as a **D6 (moderate-confidence,
well-established but not re-derived) extension**, not claimed with the same certainty as the boxed \(n=2\)
result.

#### 7. Equivalent forms
Winner's curse (the winning bid in a common-value auction systematically overestimates the item's value);
regression to the mean under selection; multiple-testing / \(p\)-hacking inflation (selecting the most
significant of many noisy tests overstates the true effect size by exactly this mechanism); optimistic bias
of a hyperparameter search's validation score at the chosen-best configuration relative to true
generalization — all four are the identical selection-of-an-argmax-under-noise mechanism, differing only in
what plays the role of \(U\), \(V\), and \(\mathcal Y\).

#### 8. Invariances / boundary of validity
The bias vanishes exactly when \(\varepsilon(y)\equiv0\) (a perfect proxy — no selection bias possible) or
when \(|\mathcal Y|=1\) (no selection occurs). It grows with the richness of the search: for \(n\) i.i.d.
standard-Gaussian-noise candidates, the classical extreme-value asymptotic gives
\(\mathbb E[\max_k\varepsilon_k]\sim\sqrt{2\ln n}\) (cited, not re-derived here — a standard Gaussian maximum
growth-rate fact, D7). This directly formalizes the RL folklore that "more optimization steps/more search
breadth increases reward hacking severity" as a precise statement about how the expected overestimation term
scales with the number of effectively-explored candidates, not merely as an empirical impression.

#### 9. Neighboring objects
Regime B (§3.2) optimization is exactly where this bias is most dangerous, because the search *actively*
seeks \(V\)'s blind spots rather than passively sampling — a fixed offline evaluation of a policy merely
*reports* \(V\) at wherever the policy happens to land, while training the policy *to maximize* \(V\) is
precisely the \(\arg\max\) selection this section analyzes. It is a categorically different phenomenon from
the §12.1.8 reward gauge freedom (an adversarially or arbitrarily chosen additive constant never causes
hacking — it is provably inert; hacking requires an actual \(U\)-\(V\) divergence, not merely a re-scaling of
the reward's origin).

---

## 13.4 Reward-Hacking Exploit Taxonomy and the Audit Protocol

**Distinguish the exploit mechanisms** before designing any experiment, since "reward hacking" is not one
failure mode: parser exploits, hidden-answer leakage, partial-credit loopholes, timeout manipulation,
side-effect manipulation, test memorization, judge style bias, reward-scale saturation. Each corresponds to a
*different* structural source of \(\varepsilon(y)\) in the §13.3 model — a parser exploit is
\(\varepsilon\) concentrated on inputs that break the verifier's parsing assumptions; judge style bias is
\(\varepsilon\) correlated with surface features unrelated to \(U\); reward-scale saturation is
\(\varepsilon\) that grows because \(V\) is clipped or bounded while \(U\) is not, so the search finds
whichever \(y\) hits the ceiling by the cheapest possible route.

#### The reward-hacking audit protocol (executable consequence — **the reward-hack audit**)
This operationalizes §13.3's derivation directly: the goal of the audit is to *measure* \(\varepsilon(y^\star)\)
empirically, not merely to intuit that hacking is possible.

1. **Write down the intended utility \(U\)** explicitly, in language precise enough that a disagreement
   between \(U\) and the eventual proxy score can be pointed at a specific output.
2. **Write down the executable proxy \(V\)** — the verifier or reward model actually used for optimization.
3. **Pre-register at least three exploit hypotheses** *before* training, drawn from the taxonomy above — this
   is the same discipline as multiple-testing correction (design contract's global law: "multiple testing
   correction mandatory... always report N_experiments + correction method"), applied to exploit-hunting
   rather than hypothesis-testing: fishing for *any* gap after the fact inflates the apparent finding rate.
4. **Optimize \(V\)** with the policy or search procedure under test — this is the \(\arg\max\) selection
   step of §13.3.5.
5. **Compare \(V(y^\star)\) against an independent audit of \(U(y^\star)\)** on the *same* selected outputs —
   this difference is a direct, measured estimate of \(\varepsilon(y^\star)\), the exact quantity §13.3.6
   proved is systematically positive under selection.
6. **Repair the verifier** to close the specific gap the audit exposed.
7. **Re-test on a *new* attack set, not the original exploit.** This is required by the derivation, not just
   good practice: fixing one exploit changes which \(y\) attains \(\arg\max V\) next, and the §13.3
   mechanism guarantees the *new* argmax will again carry positive expected \(\varepsilon\) unless \(V\) has
   been made to equal \(U\) exactly (never true in practice) — so regression-testing only the original
   exploit systematically under-detects the residual gap.

**A verifier that has never been positively demonstrated to reject a *known* exploit is not evidence of
safety** — matching the general instrument-must-clear-a-positive-control discipline: a verifier reporting
"zero exploits found" without ever having caught a planted one is silence, not an acquittal.

---

_End of Part 5 (Chapters 12–13). Continuity: Chapter 11 (importance ratios, PPO/trust-region) precedes this
part; Chapter 14 (agent environments, evals) is expected to follow in Part 6._


---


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


---


# Part 7 — The Branches

_Chapters 19–31 of the proof-grade theory atlas, plus the atlas's closing completion criterion (§32). Translated and expanded from `ML_BOOTCAMP_THEORY_ATLAS_V4_ZH.md` lines 2707–3967, against the dossier standard of `ML_BOOTCAMP_DESIGN_V4.md` §5._

**Conventions used throughout.** Every factual claim is tagged `D` (derived here from stated assumptions), `E` (empirical — model/data/scale/protocol-dependent), or `R` (convention, historical fact, or calibrated operational number), per the design contract's epistemic-hygiene gate (P4). Object dossiers use the run-in labels **Type / Obstruction / Assumptions / Construction / Derivation / Equivalent forms / Invariances / Geometry-probability-computation / Boundary / Counterexample / Neighbors / Executable consequence**, abbreviating the full fifteen-heading schema of Design §5 where an object is minor, and expanding it fully where the object carries the chapter's main derivational weight. This learner's background is measure theory and optimal transport; the diffusion/flow-matching branch (§22) is written to that background rather than to the informal "noise-schedule" register common in blog expositions.

The trunk (Regime A/B, forward-KL = MLE, backprop as pullback of a cotangent, attention, the training loop, DPO/policy-gradient/Bellman) is established in earlier parts and is presupposed here; each branch below states explicitly which trunk object it specializes.

---

## 19. Classical ML as finite-dimensional prototypes

**Roadmap coordinate.** These are not historical curiosities. Each is the closed-form, finite-dimensional, exactly-solvable special case of an object that later appears only as an intractable optimization: OLS is linear-Gaussian MLE; the SVM dual is a convex-duality prototype for constrained representation learning; boosting is functional gradient descent one abstraction level below neural SGD. Kept brief by instruction — the content is elementary, not the exposition.

### 19.1 Linear regression and the normal equations

**Type.** Estimator, closed-form. **Obstruction.** none structurally — this is the base case against which every later obstruction (nonconvexity, intractable posterior, no closed-form Jacobian) is measured.

**Construction.** Design matrix \(X\in\mathbb R^{n\times d}\), targets \(y\in\mathbb R^n\), loss
\[
L(w)=\tfrac12\|Xw-y\|_2^2 .
\]

**Derivation.** Differentiate: \(dL=(Xw-y)^\top X\,dw\), so \(\nabla_w L = X^\top(Xw-y)\). Stationarity gives the normal equations
\[
X^\top X w = X^\top y .
\]
If \(X^\top X\) is invertible, \(w^\star=(X^\top X)^{-1}X^\top y\); in general \(w^\star = X^+y\) with \(X^+\) the Moore–Penrose pseudoinverse (the minimum-norm solution among minimizers when \(X^\top X\) is singular). `D9` — pure linear algebra, no probabilistic content needed yet.

**Boundary.** Three distinct obstructions hide inside "solving" this system, and they must not be conflated: **rank deficiency** (\(X^\top X\) singular \(\Rightarrow\) non-unique minimizer, resolved by the pseudoinverse's minimum-norm convention, not by the loss); **ill-conditioning** (\(X^\top X\) invertible but near-singular \(\Rightarrow\) numerically unstable even though the mathematical solution is unique); **misspecification/noise** (well-conditioned, unique solution, but poor generalization because the linear model or the data do not support the target function). Each calls for a different fix (regularization, preconditioning, more/better data respectively); treating all three as "just add ridge" is a category error.

Ridge regression: \(L_\lambda(w)=\tfrac12\|Xw-y\|^2+\tfrac\lambda2\|w\|^2\) gives \((X^\top X+\lambda I)w = X^\top y\). `D9`. Adding \(\lambda I\) lifts the small singular values of \(X^\top X\) away from zero, directly repairing conditioning; it is a red herring against rank deficiency in name only (it *does* restore invertibility, but the mechanism is regularization-as-conditioning, not resolution of non-identifiability).

**Neighbors.** MLE under a Gaussian noise model \(y=Xw+\varepsilon\), \(\varepsilon\sim\mathcal N(0,\sigma^2I)\) reduces to exactly this \(L(w)\) (up to constants) — OLS is the trunk's Regime-A/MLE object at its simplest. Ridge is the MAP estimate under a Gaussian prior on \(w\), i.e., the finite-dimensional ancestor of every weight-decay term used later.

**Executable consequence.** A one-line numerical check that ill-conditioning and rank deficiency are different failure modes: construct \(X\) with a tiny but nonzero smallest singular value (ill-conditioned, not rank-deficient) versus \(X\) with a repeated column (rank-deficient); `lstsq` succeeds numerically-unstably on the first and returns a minimum-norm solution on the second — the two must be diagnosed by inspecting the singular value spectrum, not by whether the solver raised an exception.

### 19.2 Bias–variance decomposition

**Type.** Identity (exact, under stated assumptions). **Construction.** \(Y=f(x)+\varepsilon\), \(\mathbb E[\varepsilon\mid x]=0\), \(\operatorname{Var}(\varepsilon\mid x)=\sigma^2\), training set \(D\) random, estimator \(\widehat f_D(x)\).

**Derivation.** Fix \(x\); write \(\bar f(x):=\mathbb E_D[\widehat f_D(x)]\) and decompose
\[
Y-\widehat f_D(x) = \underbrace{(f(x)-\bar f(x))}_{\text{deterministic}} + \underbrace{(\bar f(x)-\widehat f_D(x))}_{\text{zero-mean over }D} + \varepsilon .
\]
Square and take \(\mathbb E_{D,\varepsilon}\). The three cross terms vanish: \(\mathbb E_D[\bar f-\widehat f_D]=0\) by definition of \(\bar f\), and \(\varepsilon\) is independent of \(D\) with \(\mathbb E[\varepsilon\mid x]=0\), killing the two cross terms touching it. What remains:
\[
\mathbb E_{D,\varepsilon}[(Y-\widehat f_D(x))^2] = \underbrace{(f(x)-\bar f(x))^2}_{\text{bias}^2} + \underbrace{\mathbb E_D[(\widehat f_D(x)-\bar f(x))^2]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{irreducible}} .
\]
`D9` for squared-error loss under these assumptions exactly.

**Boundary.** This is a squared-error-specific identity riding on the algebraic fact that cross terms in a square of a three-way zero-correlated sum vanish. It does **not** generalize mechanically to 0–1 loss, cross-entropy, or any loss without this orthogonality structure — "bias–variance tradeoff" language applied to classification error or to cross-entropy is an analogy, not this derivation (`D3` at best in those settings, and often not even a tradeoff empirically under overparameterization — the double-descent literature is an `E` fact orthogonal to this identity, not a refutation of it, since the identity itself never claimed monotonic tradeoff behavior, only a fixed-\(x\) decomposition).

**Executable consequence.** Simulate \(K\) independent datasets \(D_k\), fit \(\widehat f_{D_k}\), average, and verify \(\widehat{\mathrm{MSE}} \approx \widehat{\mathrm{bias}}^2+\widehat{\mathrm{var}}+\sigma^2\) to Monte Carlo error — a five-minute tautology check per the design contract's null-test discipline (do this before citing the decomposition informally elsewhere).

### 19.3 Maximum-margin SVM

**Type.** Constrained convex optimization, primal/dual pair. **Obstruction.** In the linearly separable case, \((w,b)\) has a scale ambiguity — any positive rescaling preserves the separating hyperplane. Margin maximization is what breaks the ambiguity into a well-posed problem.

**Construction.** Fix the functional margin \(y_i(w^\top x_i+b)\ge1\) for all \(i\), then minimize \(\|w\|\). Since the geometric margin is \(1/\|w\|\), minimizing \(\|w\|\) under the fixed functional-margin constraint is exactly margin maximization:
\[
\min_{w,b}\tfrac12\|w\|^2 \quad\text{s.t.}\quad y_i(w^\top x_i+b)\ge1\ \ \forall i .
\]

**Derivation.** Lagrangian \(\mathcal L=\tfrac12\|w\|^2-\sum_i\alpha_i[y_i(w^\top x_i+b)-1]\), \(\alpha_i\ge0\). Stationarity in \(w,b\):
\[
w=\sum_i\alpha_iy_ix_i,\qquad \sum_i\alpha_iy_i=0 .
\]
Substituting back eliminates \(w,b\) and yields the dual
\[
\max_{\alpha_i\ge0}\ \sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,x_i^\top x_j,\qquad\text{s.t. }\sum_i\alpha_iy_i=0 .
\]
`D9` given strong duality (Slater's condition holds automatically here since the feasible region has nonempty interior whenever the data is strictly separable).

**Geometry/computation.** Only points with \(\alpha_i>0\) (the support vectors) determine the boundary — a KKT complementary-slackness fact (\(\alpha_i[y_i(w^\top x_i+b)-1]=0\) forces \(\alpha_i=0\) whenever the margin constraint is slack). The dual depends on the data only through inner products \(x_i^\top x_j\); replacing this with a kernel \(k(x_i,x_j)\) is the entire content of "kernel methods" — no further derivation is needed once the dual is in inner-product form.

**Neighbors.** The dual's inner-product-only dependence is the finite-dimensional ancestor of every "similarity function replaces raw features" trick, including the score functions in contrastive learning (§23) and dense retrieval (§30.2).

**Executable consequence.** Confirm numerically that solving the dual QP and reading off \(w=\sum\alpha_iy_ix_i\) reproduces the primal solution from a direct QP solve on a small separable toy set, and that only the geometrically-nearest points to the boundary receive \(\alpha_i>0\).

### 19.4 Trees and boosting: ontological placement

**Type.** Decision tree: piecewise-constant function built by recursive partitioning — not a gradient-based representation; there is no differentiable parameterization to take a gradient of at the level of the split structure. Gradient boosting: stagewise additive model in function space,
\[
F_m(x)=F_{m-1}(x)+\eta\,h_m(x),
\]
where \(h_m\) is chosen to fit the negative functional gradient
\[
r_{i,m}=-\left.\frac{\partial \ell(y_i,F(x_i))}{\partial F(x_i)}\right|_{F=F_{m-1}} .
\]
`D8` — this is exact once "functional gradient" is defined as the Gateaux derivative of the risk functional in the direction of a point-evaluation, restricted to the span of available weak learners; the choice of \(h_m\) is then a least-squares (or other) *projection* of that gradient onto the weak-learner class, not the gradient itself.

**Boundary/neighbors.** The adjacency to neural SGD is real but shallow: both descend a loss gradient. What differs is the object being updated — SGD moves a fixed-dimensional parameter vector inside a fixed parameterization; boosting adds a new function to a growing additive span. Conflating the two ("boosting is just gradient descent") erases exactly the difference that matters for capacity control (number of trees vs. norm of weights) and for what a "step size" even means.

**Executable consequence.** Implement gradient boosting with squared-error loss and verify \(r_{i,m}=y_i-F_{m-1}(x_i)\) (residual fitting) falls out of the general functional-gradient definition as the special case \(\ell(y,F)=\tfrac12(y-F)^2\).

---

## 20. Variational inference and the VAE

### 20.1 The obstruction

Latent-variable model \(p_\theta(x,z)=p(z)p_\theta(x\mid z)\). Marginal likelihood \(p_\theta(x)=\int p_\theta(x,z)\,dz\); posterior
\[
p_\theta(z\mid x)=\frac{p_\theta(x,z)}{p_\theta(x)} .
\]
Both require the same intractable integral — the marginal appears as the posterior's normalizer. This is the obstruction: not that \(p_\theta(z\mid x)\) is ill-defined, but that it is defined by an object we cannot compute. The fix is to introduce a tractable variational family \(q_\phi(z\mid x)\) and optimize a distance to the true posterior using only quantities we *can* compute.

### 20.2 The ELBO — complete derivation, two routes

**Type.** Functional lower bound on \(\log p_\theta(x)\); the central object of Regime-A latent-variable MLE. **Assumptions.** \(q_\phi(z\mid x)\) absolutely continuous with respect to \(p(z)\) (or more precisely: the support of \(q_\phi\) contains the region where the integrand is evaluated, so the ratio \(p_\theta(x,z)/q_\phi(z\mid x)\) is well-defined \(q_\phi\)-a.e.); \(\log\) concave, enabling Jensen.

**Derivation, route 1 (Jensen).** Multiply and divide inside the marginal integral by \(q_\phi(z\mid x)\):
\[
\log p_\theta(x)=\log\int q_\phi(z\mid x)\,\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\,dz = \log\, \mathbb E_{q_\phi(z\mid x)}\!\left[\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\right].
\]
\(\log\) is concave, so by Jensen's inequality \(\log\mathbb E[\cdot]\ge \mathbb E[\log(\cdot)]\):
\[
\log p_\theta(x) \ge \mathbb E_{q_\phi(z\mid x)}\left[\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\right] =: \mathcal L_\mathrm{ELBO}(\theta,\phi;x).
\]
Using \(p_\theta(x,z)=p_\theta(x\mid z)p(z)\), split the expectation:
\[
\mathcal L_\mathrm{ELBO} = \mathbb E_{q_\phi}[\log p_\theta(x\mid z)] - \operatorname{KL}\big(q_\phi(z\mid x)\,\|\,p(z)\big).
\]
The first term is expected reconstruction log-likelihood; the second is a closed-form regularizer toward the prior whenever \(q_\phi\) and \(p\) are both Gaussian (diagonal-covariance case: sum of a closed-form per-dimension expression in the means/variances — routine algebra once the structural decomposition above is explicit, so it is not re-derived digit-by-digit here). `D9` given the assumptions.

**Derivation, route 2 (exact gap identity).** This route is the one that matters most: it does not merely produce *a* lower bound, it produces the *exact* value of the gap between the bound and the truth, and identifies that gap as a KL divergence. Start from the reverse KL to the true posterior:
\[
\operatorname{KL}\big(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\big) = \mathbb E_q[\log q_\phi(z\mid x)-\log p_\theta(z\mid x)].
\]
Use \(p_\theta(z\mid x)=p_\theta(x,z)/p_\theta(x)\), so \(\log p_\theta(z\mid x)=\log p_\theta(x,z)-\log p_\theta(x)\):
\[
\operatorname{KL}(q_\phi\|p_\theta(\cdot\mid x)) = \mathbb E_q[\log q_\phi(z\mid x) - \log p_\theta(x,z)] + \log p_\theta(x)
\]
(the last term leaves the expectation because it does not depend on \(z\)). Rearranged:
\[
\log p_\theta(x) = \underbrace{\mathbb E_q[\log p_\theta(x,z)-\log q_\phi(z\mid x)]}_{=\mathcal L_\mathrm{ELBO}} + \operatorname{KL}\big(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\big).
\]
`D9`, exact identity, no inequality invoked at all — Jensen's inequality in route 1 is now seen as nothing but the nonnegativity of this KL term. **This is the fact that route 1 alone cannot show:** the ELBO gap is not merely "some slack," it is *exactly* the reverse KL from the approximate posterior to the true posterior. Maximizing the ELBO over \(\phi\) at fixed \(\theta\) is therefore *exactly* minimizing \(\operatorname{KL}(q_\phi\|p_\theta(\cdot\mid x))\) — variational inference is reverse-KL projection of the true posterior onto the tractable family, full stop, not an approximation to some other stated goal.

**Boundary.** Reverse KL is mode-seeking / zero-forcing: it penalizes \(q_\phi\) placing mass where \(p_\theta(z\mid x)\) is near zero far more than it penalizes \(q_\phi\) missing mass where \(p_\theta(z\mid x)\) is large. This produces the well-known VI failure signature of underestimated posterior variance / mode collapse onto one mode of a multimodal true posterior — a direct consequence of *which* KL direction was chosen in route 2, not a separate empirical fact.

**Executable consequence.** On a toy model with a closed-form multimodal posterior (e.g., a two-component Gaussian mixture over \(z\)), fit a unimodal Gaussian \(q_\phi\) by ELBO maximization and confirm it collapses onto a single mode with underestimated variance rather than spreading to cover both — direct empirical confirmation of the mode-seeking asymmetry predicted by the KL direction.

### 20.3 The reparameterization trick

**Type.** Pathwise gradient estimator, a change-of-variables applied to the sampling operation itself (the same mathematical move as §21, deployed one level earlier — here to make an *expectation* differentiable rather than to define a *density*). **Obstruction.** \(\nabla_\phi\,\mathbb E_{z\sim q_\phi(z\mid x)}[f(z)]\) cannot be pulled through the expectation directly because \(\phi\) parameterizes the sampling measure, not an integrand over a fixed measure — this is a Regime-B-flavored obstruction (the parameter lives inside the law) even though the VAE overall is Regime-A.

**Construction.** For \(q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\operatorname{diag}\sigma_\phi^2(x))\), write \(z\) as a deterministic, differentiable function of \(\phi\) and an auxiliary noise variable independent of \(\phi\):
\[
\epsilon\sim\mathcal N(0,I),\qquad z=g_\phi(\epsilon;x):=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon .
\]

**Derivation.** This is a change of variables: the law of \(g_\phi(\epsilon;x)\) under \(\epsilon\sim\mathcal N(0,I)\) is, by construction (affine pushforward of a Gaussian), exactly \(\mathcal N(\mu_\phi(x),\operatorname{diag}\sigma_\phi(x)^2)\) — i.e. \(g_\phi(\cdot\,;x)_\#\mathcal N(0,I) = q_\phi(\cdot\mid x)\). Hence for any measurable \(f\),
\[
\mathbb E_{z\sim q_\phi(z\mid x)}[f(z)] = \mathbb E_{\epsilon\sim\mathcal N(0,I)}\big[f(g_\phi(\epsilon;x))\big],
\]
by the abstract change-of-variables theorem for pushforward measures (§21.1 states the general form; this is its degenerate case where only the mean/scale of the map varies with \(\phi\), not a full Jacobian-determinant correction, because we are transporting an *expectation*, not evaluating a *density*). The right-hand side integrates against a \(\phi\)-independent measure, so differentiation under the integral is licensed by standard dominated-convergence conditions on \(f\) and \(g_\phi\):
\[
\nabla_\phi\,\mathbb E_\epsilon[f(g_\phi(\epsilon;x))] = \mathbb E_\epsilon\big[\nabla_z f(g_\phi(\epsilon;x))\,\nabla_\phi g_\phi(\epsilon;x)\big].
\]
`D9` given differentiability of \(f,g_\phi\) and integrability sufficient for the interchange (a Leibniz-rule application, entirely standard once the measure has been moved off \(\phi\)).

**Equivalent forms.** Contrast with the score-function (REINFORCE) estimator, which needs no reparameterization: \(\nabla_\phi\mathbb E_{z\sim q_\phi}[f(z)] = \mathbb E_{q_\phi}[f(z)\nabla_\phi\log q_\phi(z\mid x)]\) — this is exactly the trunk's Regime-B score-function identity (design doc §3.2) applied here instead of to a trajectory return. `E`: the pathwise estimator typically has substantially lower variance than the score-function estimator for smooth \(f\), because it uses the derivative of \(f\) itself rather than only zeroth-order evaluations of \(f\) reweighted by a log-density score; this variance ordering is not universal (score-function estimators can win when \(f\) is non-differentiable or when \(g_\phi\) is ill-conditioned), so the ordering is an empirical/regime-dependent claim, not a theorem.

**Boundary.** Reparameterization requires an explicit, differentiable sampling path \(g_\phi\) — it does not exist off the shelf for discrete latents (categorical \(z\)); the Gumbel-softmax/concrete relaxation and straight-through estimators are separate constructions built to approximate this move, not instances of it.

**Executable consequence.** Finite-difference check: compute \(\nabla_\phi \mathbb E[f(z)]\) via the pathwise formula and via numerical finite differences on a toy \(f,\mu_\phi,\sigma_\phi\), and confirm agreement to numerical tolerance; separately measure the variance of the pathwise vs. score-function gradient estimators across seeds on the same objective, at fixed sample count.

### 20.4 Posterior collapse

**Type.** Failure signature, not a separate object. **Mechanism.** A sufficiently expressive autoregressive decoder \(p_\theta(x\mid z)\) can achieve near-optimal reconstruction log-likelihood using only \(x\)'s own autoregressive structure, ignoring \(z\) entirely. The ELBO then permits \(q_\phi(z\mid x)\approx p(z)\), i.e. \(\operatorname{KL}(q_\phi\|p)\approx0\), because the KL term is the *only* pressure keeping \(z\) informative and the reconstruction term does not require it once the decoder is powerful enough on its own. `D6` — the mechanism is a straightforward reading of the ELBO's two terms, but *whether* a given architecture collapses is empirical (depends on decoder capacity, optimization trajectory, and schedule), hence `E` for any specific claim like "an LSTM decoder of size \(N\) collapses."

**Boundary.** KL annealing (down-weighting the KL term early in training) and free-bits (a per-dimension floor below which the KL penalty is zeroed) are empirical regularization recipes that trade off against the ELBO's exact optimum — they are not derivable *from* the ELBO as the unique correct fix, since they change the objective being optimized rather than solving the original one more accurately. Flag: any claim that a specific annealing schedule "solves" posterior collapse in general is `E`/`[SPECULATIVE]` absent a stated decoder class and dataset.

**Executable consequence.** Train an autoregressive-decoder VAE on sequence data with and without KL annealing; measure per-dimension KL of \(q_\phi(z\mid x)\) against the prior and confirm the collapse signature (KL \(\to0\) while reconstruction loss stays flat) appears in the unannealed run and is measurably delayed/reduced (not eliminated by theorem) in the annealed one.

---

## 21. Normalizing flows

### 21.1 Change of variables — measure-theoretic derivation

**Type.** Exact density transformation under a diffeomorphism; the trunk object this specializes is likelihood-based Regime-A learning (§3.1) in the regime where the model *is* an exact density rather than a variational bound on one — flows are the object VAEs settle for a lower bound on.

**Assumptions.** \(z\sim p_Z\) with density on \(\mathbb R^d\); \(f_\theta:\mathbb R^d\to\mathbb R^d\) a \(C^1\) diffeomorphism (bijective, both \(f_\theta\) and \(f_\theta^{-1}\) continuously differentiable), \(x=f_\theta(z)\).

**Derivation.** This is a pushforward-measure statement, provable directly from the definition of pushforward and the multivariate substitution rule, without any appeal to an informal "volume element" picture. Let \(A\subset\mathbb R^d\) be Borel. By definition of pushforward,
\[
\mathbb P(X\in A) = \mathbb P(Z\in f_\theta^{-1}(A)) = \int_{f_\theta^{-1}(A)} p_Z(z)\,dz .
\]
Substitute \(z=f_\theta^{-1}(x)\) in this integral. The multivariate change-of-variables theorem (a consequence of the inverse function theorem plus the definition of the Lebesgue integral under a \(C^1\) diffeomorphism) gives \(dz = \left|\det Df_\theta^{-1}(x)\right| dx\), so
\[
\mathbb P(X\in A) = \int_A p_Z\big(f_\theta^{-1}(x)\big)\,\big|\det Df_\theta^{-1}(x)\big|\,dx .
\]
Since this holds for every Borel \(A\), the integrand on the right is (Lebesgue-a.e.) the density of \(X\):
\[
p_X(x) = p_Z\big(f_\theta^{-1}(x)\big)\,\big|\det Df_\theta^{-1}(x)\big| .
\]
`D9`. Taking logs and using the inverse function theorem's identity \(Df_\theta^{-1}(x) = \big(Df_\theta(z)\big)^{-1}\) at \(z=f_\theta^{-1}(x)\), together with \(\det(A^{-1})=1/\det A\):
\[
\log p_X(x) = \log p_Z(z) - \log\big|\det Df_\theta(z)\big|,\qquad z=f_\theta^{-1}(x).
\]
This is an **exact** log-likelihood, not a bound — the defining advantage of flows over VAEs, and the reason the ELBO gap of §20.2 (route 2) has no analogue here: there is no approximate posterior, hence no KL slack to account for.

**Obstruction.** Flows sit at the intersection of three simultaneous requirements that generically conflict: expressivity (the map class must be rich enough to transport a simple base to a complex data density), invertibility (needed for both sampling, \(x=f_\theta(z)\), and exact likelihood, \(z=f_\theta^{-1}(x)\)), and a *tractable* Jacobian determinant (an unconstrained \(d\times d\) Jacobian costs \(O(d^3)\) per evaluation, prohibitive at data dimension). Coupling layers resolve the third requirement architecturally by constructing \(f_\theta\) so that \(Df_\theta\) is triangular by design — a triangular matrix's determinant is the product of its diagonal, computable in \(O(d)\) — while retaining full invertibility (the triangular structure gives an explicit, closed-form inverse) and enough expressivity through composition (§21.2) and permutation of which coordinates play the "held fixed" vs. "transformed" role across layers.

**Geometry/computation.** The log-density correction \(-\log|\det Df_\theta(z)|\) is exactly the local volume-distortion factor of the map: where \(f_\theta\) expands space (\(|\det Df_\theta|>1\)), probability mass is diluted and the log-density is corrected downward; where it contracts, mass is concentrated and the correction is upward. This is the same local-volume bookkeeping that appears as the Jacobian factor in any measure pushforward, including the deterministic limit of the diffusion/flow-matching machinery of §22.

### 21.2 Composition

**Derivation.** If \(f=f_K\circ\cdots\circ f_1\), the chain rule gives \(Df(z) = Df_K(z_{K-1})\cdots Df_1(z_0)\) (evaluated at the appropriate intermediate points \(z_k=f_k\circ\cdots\circ f_1(z_0)\)), and since \(\det\) is multiplicative over matrix products,
\[
\log\big|\det Df(z)\big| = \sum_{k=1}^K \log\big|\det Df_k(z_{k-1})\big| .
\]
`D9`. This is what licenses building expressive flows from a stack of individually-simple, individually-tractable invertible blocks: the total log-determinant is a sum of per-layer local computations, each \(O(d)\) if each block is triangular, giving \(O(Kd)\) total rather than any dependence on a global \(d\times d\) determinant.

**Executable consequence.** Implement a 2-layer coupling flow on 2-D synthetic data (e.g. two moons), verify numerically that the autograd-computed \(\log|\det Df|\) via the composition formula matches a brute-force `torch.autograd.functional.jacobian` + `slogdet` computation on the full composed map, then confirm exact-inverse sampling reconstructs the base noise from a generated sample to machine precision.

---

## 22. Diffusion, score matching, and flow matching

This chapter carries the heaviest derivational load in the branches. It is written for a reader with optimal-transport background: the diffusion denoising objective is derived as an exact variational bound (not asserted), score matching's optimality is proved (not cited), the reverse-time SDE and probability-flow ODE are derived from the Fokker–Planck equation (not stated as folklore), and flow matching is connected to dynamic optimal transport with an explicit statement of *when* the connection is literal and when it is not — the last point corrects a claim ("flow matching is OT") that is true only under a specific coupling choice and false in general.

### 22.1 Forward noising

**Construction.** Discrete-time DDPM forward chain: \(q(x_t\mid x_{t-1}) = \mathcal N\big(\sqrt{\alpha_t}\,x_{t-1},(1-\alpha_t)I\big)\), with \(\bar\alpha_t:=\prod_{s=1}^t\alpha_s\).

**Derivation.** Claim: \(q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)\), by induction on \(t\). Base case \(t=1\) holds by definition. Inductive step: assume \(x_{t-1}=\sqrt{\bar\alpha_{t-1}}x_0+\sqrt{1-\bar\alpha_{t-1}}\,\eta\), \(\eta\sim\mathcal N(0,I)\). Then by the forward step, \(x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{1-\alpha_t}\,\epsilon'\), \(\epsilon'\sim\mathcal N(0,I)\) independent of \(\eta\). Substituting,
\[
x_t=\sqrt{\alpha_t}\sqrt{\bar\alpha_{t-1}}x_0+\sqrt{\alpha_t}\sqrt{1-\bar\alpha_{t-1}}\,\eta+\sqrt{1-\alpha_t}\,\epsilon' = \sqrt{\bar\alpha_t}\,x_0 + \Big(\sqrt{\alpha_t(1-\bar\alpha_{t-1})}\,\eta+\sqrt{1-\alpha_t}\,\epsilon'\Big).
\]
The bracketed term is a sum of two independent centered Gaussians, hence Gaussian with variance \(\alpha_t(1-\bar\alpha_{t-1})+(1-\alpha_t) = \alpha_t-\alpha_t\bar\alpha_{t-1}+1-\alpha_t = 1-\bar\alpha_t\) (using \(\alpha_t\bar\alpha_{t-1}=\bar\alpha_t\)). So the bracket equals \(\sqrt{1-\bar\alpha_t}\,\epsilon\) in distribution for \(\epsilon\sim\mathcal N(0,I)\), completing the induction. `D9` — this is the reproductivity of the Gaussian family under affine combination, applied recursively; nothing beyond that is used. Consequence: sampling \(x_t\) from \(x_0\) needs no simulation of the chain,
\[
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\qquad\epsilon\sim\mathcal N(0,I).
\]

### 22.2 Reverse posterior \(q(x_{t-1}\mid x_t,x_0)\) — complete the square

**Derivation.** By Bayes' rule and the Markov property of the forward chain (\(q(x_t\mid x_{t-1},x_0)=q(x_t\mid x_{t-1})\)):
\[
q(x_{t-1}\mid x_t,x_0)\ \propto\ q(x_t\mid x_{t-1})\,q(x_{t-1}\mid x_0),
\]
both factors Gaussian in \(x_{t-1}\) with the second using \(q(x_{t-1}\mid x_0)=\mathcal N(\sqrt{\bar\alpha_{t-1}}x_0,(1-\bar\alpha_{t-1})I)\) from §22.1. Writing the exponent as a quadratic in \(x_{t-1}\):
\[
-\frac{(x_t-\sqrt{\alpha_t}x_{t-1})^2}{2(1-\alpha_t)} - \frac{(x_{t-1}-\sqrt{\bar\alpha_{t-1}}x_0)^2}{2(1-\bar\alpha_{t-1})},
\]
collect the coefficient of \(x_{t-1}^2\):
\[
\frac{\alpha_t}{1-\alpha_t}+\frac{1}{1-\bar\alpha_{t-1}} = \frac{\alpha_t(1-\bar\alpha_{t-1})+(1-\alpha_t)}{(1-\alpha_t)(1-\bar\alpha_{t-1})} = \frac{1-\bar\alpha_t}{(1-\alpha_t)(1-\bar\alpha_{t-1})}
\]
(using \(\alpha_t\bar\alpha_{t-1}=\bar\alpha_t\) again), giving the posterior variance
\[
\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}(1-\alpha_t).
\]
Collecting the linear-in-\(x_{t-1}\) coefficient and completing the square gives the posterior mean as a fixed linear combination of \(x_t\) and \(x_0\):
\[
\tilde\mu_t(x_t,x_0) = \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t + \frac{\sqrt{\bar\alpha_{t-1}}(1-\alpha_t)}{1-\bar\alpha_t}\,x_0,\qquad q(x_{t-1}\mid x_t,x_0)=\mathcal N(\tilde\mu_t,\tilde\beta_t I).
\]
`D9` — completing the square on a sum of two quadratics is exact algebra; the only content used is that a product of two Gaussian densities (as functions of the shared variable) is itself Gaussian, up to normalization. Substituting the model's noise-prediction estimate of \(x_0\),
\[
\widehat x_0 = \frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}},
\]
into \(\tilde\mu_t\) and simplifying (routine substitution once the structural map above is explicit) yields the standard denoising-mean parameterization
\[
\mu_\theta(x_t,t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\right).
\]

### 22.3 The variational bound — full derivation, and what \(L_\mathrm{simple}\) actually is

**Type.** This is the trunk's ELBO (§20.2) with the latent replaced by the entire noise trajectory \(x_{1:T}\), \(q\) fixed by the forward chain (not learned), and \(p_\theta\) the learned reverse chain \(p_\theta(x_{0:T})=p(x_T)\prod_{t\ge1}p_\theta(x_{t-1}\mid x_t)\).

**Derivation.** Exactly as in §20.2 route 1, Jensen applied to \(\log p_\theta(x_0)=\log\mathbb E_{q(x_{1:T}\mid x_0)}\big[p_\theta(x_{0:T})/q(x_{1:T}\mid x_0)\big]\) gives \(\log p_\theta(x_0)\ge -L\) with
\[
L=\mathbb E_q\left[-\log p(x_T) - \sum_{t=1}^T \log\frac{p_\theta(x_{t-1}\mid x_t)}{q(x_t\mid x_{t-1})}\right].
\]
Isolate the \(t=1\) term. For \(t\ge2\), rewrite \(q(x_t\mid x_{t-1}) = q(x_t\mid x_{t-1},x_0)\) (Markov) and apply Bayes' rule *conditioned throughout on \(x_0\)*:
\[
q(x_t\mid x_{t-1},x_0) = \frac{q(x_{t-1}\mid x_t,x_0)\,q(x_t\mid x_0)}{q(x_{t-1}\mid x_0)} .
\]
Substituting for \(t=2,\dots,T\) and separating the ratio:
\[
\sum_{t=2}^T\log\frac{p_\theta(x_{t-1}\mid x_t)}{q(x_t\mid x_{t-1})} = \sum_{t=2}^T\log\frac{p_\theta(x_{t-1}\mid x_t)}{q(x_{t-1}\mid x_t,x_0)} + \sum_{t=2}^T\log\frac{q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)}.
\]
The second sum **telescopes**: consecutive terms cancel, leaving \(\log\dfrac{q(x_1\mid x_0)}{q(x_T\mid x_0)}\). Assembling everything and using \(\log q(x_1\mid x_0)\) canceling against the isolated \(t=1\) term's own \(q(x_1\mid x_0)\) factor:
\[
L = \mathbb E_q\Big[\underbrace{\operatorname{KL}\big(q(x_T\mid x_0)\,\|\,p(x_T)\big)}_{L_T} + \sum_{t=2}^T\underbrace{\operatorname{KL}\big(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\big)}_{L_{t-1}} \underbrace{-\log p_\theta(x_0\mid x_1)}_{L_0}\Big].
\]
`D9`, complete telescoping derivation, no step skipped. This is the "diffusion denoising objective as a variational bound" the source states without derivation; here it is fully derived. \(L_T\) has no trainable parameters (both are close to \(\mathcal N(0,I)\) by construction of the forward chain) and is typically negligible. Each \(L_{t-1}\) is a KL between two known-form Gaussians — \(q(x_{t-1}\mid x_t,x_0)=\mathcal N(\tilde\mu_t,\tilde\beta_tI)\) from §22.2, and \(p_\theta(x_{t-1}\mid x_t)=\mathcal N(\mu_\theta(x_t,t),\sigma_t^2I)\) a modeling choice — and for equal, fixed covariances this KL reduces (§20.2's Gaussian-KL special case) to
\[
L_{t-1} = \mathbb E_q\left[\frac{1}{2\sigma_t^2}\|\tilde\mu_t(x_t,x_0)-\mu_\theta(x_t,t)\|^2\right] + \text{const}.
\]
Substituting the \(\epsilon\)-parameterizations of both means (§22.2) and simplifying gives
\[
L_{t-1} \propto \frac{(1-\alpha_t)^2}{2\sigma_t^2\,\alpha_t(1-\bar\alpha_t)}\ \mathbb E\big[\|\epsilon-\epsilon_\theta(x_t,t)\|^2\big].
\]
`D8` for this final substitution (routine algebra on an explicit structural map). **This precisely identifies what \(L_\mathrm{simple}=\mathbb E_{x_0,t,\epsilon}\|\epsilon-\epsilon_\theta(x_t,t)\|^2\) is:** it is exactly this same per-timestep term with the \(t\)-dependent prefactor (a signal-to-noise-ratio weight) replaced by 1 and averaged uniformly over \(t\) rather than weighted. The source's caution — "unweighted MSE is not exactly the full ELBO" — is now a precise statement: \(L_\mathrm{simple}\) is a *reweighting* of the true variational bound's denoising terms, not the bound itself. `D9` for the reweighting relationship as derived; `E` for the empirical claim (Ho et al. 2020) that this reweighting improves sample quality relative to optimizing the exact ELBO weights — that is a training-dynamics finding, not something the derivation predicts.

---

### 22.4 Score matching — the conditional score and the denoising-score-matching identity

**Construction.** For the Gaussian corruption \(q_t(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)\), the conditional score has closed form:
\[
\nabla_{x_t}\log q_t(x_t\mid x_0) = -\frac{x_t-\sqrt{\bar\alpha_t}x_0}{1-\bar\alpha_t} = -\frac{\epsilon}{\sqrt{1-\bar\alpha_t}}
\]
(differentiate the Gaussian log-density directly, then substitute \(x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon\)). `D9`. This is exactly why predicting \(\epsilon\) and predicting the conditional score are the same object up to a known, deterministic, \(t\)-dependent rescaling — not an analogy, an algebraic identity.

**Theorem (denoising score matching; Vincent 2011) and complete proof.** Claim:
\[
\mathbb E_{x_0}\mathbb E_{x_t\mid x_0}\big\|s_\theta(x_t,t)-\nabla_{x_t}\log q_t(x_t\mid x_0)\big\|^2 = \mathbb E_{x_t\sim q_t}\big\|s_\theta(x_t,t)-\nabla_{x_t}\log q_t(x_t)\big\|^2 + C(t),
\]
where \(C(t)\) does not depend on \(\theta\); consequently the two objectives share the same minimizer in \(s_\theta\), and denoising score matching (a *tractable* conditional-score regression) recovers the true *marginal* score at the population optimum — even though the marginal score is generally intractable to write down directly (it requires the same integral that made §20.1's posterior hard).

**Proof.** Expand both squared norms; the \(\|s_\theta(x_t,t)\|^2\) terms are identical after marginalizing \(x_0\) out (both sides integrate \(s_\theta\) against the same marginal \(q_t(x_t)\) in the outer expectation). The two constant terms \(\mathbb E\|\nabla\log q_t(x_t\mid x_0)\|^2\) and \(\mathbb E\|\nabla\log q_t(x_t)\|^2\) are both \(\theta\)-independent, forming (part of) \(C(t)\). What must be checked is that the **cross terms** agree. Compute the left-hand cross term using the tower property (integrate \(x_0\) against \(q(x_0)\), then \(x_t\) against \(q_t(x_t\mid x_0)\), i.e. Fubini on the joint):
\[
\mathbb E_{x_0}\mathbb E_{x_t\mid x_0}\big[s_\theta(x_t,t)^\top\nabla_{x_t}\log q_t(x_t\mid x_0)\big] = \int\!\!\int s_\theta(x_t,t)^\top\,\nabla_{x_t}q_t(x_t\mid x_0)\;q(x_0)\,dx_0\,dx_t
\]
(using \(\nabla\log q_t(x_t|x_0) = \nabla q_t(x_t|x_0)/q_t(x_t|x_0)\), the \(q_t(x_t|x_0)\) in the denominator cancels the one from the change of integration order). Swap the order of integration (Fubini, licensed by the assumed integrability) and integrate over \(x_0\) first:
\[
= \int s_\theta(x_t,t)^\top \left(\int \nabla_{x_t}q_t(x_t\mid x_0)\,q(x_0)\,dx_0\right)dx_t = \int s_\theta(x_t,t)^\top\,\nabla_{x_t}\!\left(\int q_t(x_t\mid x_0)q(x_0)\,dx_0\right)dx_t
\]
(differentiation under the integral sign, again licensed by standard regularity) \(= \int s_\theta(x_t,t)^\top\nabla_{x_t}q_t(x_t)\,dx_t = \mathbb E_{x_t\sim q_t}\big[s_\theta(x_t,t)^\top\nabla_{x_t}\log q_t(x_t)\big]\) — exactly the right-hand side's cross term. `D9`, complete proof modulo the two standard interchange-of-integration steps flagged explicitly (Fubini and differentiation under the integral), both licensed by the Gaussian corruption kernel's smoothness and the compact/sub-Gaussian tails typically assumed of \(q(x_0)\) in practice.

**Neighbors.** This is a genuinely different route to the same predictive target as §22.3's variational bound: the ELBO route justifies \(\epsilon_\theta\)-regression as a bound on likelihood; the score-matching route justifies the *same* regression target as a consistent estimator of the marginal score, with no reference to a variational bound at all. That both derivations converge on "regress \(\epsilon\)" is the reason diffusion models can be described interchangeably in "denoising" and "score" language — but the two derivations rest on different assumption sets (Jensen + telescoping vs. Fubini + tower property) and neither implies the other.

### 22.5 Continuous-time SDE and the probability-flow ODE

**Construction.** Forward SDE \(dx = f(x,t)\,dt + g(t)\,dW_t\), with marginal density \(p_t\) satisfying the Fokker–Planck equation
\[
\partial_t p_t(x) = -\nabla\cdot\big(f(x,t)p_t(x)\big) + \tfrac12 g(t)^2\,\Delta p_t(x).
\]

**Derivation of the probability-flow ODE.** Use the identity \(\nabla p_t = p_t\nabla\log p_t\) to rewrite the diffusion term as a divergence:
\[
\tfrac12 g(t)^2\Delta p_t = \tfrac12g(t)^2\,\nabla\cdot(\nabla p_t) = \nabla\cdot\Big(\tfrac12g(t)^2\,p_t\,\nabla\log p_t\Big).
\]
Substituting back:
\[
\partial_t p_t = -\nabla\cdot\Big[\Big(f(x,t)-\tfrac12g(t)^2\nabla\log p_t(x)\Big)p_t(x)\Big] =: -\nabla\cdot(\hat f(x,t)\,p_t(x)).
\]
This is exactly the continuity equation for the deterministic ODE \(\dot x = \hat f(x,t)\) — a continuity equation \(\partial_t p_t+\nabla\cdot(v_tp_t)=0\) is precisely the statement that \(v_t\) is a velocity field whose flow pushes forward \(p_0\) to \(p_t\) for every \(t\) (this equivalence is itself standard in the theory of the continuity equation / is the infinitesimal form of "\((\Phi_t)_\#p_0=p_t\)" for the flow map \(\Phi_t\) of \(v_t\)). Hence the deterministic ODE
\[
\frac{dx}{dt} = f(x,t) - \tfrac12g(t)^2\,\nabla_x\log p_t(x)
\]
has **exactly the same time-marginals** \(p_t\) as the stochastic SDE. `D9` — this derivation uses only the Fokker–Planck equation (itself a `D7`/standard-cited fact about Itô diffusions, not re-derived here from the SDE's generator) and the log-derivative identity; given Fokker–Planck, the rest is elementary vector calculus.

**The reverse-time SDE (Anderson 1982).** Claim: the time-reversed process also satisfies an SDE with the score appearing at twice the ODE's coefficient,
\[
dx = \big[f(x,t)-g(t)^2\nabla_x\log p_t(x)\big]\,dt + g(t)\,d\bar W_t,
\]
run backward from \(t=T\) to \(t=0\), reproduces the same marginals \(p_t\). `D7` — this is a strictly stronger statement than the ODE result above (it must additionally account for how a diffusion's *transition kernel*, not just its marginal density, behaves under time reversal, which needs Girsanov-type arguments beyond the Fokker–Planck bookkeeping used for the ODE). It is stated here as an established theorem of SDE theory (Anderson 1982; Haussmann–Pardoux 1986 for the rigorous regularity conditions) rather than re-derived from scratch; the *consistency check* — that the reverse SDE's own Fokker–Planck equation, read in reversed time, matches \(-\partial_tp_t\) — is a necessary condition and is straightforward to verify by the same divergence manipulation above, but is not sufficient on its own to establish that the *finite-dimensional path law* (not just each marginal) is correctly reversed; that stronger claim is what Anderson's theorem supplies.

**Boundary.** Both results require enough regularity for \(\nabla\log p_t\) to exist and be well-behaved (in particular \(p_t>0\) on its support, with enough smoothness for the Fokker–Planck equation itself to hold classically) — score-based generation's known instability near \(t\to0\) (where \(p_t\) can develop sharp/singular structure as it approaches the data distribution) is exactly a breakdown of this regularity assumption, not a separate empirical nuisance.

**Executable consequence.** Numerically integrate the probability-flow ODE and the reverse SDE from the same terminal noise sample using the true (closed-form, on a Gaussian-mixture toy \(p_0\)) score function, and confirm both produce samples empirically distributed according to \(p_0\) (e.g. by a two-sample test against ground truth), while the ODE trajectories are visibly smoother (deterministic, no injected noise) than the SDE's.

---

### 22.6 Flow matching — the marginalization theorem, proved

**Type.** Regression objective for a deterministic transport ODE \(dx/dt=v_\theta(x,t)\); the obstruction it resolves is that the *marginal* target velocity field \(u_t\) generating a prescribed probability path \(p_t\) (with \(p_0\) a simple base and \(p_1\approx\) data) is generally as intractable to write down as any other object requiring a marginalization over a hidden variable — here the hidden variable is which data point \(x_1\) (and, in the joint-coupling formulation below, which base point \(x_0\)) a given \(x\) is "in transit toward." Flow matching's contribution is a marginalization trick, structurally identical to the tower-property computation of §22.4, that converts this intractable target into a tractable regression problem.

**Construction.** A probability path \(p_t(x\mid x_1)\) with \(p_0(\cdot\mid x_1)\) a fixed simple base and \(p_1(\cdot\mid x_1)=\delta_{x_1}\) in the limit, is said to be *generated by* a conditional vector field \(u_t(x\mid x_1)\) if the pair satisfies the continuity equation \(\partial_tp_t(x\mid x_1)+\nabla\cdot(u_t(x\mid x_1)p_t(x\mid x_1))=0\) — exactly the object identified in §22.5 as the infinitesimal statement that the flow of \(u_t(\cdot\mid x_1)\) pushes \(p_0(\cdot\mid x_1)\) to \(p_t(\cdot\mid x_1)\). Define the marginal path \(p_t(x):=\int p_t(x\mid x_1)\,q(x_1)\,dx_1\) and the marginal field
\[
u_t(x) := \int u_t(x\mid x_1)\,\frac{p_t(x\mid x_1)q(x_1)}{p_t(x)}\,dx_1 = \mathbb E_{x_1\mid x_t=x}\big[u_t(x\mid x_1)\big],
\]
i.e. the posterior mean of the conditional velocity given that the transported point currently sits at \(x\).

**Theorem 1 (marginalization).** \(u_t\) generates \(p_t\). **Proof.** Integrate the conditional continuity equation against \(q(x_1)\,dx_1\):
\[
\partial_tp_t(x) = \int\partial_tp_t(x\mid x_1)q(x_1)\,dx_1 = -\int\nabla\cdot\big(u_t(x\mid x_1)p_t(x\mid x_1)\big)q(x_1)\,dx_1 = -\nabla\cdot\!\int u_t(x\mid x_1)p_t(x\mid x_1)q(x_1)\,dx_1,
\]
(divergence and integral over \(x_1\) commute by Fubini) and the remaining integral is exactly \(u_t(x)p_t(x)\) by definition, giving \(\partial_tp_t(x)=-\nabla\cdot(u_t(x)p_t(x))\), the marginal continuity equation. `D9`.

**Theorem 2 (gradient equivalence; Lipman et al. 2022).** Define \(\mathcal L_\mathrm{FM}(\theta)=\mathbb E_{t,x\sim p_t}\|v_\theta(x,t)-u_t(x)\|^2\) (intractable: needs the marginal field) and \(\mathcal L_\mathrm{CFM}(\theta)=\mathbb E_{t,x_1\sim q,\,x\sim p_t(\cdot\mid x_1)}\|v_\theta(x,t)-u_t(x\mid x_1)\|^2\) (tractable: needs only the conditional field, which is chosen to be simple by construction). Claim: \(\nabla_\theta\mathcal L_\mathrm{FM}=\nabla_\theta\mathcal L_\mathrm{CFM}\), so minimizing the tractable objective minimizes the intractable one. **Proof.** Expand both squares into three terms each. *Term 1* (\(\|v_\theta\|^2\)): under \(\mathcal L_\mathrm{CFM}\), marginalizing \(x_1\sim q\) then \(x\sim p_t(\cdot\mid x_1)\) samples \(x\sim p_t\) exactly (by definition of \(p_t\) as the marginal), so the two \(\|v_\theta(x,t)\|^2\) terms are identical distributions, hence identical in expectation. *Term 2* (cross term): the same tower-property computation as §22.4's proof, verbatim — expand \(\mathbb E_{t,x_1,x\sim p_t(\cdot|x_1)}[v_\theta(x,t)^\top u_t(x\mid x_1)]\) as a double integral, swap order, and the inner integral over \(x_1\) collapses to \(u_t(x)p_t(x)\) by the definition of the marginal field above — reproducing \(\mathcal L_\mathrm{FM}\)'s cross term exactly. *Term 3* (\(\|u_t(x\mid x_1)\|^2\) vs. \(\|u_t(x)\|^2\)): **neither term depends on \(\theta\)**, so regardless of their (generally unequal) values, they contribute nothing to \(\nabla_\theta\). Hence \(\mathcal L_\mathrm{FM}\) and \(\mathcal L_\mathrm{CFM}\) differ only by a \(\theta\)-independent constant plus identical \(\theta\)-dependent terms; their gradients coincide. `D9`, given the same Fubini/differentiation-under-the-integral regularity as §22.4. **Bonus geometric fact** (not in the source, follows immediately): by the law of total variance, \(\mathbb E_{t,x_1,x\sim p_t(\cdot|x_1)}\|u_t(x\mid x_1)\|^2 - \mathbb E_{t,x\sim p_t}\|u_t(x)\|^2 = \mathbb E_{t,x}\big[\operatorname{Var}_{x_1\mid x_t=x}(u_t(x\mid x_1))\big]\ge0\) — the CFM loss floor sits strictly above the FM loss floor exactly when there is genuine posterior uncertainty about which \(x_1\) a point at \(x\) is heading toward, i.e. whenever conditional paths cross.

**Construction (Gaussian/straight-line conditional path).** Jointly condition on a pair \((x_0,x_1)\) sampled from some coupling \(\pi(x_0,x_1)\) with marginals \(p_0,q\), and choose the deterministic linear interpolant
\[
x_t = (1-t)x_0+tx_1 \quad\Longrightarrow\quad u_t(x\mid x_0,x_1) = x_1-x_0 \ \ (\text{constant along the path in }t).
\]
This is the special case of the construction above with the "conditioning variable" taken to be the pair \((x_0,x_1)\) rather than \(x_1\) alone; Theorems 1–2 go through unchanged with the outer expectation additionally over \(x_0\).

### 22.7 The optimal-transport connection — exact where the coupling is OT-optimal, not otherwise

**Type.** This is the section the learner's OT background is for. The claim "flow matching learns the straight-line optimal-transport interpolation" is **true only for a specific choice of \(\pi\)**, and this must be stated precisely rather than asserted.

**Dynamic OT (Benamou–Brenier).** For \(p_0,p_1\) with finite second moments, the squared Wasserstein-2 distance has the dynamic formulation
\[
W_2^2(p_0,p_1) = \min_{(p_t,v_t)}\ \int_0^1\!\!\int \|v_t(x)\|^2\,p_t(x)\,dx\,dt \quad\text{s.t.}\quad \partial_tp_t+\nabla\cdot(v_tp_t)=0,\ \ p_t|_{t=0,1}=p_0,p_1.
\]
`D8` — cited standard theorem of OT theory (Benamou–Brenier 1999), not re-derived here. Its minimizer is the **McCann displacement interpolation**: under Brenier's theorem (existence of an optimal transport map \(T=\nabla\varphi\) for a convex potential \(\varphi\), for the quadratic cost, whenever \(p_0\) is absolutely continuous), the optimal path is
\[
x_t = (1-t)x_0 + t\,T(x_0),\qquad p_t = \big((1-t)\mathrm{id}+t\,T\big)_\#p_0,
\]
with constant-in-time velocity \(v_t(x)=T(x_0)-x_0\) along each individual trajectory — literally the straight-line construction of §22.6, but with the pairing \((x_0,x_1{=}T(x_0))\) **not arbitrary**: it is exactly the OT coupling \(\pi^\star=(\mathrm{id},T)_\#p_0\), which is deterministic (each \(x_0\) is matched to exactly one \(x_1\), with zero "spread") and minimizes \(\int\|x_1-x_0\|^2\,d\pi\) over all couplings of \((p_0,p_1)\).

**Case A — \(\pi\) is the OT coupling.** Then the posterior \(x_1\mid x_t=x\) is a point mass (the OT map is deterministic and, under Brenier's theorem, injective a.e.), so the conditional expectation defining \(u_t(x)\) in §22.6 collapses to a single value with zero variance: \(u_t(x)=T(x_0)-x_0\) exactly, no averaging over crossing trajectories. In this case the marginal path \(p_t\) produced by flow matching **is exactly** the \(W_2\)-geodesic / McCann interpolation, and \(u_t\) **is exactly** the Benamou–Brenier-optimal velocity field. `D8`, contingent on the coupling being the true OT coupling (which itself requires solving an OT problem to construct — Rectified Flow's iterative "reflow" procedure, and OT-CFM's minibatch-OT coupling, are two different practical approximations to obtaining this coupling, both `E`/approximate, not exact solutions to Monge–Kantorovich at scale).

**Case B — \(\pi\) is the independent product coupling \(p_0\times q\)** (the default, and the setting the original conditional-flow-matching construction typically uses in practice for tractable sampling). Then multiple \(x_0\) values can map through the same intermediate point \(x_t=x\) toward *different* \(x_1\)'s — paths cross — and \(u_t(x)=\mathbb E_{x_1\mid x_t=x}[x_1-x_0]\) is a genuine average over these crossing straight lines. **This average is generally *not* the OT velocity field**, and the resulting marginal path, while it does interpolate correctly between \(p_0\) and \(p_1\) at the endpoints \(t=0,1\), is generally **not** the constant-speed \(W_2\)-geodesic: individual conditional paths are straight, but the marginal field's own integral curves need not be, because the conditional expectation of many straight lines passing near the same point is not itself a straight line. `D8` given Theorem 1–2's proof structure above (the crossing/averaging phenomenon follows directly from the posterior-mean definition of \(u_t\)) — this is the precise sense in which the informal slogan "flow matching = OT" over-claims: it is exactly true under the OT coupling and only approximately/heuristically true (and can be substantially wrong, e.g. producing curved, higher-transport-cost integral curves) under the independent coupling.

**Boundary/executable consequence of the distinction.** The practical stakes are not merely aesthetic: curved marginal integral curves need more ODE solver steps (function evaluations) to integrate accurately at sampling time than straight ones, which is the entire stated motivation of Rectified Flow's reflow procedure — it is explicitly a numerical-cost fix for Case B's curvature, executable-verifiable by counting the NFE (number of function evaluations) needed to hit a fixed sample-quality threshold before vs. after one reflow pass on a toy 2-D transport problem where the true OT map is known in closed form (e.g. two isotropic Gaussians, where the OT map is a known affine function): confirm the reflowed field's integral curves are measurably straighter (lower average curvature along trajectories) and require fewer NFE for the same accuracy than the first pass under the independent coupling.

### 22.8 Chapter-level executable consequences and oral prompts

- Implement DDPM forward sampling (§22.1), the exact reverse posterior mean/variance (§22.2), and \(L_\mathrm{simple}\) (§22.3); verify by direct computation that \(L_{t-1}\) with unit weighting reduces algebraically to \(L_\mathrm{simple}\)'s per-\(t\) term up to the derived SNR-dependent prefactor.
- Implement denoising score matching (§22.4) on a 2-D Gaussian-mixture toy \(p_0\) where the true marginal score is known in closed form; confirm the learned \(s_\theta\) converges to the true marginal score even though training only ever regresses against *conditional* scores.
- Implement both the probability-flow ODE and reverse SDE samplers (§22.5) from a single trained score network and compare sample diversity/determinism.
- Implement independent-coupling CFM and OT-coupling (minibatch-OT) CFM on the same 2-Gaussians toy problem (§22.7); measure integral-curve curvature and NFE-to-threshold for both.
- Oral: "Derive the diffusion ELBO's telescoping step and state exactly which factor cancels and why." "State precisely the assumption under which flow matching's straight-line conditional path *is* the Wasserstein-2 geodesic, and what goes wrong when that assumption fails." "Prove the denoising-score-matching identity's cross-term equality without looking at the derivation."

---

## 23. Contrastive learning and InfoNCE

### 23.1 The classification view

**Construction.** Query \(x\), one positive \(y_1\sim p(y\mid x)\), \(K-1\) negatives \(y_{2:K}\stackrel{\mathrm{iid}}\sim p(y)\), similarity \(s_\theta(x,y)\). Treat "which index is the positive" as a \(K\)-way categorical label:
\[
P(1\text{ is positive}\mid x,y_{1:K}) = \frac{e^{s(x,y_1)/\tau}}{\sum_{j=1}^Ke^{s(x,y_j)/\tau}},\qquad \mathcal L_\mathrm{InfoNCE} = -\log\,P(1\text{ is positive}\mid x,y_{1:K}).
\]
`D9` given this is definitionally a softmax classifier trained by categorical NLL — the identification of InfoNCE with cross-entropy over a \(K\)-way classification is not an analogy, it is the same object under a relabeling.

### 23.2 The density-ratio optimum — direct Bayes derivation

**Type.** Bayes-optimal classifier for the "which index is positive" task, derived exactly (this replaces the source's unstated assertion with a full proof). **Derivation.** By construction, \(y_1\sim p(y\mid x)\) and \(y_2,\dots,y_K\stackrel{\mathrm{iid}}\sim p(y)\), all independent given \(x\). By Bayes' rule, the posterior probability that index \(k\) is the positive, given the full observed tuple \((x,y_{1:K})\), is the likelihood of that assignment normalized over the \(K\) possible assignments:
\[
P(\mathrm{pos}=k\mid x,y_{1:K}) = \frac{p(y_k\mid x)\prod_{i\ne k}p(y_i)}{\sum_{k'=1}^K p(y_{k'}\mid x)\prod_{i\ne k'}p(y_i)}.
\]
Divide numerator and denominator by \(\prod_{i=1}^Kp(y_i)\) (all terms strictly positive under mild support assumptions):
\[
P(\mathrm{pos}=k\mid x,y_{1:K}) = \frac{p(y_k\mid x)/p(y_k)}{\sum_{k'}p(y_{k'}\mid x)/p(y_{k'})}.
\]
This is **exactly** the InfoNCE softmax of §23.1 with score \(s^\star(x,y)=\log\dfrac{p(y\mid x)}{p(y)}+c(x)\) (the additive \(x\)-only constant \(c(x)\) cancels in the softmax, so it is unidentified — the model only ever needs the ratio, never an absolute scale). `D9`, a direct Bayes-rule computation, no variational or asymptotic argument required. **Interpretation.** The Bayes-optimal contrastive score is a pointwise mutual-information-shaped density ratio; a perfectly-trained contrastive encoder's similarity function is, at the population optimum, literally estimating \(\log[p(y\mid x)/p(y)]\), not merely "something correlated with it."

### 23.3 The mutual-information bound

**Statement.** Under the same sampling protocol, \(I(X;Y)\ge\log K-\mathcal L_\mathrm{InfoNCE}\) at the population optimum. **Derivation, structural step.** With \(f(x,y_k):=p(y_k\mid x)/p(y_k)\) (the optimal score from §23.2, exponentiated), \(-\mathcal L_\mathrm{InfoNCE}^\star = \mathbb E\big[\log f(x,y_1) - \log\sum_kf(x,y_k)\big]\), and the first term is \(I(X;Y)\) exactly, by definition of mutual information as \(\mathbb E_{p(x,y)}[\log(p(y|x)/p(y))]\) with \(y_1\sim p(\cdot\mid x)\). What remains is to bound \(\mathbb E\big[\log\sum_kf(x,y_k)\big]\) from above. Since \(\mathbb E_{y_k\sim p(y_k)}[f(x,y_k)] = \int p(y_k\mid x)\,dy_k = 1\) for each negative \(k\ge2\) (the density ratio, integrated against its own denominator's measure, integrates the numerator density to unity), the expected sum over the \(K-1\) negatives is \(K-1\); Jensen's inequality applied to the concave \(\log\) then gives, conditionally on \((x,y_1)\),
\[
\mathbb E_{y_{2:K}}\Big[\log\Big(f(x,y_1)+\textstyle\sum_{k\ge2}f(x,y_k)\Big)\Big] \le \log\big(f(x,y_1)+K-1\big).
\]
`D8` for this Jensen step, complete and self-contained. The remaining step — tightening \(\mathbb E[\log(f(x,y_1)+K-1)]\) into the clean closed form \(\log K\) that appears in the final published bound — uses one further standard bounding argument (van den Oord, Li & Vinyals 2018, §2.3; formalized in Poole et al. 2019, Thm. 1) that is not re-derived digit-by-digit here; it is cited as established, `D7`. **Boundary.** The bound's tightness and even its practical relevance depend on the negative-sampling and batch-construction protocol: enlarging \(K\) (larger batches / more negatives) is not unconditionally beneficial — it changes the finite-\(K\) estimator's own bias/variance and raises the risk of false negatives (semantically similar items sampled as negatives), so "bigger batch is always a tighter, more useful MI estimate" is `E`/task-and-data-dependent, not a corollary of the bound.

### 23.4 Collapse, stop-gradient, and non-contrastive methods — BYOL and DINO are *not* instances of §23.1–23.3

**Flagged explicitly per the source's own caution, sharpened.** BYOL and DINO are commonly grouped with contrastive learning in casual usage, but they are a structurally different object and should not be read as InfoNCE with the negatives silently dropped:

- **BYOL** uses an online network and a target network whose weights are an exponential moving average (EMA) of the online weights, plus an extra predictor head only on the online branch, and trains by regressing the online branch's prediction toward the **stop-gradient**ed target branch's projection. There is no negative sample anywhere in the loss and no softmax denominator — the objective is a plain regression loss to a slowly-moving, gradient-blocked target, i.e. a form of self-distillation, not a density-ratio classification of the kind derived in §23.2.
- **DINO** similarly uses an EMA teacher and a student, trained by cross-entropy between sharpened/centered teacher output distributions and student output distributions over a set of augmented views — again with stop-gradient on the teacher branch and no negative examples.
- Both rely on **architectural/optimization asymmetry** (stop-gradient, EMA teacher, predictor head, output centering/sharpening) to avoid the trivial collapsed solution (constant representation, zero loss) that a naive symmetric regression objective without negatives would fall into.

**Boundary — honest gap, not filled in.** *Why* these specific asymmetric recipes avoid collapse while a naive symmetric version does not is a genuinely open, empirically-driven question mixing dynamical-systems arguments about EMA-induced fixed-point instability of the collapsed solution with architecture-specific findings; it is **not** derivable from "there are no negatives, therefore it collapses" (false — these methods empirically do not collapse) nor from "stop-gradient alone prevents collapse" (also not established as sufficient in general). Any claim of a clean theorem here is `[SPECULATIVE]`/`D3` at best; treat this as `E` pending the cited literature's own ongoing analysis, not as settled theory on par with §23.2's Bayes derivation.

**Executable consequence.** Train a symmetric (no stop-gradient, no EMA, no predictor asymmetry) self-supervised regression objective on paired augmentations and confirm it collapses to a constant representation within a small number of epochs; then add back stop-gradient + EMA teacher only, holding everything else fixed, and confirm collapse no longer occurs — isolating which architectural piece is load-bearing on your own setup rather than trusting the published claim by citation alone.

---

## 24. RoPE, relative position, and long context

### 24.1 The two-dimensional rotation and its relative-position property

**Type.** Positional encoding mechanism, applied multiplicatively to query/key pairs rather than additively to token embeddings (the obstruction it targets: additive absolute-position embeddings do not make attention scores a function of relative position alone, which is the inductive bias RoPE is designed to inject exactly).

**Construction.** For frequency \(\omega\) and position \(m\), rotation matrix
\[
R_m = \begin{bmatrix}\cos(m\omega) & -\sin(m\omega)\\ \sin(m\omega) & \cos(m\omega)\end{bmatrix},
\]
applied to each 2-D subspace pair of the query/key vectors.

**Derivation.** \(R_m\) is a rotation, so \(R_m^\top=R_{-m}\), and rotations compose by adding angles: \(R_m^\top R_n = R_{-m}R_n = R_{n-m}\). `D9`, direct from the matrix product of two rotation matrices (angle-addition formulas for sine/cosine). Consequently, for rotated query \(R_mq\) and rotated key \(R_nk\):
\[
(R_mq)^\top(R_nk) = q^\top R_m^\top R_n k = q^\top R_{n-m}\,k.
\]
`D9`. The attention logit's dependence on absolute positions \(m,n\) collapses to a dependence on the relative offset \(n-m\) alone — this is an exact algebraic property of the construction, not an approximate or empirical regularity.

### 24.2 Multi-frequency allocation

Hidden dimensions are split into multiple 2-D pairs, each assigned a different \(\omega_i\) (geometrically spaced across pairs, `R` — a specific convention, not derived). High-frequency pairs discriminate short relative offsets; low-frequency pairs vary slowly and carry long-range positional information — the same multi-scale-basis logic as a Fourier feature bank, here applied to a rotation angle rather than to an additive feature.

### 24.3 The extrapolation obstruction

**Boundary.** Beyond the training context length, the rotation phase for large \(n-m\) enters a regime the frequency allocation was never exposed to during training, and the learned content–position interaction (the model's actual usage of \(R_{n-m}\), not just its mathematical existence) can mismatch. `D6`: relative-position *algebra* holding exactly (§24.1) does not, by itself, imply extrapolation robustness — the exact identity says only that the score is a function of \(n-m\); it says nothing about whether that function, as learned, behaves reasonably outside the training range of \(n-m\). Position interpolation, NTK-aware scaling, and YaRN are distinct empirical frequency-rescaling recipes for mitigating this; their relative effectiveness is `E`, model/data/scale-dependent, and none of them follows from RoPE's relative-position property as a corollary — a common overclaim worth flagging explicitly.

### 24.4 Ring attention and online softmax

**Type.** A distributed execution scheme, not a change to the attention objective — ring attention computes exactly the same softmax-attention function as single-device attention; what changes is how the computation is sharded and accumulated (`D9` claim: exactness of the result is a design invariant, not an approximation).

**Construction.** Sequence sharded across devices; query blocks and key/value blocks circulate through a ring topology, with softmax normalization maintained online as new blocks arrive.

**Derivation (online softmax merge).** Maintaining numerically stable softmax incrementally requires tracking a running max \(m\) and running denominator \(l\). On merging in a new block of logits \(s\):
\[
m' = \max(m,\max s),\qquad l' = e^{m-m'}l + \sum_j e^{s_j-m'}.
\]
`D9` — this is exact rescaling of the log-sum-exp accumulator under a change of the subtracted max, the same identity underlying any streaming/blockwise softmax (also the numerical core of FlashAttention's blockwise computation, applied here across a distributed ring rather than across on-chip tiles). The weighted value accumulator is rescaled by the same factor \(e^{m-m'}\) at each merge step to remain consistent with the updated normalizer.

**Executable consequence.** Implement the online-softmax merge on a toy sequence split into blocks, verify the incrementally-accumulated output exactly matches a direct (non-blockwise) softmax-attention computation on the full sequence to floating-point tolerance; separately confirm RoPE's relative-position identity numerically by checking that \((R_mq)^\top(R_nk)\) depends only on \(n-m\) across many \((m,n)\) pairs sharing the same offset.

---

## 25. Mixture-of-Experts

### 25.1 Sparse conditional computation

**Type.** Conditional-computation architecture; the obstruction is decoupling total parameter count from per-token compute cost, which a dense feedforward block cannot do (every parameter is touched by every token).

**Construction.** Router logits \(g(x)\in\mathbb R^N\) over \(N\) experts for token representation \(x\); select the top-\(k\) experts \(S(x)\); output
\[
y = \sum_{i\in S(x)} p_i(x)\,E_i(x),
\]
with \(p_i\) a normalized weight over the selected subset (typically softmax over \(g(x)\) restricted to \(S(x)\)). `D9` as a definition. **Executable consequence of the design.** Parameter count scales with \(N\) (total experts) while per-token FLOPs scale with \(k\) (active experts) — a genuine decoupling, verifiable by simply counting: total parameters \(\propto N\cdot|\theta_\mathrm{expert}|\), active parameters per forward pass \(\propto k\cdot|\theta_\mathrm{expert}|\), independent of \(N\) once \(k\) is fixed.

### 25.2 The load-imbalance obstruction

**Boundary/failure signature.** If the router concentrates traffic on a small subset of experts: capacity overflow (fixed per-expert token buffers exceeded), dropped or rerouted tokens (a token that should have gone to an overflowing expert is silently redirected or discarded, degrading exactly that token's representation with no explicit signal that this happened — a classic silent-bug shape worth building a specific test for), all-to-all communication hotspots (some devices receive far more traffic than others, stalling the collective), and expert-specialization collapse (a small number of experts absorb nearly all traffic while others are starved of gradient signal and stay near-random). A common auxiliary load-balancing loss has the form
\[
L_\mathrm{aux} = N\sum_{i=1}^N f_i\,p_i,
\]
where \(f_i\) is the empirical fraction of tokens routed to expert \(i\) and \(p_i\) the average router probability mass on expert \(i\) — `R`, the precise definition varies by implementation (which probabilities are averaged over which batch, whether \(f_i\) is a hard count or a soft proxy). **Its purpose is regulatory, not likelihood-optimizing**: minimizing \(L_\mathrm{aux}\) alone does not improve language-modeling likelihood and can be in tension with it (the likelihood-optimal routing for a given batch may be imbalanced); it is added to the training objective specifically to keep routing statistics well-behaved, and its weight is a hyperparameter trading off language-modeling quality against routing stability — `E`, tuned empirically per model/scale.

### 25.3 Expert parallelism and the bandwidth bottleneck

**Construction.** Experts distributed across devices; after routing, an all-to-all communication step sends each token's representation to its assigned expert's device, computation happens locally, then a second all-to-all returns results to the originating device. **Boundary.** This shifts the system's bottleneck: a dense model's cost is dominated by FLOPs; an MoE's cost, once experts are sharded, can be dominated instead by all-to-all network bandwidth and by the variance in per-device load (a device serving an overloaded expert becomes the critical-path straggler even if aggregate FLOPs are balanced). Profiling an MoE system therefore must measure both FLOP utilization *and* communication time/load variance separately — a FLOP-only profile can look healthy while the wall-clock bottleneck is entirely in the all-to-all.

---

## 26. Scaling laws and compute allocation

### 26.1 The empirical power law and optimal allocation

**Type.** `E` throughout — a fitted empirical regularity, not a theorem of statistical learning theory; flagged explicitly because it is easy to mistake the clean closed-form algebra below for a derived law rather than a curve-fit whose functional form was chosen by the fitting authors.

**Construction.** The common empirical form:
\[
L(N,D) = L_\infty + AN^{-\alpha} + BD^{-\beta},
\]
\(N\) = parameter count, \(D\) = training tokens, \(L_\infty,A,B,\alpha,\beta\) fitted constants.

**Derivation of the optimal allocation.** Given a compute proxy \(C\propto ND\) (`R`, an accounting convention — this specific proportionality already discards constant factors that differ by architecture and hardware), fix \(C\) and substitute \(D=C/(kN)\) for the implied proportionality constant \(k\):
\[
L(N) = L_\infty + AN^{-\alpha} + B'C^{-\beta}N^{\beta}.
\]
Differentiate with respect to \(N\) and set to zero:
\[
-\alpha AN^{-\alpha-1} + \beta B'C^{-\beta}N^{\beta-1} = 0 \ \Longrightarrow\ N^{\alpha+\beta}\propto C^{\beta} \ \Longrightarrow\ N_\mathrm{opt}\propto C^{\beta/(\alpha+\beta)},\quad D_\mathrm{opt}\propto C^{\alpha/(\alpha+\beta)}.
\]
`D9` **conditional on** the fitted form \(L(N,D)\) and the compute proxy \(C\propto ND\) — the calculus step itself is exact optimization of a stated smooth function under a smooth constraint (equivalently a one-line Lagrange-multiplier argument on \(C=kND\)); what is *not* a theorem is the premise, i.e. that real training loss actually follows this particular additive power-law form with proxy-independent \(\alpha,\beta\).

**Kaplan vs. Chinchilla — flagged.** Kaplan et al. (2020) fit exponents implying model size should grow faster than data with compute (roughly \(N_\mathrm{opt}\propto C^{0.73}\)); Hoffmann et al. (2022, "Chinchilla") refit under a more careful protocol and found closer to equal scaling, \(N_\mathrm{opt}\propto D_\mathrm{opt}\propto C^{0.5}\). `E`/`R`: the two studies disagree on the *exponents themselves*, and Chinchilla's own analysis attributes much of the discrepancy to methodological choices in Kaplan et al.'s fits (in particular learning-rate schedule and warmup artifacts confounding the small-scale fits used to extrapolate). This is a live example of P5's "before believing a number" discipline elsewhere in this atlas's design contract: two independently-fit exponents for the *same* nominal functional form disagreeing by this much is exactly the signature of the fitting protocol itself, not just the underlying phenomenon, mattering — never cite a scaling exponent without the fitting protocol attached.

### 26.2 Emergence as a possible metric artifact

**Derivation.** If a latent, smoothly-scale-increasing capability \(u(s)\) is measured through a thresholded metric \(M(s)=\mathbf 1[u(s)>\tau]\), the observed curve necessarily jumps at the scale where \(u(s)\) crosses \(\tau\), regardless of how smooth \(u\) itself is. `D9` — this is a tautological property of the indicator function's discontinuity, not an empirical claim. **Boundary — what this does and does not establish.** It establishes that a visible jump in a benchmark curve is *not by itself* sufficient evidence of an underlying discontinuity in model capability; it does **not** establish that every observed emergent-behavior curve *is* such an artifact — that is a claim about the specific metric and specific capability in question and must be checked case by case (`E`), typically by re-plotting with a smoother/continuous proxy metric (e.g. per-token log-likelihood on the task rather than exact-match accuracy) and checking whether the jump persists.

### 26.3 \(\mu\)P's ontological placement

**Type.** A parameterization (a choice of how weights, learning rates, and initializations scale with width), not a training trick layered on top of a fixed architecture. **Construction/claim.** \(\mu\)P chooses width-dependent scalings for each *distinct class* of parameter tensor (embeddings, hidden weights, output/readout weights each scale differently) such that, in the infinite-width limit, activations, gradients, and per-step updates converge to non-degenerate limits simultaneously — the practical payoff being that hyperparameters (notably learning rate) tuned at small width transfer to large width without retuning. `D6`/`E`: the width-dependent-limit claim is the theoretical content (an infinite-width limit theorem for a specific parameterization), but "does hyperparameter transfer actually work well for *this* architecture" is empirical and must be verified per architecture family — the common shorthand "just divide the learning rate by width" collapses several *different* per-tensor-class scaling rules (§ per design doc, "not a single rule") into one and is a boundary violation if applied uniformly to every parameter group, since embeddings, hidden weights, and readout weights are prescribed *different* scaling exponents under \(\mu\)P, not a shared one.

**Executable consequence.** Sweep learning rate at two widths under standard parameterization and under \(\mu\)P on the same small transformer; confirm the \(\mu\)P sweep's optimal learning rate is markedly more stable across the two widths than the standard-parameterization sweep's.

---

## 27. Quantization and speculative decoding

### 27.1 Uniform affine quantization — the error bound, derived

**Construction.** Map real \(x\) to integer \(q=\operatorname{clip}(\operatorname{round}(x/s)+z,\,q_\min,q_\max)\); dequantize \(\widehat x = s(q-z)\); scale \(s\) and zero-point \(z\) chosen from the value range to be represented.

**Derivation of the error bound.** In the unsaturated regime (no clipping), \(q-z=\operatorname{round}(x/s)\), and rounding to the nearest integer incurs error at most \(\tfrac12\) in that integer unit by definition of rounding: \(|\operatorname{round}(x/s)-x/s|\le\tfrac12\). Multiplying through by \(s\): \(|\widehat x - x| = s\,|\operatorname{round}(x/s)-x/s| \le s/2\). `D9`, exact given no saturation — this is a direct consequence of the definition of nearest-integer rounding, not an approximation. **Boundary.** The bound is voided by two distinct failure modes that must not be conflated: *outliers* force a larger \(s\) (to keep the full range representable without clipping), which inflates the \(s/2\) bound for *every* value, including the typical, non-outlier ones — this is why a handful of extreme activations can degrade quantization quality globally; *clipping* (when \(s\) is instead kept small and outliers are clamped) bounds ordinary-value error but introduces unbounded error exactly on the clipped outliers themselves. Per-channel quantization (a separate \(s,z\) per output/input channel rather than one global pair) mitigates the first failure mode specifically by localizing the range-inflation cost to the channels that actually contain outliers, leaving other channels' effective precision untouched — `D7`, a direct consequence of the bound's channel-wise version, well supported empirically.

### 27.2 PTQ vs. QAT — ontological distinction, not a spectrum

**Type.** Post-training quantization (PTQ) chooses scales/rounding after training is complete, with the trained weights held fixed — it is a *calibration* problem (choosing \(s,z\)), not an optimization of the underlying weights. Quantization-aware training (QAT) simulates the quantization error *during* training (typically via a straight-through gradient estimator through the non-differentiable round operation), letting the weights themselves move to compensate — a genuinely different optimization problem with a different (and larger) parameter space being fit. Weight-only quantization compresses only weights, leaving activations in full precision; activation quantization must additionally handle dynamic, input-dependent ranges rather than the fixed range calibratable once for weights. `R`: "int4 is nearly lossless" is a specific empirical finding tied to a specific model family, task suite, and quantization recipe — stating it without that triple attached is exactly the kind of unqualified empirical claim the design contract's `E` tagging exists to prevent.

### 27.3 Speculative decoding — complete proof of distributional correctness

**Type.** Exact-sampling acceleration scheme; the obstruction is that autoregressive decoding from a large target model \(p\) is serial (one forward pass per token), while verifying several proposed tokens in parallel costs roughly the same wall-clock as generating one, *if* the proposals can be validated cheaply and correctly.

**Construction.** A cheap draft model proposes \(x\sim q\); accept with probability \(\min(1,p(x)/q(x))\); if rejected, resample from the residual distribution \(r(x)\propto[p(x)-q(x)]_+\).

**Theorem.** The resulting sample \(y\) (accepted \(x\), or resampled from \(r\) on rejection) is distributed exactly as \(p\) — not approximately, exactly, for any draft \(q\) with the same support.

**Proof.** \(P(\text{accept},y=x) = q(x)\min(1,p(x)/q(x)) = \min(p(x),q(x))\). Summing over \(x\): \(P(\text{accept})=\sum_x\min(p(x),q(x))\), so \(P(\text{reject}) = 1-\sum_x\min(p(x),q(x)) = \sum_x\big[q(x)-\min(p(x),q(x))\big] = \sum_x[q(x)-p(x)]_+\) (when \(q(x)>p(x)\) the summand is \(q(x)-p(x)\); when \(q(x)\le p(x)\) it is \(0\)). Note the identity \(\sum_x[q(x)-p(x)]_+=\sum_x[p(x)-q(x)]_+\), since both equal \(\tfrac12\sum_x|p(x)-q(x)| = 1-\sum_x\min(p(x),q(x))\) using \(\sum_xp(x)=\sum_xq(x)=1\); call this common value \(Z=P(\text{reject})\), the total-variation distance between \(p\) and \(q\). Then, using the *normalized* residual \(r(x)=[p(x)-q(x)]_+/Z\):
\[
P(y=x) = P(\text{accept},y=x) + P(\text{reject})\cdot r(x) = \min(p(x),q(x)) + Z\cdot\frac{[p(x)-q(x)]_+}{Z} = \min(p(x),q(x)) + [p(x)-q(x)]_+.
\]
Case \(p(x)\ge q(x)\): \(\min=q(x)\), and \([p(x)-q(x)]_+=p(x)-q(x)\), sum \(=p(x)\). Case \(p(x)<q(x)\): \(\min=p(x)\), \([p(x)-q(x)]_+=0\), sum \(=p(x)\). Both cases give \(P(y=x)=p(x)\). `D9` — complete, elementary, exact for every \(x\), with no asymptotic or approximate step anywhere in the proof. Block/multi-token speculative decoding recursively applies this single-token accept/resample rule token-by-token along a proposed block, accepting a prefix and resampling from the first rejection point onward, which preserves exactness by applying the same theorem at each position conditionally.

**Boundary.** Distributional correctness is unconditional (proved above for any \(q\) sharing \(p\)'s support); **speed is not** — it depends on the draft's acceptance rate (how close \(q\) is to \(p\) in the relevant regions) versus the extra cost of running the target model's parallel verification pass, and a poorly-matched draft can make speculative decoding *slower* than plain autoregressive decoding despite being exactly correct. Do not conflate "provably exact" with "provably faster" — the proof above establishes only the former.

**Executable consequence.** Implement single-token speculative decoding on a small target/draft pair over a discrete toy vocabulary with known \(p,q\); empirically histogram accepted+resampled tokens over many trials and confirm the empirical distribution matches \(p\) to Monte Carlo tolerance — direct verification of the theorem, plus a separate wall-clock measurement varying draft quality to confirm the speed/correctness independence claimed above.

---

## 28. Mechanistic interpretability

### 28.1 Probing vs. causal intervention — a genuine epistemic gap, not a matter of degree

**Type.** Linear probe: \(\widehat y = Wh+b\) fit to test whether information is *linearly decodable* from activation \(h\). **Boundary — the proxy ledger.** PROPERTY wanted: "the model uses this information in this location to produce its output." PROXY computed: "a linear classifier can recover this information from this activation." IMPLICATION direction: decodable information being present at \(h\) does **not** imply the model's forward computation actually routes through and depends on it — a probe can succeed on information that is present but causally inert (a byproduct of representing something else, or redundantly present at many sites only one of which is load-bearing). The safe side of this proxy is negative: a probe that *fails* to decode is reasonably strong evidence the information is *not* linearly present; a probe that *succeeds* is only evidence of decodability, not of use, and must not be reported as "the model uses X here."

**Construction (activation patching, the causal-mediation-directed alternative).** (1) Run a clean input, cache activations. (2) Run a corrupted input. (3) Replace a chosen node's activation, on the corrupted run, with its cached clean-run value. (4) Measure how much of the output metric's clean-vs-corrupt gap is recovered by this single-site patch. **Boundary.** A recovering patch is closer to causal-mediation evidence than a probe, but still depends on: intervention location (patching the wrong site can show a false negative even when a nearby site is truly load-bearing); off-manifold effects (the patched activation may combine with the rest of the corrupted-run computation in a way the model never encountered during training, so the intervention itself can introduce artifacts unrelated to the mechanism under study); and the choice of output metric (a metric insensitive to the mechanism under study will show no recovery regardless of true causal role). None of these is fixed by "just patch more carefully" — they are structural limits of the method, to be stated alongside any patching result, not silently assumed away.

### 28.2 Superposition

**Type.** Geometric explanation for why "one neuron = one feature" fails. **Derivation sketch.** If the number of features \(m\) a model could usefully represent exceeds the representational dimension \(d\), it is nonetheless geometrically possible to pack far more than \(d\) *approximately* orthogonal directions into \(\mathbb R^d\): the Johnson–Lindenstrauss lemma guarantees the existence of \(\exp(O(d\epsilon^2))\) unit vectors pairwise within \(\epsilon\) of orthogonality, exponentially more than \(d\). `D8`, citing JL as the rigorous geometric fact underpinning *possibility* — this licenses non-orthogonal, overlapping ("superposed") feature directions as a geometrically available strategy whenever most features are simultaneously sparse (rarely co-active), because sparsity keeps the *expected* interference between overlapping-but-nominally-distinct feature directions low even though it is nonzero. **Boundary.** JL establishes superposition is *possible* and, in stylized sparse linear toy models, favorable under a specific loss/sparsity tradeoff; it does **not** establish that any specific real trained model's actual feature ontology matches this toy-model prediction — "which features are actually superposed, and along which directions, in this specific model" remains an open empirical question per instance, `E`, not settled by the geometric argument.

### 28.3 Sparse autoencoders

**Construction.** Encoder \(z=\phi(W_ex+b_e)\), decoder \(\widehat x = W_dz+b_d\), objective \(L=\|x-\widehat x\|^2+\lambda\|z\|_1\) (or another sparsity penalty), trained to reconstruct model activations \(x\) through an intentionally-overcomplete, sparsity-penalized bottleneck. **Boundary — the load-bearing caveat.** The objective trades reconstruction fidelity against sparsity of the learned dictionary \(z\); it does **not**, by construction, guarantee that resulting sparse directions are semantically meaningful, stable across training seeds, or aligned with any ground-truth "true feature" — those are separate claims requiring causal validation (activation patching along an SAE-identified direction, per §28.1's caveats), cross-seed stability checks, and independent semantic evaluation (e.g. does intervening on this direction change model behavior in the semantically-predicted way across a held-out set of inputs). Reporting SAE feature counts or reconstruction loss alone, without these three checks, is not evidence of interpretability — it is evidence of a sparse dictionary fit.

### 28.4 Steering vectors

**Construction.** If direction \(v\) correlates with some behavior, intervene at a chosen layer: \(h'=h+\alpha v\). **Boundary.** A behavior change following this intervention demonstrates the direction has *some* causal leverage on the output — it does **not** by itself demonstrate that \(v\) is the unique, natural, or disentangled axis corresponding to the concept it was found via (many correlated or partially-overlapping directions could produce similar behavioral shifts at similar magnitudes, and \(v\) may be a mixture of several more basic causal factors). Treat "steering along \(v\) changes behavior \(B\)" and "\(v\) is the concept-\(B\) direction" as two different claims with different evidentiary requirements, the second considerably stronger than the first.

**Executable consequence (chapter-level).** On a small transformer with a known synthetic task (e.g. a toy in-context copying task with an engineered "distractor" feature), build a probe, a patching experiment, an SAE, and a steering-vector intervention targeting the same nominal feature; verify that probe success and steering-vector effect size are only loosely correlated across candidate directions, directly demonstrating the probing/causal-intervention gap of §28.1 rather than merely asserting it.

---

## 29. Control as inference

### 29.1 Deriving the KL-regularized control objective as a posterior

**Type.** Structural bridge between Regime-B decision learning (design doc §3.2) and inference-style KL objectives — **not** a claim that general RL reduces to fixed-source MLE; the boundary in §29.2 is as important as the derivation itself.

**Construction.** Trajectory prior \(p_0(\tau)=\rho_0(s_0)\prod_t P(s_{t+1}\mid s_t,a_t)\,p_0(a_t\mid s_t)\); optimality events \(p(O_t{=}1\mid s_t,a_t)\propto\exp(r(s_t,a_t)/\alpha)\).

**Derivation.** Conditioning on optimality at every timestep,
\[
p(\tau\mid O_{0:T}{=}1) \propto p_0(\tau)\,\exp\!\Big(\tfrac1\alpha\sum_tr_t\Big) =: \tfrac1Zp_0(\tau)e^{R(\tau)/\alpha}.
\]
For a variational trajectory law \(q(\tau)\), minimize \(\operatorname{KL}\big(q(\tau)\,\|\,\tfrac1Zp_0(\tau)e^{R(\tau)/\alpha}\big)\). Expand:
\[
\operatorname{KL}(q\|p^\star) = \mathbb E_q[\log q-\log p_0-R/\alpha+\log Z].
\]
\(\log Z\) is a \(q\)-independent constant; dropping it, minimizing the KL is
\[
\min_q\ \operatorname{KL}(q\|p_0) - \tfrac1\alpha\mathbb E_q[R] \quad\Longleftrightarrow\quad \max_q\ \mathbb E_q[R] - \alpha\,\operatorname{KL}(q\|p_0).
\]
`D9` given the stated exponential-optimality-likelihood construction — this is exact algebra (expand the KL, drop the constant, flip sign/direction). This is the maximum-entropy / KL-regularized control objective recovered as an exact variational-inference problem, and it is the *same shape* of objective as the trunk's DPO derivation (a KL-regularized target distribution reached by an exact reweighting of a reference/prior law) — the family resemblance is real and structural, not coincidental.

### 29.2 The boundary — a bridge, not a regime-erasure

**What this derivation does not establish, stated as a checklist of assumptions actually used**, per the design contract's requirement that a bridge chapter not silently erase the Regime A/B distinction (trunk §3.3): (i) the *exponential* form of the optimality likelihood is a modeling choice, not derived from the reward or the MDP; a different monotone transform of reward into "optimality probability" gives a different variational problem entirely; (ii) the trajectory prior \(p_0\) — in particular its treatment of the environment dynamics \(P(s_{t+1}\mid s_t,a_t)\) — is held fixed and assumed shared between \(p_0\) and the posterior's implied dynamics; if \(q(\tau)\)'s variational family is allowed to also alter the *dynamics* term (not just the policy \(q(a_t\mid s_t)\)), the KL no longer cleanly separates into the policy-only reweighting used above, and the transition terms do not automatically cancel — they cancel here specifically because the variational family is restricted to only reparameterize the action-conditional, holding transitions equal to \(p_0\)'s; (iii) the entropy/KL-regularization strength \(\alpha\) is an externally chosen constant, not something the derivation determines; (iv) the whole construction is exact only in the sense of exactly recovering a KL-regularized control *objective* — it does not establish that solving this objective with a tractable variational family recovers the exact optimal policy of the original (unregularized) MDP, since maximum-entropy-regularized optimal policies generally differ from unregularized-optimal ones by construction (that is the point of the regularization, not a side effect to be waved away).

**Neighbors.** This is why control-as-inference is correctly read as a *structural bridge* connecting Regime B to KL-shaped Regime-A-style machinery under an explicit, stated set of assumptions — not as a general proof that "RL is secretly MLE." The trunk's DPO derivation is the fixed-source, offline instance of a closely related KL-regularized-optimum construction; the score-function policy-gradient identity (trunk §3.2) is what one falls back to whenever the assumptions above (in particular, restriction (ii)) are relaxed.

**Executable consequence.** On a small discrete MDP with known reward and dynamics, solve the soft-Bellman/MaxEnt-optimal policy in closed form and separately solve the KL-regularized variational problem above by direct optimization over a tabular \(q\); confirm they agree exactly under the stated assumptions, then deliberately violate assumption (ii) (let the variational family also perturb the transition term) and confirm the clean separation into a pure policy-KL breaks down numerically.

---

## 30. Retrieval and RAG

### 30.1 Two knowledge carriers, and the exact marginal they compose into

**Type.** Two distinct SOURCE/REPRESENT choices (trunk grammar, design §4) for where task-relevant information lives. Parametric model: \(p_\theta(y\mid x)\), statistical regularities compressed into weights. Retrieval system: select context \(c\) from corpus \(C\) given query \(x\), \(c\sim r_\phi(c\mid x,C)\), then generate \(p_\theta(y\mid x,c)\).

**Derivation.** By the law of total probability, the marginal generation distribution is
\[
p(y\mid x) = \sum_c r_\phi(c\mid x,C)\,p_\theta(y\mid x,c).
\]
`D9` as a probability identity. **Boundary — the gap between the identity and practice.** Real systems almost never compute this sum; they retrieve deterministic top-\(k\) contexts and condition on those alone, i.e. they implicitly replace \(r_\phi(c\mid x,C)\) with a point mass (or a small uniform mass over exactly \(k\) items) rather than marginalizing over the retriever's full distribution. This substitution is a *design choice for tractability*, not a consequence of the identity above — it discards the identity's exactness in exchange for a single deterministic (or narrowly sampled) forward pass, and any claim that "RAG marginalizes over retrieved evidence" should be read, unless stated otherwise, as this approximate top-\(k\) practice rather than the exact sum.

### 30.2 Dense retrieval

**Construction.** Query and context embeddings \(u=f_\phi(x)\), \(v_i=g_\phi(c_i)\); score \(s_i=u^\top v_i\) (or cosine similarity); trained with a contrastive loss — this is §23's InfoNCE machinery redeployed with \(x\)=query, \(y\)=relevant context, giving the retriever encoder the same Bayes-optimal-density-ratio interpretation derived in §23.2 at the population optimum. Approximate nearest-neighbor (ANN) indexing is used at serving time to avoid a brute-force \(O(|C|)\) scan; this introduces a recall/latency/memory tradeoff (the index returns an approximation to the true top-\(k\) by inner product, not the exact top-\(k\), with the approximation gap governed by the index's own hyperparameters).

### 30.3 RAG failure-mode catalogue

Each of the following is a distinct failure and calls for a distinct fix — treating "RAG isn't working" as one problem rather than diagnosing which of these applies is the most common execution error in practice: retrieval miss (the relevant context is not in the top-\(k\), a retriever-recall problem); stale corpus (the retrieved context was once correct but the underlying fact has changed, a corpus-freshness problem, not a retriever or generator problem); chunk-boundary errors (the relevant information spans a boundary between two indexed chunks, so neither chunk alone contains it); embedding mismatch (query and context embeddings are trained/calibrated for different distributions than what's being served, e.g. domain shift); prompt injection in retrieved content (adversarial or accidental instructions embedded in the corpus text are interpreted by the generator as instructions rather than as data — a security-relevant failure mode distinct from all the above); context overcrowding (retrieved context exceeds what the generator can effectively attend to or reason over, degrading quality even when the right evidence is technically present in the prompt); generator ignores evidence (the right context is present and attended to in some superficial sense, but the generation does not actually condition on it — a causal-use failure directly analogous to §28.1's probing/use gap, now at the level of retrieved text rather than an internal activation); citation mismatch (the generated answer cites a source that does not actually support the claim); evaluation measuring only answer style (an eval that scores fluency/format rather than whether the retrieved evidence was actually used correctly, silently rewarding a system that hallucinates fluently over one that correctly abstains when retrieval fails). **Neighbors.** RAG is a systems composition across the trunk's SOURCE (retriever), ACT (how retrieved content enters generation), and EVALUATE (design §4) slots — reducing it to "concatenate search results into the prompt" is a category error that hides exactly which of the above failure modes an observed bad output belongs to.

**Executable consequence.** Build a small corpus with deliberately injected instances of at least three of the above failure modes (a stale fact, a boundary-split fact, an injected instruction) and confirm a RAG pipeline exhibits the *predicted* distinct failure signature for each — a generic "accuracy went down" eval will not distinguish them; per-failure-mode diagnostic tests are required.

---

## 31. CNN, RNN, and SSM: a unified position

### 31.1 Convolution — the equivariance derivation

**Construction.** 1-D convolution \(y_t = \sum_{\Delta=-k}^k W_\Delta\,x_{t-\Delta}\), the same weights \(W_\Delta\) reused at every position \(t\).

**Derivation of translation equivariance.** Let \(T_a\) denote the shift operator, \((T_ax)_t := x_{t-a}\). Then
\[
(K*(T_ax))_t = \sum_\Delta W_\Delta (T_ax)_{t-\Delta} = \sum_\Delta W_\Delta x_{t-\Delta-a} = (K*x)_{t-a} = (T_a(K*x))_t,
\]
i.e. \(T_a(K*x) = K*(T_ax)\). `D9`, direct index substitution — weight sharing across positions is *definitionally* what makes this hold; the equivariance is not an emergent or trained property, it is guaranteed by the architecture regardless of the learned values of \(W_\Delta\). This is the source of both convolution's parameter efficiency (one filter reused at all positions rather than one filter per position) and its inductive bias (a feature detector learned at one position is automatically applied at every other position).

### 31.2 Recurrence — BPTT and the Jacobian-product gradient pathology

**Construction.** \(h_t = F_\theta(h_{t-1},x_t)\), \(y_t=G_\theta(h_t)\), information passed forward only through a fixed-dimensional state \(h_t\) (in contrast to attention's direct pairwise access to all past positions).

**Derivation.** Backpropagation through time unrolls the recurrence into a computation graph of depth \(T\) with *shared* parameters \(\theta\) at every layer (the same object as the trunk's reverse-mode differentiation, §-cross-reference to Part on backprop, specialized to a graph whose depth equals sequence length rather than network depth). The gradient of a loss at step \(T\) with respect to \(h_0\) involves a product of \(T\) Jacobians:
\[
\frac{\partial h_T}{\partial h_0} = \prod_{t=1}^T\frac{\partial h_t}{\partial h_{t-1}} = \prod_{t=1}^T\frac{\partial F_\theta(h_{t-1},x_t)}{\partial h_{t-1}}.
\]
`D9` by the multivariate chain rule applied along the unrolled graph. **Boundary — the vanishing/exploding-gradient mechanism, precisely.** If the Jacobians' dominant singular values are consistently \(<1\), the product's norm shrinks geometrically in \(T\) (vanishing gradient, long-range credit assignment fails); if consistently \(>1\), it grows geometrically (exploding gradient, numerically unstable updates). This is a direct consequence of the product-of-many-matrices structure forced by *sharing the same transition function at every step* — it is not a separate empirical curiosity layered on top of BPTT, it is what BPTT's own chain rule necessarily produces whenever the per-step Jacobian's spectral radius is bounded away from 1 for many consecutive steps.

### 31.3 Linear state-space models — dual recurrent/convolutional form

**Construction.** Continuous-time: \(\dot h(t)=Ah(t)+Bx(t)\), \(y(t)=Ch(t)+Dx(t)\); discretized: \(h_{t+1}=\bar Ah_t+\bar Bx_t\), \(y_t = Ch_t+Dx_t\).

**Derivation of the dual convolutional form.** Unroll the discrete recurrence explicitly:
\[
h_t = \bar A^th_0 + \sum_{k=0}^{t-1}\bar A^{t-1-k}\bar Bx_k \quad\Longrightarrow\quad y_t = C\bar A^th_0 + \sum_{k=0}^{t-1}C\bar A^{t-1-k}\bar B\,x_k + Dx_t.
\]
`D9`, direct induction on the linear recurrence (identical algebraic move to §22.1's Gaussian-chain unrolling, here for a deterministic linear map rather than a stochastic Gaussian one — both are instances of "unroll a linear recursion into a closed form indexed by a single power of the transition operator"). Reading off the coefficient of \(x_k\) in \(y_t\) (with \(h_0=0\) for the steady-state/from-scratch case) defines a convolution kernel
\[
K_j := C\bar A^j\bar B, \qquad y_t = \sum_{k=0}^{t}K_{t-k}\,x_k + Dx_t,
\]
so a linear, time-invariant SSM is **simultaneously** exactly computable as a sequential recurrence (§ above, one state update per step, \(O(1)\) memory in sequence length) and as a causal convolution with kernel \(K\) (parallelizable across time, e.g. via FFT). `D9` — this dual form is exact algebra, not an approximation trading off between the two computation modes; the same linear map genuinely admits both realizations because the recurrence *is* linear and time-invariant.

**Boundary.** The dual form's exactness is specifically a consequence of linearity and time-invariance (\(\bar A,\bar B,C\) fixed across \(t\)). **Modern selective SSMs deliberately break this**, letting some of \(\bar A,\bar B,C\) (or the discretization step itself) depend on the input \(x_t\) — this restores content-dependent, input-selective processing (the ability to choose what to remember or forget based on the current token, which a fixed-LTI system structurally cannot do, since its kernel \(K_j\) is the same regardless of content), at the direct cost of the convolutional dual form above: once the transition depends on \(x_t\), the clean closed-form kernel \(K_j=C\bar A^j\bar B\) with a *single*, input-independent \(\bar A\) no longer exists, and parallel-scan or other specialized algorithms are needed to recover any of the parallelizability the LTI convolutional form gave up.

**Neighbors.** Convolution (§31.1, fixed local weight-sharing), recurrence (§31.2, fixed-size state, serial, gradient pathology from Jacobian products), and linear SSM (§31.3, both at once when LTI, neither for free once selective) form a single spectrum of inductive-bias/compute tradeoffs for sequence modeling, with attention (trunk) sitting outside this spectrum entirely by giving up both weight-sharing-by-shift and fixed-size-state compression in exchange for direct, unrestricted pairwise access at \(O(T^2)\) cost — the three-way (four-way including attention) comparison is best understood as "what is each willing to give up," not as a linear ranking of quality.

**Executable consequence.** Implement a small linear SSM in both recurrent and convolutional-kernel form on the same random \((A,B,C)\), confirm the two computation paths produce identical \(y_t\) to floating-point tolerance; separately implement a naive Elman RNN and empirically measure gradient norm at \(h_0\) as a function of sequence length \(T\), confirming geometric decay/growth consistent with the dominant singular value of the per-step Jacobian being below/above 1.

---

## 32. The atlas's own completion criterion

_(Closing section of the full theory atlas — included here because it falls within the requested source range and states the standard the preceding branches were held to; it is not itself one of the numbered branch chapters.)_

"Complete theory" does not mean every domain is written to the same length — §19 is deliberately brief, §22 deliberately is not, and that asymmetry is itself part of the standard, not a violation of it. Completion means every ontology atom points to at least one dossier entry, and none of the following holes are present anywhere in that dossier: a name with no stated ontological type; a final formula with no stated assumptions; a derivation with no stated boundary of validity; an empirical recipe labeled as a theorem; an intuition with no executable prediction attached; an implementation with no statement of which obstruction it resolves; a roadmap placement with no stated adjacency to neighboring objects.

This document is the shared trunk-and-branches proof-grade foundation. Every database atom should point, via `derivation_ref`, to a specific section of this file or of a dedicated downstream monograph; any `D`-mode atom lacking a `derivation_ref` should fail CI (design doc §11's `check_derivation_references` gate) rather than being accepted on the strength of a plausible-sounding restatement.

---

## Part 7 — chapter-level cross-reference summary

| § | Object | Anchor derivation supplied here | Mode |
|---|---|---|---|
| 19 | OLS / ridge / SVM dual / boosting | normal equations, bias–variance identity, SVM dual via Lagrangian, functional gradient | D |
| 20 | ELBO / reparameterization / posterior collapse | Jensen route + exact-gap route, pathwise-gradient change of variables | D / D / D+E |
| 21 | Normalizing flows | pushforward change-of-variables theorem, composition log-det sum | D |
| 22 | Diffusion / score matching / flow matching | forward-chain induction, reverse-posterior completing-the-square, full ELBO telescoping, denoising-score-matching proof, FPE-derived probability-flow ODE, CFM marginalization theorem, OT-coupling vs. independent-coupling distinction | D (E for reweighting benefit; D7 for Anderson's reverse SDE) |
| 23 | InfoNCE / BYOL / DINO | categorical-NLL identity, Bayes-optimal density-ratio derivation, MI-bound Jensen step | D (D7 for the bound's final tightening; E/D3 for non-contrastive collapse-avoidance) |
| 24 | RoPE / ring attention | relative-position rotation identity, online-softmax merge | D (E for extrapolation) |
| 25 | MoE | routing definition, aux-loss role | D (E for balance/quality tradeoff) |
| 26 | Scaling laws / emergence / μP | optimal-allocation calculus, threshold-artifact tautology | E (D9 conditional on fitted form) |
| 27 | Quantization / speculative decoding | rounding-error bound, full accept/resample correctness proof | D (E for PTQ/QAT recipe quality) |
| 28 | Interpretability | JL-based superposition argument, proxy-ledger for probing vs. patching | D8 (E for real-model feature ontology) |
| 29 | Control as inference | KL-regularized-posterior derivation with explicit assumption checklist | D (bridge, not regime-erasure) |
| 30 | RAG | exact marginalization identity vs. top-k practice, failure catalogue | D + E |
| 31 | CNN/RNN/SSM | equivariance proof, BPTT Jacobian-product derivation, LTI dual-form induction | D (E for selective-SSM benefit) |

done
