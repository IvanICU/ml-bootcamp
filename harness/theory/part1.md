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
