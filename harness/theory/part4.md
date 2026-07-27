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

