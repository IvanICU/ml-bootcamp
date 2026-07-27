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
