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

