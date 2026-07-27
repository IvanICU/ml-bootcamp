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
