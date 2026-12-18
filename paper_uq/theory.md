# Antithetic depth noise on compiled networks: statements and proofs

Working note, 2026-12-12. Numerical checks: `theory_check.py` (toy network), `../colaflow_pilots/noise_corr.py` and `bench_multi.py` (ViT-B/16).

## Setting

A compiled network integrates x' = F(x, t) from the patch embedding x_0 with K = 12 Euler steps and reads out p(y | x) = softmax(h(x_1)).
Depth noise multiplies every branch tensor (attention output, MLP activation, MLP output) by 1 + eps * zeta, with zeta having mean 0 and
identity covariance. This is the Euler-Maruyama scheme of an SDE with multiplicative noise when zeta is Gaussian, and it is dropout
with rate p when zeta is a centred, rescaled mask (eps^2 = v = p / (1 - p)).

For an input x and a label y write g(xi) = p(y | x; noise xi), G = grad g(0), A = Hess g(0). The exact predictive is gbar = E g(eps zeta);
g_hat_S is the mean of S passes. Assume g is C^4 with bounded derivatives and zeta has finite moments of order 8.

## 1. Two passes remove the first-order error; masks cannot

**Theorem 1.**
(i) S independent passes: E (g_hat_S - gbar)^2 = eps^2 |G|^2 / S + O(eps^3) (O(eps^4) when zeta is symmetric).
(ii) If zeta and -zeta have the same law, the pair (g(eps zeta) + g(-eps zeta)) / 2 is unbiased and
E (error)^2 = (eps^4 / 4) Var(zeta' A zeta) + O(eps^6); for Gaussian zeta the leading term is (eps^4 / 2) |A|_F^2.
(iii) Let zeta^1..zeta^S be dropout noises of rate p, units independent inside a pass, with ANY joint law across the passes. Average over
independent random signs s_i of the sensitivities G_i:
E_s Var( (1/S) sum_j sum_i s_i G_i eps zeta_i^j ) >= (v |G|^2 / S) * max(0, 1 - (S-1) p / (1-p)).
Hence for every coupling there are sensitivities of the same magnitudes for which the first-order error is at least this large. Dropping
disjoint sets of units in the S passes attains the bound when S p <= 1, and it reaches 0 only at S = 1/p.

*Proof.* (i) Taylor: g(eps zeta) - gbar = eps G.zeta + O(eps^2); independence gives the factor 1/S. (ii) Both members have mean gbar. The
average keeps the even part of g: g(0) + (eps^2 / 2) zeta' A zeta + O(eps^4); its variance is as stated, and Var(zeta' A zeta) = 2 |A|_F^2 for a
standard normal. (iii) Averaging over the signs removes all cross terms between units, so it is enough to bound one unit. With d^j = 1 if
the unit is dropped in pass j, zeta^j = ((1 - d^j) / (1 - p) - 1) / eps and Cov(d^j, d^l) = P(d^j = d^l = 1) - p^2 >= -p^2. Therefore
eps^2 Cov(zeta^j, zeta^l) >= -p^2 / (1-p)^2 = -v p / (1-p), and the variance of the mean is at least (S v - S (S-1) v p / (1-p)) / S^2. Equality holds iff the unit is
never dropped twice, which is possible iff S p <= 1. QED

**Exact form, any noise level.** Write g(eps zeta) = e + o with the even part e = (g(eps zeta) + g(-eps zeta)) / 2 and the odd part o. For symmetric noise Cov(e, o) = 0, two independent passes have variance (Var e + Var o) / 2 and
the pair has Var e. The ratio is 2 Var e / (Var e + Var o): the pair is better iff Var o > Var e, and in the worst case (an even function) it is twice as bad. Theorem 1 says the odd part dominates for small noise.
On the ViT the ratio is 0.16 / 0.31 / 0.52 at p = 0.01 / 0.03 / 0.1 (`pair_variance.py`), so the pair still halves the variance at the usual dropout rate.

*Remark.* For p != 1/2 the reflected noise -zeta is not a dropout mask (its third moment has the wrong sign), so reflecting a mask changes
the predictive; only the Gaussian (Brownian) driver has the symmetry used in (ii).

**Corollary (log-loss).** E[-log g_hat_S] + log gbar = Var(g_hat_S) / (2 gbar^2) + O(E|error|^3). The price of a finite number of passes is
eps^2 |grad log g|^2 / (2S) for independent passes, at least (1 - (S-1)p/(1-p)) times that for masks in the sense of (iii), and O(eps^4) for a pair.

## 2. When noise averaging lowers the log-loss

Let z be the logits, p = softmax(z) without noise, C = Cov(z) and b = E z - z(0) under the noise (both O(eps^2)), pi = the true label
distribution given x, S(q) = diag(q) - q q'.

**Proposition 2.** E_{y ~ pi} [ log gbar_y - log p_y ] = b.(pi - p) + (1/2) tr( C (S(pi) - S(p)) ) + (1/2) (pi - p)' C (pi - p) + O(eps^3).

*Proof.* grad log p_y = e_y - p and Hess p_y / p_y = (e_y - p)(e_y - p)' - S(p). Insert in log gbar_y - log p_y = b.(e_y - p) + (1/2) tr(C Hess p_y / p_y) + o(eps^2) and use
E_pi (e_y - p)(e_y - p)' = S(pi) + (pi - p)(pi - p)'. QED

A calibrated model (pi = p) gains nothing at this order. The gain is positive when the true label variance exceeds the predicted one along C:
noise is a correction of over-confidence that depends on the input and the direction, not an improvement for free. It also says
what to learn: the noise levels should put C on over-confident directions, which is what fitting them on the calibration set does.

## 3. A pair across two networks

Run network A with +W and network B with -W and average. The target is the mean of the two exact predictives.

**Theorem 3.** The estimate is unbiased and its error variance is (eps^2 / 4) |G_A - G_B|^2 + O(eps^4), against
(eps^2 / 4)(|G_A|^2 + |G_B|^2) + O(eps^4) for independent noise. If |G_A| = |G_B| and rho = cos(G_A, G_B), the ratio is 1 - rho: the pair is worth 2 / (1 - rho) independent passes.

*Proof.* The first-order part is (eps / 2)(G_A - G_B).zeta; second-order terms enter the variance at eps^4 because odd moments vanish. QED

**When is rho large?**

**Proposition 4 (equal paths, equal sensitivities).** Let U be an open set of inputs and let A, B be depth flows with C^1 flow maps Phi_{s->1}. If for every x_0 in U the two
networks have the same state x_s(x_0) at depth s and the same final state x_1(x_0), then D Phi^A_{s->1}(x_s) w = D Phi^B_{s->1}(x_s) w for every w in the range of D x_s(x_0).
If D x_s(x_0) has full rank the sensitivities to any perturbation at depth s agree, and for noise whose coefficient is a function of the path (the multiplicative noise
on the two branch outputs, which are the increments of the state) G_A = G_B, so rho = 1.

*Proof.* Phi^A_{s->1}(x_s(x_0)) = x_1(x_0) = Phi^B_{s->1}(x_s(x_0)) on the open set U. Differentiate in x_0. QED

With path errors e_s = x^B_s - x^A_s the same step gives [D Phi^B(x^B_s) - D Phi^A(x^A_s)] D x^A_s = D e_1 - D Phi^B(x^B_s) D e_s: what matters is the path error and how fast it
varies with the input, NOT the difference of the two vector fields. Two consequences can be tested:
(i) rho grows as the path error falls, also when the fields differ; (ii) the noise on the branch outputs couples better than the noise on the MLP activation, whose coefficient
depends on the weights and not only on the path.

**Proposition 5 (independent training).** If the law of B is invariant under permutations of the hidden units of a layer (i.i.d. initialization and a permutation-equivariant
optimizer) and B is independent of A, then E <G_A, G_B> over that layer = (sum_i G_A,i)(sum_i E G_B,i) / m: only the mean sensitivity survives, and rho is close to 0 for wide layers.

*Remark (a sufficient condition that is too weak to explain the data).* If F_A and F_B are C^1-close along the path, Gronwall bounds the difference of the sensitivities. On the ViT this bound is
empty: the Jacobians of CoDeS and of the teacher differ by more than the size of the teacher's Jacobian at the block times (ratio 1.2), and rho is still 0.80.

## 4. A limit of time-continuous compilation, and how to avoid it

The path of a discrete network is piecewise linear: velocity v_k = K (s_{k+1} - s_k) on (t_k, t_{k+1}).

**Proposition 6.** Let t -> F(x(t), t) be continuous at the block time t_k along the path. Let R_k = |F(s_k, t_k) - v_k|^2 and let L_k be the limit of |F(x(t), t) - v_{k-1}|^2 as t rises to t_k. Then
R_k + L_k >= |v_k - v_{k-1}|^2 / 2, with equality iff F(s_k, t_k) = (v_{k-1} + v_k) / 2.
If t -> F(x(t), t) is Lipschitz with constant Lam and |v_k - v_{k-1}| <= Lam / K, the flow matching loss around t_k is at least |v_k - v_{k-1}|^3 / (12 Lam).

*Proof.* By continuity both errors are taken at the same vector c = F(s_k, t_k), and |c - a|^2 + |c - b|^2 >= |a - b|^2 / 2 (parallelogram identity). For the second part let J = |v_k - v_{k-1}| and look at the
component of F along the jump, with the value a (measured from v_{k-1}) at t_k. The Lipschitz bound leaves an error of at least (a - Lam |t|)_+ on the left and (J - a - Lam t)_+ on the right; the two squared
integrals are a^3 / (3 Lam) and (J - a)^3 / (3 Lam), and their sum is smallest at a = J / 2, where it equals J^3 / (12 Lam). QED

So flow matching with weights interpolated in t must leave the 12-step solution: at a block time it is pulled to the mean of two velocities. This does not go away with more training.
Measured on the ViT (normalized units, mean over k): |v_k - v_{k-1}|^2 = 1.72, so R + L >= 0.86. CoDeS: 0.44 + 0.90 = 1.34; the student without flow matching: 0.11 + 1.61 = 1.72.

**Fixed clock.** If the clock stays at t_k inside the block, F(s_k + u d_k, t_k) -> K d_k for u in [0, 1], the target is unique, the loss can be zero together with the exact K-step solution, and zero loss makes
every sub-stepping of the block exact (the velocity is constant along the segment the solver walks on). This is the variant trained as `in_r6_fmfix_dp`.

## What is measured so far (ViT-B/16, ImageNet)

* Toy network, v = 0.005: pair 0.008 of the one-pass variance (theory 0), independent 0.499 (0.500), disjoint masks at p = 0.1, S = 10: 0.017 (0);
  Proposition 2: +0.00367 measured, +0.00374 predicted for an over-confident model, -0.00003 (0) for a calibrated one; Theorem 3 ratio 0.322 (0.320).
* rho with the ViT, same W, p = 0.1: independently trained ViT-B/16 -0.000; compiled without drop-path 0.80 (three seeds 0.795-0.796); with drop-path 0.69.
  **Flow matching does not change rho** (0.806 with, 0.810 without; with drop-path 0.682 and 0.691): what matters is matching the states of the same teacher.
* Variance of a two-pass average relative to independent noise (`pair_variance.py`, 400 images, p = 0.01 / 0.03 / 0.1): the pair inside the ViT 0.16 / 0.31 / 0.52; ViT + CoDeS 0.42 / 0.50 / 0.61;
  ViT + student without flow matching 0.64 / 0.64 / 0.70; ViT + independently trained ViT 0.96 / 0.98 / 0.97; disjoint dropout masks 0.91 / 1.02 / 0.91.
* Test (ii): rho for the noise on the branch outputs against the noise on the MLP activation: CoDeS 0.805 / 0.757, student without flow matching 0.711 / 0.617, and the same order in all six fields tested.
* Test (i), `path_vs_rho.py`, 500 images, 22 fields: normalized path error 0.12 / 0.22 / 0.30 / 0.39 gives rho 0.97 / 0.80 / 0.69 / 0.63 (Pearson -0.95); the error of the vector field at the teacher's states does not predict rho (Pearson +0.03)
  (0.64 for CoDeS, 0.32 for the student without flow matching, with rho 0.80 and 0.69).

## Known results used, and what is not claimed

Antithetic variates are classical. They have been used for diffusion models (arXiv 2506.06185), for the SDE of a generative flow (arXiv 2603.21717) and,
with a shared noise over ensemble members, for a protein model (arXiv 2507.05502). Multilevel Monte Carlo for dropout: arXiv 2601.13272. These papers were seen as search summaries only.
That a residual network is close to an ODE only if its weights are smooth in depth is known (Sander, Ablin and Peyre 2022, arXiv 2205.14612; arXiv 2309.01213); Proposition 6 is the corresponding statement for a
field fitted by flow matching to the block path, with the constant 1/2 that can be checked on a given network.
Our additions would be the impossibility part (iii), the cross-network pair with rho as the criterion, and the use on compiled classifiers.
The pair also works on the original ViT, so the theorems are about Brownian noise against masks and compiled against independently
trained networks, not about flow matching against its ablation.
