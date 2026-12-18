# Thermalized readouts: theory (draft, 2026-12-15)

Every statement below is checked numerically in `theory_check.py` (T1–T4) and `theory_check2.py` (T5–T9); logs in
`logs/theory_check*.log`.

## Setting

A pretrained transformer with a readout token (ViT class token). After block k = 1..K the readout state is
c_k ∈ R^d and the other tokens form the environment E_k(x). The plain readout is deterministic:
c_k = Φ_k(c_{k-1}; E_k(x)). Let ν_k be the law of c_k(x) for x from the training distribution, with mean μ_k and
covariance Σ_k; π_k = N(μ_k, Σ_k) is its Gaussian model (the class mixture π_k^mix = (1/C) Σ_z N(m_kz, W_k) is the
refined model), U_k = −log π_k its potential, M_k(c) = (c − μ_k)ᵀ Σ_k⁻¹ (c − μ_k).

**Thermalized readout.** The environment runs once, unchanged. S copies of the readout token follow

    c_k⁻ = Φ_k(c_{k-1}⁺; E_k(x)),     c_k⁺ ~ K_k(c_k⁻, ·)   (k < K),     p̄(y | x) = E[softmax(h(c_K))],

with the Ornstein–Uhlenbeck kernel K_k: c⁺ = μ_k + a_k (c⁻ − μ_k) + s_k Σ_k^{1/2} ξ, a_k² + s_k² = 1. In continuous
depth this is the SDE

    dc = F_t(c, E_t) dt − γ_t (c − μ_t) dt + √(2γ_t) Σ_t^{1/2} dW_t,

and K_k is the exact flow of its thermostat part over one block (a_k = e^{−γ_k}).

## Theorem 1 (fluctuation–dissipation: the perturbations that leave the training law intact)

(a) A Gaussian-linear kernel c′ = μ + A(c − μ) + Q^{1/2}ξ leaves N(μ, Σ) invariant iff Q = Σ − AΣAᵀ. For any law
with mean μ and covariance Σ, the same condition is necessary and sufficient for keeping both moments.

(b) In continuous time, dc = −Γ(c − μ)dt + B dW leaves N(μ, Σ) invariant iff ΓΣ + ΣΓᵀ = BBᵀ. The friction fixes the
noise: there is no admissible dissipation without fluctuation.

(c) Deterministic admissible maps (Q = 0) are exactly the Mahalanobis isometries A = Σ^{1/2} O Σ^{-1/2}, O orthogonal.
They leave KL(ν‖π), and every f-divergence to π, unchanged for every ν. Frictionless noise (A = I, Q ≻ 0) is never
admissible: KL(πK‖π) = ½[tr R − log det(I + R)] > 0, with R = Σ^{-1/2} Q Σ^{-1/2}.

(d) State-dependent diffusion D(c) ⪰ 0 is admissible in continuous time: dc = [∇·D − D∇U]dt + √(2D) dW leaves
π ∝ e^{−U} invariant. A Gaussian kernel with frozen state-dependent coefficients is not; without the Itô term ∇·D the
scheme converges to a different law as the step shrinks.

*Proof.* (a) c′ ~ N(μ, AΣAᵀ + Q), and the mean and covariance of c′ are μ and AΣAᵀ + Q for any law of c with those
moments. (b) The stationary covariance of a linear SDE solves the Lyapunov equation ΓS + SΓᵀ = BBᵀ. (c) Q = 0 gives
AΣAᵀ = Σ, so Σ^{-1/2}AΣ^{1/2} is orthogonal. A bijection T with T#π = π gives KL(T#ν‖π) = KL(T#ν‖T#π) = KL(ν‖π);
the same holds for every f-divergence. For A = I, πK = N(μ, Σ + Q), and the Gaussian KL gives the formula.
(d) The generator Lf = e^{U}∇·(e^{−U} D ∇f) is symmetric in L²(π), so π is invariant. ∎

*Checks.* T1: KL after one step is 0 for OU and for an anisotropic FDT pair; 0.21 for noise only; 0.35 for friction
only; an isometry keeps KL(ν‖π) = 5.1692 → 5.1692. T5: OU keeps the mean and covariance of Student-t, skewed and
mixture laws to 0.1%, while noise only and friction only change the covariance by 51%. T9: without the Itô term,
E|w|² − d → −2.06 as the steps shrink; with it, the error goes to 0 (+0.095 at 64 steps).

**Mixture refinement.** The Gibbs kernel (draw z ~ π(z | c), then the OU step of component z) leaves the class mixture
invariant exactly. *Proof:* it is a data-augmentation sampler of the joint π(z, c). *Check T1b:* the mixture moments
are kept; 99.8% of points keep their component under Gibbs, against 13% for the global OU (chance 10%).

## Theorem 2 (forgetting: a readout can only forget a shift by fluctuating)

(a) For every law ν, KL(νK‖π) ≤ a² KL(ν‖π) and W₂(νK, π) ≤ a W₂(ν, π) (Mahalanobis metric). After kernels
a_j, …, a_{K−1} the divergence of a shifted readout law from the training law is multiplied by Π a_k² = e^{−2Σγ_k}.

(b) Let two inputs x, x̃ (for example an image and its corruption) run with the same noise. Write Δ_k for the
distance between their tokens. Suppose Φ_k(·; E) is L_k-Lipschitz and ‖Φ_k(c; Ẽ_k) − Φ_k(c; E_k)‖ ≤ δ_k. Then

    Δ_K ≤ Σ_j (Π_{k=j}^{K-1} a_k L_{k+1}) δ_j,

with a_k ≡ 1 for the plain network. A perturbation entering at depth j is damped by exp(−Σ_{k≥j} γ_k).

(c) By Theorem 1(c), no deterministic admissible modification can reduce KL(ν̃_k‖π_k).

*Proof.* (a) In whitened coordinates K is the OU semigroup P_t at time t = −log a, and N(0, I) satisfies a
log-Sobolev inequality with constant 1. Hence d/dt KL(νP_t‖π) = −I(νP_t‖π) ≤ −2 KL(νP_t‖π), which gives KL ≤ e^{−2t} KL
= a² KL (Bakry–Émery). For W₂, the synchronous coupling of the two OU steps contracts every pair of points by a.
(b) Induction: Δ_k ≤ a_{k−1}(L_k Δ_{k−1} + δ_k), since the common noise cancels in the difference. ∎

*Checks.* T2: the worst ratio KL(νK‖π)/KL(ν‖π) over 2,000 random Gaussian ν is 0.879, 0.572, 0.287, 0.065 for
a = 0.95, 0.8, 0.6, 0.3, each below a². T6: for non-Gaussian ν on a grid, the worst ratios are 0.807, 0.484, 0.245 for
a² = 0.81, 0.49, 0.25.

## Proposition 3 (dissipated heat)

Let Q_k = U_k(c_k⁻) − U_k(c_k⁺) be the energy released to the thermostat. For the Gaussian OU kernel,

    E[Q_k | c_k⁻] = (s_k² / 2)(M_k(c_k⁻) − d),        E[Q_k] = s_k² [CE(ν_k⁻, π_k) − CE(π_k, π_k)],

where CE is the cross-entropy. In equilibrium (ν_k⁻ = π_k), E[Q_k] = 0. For a general smooth potential,
E[Q_k | c] = −(s²/2) 𝓛U(c) + O(s⁴), where 𝓛f = tr(Σ∇²f) − (c − μ)·∇f is the OU generator.

*Proof.* E[M(c⁺) | c⁻] = a² M(c⁻) + s² d. The general case is e^{t𝓛} = 1 + t𝓛 + O(t²) with s² = 1 − e^{−2t}. ∎

*Checks.* T3: Monte Carlo matches the formula to 3 decimals, for example +6.7456 vs +6.7458, and the mean heat under π
is +0.0026 ± 0.0017. T8: the linear response matches at s = 0.1 but is off at s = 0.4 near a mixture boundary (2.92
predicted vs 1.15 measured), so at the working strengths the particles are needed.

## Proposition 4 (first law: the work an input does on the readout)

Path by path,

    W := Σ_k [U_k(c_k⁻) − U_{k−1}(c_{k−1}⁺)] = U_K(c_K) − U_0(c_0) + Σ_k Q_k.

c_0 is the same for every input, so W = U_K(c_K) + Σ_k Q_k + const. The term U_K is the energy of the final state
(sensitive to near-OOD inputs); Σ Q_k is the heat dissipated along depth (sensitive to inputs that push the
mid-depth token off the training law). Their weights are fixed by the first law, not tuned. In equilibrium E[Q] = 0,
so the expected work of training inputs is a constant; an input whose tokens leave π_k does excess work.

*Check.* T7: max |W − (U_K − U_0 + Q)| over 1,000 random paths is 4e−14.

## Theorem 5 (continuum limit and the depth-free strength)

The splitting scheme (block flow over 1/K, then the exact OU step of rate γ/K) converges weakly to the SDE with error
O(1/K), and Π_k a_k → exp(−∫γ). The parameter that should transfer across networks of different depth is the total
rate Γ = Σ_k γ_k = −(K − 1) log √(1 − s²), not the per-block s.

*Check.* T4 (linear readout, d = 4): the gap between the K-step scheme and the SDE falls from 5.3e−4 at K = 3 to
2.5e−5 at K = 48. The SDE keeps the plain flow's law exactly (difference 4e−16).

*Empirical test (pending, sweeps on 12- and 24-block ViTs):* compare Γ(s*) across depths.

## Theorem 6 (one number per block: isotropy is Blackwell-optimal)

In whitened coordinates w = Σ^{-1/2}(c − μ), every Gaussian kernel that leaves N(0, I) invariant is
K_A: w ↦ Aw + (I − AAᵀ)^{1/2} ξ with ‖A‖ ≤ 1 (Theorem 1a). Let ρ = ‖A‖² and K_ρ = K_{√ρ I} (the OU kernel, s² = 1 − ρ).

(a) K_A = G ∘ K_ρ: first the isotropic kernel, then G = K_{A/√ρ}, which is itself law-preserving.
(b) Every such kernel forgets at least as fast as K_ρ guarantees: KL(νK_A‖π) ≤ KL(νK_ρ‖π) ≤ ρ KL(ν‖π) for every ν. Both
    attain the factor ρ on some mean shift (K_ρ on every direction, K_A along its top singular direction), so ρ is the
    guaranteed forgetting factor of both.
(c) For every variable Y with Y → w (the label, the input), the output of K_ρ is Blackwell-sufficient for that of K_A:
    I(Y; K_A w) ≤ I(Y; K_ρ w), and every Bayes risk is at least as large after K_A. Equality holds when A/√ρ is
    orthogonal (K_ρ followed by an isometry).

So among law-preserving Gaussian thermostats with the same guaranteed forgetting, the isotropic one keeps the most
information about everything. The thermostat therefore has one number per block, s = √(1 − ρ). The continuum limit
(Theorem 5) and Theorem 7 reduce this to one number for the whole network, the total rate Γ.

*Proof.* (a) The composite maps w to (A/√ρ)√ρ w = Aw. Its noise covariance is
(1 − ρ)(A/√ρ)(A/√ρ)ᵀ + I − AAᵀ/ρ = I − AAᵀ. G is admissible because ‖A/√ρ‖ ≤ 1.
(b) πG = π and the data-processing inequality give KL(νK_ρG‖πG) ≤ KL(νK_ρ‖π); then apply Theorem 2a. For a mean shift
δ, KL(N(Aδ, I)‖N(0, I)) = ½|Aδ|², which is ρ·½|δ|² along the top right singular vector.
(c) Y → K_ρ w → G(K_ρ w) is a Markov chain. Apply data processing for mutual information and Blackwell's theorem on
garblings. ∎

*Checks.* T10a: the composition reproduces K_A's covariance to 3e−16, and G's noise covariance is PSD (minimum
eigenvalue −1e−15). T10b: over 2,000 random Gaussian ν, the worst ratio is 0.654, 0.380, 0.209 for random FDT kernels
and 0.806, 0.482, 0.245 for the isotropic one, at ρ = 0.81, 0.49, 0.25. A pure mean shift gives exactly ρ. T10c
(8-class Gaussian model, common random numbers): the isotropic kernel keeps 0.84, 0.45, 0.22 nats of label information.
Rotated kernels with the same ‖A‖ keep less:

| Other singular values in | Gap at ρ = 0.81 |
|---|---|
| [0, 1] | +0.065 to +0.50 |
| [0.8, 1] | +0.056 to +0.16 |
| [0.95, 1] | +0.013 to +0.048 |
| exactly 1 (orthogonal) | 0 ± MC noise (−0.005 to +0.003) |

## Theorem 7 (the optimal depth schedule is a continuous constant-rate thermostat)

*Model.* The readout starts at the same c_0 for every input, so any atypicality of the token is written into it by the
blocks reading the environment. Let d(t) ≥ 0 be the token's atypicality at depth t ∈ [0, T]. It is written at a constant
rate δ and dissipated by the thermostat: d′ = δ − γ(t) d, with d(0) = 0. Each block's excess error under shift grows
with the atypicality of its input, so take the cost J = ∫₀ᵀ d dt. The budget is the total rate ∫₀ᵀ γ dt = Γ, which is the
total forgetting e^{−Γ} of Theorem 2.

*Statement.* The minimiser is

    γ*(t) = 0 on [0, t₁] and on [T − t₁, T],   γ*(t) = (Γ + 2)/T on [t₁, T − t₁],   t₁ = T/(Γ + 2),

with J* = δT²/(Γ + 2). Along the optimum the atypicality rises freely to d* = δT/(Γ + 2), is held there by a constant
friction, and rises freely again over the last t₁. The comparisons are:

- The uniform rate Γ/T costs (δT²/Γ)(1 − (1 − e^{−Γ})/Γ).
- One impulsive reset of strength Γ (best placed, at T/2) costs δT²(1 + e^{−Γ})/4.
- Any finite set of impulses is above J*.

The schedule has the same single parameter Γ as the uniform one. The constant rate on the middle arc holds for any
running cost f(d) with f′(d)d² strictly increasing, for example f = d², the KL of a mean shift.

*Proof (Pontryagin).* H = f(d) + λ(δ − γd) + νγ is linear in γ, so γ is 0, impulsive, or singular. Take a singular arc,
λd ≡ ν. Differentiating with λ′ = −f′(d) + λγ gives −f′(d)d + λδ = 0. Hence f′(d)d² = νδ, so d is constant and
γ = δ/d is constant. Since d(0) = 0 < d*, the arc is reached after a free stretch. The transversality condition
λ(T) = 0 is incompatible with λ = f′(d*)d*/δ > 0, so the arc ends before T. For f(d) = d, the free stretches have
length d*/δ, and the budget (δ/d*)(T − 2d*/δ) = Γ gives d* = δT/(Γ + 2). On the free stretches the switching
function ν − λd is positive, so γ = 0 is optimal there. On the first stretch λd = δt(2t₁ − t) < δt₁² = ν. On the
last, with τ the time since leaving the arc, λd = ν − δτ². ∎

*Checks.* T11 (T = 12, cost in units of δT²):

| Γ | J* (closed form) | Numerical optimum (60 pieces) | Uniform | 1 reset | 3 resets (3, 6, 9) | 11 resets |
|---|---|---|---|---|---|---|
| 1.5 | 0.2857 | 0.2855 | 0.3214 | 0.3058 | 0.2987 | 0.3118 |
| 2.5 | 0.2222 | 0.2223 | 0.2531 | 0.2705 | 0.2352 | 0.2431 |
| 3.7 | 0.1754 | 0.1754 | 0.1990 | 0.2562 | 0.1918 | 0.1903 |
| 5.0 | 0.1429 | 0.1429 | 0.1603 | 0.2517 | 0.1653 | 0.1536 |

The numerical optimum puts friction on [3.30, 8.70], [2.70, 9.30], [2.10, 9.90], [1.70, 10.30]; theory gives
[3.43, 8.57], [2.67, 9.33], [2.11, 9.89], [1.71, 10.29]. Its rate on the arc, 0.30, 0.39, 0.46, 0.57, matches theory
(0.29, 0.38, 0.48, 0.58). T11b: with f = d² the numerical optimum is again friction on a middle window at a roughly
constant rate.

*Status.* The model is stylised: constant injection, cost linear in atypicality. The theorem is exact for it.

*Test on ViT-B (sched_orig).* 5,000 images per set; mean shift NLL after TS over V2, Sketch, R, A and C; plain network
2.5265.

| Schedule | Γ = 1.5 | 2 | 2.5 | 3 | 3.7 | 5 |
|---|---|---|---|---|---|---|
| Uniform, every block | 2.4782 | 2.4750 | 2.4754 | 2.4769 | 2.4799 | 2.4867 |
| Optimal (Thm 7) | 2.4748 | 2.4720 | **2.4714** | 2.4722 | 2.4728 | 2.4789 |
| 3 resets (blocks 3, 6, 9) | 2.4780 | 2.4747 | 2.4731 | 2.4722 | 2.4726 | 2.4734 |
| 1 reset (block 6) | 2.4810 | 2.4783 | 2.4761 | 2.4767 | 2.4758 | 2.4753 |

Paired bootstrap over images, 95% CI:

- **Optimal vs uniform.** Optimal is better at all six Γ: by −0.003 to −0.008, and every CI excludes 0. This is the
  boundary-layer prediction.
- **Optimal vs one reset.** Optimal is better for Γ ≤ 3.7 and worse at Γ = 5.
- **Optimal vs three well-placed resets.** Optimal is better for Γ ≤ 2.5, tied at 3 and 3.7, worse at 5.
- **Best member of each family:** optimal 2.4714, three resets 2.4722, uniform 2.4750, one reset 2.4753. The
  difference optimal − three resets is −0.0008 [−0.0019, +0.0003], so these two are tied. Optimal − uniform is
  −0.0036 [−0.0053, −0.0019].

What the data support: the total rate Γ is what matters (every schedule gains about 0.05). Leaving the first and last
blocks free helps, as Thm 7 predicts. What they do not support: that a continuous schedule beats a few well-placed
discrete kernels by much.

## Theorem 8 (flow matching makes the K-step network a solution of the SDE)

Theorem 5 compares a splitting scheme with *its own* SDE. A pretrained network is one fixed map per block, so a statement about the SDE
says something about the network only if the network is close to the flow of its own field. Let f_k(x) = Block_k(x) − x, and let φ_k be the
time-one flow of y' = f_k(y) (the clock is held inside the block). L_k is a Lipschitz constant of f_k on the states involved, and

    ε_k(x) = sup_{u ∈ [0,1]} | f_k(x + u f_k(x)) − f_k(x) |        (fixed-clock flow matching residual, zero iff the velocity is constant on the segment).

**Lemma 8a.** For every number m ≥ 1 of Euler sub-steps inside block k, and for the exact flow (m = ∞),

    | Ψ_{k,m}(x) − Block_k(x) | ≤ ε_k(x) (e^{L_k} − 1) / L_k.

*Proof.* Let z(u) = x + u f_k(x), so z(1) = Block_k(x). For the flow, δ = y − z has δ' = [f_k(y) − f_k(z)] + [f_k(z) − f_k(x)], hence
|δ'| ≤ L_k |δ| + ε_k(x) and Gronwall gives the bound at u = 1. For Euler steps, δ_{j+1} = δ_j + (f_k(y_j) − f_k(x)) / m gives
|δ_{j+1}| ≤ (1 + L_k/m) |δ_j| + ε_k(x)/m, so |δ_m| ≤ ε_k(x) ((1 + L_k/m)^m − 1) / L_k ≤ the same bound. ∎

**Theorem 8.** Run the K-step thermalized network c and the process c̃ that follows the exact flow inside every block, with the same OU
kernels (factors a_k) after blocks 1..K−1 and the same noise. Then, with a_K = 1,

    | c_K − c̃_K | ≤ Σ_k ε_k(c̃_{k−1}) (e^{L_k} − 1)/L_k · a_k Π_{j>k} (1 + L_j) a_j.

So the K-step network with kernels is the solution of the SDE with kernels at the block times if the fixed-clock flow matching loss is zero
on the states it visits, and friction (a_j < 1) damps what is left of the error.

*Proof.* Couple the two processes by the same ξ. An OU kernel maps a difference d to a_k d. One block adds at most the bound of Lemma 8a at
c̃_{k−1} and multiplies the old difference by at most 1 + L_k. Iterate. ∎

*Consequences.* (i) For the class token with fixed keys / values and an injective G_τ the minimiser is known in closed form (exact_flow.py);
there the network is its own flow and 24 steps give what 12 steps give. (ii) For all tokens the residual is a property of the weights, and
only training can lower it. (iii) If kernels act inside a block as well, the velocity must be constant along segments that start from
thermalized states, so the loss has to be evaluated there (noise-aware flow matching).

*Check (ViT-B/16, 2,500 images per set, temperature refitted for every step number; substep.py).* Every block split into m equal Euler steps with
the clock held, accuracy on test | mean of the five shift sets, and NLL of the shift sets:

| Network | 12 steps | 24 steps | 48 steps |
|---|---|---|---|
| network | 82.24 \| 48.27, 2.5442 | 78.64 \| 45.15, 2.7762 | 73.88 \| 40.41, 3.1416 |
| no FM + drop-path (r2) | 83.24 \| 48.80, 2.4946 | 81.28 \| 47.22, 2.6260 | 79.16 \| 44.71, 2.8406 |
| FM, interpolated clock + drop-path (r3) | 82.96 \| 48.32, 2.5344 | 80.44 \| 47.33, 2.6303 | 77.16 \| 44.03, 2.9365 |
| FM, fixed clock + drop-path (r6) | 82.92 \| 49.20, 2.4760 | 82.80 \| 50.24, 2.4588 | 82.12 \| 49.74, 2.5235 |

The relative velocity change at mid-segment (why_fm.py) is 0.48, 0.45, 0.60 and 0.33 in the same order.

*Not claimed.* Theorem 8 is about the distance to the SDE. It does not say that a smaller distance lowers the NLL; that is measured separately
(compile_eval.py: FM fixed clock against no FM at the same training budget).

## What is not claimed

- The real token law is not Gaussian: the measured spread of M_k on training images is about 6 times the Gaussian
  value. The OU kernel keeps its mean and covariance (Theorem 1a), not the whole law. The Gibbs kernel keeps the
  fitted class mixture exactly.
- With an environment, the thermalized token is decorrelated from the patches. The training law of c_k⁻ is therefore
  close to π_k but not exactly equal to it; this is measured, not assumed.
- Temperature scaling cannot change the ranking of predictions. The measured gains of the thermalized readout beyond
  an oracle (per-dataset) temperature come from ranking changes, which this theory does not predict.
