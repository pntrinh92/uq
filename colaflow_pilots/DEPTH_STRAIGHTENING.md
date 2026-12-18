# Depth straightening: improving a pretrained ViT by straightening its own continuous-depth completion

Status: 2026-12-11. The controls R1 and R2 (section 5) are still running. Every number here comes from a script in
`colaflow_pilots/` or `imagenet_ladder/`; section 6 lists the commands.

## 1. The method in one paragraph

A ViT is a sequence of residual updates `s_{k+1} = s_k + f_k(s_k)`, k = 0..11. Its **continuous-depth completion**
is the vector field

    F(x, t) = 12 * ( Block_{W(t)}(x) - x ),       W(t) = linear interpolation of the block weights between knots k/12.

At t = k/12 the field is block k, so 12 Euler steps of F reproduce the ViT exactly. The completion adds no
parameters (W(t) is built from the existing blocks). Stepping it more finely (24, 48 steps) gives a network the
ViT has never been, and on a pretrained ViT this network is bad (section 4): the completion is strongly curved.

**Depth straightening** fine-tunes the completion, without labels, so that:
- (a) its native 12-step map still matches the teacher (the rollout state + KL terms), and
- (b) the teacher's own piecewise-linear residual path `x_k(u) = s_k + u Δ_k` (Δ_k = s_{k+1} − s_k, u ∈ [0, 1])
  is, as nearly as possible, a flow line of the field. This is flow matching on the secants, with target velocity
  `v_k = 12 Δ_k`.

At test time the network is still the ViT architecture: same parameter count (if R1 holds), same FLOPs at 12 steps.

## 2. What the objective is, exactly

Notation: h = 1/12, t_k = k h, `r_k = F(s_k, t_k) − v_k` (misfit at the block point), and the secant material
derivative

    D̃_k(u) = ∂_t F(x_k(u), t_k + u h) + J_x F(x_k(u), t_k + u h) · v_k.

**Proposition 1 (FM on secants = knot fidelity + curvature).** For every k and u ∈ [0, 1],

    F(x_k(u), t_k + u h) − v_k = r_k + h ∫_0^u D̃_k(u') du'.

So the flow-matching residual is exactly the block-point misfit plus the accumulated curvature along the secant.

*Proof.* `d/du F(x_k(u), t_k + u h) = J_x F · Δ_k + h ∂_t F = h D̃_k(u)`, since Δ_k = h v_k. Integrate from 0 to u. ∎

*Consequence.* Let F be C² and suppose the knot misfit is zero, r_k = 0. Then, with u ~ U[0, 1], the expected squared
residual on segment k is

    (h²/3) ‖D(s_k, t_k)‖² + O(h³),

where D = ∂_t F + J_x F · F is the material derivative, i.e. the acceleration ẍ of trajectories. This is a
second-order (K = 2) trajectory-regularity penalty in the sense of Kelly et al. 2020 ("Learning differential equations
that are easy to solve"). Here it is evaluated on the teacher's states, not on the model's own trajectory, and it is
applied to a pretrained network rather than a neural ODE trained from scratch. (The code normalizes the residual
per channel by v_sigma, which only changes the metric.)

**Proposition 2 (refinement invariance).** Suppose that on every segment F(x_k(u), t_k + u h) = v_k for all
u ∈ [0, 1). Then Euler with 12m steps, for any m ≥ 1, started at s_0, returns the teacher's states s_k at every knot.

*Proof.* Within segment k, the substeps start at s_k and evaluate F at u = j/m, j = 0..m−1, all in [0, 1). Each
evaluation returns v_k, so the substeps move along the secant and land on s_{k+1} after m steps. Induct on k. ∎

So a perfectly straightened completion is the teacher at every resolution 12m. The teacher's own completion is
far from this (section 4).

**Proposition 3 (the corners cannot be removed by a field continuous in t).** Our F is continuous in (x, t), because
W(t) is piecewise linear. If the flow-matching loss is zero, then by continuity F(s_{k+1}, t_{k+1}) = v_k (the end of
segment k) and also = v_{k+1} (the start of segment k+1). So Δ_k = Δ_{k+1} for every k: the teacher's whole path
would have to be one straight line. It is not; the measured block curvature ‖J_f f‖/‖f‖ is 0.3–3.2.

Hence the minimum of the straightening loss is strictly positive. The objective is a genuine trade-off: straighten
the interiors of the segments, keep the corners at the knots (the teacher's real direction changes), and keep the
12-step map faithful through the rollout terms. Nothing forces the result to equal the teacher at 12 steps. Whether
the trade-off moves the 12-step predictions in a *useful* direction is an empirical question (sections 3 and 5).

**Global error (standard, Hairer–Nørsett–Wanner II.8).** For a C² field, Euler with step h has global error
`h e(1) + O(h²)`, with `e(1) = −½ ∫_0^1 Φ(1, s) D(x(s), s) ds`, where Φ is the variational flow. Our F is C² in t only
between knots, so this applies on grids that contain the knots (n ∈ 12ℕ). The gap between the 12-step and 24-step
predictions is therefore a direct readout of the curvature D, transported to the output. That is how section 4
measures straightness.

## 3. Main result: the straightened ViT beats the teacher (ImageNet, label-free, same FLOPs)

ImageNet, ViT-B/16 (orig_in21k_ft_in1k). E12i = depth straightening with adaLN time conditioning (the run that
exists). 10k-image test subset; shift = 20k images (gaussian noise, blur, contrast, JPEG). Temperatures are fitted on
calB by NLL (`ts_compare.py`).

| model (12 steps = ViT FLOPs) | T | test acc | NLL | ECE | shift acc | NLL | ECE |
|---|---|---|---|---|---|---|---|
| teacher ViT | 1 | 81.72 | 0.6931 | 3.79 | 67.05 | 1.4014 | 6.30 |
| teacher ViT + temperature scaling | 1.072 | 81.72 | 0.6905 | 2.67 | 67.05 | 1.3971 | 4.50 |
| straightened (E12i) | 1 | 81.81 | 0.6681 | 2.62 | 67.77 | 1.3401 | 3.41 |
| straightened + temperature scaling | 1.016 | 81.81 | 0.6683 | 2.25 | 67.77 | 1.3415 | 3.10 |

- The shift-accuracy gain is +0.72 (McNemar p = 2e-5); the test-accuracy gain is not significant (p = 0.66).
- OOD AUROC (entropy) is tied: mean 91.59 vs 91.52. ImageNet-O falls 1.5, DTD rises 1.2.
- The 10k-step snapshot is worse than the teacher. The gain appears only once the cosine schedule has annealed.

CIFAR-10 (ViT-B fine-tuned on CIFAR-10):
- In distribution the straightened model beats teacher+TS: NLL 0.0386 vs 0.0430, ECE 0.42 vs 0.50.
- On CIFAR-C it loses: 91.05 vs 91.99. The whole loss is on the pixel-noise corruptions (gaussian −6, impulse −5,
  shot −3).

## 4. Mechanism: the teacher's completion is curved, and straightening removes it

`save_init_net.py` + `resolution_eval.py`. The same network is evaluated at 12, 24 and 48 Euler steps. "Teacher
completion" is the field at initialization; its 12-step output is the ViT itself.

CIFAR-10:

| | 12 steps | 24 steps | 48 steps | median test sKL(12‖24) |
|---|---|---|---|---|
| teacher completion: acc | 98.78 | 96.06 | 85.24 | 3.97e-3 |
| teacher completion: CIFAR-C acc | 91.99 | 80.00 | 60.95 | |
| straightened E12i: acc | 98.83 | 98.56 | 98.19 | 2.18e-5 |
| straightened E12i: CIFAR-C acc | 91.05 | 87.03 | 84.01 | |

ImageNet (10k test, 20k shift):

| | 12 steps | 24 steps | median test sKL(12‖24) |
|---|---|---|---|
| teacher completion: acc / shift acc | 81.71 / 67.02 | 71.58 / 44.89 | 1.21e-1 |
| straightened E12i: acc / shift acc | 81.81 / 67.77 | 79.25 / 61.78 | 1.90e-2 |
| straightened, multi-resolution fine-tune (ms): acc / shift acc | 81.84 / 67.07 | 81.74 / 67.20 | 4.70e-3 |

Straightening shrinks the refinement gap by about 180× on CIFAR-10 test data and 6–26× on ImageNet. On corrupted
inputs it shrinks much less (shift sKL is about 10× the test sKL): straightness learned on clean images transfers
only partly off-distribution.

Note the ms row. Training the 24-step rollout explicitly makes the field more refinement-invariant, but it gives
back most of the shift-accuracy gain at 12 steps (67.07 vs 67.77). Maximal straightness is therefore not the same
thing as maximal 12-step quality. The useful regime is the trade-off of Proposition 3.

(A random-ODE Laplace readout was tried on ImageNet on 12-11 and dropped from the method; the numbers are in
`results/laplace_mc_in_init_in_e12i_imagenet.json`.)

## 5. Controls

CIFAR-10 controls (done 12-11). Both use the same 30-epoch recipe and report the last-epoch checkpoint; best-held-out
selection returned the initialization for both. Columns are test acc / NLL / ECE, then CIFAR-C acc / NLL / ECE, then
mean OOD AUROC (entropy).

| model | test | CIFAR-C | OOD | 24-step acc |
|---|---|---|---|---|
| teacher | 98.79 / 0.0444 / 0.63 | 91.99 / 0.3119 / 4.32 | 99.28 | (completion: 96.06) |
| straightened E12i (FM + rollout, adaLN in t) | 98.83 / 0.0386 / 0.42 | 91.05 / 0.3067 / 3.53 | 99.13 | 98.56 |
| R1: same, adaLN frozen (pure weight interpolation) | 98.23 / 0.0623 / 0.82 | 85.94 / 0.5587 / 8.16 | 97.92 | 96.02 |
| R2: drop-path 0.1 self-distillation, no FM | 98.27 / 0.0593 / 0.82 | 87.72 / 0.5249 / 8.05 | 97.13 | 96.98 |

Conclusions:
- Generic fine-tuning with noise does not reproduce the gain (R2 is worse than the teacher everywhere).
- Straightening needs the time conditioning during training. With weights interpolated alone (R1), the field does not
  become straight (24 steps: 96.02) and the 12-step network degrades.
- The adaLN costs nothing at deployment. At the 12 grid times its shift, scale and gates are constants, so they fold
  into the LayerNorm affine (hence into qkv and fc1) and into proj and fc2. The straightened 12-step network is
  therefore exactly a ViT-B with new weights: 86M parameters, the same FLOPs. This is algebra only; it has not yet
  been checked numerically.
- Pixel-noise robustness on CIFAR-C is fragile under any fine-tune: on gaussian noise the teacher scores 86.1, E12i
  80.0, R2 52.1 and R1 47.0.

ImageNet controls `in_r1_noada` and `in_r2_sd` are still running.

## 5b. Original control plan

| control | what changes | question it answers |
|---|---|---|
| R1 `ode_exp12i_noada` (C10) / `in_r1_noada` (ImageNet) | adaLN and t-MLP frozen at the identity: zero new parameters | does straightening alone, with the pure ViT completion, give the gain? |
| R2 `sd_dp01` (C10) / `in_r2_sd` (ImageNet) | no flow matching; drop-path 0.1 self-distillation, same steps and schedule | is the gain just "fine-tune with noise, then anneal the LR"? |

The claim stands only if R1 ≈ E12i and R1 > R2 on ImageNet NLL/ECE and shift accuracy. If R2 matches R1, the honest
conclusion is that the gain is generic self-distillation, and straightening contributes only refinement invariance.

## 6. Reproduce

    LADDER=<cifar10|imagenet> python colaflow_pilots/save_init_net.py <out.pt>
    bash colaflow_pilots/run_resolution_eval.sh <ladder> <ckpt> <tag> 12,24,48
    LADDER=<ladder> python colaflow_pilots/resolution_eval.py --analyze <tag>
    LADDER=<ladder> python colaflow_pilots/ts_compare.py <tag> [<tag> ...]
    bash imagenet_ladder/run_controls_imagenet.sh <tag>          # R1 / R2 env switches: see the script header
