"""Compile all 12 ViT-B/16 blocks on CIFAR under DIRECTOR's training setting (2026-11-26).

Goal: a like-for-like comparison with DIRECTOR's large-scale experiment (arXiv 2602.08920, Table 6:
ViT-B-16 fine-tuned on CIFAR-10, full reconfiguration, 97.17% acc, ECE 1.61). Their ViT-B code is not
released, so the recipe below is taken from the released CIFAR code (TransDiff/CIFAR main.py,
train.py, README commands) and the paper's Table "Hyperparameters for unified transition model":

  data       45k train images, RandomCrop(32, padding=4) + horizontal flip per image, then our
             32 -> 224 bicubic upsampling; 5k held-out images for model selection
  budget     100 epochs, batch 128, drop_last (351 steps per epoch, 35,100 steps)
  optimizer  Adam, betas (0.9, 0.999), weight decay 5e-5 (README commands; the paper table says 1e-5)
  schedule   GradualWarmupScheduler(5 epochs) + CosineAnnealingLR(T_max=100, eta_min=1e-5), stepped
             once per epoch; the exact per-epoch values (epoch 0 runs at lr 0, as in their code) are
             read from director_lr_per_epoch.json, produced by their scheduler classes
  selection  checkpoint with the best held-out accuracy (their best_acc_net); the last one is kept too

Two losses (DIR_LOSS), everything else identical:
  director   0.8 * L_mean + 0.2 * CE(rollout logits, label)       (their lambda_mean, lambda_ce for ViT)
             L_mean: one-step teacher-forced prediction s_k + dt F(s_k, t_k) vs s_{k+1}, squared error in
             per-channel normalized units, one random k per image (an unbiased estimate of their
             average over k; raw MSE would be dominated by ViT-B's few huge residual channels)
  ours       our compile_flow.py objective: flow matching on interpolants + lam_state * rollout state
             error + lam_KL * KL(FM logits || rollout logits); no labels
  ours_ce    (2026-11-27) ours + DIR_LAM_CE (default 0.3, as ImageNet ode8_main_ce) * CE(rollout logits,
             label), under the same rollout ramp: the same information as DIRECTOR (teacher + labels), so
             ours_ce vs director differs only in how the teacher's trajectory is matched
  ours_end   (2026-12-05) endpoints only: the rollout starts at the teacher's s_0 (as always) and only its end
             is matched, lam_state * final-state error + lam_KL * KL(FM logits || rollout logits); no flow
             matching, no intermediate states, so the field may take its own path from s_0 to s_12. The
             rollout terms are on from step 0 (nothing else to warm up).
  ours_fmend (2026-12-05) control: flow matching on interpolants (teacher-forced velocities of every block)
             + the endpoint terms of ours_end, i.e. "ours" without the 11 intermediate rollout states

Straight-flow variants (2026-12-06), after Gong et al., "Layer Compression of Deep Networks with Straight Flows"
(AAAI-24). One straight line s_0 -> s_12 for all of t in [0, 1] (no block-indexed path); the per-block velocity
statistics v_mu/v_sigma are replaced by those of s_12 - s_0 (the same row for every t). Goal (the user's): accuracy
comparable to the ViT at comparable FLOPs, i.e. 2 Euler steps x 6 DiT blocks ~ 12 ViT blocks; checkpoints are
selected on held-out accuracy at DIR_SELECT_STEPS (default 2) Euler steps.
  straight         stage 1: flow matching on y_t = (1 - t) s_0 + t s_12, target s_12 - s_0, t ~ U(0, 1); no labels
  straight_reflow  stage 2 (online ReFlow): the same loss with s_12 replaced by the stage-1 flow's own Euler output
                   (DIR_REFLOW_STEPS steps, frozen copy loaded from DIR_REFLOW_FROM); field initialized from DIR_INIT
  straight_kd      stage 3: roll out DIR_KD_STEPS Euler steps (with gradient), then DIR_KD_KL * KL(FM || flow logits)
                   + DIR_KD_CE * CE(flow logits, label); field initialized from DIR_INIT. The paper also fine-tunes
                   the tokenizer and head; here they stay frozen (shared with the FM), as in every other variant.
  lft_fw           (2026-12-07) Flow Walking of the Latent Flow Transformer (Wu et al., arXiv 2505.14513, Alg. 2;
                   ported from the unofficial github itz-sayak/Latent-Flow-Transformer): from s_0, LFT_K midpoint
                   steps on a random sorted time grid 0 < t_1 < ... < t_{K-1} < 1, loss = error of the end state
                   vs s_12. Deviation: the error is in per-channel normalized units (state_sigma), as every other
                   state loss here, not raw MSE (ViT-B's few huge residual channels would dominate it). No labels.
  lft_hybrid       lft_fw + LFT_ALPHA * straight flow matching (their Eq. 9), t ~ U(0, 1)
  LFT variants are evaluated and selected with the midpoint integrator (DIR_SELECT_STEPS defaults to LFT_K);
  with COMPILE_DEPTH=2, LFT_K=3 midpoint steps = 12 DiT-block evaluations, i.e. the ViT's FLOPs.
  Stages 2-3 use DIR_SCHED=cosine: epoch 0 at a tenth of DIR_LR_PEAK, then cosine to 1e-6 over DIR_EPOCHS.
  DIR_T0_FRAC pins that fraction of the flow-matching samples at t = 0 (see the note at its definition: with plain
  t ~ U(0, 1) the field reads the target off the interpolant and never learns the map at t = 0).

Time-routed experts (2026-12-10; COMPILE_EXPERTS=E, see compile_flow.TimeExpertFlowNet): the field is
F(x, t) = 12 (Expert_e(x, t) - x), e = group of block floor(12 t); E experts (one ViT block + adaLN each) for E
contiguous block groups chosen by a DP on the blocks' symmetry-invariant similarity, each initialized from its
group's medoid block. 12 Euler steps = 12 expert-block evaluations = the ViT's FLOPs for every E (E = 12 is the ViT
itself at initialization). COMPILE_EXPERT_INTERP=1: InterpExpertFlowNet, the experts' weights interpolated linearly in t
between knots at their init blocks, so F is continuous in t (same FLOPs). Any DIR_LOSS applies unchanged (run with "ours"); the merged field is evaluated before
training (log entry epoch -1) and selected on held-out accuracy at 12 Euler steps like the other "ours" runs.

Deviations from DIRECTOR (stated, not hidden): our transition field (FlowNet, 6 DiT blocks, 66M
parameters) instead of their unpublished ViT-B transition model (the paper gives 50M in total);
deterministic Euler rollout (their CE rollout samples mean + std * noise); patch embedding, final norm
and head stay frozen (theirs are trainable); gradient-norm clipping at 1.0 (theirs has none) as a
safeguard at lr 1e-3.

Usage (LADDER=cifar10|cifar100, COMPILE_TAG, COMPILE_FROM=0, DIR_LOSS=director|ours|ours_ce|ours_end|ours_fmend,
       DIR_CKPT_DIR: optional checkpoint folder instead of <WORK>/<ladder>/ckpt):
  python compile_director.py train
Afterwards `compile_flow.py final|sweep|rollout` and `ladder_eval.py <tag>` use <tag>_flownet.pt.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder"))
sys.path.insert(0, HERE)
from compile_flow import (CKPT, EXPERT_INTERP, EXPERTS, K0, LAM_KL, N_BLOCKS, ROLL_MULTI, TAG, FlowNet,  # noqa: E402
                          InterpExpertFlowNet, TimeExpertFlowNet,
                          block_similarity, euler_rollout, expert_groups, fidelity, load_models, midpoint_rollout,
                          teacher_states, velocity_stats)
from inl_common import embed, get_npy, pick_gpu, readout, save_json, val_split  # noqa: E402
CKPT = os.environ.get("DIR_CKPT_DIR") or CKPT   # /ephemeral is nearly full (2026-12-05)
from cifar_prepare import splits, to_input  # noqa: E402

LOSS = os.environ.get("DIR_LOSS", "director")
EPOCHS = int(os.environ.get("DIR_EPOCHS", "100"))
BATCH = 128
MICRO = int(os.environ.get("DIR_MICRO", "32"))       # gradient accumulation only (memory); same update
WD = float(os.environ.get("DIR_WD", "5e-5"))
LAM_MEAN, LAM_CE = 0.8, 0.2
LAM_STATE = 1.0
LAM_CE_OURS = float(os.environ.get("DIR_LAM_CE", "0.3"))   # "ours_ce" only
ROLLOUT_START = int(os.environ.get("COMPILE_ROLLOUT_START", "1000"))   # "ours" only (compile_flow default)
LRS = json.load(open(os.path.join(HERE, "director_lr_per_epoch.json")))
if os.environ.get("DIR_SCHED", "director") == "cosine":   # stages 2-3 of the straight flow (fine-tuning)
    _peak = float(os.environ.get("DIR_LR_PEAK", "1e-4"))
    LRS = [(0.1 if e == 0 else 1.0) * _peak * 0.5 * (1 + math.cos(math.pi * e / EPOCHS)) + 1e-6
           for e in range(EPOCHS)]   # epoch 0 at a tenth of the peak (fresh Adam state on a trained field)
if os.environ.get("DIR_LR_CONST"):   # smoke tests only: constant lr instead of DIRECTOR's schedule
    LRS = [float(os.environ["DIR_LR_CONST"])] * EPOCHS
PRINT_EVERY = int(os.environ.get("DIR_PRINT", "50"))
assert K0 == 0, "DIRECTOR setting = full reconfiguration: set COMPILE_FROM=0"
# 12-11: ours_rollonly = "ours" without flow matching (rollout state + KL terms only, on from step 0): from a
# ViT-initialized field the loss is then zero unless the student is perturbed (COMPILE_DROPPATH), i.e. noisy
# self-distillation, the control for the straightening (flow-matching) term.
assert LOSS in ("director", "ours", "ours_ce", "ours_end", "ours_fmend", "ours_rollonly", "straight", "straight_reflow",
                "straight_kd", "lft_fw", "lft_hybrid"), LOSS
ENDPOINT = LOSS in ("ours_end", "ours_fmend")   # match only the rollout's final state and logits
LFT = LOSS.startswith("lft")
STRAIGHT = LOSS.startswith("straight") or LFT   # one straight line s_0 -> s_12 (shared velocity statistics)
LFT_K = int(os.environ.get("LFT_K", "3"))
LFT_ALPHA = float(os.environ.get("LFT_ALPHA", "0.1")) if LOSS == "lft_hybrid" else 0.0
DIR_INIT = os.environ.get("DIR_INIT", "")
REFLOW_FROM = os.environ.get("DIR_REFLOW_FROM", "") or DIR_INIT
REFLOW_STEPS = int(os.environ.get("DIR_REFLOW_STEPS", "8"))
KD_STEPS = int(os.environ.get("DIR_KD_STEPS", "2"))
KD_KL, KD_CE = float(os.environ.get("DIR_KD_KL", "1.0")), float(os.environ.get("DIR_KD_CE", "1.0"))
SELECT_STEPS = int(os.environ.get("DIR_SELECT_STEPS", str(LFT_K) if LFT else "2"))
EVAL_STEPS = [1, 2, 3, 6] if LFT else [1, 2, 4, 12]   # held-out fidelity logged at these step counts
# Fraction of flow-matching samples pinned at t = 0 (straight, straight_reflow). With t ~ U(0, 1) only (T0_FRAC = 0, the
# first ode_straight run, 12-06), the field learned to read s_12 - s_0 off y_t: normalized FM error 1.16 at t = 0 but
# 0.16 at t = 0.01 and ~0.01 for t >= 0.25, and every Euler rollout was at chance (colaflow_pilots/straight_diag.py).
T0_FRAC = float(os.environ.get("DIR_T0_FRAC", "0"))
assert LOSS != "straight_reflow" or REFLOW_FROM, "straight_reflow needs DIR_REFLOW_FROM or DIR_INIT"
# straight_kd without DIR_INIT = the "standard KD" baseline: the same 2-step weight-shared field trained by KD from the
# ViT-block initialization, with no flow-matching stage.
DT = 1.0 / N_BLOCKS
# Step times exactly as euler_rollout computes them (k * dt in float32), so teacher-forced and rolled-out
# calls of the field see the same t (floor(12 t) picks the per-block velocity statistics).
T_GRID = torch.tensor([k * DT for k in range(N_BLOCKS)], dtype=torch.float32)
# 12-11 (step consistency, see compile_flow.ROLL_MULTI): COMPILE_ROLL_MULTI=12,24 cycles the rollout's Euler step count
# by training step and matches the states at the block times; the held-out eval then also logs those step counts and 48
# (keys *_s24, *_s48). Unset = the 12-step rollout as before.
# Selection (12-11 ~04:50): with ROLL_MULTI the checkpoint is chosen on the MEAN held-out accuracy over 12 steps and the
# HELD_EXTRA step counts (DIR_SELECT_MULTI=0: 12 steps only, the old rule, under which the ms fine-tunes of E12i
# returned their initialization: c100 ode_exp12i_ms best = epoch -1; use <tag>_last for those runs).
assert not ROLL_MULTI or (LOSS in ("ours", "ours_ce", "ours_end", "ours_fmend", "ours_rollonly")
                          and all(m % N_BLOCKS == 0 for m in ROLL_MULTI)), (LOSS, ROLL_MULTI)
HELD_EXTRA = sorted((set(ROLL_MULTI) | {48}) - {N_BLOCKS}) if ROLL_MULTI else []
SELECT_MULTI = bool(ROLL_MULTI) and os.environ.get("DIR_SELECT_MULTI", "1") == "1"


def sel_metric(rec):
    """Held-out selection score of a log record (see SELECT_MULTI)."""
    if not SELECT_MULTI:
        return rec["held_acc"]
    return float(np.mean([rec["held_acc"]] + [rec[f"held_acc_s{n}"] for n in HELD_EXTRA]))


def augment(x, rng):
    """torchvision RandomCrop(32, padding=4) (zero fill) + RandomHorizontalFlip, per image."""
    n = len(x)
    pad = np.zeros((n, 3, 40, 40), np.uint8)
    pad[:, :, 4:36, 4:36] = x
    i, j = rng.integers(0, 9, n), rng.integers(0, 9, n)
    out = np.stack([pad[b, :, i[b]:i[b] + 32, j[b]:j[b] + 32] for b in range(n)])
    flip = rng.random(n) < 0.5
    out[flip] = out[flip][..., ::-1]
    return np.ascontiguousarray(out)


@torch.no_grad()
def straight_stats(vit, x0_all, device, n=2000, bs=50):
    """Per-channel mean and std of s_12 - s_0 over images and tokens (same image sample as velocity_stats)."""
    idx = np.sort(np.random.default_rng(7).choice(len(x0_all), n, replace=False))
    s1 = torch.zeros(768, device=device, dtype=torch.float64)
    s2 = torch.zeros_like(s1)
    count = 0
    for i in range(0, n, bs):
        x0 = torch.from_numpy(np.asarray(x0_all[idx[i:i + bs]], dtype=np.float32)).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = teacher_states(vit, x0)
        v = (s[-1].float() - s[0].float()).double().reshape(-1, 768)
        s1 += v.sum(0)
        s2 += (v ** 2).sum(0)
        count += v.shape[0]
    mu = s1 / count
    sigma = (s2 / count - mu ** 2).clamp_min(1e-8).sqrt()
    return mu.float(), sigma.float()


PREV = None   # straight_reflow: frozen stage-1 flow that generates the reflow targets (set in train())


def lft_walk(net, x0, gen):
    """Flow Walking rollout (LFT Alg. 2): LFT_K midpoint steps on a random sorted grid [0, t_1, ..., 1] per image,
    each field evaluation checkpointed."""
    n = x0.shape[0]
    t_mid = torch.sort(torch.rand(n, LFT_K - 1, device=x0.device, generator=gen), dim=1)[0]
    t_all = torch.cat([torch.zeros(n, 1, device=x0.device), t_mid, torch.ones(n, 1, device=x0.device)], 1)
    f = lambda x_, t_: checkpoint(net, x_, t_, use_reentrant=False)  # noqa: E731
    x = x0
    for i in range(LFT_K):
        t, d = t_all[:, i], (t_all[:, i + 1] - t_all[:, i])
        x = x + d[:, None, None] * f(x + 0.5 * d[:, None, None] * f(x, t), t + 0.5 * d)
    return x


def straight_loss(net, vit, x0, s, lg_t, y, gen, state_sigma):
    """Losses of the straight-flow and LFT variants on one micro-batch (x0 = s_0, s = teacher states)."""
    n = x0.shape[0]
    s0 = s[0].float()
    if LFT:
        xr = lft_walk(net, s0, gen)
        fw = (((xr.float() - s[-1].float()) / state_sigma[-1]) ** 2).mean()
        parts = {"fw": fw.item()}
        loss = fw
        if LFT_ALPHA > 0:
            u = torch.rand(n, device=x0.device, generator=gen)
            yt = s0 + u[:, None, None] * (s[-1].float() - s0)
            target = (s[-1].float() - s0 - net.v_mu[0]) / net.v_sigma[0]
            sfm = ((net.raw(yt, u).float() - target) ** 2).mean()
            loss = loss + LFT_ALPHA * sfm
            parts["sfm"] = sfm.item()
        return loss, parts
    if LOSS == "straight_kd":
        xr, _ = euler_rollout(net, s0, KD_STEPS)
        lg_s = readout(vit, xr)[1].float()
        kl = F.kl_div(F.log_softmax(lg_s, -1), F.log_softmax(lg_t, -1), log_target=True, reduction="batchmean")
        ce = F.cross_entropy(lg_s, y)
        return KD_KL * kl + KD_CE * ce, {"kl": kl.item(), "ce": ce.item()}
    if LOSS == "straight_reflow":
        with torch.no_grad():
            y1 = euler_rollout(PREV, s0, REFLOW_STEPS)[0].float()
    else:
        y1 = s[-1].float()
    u = torch.rand(n, device=x0.device, generator=gen)
    if T0_FRAC > 0:   # pin a fraction of the samples at t = 0, where the target is not readable from the input
        u = torch.where(torch.rand(n, device=x0.device, generator=gen) < T0_FRAC, torch.zeros_like(u), u)
    yt = s0 + u[:, None, None] * (y1 - s0)
    target = (y1 - s0 - net.v_mu[0]) / net.v_sigma[0]
    fm = ((net.raw(yt, u).float() - target) ** 2).mean()
    parts = {"fm": fm.item()}
    if LOSS == "straight_reflow":   # diagnostic: how far the reflow targets are from the FM's s_12
        parts["tgt_err"] = (((y1 - s[-1].float()) / net.v_sigma[0]) ** 2).mean().item()
    return fm, parts


def rollout_ckpt(net, x, n_steps=N_BLOCKS):
    """Euler rollout over all 12 blocks with activation checkpointing per step. n_steps (a multiple of 12, from
    COMPILE_ROLL_MULTI): the returned states are those at the block times (every n_steps/12-th step)."""
    states = []
    dt = 1.0 / n_steps
    for k in range(n_steps):
        t = torch.full((x.shape[0],), k * dt, device=x.device)
        x = x + dt * checkpoint(net, x, t, use_reentrant=False)
        states.append(x)
    r = n_steps // N_BLOCKS
    return x, states[r - 1::r]


def micro_loss(net, vit, img, y, state_sigma, gen, ramp, n_roll=N_BLOCKS):
    """Loss on one micro-batch (already augmented images); returns (loss, parts)."""
    n = img.shape[0]
    if STRAIGHT:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                x0 = embed(vit, img)
                s = teacher_states(vit, x0)
                lg_t = readout(vit, s[-1])[1].float() if LOSS == "straight_kd" else None
            return straight_loss(net, vit, x0, s, lg_t, y, gen, state_sigma)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            x0 = embed(vit, img)
            s = teacher_states(vit, x0)
            lg_t = readout(vit, s[-1])[1].float() if LOSS != "director" else None
            S = torch.stack(s, 1)
            kappa = torch.randint(0, N_BLOCKS, (n,), device=img.device, generator=gen)
            ar = torch.arange(n, device=img.device)
            sk, sk1 = S[ar, kappa].float(), S[ar, kappa + 1].float()
            del S
        parts = {}
        if LOSS == "director":
            pred = sk + DT * net(sk, T_GRID.to(img.device)[kappa])
            l_mean = (((pred.float() - sk1) / state_sigma[kappa][:, None]) ** 2).mean()
            xr, _ = rollout_ckpt(net, x0.float())
            ce = F.cross_entropy(readout(vit, xr)[1].float(), y)
            loss = LAM_MEAN * l_mean + LAM_CE * ce
            parts.update(mean=l_mean.item(), ce=ce.item())
        else:
            if LOSS in ("ours_end", "ours_rollonly"):   # no flow matching
                loss = torch.zeros((), device=img.device)
            else:
                u = torch.rand(n, device=img.device, generator=gen)
                xt = sk + u[:, None, None] * (sk1 - sk)
                target = (N_BLOCKS * (sk1 - sk) - net.v_mu[kappa][:, None]) / net.v_sigma[kappa][:, None]
                fm = ((net.raw(xt, (kappa + u) / N_BLOCKS).float() - target) ** 2).mean()
                loss = fm
                parts["fm"] = fm.item()
            if ramp > 0:
                xr, states = rollout_ckpt(net, x0.float(), n_roll)
                lg_s = readout(vit, xr)[1].float()
                kl = F.kl_div(F.log_softmax(lg_s, -1), F.log_softmax(lg_t, -1), log_target=True,
                              reduction="batchmean")
                st_k = [(((a.float() - b.float()) / state_sigma[k]) ** 2).mean()
                        for k, (a, b) in enumerate(zip(states, s[1:]))]
                st = st_k[-1] if ENDPOINT else torch.stack(st_k).mean()
                loss = loss + ramp * (LAM_KL * kl + LAM_STATE * st)
                parts.update(kl=kl.item(), state=st.item())
                if ENDPOINT:   # diagnostic only: how far the free path is from the teacher's intermediate states
                    parts["state_all"] = torch.stack(st_k).mean().item()
                if LOSS == "ours_ce":
                    ce = F.cross_entropy(lg_s, y)
                    loss = loss + ramp * LAM_CE_OURS * ce
                    parts["ce"] = ce.item()
    return loss, parts


@torch.no_grad()
def heldout_eval(net, vit, device, val_x0, val_y):
    """Agreement with the FM, KL, accuracy on the 5k held-out images (DIRECTOR's validation set)."""
    net.eval()
    res = {}
    # straight variants: every step count in EVAL_STEPS, unsuffixed keys (used for selection) at SELECT_STEPS
    for n_steps in (EVAL_STEPS if STRAIGHT else [None] + HELD_EXTRA):
        outs = []
        for c in range(0, len(val_y), 1000):
            xb = torch.from_numpy(np.asarray(val_x0[c:c + 1000], dtype=np.float32))
            outs.append(fidelity(net, vit, xb, device, n_steps=n_steps, rollout=midpoint_rollout if LFT else None,
                                 labels=torch.from_numpy(val_y[c:c + 1000].astype(np.int64))))
        r = {k: float(np.mean([o[k] for o in outs])) for k in outs[0]}
        if n_steps is None or n_steps == SELECT_STEPS:
            res.update(r)
        if n_steps is not None:
            res.update({f"{k}_s{n_steps}": v for k, v in r.items() if k in ("agree", "acc", "kl")})
    net.train()
    return res


def train():
    device = pick_gpu(min_free_mb=6000)
    vit = load_models(device)
    if EXPERTS:
        groups = expert_groups(block_similarity(vit), EXPERTS)
        net = (InterpExpertFlowNet if EXPERT_INTERP else TimeExpertFlowNet)(EXPERTS).to(device)
        net.init_from_vit(vit, groups)
        print(f"[{TAG}] {EXPERTS} time-routed experts{' (weights interpolated in t)' if EXPERT_INTERP else ''}, groups (first, last, init block; 0-indexed): {groups}", flush=True)
    else:
        net = FlowNet().to(device)
        net.init_from_vit(vit)
    mu, sigma, state_sigma = velocity_stats(vit, get_npy("train_x0"), device)
    if STRAIGHT:   # one straight line s_0 -> s_12: the same velocity statistics at every t
        mu, sigma = (v[None].expand(N_BLOCKS, -1).clone() for v in straight_stats(vit, get_npy("train_x0"), device))
    net.v_mu.copy_(mu)
    net.v_sigma.copy_(sigma)
    if DIR_INIT:   # stages 2-3 of the straight flow: continue from a trained field (buffers included)
        net.load_state_dict(torch.load(DIR_INIT, map_location=device))
        print(f"[{TAG}] initialized from {DIR_INIT}", flush=True)
    if LOSS == "straight_reflow":
        global PREV
        PREV = FlowNet().to(device)
        PREV.load_state_dict(torch.load(REFLOW_FROM, map_location=device))
        PREV.eval().requires_grad_(False)
        print(f"[{TAG}] reflow targets from {REFLOW_FROM}, {REFLOW_STEPS} Euler steps", flush=True)
    (xtr, ytr), _, _ = splits()
    held = np.concatenate([val_split()["calA"], val_split()["calB"]])
    assert held.tolist() == list(range(5000))
    val_x0 = get_npy("val_x0")[:5000]
    val_y = get_npy("val_labels", mmap=False)[:5000]
    steps_per_epoch = int(os.environ.get("DIR_STEPS_PER_EPOCH", len(xtr) // BATCH))   # override: smoke tests only
    print(f"[{TAG}] DIRECTOR setting, loss={LOSS}{f' (lam_ce {LAM_CE_OURS})' if LOSS == 'ours_ce' else ''}, {len(xtr)} train images, {EPOCHS} epochs x {steps_per_epoch} "
          f"steps, batch {BATCH} (micro {MICRO}), Adam wd {WD}, field {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M"
          + (f", rollout step counts {ROLL_MULTI} (held-out also at {HELD_EXTRA})" if ROLL_MULTI else ""), flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=LRS[0], betas=(0.9, 0.999), weight_decay=WD)
    state_path = f"{CKPT}/{TAG}_flownet_state.pt"
    epoch0, step_in0, gstep, log, best = 0, 0, 0, [], -1.0
    if os.path.exists(state_path):
        st0 = torch.load(state_path, map_location=device)
        net.load_state_dict(st0["net"])
        opt.load_state_dict(st0["opt"])
        epoch0, step_in0, gstep, log, best = st0["epoch"], st0["step_in"], st0["gstep"], st0["log"], st0["best"]
        print(f"resumed at epoch {epoch0} step {step_in0} (global {gstep}), best held-out acc {best:.4f}", flush=True)
    ytr_t = torch.from_numpy(ytr.astype(np.int64))
    t0 = time.time()
    if EXPERTS and gstep == 0 and not log:   # the merged ViT before training (E = 12: the ViT itself)
        rec = dict(epoch=-1, step=0, lr=0.0, sec=0.0, groups=groups,
                   **{f"held_{k}": v for k, v in heldout_eval(net, vit, device, val_x0, val_y).items()})
        log.append(rec)
        print(rec, flush=True)
        best = sel_metric(rec)
        torch.save(net.state_dict(), f"{CKPT}/{TAG}_flownet.pt")
        save_json(log, f"compile_train_log_{TAG}.json")
    for epoch in range(epoch0, EPOCHS):
        for g in opt.param_groups:
            g["lr"] = LRS[epoch]
        perm = np.random.default_rng(10_000 + epoch).permutation(len(xtr))
        for si in range(step_in0 if epoch == epoch0 else 0, steps_per_epoch):
            idx = perm[si * BATCH:(si + 1) * BATCH]
            rng = np.random.default_rng([epoch, si])
            gen = torch.Generator(device=device).manual_seed(epoch * 100_000 + si)
            img_all = augment(xtr[idx], rng)
            ramp = 1.0 if LOSS in ("ours_end", "ours_rollonly") else (0.0 if gstep < ROLLOUT_START else min(1.0, (gstep - ROLLOUT_START) / 1000))
            opt.zero_grad(set_to_none=True)
            agg = {}
            for m in range(0, BATCH, MICRO):
                img = to_input(img_all[m:m + MICRO], device)
                y = ytr_t[idx[m:m + MICRO]].to(device)
                loss, parts = micro_loss(net, vit, img, y, state_sigma, gen, ramp,
                                         ROLL_MULTI[gstep % len(ROLL_MULTI)] if ROLL_MULTI else N_BLOCKS)
                (loss * len(y) / BATCH).backward()
                for k, v in parts.items():
                    agg[k] = agg.get(k, 0.0) + v * len(y) / BATCH
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            gstep += 1
            if gstep % PRINT_EVERY == 0:
                print({"epoch": epoch, "step": gstep, "lr": LRS[epoch], **{k: round(v, 5) for k, v in agg.items()},
                       "sec": round(time.time() - t0)}, flush=True)
            if gstep % 200 == 0:
                torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), epoch=epoch, step_in=si + 1,
                                gstep=gstep, log=log, best=best), state_path + ".tmp")
                os.replace(state_path + ".tmp", state_path)
        rec = dict(epoch=epoch, step=gstep, lr=LRS[epoch], sec=time.time() - t0,
                   **{f"held_{k}": v for k, v in heldout_eval(net, vit, device, val_x0, val_y).items()})
        log.append(rec)
        print(rec, flush=True)
        torch.save(net.state_dict(), f"{CKPT}/{TAG}_last_flownet.pt")
        if sel_metric(rec) > best:
            best = sel_metric(rec)
            torch.save(net.state_dict(), f"{CKPT}/{TAG}_flownet.pt")
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), epoch=epoch + 1, step_in=0, gstep=gstep,
                        log=log, best=best), state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
        save_json(log, f"compile_train_log_{TAG}.json")
    print(f"[{TAG}] done: best held-out {'mean acc over ' + str([N_BLOCKS] + HELD_EXTRA) + ' steps' if SELECT_MULTI else 'acc'} "
          f"{best:.4f} (epoch {max(log, key=sel_metric)['epoch']}), last {sel_metric(log[-1]):.4f}", flush=True)


if __name__ == "__main__":
    os.makedirs(CKPT, exist_ok=True)
    if sys.argv[1] == "train":
        train()
