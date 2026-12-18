"""Train the depth flow together with its marginal-preserving noise (2026-12-12).

State noise at the block times: the Ornstein-Uhlenbeck kernel OU_c of sde_uq.py towards the teacher marginal
N(mu_k(pos), Sigma_k), level c (isotropic noise, unit = mean eigenvalue). It keeps mean and covariance of p_k for every c,
so the states the field sees in an SDE rollout have the law it is trained on.
  FM clean   F(x_u, t_u)      -> v_k        on the secants (CoDeS)
  FM noisy   F(OU_c(s_k), t_k) -> v_k + 12 (s_k - OU_c(s_k)) * DENOISE    simulation-free; DENOISE=1: the step lands on E[s_{k+1} | noisy]
  rollout    12 steps, OU_c after steps 1..11 (c = 0 for a fraction P_CLEAN of the images): state error + LAM_KL * KL
Switches: NO_FM=1 (rollout terms only), DROPPATH=p (stochastic depth instead of / on top of OU), C_MAX, TDROP=p (KL target = the teacher with
dropout p, one fresh mask per image and step: the minimizer of the mean KL is the mean over masks, i.e. the Bayesian model average).
CLK=u_max: random clock. Block k of a rollout is evaluated at t = (k + u_k)/12, u_k = u_max * Beta(1/2, 1/2), one draw per batch (all u_k = 0 with probability
CLK_P0); the state is still x_k and the step still 1/12. The secant velocity is constant inside a block, so an exact field gives the same output for
every clock: the spread over clocks is fitting error only. Half of the FM images then use the pair (state s_k, clock u).
SPLIT=p: with probability p a rollout runs on a refined grid (half the images, same cost): every block (2/3 of these batches) or a random half of the
blocks is split at u_k ~ U(0.35, 0.65) into two Euler steps. The grid always contains the block times, where the states are matched to the teacher.
FMFIX=1: conflict-free flow matching. The piecewise linear path of a ViT has a velocity jump at every block time, so a field that is continuous in t can only learn the
average of the two velocities there (and leaves the 12-step solution). With FMFIX the clock stays at the start of the block, F(s_k + u d_k, t_k) -> 12 d_k: the target is
unique, the 12-step solution is compatible with zero loss, and zero loss makes every sub-stepping of a block exact.
Usage: python train_sde.py <tag> <steps>   env: SDE_INIT, SDE_LR, SDE_C_MAX, SDE_P_CLEAN, SDE_NO_FM, SDE_DROPPATH, SDE_DENOISE, SDE_SEED, SDE_EMA (decay; 0 = off)
"""
import json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "imagenet_ladder"))
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import get_npy, load_fm, readout, val_split
E = lambda k, v: type(v)(os.environ.get(k, v))
TAG, STEPS = sys.argv[1], int(sys.argv[2]); STOP = E("SDE_STOP", STEPS)   # SDE_STOP: end early on the schedule of STEPS (for comparisons with a snapshot)
INIT, LR, C_MAX, P_CLEAN = E("SDE_INIT", ""), E("SDE_LR", 3e-5), E("SDE_C_MAX", 0.01), E("SDE_P_CLEAN", 0.25)
NO_FM, DP, DEN, SEED = E("SDE_NO_FM", 0), E("SDE_DROPPATH", 0.0), E("SDE_DENOISE", 1), E("SDE_SEED", 0)
NFM, NROLL, LAM_KL, LAM_ST = E("SDE_NFM", 32), E("SDE_NROLL", 64), E("SDE_LAM_KL", 0.1), E("SDE_LAM_STATE", 1.0)
FMFIX = E("SDE_FMFIX", 0)
TDROP, CLK, CLK_P0, SPLIT = E("SDE_TDROP", 0.0), E("SDE_CLK", 0.0), E("SDE_CLK_P0", 0.25), E("SDE_SPLIT", 0.0)
CK = "/data/trinhpn/uq_ckpt/imagenet"; OUT = f"{CK}/{TAG}_flownet.pt"
assert not os.path.exists(OUT), f"{OUT} exists: use a new tag"
torch.cuda.set_per_process_memory_fraction(E("SDE_MEM", 0.2)); torch.manual_seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = True
dev, K, d = torch.device("cuda"), 12, 768
cf.DROPPATH = DP
vit = cf.load_models(dev).eval(); net = cf.new_net(vit, dev)
if TDROP > 0:
    vit_d = load_fm(dev, proj_drop_rate=TDROP).requires_grad_(False)
    for mod in vit_d.modules():
        if isinstance(mod, torch.nn.Dropout) and mod.p > 0: mod.train()
pool = cf.X0Pool("train,train2,train3a,train3b,train3c".split(",")); n = len(pool)
mu_v, sg_v, sg_s = cf.velocity_stats(vit, pool, dev); net.v_mu.copy_(mu_v); net.v_sigma.copy_(sg_v)
if INIT:
    sd = torch.load(INIT, map_location=dev); net.load_state_dict(sd); net.v_mu.copy_(mu_v); net.v_sigma.copy_(sg_v)
st = torch.load(f"{CK}/uqnew/sde/stats_vit_n12.pt", map_location=dev)   # teacher marginals after blocks 1..12
MU, LAM, V = st["mu"], st["lam"], st["V"]; LREF = LAM.mean(-1, keepdim=True)


def ou(x, k, c):
    """OU_c at block time k+1 (state after step k); c: (B,)"""
    with torch.autocast("cuda", enabled=False):
        r = x.float() - MU[k]; out = []
        for j, q in enumerate((r[:, :1], r[:, 1:])):
            a = torch.exp(-0.5 * c[:, None, None] * LREF[k, j] / LAM[k, j]); y = q @ V[k, j]
            out.append((a * y + ((1 - a ** 2) * LAM[k, j]).clamp_min(0).sqrt() * torch.randn_like(y)) @ V[k, j].T)
        return MU[k] + torch.cat(out, 1)


params = [p for p in net.parameters() if p.requires_grad]
EMA = E("SDE_EMA", 0.0); ema = [p.detach().clone() for p in params] if EMA > 0 else None   # optional weight EMA, saved beside the last iterate


def save_ema(path):
    sd = {k: v.clone() for k, v in net.state_dict().items()}
    for k, e in zip([k for k, p in net.named_parameters() if p.requires_grad], ema): sd[k] = e.clone()
    torch.save(sd, path)


opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, fused=True)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
rng = np.random.default_rng([SEED, 77]); net.train(); t0 = time.time()
from concurrent.futures import ThreadPoolExecutor
ex = ThreadPoolExecutor(4); draw = lambda: pool[np.sort(rng.choice(n, NFM + NROLL, replace=False))]
idxs = lambda: np.sort(rng.choice(n, NFM + NROLL, replace=False)); fut = [ex.submit(pool.__getitem__, idxs()) for _ in range(4)]
print(f"[{TAG}] init {INIT or 'ViT'}, steps {STEPS}, lr {LR}, c_max {C_MAX}, p_clean {P_CLEAN}, no_fm {NO_FM}, droppath {DP}, denoise {DEN}, teacher dropout {TDROP}, lam_kl {LAM_KL}, clock {CLK}, split {SPLIT}, fixed-clock fm {FMFIX}, {n} images", flush=True)
log = []
for step in range(STOP + 1):
    x0 = torch.from_numpy(fut.pop(0).result()); fut.append(ex.submit(pool.__getitem__, idxs()))
    x0 = x0[torch.randperm(len(x0))].to(dev, non_blocking=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        s = cf.teacher_states(vit, x0)
        fm = fmn = torch.zeros((), device=dev)
        if not NO_FM:
            kap = torch.randint(0, K, (NFM,), device=dev); u = torch.rand(NFM, device=dev); ar = torch.arange(NFM, device=dev)
            S = torch.stack([a[:NFM] for a in s], 1).float(); sk, sk1 = S[ar, kap], S[ar, kap + 1]; v = K * (sk1 - sk); del S
            sig, m = net.v_sigma[kap][:, None], net.v_mu[kap][:, None]
            keep = cf.DROPPATH; cf.DROPPATH = 0.0   # FM itself without stochastic depth
            us = u
            if CLK > 0: h = torch.rand(NFM, device=dev) < 0.5; u = torch.where(h, CLK * torch.sin(0.5 * math.pi * u) ** 2, u); us = torch.where(h, torch.zeros_like(us), us)   # us: position on the secant, u: clock
            fm = ((net.raw(sk + us[:, None, None] * (sk1 - sk), (kap if FMFIX else kap + u) / K).float() - (v - m) / sig) ** 2).mean()
            if C_MAX > 0:
                kn = int(rng.integers(1, K)); sn = s[kn][:NFM].float(); vn = K * (s[kn + 1][:NFM].float() - sn)
                xn = ou(sn, kn - 1, C_MAX * torch.rand(NFM, device=dev)); sg = net.v_sigma[kn]
                fmn = ((net(xn, torch.full((NFM,), kn / K, device=dev)).float() - vn - DEN * K * (sn - xn)) / sg).pow(2).mean()
            cf.DROPPATH = keep
        split = np.zeros(K); B = NROLL; end = NFM + NROLL
        if rng.random() < SPLIT:
            split = rng.uniform(0.35, 0.65, K) * ((rng.random(K) < 0.5) if rng.random() < 1 / 3 else 1.0); B = NROLL // 2; end = NFM + B
        c = C_MAX * torch.rand(B, device=dev) * (torch.rand(B, device=dev) > P_CLEAN)
        x, stl = s[0][NFM:end].float(), 0.0
        clk = CLK * rng.beta(0.5, 0.5, K) * (rng.random() > CLK_P0)   # arcsine law: the whole range, most mass at 0 and u_max
        for k in range(K):
            f = float(split[k])
            if f > 0:
                x = x + net(x, torch.full((B,), k / K, device=dev)) * f / K
                x = x + net(x, torch.full((B,), (k + f) / K, device=dev)) * (1 - f) / K
            else: x = x + net(x, torch.full((B,), float(k + clk[k]) / K, device=dev)) / K
            stl = stl + (((x.float() - s[k + 1][NFM:end].float()) / sg_s[k]) ** 2).mean() / K
            if k < K - 1 and C_MAX > 0: x = ou(x, k, c)
        sT = s[-1][NFM:end]
        if TDROP > 0:
            with torch.no_grad():
                sT = s[0][NFM:end]
                for blk in vit_d.blocks: sT = blk(sT)
        lq, lp = F.log_softmax(readout(vit, x)[1].float(), -1), F.log_softmax(readout(vit, sT)[1].float(), -1)
        kl = F.kl_div(lq, lp, log_target=True, reduction="batchmean")
        loss = fm + fmn + LAM_ST * stl + LAM_KL * kl
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
    if ema is not None:
        with torch.no_grad(): torch._foreach_lerp_(ema, params, 1 - min(EMA, (step + 1) / (step + 10)))
    if step % 200 == 0:
        r = dict(step=step, nfe=12 + int((split > 0).sum()), fm=float(fm), fm_noisy=float(fmn), state=float(stl), kl=float(kl), sec=round(time.time() - t0)); log.append(r); print(r, flush=True)
    if step and step % 5000 == 0 and step < STOP: 
        torch.save(net.state_dict(), f"{CK}/{TAG}_step{step}_flownet.pt")
        if ema is not None: save_ema(f"{CK}/{TAG}_step{step}_ema_flownet.pt")
if ema is not None: save_ema(f"{CK}/{TAG}_ema_flownet.pt")
torch.save(net.state_dict(), OUT); json.dump(log, open(f"{CK}/uqnew/train_{TAG}.json", "w"))
print("TRAIN_SDE_DONE", flush=True)
