"""Compile the noisy teacher into a depth SDE with antithetic Brownian pairs (2026-12-12).

Every training image of the pair part is rolled out twice, driven by +W and -W (multiplicative noise N(1, p/(1-p)) after attn.proj, the MLP
activation and fc2: the diffusion version of dropout p, the noise the teacher was pre-trained with).
    state loss  on the mean state of the pair (x+ + x-)/2 against the clean teacher state: first-order noise cancels, so the spread of the pair
                is not trained away (a loss on each member would punish its variance)
    KL          KL(teacher mean over its own +-W pair || (p+ + p-)/2): the predictive that is used at test time
    det part    the same two losses for noise-free rollouts, so that one pass is good as well
    FM          flow matching on the secants (CoDeS); PT_FM=0 removes it (discrete control)
PT_MIX=q: a fraction q of the images are pixel mixes of two images (the patch embedding is affine: mixing x0 = mixing pixels) or patch CutMix.
Saves the weight EMA as <tag>_flownet.pt and the last iterate as <tag>_raw_flownet.pt.
Usage: python train_pair.py <tag> <steps>    env PT_INIT PT_LR PT_FM PT_DP PT_P PT_MIX PT_TP PT_LAM_KL PT_LAM_ST PT_EMA PT_NPAIR PT_NDET PT_NFM PT_SEED PT_MEM
"""
import json, math, os, sys, time
sys.path.insert(0, "/home/ai4life/trinhpn/uq/imagenet_ladder")
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import readout
from concurrent.futures import ThreadPoolExecutor
E = lambda k, v: type(v)(os.environ.get("PT_" + k, v))
TAG, STEPS = sys.argv[1], int(sys.argv[2]); INIT, LR, FM, DP, PN = E("INIT", ""), E("LR", 3e-5), E("FM", 1), E("DP", 0.1), E("P", 0.1)
MIX, TP, LAM_KL, LAM_ST, EMA = E("MIX", 0.5), E("TP", 0.1), E("LAM_KL", 1.0), E("LAM_ST", 1.0), E("EMA", 0.998)
P, D, NFM, SEED, WARM = E("NPAIR", 24), E("NDET", 16), E("NFM", 32), E("SEED", 0), E("WARM", 500)
CK = "/data/trinhpn/uq_ckpt/imagenet"; OUT = f"{CK}/{TAG}_flownet.pt"; assert not os.path.exists(OUT), f"{OUT} exists: use a new tag"
torch.cuda.set_per_process_memory_fraction(E("MEM", 0.17)); torch.manual_seed(SEED); torch.backends.cuda.matmul.allow_tf32 = True
dev, K, d, B = torch.device("cuda"), 12, 768, P + D; cf.DROPPATH = 0.0
vit = cf.load_models(dev).eval(); net = cf.new_net(vit, dev); tea = cf.new_net(vit, dev).requires_grad_(False)   # tea: the untrained field = the ViT
pool = cf.X0Pool("train,train2,train3a,train3b,train3c".split(",")); n = len(pool); mu_v, sg_v, sg_s = cf.velocity_stats(vit, pool, dev)
if INIT: net.load_state_dict(torch.load(INIT, map_location=dev))
net.v_mu.copy_(mu_v); net.v_sigma.copy_(sg_v)


def step_block(f, x, k, al, npair, dp):
    """block k of field f at t = k/12 minus x. Rows 0..npair-1 and npair..2 npair-1 are driven by +W and -W; dp: drop-path factors (rows, 2)"""
    W, b = f.w, f.b; R, N, _ = x.shape
    def nz(h):
        if al == 0 or npair == 0: return h
        xi = al * torch.randn((npair,) + h.shape[1:], device=dev, dtype=h.dtype); return h * torch.cat([1 + xi, 1 - xi, torch.ones((R - 2 * npair,) + h.shape[1:], device=dev, dtype=h.dtype)])
    q, ky, v = F.linear(f.norm(x), W["qkv"][k], b["qkv"][k]).view(R, N, 3, f.heads, d // f.heads).permute(2, 0, 3, 1, 4)
    o = nz(F.linear(F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(R, N, d), W["proj"][k], b["proj"][k]))
    if dp is not None: o = o * dp[:, :1, None]
    m = nz(F.linear(nz(F.gelu(F.linear(f.norm(x + o), W["fc1"][k], b["fc1"][k]))), W["fc2"][k], b["fc2"][k]))
    return o + (m if dp is None else m * dp[:, 1:, None])


def mix(x):
    """pixel mixup or patch CutMix with a shuffled partner for a fraction MIX of the batch"""
    q = torch.rand(len(x)) < MIX; pr = torch.randperm(len(x)); lam = torch.rand(len(x)); cut = torch.rand(len(x)) < 0.5; y = x.clone()
    for i in q.nonzero().flatten().tolist():
        if cut[i]:
            r = math.sqrt(1 - float(lam[i])); h = max(1, round(14 * r)); t, l = int(torch.randint(0, 15 - h, (1,))), int(torch.randint(0, 15 - h, (1,))); m = torch.zeros(14, 14, dtype=torch.bool); m[t:t + h, l:l + h] = True
            m = torch.cat([torch.zeros(1, dtype=torch.bool), m.flatten()]); y[i, m] = x[pr[i], m]
        else: y[i] = lam[i] * x[i] + (1 - lam[i]) * x[pr[i]]
    return y


def pair_log(lg, npair):
    l = F.log_softmax(lg.float(), -1); m = torch.logaddexp(l[:npair], l[npair:2 * npair]) - math.log(2); return torch.cat([m, l[2 * npair:]])


params = [p for p in net.parameters() if p.requires_grad]; ema = [p.detach().clone() for p in params]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, fused=True)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARM) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
rng = np.random.default_rng([SEED, 78]); net.train(); t0 = time.time(); ex = ThreadPoolExecutor(4); al = (PN / (1 - PN)) ** 0.5; alT = (TP / (1 - TP)) ** 0.5
get = lambda ix: mix(torch.from_numpy(pool[ix])[torch.randperm(len(ix))]); idx = lambda: np.sort(rng.choice(n, B, replace=False)); fut = [ex.submit(get, idx()) for _ in range(6)]
print(f"[{TAG}] init {INIT or 'ViT'}, steps {STEPS}, lr {LR}, FM {FM}, droppath {DP}, noise p {PN}, teacher noise p {TP}, mix {MIX}, lam_kl {LAM_KL}, lam_st {LAM_ST}, ema {EMA}, pairs {P}, det {D}, fm {NFM}, {n} images", flush=True); log = []


def save(path, ps):
    sd = {k: v.clone() for k, v in net.state_dict().items()}; names = [k for k, p in net.named_parameters() if p.requires_grad]
    for k, p in zip(names, ps): sd[k] = p.detach().clone()
    torch.save(sd, path)


for step in range(STEPS + 1):
    x0 = fut.pop(0).result().to(dev, non_blocking=True); fut.append(ex.submit(get, idx()))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            s = cf.teacher_states(vit, x0)
            if TP > 0:
                xt = torch.cat([x0, x0])
                for k in range(K): xt = xt + step_block(tea, xt, k, alT, B, None)
                lp = pair_log(readout(vit, xt)[1], B)
            else: lp = F.log_softmax(readout(vit, s[-1])[1].float(), -1)
        fm = torch.zeros((), device=dev)
        if FM:
            kap = torch.randint(0, K, (NFM,), device=dev); u = torch.rand(NFM, device=dev); ar = torch.arange(NFM, device=dev); S = torch.stack([a[:NFM] for a in s], 1).float(); sk, sk1 = S[ar, kap], S[ar, kap + 1]; del S
            fm = ((net.raw(sk + u[:, None, None] * (sk1 - sk), (kap + u) / K).float() - (K * (sk1 - sk) - net.v_mu[kap][:, None]) / net.v_sigma[kap][:, None]) ** 2).mean()
        x = torch.cat([x0[:P], x0[:P], x0[P:]]); stl = 0.0; spread = 0.0
        for k in range(K):
            dp = None
            if DP > 0: g = (torch.rand(B, 2, device=dev) >= DP).float() / (1 - DP); dp = torch.cat([g[:P], g[:P], g[P:]])
            x = x + step_block(net, x, k, al, P, dp); xf = x.float(); m = torch.cat([0.5 * (xf[:P] + xf[P:2 * P]), xf[2 * P:]]); stl = stl + (((m - s[k + 1].float()) / sg_s[k]) ** 2).mean() / K
            if step % 200 == 0: spread = spread + float((((xf[:P] - xf[P:2 * P]) / 2 / sg_s[k]) ** 2).mean()) / K
        lq = pair_log(readout(vit, x)[1], P); kl_i = F.kl_div(lq, lp, log_target=True, reduction="none").sum(-1); kl = kl_i.mean(); loss = fm + LAM_ST * stl + LAM_KL * kl
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
    with torch.no_grad(): torch._foreach_lerp_(ema, params, 1 - min(EMA, (step + 1) / (step + 10)))
    if step % 200 == 0:
        r = dict(step=step, fm=float(fm), state=float(stl), spread=spread, kl_pair=float(kl_i[:P].mean()), kl_det=float(kl_i[P:].mean()), sec=round(time.time() - t0)); log.append(r); print(r, flush=True)
    if step and step % 5000 == 0 and step < STEPS: save(f"{CK}/{TAG}_step{step}_flownet.pt", ema)
save(OUT, ema); save(f"{CK}/{TAG}_raw_flownet.pt", params); json.dump(log, open(f"{CK}/uqnew/train_{TAG}.json", "w")); print("TRAIN_PAIR_DONE", flush=True)
