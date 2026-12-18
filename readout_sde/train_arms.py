"""Matched test of flow matching in the full compile (2026-12-17): arms trained in one process on the same images, the same teacher pass and the same
drop-path masks; only the loss differs. 12 blocks, the FLOPs of the network, no labels.

Student = a copy of the blocks of the ViT, read as a flow with a fixed clock inside a block: x' = F(x, t_k) = Block_k(x) - x on [t_k, t_k+1].
With s_k the teacher state after k blocks and d_k = s_k+1 - s_k:
  roll   noisy rollout of 12 steps from s_0: state error in units of the channel standard deviation + LAM_KL KL(teacher || student logits).
         Noise: drop-path DP on both residual branches of every token, and / or the thermostat's OU step on the class token (total rate ~ U(0, GMAX))
  fm     fixed-clock flow matching  || F(s_k + u d_k, t_k) - d_k ||^2, u ~ U(0, 1), in units of the velocity's standard deviation, no noise, simulation-free.
         Zero loss = constant velocity along every segment: the network is then the exact flow map for every number of steps
  bm     the same term at u = 0 only: teacher-forced block matching, distillation without the flow
Arms:  D = roll;  E = roll + fm;  F = roll + bm;  R = fm alone, simulation-free, with the drop-path noise inside the matched block   (suffix dp / ou / dpou = the noise)
  python train_arms.py train TAG --arms D_dp,E_dp,F_dp [--steps 10000] [--seed 1]
Evaluation:  compile_eval.py with the model name  arm:<TAG>:<arm>[:m]     m Euler steps per block with the fixed clock (12 m steps)
"""
import argparse, copy, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, torch.nn.functional as F  # noqa: E402
from rsde2 import amp, dev  # noqa: E402
from exact_flow import Fast, TEACHER  # noqa: E402
from readout_compile import batches  # noqa: E402

DIR = "/ephemeral/trinhpn_uq/rsde/arms"


def parse(n):
    """arm name -> terms: D / E / F / R (R = rollout off, flow matching alone) and the noise"""
    k, z = n.split("_"); return dict(fm=k in ("E", "R"), bm=k == "F", roll=k != "R", dp="dp" in z, ou="ou" in z)


def step_block(blk, x, m1=None, m2=None):
    """one block on all tokens in fp32 residual arithmetic; m1, m2 = drop-path masks of the two branches"""
    a = blk.ls1(blk.attn(blk.norm1(x))); x = x + (a if m1 is None else a * m1); b = blk.ls2(blk.mlp(blk.norm2(x))); return x + (b if m2 is None else b * m2)


def train(a):
    names = a.arms.split(","); spec = [parse(n) for n in names]; out = lambda n: f"{DIR}/{a.tag}_{n}.pt"; os.makedirs(DIR, exist_ok=True); assert not any(os.path.exists(out(n)) for n in names), "finished arm: use a new tag"
    torch.manual_seed(a.seed); R = Fast(a.model, 100); R.load_laws(); del R.Mx, R.st; vit = R.vit.requires_grad_(False); K, D = R.K, R.D; G = [(g[0], g[1]) for g in R.G]
    nets = [copy.deepcopy(vit.blocks).requires_grad_(True) for _ in names]; ps = [list(n.parameters()) for n in nets]; opts = [torch.optim.AdamW(p, lr=a.lr, weight_decay=a.wd, fused=True) for p in ps]; lrf = lambda s: min(1., (s + 1) / 500) * .5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))
    a.batch = a.nfm + a.nroll; rng = np.random.default_rng([a.seed, 77]); it = batches(a, rng); t0 = time.time(); log = []

    @torch.no_grad()
    def states(x):
        s = [x.float()]
        with amp():
            for blk in vit.blocks: s.append(step_block(blk, s[-1]))
        return s
    # per-channel scale of the velocities and of the states (patches and class token together, as in CoDeS)
    v1, v2, q1, q2, n = [torch.zeros(K, D, dtype=torch.float64, device=dev) for _ in range(4)] + [0]
    for _ in range(a.nstat):
        x, _, raw = next(it); s = states(R.embed(R.imgs(x)) if raw else x); n += x.shape[0] * s[0].shape[1]
        for k in range(K): d = (s[k + 1] - s[k]).double().flatten(0, 1); v1[k] += d.sum(0); v2[k] += (d ** 2).sum(0); d = s[k + 1].double().flatten(0, 1); q1[k] += d.sum(0); q2[k] += (d ** 2).sum(0)
    sv, ss = (v2 / n - (v1 / n) ** 2).clamp_min(1e-8).sqrt().float(), (q2 / n - (q1 / n) ** 2).clamp_min(1e-8).sqrt().float()
    print(f"{a.tag}: {a.model}, arms {names}, {sum(p.numel() for p in ps[0]) / 1e6:.0f}M parameters each, steps {a.steps}, lr {a.lr}, batch {a.nfm} + {a.nroll}, drop-path {a.dp}, Gamma <= {a.gmax}, lam_kl {a.lam_kl}, seed {a.seed}", flush=True)
    for step in range(a.steps + 1):
        x, _, raw = next(it); x = x[torch.randperm(len(x), device=x.device)]
        if raw: x = x.to(dev); f = torch.rand(len(x), device=dev) < 0.5; x = torch.where(f[:, None, None, None], x.flip(-1), x)          # decoded images: random mirror
        with torch.no_grad(), amp(): s = states(R.embed(R.imgs(x)) if raw else x); lp = vit.head(R.feat(s[-1][a.nfm:, 0])).float().log_softmax(-1)
        nt = s[0].shape[1]; show = step % 200 == 0; rec = [{} for _ in names]
        for o in opts:
            o.zero_grad(set_to_none=True)
            for g in o.param_groups: g["lr"] = a.lr * lrf(step)
        # the same random numbers for every arm
        kap = torch.randperm(K)[: a.nblk].tolist(); per = a.nfm // a.nblk; u = torch.rand(a.nblk, per, 1, 1, device=dev); mb = a.nroll // a.micro
        keep = (torch.rand(K, 2, a.nroll, 1, 1, device=dev) >= a.dp).float() / (1 - a.dp); kfm = (torch.rand(a.nblk, 2, per, 1, 1, device=dev) >= a.dp).float() / (1 - a.dp); gam = a.gmax * torch.rand(a.nroll, device=dev) * (torch.rand(a.nroll, device=dev) > a.pclean); al = torch.exp(-gam / (K - 1))[:, None]; xi = torch.randn(K, a.nroll, D, device=dev)
        for net, sp, r in zip(nets, spec, rec):
            if sp["fm"] or sp["bm"]:
                tot = 0.
                for j, k in enumerate(kap):
                    sl = slice(j * per, (j + 1) * per); sk, d = s[k][sl], (s[k + 1] - s[k])[sl]; xu = sk + (u[j] * d if sp["fm"] else 0.)
                    with amp(): e = ((step_block(net[k], xu, *((kfm[j, 0], kfm[j, 1]) if sp["dp"] and not sp["roll"] else ())) - xu - d) / sv[k]).pow(2).mean() / a.nblk
                    e.backward(); tot += e.detach()
                r["fm" if sp["fm"] else "bm"] = tot
            if sp["roll"]:
                st_, kl_ = 0., 0.
                for i in range(mb):
                    sl = slice(a.nfm + i * a.micro, a.nfm + (i + 1) * a.micro); q = slice(i * a.micro, (i + 1) * a.micro); c = s[0][sl]; e = 0.
                    with amp():
                        for k in range(K):
                            c = step_block(net[k], c, *((keep[k, 0, q], keep[k, 1, q]) if sp["dp"] else ())); e = e + ((c - s[k + 1][sl]) / ss[k]).pow(2).mean() / K
                            if sp["ou"] and k < K - 1: mu, Lk = G[k]; y = c[:, 0]; y = mu + al[q] * (y - mu) + (1 - al[q] ** 2).clamp_min(0).sqrt() * (xi[k, q] @ Lk.T).float(); c = torch.cat([y[:, None], c[:, 1:]], 1)
                        lq = vit.head(R.feat(c[:, 0])).float().log_softmax(-1); kl = (lp[q].exp() * (lp[q] - lq)).sum(-1).mean()
                    ((e + a.lam_kl * kl) / mb).backward(); st_ += e.detach() / mb; kl_ += kl.detach() / mb
                r["state"], r["kl"] = st_, kl_
        for o, p in zip(opts, ps): torch.nn.utils.clip_grad_norm_(p, 1.0); o.step()
        if show: z = dict(step=step, sec=round(time.time() - t0), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), **{n: {k: round(float(v), 4) for k, v in r.items()} for n, r in zip(names, rec)}); log.append(z); print(z, flush=True)
        if step and step % 2500 == 0 and step < a.steps:
            for n, net in zip(names, nets): torch.save(dict(model=a.model, state={k: v.cpu() for k, v in net.state_dict().items()}, args=vars(a), step=step), out(n) + ".part")
    for n, net in zip(names, nets):
        torch.save(dict(model=a.model, state={k: v.cpu() for k, v in net.state_dict().items()}, args=vars(a), log=log), out(n))
        if os.path.exists(out(n) + ".part"): os.remove(out(n) + ".part")
    json.dump(log, open(f"{DIR}/{a.tag}_log.json", "w")); print("ARMS_TRAIN_DONE", flush=True)


class Arm(Fast):
    """a trained arm as a readout model for rsde2.py; m Euler steps per block with the fixed clock"""
    def __init__(s, spec, bs=100):
        import rsde_flow
        f = spec.split(":"); tags, arm, m = f[1].split("+"), f[2], int(f[3]) if len(f) > 3 else 1; zs = [torch.load(f"{DIR}/{t}_{arm}.pt", map_location="cpu") for t in tags]; Fast.__init__(s, zs[0]["model"], bs); s.vit.requires_grad_(False)
        s.vit.blocks.load_state_dict({k: sum(z["state"][k] for z in zs) / len(zs) for k in zs[0]["state"]})
        if m > 1:
            s.vit.blocks = torch.nn.Sequential(*[rsde_flow.EulerBlock(b, 1.0 / m) for b in s.vit.blocks for _ in range(m)]); s.K, s.h = s.K * m, 1.0 / m
            for n in ("step", "env", "block"): setattr(s, n, getattr(rsde_flow.FlowReadout, n).__get__(s))
        s.keep_kv = True; s.name = f"arm_{'+'.join(tags)}_{arm}" + (f"_m{m}" if m > 1 else "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("tag"); ap.add_argument("--model", default=TEACHER); ap.add_argument("--arms", default="D_dp,E_dp,F_dp"); ap.add_argument("--steps", type=int, default=10000); ap.add_argument("--nfm", type=int, default=32); ap.add_argument("--nroll", type=int, default=64)
    ap.add_argument("--nblk", type=int, default=4); ap.add_argument("--micro", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--wd", type=float, default=0.01); ap.add_argument("--dp", type=float, default=0.1); ap.add_argument("--gmax", type=float, default=5.0); ap.add_argument("--pclean", type=float, default=0.25)
    ap.add_argument("--lam_kl", type=float, default=0.1); ap.add_argument("--nstat", type=int, default=20); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--mem", type=float, default=0.115); a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem); torch.backends.cuda.matmul.allow_tf32 = True; assert a.nroll % a.micro == 0 and a.nfm % a.nblk == 0; train(a)
