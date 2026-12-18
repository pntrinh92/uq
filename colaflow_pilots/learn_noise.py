"""Learn the diffusion of a depth SDE on the calibration set through antithetic pairs (pilot, 2026-12-12).

The weights are frozen. Noise: every branch tensor h (attention output, MLP activation, MLP output) of block k is multiplied by
1 + sum_j sigma[k, site, j] * xi_j, with xi_j standard normal and j = the part that shares one draw:
    tok   independent over tokens and channels (the diffusion version of dropout)     img   one draw per channel, shared by all tokens of an image
    cls   independent over channels, only on the CLS token                             path  one draw per image (Gaussian stochastic depth)
108-144 positive numbers, fitted by the NLL of the pair mean (p(+W) + p(-W)) / 2 on calB (5,000 labelled images, the set TS uses).
Usage: python learn_noise.py <net>=<ckpt[+ckpt..]> [--types tok img cls path] [--epochs 6] [--init 0.2] [--S 8] [--sub 4] [--wd 0]
"""
import argparse, math, os, sys, time
sys.path.insert(0, "/home/ai4life/trinhpn/uq/imagenet_ladder")
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import OOD_SETS, get_npy, readout, val_split
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument("net"); ap.add_argument("--types", nargs="+", default=["tok", "img", "cls", "path"]); ap.add_argument("--epochs", type=float, default=6); ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--init", type=float, default=0.2); ap.add_argument("--S", type=int, default=8); ap.add_argument("--sub", type=int, default=4); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--k0", type=int, default=0); ap.add_argument("--tag", default=""); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(0.13); torch.manual_seed(0); dev, K, d = torch.device("cuda"), 12, 768; OUT = "/data/trinhpn/uq_ckpt/imagenet/uqnew/anti"
name, ck = a.net.split("="); vit = cf.load_models(dev).eval(); nets = [cf.load_net(c, dev).eval().requires_grad_(False) for c in ck.split("+")]; net = nets[0]
for grp in ("w", "b"):
    for n, prm in getattr(net, grp).items(): prm.data = sum(getattr(m, grp)[n].data for m in nets) / len(nets)
W, b = net.w, net.b; T = len(a.types); logs = torch.full((K, 3, T), math.log(a.init), device=dev)
for j, t in enumerate(a.types): logs[:, :, j] = math.log({"tok": a.init, "img": a.init / 4, "cls": a.init / 4, "path": a.init / 4}[t])
logs.requires_grad_(True)
sp = val_split(); test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False)); every = lambda n: np.arange(n)[:: a.sub]; cal = np.sort(sp["calB"])
sets = {"calB": ("val", cal[:: max(1, a.sub // 2)]), "test": ("val", test[:: a.sub]), "shift": ("shift", every(len(get_npy("shift_labels"))))}
sets.update({o: (o, every(len(get_npy(f"{o}_labels")))) for o in OOD_SETS[:2]}); Y = {s: np.asarray(get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in ("calB", "test", "shift")}
load = lambda arr, ix: torch.from_numpy(np.asarray(arr[ix], dtype=np.float32)).to(dev)


def pair_pass(x, sig):
    """x (B, N, d) -> logits (2B, 1000) of the passes driven by +W and -W"""
    B = len(x); sgn = torch.cat([torch.ones(B, device=dev), -torch.ones(B, device=dev)])[:, None, None]; x = torch.cat([x, x])
    def nz(h, k, site):
        if k < a.k0: return h
        N, C = h.shape[1:]; f = 0.0
        for j, t in enumerate(a.types):
            shp = {"tok": (B, N, C), "img": (B, 1, C), "cls": (B, 1, C), "path": (B, 1, 1)}[t]; xi = torch.randn(shp, device=dev)
            if t == "cls": xi = torch.cat([xi, torch.zeros(B, N - 1, C, device=dev)], 1)
            f = f + sig[k, site, j] * xi
        return h * (1 + sgn * torch.cat([f, f])).to(h.dtype)
    for k in range(K):
        R, N, _ = x.shape; q, ky, v = F.linear(net.norm(x), W["qkv"][k], b["qkv"][k]).view(R, N, 3, net.heads, d // net.heads).permute(2, 0, 3, 1, 4)
        o = nz(F.linear(F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(R, N, d), W["proj"][k], b["proj"][k]), k, 0)
        x = x + o + nz(F.linear(nz(F.gelu(F.linear(net.norm(x + o), W["fc1"][k], b["fc1"][k])), k, 1), W["fc2"][k], b["fc2"][k]), k, 2)
    return readout(vit, x)[1].float()


def pair_nll(lg, y):
    l = lg.log_softmax(-1); B = len(y); i = torch.arange(B, device=dev); return (math.log(2) - torch.logaddexp(l[:B][i, y], l[B:][i, y])).mean()


arr, yc = get_npy("val_x0"), np.asarray(get_npy("val_labels", mmap=False)); opt = torch.optim.Adam([logs], lr=a.lr); steps = int(a.epochs * len(cal) / a.bs); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
g = np.random.default_rng(0); order = np.concatenate([g.permutation(cal) for _ in range(int(a.epochs) + 1)]); run, t0 = 0.0, time.time()
for s in range(steps):
    ix = np.sort(order[s * a.bs:(s + 1) * a.bs]); x = load(arr, ix); y = torch.from_numpy(yc[ix]).to(dev).long()
    with torch.autocast("cuda", dtype=torch.bfloat16): loss = pair_nll(pair_pass(x, logs.exp()), y)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step(); logs.data.clamp_(math.log(1e-3), 0.0); run += float(loss.detach()) / 100
    if (s + 1) % 100 == 0: print(f"step {s+1}/{steps} calB pair NLL (running) {run:.4f} | sigma by type (mean over blocks, sites) " + " ".join(f"{t} {logs.exp()[..., j].mean():.3f}" for j, t in enumerate(a.types)) + f" | {time.time()-t0:.0f}s", flush=True); run = 0.0
sig = logs.detach().exp(); tag = f"{name}{a.tag}"; torch.save({"sigma": sig.cpu(), "types": a.types}, f"{OUT}/learned_{tag}.pt")
for j, t in enumerate(a.types):
    for q, site in enumerate(("attn", "act", "mlp")): print(f"sigma {t:4s} {site:4s} " + " ".join(f"{v:.3f}" for v in sig[:, q, j].tolist()), flush=True)


def ece(p, y):
    c, r, e = p.max(1), p.argmax(1) == y, 0.0
    for lo in np.arange(15) / 15:
        q = (c > lo) & (c <= lo + 1 / 15)
        if q.any(): e += q.mean() * abs(c[q].mean() - r[q].mean())
    return 100 * e


ent = lambda p: -(p * np.log(p + 1e-12)).sum(1); auc = lambda x, y: 100 * roc_auc_score(np.r_[np.zeros(len(x)), np.ones(len(y))], np.r_[x, y]); nll = lambda p, s: -np.log(p[np.arange(len(Y[s])), Y[s]] + 1e-12).mean()
P, H = {s: 0 for s in sets}, {s: 0 for s in sets}
with torch.no_grad():
    for j in range(a.S // 2):
        for s, (sr, ix) in sets.items():
            ar, pp, hh = get_npy(f"{sr}_x0"), [], []
            for i in range(0, len(ix), 125):
                torch.manual_seed(100003 + 1009 * j + i // 125)
                with torch.autocast("cuda", dtype=torch.bfloat16): lg = pair_pass(load(ar, ix[i:i + 125]), sig)
                q = lg.softmax(-1).cpu().numpy().astype(np.float64); B = len(q) // 2; pp.append(q[:B] + q[B:]); hh.append(ent(q[:B]) + ent(q[B:]))
            P[s] = P[s] + np.concatenate(pp); H[s] = H[s] + np.concatenate(hh)
        S = 2 * (j + 1)
        if S in (2, 4, 8, 16, 32):
            q = {s: P[s] / S for s in sets}; e = {s: ent(q[s]) for s in sets}; mi = {s: e[s] - H[s] / S for s in sets}; os_ = OOD_SETS[:2]
            print(f"{tag} learned S{S} | " + " | ".join(f"{s} {100*(q[s].argmax(1)==Y[s]).mean():.2f} {nll(q[s], s):.4f} {ece(q[s], Y[s]):.2f}" for s in Y) + " | H " + " ".join(f"{auc(e['test'], e[u]):.1f}" for u in os_) + " MI " + " ".join(f"{auc(mi['test'], mi[u]):.1f}" for u in os_), flush=True)
np.savez(f"{OUT}/{tag}_learned_S{a.S}_sub{a.sub}.npz", **{f"{s}_p": (P[s] / a.S).astype(np.float16) for s in sets}, **{f"{s}_h": H[s] / a.S for s in sets}); print("LEARN_DONE", flush=True)
