"""Antithetic Brownian pairs for depth noise (pilot, 2026-12-12).

Brownian driving noise is symmetric: -W has the law of W, so (g(W) + g(-W)) / 2 is unbiased for E g(W) and every odd-order term of the
Monte Carlo error cancels with two passes. Bernoulli(p) dropout masks are skewed: the most negative correlation two masks with the right
marginals can have is -p/(1-p), so the first-order error cancels only for a balanced set of 1/p passes.

Config  kind:level    (S passes; NLL printed for S = 1, 2, 4, .. prefixes)
    bern:p    standard MC dropout (after attn.proj, the MLP activation and fc2)
    bal:p     Bernoulli masks, best negative coupling: over passes the dropped sets are disjoint (cyclic blocks of a random score)
    gauss:p   the diffusion version, multiplicative N(1, p/(1-p)) at the same places, independent passes
    anti:p    the same noise, passes 2j and 2j+1 driven by +W and -W
    ou:c / oua:c   marginal-preserving OU noise of level c per block (Gaussian score), independent / antithetic
    both:p:c  anti:p and oua:c together
Usage: python anti_noise.py <net>=<ckpt> --cfg bern:0.1 gauss:0.1 anti:0.1 [--S 8] [--sub 4]
"""
import argparse, os, sys, time
sys.path.insert(0, "/home/ai4life/trinhpn/uq/imagenet_ladder")
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import OOD_SETS, get_npy, readout, val_split
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument("net"); ap.add_argument("--cfg", nargs="+", required=True); ap.add_argument("--S", type=int, default=8)
ap.add_argument("--sub", type=int, default=4); ap.add_argument("--bs", type=int, default=250); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(0.1); dev, K, d = torch.device("cuda"), 12, 768
OUT = "/data/trinhpn/uq_ckpt/imagenet/uqnew/anti"; os.makedirs(OUT, exist_ok=True)
def load_soup(spec):
    """a checkpoint, or the average of several joined by + (weights of the fields, block by block)"""
    nets = [cf.load_net(c, dev).eval().requires_grad_(False) for c in spec.split("+")]; o = nets[0]
    for grp in ("w", "b"):
        for n, prm in getattr(o, grp).items(): prm.data = sum(getattr(m, grp)[n].data for m in nets) / len(nets)
    return o


name, ck = a.net.split("="); vit = cf.load_models(dev).eval(); net = load_soup(ck); W, b = net.w, net.b
sp = val_split(); test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False)); every = lambda n: np.arange(n)[:: a.sub]
sets = {"calB": ("val", np.sort(sp["calB"])[:: max(1, a.sub // 2)]), "test": ("val", test[:: a.sub]), "shift": ("shift", every(len(get_npy("shift_labels"))))}
sets.update({o: (o, every(len(get_npy(f"{o}_labels")))) for o in OOD_SETS[:2]})
Y = {s: np.asarray(get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in ("calB", "test", "shift")}
load = lambda arr, ix: torch.from_numpy(np.asarray(arr[ix], dtype=np.float32)).to(dev)


@torch.no_grad()
def moments(n=2000):
    """mean and covariance root of the ID states of this net at every block time (tokens pooled)"""
    f = f"{OUT}/mom_{name}.pt"
    if os.path.exists(f): return torch.load(f, map_location=dev)
    tr = get_npy("train_x0"); ix = np.sort(np.random.default_rng(6).choice(len(tr), n, replace=False)); s1, s2, c = torch.zeros(K + 1, d, device=dev, dtype=torch.double), torch.zeros(K + 1, d, d, device=dev, dtype=torch.double), 0
    for i in range(0, n, 100):
        x = load(tr, ix[i:i + 100])
        for k in range(K + 1):
            y = x.float().reshape(-1, d).double(); s1[k] += y.sum(0); s2[k] += y.T @ y
            if k < K:
                with torch.autocast("cuda", dtype=torch.bfloat16): x = x + vel(x, k, None)
        c += len(y)
    mu = s1 / c; R = []
    for k in range(K + 1):
        l, V = torch.linalg.eigh(s2[k] / c - torch.outer(mu[k], mu[k])); R.append(((V * l.clamp_min(0).sqrt()) @ V.T).float())
    o = {"mu": mu.float(), "R": torch.stack(R)}; torch.save(o, f); return o


def vel(x, k, nz):
    """block velocity / 12 at t = k/12; nz(h) multiplies h by the noise"""
    nz = nz or (lambda h: h); B, N, _ = x.shape
    q, ky, v = F.linear(net.norm(x), W["qkv"][k], b["qkv"][k]).view(B, N, 3, net.heads, d // net.heads).permute(2, 0, 3, 1, 4)
    o = nz(F.linear(F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(B, N, d), W["proj"][k], b["proj"][k]))
    return o + nz(F.linear(nz(F.gelu(F.linear(net.norm(x + o), W["fc1"][k], b["fc1"][k]))), W["fc2"][k], b["fc2"][k]))


def ece(p, y):
    c, r, e = p.max(1), p.argmax(1) == y, 0.0
    for lo in np.arange(15) / 15:
        q = (c > lo) & (c <= lo + 1 / 15)
        if q.any(): e += q.mean() * abs(c[q].mean() - r[q].mean())
    return 100 * e


ent = lambda p: -(p * np.log(p + 1e-12)).sum(1); auc = lambda x, y: 100 * roc_auc_score(np.r_[np.zeros(len(x)), np.ones(len(y))], np.r_[x, y])
nll = lambda p, s: -np.log(p[np.arange(len(Y[s])), Y[s]] + 1e-12).mean()
with torch.no_grad():
    M = moments() if any(c.split(":")[0] in ("ou", "oua", "both") for c in a.cfg) else None
    for cfg in a.cfg:
        f = cfg.split(":"); kind = f[0]; p = float(f[1]) if kind not in ("ou", "oua") else 0.0; c = float(f[-1]) if kind in ("ou", "oua", "both") else 0.0
        paired = kind in ("anti", "oua", "both"); al = (p / (1 - p)) ** 0.5; t0 = time.time(); P, H, res = {s: 0 for s in sets}, {s: 0 for s in sets}, []
        for j in range(a.S):
            sign = -1.0 if paired and j % 2 else 1.0; draw = j // 2 if paired else (0 if kind == "bal" else j); one = {}
            def nz(h):
                if kind == "bern": return F.dropout(h, p, True)
                if kind == "bal": r = (torch.rand_like(h, dtype=torch.float32) + j * p) % 1.0; return h * (r >= p) / (1 - p)
                return h * (1 + sign * al * torch.randn_like(h, dtype=torch.float32)).to(h.dtype) if p > 0 else h
            for s, (sr, ix) in sets.items():
                arr, pp = get_npy(f"{sr}_x0"), []
                for i in range(0, len(ix), a.bs):
                    torch.manual_seed(100003 * (a.seed + 1) + 1009 * draw + i // a.bs); x = load(arr, ix[i:i + a.bs])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        for k in range(K):
                            x = x + vel(x, k, nz)
                            if c > 0:   # exact OU step: keeps mean and covariance of the ID states
                                with torch.autocast("cuda", enabled=False): x = M["mu"][k + 1] + (1 - c) ** 0.5 * (x.float() - M["mu"][k + 1]) + sign * c ** 0.5 * torch.randn_like(x, dtype=torch.float32) @ M["R"][k + 1]
                        pp.append(readout(vit, x)[1].float().softmax(-1).cpu().numpy())
                one[s] = np.concatenate(pp).astype(np.float64); P[s] = P[s] + one[s]; H[s] = H[s] + ent(one[s])
            if j + 1 in (1, 2, 4, 8, 16, 32):
                q = {s: P[s] / (j + 1) for s in sets}; e = {s: ent(q[s]) for s in sets}; mi = {s: e[s] - H[s] / (j + 1) for s in sets}; os_ = OOD_SETS[:2]
                print(f"{name} {cfg} S{j+1} | " + " | ".join(f"{s} {100*(q[s].argmax(1)==Y[s]).mean():.2f} {nll(q[s], s):.4f} {ece(q[s], Y[s]):.2f}" for s in Y) + " | H " + " ".join(f"{auc(e['test'], e[u]):.1f}" for u in os_)
                      + (" MI " + " ".join(f"{auc(mi['test'], mi[u]):.1f}" for u in os_) if j else "") + f" | {time.time()-t0:.0f}s", flush=True)
        np.savez(f"{OUT}/{name}_{cfg.replace(':', '_')}_S{a.S}_sub{a.sub}_seed{a.seed}.npz", **{f"{s}_p": (P[s] / a.S).astype(np.float16) for s in sets}, **{f"{s}_h": H[s] / a.S for s in sets})
print("ANTI_DONE", flush=True)
