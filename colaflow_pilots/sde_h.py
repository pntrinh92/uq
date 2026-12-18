"""Score-corrected depth SDE with a two-level Gaussian model of the depth marginal (2026-12-12).

State of one image after a step: CLS token and 196 patch tokens, x_i = mu(i) + b + w_i, with an image-level part b (shared by all
patches) and a token-level part w_i. In this exchangeable Gaussian model the patch mean m = b + mean(w) and the deviations
d_i = w_i - mean(w) are independent, so the Ornstein-Uhlenbeck kernel acts on each with its own covariance and its own level:
    m' = A_B m + N_B z,     d_i' = A_W d_i + N_W (z_i - mean z),     cls' = A_C cls + N_C z_c,
    A = exp(-c lam_bar / (2 lam)),   N^2 = lam (1 - A^2).
Each kernel keeps mean and covariance of its part for every level c. Independent token noise averages out over the 196 patches;
the shared part does not.
Config  kind:cW:cB:cC[:n_steps[:a-b]]   kind = ou | noise (no drift) | drift (no noise) | none
Usage   python sde_h.py <out_dir> <net>=<ckpt> --cfg ... [--S 8] [--sets ...] [--sub 4] [--fit 20000]
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "imagenet_ladder"))
import numpy as np, torch
import compile_flow as cf
from inl_common import CORRUPTIONS, OOD_SETS, get_npy, readout, val_split
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("net"); ap.add_argument("--cfg", nargs="+", required=True)
ap.add_argument("--S", type=int, default=8); ap.add_argument("--sets", default="calB,test,shift,imagenet_o,dtd"); ap.add_argument("--sub", type=int, default=4)
ap.add_argument("--fit", type=int, default=20000); ap.add_argument("--bs", type=int, default=250); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(0.12)
dev, d = torch.device("cuda"), 768
vit = cf.load_models(dev).eval(); name, ck = a.net.split("=")
net = cf.load_net(ck, dev).eval().requires_grad_(False)
tr = get_npy("train_x0"); ixf = np.sort(np.random.default_rng(5).choice(len(tr), a.fit, replace=False))
sp = val_split(); test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False))
every = lambda n: np.arange(n)[:: a.sub]
src = {"calB": ("val", np.sort(sp["calB"])[:: max(1, a.sub // 2)]), "test": ("val", test[:: a.sub]), "shift": ("shift", every(len(get_npy("shift_labels"))))}
src.update({o: (o, every(len(get_npy(f"{o}_labels")))) for o in OOD_SETS})
sets = {s: src[s] for s in a.sets.split(",")}
Y = {s: np.asarray(get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in sets if s in ("calB", "test", "shift")}
load = lambda arr, ix: torch.from_numpy(np.asarray(arr[ix], dtype=np.float32)).to(dev)
amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)


def stats(n):
    """after each of the n Euler steps: mean per position; covariances of (CLS, patch mean, patch deviation)"""
    p = f"{a.out}/hstats_{name}_n{n}_f{a.fit}.pt"
    if os.path.exists(p): return torch.load(p, map_location=dev)
    mu = torch.zeros(n, 197, d, device=dev, dtype=torch.float64); C = torch.zeros(n, 3, d, d, device=dev, dtype=torch.float64)
    for ps in (0, 1):
        for i in range(0, len(ixf), a.bs):
            x = load(tr, ixf[i:i + a.bs])
            for k in range(n):
                with amp(): v = net(x, torch.full((len(x),), k / n, device=dev)) / n
                x = (x + v).float()
                if ps == 0: mu[k] += x.double().sum(0) / len(ixf)
                else:
                    r = x - mu[k].float(); m = r[:, 1:].mean(1); w = (r[:, 1:] - m[:, None]).reshape(-1, d)
                    for j, (u, den) in enumerate(((r[:, 0], len(ixf)), (m, len(ixf)), (w, len(ixf) * 195))): C[k, j] += (u.T @ u).double() / den
    lam, V = torch.linalg.eigh(C); lam = lam.clamp_min(1e-5 * lam.mean(-1, keepdim=True))
    st = {"mu": mu.float(), "lam": lam.float(), "V": V.float()}; torch.save(st, p); return st


def ece(p, y):
    c, r, e = p.max(1), p.argmax(1) == y, 0.0
    for lo in np.arange(15) / 15:
        m = (c > lo) & (c <= lo + 1 / 15)
        if m.any(): e += m.mean() * abs(c[m].mean() - r[m].mean())
    return 100 * e


os.makedirs(a.out, exist_ok=True); cell = get_npy("shift_corruption", mmap=False)[sets["shift"][1]] if "shift" in sets else None
with torch.no_grad():
    for cfg in a.cfg:
        f = cfg.split(":"); kind = f[0]; c = torch.tensor([float(f[3]), float(f[2]), float(f[1])], dtype=torch.float64, device=dev) if kind != "none" else None   # order CLS, B, W
        n = int(f[4]) if len(f) > 4 and f[4] else 12; lo, hi = map(int, f[5].split("-")) if len(f) > 5 else (1, n - 1)
        tag = f"{a.out}/h_{name}_{cfg.replace(':', '_')}_S{a.S}_sub{a.sub}_s{a.seed}.npz"
        if os.path.exists(tag): R = dict(np.load(tag))
        else:
            st, R, t0 = stats(n), {}, time.time(); mu, V = st["mu"], st["V"].double(); lam = st["lam"].double(); torch.manual_seed(a.seed)
            if kind != "none":
                g = torch.exp(-0.5 * c[None, :, None] * lam.mean(-1, keepdim=True) / lam); s_ = (lam * (1 - g ** 2)).clamp_min(0).sqrt()
                if kind == "noise": g = torch.ones_like(g)
                if kind == "drift": s_ = torch.zeros_like(s_)
                A, N = (torch.einsum("...ij,...j,...kj->...ik", V, q, V).float() for q in (g, s_))
            S = 1 if kind in ("drift", "none") else a.S
            for s, (sr, ix) in sets.items():
                arr, P, H, P1 = get_npy(f"{sr}_x0"), [], [], []
                for i in range(0, len(ix), a.bs):
                    x0, p, h = load(arr, ix[i:i + a.bs]), 0, 0
                    for j in range(S):
                        x = x0
                        for k in range(n):
                            with amp(): v = net(x, torch.full((len(x),), k / n, device=dev)) / n
                            x = (x + v).float()
                            if kind != "none" and lo <= k + 1 <= hi:
                                r = x - mu[k]; m = r[:, 1:].mean(1, keepdim=True); w = r[:, 1:] - m
                                cl, m, w = r[:, :1] @ A[k, 0], m @ A[k, 1], w @ A[k, 2]
                                if kind != "drift":
                                    z = torch.randn_like(r); zm = torch.randn_like(m); zw = z[:, 1:] - z[:, 1:].mean(1, keepdim=True)
                                    cl, m, w = cl + z[:, :1] @ N[k, 0], m + zm @ N[k, 1], w + zw @ N[k, 2]
                                x = mu[k] + torch.cat([cl, m + w], 1)
                        with amp(): lg = readout(vit, x)[1]
                        lp = lg.float().log_softmax(-1); p = p + lp.exp() / S; h = h - (lp.exp() * lp).sum(-1) / S
                        if j == 0: P1.append(lp.exp().half().cpu().numpy())
                    P.append(p.half().cpu().numpy()); H.append(h.cpu().numpy())
                R[f"{s}_p"], R[f"{s}_h"] = np.concatenate(P), np.concatenate(H); p1 = np.concatenate(P1).astype(np.float64)
                if s in Y: R[f"{s}_s1"] = np.array([100 * (p1.argmax(1) == Y[s]).mean(), -np.log(p1[np.arange(len(p1)), Y[s]] / p1.sum(1) + 1e-12).mean()])
            R["sec"] = time.time() - t0; np.savez(tag, **R)
        P = {s: R[f"{s}_p"].astype(np.float64) for s in sets}; P = {s: p / p.sum(1, keepdims=True) for s, p in P.items()}
        Hm = {s: -(p * np.log(p + 1e-12)).sum(1) for s, p in P.items()}
        o = [f"{s} {100*(P[s].argmax(1)==Y[s]).mean():.2f} {-np.log(P[s][np.arange(len(Y[s])), Y[s]]+1e-12).mean():.4f} {ece(P[s], Y[s]):.2f} (S1 {R[f'{s}_s1'][1]:.4f}) ale {R[f'{s}_h'].mean():.3f} epi {(Hm[s]-R[f'{s}_h']).mean():.3f}" for s in Y]
        if cell is not None: o.append("C " + " ".join(f"{100*(P['shift'][cell==k].argmax(1)==Y['shift'][cell==k]).mean():.1f}" for k in CORRUPTIONS))
        if "test" in P:
            au = lambda g: " ".join(f"{100*roc_auc_score(np.r_[np.zeros(len(g['test'])), np.ones(len(g[u]))], np.r_[g['test'], g[u]]):.1f}" for u in OOD_SETS if u in sets)
            o.append("H " + au(Hm) + " MI " + au({s: Hm[s] - R[f"{s}_h"] for s in P}))
        print(f"{name} {cfg} S{a.S} | " + " | ".join(o) + f" | {float(R['sec']):.0f}s", flush=True)
print("SDE_H_DONE", flush=True)
