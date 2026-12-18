"""Pilot (2026-12-12): does marginal-preserving noise along depth contract a real distribution shift?

After every block the token state takes one exact Ornstein-Uhlenbeck step towards the ID Gaussian N(mu_k(pos), Sigma_k):
    x' = mu + A (x - mu) + noise,  A = exp(-tau Q Sigma^-1 / 2),  noise covariance Sigma - A Sigma A^T.
This keeps N(mu, Sigma) exactly (Lie-Trotter splitting of the score-corrected SDE with a Gaussian score). Q = I/lam_mean
("iso": low-variance directions relax first) or Q = Sigma ("pre": all directions relax at the same rate).
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "imagenet_ladder"))
import numpy as np, torch
import compile_flow as cf
from inl_common import get_npy, readout, val_split, CORRUPTIONS
torch.cuda.set_per_process_memory_fraction(0.12)
dev, K, BS, d = torch.device("cuda"), 12, 100, 768
S = int(os.environ.get("OU_S", "8"))
vit = cf.load_models(dev).eval()
nets = dict(a.split("=") for a in sys.argv[1:])
tr = get_npy("train_x0"); ixf = np.sort(np.random.default_rng(5).choice(len(tr), 6000, replace=False))
sp = val_split(); pick = lambda n, m, s: np.sort(np.random.default_rng(s).choice(n, m, replace=False))
test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False))[::4]
shift = np.arange(len(get_npy("shift_labels")))[::4]
sets = {"test": ("val", test), "shift": ("shift", shift), "imagenet_o": ("imagenet_o", np.arange(0, 2000, 2)), "dtd": ("dtd", pick(5640, 1000, 1))}
Y = {s: np.asarray(get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in ("test", "shift")}
cell = get_npy("shift_corruption", mmap=False)[shift]
load = lambda a, ix: torch.from_numpy(np.asarray(a[ix], dtype=np.float32)).to(dev)
tt = lambda n, k: torch.full((n,), k / K, device=dev)


def ece(p, y):
    c, r, e = p.max(1), p.argmax(1) == y, 0.0
    for lo in np.arange(15) / 15:
        m = (c > lo) & (c <= lo + 1 / 15)
        if m.any(): e += m.mean() * abs(c[m].mean() - r[m].mean())
    return 100 * e


from sklearn.metrics import roc_auc_score
for name, ck in nets.items():
    net = cf.load_net(ck, dev).eval().requires_grad_(False)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        mu = torch.zeros(K, 197, d, device=dev); C = torch.zeros(K, 2, d, d, device=dev, dtype=torch.float64)
        for i in range(0, len(ixf), BS):
            x = load(tr, ixf[i:i + BS])
            for k in range(K):
                x = x + net(x, tt(len(x), k)) / K
                mu[k] += x.float().sum(0) / len(ixf)
        for i in range(0, len(ixf), BS):
            x = load(tr, ixf[i:i + BS])
            for k in range(K):
                x = x + net(x, tt(len(x), k)) / K
                r = x.float() - mu[k]
                with torch.autocast("cuda", enabled=False):
                    C[k, 0] += (r[:, 0].T @ r[:, 0]).double() / len(ixf); q = r[:, 1:].reshape(-1, d); C[k, 1] += (q.T @ q).double() / len(ixf) / 196
        lam, V = torch.linalg.eigh(C + 1e-6 * C.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * torch.eye(d, device=dev))
        lam, V = lam.clamp_min(1e-12).float(), V.float()
        if name == list(nets)[0]: print("eig range (patch) per block: max/mean/median/min", [(f"{l.max():.2g}/{l.mean():.2g}/{l.median():.2g}/{l.min():.1g}") for l in lam[::4, 1]], flush=True)
        for kind, tau, noisy in [("none", 0, 0)] + [(kd, tu, nz) for kd in ("iso", "pre") for tu in (0.003, 0.01, 0.03, 0.1, 0.3) for nz in (1, 0)]:
            a = torch.ones_like(lam)
            if kind == "iso": a = torch.exp(-0.5 * tau * lam.mean(-1, keepdim=True) / lam)
            if kind == "pre": a = torch.full_like(lam, float(np.exp(-0.5 * tau)))
            b = (lam * (1 - a ** 2)).sqrt() * noisy
            A = torch.einsum("ksij,ksj,kslj->ksil", V, a, V); N = torch.einsum("ksij,ksj->ksij", V, b)
            res, t0 = {}, time.time(); torch.manual_seed(0)
            for s, (src, ix) in sets.items():
                P = []
                for i in range(0, len(ix), BS):
                    x0, p = load(get_npy(f"{src}_x0"), ix[i:i + BS]), 0
                    ns = S if noisy else 1
                    for _ in range(ns):
                        x = x0
                        for k in range(K):
                            x = (x + net(x, tt(len(x), k)) / K).float()
                            if kind != "none" and k < K - 1:
                                r = x - mu[k]; z = torch.randn_like(r) if noisy else None
                                c = r[:, :1] @ A[k, 0].T; q = r[:, 1:] @ A[k, 1].T
                                if noisy: c = c + z[:, :1] @ N[k, 0].T; q = q + z[:, 1:] @ N[k, 1].T
                                x = mu[k] + torch.cat([c, q], 1).float()
                        p = p + readout(vit, x)[1].float().softmax(-1) / ns
                    P.append(p.float().cpu().numpy())
                res[s] = np.concatenate(P).astype(np.float64)
            H = {s: -(q * np.log(q + 1e-12)).sum(1) for s, q in res.items()}
            out = [f"{s} {100*(res[s].argmax(1)==Y[s]).mean():.2f} {-np.log(res[s][np.arange(len(Y[s])), Y[s]]+1e-12).mean():.4f} {ece(res[s], Y[s]):.2f}" for s in ("test", "shift")]
            out.append("C: " + " ".join(f"{100*(res['shift'][cell==c].argmax(1)==Y['shift'][cell==c]).mean():.1f}" for c in CORRUPTIONS))
            out.append("OOD " + " ".join(f"{100*roc_auc_score(np.r_[np.zeros(len(H['test'])), np.ones(len(H[o]))], np.r_[H['test'], H[o]]):.1f}" for o in ("imagenet_o", "dtd")))
            print(f"{name} {kind} tau={tau} noise={noisy} | " + " | ".join(out) + f" | {time.time()-t0:.0f}s", flush=True)
print("OU_DONE")
