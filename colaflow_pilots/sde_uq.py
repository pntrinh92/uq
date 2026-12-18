"""Score-corrected stochastic depth flow (2026-12-12): Monte Carlo predictive of the depth SDE
    dx = [F(x,t) + 1/2 g^2 grad log p_t(x)] dt + g dW     (Thrust 1, Eq. 5)
with a Gaussian model N(mu_t(pos), Sigma_t) of the depth marginal p_t (separate covariance for CLS and patch tokens).
Integrator: Lie-Trotter splitting, one Euler step of the flow, then the exact Ornstein-Uhlenbeck kernel of the noise part,
    x' = mu + A (x - mu) + N xi,  A = exp(-c Q Sigma^-1 / 2),  N N^T = Sigma - A Sigma A^T,
which keeps mean and covariance of p_t exactly for every noise level c.

kind: ou     the method (drift and noise)
      noise  the same N xi without the drift (A = I): what a discrete stochastic layer does
      drift  the same A without noise
Q = lam_ref * Sigma^q / mean(eig^q): q = 0 is isotropic noise (scalar g), q = 1 relaxes all directions at the same rate.
lam_ref per (step, CLS/patch): "med" median eigenvalue or "mean".
Optional fields 5-7 of a config: n_steps, a-b (noise only after steps a..b, counted from 1), jit (random time grid: the interior
grid points move by U(-jit, jit) steps; one fixed grid per path, so S paths = S different networks from one continuous field).
Field 8, clk: random clock. Step k is evaluated at time (k + u)/n with u ~ U(0, clk), state and step size unchanged; one fixed clock per path, path 0 has u = 0; suffix b: u is 0 or clk.

Usage: python sde_uq.py <out_dir> <net>=<ckpt> --cfg kind:level:q:ref[:n_steps[:a-b[:jit]]] ... [--S 8] [--sets calB,test,shift,imagenet_o,dtd,noise] [--sub 4]
Per config one npz: per set mean probabilities (fp16), mean entropy over paths, per-path confidence spread.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "imagenet_ladder"))
import numpy as np, torch
import compile_flow as cf
from inl_common import CORRUPTIONS, OOD_SETS, get_npy, readout, val_split
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("net"); ap.add_argument("--cfg", nargs="+", required=True)
ap.add_argument("--S", type=int, default=8); ap.add_argument("--sets", default="calB,test,shift,imagenet_o,dtd"); ap.add_argument("--sub", type=int, default=4)
ap.add_argument("--fit", type=int, default=6000); ap.add_argument("--bs", type=int, default=100); ap.add_argument("--seed", type=int, default=0)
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
    """mean per position and covariance (CLS, patches) of the state after each of the n Euler steps"""
    p = f"{a.out}/stats_{name}_n{n}.pt"
    if os.path.exists(p): return torch.load(p, map_location=dev)
    mu = torch.zeros(n, 197, d, device=dev, dtype=torch.float64); C = torch.zeros(n, 2, d, d, device=dev, dtype=torch.float64)
    for ps in (0, 1):
        for i in range(0, len(ixf), a.bs):
            x = load(tr, ixf[i:i + a.bs])
            for k in range(n):
                with amp(): v = net(x, torch.full((len(x),), k / n, device=dev)) / n
                x = (x + v).float()
                if ps == 0: mu[k] += x.double().sum(0) / len(ixf)
                else:
                    r = x - mu[k].float(); C[k, 0] += (r[:, 0].T @ r[:, 0]).double() / len(ixf); q = r[:, 1:].reshape(-1, d); C[k, 1] += (q.T @ q).double() / len(ixf) / 196
    lam, V = torch.linalg.eigh(C)
    lam = lam.clamp_min(1e-5 * lam.mean(-1, keepdim=True))
    st = {"mu": mu.float(), "lam": lam.float(), "V": V.float()}
    torch.save(st, p); return st


def kernel(st, kind, c, q, ref):
    lam, V = st["lam"].double(), st["V"].double()
    lr = lam.median(-1, keepdim=True).values if ref == "med" else lam.mean(-1, keepdim=True)
    Q = lr * lam ** q / (lam ** q).mean(-1, keepdim=True)
    A = torch.exp(-0.5 * c * Q / lam); N = (lam * (1 - A ** 2)).clamp_min(0).sqrt()
    if kind == "noise": A = torch.ones_like(A)
    if kind == "drift": N = torch.zeros_like(N)
    return torch.einsum("...ij,...j,...kj->...ik", V, A, V).float(), torch.einsum("...ij,...j,...kj->...ik", V, N, V).float()


def ece(p, y):
    c, r, e = p.max(1), p.argmax(1) == y, 0.0
    for lo in np.arange(15) / 15:
        m = (c > lo) & (c <= lo + 1 / 15)
        if m.any(): e += m.mean() * abs(c[m].mean() - r[m].mean())
    return 100 * e


from sklearn.metrics import roc_auc_score
os.makedirs(a.out, exist_ok=True)
cell = get_npy("shift_corruption", mmap=False)[sets["shift"][1]] if "shift" in sets else None
with torch.no_grad():
    for cfg in a.cfg:
        f = cfg.split(":"); kind, c, q, ref = f[0], float(f[1]), float(f[2]), f[3]; n = int(f[4]) if len(f) > 4 else 12
        lo, hi = map(int, f[5].split("-")) if len(f) > 5 and f[5] not in ("", "all") else (1, n - 1); jit = float(f[6]) if len(f) > 6 and f[6] else 0.0; clk = float(f[7].rstrip("b")) if len(f) > 7 else 0.0; two = len(f) > 7 and f[7].endswith("b")
        ext = (f"_r{lo}-{hi}" if (lo, hi) != (1, n - 1) else "") + (f"_j{jit:g}" if jit else "") + (f"_k{clk:g}{'b' if two else ''}" if clk else "")
        tag = f"{a.out}/{name}_{kind}_c{c:g}_q{q:g}_{ref}_n{n}{ext}_S{a.S}_sub{a.sub}_s{a.seed}.npz"
        if os.path.exists(tag): R = dict(np.load(tag))
        else:
            st = stats(n); A, N = kernel(st, kind, c, q, ref); mu = st["mu"]; R, t0 = {}, time.time(); torch.manual_seed(a.seed)
            S = 1 if kind in ("drift", "none") and not (jit or clk) else a.S
            U = np.random.default_rng([a.seed, 98]).random((S, n)); U = clk * ((U < 0.5) if two else U); U[0] = 0   # clocks, one per path
            e = np.random.default_rng([a.seed, 99]).uniform(-jit, jit, (S, n + 1)); e[:, [0, n]] = 0; G = (np.arange(n + 1) + e) / n   # time grids, one per path
            for s, (sr, ix) in sets.items():
                arr, P, H = get_npy(f"{sr}_x0"), [], []
                for i in range(0, len(ix), a.bs):
                    x0, p, h = load(arr, ix[i:i + a.bs]), 0, 0
                    for j in range(S):
                        x = x0
                        for k in range(n):
                            with amp(): v = net(x, torch.full((len(x),), float(G[j, k] + U[j, k] / n), device=dev)) * float(G[j, k + 1] - G[j, k])
                            x = (x + v).float()
                            if kind != "none" and lo <= k + 1 <= hi:
                                w = e[j, k + 1]; m = mu[k] if w == 0 else (1 - abs(w)) * mu[k] + abs(w) * (mu[k + 1] if w > 0 else mu[k - 1] if k else mu[k])
                                r = x - m; y = torch.cat([r[:, :1] @ A[k, 0].T, r[:, 1:] @ A[k, 1].T], 1)
                                if kind != "drift":
                                    z = torch.randn_like(r); y = y + torch.cat([z[:, :1] @ N[k, 0].T, z[:, 1:] @ N[k, 1].T], 1)
                                x = m + y
                        with amp(): lg = readout(vit, x)[1]
                        lp = lg.float().log_softmax(-1); p = p + lp.exp() / S; h = h - (lp.exp() * lp).sum(-1) / S
                    P.append(p.half().cpu().numpy()); H.append(h.cpu().numpy())
                R[f"{s}_p"], R[f"{s}_h"] = np.concatenate(P), np.concatenate(H)
            R["sec"] = time.time() - t0; np.savez(tag, **R)
        P = {s: R[f"{s}_p"].astype(np.float64) for s in sets}; P = {s: p / p.sum(1, keepdims=True) for s, p in P.items()}
        Hm = {s: -(p * np.log(p + 1e-12)).sum(1) for s, p in P.items()}
        o = [f"{s} {100*(P[s].argmax(1)==Y[s]).mean():.2f} {-np.log(P[s][np.arange(len(Y[s])), Y[s]]+1e-12).mean():.4f} {ece(P[s], Y[s]):.2f}" for s in Y]
        if cell is not None: o.append("C " + " ".join(f"{100*(P['shift'][cell==k].argmax(1)==Y['shift'][cell==k]).mean():.1f}" for k in CORRUPTIONS))
        if "test" in P:
            au = lambda g: " ".join(f"{100*roc_auc_score(np.r_[np.zeros(len(g['test'])), np.ones(len(g[u]))], np.r_[g['test'], g[u]]):.1f}" for u in OOD_SETS if u in sets)
            o.append("H " + au(Hm) + " MI " + au({s: Hm[s] - R[f"{s}_h"] for s in P}))
        print(f"{name} {cfg} S{a.S} | " + " | ".join(o) + f" | {float(R['sec']):.0f}s", flush=True)
print("SDE_UQ_DONE", flush=True)
