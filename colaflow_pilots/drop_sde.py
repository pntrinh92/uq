"""Marginal-preserving weight noise (2026-12-12): MC dropout in a depth flow, with the drift that Fokker-Planck asks for.

A noisy step x -> x + F(x)/12 + xi_k(x) with xi_k of covariance D_k (here: dropout p after attn.proj, after the MLP activation and
after fc2, as timm's proj_drop_rate) inflates the feature law p_k. The continuous-time correction is the drift D grad log p_t.
Its finite-step Gaussian form is the monotone map that sends the law after the noisy step back to N(mu_k, Sigma_k):
    x <- mu_k + T_k (x - m_k),   T_k = S^1/2 (S^1/2 C S^1/2)^-1/2 S^1/2 = I - D S^-1 / 2 + ...,
with C the covariance after the noisy step (fitted block by block on unlabelled training images, separately for CLS and patches).

Config  kind:p[:c]   none | mcd (plain MC dropout) | fix (MC dropout + T_k) | ou (MC dropout, then the OU kernel of level c)
                      | fixou (T_k, then the OU kernel of level c)
Usage   python drop_sde.py <out_dir> <net>=<ckpt> --cfg ... [--S 8] [--sub 4]
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "imagenet_ladder"))
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import CORRUPTIONS, OOD_SETS, get_npy, readout, val_split
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("net"); ap.add_argument("--cfg", nargs="+", required=True)
ap.add_argument("--S", type=int, default=8); ap.add_argument("--sets", default="calB,test,shift,imagenet_o,dtd"); ap.add_argument("--sub", type=int, default=4)
ap.add_argument("--fit", type=int, default=6000); ap.add_argument("--bs", type=int, default=250); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(0.15)
dev, d, K = torch.device("cuda"), 768, 12
vit = cf.load_models(dev).eval(); name, ck = a.net.split("=")
net = cf.load_net(ck, dev).eval().requires_grad_(False); Wt, bt = net.w, net.b
tr = get_npy("train_x0"); ixf = np.sort(np.random.default_rng(5).choice(len(tr), a.fit, replace=False))
sp = val_split(); test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False))
every = lambda n: np.arange(n)[:: a.sub]
src = {"calB": ("val", np.sort(sp["calB"])[:: max(1, a.sub // 2)]), "test": ("val", test[:: a.sub]), "shift": ("shift", every(len(get_npy("shift_labels"))))}
src.update({o: (o, every(len(get_npy(f"{o}_labels")))) for o in OOD_SETS})
sets = {s: src[s] for s in a.sets.split(",")}
Y = {s: np.asarray(get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in sets if s in ("calB", "test", "shift")}
load = lambda arr, ix: torch.from_numpy(np.asarray(arr[ix], dtype=np.float32)).to(dev)


def step(x, k, p):
    """one Euler step at t = k/12 (block k of the field) with dropout rate p"""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        B, N, D = x.shape; lin = lambda n, h: F.linear(h, Wt[n][k], bt[n][k])
        q, ky, v = lin("qkv", net.norm(x)).view(B, N, 3, net.heads, D // net.heads).permute(2, 0, 3, 1, 4)
        y = x + F.dropout(lin("proj", F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(B, N, D)), p, p > 0)
        return (y + F.dropout(lin("fc2", F.dropout(F.gelu(lin("fc1", net.norm(y))), p, p > 0)), p, p > 0)).float()


def sym(lam, V, f): return torch.einsum("...ij,...j,...kj->...ik", V, f(lam), V)


def moments(X):
    """mean per position, covariance of CLS and of patches, over all fit images held on the GPU"""
    mu = torch.zeros(197, d, device=dev, dtype=torch.float64); C = torch.zeros(2, d, d, device=dev, dtype=torch.float64)
    for i in range(0, len(X), a.bs): mu += X[i:i + a.bs].double().sum(0) / len(X)
    for i in range(0, len(X), a.bs):
        r = X[i:i + a.bs].float() - mu.float(); q = r[:, 1:].reshape(-1, d)
        C[0] += (r[:, 0].T @ r[:, 0]).double() / len(X); C[1] += (q.T @ q).double() / len(X) / 196
    return mu, C


def fit(p):
    """clean marginals N(mu_k, Sigma_k), and the affine maps that undo the inflation of dropout p block by block"""
    f = f"{a.out}/dropfit_{name}_p{p:g}.pt"
    if os.path.exists(f): return torch.load(f, map_location=dev)
    def run(q, target=None):
        torch.manual_seed(11); X = torch.empty(a.fit, 197, d, device=dev, dtype=torch.float16); o = []
        for i in range(0, a.fit, a.bs): X[i:i + a.bs] = load(tr, ixf[i:i + a.bs]).half()
        for k in range(K):
            for i in range(0, a.fit, a.bs): X[i:i + a.bs] = step(X[i:i + a.bs].float(), k, q).half()
            m, C = moments(X)
            if target is None: o.append((m, C)); continue
            mu, S = target[k]; eps = 1e-5 * torch.diagonal(S, dim1=-2, dim2=-1).mean(-1)[:, None, None] * torch.eye(d, device=dev, dtype=torch.float64)
            l, V = torch.linalg.eigh(S + eps); R = sym(l.clamp_min(1e-12), V, torch.sqrt); l2, V2 = torch.linalg.eigh(R @ (C + eps) @ R)
            T = R @ sym(l2.clamp_min(1e-12), V2, lambda z: z ** -0.5) @ R
            infl = (torch.diagonal(C - S, dim1=-2, dim2=-1).sum(-1) / torch.diagonal(S, dim1=-2, dim2=-1).sum(-1)).tolist(); o.append((m.float(), mu.float(), T.float(), infl))
            for i in range(0, a.fit, a.bs):
                r = X[i:i + a.bs].float() - m.float(); X[i:i + a.bs] = (mu.float() + torch.cat([r[:, :1] @ T[0].float(), r[:, 1:] @ T[1].float()], 1)).half()
        return o
    g = f"{a.out}/dropfit_{name}_clean.pt"
    clean = torch.load(g, map_location=dev) if os.path.exists(g) else run(0.0)
    if not os.path.exists(g): torch.save(clean, g)
    r = {"clean": clean, "map": run(p, clean) if p > 0 else None}
    if p > 0: print(f"variance added by dropout {p} per block (CLS, patches), % of the ID variance:", " ".join(f"{100*x[3][0]:.1f}/{100*x[3][1]:.1f}" for x in r["map"]), flush=True)
    torch.save(r, f); return r


def ece(p, y):
    c, r, e = p.max(1), p.argmax(1) == y, 0.0
    for lo in np.arange(15) / 15:
        m = (c > lo) & (c <= lo + 1 / 15)
        if m.any(): e += m.mean() * abs(c[m].mean() - r[m].mean())
    return 100 * e


os.makedirs(a.out, exist_ok=True); cell = get_npy("shift_corruption", mmap=False)[sets["shift"][1]] if "shift" in sets else None
with torch.no_grad():
    for cfg in a.cfg:
        f = cfg.split(":"); kind = f[0]; p = float(f[1]) if len(f) > 1 else 0.0; c = float(f[2]) if len(f) > 2 else 0.0
        tag = f"{a.out}/d_{name}_{cfg.replace(':', '_')}_S{a.S}_sub{a.sub}_s{a.seed}.npz"
        if os.path.exists(tag): R = dict(np.load(tag))
        else:
            st = fit(p if kind.startswith("fix") else 0.0) if kind in ("fix", "ou", "fixou") else None
            if kind in ("ou", "fixou"):
                OU = []
                for mu, S in st["clean"]:
                    l, V = torch.linalg.eigh(S); lb = l.mean(-1, keepdim=True); l = l.clamp_min(1e-5 * lb); g = torch.exp(-0.5 * c * lb / l)
                    OU.append((mu.float(), sym(g, V, lambda z: z).float(), sym(l * (1 - g ** 2), V, lambda z: z.clamp_min(0).sqrt()).float()))
            R, t0, S_ = {}, time.time(), 1 if kind == "none" else a.S; torch.manual_seed(a.seed)
            mul = lambda r, M: torch.cat([r[:, :1] @ M[0], r[:, 1:] @ M[1]], 1)
            for s, (sr, ix) in sets.items():
                arr, P, H, P1 = get_npy(f"{sr}_x0"), [], [], []
                for i in range(0, len(ix), a.bs):
                    x0, pr, h = load(arr, ix[i:i + a.bs]), 0, 0
                    for j in range(S_):
                        x = x0
                        for k in range(K):
                            x = step(x, k, p)
                            if kind.startswith("fix"): m, mu, T, _ = st["map"][k]; x = mu + mul(x - m, T)
                            if kind in ("ou", "fixou") and k < K - 1: mu, A, N = OU[k]; r = x - mu; x = mu + mul(r, A) + mul(torch.randn_like(r), N)
                        with torch.autocast("cuda", dtype=torch.bfloat16): lg = readout(vit, x)[1]
                        lp = lg.float().log_softmax(-1); pr = pr + lp.exp() / S_; h = h - (lp.exp() * lp).sum(-1) / S_
                        if j == 0: P1.append(lp.exp().half().cpu().numpy())
                    P.append(pr.half().cpu().numpy()); H.append(h.cpu().numpy())
                R[f"{s}_p"], R[f"{s}_h"] = np.concatenate(P), np.concatenate(H); p1 = np.concatenate(P1).astype(np.float64)
                if s in Y: R[f"{s}_s1"] = np.array([100 * (p1.argmax(1) == Y[s]).mean(), -np.log(p1[np.arange(len(p1)), Y[s]] / p1.sum(1) + 1e-12).mean()])
            R["sec"] = time.time() - t0; np.savez(tag, **R)
        P = {s: R[f"{s}_p"].astype(np.float64) for s in sets}; P = {s: q / q.sum(1, keepdims=True) for s, q in P.items()}
        Hm = {s: -(q * np.log(q + 1e-12)).sum(1) for s, q in P.items()}
        o = [f"{s} {100*(P[s].argmax(1)==Y[s]).mean():.2f} {-np.log(P[s][np.arange(len(Y[s])), Y[s]]+1e-12).mean():.4f} {ece(P[s], Y[s]):.2f} (S1 {R[f'{s}_s1'][1]:.4f}) ale {R[f'{s}_h'].mean():.3f} epi {(Hm[s]-R[f'{s}_h']).mean():.3f}" for s in Y]
        if cell is not None: o.append("C " + " ".join(f"{100*(P['shift'][cell==k].argmax(1)==Y['shift'][cell==k]).mean():.1f}" for k in CORRUPTIONS))
        if "test" in P:
            au = lambda g: " ".join(f"{100*roc_auc_score(np.r_[np.zeros(len(g['test'])), np.ones(len(g[u]))], np.r_[g['test'], g[u]]):.1f}" for u in OOD_SETS if u in sets)
            o.append("H " + au(Hm) + " MI " + au({s: Hm[s] - R[f"{s}_h"] for s in P}))
        print(f"{name} {cfg} S{a.S} | " + " | ".join(o) + f" | {float(R['sec']):.0f}s", flush=True)
print("DROP_SDE_DONE", flush=True)
