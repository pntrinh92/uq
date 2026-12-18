"""Conjugate posterior of a flow-matched depth field (pilot, 2026-12-12).

Flow matching gives every depth a regression target: the secant velocity V_k = 12 (s_{k+1} - s_k) at the state s_k of the teacher.
Given the features phi = [a ; g ; 1] of block k (a = attention output before proj, g = input of fc2) the field is linear in
Theta_k = [W_proj, W_fc2, b], so with Gaussian residuals of covariance R_k the posterior is exact (matrix normal, no Laplace step):
    Theta_k | data ~ MN(Theta_hat, R_k, (A_k / tau^2 + ...)^-1),   A_k = E[phi phi^T],  R_k = Cov(F(s_k, t_k) - V_k),
and the loss is a sum over depths, so the posterior factorizes over k. No labels, no Hessian. tau^2 = 1 / N_eff is the only scalar.
Predictive: S weight draws, each one network (12 steps). Epistemic velocity variance: tr R_k * phi^T (A_k + eps)^-1 phi.

Config  kind:tau[:eps]   kind = post (R_k and A_k) | iso (A_k = I: same output shape, no feature geometry) | none
Usage   python fm_posterior.py <net>=<ckpt> --cfg none post:0.1 ... [--S 8] [--sub 4] [--fit 4000]
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "imagenet_ladder"))
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import CORRUPTIONS, OOD_SETS, get_npy, readout, val_split
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument("net"); ap.add_argument("--cfg", nargs="+", required=True)
ap.add_argument("--S", type=int, default=8); ap.add_argument("--sub", type=int, default=4); ap.add_argument("--fit", type=int, default=4000); ap.add_argument("--bs", type=int, default=250)
a = ap.parse_args(); torch.cuda.set_per_process_memory_fraction(0.1)
dev, K, d, m = torch.device("cuda"), 12, 768, 768 + 3072 + 1; OUT = "/data/trinhpn/uq_ckpt/imagenet/uqnew/sde"
name, ck = a.net.split("="); vit = cf.load_models(dev).eval(); net = cf.load_net(ck, dev).eval().requires_grad_(False); W, b = net.w, net.b
sp = val_split(); test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False)); every = lambda n: np.arange(n)[:: a.sub]
sets = {"calB": ("val", np.sort(sp["calB"])[:: max(1, a.sub // 2)]), "test": ("val", test[:: a.sub]), "shift": ("shift", every(len(get_npy("shift_labels"))))}
sets.update({o: (o, every(len(get_npy(f"{o}_labels")))) for o in OOD_SETS[:2]})
Y = {s: np.asarray(get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in ("calB", "test", "shift")}
load = lambda arr, ix: torch.from_numpy(np.asarray(arr[ix], dtype=np.float32)).to(dev); amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)


def block(x, k, D=None):
    """velocity / 12 at t = k/12, its features phi without the constant; D = (dW_proj, dW_fc2, db) adds a weight draw"""
    B, N, _ = x.shape
    q, ky, v = F.linear(net.norm(x), W["qkv"][k], b["qkv"][k]).view(B, N, 3, net.heads, d // net.heads).permute(2, 0, 3, 1, 4)
    at = F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(B, N, d); o = F.linear(at, W["proj"][k], b["proj"][k])
    if D is not None: o = o + F.linear(at, D[0])
    g = F.gelu(F.linear(net.norm(x + o), W["fc1"][k], b["fc1"][k])); o = o + F.linear(g, W["fc2"][k], b["fc2"][k])
    if D is not None: o = o + F.linear(g, D[1], D[2])
    return o, at, g


@torch.no_grad()
def fit():
    f = f"{OUT}/fmpost_{name}_f{a.fit}.pt"
    if os.path.exists(f): return torch.load(f, map_location="cpu")
    tr = get_npy("train_x0"); ix = np.sort(np.random.default_rng(6).choice(len(tr), a.fit, replace=False))
    A = torch.zeros(K, m, m); R = torch.zeros(K, d, d); Vv = torch.zeros(K); n = 0
    Ag, Rg = [torch.zeros(m, m, device=dev) for _ in range(K)], [torch.zeros(d, d, device=dev) for _ in range(K)]
    for i in range(0, a.fit, 50):
        with amp():
            s = cf.teacher_states(vit, load(tr, ix[i:i + 50]))
            for k in range(K):
                o, at, g = block(s[k], k)
                with torch.autocast("cuda", enabled=False):
                    r = (o.float() - (s[k + 1].float() - s[k].float())).reshape(-1, d); phi = torch.cat([at.float().reshape(-1, d), g.float().reshape(-1, 3072), torch.ones(len(r), 1, device=dev)], 1)
                    Ag[k] += phi.T @ phi; Rg[k] += r.T @ r; Vv[k] += float(((s[k + 1].float() - s[k].float()) ** 2).sum())
        n += len(r)
    st = {"A": torch.stack([x.cpu() / n for x in Ag]), "R": torch.stack([x.cpu() / n for x in Rg]), "v2": Vv / n}
    torch.save(st, f); return st


def ece(p, y):
    c, r, e = p.max(1), p.argmax(1) == y, 0.0
    for lo in np.arange(15) / 15:
        q = (c > lo) & (c <= lo + 1 / 15)
        if q.any(): e += q.mean() * abs(c[q].mean() - r[q].mean())
    return 100 * e


st = fit(); print("FM residual / velocity energy per block:", " ".join(f"{float(torch.trace(st['R'][k]) / st['v2'][k]):.3f}" for k in range(K)), flush=True)
half = {}   # square roots, per eps
def roots(eps):
    if eps not in half:
        o = []
        for k in range(K):
            l, V = torch.linalg.eigh(st["A"][k].to(dev).double()); l = l.clamp_min(0); lr, Vr = torch.linalg.eigh(st["R"][k].to(dev).double())
            o.append(((V * (l + eps * l.mean()) ** -0.5).float(), (Vr * lr.clamp_min(0).sqrt()).float(), float(l.mean())))
        half.clear(); half[eps] = o
    return half[eps]


with torch.no_grad():
    for cfg in a.cfg:
        f = cfg.split(":"); kind = f[0]; tau = float(f[1]) if len(f) > 1 else 0.0; eps = float(f[2]) if len(f) > 2 else 0.01
        tag = f"{OUT}/p_{name}_{cfg.replace(':', '_')}_S{a.S}_sub{a.sub}.npz"
        if os.path.exists(tag): R = dict(np.load(tag))
        else:
            P, H, P1 = {s: 0 for s in sets}, {s: 0 for s in sets}, {}; S = 1 if kind == "none" else a.S; t0 = time.time(); lev = {}
            for j in range(S):
                D = [None] * K
                if kind != "none":
                    torch.manual_seed(500 + j); Rt = roots(eps); D = []
                    for k in range(K):
                        Ah, Rh, lm = Rt[k]; Z = torch.randn(d, m, device=dev)
                        T = tau * (Rh @ Z @ Ah.T if kind == "post" else Rh @ Z / lm ** 0.5); D.append((T[:, :d], T[:, d:-1], T[:, -1]))
                for s, (sr, ix) in sets.items():
                    arr, pp, hh = get_npy(f"{sr}_x0"), [], []
                    for i in range(0, len(ix), a.bs):
                        x = load(arr, ix[i:i + a.bs])
                        with amp():
                            for k in range(K): x = x + block(x, k, D[k])[0]
                            lg = readout(vit, x)[1]
                        lp = lg.float().log_softmax(-1); pp.append(lp.exp().cpu().numpy()); hh.append(-(lp.exp() * lp).sum(-1).cpu().numpy())
                    pp = np.concatenate(pp); P[s] = P[s] + pp / S; H[s] = H[s] + np.concatenate(hh) / S
                    if j == 0: P1[s] = pp
            R = {**{f"{s}_p": P[s].astype(np.float16) for s in sets}, **{f"{s}_h": H[s] for s in sets}, "sec": time.time() - t0}
            for s in Y: R[f"{s}_s1"] = -np.log(P1[s][np.arange(len(Y[s])), Y[s]] + 1e-12).mean()
            np.savez(tag, **R)
        P = {s: R[f"{s}_p"].astype(np.float64) for s in sets}; P = {s: p / p.sum(1, keepdims=True) for s, p in P.items()}; Hm = {s: -(p * np.log(p + 1e-12)).sum(1) for s, p in P.items()}
        o = [f"{s} {100*(P[s].argmax(1)==Y[s]).mean():.2f} {-np.log(P[s][np.arange(len(Y[s])), Y[s]]+1e-12).mean():.4f} {ece(P[s], Y[s]):.2f} (S1 {float(R[f'{s}_s1']):.4f}) epi {(Hm[s]-R[f'{s}_h']).mean():.3f}" for s in Y]
        au = lambda g: " ".join(f"{100*roc_auc_score(np.r_[np.zeros(len(g['test'])), np.ones(len(g[u]))], np.r_[g['test'], g[u]]):.1f}" for u in OOD_SETS[:2])
        print(f"{name} {cfg} S{a.S} | " + " | ".join(o) + " | H " + au(Hm) + " MI " + au({s: Hm[s] - R[f"{s}_h"] for s in P}) + f" | {float(R['sec']):.0f}s", flush=True)
print("FM_POST_DONE", flush=True)
