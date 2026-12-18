"""Path-coupled antithetic pairs across fields (pilot, 2026-12-12).

A field compiled from a ViT follows the ViT's path, so both share the state space and respond to depth noise almost alike. Running field A with
+W and field B with -W therefore cancels the first-order noise between two different functions: one pass each gives the noise average and the
model average at once. Independently trained networks have no common path, so their noise cannot be coupled.

Fields: name=ckpt[+ckpt..] ; members are cycled.   Config  kind:p1[:p2..]  (noise rate of every field; one value = the same for all)
    cpl    pass j uses field j mod M; passes 2i and 2i+1 share the Brownian path with opposite signs; the roles of the signs alternate
    iid    the same fields and rates, independent noise in every pass
    none   no noise (the plain ensemble of the fields)
Usage: python duo.py out A=<ckpt> B=<ckpt> --cfg cpl:0.1:0.05 iid:0.1:0.05 none [--S 8] [--sub 4]      prints prefixes S = 1, 2, 4, 8
"""
import argparse, os, sys, time
sys.path.insert(0, "/home/ai4life/trinhpn/uq/imagenet_ladder")
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import OOD_SETS, get_npy, readout, val_split
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("nets", nargs="+"); ap.add_argument("--cfg", nargs="+", required=True); ap.add_argument("--S", type=int, default=8)
ap.add_argument("--sub", type=int, default=4); ap.add_argument("--bs", type=int, default=250); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(0.08); dev, K, d = torch.device("cuda"), 12, 768; OUT = "/data/trinhpn/uq_ckpt/imagenet/uqnew/anti"; os.makedirs(OUT, exist_ok=True); vit = cf.load_models(dev).eval()


def load_soup(spec):
    ns = [cf.load_net(c, dev).eval().requires_grad_(False) for c in spec.split("+")]; o = ns[0]
    for grp in ("w", "b"):
        for n, prm in getattr(o, grp).items(): prm.data = sum(getattr(m, grp)[n].data for m in ns) / len(ns)
    return o


nets = [load_soup(n.split("=")[1]) for n in a.nets]; M = len(nets)
sp = val_split(); test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False)); every = lambda n: np.arange(n)[:: a.sub]
sets = {"calB": ("val", np.sort(sp["calB"])[:: max(1, a.sub // 2)]), "test": ("val", test[:: a.sub]), "shift": ("shift", every(len(get_npy("shift_labels"))))}
OS = OOD_SETS[:2] if a.sub > 1 else OOD_SETS; sets.update({o: (o, every(len(get_npy(f"{o}_labels")))) for o in OS}); Y = {s: np.asarray(get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in ("calB", "test", "shift")}


def vel(x, net, k, nz):
    W, b = net.w, net.b; B, N, _ = x.shape
    q, ky, v = F.linear(net.norm(x), W["qkv"][k], b["qkv"][k]).view(B, N, 3, net.heads, d // net.heads).permute(2, 0, 3, 1, 4)
    o = nz(F.linear(F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(B, N, d), W["proj"][k], b["proj"][k]))
    return o + nz(F.linear(nz(F.gelu(F.linear(net.norm(x + o), W["fc1"][k], b["fc1"][k]))), W["fc2"][k], b["fc2"][k]))


def ece(p, y):
    c, r, e = p.max(1), p.argmax(1) == y, 0.0
    for lo in np.arange(15) / 15:
        q = (c > lo) & (c <= lo + 1 / 15)
        if q.any(): e += q.mean() * abs(c[q].mean() - r[q].mean())
    return 100 * e


ent = lambda p: -(p * np.log(p + 1e-12)).sum(1); auc = lambda x, y: 100 * roc_auc_score(np.r_[np.zeros(len(x)), np.ones(len(y))], np.r_[x, y]); nll = lambda p, s: -np.log(p[np.arange(len(Y[s])), Y[s]] + 1e-12).mean()
with torch.no_grad():
    for cfg in a.cfg:
        f = cfg.split(":"); kind = f[0]; ps = [float(v) for v in f[1:]] or [0.0]; ps = ps * M if len(ps) == 1 else ps; S = M if kind == "none" else a.S; t0 = time.time(); P, H = {s: 0 for s in sets}, {s: 0 for s in sets}
        for j in range(S):
            m = j % M; al = (ps[m] / (1 - ps[m])) ** 0.5; draw = j // 2 if kind == "cpl" else j; sign = (-1.0 if j % 2 else 1.0) * (-1.0 if (j // 2) % 2 else 1.0) if kind == "cpl" else 1.0
            nz = (lambda h: h) if al == 0 else (lambda h: h * (1 + sign * al * torch.randn_like(h, dtype=torch.float32)).to(h.dtype))
            for s, (sr, ix) in sets.items():
                arr, pp = get_npy(f"{sr}_x0"), []
                for i in range(0, len(ix), a.bs):
                    torch.manual_seed(100003 * (a.seed + 1) + 1009 * draw + i // a.bs); x = torch.from_numpy(np.asarray(arr[ix[i:i + a.bs]], dtype=np.float32)).to(dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        for k in range(K): x = x + vel(x, nets[m], k, nz)
                        pp.append(readout(vit, x)[1].float().softmax(-1).cpu().numpy())
                p1 = np.concatenate(pp).astype(np.float64); P[s] = P[s] + p1; H[s] = H[s] + ent(p1)
            if j + 1 in (1, 2, 3, 4, 8, 16) or j + 1 == S:
                q = {s: P[s] / (j + 1) for s in sets}; e = {s: ent(q[s]) for s in sets}; mi = {s: e[s] - H[s] / (j + 1) for s in sets}
                print(f"{a.out} {cfg} S{j+1} | " + " | ".join(f"{s} {100*(q[s].argmax(1)==Y[s]).mean():.2f} {nll(q[s], s):.4f} {ece(q[s], Y[s]):.2f}" for s in Y) + " | H " + " ".join(f"{auc(e['test'], e[u]):.1f}" for u in OS)
                      + (" MI " + " ".join(f"{auc(mi['test'], mi[u]):.1f}" for u in OS) if j else "") + f" | {time.time()-t0:.0f}s", flush=True)
                np.savez(f"{OUT}/duo_{a.out}_{cfg.replace(':', '_')}_S{j+1}_sub{a.sub}_seed{a.seed}.npz", **{f"{s}_p": q[s].astype(np.float16) for s in sets}, **{f"{s}_h": H[s] / (j + 1) for s in sets})
print("DUO_DONE", flush=True)
