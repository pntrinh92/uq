"""Recombination of depth segments between fields that follow the same path (pilot, 2026-12-12).

The flow-matching loss is a sum over depth, so its minimizers (and the Gibbs posterior exp(-n L_FM)) factorize over depth: fields F^1..F^M
fitted to the same path x_t can be switched at any block time, and M fields give M^12 networks of 12 steps each.
Route = the field used at every block.  Specs:
    pure        the M fields themselves (S = M)
    mix:S       S random routes, balanced: at every block each field is used equally often over the S routes (Latin square columns)
    alt         complementary alternating routes (M = 2: ABAB.., BABA..)
    soup        one pass with the averaged weights of all fields;  soup:w1,w2,..  with given weights
    seg:S       S passes; at every block the weights are a random point of the simplex spanned by the fields (uniform Dirichlet)
Usage: python routes.py out_name a=<ckpt> b=<ckpt> ... --cfg pure alt mix:4 mix:8 [--sub 4]
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "imagenet_ladder"))
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import OOD_SETS, get_npy, readout, val_split
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("nets", nargs="+"); ap.add_argument("--cfg", nargs="+", required=True)
ap.add_argument("--sub", type=int, default=4); ap.add_argument("--bs", type=int, default=250); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(0.1); dev, K, d = torch.device("cuda"), 12, 768
OUT = "/data/trinhpn/uq_ckpt/imagenet/uqnew/routes"; os.makedirs(OUT, exist_ok=True)
vit = cf.load_models(dev).eval(); nets = [cf.load_net(n.split("=")[1], dev).eval().requires_grad_(False) for n in a.nets]; M = len(nets)
sp = val_split(); test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False)); every = lambda n: np.arange(n)[:: a.sub]
sets = {"calB": ("val", np.sort(sp["calB"])[:: max(1, a.sub // 2)]), "test": ("val", test[:: a.sub]), "shift": ("shift", every(len(get_npy("shift_labels"))))}
sets.update({o: (o, every(len(get_npy(f"{o}_labels")))) for o in OOD_SETS[:2]})
Y = {s: np.asarray(get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in ("calB", "test", "shift")}


def vel(x, net, k):
    """velocity / 12 at the block time t = k/12"""
    W, b = net.w, net.b; B, N, _ = x.shape
    q, ky, v = F.linear(net.norm(x), W["qkv"][k], b["qkv"][k]).view(B, N, 3, net.heads, d // net.heads).permute(2, 0, 3, 1, 4)
    o = F.linear(F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(B, N, d), W["proj"][k], b["proj"][k])
    return o + F.linear(F.gelu(F.linear(net.norm(x + o), W["fc1"][k], b["fc1"][k])), W["fc2"][k], b["fc2"][k])


def blend(w):
    """a field whose block-k weights are sum_m w[k, m] W^m_k"""
    class B: pass
    o = B(); o.norm, o.heads = nets[0].norm, nets[0].heads; w = torch.as_tensor(w, dtype=torch.float32, device=dev)
    o.w = {n: [sum(w[k, m] * nets[m].w[n][k] for m in range(M)) for k in range(K)] for n in ("qkv", "proj", "fc1", "fc2")}
    o.b = {n: [sum(w[k, m] * nets[m].b[n][k] for m in range(M)) for k in range(K)] for n in ("qkv", "proj", "fc1", "fc2")}
    return o


def routes(cfg):
    if cfg.startswith("soup"):
        w = [float(x) for x in cfg.split(":")[1].split(",")] if ":" in cfg else [1 / M] * M; return [np.tile(w, (K, 1))]
    if cfg.startswith("seg"): g = np.random.default_rng(11); return [g.dirichlet(np.ones(M), K) for _ in range(int(cfg.split(":")[1]))]
    if cfg == "pure": return [[m] * K for m in range(M)]
    if cfg == "alt": return [[(k + j) % M for k in range(K)] for j in range(M)]
    S = int(cfg.split(":")[1]); g = np.random.default_rng(7); R = np.stack([np.concatenate([g.permutation(M) for _ in range(-(-S // M))])[:S] for _ in range(K)], 1); return R.tolist()


def ece(p, y):
    c, r, e = p.max(1), p.argmax(1) == y, 0.0
    for lo in np.arange(15) / 15:
        q = (c > lo) & (c <= lo + 1 / 15)
        if q.any(): e += q.mean() * abs(c[q].mean() - r[q].mean())
    return 100 * e


@torch.no_grad()
def run(route):
    out = {}; one = blend(route) if isinstance(route, np.ndarray) else None
    for s, (sr, ix) in sets.items():
        arr, pp = get_npy(f"{sr}_x0"), []
        for i in range(0, len(ix), a.bs):
            x = torch.from_numpy(np.asarray(arr[ix[i:i + a.bs]], dtype=np.float32)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for k in range(K): x = x + vel(x, one or nets[route[k]], k)
                pp.append(readout(vit, x)[1].float().softmax(-1).cpu().numpy())
        out[s] = np.concatenate(pp)
    return out


ent = lambda p: -(p * np.log(p + 1e-12)).sum(1); auc = lambda x, y: 100 * roc_auc_score(np.r_[np.zeros(len(x)), np.ones(len(y))], np.r_[x, y]); done = {}
for cfg in a.cfg:
    t0 = time.time(); R = routes(cfg); P, H, one = {s: 0 for s in sets}, {s: 0 for s in sets}, []
    for r in R:
        key = None if isinstance(r, np.ndarray) else tuple(r); o = done.get(key) or run(r)
        if key and len(set(r)) == 1: done[key] = o
        one.append([-np.log(o[s][np.arange(len(Y[s])), Y[s]] + 1e-12).mean() for s in Y])
        for s in sets: P[s] = P[s] + o[s].astype(np.float64) / len(R); H[s] = H[s] + ent(o[s].astype(np.float64)) / len(R)
    tag = cfg.replace(":", "").replace(",", "_"); np.savez(f"{OUT}/{a.out}_{tag}_sub{a.sub}.npz", **{f"{s}_p": P[s].astype(np.float16) for s in sets}, **{f"{s}_h": H[s] for s in sets}); one = np.mean(one, 0); E = {s: ent(P[s]) for s in sets}
    print(f"{a.out} {cfg} S{len(R)} | " + " | ".join(f"{s} {100*(P[s].argmax(1)==Y[s]).mean():.2f} {-np.log(P[s][np.arange(len(Y[s])), Y[s]]+1e-12).mean():.4f} {ece(P[s], Y[s]):.2f} (S1 {one[j]:.4f})" for j, s in enumerate(Y))
          + " | H " + " ".join(f"{auc(E['test'], E[u]):.1f}" for u in OOD_SETS[:2]) + " MI " + " ".join(f"{auc(E['test']-H['test'], E[u]-H[u]):.1f}" for u in OOD_SETS[:2]) + f" | {time.time()-t0:.0f}s", flush=True)
print("ROUTES_DONE", flush=True)
