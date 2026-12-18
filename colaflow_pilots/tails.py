"""Shared trunk: can a compiled field take over from the teacher's state at block m? (pilot, 2026-12-12)

The teacher runs blocks 1..m, then every field runs the remaining 12 - m steps from that state (m = 0: the field alone; m = 12: the teacher).
A field trained by flow matching has seen the teacher's own states at every depth; a field trained by rollouts only has seen its own states.
Prints, for every m and field: the tail alone, teacher + tail (cost 12 + (12 - m) evaluations) and teacher + all tails.
Optional noise: --noise p (Gaussian, the tails driven by -W, the teacher by +W, trunk shared and noisy with +W).
Usage: python tails.py name=ckpt[+ckpt] ... [--m 0 2 4 6 8 10] [--sub 4] [--noise 0]
"""
import argparse, sys, time
sys.path.insert(0, "/home/ai4life/trinhpn/uq/imagenet_ladder")
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import OOD_SETS, get_npy, readout, val_split
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs="+"); ap.add_argument("--m", type=int, nargs="+", default=[0, 2, 4, 6, 8, 10]); ap.add_argument("--sub", type=int, default=4); ap.add_argument("--bs", type=int, default=250); ap.add_argument("--noise", type=float, default=0.0); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(0.08); dev, K, d = torch.device("cuda"), 12, 768; vit = cf.load_models(dev).eval(); CK = "/data/trinhpn/uq_ckpt/imagenet"


def load_field(spec):
    ns = [cf.load_net(c, dev).eval().requires_grad_(False) for c in spec.split("+")]; o = ns[0]; assert all(float(n.w["ada"].abs().max()) == 0 for n in ns)
    for g in ("w", "b"):
        for n, prm in getattr(o, g).items(): prm.data = sum(getattr(m, g)[n].data for m in ns) / len(ns)
    return o


T = load_field(f"{CK}/e12i_init_flownet.pt"); FL = {s.split("=")[0]: load_field(s.split("=")[1]) for s in a.nets}; al = (a.noise / (1 - a.noise)) ** 0.5
sp = val_split(); test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False)); every = lambda n: np.arange(n)[:: a.sub]
sets = {"test": ("val", test[:: a.sub]), "shift": ("shift", every(len(get_npy("shift_labels"))))}; sets.update({o: (o, every(len(get_npy(f"{o}_labels")))) for o in OOD_SETS[:2]}); Y = {s: np.asarray(get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in ("test", "shift")}


def step(net, x, k, seed=0, sign=0.0):
    W, b = net.w, net.b; B, N, _ = x.shape
    if al > 0 and sign: g = torch.Generator(device=dev).manual_seed(seed + k); nz = lambda h: h * (1 + sign * al * torch.randn(h.shape, device=dev, generator=g)).to(h.dtype)
    else: nz = lambda h: h
    q, ky, v = F.linear(net.norm(x), W["qkv"][k], b["qkv"][k]).view(B, N, 3, net.heads, d // net.heads).permute(2, 0, 3, 1, 4)
    o = nz(F.linear(F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(B, N, d), W["proj"][k], b["proj"][k]))
    return x + o + nz(F.linear(nz(F.gelu(F.linear(net.norm(x + o), W["fc1"][k], b["fc1"][k]))), W["fc2"][k], b["fc2"][k]))


def ece(p, y):
    c, r, e = p.max(1), p.argmax(1) == y, 0.0
    for lo in np.arange(15) / 15:
        q = (c > lo) & (c <= lo + 1 / 15)
        if q.any(): e += q.mean() * abs(c[q].mean() - r[q].mean())
    return 100 * e


ent = lambda p: -(p * np.log(p + 1e-12)).sum(1); auc = lambda x, y: 100 * roc_auc_score(np.r_[np.zeros(len(x)), np.ones(len(y))], np.r_[x, y]); P = {}; t0 = time.time()
with torch.no_grad():
    for s, (sr, ix) in sets.items():
        arr = get_npy(f"{sr}_x0")
        for i in range(0, len(ix), a.bs):
            x = torch.from_numpy(np.asarray(arr[ix[i:i + a.bs]], dtype=np.float32)).to(dev); sd = 5000 * (i // a.bs)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                st = [x]
                for k in range(K): st.append(step(T, st[-1], k, sd, 1.0))
                P.setdefault(("T", 12, s), []).append(readout(vit, st[-1])[1].float().softmax(-1).cpu().numpy())
                for m in a.m:
                    for n, net in FL.items():
                        h = st[m] if a.noise == 0 else st[m]
                        for k in range(m, K): h = step(net, h, k, sd, -1.0)
                        P.setdefault((n, m, s), []).append(readout(vit, h)[1].float().softmax(-1).cpu().numpy())
P = {k: np.concatenate(v).astype(np.float64) for k, v in P.items()}; os_ = OOD_SETS[:2]


def show(tag, cost, q):
    nll = lambda s: -np.log(q[s][np.arange(len(Y[s])), Y[s]] + 1e-12).mean(); e = {s: ent(q[s]) for s in sets}
    print(f"{tag:28s} cost {cost:4.0f} | " + " | ".join(f"{s} {100*(q[s].argmax(1)==Y[s]).mean():.2f} {nll(s):.4f} {ece(q[s], Y[s]):.2f}" for s in Y) + " | H " + " ".join(f"{auc(e['test'], e[u]):.1f}" for u in os_), flush=True)


show("teacher", 12, {s: P["T", 12, s] for s in sets})
for m in a.m:
    for n in FL: show(f"m={m:<2d} {n} tail alone", 12, {s: P[n, m, s] for s in sets})
    for n in FL: show(f"m={m:<2d} teacher + {n}", 12 + 12 - m, {s: (P["T", 12, s] + P[n, m, s]) / 2 for s in sets})
    if len(FL) > 1: show(f"m={m:<2d} teacher + all tails", 12 + len(FL) * (12 - m), {s: (P["T", 12, s] + sum(P[n, m, s] for n in FL)) / (1 + len(FL)) for s in sets})
print(f"TAILS_DONE {time.time()-t0:.0f}s")
