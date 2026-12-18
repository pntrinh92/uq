"""Learn the diffusion of a path-coupled pair of fields on the calibration set (2026-12-12).

Field A is driven by +W and field B by -W (the same standard normal draws); the prediction is the mean of the two softmax outputs. Every field has its own
noise levels sigma[k, site, type] (types as in learn_noise.py); the weights are frozen. 2 x 144 positive numbers are fitted by the NLL of the pair mean on calB.
    --coupling anti   B uses -W (first-order noise cancels as far as the fields respond alike)
               iid    B uses independent noise (control: the same model with its own best levels)
               same   B uses +W (control)
Usage: python learn_pair.py <tag> A=<ckpt[+ckpt]> B=<ckpt[+ckpt]> [--coupling anti] [--epochs 6] [--lr 0.04] [--init 0.2 0.15] [--S 4] [--sub 4]
Saves learned_<tag>_A.pt and learned_<tag>_B.pt for bench_multi.py (noise L<tag>_A,L<tag>_B).
"""
import argparse, math, os, sys, time
sys.path.insert(0, "/home/ai4life/trinhpn/uq/imagenet_ladder")
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import OOD_SETS, get_npy, readout, val_split
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("nets", nargs=2); ap.add_argument("--types", nargs="+", default=["tok", "img", "cls", "path"]); ap.add_argument("--epochs", type=float, default=6); ap.add_argument("--lr", type=float, default=0.04)
ap.add_argument("--init", type=float, nargs=2, default=[0.2, 0.15]); ap.add_argument("--S", type=int, default=4); ap.add_argument("--sub", type=int, default=4); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--coupling", default="anti"); ap.add_argument("--mem", type=float, default=0.13); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(a.mem); torch.manual_seed(0); torch.backends.cuda.matmul.allow_tf32 = True; dev, K, d = torch.device("cuda"), 12, 768; OUT = "/data/trinhpn/uq_ckpt/imagenet/uqnew/anti"; vit = cf.load_models(dev).eval(); T = len(a.types)


def load_field(spec):
    ns = [cf.load_net(c, dev).eval().requires_grad_(False) for c in spec.split("+")]; o = ns[0]; assert all(float(n.w["ada"].abs().max()) == 0 for n in ns)
    for grp in ("w", "b"):
        for n, prm in getattr(o, grp).items(): prm.data = sum(getattr(m, grp)[n].data for m in ns) / len(ns)
    return o


names = [n.split("=")[0] for n in a.nets]; nets = [load_field(n.split("=")[1]) for n in a.nets]; logs = torch.empty(2, K, 3, T, device=dev)
for m in range(2):
    for j, t in enumerate(a.types): logs[m, :, :, j] = math.log(a.init[m] if t == "tok" else a.init[m] / 4)
logs.requires_grad_(True); gen = torch.Generator(device=dev)
sp = val_split(); test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False)); every = lambda n: np.arange(n)[:: a.sub]; cal = np.sort(sp["calB"])
sets = {"calB": ("val", cal[:: max(1, a.sub // 2)]), "test": ("val", test[:: a.sub]), "shift": ("shift", every(len(get_npy("shift_labels"))))}
sets.update({o: (o, every(len(get_npy(f"{o}_labels")))) for o in OOD_SETS[:2]}); Y = {s: np.asarray(get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in ("calB", "test", "shift")}
load = lambda arr, ix: torch.from_numpy(np.asarray(arr[ix], dtype=np.float32)).to(dev)


def one_pass(m, x, sig, seed, sign):
    """field m driven by sign * W(seed)"""
    net = nets[m]; W, b = net.w, net.b; gen.manual_seed(seed); B, N, _ = x.shape
    def nz(h, k, site):
        C = h.shape[2]; f = 0.0
        for j, t in enumerate(a.types):
            xi = torch.randn({"tok": (B, N, C), "img": (B, 1, C), "cls": (B, 1, C), "path": (B, 1, 1)}[t], device=dev, generator=gen)
            if t == "cls": xi = torch.cat([xi, torch.zeros(B, N - 1, C, device=dev)], 1)
            f = f + sig[m, k, site, j] * xi
        return h * (1 + sign * f).to(h.dtype)
    for k in range(K):
        q, ky, v = F.linear(net.norm(x), W["qkv"][k], b["qkv"][k]).view(B, N, 3, net.heads, d // net.heads).permute(2, 0, 3, 1, 4)
        o = nz(F.linear(F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(B, N, d), W["proj"][k], b["proj"][k]), k, 0)
        x = x + o + nz(F.linear(nz(F.gelu(F.linear(net.norm(x + o), W["fc1"][k], b["fc1"][k])), k, 1), W["fc2"][k], b["fc2"][k]), k, 2)
    return readout(vit, x)[1].float()


def pair(x, sig, s):
    """logits of A and B for pair number s; the sign roles alternate with s"""
    sg = 1.0 if s % 2 == 0 else -1.0; sb = {"anti": (2 * s, -sg), "iid": (2 * s + 1, 1.0), "same": (2 * s, sg)}[a.coupling]
    return one_pass(0, x, sig, 2 * s, sg), one_pass(1, x, sig, *sb)


arr, yc = get_npy("val_x0"), np.asarray(get_npy("val_labels", mmap=False)); opt = torch.optim.Adam([logs], lr=a.lr); steps = int(a.epochs * len(cal) / a.bs); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
g = np.random.default_rng(0); order = np.concatenate([g.permutation(cal) for _ in range(int(a.epochs) + 1)]); run, t0 = [], time.time()
for s in range(steps):
    ix = np.sort(order[s * a.bs:(s + 1) * a.bs]); x = load(arr, ix); y = torch.from_numpy(yc[ix]).to(dev).long(); i = torch.arange(len(ix), device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16): la, lb = pair(x, logs.exp(), 10_000_000 + s)
    loss = (math.log(2) - torch.logaddexp(la.log_softmax(-1)[i, y], lb.log_softmax(-1)[i, y])).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step(); logs.data.clamp_(math.log(1e-3), 0.0); run.append(loss.detach())
    if (s + 1) % 100 == 0: print(f"step {s+1}/{steps} calB pair NLL (running) {float(torch.stack(run).mean()):.4f} | " + " | ".join(f"{names[m]} " + " ".join(f"{t} {logs.exp()[m, ..., j].mean():.3f}" for j, t in enumerate(a.types)) for m in range(2)) + f" | {time.time()-t0:.0f}s", flush=True); run = []
sig = logs.detach().exp()
for m in range(2): torch.save({"sigma": sig[m].cpu(), "types": a.types}, f"{OUT}/learned_{a.tag}_{names[m]}.pt")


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
                with torch.autocast("cuda", dtype=torch.bfloat16): la, lb = pair(load(ar, ix[i:i + 125]), sig, 1000 * (i // 125) + j)
                qa, qb = (l.softmax(-1).cpu().numpy().astype(np.float64) for l in (la, lb)); pp.append(qa + qb); hh.append(ent(qa) + ent(qb))
            P[s] = P[s] + np.concatenate(pp); H[s] = H[s] + np.concatenate(hh)
        S = 2 * (j + 1); q = {s: P[s] / S for s in sets}; e = {s: ent(q[s]) for s in sets}; mi = {s: e[s] - H[s] / S for s in sets}; os_ = OOD_SETS[:2]
        print(f"{a.tag} {a.coupling} learned S{S} | " + " | ".join(f"{s} {100*(q[s].argmax(1)==Y[s]).mean():.2f} {nll(q[s], s):.4f} {ece(q[s], Y[s]):.2f}" for s in Y) + " | H " + " ".join(f"{auc(e['test'], e[u]):.1f}" for u in os_) + " MI " + " ".join(f"{auc(mi['test'], mi[u]):.1f}" for u in os_), flush=True)
print("LEARNPAIR_DONE", flush=True)
