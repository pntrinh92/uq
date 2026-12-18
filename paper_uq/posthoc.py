"""Temperature scaling and Brier score for every system of bench_multi.py --probs (CPU only, 2026-12-12).

The averaged prediction q of a system is sharpened or softened, q^(1/T) / Z, with T fitted on the calB NLL of the same system (the usual post-hoc step, given to every method).
Usage: python posthoc.py [--seed 1] [--sys iid:V:0:1@1 ...]      default: every saved system and prefix
"""
import argparse, glob, os
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--sys", nargs="*", default=[]); a = ap.parse_args(); torch.set_num_threads(16)
D = "/data/trinhpn/uq_ckpt/imagenet/uqnew/multi/probs"; enc = lambda s: s.replace(":", "_").replace(",", "-"); path = lambda s, n: f"{D}/{s}__{n}__s{a.seed}.npz"


def ece(c, r):
    e = 0.0
    for lo in np.arange(15) / 15:
        q = (c > lo) & (c <= lo + 1 / 15)
        if q.any(): e += q.mean() * abs(c[q].mean() - r[q].mean())
    return 100 * e


def get(s, S, n):
    z = np.load(path(s, n)); p = torch.from_numpy(z[f"p_{S}"].astype(np.float32)).clamp_min(3e-8); return p.log(), torch.from_numpy(z["y"].astype(np.int64))


def metrics(l, y, T=1.0):
    l = (l / T).log_softmax(-1); p = l.exp(); c, pr = p.max(-1); ok = (pr == y); brier = (p.pow(2).sum(-1) - 2 * p.gather(1, y[:, None])[:, 0] + 1).mean(); return float(-l.gather(1, y[:, None]).mean()), ece(c.numpy(), ok.numpy()), 100 * float(brier), 100 * float(ok.float().mean())


todo = [(enc(s.split("@")[0]), int(s.split("@")[1])) for s in a.sys] or [(os.path.basename(f).split("__")[0], int(k[2:])) for f in sorted(glob.glob(f"{D}/*__calB__s{a.seed}.npz")) for k in np.load(f).files if k.startswith("p_")]
print(f"{'system':34s} S    T    | test NLL ECE Brier -> with TS NLL ECE | shift NLL ECE Brier -> with TS NLL ECE")
for s, S in todo:
    if not all(os.path.exists(path(s, n)) for n in ("calB", "test", "shift")): continue
    l, y = get(s, S, "calB"); g = np.exp(np.linspace(np.log(0.6), np.log(1.7), 60)); f = [metrics(l, y, t)[0] for t in g]; T = float(g[int(np.argmin(f))]); line = f"{s:34s} {S:<3d} {T:.3f} |"
    for n in ("test", "shift"):
        l, y = get(s, S, n); r, q = metrics(l, y), metrics(l, y, T); line += f" {r[0]:.4f} {r[1]:.2f} {r[2]:.2f} -> {q[0]:.4f} {q[1]:.2f} |"
    print(line, flush=True)
