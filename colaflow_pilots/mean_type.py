"""How to average the passes: probabilities (arithmetic) or logits (geometric)? (pilot, 2026-12-12)

The gain of a noise average has a drift part (the mean logit moves) and a spread part (the softmax is averaged over the spread of the logits).
The geometric mean keeps the drift only; it has less Monte Carlo variance at 2 passes. q_a: power mean with exponent a (a = 1 arithmetic, a -> 0 geometric).
Systems as in bench_multi.py: kind:fields:noise:S. Usage: python mean_type.py --fields V=.. R=.. --sys anti:R:Lr2:8 ... [--sub 4]
"""
import argparse, sys, types
ap = argparse.ArgumentParser(); ap.add_argument("--fields", nargs="+", required=True); ap.add_argument("--sys", nargs="+", required=True); ap.add_argument("--sub", type=int, default=4); ap.add_argument("--bs", type=int, default=250); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
sys.path.insert(0, "/home/ai4life/trinhpn/uq/imagenet_ladder")
import numpy as np, torch
src = open("/home/ai4life/trinhpn/uq/colaflow_pilots/bench_multi.py").read().split("\n@torch.no_grad()\ndef main():")[0]   # forward, noise_of, plan of the benchmark
sys.argv = ["bench_multi.py", "--fields", *a.fields, "--sys", *a.sys, "--mem", "0.08"]; B = types.ModuleType("bm"); B.__file__ = "bench_multi.py"; exec(compile(src, "bench_multi.py", "exec"), B.__dict__)
from inl_common import get_npy, val_split
sp = val_split(); test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False)); sets = {"calB": ("val", np.sort(sp["calB"])[:: max(1, a.sub // 2)]), "test": ("val", test[:: a.sub]), "shift": ("shift", np.arange(len(get_npy("shift_labels")))[:: a.sub])}


def ece(c, r):
    e = 0.0
    for lo in np.arange(15) / 15:
        q = (c > lo) & (c <= lo + 1 / 15)
        if q.any(): e += q.mean() * abs(c[q].mean() - r[q].mean())
    return 100 * e


with torch.no_grad():
    for s in a.sys:
        pl = B.plan(s); out = {}
        for name, (src_, ix) in sets.items():
            arr, y = get_npy(f"{src_}_x0"), torch.from_numpy(np.asarray(get_npy(f"{src_}_labels", mmap=False)[ix]).astype(np.int64)).cuda()
            for bi, i in enumerate(range(0, len(ix), a.bs)):
                x0 = torch.from_numpy(np.asarray(arr[ix[i:i + a.bs]], dtype=np.float32)).cuda(); L = []
                for j, (f, nz, draw, sign, fl) in enumerate(pl):
                    torch.manual_seed(100003 * (a.seed + 1) + 1009 * draw + 7 * bi)
                    with torch.autocast("cuda", dtype=torch.bfloat16): L.append(B.forward(B.FIELD[f], B.mirror(x0) if fl else x0, B.noise_of(nz, draw, sign, j)).log_softmax(-1))
                for S in (2, 4, 8):
                    if S > len(L): break
                    l = torch.stack(L[:S]); yy = y[i:i + a.bs]
                    for al in (1.0, 0.5, 0.0):
                        q = l.mean(0) if al == 0 else (al * l).logsumexp(0) / al; q = q.log_softmax(-1); c, pr = q.exp().max(-1); out.setdefault((S, al, name), []).append(torch.stack([-q[torch.arange(len(yy)), yy], c, (pr == yy).float()]).cpu().numpy())
        for S in (2, 4, 8):
            for al in (1.0, 0.5, 0.0):
                if (S, al, "test") in out:
                    r = {n: np.concatenate(out[S, al, n], 1) for n in sets}; print(f"{s:28s} S{S} power {al:.1f} | " + " | ".join(f"{n} {100*v[2].mean():.2f} {v[0].mean():.4f} {ece(v[1], v[2].astype(bool)):.2f}" for n, v in r.items()), flush=True)
print("MEANTYPE_DONE")
