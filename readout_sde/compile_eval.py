"""Thermalized readout on every compiled ViT-B checkpoint (2026-12-17): which way of compiling helps the SDE?

Model names:  cf:<tag[+tag...]>:<N>[:fix]     ckpt = /data/trinhpn/uq_ckpt/imagenet/<tag>_flownet.pt; a+b = average of the weights
              N Euler steps; with ':fix' the clock stays at the start of a block (the convention of the fixed-clock FM loss), so the
              sub-steps of block k all use the weights at t = k / 12.
  python compile_eval.py fit cf:A:12 cf:B:12 ...         training laws, one pass over the 100k images for all models together
  python compile_eval.py run cf:A:12 TAG cfg ...          [rsde2 options]
  python compile_eval.py table [--n 5000] TAG=LABEL ...   absolute table: plain network and the thermostat at its calB-best setting
"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch  # noqa: E402
import rsde2, rsde_flow  # noqa: E402
from rsde2 import dev  # noqa: E402
from exact_flow import Fast  # noqa: E402

CK = rsde_flow.CK; TEACHER = rsde_flow.TEACHER; SHIFT = ["v2", "sketch", "r", "a", "c"]; RES = "/ephemeral/trinhpn_uq/rsde/res"


def load_avg(tags):
    from compile_flow import net_from_state
    sds = [torch.load(f"{CK}/{t}_flownet.pt", map_location="cpu") for t in tags]
    sd = {k: (sum(d[k] for d in sds) / len(sds) if sds[0][k].is_floating_point() else sds[0][k]) for k in sds[0]}
    net = net_from_state(sd); net.load_state_dict(sd); return net.eval()          # on the CPU: the blocks are folded there, then moved


class CF(rsde_flow.FlowReadout):
    def __init__(s, spec, bs=100):
        f = spec.split(":"); tags, N, fix = f[1].split("+"), int(f[2]), len(f) > 3 and f[3] == "fix"
        rsde2_base = rsde_flow.Base; rsde2_base.__init__(s, TEACHER, bs); net = load_avg(tags); proto = s.vit.blocks[0].cpu(); s.vit.blocks = torch.nn.Sequential(); torch.cuda.empty_cache(); m = N // 12
        t = lambda j: (j // m) / 12 if fix else j / N
        B = {u: rsde_flow.fold_at(net, proto, u) for u in sorted({t(j) for j in range(N)})}          # sub-steps with the same clock share one block
        s.vit.blocks = torch.nn.Sequential(*[rsde_flow.EulerBlock(B[t(j)], 12.0 / N) for j in range(N)]).to(dev).eval(); s.vit.requires_grad_(False); del B
        del net, proto; torch.cuda.empty_cache(); s.K, s.h = N, 12.0 / N
        old = f"flow_{tags[0]}_N{N}"; s.name = old if len(tags) == 1 and not fix and os.path.exists(f"{rsde2.OUT}/stats/{old}.pt") else f"cf_{'+'.join(tags)}_N{N}" + ("_fix" if fix and m > 1 else "")

    load_laws = Fast.load_laws


def make(name, bs=100):
    if name.startswith("arm:"): from train_arms import Arm; return Arm(name, bs)          # train_arms.py
    return CF(name, bs) if name.startswith("cf:") else Fast(name, bs)


def ece(c, r):
    e = 0.0
    for lo in np.arange(15) / 15:
        m = (c > lo) & (c <= lo + 1 / 15)
        if m.any(): e += m.mean() * abs(c[m].mean() - r[m].mean())
    return 100 * e


class Res:
    """saved run restricted to the images of an n-per-set run (stride rule of rsde2.run)"""
    def __init__(s, tag, n): s.z = np.load(f"{RES}/{tag}.npz"); s.n = n; s.cfgs = [str(c) for c in s.z["cfgs"]]
    def get(s, c, st, k):
        v = s.z[f"{c}|{st}|{k}"] if c else s.z[f"y|{st}"]; full = {"calB": 5000, "test": 10000, "v2": 10000, "sketch": 10000, "r": 10000, "a": 7500, "c": 15000}[st]
        want = len(range(0, full, max(1, full // s.n))) if s.n else full
        return v if len(v) == want else v[:: max(1, full // s.n)]
    def has(s, c): return c in s.cfgs
    def m(s, c, sets):
        o = []
        for st in sets:
            y, p = s.get(None, st, "y"), s.get(c, st, "pred"); r = (p == y).astype(float); o.append((100 * r.mean(), s.get(c, st, "nll_ts").mean(), ece(s.get(c, st, "conf_ts"), r), s.get(c, st, "nll").mean()))
        return np.mean(o, 0)
    def best(s):
        c = [c for c in s.cfgs if c.split(":")[0] in ("ou", "opt", "Gam") and "+" not in c]; cb = {q: s.get(q, "calB", "nll_ts").mean() for q in c}; b = min(cb, key=cb.get)
        return b if cb[b] < s.get("base", "calB", "nll_ts").mean() else None


def ci(A, ca, B, cb, sets, k="nll_ts", nb=2000):
    rng = np.random.default_rng(0); d = np.zeros(nb)
    for st in sets:
        if k == "acc": v = 100 * ((A.get(ca, st, "pred") == A.get(None, st, "y")).astype(float) - (B.get(cb, st, "pred") == B.get(None, st, "y")))
        else: v = A.get(ca, st, k) - B.get(cb, st, k)
        n = len(v); d += np.array([v[rng.integers(0, n, n)].mean() for _ in range(nb)]) / len(sets)
    return np.percentile(d, [2.5, 97.5])


def table(a):
    runs = {}
    print(f"{'model':46s} {'setting':>9s} | test acc    NLL   ECE | shift acc    NLL   ECE | shift NLL V2 Sketch R A C")
    for it in a.tags:
        t, _, lab = it.partition("=")
        if not os.path.exists(f"{RES}/{t}.npz"): print(f"{lab or t:46s}  [not finished]"); continue
        R = runs[t] = Res(t, a.n); b = R.best()
        for c in ["base"] + ([b] if b else []) + (["flip"] if R.has("flip") else []) + ([b + "+flip"] if b and R.has(b + "+flip") else []):
            x, y = R.m(c, ["test"]), R.m(c, SHIFT); print(f"{lab or t:46s} {'plain' if c == 'base' else c:>9s} | {x[0]:8.2f} {x[1]:.4f} {x[2]:5.2f} | {y[0]:9.2f} {y[1]:.4f} {y[2]:5.2f} | " + " ".join(f"{R.m(c, [q])[1]:.4f}" for q in SHIFT))
    ref = a.tags[0].partition("=")[0]
    if ref in runs and len(runs) > 1:
        A0 = runs[ref]; b0 = A0.best() or "base"; print(f"\npaired 95% CI against {a.tags[0].partition('=')[2] or ref} with its own calB-best thermostat ({b0}):   test NLL | shift NLL | test acc | shift acc")
        for it in a.tags[1:]:
            t, _, lab = it.partition("=")
            if t not in runs: continue
            R = runs[t]; b = R.best() or "base"; print(f"  {lab or t:44s} {b:>9s}  " + " | ".join("[%+.4f, %+.4f]" % tuple(ci(R, b, A0, b0, s, k)) for s, k in ((["test"], "nll_ts"), (SHIFT, "nll_ts"), (["test"], "acc"), (SHIFT, "acc"))))


if __name__ == "__main__":
    rsde2.Readout = make
    if sys.argv[1] == "fit":
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("CF_MEM", "0.06"))); rsde_flow.FlowReadout.keep_kv = False; rsde2.fit(sys.argv[2:]); sys.exit()
    if sys.argv[1] == "table":
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("tags", nargs="+"); ap.add_argument("--n", type=int, default=5000); table(ap.parse_args()); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("model"); ap.add_argument("tag"); ap.add_argument("cfg", nargs="*"); ap.add_argument("--S", type=int, default=32); ap.add_argument("--bs", type=int, default=50)
    ap.add_argument("--sets", default="calB,test,v2,sketch,r,a,c"); ap.add_argument("--n", type=int, default=5000); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mem", type=float, default=0.05)
    rsde2.run(ap.parse_args())
