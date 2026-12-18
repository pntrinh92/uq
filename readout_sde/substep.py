"""Is the compiled network a flow map (2026-12-17)? Every block split into m equal Euler steps with the clock held at the start of the block: 12 m steps.
An exact flow with constant velocity inside a block gives the same output for every m; a discrete network does not.
  python substep.py MODEL=LABEL ... [--n 2500]        accuracy, NLL (temperature fitted on calB for every m) on test and on the five shift sets"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
import compile_eval, rsde2  # noqa: E402
from rsde2 import amp, dev  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("models", nargs="+"); ap.add_argument("--n", type=int, default=2500); ap.add_argument("--bs", type=int, default=50); ap.add_argument("--mem", type=float, default=0.02); ap.add_argument("--ms", default="1,2,4"); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(a.mem); SETS = ["test", "v2", "sketch", "r", "a", "c"]; ms = [int(m) for m in a.ms.split(",")]
print(f"{'network':36s} {'steps':>5s} | test acc    NLL | shift acc    NLL")
for it in a.models:
    spec, _, lab = it.partition("="); R = compile_eval.make(spec, a.bs); R.vit.requires_grad_(False); bl = [getattr(b, "blk", b) for b in R.vit.blocks]; T, res = {}, {m: {} for m in ms}
    for st in ["calB"] + SETS:
        arr = np.load(f"{rsde2.U8}/{st}.npy", mmap_mode="r"); mt = dict(np.load(f"{rsde2.U8}/{st}_meta.npz")); ix = np.arange(len(arr)); ix = ix[:: max(1, len(ix) // a.n)][:a.n]; y = torch.from_numpy(mt["y"][ix]).long(); cm = torch.from_numpy(mt["cmap"]).to(dev) if "cmap" in mt else None
        out = {m: [] for m in ms}
        for i in range(0, len(ix), a.bs):
            with torch.no_grad(), amp():
                x0 = R.embed(R.imgs(np.asarray(arr[ix[i:i + a.bs]]))).float()
                for m in ms:
                    x = x0
                    for b in bl:
                        for _ in range(m): u = b.ls1(b.attn(b.norm1(x))); x = x + (u + b.ls2(b.mlp(b.norm2(x + u)))) / m
                    l = R.vit.head(R.feat(x[:, 0])).float(); out[m].append((l if cm is None else l[:, cm]).cpu())
        for m in ms:
            l = torch.cat(out[m]).double()
            if st == "calB": T[m] = float(np.exp(minimize_scalar(lambda t: float(F.cross_entropy(l / np.exp(t), y)), bounds=(-2, 2), method="bounded").x))
            res[m][st] = (100 * float((l.argmax(1) == y).double().mean()), float(F.cross_entropy(l / T[m], y)))
    for m in ms: s = np.mean([res[m][q] for q in SETS[1:]], 0); print(f"{lab or spec:36s} {12 * m:5d} | {res[m]['test'][0]:8.2f} {res[m]['test'][1]:.4f} | {s[0]:9.2f} {s[1]:.4f}", flush=True)
    del R, bl; torch.cuda.empty_cache()
