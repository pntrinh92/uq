"""Why does fixed-clock FM help under shift (2026-12-17)? Distance to the network's own flow, ID and shifted images, compiled networks with / without FM.
  path      |x_k - s_k| / |s_k| of the student's own rollout, mean over tokens, at depth 12 and mean over depths
  field     |F(s_k) - d_k| / |d_k|        teacher-forced velocity error at the network's states
  straight  |F(s_k + u d_k) - F(s_k)| / |F(s_k)|, u = 1/2   change of the velocity along the segment (0 = the block is an exact flow map)
  python why_fm.py MODEL=LABEL ... [--n 500]"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch  # noqa: E402
import compile_eval, rsde2  # noqa: E402
from rsde2 import amp, dev  # noqa: E402
from train_arms import step_block  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("models", nargs="+"); ap.add_argument("--n", type=int, default=500); ap.add_argument("--bs", type=int, default=25); ap.add_argument("--mem", type=float, default=0.02); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(a.mem); T = compile_eval.make(compile_eval.TEACHER, a.bs); T.vit.requires_grad_(False); SETS = ["test", "v2", "sketch", "r", "a", "c"]
blk_of = lambda R, k: getattr(R.vit.blocks[k], "blk", R.vit.blocks[k]); rel = lambda x, y: (x - y).norm(dim=-1) / y.norm(dim=-1)
print(f"{'network':34s} " + " | ".join(f"{q:>22s}" for q in ("path, depth 12", "path, mean depth", "field error", "straightness")) + "    (test / mean of 5 shifts; all tokens)\n" + " " * 35 + "the same for the class token")
for it in a.models:
    spec, _, lab = it.partition("="); R = compile_eval.make(spec, a.bs); R.vit.requires_grad_(False); out = {}
    for st in SETS:
        arr = np.load(f"{rsde2.U8}/{st}.npy", mmap_mode="r"); ix = np.arange(len(arr)); ix = ix[:: max(1, len(ix) // a.n)][:a.n]; acc = []
        for i in range(0, len(ix), a.bs):
            with torch.no_grad(), amp():
                s = T.embed(T.imgs(np.asarray(arr[ix[i:i + a.bs]]))).float(); x = s; row = []
                for k in range(12):
                    s1 = step_block(T.vit.blocks[k], s); d = s1 - s; b = blk_of(R, k); f0 = step_block(b, s) - s; fu = step_block(b, s + .5 * d) - s - .5 * d; x = step_block(b, x)
                    row.append(torch.stack([rel(x, s1), rel(f0, d), rel(fu, f0)], -1)); s = s1
            acc.append(torch.stack(row, 1).cpu())                 # (B, 12, tokens, 3)
        v = torch.cat(acc); out[st] = [(v[:, 11, q, 0].mean(), v[:, :, q, 0].mean(), v[:, :, q, 1].median(), v[:, :, q, 2].median()) for q in (slice(None), slice(0, 1))]
    for q, l in ((0, lab or spec), (1, "   class token")): print(f"{l:34s} " + " | ".join(f"{float(out['test'][q][j]):10.3f} /{np.mean([float(out[s][q][j]) for s in SETS[1:]]):10.3f}" for j in range(4)), flush=True)
    del R; torch.cuda.empty_cache()
