"""paired comparison of two saved runs (2026-12-17): absolute test / shift NLL (after TS) of both at their own calB-best thermostat, at equal settings, and the 95% CI of the difference
  python pairs.py [--n 5000] TAG1=LABEL1 TAG2=LABEL2 [TAG3=... TAG4=...]      consecutive pairs; difference = second minus first"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, compile_eval as ce  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("tags", nargs="+"); ap.add_argument("--n", type=int, default=5000); ap.add_argument("--all", type=int, default=0); a = ap.parse_args()
for i in range(0, len(a.tags), 2):
    (t1, _, l1), (t2, _, l2) = [x.partition("=") for x in a.tags[i:i + 2]]; A, B = ce.Res(t1, a.n), ce.Res(t2, a.n); b1, b2 = A.best() or "base", B.best() or "base"; print(f"\n{l2}  minus  {l1}")
    com = [c for c in A.cfgs if c in B.cfgs and c not in ("lla",) and not c.startswith("mcd")]
    for c1, c2 in [(b1, b2)] + [(c, c) for c in (com if a.all else ["base"])]:
        x, y = [(R.m(c, ["test"]), R.m(c, ce.SHIFT)) for R, c in ((A, c1), (B, c2))]; t, s, u = ce.ci(B, c2, A, c1, ["test"]), ce.ci(B, c2, A, c1, ce.SHIFT), ce.ci(B, c2, A, c1, ce.SHIFT, "acc")
        print(f"  {c1:>12s} | {c2:<12s} test {x[0][0]:.2f}/{x[0][1]:.4f} -> {y[0][0]:.2f}/{y[0][1]:.4f} [{t[0]:+.4f}, {t[1]:+.4f}]   shift {x[1][0]:.2f}/{x[1][1]:.4f} -> {y[1][0]:.2f}/{y[1][1]:.4f} [{s[0]:+.4f}, {s[1]:+.4f}]  acc [{u[0]:+.2f}, {u[1]:+.2f}]")
