"""Tables from the per-image files of colaflow_pilots/bench_multi.py (CPU only, 2026-12-12).

For every system and prefix S: accuracy, NLL, ECE (15 equal-width bins), AURC (risk-coverage by confidence, x1000), AUROC of "the prediction is wrong"
from the confidence, OOD AUROC from the entropy (ID = test), and the paired difference of the NLL to a reference with a 95% interval.
Usage: python multi_table.py --sets test,shift --ref iid:V:d0.1:8@8 --sys iid:V:0:1@1 anti:V,BF:g0.1,g0.05:4@2 ...   (system@prefix; default: every file, every prefix)
"""
import argparse, glob, os, re
import numpy as np
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument("--sets", default="test,shift"); ap.add_argument("--ref", default=""); ap.add_argument("--sys", nargs="*", default=[]); ap.add_argument("--ood", default=""); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--csub", type=int, default=5); a = ap.parse_args()
D = "/data/trinhpn/uq_ckpt/imagenet/uqnew/multi"; enc = lambda s: s.replace(":", "_").replace(",", "-")
path = lambda s, name: f"{D}/{enc(s)}__{name}{f'_{a.csub}' if name == 'c' and a.csub > 1 else ''}__s{a.seed}.npz"


def ece(c, r):
    e = 0.0
    for lo in np.arange(15) / 15:
        q = (c > lo) & (c <= lo + 1 / 15)
        if q.any(): e += q.mean() * abs(c[q].mean() - r[q].mean())
    return 100 * e


def aurc(c, r):
    o = np.argsort(-c, kind="stable"); return 1000 * (np.cumsum(1 - r[o]) / np.arange(1, len(r) + 1)).mean()


def load(s, S, name):
    f = path(s, name)
    if not os.path.exists(f): return None
    z = np.load(f); return {k: z[f"{k}_{S}"] for k in ("nll", "conf", "pred", "ent", "eent")} | {"y": z["y"]} if f"nll_{S}" in z else None


for name in a.sets.split(","):
    if a.sys: todo = [(s.split("@")[0], int(s.split("@")[1])) for s in a.sys]
    else:
        todo = []
        for f in sorted(glob.glob(f"{D}/*__{name}{f'_{a.csub}' if name == 'c' and a.csub > 1 else ''}__s{a.seed}.npz")):
            s = os.path.basename(f).split("__")[0]; todo += [(s, int(S)) for S in np.load(f)["S"]]
    ref = load(a.ref.split("@")[0], int(a.ref.split("@")[1]), name) if a.ref else None
    print(f"== {name}" + (f"   (difference of the NLL to {a.ref})" if ref is not None else "")); print(f"{'system':36s} S    acc     NLL    ECE   AURC  errAUC" + "".join(f" {o[:6]:>6s}" for o in a.ood.split(",") if o) + "   dNLL")
    for s, S in todo:
        r = load(s, S, name)
        if r is None: print(f"{s:36s} {S} missing"); continue
        ok = (r["pred"] == r["y"]).astype(float); c = r["conf"].astype(float); line = f"{s:36s} {S:<3d} {100*ok.mean():6.2f} {r['nll'].mean():.4f} {ece(c, ok):5.2f} {aurc(c, ok):6.2f} {100*roc_auc_score(1-ok, -c):6.2f}"
        for o in [o for o in a.ood.split(",") if o]:
            q = load(s, S, o); line += f" {100*roc_auc_score(np.r_[np.zeros(len(r['ent'])), np.ones(len(q['ent']))], np.r_[r['ent'], q['ent']]):6.2f}" if q is not None else "      -"
        if ref is not None: dd = r["nll"].astype(float) - ref["nll"]; line += f"   {dd.mean():+.4f} ± {1.96*dd.std()/len(dd)**.5:.4f}"
        print(line)
