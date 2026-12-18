"""Aggregate the readout sweeps (rsde2.py, tags sw_*): calB-only choice of the thermostat strength, tables vs baselines,
OOD scores, depth-invariance of the total forgetting rate. Usage: python analyze.py [tag ...]"""
import glob, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score

RES = "/ephemeral/trinhpn_uq/rsde/res"; SHIFT = ["v2", "sketch", "r", "a", "c"]; GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DEPTH = {"vitl": 24, "deit3l": 24}


def ece(c, r):
    e = 0.0
    for lo in np.arange(15) / 15:
        m = (c > lo) & (c <= lo + 1 / 15)
        if m.any(): e += m.mean() * abs(c[m].mean() - r[m].mean())
    return 100 * e


def aurc(c, r): o = np.argsort(-c, kind="stable"); return 1000 * np.mean(np.cumsum(1 - r[o]) / np.arange(1, len(r) + 1))
def auroc(si, so): return 100 * roc_auc_score(np.r_[np.zeros(len(si)), np.ones(len(so))], np.r_[si, so])
def fpr95(si, so): return 100 * (si >= np.percentile(so, 5)).mean()


def load(tag):
    z = np.load(f"{RES}/{tag}.npz"); cfgs = list(z["cfgs"]); get = lambda c, s, k: z[f"{c}|{s}|{k}"]
    return z, cfgs, get


def metrics(get, c, s, y):
    r = (get(c, s, "pred") == y).astype(float); return dict(acc=100 * r.mean(), nll=get(c, s, "nll_ts").mean(), ece=ece(get(c, s, "conf_ts"), r), aurc=aurc(get(c, s, "conf_ts"), r), nll_raw=get(c, s, "nll").mean())


def main(tags):
    summ = []
    for tag in tags:
        z, cfgs, get = load(tag); y = {s: z[f"y|{s}"] for s in ["calB", "test"] + SHIFT}; short = tag[3:]; K = DEPTH.get(short, 12)
        cal = {c: get(c, "calB", "nll_ts").mean() for c in cfgs}
        ok = [s for s in GRID if f"ou:{s}" in cal and cal[f"ou:{s}"] <= cal["base"]]; s_star = max(ok) if ok else None
        s_min = min(GRID, key=lambda s: cal.get(f"ou:{s}", 9)); gamma = lambda s: -(K - 1) * np.log(np.sqrt(1 - s * s))
        shift_nll = {s: np.mean([get(f"ou:{s}", st, "nll_ts").mean() for st in SHIFT]) for s in GRID if f"ou:{s}" in cfgs}; s_or = min(shift_nll, key=shift_nll.get)
        print(f"\n=== {short} (depth {K})  calB NLL base {cal['base']:.4f}; rule (largest s with calB NLL <= base): s* = {s_star}  [calB-min s {s_min}; "
              f"oracle s by mean shift NLL {s_or}]  total rate Gamma(s*) = {gamma(s_star) if s_star else float('nan'):.2f}, Gamma(oracle) = {gamma(s_or):.2f}")
        show = ["base", "flip", "lla", "mcd:0.01:8", "gm:0.6", f"ou:{s_star}"] + ([f"ou:{s_star}+flip"] if f"ou:{s_star}+flip" in cfgs else [])
        print(f"{'config':16s} " + " ".join(f"{s:>22s}" for s in ["test"] + SHIFT) + "   (acc / NLL+TS / ECE+TS)")
        for c in show:
            if c not in cfgs: continue
            row = [metrics(get, c, s, y[s]) for s in ["test"] + SHIFT]
            print(f"{c:16s} " + " ".join(f"{m['acc']:6.2f}/{m['nll']:.4f}/{m['ece']:5.2f}" for m in row))
        base = {s: metrics(get, "base", s, y[s]) for s in ["test"] + SHIFT}
        for c in show[1:]:
            if c not in cfgs: continue
            m = {s: metrics(get, c, s, y[s]) for s in ["test"] + SHIFT}
            summ.append(dict(tag=short, cfg=c.replace(f"ou:{s_star}", "OU*"), d_test_nll=m["test"]["nll"] - base["test"]["nll"], d_test_acc=m["test"]["acc"] - base["test"]["acc"],
                             d_shift_nll=np.mean([m[s]["nll"] - base[s]["nll"] for s in SHIFT]), d_shift_acc=np.mean([m[s]["acc"] - base[s]["acc"] for s in SHIFT]),
                             d_shift_ece=np.mean([m[s]["ece"] - base[s]["ece"] for s in SHIFT]), d_shift_aurc=np.mean([m[s]["aurc"] - base[s]["aurc"] for s in SHIFT]),
                             wins=sum(m[s]["nll"] < base[s]["nll"] for s in SHIFT)))
        # OOD: test (ID) vs ImageNet-O, DTD, and shifted sets as covariate-OOD
        oc = f"ou:{s_star}"; scores = {"MSP": ("base", lambda s: -get("base", s, "conf")), "energy": ("base", lambda s: get("base", s, "energy")),
                                         "Maha(z)": ("base", lambda s: get("base", s, "maha")), "RMaha": ("base", lambda s: get("base", s, "rmaha")),
                                         "KNN": ("base", lambda s: get("base", s, "knn")), "work W (ours)": (oc, lambda s: get(oc, s, "work_m"))}
        print("OOD AUROC / FPR95 (ID = test):  " + "  ".join(f"{s:>12s}" for s in ["imagenet_o", "dtd", "sketch", "c"]))
        for nm, (c, f) in scores.items():
            print(f"  {nm:14s}" + "  ".join(f"{auroc(f('test'), f(s)):6.1f}/{fpr95(f('test'), f(s)):4.0f}" for s in ["imagenet_o", "dtd", "sketch", "c"]))
    if summ:
        print("\n=== summary: change vs the plain network (TS on calB for every method); shift = mean over V2, Sketch, R, A, C")
        print(f"{'backbone':12s} {'method':14s} {'dNLL test':>9s} {'dAcc test':>9s} {'dNLL shift':>10s} {'dAcc shift':>10s} {'dECE shift':>10s} {'dAURC shift':>11s} {'NLL wins':>8s}")
        for r in summ:
            print(f"{r['tag']:12s} {r['cfg']:14s} {r['d_test_nll']:+9.4f} {r['d_test_acc']:+9.2f} {r['d_shift_nll']:+10.4f} {r['d_shift_acc']:+10.2f} {r['d_shift_ece']:+10.2f} {r['d_shift_aurc']:+11.1f} {r['wins']:>6d}/5")


if __name__ == "__main__":
    tags = sys.argv[1:] or sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{RES}/sw_*.npz"))
    main(tags)
