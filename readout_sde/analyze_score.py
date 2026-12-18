"""Tables for the score-model thermostats (rsde_score.py runs): absolute metrics per config, TS on calB for every config,
and paired bootstrap intervals of the mean shift NLL against a reference config (default: the OU kernel run through the
same code path with the same noise, sm:0.7+smz:1). Usage: python analyze_score.py TAG [--ref CFG] [--boot 2000]"""
import argparse
import numpy as np
from analyze import RES, SHIFT, ece, aurc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--ref", default="sm:0.7+smz:1"); ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(); z = np.load(f"{RES}/{a.tag}.npz"); cfgs = list(z["cfgs"]); get = lambda c, s, k: z[f"{c}|{s}|{k}"]
    y = {s: z[f"y|{s}"] for s in ["calB", "test"] + SHIFT}
    print(f"{a.tag}: {len(y['test'])} test images; shift = mean over {', '.join(SHIFT)}; all after TS fitted on calB")
    print(f"{'config':26s} {'T':>5s} {'calB NLL':>8s} | {'test acc':>8s} {'NLL':>7s} {'ECE':>5s} | " + " ".join(f"{s:>7s}" for s in SHIFT)
          + f" | {'shift NLL':>9s} {'acc':>6s} {'ECE':>5s} {'AURC':>6s}")
    for c in cfgs:
        T = float(z["T"][cfgs.index(c)]); r = {s: (get(c, s, "pred") == y[s]).astype(float) for s in ["test"] + SHIFT}
        nll = {s: get(c, s, "nll_ts").mean() for s in ["calB", "test"] + SHIFT}
        print(f"{c:26s} {T:5.2f} {nll['calB']:8.4f} | {100 * r['test'].mean():8.2f} {nll['test']:7.4f} {ece(get(c, 'test', 'conf_ts'), r['test']):5.2f} | "
              + " ".join(f"{nll[s]:7.4f}" for s in SHIFT) + f" | {np.mean([nll[s] for s in SHIFT]):9.4f} {np.mean([100 * r[s].mean() for s in SHIFT]):6.2f} "
              f"{np.mean([ece(get(c, s, 'conf_ts'), r[s]) for s in SHIFT]):5.2f} {np.mean([aurc(get(c, s, 'conf_ts'), r[s]) for s in SHIFT]):6.1f}")
    if a.ref not in cfgs: return
    rng = np.random.default_rng(0); idx = {s: rng.integers(0, len(y[s]), (a.boot, len(y[s]))) for s in SHIFT + ["test"]}
    print(f"\npaired bootstrap ({a.boot} resamples of images within each set), difference to {a.ref}: estimate [95% interval]")
    for c in cfgs:
        if c == a.ref: continue
        d = {s: get(c, s, "nll_ts").astype(np.float64) - get(a.ref, s, "nll_ts").astype(np.float64) for s in SHIFT + ["test"]}
        sh = np.mean([d[s].mean() for s in SHIFT]); bs = np.mean([d[s][idx[s]].mean(1) for s in SHIFT], 0)
        te = d["test"].mean(); bt = d["test"][idx["test"]].mean(1)
        print(f"{c:26s} shift NLL {sh:+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]   "
              f"test NLL {te:+.4f} [{np.percentile(bt, 2.5):+.4f}, {np.percentile(bt, 97.5):+.4f}]")


if __name__ == "__main__":
    main()
