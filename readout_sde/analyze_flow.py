"""Compile vs no compile for the thermalized readout (2026-12-15). Absolute numbers only.

Runs: sw_orig (the discrete ViT-B teacher, rsde2.py) and fl_* (compiled flows, rsde_flow.py):
  fl_r1_12 CoDeS (FM-straightened compile) at 12 Euler steps, fl_r1ms_12/24/48 CoDeS + multi-step fine-tune at N steps,
  fl_r2_12 the no-FM control (same field, rollout distillation only), fl_init_24/48 the teacher's continuous completion
  WITHOUT compile (interpolated weights, untrained; at N = 12 it is the teacher itself).
Rule for the thermostat strength (calB only): the largest strength whose calB NLL after TS is <= the plain model's.
Usage: python analyze_flow.py
"""
import os
import numpy as np
from sklearn.metrics import roc_auc_score

RES = "/ephemeral/trinhpn_uq/rsde/res"; SHIFT = ["v2", "sketch", "r", "a", "c"]; OODS = ["imagenet_o", "dtd"]
S_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]; G_GRID = [1.58, 2.45, 3.70, 5.62]


def ece(c, r):
    e = 0.0
    for lo in np.arange(15) / 15:
        m = (c > lo) & (c <= lo + 1 / 15)
        if m.any(): e += m.mean() * abs(c[m].mean() - r[m].mean())
    return 100 * e


def auroc(si, so): return 100 * roc_auc_score(np.r_[np.zeros(len(si)), np.ones(len(so))], np.r_[si, so])


class Run:
    def __init__(s, tag):
        s.ok = os.path.exists(f"{RES}/{tag}.npz")
        if not s.ok: return
        s.z = np.load(f"{RES}/{tag}.npz"); s.cfgs = list(s.z["cfgs"]); s.tag = tag
        s.sets = sorted({k.split("|")[1] for k in s.z.files if k.count("|") == 2 and k.startswith("base|")})

    def get(s, c, st, k): return s.z[f"{c}|{st}|{k}"]
    def has(s, c, st="test"): return c in s.cfgs and f"{c}|{st}|nll_ts" in s.z.files

    def m(s, c, st):
        y = s.z[f"y|{st}"]; r = (s.get(c, st, "pred") == y).astype(float)
        return dict(acc=100 * r.mean(), nll=float(s.get(c, st, "nll_ts").mean()), ece=ece(s.get(c, st, "conf_ts"), r))

    def shift(s, c):
        ms = [s.m(c, st) for st in SHIFT if f"{c}|{st}|nll_ts" in s.z.files]
        return {k: float(np.mean([d[k] for d in ms])) for k in ("acc", "nll", "ece")} if ms else None

    def cal(s, c): return float(s.get(c, "calB", "nll_ts").mean())

    def rule(s, fam):
        """calB rule over a family ('ou' strengths or 'Gam' total rates): largest member with calB NLL <= base"""
        grid = S_GRID if fam == "ou" else G_GRID; cb = s.cal("base")
        ok = [g for g in grid if s.has(f"{fam}:{g:g}" if fam == "ou" else f"Gam:{g:.2f}", "calB") and s.cal(f"{fam}:{g:g}" if fam == "ou" else f"Gam:{g:.2f}") <= cb]
        if not ok: return None
        g = max(ok); return f"ou:{g:g}" if fam == "ou" else f"Gam:{g:.2f}"


def gam(s, K=12): return -(K - 1) * np.log(np.sqrt(1 - s * s))


def row(R, c, label):
    t = R.m(c, "test"); sh = R.shift(c)
    per = " ".join(f"{R.m(c, st)['nll']:.4f}" for st in SHIFT)
    return f"  {label:34s} {t['acc']:6.2f} {t['nll']:.4f} {t['ece']:5.2f} | {sh['acc']:6.2f} {sh['nll']:.4f} {sh['ece']:5.2f} | {per}"


def main():
    runs = {t: Run(t) for t in ["sw_orig", "fl_r1_12", "fl_r1ms_12", "fl_r2_12", "fl_r1ms_24", "fl_r1ms_48", "fl_init_24", "fl_init_48"]}
    name = {"sw_orig": "teacher ViT-B (discrete, no compile)", "fl_r1_12": "CoDeS compile, 12 steps", "fl_r1ms_12": "CoDeS-ms compile, 12 steps",
            "fl_r2_12": "no-FM fine-tune (control), 12", "fl_r1ms_24": "CoDeS-ms compile, 24 steps", "fl_r1ms_48": "CoDeS-ms compile, 48 steps",
            "fl_init_24": "teacher completion, NO compile, 24", "fl_init_48": "teacher completion, NO compile, 48"}
    print("TABLE 1  ImageNet, ViT-B. After TS (T fit on calB per method). test: acc NLL ECE | shift mean (V2 Sketch R A C): acc NLL ECE | shift NLL per set")
    for t in ["sw_orig", "fl_r1_12", "fl_r1ms_12", "fl_r2_12"]:
        R = runs[t]
        if not R.ok: print(f"  [{t}: not finished]"); continue
        st = R.rule("ou"); print(f"-- {name[t]}  (calB rule s* = {st}, Gamma* = {gam(float(st[3:])) if st else float('nan'):.2f})")
        for c, lab in [("base", "plain"), ("flip", "flip TTA"), ("mcd:0.01:8", "MC dropout .01 x8"), ("lla", "last-layer Laplace"),
                       (st, f"thermalized readout {st}"), (f"{st}+flip" if st else None, "thermalized + flip"), ("opt:2.45", "opt schedule G=2.45"), ("opt:3.70", "opt schedule G=3.70")]:
            if c and R.has(c) and R.shift(c): print(row(R, c, lab))
    print("\nTABLE 2  ID damage: calB NLL after TS vs thermostat strength s (12 steps)")
    print("  " + " " * 36 + "plain   " + "  ".join(f"s={g:g}  " for g in S_GRID))
    for t in ["sw_orig", "fl_r1_12", "fl_r1ms_12", "fl_r2_12"]:
        R = runs[t]
        if R.ok: print(f"  {name[t]:36s}{R.cal('base'):.4f} " + " ".join(f"{R.cal(f'ou:{g:g}'):.4f}" if R.has(f"ou:{g:g}", "calB") else "   -  " for g in S_GRID))
    print("\nTABLE 3  shift NLL (mean of 5) vs s, 12 steps")
    for t in ["sw_orig", "fl_r1_12", "fl_r1ms_12", "fl_r2_12"]:
        R = runs[t]
        if R.ok: print(f"  {name[t]:36s}{R.shift('base')['nll']:.4f} " + " ".join(f"{R.shift(f'ou:{g:g}')['nll']:.4f}" if R.has(f"ou:{g:g}") and R.shift(f"ou:{g:g}") else "   -  " for g in S_GRID))
    print("\nTABLE 4  OOD AUROC (ID = test). Plain-pass scores and the work W of the thermalized readout at s*")
    for t in ["sw_orig", "fl_r1_12", "fl_r1ms_12", "fl_r2_12"]:
        R = runs[t]
        if not R.ok or not all(f"base|{o}|ent" in R.z.files for o in OODS): continue
        st = R.rule("ou"); out = []
        for nm, c, k in [("MSP", "base", "msp"), ("energy", "base", "energy"), ("Maha", "base", "maha"), ("KNN", "base", "knn"), ("ViM", "base", "vim"), ("W", st, "work_m")]:
            if c is None or not R.has(c, "test") or (k != "msp" and f"{c}|test|{k}" not in R.z.files): continue
            f = (lambda st_: -R.get(c, st_, "conf")) if k == "msp" else (lambda st_: R.get(c, st_, k))
            out.append(f"{nm} " + "/".join(f"{auroc(f('test'), f(o)):.1f}" for o in OODS + ["sketch", "c"]))
        print(f"  {name[t]:36s} (IN-O/DTD/Sketch/C)  " + "   ".join(out))
    print("\nTABLE 5  refinement at fixed total rate Gamma (Gam:G spreads G over the N-1 kernels). test NLL | shift NLL (after TS); acc of the plain model")
    for t in ["sw_orig", "fl_r1ms_12", "fl_r1ms_24", "fl_r1ms_48", "fl_init_24", "fl_init_48"]:
        R = runs[t]
        if not R.ok: print(f"  [{t}: not finished]"); continue
        cells = []
        for g in G_GRID:
            c = f"Gam:{g:.2f}" if t not in ("sw_orig", "fl_r1ms_12") else {1.58: "ou:0.5", 2.45: "ou:0.6", 3.70: "ou:0.7", 5.62: "ou:0.8"}[g]
            cells.append(f"G={g:.2f} {R.m(c, 'test')['nll']:.4f}|{R.shift(c)['nll']:.4f}" if R.has(c) and R.shift(c) else f"G={g:.2f}    -")
        b = R.m("base", "test"); sb = R.shift("base")
        print(f"  {name[t]:36s} plain acc {b['acc']:.2f} NLL {b['nll']:.4f}|{sb['nll']:.4f}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
