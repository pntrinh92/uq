"""Thermalized readout vs MC dropout with its rate chosen on calB (2026-12-17). Absolute numbers; same images in every column.

MC dropout = jobs/q15.sh: dropout on attention probabilities, projections and MLPs, 8 full passes, p in {.01,.03,.05,.1,.2,.3}.
OU = sw_* (rsde2.py), 32 class-token particles. Two selection rules, both on calB only:
  best : the setting with the lowest calB NLL after TS, for both methods (plain model if nothing beats it) - the fair comparison
  rule : the OU rule of the paper, the largest s whose calB NLL is <= the plain model's
Paired bootstrap over images (2000 draws, per-set means averaged over the five shift sets).
Usage: python analyze_mcd.py
"""
import os
import numpy as np

RES = "/ephemeral/trinhpn_uq/rsde/res"; SHIFT = ["v2", "sketch", "r", "a", "c"]; SG = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
BB = [("orig", "ViT-B orig"), ("augreg", "ViT-B augreg"), ("augreg2", "ViT-B augreg2"), ("augreg_in1k", "ViT-B augreg-1k"), ("clipb", "CLIP-B"),
      ("deit", "DeiT-B"), ("deit3b", "DeiT3-B"), ("vits", "ViT-S"), ("vitl", "ViT-L"), ("deit3l", "DeiT3-L")]


def ece(c, r):
    e = 0.0
    for lo in np.arange(15) / 15:
        m = (c > lo) & (c <= lo + 1 / 15)
        if m.any(): e += m.mean() * abs(c[m].mean() - r[m].mean())
    return 100 * e


def main(B=2000):
    out, rng = {}, np.random.default_rng(0)
    for t, nm in BB:
        s = np.load(f"{RES}/sw_{t}.npz"); m = np.load(f"{RES}/mcda_{t}.npz"); cal = np.load(f"{RES}/mcdcal_{t}.npz")
        for st in ["calB", "test"] + SHIFT: assert (s[f"y|{st}"] == m[f"y|{st}"]).all(), (t, st)
        cb = lambda z, c: float(z[f"{c}|calB|nll_ts"].mean())
        plain = cb(s, "base"); ou = {g: cb(s, f"ou:{g:g}") for g in SG if f"ou:{g:g}" in s["cfgs"]}; md = {c: cb(cal, c) for c in cal["cfgs"] if c.startswith("mcd")}
        pm = min(md, key=md.get); pm_used = pm if md[pm] < plain else None          # None: no rate beats the plain model
        sb = min(ou, key=ou.get); sb = sb if ou[sb] < plain else None; ok = [g for g in ou if ou[g] <= plain]; sr = max(ok) if ok else None
        arms = [("plain", s, "base"), ("flip", s, "flip"), (f"MCD {pm.split(':')[1]}" + ("" if pm_used else " (loses on calB)"), m, pm)]
        if sb is not None: arms.append((f"OU best s={sb:g}", s, f"ou:{sb:g}"))
        if sr is not None:
            if sr != sb: arms.append((f"OU rule s={sr:g}", s, f"ou:{sr:g}"))
            if f"ou:{sr:g}+flip" in s["cfgs"]: arms.append((f"OU rule s={sr:g} + flip", s, f"ou:{sr:g}+flip"))
        print(f"\n{nm}: calB NLL plain {plain:.4f}; MCD " + " ".join(f"{c.split(':')[1]}:{v:.4f}" for c, v in md.items()) + "; OU " + " ".join(f"{g:g}:{v:.4f}" for g, v in ou.items()))
        print(f"  {'':28s} {'acc':>6s} {'NLL':>7s} {'ECE':>6s} | {'shift acc':>9s} {'NLL':>7s} {'ECE':>6s}")
        for lab, z, c in arms:
            r = {st: (z[f"{c}|{st}|pred"] == z[f"y|{st}"]).astype(float) for st in ["test"] + SHIFT}; g = lambda st, k: z[f"{c}|{st}|{k}"]
            row = (100 * r["test"].mean(), g("test", "nll_ts").mean(), ece(g("test", "conf_ts"), r["test"]), np.mean([100 * r[q].mean() for q in SHIFT]),
                   np.mean([g(q, "nll_ts").mean() for q in SHIFT]), np.mean([ece(g(q, "conf_ts"), r[q]) for q in SHIFT]))
            print(f"  {lab:28s} {row[0]:6.2f} {row[1]:7.4f} {row[2]:6.2f} | {row[3]:9.2f} {row[4]:7.4f} {row[5]:6.2f}"); out[(t, lab.split(" s=")[0].split(" (")[0].split(" .")[0].split(" 0")[0] + (" + flip" if "+ flip" in lab else ""))] = row
        for lab, c in [("best", sb), ("rule", sr)]:
            if c is None or (lab == "rule" and c == sb): continue
            ci = []
            for group in [["test"], SHIFT]:
                d = np.zeros(B)
                for q in group:
                    x = s[f"ou:{c:g}|{q}|nll_ts"] - m[f"{pm}|{q}|nll_ts"]; n = len(x); d += np.array([x[rng.integers(0, n, n)].mean() for _ in range(B)]) / len(group)
                ci.append(np.percentile(d, [2.5, 97.5]))
            print(f"  OU {lab} (s={c:g}) minus MCD, 95% CI: test NLL [{ci[0][0]:+.4f}, {ci[0][1]:+.4f}]  shift NLL [{ci[1][0]:+.4f}, {ci[1][1]:+.4f}]")
    return out


if __name__ == "__main__":
    main()
