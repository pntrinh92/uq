"""Schedule and ablation analysis (tags sched_*, abl_*): for each kernel family, the calB rule (largest strength whose calB
NLL after TS is <= the plain network's) picks one member; report its test / shift NLL after TS and accuracy, and the whole
curve. Usage: python analyze_sched.py TAG [TAG ...]"""
import re, sys
import numpy as np

RES = "/ephemeral/trinhpn_uq/rsde/res"; SHIFT = ["v2", "sketch", "r", "a", "c"]


def main(tags):
    for tag in tags:
        z = np.load(f"{RES}/{tag}.npz"); cfgs = list(z["cfgs"]); get = lambda c, s, k: z[f"{c}|{s}|{k}"]
        y = {s: z[f"y|{s}"] for s in ["calB", "test"] + SHIFT}
        def m(c):
            out = dict(cal=get(c, "calB", "nll_ts").mean(), test=get(c, "test", "nll_ts").mean(), shift=np.mean([get(c, s, "nll_ts").mean() for s in SHIFT]),
                       acc_t=100 * (get(c, "test", "pred") == y["test"]).mean(), acc_s=np.mean([100 * (get(c, s, "pred") == y[s]).mean() for s in SHIFT]))
            out["per"] = [get(c, s, "nll_ts").mean() for s in SHIFT]; return out
        b = m("base"); fam = {}
        for c in cfgs[1:]:
            main_, _, rest = c.partition("+"); f = main_.split(":")
            if rest.startswith("n:"): key, v = f"{main_}+n (particles)", float(rest[2:])
            else: key, v = f[0] + (":" + f[2] if len(f) > 2 else "") + ("+" + rest if rest else ""), float(f[1])
            fam.setdefault(key, []).append((v, c))
        print(f"\n=== {tag}: plain network  calB {b['cal']:.4f}  test {b['test']:.4f}  shift {b['shift']:.4f}  acc test {b['acc_t']:.2f} shift {b['acc_s']:.2f}")
        print(f"{'family':22s} {'rule pick':>9s} {'dcalB':>8s} {'dtest':>8s} {'dshift':>8s} {'dacc_s':>7s} {'wins':>5s} | best dshift over the curve (strength)  | curve dshift: strength(dcalB)")
        for key, mem in fam.items():
            mem.sort(); M = {v: m(c) for v, c in mem}
            ok = [v for v, _ in mem if M[v]["cal"] <= b["cal"]]; pick = max(ok) if ok else None; best = min(M, key=lambda v: M[v]["shift"])
            row = (f"{pick:9.2f} {M[pick]['cal']-b['cal']:+8.4f} {M[pick]['test']-b['test']:+8.4f} {M[pick]['shift']-b['shift']:+8.4f} {M[pick]['acc_s']-b['acc_s']:+7.2f} "
                   f"{sum(p < q for p, q in zip(M[pick]['per'], b['per'])):>3d}/5" if pick is not None else f"{'none':>9s}" + " " * 45)
            curve = " ".join(f"{v:g}:{M[v]['shift']-b['shift']:+.4f}({M[v]['cal']-b['cal']:+.4f})" for v in M)
            print(f"{key:22s} {row} | {M[best]['shift']-b['shift']:+.4f} ({best:g}) | {curve}")


if __name__ == "__main__":
    main(sys.argv[1:])
