"""Numbers for the 12-12 weekly report. CoDeS = in_r1_noada (+ seeds r1_s1, r1_s2): the zero-parameter straightened ViT.

CPU only. Reads the resolution_eval npz (logits on calB / test 10k / shift 20k / ImageNet-O / DTD / noise at several Euler
step counts, OUT_DIR below) and the bench npz (V2 / Sketch / R / A / C, bench_eval.py). Models that are not there yet
(seeds still training) are skipped. Writes results/report_1212.json and prints a summary.
Usage: LADDER=imagenet CUDA_VISIBLE_DEVICES= python report_1212.py [n_boot (300)]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder"))
import numpy as np  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from inl_common import OOD_SETS, get_npy  # noqa: E402

RE = "/data/trinhpn/uq_ckpt/imagenet/colaflow_pilots"
BENCH = "/data/trinhpn/uq_ckpt/imagenet/bench"
SEEDS = {"codes": "in_r1_noada", "codes_s1": "r1_s1", "codes_s2": "r1_s2"}       # resolution_eval tags
BSEEDS = {"codes": "r1", "codes_s1": "r1_s1", "codes_s2": "r1_s2"}               # bench names
CTRL = {"r2": "in_r2_sd", "r2_s1": "r2_s1", "ce": "in_ce", "codes_ms": "r1_ms",   # r2_s1: 2nd seed; *_ms: multi-step FT
        "r2_ms": "r2_ms", "codes_ms_s1": "r1s1_ms", "codes_ms_s2": "r1s2_ms"}
BCTRL = {"r2": "r2", "r2_s1": "r2_s1", "ce": "ce", "codes_ms": "r1_ms"}
SWEEP = {"init": "in_init", "codes": "in_r1_noada", "codes_s1": "r1_s1", "codes_s2": "r1_s2", "r2": "in_r2_sd",
         "r2_s1": "r2_s1", "ce": "in_ce", "codes_10k": "in_r1_noada_10k", "codes_20k": "in_r1_noada_20k",
         "codes_ms": "r1_ms", "codes_ms_2500": "r1_ms_2500", "r2_ms": "r2_ms", "codes_ms_s1": "r1s1_ms",
         "codes_ms_s2": "r1s2_ms"}
SRC = {"calB": "val", "test": "val", "shift": "shift"}
B = int(sys.argv[1]) if len(sys.argv) > 1 else 300


def softmax(lg):
    lg = lg.astype(np.float64)
    lg = lg - lg.max(-1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(-1, keepdims=True)


def fit_T(lg, y):
    lg = lg.astype(np.float64)

    def f(lt):
        z = lg / np.exp(lt)
        z = z - z.max(1, keepdims=True)
        return float((np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]).mean())
    return float(np.exp(minimize_scalar(f, bounds=(-3, 3), method="bounded").x))


def ece_bins(conf, correct, cell=None, n_cells=75):
    """15 equal-width bins; with cell: the mean over cells (ImageNet-C convention of bench_eval)."""
    b = np.clip(np.ceil(conf * 15).astype(int) - 1, 0, 14)
    if cell is None:
        return 100 * np.abs(np.bincount(b, conf - correct, 15)).sum() / len(conf)
    s = np.abs(np.bincount(cell * 15 + b, conf - correct, n_cells * 15)).reshape(n_cells, 15).sum(1)
    return 100 * float(np.mean(s / np.maximum(np.bincount(cell, minlength=n_cells), 1)))


def aurc(conf, correct):
    """Area under the risk-coverage curve, in % (lower is better)."""
    o = np.argsort(-conf, kind="stable")
    err = 1.0 - correct[o]
    return 100 * float((np.cumsum(err) / np.arange(1, len(err) + 1)).mean())


def metrics(p, y):
    conf, pred = p.max(1), p.argmax(1)
    c = (pred == y).astype(np.float64)
    return {"acc": 100 * c.mean(), "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
            "ece": ece_bins(conf, c), "aurc": aurc(conf, c),
            "conf": 100 * float(conf.mean()), "conf_right": 100 * float(conf[c == 1].mean()),
            "conf_wrong": 100 * float(conf[c == 0].mean()),
            "misc_auroc": 100 * float(roc_auc_score(1 - c, -conf))}


def ent(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)


def ood_metrics(p_id, p_ood):
    s_id, s_ood = ent(p_id), ent(p_ood)
    lab = np.r_[np.zeros(len(s_id)), np.ones(len(s_ood))]
    thr = np.percentile(s_id, 95)            # 95% of ID kept as ID
    return {"auroc": 100 * float(roc_auc_score(lab, np.r_[s_id, s_ood])),
            "auroc_msp": 100 * float(roc_auc_score(lab, np.r_[-p_id.max(1), -p_ood.max(1)])),
            "fpr95": 100 * float((s_ood <= thr).mean())}


def reliability(conf, correct, bins=10):
    b = np.clip(np.ceil(conf * bins).astype(int) - 1, 0, bins - 1)
    n = np.bincount(b, minlength=bins)
    return {"count": n.tolist(),
            "conf": (np.bincount(b, conf, bins) / np.maximum(n, 1)).tolist(),
            "acc": (np.bincount(b, correct, bins) / np.maximum(n, 1)).tolist()}


def re_load(tag):
    f = f"{RE}/resolution_eval_{tag}.npz"
    return dict(np.load(f)) if os.path.exists(f) else None


def main():
    out = {"test": {}, "ood": {}, "T": {}, "sweep": {}, "bench": {}, "boot": {}, "csev": {}, "rel": {}, "shift": {}}
    R0 = re_load("in_r1_noada")
    sets = ["calB", "test", "shift"] + OOD_SETS
    idx = {s: R0[f"{s}_idx"] for s in sets}
    y = {s: np.asarray(get_npy(f"{SRC[s]}_labels", mmap=False)[idx[s]]) for s in SRC}
    teach = {s: np.asarray(get_npy(f"{SRC.get(s, s)}_logits")[idx[s]][:, 0], dtype=np.float64) for s in sets}

    # ---------------------------------------------------------------- test / shift / OOD at 12 steps (1x ViT FLOPs)
    logits = {"vit": teach}
    for name, tag in {**SEEDS, **CTRL}.items():
        R = re_load(tag)
        if R is None or "test_n12" not in R:
            continue
        for s in sets:
            assert np.array_equal(R[f"{s}_idx"], idx[s]), (tag, s)
        logits[name] = {s: R[f"{s}_n12"].astype(np.float64) for s in sets}
    TP = {}
    for name, L in list(logits.items()):
        T = fit_T(L["calB"], y["calB"])
        out["T"][name] = T
        P = {s: softmax(L[s]) for s in sets}
        TP[name] = P["test"]
        out["test"][name] = metrics(P["test"], y["test"])
        out["shift"][name] = metrics(P["shift"], y["shift"])
        out["ood"][name] = {o: ood_metrics(P["test"], P[o]) for o in OOD_SETS}
        out["rel"].setdefault("test", {})[name] = reliability(P["test"].max(1), (P["test"].argmax(1) == y["test"]) * 1.0)
        if name in ("vit", "codes"):
            Pt = {s: softmax(L[s] / T) for s in sets}
            TP[name + "_ts"] = Pt["test"]
            out["test"][name + "_ts"] = metrics(Pt["test"], y["test"])
            out["shift"][name + "_ts"] = metrics(Pt["shift"], y["shift"])
            out["ood"][name + "_ts"] = {o: ood_metrics(Pt["test"], Pt[o]) for o in OOD_SETS}
            out["rel"]["test"][name + "_ts"] = reliability(Pt["test"].max(1), (Pt["test"].argmax(1) == y["test"]) * 1.0)

    # paired bootstrap on the 10k test images: CoDeS (seed 0, raw) vs ViT raw and vs ViT + TS
    yt = y["test"]
    if "codes" in TP:
        rngt = np.random.default_rng(1)
        draws = [rngt.integers(0, len(yt), len(yt)) for _ in range(B)]

        def parts(p):
            return p.max(1), (p.argmax(1) == yt) * 1.0, -np.log(np.clip(p[np.arange(len(yt)), yt], 1e-12, 1))
        ca, ka, na = parts(TP["codes"])
        res = {}
        for ref in [r for r in ("vit", "vit_ts", "r2") if r in TP]:       # r2: the no-FM control (raw)
            cv, kv, nv = parts(TP[ref])
            d = {"acc": lambda i: 100 * (ka[i].mean() - kv[i].mean()), "nll": lambda i: na[i].mean() - nv[i].mean(),
                 "ece": lambda i: ece_bins(ca[i], ka[i]) - ece_bins(cv[i], kv[i])}
            full = np.arange(len(yt))
            res[ref] = {k: [float(f(full)), float(np.percentile([f(i) for i in draws], 2.5)),
                            float(np.percentile([f(i) for i in draws], 97.5))] for k, f in d.items()}
        out["boot"]["test"] = res

    # ---------------------------------------------------------------- Euler-step sweep on the test set
    for name, tag in SWEEP.items():
        R = re_load(tag)
        if R is None:
            continue
        ns = sorted(int(k.split("_n")[1]) for k in R if k.startswith("test_n"))
        out["sweep"][name] = {}
        for n in ns:
            m = metrics(softmax(R[f"test_n{n}"]), y["test"])
            agree = 100 * float((R[f"test_n{n}"].argmax(1) == R["test_n12"].argmax(1)).mean()) if "test_n12" in R else None
            out["sweep"][name][n] = {"acc": m["acc"], "nll": m["nll"], "ece": m["ece"], "agree12": agree}

    # ---------------------------------------------------------------- shift benchmarks
    def bload(m, s):
        f = f"{BENCH}/{m}__{s}.npz"
        if not os.path.exists(f):
            return None
        with np.load(f) as z:
            return {k: z[k] for k in z.files}
    bnames = {"vit": "teacher", **BSEEDS, **BCTRL}
    rng = np.random.default_rng(0)
    for s in ("v2", "sketch", "r", "a", "c"):
        Z = {k: bload(v, s) for k, v in bnames.items()}
        Z = {k: v for k, v in Z.items() if v is not None}
        yy = Z["vit"]["y"]
        cell = Z["vit"].get("cell")
        out["bench"][s] = {}
        for k, z in Z.items():
            assert np.array_equal(z["y"], yy)
            c = (z["pred"] == yy).astype(np.float64)
            out["bench"][s][k] = {"acc": 100 * c.mean(), "nll": float(z["nll"].mean()), "nll_ts": float(z["nll_ts"].mean()),
                                  "ece": ece_bins(z["conf"], c, cell), "ece_ts": ece_bins(z["conf_ts"], c, cell),
                                  "aurc": aurc(z["conf"], c), "T": float(bload(bnames[k], "calB")["T"])
                                  if bload(bnames[k], "calB") is not None and "T" in bload(bnames[k], "calB") else None}
            if s == "c":
                sev = cell % 5
                out["csev"][k] = [{"acc": 100 * float(c[sev == j].mean()),
                                   "ece": ece_bins(z["conf"][sev == j], c[sev == j], cell[sev == j] // 5, 15),
                                   "ece_ts": ece_bins(z["conf_ts"][sev == j], c[sev == j], cell[sev == j] // 5, 15),
                                   "conf": 100 * float(z["conf"][sev == j].mean()),
                                   "conf_ts": 100 * float(z["conf_ts"][sev == j].mean()),
                                   "nll": float(z["nll"][sev == j].mean()),
                                   "nll_ts": float(z["nll_ts"][sev == j].mean())} for j in range(5)]
                out["rel"].setdefault("c", {})[k] = reliability(z["conf"], c)
            # mean confidence on right / wrong predictions (raw and TS), for the mechanism slide
            out["bench"][s][k].update({"conf": 100 * float(z["conf"].mean()), "conf_ts": 100 * float(z["conf_ts"].mean()),
                                       "conf_right": 100 * float(z["conf"][c == 1].mean()),
                                       "conf_wrong": 100 * float(z["conf"][c == 0].mean())})
        # paired bootstrap: CoDeS (seed 0) vs ViT raw and vs ViT + TS
        if "codes" in Z:
            n = len(yy)
            draws = [rng.integers(0, n, n) for _ in range(B)]
            A = Z["codes"]
            ca = (A["pred"] == yy) * 1.0
            res = {}
            refs = {"vit": ("vit", "nll", "conf"), "vit_ts": ("vit", "nll_ts", "conf_ts"), "r2": ("r2", "nll", "conf")}
            for ref, (vm, vn, vc) in refs.items():
                if vm not in Z:
                    continue
                V = Z[vm]
                cv = (V["pred"] == yy) * 1.0
                d = {"acc": (lambda i, cv=cv: 100 * (ca[i].mean() - cv[i].mean())),
                     "nll": (lambda i, V=V, vn=vn: A["nll"][i].mean() - V[vn][i].mean()),
                     "ece": (lambda i, V=V, vc=vc, cv=cv: ece_bins(A["conf"][i], ca[i], None if cell is None else cell[i])
                             - ece_bins(V[vc][i], cv[i], None if cell is None else cell[i]))}
                full = np.arange(n)
                res[ref] = {k: [float(f(full)), float(np.percentile([f(i) for i in draws], 2.5)),
                                float(np.percentile([f(i) for i in draws], 97.5))] for k, f in d.items()}
            out["boot"][s] = res
        print(f"bench {s}: " + "  ".join(f"{k} {v['acc']:.2f}/{v['nll']:.3f}/{v['ece']:.2f}" for k, v in out["bench"][s].items()),
              flush=True)

    os.makedirs(f"{HERE}/results", exist_ok=True)
    with open(f"{HERE}/results/report_1212.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("T*:", {k: round(v, 3) for k, v in out["T"].items()})
    for k, v in out["test"].items():
        print(f"test {k:10s} acc {v['acc']:.2f} nll {v['nll']:.4f} ece {v['ece']:.2f} aurc {v['aurc']:.2f} "
              f"conf {v['conf']:.1f} (right {v['conf_right']:.1f}, wrong {v['conf_wrong']:.1f}) miscAUROC {v['misc_auroc']:.2f}")
    for k, v in out["ood"].items():
        print(f"ood {k:10s} " + "  ".join(f"{o} {d['auroc']:.2f}/{d['fpr95']:.1f}" for o, d in v.items()))
    for k, v in out["sweep"].items():
        print(f"sweep {k:9s} " + "  ".join(f"n{n}: {d['acc']:.2f}" for n, d in v.items()))
    for s, v in out["boot"].items():
        print(f"boot {s}: " + "  ".join(f"{ref}: " + ", ".join(f"d{k} {x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]" for k, x in d.items())
                                        for ref, d in v.items()))
    print("REPORT_1212_DONE")


if __name__ == "__main__":
    main()
