"""Analysis of pilot P2 (p2_step_sweep.py): per number of Euler steps N, coherent vs incoherent linearized Laplace.

For each N and version, tau is tuned by NLL on the 500 tuning images (grid TAUS), then: test acc / NLL / ECE, CIFAR-C
NLL / ECE, OOD AUROC (SVHN, CIFAR-100; entropy and mutual information). Also, at the fixed tau = 1e4: mean trace of
the logit covariance on test, the incoherent / coherent ratio, and rank agreement of the per-image variance.
Baselines on the same N-step rollout: deterministic and temperature scaling (T tuned on the same 500 images).

Usage: python p2_analyze.py   ->  results/p2_step_sweep.json and a printed table
"""
import json
import os

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = "/ephemeral/trinhpn_uq/cifar10/colaflow_pilots"
NS = [n for n in (12, 24, 48) if os.path.exists(f"{SRC}/p2_N{n}.npz") and "shift_f" in np.load(f"{SRC}/p2_N{n}.npz")]
# CIFAR-C images common to every N (the 48-step run keeps 10 per cell, the others 50)
COMMON_SHIFT = None
for n in NS:
    si = np.load(f"{SRC}/p2_N{n}.npz")["shift_idx"]
    COMMON_SHIFT = si if COMMON_SHIFT is None else np.intersect1d(COMMON_SHIFT, si)
S_GLM = 256


def softmax(lg):
    lg = lg - lg.max(-1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(-1, keepdims=True)


def gauss_predictive(f, cov, seed=0):
    f, cov = torch.as_tensor(f), torch.as_tensor(cov)
    w, V = torch.linalg.eigh(cov)
    R = V * w.clamp_min(0).sqrt()[:, None]
    eps = torch.randn(f.shape[0], S_GLM, f.shape[1], generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    p = (f[:, None] + eps @ R.transpose(-1, -2)).softmax(-1)
    ment = -(p * torch.log(p.clamp_min(1e-12))).sum(-1).mean(1)
    return p.mean(1).numpy(), ment.numpy()


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - (pred[m] == y[m]).mean())
    return float(e)


def ent(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)


def auroc(s_id, s_o):
    return float(roc_auc_score(np.r_[np.zeros(len(s_id)), np.ones(len(s_o))], np.r_[s_id, s_o]))


def evaluate(pred):
    """pred: set -> (p, member entropy or None)."""
    out = {}
    p, m = pred("test")
    y = Z["test_y"]
    out["acc"], out["nll"], out["ece"] = float((p.argmax(1) == y).mean()), nll(p, y), ece(p, y)
    ps, _ = pred("shift")
    out["shift_nll"], out["shift_ece"] = nll(ps, Z["shift_y"]), ece(ps, Z["shift_y"])
    for o in ("svhn", "cifar100"):
        po, mo = pred(o)
        out[f"ood_{o}_ent"] = auroc(ent(p), ent(po))
        if m is not None:
            out[f"ood_{o}_mi"] = auroc(ent(p) - m, ent(po) - mo)
    return out


res = {}
traces = {}
for N in NS:
    Z = dict(np.load(f"{SRC}/p2_N{N}.npz"))
    keep = np.isin(Z["shift_idx"], COMMON_SHIFT)
    for k in [k for k in Z if k.startswith("shift_")]:
        Z[k] = Z[k][keep]
    taus = Z["taus"]
    j4 = int(np.argmin(np.abs(np.log10(taus) - 4)))
    r = {"agree_with_cached_12step_test": float(Z["test_agree12"]), "n_shift": int(keep.sum())}
    r["det"] = evaluate(lambda s: (softmax(Z[f"{s}_f"]), None))
    temps = np.exp(np.linspace(np.log(0.25), np.log(8), 121))
    T = float(temps[np.argmin([nll(softmax(Z["tune_f"] / t), Z["tune_y"]) for t in temps])])
    r["ts"] = {"T": T, **evaluate(lambda s: (softmax(Z[f"{s}_f"] / T), None))}
    for mode, key in (("coherent", "cc"), ("incoherent", "ci")):
        grid = [nll(gauss_predictive(Z["tune_f"], Z[f"tune_{key}"][:, j])[0], Z["tune_y"]) for j in range(len(taus))]
        jb = int(np.argmin(grid))
        cache = {}

        def pred(s, jb=jb, key=key):
            if s not in cache:
                cache[s] = gauss_predictive(Z[f"{s}_f"], Z[f"{s}_{key}"][:, jb], seed=2)
            return cache[s]
        cache4 = {}

        def pred4(s, key=key):   # tau fixed at 1e4 (the choice of the full 12-step run on 1000 calB images)
            if s not in cache4:
                cache4[s] = gauss_predictive(Z[f"{s}_f"], Z[f"{s}_{key}"][:, j4], seed=2)
            return cache4[s]
        r[f"{mode}@tau1e4"] = {"tune_nll": nll(pred4("tune")[0], Z["tune_y"]), **evaluate(pred4)}
        tr = np.trace(Z[f"test_{key}"][:, j4], axis1=1, axis2=2)
        traces[(N, mode)] = tr
        r[mode] = {"log10_tau": float(np.log10(taus[jb])), "tau_at_grid_edge": jb in (0, len(taus) - 1),
                   "tune_nll": float(grid[jb]), "mean_trcov_test_tau1e4": float(tr.mean()),
                   "median_trcov_test_tau1e4": float(np.median(tr)), **evaluate(pred)}
    r["inc_over_coh_trcov_tau1e4"] = r["incoherent"]["mean_trcov_test_tau1e4"] / r["coherent"]["mean_trcov_test_tau1e4"]
    r["inc_over_coh_median_ratio_per_image"] = float(np.median(traces[(N, "incoherent")] / traces[(N, "coherent")]))
    r["spearman_coh_vs_inc_per_image"] = float(spearmanr(traces[(N, "coherent")], traces[(N, "incoherent")])[0])
    res[N] = r
if 48 in NS:
    for N in NS:
        for mode in ("coherent", "incoherent"):
            res[N][f"spearman_{mode}_vs_N48_same_mode"] = float(spearmanr(traces[(N, mode)], traces[(48, mode)])[0])

os.makedirs(f"{HERE}/results", exist_ok=True)
with open(f"{HERE}/results/p2_step_sweep.json", "w") as f:
    json.dump({str(k): v for k, v in res.items()}, f, indent=1)

print("fixed tau = 1e4, mean tr Cov(logits) on 1000 test images")
for N in NS:
    r = res[N]
    print(f"  N={N:2d}: coherent {r['coherent']['mean_trcov_test_tau1e4']:.3f}  incoherent "
          f"{r['incoherent']['mean_trcov_test_tau1e4']:.3f}  ratio {r['inc_over_coh_trcov_tau1e4']:.3f}  "
          f"medians coh {r['coherent']['median_trcov_test_tau1e4']:.3f} inc {r['incoherent']['median_trcov_test_tau1e4']:.3f} "
          f"median per-image ratio {r['inc_over_coh_median_ratio_per_image']:.3f}  "
          f"Spearman coh/inc per image {r['spearman_coh_vs_inc_per_image']:.3f}"
          + (f"  Spearman vs N=48 coh {r['spearman_coherent_vs_N48_same_mode']:.3f} inc "
             f"{r['spearman_incoherent_vs_N48_same_mode']:.3f}" if 48 in NS else ""))
cols = ["acc", "nll", "ece", "shift_nll", "shift_ece", "ood_svhn_ent", "ood_cifar100_ent", "ood_svhn_mi", "ood_cifar100_mi"]
print(f"\n{'N':>3s} {'method':18s} {'log10tau':>8s} " + " ".join(f"{c:>9s}" for c in cols))
for N in NS:
    for m in ("det", "ts", "coherent", "incoherent", "coherent@tau1e4", "incoherent@tau1e4"):
        r = res[N][m]
        tau = f"{r['log10_tau']:.1f}" + ("*" if r.get("tau_at_grid_edge") else "") if "log10_tau" in r else (f"T={r['T']:.2f}" if m == "ts" else "")
        print(f"{N:3d} {m:18s} {tau:>8s} " + " ".join(f"{r.get(c, float('nan')):9.4f}" for c in cols))
