"""Sidecar (2026-12-04): keep the pretrained ViT's logits, borrow only the epistemic covariance from its compiled flow.

Predictive: logits ~ N(f_teacher(x) / T, J S J^T (x)), with J S J^T the coherent (or incoherent) linearized Laplace
covariance of the compiled flow (pilot P2 arrays, N Euler steps, KFAC of the flow's shared output layer) at prior
precision tau. Accuracy is the teacher's by construction. Tuned on the same 500 calB images by NLL: tau alone, and
(tau, T) jointly. Baselines: teacher, teacher + TS, flow-only coherent Laplace (P2). Sets: 1000 test, CIFAR-C (cells
common to every N), SVHN, CIFAR-100 (500 each).

Usage: python sidecar_analyze.py  ->  results/sidecar.json
"""
import json
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = "/ephemeral/trinhpn_uq/cifar10/colaflow_pilots"
FEAT = "/ephemeral/trinhpn_uq/cifar10/features"
SETS = {"tune": "val", "test": "val", "svhn": "svhn", "cifar100": "cifar100", "shift": "shift"}


def softmax(lg):
    lg = lg - lg.max(-1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(-1, keepdims=True)


def gauss(f, cov, T=1.0, seed=0, S=256):
    f, cov = torch.as_tensor(f), torch.as_tensor(cov)
    w, V = torch.linalg.eigh(cov)
    R = V * w.clamp_min(0).sqrt()[:, None]
    eps = torch.randn(f.shape[0], S, f.shape[1], generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    p = ((f[:, None] + eps @ R.transpose(-1, -2)) / T).softmax(-1)
    return p.mean(1).numpy(), (-(p * torch.log(p.clamp_min(1e-12))).sum(-1)).mean(1).numpy()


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


def evaluate(pred, Z):
    p, m = pred("test")
    out = {"acc": float((p.argmax(1) == Z["test_y"]).mean()), "nll": nll(p, Z["test_y"]), "ece": 100 * ece(p, Z["test_y"])}
    ps, _ = pred("shift")
    out["shift_acc"] = float((ps.argmax(1) == Z["shift_y"]).mean())
    out["shift_nll"], out["shift_ece"] = nll(ps, Z["shift_y"]), 100 * ece(ps, Z["shift_y"])
    for o in ("svhn", "cifar100"):
        po, mo = pred(o)
        out[f"ood_{o}_ent"] = 100 * auroc(ent(p), ent(po))
        if m is not None:
            out[f"ood_{o}_mi"] = 100 * auroc(ent(p) - m, ent(po) - mo)
    return out


NS = [n for n in (12, 24, 48) if os.path.exists(f"{SRC}/p2_N{n}.npz") and "shift_f" in np.load(f"{SRC}/p2_N{n}.npz")]
common = None
for n in NS:
    si = np.load(f"{SRC}/p2_N{n}.npz")["shift_idx"]
    common = si if common is None else np.intersect1d(common, si)
res = {}
for N in NS:
    Z = dict(np.load(f"{SRC}/p2_N{N}.npz"))
    keep = np.isin(Z["shift_idx"], common)
    for k in [k for k in Z if k.startswith("shift_")]:
        Z[k] = Z[k][keep]
    for s, src in SETS.items():   # teacher logits on the same images
        Z[f"{s}_ft"] = np.asarray(np.load(f"{FEAT}/{src}_logits.npy", mmap_mode="r")[Z[f"{s}_idx"]][:, 0], dtype=np.float64)
    taus = Z["taus"]
    r = {}
    r["teacher"] = evaluate(lambda s: (softmax(Z[f"{s}_ft"]), None), Z)
    temps = np.exp(np.linspace(np.log(0.25), np.log(8), 121))
    T = float(temps[np.argmin([nll(softmax(Z["tune_ft"] / t), Z["tune_y"]) for t in temps])])
    r["teacher_ts"] = {"T": T, **evaluate(lambda s: (softmax(Z[f"{s}_ft"] / T), None), Z)}
    tgrid = np.exp(np.linspace(np.log(0.5), np.log(3), 26))
    for key, name in (("cc", "coh"), ("ci", "inc")):
        # tau alone
        g = [nll(gauss(Z["tune_ft"], Z[f"tune_{key}"][:, j])[0], Z["tune_y"]) for j in range(len(taus))]
        jb = int(np.argmin(g))
        r[f"sidecar_{name}"] = {"log10_tau": float(np.log10(taus[jb])), "tau_at_edge": jb in (0, len(taus) - 1),
                                **evaluate(lambda s, jb=jb: gauss(Z[f"{s}_ft"], Z[f"{s}_{key}"][:, jb], seed=2), Z)}
        # (tau, T) jointly
        best = (np.inf, None, None)
        for j in range(len(taus)):
            for t in tgrid:
                v = nll(gauss(Z["tune_ft"], Z[f"tune_{key}"][:, j], T=t)[0], Z["tune_y"])
                if v < best[0]:
                    best = (v, j, t)
        _, jb, tb = best
        r[f"sidecar_{name}_ts"] = {"log10_tau": float(np.log10(taus[jb])), "T": float(tb),
                                   **evaluate(lambda s, jb=jb, tb=tb: gauss(Z[f"{s}_ft"], Z[f"{s}_{key}"][:, jb], T=tb, seed=2), Z)}
    res[N] = r
    print(f"N={N}  (n_shift {keep.sum()})")
    cols = ["acc", "nll", "ece", "shift_nll", "shift_ece", "ood_svhn_ent", "ood_cifar100_ent", "ood_svhn_mi", "ood_cifar100_mi"]
    print(f"  {'method':18s} " + " ".join(f"{c:>9s}" for c in cols))
    for m, v in r.items():
        print(f"  {m:18s} " + " ".join(f"{v.get(c, float('nan')):9.4f}" for c in cols)
              + (f"   tau 1e{v['log10_tau']:g}" if "log10_tau" in v else "") + (f" T {v['T']:.2f}" if "T" in v else ""))
os.makedirs(f"{HERE}/results", exist_ok=True)
json.dump({str(k): v for k, v in res.items()}, open(f"{HERE}/results/sidecar.json", "w"), indent=1)
