"""Does resolution disagreement carry information beyond the confidence (MSP)? (2026-12-11)

Decision rules from the 11-21 / 11-27 premise checks (memory stochastic-flow-proposal): a new uncertainty signal counts
only if it beats MSP *within MSP bins* and adds to MSP in a cross-validated logistic regression. References there
(ImageNet, teacher errors): MSP alone 0.875; within 50 MSP bins MSP 0.519, dropout MI 0.567, ensemble MI 0.656.

Inputs: resolution_eval_<tag>.npz (logits at N = 12 and 24). Scores of the flow at 12 steps:
  msp   1 - max p12           skl   symmetric KL(p12, p24)       dlog  |logit12 - logit24|_2
Reports, for errors of the 12-step flow on test (and on shift): AUROC of each score, the mean within-bin AUROC over
50 equal-count MSP bins, and 5-fold cross-validated logistic regression AUROC for msp vs msp + log skl. For OOD:
per-set AUROC of each score and of the LR combination fit on calB (ID) vs nothing (unsupervised: rank-average).

Usage: LADDER=<ladder> python resolution_signal_check.py <tag>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402

import resolution_eval as re_  # noqa: E402


def within_bins(score, err, conf, nb=50):
    order = np.argsort(conf, kind="stable")
    out, w = [], []
    for b in np.array_split(order, nb):
        e = err[b]
        if 0 < e.sum() < len(e):
            out.append(re_.auroc(score[b][~e], score[b][e]))
            w.append(len(b))
    return float(np.average(out, weights=w)), len(out)


def main(tag):
    R = np.load(f"{re_.OUT_DIR}/resolution_eval_{tag}.npz")
    sets = re_.index_sets()
    ood = [o for o in re_.OOD_SETS if f"{o}_idx" in R.files]

    def feats(s):
        l12, l24 = R[f"{s}_n12"].astype(np.float64), R[f"{s}_n24"].astype(np.float64)
        p12, p24 = re_.softmax(l12), re_.softmax(l24)
        return {"msp": 1 - p12.max(1), "skl": re_.sym_kl(p12, p24), "dlog": np.linalg.norm(l12 - l24, axis=1),
                "ent": re_.ent(p12)}, p12
    print(f"{re_.LADDER} {tag}")
    for s in ("test", "shift"):
        f, p12 = feats(s)
        y = np.asarray(re_.get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]])
        err = p12.argmax(1) != y
        conf = p12.max(1)
        row = []
        for k in ("msp", "skl", "dlog"):
            wb, nb = within_bins(f[k], err, conf)
            row.append(f"{k}: AUROC {re_.auroc(f[k][~err], f[k][err]):.2f}, within-MSP-bins {wb:.2f}")
        X1 = np.c_[np.log(f["msp"] + 1e-12)]
        X2 = np.c_[np.log(f["msp"] + 1e-12), np.log(f["skl"] + 1e-12)]
        lr = LogisticRegression(max_iter=1000)
        a1 = re_.auroc(*(lambda q: (q[~err], q[err]))(cross_val_predict(lr, X1, err, cv=5, method="predict_proba")[:, 1]))
        a2 = re_.auroc(*(lambda q: (q[~err], q[err]))(cross_val_predict(lr, X2, err, cv=5, method="predict_proba")[:, 1]))
        print(f"  {s} errors ({100 * err.mean():.1f}% of {len(err)}): " + " | ".join(row)
              + f" | 5-fold LR: msp {a1:.2f}, msp+skl {a2:.2f}")
    ft, _ = feats("test")
    for k in ("msp", "ent", "skl", "dlog"):
        print(f"  OOD {k:4s}: " + " ".join(f"{o} {re_.auroc(ft[k], feats(o)[0][k]):.2f}" for o in ood))
    # unsupervised combination: average of the ranks of ent and skl (ranks taken over test + OOD set jointly)
    out = []
    for o in ood:
        fo = feats(o)[0]
        n = len(ft["ent"])
        r = rankdata(np.r_[ft["ent"], fo["ent"]]) + rankdata(np.r_[ft["skl"], fo["skl"]])
        out.append(f"{o} {re_.auroc(r[:n], r[n:]):.2f}")
    print("  OOD rank-avg(ent, skl): " + " ".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
