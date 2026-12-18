"""Teacher vs compiled flow after temperature scaling (2026-12-11): both fitted on calB (NLL), applied to test and shift.

Usage: LADDER=<ladder> python ts_compare.py <resolution_eval tag> [<tag> ...]   (12-step logits of each tag)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

import resolution_eval as re_  # noqa: E402


def fit_T(lg, y):
    f = lambda lt: re_.nll(re_.softmax(lg / np.exp(lt)), y)  # noqa: E731
    return float(np.exp(minimize_scalar(f, bounds=(-3, 3), method="bounded").x))


def main(tags):
    sets = re_.index_sets()
    y = {s: np.asarray(re_.get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in ("calB", "test", "shift")}
    rows = {"teacher": {s: np.asarray(re_.get_npy(f"{sets[s][0]}_logits")[sets[s][1]][:, 0], dtype=np.float64)
                        for s in ("calB", "test", "shift")}}
    for t in tags:
        R = np.load(f"{re_.OUT_DIR}/resolution_eval_{t}.npz")
        rows[t] = {s: R[f"{s}_n12"].astype(np.float64) for s in ("calB", "test", "shift")}
    print(f"{re_.LADDER}: {'model':12s} {'T':>5s} | test acc / NLL / ECE | shift acc / NLL / ECE   (raw -> TS)")
    for name, lg in rows.items():
        T = fit_T(lg["calB"], y["calB"])
        out = []
        for s in ("test", "shift"):
            p0, p1 = re_.softmax(lg[s]), re_.softmax(lg[s] / T)
            out.append(f"{100 * (p0.argmax(1) == y[s]).mean():.2f} / {re_.nll(p0, y[s]):.4f} -> {re_.nll(p1, y[s]):.4f} / "
                       f"{re_.ece(p0, y[s]):.2f} -> {re_.ece(p1, y[s]):.2f}")
        print(f"   {name:12s} {T:5.3f} | " + " | ".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
