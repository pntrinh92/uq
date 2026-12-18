"""Aggregate E2 (e2_director_laplace.py): mean +- std over seeds per dataset and method, plus a deep-ensemble row
"ensemble" (average deterministic softmax of the DIRECTOR checkpoints of all seeds that saved probabilities), scored
with the authors' metric code. Run with the director env python.

Usage: /ephemeral/trinhpn_uq/envs/director/bin/python e2_aggregate.py  ->  results/e2_summary.{md,json}
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBS = "/ephemeral/trinhpn_uq/cifar10/colaflow_pilots/e2_probs"
sys.path.insert(0, "/ephemeral/trinhpn_uq/director_repro/TransDiff/CIFAR")
import utils.metrics as um  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ORDER = ["director_1", "director_mc10", "ensemble", "det", "det_ts", "head_laplace", "ours_inc", "ours_coh", "ours_coh_ts"]
COLS = ["Acc", "NLL", "ECE", "Brier", "AUROC", "AURC"]


def metrics(p, y):   # = e2_director_laplace.metrics
    correct = (p.argmax(1) == y)
    aurc, _ = um.calc_aurc_eaurc(p, correct)
    auroc, _, _, fpr = um.calc_fpr_aupr(p, correct)
    ece = um.calc_ece(p, y, bins=15)
    nll, brier = um.calc_nll_brier(p, np.log(np.clip(p, 1e-12, 1)), y)
    return {"Acc": 100 * correct.mean(), "AUROC": 100 * auroc, "FPR95": 100 * fpr, "AURC": 1000 * aurc,
            "ECE": 100 * ece, "NLL": 10 * nll, "Brier": 100 * brier}


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)


def ood_scores(p_id, p_o):   # = e2_director_laplace.ood_scores without MI
    def au(s_id, s_o):
        return 100 * roc_auc_score(np.r_[np.ones(len(s_id)), np.zeros(len(s_o))], np.r_[s_id, s_o])
    r = {"msp": au(p_id.max(1), p_o.max(1)), "ent": au(-entropy(p_id), -entropy(p_o))}
    r["authors_mean"] = (r["msp"] + r["ent"]) / 2
    return r


def ens(ds, seeds, name):
    files = [f"{PROBS}/{ds}_s{s}_{name}.npz" for s in seeds]
    if not all(os.path.exists(f) for f in files):
        return None
    return np.mean([np.load(f)["det"].astype(np.float64) for f in files], 0)


def ms(v):
    v = [float(x) for x in v]
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


summary, lines = {}, []
for ds in ("cifar10", "cifar100"):
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"{HERE}/results/e2/{ds}_s[0-9].json"))]
    runs = [r for r in runs if "test" in r and "ours_coh_ts" in r["test"]]   # final script version only
    if not runs:
        continue
    seeds = [r["seed"] for r in runs]
    S = summary[ds] = {"seeds": seeds, "test": {}, "shift": {}, "ood": {}}
    for m in ORDER:
        if all(m in r["test"] for r in runs):
            S["test"][m] = {c: ms([r["test"][m][c] for r in runs]) for c in COLS}
    y_test = np.load(f"{PROBS}/{ds}_test_labels.npy")
    pe = ens(ds, seeds, "test")
    if pe is not None and len(seeds) > 1:
        S["test"]["ensemble"] = {c: (float(v), 0.0) for c, v in metrics(pe, y_test).items() if c in COLS}
    full = [r for r in runs if "cifar10c_mean" in r]
    if ds == "cifar10" and len(full) == len(runs):
        for m in ORDER:
            if all(m in r["cifar10c_mean"] for r in runs):
                S["shift"][m] = {c: ms([r["cifar10c_mean"][m][c] for r in runs]) for c in COLS}
        cells = list(runs[0]["cifar10c_cells"])
        cm = []
        for c in cells:
            p = ens(ds, seeds, f"c10c_{c}")
            if p is None:
                cm = None
                break
            cm.append(metrics(p, np.load(f"{PROBS}/{ds}_c10c_{c}_labels.npy")))
        if cm and len(seeds) > 1:
            S["shift"]["ensemble"] = {k: (float(np.mean([x[k] for x in cm])), 0.0) for k in COLS}
        for o in runs[0]["ood"]:
            S["ood"][o] = {m: ms([r["ood"][o][m]["authors_mean"] for r in runs]) for m in ORDER
                           if all(m in r["ood"][o] for r in runs)}
            S["ood"][o].update({f"{m}__mi": ms([r["ood"][o][m]["mi"] for r in runs]) for m in ORDER
                                if all(m in r["ood"][o] and "mi" in r["ood"][o][m] for r in runs)})
            po = ens(ds, seeds, f"ood_{o}")
            if po is not None and pe is not None and len(seeds) > 1:
                S["ood"][o]["ensemble"] = (ood_scores(pe, po)["authors_mean"], 0.0)
    S["tuned"] = {f"s{r['seed']}": {"T": r["T"], "T_ours_coh": r.get("T_ours_coh"),
                                    **{k: float(np.log10(v)) for k, v in r["tau"].items()}} for r in runs}

    lines.append(f"\n### {ds}: test, seeds {seeds} (NLL x10, ECE %, Brier %, AUROC % misclassification, AURC x1000)\n")
    lines.append("| Method | " + " | ".join(COLS) + " |")
    lines.append("|---|" + "---|" * len(COLS))
    for m in ORDER:
        if m in S["test"]:
            lines.append(f"| {m} | " + " | ".join(f"{a:.2f}±{b:.2f}" for a, b in (S["test"][m][c] for c in COLS)) + " |")
    if S["shift"]:
        lines.append(f"\n### {ds}: CIFAR-10-C, mean over 75 cells ({runs[0]['per_cell']} images each)\n")
        lines.append("| Method | " + " | ".join(COLS) + " |")
        lines.append("|---|" + "---|" * len(COLS))
        for m in ORDER:
            if m in S["shift"]:
                lines.append(f"| {m} | " + " | ".join(f"{a:.2f}±{b:.2f}" for a, b in (S["shift"][m][c] for c in COLS)) + " |")
    if S["ood"]:
        oods = list(S["ood"])
        lines.append(f"\n### {ds}: OOD AUROC (authors' score: mean of MSP and entropy AUROC); MI columns where defined\n")
        lines.append("| Method | " + " | ".join(oods) + " | " + " | ".join(f"{o} MI" for o in oods) + " |")
        lines.append("|---|" + "---|" * (2 * len(oods)))
        for m in ORDER:
            if all(m in S["ood"][o] for o in oods):
                mi = [f"{S['ood'][o][m + '__mi'][0]:.2f}±{S['ood'][o][m + '__mi'][1]:.2f}" if m + "__mi" in S["ood"][o] else "–"
                      for o in oods]
                lines.append(f"| {m} | " + " | ".join(f"{S['ood'][o][m][0]:.2f}±{S['ood'][o][m][1]:.2f}" for o in oods)
                             + " | " + " | ".join(mi) + " |")
    lines.append("\nTuned (log10 tau): " + "; ".join(f"{k}: " + ", ".join(f"{a} {b:.2f}" for a, b in v.items() if b is not None)
                                                for k, v in S["tuned"].items()))
json.dump(summary, open(f"{HERE}/results/e2_summary.json", "w"), indent=1)
open(f"{HERE}/results/e2_summary.md", "w").write("\n".join(lines))
print("\n".join(lines))
