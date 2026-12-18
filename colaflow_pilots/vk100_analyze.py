"""Merge the CIFAR-100 per-block ViT Laplace (vit_laplace_c100.py) into results/sidecar_c100.json, 2026-12-04.

Rows vit_kfacblk_<cfg> (tau by calB NLL, T = 1) and vit_kfacblk_<cfg>_ts ((tau, T) jointly on calB), with the metrics of
sidecar_c100_analyze.evaluate on test and shift (no OOD sets were run: ood = NaN). Two summary rows are picked on calB
only: vit_kfacblk_best_ts = the configuration with the lowest calB joint NLL, and vit_kfacblk_all12_ts.
Usage: python vk100_analyze.py   (after sidecar_c100_analyze.py)
"""
import json
import os
import sys

os.environ["LADDER"] = "cifar100"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cifar_ladder"))
sys.argv = [sys.argv[0], "ode_dset_ourloss"]
import flow_laplace as fl  # noqa: E402
import numpy as np  # noqa: E402

from inl_common import FEAT, get_npy  # noqa: E402

SRCD = f"{FEAT}/../colaflow_pilots"
V = dict(np.load(f"{SRCD}/vit_kfac_c100.npz"))
tuned = json.load(open(f"{HERE}/results/vit_kfac_c100_tune.json"))
SRC = {"calB": "val", "test": "val", "shift": "shift"}
sets = [s for s in ("test", "shift") if f"{s}_idx" in V]
y = {s: np.asarray(get_npy(f"{SRC[s]}_labels", mmap=False)[V[f"{s}_idx"]]).astype(np.int64) for s in sets}
sev = np.asarray(get_npy("shift_severity", mmap=False)[V["shift_idx"]]).astype(int) if "shift" in sets else None


def aurc(p, yy):
    conf, err = p.max(1), (p.argmax(1) != yy).astype(float)
    e = err[np.argsort(-conf)]
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def evaluate(key):
    nan = float("nan")
    r = {"ood": {"mean": {"ent": nan, "msp": nan}}}
    if "test" in sets:
        p = V[f"test_{key}"].astype(np.float64)
        r["test"] = {k: (100 * v if k in ("acc", "ece", "auroc_misc") else v) for k, v in fl.id_metrics(p, y["test"]).items()}
        r["test"]["aurc"] = aurc(p, y["test"])
    if "shift" in sets:
        ps = V[f"shift_{key}"].astype(np.float64)
        r["shift"] = {"acc": 100 * float((ps.argmax(1) == y["shift"]).mean()), "nll": fl.nll(ps, y["shift"]),
                      "ece": 100 * fl.ece(ps, y["shift"]), "aurc": aurc(ps, y["shift"])}
        for s in range(1, 6):
            k = sev == s
            r["shift"][f"sev{s}"] = {"acc": 100 * float((ps[k].argmax(1) == y["shift"][k]).mean()),
                                     "nll": fl.nll(ps[k], y["shift"][k]), "ece": 100 * fl.ece(ps[k], y["shift"][k])}
    return r


res = json.load(open(f"{HERE}/results/sidecar_c100.json"))
for k in [k for k in res if k.startswith("vit_kfacblk")]:
    del res[k]
for cfg, tu in tuned.items():
    res[f"vit_kfacblk_{cfg}"] = {"log10_tau": tu["log10_tau"], "edge": tu["edge"], **evaluate(f"{cfg}_p1")}
    res[f"vit_kfacblk_{cfg}_ts"] = {"log10_tau": tu["log10_tau_ts"], "T": tu["T"], "edge": tu["edge_ts"],
                                    "tune_nll": tu["nll_tune_ts"], **evaluate(f"{cfg}_pts")}
best = min(tuned, key=lambda c: tuned[c]["nll_tune_ts"])
res["vit_kfacblk_best_ts"] = {"cfg": best, **res[f"vit_kfacblk_{best}_ts"]}
json.dump(res, open(f"{HERE}/results/sidecar_c100.json", "w"), indent=1)

print(f"sets {sets}; picked on calB: {best}")
print(f"{'row':26s} {'tau':>6s} {'T':>5s} {'calB':>7s} | {'NLL':>7s} {'ECE':>5s} | {'C-NLL':>6s} {'C-ECE':>6s}")
for k in [k for k in res if k.startswith("vit_kfacblk")] + ["vit_ts", "vit_kflla_ts", "sidecar_coh", "sidecar_coh_ts",
                                                             "sidecar_inc_ts", "vit_de2", "vit_de5"]:
    if k not in res:
        continue
    r = res[k]
    t, s = r.get("test", {}), r.get("shift", {})
    lt = f"{r['log10_tau']:.1f}{'*' if r.get('edge') else ''}" if "log10_tau" in r else ""
    print(f"{k:26s} {lt:>6s} {r.get('T', 1.0):5.2f} {r.get('tune_nll', float('nan')):7.4f} | "
          f"{t.get('nll', float('nan')):7.4f} {t.get('ece', float('nan')):5.2f} | {s.get('nll', float('nan')):6.4f} "
          f"{s.get('ece', float('nan')):6.2f}")
