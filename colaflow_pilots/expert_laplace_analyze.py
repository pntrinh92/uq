"""Analysis of expert_laplace.py (2026-12-11): Laplace over the time-routed experts flow, at 12 / 24 / 48 Euler steps.

Rows (CIFAR-10, the sets of sidecar_full.npz; every method tunes one scalar on calB by NLL):
  flow@N          deterministic flow (MSP) at N steps
  flow_ts@N       temperature scaling, T tuned at N
  coh@N           coherent linearized Laplace (one parameter value for the whole trajectory), tau tuned at N
  coh@N_tau12     the same with the tau tuned at 12 steps (no re-tuning when the solver changes)
  inc@N, inc@N_tau12   incoherent (fresh parameter value at every step); at N = 12 it equals coherent for E = 12
  sde@N, sde@N_tau12   white-noise weights: the incoherent covariance times N / 12, i.e. the per-step posterior variance
                       grows like 1/dt, so the Euler sums converge (as N grows) to the Ito covariance of the SDE
                       dx = F dt + J_theta F (S dt0)^1/2 dW. It equals coherent at N = 12 (E = 12) and, unlike inc, has a
                       non-zero limit; coh is the other limit (one parameter value, a random ODE)
  resdis@12vN          resolution disagreement: symmetric KL between the predictives at 12 and at N steps, as a
                       misclassification and OOD score (no posterior), against MSP / entropy at 12 steps
Reference rows from results/sidecar_full.json (ViT teacher, ViT + TS, ViT KFAC on the 12 fc2, deep ensemble of 5).
Usage: LADDER=cifar10 python expert_laplace_analyze.py <out tag>  ->  results/expert_laplace_<tag>.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cifar_ladder"))
TAG = sys.argv[1]
sys.argv = [sys.argv[0], "ode_dset_ourloss"]
import flow_laplace as fl  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from inl_common import FEAT, get_npy  # noqa: E402

D = f"{FEAT}/../colaflow_pilots"
RUNS = {n: dict(np.load(f"{D}/expert_laplace_{TAG}_n{n}.npz")) for n in (12, 24, 48)
        if os.path.exists(f"{D}/expert_laplace_{TAG}_n{n}.npz")}
SRC = {"calB": "val", "test": "val", "shift": "shift", **{o: o for o in ("svhn", "cifar100", "lsun", "dtd", "noise")}}
OODS = ["svhn", "cifar100", "lsun", "dtd", "noise"]


def gauss(f, cov, T=1.0, seed=2, S=256):
    """Mean softmax of S logit samples from N(f, cov), and the mean member entropy (as sidecar_full_analyze.py)."""
    out_p, out_m = [], []
    gen = torch.Generator().manual_seed(seed)
    for i in range(0, len(f), 4096):
        fi, ci = torch.as_tensor(f[i:i + 4096], dtype=torch.float64), torch.as_tensor(cov[i:i + 4096], dtype=torch.float64)
        w, V = torch.linalg.eigh(ci)
        R = V * w.clamp_min(0).sqrt()[:, None]
        eps = torch.randn(len(fi), S, fi.shape[1], generator=gen, dtype=torch.float64)
        p = ((fi[:, None] + eps @ R.transpose(-1, -2)) / T).softmax(-1)
        out_p.append(p.mean(1))
        out_m.append((-(p * torch.log(p.clamp_min(1e-12))).sum(-1)).mean(1))
    return torch.cat(out_p).numpy(), torch.cat(out_m).numpy()


def ent(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)


def auroc(s_id, s_o):
    return 100 * float(roc_auc_score(np.r_[np.zeros(len(s_id)), np.ones(len(s_o))], np.r_[s_id, s_o]))


def labels(R, s):
    return np.asarray(get_npy(f"{SRC[s]}_labels", mmap=False)[R[f"{s}_idx"]]).astype(np.int64)


def evaluate(R, pred):
    """pred(set) -> (probs, mean member entropy or None) on the sets present in R."""
    y = {s: labels(R, s) for s in ("test", "shift") if f"{s}_f" in R}
    out = {}
    p, m = pred("test")
    out["test"] = {k: (100 * v if k in ("acc", "ece", "auroc_misc") else v) for k, v in fl.id_metrics(p, y["test"]).items()}
    if "shift" in y:
        ps, _ = pred("shift")
        out["shift"] = {"acc": 100 * float((ps.argmax(1) == y["shift"]).mean()), "nll": fl.nll(ps, y["shift"]),
                        "ece": 100 * fl.ece(ps, y["shift"])}
    oods = [o for o in OODS if f"{o}_f" in R]
    if oods:
        out["ood"] = {}
        for o in oods:
            po, mo = pred(o)
            out["ood"][o] = {"ent": auroc(ent(p), ent(po)), "msp": auroc(-p.max(1), -po.max(1))}
            if m is not None:
                out["ood"][o]["mi"] = auroc(ent(p) - m, ent(po) - mo)
        out["ood"]["mean"] = {k: float(np.mean([out["ood"][o][k] for o in oods])) for k in out["ood"][oods[0]]}
    return out


res = {"tag": TAG, "steps": sorted(RUNS)}
taus = None
tune = {}   # (mode, N) -> calB NLL per tau
N0 = 12   # resolution the posterior was fit at (the KFAC factors come from 12-step rollouts)
MODES = (("coh", "coh", lambda n: 1.0), ("inc", "inc", lambda n: 1.0), ("sde", "inc", lambda n: n / N0))


def cov_of(R, mode_key, scale):
    key = mode_key if f"calB_{mode_key}" in R else "coh"     # no inc arrays when every expert acts at one step
    return lambda s, j: scale * R[f"{s}_{key}"][:, j]


for n, R in sorted(RUNS.items()):
    taus = R["taus"]
    yB = labels(R, "calB")
    res[f"flow@{n}"] = evaluate(R, lambda s, R=R: (fl.softmax_np(R[f"{s}_f"]), None))
    temps = np.exp(np.linspace(np.log(0.25), np.log(8), 121))
    T = float(temps[np.argmin([fl.nll(fl.softmax_np(R["calB_f"] / t), yB) for t in temps])])
    res[f"flow_ts@{n}"] = {"T": T, **evaluate(R, lambda s, R=R, T=T: (fl.softmax_np(R[f"{s}_f"] / T), None))}
    for mode, mkey, scale in MODES:
        cv = cov_of(R, mkey, scale(n))
        tune[(mode, n)] = [fl.nll(gauss(R["calB_f"], cv("calB", j))[0], yB) for j in range(len(taus))]
        jb = int(np.argmin(tune[(mode, n)]))
        res[f"{mode}@{n}"] = {"log10_tau": float(np.log10(taus[jb])), "calB_nll_by_log10_tau":
                              dict(zip([f"{v:g}" for v in np.log10(taus)], tune[(mode, n)])),
                              **evaluate(R, lambda s, R=R, j=jb, cv=cv: gauss(R[f"{s}_f"], cv(s, j)))}
for n, R in sorted(RUNS.items()):   # tau tuned at 12 steps, used at n steps
    if n == 12 or 12 not in RUNS:
        continue
    for mode, mkey, scale in MODES:
        cv = cov_of(R, mkey, scale(n))
        j12 = int(np.argmin(tune[(mode, 12)]))
        res[f"{mode}@{n}_tau12"] = {"log10_tau": float(np.log10(taus[j12])),
                                    **evaluate(R, lambda s, R=R, j=j12, cv=cv: gauss(R[f"{s}_f"], cv(s, j)))}


def sym_kl(fa, fb):
    pa, pb = fl.softmax_np(fa), fl.softmax_np(fb)
    la, lb = np.log(np.clip(pa, 1e-12, 1)), np.log(np.clip(pb, 1e-12, 1))
    return 0.5 * ((pa * (la - lb)).sum(1) + (pb * (lb - la)).sum(1))


if 12 in RUNS:   # resolution disagreement (no posterior): does the solver resolution expose uncertainty?
    R12 = RUNS[12]
    y12 = labels(R12, "test")
    wrong = R12["test_f"].argmax(1) != y12
    for n, R in sorted(RUNS.items()):
        if n == 12:
            continue
        d = {s: sym_kl(R12[f"{s}_f"], R[f"{s}_f"]) for s in ["test"] + OODS if f"{s}_f" in R and f"{s}_f" in R12}
        oods = [o for o in OODS if o in d]
        r = {"misc_auroc": auroc(d["test"][~wrong], d["test"][wrong]),
             "median_test": float(np.median(d["test"])),
             "median_ood": {o: float(np.median(d[o])) for o in oods},
             "ood_auroc": {o: auroc(d["test"], d[o]) for o in oods}}
        if oods:
            r["ood_auroc"]["mean"] = float(np.mean([r["ood_auroc"][o] for o in oods]))
        res[f"resdis@12v{n}"] = r

ref = json.load(open(f"{HERE}/results/sidecar_full.json"))
res["reference"] = {k: ref[k] for k in ("vit", "vit_ts", "vit_kfac12_fc2", "vit_de5", "sidecar_coh") if k in ref}
os.makedirs(f"{HERE}/results", exist_ok=True)
json.dump(res, open(f"{HERE}/results/expert_laplace_{TAG}.json", "w"), indent=1)

print(f"{'method':18s} {'tau':>5s} {'acc':>6s} {'NLL':>7s} {'ECE':>5s} {'AUROCm':>6s} | {'C-acc':>6s} {'C-NLL':>6s} "
      f"{'C-ECE':>6s} | {'OOD ent':>7s} {'OOD mi':>6s}")
rows = [(k, v) for k, v in res.items() if isinstance(v, dict) and "test" in v] + \
       [(f"[ref] {k}", v) for k, v in res["reference"].items()]
for k, r in rows:
    t, s, o = r["test"], r.get("shift", {}), r.get("ood", {}).get("mean", {})
    tau = f"{r['log10_tau']:.1f}" if "log10_tau" in r else ""
    print(f"{k:18s} {tau:>5s} {t['acc']:6.2f} {t['nll']:7.4f} {t['ece']:5.2f} {t.get('auroc_misc', 0):6.2f} | "
          f"{s.get('acc', float('nan')):6.2f} {s.get('nll', float('nan')):6.4f} {s.get('ece', float('nan')):6.2f} | "
          f"{o.get('ent', float('nan')):7.2f} {o.get('mi', float('nan')):6.2f}")
for k, r in res.items():
    if k.startswith("resdis@"):
        print(f"{k}: misc AUROC {r['misc_auroc']:.2f} (flow@12 MSP {res['flow@12']['test'].get('auroc_misc', float('nan')):.2f}), "
              f"OOD AUROC mean {r['ood_auroc'].get('mean', float('nan')):.2f} "
              f"(flow@12 ent {res['flow@12'].get('ood', {}).get('mean', {}).get('ent', float('nan')):.2f}), "
              f"median symKL test {r['median_test']:.2e} vs ood {np.median(list(r['median_ood'].values())) if r['median_ood'] else float('nan'):.2e}")
print("calB NLL by log10 tau:")
for (mode, n), g in sorted(tune.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    print(f"  {mode}@{n}: " + " ".join(f"{np.log10(t):g}:{v:.4f}" for t, v in zip(taus, g)))
