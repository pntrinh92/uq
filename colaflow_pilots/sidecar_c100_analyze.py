"""Analysis of the CIFAR-100 sidecar (sidecar_c100.py). All methods keep the CIFAR-100 ViT-B/16 teacher's logits (its
accuracy) except MC dropout; every hyperparameter is tuned on the same calB subset (the c100_sidecar_calB.npz images).

  vit            MSP of the teacher
  vit_ts         temperature scaling (T by calB NLL)
  vit_mcdropout  MC dropout, 8 passes (cached dropout_<set>_logits)
  vit_kflla      KFAC last-layer Laplace of the teacher head (A = E[z z^T] over the 45k train features, B = exact
                 E[diag(p) - p p^T]; tau by calB NLL; linearized Gaussian predictive, 256 MC samples). The full-GGN head
                 Laplace used on CIFAR-10 needs a 76,900^2 matrix here.
  vit_kflla_ts   the same with (tau, T) tuned jointly
  sidecar_coh    logits ~ N(f_teacher, s J S J^T), coherent covariance of the compiled flow stored at tau = 1e4 (1/tau
                 regime, so s ~ 1e4 / tau_eff), s by calB NLL; sidecar_inc the incoherent one; *_ts: (s, T) jointly;
                 sidecar_coh_tau1e4_ts: s = 1 (CIFAR-10's tau) with T tuned. The teacher is under-confident (TS T < 1),
                 so a covariance alone cannot lower in-distribution NLL and s alone collapses to its smallest value.
Usage: python sidecar_c100_analyze.py  ->  results/sidecar_c100.json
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
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from inl_common import FEAT, get_npy  # noqa: E402

SRCD = f"{FEAT}/../colaflow_pilots"
OODS = [o for o in ("svhn", "cifar10", "lsun", "dtd", "noise") if os.path.exists(f"{SRCD}/c100_sidecar_{o}.npz")]
SETS = ["calB", "test", "shift"] + OODS
SRC = {"calB": "val", "test": "val", "shift": "shift", **{o: o for o in OODS}}
Z = {s: dict(np.load(f"{SRCD}/c100_sidecar_{s}.npz")) for s in SETS}
idx = {s: Z[s]["idx"] for s in SETS}
y = {s: np.asarray(get_npy(f"{SRC[s]}_labels", mmap=False)[idx[s]]).astype(np.int64) for s in SETS}
ft = {s: np.asarray(get_npy(f"{SRC[s]}_logits")[idx[s]][:, 0], dtype=np.float64) for s in SETS}
zt = {s: np.asarray(get_npy(f"{SRC[s]}_z")[idx[s]], dtype=np.float64) for s in SETS}
drop = {s: np.asarray(get_npy(f"dropout_{SRC[s]}_logits")[idx[s]], dtype=np.float64) for s in SETS}
sev = np.asarray(get_npy("shift_severity", mmap=False)[idx["shift"]]).astype(int)


def gauss(f, cov, T=1.0, seed=2, S=256):
    out_p, out_m = [], []
    gen = torch.Generator().manual_seed(seed)
    for i in range(0, len(f), 1024):
        fi, ci = torch.as_tensor(f[i:i + 1024]), torch.as_tensor(cov[i:i + 1024], dtype=torch.float64)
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


def aurc(p, yy):
    conf, err = p.max(1), (p.argmax(1) != yy).astype(float)
    e = err[np.argsort(-conf)]
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def evaluate(pred):
    p, m = pred("test")
    r = {"test": {k: (100 * v if k in ("acc", "ece", "auroc_misc") else v) for k, v in fl.id_metrics(p, y["test"]).items()}}
    r["test"]["aurc"] = aurc(p, y["test"])
    ps, _ = pred("shift")
    r["shift"] = {"acc": 100 * float((ps.argmax(1) == y["shift"]).mean()), "nll": fl.nll(ps, y["shift"]),
                  "ece": 100 * fl.ece(ps, y["shift"]), "aurc": aurc(ps, y["shift"])}
    for s in range(1, 6):
        k = sev == s
        r["shift"][f"sev{s}"] = {"acc": 100 * float((ps[k].argmax(1) == y["shift"][k]).mean()),
                                 "nll": fl.nll(ps[k], y["shift"][k]), "ece": 100 * fl.ece(ps[k], y["shift"][k])}
    r["ood"] = {}
    for o in OODS:
        po, mo = pred(o)
        r["ood"][o] = {"ent": auroc(ent(p), ent(po)), "msp": auroc(-p.max(1), -po.max(1))}
        if m is not None:
            r["ood"][o]["mi"] = auroc(ent(p) - m, ent(po) - mo)
    r["ood"]["mean"] = {k: float(np.mean([r["ood"][o][k] for o in OODS])) for k in r["ood"][OODS[0]]}
    return r


res = {"n": {s: int(len(y[s])) for s in SETS}, "tau": {k: float(Z["test"][f"tau_{k}"]) for k in ("coh", "inc")}}
res["vit"] = evaluate(lambda s: (fl.softmax_np(ft[s]), None))
temps = np.exp(np.linspace(np.log(0.25), np.log(8), 121))
T = float(temps[np.argmin([fl.nll(fl.softmax_np(ft["calB"] / t), y["calB"]) for t in temps])])
res["vit_ts"] = {"T": T, **evaluate(lambda s: (fl.softmax_np(ft[s] / T), None))}


def mcd(s):
    q = fl.softmax_np(drop[s])
    return q.mean(1), (-(q * np.log(np.clip(q, 1e-12, 1))).sum(-1)).mean(1)


res["vit_mcdropout"] = evaluate(mcd)

# KFAC last-layer Laplace of the teacher head
z_tr = np.asarray(get_npy("train_z"), dtype=np.float64)
p_tr = fl.softmax_np(np.asarray(get_npy("train_logits")[:, 0], dtype=np.float64))
za = np.c_[z_tr, np.ones(len(z_tr))]
A = za.T @ za / len(za)
B = (np.diag(p_tr.mean(0)) - p_tr.T @ p_tr / len(p_tr))
la, Ua = np.linalg.eigh(A)
lb, Ub = np.linalg.eigh(B)
la, lb = np.clip(la, 0, None), np.clip(lb, 0, None)


def kflla_cov(s, tau):
    q = (np.c_[zt[s], np.ones(len(zt[s]))] @ Ua) ** 2                    # (n, 769)
    D = 1.0 / (len(za) * lb[None, :] * la[:, None] + tau)                 # (769, C)
    w = q @ D                                                             # (n, C)
    return np.einsum("bc,nc,dc->nbd", Ub, w, Ub)


grid = {lt: fl.nll(gauss(ft["calB"], kflla_cov("calB", 10.0 ** lt))[0], y["calB"]) for lt in np.arange(-2, 9, 1.0)}
best = min(grid, key=grid.get)
for lt in (best - 0.5, best + 0.5):
    grid[lt] = fl.nll(gauss(ft["calB"], kflla_cov("calB", 10.0 ** lt))[0], y["calB"])
tau_h = 10.0 ** min(grid, key=grid.get)
res["vit_kflla"] = {"tau": tau_h, "tune": {f"{k:g}": v for k, v in sorted(grid.items())},
                    **evaluate(lambda s: gauss(ft[s], kflla_cov(s, tau_h)))}

# The CIFAR-100 teacher is under-confident (TS T < 1), so a covariance alone can only hurt in-distribution NLL and its
# scale runs to zero; every Gaussian method therefore also gets a temperature, (scale, T) tuned jointly on calB.
TG = np.exp(np.linspace(np.log(0.6), np.log(1.5), 19))


def joint(cov_of, scales, S=128):
    best = (np.inf, None, None)
    for sc_ in scales:
        c = cov_of("calB", sc_)
        for t in TG:
            v = fl.nll(gauss(ft["calB"], c, T=t, S=S)[0], y["calB"])
            if v < best[0]:
                best = (v, sc_, float(t))
    return best


v, th, Th = joint(kflla_cov, 10.0 ** np.arange(-2, 9, 1.0))
res["vit_kflla_ts"] = {"tau": th, "T": Th, "tune_nll": v, **evaluate(lambda s: gauss(ft[s], kflla_cov(s, th), T=Th))}

# Z[s]["cc" | "ci"] are at tau = 1e4, in the 1/tau regime: s * Cov(1e4) ~ Cov(1e4 / s).
SCALES = 10.0 ** np.arange(-3, 2.51, 0.25)   # joint (s, T) hit s = 10 with the grid ending at 1e1
for key, name in (("cc", "coh"), ("ci", "inc")):
    g = {float(sc_): fl.nll(gauss(ft["calB"], sc_ * Z["calB"][key], S=128)[0], y["calB"]) for sc_ in SCALES}
    sb = min(g, key=g.get)
    res[f"sidecar_{name}"] = {"scale": sb, "tune": g, **evaluate(lambda s, key=key, sb=sb: gauss(ft[s], sb * Z[s][key]))}
    v, sb2, Tb = joint(lambda s, sc_, key=key: sc_ * Z[s][key], SCALES)
    res[f"sidecar_{name}_ts"] = {"scale": sb2, "T": Tb, "tune_nll": v,
                                 **evaluate(lambda s, key=key, sb2=sb2, Tb=Tb: gauss(ft[s], sb2 * Z[s][key], T=Tb))}
# CIFAR-10's tau (1e4, scale 1) carried over, temperature tuned
tb = float(TG[np.argmin([fl.nll(gauss(ft["calB"], Z["calB"]["cc"], T=t, S=128)[0], y["calB"]) for t in TG])])
res["sidecar_coh_tau1e4_ts"] = {"scale": 1.0, "T": tb, **evaluate(lambda s: gauss(ft[s], Z[s]["cc"], T=tb))}


DE = f"{FEAT}/../de"
de_seeds = [k for k in range(1, 10) if all(os.path.exists(f"{DE}/s{k}_{SRC[s]}_logits.npy") for s in SETS)]
if de_seeds:   # deep ensembles: the teacher (member 0) + independently fine-tuned members (de_member.py)
    def de_pred(s, members):
        lg = [ft[s]] + [np.asarray(np.load(f"{DE}/s{k}_{SRC[s]}_logits.npy", mmap_mode="r")[idx[s]], dtype=np.float64)
                        for k in members]
        q = np.stack([fl.softmax_np(v) for v in lg], 1)
        return q.mean(1), (-(q * np.log(np.clip(q, 1e-12, 1))).sum(-1)).mean(1)
    for m in sorted({2, 3, 1 + len(de_seeds)}):
        if m - 1 <= len(de_seeds):
            res[f"vit_de{m}"] = {"members": [0] + de_seeds[:m - 1], **evaluate(lambda s, mm=de_seeds[:m - 1]: de_pred(s, mm))}

os.makedirs(f"{HERE}/results", exist_ok=True)
json.dump(res, open(f"{HERE}/results/sidecar_c100.json", "w"), indent=1)
rows = [k for k in res if k not in ("n", "tau")]
print(f"sets: {res['n']}; tau {res['tau']}")
print(f"{'method':16s} {'acc':>6s} {'NLL':>7s} {'ECE':>5s} {'AUROCm':>6s} {'AURC':>6s} | {'C-acc':>6s} {'C-NLL':>6s} {'C-ECE':>6s} | "
      f"{'OOD ent':>7s} {'OOD msp':>7s} {'OOD mi':>6s}")
for k in rows:
    t, s, o = res[k]["test"], res[k]["shift"], res[k]["ood"]["mean"]
    print(f"{k:16s} {t['acc']:6.2f} {t['nll']:7.4f} {t['ece']:5.2f} {t.get('auroc_misc', 0):6.2f} {1000 * t['aurc']:6.2f} | "
          f"{s['acc']:6.2f} {s['nll']:6.4f} {s['ece']:6.2f} | {o['ent']:7.2f} {o['msp']:7.2f} {o.get('mi', float('nan')):6.2f}")
print("per-OOD-set entropy AUROC:")
for k in rows:
    print(f"  {k:16s} " + " ".join(f"{o} {res[k]['ood'][o]['ent']:.2f}" for o in OODS))
print("CIFAR-C NLL by severity:")
for k in rows:
    print(f"  {k:16s} " + " ".join(f"s{i} {res[k]['shift'][f'sev{i}']['nll']:.3f}" for i in range(1, 6)))
