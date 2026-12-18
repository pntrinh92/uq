"""Sidecar on full sets (2026-12-04): the pretrained ViT-B/16 (CIFAR-10 fine-tuned teacher) keeps its logits; its
compiled continuous flow supplies only the epistemic logit covariance J S J^T (sidecar_full.py, 12 Euler steps).

Methods (all post-hoc on the same ViT, accuracy = the ViT's except MC dropout):
  vit            MSP of the ViT
  vit_ts         temperature scaling (T on calB by NLL)
  vit_mcdropout  MC dropout, 8 passes (cached dropout_<set>_logits)
  vit_lla        last-layer Laplace of the ViT head (full GGN over 7,690 parameters, tau on calB, 100 MC samples)
  sidecar_coh    logits ~ N(f_vit, J S J^T), coherent flow covariance (tau on calB)
  sidecar_inc    the same with the incoherent (per-step) covariance
  sidecar_coh_ts (tau, T) tuned jointly on calB
Metrics: test 10k (acc, NLL, ECE, Brier, misclassification AUROC, AURC), CIFAR-C (75 cells x PER_CELL; acc, NLL, ECE
overall and per severity), OOD AUROC vs test (entropy, MSP, MI) on svhn, cifar100, lsun, dtd, noise.

Usage: LADDER=cifar10 python sidecar_full_analyze.py  ->  results/sidecar_full.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cifar_ladder"))
sys.argv = [sys.argv[0], "ode_dset_ourloss"]
import flow_laplace as fl  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from compile_flow import load_models  # noqa: E402
from inl_common import get_npy  # noqa: E402

Z = dict(np.load("/ephemeral/trinhpn_uq/cifar10/colaflow_pilots/sidecar_full.npz"))
TAUS = Z["taus"]
OODS = [o for o in ("svhn", "cifar100", "lsun", "dtd", "noise") if f"{o}_f" in Z]
SRC = {"calB": "val", "test": "val", "shift": "shift", **{o: o for o in OODS}}
SETS = ["calB", "test", "shift"] + OODS
y = {s: np.asarray(get_npy(f"{SRC[s]}_labels", mmap=False)[Z[f"{s}_idx"]]).astype(np.int64) for s in SETS}
ft = {s: np.asarray(get_npy(f"{SRC[s]}_logits")[Z[f"{s}_idx"]][:, 0], dtype=np.float64) for s in SETS}
zt = {s: np.asarray(get_npy(f"{SRC[s]}_z")[Z[f"{s}_idx"]], dtype=np.float64) for s in SETS}
drop = {s: np.asarray(get_npy(f"dropout_{SRC[s]}_logits")[Z[f"{s}_idx"]], dtype=np.float64) for s in SETS}
sev = (Z["shift_idx"] // 400) % 5 + 1


def gauss(f, cov, T=1.0, seed=2, S=256):
    out_p, out_m = [], []
    gen = torch.Generator().manual_seed(seed)
    for i in range(0, len(f), 4096):
        fi, ci = torch.as_tensor(f[i:i + 4096]), torch.as_tensor(cov[i:i + 4096], dtype=torch.float64)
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


def evaluate(pred):
    p, m = pred("test")
    r = {"test": {k: (100 * v if k in ("acc", "ece", "auroc_misc") else v) for k, v in fl.id_metrics(p, y["test"]).items()}}
    ps, _ = pred("shift")
    r["shift"] = {"acc": 100 * float((ps.argmax(1) == y["shift"]).mean()), "nll": fl.nll(ps, y["shift"]),
                  "ece": 100 * fl.ece(ps, y["shift"])}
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


res = {"n": {s: int(len(y[s])) for s in SETS}}
res["vit"] = evaluate(lambda s: (fl.softmax_np(ft[s]), None))
temps = np.exp(np.linspace(np.log(0.25), np.log(8), 121))
T = float(temps[np.argmin([fl.nll(fl.softmax_np(ft["calB"] / t), y["calB"]) for t in temps])])
res["vit_ts"] = {"T": T, **evaluate(lambda s: (fl.softmax_np(ft[s] / T), None))}


def mcd(s):
    q = fl.softmax_np(drop[s])                                         # (n, 8, C)
    return q.mean(1), (-(q * np.log(np.clip(q, 1e-12, 1))).sum(-1)).mean(1)


res["vit_mcdropout"] = evaluate(mcd)

vit = load_models(torch.device("cpu")).eval()
hl = fl.HeadLaplace(vit, get_npy("train_z"), torch.device("cpu"))
grid = {lt: fl.nll(hl.predict(zt["calB"], 10.0 ** lt)[0], y["calB"]) for lt in np.arange(-3, 9, 1.0)}
best = min(grid, key=grid.get)
for lt in (best - 0.5, best + 0.5):
    grid[lt] = fl.nll(hl.predict(zt["calB"], 10.0 ** lt)[0], y["calB"])
tau_h = 10.0 ** min(grid, key=grid.get)
res["vit_lla"] = {"tau": tau_h, "tune": {f"{k:g}": v for k, v in sorted(grid.items())},
                  **evaluate(lambda s: hl.predict(zt[s], tau_h))}
del hl

cache = {}
for key, name in (("cc", "coh"), ("ci", "inc")):
    g = [fl.nll(gauss(ft["calB"], Z[f"calB_{key}"][:, j])[0], y["calB"]) for j in range(len(TAUS))]
    jb = int(np.argmin(g))
    res[f"sidecar_{name}"] = {"log10_tau": float(np.log10(TAUS[jb])), "tune": g,
                              **evaluate(lambda s, jb=jb, key=key: gauss(ft[s], Z[f"{s}_{key}"][:, jb]))}
    if name == "coh":
        tg = np.exp(np.linspace(np.log(0.5), np.log(2), 31))
        best = min(((fl.nll(gauss(ft["calB"], Z[f"calB_{key}"][:, j], T=t)[0], y["calB"]), j, t)
                    for j in range(len(TAUS)) for t in tg))
        _, jb2, tb = best
        res["sidecar_coh_ts"] = {"log10_tau": float(np.log10(TAUS[jb2])), "T": float(tb),
                                 **evaluate(lambda s: gauss(ft[s], Z[f"{s}_cc"][:, jb2], T=tb))}


DE = "/ephemeral/trinhpn_uq/cifar10/de"
de_seeds = [k for k in range(1, 10) if all(os.path.exists(f"{DE}/s{k}_{SRC[s]}_logits.npy") for s in SETS)]
if de_seeds:   # deep ensembles: the teacher (member 0) + independently fine-tuned members (de_member.py)
    def de_pred(s, members):
        lg = [ft[s]] + [np.asarray(np.load(f"{DE}/s{k}_{SRC[s]}_logits.npy", mmap_mode="r")[Z[f"{s}_idx"]], dtype=np.float64)
                        for k in members]
        q = np.stack([fl.softmax_np(v) for v in lg], 1)
        return q.mean(1), (-(q * np.log(np.clip(q, 1e-12, 1))).sum(-1)).mean(1)
    for m in sorted({2, 3, 1 + len(de_seeds)}):
        if m - 1 <= len(de_seeds):
            res[f"vit_de{m}"] = {"members": [0] + de_seeds[:m - 1], **evaluate(lambda s, mm=de_seeds[:m - 1]: de_pred(s, mm))}

VK = "/ephemeral/trinhpn_uq/cifar10/colaflow_pilots/vit_kfac_fc2.npz"
if os.path.exists(VK) and "shift_cov" in np.load(VK):
    V = dict(np.load(VK))
    have = [s for s in SETS if f"{s}_cov" in V]
    assert all((V[f"{s}_idx"] == Z[f"{s}_idx"]).all() for s in have)
    g = [fl.nll(gauss(ft["calB"], V["calB_cov"][:, j])[0], y["calB"]) for j in range(len(V["taus"]))]
    jb = int(np.argmin(g))
    pk = lambda s: gauss(ft[s], V[f"{s}_cov"][:, jb])  # noqa: E731
    if all(o in have for o in OODS):
        r = evaluate(pk)
    else:   # the run was killed during the OOD sets (12-04): test and CIFAR-C only
        p, _ = pk("test")
        r = {"test": {k: (100 * v if k in ("acc", "ece", "auroc_misc") else v) for k, v in fl.id_metrics(p, y["test"]).items()}}
        ps, _ = pk("shift")
        r["shift"] = {"acc": 100 * float((ps.argmax(1) == y["shift"]).mean()), "nll": fl.nll(ps, y["shift"]),
                      "ece": 100 * fl.ece(ps, y["shift"])}
        for sv in range(1, 6):
            k = sev == sv
            r["shift"][f"sev{sv}"] = {"acc": 100 * float((ps[k].argmax(1) == y["shift"][k]).mean()),
                                      "nll": fl.nll(ps[k], y["shift"][k]), "ece": 100 * fl.ece(ps[k], y["shift"][k])}
        r["ood"] = {"mean": {"ent": float("nan"), "msp": float("nan")}, **{o: {"ent": float("nan"), "msp": float("nan")} for o in OODS}}
    res["vit_kfac12_fc2"] = {"log10_tau": float(np.log10(V["taus"][jb])), "tune": g, **r}
json.dump(res, open(f"{HERE}/results/sidecar_full.json", "w"), indent=1)
rows = [k for k in res if k != "n"]
print(f"sets: {res['n']}")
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
