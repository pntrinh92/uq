"""Per-block view of the ViT KFAC Laplace (vit_laplace_full.py with VL_PER_BLOCK=1): a Laplace on ONE block's fc2
(2.36M parameters, the closest parameter-matched counterpart of the sidecar's single shared flow layer, 0.59M), on the
last k blocks, and on all 12, each with its own tau tuned by calB NLL around the teacher's logits. Compared with the
sidecar and TS from results/sidecar_full.json (same images).

Usage: LADDER=cifar10 python vit_blocks_analyze.py  ->  results/vit_blocks.json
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

from inl_common import get_npy  # noqa: E402

V = dict(np.load("/ephemeral/trinhpn_uq/cifar10/colaflow_pilots/vit_kfac_fc2_blocks.npz"))
TAUS = V["taus"]
SRC = {"calB": "val", "test": "val", "shift": "shift"}
y = {s: np.asarray(get_npy(f"{SRC[s]}_labels", mmap=False)[V[f"{s}_idx"]]).astype(np.int64) for s in SRC}
ft = {s: np.asarray(get_npy(f"{SRC[s]}_logits")[V[f"{s}_idx"]][:, 0], dtype=np.float64) for s in SRC}


def gauss(f, cov, S=128, seed=2):
    out = []
    gen = torch.Generator().manual_seed(seed)
    for i in range(0, len(f), 4096):
        fi, ci = torch.as_tensor(f[i:i + 4096]), torch.as_tensor(cov[i:i + 4096], dtype=torch.float64)
        w, Q = torch.linalg.eigh(ci)
        R = Q * w.clamp_min(0).sqrt()[:, None]
        eps = torch.randn(len(fi), S, fi.shape[1], generator=gen, dtype=torch.float64)
        out.append((fi[:, None] + eps @ R.transpose(-1, -2)).softmax(-1).mean(1))
    return torch.cat(out).numpy()


def run(blocks):
    def cov(s, j):
        return V[f"{s}_cov"][:, blocks, j].astype(np.float64).sum(1)
    g = [fl.nll(gauss(ft["calB"], cov("calB", j)), y["calB"]) for j in range(len(TAUS))]
    jb = int(np.argmin(g))
    r = {"log10_tau": float(np.log10(TAUS[jb])), "edge": jb in (0, len(TAUS) - 1), "tune": g}
    for s in ("test", "shift"):
        p = gauss(ft[s], cov(s, jb), S=256)
        r[s] = {"nll": fl.nll(p, y[s]), "ece": 100 * fl.ece(p, y[s]), "acc": 100 * float((p.argmax(1) == y[s]).mean())}
    return r


def run_ext(blocks, r):
    """The single-block tau sits on the lower grid edge (10^1.5): scale the covariance at that tau by s >= 1 (a smaller
    tau in the 1/tau regime, posterior tempering otherwise) and tune s on calB."""
    sc = 10.0 ** np.arange(0, 2.01, 0.25)
    c0 = {s: V[f"{s}_cov"][:, blocks, 0].astype(np.float64).sum(1) for s in ("calB", "test", "shift")}
    g = [fl.nll(gauss(ft["calB"], a * c0["calB"]), y["calB"]) for a in sc]
    jb = int(np.argmin(g))
    e = {"log10_scale": float(np.log10(sc[jb])), "edge": jb == len(sc) - 1, "tune": g}
    for s in ("test", "shift"):
        p = gauss(ft[s], sc[jb] * c0[s], S=256)
        e[s] = {"nll": fl.nll(p, y[s]), "ece": 100 * fl.ece(p, y[s]), "acc": 100 * float((p.argmax(1) == y[s]).mean())}
    r["ext"] = e
    return r


res = {f"block{k}": run([k]) for k in range(12)}
for k in range(12):
    if res[f"block{k}"]["edge"] and res[f"block{k}"]["log10_tau"] == float(np.log10(TAUS[0])):
        run_ext([k], res[f"block{k}"])
for k in (2, 4, 6):
    res[f"last{k}"] = run(list(range(12 - k, 12)))
res["all12"] = run(list(range(12)))
sf = json.load(open(f"{HERE}/results/sidecar_full.json"))
for k in ("vit_ts", "sidecar_coh", "vit_lla"):
    res[k] = {"test": {m: sf[k]["test"][m] for m in ("nll", "ece")}, "shift": {m: sf[k]["shift"][m] for m in ("nll", "ece")}}
json.dump(res, open(f"{HERE}/results/vit_blocks.json", "w"), indent=1)
print(f"{'posterior on':14s} {'log10tau':>8s} {'NLL':>7s} {'ECE':>5s} | {'C-NLL':>6s} {'C-ECE':>6s}")
for k, r in res.items():
    t = f"{r['log10_tau']:.1f}{'*' if r.get('edge') else ''}" if "log10_tau" in r else ""
    print(f"{k:14s} {t:>8s} {r['test']['nll']:7.4f} {r['test']['ece']:5.2f} | {r['shift']['nll']:6.4f} {r['shift']['ece']:6.2f}")
    if "ext" in r:
        x = r["ext"]
        print(f"{'  x scale 1e' + format(x['log10_scale'], '.2f') + ('*' if x['edge'] else ''):>23s} {x['test']['nll']:7.4f} "
              f"{x['test']['ece']:5.2f} | {x['shift']['nll']:6.4f} {x['shift']['ece']:6.2f}")
