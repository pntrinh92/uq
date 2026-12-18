"""Is the thermalized readout complementary to ensembling? Ensemble of the three in21k ViT-B/16 (orig, augreg, augreg2):
plain members vs members with their thermalized readouts (OU strength per member = its calB rule s*). TS on calB.
Usage: python ens_ou.py s_orig s_augreg s_augreg2 [--S 32]"""
import sys
S_ = [float(v) for v in sys.argv[1:4]]; SP = int(sys.argv[sys.argv.index("--S") + 1]) if "--S" in sys.argv else 32; sys.argv = sys.argv[:1]
import numpy as np, torch, torch.nn.functional as F
from scipy.optimize import minimize_scalar
from rsde2 import Readout, U8, ENS3, dev, ece, aurc
torch.cuda.set_per_process_memory_fraction(0.14); Rs = [Readout(m) for m in ENS3]
for R in Rs: R.load_stats()
gen = torch.Generator(dev).manual_seed(0); res = {}
for st in ("calB", "test", "v2", "sketch", "r", "a", "c"):
    arr = np.load(f"{U8}/{st}.npy", mmap_mode="r"); mt = dict(np.load(f"{U8}/{st}_meta.npz")); cm = torch.from_numpy(mt["cmap"]).to(dev) if "cmap" in mt else None; P = {"ens": [], "ens_ou": []}
    for i in range(0, len(arr), 100):
        x = Rs[0].imgs(np.asarray(arr[i:i + 100])); pe, po = 0, 0
        for R, s in zip(Rs, S_):
            xx = (x * 0.5 + 0.5 - R.m) / R.sd if R is not Rs[0] else x       # all three use mean / std 0.5; kept general
            KV, c0, _, _, lg = R.env(xx); pe = pe + lg.softmax(-1) / 3; po = po + R.particles(KV, c0, f"ou:{s}", SP, gen)[0].mean(1) / 3
        for k, p in (("ens", pe), ("ens_ou", po)):
            if cm is not None: p = p[:, cm]; p = p / p.sum(-1, keepdim=True)
            P[k].append(p.clamp_min(1e-12).log().cpu())
    res[st] = ({k: torch.cat(v).double() for k, v in P.items()}, torch.from_numpy(mt["y"]).long())
T = {k: float(np.exp(minimize_scalar(lambda t: float(F.cross_entropy(res["calB"][0][k] / np.exp(t), res["calB"][1])), bounds=(-2, 2), method="bounded").x)) for k in ("ens", "ens_ou")}
for st, (lp, y) in res.items():
    for k in ("ens", "ens_ou"):
        lt = (lp[k] / T[k]).log_softmax(-1); r = (lt.argmax(1) == y).double().numpy(); conf = lt.max(1).values.exp().numpy()
        print(f"{st:6s} {k:7s} T {T[k]:.2f} acc {100*r.mean():.2f} NLL+TS {float(F.nll_loss(lt, y)):.4f} ECE+TS {ece(conf, r):.2f} AURC {aurc(conf, r):.1f}", flush=True)
