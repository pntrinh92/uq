"""Headroom of input-adaptive temperature on the main ViT: NLL with the calB temperature, with an oracle temperature per
set, and with an oracle temperature per decile of mid-depth token atypicality (fit on the evaluated set itself)."""
import sys; sys.argv = sys.argv[:1]
import numpy as np, torch, torch.nn.functional as F
from scipy.optimize import minimize_scalar
from rsde2 import Readout, U8
torch.cuda.set_per_process_memory_fraction(0.06); R = Readout("vit_base_patch16_224.orig_in21k_ft_in1k"); R.load_stats()
fitT = lambda lg, y: float(np.exp(minimize_scalar(lambda t: float(F.cross_entropy(lg / np.exp(t), y)), bounds=(-3, 3), method="bounded").x))
nll = lambda lg, y, T: float(F.cross_entropy(lg / T, y))
out = {}
for st in ("calB", "test", "v2", "sketch", "r", "a", "c"):
    arr = np.load(f"{U8}/{st}.npy", mmap_mode="r"); mt = dict(np.load(f"{U8}/{st}_meta.npz")); LG, ZT = [], []
    for i in range(0, len(arr), 100):
        _, _, sts, z, lg = R.env(R.imgs(np.asarray(arr[i:i + 100])))
        if "cmap" in mt: lg = lg[:, torch.from_numpy(mt["cmap"]).cuda()]
        LG.append(lg.cpu().double()); ZT.append(torch.stack([(2 * R.Ug(k, sts[:, k]) - R.Mmean[k]) / R.Msd[k] for k in range(R.K)], 1).mean(1).cpu() if False else ((torch.stack([2 * R.Ug(k, sts[:, k]) for k in (3, 4, 5, 6)], 1) - R.Mmean[3:7]) / R.Msd[3:7]).mean(1).cpu())
    lg, zt, y = torch.cat(LG), torch.cat(ZT).numpy(), torch.from_numpy(mt["y"]).long(); out[st] = (lg, zt, y)
T0 = fitT(*[out["calB"][i] for i in (0, 2)]); print(f"calB temperature {T0:.3f}")
qs = np.quantile(out["calB"][1], np.linspace(0, 1, 11)[1:-1])
print(f"{'set':7s} {'acc':>6s} {'NLL@T0':>8s} {'oracle T':>9s} {'NLL':>7s} {'decile-oracle NLL':>18s} | zeta mean, acc by zeta tercile")
for st, (lg, zt, y) in out.items():
    if st == "calB": continue
    To = fitT(lg, y); bins = np.digitize(zt, np.quantile(zt, np.linspace(0, 1, 11)[1:-1])); tot = 0.0
    for b in range(10):
        m = torch.from_numpy(bins == b); tot += nll(lg[m], y[m], fitT(lg[m], y[m])) * m.sum().item()
    acc = (lg.argmax(1) == y).double(); ter = np.digitize(zt, np.quantile(zt, [1 / 3, 2 / 3]))
    print(f"{st:7s} {100*acc.mean():6.2f} {nll(lg, y, T0):8.4f} {To:9.3f} {nll(lg, y, To):7.4f} {tot/len(y):18.4f} | {zt.mean():6.2f}, " + " ".join(f"{100*acc[torch.from_numpy(ter==j)].mean():.1f}" for j in range(3)))
