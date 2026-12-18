"""CIFAR-100 counterpart of the per-block ViT Laplace ablation (vit_laplace_full.py, VL_PER_BLOCK=1), 2026-12-04.

On CIFAR-10 a KFAC Laplace on the fc2 layer of ONE early ViT block (no flow) beat the sidecar. Does that hold with 100
classes and the under-confident CIFAR-100 teacher? Same images as sidecar_c100.py (calB, test, shift subsets taken
from c100_sidecar_<set>.npz), same predictive (teacher logits as the mean, Gaussian covariance J S J^T, 128 / 256 MC
samples, seed 2), same tuning on calB: tau by NLL at T = 1, and (tau, T) jointly over the same T grid.

KFAC per block: A = E[a a^T] (token-mean fc2 input, KFAC-reduce), B = Monte-Carlo Fisher (4 labels drawn from the
softmax, as for the CIFAR-100 flow), 5000 train images. Covariances are summed over the blocks of each configuration.
Disk is short (/ephemeral ~3 GB free), so tuning happens here and only predictive probabilities are stored:
  -> /ephemeral/trinhpn_uq/cifar100/colaflow_pilots/vit_kfac_c100.npz   (<set>_idx, <set>_<cfg>_p1, <set>_<cfg>_pts)
Usage: python vit_laplace_c100.py
"""
import json
import os
import sys
import time

os.environ["LADDER"] = "cifar100"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cifar_ladder"))
sys.argv = [sys.argv[0], "ode_dset_ourloss"]
import flow_laplace as fl  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from compile_flow import load_models  # noqa: E402
from inl_common import FEAT, get_npy, pick_gpu  # noqa: E402
from vit_laplace_full import Hooks, forward  # noqa: E402

C = 100
N_FIT, N_MC = 5000, 4
BS_FIT, BS = 32, int(os.environ.get("VL_BS", "4"))
TAUS = 10.0 ** np.arange(-1, 5.01, 0.5)
TG = np.exp(np.linspace(np.log(0.6), np.log(1.5), 19))          # = sidecar_c100_analyze.TG
CFGS = {"b0": [0], "b1": [1], "b2": [2], "b4": [4], "b6": [6], "b11": [11], "first5": [0, 1, 2, 3, 4],
        "all12": list(range(12))}
SRCD = f"{FEAT}/../colaflow_pilots"
OUT = f"{SRCD}/vit_kfac_c100.npz"
SRC = {"calB": "val", "test": "val", "shift": "shift"}
SMOKE = os.environ.get("VL_SMOKE") == "1"    # 64 fit images, 8 per set, output to the scratch dir
if SMOKE:
    N_FIT, OUT = 64, os.environ["VL_SMOKE_OUT"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] vk100 {msg}", flush=True)


def mc_probs(f, cov, Ts, S, seed=2):
    """= sidecar_c100_analyze.gauss for several temperatures with shared samples: (len(Ts), n, C)."""
    out = []
    gen = torch.Generator().manual_seed(seed)
    for i in range(0, len(f), 1024):
        fi, ci = torch.as_tensor(f[i:i + 1024]), torch.as_tensor(cov[i:i + 1024], dtype=torch.float64)
        w, V = torch.linalg.eigh(ci)
        R = V * w.clamp_min(0).sqrt()[:, None]
        eps = torch.randn(len(fi), S, fi.shape[1], generator=gen, dtype=torch.float64)
        L = fi[:, None] + eps @ R.transpose(-1, -2)
        out.append(torch.stack([(L / t).softmax(-1).mean(1) for t in Ts]))
    return torch.cat(out, 1).numpy()


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    device = pick_gpu(int(os.environ.get("VL_MIN_FREE_MB", "16000")))
    vit = load_models(device).eval()
    hooks = Hooks(vit)
    x0_train = get_npy("train_x0")
    idx = np.sort(np.random.default_rng(0).choice(len(x0_train), N_FIT, replace=False))
    A = [torch.zeros(3073, 3073, dtype=torch.float64, device=device) for _ in range(12)]
    B = [torch.zeros(768, 768, dtype=torch.float64, device=device) for _ in range(12)]
    t0 = time.time()
    for i in range(0, N_FIT, BS_FIT):
        xb = fl.x0_batch(x0_train, idx[i:i + BS_FIT], device)
        n = len(xb)
        hooks.betas = [torch.zeros(n, 1, 768, device=device, requires_grad=True) for _ in range(12)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward(vit, xb)
        p = logits.softmax(-1).detach()
        for k in range(12):
            a = torch.cat([hooks.inputs[k].float().mean(1), torch.ones(n, 1, device=device)], 1).double()
            A[k] += a.T @ a
        for j in range(N_MC):
            l = (p - F.one_hot(torch.multinomial(p, 1)[:, 0], C).float()) / N_MC ** 0.5
            gs = torch.autograd.grad((logits * l).sum(), hooks.betas, retain_graph=j < N_MC - 1)
            for k in range(12):
                g = gs[k][:, 0].double()
                B[k] += g.T @ g
    hooks.betas = None
    posts = [fl.KFACPosterior(A[k] / N_FIT, B[k] / N_FIT) for k in range(12)]
    del A, B
    log(f"KFAC of 12 x fc2 fit on {N_FIT} train images in {time.time() - t0:.0f} s")
    Ds = [torch.stack([(fl.N_TRAIN * post.lb[:, None] * post.la[None, :] + t).reciprocal() for t in TAUS])
          for post in posts]                                                                   # (n_tau, 768, 3073)
    out, tuned = {"taus": TAUS, "T_grid": TG}, {}

    for name in ("calB", "shift", "test"):
        ix = np.load(f"{SRCD}/c100_sidecar_{name}.npz")["idx"]
        if SMOKE:
            ix = ix[:8]
        y = np.asarray(get_npy(f"{SRC[name]}_labels", mmap=False)[ix]).astype(np.int64)
        ft = np.asarray(get_npy(f"{SRC[name]}_logits")[ix][:, 0], dtype=np.float64)
        arr = get_npy(f"{SRC[name]}_x0")
        covs, fs = [], []
        t1 = time.time()
        for i in range(0, len(ix), BS):
            if i and (i // BS) % 25 == 0:
                log(f"  {name}: {i}/{len(ix)} images, {(time.time() - t1) / i:.3f} s/image")
            xb = fl.x0_batch(arr, ix[i:i + BS], device)
            n = len(xb)
            hooks.betas = [torch.zeros(n, 197, 768, device=device, requires_grad=True) for _ in range(12)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = forward(vit, xb)
            grads = [torch.autograd.grad(logits[:, c].sum(), hooks.betas, retain_graph=c < C - 1) for c in range(C)]
            hooks.betas = None
            with torch.no_grad():
                cov = torch.zeros(n, len(CFGS), len(TAUS), C, C, device=device)
                ones = torch.ones(n, 197, 1, device=device)
                for k in range(12):
                    in_cfg = [ci for ci, bl in enumerate(CFGS.values()) if k in bl]
                    aR = torch.cat([hooks.inputs[k].float(), ones], -1) @ posts[k].Ua                # (n, 197, 3073)
                    gb = torch.stack([grads[c][k].float() @ posts[k].Ub for c in range(C)], 1)      # (n, C, 197, 768)
                    gb = gb.permute(0, 3, 1, 2).reshape(n, 768 * C, 197)
                    G = torch.bmm(gb, aR).reshape(n * 768, C, 3073)                                 # split-K (n*768, c, a)
                    del gb, aR
                    for j in range(len(TAUS)):
                        W = (G.view(n, 768, C, 3073) * Ds[k][j].view(1, 768, 1, 3073)).view(n * 768, C, 3073)
                        gk = torch.bmm(W, G.transpose(1, 2)).view(n, 768, C, C).sum(1)
                        del W
                        for ci in in_cfg:
                            cov[:, ci, j] += gk
                    del G
            del grads
            covs.append(cov.cpu())
            fs.append(logits.detach().float().cpu().numpy())
        cov = torch.cat(covs).numpy()                                                            # (N, cfg, tau, C, C)
        f_fwd = np.concatenate(fs)
        log(f"{name}: {len(ix)} images, {time.time() - t1:.0f} s; forward vs cached teacher logits max |diff| "
            f"{np.abs(f_fwd - ft).max():.3f}, acc {100 * (ft.argmax(1) == y).mean():.2f}")
        out[f"{name}_idx"] = ix
        if name == "calB":
            for ci, cfg in enumerate(CFGS):
                g = np.array([[fl.nll(p, y) for p in mc_probs(ft, cov[:, ci, j], [1.0, *TG], S=128)]
                              for j in range(len(TAUS))])                                        # (tau, 1 + len(TG))
                j1 = int(np.argmin(g[:, 0]))
                j2, t2 = np.unravel_index(np.argmin(g[:, 1:]), g[:, 1:].shape)
                tuned[cfg] = {"j1": j1, "log10_tau": float(np.log10(TAUS[j1])), "edge": j1 in (0, len(TAUS) - 1),
                              "j2": int(j2), "log10_tau_ts": float(np.log10(TAUS[j2])), "T": float(TG[t2]),
                              "edge_ts": int(j2) in (0, len(TAUS) - 1), "nll_tune": float(g[j1, 0]),
                              "nll_tune_ts": float(g[j2, 1 + t2]), "curve": g[:, 0].tolist()}
                log(f"  {cfg:7s} tau 1e{tuned[cfg]['log10_tau']:.1f}{'*' if tuned[cfg]['edge'] else ''} "
                    f"nll {g[j1, 0]:.4f} | joint tau 1e{tuned[cfg]['log10_tau_ts']:.1f} T {TG[t2]:.3f} nll {g[j2, 1 + t2]:.4f}")
            json.dump(tuned, open(OUT.replace(".npz", "_tune.json") if SMOKE else f"{HERE}/results/vit_kfac_c100_tune.json", "w"), indent=1)
        for ci, cfg in enumerate(CFGS):
            tu = tuned[cfg]
            out[f"{name}_{cfg}_p1"] = mc_probs(ft, cov[:, ci, tu["j1"]], [1.0], S=256)[0].astype(np.float32)
            out[f"{name}_{cfg}_pts"] = mc_probs(ft, cov[:, ci, tu["j2"]], [tu["T"]], S=256)[0].astype(np.float32)
            if name != "calB":
                p1, p2 = out[f"{name}_{cfg}_p1"], out[f"{name}_{cfg}_pts"]
                log(f"  {name} {cfg:7s} nll {fl.nll(p1, y):.4f} ece {100 * fl.ece(p1, y):.2f} | +T nll "
                    f"{fl.nll(p2, y):.4f} ece {100 * fl.ece(p2, y):.2f}")
        del cov, covs
        np.savez(OUT, **out)
    log("VK100_DONE")


if __name__ == "__main__":
    main()
