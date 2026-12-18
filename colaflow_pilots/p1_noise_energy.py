"""Pilot P1 (2026-12-04): how much state noise reaches the logits, by noise shape.

Flow: CIFAR-10 all-12 compile ode_dset_ourloss, 12 Euler steps. For the state after step k (D = 197 x 768 numbers),
J_k = d logits / d x_{k+1} (C x D, one backward pass per class). For a zero-mean perturbation d with covariance Q,
the logit variance is tr(J Q J^T). Efficiency of a noise shape: eta = E||J d||^2 / (E||d||^2 ||J||_2^2) in [0, 1]
(1: all the energy lies along the most output-sensitive direction). Shapes:
  iso   Q = I                                    eta = ||J||_F^2 / (D ||J||_2^2) <= C / D
  chan  Q = diag over tokens of (dt v_sigma_k)^2 a fixed per-channel std (as a learned diagonal transition noise)
  lap   d = dt v_sigma_k (dW h_k + db), (dW, db) ~ KFAC Laplace of `out` at tau = 1e4 (the 12-step GLM choice)
Also per image: participation ratio of J_k J_k^T (effective rank, <= C), and the logit variance of each shape at a
fixed energy, test vs SVHN / CIFAR-100 (can the noise flag OOD inputs?).

Usage: LADDER=cifar10 python p1_noise_energy.py
Output: /home/ai4life/trinhpn/uq/colaflow_pilots/results/p1_noise_energy.json
"""
import json
import os
import sys
import time

TAG = os.environ.get("P1_TAG", "ode_dset_ourloss")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cifar_ladder"))
sys.argv = [sys.argv[0], TAG]
import flow_laplace as fl  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from compile_flow import CKPT, N_BLOCKS, FlowNet, load_models  # noqa: E402
from inl_common import get_npy, pick_gpu, readout, val_split  # noqa: E402

N_IMG = int(os.environ.get("P1_N", "200"))
S_LAP = 32
TAU = 1e4
BS = 8
DT = 1.0 / N_BLOCKS


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def analyse(net, vit, post, arr, idx, device, lap_samples):
    rows = []
    for i in range(0, len(idx), BS):
        xb = fl.x0_batch(arr, idx[i:i + BS], device)
        n, P = xb.shape[0], xb.shape[1]
        betas = [torch.zeros(n, P, 768, device=device, requires_grad=True) for _ in range(N_BLOCKS)]
        hs = []

        def one(x, k, beta):
            x, h = fl.step(net, x, k)
            return x + beta, h.detach()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = xb
            for k in range(N_BLOCKS):
                x, h = checkpoint(one, x, k, betas[k], use_reentrant=False)
                hs.append(h.float())
            logits = readout(vit, x)[1].float()
        C = logits.shape[1]
        grads = [torch.autograd.grad(logits[:, c].sum(), betas, retain_graph=c < C - 1) for c in range(C)]
        D = P * 768
        with torch.no_grad():
            out = {k: np.zeros((n, N_BLOCKS)) for k in ("fro2", "smax2", "pr", "eta_iso", "eta_chan", "eta_lap",
                                                       "var_iso", "var_chan", "var_lap")}
            dW, db = lap_samples
            for k in range(N_BLOCKS):
                J = torch.stack([grads[c][k].float().reshape(n, D) for c in range(C)], 1)          # (n, C, D)
                K = J @ J.transpose(1, 2)                                                           # (n, C, C)
                ev = torch.linalg.eigvalsh(K.double()).clamp_min(0)
                fro2, smax2 = ev.sum(1), ev[:, -1]
                pr = fro2 ** 2 / (ev ** 2).sum(1)
                sd2 = (DT * net.v_sigma[k].float()) ** 2                                            # (768,)
                Jc = J.view(n, C, P, 768)
                var_chan = ((Jc ** 2) * sd2).sum((1, 2, 3)).double()
                e_chan = float(P * sd2.sum())
                # Laplace-induced perturbation of the state at step k: dt * v_sigma_k * (h_k dW^T + db)
                d = DT * net.v_sigma[k].float() * (torch.einsum("npi,sei->snpe", hs[k], dW) + db[:, None, None])
                Jd = torch.einsum("ncpe,snpe->snc", Jc, d)
                var_lap = (Jd ** 2).sum(-1).mean(0).double()                                         # (n,)
                e_lap = (d ** 2).sum((2, 3)).mean(0).double()                                        # (n,)
                vals = {"fro2": fro2, "smax2": smax2, "pr": pr,
                        "eta_iso": fro2 / (D * smax2), "eta_chan": var_chan / (e_chan * smax2),
                        "eta_lap": var_lap / (e_lap * smax2),
                        # logit variance per unit of state energy (energy-matched comparison across images)
                        "var_iso": fro2 / D, "var_chan": var_chan / e_chan, "var_lap": var_lap / e_lap}
                for key, v in vals.items():
                    out[key][:, k] = v.cpu().numpy()
            out["msp_unc"] = (1 - logits.softmax(-1).max(1).values).cpu().double().numpy()
            # coherent Laplace logit variance through all 12 steps (sum over steps of J_k d_k, one sample per draw)
            tot = 0
            for k in range(N_BLOCKS):
                Jc = torch.stack([grads[c][k].float() for c in range(C)], 1)
                d = DT * net.v_sigma[k].float() * (torch.einsum("npi,sei->snpe", hs[k], dW) + db[:, None, None])
                tot = tot + torch.einsum("ncpe,snpe->snc", Jc, d)
            out["lap_coh_trvar"] = (tot - tot.mean(0)).pow(2).sum(-1).mean(0).double().cpu().numpy()
        rows.append(out)
        del grads, hs
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def main():
    device = pick_gpu(int(os.environ.get("P1_MIN_FREE_MB", "10000")))
    vit = load_models(device).eval()
    net = FlowNet().to(device)
    net.load_state_dict(torch.load(f"{CKPT}/{TAG}_flownet.pt", map_location=device))
    net.eval()
    for prm in list(net.parameters()) + list(vit.parameters()):
        prm.requires_grad_(False)
    st = torch.load(f"{CKPT}/{TAG}_kfac_out.pt", map_location=device)
    post = fl.KFACPosterior(st["A"], st["B"])
    gen = torch.Generator(device=device).manual_seed(0)
    lap = post.sample(TAU, S_LAP, gen)

    rng = np.random.default_rng(12)
    sp = val_split()
    sets = {"test": np.sort(rng.choice(sp["test"], N_IMG, replace=False)),
            "svhn": np.sort(rng.choice(len(get_npy("svhn_labels")), N_IMG, replace=False)),
            "cifar100": np.sort(rng.choice(len(get_npy("cifar100_labels")), N_IMG, replace=False))}
    src = {"test": "val", "svhn": "svhn", "cifar100": "cifar100"}
    res = {}
    for name, idx in sets.items():
        t0 = time.time()
        res[name] = analyse(net, vit, post, get_npy(f"{src[name]}_x0"), idx, device, lap)
        log(f"{name}: {len(idx)} images in {time.time() - t0:.0f} s")

    D = 197 * 768
    summ = {"D": D, "C": 10, "bound_C_over_D": 10 / D, "tau": TAU, "n_images": N_IMG, "per_step": {}, "ood": {}}
    t = res["test"]
    for k in range(N_BLOCKS):
        summ["per_step"][k] = {key: float(np.median(t[key][:, k])) for key in
                               ("pr", "eta_iso", "eta_chan", "eta_lap")}
    summ["all_steps_median"] = {key: float(np.median(t[key])) for key in ("pr", "eta_iso", "eta_chan", "eta_lap")}
    summ["gain_lap_over_iso_median"] = float(np.median(t["eta_lap"] / t["eta_iso"]))
    summ["gain_chan_over_iso_median"] = float(np.median(t["eta_chan"] / t["eta_iso"]))
    for o in ("svhn", "cifar100"):
        r = {}
        for key in ("var_iso", "var_chan", "var_lap"):   # summed over steps: noise injected at every step
            s_id, s_o = t[key].sum(1), res[o][key].sum(1)
            r[key] = float(roc_auc_score(np.r_[np.zeros(len(s_id)), np.ones(len(s_o))], np.r_[s_id, s_o]))
            r[key + "_ratio_median_ood_over_id"] = float(np.median(s_o) / np.median(s_id))
        for key in ("lap_coh_trvar", "msp_unc"):
            s_id, s_o = t[key], res[o][key]
            r[key] = float(roc_auc_score(np.r_[np.zeros(len(s_id)), np.ones(len(s_o))], np.r_[s_id, s_o]))
        summ["ood"][o] = r
    os.makedirs(f"{HERE}/results", exist_ok=True)
    with open(f"{HERE}/results/p1_noise_energy.json", "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "per_step"}, indent=1))
    for k, v in summ["per_step"].items():
        print(f"step {k:2d}: PR {v['pr']:.2f}  eta iso {v['eta_iso']:.2e}  chan {v['eta_chan']:.2e}  lap {v['eta_lap']:.2e}")
    log("P1_DONE")


if __name__ == "__main__":
    main()
