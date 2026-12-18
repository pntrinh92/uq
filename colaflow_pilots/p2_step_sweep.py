"""Pilot P2 (2026-12-04): coherent vs incoherent linearized Laplace as the number of Euler steps grows.

Flow: CIFAR-10 all-12 compile ode_dset_ourloss (FlowNet, 6 DiT blocks). Posterior: the cached KFAC-reduce Laplace of
the shared output layer `out` (fit on the 12-step rollout, kept fixed here). For N in {12, 24, 48} Euler steps
(t_j = j / N, dt = 1 / N, the FlowNet picks its block statistics from t as in compile_flow.euler_rollout):
  coherent   Cov z = J S J^T with J = sum_j J_j  (one parameter perturbation shared by every step)
  incoherent Cov z = sum_j J_j S J_j^T          (a fresh perturbation at every step, as per-step noise models)
Prediction: J_j = O(1/N), so incoherent shrinks like 1/N at fixed prior precision tau, coherent converges.

One pass per N computes, for every image and every tau in TAUS, the C x C logit covariance of both versions, using
pair products accumulated in the eigenbasis of the KFAC factors (S is diagonal there) and one matmul at the end.
Sets: 500 calB (tuning), 1000 test, 500 SVHN, 500 CIFAR-100, CIFAR-C 50 per corruption x severity cell.

Usage: LADDER=cifar10 python p2_step_sweep.py <n_steps>
Output: arrays /ephemeral/trinhpn_uq/cifar10/colaflow_pilots/p2_N<n>.npz (analysis: p2_analyze.py).
"""
import os
import sys
import time

N_STEPS = int(sys.argv[1])
TAG = os.environ.get("P2_TAG", "ode_dset_ourloss")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cifar_ladder"))
sys.argv = [sys.argv[0], TAG]          # flow_laplace reads its tag from argv at import
import flow_laplace as fl  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from compile_flow import CKPT, FlowNet, load_models, timestep_embedding  # noqa: E402
from inl_common import FEAT, get_npy, pick_gpu, readout, val_split  # noqa: E402

TAUS = 10.0 ** np.arange(1.5, 6.51, 0.5)
OUT_DIR = f"{FEAT}/../colaflow_pilots"
SMOKE = os.environ.get("P2_SMOKE") == "1"
BS = max(2, 192 // N_STEPS) if not SMOKE else 2
SHIFT_PER_CELL = int(os.environ.get("P2_SHIFT_PER_CELL", "50"))   # CIFAR-C: 75 cells (15 corruptions x 5 severities)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] N={N_STEPS} {msg}", flush=True)


def step_n(net, x, j, beta):
    """Euler step j of N (same arithmetic as compile_flow.euler_rollout); beta is added to the output of `out`."""
    dt = 1.0 / N_STEPS
    t = torch.full((x.shape[0],), j * dt, device=x.device)
    c = net.t_mlp(timestep_embedding(t))
    kb = net.block_index(t)
    hx = x
    for blk in net.blocks:
        hx = blk(hx, c, kb)
    sh, sc = net.ada(F.silu(c))[:, None].chunk(2, dim=-1)
    h = net.norm(hx) * (1 + sc) + sh
    o = net.out(h) + beta
    return x + dt * (net.v_sigma[kb][:, None] * o + net.v_mu[kb][:, None]), h.detach()


def glm_covs(net, vit, post, arr, idx, device, Dmat):
    """Logits f (n, C) and logit covariances (n, n_tau, C, C) of the coherent and incoherent versions."""
    f_all, cc_all, ci_all = [], [], []
    for i in range(0, len(idx), BS):
        xb = fl.x0_batch(arr, idx[i:i + BS], device)
        n, P = xb.shape[0], xb.shape[1]
        betas = [torch.zeros(n, P, 768, device=device, requires_grad=True) for _ in range(N_STEPS)]
        hs = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = xb
            for j in range(N_STEPS):
                x, h = checkpoint(step_n, net, x, j, betas[j], use_reentrant=False)
                hs.append(h)
            logits = readout(vit, x)[1].float()
        C = logits.shape[1]
        ic, ie = torch.triu_indices(C, C, device=device)
        grads = [torch.autograd.grad(logits[:, c].sum(), betas, retain_graph=c < C - 1) for c in range(C)]
        with torch.no_grad():
            ones = torch.ones(n, P, 1, device=device)
            M = 768 * 769
            Gsum = torch.zeros(n, C, M, device=device)
            Pinc = torch.zeros(n, len(ic), M, device=device)
            for j in range(N_STEPS):
                aR = torch.cat([hs[j].float(), ones], -1) @ post.Ua                                  # (n, P, 769)
                Gj = torch.stack([torch.bmm((grads[c][j].float() @ post.Ub).transpose(1, 2), aR).reshape(n, M)
                                  for c in range(C)], 1)                                             # (n, C, M)
                Gsum += Gj
                Pinc.addcmul_(Gj[:, ic], Gj[:, ie])
                del Gj
            Pcoh = Gsum[:, ic] * Gsum[:, ie]
            vc = Pcoh @ Dmat.T            # (n, pairs, n_tau)
            vi = Pinc @ Dmat.T
            del Pcoh, Pinc, Gsum

            def full(v):
                out = torch.zeros(n, Dmat.shape[0], C, C, device=device)
                out[:, :, ic, ie] = v.transpose(1, 2)
                out[:, :, ie, ic] = v.transpose(1, 2)
                return out.double().cpu()
            cc_all.append(full(vc))
            ci_all.append(full(vi))
            f_all.append(logits.detach().double().cpu())
        del grads, hs
    return torch.cat(f_all).numpy(), torch.cat(cc_all).numpy(), torch.cat(ci_all).numpy()


def main():
    device = pick_gpu(int(os.environ.get("P2_MIN_FREE_MB", "12000")))
    vit = load_models(device).eval()
    net = FlowNet().to(device)
    net.load_state_dict(torch.load(f"{CKPT}/{TAG}_flownet.pt", map_location=device))
    net.eval()
    for prm in list(net.parameters()) + list(vit.parameters()):
        prm.requires_grad_(False)
    st = torch.load(f"{CKPT}/{TAG}_kfac_out.pt", map_location=device)
    post = fl.KFACPosterior(st["A"], st["B"])
    Dmat = torch.stack([(fl.N_TRAIN * post.lb[:, None] * post.la[None, :] + t).reciprocal().reshape(-1)
                        for t in TAUS]).float()                                                       # (n_tau, M)

    sp = val_split()
    rng = np.random.default_rng(11)
    n_cells = len(get_npy("shift_labels")) // 400
    sets = {"tune": np.sort(rng.choice(sp["calB"], 500, replace=False)),
            "test": np.sort(rng.choice(sp["test"], 1000, replace=False)),
            "svhn": np.sort(rng.choice(len(get_npy("svhn_labels")), 500, replace=False)),
            "cifar100": np.sort(rng.choice(len(get_npy("cifar100_labels")), 500, replace=False)),
            "shift": np.array([c * 400 + j for c in range(n_cells) for j in range(SHIFT_PER_CELL)])}
    if SMOKE:
        sets = {k: v[:4] for k, v in sets.items()}
    src = {"tune": "val", "test": "val", "svhn": "svhn", "cifar100": "cifar100", "shift": "shift"}
    os.makedirs(OUT_DIR, exist_ok=True)
    res = {"taus": TAUS, "n_steps": N_STEPS}
    t0 = time.time()
    for name, idx in sets.items():
        f, cc, ci = glm_covs(net, vit, post, get_npy(f"{src[name]}_x0"), idx, device, Dmat)
        y = np.asarray(get_npy(f"{src[name]}_labels", mmap=False)[idx]).astype(np.int64)
        res.update({f"{name}_idx": idx, f"{name}_y": y, f"{name}_f": f, f"{name}_cc": cc, f"{name}_ci": ci})
        if name in ("tune", "test"):
            cached = fl.take(f"{TAG}_val_logits", idx)
            res[f"{name}_agree12"] = float((f.argmax(1) == cached.argmax(1)).mean())
        log(f"{name}: {len(idx)} images, acc {(f.argmax(1) == y).mean():.4f}, "
            f"mean tr cov at tau 1e4: coh {np.trace(cc[:, 5], axis1=1, axis2=2).mean():.4g} "
            f"inc {np.trace(ci[:, 5], axis1=1, axis2=2).mean():.4g}, {time.time() - t0:.0f} s so far")
        np.savez(f"{OUT_DIR}/p2_N{N_STEPS}{'_smoke' if SMOKE else ''}.npz", **res)   # after every set
    log("P2_DONE")


if __name__ == "__main__":
    main()
