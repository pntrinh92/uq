"""Sidecar, full sets (2026-12-04): linearized Laplace logit covariances of the compiled CIFAR-10 flow (12 Euler steps,
coherent and incoherent, KFAC of the shared output layer) on every evaluation set, for sidecar_full_analyze.py.

Sets: calB (2,500, tuning), test (10k), CIFAR-C (75 corruption x severity cells, SC_PER_CELL each), OOD svhn, cifar100,
lsun, dtd, noise (2,000 each, the same subsets as flow_laplace.py's FL_OOD_N=2000: rng 4).
Taus: 10^3 ... 10^5 in half decades (P2 picked 10^4 on 12 steps).

Usage: LADDER=cifar10 python sidecar_full.py   ->   /ephemeral/trinhpn_uq/cifar10/colaflow_pilots/sidecar_full.npz
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv = [sys.argv[0], "12"]
import p2_step_sweep as p2  # noqa: E402  (12 Euler steps, glm_covs, the flow_laplace helpers)
import numpy as np  # noqa: E402
import torch  # noqa: E402

PER_CELL = int(os.environ.get("SC_PER_CELL", "200"))
TAUS = 10.0 ** np.arange(3, 5.01, 0.5)


def main():
    fl = p2.fl
    device = p2.pick_gpu(12000)
    vit = p2.load_models(device).eval()
    net = p2.FlowNet().to(device)
    net.load_state_dict(torch.load(f"{p2.CKPT}/{p2.TAG}_flownet.pt", map_location=device))
    net.eval()
    for prm in list(net.parameters()) + list(vit.parameters()):
        prm.requires_grad_(False)
    st = torch.load(f"{p2.CKPT}/{p2.TAG}_kfac_out.pt", map_location=device)
    post = fl.KFACPosterior(st["A"], st["B"])
    Dmat = torch.stack([(fl.N_TRAIN * post.lb[:, None] * post.la[None, :] + t).reciprocal().reshape(-1)
                        for t in TAUS]).float()
    sp = p2.val_split()
    n_cells = len(p2.get_npy("shift_labels")) // 400

    def ood_idx(n):
        m = len(p2.get_npy(f"{n}_labels"))
        return np.sort(np.random.default_rng(4).choice(m, 2000, replace=False)) if m > 2000 else np.arange(m)
    sets = {"calB": np.sort(sp["calB"]), "test": np.sort(sp["test"]),
            "shift": np.array([c * 400 + j for c in range(n_cells) for j in range(PER_CELL)]),
            **{o: ood_idx(o) for o in ("svhn", "cifar100", "lsun", "dtd", "noise")}}
    src = {"calB": "val", "test": "val", "shift": "shift", **{o: o for o in ("svhn", "cifar100", "lsun", "dtd", "noise")}}
    out = {"taus": TAUS}
    path = f"{p2.OUT_DIR}/sidecar_full.npz"
    t0 = time.time()
    for name, idx in sets.items():
        f, cc, ci = p2.glm_covs(net, vit, post, p2.get_npy(f"{src[name]}_x0"), idx, device, Dmat)
        out.update({f"{name}_idx": idx, f"{name}_f": f.astype(np.float32), f"{name}_cc": cc.astype(np.float32),
                    f"{name}_ci": ci.astype(np.float32)})
        np.savez(path, **out)
        print(f"[{time.strftime('%H:%M:%S')}] {name}: {len(idx)} images, {time.time() - t0:.0f} s so far", flush=True)
    print("SIDECAR_FULL_DONE", flush=True)


if __name__ == "__main__":
    main()
