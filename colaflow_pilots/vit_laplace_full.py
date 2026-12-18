"""Ablation for the sidecar (2026-12-04): is the compiled flow needed, or is a Laplace on the original ViT as good?

Baseline: KFAC Laplace on the MLP output layer (fc2, 3072 -> 768) of EVERY one of the 12 blocks of the pretrained
CIFAR-10 ViT-B/16 (the teacher), the standard multi-layer KFAC Laplace (Ritter et al. 2018): an independent posterior
per block (12 x 2.36M parameters), GGN of the label cross-entropy (exact for C = 10), KFAC-reduce over tokens, one
prior precision tau shared by all blocks, linearized predictive Cov = sum_k J_k S_k J_k^T. Same sets, taus tuned on
calB in sidecar_full_analyze.py. The sidecar instead has ONE shared layer (0.59M) whose posterior covers all depth.

Usage: LADDER=cifar10 python vit_laplace_full.py  ->  /ephemeral/trinhpn_uq/cifar10/colaflow_pilots/vit_kfac_fc2.npz
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cifar_ladder"))
sys.argv = [sys.argv[0], "ode_dset_ourloss"]
import flow_laplace as fl  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from compile_flow import load_models  # noqa: E402
from inl_common import FEAT, get_npy, pick_gpu, readout, val_split  # noqa: E402

N_FIT = int(os.environ.get("VL_N_FIT", "5000"))
PER_CELL = int(os.environ.get("SC_PER_CELL", "200"))
TAUS = 10.0 ** np.arange(2, 7.01, 0.5)
BS_FIT, BS = 32, 8
CHECK = os.environ.get("VL_CHECK") == "1"   # compare the split-K covariance with the direct bmm on one batch, exit
OUT = f"{FEAT}/../colaflow_pilots/vit_kfac_fc2.npz"
# VL_PER_BLOCK=1: keep each block's covariance (float16, taus 10^1.5..10^4.5; calB, test, shift only) to compare with a
# Laplace on a single block (parameter-matched to the sidecar's one shared layer) -> vit_kfac_fc2_blocks.npz
PER_BLOCK = os.environ.get("VL_PER_BLOCK") == "1"
if PER_BLOCK:
    TAUS = 10.0 ** np.arange(1.5, 4.51, 0.5)
    OUT = OUT.replace(".npz", "_blocks.npz")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Hooks:
    """Adds beta[k] to the output of block k's fc2 and records its input."""

    def __init__(self, vit):
        self.betas, self.inputs, self.hs = None, [None] * 12, []
        for k, blk in enumerate(vit.blocks):
            self.hs.append(blk.mlp.fc2.register_forward_hook(self.make(k)))

    def make(self, k):
        def hook(mod, inp, out):
            self.inputs[k] = inp[0].detach()
            return out + self.betas[k] if self.betas is not None else out
        return hook


def forward(vit, x):
    for blk in vit.blocks:
        x = blk(x)
    return readout(vit, x)[1].float()


def main():
    torch.backends.cuda.matmul.allow_tf32 = True     # the (n, 10, 2.36M) covariance products; TF32 error << tau effect
    device = pick_gpu(10000)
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
        eye = torch.eye(10, device=device)
        for c in range(10):
            l = p[:, c:c + 1].sqrt() * (eye[c] - p)
            gs = torch.autograd.grad((logits * l).sum(), hooks.betas, retain_graph=c < 9)
            for k in range(12):
                g = gs[k][:, 0].double()
                B[k] += g.T @ g
    hooks.betas = None
    posts = [fl.KFACPosterior(A[k] / N_FIT, B[k] / N_FIT) for k in range(12)]
    del A, B
    log(f"KFAC of 12 x fc2 fit on {N_FIT} train images in {time.time() - t0:.0f} s")

    sp = val_split()
    n_cells = len(get_npy("shift_labels")) // 400

    def ood_idx(name):
        m = len(get_npy(f"{name}_labels"))
        return np.sort(np.random.default_rng(4).choice(m, 2000, replace=False)) if m > 2000 else np.arange(m)
    sets = {"calB": np.sort(sp["calB"]), "test": np.sort(sp["test"]),
            "shift": np.array([c * 400 + j for c in range(n_cells) for j in range(PER_CELL)]),
            **{o: ood_idx(o) for o in ("svhn", "cifar100", "lsun", "dtd", "noise")}}
    src = {"calB": "val", "test": "val", "shift": "shift", **{o: o for o in ("svhn", "cifar100", "lsun", "dtd", "noise")}}
    Ds = [[post.D(t) if hasattr(post, "D") else (fl.N_TRAIN * post.lb[:, None] * post.la[None, :] + t).reciprocal()
           for t in TAUS] for post in posts]
    out = {"taus": TAUS}
    if PER_BLOCK:
        sets = {k: v for k, v in sets.items() if k in ("calB", "test", "shift")}
    for name, ix in sets.items():
        arr = get_npy(f"{src[name]}_x0")
        f_all, cov_all = [], []
        t1 = time.time()
        for i in range(0, len(ix), BS):
            if i and (i // BS) % 25 == 0:
                log(f"  {name}: {i}/{len(ix)} images, {(time.time() - t1) / i:.3f} s/image")
            xb = fl.x0_batch(arr, ix[i:i + BS], device)
            n = len(xb)
            hooks.betas = [torch.zeros(n, 197, 768, device=device, requires_grad=True) for _ in range(12)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = forward(vit, xb)
            grads = [torch.autograd.grad(logits[:, c].sum(), hooks.betas, retain_graph=c < 9) for c in range(10)]
            with torch.no_grad():
                cov = torch.zeros(n, len(TAUS), 10, 10, device=device)
                covb = torch.zeros(n, 12, len(TAUS), 10, 10, device=device) if PER_BLOCK else None
                cov_ref = torch.zeros_like(cov) if CHECK else None
                ones = torch.ones(n, 197, 1, device=device)
                for k in range(12):
                    aR = torch.cat([hooks.inputs[k].float(), ones], -1) @ posts[k].Ua               # (n, 197, 3073)
                    if CHECK:
                        G0 = torch.stack([torch.bmm((grads[c][k].float() @ posts[k].Ub).transpose(1, 2), aR)
                                          for c in range(10)], 1).reshape(n, 10, -1)                  # (n, 10, M)
                        for j in range(len(TAUS)):
                            cov_ref[:, j] += torch.bmm(G0 * Ds[k][j].reshape(-1), G0.transpose(1, 2))
                        del G0
                    # split-K layout (n, b, c, a): one small (10 x 3073) @ (3073 x 10) product per (image, b); the
                    # (10 x 2.36M) @ (2.36M x 10) bmm left the GPU idle (1.2 s/image)
                    gb = torch.stack([grads[c][k].float() @ posts[k].Ub for c in range(10)], 1)        # (n, 10, 197, 768)
                    gb = gb.permute(0, 3, 1, 2).reshape(n, 768 * 10, 197)
                    G = torch.bmm(gb, aR).reshape(n * 768, 10, 3073)                                   # (n*768, c, a)
                    del gb
                    for j in range(len(TAUS)):
                        W = (G.view(n, 768, 10, 3073) * Ds[k][j].view(1, 768, 1, 3073)).view(n * 768, 10, 3073)
                        gk = torch.bmm(W, G.transpose(1, 2)).view(n, 768, 10, 10).sum(1)
                        cov[:, j] += gk
                        if PER_BLOCK:
                            covb[:, k, j] = gk
                        del W
                    del G, aR
            if CHECK:
                rel = ((cov - cov_ref).abs().amax() / cov_ref.abs().amax()).item()
                log(f"check split-K vs direct: max rel diff {rel:.2e}, {time.time() - t1:.1f} s for {n} images (both)")
                return
            f_all.append(logits.detach().cpu().numpy())
            cov_all.append(covb.half().cpu().numpy() if PER_BLOCK else cov.cpu().numpy())
            del grads
        hooks.betas = None
        out.update({f"{name}_idx": ix, f"{name}_f": np.concatenate(f_all), f"{name}_cov": np.concatenate(cov_all)})
        np.savez(OUT, **out)
        log(f"{name}: {len(ix)} images, {time.time() - t0:.0f} s so far")
    log("VIT_KFAC_DONE")


if __name__ == "__main__":
    main()
