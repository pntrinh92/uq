"""Premise check for a denoising compile (2026-12-11): is the compiled flow more sensitive than the teacher to isotropic
noise in the patch-embedding state s_0 (per-channel normalized units), as it is to CIFAR-C pixel noise?

For each sigma: x0 + sigma * state_sigma_0 * xi (xi ~ N(0, I), state_sigma_0 = per-channel std of s_0 over tokens and
images), accuracy and agreement with the clean prediction, teacher (12 ViT blocks) vs flow (12 Euler steps).

Usage: LADDER=cifar10 python hidden_noise_check.py <flownet ckpt> [n_images]
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder"))
os.environ.setdefault("COMPILE_FROM", "0")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from compile_flow import euler_rollout, load_models, load_net  # noqa: E402
from inl_common import get_npy, pick_gpu, readout, val_split  # noqa: E402

SIGMAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]


def main(ckpt, n):
    device = pick_gpu(4000)
    vit = load_models(device).eval()
    net = load_net(ckpt, device).eval().requires_grad_(False)
    ix = np.sort(val_split()["test"][:n])
    x0 = torch.from_numpy(np.asarray(get_npy("val_x0")[ix], dtype=np.float32))
    y = torch.from_numpy(np.asarray(get_npy("val_labels", mmap=False)[ix]))
    sd = x0.float().reshape(-1, x0.shape[-1]).std(0)            # per-channel std of s_0
    g = torch.Generator().manual_seed(0)
    xi = torch.randn(x0.shape, generator=g)
    print(f"{ckpt}: {n} test images, s_0 channel std median {sd.median():.3f}, max {sd.max():.3f}", flush=True)
    clean = {}
    for sig in SIGMAS:
        out = {"vit": [], "flow": []}
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, n, 128):
                xb = (x0[i:i + 128] + sig * sd * xi[i:i + 128]).to(device)
                h = xb
                for blk in vit.blocks:
                    h = blk(h)
                out["vit"].append(readout(vit, h)[1].float().argmax(1).cpu())
                out["flow"].append(readout(vit, euler_rollout(net, xb, 12)[0])[1].float().argmax(1).cpu())
        row = []
        for m in ("vit", "flow"):
            pred = torch.cat(out[m])
            if sig == 0:
                clean[m] = pred
            row.append(f"{m}: acc {100 * (pred == y).float().mean():.2f} agree-with-clean {100 * (pred == clean[m]).float().mean():.2f}")
        print(f"sigma {sig:4.2f}: " + " | ".join(row) + f"  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
