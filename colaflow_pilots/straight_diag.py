"""Diagnostic for the straight-flow compile (2026-12-06): flow-matching error as a function of t.

Stage 1 (ode_straight) reached FM loss ~0.01 (normalized) yet its Euler rollouts are at chance. Hypothesis: on the
straight line y_t = (1 - t) s_0 + t s_12 the target s_12 - s_0 can be read off y_t for t > 0 (s_0 and s_12 have very
different channel statistics), so the field learns a decoding shortcut and only t ~ 0 needs the real computation.
Prints, on 500 held-out images: normalized FM error at fixed t, and the relative error of the 1-step endpoint.

Usage: LADDER=cifar10 python straight_diag.py [tag]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from compile_flow import FlowNet, load_models, teacher_states  # noqa: E402
from inl_common import LADDER, get_npy, pick_gpu  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "ode_straight"
CK = f"/data/trinhpn/uq_ckpt/{LADDER}/{TAG}_flownet.pt"
TS = [0.0, 0.01, 0.03, 0.1, 0.25, 0.5, 0.75, 0.95]


@torch.no_grad()
def main():
    device = pick_gpu(4000)
    vit = load_models(device).eval()
    net = FlowNet().to(device)
    net.load_state_dict(torch.load(CK, map_location=device))
    net.eval()
    x0 = torch.from_numpy(np.asarray(get_npy("val_x0")[:500], dtype=np.float32))
    err = {t: [] for t in TS}
    for xb in x0.split(100):
        xb = xb.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = teacher_states(vit, xb)
            s0, s1 = s[0].float(), s[-1].float()
            target = (s1 - s0 - net.v_mu[0]) / net.v_sigma[0]
            for t in TS:
                tt = torch.full((len(xb),), t, device=device)
                pred = net.raw(s0 + t * (s1 - s0), tt).float()
                err[t].append(((pred - target) ** 2).mean(dim=(1, 2)).cpu())
    print(f"{LADDER} {TAG}: normalized FM error (training loss units) at fixed t")
    for t in TS:
        print(f"  t={t:4.2f}  {torch.cat(err[t]).mean().item():.4f}")


if __name__ == "__main__":
    main()
