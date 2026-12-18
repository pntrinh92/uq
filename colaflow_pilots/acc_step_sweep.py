"""Accuracy (not only agreement with the teacher) of the compiled CIFAR-10 flows vs the number of Euler steps.

The earlier sweep (compile_flow.py sweep -> compile_step_sweep_<tag>.json) recorded agreement, KL and the final-state
error only. Here: the 10k official test images, deterministic Euler rollout from the cached patch embedding with N
steps (t_j = j / N, same arithmetic as compile_flow.euler_rollout), then the frozen final norm + head; accuracy, NLL,
ECE and top-1 agreement with the teacher's cached logits. Tags: ode_dset_ourloss (ours), ode_dset_dirloss (DIRECTOR's
loss in the same flow).

Usage: LADDER=cifar10 python acc_step_sweep.py  ->  results/acc_step_sweep.json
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

from compile_flow import CKPT, FlowNet, euler_rollout, load_models  # noqa: E402
from inl_common import get_npy, pick_gpu, readout, val_split  # noqa: E402

STEPS = [3, 6, 12, 24, 48, 96]
TAGS = ["ode_dset_ourloss", "ode_dset_dirloss"]


@torch.no_grad()
def main():
    device = pick_gpu(6000)
    vit = load_models(device).eval()
    idx = np.sort(val_split()["test"])
    y = np.asarray(get_npy("val_labels", mmap=False)[idx]).astype(np.int64)
    x0 = get_npy("val_x0")
    lg_t = fl.take("val_logits", idx).astype(np.float64)
    p_t = fl.softmax_np(lg_t)
    out = {"teacher": {"acc": float((p_t.argmax(1) == y).mean()), "nll": fl.nll(p_t, y), "ece": fl.ece(p_t, y)}}
    print("teacher", out["teacher"], flush=True)
    for tag in TAGS:
        net = FlowNet().to(device)
        net.load_state_dict(torch.load(f"{CKPT}/{tag}_flownet.pt", map_location=device))
        net.eval()
        out[tag] = {}
        for n in STEPS:
            lg = []
            for i in range(0, len(idx), 250):
                xb = fl.x0_batch(x0, idx[i:i + 250], device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    xr, _ = euler_rollout(net, xb, n)
                    lg.append(readout(vit, xr)[1].float().cpu())
            p = fl.softmax_np(torch.cat(lg).double().numpy())
            out[tag][n] = {"acc": float((p.argmax(1) == y).mean()), "agree": float((p.argmax(1) == p_t.argmax(1)).mean()),
                           "nll": fl.nll(p, y), "ece": fl.ece(p, y)}
            print(tag, n, out[tag][n], flush=True)
    os.makedirs(f"{HERE}/results", exist_ok=True)
    with open(f"{HERE}/results/acc_step_sweep.json", "w") as f:
        json.dump(out, f, indent=1)
    print("ACC_SWEEP_DONE", flush=True)


if __name__ == "__main__":
    main()
