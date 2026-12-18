"""Train-vs-test fidelity of a compiled ImageNet flow (2026-12-06): is the field underfitting or not generalizing?

The same `fidelity()` as `compile_flow.py final` (top-1 / top-5 agreement with the FM, KL, final-state error, accuracy;
one Euler step per compiled block), on
  test   the first 10k images of the test split (reproduces compile_final_<tag>.json),
  train  N_PER images drawn at random (seed 0) from each training cache the field was trained on
         (train = the 100k ladder set, train2, train3a/b/c = the rest of ImageNet-1k).
If the field agrees with the FM on train images about as often as on test images, it underfits: capacity or
optimization, not data, limits fidelity. A large train >> test gap would mean it memorizes and more data would help.

Usage: LADDER=imagenet COMPILE_FROM=<K0> python train_test_gap.py <tag> [ckpt]
  -> results/train_test_gap_<tag>.json
"""
import json
import os
import sys

import numpy as np
import torch

from compile_flow import CKPT, K0, FlowNet, fidelity, load_models
from inl_common import get_npy, pick_gpu, val_split

TAG = sys.argv[1]
CK = sys.argv[2] if len(sys.argv) > 2 else f"{CKPT}/{TAG}_flownet.pt"
SETS = ["train", "train2", "train3a", "train3b", "train3c"]
N_PER = int(os.environ.get("GAP_N_PER", "2000"))
N_TEST = int(os.environ.get("GAP_N_TEST", "10000"))
CHUNK = 1000


def score(net, vit, x0_arr, idx, y, device):
    """fidelity() over idx (sorted) in chunks of CHUNK; image-weighted mean of every metric."""
    outs, w = [], []
    for c in range(0, len(idx), CHUNK):
        sl = idx[c:c + CHUNK]
        xb = torch.from_numpy(np.asarray(x0_arr[sl], dtype=np.float32))
        outs.append(fidelity(net, vit, xb, device, labels=torch.from_numpy(y[c:c + CHUNK].astype(np.int64))))
        w.append(len(sl))
    w = np.asarray(w, dtype=np.float64) / sum(w)
    return {k: float(sum(wi * o[k] for wi, o in zip(w, outs))) for k in outs[0]} | {"n": int(len(idx))}


@torch.no_grad()
def main():
    device = pick_gpu(6000)
    vit = load_models(device)
    net = FlowNet().to(device)
    net.load_state_dict(torch.load(CK, map_location=device))   # includes the fixed v_mu / v_sigma buffers
    net.eval()
    out = {"tag": TAG, "ckpt": CK, "K0": K0, "n_per_train_set": N_PER}

    idx = np.sort(val_split()["test"][:N_TEST])
    out["test"] = score(net, vit, get_npy("val_x0"), idx, get_npy("val_labels", mmap=False)[idx], device)
    print("test", out["test"], flush=True)

    rng = np.random.default_rng(0)
    for s in SETS:
        x0 = get_npy(f"{s}_x0")
        idx = np.sort(rng.choice(len(x0), N_PER, replace=False))
        out[s] = score(net, vit, x0, idx, get_npy(f"{s}_labels", mmap=False)[idx], device)
        print(s, out[s], flush=True)
    keys = [k for k in out["test"] if k != "n"]
    out["train_all"] = {k: float(np.mean([out[s][k] for s in SETS])) for k in keys}   # equal N_PER per set
    print("train_all", out["train_all"], flush=True)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"train_test_gap_{TAG}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("GAP_DONE", path, flush=True)


if __name__ == "__main__":
    main()
