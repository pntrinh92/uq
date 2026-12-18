"""Endpoint-only compile ablation (2026-12-05): does a flow matched only at its two ends (s_0 given, s_12 and the logits
matched) keep the accuracy, and does it take its own path / behave more like an ODE than the flow matched at every block?

Flows (CIFAR-10, all 12 blocks, DIRECTOR recipe, 100 epochs, best held-out checkpoint):
  ode_dset_ourloss  every block: flow matching + 12 rollout states + logit KL   (/ephemeral/.../cifar10/ckpt)
  ode_dset_end      endpoints only: final state + logit KL, no flow matching     (DIR_CKPT_DIR=/data/trinhpn/uq_ckpt/cifar10)
  ode_dset_fmend    flow matching + final state + logit KL (no intermediate rollout states)
On the 10k official test images:
  - accuracy, NLL, ECE, top-1 agreement with the teacher at N = 3, 6, 12, 24, 48, 96 Euler steps (as acc_step_sweep.py);
  - at N = 12: per-block relative state error ||x_k - s_k|| / ||s_k|| between the rollout and the teacher's block outputs,
    and the same after per-channel normalization (the training metric).

Usage: LADDER=cifar10 python endpoint_eval.py [tag ...]  ->  results/endpoint_ablation.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cifar_ladder"))
TAGS = sys.argv[1:] or ["ode_dset_ourloss", "ode_dset_end", "ode_dset_fmend"]
sys.argv = [sys.argv[0], "ode_dset_ourloss"]
import flow_laplace as fl  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from compile_flow import CKPT, N_BLOCKS, FlowNet, euler_rollout, load_models, teacher_states, velocity_stats  # noqa: E402
from inl_common import get_npy, pick_gpu, readout, val_split  # noqa: E402

STEPS = [3, 6, 12, 24, 48, 96]
ALT = "/data/trinhpn/uq_ckpt/cifar10"


def ckpt_of(tag):
    for d in (CKPT, ALT):
        if os.path.exists(f"{d}/{tag}_flownet.pt"):
            return f"{d}/{tag}_flownet.pt"
    return None


@torch.no_grad()
def main():
    device = pick_gpu(6000)
    vit = load_models(device).eval()
    idx = np.sort(val_split()["test"])
    y = np.asarray(get_npy("val_labels", mmap=False)[idx]).astype(np.int64)
    x0 = get_npy("val_x0")
    lg_t = fl.take("val_logits", idx).astype(np.float64)
    p_t = fl.softmax_np(lg_t)
    _, _, state_sigma = velocity_stats(vit, get_npy("train_x0"), device)
    out = {"teacher": {"acc": float((p_t.argmax(1) == y).mean()), "nll": fl.nll(p_t, y), "ece": fl.ece(p_t, y)}}
    print("teacher", out["teacher"], flush=True)
    for tag in TAGS:
        ck = ckpt_of(tag)
        if ck is None:
            print(f"{tag}: no checkpoint, skipped", flush=True)
            continue
        net = FlowNet().to(device)
        net.load_state_dict(torch.load(ck, map_location=device))
        net.eval()
        r = out[tag] = {"ckpt": ck, "steps": {}}
        for n in STEPS:
            lg = []
            rel = torch.zeros(N_BLOCKS, dtype=torch.float64)
            nrm = torch.zeros(N_BLOCKS, dtype=torch.float64)
            for i in range(0, len(idx), 250):
                xb = fl.x0_batch(x0, idx[i:i + 250], device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    xr, states = euler_rollout(net, xb, n, keep_states=(n == N_BLOCKS))
                    lg.append(readout(vit, xr)[1].float().cpu())
                    if n == N_BLOCKS:
                        s = teacher_states(vit, xb)
                        for k in range(N_BLOCKS):
                            a, b = states[k].float(), s[k + 1].float()
                            rel[k] += ((a - b).norm(dim=(1, 2)) / b.norm(dim=(1, 2))).sum().double().cpu()
                            nrm[k] += (((a - b) / state_sigma[k]) ** 2).mean(dim=(1, 2)).sum().double().cpu()
            p = fl.softmax_np(torch.cat(lg).double().numpy())
            r["steps"][n] = {"acc": float((p.argmax(1) == y).mean()), "agree": float((p.argmax(1) == p_t.argmax(1)).mean()),
                             "nll": fl.nll(p, y), "ece": fl.ece(p, y)}
            if n == N_BLOCKS:
                r["state_rel_err"] = (rel / len(idx)).tolist()
                r["state_norm_mse"] = (nrm / len(idx)).tolist()
            print(tag, n, r["steps"][n], flush=True)
        print(tag, "per-block rel. state error at 12 steps:", " ".join(f"{v:.3f}" for v in r["state_rel_err"]), flush=True)
    os.makedirs(f"{HERE}/results", exist_ok=True)
    prev = f"{HERE}/results/endpoint_ablation.json"
    old = json.load(open(prev)) if os.path.exists(prev) else {}
    old.update(out)
    json.dump(old, open(prev, "w"), indent=1)
    print("ENDPOINT_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
