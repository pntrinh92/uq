"""Test-set evaluation of the straight-flow compiles (2026-12-06; see cifar_ladder/run_straight.sh).

For the ViT and each flow tag, on the 10k official test images: accuracy, NLL, ECE and top-1 agreement with the ViT
at N = 1, 2, 3, 4, 6, 12 Euler steps (env STRAIGHT_STEPS). FLOPs relative to the ViT's 12 blocks are about N * 6 / 12
(one Euler step = the 6 DiT blocks of FlowNet; adaLN modulation is per image, not per token).
The ViT's logits are recomputed in the same bf16 pass as the flows (as compile_flow.fidelity does).

LFT variants (2026-12-07): STRAIGHT_INTEGRATOR=midpoint (2 field evaluations per step), COMPILE_DEPTH=<field depth>,
STRAIGHT_OUT=<name> (default straight); FLOPs ratio = N * evals per step * depth / 12.

Usage: LADDER=cifar10|cifar100 python straight_eval.py <tag> ...  ->  results/<STRAIGHT_OUT>_<ladder>.json
Checkpoints: /data/trinhpn/uq_ckpt/<ladder>/<tag>_flownet.pt, else <WORK>/<ladder>/ckpt/<tag>_flownet.pt.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from compile_flow import (CKPT, DEPTH, euler_rollout, load_models, midpoint_rollout, net_from_state,  # noqa: E402
                          teacher_states)
from inl_common import LADDER, get_npy, pick_gpu, readout, val_split  # noqa: E402

TAGS = sys.argv[1:]
STEPS = [int(s) for s in os.environ.get("STRAIGHT_STEPS", "1,2,3,4,6,12").split(",")]
ALT = f"/data/trinhpn/uq_ckpt/{LADDER}"
BS = 250
MIDPOINT = os.environ.get("STRAIGHT_INTEGRATOR", "euler") == "midpoint"
ROLL = midpoint_rollout if MIDPOINT else euler_rollout
OUT = os.environ.get("STRAIGHT_OUT", "straight")


def ckpt_of(tag):
    for d in (ALT, CKPT):
        if os.path.exists(f"{d}/{tag}_flownet.pt"):
            return f"{d}/{tag}_flownet.pt"
    return None


def metrics(lg, y, pred_t=None):
    lp = F.log_softmax(lg.double(), -1)
    p = lp.exp()
    conf, pred = p.max(-1)
    out = {"acc": (pred == y).double().mean().item(), "nll": -lp[torch.arange(len(y)), y].mean().item()}
    edges = torch.linspace(0, 1, 16, dtype=torch.float64)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.double().mean().item() * abs((pred[m] == y[m]).double().mean().item() - conf[m].mean().item())
    out["ece"] = ece
    if pred_t is not None:
        out["agree"] = (pred == pred_t).double().mean().item()
    return out


@torch.no_grad()
def main():
    device = pick_gpu(6000)
    vit = load_models(device).eval()
    idx = np.sort(val_split()["test"])
    y = torch.from_numpy(np.asarray(get_npy("val_labels", mmap=False)[idx]).astype(np.int64))
    x0 = get_npy("val_x0")
    nets = {}
    for tag in TAGS:
        ck = ckpt_of(tag)
        if ck is None:
            print(f"{tag}: no checkpoint, skipped", flush=True)
            continue
        sd = torch.load(ck, map_location=device)
        # time-routed experts (2026-12-10): one expert block per Euler step, run with COMPILE_DEPTH=1 for the FLOPs ratio
        net = net_from_state(sd).to(device)
        net.load_state_dict(sd)
        nets[tag] = (net.eval(), ck)
    lg_t, lg = [], {(t, n): [] for t in nets for n in STEPS}
    for i in range(0, len(idx), BS):
        xb = torch.from_numpy(np.asarray(x0[idx[i:i + BS]], dtype=np.float32)).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg_t.append(readout(vit, teacher_states(vit, xb)[-1])[1].float().cpu())
            for tag, (net, _) in nets.items():
                for n in STEPS:
                    lg[(tag, n)].append(readout(vit, ROLL(net, xb, n)[0])[1].float().cpu())
    lg_t = torch.cat(lg_t)
    pred_t = lg_t.argmax(-1)
    out = {"ladder": LADDER, "n_test": len(idx), "steps": STEPS, "integrator": "midpoint" if MIDPOINT else "euler",
           "depth": DEPTH, "teacher": metrics(lg_t, y)}
    print("teacher", out["teacher"], flush=True)
    for tag, (_, ck) in nets.items():
        out[tag] = {"ckpt": ck, "steps": {}}
        for n in STEPS:
            r = out[tag]["steps"][n] = metrics(torch.cat(lg[(tag, n)]), y, pred_t) | {"flops_vs_vit": n * (2 if MIDPOINT else 1) * DEPTH / 12}
            print(f"{tag} N={n}: acc {r['acc'] * 100:.2f} agree {r['agree'] * 100:.2f} nll {r['nll']:.4f} "
                  f"ece {r['ece'] * 100:.2f} flops x{r['flops_vs_vit']:.1f}", flush=True)
    os.makedirs(f"{HERE}/results", exist_ok=True)
    path = f"{HERE}/results/{OUT}_{LADDER}.json"
    json.dump(out, open(path, "w"), indent=1)
    print("STRAIGHT_EVAL_DONE", path, flush=True)


if __name__ == "__main__":
    main()
