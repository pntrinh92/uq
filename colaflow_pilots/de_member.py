"""Deep-ensemble member (2026-12-04): fine-tune ViT-B/16 on CIFAR exactly as cifar_prepare.finetune (3 epochs, AdamW
5e-5, wd 0.05, batch 64, cosine, the same 45k split and augmentation) with a different seed (head init, data order,
augmentation), then save only its logits on every cached set (val = 5k held out + 10k test, shift = CIFAR-C 75 cells
x 400, OOD sets) in the cached image order. The cached teacher (finetuned.pt) is member 0. No checkpoint is kept.

Usage: LADDER=cifar10 python de_member.py <seed>   ->  /ephemeral/trinhpn_uq/<ladder>/de/s<seed>_<set>_logits.npy
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cifar_ladder"))
import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import cifar_prepare as cp  # noqa: E402

SEED = int(sys.argv[1])
OUT = f"{cp.FEAT}/../de"
OODS = ["svhn", "cifar100" if cp.LADDER == "cifar10" else "cifar10", "lsun", "dtd", "noise"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] de {cp.LADDER} s{SEED} {msg}", flush=True)


@torch.no_grad()
def logits_of(model, x, device, bs=256):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(cp.to_input(x[i:i + bs], device)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def main(epochs=3, batch=64, lr=5e-5, wd=0.05):
    os.makedirs(OUT, exist_ok=True)
    device = cp.pick_gpu(min_free_mb=6000)   # uses ~4 GB
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    (xtr, ytr), (xval, yval), (xt, yt) = cp.splits()
    model = timm.create_model(cp.FM_NAME, pretrained=True, num_classes=cp.NUM_CLASSES).to(device)
    model.set_grad_checkpointing(True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * (len(xtr) // batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    ytr_t = torch.from_numpy(ytr).to(device)
    t0, step = time.time(), 0
    for ep in range(epochs):
        model.train()
        perm = np.random.default_rng(1000 * SEED + ep).permutation(len(xtr))
        for i in range(0, len(perm) - batch + 1, batch):
            idx = perm[i:i + batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(cp.to_input(xtr[idx], device, augment=True)), ytr_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 500 == 0:
                log(f"ep {ep} step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s")
        log(f"epoch {ep}: held-out acc {cp.evaluate(model, xval[:5000], yval[:5000], device):.4f} {time.time() - t0:.0f}s")
    lv = logits_of(model, xval, device)
    np.save(f"{OUT}/s{SEED}_val_logits.npy", lv)
    log(f"val: acc held-out {(lv[:5000].argmax(1) == yval[:5000]).mean():.4f} test {(lv[5000:].argmax(1) == yval[5000:]).mean():.4f}")
    xs, ys, _, _ = cp.cifar_c(yt)
    ls = logits_of(model, xs, device)
    np.save(f"{OUT}/s{SEED}_shift_logits.npy", ls)
    log(f"shift: acc {(ls.argmax(1) == ys).mean():.4f}")
    for o in OODS:
        np.save(f"{OUT}/s{SEED}_{o}_logits.npy", logits_of(model, cp.ood(o), device))
    log(f"DE_MEMBER_DONE in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
