"""Would DeiT-B/16 be a useful second teacher for CoDeS? (2026-12-12)  Inference only, no training.

DeiT-B (timm deit_base_patch16_224.fb_in1k) has the same architecture as our teacher (vit_base_patch16_224.
orig_in21k_ft_in1k, "ViT" below) but another training recipe (ImageNet-1k only, strong augmentation, label smoothing).
Measured on the images of the 12-12 report:
  1. calibration of both teachers: calB (5k; fits T), the 10k test subset of resolution_eval.py, and ImageNet-C
     (every 5th image of each of the 75 cells: 1 per class, 75k images);
  2. DeiT-B's own interpolated field BEFORE any training: top-1 at 12 / 24 / 36 / 48 Euler steps.
-> results/deit_check.json   Usage: CUDA_VISIBLE_DEVICES=2 python deit_check.py
"""
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder"))
os.environ.update(LADDER="imagenet", COMPILE_FROM="0", COMPILE_EXPERTS="12", COMPILE_EXPERT_INTERP="1", COMPILE_NO_ADA="1")
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402

from bench_eval import Images, OUT, c_index, ece, fit_T  # noqa: E402
from compile_flow import euler_rollout, new_net  # noqa: E402
from inl_common import IMAGENET, embed, get_npy, readout, val_split  # noqa: E402

dev = torch.device("cuda")
NAME = "deit_base_patch16_224.fb_in1k"
t0 = time.time()
say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)  # noqa: E731


def val_items(want):
    rows, base = {}, 0
    for f in sorted(glob.glob(f"{IMAGENET}/validation-*.parquet")):
        t = pq.read_table(f, columns=["image", "label"])
        sel = want[(want >= base) & (want < base + t.num_rows)]
        for i, d, y in zip(sel, t.column("image").take(sel - base).to_pylist(), t.column("label").take(sel - base).to_pylist()):
            rows[int(i)] = (d["bytes"], int(y))
        base += t.num_rows
    assert base == 50_000 and len(rows) == len(want)
    return [rows[int(i)][0] for i in want], np.array([rows[int(i)][1] for i in want])


def dl(ds):
    return torch.utils.data.DataLoader(ds, batch_size=100, num_workers=16, pin_memory=True, prefetch_factor=4)


def score(lg, y, T=1.0):
    lp = torch.log_softmax(torch.as_tensor(lg).double() / T, -1)
    conf, pred = lp.exp().max(1)
    ok = (pred.numpy() == y).astype(float)
    return {"acc": 100 * ok.mean(), "nll": float(-lp[torch.arange(len(y)), torch.as_tensor(y)].mean()),
            "ece": ece(conf.numpy(), ok), "conf_minus_acc": 100 * (float(conf.mean()) - ok.mean())}


sp = val_split()
calB, test = sp["calB"], np.sort(np.random.default_rng(0).choice(sp["test"], 10_000, replace=False))
out = {"name": NAME}
# ---- our ViT, from its cached logits (also checks the subset: the report has 81.72 / 0.693 / 3.79)
L, Y = get_npy("val_logits"), get_npy("val_labels", mmap=False)
v = {s: np.asarray(L[np.sort(ix), 0], dtype=np.float32) for s, ix in (("calB", calB), ("test", test))}
Tv = fit_T(v["calB"], Y[np.sort(calB)])
out["vit"] = {"T": Tv, "test": score(v["test"], Y[test]), "test_ts": score(v["test"], Y[test], Tv)}
say(f"ViT  T {Tv:.3f} {out['vit']}")

m = timm.create_model(NAME, pretrained=True).to(dev).eval()
cfg = m.pretrained_cfg
mean, std = (torch.tensor(cfg[k], device=dev).view(1, 3, 1, 1) for k in ("mean", "std"))
prep = lambda x: ((x.to(dev, non_blocking=True) * 0.5 + 0.5) - mean) / std   # Images yields (x - 0.5) / 0.5  # noqa: E731
say(f"loaded {NAME}: crop_pct {cfg['crop_pct']}, {cfg['interpolation']}, mean {cfg['mean']}")
net = new_net(m, dev).eval()
NS = (12, 24, 36, 48)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    items, y = val_items(np.sort(calB))
    assert (y == Y[np.sort(calB)]).all()
    lg = torch.cat([m(prep(x)).float().cpu() for x, _ in dl(Images(items, y))]).numpy()
    Td = fit_T(lg, y)
    items, y = val_items(test)
    assert (y == Y[test]).all()
    plain, roll = [], {n: [] for n in NS}
    for x, _ in dl(Images(items, y)):
        x = prep(x)
        plain.append(m(x).float().cpu())
        x0 = embed(m, x).float()
        for n in NS:
            roll[n].append(readout(m, euler_rollout(net, x0, n)[0])[1].float().cpu())
    plain = torch.cat(plain).numpy()
    out["deit"] = {"T": Td, "test": score(plain, y), "test_ts": score(plain, y, Td)}
    say(f"DeiT T {Td:.3f} {out['deit']}")
    out["deit_untrained_field"] = {}
    for n in NS:
        r = torch.cat(roll[n]).numpy()
        out["deit_untrained_field"][n] = {**score(r, y), "agree": 100 * float((r.argmax(1) == plain.argmax(1)).mean())}
        say(f"DeiT untrained field, {n} steps: {out['deit_untrained_field'][n]}")
    # ---- ImageNet-C, every 5th image per cell
    items, yc, cell = c_index()
    ix = np.arange(0, len(items), 5)
    conf, pred, nll = [], [], []
    for x, yb in dl(Images([items[i] for i in ix], yc[ix], crop=False)):
        lp = torch.log_softmax(m(prep(x)).float(), -1)
        c, p = lp.exp().max(1)
        conf.append(c.cpu()), pred.append(p.cpu()), nll.append(-lp[torch.arange(len(yb)), yb.to(dev)].cpu())
conf, pred, nll = (torch.cat(a).numpy() for a in (conf, pred, nll))
with np.load(f"{OUT}/teacher__c.npz") as z:
    assert (z["y"][ix] == yc[ix]).all() and (z["cell"][ix] == cell[ix]).all()
    vit_c = {k: z[k][ix] for k in ("conf", "pred", "nll")}
sev = cell[ix] % 5
for who, d in (("deit", {"conf": conf, "pred": pred, "nll": nll}), ("vit", vit_c)):
    ok = (d["pred"] == yc[ix]).astype(float)
    out[who]["c"] = {"acc": 100 * ok.mean(), "nll": float(d["nll"].mean()),
                     "conf_minus_acc": 100 * (float(d["conf"].mean()) - ok.mean()),
                     "by_severity": [100 * (float(d["conf"][sev == s].mean()) - ok[sev == s].mean()) for s in range(5)]}
    say(f"{who} ImageNet-C: {out[who]['c']}")
json.dump(out, open(os.path.join(HERE, "results", "deit_check.json"), "w"), indent=1, default=float)
say(f"DEIT_CHECK_DONE peak GPU {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB")
