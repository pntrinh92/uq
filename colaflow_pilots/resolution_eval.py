"""Forward-only multi-resolution evaluation of a compiled flow (2026-12-11).

Logits of the InterpExpertFlowNet at several Euler step counts N (N = 12 is 1x the ViT's FLOPs), next to the teacher
ViT's cached logits (<src>_logits[:, 0]), on
  CIFAR      the index sets of sidecar_full.npz: calB, test, CIFAR-C shift (15 corruptions x 5 severities), 5 OOD sets
  ImageNet   calB (5k), a random RE_N_TEST subset of the 40k test split (default 10k), the 20k shift set (4
             corruptions), ImageNet-O, DTD, noise

Questions: (1) does the compiled flow beat the teacher in- and out-of-distribution (per corruption)? (2) a flow
trained to be consistent across resolutions -- does it stay consistent off-distribution, i.e. is the disagreement
between resolutions an epistemic signal?

Usage: LADDER=<ladder> python resolution_eval.py <flownet ckpt> <tag> [N,N,...]   (default 12,24,48)
       LADDER=<ladder> python resolution_eval.py --analyze <tag>
Output: OUT_DIR/resolution_eval_<tag>.npz (per set: <set>_idx, <set>_n<N>; ImageNet: on /data)
        results/resolution_eval_<tag>_<ladder>.json
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder"))
os.environ.setdefault("COMPILE_FROM", "0")
ARGS = sys.argv[1:]
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from inl_common import CORRUPTIONS, FEAT, LADDER, OOD_SETS, get_npy, val_split  # noqa: E402

SIDECAR_DIR = f"{FEAT}/../colaflow_pilots"
# 12-11: /ephemeral is full; ImageNet outputs (~360 MB per tag) live on /data
OUT_DIR = "/data/trinhpn/uq_ckpt/imagenet/colaflow_pilots" if LADDER == "imagenet" else SIDECAR_DIR
BS = int(os.environ.get("RE_BS", "128"))
N_TEST = int(os.environ.get("RE_N_TEST", "10000"))   # ImageNet only


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def index_sets():
    """name -> (source array prefix, indices)."""
    if LADDER == "imagenet":
        sp = val_split()
        test = sp["test"]
        if N_TEST and N_TEST < len(test):
            test = np.random.default_rng(0).choice(test, N_TEST, replace=False)
        sets = {"calB": ("val", np.sort(sp["calB"])), "test": ("val", np.sort(test)),
                "shift": ("shift", np.arange(len(get_npy("shift_labels"))))}
        sets.update({o: (o, np.arange(len(get_npy(f"{o}_labels")))) for o in OOD_SETS})
        return sets
    Z = np.load(f"{SIDECAR_DIR}/sidecar_full.npz")
    return {s: ({"calB": "val", "test": "val"}.get(s, s), Z[f"{s}_idx"])
            for s in ["calB", "test", "shift"] + OOD_SETS}


def run(ckpt, tag, ns):
    import torch
    from compile_flow import euler_rollout, load_models, load_net
    from inl_common import pick_gpu, readout
    device = pick_gpu(int(os.environ.get("RE_MIN_FREE_MB", "5000")))
    vit = load_models(device).eval()
    net = load_net(ckpt, device).eval().requires_grad_(False)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = f"{OUT_DIR}/resolution_eval_{tag}.npz"
    out = dict(np.load(out_path)) if os.path.exists(out_path) else {}
    log(f"{ckpt}: knots {net.knots.tolist()}, N = {ns}")
    for name, (src, ix) in index_sets().items():
        todo = [n for n in ns if f"{name}_n{n}" not in out]
        if not todo:
            continue
        arr = get_npy(f"{src}_x0")
        res = {n: [] for n in todo}
        t1 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(ix), BS):
                xb = torch.from_numpy(np.asarray(arr[ix[i:i + BS]], dtype=np.float32)).to(device)
                for n in todo:
                    res[n].append(readout(vit, euler_rollout(net, xb, n)[0])[1].float().cpu().numpy())
        out[f"{name}_idx"] = ix
        out.update({f"{name}_n{n}": np.concatenate(res[n]) for n in todo})
        np.savez(out_path + ".tmp.npz", **out)
        os.replace(out_path + ".tmp.npz", out_path)
        log(f"{name}: {len(ix)} images, N = {todo}, {time.time() - t1:.0f} s")
    log(f"RESOLUTION_EVAL_DONE {out_path}")


def softmax(lg):
    lg = lg - lg.max(-1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(-1, keepdims=True)


def ent(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - (pred[m] == y[m]).mean())
    return 100 * float(e)


def sym_kl(p, q):
    lp, lq = np.log(np.clip(p, 1e-12, 1)), np.log(np.clip(q, 1e-12, 1))
    return 0.5 * ((p * (lp - lq)).sum(1) + (q * (lq - lp)).sum(1))


def auroc(neg, pos):
    return 100 * float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def analyze(tag):
    R = np.load(f"{OUT_DIR}/resolution_eval_{tag}.npz")
    sets = index_sets()
    ood = [o for o in OOD_SETS if f"{o}_idx" in R.files]
    ns = sorted({int(k.split("_n")[1]) for k in R.files if k.startswith("test_n")})
    for s in sets:
        if f"{s}_idx" in R.files:
            assert np.array_equal(R[f"{s}_idx"], sets[s][1]), s
    y = {s: np.asarray(get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in ("calB", "test", "shift")}
    if LADDER == "imagenet":
        cell = get_npy("shift_corruption", mmap=False)[sets["shift"][1]]
        cells = {c: cell == c for c in CORRUPTIONS}
    else:
        cor = (sets["shift"][1] // 400) // 5
        cells = {c: cor == i for i, c in enumerate(CORRUPTIONS)}
    all_sets = ["calB", "test", "shift"] + ood
    P = {}
    for s in all_sets:
        src, ix = sets[s]
        P[("vit", s)] = softmax(np.asarray(get_npy(f"{src}_logits")[ix][:, 0], dtype=np.float64))
        for n in ns:
            P[(f"n{n}", s)] = softmax(R[f"{s}_n{n}"].astype(np.float64))
    models = ["vit"] + [f"n{n}" for n in ns]
    res = {"ns": ns, "n": {s: int(len(sets[s][1])) for s in all_sets}}
    for m in models:
        t, sh = P[(m, "test")], P[(m, "shift")]
        err, errs = t.argmax(1) != y["test"], sh.argmax(1) != y["shift"]
        r = {"test": {"acc": 100 * float(1 - err.mean()), "nll": nll(t, y["test"]), "ece": ece(t, y["test"]),
                      "misc_msp": auroc(t.max(1)[~err] * -1, t.max(1)[err] * -1)},
             "shift": {"acc": 100 * float(1 - errs.mean()), "nll": nll(sh, y["shift"]), "ece": ece(sh, y["shift"]),
                       "misc_msp": auroc(-sh.max(1)[~errs], -sh.max(1)[errs])},
             "shift_acc": {c: 100 * float(1 - errs[mk].mean()) for c, mk in cells.items()},
             "ood_ent": {o: auroc(ent(t), ent(P[(m, o)])) for o in ood},
             "ood_msp": {o: auroc(-t.max(1), -P[(m, o)].max(1)) for o in ood}}
        r["ood_ent"]["mean"] = float(np.mean([r["ood_ent"][o] for o in ood]))
        r["ood_msp"]["mean"] = float(np.mean([r["ood_msp"][o] for o in ood]))
        res[m] = r
    for n in ns[1:]:
        f = lambda s: sym_kl(P[("n12", s)], P[(f"n{n}", s)])  # noqa: E731
        err = P[("n12", "test")].argmax(1) != y["test"]
        sid = f("test")
        d = {o: auroc(sid, f(o)) for o in ood}
        d["mean"] = float(np.mean([d[o] for o in ood]))
        res[f"skl12v{n}"] = {"ood": d, "misc": auroc(sid[~err], sid[err]),
                             "median": {s: float(np.median(f(s))) for s in all_sets}}
    os.makedirs(f"{HERE}/results", exist_ok=True)
    with open(f"{HERE}/results/resolution_eval_{tag}_{LADDER}.json", "w") as fh:
        json.dump(res, fh, indent=1)

    print(f"{LADDER} {tag}: n = {res['n']}")
    print(f"{'model':6s} {'acc':>6s} {'nll':>7s} {'ece':>5s} {'miscA':>6s} | {'C-acc':>6s} {'C-nll':>7s} {'C-ece':>5s} | "
          f"OOD AUROC ent (msp) per set, mean")
    for m in models:
        r = res[m]
        t, s = r["test"], r["shift"]
        o = " ".join(f"{r['ood_ent'][k]:.2f}" for k in ood)
        print(f"{m:6s} {t['acc']:6.2f} {t['nll']:7.4f} {t['ece']:5.2f} {t['misc_msp']:6.2f} | {s['acc']:6.2f} {s['nll']:7.4f} "
              f"{s['ece']:5.2f} | {o} | {r['ood_ent']['mean']:.2f} ({r['ood_msp']['mean']:.2f})")
    print("shift acc per corruption: " + " | ".join(
        f"{c}: " + " ".join(f"{res[m]['shift_acc'][c]:.1f}" for m in models) for c in cells))
    for n in ns[1:]:
        r = res[f"skl12v{n}"]
        print(f"skl12v{n}: OOD " + " ".join(f"{o} {r['ood'][o]:.2f}" for o in ood + ["mean"]) + f" | misc {r['misc']:.2f}")
        print("   median sKL: " + " ".join(f"{s} {r['median'][s]:.2e}" for s in all_sets))


if __name__ == "__main__":
    if ARGS[0] == "--analyze":
        analyze(ARGS[1])
    else:
        ns_ = [int(v) for v in (ARGS[2] if len(ARGS) > 2 else "12,24,48").split(",")]
        run(ARGS[0], ARGS[1], ns_)
        analyze(ARGS[1])
