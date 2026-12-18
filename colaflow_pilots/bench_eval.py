"""Standard ImageNet distribution-shift benchmarks for the teacher and the straightened ViT-B (2026-12-11).

At its 12 grid times a straightened E12 field folds into a plain timm ViT-B/16 (fold_check.py), so every model here
is a timm ViT-B/16 run on images: the teacher (vit_base_patch16_224.orig_in21k_ft_in1k), folded state dicts, or other
timm checkpoints ("timm:<name>").

Sets:
  v2      ImageNet-V2 matched-frequency, 10,000 images (clip-benchmark webdataset mirror)
  sketch  ImageNet-Sketch, 50,889 images
  r       ImageNet-R, 30,000 images, 200 classes: logits restricted to those 200 classes
  a       ImageNet-A, 7,500 images, 200 classes: same
  c       ImageNet-C, 15 corruptions x 5 severities, 5,000 class-balanced images each (every 10th image, 5 per class;
          bench_imagenet_c.py), 375,000 images
  calB    the 5,000 ImageNet validation images used everywhere else to fit the temperature (val_split()["calB"])
Preprocessing: the teacher's eval transform (bicubic resize to 248, center crop 224, mean / std 0.5). ImageNet-C images
are already 224 x 224 center crops, so they are only normalized, as in Hendrycks and Dietterich's evaluation code.
Temperature: each model's T is fit on its calB logits and applied unchanged to every set (no test-set tuning).
Forward passes in bf16 autocast, as in resolution_eval.py.

Per (model, set) one npz in OUT with per-image results: prediction, NLL and confidence, raw and temperature-scaled
(calB: the full logits). A run skips pairs already on disk, so models can be added as their trainings finish.

Usage: LADDER=imagenet python bench_eval.py run <sets, e.g. calB,v2,sketch,r,a,c> name=<teacher | timm:<name> | folded .pt> ...
       LADDER=imagenet python bench_eval.py prepare_c          (once: ImageNet-C shard npz files -> one file per split)
       LADDER=imagenet python bench_eval.py report name ... [--boot]   (the first name is the reference for the CIs)
"""
import copy
import glob
import io
import os
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder"))
os.environ.setdefault("COMPILE_FROM", "0")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from inl_common import IMAGENET, MEAN, STD, load_fm, pick_gpu, to_unit_tensor, val_split  # noqa: E402

BENCH = "/data/trinhpn/bench"
OUT = "/data/trinhpn/uq_ckpt/imagenet/bench"
WDS = {"v2": "wds_imagenetv2", "sketch": "wds_imagenet_sketch", "r": "wds_imagenet-r", "a": "wds_imagenet-a"}
C_DIR = f"{BENCH}/imagenet_c"
COMMON = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
          "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
C_SPLITS = [f"{c}_{s}" for c in COMMON for s in range(1, 6)]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------- sets: (path, offset, size) of each image + label
def class_map(name):
    """Indices of a 200-class set's classes among the 1000 ImageNet classes (None for 1000-class sets).

    The mirror's class names are unique in the 1000-class list except ImageNet-R's "missile" (657 or 744); the 200
    indices are in increasing order and its neighbours are mailbox (637) and mitten (658), so it is 657."""
    full = [s.strip() for s in open(f"{BENCH}/wds_imagenetv2/classnames.txt")]
    sub = [s.strip() for s in open(f"{BENCH}/{WDS[name]}/classnames.txt")]
    if len(sub) == 1000:
        assert sub == full
        return None
    idx = []
    for c in sub:
        hits = [657] if c == "missile" else [i for i, f in enumerate(full) if f == c]
        assert len(hits) == 1, (name, c, hits)
        idx.append(hits[0])
    assert idx == sorted(idx) and len(set(idx)) == len(idx)
    return np.array(idx)


def wds_index(name):
    items, labels = [], []
    tars = sorted(glob.glob(f"{BENCH}/{WDS[name]}/test/*.tar"), key=lambda p: int(os.path.basename(p)[:-4]))
    for tp in tars:
        cur = {}
        with tarfile.open(tp) as tf:
            for m in tf:
                key, ext = m.name.split(".", 1)
                d = cur.setdefault(key, {})
                if ext == "cls":
                    d["cls"] = int(tf.extractfile(m).read())
                elif ext.lower() in ("jpg", "jpeg", "png", "webp", "0.webp"):
                    d["img"] = (tp, m.offset_data, m.size)
                if "cls" in d and "img" in d:
                    items.append(d["img"])
                    labels.append(d["cls"])
                    del cur[key]
        assert not cur, (tp, list(cur)[:3])
    return items, np.array(labels)


def prepare_c():
    """ImageNet-C shard npz files -> per split: <split>.bin (webp bytes), _off.npy, _cls.npy; checks 5 per class."""
    files = sorted(glob.glob(f"{C_DIR}/shard_*.npz"))
    assert len(files) == 540, len(files)
    per = {s: [] for s in C_SPLITS}
    for f in files:
        z = np.load(f)
        data, off = z["data"], z["off"]
        for i, (sp, c, k) in enumerate(zip(z["split"], z["cls"], z["key"])):
            per[str(sp)].append((int(k), int(c), data[off[i]:off[i + 1]].tobytes()))
    os.makedirs(f"{C_DIR}/split", exist_ok=True)
    for sp, rows in per.items():
        rows.sort()
        cls = np.array([r[1] for r in rows], np.int16)
        assert len(rows) == 5000 and (np.bincount(cls, minlength=1000) == 5).all(), (sp, len(rows))
        off = np.cumsum([0] + [len(r[2]) for r in rows]).astype(np.int64)
        with open(f"{C_DIR}/split/{sp}.bin", "wb") as fh:
            for r in rows:
                fh.write(r[2])
        np.save(f"{C_DIR}/split/{sp}_off.npy", off)
        np.save(f"{C_DIR}/split/{sp}_cls.npy", cls)
    log(f"prepare_c: {len(per)} splits x 5,000 images, 5 per class: ok")


def c_index():
    items, labels, cell = [], [], []
    for j, sp in enumerate(C_SPLITS):
        off = np.load(f"{C_DIR}/split/{sp}_off.npy")
        p = f"{C_DIR}/split/{sp}.bin"
        items += [(p, int(off[i]), int(off[i + 1] - off[i])) for i in range(len(off) - 1)]
        labels.append(np.load(f"{C_DIR}/split/{sp}_cls.npy").astype(np.int64))
        cell += [j] * (len(off) - 1)
    return items, np.concatenate(labels), np.array(cell, np.int16)


def calb_index():
    """The calB images (val_split order) as in-memory jpeg bytes, from the validation parquet shards."""
    import pyarrow.parquet as pq
    want = val_split()["calB"]
    rows, base = {}, 0
    for f in sorted(glob.glob(f"{IMAGENET}/validation-*.parquet")):
        t = pq.read_table(f, columns=["image", "label"])
        n = t.num_rows
        sel = want[(want >= base) & (want < base + n)]
        if len(sel):
            img = t.column("image").take(sel - base).to_pylist()
            lab = t.column("label").take(sel - base).to_pylist()
            rows.update({int(i): (d["bytes"], int(y)) for i, d, y in zip(sel, img, lab)})
        base += n
    assert base == 50_000 and len(rows) == len(want)
    return [rows[int(i)][0] for i in want], np.array([rows[int(i)][1] for i in want])


class Images(torch.utils.data.Dataset):
    def __init__(self, items, labels, crop=True):
        self.items, self.labels, self.crop = items, labels, crop

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        if isinstance(it, bytes):
            b = it
        else:
            p, o, n = it
            with open(p, "rb") as fh:
                fh.seek(o)
                b = fh.read(n)
        img = Image.open(io.BytesIO(b)).convert("RGB")
        if self.crop or img.size != (224, 224):
            x = to_unit_tensor(img)
        else:
            x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return (x - MEAN) / STD, int(self.labels[i])


def get_set(name):
    """(dataset, labels, class map or None, extra arrays to save)"""
    if name == "calB":
        items, y = calb_index()
        return Images(items, y), y, None, {}
    if name == "c":
        items, y, cell = c_index()
        return Images(items, y, crop=False), y, None, {"cell": cell}
    items, y = wds_index(name)
    return Images(items, y), y, class_map(name), {}


# ----------------------------------------------------------------- models and metrics
def load_model(spec, teacher):
    if spec == "teacher":
        return teacher
    if spec.startswith("timm:"):
        import timm
        return timm.create_model(spec[5:], pretrained=True).to(next(teacher.parameters()).device).eval()
    m = copy.deepcopy(teacher)
    m.load_state_dict(torch.load(spec, map_location="cpu"))
    return m.eval()


def fit_T(lg, y):
    from scipy.optimize import minimize_scalar
    lg = torch.as_tensor(lg, dtype=torch.float64)
    y = torch.as_tensor(y)
    f = lambda lt: float(torch.nn.functional.cross_entropy(lg / np.exp(lt), y))  # noqa: E731
    return float(np.exp(minimize_scalar(f, bounds=(-3, 3), method="bounded").x))


def ece(conf, correct, bins=15):
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return 100 * float(e)


def path(model, s):
    return f"{OUT}/{model}__{s}.npz"


@torch.no_grad()
def run(sets, specs):
    os.makedirs(OUT, exist_ok=True)
    device = pick_gpu(6000)
    teacher = load_fm(device).eval()
    models = {name: load_model(spec, teacher) for name, spec in specs.items()}
    temps = {}
    for s in ["calB"] + [x for x in sets if x != "calB"]:
        todo = [m for m in models if not os.path.exists(path(m, s))]
        if s == "calB" or todo:
            for m in models:   # temperatures from calB (computed in this run if missing)
                if m not in temps and os.path.exists(path(m, "calB")):
                    temps[m] = float(np.load(path(m, "calB"))["T"])
        if not todo:
            log(f"{s}: all models done before")
            continue
        ds, y, cmap, extra = get_set(s)
        dl = torch.utils.data.DataLoader(ds, batch_size=250, num_workers=16, shuffle=False, pin_memory=True,
                                         prefetch_factor=4)
        cm = None if cmap is None else torch.as_tensor(cmap, device=device)
        acc = {m: {k: [] for k in ("logits", "pred", "nll", "conf", "nll_ts", "conf_ts")} for m in todo}
        t0, n = time.time(), 0
        for xb, yb in dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            for m in todo:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = models[m](xb)
                lg = lg.float()
                if cm is not None:
                    lg = lg[:, cm]
                if s == "calB":
                    acc[m]["logits"].append(lg.cpu())
                    continue
                for suf, T in (("", 1.0), ("_ts", temps[m])):
                    lp = torch.log_softmax(lg / T, -1)
                    acc[m]["nll" + suf].append((-lp.gather(1, yb[:, None])[:, 0]).cpu())
                    acc[m]["conf" + suf].append(lp.max(1).values.exp().cpu())
                acc[m]["pred"].append(lg.argmax(1).short().cpu())
            n += len(xb)
            if n % 25_000 < len(xb):
                log(f"  {s}: {n}/{len(ds)} images, {time.time() - t0:.0f} s")
        for m in todo:
            if s == "calB":
                lg = torch.cat(acc[m]["logits"]).numpy()
                temps[m] = fit_T(lg, y)
                np.savez(path(m, s), logits=lg.astype(np.float32), y=y, T=temps[m])
            else:
                np.savez(path(m, s), y=y, T=temps[m], **{k: torch.cat(v).numpy() for k, v in acc[m].items() if v},
                         **extra)
        log(f"{s}: {len(ds)} images, models {todo} in {time.time() - t0:.0f} s; T = "
            + ", ".join(f"{m} {temps[m]:.3f}" for m in todo))
    log("BENCH_RUN_DONE")


# ----------------------------------------------------------------- report
def summary(z, idx=None):
    """acc, NLL, ECE raw and TS (ImageNet-C: means over the 75 cells; idx: a resample of the images)."""
    y = z["y"]
    if idx is None:
        idx = np.arange(len(y))
    correct = (z["pred"][idx] == y[idx]).astype(np.float64)
    out = {"acc": 100 * correct.mean(), "nll": z["nll"][idx].mean(), "nll_ts": z["nll_ts"][idx].mean()}
    if "cell" in z:
        cell = z["cell"][idx]
        out["ece"] = np.mean([ece(z["conf"][idx][cell == j], correct[cell == j]) for j in range(75)])
        out["ece_ts"] = np.mean([ece(z["conf_ts"][idx][cell == j], correct[cell == j]) for j in range(75)])
    else:
        out["ece"] = ece(z["conf"][idx], correct)
        out["ece_ts"] = ece(z["conf_ts"][idx], correct)
    return out


def load(m, s):
    with np.load(path(m, s)) as z:   # a dict: indexing an NpzFile re-reads the array from disk each time
        return {k: z[k] for k in z.files}


def report(names, boot):
    sets = [s for s in ("v2", "sketch", "r", "a", "c") if all(os.path.exists(path(m, s)) for m in names)]
    print(f"temperatures (calB): " + ", ".join(f"{m} {float(np.load(path(m, 'calB'))['T']):.3f}" for m in names))
    print(f"{'set':7s} {'model':14s} {'acc':>6s} {'NLL':>7s} {'ECE':>6s} | {'NLL ts':>7s} {'ECE ts':>6s}")
    for s in sets:
        for m in names:
            r = summary(load(m, s))
            print(f"{s:7s} {m:14s} {r['acc']:6.2f} {r['nll']:7.4f} {r['ece']:6.2f} | {r['nll_ts']:7.4f} {r['ece_ts']:6.2f}")
        print()
    if "c" in sets:
        print("ImageNet-C accuracy by corruption (mean over severities 1-5)")
        print(f"{'corruption':18s} " + " ".join(f"{m[:10]:>10s}" for m in names))
        zs = {m: load(m, "c") for m in names}
        for j, c in enumerate(COMMON):
            row = []
            for m in names:
                z = zs[m]
                sel = (z["cell"] // 5) == j
                row.append(100 * (z["pred"][sel] == z["y"][sel]).mean())
            print(f"{c:18s} " + " ".join(f"{v:10.2f}" for v in row))
        print(f"{'by severity':18s}")
        for sev in range(5):
            row = []
            for m in names:
                z = zs[m]
                sel = (z["cell"] % 5) == sev
                row.append(100 * (z["pred"][sel] == z["y"][sel]).mean())
            print(f"{'severity ' + str(sev + 1):18s} " + " ".join(f"{v:10.2f}" for v in row))
    if boot:
        ref = names[0]
        rng = np.random.default_rng(0)
        print(f"\npaired bootstrap (1000 resamples of images), model - {ref}, 95% intervals (TS columns use each model's T)")
        for s in sets:
            zr = load(ref, s)
            n = len(zr["y"])
            draws = [rng.integers(0, n, n) for _ in range(1000)]
            for m in names[1:]:
                zm = load(m, s)
                d = {k: [] for k in ("acc", "nll", "nll_ts", "ece_ts")}
                for idx in draws:
                    a, b = summary(zm, idx), summary(zr, idx)
                    for k in d:
                        d[k].append(a[k] - b[k])
                full = {k: summary(zm)[k] - summary(zr)[k] for k in d}
                print(f"{s:7s} {m:14s} " + "  ".join(
                    f"d{k} {full[k]:+.4f} [{np.percentile(v, 2.5):+.4f}, {np.percentile(v, 97.5):+.4f}]" for k, v in d.items()))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare_c":
        prepare_c()
    elif cmd == "run":
        run(sys.argv[2].split(","), dict(a.split("=", 1) for a in sys.argv[3:]))
    elif cmd == "report":
        report([a for a in sys.argv[2:] if not a.startswith("--")], "--boot" in sys.argv)
    else:
        raise SystemExit(__doc__)
