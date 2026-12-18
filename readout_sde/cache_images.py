"""Decode every evaluation set once into uint8 arrays (N, 3, 224, 224), shared by all backbones (2026-12-13).

calB 5,000 and test 10,000 ImageNet validation images (the splits used everywhere else in the project), V2 10,000,
Sketch / R 10,000 random images each, A 7,500, C 200 random images per corruption x severity cell (15,000),
ImageNet-O 2,000, DTD 2,820, and 30,000 random training images for the class-token statistics.
Resize 248 bicubic + center crop 224 (ImageNet-C images are already 224 crops). Output: /data/trinhpn/bench/u8.
"""
import glob, io, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "colaflow_pilots"), os.path.join(HERE, "..", "imagenet_ladder")]
os.environ["LADDER"] = "imagenet"
import numpy as np, pyarrow.parquet as pq
from multiprocessing import Pool
from PIL import Image
from bench_eval import c_index, class_map, wds_index
from inl_common import IMAGENET, ood_files, val_split

OUT = "/data/trinhpn/bench/u8"


def decode(it):
    if isinstance(it, str):
        img = Image.open(it)
    else:
        if isinstance(it, tuple):
            p, o, n = it
            with open(p, "rb") as fh:
                fh.seek(o); it = fh.read(n)
        img = Image.open(io.BytesIO(it))
    img = img.convert("RGB")
    if img.size != (224, 224):
        w, h = img.size; s = 248 / min(w, h)
        img = img.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
        w, h = img.size; l, t = (w - 224) // 2, (h - 224) // 2
        img = img.crop((l, t, l + 224, t + 224))
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)


def parquet_rows(pattern, want):
    rows, base = {}, 0
    for f in sorted(glob.glob(f"{IMAGENET}/{pattern}")):
        t = pq.read_table(f, columns=["image", "label"]); n = t.num_rows; sel = want[(want >= base) & (want < base + n)]
        if len(sel):
            im = t.column("image").take(sel - base).to_pylist(); lb = t.column("label").take(sel - base).to_pylist()
            rows.update({int(i): (d["bytes"], int(y)) for i, d, y in zip(sel, im, lb)})
        base += n
    return [rows[int(i)][0] for i in want], np.array([rows[int(i)][1] for i in want]), base


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(0); sp = val_split(); jobs = {}
    test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False))
    for name, want in (("calB", sp["calB"]), ("test", test)):
        it, y, n = parquet_rows("validation-*.parquet", want); assert n == 50000; jobs[name] = (it, y, {"idx": want})
    n_tr = sum(pq.ParquetFile(f).metadata.num_rows for f in glob.glob(f"{IMAGENET}/train-*.parquet"))
    w = np.sort(rng.choice(n_tr, 30000, replace=False)); it, y, _ = parquet_rows("train-*.parquet", w); jobs["train"] = (it, y, {"idx": w})
    for s in ("v2", "sketch", "r", "a"):
        it, y = wds_index(s); ix = np.arange(len(y)) if len(y) <= 10000 else np.sort(rng.choice(len(y), 10000, replace=False)); cm = class_map(s)
        jobs[s] = ([it[i] for i in ix], y[ix], {"idx": ix, **({} if cm is None else {"cmap": cm})})
    it, y, cell = c_index(); ix = np.sort(np.concatenate([rng.choice(np.flatnonzero(cell == j), 200, replace=False) for j in range(75)]))
    jobs["c"] = ([it[i] for i in ix], y[ix], {"idx": ix, "cell": cell[ix]})
    for k, v in ood_files().items(): jobs[k] = (v if k != "dtd" else v[::2], np.full(len(v if k != "dtd" else v[::2]), -1), {})
    with Pool(48) as pool:
        for s, (it, y, ex) in jobs.items():
            t0 = time.time(); mm = np.lib.format.open_memmap(f"{OUT}/{s}.npy", mode="w+", dtype=np.uint8, shape=(len(it), 3, 224, 224))
            for i, a in enumerate(pool.imap(decode, it, chunksize=32)): mm[i] = a
            mm.flush(); np.savez(f"{OUT}/{s}_meta.npz", y=y, **ex); print(s, len(it), f"{time.time()-t0:.0f}s", flush=True)
