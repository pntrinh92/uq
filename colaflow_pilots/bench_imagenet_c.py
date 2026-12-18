"""Class-balanced ImageNet-C subset from the public webdataset mirror haideraltahan/wds_imagenetc (2026-12-11).

The mirror holds ImageNet-C (Hendrycks and Dietterich, 2019) as 541 tar shards of WebP images. Each sample is
s<global index>.{0.webp, cls, split.txt}, with split = <corruption>_<severity>. Samples are ordered by split and,
within a split, by class. So keeping every 10th global index gives 5 images per class: 5,000 per (corruption,
severity), class-balanced. Only the 15 standard corruptions are kept (the 4 "extra" ones are dropped).

Shards are streamed and never stored whole. Each shard writes one npz to OUT: webp bytes (concatenated, with offsets),
class, split, global index. Shards are cut by size, not by count, so which shards hold only extra corruptions is not
known in advance, and HF throttles bursts of short requests; so every shard is streamed (304 GB in, ~24 GB kept).

Usage: python bench_imagenet_c.py [n_workers]
"""
import os
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BASE = "https://huggingface.co/datasets/haideraltahan/wds_imagenetc/resolve/main/test"
OUT = "/data/trinhpn/bench/imagenet_c"
COMMON = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
          "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
STRIDE = 10
N_SHARDS = 540   # test/0.tar .. test/539.tar


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def corruption(split):
    return split.rsplit("_", 1)[0]


def shard(t):
    path = f"{OUT}/shard_{t:03d}.npz"
    if os.path.exists(path):
        return t, "done before"
    for attempt in range(5):
        try:
            keep, cur, n = {"webp": [], "cls": [], "split": [], "key": []}, {}, 0
            with urllib.request.urlopen(f"{BASE}/{t}.tar", timeout=120) as resp, \
                    tarfile.open(fileobj=resp, mode="r|") as tf:
                for m in tf:
                    key, ext = m.name.split(".", 1)
                    if int(key[1:]) % STRIDE:
                        continue
                    cur.setdefault(key, {})[ext] = tf.extractfile(m).read()
                    s = cur[key]
                    if {"0.webp", "cls", "split.txt"} <= s.keys():
                        split = s["split.txt"].decode().strip()
                        if corruption(split) in COMMON:
                            keep["webp"].append(s["0.webp"])
                            keep["cls"].append(int(s["cls"]))
                            keep["split"].append(split)
                            keep["key"].append(int(key[1:]))
                        del cur[key]
                        n += 1
            # webp bytes concatenated, with offsets (no pickled objects)
            off = np.cumsum([0] + [len(b) for b in keep["webp"]]).astype(np.int64)
            np.savez(path + ".tmp.npz", data=np.frombuffer(b"".join(keep["webp"]), np.uint8), off=off,
                     cls=np.array(keep["cls"], np.int16), split=np.array(keep["split"]),
                     key=np.array(keep["key"]))
            os.replace(path + ".tmp.npz", path)
            return t, f"{len(keep['cls'])} kept of {n} sampled"
        except Exception as e:  # noqa: BLE001
            log(f"shard {t}: {e}, retry {attempt + 1}")
            time.sleep(10)
    return t, "FAILED"


def main(workers):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, (t, msg) in enumerate(ex.map(shard, range(N_SHARDS))):
            log(f"shard {t}: {msg} ({i + 1}/{N_SHARDS}, {time.time() - t0:.0f} s)")
    log("IMAGENET_C_DONE")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
