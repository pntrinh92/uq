"""Decode the OpenOOD v1.5 ImageNet-1K OOD test sets (image lists of the benchmark) into uint8 (N, 3, 224, 224), with the
same preprocessing as cache_images.py (resize 248 bicubic, centre crop 224). Run with python -I; paths are arguments.
Usage: python -I cache_ood.py IMGLIST_DIR EXTRACT_ROOT OUT_DIR
  sets: ninco, ssb_hard (near-OOD); inaturalist, openimage_o, textures (far-OOD)"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image

LISTS = {"ninco": ("test_ninco.txt", "ninco/", "x_ninco/"), "ssb_hard": ("test_ssb_hard.txt", "ssb_hard/", "x_ssb_hard/"),
         "inaturalist": ("test_inaturalist.txt", "inaturalist/", "x_inaturalist/"), "openimage_o": ("test_openimage_o.txt", "openimage_o/", "x_openimage_o/"),
         "textures": ("test_textures.txt", "texture/", "x_texture/")}


def decode(path):
    try:
        img = Image.open(path).convert("RGB"); w, h = img.size; s = 248 / min(w, h)
        img = img.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC); w, h = img.size; l, t = (w - 224) // 2, (h - 224) // 2
        return np.asarray(img.crop((l, t, l + 224, t + 224)), dtype=np.uint8).transpose(2, 0, 1).copy()
    except Exception as e:
        print("bad image", path, e, flush=True); return None


def main(lst_dir, root, out):
    os.makedirs(out, exist_ok=True)
    for name, (lst, pre, sub) in LISTS.items():
        if os.path.exists(f"{out}/{name}_meta.npz"): print("exists", name); continue
        rel = [l.split()[0] for l in open(f"{lst_dir}/{lst}") if l.strip()]; paths = [os.path.join(root, sub, r[len(pre):]) for r in rel]
        miss = [p for p in paths if not os.path.exists(p)]; print(name, len(paths), "images,", len(miss), "missing", flush=True); paths = [p for p in paths if os.path.exists(p)]
        t0 = time.time(); mm = np.lib.format.open_memmap(f"{out}/{name}.npy", mode="w+", dtype=np.uint8, shape=(len(paths), 3, 224, 224)); j = 0
        with ProcessPoolExecutor(32) as ex:
            for a in ex.map(decode, paths, chunksize=64):
                if a is not None: mm[j] = a; j += 1
        mm.flush(); del mm
        if j < len(paths):   # drop the unused tail left by unreadable images
            full = np.load(f"{out}/{name}.npy", mmap_mode="r"); np.save(f"{out}/{name}_tmp.npy", np.asarray(full[:j])); del full; os.replace(f"{out}/{name}_tmp.npy", f"{out}/{name}.npy")
        np.savez(f"{out}/{name}_meta.npz", y=-np.ones(j, dtype=np.int64)); print(name, j, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
