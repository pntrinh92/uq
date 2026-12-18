"""OpenOOD v1.5 ImageNet-1K protocol on our backbones (tags ood_*): ID = ImageNet val (test split), near-OOD = SSB-hard,
NINCO; far-OOD = iNaturalist, OpenImage-O, Textures; ImageNet-O reported apart. AUROC / FPR@95TPR (OOD positive).
Post-hoc baselines from the plain pass; the work W of the thermalized readout from its particle config.
Usage: python analyze_ood.py TAG [TAG ...]"""
import sys
import numpy as np
from sklearn.metrics import roc_auc_score

RES = "/ephemeral/trinhpn_uq/rsde/res"; NEAR = ["ssb_hard", "ninco"]; FAR = ["inaturalist", "openimage_o", "textures"]; EXTRA = ["imagenet_o"]


def auroc(si, so): return 100 * roc_auc_score(np.r_[np.zeros(len(si)), np.ones(len(so))], np.r_[si, so])
def fpr95(si, so): return 100 * (si >= np.percentile(so, 5)).mean()


def main(tags):
    for tag in tags:
        z = np.load(f"{RES}/{tag}.npz"); cfgs = list(z["cfgs"]); has = lambda c, s, k: f"{c}|{s}|{k}" in z.files; get = lambda c, s, k: z[f"{c}|{s}|{k}"]
        part = [c for c in cfgs if c != "base"]
        sc = {"MSP": ("base", "conf", -1), "MLS": ("base", "maxlogit", 1), "Energy": ("base", "energy", 1), "GEN": ("base", "gen", 1), "ViM": ("base", "vim", 1),
              "Maha (z)": ("base", "maha", 1), "RMaha (z)": ("base", "rmaha", 1), "KNN (z)": ("base", "knn", 1), "multi-depth Maha": ("base", "umsum", 1)}
        for c in part: sc[f"work W [{c}]"] = (c, "work_m", 1); sc[f"heat [{c}]"] = (c, "heat_m", 1)
        sets = [s for s in NEAR + FAR + EXTRA if has("base", s, "conf")]
        print(f"\n=== {tag}: AUROC / FPR95, ID = ImageNet val ({len(get('base', 'test', 'conf'))} images)")
        print(f"{'score':26s} " + " ".join(f"{s:>13s}" for s in sets) + f" {'near avg':>13s} {'far avg':>13s}")
        for nm, (c, k, sg) in sc.items():
            if not has(c, "test", k): continue
            r = {s: (auroc(sg * get(c, "test", k), sg * get(c, s, k)), fpr95(sg * get(c, "test", k), sg * get(c, s, k))) for s in sets}
            avg = lambda S: (np.mean([r[s][0] for s in S if s in r]), np.mean([r[s][1] for s in S if s in r]))
            print(f"{nm:26s} " + " ".join(f"{r[s][0]:6.1f}/{r[s][1]:5.1f}" for s in sets) + " " + " ".join(f"{avg(S)[0]:6.1f}/{avg(S)[1]:5.1f}" for S in (NEAR, FAR)))


if __name__ == "__main__":
    main(sys.argv[1:])
