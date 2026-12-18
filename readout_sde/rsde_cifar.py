"""Thermalized readout on the CIFAR ladder (ViT-B/16 in21k->in1k, fine-tuned on CIFAR-10/100 at 224 px; DIRECTOR's
setting). Same code as rsde2.py; inputs are the cached block-0 token sequences x0 (LADDER features), so the embedding
is skipped. Sets: calB (val[2500:5000]), test (val[5000:]), shift (CIFAR-C), OOD: svhn, cifar100|cifar10, lsun, dtd, noise.
Usage: LADDER=cifar10 python rsde_cifar.py fit | run TAG cfg ... [--S 32]"""
import os, sys, time
sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
import numpy as np, torch, torch.nn.functional as F, timm
import rsde2
from rsde2 import Readout, dev, amp
LADDER = os.environ["LADDER"]; W = "/ephemeral/trinhpn_uq"; FEAT = f"{W}/{LADDER}/features"; NC = {"cifar10": 10, "cifar100": 100}[LADDER]
OOD = ["svhn", "cifar100" if LADDER == "cifar10" else "cifar10", "lsun", "dtd", "noise"]


class CifarReadout(Readout):
    def __init__(s, bs=100):
        s.vit = timm.create_model("vit_base_patch16_224.orig_in21k_ft_in1k", pretrained=False, num_classes=NC)
        s.vit.load_state_dict(torch.load(f"{W}/{LADDER}/ckpt/finetuned.pt", map_location="cpu")); s.vit = s.vit.to(dev).eval(); s.name, s.bs = f"{LADDER}_vitb", bs
        s.H = s.vit.blocks[0].attn.num_heads; s.D = s.vit.embed_dim; s.K = len(s.vit.blocks); s.npt = 1

    def imgs(s, x0): return torch.as_tensor(np.asarray(x0)).to(dev).float()

    @torch.no_grad()
    def mcd(s, x, p, S):
        out = 0; drops = [m for m in s.vit.modules() if isinstance(m, torch.nn.Dropout)]; old = [m.p for m in drops]
        for m in drops: m.p = p; m.train()
        with amp():
            for _ in range(S):
                h = x
                for b in s.vit.blocks: h = b(h)
                out = out + s.head(h[:, 0]).softmax(-1) / S
        for m, o in zip(drops, old): m.p = o; m.eval()
        return out
    def embed(s, x): return x
    def stats_path(s): return f"{rsde2.OUT}/stats/{s.name}.pt"

    def load_stats(s, floor=1e-3):
        U8bak = rsde2.U8; super_train = f"{FEAT}/train_x0.npy"
        st = torch.load(s.stats_path(), map_location="cpu"); s._st = st
        # same derived quantities as Readout.load_stats, with C classes and the radial statistics from training tokens
        N = st["N"]; n = st["n"].double(); s.st = st; s.G, s.Mx = [], []
        for k in range(s.K + 1):
            su, sc = st["sums"][k].double(), st["scat"][k].double(); mu = su.sum(0) / N; Sg = sc / N - torch.outer(mu, mu)
            m = su / n.clamp_min(1)[:, None]; Wc = (sc - (m.T * n) @ m) / N; out = []
            for C in (Sg, Wc):
                l, V = torch.linalg.eigh(C); l = l.clamp_min(floor * l.mean()); out.append(((V * l.sqrt()).float().to(dev), (V / l.sqrt()).float().to(dev)))
            (Lg, Pg), (Lw, Pw) = out; Mt = (m - mu).float().to(dev) @ Pw
            s.G.append((mu.float().to(dev), Lg, Pg)); s.Mx.append((m.float().to(dev), Lw, Pw, Mt, 0.5 * (Mt ** 2).sum(-1)))
        s.zbank = F.normalize(st["z"].float(), dim=-1).half().to(dev); tr = np.load(super_train, mmap_mode="r"); Ms = []
        for i in range(0, 5000, s.bs):
            sts = s.env(s.imgs(tr[i:i + s.bs]))[2]; Ms.append(torch.stack([2 * s.Ug(k, sts[:, k]) for k in range(s.K)], 1))
        Ms = torch.cat(Ms); s.Mmean, s.Msd = Ms.mean(0), Ms.std(0)


@torch.no_grad()
def fit():
    R = CifarReadout(); x0 = np.load(f"{FEAT}/train_x0.npy", mmap_mode="r"); y = np.load(f"{FEAT}/train_labels.npy").astype(np.int64)
    sums = torch.zeros(R.K + 1, NC, R.D, dtype=torch.float64, device=dev); scat = torch.zeros(R.K + 1, R.D, R.D, dtype=torch.float64, device=dev)
    pp = torch.zeros(NC, NC, dtype=torch.float64, device=dev); ps = torch.zeros(NC, dtype=torch.float64, device=dev); Z = []
    for i in range(0, len(y), 250):
        _, _, st, z, lg = R.env(R.imgs(x0[i:i + 250])); yb = torch.from_numpy(y[i:i + 250]).to(dev); allc = torch.cat([st, z[:, None]], 1).double()
        for k in range(R.K + 1): sums[k].index_add_(0, yb, allc[:, k]); scat[k] += allc[:, k].T @ allc[:, k]
        p = lg.double().softmax(-1); pp += p.T @ p; ps += p.sum(0); Z.append(z.half().cpu())
    os.makedirs(os.path.dirname(R.stats_path()), exist_ok=True)
    torch.save({"N": len(y), "n": torch.from_numpy(np.bincount(y, minlength=NC)), "sums": sums.cpu(), "scat": scat.cpu(), "pp": pp.cpu(), "psum": ps.cpu(), "z": torch.cat(Z), "y": torch.from_numpy(y)}, R.stats_path()); print("saved", R.stats_path())


if __name__ == "__main__":
    if ARGS[0] == "fit": fit(); sys.exit()
    # run: reuse rsde2.run with a set loader for the feature caches
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("tag"); ap.add_argument("cfg", nargs="*"); ap.add_argument("--S", type=int, default=32); ap.add_argument("--bs", type=int, default=100)
    ap.add_argument("--n", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mem", type=float, default=0.14); a = ap.parse_args(ARGS)
    a.model = "cifar"; a.sets = ",".join(["calB", "test", "shift"] + OOD)
    val = np.load(f"{FEAT}/val_x0.npy", mmap_mode="r"); vy = np.load(f"{FEAT}/val_labels.npy")
    def load(st):
        if st == "calB": return val[2500:5000], {"y": vy[2500:5000]}
        if st == "test": return val[5000:], {"y": vy[5000:]}
        x = np.load(f"{FEAT}/{st}_x0.npy", mmap_mode="r"); y = np.load(f"{FEAT}/{st}_labels.npy").astype(np.int64) if st == "shift" else -np.ones(len(x), np.int64)
        return x, {"y": y}
    rsde2.Readout = lambda name, bs: CifarReadout(bs); rsde2.LOADER = load; rsde2.OOD_SETS = OOD; rsde2.run(a)
