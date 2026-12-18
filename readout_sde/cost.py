"""Cost of the thermalized readout vs baselines: analytic multiply-accumulates per image and measured wall-clock (median of
interleaved repeats on a shared GPU, so only the ratios mean something). Usage: python cost.py MODEL [--bs 100]"""
import argparse, time
import numpy as np, torch
from rsde2 import Readout, U8, dev, amp


def macs(R, S):
    """per image: plain forward (all tokens) and the S-particle readout (class-token rows only, cached keys / values)"""
    D, K, N = R.D, R.K, R.vit.patch_embed.num_patches + R.npt; hid = R.vit.blocks[0].mlp.fc1.out_features
    per_tok = 4 * D * D + 2 * D * hid                       # qkv + proj + MLP
    fwd = K * (N * per_tok + 2 * N * N * D) + R.vit.patch_embed.proj.weight.numel() * R.vit.patch_embed.num_patches
    part = S * K * (per_tok + 2 * N * D) + S * D * R.vit.head.out_features
    return fwd, part


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--bs", type=int, default=100); ap.add_argument("--rep", type=int, default=7); a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.12); R = Readout(a.model, a.bs); R.load_stats()
    x = R.imgs(np.load(f"{U8}/test.npy", mmap_mode="r")[: a.bs]); gen = torch.Generator(dev).manual_seed(0)
    f, p32 = macs(R, 32); print(f"{a.model}: MACs per image, plain forward {f/1e9:.2f} G; 32 particles {p32/1e9:.2f} G (+{100*p32/f:.1f}%); 8 particles +{100*macs(R, 8)[1]/f:.1f}%; 64 particles +{100*macs(R, 64)[1]/f:.1f}%")
    sync = torch.cuda.synchronize
    def plain():
        with amp(): R.vit(x)
    def env(): R.env(x)
    def ou(S):
        def g(): KV, c0 = R.env(x)[:2]; R.particles(KV, c0, "ou:0.6", S, gen)
        return g
    def flip():
        with amp(): R.vit(x); R.vit(x.flip(-1))
    def mcd(): R.mcd(x, 0.01, 8)
    fns = {"plain forward": plain, "env pass (forward + cached K/V)": env, "OU, S=8": ou(8), "OU, S=32": ou(32), "OU, S=64": ou(64), "flip TTA": flip, "MC dropout, 8 passes": mcd}
    with torch.no_grad():
        for fn in fns.values(): fn(); sync()
        T = {k: [] for k in fns}
        for _ in range(a.rep):
            for k, fn in fns.items(): sync(); t0 = time.perf_counter(); fn(); sync(); T[k].append(time.perf_counter() - t0)
    base = np.median(T["plain forward"])
    for k, v in T.items(): print(f"  {k:34s} {1000*np.median(v)/a.bs:7.3f} ms/image   x{np.median(v)/base:5.2f} of a plain forward")


if __name__ == "__main__":
    main()
