"""Pilot (2026-12-12): Monte Carlo predictives from noise that a depth flow admits, against the same noise on the ViT.

Noise families, all at 1x FLOPs per pass (12 Euler steps):
  dp:p     stochastic depth with rate p on both branches (the discrete noise; rescaled by 1/(1-p))
  clk:a    clock jitter: block k is evaluated at time (k + e_k)/12, e_k ~ U(-a, a): only a depth-continuous field has it
  mul:s    multiplicative Brownian noise on the velocity: dx = F (dt + s dW), one scalar W per image
Usage: python mc_noise_pilot.py <out.npz> <S> name=ckpt:family:level ...
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "imagenet_ladder"))
import numpy as np, torch
import compile_flow as cf
from inl_common import OOD_SETS, get_npy, readout, val_split
torch.cuda.set_per_process_memory_fraction(0.12)
dev, K, BS = torch.device("cuda"), 12, 125
out_path, S = sys.argv[1], int(sys.argv[2])
vit = cf.load_models(dev).eval()
sp, rs = val_split(), np.random.default_rng(0)
test = np.sort(rs.choice(sp["test"], 10000, replace=False))
pick = lambda n, m, seed: np.sort(np.random.default_rng(seed).choice(n, m, replace=False))
sets = {"calB": ("val", np.sort(sp["calB"])[::2]), "test": ("val", test[::2]), "shift": ("shift", np.arange(len(get_npy("shift_labels")))[::4]),
        "imagenet_o": ("imagenet_o", np.arange(2000)), "dtd": ("dtd", pick(len(get_npy("dtd_labels")), 2000, 1))}


def rollout(net, x, fam, lev):
    B = len(x)
    if fam == "dp": cf.DROPPATH = lev; net.train()
    else: net.eval()
    for k in range(K):
        e = float(np.random.uniform(-lev, lev)) if fam == "clk" else 0.0
        t = min(max((k + e) / K, 0.0), 1.0)
        v = net(x, torch.full((B,), t, device=dev)) / K
        if fam == "mul": v = v * (1 + lev * np.sqrt(K) * torch.randn(B, 1, 1, device=dev))
        x = x + v
    net.eval()
    return x


out = dict(np.load(out_path)) if os.path.exists(out_path) else {}
cache = {}
for spec in sys.argv[3:]:
    name, rest = spec.split("="); ck, fam, lev = rest.split(":"); lev = float(lev)
    if f"{name}_test_p" in out: continue
    if ck not in cache: cache = {ck: cf.load_net(ck, dev).eval().requires_grad_(False)}
    net, t0 = cache[ck], time.time()
    np.random.seed(0); torch.manual_seed(0)
    for s, (src, ix) in sets.items():
        arr, P, H, P1, P4 = get_npy(f"{src}_x0"), [], [], [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(ix), BS):
                x0 = torch.from_numpy(np.asarray(arr[ix[i:i + BS]], dtype=np.float32)).to(dev)
                p = h = 0
                for j in range(S):
                    lp = readout(vit, rollout(net, x0, fam, lev))[1].float().log_softmax(-1)
                    p = p + lp.exp(); h = h - (lp.exp() * lp).sum(-1)
                    if j == 0: P1.append(p.half().cpu().numpy())
                    if j == 3: P4.append((p / 4).half().cpu().numpy())
                P.append((p / S).half().cpu().numpy()); H.append((h / S).cpu().numpy())
        out[f"{name}_{s}_p"], out[f"{name}_{s}_h"], out[f"{name}_{s}_p1"] = np.concatenate(P), np.concatenate(H), np.concatenate(P1)
        if P4: out[f"{name}_{s}_p4"] = np.concatenate(P4)
        out[f"{s}_idx"] = ix
    np.savez(out_path, **out)
    y = {s: np.asarray(get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in ("test", "shift")}
    msg = []
    for s in ("test", "shift"):
        for tag in ("p1", "p4", "p"):
            if f"{name}_{s}_{tag}" in out:
                q = out[f"{name}_{s}_{tag}"].astype(np.float64); q /= q.sum(1, keepdims=True)
                msg.append(f"{s}/{tag} {100*(q.argmax(1)==y[s]).mean():.2f} {-np.log(np.clip(q[np.arange(len(q)), y[s]],1e-8,1)).mean():.4f}")
    print(f"{name} {time.time()-t0:.0f}s | " + " | ".join(msg), flush=True)
print("MC_NOISE_DONE")
