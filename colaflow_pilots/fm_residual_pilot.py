"""Pilot (2026-12-12): is the test-time flow-matching residual of a compiled field an epistemic signal?

For an input x0 the teacher ViT gives its block states s_0..s_12. On the secant x_u = s_k + u (s_{k+1} - s_k) the target
velocity is v_k = 12 (s_{k+1} - s_k), known without labels, so the training loss of the compiled field can be evaluated at
test time: r(k, u) = F(x_u, (k + u)/12) - v_k. Compared with teacher-only signals (state s_k, velocity v_k) under the same
Gaussian scores. Per signal and block: Mahalanobis of the CLS vector, of the patch mean, and the token average.

Usage: python fm_residual_pilot.py <out.npz> name=ckpt ...     (needs the CoDeS env, see run header in DEPTH_STRAIGHTENING.md)
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "imagenet_ladder"))
import numpy as np, torch
from compile_flow import euler_rollout, load_models, load_net, teacher_states
from inl_common import OOD_SETS, get_npy, readout, val_split
torch.cuda.set_per_process_memory_fraction(0.2)
dev, K = torch.device("cuda"), 12
US = [float(v) for v in os.environ.get("FR_U", "0,0.25,0.5,0.75").split(",")]
N_FIT, BS = int(os.environ.get("FR_FIT", "20000")), 64
out_path, nets = sys.argv[1], dict(a.split("=") for a in sys.argv[2:])
vit = load_models(dev).eval()
F = {n: load_net(p, dev).eval().requires_grad_(False) for n, p in nets.items()}
ref = next(iter(F.values())); SIG = ref.v_sigma.clone()
types = ["state", "vel"] + [f"{n}@{u:g}" for n in F for u in US]
T = len(types)


def signals(x0):
    """list over (type, k) of (B, 197, 768) signals, plus teacher logits"""
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)   # networks only: the statistics must stay in float32
    with amp():
        s = [a.float() for a in teacher_states(vit, x0)]
    for k in range(K):
        d = s[k + 1] - s[k]
        yield 0, k, s[k + 1]
        yield 1, k, K * d / SIG[k]
        j = 2
        for net in F.values():
            for u in US:
                with amp():
                    v = net(s[k] + u * d, torch.full((len(x0),), (k + u) / K, device=dev)).float()
                yield j, k, (v - K * d) / SIG[k]
                j += 1


def batches(arr, ix):
    for i in range(0, len(ix), BS):
        yield i, torch.from_numpy(np.asarray(arr[ix[i:i + BS]], dtype=np.float32)).to(dev)


with torch.no_grad():
    d = 768
    m = torch.zeros(3, T, K, d, device=dev, dtype=torch.float64)
    c = torch.zeros(3, T, K, d, d, device=dev, dtype=torch.float32)
    cnt = [0, 0, 0]
    tr = get_npy("train_x0"); ix = np.sort(np.random.default_rng(11).choice(len(tr), N_FIT, replace=False)); t0 = time.time()
    for i, x0 in batches(tr, ix):
        for j, k, r in signals(x0):
            for a, z in enumerate((r[:, 0], r[:, 1:].mean(1), r[:, 1:].reshape(-1, d))):
                m[a, j, k] += z.double().sum(0); c[a, j, k] += z.T @ z / len(ix) / (196 if a == 2 else 1)
                if j == 0 and k == 0: cnt[a] += len(z)
        if i % (BS * 50) == 0: print("fit", i, f"{time.time()-t0:.0f}s", flush=True)
    m = (m / torch.tensor(cnt, device=dev)[:, None, None, None]).float()
    W = torch.empty_like(c)
    for a in range(3):
        for j in range(T):
            for k in range(K):
                C = (c[a, j, k] - torch.outer(m[a, j, k], m[a, j, k])).double()
                C += 1e-3 * C.diagonal().mean() * torch.eye(d, device=dev)
                L = torch.linalg.cholesky(C)
                W[a, j, k] = torch.linalg.solve_triangular(L, torch.eye(d, device=dev, dtype=torch.float64), upper=False).float()
    del c
    sp = val_split()
    sets = {"fit2": ("train", np.sort(np.random.default_rng(12).choice(np.setdiff1d(np.arange(len(tr)), ix), 5000, replace=False))),
            "calB": ("val", np.sort(sp["calB"])),
            "test": ("val", np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False))),
            "shift": ("shift", np.arange(len(get_npy("shift_labels"))))}
    sets.update({o: (o, np.arange(len(get_npy(f"{o}_labels")))) for o in OOD_SETS})
    out = {"types": np.array(types)}
    for name, (src, ix) in sets.items():
        arr, M, E = get_npy(f"{src}_x0"), np.zeros((len(ix), 3, T, K), np.float32), np.zeros((len(ix), 2, T, K), np.float32)
        for i, x0 in batches(arr, ix):
            n = len(x0)
            MM, EE = torch.zeros(n, 3, T, K, device=dev), torch.zeros(n, 2, T, K, device=dev)
            for j, k, r in signals(x0):
                z = r[:, 0]; MM[:, 0, j, k] = (((z - m[0, j, k]) @ W[0, j, k].T) ** 2).sum(1)
                z = r[:, 1:].mean(1); MM[:, 1, j, k] = (((z - m[1, j, k]) @ W[1, j, k].T) ** 2).sum(1)
                MM[:, 2, j, k] = (((r[:, 1:] - m[2, j, k]) @ W[2, j, k].T) ** 2).sum(2).mean(1)
                EE[:, 0, j, k] = (r[:, 0] ** 2).mean(1); EE[:, 1, j, k] = (r[:, 1:] ** 2).mean((1, 2))
            M[i:i + n], E[i:i + n] = MM.cpu().numpy(), EE.cpu().numpy()
        out[f"{name}_M"], out[f"{name}_E"] = M, E
        np.savez(out_path, **out); print(name, len(ix), f"{time.time()-t0:.0f}s", flush=True)
print("FM_RESIDUAL_DONE")
