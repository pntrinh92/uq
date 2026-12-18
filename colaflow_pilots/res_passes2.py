"""Single passes of a depth flow on a chosen time grid, cached for ensembles (2026-12-12).

A pass = explicit Euler on the block grid {k/12}, with every block optionally split at fraction u into two steps:
    n12        12 steps (a plain ViT-B/16 pass)            n24:u      24 steps, split at u (default 0.5)
Optional dropout p (after attn.proj, the MLP activation and fc2, as timm's proj_drop_rate) with its own seed.
    n24:u/w    both stages of a split block, combined as x + h [(1-w) v0 + w v1] (w = 1 - u is the plain 24-step Euler pass; every
               (u, w) is exact when the field fits the secant velocity)
Spec: n<12|24>[:u[/w]][@p#seed], e.g.  n12  n24  n24:0.4  n24:0.5/0.25  n12@0.1#0
Usage: python res_passes.py <net>=<ckpt> spec ...        -> $CK/uqnew/passes/<net>_<spec>.npz  (logits fp16 for calB, test, shift, OOD sets)
Images: calB 5k, test 10k, shift 20k and the OOD sets, the same as everywhere else in the project.
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "imagenet_ladder"))
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import OOD_SETS, get_npy, readout, val_split
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("RP_MEM", "0.08")))
dev, K, BS = torch.device("cuda"), 12, int(os.environ.get("RP_BS", "250"))
OUT = "/data/trinhpn/uq_ckpt/imagenet/uqnew/passes"; os.makedirs(OUT, exist_ok=True)
name, ck = sys.argv[1].split("="); vit = cf.load_models(dev).eval(); net = cf.load_net(ck, dev).eval().requires_grad_(False)
sp = val_split(); test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False))
SETS = {"calB": ("val", np.sort(sp["calB"])), "test": ("val", test), "shift": ("shift", np.arange(len(get_npy("shift_labels"))))}
for o in OOD_SETS: SETS[o] = (o, np.arange(len(get_npy(f"{o}_labels"))))


def velocity(x, s, p):
    """F(x, s/12)/12 of the field with weights (1-u) W_k + u W_{k+1}, s = k + u, and dropout rate p"""
    k = int(s); u = s - k; B, N, D = x.shape
    def lin(n, h):
        W, b = net.w[n], net.b[n]
        return F.linear(h, W[k], b[k]) if u == 0 or k == K - 1 else F.linear(h, (1 - u) * W[k] + u * W[k + 1], (1 - u) * b[k] + u * b[k + 1])
    q, ky, v = lin("qkv", net.norm(x)).view(B, N, 3, net.heads, D // net.heads).permute(2, 0, 3, 1, 4)
    a = F.dropout(lin("proj", F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(B, N, D)), p, p > 0); y = x + a
    return a + F.dropout(lin("fc2", F.dropout(F.gelu(lin("fc1", net.norm(y))), p, p > 0)), p, p > 0)


with torch.no_grad():
    for spec in sys.argv[2:]:
        f = f"{OUT}/{name}_{spec.replace(':', 'u').replace('@', '_p').replace('#', '_s').replace('/', 'w')}.npz"
        if os.path.exists(f): continue
        a, _, b = spec.partition("@"); p, seed = (float(b.split("#")[0]), int(b.split("#")[1])) if b else (0.0, 0)
        n, _, u = a[1:].partition(":"); u, _, w2 = u.partition("/"); u = float(u) if u else 0.5; w2 = float(w2) if w2 else 1 - u
        torch.manual_seed(1000 + seed); R, t0 = {}, time.time()
        for s, (src, ix) in SETS.items():
            arr, L = get_npy(f"{src}_x0"), []
            for i in range(0, len(ix), BS):
                x = torch.from_numpy(np.asarray(arr[ix[i:i + BS]], dtype=np.float32)).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    for k in range(K):
                        v0 = velocity(x, k, p)
                        x = x + v0 if n == "12" else x + (1 - w2) * v0 + w2 * velocity(x + u * v0, k + u, p)
                    L.append(readout(vit, x)[1].float().half().cpu().numpy())
            R[s] = np.concatenate(L)
        np.savez(f, **R); y = np.asarray(get_npy("val_labels", mmap=False)[test]); ys = np.asarray(get_npy("shift_labels", mmap=False))
        q = lambda l, y: -np.log(np.clip((lambda e: e / e.sum(1, keepdims=True))(np.exp(l.astype(np.float32) - l.max(1, keepdims=True).astype(np.float32)))[np.arange(len(y)), y], 1e-12, 1)).mean()
        print(f"{name} {spec} | test {100*(R['test'].argmax(1)==y).mean():.2f} {q(R['test'], y):.4f} | shift {100*(R['shift'].argmax(1)==ys).mean():.2f} {q(R['shift'], ys):.4f} | {time.time()-t0:.0f}s", flush=True)
print("PASSES_DONE", flush=True)
