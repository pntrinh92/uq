"""Multi-pass systems (MC dropout, antithetic depth noise, teacher + student pairs) on every evaluation set (2026-12-12).

Fields   name=ckpt[+ckpt..]     12 Euler steps at the block times; the untrained field e12i_init is the ViT itself; + averages weights.
Systems  kind:fields:noise:S    (fields joined by ',', one noise per field joined by ',', or one for all)
    iid    S independent passes, the fields in turn
    anti   passes 2i and 2i+1 are driven by +W and -W; with several fields pass j uses field j mod M (the sign roles alternate between pairs)
    flip   like iid, the odd passes see the mirrored image (test-time augmentation with 2 passes); flipanti: like anti, the odd passes see the mirrored image
    noise  0 | d0.1 (dropout masks) | b0.1 (disjoint dropout masks over the passes) | g0.1 (Gaussian, the diffusion version) | L<tag> (levels learned by learn_noise.py)
Sets     calB test shift imagenet_o dtd noise (cached states)   v2 sketch r a c (official images, bench_eval.py; c: --csub keeps every n-th image)
Per image and for every prefix S' in 1, 2, 4, 8, .. of a system: NLL, confidence, prediction, entropy, expected entropy -> one npz per (system, set, seed).
--probs also keeps the averaged probabilities (fp16, prefixes 1, 2, 4, 8; sets calB, test, shift) in multi/probs, for temperature scaling and Brier scores.
A run skips files on disk. Usage: LADDER=imagenet python bench_multi.py --fields V=.. R=.. --sys iid:V:d0.1:8 anti:V,R:g0.1,g0.05:4 --sets test,shift [--seed 0]
"""
import argparse, os, sys, time
sys.path.insert(0, "/home/ai4life/trinhpn/uq/imagenet_ladder"); sys.path.insert(0, "/home/ai4life/trinhpn/uq/colaflow_pilots")
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import OOD_SETS, embed, get_npy, readout, val_split
ap = argparse.ArgumentParser(); ap.add_argument("--fields", nargs="+", required=True); ap.add_argument("--sys", nargs="+", required=True); ap.add_argument("--sets", default="calB,test,shift,imagenet_o,dtd,noise")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--bs", type=int, default=200); ap.add_argument("--csub", type=int, default=5); ap.add_argument("--mem", type=float, default=0.09); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--probs", action="store_true"); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(a.mem); torch.backends.cuda.matmul.allow_tf32 = True
dev, K, d = torch.device("cuda"), 12, 768; OUT = "/data/trinhpn/uq_ckpt/imagenet/uqnew/multi"; os.makedirs(OUT, exist_ok=True); LEARN = "/data/trinhpn/uq_ckpt/imagenet/uqnew/anti/learned_%s.pt"
vit = cf.load_models(dev).eval(); PRE = (1, 2, 3, 4, 8, 16, 32)


def load_field(spec):
    ns = [cf.load_net(c, dev).eval().requires_grad_(False) for c in spec.split("+")]; o = ns[0]
    assert all(float(n.w["ada"].abs().max()) == 0 for n in ns), "a field with a trained adaLN needs its own forward"
    for grp in ("w", "b"):
        for n, prm in getattr(o, grp).items(): prm.data = sum(getattr(m, grp)[n].data for m in ns) / len(ns)
    return o


FIELD = {f.split("=")[0]: load_field(f.split("=")[1]) for f in a.fields}


_E = vit.patch_embed.proj.weight.detach().double().reshape(d, -1); _U, _S, _V = torch.linalg.svd(_E, full_matrices=False); _r = 700   # mirrored embeddings from the cached ones (rel. error 0.4%)
_M = (_E[:, torch.arange(d, device=dev).view(3, 16, 16).flip(-1).reshape(-1)] @ _V[:_r].T @ torch.diag(1 / _S[:_r]) @ _U[:, :_r].T).float(); _B = (vit.patch_embed.proj.bias.detach() + vit.pos_embed.detach()[:, 1:]).float(); _PERM = torch.arange(196, device=dev).view(14, 14).flip(-1).reshape(-1)


def mirror(x0):
    return torch.cat([x0[:, :1], ((x0[:, 1:] - _B) @ _M.T)[:, _PERM] + _B], 1)


def noise_of(spec, draw, sign, j):
    """-> f(h, k, site): the branch tensor h (B, N, C) of block k times its noise"""
    if spec == "0": return lambda h, k, site: h
    kind, v = spec[0], spec[1:]
    if kind == "d": p = float(v); return lambda h, k, site: F.dropout(h, p, True)
    if kind == "b":
        p = float(v); return lambda h, k, site: h * (((torch.rand_like(h, dtype=torch.float32) + j * p) % 1.0) >= p) / (1 - p)
    if kind == "g":
        p = float(v); al = (p / (1 - p)) ** 0.5; return lambda h, k, site: h * (1 + sign * al * torch.randn_like(h, dtype=torch.float32)).to(h.dtype)
    z = torch.load(LEARN % v, map_location=dev); sig, types = z["sigma"], z["types"]
    def f(h, k, site):
        B, N, C = h.shape; s = 0.0
        for q, t in enumerate(types):
            xi = torch.randn({"tok": (B, N, C), "img": (B, 1, C), "cls": (B, 1, C), "path": (B, 1, 1)}[t], device=dev)
            if t == "cls": xi = torch.cat([xi, torch.zeros(B, N - 1, C, device=dev)], 1)
            s = s + sig[k, site, q] * xi
        return h * (1 + sign * s).to(h.dtype)
    return f


def forward(net, x, nz):
    W, b = net.w, net.b; B, N, _ = x.shape
    for k in range(K):
        q, ky, v = F.linear(net.norm(x), W["qkv"][k], b["qkv"][k]).view(B, N, 3, net.heads, d // net.heads).permute(2, 0, 3, 1, 4)
        o = nz(F.linear(F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(B, N, d), W["proj"][k], b["proj"][k]), k, 0)
        x = x + o + nz(F.linear(nz(F.gelu(F.linear(net.norm(x + o), W["fc1"][k], b["fc1"][k])), k, 1), W["fc2"][k], b["fc2"][k]), k, 2)
    return readout(vit, x)[1].float()


def plan(spec):
    """-> [(field, noise spec, draw, sign, mirrored image)] for every pass"""
    kind, fs, ns, S = spec.split(":"); fs, ns = fs.split(","), ns.split(","); ns = ns * len(fs) if len(ns) == 1 else ns; M, out = len(fs), []
    for j in range(int(S)):
        n = ns[j % M]
        fl = kind.startswith("flip") and j % 2 == 1
        if kind in ("iid", "flip"): out.append((fs[j % M], n, 0 if n[0] == "b" else j, 1.0, fl))
        else: assert kind in ("anti", "flipanti"), kind; out.append((fs[j % M], n, j // 2, (-1.0 if j % 2 else 1.0) * (-1.0 if M > 1 and (j // 2) % 2 else 1.0), fl))
    return out


def batches(name):
    """yields x0 (B, 197, 768) on the GPU; returns labels first"""
    sp = val_split()
    if name in ("calB", "test", "shift") or name in OOD_SETS:
        src = {"calB": "val", "test": "val"}.get(name, name)
        ix = np.sort(sp["calB"]) if name == "calB" else np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False)) if name == "test" else np.arange(len(get_npy(f"{src}_labels")))
        arr = get_npy(f"{src}_x0"); y = np.asarray(get_npy(f"{src}_labels", mmap=False)[ix])
        return y, None, {}, (torch.from_numpy(np.asarray(arr[ix[i:i + a.bs]], dtype=np.float32)).to(dev) for i in range(0, len(ix), a.bs))
    import bench_eval as be
    ds, y, cmap, extra = be.get_set(name)
    if name == "c" and a.csub > 1: keep = np.arange(0, len(y), a.csub); ds = torch.utils.data.Subset(ds, keep.tolist()); y = y[keep]; extra = {"cell": extra["cell"][keep]}
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, num_workers=a.workers, shuffle=False, pin_memory=True, prefetch_factor=4)
    def gen():
        for xb, _ in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16): x = embed(vit, xb.to(dev, non_blocking=True))
            yield x.float()
    return y, cmap, extra, gen()


@torch.no_grad()
def main():
    for name in a.sets.split(","):
        fn = lambda s: f"{OUT}/{s.replace(':', '_').replace(',', '-')}__{name}{'' if name != 'c' or a.csub == 1 else f'_{a.csub}'}__s{a.seed}.npz"; todo = [s for s in a.sys if not os.path.exists(fn(s))]
        if not todo: continue
        y, cmap, extra, it = batches(name); cm = None if cmap is None else torch.as_tensor(cmap, device=dev); plans = {s: plan(s) for s in todo}; t0 = time.time(); n = 0
        rec = {s: {j + 1: {k: [] for k in ("nll", "conf", "pred", "ent", "eent")} for j in range(len(plans[s])) if j + 1 in PRE or j + 1 == len(plans[s])} for s in todo}; keep = a.probs and name in ("calB", "test", "shift"); prob = {s: {j: [] for j in rec[s] if j in (1, 2, 4, 8)} for s in todo}
        for bi, x0 in enumerate(it):
            yb = torch.as_tensor(y[n:n + len(x0)], device=dev).long(); known = int(y.max()) < 1000 and name not in OOD_SETS; cache = {}
            for s in todo:
                P, H = 0.0, 0.0
                for j, (f, nz, draw, sign, fl) in enumerate(plans[s]):
                    key = (f, nz, draw if nz != "0" else 0, sign if nz != "0" else 1.0, j if nz[0] == "b" else 0, fl); p = cache.get(key)
                    if p is None:
                        torch.manual_seed(100003 * (a.seed + 1) + 1009 * draw + 7 * bi)
                        with torch.autocast("cuda", dtype=torch.bfloat16): lg = forward(FIELD[f], mirror(x0) if fl else x0, noise_of(nz, draw, sign, j))
                        p = (lg if cm is None else lg[:, cm]).softmax(-1)
                        if len(cache) < 40: cache[key] = p
                    P = P + p; H = H - (p * p.clamp_min(1e-12).log()).sum(-1)
                    if j + 1 in rec[s]:
                        q = P / (j + 1); r = rec[s][j + 1]; c, pr = q.max(-1); r["conf"].append(c.cpu()); r["pred"].append(pr.short().cpu()); r["ent"].append(-(q * q.clamp_min(1e-12).log()).sum(-1).cpu()); r["eent"].append((H / (j + 1)).cpu())
                        if keep and j + 1 in prob[s]: prob[s][j + 1].append(q.half().cpu())
                        r["nll"].append((-q.gather(1, yb[:, None])[:, 0].clamp_min(1e-12).log()).cpu() if known else torch.zeros(len(q)))
            n += len(x0)
            if bi % 100 == 99: print(f"  {name}: {n}/{len(y)}, {time.time()-t0:.0f}s", flush=True)
        for s in todo:
            if keep: os.makedirs(f"{OUT}/probs", exist_ok=True); np.savez(f"{OUT}/probs/{os.path.basename(fn(s))}", y=y, **{f"p_{S}": torch.cat(v).numpy() for S, v in prob[s].items()})
            np.savez(fn(s), y=y, S=np.array(sorted(rec[s])), **extra, **{f"{k}_{S}": torch.cat(v).numpy() for S, r in rec[s].items() for k, v in r.items()})
            if name not in OOD_SETS: print(f"{name:6s} seed {a.seed} {s:34s} " + " | ".join(f"S{S} {100*float((torch.cat(r['pred']).numpy()==y).mean()):.2f} {float(torch.cat(r['nll']).mean()):.4f}" for S, r in sorted(rec[s].items())), flush=True)
        print(f"{name}: {len(y)} images, {len(todo)} systems, {time.time()-t0:.0f}s", flush=True)
    print("MULTI_DONE", flush=True)


main()
