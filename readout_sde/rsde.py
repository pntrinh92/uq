"""Readout SDE on any timm ViT with a class token (2026-12-13).

The patch tokens follow the pretrained network once (frozen environment); S copies of the class token are re-run through
the same blocks, reading the cached patch keys / values, with a Markov kernel after every block. Predictions are averaged.

Kernels (joined by '+'; optional block range ':lo-hi', 1-based, after which block the kernel acts; default 1..depth-1):
  ou:s      exact Ornstein-Uhlenbeck step that leaves N(mu_k, Sigma_k) invariant (training moments of the class token)
  add:s     the same noise without the restoring drift;        shr:s  the same drift without the noise
  jump:r    with probability r the token is replaced by the token of a random training image at the same depth
  boot:a    Gamma(a) weights on the patches as evidence, tied over depth (Bayesian bootstrap of the token measure)
  G:gamma   like ou but with the rate given per unit depth: s_k = sqrt(1 - exp(-2 gamma / depth))
Baselines: base (plain network), mcd:p:S (MC dropout at rate p, all tokens), flip (average with the mirrored image)
Every metric is also reported after temperature scaling fitted on calB.

Usage: python rsde.py MODEL TAG cfg... [--S 64] [--sets calB,test,v2,sketch,r,a,c,imagenet_o,dtd] [--n 0 (per-set cap)]
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F, timm
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

U8 = "/data/trinhpn/bench/u8"; OUT = "/data/trinhpn/uq_ckpt/imagenet/rsde"; dev = torch.device("cuda")
amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)


class Readout:
    def __init__(s, name, bs=100):
        s.vit = timm.create_model(name, pretrained=True).to(dev).eval(); cfg = s.vit.pretrained_cfg; s.name, s.bs = name, bs
        s.m = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1); s.sd = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
        s.H = s.vit.blocks[0].attn.num_heads; s.D = s.vit.embed_dim; s.K = len(s.vit.blocks); s.npt = s.vit.num_prefix_tokens
        assert s.vit.global_pool == "token", s.vit.global_pool

    def imgs(s, u8): return (torch.from_numpy(u8).to(dev, non_blocking=True).float() / 255 - s.m) / s.sd

    def embed(s, x): v = s.vit; return v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))

    def qkv(s, blk, x): q, k, v = blk.attn.qkv(blk.norm1(x)).reshape(*x.shape[:-1], 3, s.H, -1).unbind(-3); return blk.attn.q_norm(q), blk.attn.k_norm(k), v

    def head(s, c): v = s.vit; return v.head(v.head_drop(v.fc_norm(v.norm(c)))).float()

    @torch.no_grad()
    def env(s, x, states=False):
        """deterministic pass; returns the cached keys / values of all tokens but the class token, the first class token, logits"""
        with amp():
            x = s.embed(x); c0 = x[:, 0].float(); KV, st = [], []
            for blk in s.vit.blocks:
                q, k, v = s.qkv(blk, x); KV.append((k[:, 1:], v[:, 1:]))
                o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).flatten(-2)
                x = x + blk.ls1(blk.attn.proj(blk.attn.norm(o) if hasattr(blk.attn, "norm") else o)); x = x + blk.ls2(blk.mlp(blk.norm2(x)))
                if states: st.append(x[:, 0].float())
            return KV, c0, s.head(x[:, 0]), (torch.stack(st, 1) if states else None)

    def block(s, k, c, KV, lw=None):
        """block k for the class-token particles c (B, S, D) given the cached patch keys / values"""
        blk = s.vit.blocks[k]; K, V = KV[k]; q, kc, vc = s.qkv(blk, c); z = (s.D // s.H) ** -0.5
        sc = torch.einsum("bshd,bnhd->bhsn", q, K) * z
        if lw is not None: sc[..., -lw.shape[-1]:] = sc[..., -lw.shape[-1]:] + lw[:, None]
        p = torch.cat([(q * kc).sum(-1).transpose(1, 2)[..., None] * z, sc], -1).float().softmax(-1).to(V.dtype)
        o = (torch.einsum("bhsn,bnhd->bshd", p[..., 1:], V) + p[..., :1].transpose(1, 2) * vc).flatten(-2)
        c = c + blk.ls1(blk.attn.proj(blk.attn.norm(o) if hasattr(blk.attn, "norm") else o)); return (c + blk.ls2(blk.mlp(blk.norm2(c)))).float()

    @torch.no_grad()
    def fit(s, n=30000):
        """moments and a bank of class-token states after every block, from training images (cached on disk)"""
        f = f"{OUT}/stats/{s.name.replace('/', '_')}.pt"; a = np.load(f"{U8}/train.npy", mmap_mode="r")[:n]
        if os.path.exists(f): st = torch.load(f, map_location="cpu")
        else:
            st = torch.cat([s.env(s.imgs(np.asarray(a[i:i + s.bs])), True)[3].half().cpu() for i in range(0, len(a), s.bs)]); os.makedirs(os.path.dirname(f), exist_ok=True); torch.save(st, f)
        s.bank = st.to(dev); s.mu, s.L, s.ev = [], [], []
        for k in range(s.K):
            q = s.bank[:, k].double(); m = q.mean(0); q = q - m; l, V = torch.linalg.eigh(q.T @ q / len(q)); l = l.clamp_min(1e-6 * l.mean()); s.mu.append(m.float()); s.L.append((V * l.sqrt()).float()); s.ev.append((l.float(), V.float()))

    @torch.no_grad()
    def particles(s, KV, c0, cfg, S, gen):
        T = {}
        for part in cfg.split("+"):
            f = part.split(":"); T[f[0]] = (float(f[1]),) + (tuple(map(int, f[2].split("-"))) if len(f) > 2 else (1, s.K - 1))
        act = lambda n, k: T[n][0] if n in T and T[n][1] <= k + 1 <= T[n][2] else 0
        c = c0[:, None].expand(-1, S, -1); rn = lambda t: torch.randn(t.shape, device=dev, generator=gen); lw = None
        if "boot" in T: g = torch._standard_gamma(torch.full((len(c), S, KV[0][0].shape[1] - s.npt + 1), T["boot"][0], device=dev), generator=gen).clamp_min(1e-12); lw = (g / g.mean(-1, keepdim=True)).log()
        with amp():
            for k in range(s.K):
                c = s.block(k, c, KV, lw if act("boot", k) else None)
                if k == s.K - 1: break
                mu, L = s.mu[k], s.L[k]
                for nm in ("ou", "G"):
                    if act(nm, k): r = act(nm, k); r = r if nm == "ou" else float(np.sqrt(1 - np.exp(-2 * r / s.K))); c = mu + np.sqrt(1 - r * r) * (c - mu) + r * rn(c) @ L.T
                if act("add", k): c = c + act("add", k) * rn(c) @ L.T
                if act("shr", k): r = act("shr", k); c = mu + np.sqrt(1 - r * r) * (c - mu)
                if act("jump", k):
                    m = torch.rand(c.shape[:2], device=dev, generator=gen) < act("jump", k); j = torch.randint(len(s.bank), c.shape[:2], device=dev, generator=gen); c = torch.where(m[..., None], s.bank[j, k].float(), c)
            return s.head(c).softmax(-1)

    @torch.no_grad()
    def mcd(s, x, p, S, gen):
        out = 0; drops = [m for m in s.vit.modules() if isinstance(m, torch.nn.Dropout)]; old = [m.p for m in drops]
        for m in drops: m.p = p; m.train()
        with amp():
            for _ in range(S): out = out + s.vit(x).float().softmax(-1) / S
        for m, o in zip(drops, old): m.p = o; m.eval()
        return out


def ece(c, r):
    e = 0.0
    for lo in np.arange(15) / 15:
        m = (c > lo) & (c <= lo + 1 / 15)
        if m.any(): e += m.mean() * abs(c[m].mean() - r[m].mean())
    return 100 * e


def aurc(c, r): o = np.argsort(-c, kind="stable"); return 1000 * np.mean(np.cumsum(1 - r[o]) / np.arange(1, len(r) + 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("tag"); ap.add_argument("cfg", nargs="+"); ap.add_argument("--S", type=int, default=64); ap.add_argument("--bs", type=int, default=100)
    ap.add_argument("--sets", default="calB,test,v2,sketch,r,a,c,imagenet_o,dtd"); ap.add_argument("--n", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mem", type=float, default=0.15); a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem); os.makedirs(f"{OUT}/res", exist_ok=True); R = Readout(a.model, a.bs); t0 = time.time(); R.fit(); print(f"{a.model} depth {R.K} dim {R.D} heads {R.H}; stats {time.time()-t0:.0f}s", flush=True)
    gen = torch.Generator(dev).manual_seed(a.seed); torch.manual_seed(a.seed); cfgs = ["base"] + a.cfg; T, rec, meta = {}, {c: {} for c in cfgs}, {}
    for st in a.sets.split(","):
        arr = np.load(f"{U8}/{st}.npy", mmap_mode="r"); mt = dict(np.load(f"{U8}/{st}_meta.npz")); ix = np.arange(len(arr)); ix = ix[:: max(1, len(ix) // a.n)] if a.n else ix
        y = torch.from_numpy(mt["y"][ix]).long(); cm = torch.from_numpy(mt["cmap"]).to(dev) if "cmap" in mt else None; meta[st] = {"y": y.numpy(), **({"cell": mt["cell"][ix]} if "cell" in mt else {})}; acc = {c: [] for c in cfgs}; t0 = time.time()
        for i in range(0, len(ix), a.bs):
            x = R.imgs(np.asarray(arr[ix[i:i + a.bs]])); KV, c0, lg, _ = R.env(x); yb = y[i:i + a.bs].to(dev)
            for c in cfgs:
                q = None
                if c == "base": p = lg.softmax(-1)
                elif c == "flip": p = (lg.softmax(-1) + R.env(x.flip(-1))[2].softmax(-1)) / 2
                elif c.startswith("mcd"): _, pr, S = c.split(":"); p = R.mcd(x, float(pr), int(S), gen)
                else:
                    fl = c.endswith("+flip"); q = R.particles(KV, c0, c[:-5] if fl else c, a.S, gen)
                    if fl: K2, c2, _, _ = R.env(x.flip(-1)); q = torch.cat([q, R.particles(K2, c2, c[:-5], a.S, gen)], 1)
                    p = q.mean(1)
                if cm is not None: p = p[:, cm]; p = p / p.sum(-1, keepdim=True); q = None
                lp = p.clamp_min(1e-12).log()
                if st == "calB": acc[c].append(lp.cpu()); continue
                lt = (lp / T[c]).log_softmax(-1); g = lambda l: l.gather(1, yb.clamp_min(0)[:, None])[:, 0]; e = -(p * lp).sum(-1)
                acc[c].append(torch.stack([lp.argmax(1).float(), -g(lp), lp.max(1).values.exp(), e, -g(lt), lt.max(1).values.exp(), -(lt.exp() * lt).sum(-1), e - (-(q * q.clamp_min(1e-12).log()).sum(-1).mean(1)) if q is not None else 0 * e], 1).cpu())
        for c in cfgs:
            v = torch.cat(acc[c]).double()
            if st == "calB":
                T[c] = float(np.exp(minimize_scalar(lambda t: float(F.cross_entropy(v / np.exp(t), y)), bounds=(-2, 2), method="bounded").x)); lt = (v / T[c]).log_softmax(-1); g = lambda l: l.gather(1, y[:, None])[:, 0]
                v = torch.stack([v.argmax(1).double(), -g(v), v.max(1).values.exp(), -(v.exp() * v).sum(-1), -g(lt), lt.max(1).values.exp(), -(lt.exp() * lt).sum(-1), 0 * g(v)], 1)
            rec[c][st] = v.numpy()
        if st not in ("imagenet_o", "dtd"):
            for c in cfgs: v = rec[c][st]; r = (v[:, 0] == meta[st]["y"]).astype(float); print(f"{st:6s} {c:24s} T {T[c]:.2f} | acc {100*r.mean():.2f} NLL {v[:,1].mean():.4f} ECE {ece(v[:,2], r):.2f} AURC {aurc(v[:,2], r):.1f} | +TS NLL {v[:,4].mean():.4f} ECE {ece(v[:,5], r):.2f}", flush=True)
        else:
            for c in cfgs: h = lambda s, j: rec[c][s][:, j]; au = lambda j: 100 * roc_auc_score(np.r_[np.zeros(len(h("test", j))), np.ones(len(h(st, j)))], np.r_[h("test", j), h(st, j)]); print(f"{st:10s} {c:24s} AUROC entropy {au(3):.1f}  MI {au(7) if rec[c]['test'][:,7].any() else float('nan'):.1f}", flush=True)
        print(f"-- {st} {len(ix)} images {time.time()-t0:.0f}s", flush=True)
    np.savez(f"{OUT}/res/{a.tag}.npz", cfgs=cfgs, T=[T[c] for c in cfgs], **{f"{c}|{st}": rec[c][st].astype(np.float32) for c in cfgs for st in rec[c]}, **{f"meta|{st}|{k}": v for st in meta for k, v in meta[st].items()}); print("DONE", flush=True)


if __name__ == "__main__": main()
