"""Thermalized readout: the class token of a pretrained ViT as a Langevin particle held, depth by depth, at the training
law of its own state (2026-12-15). Successor of rsde.py (kept unchanged for the runs already made with it).

  fit:  python rsde2.py fit MODEL [MODEL ...]
        one pass over all 100,234 images of the 23 local ImageNet train shards; per depth k (after block k; depth K is the
        pre-logit feature z): class counts, class sums, scatter -> class means m_kz, within-class covariance W_k, global
        mean / covariance; z of every image (KNN baseline); E[p p^T], E[p] (last-layer Laplace baseline).
  run:  python rsde2.py run MODEL TAG cfg ... [--S 64] [--sets ...]

Kernels after block k (k < K-1), joined by '+', optional third field = blocks (1-based) after which the kernel acts:
'lo-hi', 'lo-hi/m' (every m-th), 'j' (one block), 'i,j,k' (list); default all blocks 1..K-1. Option 'n:S' = particles.
  ou:s    exact OU step leaving N(mu_k, Sigma_k) invariant;        G:g    the same, s_k = sqrt(1 - exp(-2 g / K))
  Gam:R   the same with total rate R = sum_k gamma_k spread evenly over the kernels that act (a_k = exp(-R / n_kernels))
  opt:R   the optimal schedule of THEORY.md Thm 7 at total rate R: free layers of K / (R + 2) blocks at both ends, constant
          rate (R + 2) / K between (a_k = exp(-integral of the rate over block k))
  gm:s    exact Gibbs step leaving the class mixture (1/C) sum_z N(m_kz, W_k) invariant: z ~ p_k(z | c), then the OU
          step of component z (mean m_kz, covariance W_k);          gmG:g  the same with a rate per unit depth
  aou:s   state-dependent thermostat: the SDE dw = [grad D - D w] dt + sqrt(2 D) dW in whitened coordinates
          w = Sigma_k^-1/2 (c - mu_k) over one block of OU time -log sqrt(1 - s^2), with D(w) = 1 + kap softplus(zeta - z0),
          zeta = (|w|^2 - E_ID|w|^2) / sd_ID |w|^2 (training tokens); the Ito term grad D keeps N(mu_k, Sigma_k) invariant
          for every D. nsub frozen-coefficient sub-steps per block.   options kap:k (2), z0:z (1), nsub:n (8)
  add:s / shr:s  noise without friction / friction without noise (ablations); tau:t  posterior temperature in gm (ablation)
Baselines: base, flip, mcd:p:S, lla (KFAC last-layer Laplace, prior precision chosen on calB), ens3 (three in21k ViT-Bs);
'+flip' after a particle config also runs the mirrored image.
Per image: predictive = particle mean; entropy, MI; heat = sum_k [U_k(c-) - U_k(c+)] under the Gaussian (heat_g) and the
mixture (heat_m) potentials, particle mean. Plain-pass OOD baselines: MSP, energy, max logit, Mahalanobis and relative
Mahalanobis on z, mixture potential at every depth, KNN on z (k = 50, cosine, 100k training images), ViM, GEN.
OOD sets: env OOD_SETS (default imagenet_o,dtd); sets missing from U8 are read from U8_OOD.
"""
import argparse, glob, io, os, sys, time
import numpy as np, torch, torch.nn.functional as F, timm
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

U8 = "/data/trinhpn/bench/u8"; OUT = os.environ.get("RSDE_OUT", "/ephemeral/trinhpn_uq/rsde"); IMAGENET = "/data/trinhpn/imagenet-1k/data"
dev = torch.device("cuda"); amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16); N_TRAIN = 1281167
LOADER, OOD_SETS = None, tuple(os.environ.get("OOD_SETS", "imagenet_o,dtd").split(","))
U8_OOD = "/ephemeral/trinhpn_uq/u8_ood"   # OpenOOD v1.5 ImageNet OOD sets (cache_ood.py)
ENS3 = ["vit_base_patch16_224.orig_in21k_ft_in1k", "vit_base_patch16_224.augreg_in21k_ft_in1k", "vit_base_patch16_224.augreg2_in21k_ft_in1k"]


def decode(b):
    from PIL import Image
    img = Image.open(io.BytesIO(b)).convert("RGB"); w, h = img.size; s = 248 / min(w, h)
    img = img.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC); w, h = img.size; l, t = (w - 224) // 2, (h - 224) // 2
    return np.asarray(img.crop((l, t, l + 224, t + 224)), dtype=np.uint8).transpose(2, 0, 1).copy()


class Bytes(torch.utils.data.Dataset):
    def __init__(s, items, y): s.items, s.y = items, y
    def __len__(s): return len(s.items)
    def __getitem__(s, i): return torch.from_numpy(decode(s.items[i])), int(s.y[i])


class Readout:
    def __init__(s, name, bs=100):
        s.vit = timm.create_model(name, pretrained=True).to(dev).eval(); cfg = s.vit.pretrained_cfg; s.name, s.bs = name, bs
        s.m = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1); s.sd = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
        s.H = s.vit.blocks[0].attn.num_heads; s.D = s.vit.embed_dim; s.K = len(s.vit.blocks); s.npt = s.vit.num_prefix_tokens
        assert s.vit.global_pool == "token", s.vit.global_pool

    def imgs(s, u8): return (torch.as_tensor(u8).to(dev, non_blocking=True).float() / 255 - s.m) / s.sd
    def embed(s, x): v = s.vit; return v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))
    def qkv(s, blk, x): q, k, v = blk.attn.qkv(blk.norm1(x)).reshape(*x.shape[:-1], 3, s.H, -1).unbind(-3); return blk.attn.q_norm(q), blk.attn.k_norm(k), v
    def feat(s, c): v = s.vit; return v.fc_norm(v.norm(c))
    def head(s, c): return s.vit.head(s.feat(c)).float()
    def proj(s, blk, o): return blk.attn.proj(blk.attn.norm(o) if hasattr(blk.attn, "norm") else o)

    @torch.no_grad()
    def env(s, x):
        """plain pass: cached keys / values of all tokens but the class token, first class token, class token after every
        block (B, K, D), pre-logit feature z, logits"""
        with amp():
            x = s.embed(x); c0 = x[:, 0].float(); KV, st = [], []
            for blk in s.vit.blocks:
                q, k, v = s.qkv(blk, x); KV.append((k[:, 1:], v[:, 1:]))
                o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).flatten(-2)
                x = x + blk.ls1(s.proj(blk, o)); x = x + blk.ls2(blk.mlp(blk.norm2(x))); st.append(x[:, 0].float())
            z = s.feat(x[:, 0]).float(); return KV, c0, torch.stack(st, 1), z, s.vit.head(z).float()

    def block(s, k, c, KV):
        blk = s.vit.blocks[k]; K, V = KV[k]; q, kc, vc = s.qkv(blk, c); sc = (s.D // s.H) ** -0.5
        p = torch.cat([(q * kc).sum(-1).transpose(1, 2)[..., None] * sc, torch.einsum("bshd,bnhd->bhsn", q, K) * sc], -1).float().softmax(-1).to(V.dtype)
        o = (torch.einsum("bhsn,bnhd->bshd", p[..., 1:], V) + p[..., :1].transpose(1, 2) * vc).flatten(-2)
        c = c + blk.ls1(s.proj(blk, o)); return (c + blk.ls2(blk.mlp(blk.norm2(c)))).float()

    # ------------------------------------------------------------------ equilibrium laws of the readout state
    def stats_path(s): return f"{OUT}/stats/{s.name}.pt"

    def load_laws(s, floor=1e-3):
        """per depth: Gaussian law (mu, Sigma^1/2, Sigma^-1/2) and class mixture (means, W^1/2, W^-1/2, whitened means, half norms)"""
        st = torch.load(s.stats_path(), map_location="cpu"); N = st["N"]; n = st["n"].double(); s.st = st; s.G, s.Mx = [], []
        for k in range(s.K + 1):
            su, sc = st["sums"][k].double(), st["scat"][k].double(); mu = su.sum(0) / N; Sg = sc / N - torch.outer(mu, mu)
            m = su / n.clamp_min(1)[:, None]; W = (sc - (m.T * n) @ m) / N
            out = []
            for C in (Sg, W):
                l, V = torch.linalg.eigh(C); l = l.clamp_min(floor * l.mean()); out.append(((V * l.sqrt()).float().to(dev), (V / l.sqrt()).float().to(dev)))
            (Lg, Pg), (Lw, Pw) = out; Mt = ((m - mu) .float().to(dev)) @ Pw
            s.G.append((mu.float().to(dev), Lg, Pg)); s.Mx.append((m.float().to(dev), Lw, Pw, Mt, 0.5 * (Mt ** 2).sum(-1)))
        return st

    def load_stats(s, floor=1e-3):
        st = s.load_laws(floor); s.zbank = F.normalize(st["z"].float(), dim=-1).half().to(dev)
        tr = np.load(f"{U8}/train.npy", mmap_mode="r"); Ms = []
        for i in range(0, 5000, s.bs):
            sts = s.env(s.imgs(np.asarray(tr[i:i + s.bs])))[2]; Ms.append(torch.stack([2 * s.Ug(k, sts[:, k]) for k in range(s.K)], 1))
        Ms = torch.cat(Ms); s.Mmean, s.Msd = Ms.mean(0), Ms.std(0)
        # ViM (Wang et al. 2022): residual of z - u off the principal subspace of training features, u = -W^+ b
        W, b = s.vit.head.weight.float(), s.vit.head.bias.float(); u = -torch.linalg.pinv(W) @ b; Z = st["z"].float().to(dev) - u
        dim = 1000 if s.D >= 2048 else 512 if s.D >= 768 else s.D // 2; ev, V = torch.linalg.eigh(Z.T @ Z / len(Z)); R = V[:, : s.D - dim]
        ml = torch.cat([((Z[i:i + 8192] + u) @ W.T + b).max(-1).values for i in range(0, len(Z), 8192)])
        s.vim = (u, R, float(ml.mean() / (Z @ R).norm(dim=-1).mean())); del Z

    def Ug(s, k, c): mu, _, P = s.G[k]; return 0.5 * (((c - mu) @ P) ** 2).sum(-1)

    def mix(s, k, c):
        """whitened state, component logits (log N(c; m_z, W) up to a common term), mixture potential U = -log p_k(c)"""
        mu, _, _ = s.G[k]; m, Lw, Pw, Mt, hn = s.Mx[k]; ct = (c - mu) @ Pw; lg = ct @ Mt.T - hn
        return ct, lg, 0.5 * (ct ** 2).sum(-1) - lg.logsumexp(-1)

    def depths(s, spec):
        """1-based blocks after which a kernel acts: default 1..K-1; 'lo-hi' range, 'lo-hi/m' every m-th block, 'j' one
        block, 'i,j,k' a list"""
        if spec is None: return set(range(1, s.K))
        if "," in spec: return set(map(int, spec.split(",")))
        r, _, m = spec.partition("/"); lo, hi = map(int, r.split("-")) if "-" in r else (int(r), int(r)); return set(range(lo, hi + 1, int(m or 1)))

    @torch.no_grad()
    def particles(s, KV, c0, cfg, S, gen):
        T = {}
        for part in cfg.split("+"):
            f = part.split(":"); T[f[0]] = (float(f[1]), s.depths(f[2] if len(f) > 2 else None))
        act = lambda n, k: T[n][0] if n in T and k + 1 in T[n][1] else 0

        def rate(v, nm, k=None):   # ou/gm: s per kernel; G/gmG: rate v per unit depth; Gam: total rate v over the kernels that act
            if nm in ("G", "gmG"): return float(np.sqrt(1 - np.exp(-2 * v / s.K)))
            if nm == "Gam": return float(np.sqrt(1 - np.exp(-2 * v / len(T[nm][1] & set(range(1, s.K))))))
            if nm == "opt":   # THEORY.md Thm 7: no friction on [0, t1] and [K - t1, K], rate (v + 2) / K between, t1 = K / (v + 2);
                t1 = s.K / (v + 2); ov = max(0.0, min(k + 1, s.K - t1) - max(k, t1))      # the kernel after block k+1 carries (k, k+1]
                return float(np.sqrt(1 - np.exp(-2 * (v + 2) / s.K * ov)))
            return v
        S = int(T["n"][0]) if "n" in T else S
        c = c0[:, None].expand(-1, S, -1).float(); rn = lambda t: torch.randn(t.shape, device=dev, generator=gen); hg = hm = 0.0; tau = T.get("tau", (1.0,))[0]
        with amp():
            for k in range(s.K):
                c = s.block(k, c, KV)
                if k == s.K - 1: break
                c_ = c
                for nm in ("ou", "G", "Gam", "opt"):
                    r = rate(act(nm, k), nm, k) if act(nm, k) else 0
                    if r > 0: mu, L, _ = s.G[k]; c = mu + np.sqrt(1 - r * r) * (c - mu) + r * rn(c) @ L.T
                for nm in ("gm", "gmG"):
                    if act(nm, k):
                        r = rate(act(nm, k), nm); m, Lw = s.Mx[k][:2]; _, lg, _ = s.mix(k, c.float()); u = torch.rand(lg.shape, device=dev, generator=gen)
                        z = (lg / tau - (-(u.clamp_min(1e-20)).log()).log()).argmax(-1); mz = m[z]; c = mz + np.sqrt(1 - r * r) * (c - mz) + r * rn(c) @ Lw.T
                if act("aou", k):
                    r = act("aou", k); kap, z0, ns = T.get("kap", (2.0,))[0], T.get("z0", (1.0,))[0], int(T.get("nsub", (8,))[0]); mu, L, P = s.G[k]
                    w = (c.float() - mu) @ P; dt = -np.log(np.sqrt(1 - r * r)) / ns; mm, sd = float(s.Mmean[k]), float(s.Msd[k])
                    for _ in range(ns):
                        zeta = ((w * w).sum(-1, keepdim=True) - mm) / sd; D = 1 + kap * F.softplus(zeta - z0); gD = kap * torch.sigmoid(zeta - z0) * 2 * w / sd
                        e = torch.exp(-D * dt); w = e * w + gD * dt + (1 - e * e).sqrt() * rn(w)
                    c = mu + w @ L.T
                if act("add", k): mu, L, _ = s.G[k]; c = c + act("add", k) * rn(c) @ L.T
                if act("shr", k): r = act("shr", k); mu = s.G[k][0]; c = mu + np.sqrt(1 - r * r) * (c - mu)
                if c is not c_:
                    c, c_ = c.float(), c_.float(); hg = hg + s.Ug(k, c_) - s.Ug(k, c); hm = hm + s.mix(k, c_)[2] - s.mix(k, c)[2]
            zf = s.feat(c).float(); p = s.vit.head(zf).float().softmax(-1)
        z0 = torch.zeros(p.shape[:2], device=dev); hg = hg if torch.is_tensor(hg) else z0; hm = hm if torch.is_tensor(hm) else z0
        uK_g, uK_m = s.Ug(s.K, zf), s.mix(s.K, zf)[2]
        return p, hg.mean(1), hm.mean(1), (uK_g + hg).mean(1), (uK_m + hm).mean(1)

    @torch.no_grad()
    def mcd(s, x, p, S):
        out = 0; drops = [m for m in s.vit.modules() if isinstance(m, torch.nn.Dropout)]; old = [m.p for m in drops]
        for m in drops: m.p = p; m.train()
        with amp():
            for _ in range(S): out = out + s.vit(x).float().softmax(-1) / S
        for m, o in zip(drops, old): m.p = o; m.eval()
        return out

    # ------------------------------------------------------------------ last-layer Laplace (KFAC), prior precision on calB
    def lla_setup(s, lam):
        st = s.st; N = st["N"]; K = s.K; su, sc = st["sums"][K].double().sum(0), st["scat"][K].double()
        A = torch.zeros(s.D + 1, s.D + 1, dtype=torch.float64); A[:s.D, :s.D] = sc / N; A[:s.D, s.D] = A[s.D, :s.D] = su / N; A[s.D, s.D] = 1
        G = torch.diag(st["psum"].double() / N) - st["pp"].double() / N; r = np.sqrt(N_TRAIN); I = lambda n: torch.eye(n, dtype=torch.float64)
        Ai = torch.linalg.inv(r * A + np.sqrt(lam) * I(s.D + 1)); Gi = torch.linalg.inv(r * G + np.sqrt(lam) * I(len(G))); Gi = (Gi + Gi.T) / 2
        s.lla = (Ai.float().to(dev), torch.linalg.cholesky(Gi).float().to(dev))

    def lla_pred(s, z, lg, S, gen):
        Ai, LG = s.lla; zt = torch.cat([z, torch.ones_like(z[:, :1])], 1); v = ((zt @ Ai) * zt).sum(-1).clamp_min(0)
        e = torch.randn(len(z), S, lg.shape[-1], device=dev, generator=gen) @ LG.T
        return (lg[:, None] + v.sqrt()[:, None, None] * e).softmax(-1).mean(1)


@torch.no_grad()
def fit(models, bs=int(os.environ.get("FIT_BS", "250"))):
    import pyarrow.parquet as pq
    items, ys = [], []
    for f in sorted(glob.glob(f"{IMAGENET}/train-*.parquet")):
        t = pq.read_table(f, columns=["image", "label"]); items += [d["bytes"] for d in t.column("image").to_pylist()]; ys += t.column("label").to_pylist()
    y_all = np.array(ys); print(f"train images {len(items)}", flush=True)
    dl = torch.utils.data.DataLoader(Bytes(items, y_all), batch_size=bs, num_workers=32, shuffle=False, pin_memory=True, prefetch_factor=4)
    Rs = [Readout(m) for m in models]; K1 = [R.K + 1 for R in Rs]
    acc = [dict(sums=torch.zeros(k1, 1000, R.D, dtype=torch.float64, device=dev), scat=torch.zeros(k1, R.D, R.D, dtype=torch.float64, device=dev),
                pp=torch.zeros(1000, 1000, dtype=torch.float64, device=dev), psum=torch.zeros(1000, dtype=torch.float64, device=dev), z=[]) for R, k1 in zip(Rs, K1)]
    t0, n = time.time(), 0
    for xb, yb in dl:
        yb = yb.to(dev); n += len(yb)
        for R, a in zip(Rs, acc):
            _, _, st, z, lg = R.env(R.imgs(xb)); allc = torch.cat([st, z[:, None]], 1).double()
            for k in range(allc.shape[1]): a["sums"][k].index_add_(0, yb, allc[:, k]); a["scat"][k] += allc[:, k].T @ allc[:, k]
            p = lg.double().softmax(-1); a["pp"] += p.T @ p; a["psum"] += p.sum(0); a["z"].append(z.half().cpu())
        if n % 10000 < bs: print(f"  {n} images {time.time()-t0:.0f}s", flush=True)
    cnt = torch.from_numpy(np.bincount(y_all, minlength=1000))
    for R, a in zip(Rs, acc):
        torch.save({"N": n, "n": cnt, "sums": a["sums"].cpu(), "scat": a["scat"].cpu(), "pp": a["pp"].cpu(), "psum": a["psum"].cpu(), "z": torch.cat(a["z"]), "y": torch.from_numpy(y_all)}, R.stats_path())
        print("saved", R.stats_path(), flush=True)


def ece(c, r):
    e = 0.0
    for lo in np.arange(15) / 15:
        m = (c > lo) & (c <= lo + 1 / 15)
        if m.any(): e += m.mean() * abs(c[m].mean() - r[m].mean())
    return 100 * e


def aurc(c, r): o = np.argsort(-c, kind="stable"); return 1000 * np.mean(np.cumsum(1 - r[o]) / np.arange(1, len(r) + 1))


def ood(si, so):
    """AUROC and FPR at 95% TPR (OOD positive, higher score = more OOD)"""
    au = 100 * roc_auc_score(np.r_[np.zeros(len(si)), np.ones(len(so))], np.r_[si, so]); thr = np.percentile(so, 5); return au, 100 * (si >= thr).mean()


@torch.no_grad()
def run(a):
    torch.cuda.set_per_process_memory_fraction(a.mem); R = Readout(a.model, a.bs); R.load_stats(); gen = torch.Generator(dev).manual_seed(a.seed)
    cfgs = ["base"] + a.cfg; extra = {}
    if "ens3" in cfgs: extra = {m: timm.create_model(m, pretrained=True).to(dev).eval() for m in ENS3 if m != a.model}
    src = lambda st: U8 if os.path.exists(f"{U8}/{st}.npy") else U8_OOD
    load = LOADER or (lambda st: (np.load(f"{src(st)}/{st}.npy", mmap_mode="r"), dict(np.load(f"{src(st)}/{st}_meta.npz"))))
    if "lla" in cfgs:   # prior precision by calB NLL
        arr, mt = load("calB"); Z, LG = [], []
        for i in range(0, len(arr), a.bs): _, _, _, z, lg = R.env(R.imgs(np.asarray(arr[i:i + a.bs]))); Z.append(z); LG.append(lg)
        Z, LG, y = torch.cat(Z), torch.cat(LG), torch.from_numpy(mt["y"]).long().to(dev); best = None
        for lam in 10.0 ** np.arange(-2, 9):
            R.lla_setup(lam); g = torch.Generator(dev).manual_seed(0); nll = float(sum(F.nll_loss(R.lla_pred(Z[i:i + 500], LG[i:i + 500], 32, g).clamp_min(1e-12).log(), y[i:i + 500], reduction="sum") for i in range(0, len(Z), 500))) / len(Z)
            print(f"lla lambda {lam:.0e} calB NLL {nll:.4f}", flush=True); best = min(best or (nll, lam), (nll, lam))
        R.lla_setup(best[1]); print(f"lla prior precision {best[1]:.0e}", flush=True)
    T, rec = {}, {c: {} for c in cfgs}; ymeta = {}
    for st in a.sets.split(","):
        arr, mt = load(st); ix = np.arange(len(arr)); ix = ix[:: max(1, len(ix) // a.n)] if a.n else ix; y = torch.from_numpy(mt["y"][ix]).long(); ymeta[st] = mt["y"][ix]
        cm = torch.from_numpy(mt["cmap"]).to(dev) if "cmap" in mt else None; acc = {c: [] for c in cfgs}; t0 = time.time()
        for i in range(0, len(ix), a.bs):
            x = R.imgs(np.asarray(arr[ix[i:i + a.bs]])); KV, c0, sts, z, lg = R.env(x); yb = y[i:i + a.bs].to(dev); B = len(yb)
            for c in cfgs:
                q, cols = None, {}
                if c == "base":
                    p = lg.softmax(-1); um = torch.stack([R.mix(k, (sts[:, k] if k < R.K else z))[2] for k in range(R.K + 1)], 1); ug = torch.stack([R.Ug(k, (sts[:, k] if k < R.K else z)) for k in range(R.K + 1)], 1)
                    ct, lgm, _ = R.mix(R.K, z); mz = (ct ** 2).sum(-1) - 2 * lgm.max(-1).values; mg = 2 * R.Ug(R.K, z)
                    knn = -(F.normalize(z, dim=-1).half() @ R.zbank.T).float().topk(50, -1).values[:, -1]
                    ps = lg.softmax(-1).topk(min(100, lg.shape[-1]), -1).values; cols = dict(gen=(ps ** 0.1 * (1 - ps) ** 0.1).sum(-1))
                    if hasattr(R, "vim"): u, Rv, al = R.vim; cols["vim"] = al * ((z - u) @ Rv).norm(dim=-1) - lg.logsumexp(-1)
                    cols.update(energy=-lg.logsumexp(-1), maxlogit=-lg.max(-1).values, maha=mz, rmaha=mz - mg, umsum=um[:, :R.K].sum(1), knn=knn, **{f"um{k}": um[:, k] for k in range(R.K + 1)}, **{f"ug{k}": ug[:, k] for k in range(R.K + 1)})
                elif c == "flip": p = (lg.softmax(-1) + R.env(x.flip(-1))[4].softmax(-1)) / 2
                elif c.startswith("mcd"): _, pr, S = c.split(":"); p = R.mcd(x, float(pr), int(S))
                elif c == "lla": p = R.lla_pred(z, lg, a.S, gen)
                elif c == "ens3":
                    with amp(): p = (lg.softmax(-1) + sum(m(x).float().softmax(-1) for m in extra.values())) / (1 + len(extra))
                else:
                    fl = c.endswith("+flip"); q, hg, hm, wg, wm = R.particles(KV, c0, c[:-5] if fl else c, a.S, gen)
                    if fl:
                        K2, c2 = R.env(x.flip(-1))[:2]; q2, hg2, hm2, wg2, wm2 = R.particles(K2, c2, c[:-5], a.S, gen)
                        q = torch.cat([q, q2], 1); hg, hm, wg, wm = (hg + hg2) / 2, (hm + hm2) / 2, (wg + wg2) / 2, (wm + wm2) / 2
                    p = q.mean(1); cols = dict(heat_g=hg, heat_m=hm, work_g=wg, work_m=wm)
                if cm is not None: p = p[:, cm]; p = p / p.sum(-1, keepdim=True); q = None if q is None else q[..., cm] / q[..., cm].sum(-1, keepdim=True)
                lp = p.clamp_min(1e-12).log(); e = -(p * lp).sum(-1)
                cols.update(lp=lp, ent=e, mi=e - (-(q * q.clamp_min(1e-12).log()).sum(-1)).mean(1) if q is not None else 0 * e)
                acc[c].append({k: v.float().cpu() for k, v in cols.items()})
        for c in cfgs:
            v = {k: torch.cat([d[k] for d in acc[c]]) for k in acc[c][0]}; lp = v.pop("lp").double()
            if st == "calB": T[c] = float(np.exp(minimize_scalar(lambda t: float(F.cross_entropy(lp / np.exp(t), y)), bounds=(-2, 2), method="bounded").x))
            lt = (lp / T[c]).log_softmax(-1); g = lambda l: l.gather(1, y.clamp_min(0)[:, None])[:, 0]
            v.update(pred=lp.argmax(1), nll=-g(lp), conf=lp.max(1).values.exp(), nll_ts=-g(lt), conf_ts=lt.max(1).values.exp(), ent_ts=-(lt.exp() * lt).sum(-1))
            rec[c][st] = {k: t.numpy().astype(np.float32) for k, t in v.items()}
        if st not in OOD_SETS:
            for c in cfgs:
                v = rec[c][st]; r = (v["pred"] == ymeta[st]).astype(float)
                print(f"{st:6s} {c:22s} T {T[c]:.2f} | acc {100*r.mean():.2f} NLL {v['nll'].mean():.4f} ECE {ece(v['conf'], r):.2f} AURC {aurc(v['conf'], r):.1f} | +TS NLL {v['nll_ts'].mean():.4f} ECE {ece(v['conf_ts'], r):.2f}", flush=True)
        else:
            for c in cfgs:
                vi, vo = rec[c]["test"], rec[c][st]; keys = [k for k in vo if k in ("ent", "mi", "heat_g", "heat_m", "work_g", "work_m", "energy", "maxlogit", "maha", "rmaha", "umsum", "knn", "vim", "gen") and np.ptp(vo[k]) > 0]
                keys = ["msp"] + keys; sc = lambda v, k: -v["conf"] if k == "msp" else v[k]
                print(f"{st:10s} {c:22s} " + "  ".join(f"{k} {ood(sc(vi, k), sc(vo, k))[0]:.1f}/{ood(sc(vi, k), sc(vo, k))[1]:.0f}" for k in keys), flush=True)
        print(f"-- {st} {len(ix)} images {time.time()-t0:.0f}s", flush=True)
    np.savez(f"{OUT}/res/{a.tag}.npz", cfgs=cfgs, T=[T[c] for c in cfgs], **{f"{c}|{st}|{k}": v for c in cfgs for st in rec[c] for k, v in rec[c][st].items()}, **{f"y|{st}": v for st, v in ymeta.items()}); print("DONE", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "fit": fit(sys.argv[2:]); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("model"); ap.add_argument("tag"); ap.add_argument("cfg", nargs="*"); ap.add_argument("--S", type=int, default=64); ap.add_argument("--bs", type=int, default=100)
    ap.add_argument("--sets", default="calB,test,v2,sketch,r,a,c,imagenet_o,dtd"); ap.add_argument("--n", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mem", type=float, default=0.15)
    run(ap.parse_args())
