"""Readout compile (2026-12-17): the class-token flow of a frozen ViT, trained as a flow with the thermostat's own noise.

The patch stream (keys, values) stays that of the network. Only the class token gets its own weights: every matrix W of a block becomes
W + B A (rank r) with its own LayerNorm gains, shifts and biases, for the class token alone. One pass costs the pass of the network plus one
token. Clean flow matching has the network itself as a global minimiser (exact_flow.py), so a compile can only differ from the network
through noise or labels. All arms are trained in one process on the same images, the same teacher pass and the same noise draws:

  rollout terms   c -> Block_theta(c) -> OU step of the thermostat (total rate Gamma ~ U(0, GMAX), 0 for a fraction of the images), S particles:
                  KL(teacher || particle mean) and / or cross entropy of the particle mean with the training label
  fm              simulation-free, noise-aware flow matching: Block_theta(T_k(h_k)) against h_{k+1} + kap (T_k(h_k) - h_k), h = teacher path,
                  T_k = one OU step, per-channel units of the teacher law. kap = 0: back to the path; kap = 1: deviations carried unchanged
  fmc             clean flow matching Block_theta(h_k) against h_{k+1}

  python readout_compile.py train TAG [--steps 5000] [--arms a,b,...]      ViT-B orig: cached tokens of all 1.28M training images;
                                                                           other backbones (--model): the 100k images of the local shards
  python readout_compile.py fit TAG                 law of every arm's class token over the 100k images (one pass for all arms)
  python readout_compile.py eval TAG [--n 5000]     every arm and the network itself ('teacher') with the thermostat off / on -> res/rc_<TAG>_<arm>.npz
"""
import argparse, glob, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, torch.nn.functional as F  # noqa: E402
import rsde2  # noqa: E402
from rsde2 import amp, dev  # noqa: E402
from exact_flow import Fast, TEACHER  # noqa: E402

DIR = "/ephemeral/trinhpn_uq/rsde/rc"; FEAT = "/ephemeral/trinhpn_uq/features"; RES = "/ephemeral/trinhpn_uq/rsde/res"; MATS = ("qkv", "proj", "fc1", "fc2")
#            noise in rollouts, KL, CE, noisy FM (kap), clean FM, drop-path
ARMS = dict(
    D_kl=dict(ou=1, kl=1.), E_kl=dict(ou=1, kl=1., fm=1., kap=0.), En_kl=dict(ou=1, kl=1., fm=1., kap=1.), E_fm=dict(ou=1, fm=1., kap=0.), P_kl=dict(kl=1., dp=.1),
    B_ce=dict(kl=.5, ce=.5), C_ce=dict(kl=.5, ce=.5, fmc=1.), D_ce=dict(ou=1, kl=.5, ce=.5), E_ce=dict(ou=1, kl=.5, ce=.5, fm=1., kap=0.), En_ce=dict(ou=1, kl=.5, ce=.5, fm=1., kap=1.))


class Arms(torch.nn.Module):
    def __init__(s, R, names, r):
        super().__init__(); s.R, s.names, s.r = [R], list(names), r; A, K = len(names), R.K; b0 = R.vit.blocks[0]; D = R.D; s.H, s.K, s.D = R.H, K, D
        dims = dict(qkv=(3 * D, D), proj=(D, D), fc1=(b0.mlp.fc1.out_features, D), fc2=(D, b0.mlp.fc1.out_features)); g = torch.Generator().manual_seed(0); P = {}
        for n, (o, i) in dims.items():
            P[f"a_{n}"] = (torch.randn(1, K, r, i, generator=g) / math.sqrt(i)).expand(A, -1, -1, -1).clone(); P[f"b_{n}"] = torch.zeros(A, K, o, r); P[f"c_{n}"] = torch.zeros(A, K, o)   # same start in every arm
        for j, n in ((1, "norm1"), (2, "norm2")):
            P[f"g{j}"] = torch.stack([getattr(b, n).weight.detach().cpu() for b in R.vit.blocks])[None].expand(A, -1, -1).clone(); P[f"h{j}"] = torch.stack([getattr(b, n).bias.detach().cpu() for b in R.vit.blocks])[None].expand(A, -1, -1).clone()
        s.P = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(dev)) for k, v in P.items()}); s.eps = b0.norm1.eps

    def lin(s, n, x, k, ar):
        """x (A', M, in) -> W0 x + B A x + bias, W0 = the network's matrix"""
        blk = s.R[0].vit.blocks[k]; m = dict(qkv=blk.attn.qkv, proj=blk.attn.proj, fc1=blk.mlp.fc1, fc2=blk.mlp.fc2)[n]
        return F.linear(x, m.weight, m.bias) + torch.bmm(torch.bmm(x, s.P[f"a_{n}"][ar, k].transpose(1, 2)), s.P[f"b_{n}"][ar, k].transpose(1, 2)) + s.P[f"c_{n}"][ar, k][:, None]

    def block(s, k, c, KV, ar, dp=None):
        """c (A', B, S, D): one block for the class token of every arm in ar; patches = the network's keys / values"""
        blk = s.R[0].vit.blocks[k]; K_, V_ = KV[k]; A, B, S, D = c.shape; H = s.H; sc = (D // H) ** -0.5; ln = lambda x, j: F.layer_norm(x, (D,), eps=s.eps) * s.P[f"g{j}"][ar, k][:, None] + s.P[f"h{j}"][ar, k][:, None]
        x = c.reshape(A, B * S, D); q, kc, vc = s.lin("qkv", ln(x, 1), k, ar).view(A, B, S, 3, H, D // H).unbind(3); q, kc = blk.attn.q_norm(q), blk.attn.k_norm(kc)
        p = torch.cat([(q * kc).sum(-1).permute(0, 1, 3, 2)[..., None] * sc, torch.einsum("abshd,bnhd->abhsn", q, K_) * sc], -1).float().softmax(-1).to(V_.dtype)
        o = (torch.einsum("abhsn,bnhd->abshd", p[..., 1:], V_) + p[..., :1].permute(0, 1, 3, 2, 4) * vc).reshape(A, B * S, D); o = blk.attn.norm(o) if hasattr(blk.attn, "norm") else o
        m1, m2 = (1., 1.) if dp is None else [(torch.rand(A, B * S, 1, device=c.device) >= dp[:, None, None]).float() / (1 - dp[:, None, None]) for _ in range(2)]
        x = x + m1 * blk.ls1(s.lin("proj", o, k, ar)); return (x + m2 * blk.ls2(s.lin("fc2", F.gelu(s.lin("fc1", ln(x, 2), k, ar)), k, ar))).view(A, B, S, D).float()


def backbone(spec, bs):
    """timm name, or a compiled ViT-B (cf:<tag>:12, arm:<TAG>:<arm>; compile_eval.py) as an ordinary ViT with its own laws"""
    if not spec.startswith(("cf:", "arm:")): return Fast(spec, bs)
    import compile_eval
    Q = compile_eval.make(spec, bs); R = Fast(TEACHER, bs); R.vit.blocks = torch.nn.Sequential(*[getattr(b, "blk", b) for b in Q.vit.blocks]); R.name = Q.name; del Q; torch.cuda.empty_cache(); return R


def tpass(R, x):
    """the network from the embedded tokens x: patch keys / values, class tokens h_0 .. h_K, logits"""
    with torch.no_grad():
        KV, h = [], [x[:, 0].float()]
        for blk in R.vit.blocks:
            q, k, v = R.qkv(blk, x); KV.append((k[:, 1:], v[:, 1:])); o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).flatten(-2)
            x = x + blk.ls1(R.proj(blk, o)); x = x + blk.ls2(blk.mlp(blk.norm2(x))); h.append(x[:, 0].float())
        return KV, torch.stack(h, 1), R.vit.head(R.feat(x[:, 0])).float()


def batches(a, rng):
    """endless (tokens or images, labels). ViT-B orig: cached embedded tokens of all training images; else decoded images of the local shards"""
    if a.model == TEACHER or a.model.startswith(("cf:", "arm:")):
        from concurrent.futures import ThreadPoolExecutor
        parts = [np.load(f"{FEAT}/{n}_x0.npy", mmap_mode="r") for n in ("train", "train2", "train3a", "train3b", "train3c")]; ys = [np.load(f"{FEAT}/{n}_labels.npy") for n in ("train", "train2", "train3a", "train3b", "train3c")]
        off = np.cumsum([0] + [len(p) for p in parts]); n = int(off[-1]); assert all(len(p) == len(y) for p, y in zip(parts, ys)); ex = ThreadPoolExecutor(6); print(f"training pool: {n} cached images", flush=True)
        def get(ix):
            X, Y = np.empty((len(ix), *parts[0].shape[1:]), np.float16), np.empty(len(ix), np.int64)
            for j, p in enumerate(parts):
                m = (ix >= off[j]) & (ix < off[j + 1])
                if m.any(): q = ix[m] - off[j]; X[m] = p[q]; Y[m] = ys[j][q]
            return torch.from_numpy(X), torch.from_numpy(Y)
        draw = lambda: np.sort(rng.choice(n, a.batch, replace=False)); fut = [ex.submit(get, draw()) for _ in range(8)]
        while True: x, y = fut.pop(0).result(); fut.append(ex.submit(get, draw())); yield x.to(dev).float(), y.to(dev), False
    import pyarrow.parquet as pq
    items, ys = [], []
    for f in sorted(glob.glob(f"{rsde2.IMAGENET}/train-*.parquet")): t = pq.read_table(f, columns=["image", "label"]); items += [d["bytes"] for d in t.column("image").to_pylist()]; ys += t.column("label").to_pylist()
    ds = rsde2.Bytes(items, np.array(ys)); print(f"training pool: {len(ds)} decoded images", flush=True)
    while True:
        for x, y in torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=24, pin_memory=True, drop_last=True, generator=torch.Generator().manual_seed(int(rng.integers(1 << 30)))): yield x, y.to(dev), True


def train(a):
    out = f"{DIR}/{a.tag}.pt"; assert not os.path.exists(out), f"{out} exists: use a new tag"; os.makedirs(DIR, exist_ok=True); torch.manual_seed(a.seed)
    R = backbone(a.model, a.batch); R.load_laws(); R.vit.requires_grad_(False); del R.Mx, R.st; names = a.arms.split(",") if a.arms else list(ARMS); cfg = [ARMS[n] for n in names]; M = Arms(R, names, a.rank); K, D, A, S = R.K, R.D, len(names), a.S
    w = {k: torch.tensor([c.get(k, 0.) for c in cfg], device=dev) for k in ("ou", "kl", "ce", "fm", "fmc", "dp", "kap")}; roll = [i for i in range(A) if w["kl"][i] + w["ce"][i] > 0]; loc = [i for i in range(A) if w["fm"][i] > 0]; locc = [i for i in range(A) if w["fmc"][i] > 0]
    sd = [(g[1] ** 2).sum(1).sqrt() for g in R.G]; ps = list(M.P.values()); opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=a.wd, fused=True); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / 300) * .5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    rng = np.random.default_rng([a.seed, 5]); it = batches(a, rng); t0 = time.time(); log = []; print(f"{a.tag}: {a.model}, arms {names}, rank {a.rank}, {sum(p.numel() for p in ps) / A / 1e6:.1f}M parameters per arm, steps {a.steps}, lr {a.lr}, batch {a.batch}, S {S}, Gamma <= {a.gmax}", flush=True)
    for step in range(a.steps + 1):
        x, y, raw = next(it); B = len(y)
        L_ = lambda v: v.tolist() if step % 200 == 0 else []; rec = {}; opt.zero_grad(set_to_none=True)
        with torch.no_grad(), amp():
            if raw: x = R.embed(R.imgs(x))
            KV, h, lt = tpass(R, x); lpt = lt.log_softmax(-1); G = a.gmax * torch.rand(B, device=dev) * (torch.rand(B, device=dev) > a.pclean); al = torch.exp(-G / (K - 1)); sg = (1 - al ** 2).clamp_min(0).sqrt()
        if roll:
            with amp():
                ar = torch.tensor(roll, device=dev); on = w["ou"][ar].view(-1, 1, 1, 1); a_, s_ = 1 - on * (1 - al.view(1, B, 1, 1)), on * sg.view(1, B, 1, 1); dp = w["dp"][ar] if w["dp"][ar].max() > 0 else None
                c = h[:, 0][None, :, None].expand(len(roll), B, S, D)
                for k in range(K):
                    c = torch.utils.checkpoint.checkpoint(M.block, k, c, KV, ar, dp, use_reentrant=False) if a.ckpt else M.block(k, c, KV, ar, dp)
                    if k < K - 1: mu, Lk, _ = R.G[k]; c = mu + a_ * (c - mu) + s_ * (torch.randn(B, S, D, device=dev) @ Lk.T).float()
                lq = R.vit.head(R.feat(c)).float().log_softmax(-1).logsumexp(2) - math.log(S); kl = (lpt.exp() * (lpt - lq)).sum(-1).mean(1); ce = -lq.gather(-1, y.view(1, B, 1).expand(len(roll), B, 1))[..., 0].mean(1)
            (w["kl"][ar] * kl + w["ce"][ar] * ce).sum().backward(); rec["kl"], rec["ce"] = dict(zip([names[i] for i in roll], L_(kl))), dict(zip([names[i] for i in roll], L_(ce))); del c, lq
        for key, ids in (("fm", loc), ("fmc", locc)):
            if not ids: continue
            ar = torch.tensor(ids, device=dev); tot = 0.
            for k in range(0 if key == "fmc" else 1, K):                                # simulation-free: one block at a time, backward at once
                with amp():
                    c = h[:, k]; tg = h[:, k + 1][None].expand(len(ids), -1, -1)
                    if key == "fm": mu, Lk, _ = R.G[k - 1]; c = mu + al[:, None] * (c - mu) + sg[:, None] * (torch.randn(B, D, device=dev) @ Lk.T).float(); tg = tg + w["kap"][ar].view(-1, 1, 1) * (c - h[:, k])
                    e = (((M.block(k, c[None, :, None].expand(len(ids), B, 1, D), KV, ar)[:, :, 0] - tg) / sd[k]) ** 2).mean((1, 2)) / K
                (w[key][ar] * e).sum().backward(); tot = tot + e.detach()
            rec[key] = dict(zip([names[i] for i in ids], L_(tot)))
        with torch.no_grad():
            gn = torch.stack([(p.grad ** 2).flatten(1).sum(1) for p in ps]).sum(0).sqrt(); f = (1. / gn.clamp_min(1e-9)).clamp_max(1.)          # clipping arm by arm
            for p in ps: p.grad.mul_(f.view(-1, *[1] * (p.dim() - 1)))
        opt.step(); sched.step()
        if step % 200 == 0: r = dict(step=step, sec=round(time.time() - t0), **{k: {n: round(v, 4) for n, v in d.items()} for k, d in rec.items()}); log.append(r); print(r, flush=True)
        if step and step % 2500 == 0 and step < a.steps: torch.save(dict(names=names, rank=a.rank, model=a.model, state={k: v.detach().cpu() for k, v in M.P.items()}, args=vars(a), step=step), out + ".part")
    torch.save(dict(names=names, rank=a.rank, model=a.model, state={k: v.detach().cpu() for k, v in M.P.items()}, args=vars(a), log=log), out)
    if os.path.exists(out + ".part"): os.remove(out + ".part")
    print("RC_TRAIN_DONE", flush=True)


def load(tag, bs):
    """arms of a run plus the network itself as the last arm ('teacher' = zero update)"""
    z = torch.load(f"{DIR}/{tag}.pt", map_location="cpu"); R = backbone(z["model"], bs); R.vit.requires_grad_(False); M = Arms(R, z["names"] + ["teacher"], z["rank"])
    with torch.no_grad():
        for k, v in z["state"].items(): M.P[k][:-1].copy_(v)
    return R, M.requires_grad_(False)


@torch.no_grad()
def path(R, M, x, ar):
    """clean pass of every arm: keys / values, first class token, class tokens after every block (A, B, K, D), logits (A, B, C)"""
    KV, c0, st, z, lg = Fast.env(R, x); c = c0[None, :, None].expand(len(ar), -1, 1, -1); o = []
    with amp():
        for k in range(R.K): c = M.block(k, c, KV, ar); o.append(c[:, :, 0])
        l = R.vit.head(R.feat(c[:, :, 0])).float()
    return KV, c0, torch.stack(o, 2), l, lg


@torch.no_grad()
def fit(a):
    import pyarrow.parquet as pq
    R, M = load(a.tag, 100); ar = torch.arange(len(M.names), device=dev); A, K, D = len(ar), R.K, R.D; items, ys = [], []
    for f in sorted(glob.glob(f"{rsde2.IMAGENET}/train-*.parquet")): t = pq.read_table(f, columns=["image", "label"]); items += [d["bytes"] for d in t.column("image").to_pylist()]; ys += t.column("label").to_pylist()
    su, sc, n, t0 = torch.zeros(A, K, D, dtype=torch.float64, device=dev), torch.zeros(A, K, D, D, dtype=torch.float64, device=dev), 0, time.time()
    for xb, _ in torch.utils.data.DataLoader(rsde2.Bytes(items, np.array(ys)), batch_size=100, num_workers=32, pin_memory=True, prefetch_factor=4):
        o = path(R, M, R.imgs(xb), ar)[2].double(); n += len(xb); su += o.sum(1); sc += torch.einsum("abkd,abke->akde", o, o)
        if n % 20000 < 100: print(f"  {n} images {time.time() - t0:.0f}s", flush=True)
    mu = su / n; C = sc / n - mu[..., None] * mu[..., None, :]; torch.save(dict(names=M.names, mu=mu.float().cpu(), C=C.float().cpu(), n=n), f"{DIR}/{a.tag}_laws.pt"); print("saved laws", n, flush=True)


def rates(cfg, K):
    """friction integral of every kernel (after blocks 1 .. K - 1) for ou:s, Gam:G, opt:G (THEORY.md Thm 7), as in rsde2.py"""
    nm, v = cfg.split(":"); v = float(v)
    if nm == "ou": return [-.5 * math.log(1 - v * v)] * (K - 1)
    if nm == "Gam": return [v / (K - 1)] * (K - 1)
    assert nm == "opt"; t1 = K / (v + 2); return [(v + 2) / K * max(0., min(k + 1, K - t1) - max(k, t1)) for k in range(K - 1)]


@torch.no_grad()
def evaluate(a):
    from scipy.optimize import minimize_scalar
    R, M = load(a.tag, a.bs); A, K, D = len(M.names), R.K, R.D; ar = torch.arange(A, device=dev); z = torch.load(f"{DIR}/{a.tag}_laws.pt"); assert z["names"] == M.names; mu = z["mu"].to(dev); Lw = torch.empty(A, K, D, D, device=dev)
    for i in range(A):
        for k in range(K): l, V = torch.linalg.eigh(z["C"][i, k].double().to(dev)); Lw[i, k] = (V * l.clamp_min(1e-3 * l.mean()).sqrt()).float()
    cfgs = a.cfg or ["ou:0.3", "ou:0.4", "ou:0.5", "ou:0.6", "ou:0.7", "opt:1.58", "opt:2.45", "opt:3.70", "opt:5"]; Q, S = len(cfgs), a.S; al = torch.exp(-torch.tensor([rates(c, K) for c in cfgs], device=dev)).float(); allc = ["base"] + cfgs
    rec, T, Y = {n: {c: {} for c in allc} for n in M.names}, {}, {}
    for st in a.sets.split(","):
        arr = np.load(f"{rsde2.U8}/{st}.npy", mmap_mode="r"); mt = dict(np.load(f"{rsde2.U8}/{st}_meta.npz")); ix = np.arange(len(arr)); ix = ix[:: max(1, len(ix) // a.n)] if a.n else ix; y = mt["y"][ix]; Y[st] = y; cm = torch.from_numpy(mt["cmap"]).to(dev) if "cmap" in mt else None; P = []; t0 = time.time()
        for i in range(0, len(ix), a.bs):
            x = R.imgs(np.asarray(arr[ix[i:i + a.bs]])); B = len(x); KV, c0, _, l, lg = path(R, M, x, ar); gen = torch.Generator(dev).manual_seed(1009 * i + 1); c = c0[None, :, None].expand(A, B, Q * S, D)
            with amp():
                for k in range(K):
                    c = M.block(k, c, KV, ar)
                    if k < K - 1:
                        q = al[:, k].repeat_interleave(S)[None, None, :, None]; xi = torch.randn(B, S, D, device=dev, generator=gen).repeat(1, Q, 1); m = mu[:, k][:, None, None]      # the same noise for every arm and setting
                        c = m + q * (c - m) + (1 - q * q).clamp_min(0).sqrt() * torch.einsum("bsd,aed->abse", xi, Lw[:, k]).float()
                p = torch.stack([R.vit.head(R.feat(c[:, :, j * S:(j + 1) * S])).float().softmax(-1).mean(2) for j in range(Q)], 2)
            p = torch.cat([l.softmax(-1)[:, :, None], p], 2)
            if cm is not None: p = p[..., cm]; p = p / p.sum(-1, keepdim=True)
            P.append(p.clamp_min(1e-12).log().cpu())
        P = torch.cat(P, 1); yt = torch.from_numpy(y).long()
        for j, n in enumerate(M.names):
            for q, c in enumerate(allc):
                lp = P[j, :, q].double()
                if st == "calB": ld, yd = lp.to(dev), yt.to(dev); T[n, c] = float(np.exp(minimize_scalar(lambda t: float(F.cross_entropy(ld / np.exp(t), yd)), bounds=(-2, 2), method="bounded").x))
                lt = (lp / T[n, c]).log_softmax(-1); pp = lp.exp(); oh = F.one_hot(yt, lp.shape[-1])
                rec[n][c][st] = dict(pred=lp.argmax(1), nll=-lp.gather(1, yt[:, None])[:, 0], conf=lp.max(1).values.exp(), nll_ts=-lt.gather(1, yt[:, None])[:, 0], conf_ts=lt.max(1).values.exp(), ent=-(pp * lp).sum(1), brier=((pp - oh) ** 2).sum(1), brier_ts=((lt.exp() - oh) ** 2).sum(1))
        print(f"-- {st} {len(ix)} images {time.time() - t0:.0f}s | " + "  ".join(f"{n} {100 * float((rec[n]['base'][st]['pred'].numpy() == y).mean()):.2f}/{float(rec[n]['base'][st]['nll_ts'].mean()):.4f}" for n in M.names), flush=True)
    for n in M.names: np.savez(f"{RES}/rc_{a.tag}_{n}.npz", cfgs=allc, T=[T[n, c] for c in allc], **{f"{c}|{st}|{k}": v.numpy().astype(np.float32) for c in allc for st in rec[n][c] for k, v in rec[n][c][st].items()}, **{f"y|{st}": v for st, v in Y.items()})
    print("RC_EVAL_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("tag"); ap.add_argument("cfg", nargs="*"); ap.add_argument("--model", default=TEACHER); ap.add_argument("--arms", default=""); ap.add_argument("--steps", type=int, default=5000); ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=0.01); ap.add_argument("--rank", type=int, default=64); ap.add_argument("--S", type=int, default=0); ap.add_argument("--gmax", type=float, default=5.0); ap.add_argument("--pclean", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--ckpt", type=int, default=0); ap.add_argument("--mem", type=float, default=0.1); ap.add_argument("--bs", type=int, default=20); ap.add_argument("--n", type=int, default=5000); ap.add_argument("--sets", default="calB,test,v2,sketch,r,a,c")
    a = ap.parse_args(); a.S = a.S or (4 if a.cmd == "train" else 32); torch.cuda.set_per_process_memory_fraction(a.mem); torch.backends.cuda.matmul.allow_tf32 = True
    dict(train=train, fit=fit, eval=evaluate)[a.cmd](a)
