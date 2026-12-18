"""Score-matched thermostat for the thermalized readout (2026-12-16).

The OU kernel of rsde2.py is the forward step of a variance-preserving diffusion of the whitened class token
w = Sigma_k^-1/2 (c - mu_k):  x = alpha w + sigma xi,  alpha^2 + sigma^2 = 1.  Completing that step with a draw from the
denoising posterior p(w | x) of the TRAINING token law nu_k gives a kernel that leaves nu_k itself invariant, whatever
nu_k is: it is the two-step Gibbs sampler of the joint law nu_k(w) N(x; alpha w, sigma^2 I), hence nu_k-reversible.
For Gaussian nu_k = N(0, I) the posterior is N(alpha x, sigma^2 I) and the kernel is exactly the OU step with coefficient
A = alpha^2 (THEORY.md Thm 1). The posterior is sampled by M reverse steps, each the exact conditional p(x_u | x_t) of the
Gaussian case with the mean taken from the denoiser (exact for Gaussian nu_k at every M, exact for any nu_k as M -> inf).
The denoiser is trained by denoising score matching on the same noising path:
    eps(x, sigma, k) = sigma x + r(x, sigma, k),          score of the noised law = -eps / sigma,
sigma x being the best linear predictor of xi (whitened tokens have mean 0 and covariance I). r = 0 therefore IS the OU
thermostat, and r = -sigma grad log(nu_sigma / N(0, I)) is the score of the density ratio to the Gaussian law.
Strength: the Gaussian-equivalent OU coefficient A of one kernel, so 'sm:s' compares directly with 'ou:s'.
Small sigma: one kernel = w + sigma^2 grad log nu(w) + sqrt(2) sigma xi + O(sigma^3), the Langevin step of Eq. (5) with
the score of the training law in place of the Gaussian one.

  python rsde_score.py extract MODEL [--limit N]   whitened training tokens after blocks 1..K-1, image + mirror image
  python rsde_score.py train MODEL [--steps ...]   DSM; held-out loss as a ratio to the linear (OU) predictor
  python rsde_score.py inv MODEL                   does one kernel, iterated on held-out tokens, keep their law? (vs OU)
  python rsde_score.py run MODEL TAG cfg ...       rsde2.run with these kernels added (all rsde2 options)
  python rsde_score.py test                        exactness checks of the kernel (Gaussian case, a known mixture)
Score models (all on the same whitened coordinates, compared by held-out DSM loss relative to the linear one):
  lin     eps = sigma x: one Gaussian, the OU thermostat (smz:1)
  net     sigma x + r_theta, r_theta trained by DSM on the tokens (default; train --base lin)
  mix     the exact noised score of rsde2's class mixture (1/C) sum_z N(m_z, W_k), no training (smm:1)
  mixnet  mix + r_theta, r_theta trained by DSM on top of it (smm:2; train --base mix)
Kernels: sm:s (A = sqrt(1 - s^2) per kernel, as ou:s), smGam:R (as Gam:R), smopt:R (as opt:R), optional third field =
blocks as in rsde2. Options: smr:M reverse steps (1), smn:n kernels per block splitting A (1), smz:1 / smm:1 / smm:2
score model (default net), sms:s0 equilibrium = the training law noised to level s0 (default 0 = the training law; s0 = 1
is N(0, I), i.e. the OU thermostat for every score model): the reverse steps then use the score at
sigma_eff = sqrt(1 - alpha_t^2 (1 - s0^2)) and x0_hat = alpha_t x - sigma_t^2 / (alpha_t sigma_eff) r.
Every particle call draws its noise from a generator seeded by the batch content, so two configs with the same smr / smn
see the same noise on the same batch (common random numbers): sm:s vs sm:s+smz:1 differ only by the learned r.
Heat and work: Gaussian and mixture potentials of rsde2, computed here in fp32.
"""
import argparse, copy, glob, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F  # noqa: E402
import rsde2  # noqa: E402
from rsde2 import amp, dev  # noqa: E402

SDIR = f"{rsde2.OUT}/score"
tok_path = lambda name: f"{SDIR}/{name}.tok.npy"
den_path = lambda name: f"{SDIR}/{name}.den.pt"
denmix_path = lambda name: f"{SDIR}/{name}.denmix.pt"
SMK = {"sm", "smGam", "smopt"}; SMO = {"smr", "smn", "smz", "smm", "sms", "n"}


# ---------------------------------------------------------------------------------------------------------- denoiser
class Res(nn.Module):
    """pre-norm residual MLP block; adaLN-zero conditioning on (noise level, depth): starts as the identity"""
    def __init__(s, H, E, mult=2):
        super().__init__(); s.n = nn.LayerNorm(H, elementwise_affine=False); s.f1 = nn.Linear(H, mult * H); s.f2 = nn.Linear(mult * H, H)
        s.ada = nn.Linear(E, 3 * H); nn.init.zeros_(s.ada.weight); nn.init.zeros_(s.ada.bias)

    def forward(s, h, e):
        sh, sc, g = s.ada(e).chunk(3, -1); return h + g * s.f2(F.silu(s.f1(s.n(h) * (1 + sc) + sh)))


class Den(nn.Module):
    """residual noise predictor r(x, sigma, k) on whitened tokens; the full prediction is sigma x + r. Zero output layer:
    at initialisation r = 0, i.e. the network starts as the OU thermostat."""
    def __init__(s, D, nk, H=1024, L=3, E=256, nf=8):
        super().__init__(); s.cfg = dict(D=D, nk=nk, H=H, L=L, E=E, nf=nf)
        s.register_buffer("fq", 2.0 ** (torch.arange(nf) - 3.0))                    # 1/8 ... 16 rad per unit log-SNR
        s.te = nn.Sequential(nn.Linear(2 * nf + 1, E), nn.SiLU(), nn.Linear(E, E)); s.ke = nn.Embedding(nk, E)
        s.inp = nn.Linear(D, H); s.bl = nn.ModuleList(Res(H, E) for _ in range(L)); s.no = nn.LayerNorm(H); s.out = nn.Linear(H, D)
        nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)

    def cond(s, sig, k):
        """sig (B,) noise level in (0, 1), k (B,) depth index -> (B, E); B = 1 broadcasts over any batch of tokens"""
        lam = torch.log1p(-sig * sig) - 2 * torch.log(sig)                           # log SNR = log(alpha^2 / sigma^2)
        f = lam[:, None] * s.fq; return F.silu(s.te(torch.cat([lam[:, None], f.sin(), f.cos()], -1)) + s.ke(k))

    def forward(s, x, e):
        h = s.inp(x)
        for b in s.bl: h = b(h, e)
        return s.out(s.no(h))


def coef(nm, v, k, K, n):
    """Gaussian-equivalent OU coefficient A of the kernel after block k + 1 (0-based k), same strengths as rsde2:
    ou:s -> sqrt(1 - s^2), Gam:R -> exp(-R / n), opt:R -> exp(-(R + 2) / K * overlap of (k, k + 1] with [t1, K - t1])"""
    if nm == "sm": return float(np.sqrt(1 - v * v))
    if nm == "smGam": return float(np.exp(-v / n))
    t1 = K / (v + 2); ov = max(0.0, min(k + 1, K - t1) - max(k, t1)); return float(np.exp(-(v + 2) / K * ov))


def mix_params(st, K1, floor=1e-3):
    """rsde2's class mixture (1/C) sum_z N(m_z, W_k) (load_laws: same statistics, same eigenvalue floor) in the whitened
    coordinates w = (c - mu_k) P_k of the Gaussian law: components N(mt_z, Wt), Wt = P^T W P = Q diag(e) Q^T.
    Returns per depth k < K1: (Q, e, mq = mt Q)"""
    N = st["N"]; n = st["n"].double(); out = []
    for k in range(K1):
        su, sc = st["sums"][k].double(), st["scat"][k].double(); mu = su.sum(0) / N; Sg = sc / N - torch.outer(mu, mu)
        l, V = torch.linalg.eigh(Sg); l = l.clamp_min(floor * l.mean()); P = V / l.sqrt()
        m = su / n.clamp_min(1)[:, None]; W = (sc - (m.T * n) @ m) / N
        e, Q = torch.linalg.eigh(P.T @ W @ P); out.append((Q.float().to(dev), e.clamp_min(0).float().to(dev), ((m - mu) @ P @ Q).float().to(dev)))
    return out


def mix_eps(mp, x, sig):
    """E[xi | x] for the class mixture noised as x = alpha w + sig xi: components N(alpha mt_z, alpha^2 Wt + sig^2 I).
    x (..., D) fp32; sig a float or a tensor with one value per row of x"""
    Q, e, mq = mp; sh = x.shape; xq = x.reshape(-1, sh[-1]) @ Q
    s_ = torch.full((1, 1), sig, device=x.device) if isinstance(sig, float) else sig.reshape(-1, 1).float()
    al = (1 - s_ * s_).sqrt(); lam = al * al * e + s_ * s_                                  # (rows or 1, D)
    lg = al * ((xq / lam) @ mq.T) - 0.5 * al * al * ((1 / lam) @ (mq * mq).T)              # log N(x; alpha mt_z, .) + const
    return ((s_ * (xq - al * (lg.softmax(-1) @ mq)) / lam) @ Q.T).reshape(sh)


def fr_kernel(w, A, M, res, g, s0=0.0):
    """one forward-reverse kernel in whitened coordinates; A = alpha^2 in (0, 1); res(x, sigma) -> r (None: r = 0).
    Reverse steps of equal OU time from alpha_0 = sqrt(A) to 1: alpha_j = alpha_0^((M - j) / M). Step t -> u:
    x_u ~ N(a_tu s_u^2 / s_t^2 x_t + a_u (1 - a_tu^2) / s_t^2 x0_hat, (1 - a_tu^2) I),  a_tu = a_t / a_u,  s^2 = 1 - a^2,
    x0_hat = a_t x_t - (s_t / a_t) r (Tweedie). Gaussian nu: x0_hat = a_t x_t, the step is x_u = a_tu x_t + sqrt(1 - a_tu^2) xi.
    s0 > 0: the equilibrium is the training law noised to s0; x_t is then the training law noised to
    s_eff = sqrt(1 - a_t^2 (1 - s0^2)) and x0_hat = a_t x_t - s_t^2 / (a_t s_eff) r(x_t, s_eff)."""
    rn = lambda t: torch.randn(t.shape, device=t.device, generator=g)
    al = A ** 0.5; x = al * w + (1 - A) ** 0.5 * rn(w)
    for j in range(M):
        at, au = al ** ((M - j) / M), al ** ((M - j - 1) / M); atu = at / au; vt = 1 - at * at
        if res is None: x0 = at * x
        else:
            se = (1 - at * at * (1 - s0 * s0)) ** 0.5                                    # se -> 1: the noised law is N(0, I), r = 0
            x0 = at * x if se > 0.999 else at * x - (vt / (at * se)) * res(x, min(se, 0.98))
        x = (atu * (1 - au * au) / vt) * x + (au * (1 - atu * atu) / vt) * x0 + (1 - atu * atu) ** 0.5 * rn(x)
    return x


# ---------------------------------------------------------------------------------------------------------- readout
class ScoreReadout(rsde2.Readout):
    def __init__(s, name, bs=100):
        super().__init__(name, bs); s.den = {}
        for kind, path in (("net", den_path(name)), ("mixnet", denmix_path(name))):
            if os.path.exists(path):
                ck = torch.load(path, map_location="cpu"); d = Den(**ck["cfg"]).to(dev).eval(); d.load_state_dict(ck["ema"]); s.den[kind] = d
                print(f"denoiser {kind} {path}: step {ck['step']}, held-out DSM ratio {ck['score']:.4f}", flush=True)

    def load_laws(s, floor=1e-3):
        floor = float(os.environ.get("RSDE_FLOOR", floor))         # eigenvalue floor of every covariance (ablation; tokens use 1e-3)
        st = super().load_laws(floor); s.mx = mix_params(st, s.K - 1, floor); return st

    @torch.no_grad()
    def mcd(s, x, p, S):
        """MC dropout. RSDE_MCD_ATTN=1 also drops attention probabilities: timm's fused attention applies attn_drop only when
        the Attention module itself is in training mode, which rsde2.mcd (Dropout modules only) never sets"""
        if os.environ.get("RSDE_MCD_ATTN") != "1": return super().mcd(x, p, S)
        drops = [m for m in s.vit.modules() if isinstance(m, torch.nn.Dropout)]; old = [m.p for m in drops]; attn = [b.attn for b in s.vit.blocks]
        for m in drops: m.p = p
        for m in drops + attn: m.train()
        out = 0
        with amp():
            for _ in range(S): out = out + s.vit(x).float().softmax(-1) / S
        for m, o in zip(drops, old): m.p = o
        for m in drops + attn: m.eval()
        return out

    def res_fn(s, k, kind):
        """r(x, sigma) = eps(x, sigma) - sigma x of the score model 'net', 'mix' or 'mixnet' at the kernel after block k + 1"""
        def net(x, sig, d):
            e = d.cond(torch.full((1,), sig, device=dev), torch.full((1,), k, device=dev, dtype=torch.long))
            with amp(): return d(x, e).float()
        if kind == "net": return lambda x, sig: net(x, sig, s.den["net"])
        if kind == "mix": return lambda x, sig: mix_eps(s.mx[k], x, sig) - sig * x
        return lambda x, sig: mix_eps(s.mx[k], x, sig) - sig * x + net(x, sig, s.den["mixnet"])

    @torch.no_grad()
    def particles(s, KV, c0, cfg, S, gen):
        T = {}
        for part in cfg.split("+"):
            f = part.split(":"); T[f[0]] = (float(f[1]), s.depths(f[2] if len(f) > 2 else None))
        if not set(T) & SMK: return super().particles(KV, c0, cfg, S, gen)
        assert set(T) <= SMK | SMO and len(set(T) & SMK) == 1, cfg
        (nm,) = set(T) & SMK; v, dep = T[nm]; ks = sorted(d for d in dep if 1 <= d < s.K)
        M = int(T["smr"][0]) if "smr" in T else 1; nsub = int(T["smn"][0]) if "smn" in T else 1; s0 = T["sms"][0] if "sms" in T else 0.0
        kind = "lin" if "smz" in T else {1: "mix", 2: "mixnet"}[int(T["smm"][0])] if "smm" in T else "net"
        assert kind in ("lin", "mix") or kind in s.den, f"no {kind} denoiser for {s.name}: run 'train' first"
        S = int(T["n"][0]) if "n" in T else S
        key = KV[0][0][:, :2].float().sum().mul(1000).round().abs()                     # a number fixed by the batch content
        g = torch.Generator(dev).manual_seed(int(key.item()) % 2_147_483_629 + 7)        # same noise for every config on this batch
        c = c0[:, None].expand(-1, S, -1).float(); hg = torch.zeros(c.shape[:2], device=dev); hm = torch.zeros_like(hg)
        for k in range(s.K):
            with amp(): c = s.block(k, c, KV)
            if k == s.K - 1: break
            A = coef(nm, v, k, s.K, len(ks)) if k + 1 in ks else 1.0
            if A >= 1: continue
            mu, L, P = s.G[k]; w = (c - mu) @ P
            for _ in range(nsub): w = fr_kernel(w, A ** (1 / nsub), M, None if kind == "lin" else s.res_fn(k, kind), g, s0)
            cn = mu + w @ L.T; hg += s.Ug(k, c) - s.Ug(k, cn); hm += s.mix(k, c)[2] - s.mix(k, cn)[2]; c = cn
        with amp(): zf = s.feat(c).float(); p = s.vit.head(zf).float().softmax(-1)          # as rsde2 (bf16 head)
        uK_g, uK_m = s.Ug(s.K, zf), s.mix(s.K, zf)[2]
        return p, hg.mean(1), hm.mean(1), (uK_g + hg).mean(1), (uK_m + hm).mean(1)


# ---------------------------------------------------------------------------------------------------------- data
def train_images():
    import pyarrow.parquet as pq
    items, ys = [], []
    for f in sorted(glob.glob(f"{rsde2.IMAGENET}/train-*.parquet")):
        t = pq.read_table(f, columns=["image", "label"]); items += [d["bytes"] for d in t.column("image").to_pylist()]; ys += t.column("label").to_pylist()
    return items, np.array(ys)


@torch.no_grad()
def extract(a):
    """rows 2i, 2i + 1 = image i and its mirror image; (2N, K - 1, D) fp16, w_k = (c_k - mu_k) Sigma_k^-1/2 after block k + 1"""
    torch.cuda.set_per_process_memory_fraction(a.mem); os.makedirs(SDIR, exist_ok=True)
    items, y = train_images(); N = a.limit or len(items); items, y = items[:N], y[:N]
    R = rsde2.Readout(a.model, a.bs); R.load_laws(); K1, D = R.K - 1, R.D
    path = tok_path(a.model) if not a.limit else f"{SDIR}/{a.model}.tok{a.limit}.npy"; tmp = path + ".part"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(2 * N, K1, D))
    dl = torch.utils.data.DataLoader(rsde2.Bytes(items, y), batch_size=a.bs, num_workers=a.workers, shuffle=False, pin_memory=True, prefetch_factor=4)
    i, t0 = 0, time.time(); m1 = torch.zeros(K1, D, dtype=torch.float64, device=dev); m2 = torch.zeros(K1, dtype=torch.float64, device=dev)
    for xb, _ in dl:
        x = R.imgs(xb); B = len(xb)
        for fl, xx in enumerate((x, x.flip(-1))):
            st = R.env(xx)[2]                                                           # (B, K, D) fp32
            w = torch.stack([(st[:, k] - R.G[k][0]) @ R.G[k][2] for k in range(K1)], 1)
            out[2 * i + fl: 2 * (i + B): 2] = w.half().cpu().numpy()
            m1 += w.sum(0).double(); m2 += (w.double() ** 2).sum((0, 2))
        i += B
        if i % 10000 < B: print(f"  {i} images {time.time()-t0:.0f}s", flush=True)
    out.flush(); del out; os.replace(tmp, path); np.save(f"{SDIR}/{a.model}.y.npy" if not a.limit else f"{SDIR}/{a.model}.y{a.limit}.npy", y)
    n = 2 * N; print("whitened tokens per depth: |mean| and E|w|^2 / D (1 up to the eigenvalue floor and the mirror images)")
    print("  " + "  ".join(f"k{k+1}: {(m1[k] / n).norm():.3f}/{m2[k] / n / D:.3f}" for k in range(K1)), flush=True)
    print("saved", path, flush=True)


def split(N, frac=0.1, seed=0):
    """held-out images (both mirror rows), random so that every class is represented"""
    perm = np.random.default_rng(seed).permutation(N); ho, tr = np.sort(perm[: int(N * frac)]), np.sort(perm[int(N * frac):])
    rows = lambda ix: torch.from_numpy(np.stack([2 * ix, 2 * ix + 1], 1).reshape(-1))
    return rows(tr), rows(ho)


# ---------------------------------------------------------------------------------------------------------- training
SV = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def mix_eps_all(MP, x, sg):
    """mix_eps for every depth at once: x (K1, c, D), sg (K1, c); MP = stacked (Q, e, mq) of mix_params"""
    Q, e, mq = MP; xq = torch.bmm(x, Q); s_ = sg[..., None]; al = (1 - s_ * s_).sqrt(); lam = al * al * e[:, None, :] + s_ * s_
    lg = al * torch.bmm(xq / lam, mq.transpose(1, 2)) - 0.5 * al * al * torch.bmm(1 / lam, (mq * mq).transpose(1, 2))
    return torch.bmm(s_ * (xq - al * torch.bmm(lg.softmax(-1), mq)) / lam, Q.transpose(1, 2))


def eps_base(mp, x, sg, k):
    """noise prediction of the base score model for rows x (B, D) at noise levels sg (B,) and depths k (B,): sigma x
    (mp None: one Gaussian, the OU thermostat) or the class mixture (mp = mix_params)"""
    if mp is None: return sg[:, None] * x
    out = torch.empty_like(x)
    for kk in k.unique().tolist():
        m = k == kk; out[m] = mix_eps(mp[kk], x[m], sg[m])
    return out


@torch.no_grad()
def dsm_ratio(net, V, mp=None, gseed=123):
    """held-out DSM loss of base + r (net None: the base alone) over that of sigma x (the OU thermostat), per noise level
    in SV and depth; equal to the ratio of the posterior-mean errors E|w - E[w | x]|^2 of the two"""
    g = torch.Generator(dev).manual_seed(gseed); out = torch.zeros(len(SV), V.shape[1])
    for i, sg in enumerate(SV):
        for k in range(V.shape[1]):
            w = V[:, k]; xi = torch.randn(w.shape, device=dev, generator=g); x = (1 - sg * sg) ** 0.5 * w + sg * xi
            ep = sg * x if mp is None else mix_eps(mp[k], x, sg)
            if net is not None:
                e = net.cond(torch.full((1,), sg, device=dev), torch.full((1,), k, device=dev, dtype=torch.long))
                with amp(): ep = ep + net(x, e).float()
            out[i, k] = ((ep - xi) ** 2).sum() / ((sg * x - xi) ** 2).sum()
    return out


def show_ratio(Rt, title):
    print(title + " (rows sigma, columns depth = block after which the kernel acts); mean over sigma .2-.8 and depths "
          f"{float(Rt[1:8].mean()):.4f}")
    print("sigma  " + " ".join(f"{k+1:6d}" for k in range(Rt.shape[1])))
    for i, sg in enumerate(SV): print(f"{sg:.1f}   " + " ".join(f"{v:6.3f}" for v in Rt[i].tolist()))


def train(a):
    torch.cuda.set_per_process_memory_fraction(a.mem); torch.manual_seed(a.seed)
    tok = torch.from_numpy(np.load(a.tok or tok_path(a.model)))                      # (2N, K - 1, D) fp16 in RAM
    n2, K1, D = tok.shape; tr, ho = split(n2 // 2); print(f"tokens {tuple(tok.shape)}: train rows {len(tr)}, held-out rows {len(ho)}", flush=True)
    V = tok[ho[torch.randperm(len(ho), generator=torch.Generator().manual_seed(1))[: a.nval]]].float().to(dev)
    mp = mix_params(torch.load(f"{rsde2.OUT}/stats/{a.model}.pt", map_location="cpu"), K1) if a.base == "mix" else None
    out = a.out or (denmix_path(a.model) if a.base == "mix" else den_path(a.model))
    if mp is not None: show_ratio(dsm_ratio(None, V, mp), "class mixture alone: held-out DSM ratio to the linear predictor")
    MP = tuple(torch.stack([m[j] for m in mp]) for j in range(3)) if mp is not None else None; cpd = a.bs // K1   # rows per depth
    net = Den(D, K1, a.H, a.L).to(dev); ema = copy.deepcopy(net).eval().requires_grad_(False)
    print(f"denoiser {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, cfg {net.cfg}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=a.wd)
    lr_at = lambda t: a.lr * min(1.0, (t + 1) / a.warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, t / a.steps)))
    best, hist, run, t0 = (9.0, -1), [], 0.0, time.time()
    for t in range(a.steps + 1):
        i = tr[torch.randint(len(tr), (K1 * cpd,))]; k = torch.arange(K1).repeat_interleave(cpd)         # stratified: cpd rows per depth
        w = tok[i, k].to(dev, non_blocking=True).float(); kd = k.to(dev)
        sg = a.smin + (a.smax - a.smin) * torch.rand(K1 * cpd, device=dev); al = (1 - sg * sg).sqrt()
        xi = torch.randn_like(w); x = al[:, None] * w + sg[:, None] * xi
        with torch.no_grad(): eb = sg[:, None] * x if MP is None else mix_eps_all(MP, x.view(K1, cpd, D), sg.view(K1, cpd)).reshape(-1, D)
        with amp(): r = net(x, net.cond(sg, kd)).float()
        loss = (((eb + r - xi) ** 2).mean(1) / (al * al)).mean()                         # = 1 for the OU predictor at every sigma
        for gp in opt.param_groups: gp["lr"] = lr_at(t)
        opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip); opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()): pe.lerp_(p, 1 - a.ema)
        run += float(loss) if t % 50 == 0 else 0.0
        if t % a.every == 0 and t > 0:
            Rt = dsm_ratio(ema, V, mp); sel = float(Rt[1:8].mean()); hist.append((t, Rt))
            print(f"{t:6d} {time.time()-t0:5.0f}s lr {lr_at(t):.1e} train {run / (a.every / 50):.4f} |grad| {float(gn):.2f} | held-out ratio "
                  f"sigma .1-.9: " + " ".join(f"{v:.3f}" for v in Rt.mean(1).tolist()) + f" | mean(.2-.8) {sel:.4f}", flush=True); run = 0.0
            if sel < best[0]:
                best = (sel, t); torch.save({"cfg": net.cfg, "ema": ema.state_dict(), "step": t, "score": sel, "ratio": Rt, "args": vars(a)}, out + ".tmp")
                os.replace(out + ".tmp", out)
    _, Rt = hist[[h[0] for h in hist].index(best[1])]
    show_ratio(Rt, f"best step {best[1]} ({a.base} + network): held-out DSM ratio to the linear predictor")
    print("saved", out, flush=True)


# ---------------------------------------------------------------------------------------------------------- diagnostics
@torch.no_grad()
def inv(a):
    """iterate one kernel (no network blocks in between) on held-out training tokens at a few depths: a kernel that
    leaves the token law invariant keeps its statistics at the held-out values, while class information of the starting
    token decays. Statistics: E|w|^2 / D and sd|w|^2 / D (THEORY.md: the training spread is ~6x Gaussian), mixture
    potential U_m and class posterior max p(z | c) under rsde2's class mixture, accuracy of argmax p(z | c) for the label
    of the starting image"""
    torch.cuda.set_per_process_memory_fraction(a.mem)
    R = ScoreReadout(a.model, 50); R.load_laws(); tok = np.load(tok_path(a.model), mmap_mode="r"); y = np.load(f"{SDIR}/{a.model}.y.npy")
    _, ho = split(len(tok) // 2); ho = ho[ho % 2 == 0][: a.n].numpy(); yy = torch.from_numpy(y[ho // 2]).to(dev)
    A = float(np.sqrt(1 - a.s ** 2)); g = torch.Generator(dev)
    for k in [int(v) - 1 for v in a.depths.split(",")]:
        W0 = torch.from_numpy(np.asarray(tok[ho, k])).float().to(dev); mu, L, P = R.G[k]
        def stats(w):
            c = mu + w @ L.T; _, lg, um = R.mix(k, c); q = (w * w).sum(-1) / R.D; pz = lg.softmax(-1)
            return f"{q.mean():.3f}/{q.std():.3f} {um.mean():8.1f} {pz.max(-1).values.mean():.3f} {100 * (pz.argmax(-1) == yy).float().mean():5.1f}"
        print(f"\n-- block {k+1}: {len(ho)} held-out tokens, kernel s = {a.s} (A = {A:.3f}), M = {a.M}, n = {a.nsub}; columns E|w|^2/D / sd, U_m, max p(z|c), acc(start label)")
        print(f"   held-out law:        {stats(W0)}")
        for nm in ("lin", "net", "mix", "mixnet"):
            if nm in ("net", "mixnet") and nm not in R.den: continue
            res = None if nm == "lin" else R.res_fn(k, nm)
            g.manual_seed(5); w = W0.clone(); row = []
            for j in range(1, a.iters + 1):
                for _ in range(a.nsub): w = fr_kernel(w, A ** (1 / a.nsub), a.M, res, g)
                if j in (1, 2, 4, 8, 16, 32) and j <= a.iters: row.append(f"x{j}: {stats(w)}")
            print(f"   {nm:13s} " + " | ".join(row), flush=True)


# ---------------------------------------------------------------------------------------------------------- checks
@torch.no_grad()
def test():
    """(1) r = 0: the kernel is the OU step with coefficient A for every M (moments, D = 64, 2e5 samples).
    (2) a known non-Gaussian law (two Gaussians, D = 2, unequal weights and shapes) with its exact noised score: the
    kernel iterated 20 times keeps the law (mean, covariance, component weight) at M = 1 approximately and at M = 16
    closely, while the OU kernel (r = 0) moves it to N(0, I)."""
    torch.cuda.set_per_process_memory_fraction(0.02); dv = dev; g = torch.Generator(dv).manual_seed(0)
    w = torch.randn(200000, 64, device=dv, generator=g)
    for M in (1, 2, 4):
        for A in (0.3, 0.714, 0.95):
            w2 = fr_kernel(w, A, M, None, g); C = (w2.T @ w2) / len(w); X = (w2.T @ w) / len(w)
            print(f"(1) M={M} A={A}: cov diag {C.diagonal().mean():.4f} (1), off {C.fill_diagonal_(0).abs().max():.4f}; cross diag {X.diagonal().mean():.4f} ({A})")
    # two-component law, whitened to mean 0 and covariance I (as the tokens are)
    pi = torch.tensor([0.3, 0.7], device=dv); m = torch.tensor([[-2.0, 0.5], [0.857, -0.214]], device=dv)
    C = torch.stack([torch.tensor([[0.3, 0.1], [0.1, 0.5]]), torch.tensor([[0.6, -0.2], [-0.2, 0.2]])]).to(dv)
    mean = (pi[:, None] * m).sum(0); cov = (pi[:, None, None] * (C + m[:, :, None] * m[:, None, :])).sum(0) - torch.outer(mean, mean)
    l, V = torch.linalg.eigh(cov); Wh = V / l.sqrt(); m = (m - mean) @ Wh; C = Wh.T @ C @ Wh               # whiten
    def sample(n):
        z = (torch.rand(n, device=dv, generator=g) > pi[0]).long(); e = torch.randn(n, 2, device=dv, generator=g)
        return m[z] + (e[:, None, :] @ torch.linalg.cholesky(C)[z].transpose(-1, -2))[:, 0], z
    def res(x, sig):        # exact residual r = E[xi | x] - sigma x of the noised mixture sum_i pi_i N(alpha m_i, alpha^2 C_i + sigma^2 I)
        al = (1 - sig * sig) ** 0.5; Ci = al * al * C + sig * sig * torch.eye(2, device=dv); Pi = torch.linalg.inv(Ci)
        d = x[:, None, :] - al * m[None]; lw = pi.log()[None] - 0.5 * torch.einsum("nid,idj,nij->ni", d, Pi, d) - 0.5 * torch.logdet(Ci)[None]
        sc = -(torch.softmax(lw, -1)[..., None] * torch.einsum("idj,nij->nid", Pi, d)).sum(1); return -sig * sc - sig * x
    w0, z0 = sample(400000); f = lambda w: (w.mean(0), torch.cov(w.T), (((w[:, None] - m[None]) ** 2).sum(-1).argmin(-1) == 0).float().mean())
    mu0, C0, p0 = f(w0)
    print(f"(2) law: mean {mu0.tolist()}, cov {C0.flatten().tolist()}, nearest-centre share of component 0 {p0:.4f}")
    for nm, M, r in (("OU (r = 0)", 1, None), ("exact score M=1", 1, res), ("exact score M=4", 4, res), ("exact score M=16", 16, res)):
        w = w0.clone()
        for _ in range(20): w = fr_kernel(w, 0.5, M, r, g)
        mu1, C1, p1 = f(w)
        print(f"    {nm:17s} after 20 kernels (A = .5): |mean| {mu1.norm():.4f}, |cov - cov0| {(C1 - C0).abs().max():.4f}, share {p1:.4f} (law {p0:.4f}), "
              f"E|w|^4 {float((w ** 2).sum(-1).pow(2).mean()):.3f} (law {float((w0 ** 2).sum(-1).pow(2).mean()):.3f}, N(0,I) 8)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "test": test(); sys.exit()
    if cmd == "run":
        rsde2.Readout = ScoreReadout
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("model"); ap.add_argument("tag"); ap.add_argument("cfg", nargs="*"); ap.add_argument("--S", type=int, default=64)
        ap.add_argument("--bs", type=int, default=100); ap.add_argument("--sets", default="calB,test,v2,sketch,r,a,c,imagenet_o,dtd"); ap.add_argument("--n", type=int, default=0)
        ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mem", type=float, default=0.15); rsde2.run(ap.parse_args()); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("model"); ap.add_argument("--mem", type=float, default=0.03)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--workers", type=int, default=24); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tok", default=None); ap.add_argument("--out", default=None); ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01); ap.add_argument("--warm", type=int, default=500); ap.add_argument("--ema", type=float, default=0.9995); ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--H", type=int, default=1024); ap.add_argument("--L", type=int, default=3); ap.add_argument("--smin", type=float, default=0.02); ap.add_argument("--smax", type=float, default=0.98)
    ap.add_argument("--nval", type=int, default=2048); ap.add_argument("--every", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=4096); ap.add_argument("--s", type=float, default=0.7); ap.add_argument("--M", type=int, default=1); ap.add_argument("--iters", type=int, default=16)
    ap.add_argument("--depths", default="2,5,8,11")
    ap.add_argument("--nsub", type=int, default=1); ap.add_argument("--base", default="lin", choices=["lin", "mix"])
    a = ap.parse_args()
    {"extract": extract, "train": train, "inv": inv}[cmd](a)
