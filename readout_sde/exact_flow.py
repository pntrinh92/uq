"""Exact compile of the class-token readout: the flow matching problem solved in closed form, no training (2026-12-17).

Keep the patch keys / values of an image fixed. Block k maps the class token c to Phi_k(c) = c + f_k(c). Flow matching on the
straight path x_tau = G_tau(c) = c + tau f_k(c), tau in [0, 1], regresses a field on the velocity f_k(c). If G_tau is injective,
    V_k(x, tau) = f_k(G_tau^-1(x))
has flow matching loss zero for every law of c, so it is the global minimiser. Its flow passes through the states of the network for
every start, hence (i) every Euler grid that contains the block times gives the network's own output and (ii) the flow and the network
respond to every perturbation in the same way. The thermalized readout on N = K m Euler steps of this flow is the Lie-Trotter
splitting of   dc = V(c, t) dt - gamma(t) (c - mu(t)) dt + sqrt(2 gamma(t)) Sigma(t)^1/2 dW   without any compile error:
m = 1 is rsde2.py itself, m = 2, 4 are 24 and 48 steps. (mu, Sigma)(t) is the law of x_tau over the training images.
G_tau^-1 is computed by Anderson iterations on x = z - tau f_k(x), class token only (the patch stream is never touched).

Model names for rsde2.py: exact:<m>
  python exact_flow.py check                       invertibility of G_tau, solver residuals, exactness at N = 24, 48
  python exact_flow.py fit                         training laws at N = 48 (one pass over the 100k images), N = 24 by selection
  python exact_flow.py run exact:<m> TAG cfg ...   [rsde2 options]
"""
import argparse, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rsde2  # noqa: E402
from rsde2 import amp, dev  # noqa: E402

TEACHER = "vit_base_patch16_224.orig_in21k_ft_in1k"; Base = rsde2.Readout; ITERS = int(os.environ.get("EXACT_ITERS", "6"))
REF = int(os.environ.get("EXACT_REF", "4"))   # kernels inside a block only in blocks REF + 1 .. 12: G_tau is not invertible in blocks 1-4 (see check)


class Fast(Base):
    """rsde2.Readout with the eigendecompositions of load_laws on the GPU (same formulas, double precision)"""
    def load_laws(s, floor=1e-3):
        st = torch.load(s.stats_path(), map_location="cpu"); N = st["N"]; n = st["n"].double().to(dev); s.st = st; s.G, s.Mx = [], []
        for k in range(s.K + 1):
            su, sc = st["sums"][k].double().to(dev), st["scat"][k].double().to(dev); mu = su.sum(0) / N; m = su / n.clamp_min(1)[:, None]; out = []
            for C in (sc / N - torch.outer(mu, mu), (sc - (m.T * n) @ m) / N):
                l, V = torch.linalg.eigh(C); l = l.clamp_min(floor * l.mean()); out.append(((V * l.sqrt()).float(), (V / l.sqrt()).float()))
            (Lg, Pg), (Lw, Pw) = out; Mt = (m - mu).float() @ Pw; s.G.append((mu.float(), Lg, Pg)); s.Mx.append((m.float(), Lw, Pw, Mt, 0.5 * (Mt ** 2).sum(-1)))
        return st


class ExactFlow(Fast):
    def __init__(s, spec, bs=100):
        Base.__init__(s, TEACHER, bs); s.vit.requires_grad_(False); s.sub = int(spec.split(":")[1]); s.K0 = s.K; s.K = s.K0 * s.sub; s.name = f"exact_orig_N{s.K}" if s.sub > 1 else TEACHER
        s._x = s._z = s._f = None; s._kick = True; s.res = []; s.trace = False; s.mon = {}; s.G = None

    def env(s, x):
        """the plain pass of the network; class tokens at the N grid points = points of the straight segments"""
        KV, c0, st, z, lg = Base.env(s, x); a = torch.cat([c0[:, None], st[:, :-1]], 1)
        tau = (torch.arange(1, s.sub + 1, device=dev) / s.sub).view(1, 1, -1, 1); return KV, c0, (a[:, :, None] + tau * (st - a)[:, :, None]).flatten(1, 2), z, lg

    def f(s, k, c, KV): return Base.block(s, k, c, KV) - c

    def solve(s, k, tau, z, KV, x, iters=None, hist=4):
        """x with x + tau f_k(x) = z: Anderson acceleration of x <- z - tau f_k(x), every particle on its own. Returns x, f_k(x)."""
        X, R = [], []; iters = iters or ITERS
        for n in range(iters):
            f = s.f(k, x, KV); r = z - tau * f - x
            if s.trace: s.res.append((k, tau, n, r))
            if n == iters - 1:
                if s.G is not None and np.random.rand() < 0.02: s.mon.setdefault((k, round(tau, 2)), []).append(float(((r @ s.G[k * s.sub + int(tau * s.sub) - 1][2]) ** 2).mean().sqrt()))
                return x, f
            X, R = (X + [x])[-hist:], (R + [r])[-hist:]
            if len(R) == 1: x = x + r; continue
            with torch.autocast("cuda", enabled=False):
                dR = torch.stack([r - q for q in R[:-1]], -1).double(); dX = torch.stack([x - q for q in X[:-1]], -1).double(); A = dR.transpose(-1, -2) @ dR
                A = A + (1e-8 * A.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] + 1e-20) * torch.eye(A.shape[-1], device=dev, dtype=A.dtype)
                g = torch.linalg.solve(A, dR.transpose(-1, -2) @ r.double()[..., None]); x = x + r - ((dX + dR) @ g)[..., 0].float()

    def block(s, j, c, KV):
        """Euler step j of the flow from the state c (after the kernel): c + V_k(c, i / m) / m"""
        k, i = divmod(j, s.sub)
        if i == 0: x, f = c, s.f(k, c, KV)
        elif not s._kick: x, f = s._x, s._f                    # no kernel since the last step: the velocity is constant along the path
        else: x, f = s.solve(k, i / s.sub, c, KV, s._x + (c - s._z))
        z = (c + f / s.sub).float(); s._x, s._z, s._f = x, z, f; return z

    def weights(s, cfg):
        """integral of the friction rate carried by the kernel after every Euler step. Kernels sit at the block ends and, in blocks REF + 1 .. K0,
        also at the interior grid points; none after the last step. Gam:G = constant rate, opt:G = THEORY.md Thm 7; the total is G for every m"""
        nm, G = cfg.split(":"); G, m, T = float(G), s.sub, s.K0; iv, last = {}, 0.0
        for j in range(s.K - 1):
            if (j + 1) % m == 0 or j // m >= REF: iv[j] = (last, (j + 1) / m); last = (j + 1) / m
        if nm == "Gam": return {j: G * (b - a) / last for j, (a, b) in iv.items()}
        assert nm == "opt"; t1, r = T / (G + 2), (G + 2) / T; return {j: r * max(0.0, min(b, T - t1) - max(a, t1)) for j, (a, b) in iv.items()}

    @torch.no_grad()
    def particles(s, KV, c0, cfg, S, gen):
        w = s.weights(cfg); c = c0[:, None].expand(-1, S, -1).float(); h = torch.zeros(c.shape[:2], device=dev); s._kick = True
        with amp():
            for j in range(s.K):
                c = s.block(j, c, KV); s._kick = w.get(j, 0) > 1e-9
                if s._kick:
                    a = np.exp(-w[j]); mu, L, _ = s.G[j]; c_ = c; c = (mu + a * (c - mu) + np.sqrt(1 - a * a) * torch.randn(c.shape, device=dev, generator=gen) @ L.T).float()
                    h = h + s.Ug(j, c_) - s.Ug(j, c)
            zf = s.feat(c).float(); p = s.vit.head(zf).float().softmax(-1)
        h, wk = h.mean(1), (s.Ug(s.K, zf) + h).mean(1); return p, h, h, wk, wk


def make(name, bs=100): return ExactFlow(name, bs) if name.startswith("exact:") else Fast(name, bs)


def check(n_img=16, n_jac=3):
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("EXACT_MEM", "0.035"))); torch.backends.cuda.matmul.allow_tf32 = False
    R = ExactFlow("exact:4", n_img); arr = np.load(f"{rsde2.U8}/test.npy", mmap_mode="r"); ix = np.arange(0, len(arr), len(arr) // n_img)[:n_img]
    T = Fast(TEACHER, n_img); T.load_laws(); del T.vit, T.Mx, T.st; torch.cuda.empty_cache(); KV, c0, st, z, lg = R.env(R.imgs(np.asarray(arr[ix]))); knots = torch.cat([c0[:, None], st[:, R.sub - 1:: R.sub]], 1)
    KV32 = [(a.float(), b.float()) for a, b in KV]; gen = torch.Generator(dev).manual_seed(0); rn = lambda t: torch.randn(t.shape, device=dev, generator=gen)

    print("1) Jacobian J of f_k for the class token (fp32): spectral norm, smallest real part of an eigenvalue, smallest singular value of I + tau J")
    print("   G_tau is locally invertible where the last columns are > 0.  'clean' = state of the network, 'noised' = after an OU step of s = 0.7")
    print(f"   {'blk':>3s} {'state':>6s} {'|J| med':>8s} {'max':>6s} {'min Re':>7s} | " + " ".join(f"tau={t:.2f}" for t in (.25, .5, .75, 1)))
    for k in range(R.K0):
        for lab in ("clean", "noised"):
            c = knots[:n_jac, k]
            if lab == "noised":
                if k == 0: continue
                mu, L, _ = T.G[k - 1]; c = mu + np.sqrt(1 - .49) * (c - mu) + .7 * rn(c) @ L.T
            nrm, re, sv = [], [], []
            for i in range(n_jac):
                kv = [(a[i:i + 1], b[i:i + 1]) for a, b in KV32]; fn = lambda u: Base.block(R, k, u[None, None], kv)[0, 0] - u
                J = torch.func.jacrev(fn, chunk_size=48)(c[i].float()).detach().double(); I = torch.eye(len(J), dtype=J.dtype, device=dev)
                nrm.append(float(torch.linalg.matrix_norm(J, 2))); re.append(float(torch.linalg.eigvals(J.cpu()).real.min())); sv.append([float(torch.linalg.svdvals(I + t * J)[-1]) for t in (.25, .5, .75, 1)])
            print(f"   {k+1:3d} {lab:>6s} {np.median(nrm):8.2f} {max(nrm):6.2f} {min(re):7.2f} | " + " ".join(f"{v:8.3f}" for v in np.min(sv, 0)), flush=True)

    y = np.load(f"{rsde2.U8}/test_meta.npz")["y"][ix]; print(f"   plain accuracy on these {len(ix)} test images: {100 * (lg.argmax(1).cpu().numpy() == y).mean():.1f}%")
    print("2) exactness without noise: particles on N steps against the network's own pass (softmax)")
    for m in (1, 2, 4):
        R.sub, R.K = m, R.K0 * m; c = c0[:, None].float()
        with torch.no_grad(), amp():
            for j in range(R.K): c = R.block(j, c, KV)
            p = R.vit.head(R.feat(c[:, 0])).float().softmax(-1)
        print(f"   N = {R.K:2d}: max |dp| {(p - lg.softmax(-1)).abs().max():.2e}, top-1 agreement {(p.argmax(1) == lg.argmax(1)).float().mean():.3f}")

    print("3) solver residual |Sigma^-1/2 (z - G_tau(x))| / sqrt(D) after n iterations, states kicked by OU steps at total rate Gamma = 3.7 (bf16 as in the runs)")
    with torch.no_grad(), amp():
        for m in (2, 4):
            R.sub, R.K = m, R.K0 * m; a = np.exp(-3.7 / (R.K - 1)); sg = np.sqrt(1 - a * a); R.res = []; R.trace = True; c = c0[:, None].expand(-1, 4, -1).float()
            for j in range(R.K - 1):
                c = R.block(j, c, KV); mu, L, _ = T.G[j // m]; c = mu + a * (c - mu) + sg * rn(c) @ L.T   # law of the nearest block end
            R.trace = False; out = {}
            for k, tau, n, r in R.res: out.setdefault((k, n), []).append(float(((r @ T.G[min(k, R.K0 - 1)][2]) ** 2).mean().sqrt()))
            print(f"   N = {R.K}, s per kernel {sg:.3f}"); print("   blk " + " ".join(f"  n={n}  " for n in range(ITERS)))
            for k in range(R.K0): print(f"   {k+1:3d} " + " ".join(f"{np.max(out[(k, n)]):7.4f}" for n in range(ITERS) if (k, n) in out))


def select():
    """N = 24 laws: every second grid point of the N = 48 fit, plus the last depth (the pre-logit feature)"""
    p = f"{rsde2.OUT}/stats/exact_orig_N"; st = torch.load(p + "48.pt", map_location="cpu"); ix = list(range(1, 48, 2)) + [48]
    torch.save({**st, "sums": st["sums"][ix].clone(), "scat": st["scat"][ix].clone()}, p + "24.pt"); print("saved", p + "24.pt")


if __name__ == "__main__":
    rsde2.Readout = make
    if sys.argv[1] == "check": check(); sys.exit()
    if sys.argv[1] == "fit": torch.cuda.set_per_process_memory_fraction(float(os.environ.get("EXACT_MEM", "0.05"))); rsde2.fit(["exact:4"]); select(); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("model"); ap.add_argument("tag"); ap.add_argument("cfg", nargs="*"); ap.add_argument("--S", type=int, default=32); ap.add_argument("--bs", type=int, default=50)
    ap.add_argument("--sets", default="calB,test,v2,sketch,r,a,c"); ap.add_argument("--n", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mem", type=float, default=0.05)
    def guard(a):
        """the base row must reproduce the teacher's saved predictions (sw_orig) image by image"""
        z, t = np.load(f"{rsde2.OUT}/res/{a.tag}.npz"), np.load(f"{rsde2.OUT}/res/sw_orig.npz")
        for st in a.sets.split(","):
            N = len(t[f"y|{st}"]); ix = np.arange(N); ix = ix[:: max(1, N // a.n)] if a.n else ix; ag = float((z[f"base|{st}|pred"] == t[f"base|{st}|pred"][ix]).mean()); print(f"guard {st}: base agrees with sw_orig on {100 * ag:.2f}% of {len(ix)}"); assert ag > .99, st
    R_ = []; mk = make; rsde2.Readout = lambda *a: R_.append(mk(*a)) or R_[-1]; a_ = ap.parse_args(); rsde2.run(a_); guard(a_)
    if R_ and getattr(R_[0], "mon", None): print("solver residual (rms, units of the training law): " + " ".join(f"b{k+1}/{t:g}:{np.mean(v):.4f}" for (k, t), v in sorted(R_[0].mon.items())), flush=True)
