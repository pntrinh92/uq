"""Depth-sensitivity spectrum (2026-12-11): the user's CFS-UQ hypothesis.

Question: is the prediction's sensitivity to depth-localized perturbations low-rank / smooth in depth, and more so
after flow-matching straightening (e12i) than in the discrete teacher?

Rollout x_{i+1} = x_i + Delta_i(x_i), with Delta_i the block increment of a discrete ViT, or dt F(x, t_i) of a
continuous field. Two scalar-per-step perturbation families:
  amp:   x_{i+1} = x_i + (1 + eps_i) Delta_i(x_i)     field-amplitude uncertainty, Delta F(x, t) = eps(t) F(x, t)
  noise: x_{i+1} = x_i + Delta_i(x_i) + eps_i xi      diffusion-type uncertainty along one random state direction xi,
         shared by all depths (xi ~ N(0, I) per image). E_xi of the Gram below is the cross-depth kernel of
         isotropic state noise (the SDE of Thrust 1).
J(x) = d logits / d eps at eps = 0, exact, by forward-mode AD.
G(x) = J^T (diag p - p p^T) J is the Fisher metric: eps^T G eps / 2 = KL(perturbed || unperturbed) to second order.
This is the "uncertainty-relevant sensitivity energy". The spectrum of E_x G says how many depth modes carry it.

Usage: LADDER=imagenet python depth_sensitivity.py run <name> <kind> <n> <spec> <n_id> [ood]
         kind: vit_block (n = 12) | vit_sub (n = 24 sub-layers) | field (n Euler steps of a flownet)
         spec: teacher | folded timm state dict .pt | flownet .pt;  ood: add 1000 ImageNet-O + 1000 DTD images
       LADDER=imagenet python depth_sensitivity.py analyze <name> ...
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder"))
os.environ.setdefault("COMPILE_FROM", "0")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from inl_common import get_npy, load_fm, pick_gpu, readout, val_split  # noqa: E402

OUT = "/data/trinhpn/uq_ckpt/imagenet/depth_sens"
BS = int(os.environ.get("DS_BS", "16"))
CHUNK = int(os.environ.get("DS_CHUNK", "12"))
TF32 = os.environ.get("DS_TF32", "1") == "1"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sdpa_math(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    s = q.shape[-1] ** -0.5 if scale is None else scale
    return torch.softmax((q @ k.transpose(-2, -1)) * s, -1) @ v


F.scaled_dot_product_attention = sdpa_math   # forward-mode AD through attention (this process only)


def build(kind, n, spec, device):
    """f(x0, eps_amp [n], eps_noise [n], xi) -> logits."""
    vit = load_fm(device).eval()
    for p in vit.parameters():
        p.requires_grad_(False)
    for blk in vit.blocks:
        blk.attn.fused_attn = False
    if kind in ("vit_block", "vit_sub"):
        if spec != "teacher":
            vit.load_state_dict(torch.load(spec, map_location=device))
        if kind == "vit_block":
            assert n == 12

            def f(x0, ea, en, xi):
                x = x0
                for k, blk in enumerate(vit.blocks):
                    x = x + (1 + ea[k]) * (blk(x) - x) + en[k] * xi
                return readout(vit, x)[1]
        else:
            assert n == 24

            def f(x0, ea, en, xi):
                x = x0
                for k, blk in enumerate(vit.blocks):
                    x = x + (1 + ea[2 * k]) * blk.attn(blk.norm1(x)) + en[2 * k] * xi
                    x = x + (1 + ea[2 * k + 1]) * blk.mlp(blk.norm2(x)) + en[2 * k + 1] * xi
                return readout(vit, x)[1]
        return f
    import compile_flow as cf
    net = cf.load_net(spec, device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    assert cf.K0 == 0

    def f(x0, ea, en, xi):
        x, dt = x0, 1.0 / n
        for i in range(n):
            t = torch.full((x.shape[0],), i * dt, device=x.device)
            x = x + (1 + ea[i]) * dt * net(x, t) + en[i] * xi
        return readout(vit, x)[1]
    return f


def image_sets(n_id, ood):
    sp = val_split()
    test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False))
    sets = [("test", "val", test[:n_id])]
    if ood:
        sets += [("imagenet_o", "imagenet_o", np.arange(1000)),
                 ("dtd", "dtd", np.linspace(0, len(get_npy("dtd_labels")) - 1, 1000).astype(int))]
    return sets


def run(name, kind, n, spec, n_id, ood):
    torch.backends.cuda.matmul.allow_tf32 = TF32
    torch.backends.cudnn.allow_tf32 = TF32
    os.makedirs(OUT, exist_ok=True)
    device = pick_gpu(8000)
    f = build(kind, n, spec, device)
    res = {}
    for sname, src, idx in image_sets(n_id, ood):
        t0 = time.time()
        acc = {k: [] for k in ("G_amp", "G_noise", "R_amp", "R_noise", "logits")}
        arr = get_npy(f"{src}_x0")
        gen = torch.Generator(device=device).manual_seed(0)
        for i in range(0, len(idx), BS):
            x0 = torch.from_numpy(np.asarray(arr[idx[i:i + BS]], dtype=np.float32)).to(device)
            xi = torch.randn(x0.shape, device=device, generator=gen)
            z = torch.zeros(n, device=device)
            with torch.no_grad():
                lg = f(x0, z, z, xi).double()
            p = lg.softmax(-1)

            def g(v):
                return torch.func.jvp(lambda e: f(x0, e[:n], e[n:], xi), (torch.zeros(2 * n, device=device),), (v,))[1]

            cols = [torch.func.vmap(g)(E) for E in torch.eye(2 * n, device=device).split(CHUNK)]
            J = torch.cat(cols, 0).permute(1, 2, 0).double()          # [B, C, 2n]
            J = J - J.mean(1, keepdim=True)                            # softmax-invariant part removed
            for fam, Jf in (("amp", J[..., :n]), ("noise", J[..., n:])):
                A = Jf * p.sqrt()[..., None]
                m = torch.einsum("bc,bcn->bn", p, Jf)
                acc[f"G_{fam}"].append((A.transpose(1, 2) @ A - m[:, :, None] * m[:, None, :]).float().cpu())
                acc[f"R_{fam}"].append((Jf.transpose(1, 2) @ Jf).float().cpu())
            acc["logits"].append(lg.float().cpu())
        for k, v in acc.items():
            res[f"{sname}_{k}"] = torch.cat(v).numpy()
        lab = np.asarray(get_npy(f"{src}_labels", mmap=False))
        res[f"{sname}_y"] = lab[idx]
        log(f"{name} {sname}: {len(idx)} images in {time.time() - t0:.0f} s")
    res["n"] = n
    res["kind"] = kind
    np.savez(f"{OUT}/ds_{name}.npz", **res)
    log(f"saved {OUT}/ds_{name}.npz")


# ----------------------------------------------------------------- analysis
def legendre_basis(n):
    """Orthonormal (on the grid) Legendre polynomials of degree 0..n-1 at the step midpoints, as columns."""
    t = (np.arange(n) + 0.5) / n * 2 - 1
    V = np.polynomial.legendre.legvander(t, n - 1)
    Q, _ = np.linalg.qr(V)
    return Q * np.sign(Q[0:1] + 1e-30)


def spectrum_stats(M):
    lam = np.clip(np.linalg.eigvalsh(M)[::-1], 0, None)
    frac = np.cumsum(lam) / lam.sum()
    r = lambda q: int(np.searchsorted(frac, q) + 1)  # noqa: E731
    return lam, frac, r(0.5), r(0.9), r(0.95), lam.sum() ** 2 / (lam ** 2).sum()


def analyze(names):
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    rows = []
    for name in names:
        R = np.load(f"{OUT}/ds_{name}.npz")
        n = int(R["n"])
        lg = R["test_logits"].astype(np.float64)
        acc = 100 * (lg.argmax(1) == R["test_y"]).mean()
        print(f"\n=== {name} ({R['kind']}, n = {n}), ID images {len(lg)}, acc {acc:.2f}")
        Q = legendre_basis(n)
        for fam in ("amp", "noise"):
            Gx = R[f"test_G_{fam}"].astype(np.float64)
            Gm = Gx.mean(0)
            d = np.sqrt(np.diag(Gm))
            C = Gm / d[:, None] / d[None]
            prof = np.diag(Gm) / np.diag(Gm).sum()
            print(f"  [{fam}] per-step share of the Fisher energy: " + " ".join(f"{100 * v:.0f}" for v in prof))
            for norm, M in (("cov", Gm), ("corr", C)):
                lam, frac, r50, r90, r95, pr = spectrum_stats(M)
                smooth = np.array([np.trace(Q[:, :r].T @ M @ Q[:, :r]) / np.trace(M) for r in range(1, n + 1)])
                rs90 = int(np.searchsorted(smooth, 0.9) + 1)
                print(f"    {norm:4s} PCA: r50 {r50:2d} r90 {r90:2d} r95 {r95:2d} participation {pr:5.2f} | top-4 "
                      + " ".join(f"{100 * v:.1f}" for v in frac[:4]) + f" | Legendre r90 {rs90:2d}, top-4 "
                      + " ".join(f"{100 * v:.1f}" for v in smooth[:4]))
                rows.append((name, fam, norm, n, r90, pr, rs90))
            # adjacent-step correlation (smoothness in depth)
            adj = np.mean([C[i, i + 1] for i in range(n - 1)])
            far = np.mean([C[i, j] for i in range(n) for j in range(n) if abs(i - j) >= max(2, n // 4)])
            print(f"    mean corr: adjacent steps {adj:.3f}, steps >= {max(2, n // 4)} apart {far:.3f}")
            if "imagenet_o_G_amp" in R.files:
                lam, U = np.linalg.eigh(Gm)
                U = U[:, ::-1]
                vfull = np.trace(Gx, axis1=1, axis2=2)
                ent = lambda L: (lambda P: -(P * np.log(np.clip(P, 1e-12, 1))).sum(1))(  # noqa: E731
                    (lambda E: E / E.sum(1, keepdims=True))(np.exp(L - L.max(1, keepdims=True))))
                out = [f"    per-image Fisher energy tr G(x): ID-vs-OOD AUROC"]
                for o in ("imagenet_o", "dtd"):
                    Go = R[f"{o}_G_{fam}"].astype(np.float64)
                    vo = np.trace(Go, axis1=1, axis2=2)
                    y = np.r_[np.zeros(len(vfull)), np.ones(len(vo))]
                    parts = [f"full {100 * roc_auc_score(y, np.r_[vfull, vo]):.1f}"]
                    for r in (1, 2, 4):
                        vr = np.einsum("bij,ik,jk->b", Gx, U[:, :r], U[:, :r])
                        vro = np.einsum("bij,ik,jk->b", Go, U[:, :r], U[:, :r])
                        parts.append(f"rank{r} {100 * roc_auc_score(y, np.r_[vr, vro]):.1f}")
                    eo = ent(R[f"{o}_logits"].astype(np.float64))
                    parts.append(f"entropy {100 * roc_auc_score(y, np.r_[ent(lg), eo]):.1f}")
                    out.append(f"{o}: " + ", ".join(parts))
                print("  ".join(out))
                for r in (1, 2, 4):
                    vr = np.einsum("bij,ik,jk->b", Gx, U[:, :r], U[:, :r])
                    print(f"    rank-{r} shared depth basis: Spearman with full-rank energy over ID images "
                          f"{spearmanr(vr, vfull).correlation:.3f}")
    print("\nsummary (r90 = rank holding 90% of the Fisher energy; PR = participation ratio)")
    print(f"  {'run':22s} {'family':6s} {'norm':5s} {'n':>3s} {'r90 PCA':>8s} {'PR':>6s} {'r90 Legendre':>13s}")
    for name, fam, norm, n, r90, pr, rs90 in rows:
        print(f"  {name:22s} {fam:6s} {norm:5s} {n:3d} {r90:8d} {pr:6.2f} {rs90:13d}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        a = sys.argv[2:]
        run(a[0], a[1], int(a[2]), a[3], int(a[4]), len(a) > 5 and a[5] == "ood")
    elif cmd == "analyze":
        analyze(sys.argv[2:])
