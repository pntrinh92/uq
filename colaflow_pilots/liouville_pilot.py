"""Liouville pilot (2026-12-11): a pretrained pre-LN ViT, completed in continuous depth, as a normalizing flow.

Theory.
- In a pre-LN transformer every residual branch reads LN(x), so each branch is a bounded C^inf function of the token
  state (LayerNorm with eps > 0 is smooth and its output is bounded; attention outputs are convex combinations of
  values; the MLP acts on a bounded input).
- Continuous completion ("split" form): sub-layer j (attention or MLP of block j // 2) acts over its own time slot,
  dx/dt = 24 g_j(LN_j(x)). Euler with one step per slot (24 steps) is exactly the network.
- A bounded, smooth, time-piecewise-constant field has a global flow, and its time-1 map is a C^inf diffeomorphism of
  the token space R^{197 x 768}.
- Instantaneous change of variables along the flow, for a density q_t placed at depth t:
      log p_0(x0) = log q_t(x(t)) + int_0^t div F(x(s), s) ds.
  The right-hand side does not depend on t when the q_t are the exact pushforwards (Liouville consistency).
- ViT-B/16's patch embedding is a square linear map (16 * 16 * 3 = 768) and the CLS token starts at a constant. On
  that slice the formula is a density over images, up to a constant.

On slot j the divergence is the trace of one branch Jacobian. This script computes it EXACTLY in closed form at
about the cost of a forward pass, with no Hutchinson noise:
- attention: the diagonal token blocks of the softmax-attention Jacobian (value, query and key paths), through
  LayerNorm;
- MLP: per token.

Pilot (left-Riemann quadrature, one point per slot, i.e. at the deployed network's own states):
- tA[k], tM[k]: branch traces of block k. V_t: their cumulative sum up to depth t (log-volume change).
- g_t = log q_t(s_t). q_t is a Gaussian fit on train states at depth t: per-position means; one covariance shared
  by the 196 patch positions, plus a CLS covariance for t >= 1.
- L_t = g_t + V_t: the induced log-density of x0 with the base at depth t.

Usage: LADDER=imagenet python liouville_pilot.py test
       LADDER=imagenet python liouville_pilot.py run <name>=<teacher | folded timm .pt> ...
       LADDER=imagenet python liouville_pilot.py analyze <name> ...
"""
import math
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

OUT = "/data/trinhpn/uq_ckpt/imagenet/liouville"
N_FIT = int(os.environ.get("LV_N_FIT", "8000"))
BS = int(os.environ.get("LV_BS", "32"))
SUB = int(os.environ.get("LV_SUB", "1"))   # Euler sub-steps per slot: 1 = the deployed network; n > 1 -> the continuous completion


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------- closed-form branch traces
def ln_parts(x, norm):
    mu = x.mean(-1, keepdim=True)
    xc = x - mu
    sig = (xc.pow(2).mean(-1, keepdim=True) + norm.eps).sqrt()
    return xc / sig, sig[..., 0]


class BlockConst:
    """Per-block constants. Notation: G = diag(LN weight); Wq_h, Wk_h, Wv_h (dh x D) rows of head h; Wo_h (D x dh)."""

    @torch.no_grad()
    def __init__(self, blk):
        D = blk.norm1.weight.numel()
        H = blk.attn.num_heads
        dh = D // H
        g1 = blk.norm1.weight
        W = blk.attn.qkv.weight
        self.WqG = W[:D].view(H, dh, D) * g1
        self.WkG = W[D:2 * D].view(H, dh, D) * g1
        self.WvG = W[2 * D:].view(H, dh, D) * g1
        self.Wo = blk.attn.proj.weight.view(D, H, dh).permute(1, 0, 2).contiguous()     # [H, D, dh]
        self.tau_v = torch.einsum("hda,had->h", self.Wo, self.WvG)                       # tr(Wo_h Wv_h G)
        self.Mq = self.WqG @ self.Wo                                                     # Wq_h G Wo_h  [H, dh, dh]
        self.Mk = self.WkG @ self.Wo                                                     # Wk_h G Wo_h
        self.a = self.Wo.sum(1)                                                          # Wo_h^T 1     [H, dh]
        self.bv, self.bq, self.bk = self.WvG.sum(-1), self.WqG.sum(-1), self.WkG.sum(-1)  # W_h G 1
        g2 = blk.norm2.weight
        W1, W2 = blk.mlp.fc1.weight, blk.mlp.fc2.weight                                  # [M, D], [D, M]
        self.W1G = W1 * g2
        self.c = (self.W1G * W2.T).sum(-1)                                               # diag(W1 G2 W2)
        self.ef = W2.sum(0) * self.W1G.sum(-1)                                           # (W2^T 1)(W1 G2 1)
        self.D, self.H, self.dh = D, H, dh


def attn_traced(blk, K, x):
    """Attention branch out = proj(attn(LN1 x)) and tr(d out_i / d x_i) per token (sum over tokens = tr J)."""
    B, N, D = x.shape
    H, dh = K.H, K.dh
    xh, sig = ln_parts(x, blk.norm1)
    y = xh * blk.norm1.weight + blk.norm1.bias
    qkv = F.linear(y, blk.attn.qkv.weight, blk.attn.qkv.bias).view(B, N, 3, H, dh).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]                                                     # [B, H, N, dh]
    s = dh ** -0.5
    A = ((q @ k.transpose(-1, -2)) * s).softmax(-1)
    o = A @ v
    out = F.linear(o.transpose(1, 2).reshape(B, N, D), blk.attn.proj.weight, blk.attn.proj.bias)
    Aii = A.diagonal(dim1=-2, dim2=-1)                                                   # [B, H, N]
    u = torch.einsum("bnd,hda->bhna", xh, K.Wo)                                          # Wo_h^T xh_i
    wv = torch.einsum("bnd,had->bhna", xh, K.WvG)                                        # Wv_h G xh_i
    wq = torch.einsum("bnd,had->bhna", xh, K.WqG)
    wk = torch.einsum("bnd,had->bhna", xh, K.WkG)
    kbar = A @ k
    dot = lambda a, b: (a * b).sum(-1)  # noqa: E731
    # value path: A_ii Wo_h Wv_h J_LN
    Tv = Aii * (K.tau_v[None, :, None] - dot(K.a, K.bv)[None, :, None] / D - dot(u, wv) / D)
    # query path: (1/sqrt dh) Wo_h C_i Wq_h J_LN, C_i = sum_j A_ij (v_j - o_i)(k_j - kbar_i)^T
    kMv = torch.einsum("bhja,hac,bhjc->bhj", k, K.Mq, v)
    trCM = (A @ kMv[..., None])[..., 0] - torch.einsum("bhia,hac,bhic->bhi", kbar, K.Mq, o)
    av = torch.einsum("bhja,ha->bhj", v, K.a)
    kb = torch.einsum("bhja,ha->bhj", k, K.bq)
    aCb = (A @ (av * kb)[..., None])[..., 0] - torch.einsum("bhia,ha->bhi", o, K.a) * torch.einsum("bhia,ha->bhi", kbar, K.bq)
    uCw = (A * (u @ v.transpose(-1, -2)) * (wq @ k.transpose(-1, -2))).sum(-1) - dot(u, o) * dot(kbar, wq)
    Tq = s * (trCM - aCb / D - uCw / D)
    # key path: (A_ii / sqrt dh) Wo_h (v_i - o_i) q_i^T Wk_h J_LN
    vo = v - o
    qMk = torch.einsum("bhia,hac,bhic->bhi", q, K.Mk, vo)
    Tk = Aii * s * (qMk - torch.einsum("bhia,ha->bhi", vo, K.a) * torch.einsum("bhia,ha->bhi", q, K.bk) / D
                    - dot(u, vo) * dot(q, wk) / D)
    return out, (Tv + Tq + Tk).sum(1) / sig


def mlp_traced(blk, K, x):
    """MLP branch out = fc2(gelu(fc1(LN2 x))) and tr(d out_i / d x_i) per token."""
    D = x.shape[-1]
    xh, sig = ln_parts(x, blk.norm2)
    y = xh * blk.norm2.weight + blk.norm2.bias
    a = F.linear(y, blk.mlp.fc1.weight, blk.mlp.fc1.bias)
    gp = 0.5 * (1 + torch.erf(a / math.sqrt(2))) + a * torch.exp(-0.5 * a * a) / math.sqrt(2 * math.pi)
    out = F.linear(F.gelu(a), blk.mlp.fc2.weight, blk.mlp.fc2.bias)
    p = xh @ blk.mlp.fc2.weight                                                          # W2^T xh
    r = xh @ K.W1G.T                                                                     # W1 G2 xh
    return out, (gp @ K.c - gp @ K.ef / D - (gp * p * r).sum(-1) / D) / sig


def check_block(blk):
    assert isinstance(blk.ls1, torch.nn.Identity) and isinstance(blk.ls2, torch.nn.Identity)
    assert isinstance(blk.attn.q_norm, torch.nn.Identity) and isinstance(blk.attn.k_norm, torch.nn.Identity)
    assert isinstance(blk.mlp.act, torch.nn.GELU) and blk.mlp.act.approximate == "none"
    for mod in (getattr(blk.attn, "norm", None), getattr(blk.mlp, "norm", None)):   # timm's optional inner norms
        assert mod is None or isinstance(mod, torch.nn.Identity)


# ----------------------------------------------------------------- unit test against brute-force Jacobians
def test():
    torch.backends.cuda.matmul.allow_tf32 = False
    vit = load_fm("cpu").double().eval()
    x0 = torch.from_numpy(np.asarray(get_npy("val_x0")[val_split()["test"][:1]], dtype=np.float64))
    tok = [0, 5, 77, 150]
    with torch.no_grad():
        h = x0
        states = []
        for blk in vit.blocks:
            states.append(h)
            h = blk(h)
    for kb in (0, 5, 11):
        blk = vit.blocks[kb]
        blk.attn.fused_attn = False
        check_block(blk)
        K = BlockConst(blk)
        x = states[kb][:, tok].clone()                                                   # 4 real tokens at depth kb
        fA = lambda z: blk.attn(blk.norm1(z.view(1, 4, -1))).reshape(-1)  # noqa: E731
        fM = lambda z: blk.mlp(blk.norm2(z.view(1, 4, -1))).reshape(-1)  # noqa: E731
        JA = torch.autograd.functional.jacobian(fA, x.reshape(-1))
        JM = torch.autograd.functional.jacobian(fM, x.reshape(-1))
        with torch.no_grad():
            outA, tA = attn_traced(blk, K, x)
            outM, tM = mlp_traced(blk, K, x)
            ref = blk.attn(blk.norm1(x))
        print(f"block {kb}: attn out max|diff| {float((outA - ref).abs().max()):.2e}; "
              f"tr J_attn brute {float(JA.trace()):.6f} closed {float(tA.sum()):.6f}; "
              f"tr J_mlp brute {float(JM.trace()):.6f} closed {float(tM.sum()):.6f}")
        # per-token diagonal blocks too
        d = x.shape[-1]
        per = [float(JA[i * d:(i + 1) * d, i * d:(i + 1) * d].trace()) for i in range(4)]
        print(f"   attn per-token brute {np.round(per, 5).tolist()} closed {np.round(tA[0].numpy(), 5).tolist()}")


# ----------------------------------------------------------------- pilot
def load_model(spec, device):
    vit = load_fm(device).eval()
    if spec != "teacher":
        vit.load_state_dict(torch.load(spec, map_location=device))
    for blk in vit.blocks:
        check_block(blk)
        blk.attn.fused_attn = False
    return vit


def eval_sets():
    sp = val_split()
    test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False))
    sets = {"test": ("val", test), "imagenet_o": ("imagenet_o", None), "dtd": ("dtd", None), "noise": ("noise", None),
            "shift": ("shift", np.arange(0, 20000, 5))}
    return sets


def x0_batches(src, idx):
    arr = get_npy(f"{src}_x0")
    if idx is None:
        idx = np.arange(len(arr))
    for i in range(0, len(idx), BS):
        yield idx[i:i + BS], torch.from_numpy(np.asarray(arr[idx[i:i + BS]], dtype=np.float32))


@torch.no_grad()
def forward_traced(vit, consts, x):
    """States at the 13 block boundaries (generator-free: returns lists) and per-block branch traces [B, 12]."""
    states, tA, tM = [x], [], []
    for blk, K in zip(vit.blocks, consts):
        ta_sum = tm_sum = 0
        for _ in range(SUB):          # slot field 24 g(x), SUB Euler steps of size 1/(24 SUB): x += g(x)/SUB, int div += tr J/SUB
            out, ta = attn_traced(blk, K, x)
            x = x + out / SUB
            ta_sum = ta_sum + ta.sum(-1) / SUB
        for _ in range(SUB):
            out, tm = mlp_traced(blk, K, x)
            x = x + out / SUB
            tm_sum = tm_sum + tm.sum(-1) / SUB
        states.append(x)
        tA.append(ta_sum)
        tM.append(tm_sum)
    return states, torch.stack(tA, 1), torch.stack(tM, 1)


@torch.no_grad()
def fit_gaussians(vit, consts, device):
    """Per depth t = 0..12: per-position means, a covariance shared by the 196 patch positions, a CLS covariance."""
    idx = np.sort(np.random.default_rng(1).choice(len(get_npy("train_x0")), N_FIT, replace=False))
    S1 = torch.zeros(13, 197, 768, dtype=torch.float64, device=device)
    SP = torch.zeros(13, 768, 768, dtype=torch.float64, device=device)
    SC = torch.zeros(13, 768, 768, dtype=torch.float64, device=device)
    n = 0
    for _, xb in x0_batches("train", idx):
        states, _, _ = forward_traced(vit, consts, xb.to(device))
        for t, s in enumerate(states):
            s = s.double()
            S1[t] += s.sum(0)
            p = s[:, 1:].reshape(-1, 768)
            SP[t] += p.T @ p
            SC[t] += s[:, 0].T @ s[:, 0]
        n += len(xb)
    mu = S1 / n
    covP = SP / (n * 196) - torch.einsum("tid,tie->tde", mu[:, 1:], mu[:, 1:]) / 196
    covC = SC / n - torch.einsum("td,te->tde", mu[:, 0], mu[:, 0])
    out = {"mu": mu}
    for name, cov in (("P", covP), ("C", covC)):
        prec, logdet = [], []
        for t in range(13):
            if name == "C" and t == 0:      # the CLS token is a constant at depth 0: no density there (gauss_logp skips it)
                prec.append(torch.eye(768, dtype=torch.float64, device=device))
                logdet.append(torch.zeros((), dtype=torch.float64, device=device))
                continue
            c = cov[t] + 1e-4 * cov[t].diagonal().mean() * torch.eye(768, dtype=torch.float64, device=device)
            L = torch.linalg.cholesky(c)
            logdet.append(2 * L.diagonal().log().sum())
            prec.append(torch.cholesky_inverse(L))
        out[f"prec{name}"] = torch.stack(prec)
        out[f"logdet{name}"] = torch.stack(logdet)
    log(f"Gaussians fit on {n} train images; patch logdet {out['logdetP'][[0, 6, 12]].tolist()}")
    return out


def gauss_logp(G, states):
    """log q_t(s_t) per image: patch part [B, 13] and CLS part [B, 13] (CLS part 0 at t = 0: it is constant there)."""
    lp, lc = [], []
    c0 = 768 * math.log(2 * math.pi)
    for t, s in enumerate(states):
        d = s.double() - G["mu"][t]
        dp = d[:, 1:]
        qf = torch.einsum("bid,de,bie->b", dp, G["precP"][t], dp)
        lp.append(-0.5 * (qf + 196 * (G["logdetP"][t] + c0)))
        if t == 0:
            lc.append(torch.zeros_like(qf))
        else:
            dc = d[:, 0]
            lc.append(-0.5 * (torch.einsum("bd,de,be->b", dc, G["precC"][t], dc) + G["logdetC"][t] + c0))
    return torch.stack(lp, 1), torch.stack(lc, 1)


@torch.no_grad()
def run(specs):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(OUT, exist_ok=True)
    device = pick_gpu(6000)
    for name, spec in specs.items():
        vit = load_model(spec, device)
        consts = [BlockConst(b) for b in vit.blocks]
        G = fit_gaussians(vit, consts, device)
        res = {}
        for sname, (src, idx) in eval_sets().items():
            t0, acc = time.time(), {k: [] for k in ("tA", "tM", "gp", "gc", "logits")}
            for _, xb in x0_batches(src, idx):
                states, tA, tM = forward_traced(vit, consts, xb.to(device))
                gp, gc = gauss_logp(G, states)
                acc["tA"].append(tA.double().cpu())
                acc["tM"].append(tM.double().cpu())
                acc["gp"].append(gp.cpu())
                acc["gc"].append(gc.cpu())
                acc["logits"].append(readout(vit, states[-1])[1].float().cpu())
            for k, v in acc.items():
                res[f"{sname}_{k}"] = torch.cat(v).numpy()
            lab = np.asarray(get_npy(f"{src}_labels", mmap=False))
            res[f"{sname}_y"] = lab if idx is None else lab[idx]
            log(f"{name} {sname}: {len(res[f'{sname}_y'])} images in {time.time() - t0:.0f} s; "
                f"mean V12 {res[f'{sname}_tA'].sum(1).mean() + res[f'{sname}_tM'].sum(1).mean():.1f}")
        np.savez(f"{OUT}/liouville_{name}.npz", **res)
        log(f"saved {OUT}/liouville_{name}.npz")
    log(f"LIOUVILLE_RUN_DONE (SUB={SUB})")


# ----------------------------------------------------------------- analysis
OOD = ("imagenet_o", "dtd", "noise")


def load_res(name):
    """Per set: L_t, g_t, V_t [n, 13], the CLS part gc, branch traces, softmax entropy / 1 - MSP, predictions, labels."""
    R = np.load(f"{OUT}/liouville_{name}.npz")
    S = {}
    for s in ("test",) + OOD + ("shift",):
        tA, tM = R[f"{s}_tA"], R[f"{s}_tM"]
        V = np.concatenate([np.zeros((len(tA), 1)), np.cumsum(tA + tM, 1)], 1)
        g = R[f"{s}_gp"] + R[f"{s}_gc"]
        lg = R[f"{s}_logits"].astype(np.float64)
        lg = lg - lg.max(1, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(1, keepdims=True)
        S[s] = {"L": g + V, "g": g, "V": V, "gc": R[f"{s}_gc"], "tA": tA, "tM": tM, "pred": p.argmax(1), "y": R[f"{s}_y"],
                "ent": -(p * np.log(np.clip(p, 1e-12, 1))).sum(1), "msp": 1 - p.max(1)}
    return S


def scores(d, c):
    """Scores, high = OOD. c: per-depth ID centres of L_t (one scalar per depth, estimated on the ID test set)."""
    L, g, V = d["L"], d["g"], d["V"]
    Z = L - c
    return {"entropy": d["ent"],
            "-g0  patch Gaussian, no flow": -g[:, 0],
            "-g12 Gaussian at depth 12, no volume": -g[:, 12],
            "-L12 Liouville density": -L[:, 12],
            "-L6  Liouville density, base at 6": -L[:, 6],
            "+V12 log-volume": V[:, 12],
            "-V12": -V[:, 12],
            "-(L12-L0) complexity ratio": -(L[:, 12] - L[:, 0]),
            "|L12-c| typicality": np.abs(Z[:, 12]),
            "std_t(L_t-c_t) Liouville gap": Z[:, 1:].std(1),
            "-sum gc_t CLS depth Gaussians": -d["gc"][:, 1:].sum(1)}


def analyze(names):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict

    def within_bins(score, y, msp, bins=10):
        edges = np.quantile(msp, np.linspace(0, 1, bins + 1))
        b = np.clip(np.searchsorted(edges, msp, side="right") - 1, 0, bins - 1)
        num = den = 0
        for j in range(bins):
            m = b == j
            if m.sum() > 20 and 0 < y[m].mean() < 1:
                num += m.sum() * roc_auc_score(y[m], score[m])
                den += m.sum()
        return 100 * num / max(den, 1)

    def logreg(feats, y):
        X = np.column_stack(feats)
        X = (X - X.mean(0)) / (X.std(0) + 1e-12)
        p = cross_val_predict(LogisticRegression(max_iter=5000), X, y, cv=5, method="predict_proba")[:, 1]
        return 100 * roc_auc_score(y, p)

    for name in names:
        S = load_res(name)
        T = S["test"]
        c = T["L"].mean(0)
        print(f"\n=== {name}: test acc {100 * (T['pred'] == T['y']).mean():.2f}")
        print("branch traces, test mean per block: attn " + " ".join(f"{v:.0f}" for v in T["tA"].mean(0))
              + " | mlp " + " ".join(f"{v:.0f}" for v in T["tM"].mean(0)))
        for s in ("test",) + OOD:
            d = S[s]
            print(f"  {s:10s} V12 {d['V'][:, 12].mean():10.1f} (sd {d['V'][:, 12].std():7.1f}) | g0 {d['g'][:, 0].mean():10.1f} "
                  f"g12 {d['g'][:, 12].mean():10.1f} | L_t at t=0,3,6,9,12: " + " ".join(f"{d['L'][:, t].mean():.0f}" for t in (0, 3, 6, 9, 12)))
        ST = scores(T, c)
        print(f"OOD AUROC / within-MSP-decile AUROC (high = OOD; 50 = no signal, < 50 = Nalisnick-type inversion)")
        print(f"  {'score':40s} " + " ".join(f"{o:>14s}" for o in OOD))
        SO = {o: scores(S[o], c) for o in OOD}
        ys = {o: np.r_[np.zeros(len(T["ent"])), np.ones(len(S[o]["ent"]))] for o in OOD}
        msps = {o: np.r_[T["msp"], S[o]["msp"]] for o in OOD}
        for k in ST:
            row = []
            for o in OOD:
                v = np.r_[ST[k], SO[o][k]]
                row.append(f"{100 * roc_auc_score(ys[o], v):5.1f} / {within_bins(v, ys[o], msps[o]):4.1f}")
            print(f"  {k:40s} " + " ".join(f"{r:>14s}" for r in row))
        print("per-depth AUROC t = 0..12:")
        for o in OOD:
            for lab, key, sign in (("-L_t", "L", -1), ("-g_t", "g", -1), ("+V_t", "V", 1)):
                a = [100 * roc_auc_score(ys[o], sign * np.r_[T[key][:, t], S[o][key][:, t]]) if t or key != "V" else 50.0
                     for t in range(13)]
                print(f"  {o:10s} {lab}: " + " ".join(f"{v:5.1f}" for v in a))
        print("5-fold logistic regression AUROC:")
        for o in OOD:
            y, cat = ys[o], lambda k: np.r_[T[k], S[o][k]]  # noqa: E731
            ent = cat("ent")
            tr = np.r_[np.column_stack([T["tA"], T["tM"]]), np.column_stack([S[o]["tA"], S[o]["tM"]])]
            print(f"  {o:10s} ent {logreg([ent], y):5.1f} | +(-L12) {logreg([ent, -cat('L')[:, 12]], y):5.1f} "
                  f"| +13 L_t {logreg([ent, cat('L')], y):5.1f} | +13 g_t {logreg([ent, cat('g')], y):5.1f} "
                  f"| +13 g_t +24 traces {logreg([ent, cat('g'), tr], y):5.1f} | +CLS gc_t {logreg([ent, cat('gc')[:, 1:]], y):5.1f}")
        Sh = S["shift"]
        e = (Sh["pred"] != Sh["y"]).astype(float)
        sh = scores(Sh, c)
        print("shift error detection AUROC: " + "  ".join(f"{k.split()[0]} {100 * roc_auc_score(e, v):.1f}" for k, v in sh.items()))


def convergence(a, b):
    """Two runs on the same images (e.g. SUB=1 vs SUB=2): agreement of the log-volume and of the predictions."""
    A, B = load_res(a), load_res(b)
    for s in ("test",) + OOD:
        va, vb = A[s]["V"][:, 12], B[s]["V"][:, 12]
        print(f"{s:10s} V12 {a} {va.mean():10.1f}  {b} {vb.mean():10.1f}  corr {np.corrcoef(va, vb)[0, 1]:.4f}  "
              f"mean|diff| {np.abs(va - vb).mean():8.1f}  pred agree {100 * (A[s]['pred'] == B[s]['pred']).mean():.2f}%")
    for nm, R in ((a, A), (b, B)):
        print(f"{nm}: test acc {100 * (R['test']['pred'] == R['test']['y']).mean():.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "test":
        test()
    elif cmd == "run":
        run(dict(a.split("=", 1) for a in sys.argv[2:]))
    elif cmd == "analyze":
        analyze(sys.argv[2:])
    elif cmd == "convergence":
        convergence(sys.argv[2], sys.argv[3])
