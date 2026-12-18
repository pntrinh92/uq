"""Flow as the main model: uncertainty from the flow itself (2026-11-27).

Model at test time (no teacher): cached patch embedding x0 -> 12 Euler steps of the FlowNet -> the frozen final
norm + head. The teacher's blocks are never run here.

Ours. Laplace over the FlowNet's output layer `out` (Linear 768 -> 768, shared by all 12 steps, 590k parameters),
KFAC-reduce (Eschenhagen et al., NeurIPS 2023: one loss per image, weights shared over steps and tokens) of the exact
generalized Gauss-Newton of the label cross-entropy, back-propagated through the whole rollout and the head:
  A = mean over images of a a^T, a = [mean over steps and tokens of the input h of `out`; 1]
  B = mean over images of sum_c g_c g_c^T, g_c = J^T L[:, c], with the softmax Hessian diag(p) - p p^T = L L^T and
      J = d logits / d(output of `out`) summed over steps and tokens (the gradient of a per-image bias added to `out`
      at every step and token; one backward pass per class; Monte-Carlo Fisher with FL_MC labels when C > 10)
  precision = N A (x) B + tau I, N = 45,000 training images; A and B are estimated on FL_N_FIT of them.
Predictive, two ways:
  sampling (modes coherent, incoherent): S posterior samples of (dW, db) pushed through the nonlinear rollout.
    "coherent" applies one sample at all 12 steps (the parameters are uncertain, not the steps; as CoMP);
    "incoherent" (ablation) draws a fresh sample at every step (independent per-step noise, as BayesDiff or the
    Brownian noise of Thrust 1). p = mean of the S softmaxes. First run (2026-11-27): coherent collapses to the
    deterministic flow (tuned tau at the upper edge), the known failure of sampling a Laplace posterior through a
    nonlinear network (Immer et al., AISTATS 2021).
  linearized (mode glm; the GLM predictive, i.e. CoMP's first-order propagation): logits ~ N(f, J S J^T) with J the
    Jacobian of the logits w.r.t. (W, b) of `out` through the whole rollout. glm_coherent: J = sum_k J_k (one
    parameter value for all steps); glm_incoherent: covariance sum_k J_k S J_k^T. 256 logit samples per image.

Baselines on the same flow: deterministic (MSP), temperature scaling, last-layer Laplace of the head only (full GGN
over the 7,690 head parameters; the logits are linear in them, so this is the exact linearized posterior; 100 MC
samples). Reference: the teacher ViT (MSP). Every method tunes one scalar on calB (2,500 of the 5k images held out
from training): T, or tau by NLL.

Metrics. 10k test: acc, NLL, ECE (15 bins), Brier, misclassification AUROC / AURC / FPR at 95% TPR (score: max
probability; DIRECTOR's failure-prediction metrics). OOD AUROC (test vs svhn, the other CIFAR, lsun, dtd, noise;
scores: 1 - max probability, entropy, mutual information). CIFAR-C subset (shift): acc, NLL, ECE, per severity.

Usage: LADDER=cifar10 python flow_laplace.py <tag>            # e.g. ode_dset_ourloss; FL_SMOKE=1 for a quick check
Output: results_<ladder>/flow_laplace_<tag>.json, per-image probabilities features/<tag>_lap_<method>_<set>_probs.npy,
KFAC factors ckpt/<tag>_kfac_out.pt (reused on a rerun).
"""
import os
import sys
import time

TAG = sys.argv[1]
os.environ.setdefault("LADDER", "cifar10")
os.environ.update(COMPILE_FROM="0", COMPILE_DEPTH="6", COMPILE_ADAPTER_RANK="0", COMPILE_TAG=TAG)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder"))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from compile_flow import CKPT, K0, N_BLOCKS, FlowNet, load_models, timestep_embedding  # noqa: E402
from inl_common import FEAT, LADDER, get_npy, pick_gpu, readout, save_json, val_split  # noqa: E402

SMOKE = os.environ.get("FL_SMOKE") == "1"
N_FIT = 32 if SMOKE else int(os.environ.get("FL_N_FIT", "10000"))
S = 4 if SMOKE else int(os.environ.get("FL_SAMPLES", "16"))
S_TUNE = 2 if SMOKE else int(os.environ.get("FL_SAMPLES_TUNE", "8"))
N_TUNE = 48 if SMOKE else int(os.environ.get("FL_N_TUNE", "1000"))
N_MC = int(os.environ.get("FL_MC", "4"))
MODES = os.environ.get("FL_MODES", "coherent,incoherent,glm").split(",")
OOD_N = int(os.environ.get("FL_OOD_N", "0"))                       # 0: every OOD image
SHIFT_PER_CELL = int(os.environ.get("FL_SHIFT_PER_CELL", "400"))   # CIFAR-C: 400 images per corruption x severity
BS_GLM, S_GLM = 16, 256
GLM_TAUS = 10.0 ** np.arange(-2, 12.01, 0.5)
S_HEAD = 100
BS_FIT, BS_EVAL = 16, 16
N_TRAIN = 45_000
DT = 1.0 / N_BLOCKS
OTHER = "cifar100" if LADDER == "cifar10" else "cifar10"
OOD = ["svhn", OTHER, "lsun", "dtd", "noise"]
KFAC_SUFFIX = "_smoke" if SMOKE else ""
SUFFIX = KFAC_SUFFIX + os.environ.get("FL_SUFFIX", "")   # output name; parallel runs with different FL_MODES
assert K0 == 0, "all-12 compile expected"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def take(name, idx):
    a = get_npy(name)
    a = np.asarray(a[idx])
    return a[:, 0] if a.ndim == 3 and name.endswith("logits") else a


def step(net, x, k, pert=None):
    """One Euler step exactly as compile_flow.euler_rollout; pert(h) is added to the output of `out` (the normalized
    velocity). Returns the next state and h, the input of `out`."""
    t = torch.full((x.shape[0],), k * DT, device=x.device)
    c = net.t_mlp(timestep_embedding(t))
    kb = net.block_index(t)
    hx = x
    for blk in net.blocks:
        hx = blk(hx, c, kb)
    sh, sc = net.ada(F.silu(c))[:, None].chunk(2, dim=-1)
    h = net.norm(hx) * (1 + sc) + sh
    o = net.out(h)
    if pert is not None:
        o = o + pert(h)
    return x + DT * (net.v_sigma[kb][:, None] * o + net.v_mu[kb][:, None]), h


def x0_batch(arr, idx, device):
    return torch.from_numpy(np.asarray(arr[idx], dtype=np.float32)).to(device)


def entropy(p):
    return -(p * torch.log(p.clamp_min(1e-12))).sum(-1)


# ----------------------------------------------------------------------------------------------- KFAC Laplace of `out`
def fit_kfac(net, vit, device):
    x0 = get_npy("train_x0")
    assert len(x0) == N_TRAIN, len(x0)
    idx = np.sort(np.random.default_rng(0).choice(N_TRAIN, N_FIT, replace=False))
    A = torch.zeros(769, 769, dtype=torch.float64, device=device)
    B = torch.zeros(768, 768, dtype=torch.float64, device=device)

    def step_beta(x, k, beta):
        x, h = step(net, x, k, lambda h: beta)
        return x, h.float().mean(1).detach()

    t0 = time.time()
    for i in range(0, N_FIT, BS_FIT):
        xb = x0_batch(x0, idx[i:i + BS_FIT], device)
        n = len(xb)
        beta = torch.zeros(n, 1, 768, device=device, requires_grad=True)
        a = torch.zeros(n, 768, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = xb
            for k in range(N_BLOCKS):
                x, hm = checkpoint(step_beta, x, k, beta, use_reentrant=False)
                a += hm
            logits = readout(vit, x)[1].float()
        p = logits.softmax(-1).detach()
        C = p.shape[1]
        a = torch.cat([a / N_BLOCKS, torch.ones(n, 1, device=device)], 1).double()
        A += a.T @ a
        if C <= 10:   # exact GGN: columns of L, L[:, c] = sqrt(p_c) (e_c - p)
            eye = torch.eye(C, device=device)
            dirs = [p[:, c:c + 1].sqrt() * (eye[c] - p) for c in range(C)]
        else:         # Monte-Carlo Fisher (equal to the GGN in expectation for softmax cross-entropy)
            dirs = [(p - F.one_hot(torch.multinomial(p, 1)[:, 0], C).float()) / N_MC ** 0.5 for _ in range(N_MC)]
        for j, l in enumerate(dirs):
            g, = torch.autograd.grad((logits * l).sum(), beta, retain_graph=j < len(dirs) - 1)
            g = g[:, 0].double()
            B += g.T @ g
        if (i // BS_FIT) % 50 == 0:
            log(f"KFAC fit {i + n}/{N_FIT} images, {(time.time() - t0) / (i + n):.3f} s/image")
    return A / N_FIT, B / N_FIT


class KFACPosterior:
    def __init__(self, A, B):
        la, Ua = torch.linalg.eigh(A)
        lb, Ub = torch.linalg.eigh(B)
        self.la, self.Ua = la.clamp_min(0).float(), Ua.float()
        self.lb, self.Ub = lb.clamp_min(0).float(), Ub.float()

    def sample(self, tau, n, gen):
        """n samples of (dW (n, 768, 768), db (n, 768)) from N(0, (N A (x) B + tau I)^-1)."""
        D = (N_TRAIN * self.lb[:, None] * self.la[None, :] + tau).rsqrt()
        E = torch.randn(n, 768, 769, generator=gen, device=self.la.device)
        dWb = self.Ub @ (E * D) @ self.Ua.T
        return dWb[..., :768].contiguous(), dWb[..., 768].contiguous()


def make_pert(dW, db, n):
    """Batched perturbation for a sample-major batch (sample s holds rows s*n ... s*n + n - 1)."""
    s = dW.shape[0]

    def pert(h):
        hs = h.view(s, n, *h.shape[1:])
        return (torch.einsum("sbpd,sed->sbpe", hs, dW) + db[:, None, None]).reshape(h.shape)
    return pert


@torch.no_grad()
def predict(net, vit, arr, idx, device, mode, post=None, tau=None, n_samples=1, seed=0):
    """Mean predictive probabilities (n, C) and mean member entropy (n,). mode: det | coherent | incoherent."""
    gen = torch.Generator(device=device).manual_seed(seed)
    fixed = post.sample(tau, n_samples, gen) if mode == "coherent" else None
    probs, ment = [], []
    for i in range(0, len(idx), BS_EVAL):
        xb = x0_batch(arr, idx[i:i + BS_EVAL], device)
        n = len(xb)
        s = 1 if mode == "det" else n_samples
        x = xb.repeat(s, 1, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(N_BLOCKS):
                pert = None if mode == "det" else make_pert(*(fixed if mode == "coherent" else
                                                              post.sample(tau, n_samples, gen)), n)
                x, _ = step(net, x, k, pert)
            lg = readout(vit, x)[1].float()
        p = lg.softmax(-1).view(s, n, -1)
        probs.append(p.mean(0).cpu())
        ment.append(entropy(p).mean(0).cpu())
    return torch.cat(probs).double().numpy(), torch.cat(ment).double().numpy()


def glm_pass(net, vit, post, arr, idx, device, taus):
    """Linearized predictive of the KFAC posterior of `out`. Returns the logits f (n, C) and, for every tau, the
    logit covariances of the coherent (J S J^T, J = sum_k J_k) and incoherent (sum_k J_k S J_k^T) versions (n, C, C).
    J_k is obtained from per-position gradients (one backward pass per class) at the output of `out` at step k, in
    the eigenbases of the KFAC factors, where S is diagonal: 1 / (N lam_B lam_A + tau)."""
    Dinv = [(N_TRAIN * post.lb[:, None] * post.la[None, :] + t).reciprocal() for t in taus]   # (768, 769) each

    def step_full(x, k, beta):
        x, h = step(net, x, k, lambda h: beta)
        return x, h.detach()

    def quad(G1, G2, D):   # sum_ij G1[n, c, i, j] G2[n, e, i, j] D[i, j] -> (n, C, C)
        return torch.einsum("ncij,neij->nce", G1 * D, G2)

    f_all, cov_c, cov_i = [], [[] for _ in taus], [[] for _ in taus]
    for i in range(0, len(idx), BS_GLM):
        xb = x0_batch(arr, idx[i:i + BS_GLM], device)
        n, P = xb.shape[0], xb.shape[1]
        betas = [torch.zeros(n, P, 768, device=device, requires_grad=True) for _ in range(N_BLOCKS)]
        hs = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = xb
            for k in range(N_BLOCKS):
                x, h = checkpoint(step_full, x, k, betas[k], use_reentrant=False)
                hs.append(h)
            logits = readout(vit, x)[1].float()
        C = logits.shape[1]
        grads = [torch.autograd.grad(logits[:, c].sum(), betas, retain_graph=c < C - 1) for c in range(C)]
        with torch.no_grad():
            ones = torch.ones(n, P, 1, device=device)
            Gsum = torch.zeros(n, C, 768, 769, device=device)
            ci = [torch.zeros(n, C, C, device=device) for _ in taus]
            for k in range(N_BLOCKS):
                aR = torch.cat([hs[k].float(), ones], -1) @ post.Ua                       # (n, P, 769)
                Gk = torch.stack([torch.einsum("npi,npj->nij", grads[c][k].float() @ post.Ub, aR)
                                  for c in range(C)], 1)                                  # (n, C, 768, 769)
                Gsum += Gk
                for j, D in enumerate(Dinv):
                    ci[j] += quad(Gk, Gk, D)
            f_all.append(logits.detach().double().cpu())
            for j, D in enumerate(Dinv):
                cov_c[j].append(quad(Gsum, Gsum, D).double().cpu())
                cov_i[j].append(ci[j].double().cpu())
        del grads, Gsum, Gk, hs
    return (torch.cat(f_all), [torch.cat(c) for c in cov_c], [torch.cat(c) for c in cov_i])


def gauss_predictive(f, cov, seed=0):
    """Mean softmax and mean member entropy under logits ~ N(f, cov), S_GLM samples (symmetric square root)."""
    w, V = torch.linalg.eigh(cov)
    R = V * w.clamp_min(0).sqrt()[:, None]
    gen = torch.Generator().manual_seed(seed)
    eps = torch.randn(f.shape[0], S_GLM, f.shape[1], generator=gen, dtype=torch.float64)
    p = (f[:, None] + eps @ R.transpose(-1, -2)).softmax(-1)
    return p.mean(1).numpy(), entropy(p).mean(1).numpy()


# ------------------------------------------------------------------------------------------ last-layer Laplace (head)
class HeadLaplace:
    """Full-GGN Laplace over the head (W, b); logits = W z + b with z the flow's post-norm CLS."""

    def __init__(self, vit, z_train, device):
        self.device = device
        W, b = vit.head.weight.detach().double(), vit.head.bias.detach().double()
        self.C = W.shape[0]
        self.theta = torch.cat([W, b[:, None]], 1).to(device)          # (C, 769)
        zt = self.aug(z_train)
        p = (zt @ self.theta.T).softmax(-1)
        G = torch.zeros(self.C, 769, self.C, 769, dtype=torch.float64, device=device)
        for c in range(self.C):
            for e in range(c, self.C):
                h = (p[:, c] * (float(c == e) - p[:, e]))[:, None]
                blk = (zt * h).T @ zt
                G[c, :, e, :] = blk
                G[e, :, c, :] = blk.T
        self.G = G.reshape(self.C * 769, self.C * 769)

    def aug(self, z):
        z = torch.as_tensor(np.asarray(z, dtype=np.float64), device=self.device)
        return torch.cat([z, torch.ones(len(z), 1, dtype=torch.float64, device=self.device)], 1)

    def predict(self, z, tau, seed=0):
        P = self.G + tau * torch.eye(len(self.G), dtype=torch.float64, device=self.device)
        L = torch.linalg.cholesky(P)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        eps = torch.randn(len(self.G), S_HEAD, generator=gen, dtype=torch.float64, device=self.device)
        th = self.theta[None] + torch.linalg.solve_triangular(L.T, eps, upper=True).T.reshape(S_HEAD, self.C, 769)
        zt = self.aug(z)
        p = torch.einsum("ni,sci->snc", zt, th).softmax(-1)
        return p.mean(0).cpu().numpy(), entropy(p).mean(0).cpu().numpy()


# ------------------------------------------------------------------------------------------------------------- metrics
def softmax_np(lg):
    lg = lg - lg.max(-1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(-1, keepdims=True)


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - (pred[m] == y[m]).mean())
    return float(e)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def id_metrics(p, y):
    conf, pred = p.max(1), p.argmax(1)
    err = pred != y
    out = {"acc": float(1 - err.mean()), "nll": nll(p, y), "ece": ece(p, y),
           "brier": float(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean())}
    if 0 < err.sum() < len(err):
        out["auroc_misc"] = float(roc_auc_score(~err, conf))
        fpr, tpr, _ = roc_curve(~err, conf)
        out["fpr95"] = float(fpr[np.searchsorted(tpr, 0.95)])
    order = np.argsort(-conf, kind="stable")
    out["aurc"] = float((np.cumsum(err[order]) / np.arange(1, len(y) + 1)).mean())
    return out


def scores(p, ment=None):
    H = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    s = {"msp": 1 - p.max(1), "entropy": H}
    if ment is not None:
        s["mi"] = H - ment
    return s


def ood_auroc(s_id, s_ood):
    return float(roc_auc_score(np.r_[np.zeros(len(s_id)), np.ones(len(s_ood))], np.r_[s_id, s_ood]))


def evaluate(pred_fn, sets, y_of, with_mi):
    """pred_fn(set) -> (p, member entropy or None). Returns ID, OOD and shift metrics."""
    p_id, m_id = pred_fn("test")
    res = {"test": id_metrics(p_id, y_of["test"])}
    s_id = scores(p_id, m_id if with_mi else None)
    res["ood"] = {}
    for name in OOD:
        p_o, m_o = pred_fn(name)
        s_o = scores(p_o, m_o if with_mi else None)
        res["ood"][name] = {k: ood_auroc(s_id[k], s_o[k]) for k in s_id}
    res["ood"]["mean"] = {k: float(np.mean([res["ood"][n][k] for n in OOD])) for k in s_id}
    if "shift" in sets:
        p_s, _ = pred_fn("shift")
        y = y_of["shift"]
        sev = (np.asarray(sets["shift"]) // 400) % 5 + 1
        res["shift"] = {"all": {k: v for k, v in id_metrics(p_s, y).items() if k in ("acc", "nll", "ece")}}
        for s in range(1, 6):
            m = sev == s
            res["shift"][f"sev{s}"] = {"acc": float((p_s[m].argmax(1) == y[m]).mean()), "ece": ece(p_s[m], y[m])}
    return res


# ---------------------------------------------------------------------------------------------------------------- main
def main():
    device = pick_gpu(int(os.environ.get("FL_MIN_FREE_MB", "4500")))
    vit = load_models(device).eval()
    net = FlowNet().to(device)
    net.load_state_dict(torch.load(f"{CKPT}/{TAG}_flownet.pt", map_location=device))
    net.eval()
    for prm in net.parameters():
        prm.requires_grad_(False)
    sp = val_split()
    lim = (lambda a: a[:48]) if SMOKE else (lambda a: a)
    def ood_idx(n):
        m = len(get_npy(f"{n}_labels"))
        return np.sort(np.random.default_rng(4).choice(m, OOD_N, replace=False)) if 0 < OOD_N < m else np.arange(m)
    sets = {"test": lim(np.sort(sp["test"])), **{n: lim(ood_idx(n)) for n in OOD}}
    if not SMOKE:   # CIFAR-C: cell = corruption x severity, 400 images each; keep the first SHIFT_PER_CELL per cell
        n_cells = len(get_npy("shift_labels")) // 400
        sets["shift"] = np.array([c * 400 + j for c in range(n_cells) for j in range(SHIFT_PER_CELL)])
    src = {"test": "val", **{n: n for n in OOD}, "shift": "shift"}
    y_of = {k: np.asarray(get_npy(f"{src[k]}_labels", mmap=False)[v]).astype(np.int64) for k, v in sets.items()}
    calB = np.sort(sp["calB"])
    tune_idx = np.sort(np.random.default_rng(3).choice(calB, min(N_TUNE, len(calB)), replace=False))
    y_val = np.asarray(get_npy("val_labels", mmap=False)).astype(np.int64)
    out = {"tag": TAG, "ladder": LADDER, "n_fit": N_FIT, "samples": S, "samples_tune": S_TUNE, "n_tune": len(tune_idx),
           "modes": MODES, "set_sizes": {k: len(v) for k, v in sets.items()}}

    def dump():
        save_json(out, f"flow_laplace_{TAG}{SUFFIX}.json")

    # Sanity check: our step() reproduces the cached deterministic rollout logits (compile_flow.py rollout).
    chk = sets["test"][:256]
    p_chk, _ = predict(net, vit, get_npy("val_x0"), chk, device, "det")
    p_cache = softmax_np(take(f"{TAG}_val_logits", chk).astype(np.float64))
    out["check_vs_cached_rollout"] = {"argmax_match": float((p_chk.argmax(1) == p_cache.argmax(1)).mean()),
                                      "max_abs_prob_diff": float(np.abs(p_chk - p_cache).max())}
    log(f"check vs cached rollout: {out['check_vs_cached_rollout']}")
    assert out["check_vs_cached_rollout"]["argmax_match"] > 0.99

    # Reference and baselines from the cached deterministic rollout (same checkpoint).
    def cached(kind):
        return lambda name: (softmax_np(take(f"{kind}{src[name]}_logits", sets[name]).astype(np.float64)), None)
    out["teacher_msp"] = evaluate(cached(""), sets, y_of, False)
    out["flow_det"] = evaluate(cached(f"{TAG}_"), sets, y_of, False)
    lg_cal = take(f"{TAG}_val_logits", calB).astype(np.float64)
    temps = np.exp(np.linspace(np.log(0.25), np.log(8), 121))
    T = float(temps[np.argmin([nll(softmax_np(lg_cal / t), y_val[calB]) for t in temps])])
    out["flow_ts"] = {"T": T, **evaluate(lambda name: (softmax_np(take(f"{TAG}_{src[name]}_logits", sets[name])
                                                                  .astype(np.float64) / T), None), sets, y_of, False)}
    log(f"teacher / det / TS (T={T:.3f}) test: {out['teacher_msp']['test']} / {out['flow_det']['test']} / "
        f"{out['flow_ts']['test']}")
    dump()

    hl = HeadLaplace(vit, get_npy(f"{TAG}_train_z"), device)
    z_cal = take(f"{TAG}_val_z", calB)
    grid = {lt: nll(hl.predict(z_cal, 10.0 ** lt)[0], y_val[calB]) for lt in np.arange(-3, 9, 1.0)}
    best = min(grid, key=grid.get)
    for lt in (best - 0.5, best + 0.5):
        grid[lt] = nll(hl.predict(z_cal, 10.0 ** lt)[0], y_val[calB])
    tau_h = 10.0 ** min(grid, key=grid.get)
    out["flow_head_laplace"] = {"tau": tau_h, "tune_nll": {f"{k:g}": v for k, v in sorted(grid.items())},
                                **evaluate(lambda name: hl.predict(take(f"{TAG}_{src[name]}_z", sets[name]), tau_h),
                                           sets, y_of, True)}
    log(f"head Laplace tau {tau_h:g} test: {out['flow_head_laplace']['test']}")
    del hl
    torch.cuda.empty_cache()
    dump()

    # KFAC Laplace of the flow's output layer.
    kpath = f"{CKPT}/{TAG}_kfac_out{KFAC_SUFFIX}.pt"
    if os.path.exists(kpath):
        st = torch.load(kpath, map_location=device)
        A, B = st["A"], st["B"]
        log(f"loaded KFAC factors from {kpath}")
    else:
        t0 = time.time()
        A, B = fit_kfac(net, vit, device)
        torch.save({"A": A, "B": B, "n_fit": N_FIT}, kpath)
        log(f"KFAC fit done in {time.time() - t0:.0f} s")
    post = KFACPosterior(A, B)
    out["kfac_spectrum"] = {"A_top": post.la[-5:].tolist(), "B_top": post.lb[-5:].tolist(),
                            "N_lamA_lamB_max": float(N_TRAIN * post.la[-1] * post.lb[-1])}
    x0_val = get_npy("val_x0")
    y_tune = y_val[tune_idx]
    p_det_tune = predict(net, vit, x0_val, tune_idx, device, "det")[0]
    for mode in [m for m in ("coherent", "incoherent") if m in MODES]:
        t0 = time.time()

        def tune_nll(lt):
            v = nll(predict(net, vit, x0_val, tune_idx, device, mode, post, 10.0 ** lt, S_TUNE, seed=1)[0], y_tune)
            log(f"  {mode} tau 1e{lt:g}: calB NLL {v:.4f}")
            return v
        grid = {lt: tune_nll(lt) for lt in np.arange(-2, 8, 1.0)}
        for _ in range(3):   # extend the grid if the best value sits on an edge
            best = min(grid, key=grid.get)
            if best == min(grid):
                grid[best - 1] = tune_nll(best - 1)
            elif best == max(grid):
                grid[best + 1] = tune_nll(best + 1)
            else:
                break
        best = min(grid, key=grid.get)
        for lt in (best - 0.5, best + 0.5):
            grid[lt] = tune_nll(lt)
        tau = 10.0 ** min(grid, key=grid.get)
        log(f"{mode}: tau {tau:g} (tune NLL {min(grid.values()):.4f}, det {nll(p_det_tune, y_tune):.4f}) "
            f"in {time.time() - t0:.0f} s")
        if min(grid, key=grid.get) >= max(grid) - 0.5:   # best at the top of the grid: no uncertainty helps
            out[f"flow_laplace_{mode}"] = {"tau": tau, "collapsed_to_deterministic": True,
                                           "tune_nll": {f"{k:g}": v for k, v in sorted(grid.items())},
                                           "tune_nll_det": nll(p_det_tune, y_tune)}
            log(f"{mode}: collapsed to the deterministic flow, not evaluated")
            dump()
            continue
        eval_sets = sets if mode == "coherent" else {k: v for k, v in sets.items() if k != "shift"}
        t0 = time.time()

        def pred_fn(name, mode=mode, tau=tau):
            p, m = predict(net, vit, get_npy(f"{src[name]}_x0"), sets[name], device, mode, post, tau, S, seed=2)
            if not SMOKE:
                np.save(f"{FEAT}/{TAG}_lap_{mode}_{name}_probs.npy", p.astype(np.float16))
            return p, m
        out[f"flow_laplace_{mode}"] = {"tau": tau, "tune_nll": {f"{k:g}": v for k, v in sorted(grid.items())},
                                       "tune_nll_det": nll(p_det_tune, y_tune),
                                       **evaluate(pred_fn, eval_sets, y_of, True)}
        out[f"flow_laplace_{mode}"]["eval_sec"] = time.time() - t0
        log(f"{mode} test: {out[f'flow_laplace_{mode}']['test']}, OOD mean {out[f'flow_laplace_{mode}']['ood']['mean']}")
        dump()

    if "glm" in MODES:   # linearized predictive (CoMP's first-order propagation), coherent and incoherent
        t0 = time.time()
        f_t, cc_t, ci_t = glm_pass(net, vit, post, x0_val, tune_idx, device, GLM_TAUS)
        log(f"GLM tuning pass on {len(tune_idx)} calB images in {time.time() - t0:.0f} s")
        tau_glm = {}
        for name, covs in (("glm_coherent", cc_t), ("glm_incoherent", ci_t)):
            grid = {float(np.log10(t)): nll(gauss_predictive(f_t, cv)[0], y_tune) for t, cv in zip(GLM_TAUS, covs)}
            for lt, v in sorted(grid.items()):
                log(f"  {name} tau 1e{lt:g}: calB NLL {v:.4f}")
            best = min(grid, key=grid.get)
            tau_glm[name] = 10.0 ** best
            out[f"flow_laplace_{name}"] = {"tau": tau_glm[name], "tune_nll": {f"{k:g}": v for k, v in sorted(grid.items())},
                                           "tune_nll_det": nll(softmax_np(f_t.numpy()), y_tune),
                                           "collapsed_to_deterministic": bool(best >= max(grid))}
            log(f"{name}: tau {tau_glm[name]:g}, tune NLL {grid[best]:.4f} (det {out[f'flow_laplace_{name}']['tune_nll_det']:.4f})")
        dump()
        names = [n for n in ("glm_coherent", "glm_incoherent") if not out[f"flow_laplace_{n}"]["collapsed_to_deterministic"]]
        if names:
            cache = {}
            t0 = time.time()
            for sname in sets:
                f, cc, ci = glm_pass(net, vit, post, get_npy(f"{src[sname]}_x0"), sets[sname], device,
                                     [tau_glm["glm_coherent"], tau_glm["glm_incoherent"]])
                cache[sname] = {"glm_coherent": gauss_predictive(f, cc[0], seed=2),
                                "glm_incoherent": gauss_predictive(f, ci[1], seed=2)}
                log(f"GLM pass on {sname} ({len(sets[sname])} images) done, {time.time() - t0:.0f} s so far")
                if not SMOKE:
                    for n in names:
                        np.save(f"{FEAT}/{TAG}_lap_{n}_{sname}_probs.npy", cache[sname][n][0].astype(np.float16))
            for n in names:
                out[f"flow_laplace_{n}"].update(evaluate(lambda s, n=n: cache[s][n], sets, y_of, True))
                log(f"{n} test: {out[f'flow_laplace_{n}']['test']}, OOD mean {out[f'flow_laplace_{n}']['ood']['mean']}")
            dump()

    rows = [r for r in ["teacher_msp", "flow_det", "flow_ts", "flow_head_laplace", "flow_laplace_coherent",
                        "flow_laplace_incoherent", "flow_laplace_glm_coherent", "flow_laplace_glm_incoherent"]
            if r in out and "test" in out[r]]
    print(f"{'method':28s} {'acc':>6s} {'NLL':>6s} {'ECE':>6s} {'AUROCm':>7s} {'AURC':>6s} {'OOD-ent':>8s} {'OOD-mi':>7s}")
    for r in rows:
        t, o = out[r]["test"], out[r]["ood"]["mean"]
        print(f"{r:28s} {100 * t['acc']:6.2f} {t['nll']:6.3f} {100 * t['ece']:6.2f} {100 * t.get('auroc_misc', 0):7.2f} "
              f"{1000 * t['aurc']:6.2f} {100 * o['entropy']:8.2f} {100 * o.get('mi', float('nan')):7.2f}")
    log("FLOW_LAPLACE_DONE")


if __name__ == "__main__":
    main()
