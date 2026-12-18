"""E2 (2026-12-04): coherent Laplace on DIRECTOR's own trained models (authors' code, our 5-seed reproduction).

Model: DIRECTOR(ViT) on CIFAR-10 / CIFAR-100 (Diffusion_Transformer: patch embedding, one shared DiT block applied
for 7 steps, mean branch  m_t = h_t + GELU(W LN(h_t) + b),  h_t = DiT(x_t, t), std branch s_t; trained with
0.8 L_mean + 0.2 CE on CIFAR-10, 0.5 / 0.5 on CIFAR-100). Checkpoints: results/diffusion/<ds>_softmax_diffusion_<seed>_
transformer_1_12_1.0_0.1_0.001_100/best_acc_net_1_diffusion_transformer.pth. Data and metrics exactly as the authors'
code (test transform, ID-normalized / OOD-unnormalized loaders, utils.metrics, NLL x10, ECE x100, AURC x1000).

Methods, all on the same checkpoint, every scalar tuned by NLL on the authors' 5k validation split:
  director_1     one stochastic pass, as the authors test (x_{t+1} = m_t + s_t * eps at every step)
  director_mc10  mean softmax of 10 stochastic passes (per-step noise used as an ensemble)
  det            deterministic rollout x_{t+1} = m_t
  det_ts         det + temperature scaling
  head_laplace   KFAC Laplace of the final linear layer (as KFLLA), linearized predictive
  ours_coh       KFAC-reduce Laplace of W (the mean branch's linear layer, shared by all 7 steps), GGN of the label
                 cross-entropy through the whole rollout; linearized predictive with ONE perturbation for all steps
  ours_inc       same posterior, a fresh perturbation at every step (sum_t J_t S J_t^T)
Sets: test (10k), CIFAR-10-C (15 corruptions x 5 severities, PER_CELL images per cell; metrics averaged over cells
as in the paper's Table 17), OOD (CIFAR-10 only: SVHN, CIFAR-100, LSUN; AUROC of MSP and of entropy, their mean is
the authors' number; plus mutual information for the Laplace methods).

Usage: <director env python> e2_director_laplace.py <cifar10|cifar100> <seed>
Output: /home/ai4life/trinhpn/uq/colaflow_pilots/results/e2/<ds>_s<seed>.json
"""
import json
import os
import subprocess
import sys
import time

DS, SEED = sys.argv[1], int(sys.argv[2])
REPO = "/ephemeral/trinhpn_uq/director_repro/TransDiff/CIFAR"
OUT = "/home/ai4life/trinhpn/uq/colaflow_pilots/results/e2"
PROBS = "/ephemeral/trinhpn_uq/cifar10/colaflow_pilots/e2_probs"
SMOKE = os.environ.get("E2_SMOKE") == "1"
PER_CELL = int(os.environ.get("E2_PER_CELL", "2000"))
N_FIT = 512 if SMOKE else int(os.environ.get("E2_N_FIT", "10000"))
N_MC_FISHER = 10
S_GLM = 256
TAUS = None   # set after the numpy import


def pick_gpu(min_free_mb=6000):
    excl = {int(g) for g in os.environ.get("GPU_EXCLUDE", "0,1,3,4,5,6,7").replace(" ", "").split(",") if g}
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    free = sorted(((int(f), int(i)) for i, f in (l.split(",") for l in out) if int(i) not in excl), reverse=True)
    # 2026-12-12 (user): only GPU 2, 35 GiB in total (12-04: GPUs 1 and 7) unless GPU_FALLBACK=1; the runner retries while both are full
    pref = {int(g) for g in os.environ.get("GPU_PREFER", "2").replace(" ", "").split(",") if g}
    if os.environ.get("GPU_FALLBACK") != "1":
        free = [x for x in free if x[1] in pref]
    if not free or free[0][0] < min_free_mb:
        raise RuntimeError(f"no GPU with {min_free_mb} MB free: {free}")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(free[0][1])
    print(f"using GPU {free[0][1]} ({free[0][0]} MB free)", flush=True)


pick_gpu(int(os.environ.get("E2_MIN_FREE_MB", "13000")))
sys.path.insert(0, REPO)
os.chdir(REPO)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from torch.utils.data import DataLoader, Subset, TensorDataset  # noqa: E402

import datasets.cifar_loader as cl  # noqa: E402
import models.diffusion  # noqa: E402
import utils.metrics as um  # noqa: E402

TAUS = 10.0 ** np.arange(-3, 9.01, 0.5)
TAUS_HEAD = 10.0 ** np.arange(-7, 9.01, 0.5)   # 12-04: the head Laplace sat on the 1e-3 edge
dev = torch.device("cuda")
C = 10 if DS == "cifar10" else 100
DATA = "CIFAR10" if DS == "cifar10" else "CIFAR100"
MEAN, STD = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)) if DS == "cifar10" else \
    ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
BS = 256 if C == 10 else 32
# 2026-12-04: the (C x 148k) @ (148k x C) bmm left the GPU idle for C = 100 (> 1 h of tuning); split-K is the same sum
SPLIT_K = os.environ.get("E2_SPLIT_K", "1") == "1"
T_STEPS = 7


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {DS} s{SEED} {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------- model
net = models.diffusion.Diffusion_Transformer(d_model=384, depth=1, num_heads=12, mlp_ratio=1.0, dropout=0.1,
                                             ViT_depth=T_STEPS, nb_cls=C)
ck = f"results/diffusion/{DS}_softmax_diffusion_{SEED}_transformer_1_12_1.0_0.1_0.001_100/best_acc_net_1_diffusion_transformer.pth"
net.load_state_dict(torch.load(ck, map_location="cpu"))
net = net.to(dev).eval()
for p in net.parameters():
    p.requires_grad_(False)
LIN = net.mean_model[1]           # the shared linear layer of the mean branch (384 -> 384)
N_TRAIN = 45_000


def embed(img):
    return net.emb(net._to_words(img)) + net.pos_emb


def step(x, t, beta=None, noise=False):
    """One DIRECTOR transition; beta is added to the output of LIN. Returns the next state and LIN's input."""
    tt = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
    h = net.share_params(x, tt)
    a = net.mean_model[0](h)
    o = LIN(a)
    if beta is not None:
        o = o + beta
    m = net.mean_model[3](net.mean_model[2](o)) + h
    if noise:
        m = m + net.var_model(h) * torch.randn_like(m)
    return m, a


def readout_feats(x):
    x = net.solution_head_1(net.ln(x)) + x
    return net.solution_head_2[0](x.mean(1))          # input of the final linear layer


def readout(x):
    return net.solution_head_2[1](readout_feats(x))


@torch.no_grad()
def rollout(img, noise=False):
    x = embed(img)
    for t in range(T_STEPS):
        x, _ = step(x, t, noise=noise)
    return readout(x), readout_feats(x) if not noise else None


# ---------------------------------------------------------------------------------------------------------- data
tf_test = torchvision.transforms.Compose([torchvision.transforms.ToTensor(), torchvision.transforms.Normalize(MEAN, STD)])


def loader(ds, bs=BS):
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, drop_last=False)


train_ds = torchvision.datasets.ImageFolder(f"./data/{DATA}/train", tf_test)
val_ds = torchvision.datasets.ImageFolder(f"./data/{DATA}/val", tf_test)
test_ds = torchvision.datasets.ImageFolder(f"./data/{DATA}/test", tf_test)
if SMOKE:
    val_ds, test_ds = Subset(val_ds, range(0, 5000, 50)), Subset(test_ds, range(0, 10000, 50))


def cifarc_cells():
    """Yield (corruption, severity, dataset) with PER_CELL images per cell (the first ones), authors' transform."""
    labels = np.load("./data/CIFAR-10-C/labels.npy")
    m, s = torch.tensor(MEAN)[:, None, None], torch.tensor(STD)[:, None, None]
    import datasets.CIFARC as CC
    for corr in CC.CIFAR10C.cifarc_subsets:
        arr = np.load(f"./data/CIFAR-10-C/{corr}.npy", mmap_mode="r")
        for sev in range(1, 6):
            k = 2 if SMOKE else PER_CELL
            sl = slice((sev - 1) * 10000, (sev - 1) * 10000 + k)
            x = (torch.from_numpy(np.asarray(arr[sl])).permute(0, 3, 1, 2).float() / 255 - m) / s
            yield corr, sev, TensorDataset(x, torch.from_numpy(labels[sl]).long())


def ood_sets():
    out = {"svhn": cl.get_ood_loader("svhn", "./data", BS).dataset,
           "cifar100": cl.get_ood_loader("cifar100", "./data/CIFAR100/test", BS).dataset,
           "lsun": cl.get_ood_loader("lsun", "./data/LSUN", BS).dataset}
    if SMOKE:
        out = {k: Subset(v, range(0, 200)) for k, v in out.items()}
    return out


def labels_of(ds):
    return np.concatenate([y.numpy() for _, y in loader(ds, 1024)])


# ---------------------------------------------------------------------------------------------------------- metrics
def metrics(p, y):
    correct = (p.argmax(1) == y)
    aurc, _ = um.calc_aurc_eaurc(p, correct)
    auroc, _, _, fpr = um.calc_fpr_aupr(p, correct)
    ece = um.calc_ece(p, y, bins=15)
    nll, brier = um.calc_nll_brier(p, np.log(np.clip(p, 1e-12, 1)), y)
    return {"Acc": 100 * correct.mean(), "AUROC": 100 * auroc, "FPR95": 100 * fpr, "AURC": 1000 * aurc,
            "ECE": 100 * ece, "NLL": 10 * nll, "Brier": 100 * brier}


def nll_of(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)


def ood_scores(p_id, mi_id, p_o, mi_o):
    def au(s_id, s_o):   # ID positive, higher score = more ID
        return 100 * roc_auc_score(np.r_[np.ones(len(s_id)), np.zeros(len(s_o))], np.r_[s_id, s_o])
    r = {"msp": au(p_id.max(1), p_o.max(1)), "ent": au(-entropy(p_id), -entropy(p_o))}
    r["authors_mean"] = (r["msp"] + r["ent"]) / 2
    if mi_id is not None:
        r["mi"] = au(-mi_id, -mi_o)
    return r


# ---------------------------------------------------------------------------------------------------------- KFAC
def fit_kfac():
    """KFAC-reduce GGN factors of LIN (shared over steps and tokens) and of the final linear layer (head)."""
    idx = np.sort(np.random.default_rng(SEED).choice(len(train_ds), N_FIT, replace=False))
    A = torch.zeros(385, 385, dtype=torch.float64, device=dev)
    B = torch.zeros(384, 384, dtype=torch.float64, device=dev)
    Ah = torch.zeros(385, 385, dtype=torch.float64, device=dev)
    Bh = torch.zeros(C, C, dtype=torch.float64, device=dev)
    gen = torch.Generator(device=dev).manual_seed(SEED)
    for img, _ in loader(Subset(train_ds, idx), 256 if C == 10 else 128):
        img = img.to(dev)
        n = len(img)
        beta = torch.zeros(n, 1, 384, device=dev, requires_grad=True)
        x, asum = embed(img), 0
        for t in range(T_STEPS):
            x, a = step(x, t, beta)
            asum = asum + a.detach().mean(1)
        z = readout_feats(x)
        logits = net.solution_head_2[1](z)
        p = logits.softmax(-1).detach()
        ones = torch.ones(n, 1, device=dev)
        aa = torch.cat([asum / T_STEPS, ones], 1).double()
        A += aa.T @ aa
        zz = torch.cat([z.detach(), ones], 1).double()
        Ah += zz.T @ zz
        Bh += (torch.diag_embed(p) - p[:, :, None] * p[:, None, :]).double().sum(0)
        if C <= 10:
            eye = torch.eye(C, device=dev)
            dirs = [p[:, c:c + 1].sqrt() * (eye[c] - p) for c in range(C)]
        else:
            dirs = [(p - F.one_hot(torch.multinomial(p, 1, generator=gen)[:, 0], C).float()) / N_MC_FISHER ** 0.5
                    for _ in range(N_MC_FISHER)]
        for j, l in enumerate(dirs):
            g, = torch.autograd.grad((logits * l).sum(), beta, retain_graph=j < len(dirs) - 1)
            g = g[:, 0].double()
            B += g.T @ g
    return A / N_FIT, B / N_FIT, Ah / N_FIT, Bh / N_FIT


class Eig:
    def __init__(self, A, B):
        # on the CPU (small matrices): cusolverDnCreate failed once on a nearly full GPU (12-04)
        la, Ua = torch.linalg.eigh(A.cpu())
        lb, Ub = torch.linalg.eigh(B.cpu())
        self.la, self.Ua, self.lb, self.Ub = (v.to(A.device) for v in (la.clamp_min(0).float(), Ua.float(),
                                                                       lb.clamp_min(0).float(), Ub.float()))

    def D(self, tau):        # posterior variances in the eigenbasis, (dim B, dim A)
        return (N_TRAIN * self.lb[:, None] * self.la[None, :] + tau).reciprocal()


def glm_ours(ds, post, taus):
    """Logits f (n, C), and per tau the coherent and incoherent logit covariances (n, C, C)."""
    Ds = [post.D(t).reshape(-1) for t in taus]
    Dg = [post.D(t)[None, :, None, :] for t in taus]                                       # (1, 384, 1, 385)

    def gram(G, D):   # G (n, I, C, J) -> sum_i G_i diag(D_i) G_i^T, (n, C, C)
        n_, I, C_, J = G.shape
        W = (G * D).reshape(n_ * I, C_, J)
        return torch.bmm(W, G.reshape(n_ * I, C_, J).transpose(1, 2)).view(n_, I, C_, C_).sum(1)
    f_all, cc_all, ci_all = [], [[] for _ in taus], [[] for _ in taus]
    for img, _ in loader(ds):
        img = img.to(dev)
        n = len(img)
        betas = [torch.zeros(n, 64, 384, device=dev, requires_grad=True) for _ in range(T_STEPS)]
        x, acts = embed(img), []
        for t in range(T_STEPS):
            x, a = step(x, t, betas[t])
            acts.append(a.detach())
        logits = readout(x)
        grads = [torch.autograd.grad(logits[:, c].sum(), betas, retain_graph=c < C - 1) for c in range(C)]
        with torch.no_grad():
            ones = torch.ones(n, 64, 1, device=dev)
            Gsum = 0
            ci = [0 for _ in taus]
            for t in range(T_STEPS):
                aR = torch.cat([acts[t], ones], -1) @ post.Ua                                   # (n, 64, 385)
                gR = torch.stack([grads[c][t] for c in range(C)], 1) @ post.Ub                  # (n, C, 64, 384)
                if SPLIT_K:   # layout (n, i, c, j): G D G^T as a sum over i of small (C x 385) products
                    G = torch.einsum("ncpi,npj->nicj", gR, aR).contiguous()                     # (n, 384, C, 385)
                    Gsum = Gsum + G
                    for j, D in enumerate(Dg):
                        ci[j] = ci[j] + gram(G, D)
                else:
                    G = torch.einsum("ncpi,npj->ncij", gR, aR).reshape(n, C, -1)                # (n, C, M)
                    Gsum = Gsum + G
                    for j, D in enumerate(Ds):
                        ci[j] = ci[j] + torch.bmm(G * D, G.transpose(1, 2))
                del G
            f_all.append(logits.detach().double().cpu())
            for j, D in enumerate(Ds):
                cov_c = gram(Gsum, Dg[j]) if SPLIT_K else torch.bmm(Gsum * D, Gsum.transpose(1, 2))
                cc_all[j].append(cov_c.double().cpu())
                ci_all[j].append(ci[j].double().cpu())
        del grads, Gsum
    return torch.cat(f_all), [torch.cat(c) for c in cc_all], [torch.cat(c) for c in ci_all]


def glm_head(z, post, tau):
    """Logit covariance of the KFAC Laplace of the final linear layer (n, C, C): Ub diag(D (Ua^T z)^2) Ub^T."""
    zz = torch.cat([z, torch.ones(len(z), 1)], 1).float().to(dev)
    v = (zz @ post.Ua) ** 2                                       # (n, 385)
    s = v @ post.D(tau).T                                         # (n, C)
    cov = torch.einsum("ci,ni,ei->nce", post.Ub, s, post.Ub)
    return cov.double().cpu()


def gauss_predictive(f, cov, seed=0, T=1.0):
    out_p, out_m = [], []
    gen = torch.Generator(device=dev).manual_seed(seed)          # on the GPU: the CPU version took ~1 h per C = 100 seed
    for i in range(0, len(f), 1024):
        fi, ci = f[i:i + 1024].to(dev), cov[i:i + 1024].to(dev)
        try:
            w, V = torch.linalg.eigh(ci)
        except RuntimeError:   # cuSOLVER could not get workspace on a full GPU: do this chunk on the CPU
            w, V = (v.to(dev) for v in torch.linalg.eigh(ci.cpu()))
        R = V * w.clamp_min(0).sqrt()[:, None]
        eps = torch.randn(len(fi), S_GLM, fi.shape[1], generator=gen, dtype=torch.float64, device=dev)
        p = ((fi[:, None] + eps @ R.transpose(-1, -2)) / T).softmax(-1)
        out_p.append(p.mean(1).cpu())
        out_m.append(-(p * torch.log(p.clamp_min(1e-12))).sum(-1).mean(1).cpu())
    p = torch.cat(out_p).numpy()
    return p, entropy(p) - torch.cat(out_m).numpy()


# ---------------------------------------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    res = {"dataset": DS, "seed": SEED, "checkpoint": ck, "n_fit": N_FIT, "per_cell": PER_CELL}
    t0 = time.time()
    A, B, Ah, Bh = fit_kfac()
    post, posth = Eig(A, B), Eig(Ah, Bh)
    log(f"KFAC fit on {N_FIT} train images in {time.time() - t0:.0f} s")

    # check: our step reproduces the authors' forward (same noise draws)
    img = next(iter(loader(Subset(test_ds, range(64)))))[0].to(dev)
    torch.manual_seed(0)
    with torch.no_grad():
        ref = net(img)
    torch.manual_seed(0)
    mine = rollout(img, noise=True)[0]
    res["check_max_abs_logit_diff_vs_authors_forward"] = float((ref - mine).abs().max())
    log(f"check vs authors' forward: {res['check_max_abs_logit_diff_vs_authors_forward']:.2e}")

    def det_pass(ds):
        f, z = [], []
        for img, _ in loader(ds):
            lg, zz = rollout(img.to(dev))
            f.append(lg.double().cpu())
            z.append(zz.cpu())
        return torch.cat(f), torch.cat(z)

    def stoch_probs(ds, k, seed):
        torch.manual_seed(seed)
        ps = 0
        for r in range(k):
            out = []
            for img, _ in loader(ds):
                out.append(rollout(img.to(dev), noise=True)[0].double().softmax(-1).cpu())
            ps = ps + torch.cat(out)
        return (ps / k).numpy()

    # ---- tuning on the validation split
    y_val = labels_of(val_ds)
    f_val, z_val = det_pass(val_ds)
    temps = np.exp(np.linspace(np.log(0.25), np.log(8), 121))
    T = float(temps[np.argmin([nll_of(F.softmax(f_val / t, -1).numpy(), y_val) for t in temps])])
    fv, ccv, civ = glm_ours(val_ds, post, TAUS)
    tune = {}
    for name, covs in (("ours_coh", ccv), ("ours_inc", civ)):
        grid = [nll_of(gauss_predictive(fv, cv)[0], y_val) for cv in covs]
        tune[name] = float(TAUS[int(np.argmin(grid))])
        res[f"tune_{name}"] = {f"{np.log10(t):g}": g for t, g in zip(TAUS, grid)}
    gh = [nll_of(gauss_predictive(f_val, glm_head(z_val, posth, t))[0], y_val) for t in TAUS_HEAD]
    tune["head_laplace"] = float(TAUS_HEAD[int(np.argmin(gh))])
    res["tune_head_laplace"] = {f"{np.log10(t):g}": g for t, g in zip(TAUS_HEAD, gh)}
    # ours + temperature: T tuned on validation after tau (two scalars, as Laplace + TS)
    cv_best = ccv[int(np.argmin([abs(t - tune["ours_coh"]) for t in TAUS]))]
    tgrid = np.exp(np.linspace(np.log(0.25), np.log(4), 41))
    tl = [nll_of(gauss_predictive(fv, cv_best, T=t)[0], y_val) for t in tgrid]
    T_ours = float(tgrid[int(np.argmin(tl))])
    res["T"], res["tau"], res["T_ours_coh"] = T, tune, T_ours
    res["val_nll_det"] = nll_of(F.softmax(f_val, -1).numpy(), y_val)
    log(f"tuned: T {T:.3f}, tau {tune} ({time.time() - t0:.0f} s)")

    def all_methods(ds, with_stoch=True, save_as=None):
        """Probabilities (and MI where defined) of every method on one dataset."""
        f, z = det_pass(ds)
        out = {"det": (F.softmax(f, -1).numpy(), None), "det_ts": (F.softmax(f / T, -1).numpy(), None)}
        out["head_laplace"] = gauss_predictive(f, glm_head(z, posth, tune["head_laplace"]), seed=2)
        fo, cc, ci = glm_ours(ds, post, [tune["ours_coh"], tune["ours_inc"]])
        out["ours_coh"] = gauss_predictive(fo, cc[0], seed=2)
        out["ours_coh_ts"] = gauss_predictive(fo, cc[0], seed=2, T=T_ours)
        out["ours_inc"] = gauss_predictive(fo, ci[1], seed=2)
        if with_stoch:
            out["director_1"] = (stoch_probs(ds, 1, 100), None)
            pm = stoch_probs(ds, 10, 200)
            out["director_mc10"] = (pm, None)
        if save_as and not SMOKE:   # per-image probabilities (float16) and MI, for ensembles and later analyses
            os.makedirs(PROBS, exist_ok=True)
            np.savez_compressed(f"{PROBS}/{DS}_s{SEED}_{save_as}.npz",
                                **{k: v[0].astype(np.float16) for k, v in out.items()},
                                **{f"{k}__mi": v[1].astype(np.float16) for k, v in out.items() if v[1] is not None})
        return out

    y_test = labels_of(test_ds)
    os.makedirs(PROBS, exist_ok=True)
    test = all_methods(test_ds, save_as="test")
    np.save(f"{PROBS}/{DS}_test_labels.npy", y_test) if not SMOKE else None
    res["test"] = {k: metrics(p, y_test) for k, (p, _) in test.items()}
    log("test: " + " | ".join(f"{k} acc {v['Acc']:.2f} nll {v['NLL']:.3f} ece {v['ECE']:.2f}" for k, v in res["test"].items()))
    json.dump(res, open(f"{OUT}/{DS}_s{SEED}{'_smoke' if SMOKE else ''}.json", "w"), indent=1)

    if DS == "cifar10":
        res["ood"] = {}
        for name, ds in ood_sets().items():
            o = all_methods(ds, save_as=f"ood_{name}")
            res["ood"][name] = {k: ood_scores(test[k][0], test[k][1], o[k][0], o[k][1]) for k in o}
            log(f"OOD {name}: " + " | ".join(f"{k} {v['authors_mean']:.2f}" for k, v in res["ood"][name].items()))
        json.dump(res, open(f"{OUT}/{DS}_s{SEED}{'_smoke' if SMOKE else ''}.json", "w"), indent=1)
        cells = {}
        for corr, sev, ds in cifarc_cells():
            y = ds.tensors[1].numpy()
            o = all_methods(ds, save_as=f"c10c_{corr}_{sev}")
            if SEED == 0 and not SMOKE:
                np.save(f"{PROBS}/{DS}_c10c_{corr}_{sev}_labels.npy", y)
            cells[f"{corr}_{sev}"] = {k: metrics(p, y) for k, (p, _) in o.items()}
        res["cifar10c_cells"] = cells
        res["cifar10c_mean"] = {k: {m: float(np.mean([cells[c][k][m] for c in cells])) for m in cells[next(iter(cells))][k]}
                                for k in cells[next(iter(cells))]}
        log("CIFAR-10-C: " + " | ".join(f"{k} acc {v['Acc']:.2f} nll {v['NLL']:.3f} ece {v['ECE']:.2f}"
                                       for k, v in res["cifar10c_mean"].items()))
    res["sec"] = time.time() - t0
    json.dump(res, open(f"{OUT}/{DS}_s{SEED}{'_smoke' if SMOKE else ''}.json", "w"), indent=1)
    log("E2_DONE")


if __name__ == "__main__":
    main()
