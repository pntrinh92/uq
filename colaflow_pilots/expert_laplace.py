"""Laplace over the time-routed experts flow (2026-12-11; step 3 of the Thrust 1 check).

Model at test time (no teacher blocks): cached patch embedding x0 -> N Euler steps of the InterpExpertFlowNet
(N = 12 is 1x the ViT's FLOPs) -> the frozen final norm + head.

Posterior: KFAC Laplace over the MLP output layer (fc2, 3072 -> 768, + bias) of every expert, exactly as
vit_laplace_full.py does for the 12 ViT blocks: GGN of the label cross-entropy (exact for C = 10), KFAC-reduce over
tokens, one prior precision tau for all experts, independent posteriors per expert, fit on EL_N_FIT train images at
12 steps. An expert used at several steps (hat weights phi_e(t_k)) gets the phi-weighted KFAC-reduce factors
A = E[a a^T] (a = phi-weighted mean input over steps and tokens, plus 1) and B = E[g g^T] (g = phi-weighted sum over
steps of the token-summed output gradient).

Linearized (GLM) predictive at N steps: logits ~ N(f, Cov),
  coherent    one parameter value for the whole trajectory:   J_e = sum_k phi_e(t_k) J_{e,k},  Cov = sum_e J_e S_e J_e^T
  incoherent  a fresh value at every step (per-step noise):   Cov = sum_e sum_k phi_e(t_k)^2 J_{e,k} S_e J_{e,k}^T
With E = 12 and N = 12 every expert acts at exactly one step, so the two coincide; at N = 24, 48 they differ. The
question for the continuous-time view: does tau tuned at 12 steps still fit at 24 / 48 steps? (coherent: the
covariance has a limit as N grows; incoherent: it shrinks like 1/N.)

Sets: the index sets of sidecar_full.npz (calB 2.5k, test 10k, CIFAR-C 15k, 5 OOD sets of 2k), so the rows compare
directly with results/sidecar_full.json (ViT, TS, ViT KFAC on the 12 fc2, sidecar, deep ensembles).

Usage: LADDER=cifar10 python expert_laplace.py <flownet ckpt> <out tag> <N steps>
  EL_SETS=calB,test,shift   only these sets (default: all 8)
  EL_SMOKE=1                16 fit images, 16 images per set, separate output files
The KFAC factors are fit once (at 12 steps) and cached in <out dir>/expert_laplace_<tag>_kfac.pt; a run with another
N waits for that file when another process is fitting it (EL_WAIT_FIT=1) or fits it itself.
Output: /ephemeral/trinhpn_uq/<ladder>/colaflow_pilots/expert_laplace_<tag>_n<N>.npz with taus and, per set,
<set>_idx, <set>_f (logits at N steps), <set>_coh and <set>_inc (n, taus, C, C) (inc only when it differs).
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cifar_ladder"))
CKPT_PATH, OUT_TAG, N_STEPS = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.argv = [sys.argv[0], "ode_dset_ourloss"]   # flow_laplace reads a tag from argv at import
import flow_laplace as fl  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from compile_flow import N_BLOCKS, euler_rollout, load_models, load_net  # noqa: E402
from inl_common import FEAT, get_npy, pick_gpu, readout  # noqa: E402

SMOKE = os.environ.get("EL_SMOKE") == "1"
N_FIT = 16 if SMOKE else int(os.environ.get("EL_N_FIT", "5000"))
# ViT KFAC on the 12 fc2 tuned to 10^2.5 (sidecar_full.json); on the E12i flow the calB optimum was at the top of the
# first grid (10^1..10^4, run of 12-11 03:49, kept as *_n12_taus1to4.npz), so the grid moved up (same count + 1)
TAUS = 10.0 ** np.arange(2.5, 6.01, 0.5)
BS_FIT = 16
BS = int(os.environ.get("EL_BS", "8" if N_STEPS <= 24 else "4"))
C = 10
ALL_SETS = ["calB", "test", "shift", "svhn", "cifar100", "lsun", "dtd", "noise"]
SETS = os.environ.get("EL_SETS", ",".join(ALL_SETS)).split(",")
SRC = {"calB": "val", "test": "val", "shift": "shift", **{o: o for o in ALL_SETS[3:]}}
OUT_DIR = f"{FEAT}/../colaflow_pilots"
SFX = "_smoke" if SMOKE else ""
KFAC_PATH = f"{OUT_DIR}/expert_laplace_{OUT_TAG}_kfac{SFX}.pt"
OUT = f"{OUT_DIR}/expert_laplace_{OUT_TAG}_n{N_STEPS}{SFX}.npz"
assert N_STEPS % N_BLOCKS == 0, N_STEPS


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class FC2Tap:
    """Wraps net.lin. Every fc2 call (one per Euler step) records its input and the step's hat weights phi(t_k), and
    adds betas[k] to its output, so autograd w.r.t. betas[k] gives the gradient w.r.t. the fc2 output at step k."""

    def __init__(self, net):
        self.orig = net.lin
        net.lin = self.lin
        self.reset()

    def reset(self, betas=None, pert=None):
        self.inputs, self.phis, self.betas, self.pert = [], [], betas, pert

    def lin(self, name, h, w, groups):
        out = self.orig(name, h, w, groups)
        if name == "fc2":
            assert groups is None, "Euler rollouts share t across the batch"
            k = len(self.inputs)
            self.inputs.append(h.detach())
            self.phis.append(w[0].detach().float())
            if self.betas is not None:
                out = out + self.betas[k]
            if self.pert is not None:   # EL_CHECK: a sampled weight perturbation of this step's fc2
                out = out + self.pert(h, w[0].float())
        return out


def logits_of(net, vit, xb, n_steps):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        xr, _ = euler_rollout(net, xb, n_steps)
        return readout(vit, xr)[1].float()


def fit_kfac(net, vit, tap, device, E):
    x0_train = get_npy("train_x0")
    idx = np.sort(np.random.default_rng(0).choice(len(x0_train), N_FIT, replace=False))
    A = [torch.zeros(3073, 3073, dtype=torch.float64, device=device) for _ in range(E)]
    B = [torch.zeros(768, 768, dtype=torch.float64, device=device) for _ in range(E)]
    eye = torch.eye(C, device=device)
    t0 = time.time()
    for i in range(0, N_FIT, BS_FIT):
        xb = fl.x0_batch(x0_train, idx[i:i + BS_FIT], device)
        n = len(xb)
        tap.reset([torch.zeros(n, 1, 768, device=device, requires_grad=True) for _ in range(N_BLOCKS)])
        logits = logits_of(net, vit, xb, N_BLOCKS)
        p = logits.softmax(-1).detach()
        # (12, E) hat weights moved to the host once per batch: every GPU-scalar comparison is a host sync, ~10 ms each
        # on the time-sliced shared GPUs (the per-expert loops below did ~1,600 of them per batch, 1 image/s)
        phis = torch.stack(tap.phis).cpu()
        act = [[(k, float(phis[k, e])) for k in range(N_BLOCKS) if phis[k, e] > 0] for e in range(E)]
        for e in range(E):
            if not act[e]:
                continue
            a = sum(w * tap.inputs[k].float().mean(1) for k, w in act[e]) / sum(w for _, w in act[e])
            a = torch.cat([a, torch.ones(n, 1, device=device)], 1).double()
            A[e] += a.T @ a
        for c in range(C):
            l = p[:, c:c + 1].sqrt() * (eye[c] - p)                      # softmax Hessian = L L^T, column c
            gs = torch.autograd.grad((logits * l).sum(), tap.betas, retain_graph=c < C - 1)
            for e in range(E):
                if not act[e]:
                    continue
                g = sum(w * gs[k][:, 0] for k, w in act[e]).double()
                B[e] += g.T @ g
        if i and (i // BS_FIT) % 50 == 0:
            log(f"  fit {i}/{N_FIT} images, {time.time() - t0:.0f} s")
    tap.reset()
    log(f"KFAC of {E} x fc2 fit on {N_FIT} train images at 12 steps in {time.time() - t0:.0f} s")
    return [a / N_FIT for a in A], [b / N_FIT for b in B]


def make_G(gb, aR, n):
    """gb (n, C, K, 768) rotated output gradients, aR (n, K, 3073) rotated inputs, summed over the K (step, token)
    rows -> (n*768, C, 3073): the per-image, per-class gradient of the logit w.r.t. (W, b) in the KFAC eigenbasis."""
    K = aR.shape[1]
    return torch.bmm(gb.permute(0, 3, 1, 2).reshape(n, 768 * C, K), aR).reshape(n * 768, C, 3073)


def quad(G, De, n):
    """sum_ij G_c[i, j] D[i, j] G_c'[i, j] for every tau: (n, taus, C, C) (split-K layout as vit_laplace_full.py)."""
    out = torch.empty(n, len(De), C, C, device=G.device)
    for j in range(len(De)):
        W = (G.view(n, 768, C, 3073) * De[j].view(1, 768, 1, 3073)).view(n * 768, C, 3073)
        out[:, j] = torch.bmm(W, G.transpose(1, 2)).view(n, 768, C, C).sum(1)
        del W
    return out


def lin_cov(net, vit, tap, posts, Ds, xb, n_steps, amp=True):
    """Logits (n, C) and the coherent and incoherent linearized covariances (n, len(Ds[0]), C, C) at n_steps."""
    device, n, E = xb.device, len(xb), len(posts)
    tap.reset([torch.zeros(n, 197, 768, device=device, requires_grad=True) for _ in range(n_steps)])
    if amp:
        logits = logits_of(net, vit, xb, n_steps)
    else:
        logits = readout(vit, euler_rollout(net, xb, n_steps)[0])[1].float()
    grads = [torch.autograd.grad(logits[:, c].sum(), tap.betas, retain_graph=c < C - 1) for c in range(C)]
    phis = torch.stack(tap.phis).cpu()                                    # (N, E), one host sync (see fit_kfac)
    multi = False
    with torch.no_grad():
        coh = torch.zeros(n, len(Ds[0]), C, C, device=device)
        inc = torch.zeros_like(coh)
        ones = torch.ones(n, 197, 1, device=device)
        for e in range(E):
            ks = [k for k in range(n_steps) if phis[k, e] > 0]
            if not ks:
                continue
            post = posts[e]
            aR = [torch.cat([tap.inputs[k].float(), ones], -1) @ post.Ua for k in ks]                 # (n, 197, 3073)
            gb = [float(phis[k, e]) * torch.stack([grads[c][k].float() @ post.Ub for c in range(C)], 1)
                  for k in ks]                                                                       # (n, C, 197, 768)
            if len(ks) == 1:   # one step: coherent = incoherent
                q = quad(make_G(gb[0], aR[0], n), Ds[e], n)
                coh += q
                inc += q
            else:
                multi = True
                coh += quad(make_G(torch.cat(gb, 2), torch.cat(aR, 1), n), Ds[e], n)
                for g1, a1 in zip(gb, aR):
                    inc += quad(make_G(g1, a1, n), Ds[e], n)
            del aR, gb
    tap.reset()
    return logits.detach(), coh, inc, multi


def check(net, vit, tap, posts, device):
    """EL_CHECK=1: the linearized covariances against the empirical covariance of the logits of S posterior samples
    pushed through the fp32 rollout (coherent: one sample of every expert's fc2 for the whole trajectory; incoherent: a
    fresh sample at every step), on 4 calB images, at a tau large enough for the linear regime."""
    tau = float(os.environ.get("EL_CHECK_TAU", "1e6"))
    S = int(os.environ.get("EL_CHECK_S", "128"))
    Z = np.load(f"{OUT_DIR}/sidecar_full.npz")
    xb = fl.x0_batch(get_npy("val_x0"), Z["calB_idx"][:4], device)
    Ds = [[(fl.N_TRAIN * p.lb[:, None] * p.la[None, :] + tau).reciprocal()] for p in posts]
    f0, coh, inc, _ = lin_cov(net, vit, tap, posts, Ds, xb, N_STEPS, amp=False)
    coh, inc = coh[:, 0], inc[:, 0]
    gen = torch.Generator(device=device).manual_seed(0)

    def draw(e):
        dWb = posts[e].Ub @ (torch.randn(768, 3073, generator=gen, device=device) * Ds[e][0].sqrt()) @ posts[e].Ua.T
        return dWb[:, :3072], dWb[:, 3072]

    for mode, pred in (("coherent", coh), ("incoherent", inc)):
        L = []
        with torch.no_grad():
            for _ in range(S):
                fixed = [draw(e) for e in range(len(posts))] if mode == "coherent" else None

                def pert(h, w0, fixed=fixed):
                    act = [e for e in range(len(posts)) if w0[e] > 0]
                    dd = [fixed[e] if fixed is not None else draw(e) for e in act]
                    dW = sum(w0[e] * d[0] for e, d in zip(act, dd))
                    db = sum(w0[e] * d[1] for e, d in zip(act, dd))
                    return h.float() @ dW.T + db
                tap.reset(pert=pert)
                L.append(readout(vit, euler_rollout(net, xb, N_STEPS)[0])[1].float())
        tap.reset()
        L = torch.stack(L)                                                # (S, n, C)
        d = L - L.mean(0)
        emp = torch.einsum("snc,snd->ncd", d, d) / (S - 1)
        tr_ratio = (emp.diagonal(dim1=1, dim2=2).sum(-1) / pred.diagonal(dim1=1, dim2=2).sum(-1)).tolist()
        corr = [float(np.corrcoef(emp[i].flatten().cpu(), pred[i].flatten().cpu())[0, 1]) for i in range(len(xb))]
        shift = ((L.mean(0) - f0).norm(dim=-1) / pred.diagonal(dim1=1, dim2=2).sum(-1).sqrt()).tolist()
        log(f"check {mode} at {N_STEPS} steps, tau {tau:g}, {S} samples: trace(emp)/trace(lin) "
            f"{[round(v, 3) for v in tr_ratio]}, entry corr {[round(v, 3) for v in corr]}, "
            f"|mean shift|/sd {[round(v, 3) for v in shift]}, lin trace {pred.diagonal(dim1=1, dim2=2).sum(-1).tolist()}")
    log("EXPERT_LAPLACE_CHECK_DONE")


def main():
    torch.backends.cuda.matmul.allow_tf32 = True     # covariance products; TF32 error << the tau effect
    device = pick_gpu(int(os.environ.get("EL_MIN_FREE_MB", "8000")))
    vit = load_models(device).eval()
    net = load_net(CKPT_PATH, device).eval().requires_grad_(False)
    E = net.knots.numel()
    tap = FC2Tap(net)
    log(f"{CKPT_PATH}: {E} interpolated experts, knots {net.knots.tolist()}, predictive at {N_STEPS} Euler steps")

    if os.path.exists(KFAC_PATH):
        A, B = torch.load(KFAC_PATH, map_location=device)
        log(f"KFAC factors from {KFAC_PATH}")
    elif os.environ.get("EL_WAIT_FIT") == "1":
        while not os.path.exists(KFAC_PATH):
            log(f"waiting for {KFAC_PATH}")
            time.sleep(120)
        time.sleep(10)
        A, B = torch.load(KFAC_PATH, map_location=device)
    else:
        A, B = fit_kfac(net, vit, tap, device, E)
        torch.save((A, B), KFAC_PATH + ".tmp")
        os.replace(KFAC_PATH + ".tmp", KFAC_PATH)
    posts = [fl.KFACPosterior(A[e], B[e]) for e in range(E)]
    del A, B
    if os.environ.get("EL_CHECK") == "1":
        torch.backends.cuda.matmul.allow_tf32 = False
        return check(net, vit, tap, posts, device)
    Ds = [[(fl.N_TRAIN * p.lb[:, None] * p.la[None, :] + t).reciprocal() for t in TAUS] for p in posts]

    Z = np.load(f"{OUT_DIR}/sidecar_full.npz")
    out = dict(np.load(OUT)) if os.path.exists(OUT) else {}
    out["taus"] = TAUS
    t0 = time.time()
    for name in SETS:
        if f"{name}_f" in out:
            log(f"{name}: already in {OUT}")
            continue
        ix = Z[f"{name}_idx"][:16] if SMOKE else Z[f"{name}_idx"]
        arr = get_npy(f"{SRC[name]}_x0")
        f_all, coh_all, inc_all, any_multi = [], [], [], False
        t1 = time.time()
        for i in range(0, len(ix), BS):
            if i and (i // BS) % 50 == 0:
                log(f"  {name}: {i}/{len(ix)} images, {(time.time() - t1) / i:.3f} s/image")
            xb = fl.x0_batch(arr, ix[i:i + BS], device)
            logits, coh, inc, multi = lin_cov(net, vit, tap, posts, Ds, xb, N_STEPS)
            any_multi |= multi
            f_all.append(logits.cpu().numpy())
            coh_all.append(coh.cpu().numpy())
            inc_all.append(inc.cpu().numpy())
        out.update({f"{name}_idx": ix, f"{name}_f": np.concatenate(f_all), f"{name}_coh": np.concatenate(coh_all)})
        if any_multi:
            out[f"{name}_inc"] = np.concatenate(inc_all)
        np.savez(OUT + ".tmp.npz", **out)
        os.replace(OUT + ".tmp.npz", OUT)
        acc = ""
        if name in ("calB", "test", "shift"):
            y = np.asarray(get_npy(f"{SRC[name]}_labels", mmap=False)[ix])
            acc = f", acc {100 * float((out[f'{name}_f'].argmax(1) == y).mean()):.2f}"
        log(f"{name}: {len(ix)} images{acc}, {(time.time() - t1) / len(ix):.3f} s/image, {time.time() - t0:.0f} s so far")
    log(f"EXPERT_LAPLACE_DONE {OUT}")


if __name__ == "__main__":
    main()
