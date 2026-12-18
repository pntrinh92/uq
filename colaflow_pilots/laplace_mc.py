"""Random-ODE Laplace predictive (2026-12-11), written for ImageNet (C = 1000).

    p(y | x) = E_{theta ~ q}[ softmax(head(Euler_12(F_theta, s_0))) ]

Each draw is one posterior sample of every expert's fc2, used for the whole trajectory (a random ODE). The
expectation is a plain average over S draws, with no linearization ("S forward passes").

Posterior q: KFAC Laplace over the fc2 (3072 -> 768, + bias) of each expert of an E12 interpolated field. At 12
Euler steps, expert k is step k. These are the same layers as the CIFAR ViT KFAC baseline (vit_laplace_full.py,
expert_laplace.py). The factors are
  A_k = E[a a^T],  a = [token-mean fc2 input, 1]                        (KFAC-reduce, Eschenhagen et al. 2023)
  B_k = E[g g^T],  g = token-summed gradient of -log p(y~) w.r.t. the fc2 output, with y~ ~ p(. | x)
Sampling the targets makes B the Monte Carlo Fisher (Martens & Grosse 2015). It is unbiased for the GGN
J^T (diag p - p p^T) J, uses no labels, and costs LM_MC backward passes per image instead of C = 1000.

The precision per expert is N_TRAIN (A (x) B) + tau I. tau is chosen on calB by NLL: LM_N_TUNE images, LM_S_TUNE
draws, the same random numbers for every tau, starting from large tau (near the deterministic net) and stopping once
the NLL has clearly turned up. A draw enters as an additive fp32 term h @ dW^T + db on the fc2 output, so bf16
rounding of W + dW cannot swallow it.

Run the same script on the ViT's own completion (save_init_net.py; its 12 steps are the ViT) to get the
"teacher + Laplace" row with identical machinery.

Usage: LADDER=imagenet python laplace_mc.py <flownet ckpt> <tag>
       LADDER=imagenet python laplace_mc.py --analyze <tag> [<tag> ...]
Output: OUT_DIR/laplace_mc_<tag>.npz (OUT_DIR as resolution_eval: /data/... for ImageNet) and laplace_mc_<tag>_kfac.pt.
  The npz holds:
    log_taus, nll_tune, nll_tune_det, tau;
    per set: <set>_idx, <set>_f (deterministic logits = zero draw, fp32), <set>_p (mean predictive over S draws, fp16),
    <set>_p_half (over the first S/2 draws), <set>_hs (mean entropy of the draws; MI = H(p) - hs).
  --analyze writes results/laplace_mc_<tags>_<ladder>.json.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder"))
os.environ.setdefault("COMPILE_FROM", "0")
ARGS = sys.argv[1:]
import numpy as np  # noqa: E402
import torch  # noqa: E402

import resolution_eval as re_  # noqa: E402
from compile_flow import euler_rollout, load_models, load_net  # noqa: E402
from inl_common import LADDER, OOD_SETS, get_npy, pick_gpu, readout  # noqa: E402

OUT_DIR = re_.OUT_DIR
N_TRAIN = 1_281_167 if LADDER == "imagenet" else 45_000
N_FIT = int(os.environ.get("LM_N_FIT", "8000"))
MC = int(os.environ.get("LM_MC", "2"))
BS_FIT = int(os.environ.get("LM_BS_FIT", "32"))
BS = int(os.environ.get("LM_BS", "128"))
S = int(os.environ.get("LM_S", "16"))
S_TUNE = int(os.environ.get("LM_S_TUNE", "8"))
N_TUNE = int(os.environ.get("LM_N_TUNE", "2000"))
LOG_TAUS = np.arange(float(os.environ.get("LM_LOGTAU_MAX", "8")), 1.99, -0.5)
FINAL_SETS = ["test", "shift"] + list(OOD_SETS)
SMOKE = os.environ.get("LM_SMOKE") == "1"   # tiny run: 64 fit images, 256 images per set, 2 draws
if SMOKE:
    N_FIT, N_TUNE, S_TUNE, S, LOG_TAUS = 64, 128, 2, 2, LOG_TAUS[:3]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class FC2Tap:
    """Wraps net.lin. The k-th fc2 call of a rollout is Euler step k (= expert k for E = 12 at 12 steps); call start()
    before every rollout. Fit mode: records the token-mean fc2 input and adds betas[k] (n, 1, 768) to the output, so the
    gradient w.r.t. betas[k] is the token-summed output gradient. Draw mode: adds h @ dW_k^T + db_k in fp32."""

    def __init__(self, net):
        self.orig = net.lin
        net.lin = self.lin
        self.set()

    def set(self, betas=None, draw=None):
        self.betas, self.draw = betas, draw
        self.start()

    def start(self):
        self.k, self.inputs = 0, []

    def lin(self, name, h, w, groups):
        out = self.orig(name, h, w, groups)
        if name != "fc2":
            return out
        k = self.k
        self.k += 1
        if self.betas is not None:
            self.inputs.append(h.detach().float().mean(1))
            out = out.float() + self.betas[k]
        if self.draw is not None:
            dW, db = self.draw[k]
            out = out.float() + torch.nn.functional.linear(h, dW).float() + db
        return out


def rollout_logits(net, vit, tap, xb):
    tap.start()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        xr, _ = euler_rollout(net, xb)
        return readout(vit, xr)[1].float()


def fit_kfac(net, vit, tap, device):
    x0 = get_npy("train_x0")
    idx = np.sort(np.random.default_rng(0).choice(len(x0), N_FIT, replace=False))
    A = torch.zeros(12, 3073, 3073, dtype=torch.float64, device=device)
    B = torch.zeros(12, 768, 768, dtype=torch.float64, device=device)
    gen = torch.Generator(device=device).manual_seed(0)
    t0 = time.time()
    for i in range(0, N_FIT, BS_FIT):
        xb = torch.from_numpy(np.asarray(x0[idx[i:i + BS_FIT]], dtype=np.float32)).to(device)
        n = len(xb)
        betas = [torch.zeros(n, 1, 768, device=device, requires_grad=True) for _ in range(12)]
        tap.set(betas=betas)
        logits = rollout_logits(net, vit, tap, xb)
        assert len(tap.inputs) == 12
        p = logits.softmax(-1).detach()
        for k in range(12):
            a = torch.cat([tap.inputs[k], torch.ones(n, 1, device=device)], 1).double()
            A[k] += a.T @ a
        for m in range(MC):
            y = torch.multinomial(p, 1, generator=gen).squeeze(1)   # y ~ p: Monte Carlo Fisher = GGN in expectation
            loss = torch.nn.functional.cross_entropy(logits, y, reduction="sum")
            gs = torch.autograd.grad(loss, betas, retain_graph=m < MC - 1)
            for k in range(12):
                g = gs[k][:, 0].double()
                B[k] += g.T @ g / MC
        tap.set()
        if i and (i // BS_FIT) % 50 == 0:
            log(f"  KFAC fit {i}/{N_FIT} images, {time.time() - t0:.0f} s")
    log(f"KFAC of 12 x fc2 fit on {N_FIT} train images ({MC} sampled targets each) in {time.time() - t0:.0f} s")
    return A / N_FIT, B / N_FIT


class Post:
    """N(0, (N_TRAIN A (x) B + tau I)^-1) over [W | b] (768 x 3073) in the eigenbases of A and B."""

    def __init__(self, A, B):
        la, Ua = torch.linalg.eigh(A)
        lb, Ub = torch.linalg.eigh(B)
        self.la, self.Ua = la.clamp_min(0).float(), Ua.float()
        self.lb, self.Ub = lb.clamp_min(0).float(), Ub.float()

    def draw(self, tau, z):
        d = (N_TRAIN * self.lb[:, None] * self.la[None, :] + tau).rsqrt()
        dWb = self.Ub @ (z * d) @ self.Ua.T
        return dWb[:, :3072].to(torch.bfloat16).contiguous(), dWb[:, 3072].contiguous()


@torch.no_grad()
def deterministic(net, vit, tap, X, device):
    """The posterior mean: a zero draw, so the precision path is exactly that of the draws."""
    tap.set(draw=[(torch.zeros(768, 3072, dtype=torch.bfloat16, device=device), torch.zeros(768, device=device))] * 12)
    return torch.cat([rollout_logits(net, vit, tap, X[i:i + BS].to(device).float()) for i in range(0, len(X), BS)])


@torch.no_grad()
def predictive(net, vit, tap, posts, X, tau, n_draws, seed, device, n_classes):
    """Mean softmax over n_draws posterior draws (one draw of all 12 fc2 for the whole trajectory), the mean over the
    first n_draws // 2, and the mean entropy of the draws."""
    n = len(X)
    P = torch.zeros(n, n_classes, device=device)
    H = torch.zeros(n, device=device)
    P_half = None
    for s in range(n_draws):
        gen = torch.Generator(device=device).manual_seed(seed + s)
        tap.set(draw=[posts[k].draw(tau, torch.randn(768, 3073, generator=gen, device=device)) for k in range(12)])
        for i in range(0, n, BS):
            p = rollout_logits(net, vit, tap, X[i:i + BS].to(device).float()).softmax(-1)
            P[i:i + BS] += p
            H[i:i + BS] -= (p * p.clamp_min(1e-12).log()).sum(-1)
        if s == n_draws // 2 - 1:
            P_half = P / (s + 1)
    tap.set()
    return P / n_draws, P_half, H / n_draws


def load_x(src, ix):
    return torch.from_numpy(np.asarray(get_npy(f"{src}_x0")[ix]))   # fp16 on the host


def save(out, path):
    np.savez(path + ".tmp.npz", **out)
    os.replace(path + ".tmp.npz", path)


def run(ckpt, tag):
    torch.backends.cuda.matmul.allow_tf32 = True
    device = pick_gpu(int(os.environ.get("LM_MIN_FREE_MB", "9000")))
    vit = load_models(device).eval()
    net = load_net(ckpt, device).eval().requires_grad_(False)
    assert net.knots.numel() == 12, "one expert per Euler step expected (E = 12)"
    phi = net.phi(torch.arange(12, device=device) / 12.0)
    assert torch.allclose(phi, torch.eye(12, device=device), atol=1e-3), "step k must use expert k only"
    n_classes = vit.head.out_features
    tap = FC2Tap(net)
    os.makedirs(OUT_DIR, exist_ok=True)
    tag += "_smoke" if SMOKE else ""
    out_path, kfac_path = f"{OUT_DIR}/laplace_mc_{tag}.npz", f"{OUT_DIR}/laplace_mc_{tag}_kfac.pt"
    out = dict(np.load(out_path)) if os.path.exists(out_path) else {}
    log(f"{ckpt} -> {out_path}: N_FIT {N_FIT}, MC {MC}, S {S}, tune {N_TUNE} images x {S_TUNE} draws")

    if os.path.exists(kfac_path):
        A, B = torch.load(kfac_path, map_location=device)
        log(f"KFAC factors from {kfac_path}")
    else:
        A, B = fit_kfac(net, vit, tap, device)
        torch.save((A, B), kfac_path + ".tmp")
        os.replace(kfac_path + ".tmp", kfac_path)
    posts = [Post(A[k], B[k]) for k in range(12)]
    del A, B
    log("eigenvalue ranges: " + ", ".join(f"{k}: A {float(p.la.max()):.2e} B {float(p.lb.max()):.2e}"
                                          for k, p in enumerate(posts)))

    sets = re_.index_sets()
    if SMOKE:
        sets = {k: (v[0], v[1][:256]) for k, v in sets.items()}
    src, ix = sets["calB"]
    if "calB_f" not in out:
        out.update(calB_idx=ix, calB_f=deterministic(net, vit, tap, load_x(src, ix), device).cpu().numpy())
        save(out, out_path)
    if "tau_refined" not in out:
        sel = np.sort(np.random.default_rng(1).choice(len(ix), min(N_TUNE, len(ix)), replace=False))
        X, y = load_x(src, ix[sel]), np.asarray(get_npy(f"{src}_labels", mmap=False)[ix[sel]])
        nll_det = re_.nll(re_.softmax(out["calB_f"][sel].astype(np.float64)), y)
        log(f"tune: deterministic NLL {nll_det:.4f} on {len(sel)} calB images")

        def tune_at(lt):
            P, _, _ = predictive(net, vit, tap, posts, X, 10.0 ** lt, S_TUNE, 10_000, device, n_classes)
            v = re_.nll(P.double().cpu().numpy(), y)
            log(f"tune: log10 tau {lt:.2f}: NLL {v:.4f}, acc {100 * float((P.argmax(1).cpu().numpy() == y).mean()):.2f}")
            return v

        if "log_taus" in out:   # coarse grid done by an earlier run
            tried, nlls = [float(v) for v in out["log_taus"]], [float(v) for v in out["nll_tune"]]
        else:                   # coarse grid, from large tau down, until the NLL has clearly turned up
            tried, nlls, best, worse = [], [], None, 0
            for lt in LOG_TAUS:
                v = tune_at(lt)
                tried.append(float(lt))
                nlls.append(v)
                if best is None or v < best[1]:
                    best, worse = (lt, v), 0
                elif v > best[1] + 0.002:
                    worse += 1
                    if worse >= 2:
                        break
        b = tried[int(np.argmin(nlls))]
        for lt in (b - 0.25, b + 0.25):   # refine: the NLL rises steeply below the optimum
            if all(abs(lt - t) > 1e-6 for t in tried):
                tried.append(lt)
                nlls.append(tune_at(lt))
        b = tried[int(np.argmin(nlls))]
        if b == float(LOG_TAUS[-1]):
            log("WARNING: the best tau is at the bottom of the grid")
        if "tau" in out and abs(np.log10(float(out["tau"])) - b) > 1e-6:   # sets scored at the coarse tau: redo them
            for k in [k for k in out if k.split("_")[0] in FINAL_SETS or k.startswith("imagenet_o_")]:
                del out[k]
            log("tau changed by the refinement: final sets will be recomputed")
        out.update(log_taus=np.array(tried), nll_tune=np.array(nlls), nll_tune_det=nll_det, tau=10.0 ** b,
                   tau_refined=1)
        save(out, out_path)
        del X
    tau = float(out["tau"])
    log(f"tau = 10^{np.log10(tau):.1f}")
    for name in FINAL_SETS:
        if f"{name}_p" in out:
            log(f"{name}: already done")
            continue
        src, ix = sets[name]
        t1 = time.time()
        X = load_x(src, ix)
        f = deterministic(net, vit, tap, X, device)
        P, P_half, H = predictive(net, vit, tap, posts, X, tau, S, 20_000, device, n_classes)
        out.update({f"{name}_idx": ix, f"{name}_f": f.cpu().numpy(),
                    f"{name}_p": P.cpu().numpy().astype(np.float16), f"{name}_p_half": P_half.cpu().numpy()
                    .astype(np.float16), f"{name}_hs": H.cpu().numpy()})
        save(out, out_path)
        acc = ""
        if name in ("test", "shift"):
            yy = np.asarray(get_npy(f"{src}_labels", mmap=False)[ix])
            acc = (f", acc det {100 * float((f.argmax(1).cpu().numpy() == yy).mean()):.2f} / "
                   f"Laplace {100 * float((P.argmax(1).cpu().numpy() == yy).mean()):.2f}")
        log(f"{name}: {len(ix)} images{acc}, {time.time() - t1:.0f} s")
        del X
    log(f"LAPLACE_MC_DONE {out_path}")


def analyze(tags):
    from ts_compare import fit_T
    sets = re_.index_sets()
    y = {s: np.asarray(get_npy(f"{sets[s][0]}_labels", mmap=False)[sets[s][1]]) for s in ("calB", "test", "shift")}
    ood = list(OOD_SETS)

    def metrics(P, kind):
        t, sh = P["test"], P["shift"]
        err, errs = t.argmax(1) != y["test"], sh.argmax(1) != y["shift"]
        r = {"test": [100 * float(1 - err.mean()), re_.nll(t, y["test"]), re_.ece(t, y["test"]),
                      re_.auroc(-t.max(1)[~err], -t.max(1)[err])],
             "shift": [100 * float(1 - errs.mean()), re_.nll(sh, y["shift"]), re_.ece(sh, y["shift"])],
             "ood_ent": {o: re_.auroc(re_.ent(t), re_.ent(P[o])) for o in ood}}
        r["ood_ent"]["mean"] = float(np.mean([r["ood_ent"][o] for o in ood]))
        if kind == "la":
            mi = {s: re_.ent(P[s]) - P[s + "_hs"] for s in ["test"] + ood}
            r["ood_mi"] = {o: re_.auroc(mi["test"], mi[o]) for o in ood}
            r["ood_mi"]["mean"] = float(np.mean([r["ood_mi"][o] for o in ood]))
        return r

    res, lines = {}, []
    for tag in tags:
        R = np.load(f"{OUT_DIR}/laplace_mc_{tag}.npz")
        for s in ["calB"] + FINAL_SETS:
            assert np.array_equal(R[f"{s}_idx"], sets[s][1]), (tag, s)
        f = {s: R[f"{s}_f"].astype(np.float64) for s in ["calB"] + FINAL_SETS}
        T = fit_T(f["calB"], y["calB"])
        rows = {"det": {s: re_.softmax(f[s]) for s in FINAL_SETS},
                "ts": {s: re_.softmax(f[s] / T) for s in FINAL_SETS},
                "la": {**{s: R[f"{s}_p"].astype(np.float64) for s in FINAL_SETS},
                       **{s + "_hs": R[f"{s}_hs"].astype(np.float64) for s in ["test"] + ood}},
                "la_half": {s: R[f"{s}_p_half"].astype(np.float64) for s in FINAL_SETS}}
        for P in (rows["la"], rows["la_half"]):   # fp16 storage: renormalize
            for s in FINAL_SETS:
                P[s] = np.clip(P[s], 0, None) / np.clip(P[s], 0, None).sum(1, keepdims=True)
        res[tag] = {"T": T, "tau": float(R["tau"]), "tune": dict(zip(R["log_taus"].tolist(), R["nll_tune"].tolist())),
                    "tune_det": float(R["nll_tune_det"])}
        for kind, P in rows.items():
            res[tag][kind] = r = metrics(P, kind)
            mi = f" | MI {r['ood_mi']['mean']:.2f}" if "ood_mi" in r else ""
            lines.append(f"{tag + ' ' + kind:22s} {r['test'][0]:6.2f} {r['test'][1]:.4f} {r['test'][2]:5.2f} "
                         f"{r['test'][3]:6.2f} | {r['shift'][0]:6.2f} {r['shift'][1]:.4f} {r['shift'][2]:5.2f} | "
                         + " ".join(f"{r['ood_ent'][o]:6.2f}" for o in ood) + f" | {r['ood_ent']['mean']:6.2f}{mi}")
    print(f"{LADDER}: rows det / ts (T on calB) / la (tau on calB, S draws) / la_half (S/2 draws)")
    print(f"{'model':22s} {'acc':>6s} {'NLL':>6s} {'ECE':>5s} {'miscA':>6s} | {'C-acc':>6s} {'C-NLL':>6s} {'C-ECE':>5s} | "
          + " ".join(f"{o[:6]:>6s}" for o in ood) + " | OOD ent mean")
    print("\n".join(lines))
    for tag in tags:
        print(f"{tag}: T {res[tag]['T']:.3f}, tau 10^{np.log10(res[tag]['tau']):.1f}, calB tune NLL (det "
              f"{res[tag]['tune_det']:.4f}): " + " ".join(f"{k:.1f}:{v:.4f}" for k, v in res[tag]["tune"].items()))
    os.makedirs(f"{HERE}/results", exist_ok=True)
    with open(f"{HERE}/results/laplace_mc_{'_'.join(tags)}_{LADDER}.json", "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    if ARGS[0] == "--analyze":
        analyze(ARGS[1:])
    else:
        run(ARGS[0], ARGS[1])
