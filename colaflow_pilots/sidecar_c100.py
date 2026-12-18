"""Sidecar on CIFAR-100 (2026-12-04): does the flow covariance still help with 100 classes and a weaker compiled flow
(ode_dset_ourloss on the CIFAR-100 ladder agrees with its ViT teacher on ~72% of held-out images)?

Same construction as sidecar_full.py: 12 Euler steps of the compiled flow, KFAC-reduce Laplace of the shared output
layer `out` (Monte-Carlo Fisher with FL_MC labels, fit here if missing), linearized logit covariance, coherent
(J = sum_k J_k) and incoherent (sum_k J_k S J_k^T). With C = 100 the pair-product trick of p2_step_sweep would need
n x 5050 x 590k floats, so the covariances are formed directly: Cov = G diag(D_tau) G^T, G (n, C, 768 x 769) in the
KFAC eigenbasis; one backward per class, no activation checkpointing.

Phases (disk is short, so only the tuned taus are stored outside calB):
  tune          calB subset (SC100_N_TUNE, rng 11): covariances at TAUS, pick tau_coh, tau_inc by NLL of the
                teacher-mean Gaussian predictive; writes c100_sidecar_tune.npz (only the picked taus) + c100_tau.json
  <set> ...     test (SC100_N_TEST, rng 11), shift (75 cells x SC100_PER_CELL), svhn cifar10 lsun dtd noise
                (SC100_N_OOD each, rng 4): coherent at tau_coh, incoherent at tau_inc -> c100_sidecar_<set>.npz

Usage: LADDER=cifar100 python sidecar_c100.py tune | test | shift | svhn cifar10 ...
"""
import json
import os
import sys
import time

os.environ["LADDER"] = "cifar100"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PHASE = sys.argv[1:]
sys.argv = [sys.argv[0], "12"]
import p2_step_sweep as p2  # noqa: E402  (12 Euler steps, step_n, the flow_laplace helpers, LADDER=cifar100 paths)
import numpy as np  # noqa: E402
import torch  # noqa: E402

fl = p2.fl
N = p2.N_STEPS
TAUS = 10.0 ** np.arange(1, 8.01, 0.5)
N_TUNE = int(os.environ.get("SC100_N_TUNE", "1000"))
N_TEST = int(os.environ.get("SC100_N_TEST", "3000"))
PER_CELL = int(os.environ.get("SC100_PER_CELL", "20"))
N_OOD = int(os.environ.get("SC100_N_OOD", "500"))
BS = int(os.environ.get("SC100_BS", "4"))
OUT = f"{p2.FEAT}/../colaflow_pilots"
OODS = ("svhn", "cifar10", "lsun", "dtd", "noise")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] c100 {msg}", flush=True)


def covs(net, vit, post, arr, idx, device, Dc, Di):
    """Teacher-independent flow outputs: flow logits (n, C), coherent covs (n, len(Dc), C, C) and incoherent covs
    (n, len(Di), C, C); Dc, Di: (n_tau, M) diagonal posterior covariances in the KFAC eigenbasis."""
    f_all, cc_all, ci_all = [], [], []
    for i in range(0, len(idx), BS):
        xb = fl.x0_batch(arr, idx[i:i + BS], device)
        n, P = xb.shape[0], xb.shape[1]
        betas = [torch.zeros(n, P, 768, device=device, requires_grad=True) for _ in range(N)]
        hs = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = xb
            for j in range(N):
                x, h = p2.step_n(net, x, j, betas[j])
                hs.append(h)
            logits = p2.readout(vit, x)[1].float()
        C = logits.shape[1]
        g = torch.empty(N, n, C, P, 768, device=device)
        for c in range(C):
            gs = torch.autograd.grad(logits[:, c].sum(), betas, retain_graph=c < C - 1)
            for j in range(N):
                g[j, :, c] = gs[j]
            del gs
        with torch.no_grad():
            ones = torch.ones(n, P, 1, device=device)
            ci = torch.zeros(n, len(Di), C, C, device=device)
            # split-K layout (n, b, c, a), b = output unit of `out` (768), a = input unit + bias (769): the Gram
            # G diag(D) G^T is a sum over b of small (C x 769) @ (769 x C) products, which keeps the GPU busy
            # (one (C x 590k) @ (590k x C) bmm per image left it idle: 3.6 s/image with 15 taus)
            def gram(G, D):
                W = G * D.view(1, 768, 1, 769)
                return torch.bmm(W.view(n * 768, C, 769), G.view(n * 768, C, 769).transpose(1, 2)).view(n, 768, C, C).sum(1)
            Gsum = torch.zeros(n, 768, C, 769, device=device)
            for j in range(N):
                aR = torch.cat([hs[j].float(), ones], -1) @ post.Ua                              # (n, P, 769)
                gb = (g[j] @ post.Ub).permute(0, 3, 1, 2).reshape(n, 768 * C, P)                  # (n, 768*C, P)
                Gj = torch.bmm(gb, aR).view(n, 768, C, 769)                                       # (n, b, c, a)
                del gb
                Gsum += Gj
                for t in range(len(Di)):
                    ci[:, t] += gram(Gj, Di[t])
                del Gj
            cc = torch.stack([gram(Gsum, Dc[t]) for t in range(len(Dc))], 1)
            del Gsum
        f_all.append(logits.detach().cpu())
        cc_all.append(cc.cpu())
        ci_all.append(ci.cpu())
        del g, hs, betas, logits
        if (i // BS) % 50 == 0:
            log(f"  {i + n}/{len(idx)} images")
    return torch.cat(f_all).numpy(), torch.cat(cc_all).numpy(), torch.cat(ci_all).numpy()


def gauss_nll(f, cov, y, S=128, seed=2):
    f, cov = torch.as_tensor(f, dtype=torch.float64), torch.as_tensor(cov, dtype=torch.float64)
    w, V = torch.linalg.eigh(cov)
    R = V * w.clamp_min(0).sqrt()[:, None]
    eps = torch.randn(len(f), S, f.shape[1], generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    p = (f[:, None] + eps @ R.transpose(-1, -2)).softmax(-1).mean(1).numpy()
    return fl.nll(p, y)


def main():
    device = p2.pick_gpu(int(os.environ.get("SC100_MIN_FREE_MB", "16000")))
    log(f"phase {PHASE} on {device}")
    vit = p2.load_models(device).eval()
    net = p2.FlowNet().to(device)
    net.load_state_dict(torch.load(f"{p2.CKPT}/{p2.TAG}_flownet.pt", map_location=device))
    net.eval()
    for prm in list(net.parameters()) + list(vit.parameters()):
        prm.requires_grad_(False)
    kpath = f"{p2.CKPT}/{p2.TAG}_kfac_out.pt"
    if not os.path.exists(kpath):
        assert PHASE == ["tune"], "fit the KFAC factors in the tune phase first"
        t0 = time.time()
        A, B = fl.fit_kfac(net, vit, device)
        torch.save({"A": A, "B": B, "n_fit": fl.N_FIT, "mc": fl.N_MC}, kpath)
        log(f"KFAC fit ({fl.N_FIT} train images, MC Fisher {fl.N_MC}) in {time.time() - t0:.0f} s -> {kpath}")
    st = torch.load(kpath, map_location=device)
    post = fl.KFACPosterior(st["A"], st["B"])

    def dmat(taus):
        return torch.stack([(fl.N_TRAIN * post.lb[:, None] * post.la[None, :] + t).reciprocal().reshape(-1)
                            for t in taus]).float()
    os.makedirs(OUT, exist_ok=True)
    sp = p2.val_split()
    t0 = time.time()
    if PHASE == ["tune"]:
        idx = np.sort(np.random.default_rng(11).choice(sp["calB"], N_TUNE, replace=False))
        D = dmat(TAUS)
        f, cc, ci = covs(net, vit, post, p2.get_npy("val_x0"), idx, device, D, D)
        ft = np.asarray(p2.get_npy("val_logits")[idx][:, 0], dtype=np.float64)
        y = np.asarray(p2.get_npy("val_labels", mmap=False)[idx]).astype(np.int64)
        g_c = [gauss_nll(ft, cc[:, j], y) for j in range(len(TAUS))]
        g_i = [gauss_nll(ft, ci[:, j], y) for j in range(len(TAUS))]
        jc, ji = int(np.argmin(g_c)), int(np.argmin(g_i))
        tau = {"coh": float(TAUS[jc]), "inc": float(TAUS[ji]), "tune_coh": g_c, "tune_inc": g_i,
               "taus": TAUS.tolist(), "teacher_nll": fl.nll(fl.softmax_np(ft), y),
               "trace_coh": [float(np.trace(cc[:, j], axis1=1, axis2=2).mean()) for j in range(len(TAUS))],
               "trace_inc": [float(np.trace(ci[:, j], axis1=1, axis2=2).mean()) for j in range(len(TAUS))]}
        json.dump(tau, open(f"{OUT}/c100_tau.json", "w"), indent=1)
        np.savez(f"{OUT}/c100_sidecar_calB.npz", idx=idx, f=f.astype(np.float32), cc=cc[:, jc].astype(np.float32),
                 ci=ci[:, ji].astype(np.float32))
        log(f"tune: {len(idx)} images in {time.time() - t0:.0f} s; teacher NLL {tau['teacher_nll']:.4f}; "
            f"coh tau 1e{np.log10(TAUS[jc]):.1f} NLL {g_c[jc]:.4f}; inc tau 1e{np.log10(TAUS[ji]):.1f} NLL {g_i[ji]:.4f}")
        log("SC100_TUNE_DONE")
        return
    tau = json.load(open(f"{OUT}/c100_tau.json"))
    # 12-04: the CIFAR-100 teacher is under-confident (TS T = 0.88), so tau alone runs to the grid edge (1e8); the
    # set phases store both covariances at a fixed tau in the 1/tau regime (SC100_TAU, default 1e4) and the analysis
    # tunes a scale s (Cov ~ s Cov(tau), tau_eff ~ tau / s) jointly with a temperature on calB.
    t_c = float(os.environ.get("SC100_TAU", tau["coh"]))
    t_i = float(os.environ.get("SC100_TAU", tau["inc"]))
    Dc, Di = dmat([t_c]), dmat([t_i])
    n_cells = len(p2.get_npy("shift_labels")) // 400
    for name in PHASE:
        if name == "calB":
            idx, src = np.sort(np.random.default_rng(11).choice(sp["calB"], N_TUNE, replace=False)), "val"
        elif name == "test":
            idx, src = np.sort(np.random.default_rng(11).choice(sp["test"], N_TEST, replace=False)), "val"
        elif name == "shift":
            idx, src = np.array([c * 400 + j for c in range(n_cells) for j in range(PER_CELL)]), "shift"
        else:
            m = len(p2.get_npy(f"{name}_labels"))
            idx = np.sort(np.random.default_rng(4).choice(m, N_OOD, replace=False)) if m > N_OOD else np.arange(m)
            src = name
        f, cc, ci = covs(net, vit, post, p2.get_npy(f"{src}_x0"), idx, device, Dc, Di)
        np.savez(f"{OUT}/c100_sidecar_{name}.npz", idx=idx, f=f.astype(np.float32), cc=cc[:, 0].astype(np.float32),
                 ci=ci[:, 0].astype(np.float32), tau_coh=t_c, tau_inc=t_i)
        log(f"{name}: {len(idx)} images, {time.time() - t0:.0f} s so far")
    log(f"SC100_{'_'.join(PHASE)}_DONE")


if __name__ == "__main__":
    main()
