"""Pilot P3 (2026-12-04): which likelihood should a Laplace posterior of a generative flow-matching model use?

Toy conditional CFM in 1D: condition c in [0, 1.5], target x in R, source x0 ~ N(0, 1), linear interpolant
x_t = (1 - t) x0 + t x1, regression target u = x1 - x0. Training data by region of c:
  U   [0.00, 0.35]  unimodal, small noise      (data, low aleatoric)
  gap (0.35, 0.55)  2% of the density          (epistemic)
  B   [0.55, 0.90]  bimodal x = +-1             (data, high aleatoric)
  H   [0.90, 1.00]  unimodal, wide noise sd 0.6 (data, high aleatoric)
  OOD (1.00, 1.50]  no data                     (epistemic)
Model: MLP velocity v(x_t, t, c); Laplace over its last layer (128 + 1 weights), GGN of the FM regression loss,
prior precision by maximum evidence, linearized predictive pushed through the Euler sampler with fixed x0
(coherent: one weight perturbation for every step). Two likelihoods:
  hom  homoscedastic: every (x_t, t) residual has variance sigma^2 = mean FM residual        (CoMP's choice)
  tw   Tweedie-weighted: Var(u | x_t) = (1 + (1 - t) dv/dx) / t, the model's own conditional variance
       (Tweedie for x_t = t x1 + (1 - t) x0), so each (x_t, t) gets precision omega = t / (1 + (1 - t) dv/dx)
Uncertainty U(c) = mean over 64 fixed x0 of Var[x1(c, x0)]. Reference: a bootstrap ensemble of 8 CFMs (variance over
members of x1(c, x0) at the same x0). Baselines: sample spread Var_x0[x1(c, x0)] (aleatoric) and a Tweedie-trace score
(mean along the trajectory of the model's Var(x1 | x_t)). Metrics: Spearman with the ensemble over a c grid; AUROC of
epistemic regions (gap, OOD) vs data regions, and vs the high-aleatoric data regions only (B, H) = the confound.
Also the coherent / incoherent ratio as the number of Euler steps grows (pilot P2 in the toy).

Usage: python p3_toy_tweedie.py            (CPU, about 5 minutes for 3 seeds)
Output: /home/ai4life/trinhpn/uq/colaflow_pilots/results/p3_toy_tweedie.json
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm, spearmanr
from sklearn.metrics import roc_auc_score

torch.set_num_threads(int(os.environ.get("NUM_THREADS", "8")))
HERE = os.path.dirname(os.path.abspath(__file__))
N_DATA, STEPS_TRAIN, BS = 3000, 4000, 1024
N_ENS, N_X0, N_EULER = 8, 64, 40
R_TUPLES = 16
SEEDS = [0, 1, 2]
C_GRID = np.linspace(0, 1.5, 151)


def region(c):
    c = np.asarray(c)
    return np.select([c <= 0.35, c < 0.55, c <= 0.90, c <= 1.0], ["U", "gap", "B", "H"], "OOD")


def make_data(rng, n=N_DATA):
    # density: U 35%, gap 2%, B 43%, H 20% (B, H get more points: aleatoric, not epistemic)
    parts = [(0.0, 0.35, 0.35), (0.35, 0.55, 0.02), (0.55, 0.90, 0.43), (0.90, 1.0, 0.20)]
    c = np.concatenate([rng.uniform(a, b, int(round(w * n))) for a, b, w in parts])
    r = region(c)
    x = np.where(r == "U", 0.8 * np.sin(2 * np.pi * c / 0.7), 0.0)
    x = np.where(r == "gap", 0.8 * np.sin(2 * np.pi * c / 0.7), x)
    x = np.where(r == "B", rng.choice([-1.0, 1.0], len(c)), x)
    noise = np.where(r == "H", 0.6, 0.05)
    x = x + noise * rng.standard_normal(len(c))
    return torch.tensor(c, dtype=torch.float32), torch.tensor(x, dtype=torch.float32)


class VNet(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(3 + 8, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                  nn.Linear(h, h), nn.SiLU())
        self.head = nn.Linear(h, 1)

    def feats(self, x, t, c):
        f = torch.arange(1, 5, dtype=torch.float32) * np.pi
        emb = torch.cat([torch.sin(t[:, None] * f), torch.cos(t[:, None] * f)], 1)
        return self.body(torch.cat([x[:, None], t[:, None], c[:, None], emb], 1))

    def forward(self, x, t, c, dw=None):
        """dw: per-sample perturbation (n, h + 1) of the head (weights, bias)."""
        phi = self.feats(x, t, c)
        v = self.head(phi)[:, 0]
        if dw is not None:
            v = v + (phi * dw[:, :-1]).sum(1) + dw[:, -1]
        return v


def train(c, x, seed):
    torch.manual_seed(seed)
    net = VNet()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS_TRAIN)
    g = torch.Generator().manual_seed(seed)
    for _ in range(STEPS_TRAIN):
        i = torch.randint(len(c), (BS,), generator=g)
        t = torch.rand(BS, generator=g)
        x0 = torch.randn(BS, generator=g)
        xt = (1 - t) * x0 + t * x[i]
        loss = ((net(xt, t, c[i]) - (x[i] - x0)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()


def sample(net, c, x0, n_steps=N_EULER):
    with torch.no_grad():
        x = x0.clone()
        for j in range(n_steps):
            x = x + net(x, torch.full_like(x, j / n_steps), c) / n_steps
    return x


def grid_inputs():
    x0 = torch.tensor(norm.ppf((np.arange(N_X0) + 0.5) / N_X0), dtype=torch.float32)
    cg = torch.tensor(C_GRID, dtype=torch.float32)
    return cg.repeat_interleave(N_X0), x0.repeat(len(cg))      # (G * N_X0,)


def jac_sampler(net, c, x0, n_steps):
    """Per-step Jacobians J_j = d x1 / d (head perturbation at step j), (n_steps, n, h + 1), and x1."""
    n = len(c)
    dws = [torch.zeros(n, 129, requires_grad=True) for _ in range(n_steps)]
    x = x0.clone()
    for j in range(n_steps):
        x = x + net(x, torch.full_like(x, j / n_steps), c, dws[j]) / n_steps
    gs = torch.autograd.grad(x.sum(), dws)
    return torch.stack(gs), x.detach()


def ggn(net, c, x, sigma2=None, seed=0):
    """GGN of the FM loss w.r.t. the head, averaged over R_TUPLES (t, x0) draws per point and scaled to N_DATA points.
    sigma2=None: Tweedie weights omega = t / (1 + (1 - t) dv/dx); else homoscedastic 1 / sigma2."""
    g = torch.Generator().manual_seed(seed)
    ci, xi = c.repeat(R_TUPLES), x.repeat(R_TUPLES)
    t = torch.rand(len(ci), generator=g).clamp(1e-3, 1 - 1e-3)
    x0 = torch.randn(len(ci), generator=g)
    xt = ((1 - t) * x0 + t * xi).requires_grad_(True)
    phi = net.feats(xt, t, ci)
    v = net.head(phi)[:, 0]
    dvdx, = torch.autograd.grad(v.sum(), xt)
    phi = torch.cat([phi.detach(), torch.ones(len(ci), 1)], 1).double()
    resid2 = (v.detach() - (xi - x0)) ** 2
    var_tw = ((1 + (1 - t) * dvdx.detach()) / t).clamp_min(1e-2)
    w = (1.0 / var_tw if sigma2 is None else torch.full_like(t, 1.0 / sigma2)).double()
    G = (phi * w[:, None]).T @ phi * (len(c) / len(ci))
    diag = {"mean_resid2": float(resid2.mean()), "mean_var_tweedie": float(var_tw.mean()),
            "corr_resid2_var_tweedie": float(np.corrcoef(resid2.numpy(), var_tw.numpy())[0, 1])}
    return G, diag


def evidence_lambda(G, w_star):
    """Prior precision maximizing the Laplace evidence (P/2) log lam - lam/2 |w|^2 - 1/2 log det(G + lam I)."""
    ev = torch.linalg.eigvalsh(G)
    P = len(w_star)
    lams = 10.0 ** np.arange(-4, 6.01, 0.1)
    obj = [P / 2 * np.log(l) - l / 2 * float(w_star @ w_star) - 0.5 * float(torch.log(ev.clamp_min(0) + l).sum())
           for l in lams]
    return float(lams[int(np.argmax(obj))])


def auroc(score, pos, neg):
    s = np.r_[score[pos], score[neg]]
    return float(roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], s))


def run(seed):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    c, x = make_data(rng)
    net = train(c, x, 1000 * seed)
    members = []
    for m in range(N_ENS):
        b = torch.tensor(rng.integers(0, len(c), len(c)))
        members.append(train(c[b], x[b], 1000 * seed + m + 1))
    cg, x0g = grid_inputs()
    G_ = len(C_GRID)
    ens = torch.stack([sample(mb, cg, x0g) for mb in members])                     # (M, G * N_X0)
    U_ref = ens.var(0).view(G_, N_X0).mean(1).numpy()
    x1 = sample(net, cg, x0g)
    U_spread = x1.view(G_, N_X0).var(1).numpy()

    # Tweedie-trace score: mean along the trajectory of the model's Var(x1 | x_t) = (1 - t)^2 / t (1 + (1 - t) dv/dx)
    xx, tw_tr = x0g.clone(), torch.zeros_like(x0g)
    for j in range(N_EULER):
        t = torch.full_like(xx, max(j, 0.5) / N_EULER)
        xr = xx.clone().requires_grad_(True)
        v = net(xr, t, cg)
        dvdx, = torch.autograd.grad(v.sum(), xr)
        tw_tr += ((1 - t) ** 2 / t * (1 + (1 - t) * dvdx)).clamp_min(0).detach() / N_EULER
        xx = (xx + v.detach() / N_EULER)
    U_twtrace = tw_tr.view(G_, N_X0).mean(1).numpy()

    w_star = torch.cat([net.head.weight[0], net.head.bias]).detach().double()
    _, d0 = ggn(net, c, x, sigma2=1.0, seed=seed)
    out = {"seed": seed, "ggn_diag": d0}
    Js, _ = jac_sampler(net, cg, x0g, N_EULER)
    J = Js.sum(0).double()                                                          # coherent Jacobian
    U = {"ensemble_ref": U_ref, "sample_spread": U_spread, "tweedie_trace": U_twtrace}
    for name, s2 in (("laplace_hom", d0["mean_resid2"]), ("laplace_tw", None)):
        G, _ = ggn(net, c, x, sigma2=s2, seed=seed)
        lam = evidence_lambda(G, w_star)
        Sig = torch.linalg.inv(G + lam * torch.eye(129, dtype=torch.float64))
        U[name] = ((J @ Sig) * J).sum(1).view(G_, N_X0).mean(1).numpy()
        out[f"{name}_lambda"] = lam
        if name == "laplace_tw":   # coherent vs incoherent as the number of Euler steps grows (same posterior)
            ratio = {}
            for ns in (10, 20, 40, 80):
                Jn, _ = jac_sampler(net, cg, x0g, ns)
                Jn = Jn.double()
                coh = ((Jn.sum(0) @ Sig) * Jn.sum(0)).sum(1).mean()
                inc = sum(((Jk @ Sig) * Jk).sum(1) for Jk in Jn).mean()
                ratio[ns] = {"coherent": float(coh), "incoherent": float(inc), "inc_over_coh": float(inc / coh)}
            out["steps_sweep"] = ratio
    reg = region(C_GRID)
    epi = np.isin(reg, ["gap", "OOD"])
    data = ~epi
    alea = np.isin(reg, ["B", "H"])
    out["metrics"] = {}
    for name, u in U.items():
        out["metrics"][name] = {
            "spearman_vs_ensemble": float(spearmanr(u, U_ref)[0]) if name != "ensemble_ref" else 1.0,
            "auroc_epi_vs_data": auroc(u, epi, data),
            "auroc_epi_vs_aleatoric": auroc(u, epi, alea),
            "region_mean": {r: float(u[reg == r].mean()) for r in ("U", "gap", "B", "H", "OOD")}}
    out["U_curves"] = {k: v.tolist() for k, v in U.items()}
    out["sec"] = time.time() - t0
    print(f"seed {seed} done in {out['sec']:.0f} s", flush=True)
    return out


def main():
    runs = [run(s) for s in SEEDS]
    names = list(runs[0]["metrics"])
    summ = {}
    for n in names:
        summ[n] = {k: [float(np.mean([r["metrics"][n][k] for r in runs])), float(np.std([r["metrics"][n][k] for r in runs]))]
                   for k in ("spearman_vs_ensemble", "auroc_epi_vs_data", "auroc_epi_vs_aleatoric")}
    res = {"summary_mean_std": summ, "runs": runs, "c_grid": C_GRID.tolist(), "regions": region(C_GRID).tolist()}
    os.makedirs(f"{HERE}/results", exist_ok=True)
    with open(f"{HERE}/results/p3_toy_tweedie.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"{'method':16s} {'Spearman':>14s} {'AUROC epi/data':>16s} {'AUROC epi/alea':>16s}")
    for n in names:
        s = summ[n]
        print(f"{n:16s} " + " ".join(f"{s[k][0]:8.3f}+-{s[k][1]:.3f}" for k in
                                     ("spearman_vs_ensemble", "auroc_epi_vs_data", "auroc_epi_vs_aleatoric")))
    for r in runs:
        print("seed", r["seed"], "lambda hom/tw", r["laplace_hom_lambda"], r["laplace_tw_lambda"], "ggn", r["ggn_diag"])
        print("  region means:", {n: {k: round(v, 4) for k, v in r["metrics"][n]["region_mean"].items()} for n in names})
        print("  steps sweep inc/coh:", {k: round(v["inc_over_coh"], 4) for k, v in r["steps_sweep"].items()})


if __name__ == "__main__":
    main()
