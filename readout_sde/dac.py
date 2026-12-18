"""Density-aware calibration baseline (DAC; Tomani, Buettner, Cremers, ICML 2023), adapted to our statistics: the logits
are divided by an input-dependent temperature T(x) = softplus(w . f(x) + b) + 0.01, where f(x) = standardised log
Mahalanobis distances of the class token after every block and of z, plus log KNN distance on z (DAC uses KNN densities of
several layers). w, b fitted on calB by NLL (L-BFGS, L2 1e-3). Applied to the plain logits (DAC) and to the thermalized
readout's log predictive (OU + DAC), against temperature scaling of each.
Usage: python dac.py MODEL TAG s_star [--n 5000] [--S 32]"""
import argparse, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from rsde2 import Readout, U8, OUT, dev, ece, aurc


def feats(R, sts, z):
    m = [2 * R.Ug(k, sts[:, k]) for k in range(R.K)] + [2 * R.Ug(R.K, z)]
    knn = 1 - (F.normalize(z, dim=-1).half() @ R.zbank.T).float().topk(50, -1).values[:, -1]
    return torch.stack([v.clamp_min(1e-6).log() for v in m] + [knn.clamp_min(1e-6).log()], 1)


def fit_T(lp, f, y, adaptive):
    """lp: (N, C) log-probabilities or logits; returns a function f -> T"""
    lp, f, y = lp.to(dev), f.to(dev), y.to(dev)
    w = torch.zeros(f.shape[1], device=dev, requires_grad=adaptive); b = torch.zeros((), device=dev, requires_grad=True)
    ps = [w, b] if adaptive else [b]; opt = torch.optim.LBFGS(ps, lr=0.5, max_iter=500, line_search_fn="strong_wolfe")
    Tf = lambda ff: F.softplus(ff @ w + b + 0.5413) + 0.01            # softplus(0.5413) + 0.01 = 1.0 at w = b = 0

    def closure():
        opt.zero_grad(); loss = F.cross_entropy(lp / Tf(f)[:, None], y) + (1e-3 * (w ** 2).sum() if adaptive else 0); loss.backward(); return loss
    opt.step(closure); return lambda ff: Tf(ff.to(dev)).detach()


@torch.no_grad()
def collect(R, a, s_star, gen):
    out = {}
    for st in ("calB", "test", "v2", "sketch", "r", "a", "c"):
        arr = np.load(f"{U8}/{st}.npy", mmap_mode="r"); mt = dict(np.load(f"{U8}/{st}_meta.npz")); ix = np.arange(len(arr)); ix = ix[:: max(1, len(ix) // a.n)]
        cm = torch.from_numpy(mt["cmap"]).to(dev) if "cmap" in mt else None; LG, LP, FF = [], [], []; t0 = time.time()
        for i in range(0, len(ix), a.bs):
            x = R.imgs(np.asarray(arr[ix[i:i + a.bs]])); KV, c0, sts, z, lg = R.env(x); f = feats(R, sts, z)
            p = R.particles(KV, c0, f"ou:{s_star}", a.S, gen)[0].mean(1)
            if cm is not None: lg = lg[:, cm]; p = p[:, cm] / p[:, cm].sum(-1, keepdim=True)
            LG.append(lg.cpu()); LP.append(p.clamp_min(1e-12).log().cpu()); FF.append(f.cpu())
        out[st] = (torch.cat(LG).double(), torch.cat(LP).double(), torch.cat(FF).double(), torch.from_numpy(mt["y"][ix]).long())
        print(f"-- {st} {len(ix)} images {time.time()-t0:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("tag"); ap.add_argument("s_star", type=float)
    ap.add_argument("--n", type=int, default=5000); ap.add_argument("--S", type=int, default=32); ap.add_argument("--bs", type=int, default=100); ap.add_argument("--mem", type=float, default=0.12)
    a = ap.parse_args(); torch.cuda.set_per_process_memory_fraction(a.mem); R = Readout(a.model, a.bs); R.load_stats(); gen = torch.Generator(dev).manual_seed(0)
    D = collect(R, a, a.s_star, gen); lgc, lpc, fc, yc = D["calB"]; mu, sd = fc.mean(0), fc.std(0).clamp_min(1e-6); nf = lambda f: ((f - mu) / sd).float()
    meth = {"TS": (0, False), "DAC": (0, True), f"OU{a.s_star}+TS": (1, False), f"OU{a.s_star}+DAC": (1, True)}; Tfun = {}
    for m, (src, ad) in meth.items(): Tfun[m] = fit_T((lgc if src == 0 else lpc).float(), nf(fc), yc, ad)
    res = {}
    for st, (lg, lp, f, y) in D.items():
        for m, (src, ad) in meth.items():
            T = Tfun[m](nf(f)).cpu().double(); lt = ((lg if src == 0 else lp) / T[:, None]).log_softmax(-1)
            r = (lt.argmax(1) == y).double().numpy(); conf = lt.max(1).values.exp().numpy(); nll = float(F.nll_loss(lt, y))
            res[(m, st)] = (100 * r.mean(), nll, ece(conf, r), aurc(conf, r))
    sets = ["test", "v2", "sketch", "r", "a", "c"]
    print(f"\n{a.tag}: acc / NLL / ECE / AURC (calB fit; shift = V2, Sketch, R, A, C; every set subsampled to <= {a.n})")
    for m in meth:
        print(f"{m:14s} " + " ".join(f"{st}: {res[(m, st)][0]:.2f}/{res[(m, st)][1]:.4f}/{res[(m, st)][2]:.2f}/{res[(m, st)][3]:.1f}" for st in sets))
    for m in meth:
        sh = np.mean([res[(m, st)][1] for st in sets[1:]]); print(f"{m:14s} test NLL {res[(m, 'test')][1]:.4f}  mean shift NLL {sh:.4f}  mean shift ECE {np.mean([res[(m, st)][2] for st in sets[1:]]):.2f}  mean shift AURC {np.mean([res[(m, st)][3] for st in sets[1:]]):.1f}")
    np.save(f"{OUT}/res/{a.tag}.npy", {f"{m}|{st}": v for (m, st), v in res.items()}, allow_pickle=True); print("DONE", flush=True)


if __name__ == "__main__":
    main()
