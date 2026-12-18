"""Perturbation geometry of the readout (2026-12-17): does compiling change how noise on the class token travels to the logits?

Clean flow matching fixes a field on the trajectories only. For the readout the patch keys / values of an image are held fixed and the
data show one class token per image and depth, so the Jacobian of the field with respect to the class token is not identified by the
clean loss. Two experiments, no training:

  gain   for every compiled model and the teacher, the SAME perturbation eps = eta Sigma_k^1/2 xi (Sigma_k = teacher law) is added to the
         clean class token after block k = 1..11 and carried to the logits with the model's own patches:
           G_k = rms |d logits| / eta (centred logits), spread part, mutual information of the perturbed predictions, entropy change,
         on ID and shifted images; and how well the mutual information finds errors beyond the softmax confidence.
  scan   same clean trajectory, other geometry: after every block 1..11   c <- h + rho (c - h) - b (h - mu) + s Sigma^1/2 xi   with h the clean
         token. rho scales the response to a perturbation, b is the pull of the clean path to the training mean, s the noise.
         OU is rho = sqrt(1 - s^2), b = 1 - rho. b = 0 keeps the deterministic path exactly (a correction that vanishes on the path).
  python perturb.py gain OUT MODEL=LABEL ... [--n 1000]        MODEL: a timm name or cf:<tag>:12 (compile_eval.py)
  python perturb.py scan OUT MODEL [--n 2500]
"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, torch.nn.functional as F  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import rsde2, compile_eval  # noqa: E402
from rsde2 import amp, dev  # noqa: E402
from exact_flow import Fast  # noqa: E402

TEACHER = compile_eval.TEACHER; SETS = ["test", "v2", "sketch", "r", "a", "c"]; SHIFT = SETS[1:]; OUTD = "/ephemeral/trinhpn_uq/rsde/res"


def load(st, n):
    arr = np.load(f"{rsde2.U8}/{st}.npy", mmap_mode="r"); mt = dict(np.load(f"{rsde2.U8}/{st}_meta.npz")); ix = np.arange(len(arr)); ix = ix[:: max(1, len(ix) // n)][:n]
    return arr, ix, mt["y"][ix], (torch.from_numpy(mt["cmap"]).to(dev) if "cmap" in mt else None)


def H(p): return -(p * p.clamp_min(1e-12).log()).sum(-1)


@torch.no_grad()
def gain(a):
    T = Fast(TEACHER, a.bs); T.load_laws(); L = [g[1] for g in T.G]; del T; torch.cuda.empty_cache(); out = {}
    for it in a.models:
        spec, _, lab = it.partition("="); R = compile_eval.make(spec, a.bs); ok = {}
        for st in SETS:
            arr, ix, y, cm = load(st, a.n); rec = {}
            for i in range(0, len(ix), a.bs):
                x = R.imgs(np.asarray(arr[ix[i:i + a.bs]])); KV, c0, sts, z, lg = R.env(x); sel = (lambda l: l[..., cm]) if cm is not None else (lambda l: l); l0 = sel(lg); l0c = l0 - l0.mean(-1, keepdim=True); p0 = l0.softmax(-1)
                o = dict(conf=p0.max(-1).values, pred=p0.argmax(-1).float(), ent=H(p0))
                for eta in (0.1, 0.6):
                    G, S_, MI, dH, KLs = [], [], [], [], []
                    for k in range(R.K - 1):
                        gen = torch.Generator(dev).manual_seed(1000003 * SETS.index(st) + 1009 * i + k)    # the same xi for every model
                        c = sts[:, k][:, None] + eta * torch.randn(len(x), a.S, R.D, device=dev, generator=gen) @ L[k].T
                        with amp():
                            for j in range(k + 1, R.K): c = R.block(j, c, KV)
                            l = sel(R.vit.head(R.feat(c)).float())
                        lc = l - l.mean(-1, keepdim=True); d = lc - l0c[:, None]; p = l.softmax(-1); pm = p.mean(1)
                        G.append((d ** 2).sum(-1).mean(1).sqrt() / eta); S_.append(((d - d.mean(1, keepdim=True)) ** 2).sum(-1).sum(1).div(a.S - 1).sqrt() / eta)
                        MI.append(H(pm) - H(p).mean(1)); dH.append(H(pm) - H(p0))
                    for nm, v in (("G", G), ("S", S_), ("MI", MI), ("dH", dH)): o[f"{nm}{eta}"] = torch.stack(v, 1)
                for k_, v in o.items(): rec.setdefault(k_, []).append(v.float().cpu())
            rec = {k_: torch.cat(v).numpy() for k_, v in rec.items()}; rec["err"] = (rec["pred"] != y).astype(float); ok[st] = rec
            for k_, v in rec.items(): out[f"{lab or spec}|{st}|{k_}"] = v
        del R; torch.cuda.empty_cache(); print(f"done {lab or spec}", flush=True)
    np.savez(f"{OUTD}/{a.out}.npz", labels=[m.partition("=")[2] or m.partition("=")[0] for m in a.models], **out); show(a.out)


def within(score, conf, err, nb=10):
    """AUROC of the score for errors inside confidence deciles (weighted mean): information beyond the softmax confidence"""
    q = np.argsort(np.argsort(conf)) * nb // len(conf); w, v = [], []
    for b in range(nb):
        m = q == b; e = err[m]
        if 2 <= e.sum() <= len(e) - 2: w.append(m.sum()); v.append(roc_auc_score(e, score[m]))
    return np.average(v, weights=w) if v else np.nan


def show(tag):
    z = np.load(f"{OUTD}/{tag}.npz"); labs = [str(x) for x in z["labels"]]; g = lambda l, s, k: z[f"{l}|{s}|{k}"]
    sh = lambda l, k, f: np.mean([f(l, s, k) for s in SHIFT]); med = lambda l, s, k: np.median(g(l, s, k), 0)
    print("\nA) gain G = rms change of the centred logits per unit of whitened noise, eta = 0.1 (median image), by depth of the perturbation")
    print(f"{'':30s} {'':6s} " + " ".join(f"b{k+1:<5d}" for k in range(11)) + "  mean   ratio to the first model")
    for dom in ("ID", "shift"):
        ref = None
        for l in labs:
            v = med(l, "test", "G0.1") if dom == "ID" else np.mean([med(l, s, "G0.1") for s in SHIFT], 0); ref = v if ref is None else ref
            print(f"{l:30s} {dom:6s} " + " ".join(f"{q:6.2f}" for q in v) + f" {v.mean():6.2f}   {np.mean(v / ref):.2f}")
    print("\nB) at the size of the thermostat noise (eta = 0.6), mean over depths: mutual information and entropy change of the perturbed prediction; error detection")
    print(f"{'':30s}  MI test  shift | dH test  shift | error AUROC 1-conf: test shift | MI: test shift | MI inside confidence deciles: test shift")
    for l in labs:
        mi = lambda s: g(l, s, "MI0.6").mean(1); au = lambda sc, s: 100 * roc_auc_score(g(l, s, "err"), sc); w = lambda s: 100 * within(mi(s), g(l, s, "conf"), g(l, s, "err"))
        print(f"{l:30s} {mi('test').mean():8.4f} {np.mean([mi(s).mean() for s in SHIFT]):6.4f} | {g(l,'test','dH0.6').mean():7.4f} {np.mean([g(l,s,'dH0.6').mean() for s in SHIFT]):6.4f} | "
              f"{au(1 - g(l,'test','conf'), 'test'):26.1f} {np.mean([au(1 - g(l,s,'conf'), s) for s in SHIFT]):5.1f} | {au(mi('test'), 'test'):8.1f} {np.mean([au(mi(s), s) for s in SHIFT]):5.1f} | {w('test'):36.1f} {np.mean([w(s) for s in SHIFT]):5.1f}")
    if len(labs) > 1:
        print("\nC) same noise, same image: correlation over images of log G(model) with log G(first model), mean over depths (ID, shift)")
        for l in labs[1:]: print(f"{l:30s} " + " ".join(f"{np.mean([np.corrcoef(np.log(g(l, s, 'G0.1')[:, k]), np.log(g(labs[0], s, 'G0.1')[:, k]))[0, 1] for k in range(11) for s in q]):.3f}" for q in (["test"], SHIFT)))


@torch.no_grad()
def scan(a):
    R = compile_eval.make(a.models[0], a.bs); R.load_laws(); grid = []
    for s in (0.3, 0.4, 0.5, 0.6, 0.7): r = np.sqrt(1 - s * s); grid.append(("OU", s, r, 1 - r))
    for s in (0.0, 0.3, 0.5, 0.7, 0.9):
        for r in (0.6, 0.8, 0.9, 1.0, 1.1):
            for b in (0.0, 0.05, 0.1, 0.2, 0.3):
                if s == 0 and b == 0 and r != 1.0: continue          # no source of deviation: the plain path
                grid.append(("gen", s, r, b))
    C = len(grid); vs, vr, vb = (torch.tensor([g[i] for g in grid], device=dev, dtype=torch.float32).view(1, C, 1, 1) for i in (1, 2, 3)); S = a.S; lp, ys = {}, {}
    for st in ["calB"] + SETS:
        arr, ix, y, cm = load(st, a.n); acc = []
        for i in range(0, len(ix), a.bs):
            x = R.imgs(np.asarray(arr[ix[i:i + a.bs]])); B = len(x); KV, c0, sts, z, lg = R.env(x); gen = torch.Generator(dev).manual_seed(7 * i + 1)
            c = c0[:, None, None].expand(B, C, S, -1).float()
            with amp():
                for k in range(R.K):
                    c = R.block(k, c.reshape(B, C * S, -1), KV).view(B, C, S, -1)
                    if k < R.K - 1:
                        mu, L, _ = R.G[k]; h = sts[:, k][:, None, None]; e = (torch.randn(B, 1, S, R.D, device=dev, generator=gen) @ L.T).float(); c = h + vr * (c - h) - vb * (h - mu) + vs * e
                l = torch.cat([R.vit.head(R.feat(c[:, j:j + 8])).float().softmax(-1).mean(2) for j in range(0, C, 8)], 1)
            p = torch.cat([lg.softmax(-1)[:, None], l], 1)
            if cm is not None: p = p[..., cm]; p = p / p.sum(-1, keepdim=True)
            acc.append(p.clamp_min(1e-12).log().half().cpu())
        P = torch.cat(acc); ys[st] = y
        if st == "calB":
            Pd, yt = P.float().to(dev), torch.from_numpy(y).long().to(dev)
            Ts = [float(np.exp(minimize_scalar(lambda t: float(F.cross_entropy(Pd[:, j] / np.exp(t), yt)), bounds=(-2, 2), method="bounded").x)) for j in range(C + 1)]; del Pd
        yt = torch.from_numpy(y).long().to(dev); res = []
        for j in range(C + 1):
            q = P[:, j].float().to(dev); l_ = (q / Ts[j]).log_softmax(-1); res.append((F.nll_loss(l_, yt, reduction="none").cpu().numpy(), (q.argmax(-1) == yt).float().cpu().numpy()))
        lp[st] = (np.stack([r[0] for r in res], 1), np.stack([r[1] for r in res], 1)); print(f"-- {st} {len(ix)}", flush=True)
    np.savez(f"{OUTD}/{a.out}.npz", grid=np.array([("plain", 0, 1, 0)] + grid, dtype=object).astype(str), **{f"{st}|nll": lp[st][0] for st in lp}, **{f"{st}|ok": lp[st][1] for st in lp}); show_scan(a.out)


def show_scan(tag):
    z = np.load(f"{OUTD}/{tag}.npz"); g = [(q[0], float(q[1]), float(q[2]), float(q[3])) for q in z["grid"]]; cal = z["calB|nll"].mean(0); te, ta = z["test|nll"].mean(0), 100 * z["test|ok"].mean(0)
    sh, sa = np.mean([z[f"{s}|nll"].mean(0) for s in SHIFT], 0), 100 * np.mean([z[f"{s}|ok"].mean(0) for s in SHIFT], 0); rng = np.random.default_rng(0)
    def ci(i, j, sets): return np.percentile(sum(np.array([(lambda v: v[rng.integers(0, len(v), len(v))].mean())(z[f"{s}|nll"][:, i] - z[f"{s}|nll"][:, j]) for _ in range(1000)]) for s in sets) / len(sets), [2.5, 97.5])
    fam = {"plain": [0], "OU (rho = sqrt(1-s^2), b = 1-rho)": [i for i, q in enumerate(g) if q[0] == "OU"], "b = 0: deterministic path kept": [i for i, q in enumerate(g) if q[0] == "gen" and q[3] == 0],
           "b > 0, s = 0: friction only": [i for i, q in enumerate(g) if q[0] == "gen" and q[1] == 0 and q[3] > 0], "any rho, b, s": [i for i, q in enumerate(g) if q[0] != "plain"]}
    print(f"\n{'family, member with the lowest calB NLL':42s} {'s':>4s} {'rho':>5s} {'b':>5s} |   calB |  test acc / NLL | shift acc / NLL | 95% CI of shift NLL minus the best OU")
    ou = min(fam["OU (rho = sqrt(1-s^2), b = 1-rho)"], key=lambda i: cal[i])
    for nm, ids in fam.items():
        i = min(ids, key=lambda i: cal[i]); lo, hi = ci(i, ou, SHIFT); print(f"{nm:42s} {g[i][1]:4.1f} {g[i][2]:5.2f} {g[i][3]:5.2f} | {cal[i]:.4f} | {ta[i]:6.2f} / {te[i]:.4f} | {sa[i]:6.2f} / {sh[i]:.4f} | [{lo:+.4f}, {hi:+.4f}]")
    print("\nupper bound (picked on the shift sets themselves, not a fair selection): lowest shift NLL in each family")
    for nm, ids in fam.items(): i = min(ids, key=lambda i: sh[i]); print(f"{nm:42s} {g[i][1]:4.1f} {g[i][2]:5.2f} {g[i][3]:5.2f} | {cal[i]:.4f} | {ta[i]:6.2f} / {te[i]:.4f} | {sa[i]:6.2f} / {sh[i]:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("out"); ap.add_argument("models", nargs="*"); ap.add_argument("--n", type=int, default=1000); ap.add_argument("--S", type=int, default=8); ap.add_argument("--bs", type=int, default=50); ap.add_argument("--mem", type=float, default=0.045)
    a = ap.parse_args()
    if a.cmd.startswith("show"): (show if a.cmd == "show" else show_scan)(a.out); sys.exit()
    torch.cuda.set_per_process_memory_fraction(a.mem); (gain if a.cmd == "gain" else scan)(a)
