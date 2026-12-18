"""Thermalized readout on a text encoder: RoBERTa-large fine-tuned on MNLI (FacebookAI/roberta-large-mnli; 24 post-LN
layers, classifier dense -> tanh -> out_proj on the <s> token). The word tokens are the environment: they run once and their
keys / values are cached; S copies of the <s> token re-run the layers with the kernels of rsde2.py (particles() reused).
Label order of the model: 0 contradiction, 1 neutral, 2 entailment (GLUE / SNLI / ANLI labels are mapped by 2 - y).
Sets: calB / test = two random halves of MNLI-matched dev; shift: MNLI-mismatched dev, SNLI test, ANLI test (R1-R3),
HANS validation (binary: entailment vs not; p(not) = p(neutral) + p(contradiction), after temperature scaling of the
3-way predictive).
  fit:    python rsde_nlp.py fit             <s> state after every layer (+ head input z) on 100k MNLI training pairs
  check:  python rsde_nlp.py check           particle code reproduces the HF forward (S = 1, no kernel)
  run:    python rsde_nlp.py run TAG cfg ... [--S 32] [--n N] [--bs 64]
Baselines: base (+TS), mcd:p:S (MC dropout, all dropouts of the model), lla (KFAC on out_proj, prior precision on calB)."""
import argparse, os, sys, time, types
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.optimize import minimize_scalar
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import rsde2
from rsde2 import Readout, dev, amp, ece, aurc, ood

NAME = "FacebookAI/roberta-large-mnli"; DATA = "/ephemeral/trinhpn_uq/nlp_data/nli"; MAXLEN = 256; N_FIT = 100_000; N_MNLI = 392_702
SETS = ["calB", "test", "mm", "snli", "anli", "hans"]; SHIFT = ["mm", "snli", "anli", "hans"]


def load_set(st):
    """premises, hypotheses, labels in the model's order (HANS: 0 entailment, 1 not entailment)"""
    f = {"calB": "mnli_m", "test": "mnli_m", "mm": "mnli_mm", "snli": "snli_test", "anli": "anli_test", "hans": "hans_val", "train": "mnli_train"}[st]
    d = pd.read_parquet(f"{DATA}/{f}.parquet")
    if st in ("calB", "test"): d = d.sample(frac=1.0, random_state=0); h = len(d) // 2; d = d.iloc[:h] if st == "calB" else d.iloc[h:]
    if st == "train": d = d.sample(N_FIT, random_state=0)
    y = d["label"].to_numpy().astype(np.int64); y = y if st == "hans" else 2 - y
    return list(d["premise"]), list(d["hypothesis"]), y


class TextReadout(Readout):
    def __init__(s, bs=64):
        s.tok = AutoTokenizer.from_pretrained(NAME, token=False)
        s.model = AutoModelForSequenceClassification.from_pretrained(NAME, token=False).to(dev).eval()
        s.layers = s.model.roberta.encoder.layer; s.K = len(s.layers); s.D = s.model.config.hidden_size; s.H = s.model.config.num_attention_heads
        s.name, s.bs, s.npt = "roberta_large_mnli", bs, 1; s.vit = types.SimpleNamespace(head=s.model.classifier.out_proj)

    def feat(s, c): return torch.tanh(s.model.classifier.dense(c))
    def head(s, c): return s.model.classifier.out_proj(s.feat(c)).float()
    def batch(s, P, Hy): return {k: v.to(dev) for k, v in s.tok(P, Hy, truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").items()}

    @torch.no_grad()
    def env(s, enc):
        """plain pass: cached keys / values of the word tokens (+ padding mask), first <s> state, <s> after every layer
        (B, K, D), head input z, logits"""
        with amp():
            hs = s.model.roberta(**enc, output_hidden_states=True).hidden_states; mask = enc["attention_mask"][:, 1:].bool(); KV = []
            for l, lay in enumerate(s.layers):
                a = lay.attention.self; h = hs[l][:, 1:]; B, L = h.shape[:2]; KV.append((a.key(h).view(B, L, s.H, -1), a.value(h).view(B, L, s.H, -1), mask))
            st = torch.stack([hs[l + 1][:, 0].float() for l in range(s.K)], 1); z = s.feat(hs[s.K][:, 0]).float()
            return KV, hs[0][:, 0].float(), st, z, s.model.classifier.out_proj(z).float()

    def block(s, k, c, KV):
        """layer k for the <s> particles c (B, S, D): attention over itself and the cached word tokens, post-LN residuals"""
        lay = s.layers[k]; a = lay.attention.self; Kc, Vc, mask = KV[k]; B, S_ = c.shape[:2]; dh = s.D // s.H; sc = dh ** -0.5
        q, kc, vc = (f(c).view(B, S_, s.H, dh) for f in (a.query, a.key, a.value))
        lo = (torch.einsum("bshd,bnhd->bhsn", q, Kc) * sc).float().masked_fill(~mask[:, None, None, :], float("-inf"))
        p = torch.cat([((q * kc).sum(-1).transpose(1, 2)[..., None] * sc).float(), lo], -1).softmax(-1).to(Vc.dtype)
        o = (torch.einsum("bhsn,bnhd->bshd", p[..., 1:], Vc) + p[..., :1].transpose(1, 2) * vc).flatten(-2)
        h = lay.attention.output(o, c); return lay.output(lay.intermediate(h), h).float()

    def stats_path(s): return f"{rsde2.OUT}/stats/{s.name}.pt"

    def load_stats(s, floor=1e-3):
        st = s.load_laws(floor); s.zbank = F.normalize(st["z"].float(), dim=-1).half().to(dev)
        s.Mmean, s.Msd = torch.zeros(s.K, device=dev), torch.ones(s.K, device=dev)     # radial statistics: only the aou kernel uses them

    @torch.no_grad()
    def mcd(s, enc, p, S):
        drops = [m for m in s.model.modules() if isinstance(m, torch.nn.Dropout)]; old = [m.p for m in drops]; out = 0
        for m in drops: m.p = p
        s.model.train()
        with amp():
            for _ in range(S): out = out + s.model(**enc).logits.float().softmax(-1) / S
        s.model.eval()
        for m, o in zip(drops, old): m.p = o
        return out


def sorted_batches(R, data, bs):
    P, Hy, y = data; order = np.argsort([len(p) + len(h) for p, h in zip(P, Hy)], kind="stable")
    for i in range(0, len(order), bs): ix = order[i:i + bs]; yield ix, R.batch([P[j] for j in ix], [Hy[j] for j in ix])


@torch.no_grad()
def fit(bs=64):
    R = TextReadout(bs); data = load_set("train"); y_all = data[2]; K1 = R.K + 1; t0 = time.time(); n = 0; correct = 0
    sums = torch.zeros(K1, 3, R.D, dtype=torch.float64, device=dev); scat = torch.zeros(K1, R.D, R.D, dtype=torch.float64, device=dev)
    pp = torch.zeros(3, 3, dtype=torch.float64, device=dev); psum = torch.zeros(3, dtype=torch.float64, device=dev); Z, Y = [], []
    for ix, enc in sorted_batches(R, data, bs):
        _, _, st, z, lg = R.env(enc); yb = torch.as_tensor(y_all[ix], device=dev); allc = torch.cat([st, z[:, None]], 1).double()
        for k in range(K1): sums[k].index_add_(0, yb, allc[:, k]); scat[k] += allc[:, k].T @ allc[:, k]
        p = lg.double().softmax(-1); pp += p.T @ p; psum += p.sum(0); Z.append(z.half().cpu()); Y.append(y_all[ix]); n += len(ix); correct += int((lg.argmax(-1) == yb).sum())
        if n % 10000 < bs: print(f"  {n} pairs {time.time()-t0:.0f}s, train acc so far {100*correct/n:.2f}", flush=True)
    os.makedirs(f"{rsde2.OUT}/stats", exist_ok=True)
    torch.save({"N": n, "n": torch.from_numpy(np.bincount(y_all, minlength=3)), "sums": sums.cpu(), "scat": scat.cpu(), "pp": pp.cpu(), "psum": psum.cpu(),
                "z": torch.cat(Z), "y": torch.from_numpy(np.concatenate(Y))}, R.stats_path()); print("saved", R.stats_path(), f"train acc {100*correct/n:.2f}", flush=True)


@torch.no_grad()
def check():
    """S = 1 particle without kernels must reproduce the plain <s> states and logits"""
    R = TextReadout(16); P, Hy, y = load_set("test"); enc = R.batch(P[:16], Hy[:16]); KV, c0, st, z, lg = R.env(enc)
    hf = R.model(**enc).logits.float(); c = c0[:, None]
    with amp():
        for k in range(R.K): c = R.block(k, c, KV); err = (c[:, 0] - st[:, k]).abs().max().item() / st[:, k].abs().max().item()
        lp = R.head(c[:, 0])
    print(f"relative error of the last <s> state {err:.2e}; logits: particle vs env {float((lp - lg).abs().max()):.3e}, env vs HF fp32 {float((lg - hf).abs().max()):.3e}; "
          f"argmax agreement {float((lp.argmax(-1) == hf.argmax(-1)).float().mean()):.2f}")


@torch.no_grad()
def run(a):
    torch.cuda.set_per_process_memory_fraction(a.mem); rsde2.N_TRAIN = N_MNLI; R = TextReadout(a.bs); R.load_stats(); gen = torch.Generator(dev).manual_seed(a.seed)
    cfgs = ["base"] + a.cfg; data = {}
    for st in SETS:
        P, Hy, y = load_set(st); ix = np.arange(len(y)); ix = ix[:: max(1, len(ix) // a.n)] if a.n else ix; data[st] = ([P[i] for i in ix], [Hy[i] for i in ix], y[ix])
    if "lla" in cfgs:
        Z, LG, Yc = [], [], []
        for ix, enc in sorted_batches(R, data["calB"], a.bs): _, _, _, z, lg = R.env(enc); Z.append(z); LG.append(lg); Yc.append(data["calB"][2][ix])
        Z, LG, Yc = torch.cat(Z), torch.cat(LG), torch.from_numpy(np.concatenate(Yc)).to(dev); best = None
        for lam in 10.0 ** np.arange(-2, 9):
            R.lla_setup(lam); g = torch.Generator(dev).manual_seed(0); nll = float(F.nll_loss(R.lla_pred(Z, LG, 32, g).clamp_min(1e-12).log(), Yc)); best = min(best or (nll, lam), (nll, lam))
        R.lla_setup(best[1]); print(f"lla prior precision {best[1]:.0e} (calB NLL {best[0]:.4f})", flush=True)
    T, rec, ys = {}, {c: {} for c in cfgs}, {}
    for st in SETS:
        acc = {c: [] for c in cfgs}; IX = []; t0 = time.time()
        for ix, enc in sorted_batches(R, data[st], a.bs):
            KV, c0, sts, z, lg = R.env(enc); IX.append(ix)
            for c in cfgs:
                q, cols = None, {}
                if c == "base":
                    p = lg.softmax(-1); um = torch.stack([R.mix(k, (sts[:, k] if k < R.K else z))[2] for k in range(R.K + 1)], 1)
                    ct, lgm, _ = R.mix(R.K, z); mz = (ct ** 2).sum(-1) - 2 * lgm.max(-1).values
                    knn = -(F.normalize(z, dim=-1).half() @ R.zbank.T).float().topk(50, -1).values[:, -1]
                    cols = dict(energy=-lg.logsumexp(-1), maxlogit=-lg.max(-1).values, maha=mz, umsum=um[:, :R.K].sum(1), knn=knn, **{f"um{k}": um[:, k] for k in range(R.K + 1)})
                elif c.startswith("mcd"): _, pr, S = c.split(":"); p = R.mcd(enc, float(pr), int(S))
                elif c == "lla": p = R.lla_pred(z, lg, a.S, gen)
                else: q, hg, hm, wg, wm = R.particles(KV, c0, c, a.S, gen); p = q.mean(1); cols = dict(heat_g=hg, heat_m=hm, work_g=wg, work_m=wm)
                lp = p.clamp_min(1e-12).log(); e = -(p * lp).sum(-1)
                cols.update(lp=lp, ent=e, mi=e - (-(q * q.clamp_min(1e-12).log()).sum(-1)).mean(1) if q is not None else 0 * e)
                acc[c].append({k: v.float().cpu() for k, v in cols.items()})
        ix = np.concatenate(IX); y = torch.from_numpy(data[st][2][ix]); ys[st] = y.numpy()          # every config shares this order
        for c in cfgs:
            v = {k: torch.cat([d[k] for d in acc[c]]) for k in acc[c][0]}; lp = v.pop("lp").double()
            if st == "calB": T[c] = float(np.exp(minimize_scalar(lambda t: float(F.cross_entropy(lp / np.exp(t), y)), bounds=(-2, 2), method="bounded").x))
            lt = (lp / T[c]).log_softmax(-1)
            if st == "hans": lp, lt = (torch.stack([l[:, 2], torch.logsumexp(l[:, :2], -1)], 1) for l in (lp, lt))    # entailment vs not
            g = lambda l: l.gather(1, y[:, None])[:, 0]
            v.update(pred=lp.argmax(1), nll=-g(lp), conf=lp.max(1).values.exp(), nll_ts=-g(lt), conf_ts=lt.max(1).values.exp(), pred_ts=lt.argmax(1), ent_ts=-(lt.exp() * lt).sum(-1))
            rec[c][st] = {k: t.numpy().astype(np.float32) for k, t in v.items()}
            r = (rec[c][st]["pred_ts"] == ys[st]).astype(float)
            print(f"{st:5s} {c:18s} T {T[c]:.2f} | acc {100*r.mean():.2f} NLL {v['nll'].mean():.4f} | +TS NLL {v['nll_ts'].mean():.4f} ECE {ece(rec[c][st]['conf_ts'], r):.2f} AURC {aurc(rec[c][st]['conf_ts'], r):.1f}", flush=True)
        if st in SHIFT and st != "calB":
            for c in cfgs:
                vi, vo = rec[c]["test"], rec[c][st]; keys = ["msp"] + [k for k in ("energy", "maha", "umsum", "knn", "work_m", "heat_m") if k in vo and np.ptp(vo[k]) > 0]
                sc = lambda v, k: -v["conf"] if k == "msp" else v[k]
                if c == "base" or "work_m" in vo: print(f"   shift detection test vs {st} [{c}]: " + "  ".join(f"{k} {ood(sc(vi, k), sc(vo, k))[0]:.1f}" for k in keys), flush=True)
        print(f"-- {st} {len(ix)} pairs {time.time()-t0:.0f}s", flush=True)
    os.makedirs(f"{rsde2.OUT}/res", exist_ok=True)
    np.savez(f"{rsde2.OUT}/res/{a.tag}.npz", cfgs=cfgs, T=[T[c] for c in cfgs], **{f"{c}|{st}|{k}": v for c in cfgs for st in rec[c] for k, v in rec[c][st].items()}, **{f"y|{st}": v for st, v in ys.items()}); print("DONE", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "fit": fit(); sys.exit()
    if sys.argv[1] == "check": check(); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("tag"); ap.add_argument("cfg", nargs="*"); ap.add_argument("--S", type=int, default=32); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--n", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mem", type=float, default=0.10)
    run(ap.parse_args())
