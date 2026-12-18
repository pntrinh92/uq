"""Proposition 2 on the real networks: predicted against measured log-loss gain of the noise average (2026-12-12).

For an image with label y, clean logits z, p = softmax(z) and noisy logits z + delta_s (s = 1..S, pairs +W / -W):
  measured   log mean_s p_y(z + delta_s) - log p_y(z)
  predicted  mean_s [ delta_s.(e_y - p) ]  +  1/2 mean_s [ (delta_s.(e_y - p))^2 - Var_p(delta_s) ]          (one-sample version of b, C in Proposition 2)
             drift term                        spread term: positive when the true label varies more along the noise than the model thinks
The mean over a labelled set estimates E_pi of the proposition. Data: test and shift subsets, uniform Gaussian noise at several rates p.
Usage: python gain_check.py [--ps 0.003 0.01 0.03 0.1] [--S 16] [--img 2000] name=ckpt[+ckpt] ...
"""
import argparse, json, sys
sys.path.insert(0, "/home/ai4life/trinhpn/uq/imagenet_ladder")
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import get_npy, readout, val_split
ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs="+"); ap.add_argument("--ps", type=float, nargs="+", default=[0.003, 0.01, 0.03, 0.1]); ap.add_argument("--S", type=int, default=16); ap.add_argument("--img", type=int, default=2000); ap.add_argument("--bs", type=int, default=200); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(0.07); dev, K, d = torch.device("cuda"), 12, 768; vit = cf.load_models(dev).eval(); sp = val_split(); test = np.sort(np.random.default_rng(0).choice(sp["test"], 10000, replace=False)); nsh = len(get_npy("shift_labels"))
sets = {"test": ("val", test[:: max(1, len(test) // a.img)]), "shift": ("shift", np.arange(nsh)[:: max(1, nsh // a.img)])}; OUT = "/data/trinhpn/uq_ckpt/imagenet/uqnew/gain_check.json"; R = {}


def load_field(spec):
    ns = [cf.load_net(c, dev).eval().requires_grad_(False) for c in spec.split("+")]; o = ns[0]; assert all(float(n.w["ada"].abs().max()) == 0 for n in ns)
    for g in ("w", "b"):
        for n, prm in getattr(o, g).items(): prm.data = sum(getattr(m, g)[n].data for m in ns) / len(ns)
    return o


@torch.no_grad()
def run(net, x, al, seed, sign):
    W, b = net.w, net.b; torch.manual_seed(seed); nz = (lambda h: h) if al == 0 else (lambda h: h * (1 + sign * al * torch.randn_like(h, dtype=torch.float32)).to(h.dtype))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(K):
            B, N, _ = x.shape; q, ky, v = F.linear(net.norm(x), W["qkv"][k], b["qkv"][k]).view(B, N, 3, net.heads, d // net.heads).permute(2, 0, 3, 1, 4)
            o = nz(F.linear(F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(B, N, d), W["proj"][k], b["proj"][k]))
            x = x + o + nz(F.linear(nz(F.gelu(F.linear(net.norm(x + o), W["fc1"][k], b["fc1"][k]))), W["fc2"][k], b["fc2"][k]))
        return readout(vit, x)[1].float()


for spec in a.nets:
    name, ck = spec.split("="); net = load_field(ck)
    for s, (src, ix) in sets.items():
        arr, yy = get_npy(f"{src}_x0"), np.asarray(get_npy(f"{src}_labels", mmap=False)[ix]).astype(np.int64)
        for p in a.ps:
            al = (p / (1 - p)) ** 0.5; T = {k: [] for k in ("meas", "drift", "spread", "over")}
            for i in range(0, len(ix), a.bs):
                x = torch.from_numpy(np.asarray(arr[ix[i:i + a.bs]], dtype=np.float32)).to(dev); y = torch.from_numpy(yy[i:i + a.bs]).to(dev); z = run(net, x, 0.0, 0, 1.0); z = z - z.logsumexp(-1, keepdim=True); P = z.exp(); j = torch.arange(len(y), device=dev); lm, dr, qa, va = [], 0, 0, 0
                for t in range(a.S):
                    zs = run(net, x, al, 9001 * (t // 2) + i, 1.0 if t % 2 == 0 else -1.0); de = zs - z; m = (P * de).sum(-1); g = de[j, y] - m; dr = dr + g / a.S; qa = qa + g ** 2 / a.S; va = va + ((P * de ** 2).sum(-1) - m ** 2) / a.S; lm.append(zs.log_softmax(-1)[j, y])
                T["meas"].append(torch.stack(lm).logsumexp(0) - np.log(a.S) - z[j, y]); T["drift"].append(dr); T["spread"].append(0.5 * (qa - va)); T["over"].append(P.max(-1).values - (P.argmax(-1) == y).float())
            T = {k: torch.cat(v).double().cpu().numpy() for k, v in T.items()}; pr = T["drift"] + T["spread"]; n = len(pr) ** 0.5
            R[f"{name} {s} p={p}"] = r = dict(measured=T["meas"].mean(), predicted=pr.mean(), drift=T["drift"].mean(), spread=T["spread"].mean(), se=T["meas"].std() / n, corr=float(np.corrcoef(T["meas"], pr)[0, 1]), overconf=T["over"].mean())
            print(f"{name:4s} {s:5s} p {p:<6} gain measured {r['measured']:+.5f} (se {r['se']:.5f})  predicted {r['predicted']:+.5f} = drift {r['drift']:+.5f} + spread {r['spread']:+.5f} | per-image corr {r['corr']:.2f} | conf - acc {100*r['overconf']:+.2f}", flush=True)
    del net; torch.cuda.empty_cache(); json.dump({k: {q: float(w) for q, w in v.items()} for k, v in R.items()}, open(OUT, "w"), indent=1)
print("GAIN_DONE")
