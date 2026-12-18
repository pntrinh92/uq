"""Theorems 1 and 3 on the real networks: Monte Carlo variance of a two-pass average (2026-12-12).

One pass of A and one of B, both noisy; the estimate is the mean of the two softmax vectors. Variance over the draws of W, summed over classes, mean over
images, for three couplings of the noise of A and B: independent, the same W, opposite W (the pair). Printed: variance relative to independent noise.
A = B is the pair inside one network (theory: O(eps^2) relative to independent noise); A = teacher, B = compiled field: 1 - rho; B = an independently trained ViT-B/16: 1.
Masks: dropout at the same rate, independent against disjoint dropped sets (theory: 1 - p/(1-p)).
Usage: python pair_variance.py [--ps 0.01 0.03 0.1] [--img 400] [--draws 8] name=ckpt[+ckpt] ...
"""
import argparse, json, os, sys
sys.path.insert(0, "/home/ai4life/trinhpn/uq/imagenet_ladder"); sys.path.insert(0, "/home/ai4life/trinhpn/uq/colaflow_pilots")
import timm, torch, torch.nn.functional as F
import compile_flow as cf, bench_eval as be
from inl_common import embed, readout
ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs="+"); ap.add_argument("--ps", type=float, nargs="+", default=[0.01, 0.03, 0.1]); ap.add_argument("--img", type=int, default=400); ap.add_argument("--draws", type=int, default=8); ap.add_argument("--bs", type=int, default=50); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(0.09); dev, K, d = torch.device("cuda"), 12, 768; vit = cf.load_models(dev).eval(); F_ = {}
for s in a.nets:
    n, c = s.split("="); ns = [cf.load_net(q, dev).eval().requires_grad_(False) for q in c.split("+")]; o = ns[0]
    for g in ("w", "b"):
        for k_, prm in getattr(o, g).items(): prm.data = sum(getattr(m, g)[k_].data for m in ns) / len(ns)
    F_[n] = (o, vit)
aug = timm.create_model("vit_base_patch16_224.augreg_in21k_ft_in1k", pretrained=True).to(dev).eval().requires_grad_(False); F_["indep"] = (cf.new_net(aug, dev).eval().requires_grad_(False), aug)
ds = be.get_set("calB")[0]; X = torch.stack([ds[i][0] for i in range(a.img)]); A = list(F_)[0]


@torch.no_grad()
def run(net, m, x, seed, sign, p, kind="g", shift=0):
    W, b = net.w, net.b; torch.manual_seed(seed); al = (p / (1 - p)) ** 0.5
    def nz(h):
        if kind == "g": return h * (1 + sign * al * torch.randn_like(h, dtype=torch.float32)).to(h.dtype)
        return h * (((torch.rand_like(h, dtype=torch.float32) + shift * p) % 1.0) >= p) / (1 - p)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = embed(m, x)
        for k in range(K):
            B, N, _ = x.shape; q, ky, v = F.linear(net.norm(x), W["qkv"][k], b["qkv"][k]).view(B, N, 3, net.heads, d // net.heads).permute(2, 0, 3, 1, 4)
            o = nz(F.linear(F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(B, N, d), W["proj"][k], b["proj"][k]))
            x = x + o + nz(F.linear(nz(F.gelu(F.linear(net.norm(x + o), W["fc1"][k], b["fc1"][k]))), W["fc2"][k], b["fc2"][k]))
        return readout(m, x)[1].float().softmax(-1)


var = lambda P: P.var(0, unbiased=True).sum(-1)   # (draws, B, C) -> per image
res = {}
for p in a.ps:
    S = {}
    for i in range(0, a.img, a.bs):
        x = X[i:i + a.bs].to(dev); P = {}
        for n, (net, m) in F_.items():
            for sg in (1.0, -1.0): P[n, sg] = torch.stack([run(net, m, x, 1000 * i + j, sg, p) for j in range(a.draws)])
            P[n, "ind"] = torch.stack([run(net, m, x, 1000 * i + j + 500, 1.0, p) for j in range(a.draws)])
        M = {q: torch.stack([run(*F_[A], x, 1000 * i + j, 1.0, p, "b", q) for j in range(a.draws)]) for q in (0, 1)}; M["ind"] = torch.stack([run(*F_[A], x, 1000 * i + j + 500, 1.0, p, "b", 0) for j in range(a.draws)])
        add = lambda k, v: S.setdefault(k, []).append(v.cpu())
        for n in F_:
            add((n, "ind"), var((P[A, 1.0] + P[n, "ind"]) / 2)); add((n, "same"), var((P[A, 1.0] + P[n, 1.0]) / 2)); add((n, "opp"), var((P[A, 1.0] + P[n, -1.0]) / 2))
        add(("masks", "ind"), var((M[0] + M["ind"]) / 2)); add(("masks", "opp"), var((M[0] + M[1]) / 2))
    v = {k: float(torch.cat(q).mean()) for k, q in S.items()}
    for n in [*F_, "masks"]:
        res[f"{A}-{n} p={p}"] = r = dict(ind=v[n, "ind"], opposite=v[n, "opp"] / v[n, "ind"], same=v.get((n, "same"), float("nan")) / v[n, "ind"])
        print(f"p {p:<5} {A}+{n:8s} variance, independent noise {r['ind']:.2e} | relative: opposite W {r['opposite']:.3f}  same W {r['same']:.3f}", flush=True)
json.dump(res, open("/data/trinhpn/uq_ckpt/imagenet/uqnew/pair_variance.json", "w"), indent=1); print("PAIRVAR_DONE")
