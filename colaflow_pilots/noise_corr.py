"""Do two fields respond alike to the same depth noise? (2026-12-12)

Odd part of the response to W: r(W) = (z(+W) - z(-W)) / 2, z = centred logits of one pass. rho = <r_A, r_B> / (|r_A| |r_B|) over images, draws
and classes, with the SAME W in both fields. A pair (A with +W, B with -W) cancels the share of the first-order noise that this rho measures.
Reference: an independently trained ViT-B/16 (timm augreg) has the same shapes but no common path.   Usage: python noise_corr.py name=ckpt ... [p]
"""
import os, sys; sys.path.insert(0, "/home/ai4life/trinhpn/uq/imagenet_ladder"); sys.path.insert(0, "/home/ai4life/trinhpn/uq/colaflow_pilots")
import numpy as np, timm, torch, torch.nn.functional as F
import compile_flow as cf, bench_eval as be
from inl_common import embed, readout
torch.cuda.set_per_process_memory_fraction(0.11); dev, K, d, N_IMG, BS, DRAWS = torch.device("cuda"), 12, 768, 500, 50, 2; p = float(os.environ.get("NP", "0.1")); al = (p / (1 - p)) ** 0.5
vit = cf.load_models(dev).eval(); F_ = {}
for s in sys.argv[1:]:
    n, c = s.split("="); ns = [cf.load_net(q, dev).eval().requires_grad_(False) for q in c.split("+")]; o = ns[0]
    for g in ("w", "b"):
        for k_, prm in getattr(o, g).items(): prm.data = sum(getattr(m, g)[k_].data for m in ns) / len(ns)
    F_[n] = (o, vit)
aug = timm.create_model("vit_base_patch16_224.augreg_in21k_ft_in1k", pretrained=True).to(dev).eval().requires_grad_(False); F_["indep"] = (cf.new_net(aug, dev).eval().requires_grad_(False), aug)
ds = be.get_set("calB")[0]; X = torch.stack([ds[i][0] for i in range(N_IMG)])


@torch.no_grad()
def run(net, m, x, seed, sign):
    W, b = net.w, net.b; torch.manual_seed(seed)
    nz = lambda h: h * (1 + sign * al * torch.randn_like(h, dtype=torch.float32)).to(h.dtype)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = embed(m, x)
        for k in range(K):
            B, N, _ = x.shape; q, ky, v = F.linear(net.norm(x), W["qkv"][k], b["qkv"][k]).view(B, N, 3, net.heads, d // net.heads).permute(2, 0, 3, 1, 4)
            o = nz(F.linear(F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(B, N, d), W["proj"][k], b["proj"][k]))
            x = x + o + nz(F.linear(nz(F.gelu(F.linear(net.norm(x + o), W["fc1"][k], b["fc1"][k]))), W["fc2"][k], b["fc2"][k]))
        z = readout(m, x)[1].float()
    return z - z.mean(-1, keepdim=True)


odd, even = {n: [] for n in F_}, {n: [] for n in F_}
for i in range(0, N_IMG, BS):
    x = X[i:i + BS].to(dev)
    for n, (net, m) in F_.items():
        for j in range(DRAWS): a, b_ = run(net, m, x, 77 * i + j, 1.0), run(net, m, x, 77 * i + j, -1.0); odd[n].append((a - b_).cpu() / 2); even[n].append((a + b_).cpu() / 2)
odd = {n: torch.cat(v) for n, v in odd.items()}; names = list(odd); print(f"noise p = {p}, {N_IMG} calB images, {DRAWS} draws\nrms odd response: " + "  ".join(f"{n} {float(odd[n].pow(2).mean().sqrt()):.3f}" for n in names))
print("rho of the odd responses (same W)\n" + " " * 8 + " ".join(f"{n:>7s}" for n in names))
for a in names: print(f"{a:8s}" + " ".join(f"{float((odd[a] * odd[b]).sum() / (odd[a].norm() * odd[b].norm())):7.3f}" for b in names), flush=True)
print("CORR_DONE")
