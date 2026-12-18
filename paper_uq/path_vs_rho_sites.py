"""Theorem 3(b): is the noise coupling with the teacher (rho) set by the path and field mismatch? (2026-12-12)

For every field compiled from the ViT, on 500 calB images:
  path   rms of (x_k - s_k) / sigma_k over blocks, tokens, channels: own 12-step rollout against the teacher's block states
  field  rms of (F(s_k, k/12) - v_k) / sigma(v_k): the vector field at the teacher's states (no accumulated error)
  jac    |(J_B - J_A) z| / |J_A z| at the teacher's states, finite differences with z ~ N(0, Sigma-scale) of 5% of the state scale
  rho    cosine of the odd noise responses of the centred logits, the same W in both networks, noise p = 0.1
  KL     KL(teacher || field) of the clean outputs
Usage: [SITES=all|resid|act|attn|mlp] python path_vs_rho.py name=ckpt[+ckpt] ...      appends to /data/trinhpn/uq_ckpt/imagenet/uqnew/path_vs_rho[_<sites>].json
SITES: where the noise of rho enters: resid = the two outputs added to the state (attention output, MLP output), act = the MLP activation, all = the three sites
"""
import json, os, sys
sys.path.insert(0, "/home/ai4life/trinhpn/uq/imagenet_ladder")
import numpy as np, torch, torch.nn.functional as F
import compile_flow as cf
from inl_common import get_npy, readout, val_split
torch.cuda.set_per_process_memory_fraction(0.06); dev, K, d, N_IMG, BS, DRAWS, p = torch.device("cuda"), 12, 768, 500, 50, 2, 0.1; al = (p / (1 - p)) ** 0.5; SITES = os.environ.get("SITES", "all"); OUT = "/data/trinhpn/uq_ckpt/imagenet/uqnew/path_vs_rho%s.json" % ("" if SITES == "all" else "_" + SITES)
ON = {"all": (0, 1, 2), "resid": (0, 2), "act": (1,), "attn": (0,), "mlp": (2,)}[SITES]   # sites: 0 attention output, 1 MLP activation, 2 MLP output
vit = cf.load_models(dev).eval(); ix = np.sort(val_split()["calB"][:N_IMG]); X = torch.from_numpy(np.asarray(get_npy("val_x0")[ix], dtype=np.float32)); Yl = torch.from_numpy(np.asarray(get_npy("val_labels", mmap=False)[ix]).astype(np.int64))


def load_field(spec):
    ns = [cf.load_net(c, dev).eval().requires_grad_(False) for c in spec.split("+")]; o = ns[0]; assert all(float(n.w["ada"].abs().max()) == 0 for n in ns), spec
    for g in ("w", "b"):
        for n, prm in getattr(o, g).items(): prm.data = sum(getattr(m, g)[n].data for m in ns) / len(ns)
    return o


def step(net, x, k, nz=lambda h, site: h):
    """x_{k+1} - x_k"""
    W, b = net.w, net.b; B, N, _ = x.shape; q, ky, v = F.linear(net.norm(x), W["qkv"][k], b["qkv"][k]).view(B, N, 3, net.heads, d // net.heads).permute(2, 0, 3, 1, 4)
    o = nz(F.linear(F.scaled_dot_product_attention(q, ky, v).transpose(1, 2).reshape(B, N, d), W["proj"][k], b["proj"][k]), 0)
    return o + nz(F.linear(nz(F.gelu(F.linear(net.norm(x + o), W["fc1"][k], b["fc1"][k])), 1), W["fc2"][k], b["fc2"][k]), 2)


def odd(net, x0, seed):
    z = []
    for sign in (1.0, -1.0):
        torch.manual_seed(seed); x = x0; nz = lambda h, site: h * (1 + sign * al * torch.randn_like(h, dtype=torch.float32)).to(h.dtype) if site in ON else h
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(K): x = x + step(net, x, k, nz)
            l = readout(vit, x)[1].float()
        z.append(l - l.mean(-1, keepdim=True))
    return ((z[0] - z[1]) / 2).cpu()


@torch.no_grad()
def measure(net, ref):
    path, fld, dj, ja, od, lp = torch.zeros(K, device=dev), torch.zeros(K, device=dev), torch.zeros(K, device=dev), torch.zeros(K, device=dev), [], []
    for bi, i in enumerate(range(0, N_IMG, BS)):
        x0 = X[i:i + BS].to(dev); s = [x0]; x = x0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(K): s.append(s[-1] + step(VIT, s[-1], k))
            for k in range(K): x = x + step(net, x, k); path[k] += ((x.float() - s[k + 1].float()) / SS[k]).pow(2).mean()
            lp.append(readout(vit, x)[1].float().log_softmax(-1).cpu())
        with torch.autocast("cuda", enabled=False):   # float32: differences of nearby points
            for k in range(K):
                sk = s[k].float(); a0, b0 = step(VIT, sk, k), step(net, sk, k); fld[k] += ((b0 - a0) / SV[k]).pow(2).mean()
                torch.manual_seed(31 * i + k); z = 0.05 * (SS[k - 1] if k else x0.std((0, 1))) * torch.randn_like(sk); a1, b1 = step(VIT, sk + z, k) - a0, step(net, sk + z, k) - b0
                dj[k] += (b1 - a1).pow(2).mean(); ja[k] += a1.pow(2).mean()
        for j in range(DRAWS): od.append(odd(net, x0, 77 * i + j))
    n = N_IMG // BS; od, lp = torch.cat(od), torch.cat(lp); r = dict(path=float((path / n).mean().sqrt()), path_end=float((path[-1] / n).sqrt()), field=float((fld / n).mean().sqrt()), jac=float((dj / ja).mean().sqrt()), nll=float(F.nll_loss(lp, Yl)), rms=float(od.pow(2).mean().sqrt()))
    if ref is not None: r["rho"] = float((od * ref[0]).sum() / (od.norm() * ref[0].norm())); r["kl"] = float((ref[1].exp() * (ref[1] - lp)).sum(-1).mean())
    return r, (od, lp)


CK = "/data/trinhpn/uq_ckpt/imagenet"; VIT = load_field(f"{CK}/e12i_init_flownet.pt"); s1, s2, v1, v2 = [torch.zeros(K, d, device=dev, dtype=torch.double) for _ in range(4)]; c = 0
with torch.no_grad():   # per-channel scale of the states and of the block steps
    for i in range(0, N_IMG, BS):
        x = X[i:i + BS].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(K):
                h = step(VIT, x, k); x = x + h; y, v = x.float().double().reshape(-1, d), h.float().double().reshape(-1, d); s1[k] += y.sum(0); s2[k] += (y ** 2).sum(0); v1[k] += v.sum(0); v2[k] += (v ** 2).sum(0)
        c += len(y)
SS, SV = (s2 / c - (s1 / c) ** 2).sqrt().float(), (v2 / c - (v1 / c) ** 2).sqrt().float()
R = json.load(open(OUT)) if os.path.exists(OUT) else {}; r, ref = measure(VIT, None); print("teacher", {k: round(v, 3) for k, v in r.items()}, flush=True)
for a in sys.argv[1:]:
    n, ck = a.split("=")
    if n not in R:
        net = load_field(ck); R[n], _ = measure(net, ref); json.dump(R, open(OUT, "w"), indent=1); del net; torch.cuda.empty_cache()
    q = R[n]; print(f"{n:10s} path {q['path']:.3f} (end {q['path_end']:.3f})  field {q['field']:.3f}  jac {q['jac']:.3f}  rho {q['rho']:.3f}  rms {q['rms']:.3f}  KL {q['kl']:.3f}  NLL {q['nll']:.4f}", flush=True)
from scipy.stats import pearsonr, spearmanr
if len(R) > 4:
    v = {k: np.array([R[n][k] for n in R]) for k in ("path", "path_end", "field", "jac", "kl", "rho")}
    for k in ("path", "path_end", "field", "jac", "kl"): print(f"rho vs {k:8s}: Pearson {pearsonr(v[k], v['rho'])[0]:+.3f}, Spearman {spearmanr(v[k], v['rho'])[0]:+.3f}   ({len(R)} fields)")
print("PATHRHO_DONE", flush=True)
