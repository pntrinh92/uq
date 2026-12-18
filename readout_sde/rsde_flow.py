"""Thermalized readout on the COMPILED continuous-depth ViT-B (2026-12-15).

The compiled model is a field F(x, t) = 12 (Block[W(t)](x) - x), t in [0, 1], whose block weights W(t) are interpolated
between the 12 trained knots (imagenet_ladder/compile_flow.py, InterpExpertFlowNet; CoDeS = in_r1_noada, its multi-step
fine-tune r1_ms, the no-FM control in_r2_sd). N Euler steps of size 1/N use the weights at t_j = j / N:
    x_{j+1} = x_j + (12 / N) (Block_j(x_j) - x_j),        Block_j = the field's block folded at t_j (colaflow_pilots/fold_check.py)
N = 12 is exactly the folded ViT-B; N = 24, 48 are finer solutions of the same ODE. The thermalized readout then integrates
the SDE  dc = F(c, t) dt - gamma(t) (c - mu(t)) dt + sqrt(2 gamma(t)) Sigma(t)^1/2 dW  for the class token by Lie-Trotter
splitting: one Euler step of the field, then the exact OU step towards the training law N(mu_j, Sigma_j) at t_{j+1}.
'Gam:R' / 'opt:R' keep the total rate R fixed for every N (THEORY.md Thm 5, Thm 7).

Model names for rsde2.py: flow:<ckpt tag>:<N>, ckpt = /data/trinhpn/uq_ckpt/imagenet/<tag>_flownet.pt
  python rsde_flow.py fit flow:r1_ms:12 flow:r1_ms:24 ...
  python rsde_flow.py run flow:r1_ms:24 TAG cfg ... [rsde2 options]
  python rsde_flow.py check flow:r1_ms:12 [folded .pt]      (equivalence checks)
"""
import copy, os, sys
os.environ.setdefault("COMPILE_FROM", "0"); os.environ.setdefault("LADDER", "imagenet")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder")); sys.path.insert(0, HERE)
import numpy as np, torch, torch.nn.functional as F  # noqa: E402
import rsde2  # noqa: E402
from rsde2 import amp, dev  # noqa: E402

TEACHER = "vit_base_patch16_224.orig_in21k_ft_in1k"; CK = "/data/trinhpn/uq_ckpt/imagenet"; Base = rsde2.Readout


@torch.no_grad()
def fold_at(net, proto, t):
    """the field's block at time t as a timm block (fold_check.fold at any t, not only the knots)"""
    from compile_flow import timestep_embedding
    blk = copy.deepcopy(proto); tt = torch.full((1,), float(t), device=net.knots.device); w = net.phi(tt)[0]
    W = {n: torch.einsum("e,eoi->oi", w, net.w[n]) for n in ("qkv", "proj", "fc1", "fc2", "ada")}; b = {n: w @ net.b[n] for n in W}
    sh1, sc1, g1, sh2, sc2, g2 = F.linear(F.silu(net.t_mlp(timestep_embedding(tt))), W["ada"], b["ada"])[0].chunk(6)
    blk.norm1.weight.copy_(1 + sc1); blk.norm1.bias.copy_(sh1); blk.attn.qkv.weight.copy_(W["qkv"]); blk.attn.qkv.bias.copy_(b["qkv"])
    blk.attn.proj.weight.copy_(g1[:, None] * W["proj"]); blk.attn.proj.bias.copy_(g1 * b["proj"])
    blk.norm2.weight.copy_(1 + sc2); blk.norm2.bias.copy_(sh2); blk.mlp.fc1.weight.copy_(W["fc1"]); blk.mlp.fc1.bias.copy_(b["fc1"])
    blk.mlp.fc2.weight.copy_(g2[:, None] * W["fc2"]); blk.mlp.fc2.bias.copy_(g2 * b["fc2"])
    assert blk.norm1.eps == 1e-6 and isinstance(blk.ls1, torch.nn.Identity) and isinstance(blk.ls2, torch.nn.Identity)
    return blk


class EulerBlock(torch.nn.Module):
    """one Euler step x + h (Block(x) - x); h = 1 is the block itself (used by vit(x), e.g. MC dropout)"""
    def __init__(s, blk, h): super().__init__(); s.blk, s.h = blk, h
    def forward(s, x): b = s.blk; a = b.ls1(b.attn(b.norm1(x))); return x + s.h * (a + b.ls2(b.mlp(b.norm2(x + a))))


class FlowReadout(Base):
    keep_kv = True

    def __init__(s, spec, bs=100):
        from compile_flow import load_net
        _, tag, N = spec.split(":"); N = int(N); Base.__init__(s, TEACHER, bs)
        net = load_net(f"{CK}/{tag}_flownet.pt", dev).eval(); proto = s.vit.blocks[0]
        s.vit.blocks = torch.nn.Sequential(*[EulerBlock(fold_at(net, proto, j / N), 12.0 / N) for j in range(N)]).eval()
        del net; torch.cuda.empty_cache(); s.name, s.K, s.h = f"flow_{tag}_N{N}", N, 12.0 / N

    def step(s, blk, x, o):
        a = blk.ls1(s.proj(blk, o))
        if s.h == 1: x = x + a; return x + blk.ls2(blk.mlp(blk.norm2(x)))   # N = 12: the timm block's own order of operations
        return x + s.h * (a + blk.ls2(blk.mlp(blk.norm2(x + a))))

    @torch.no_grad()
    def env(s, x):
        with amp():
            x = s.embed(x); c0 = x[:, 0].float(); KV, st = [], []
            for eb in s.vit.blocks:
                blk = eb.blk; q, k, v = s.qkv(blk, x)
                if s.keep_kv: KV.append((k[:, 1:], v[:, 1:]))
                o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).flatten(-2)
                x = s.step(blk, x, o); st.append(x[:, 0].float())
            z = s.feat(x[:, 0]).float(); return KV, c0, torch.stack(st, 1), z, s.vit.head(z).float()

    def block(s, k, c, KV):
        blk = s.vit.blocks[k].blk; K, V = KV[k]; q, kc, vc = s.qkv(blk, c); sc = (s.D // s.H) ** -0.5
        p = torch.cat([(q * kc).sum(-1).transpose(1, 2)[..., None] * sc, torch.einsum("bshd,bnhd->bhsn", q, K) * sc], -1).float().softmax(-1).to(V.dtype)
        o = (torch.einsum("bhsn,bnhd->bshd", p[..., 1:], V) + p[..., :1].transpose(1, 2) * vc).flatten(-2)
        return s.step(blk, c, o).float()


def make(name, bs=100): return FlowReadout(name, bs) if name.startswith("flow:") else Base(name, bs)


@torch.no_grad()
def check(spec, folded=None):
    """(1) N = 12 field vs the folded timm ViT saved by fold_check (same function); (2) vit(x) (EulerBlock) vs env;
    (3) particle path without kernels vs env; (4) accuracy on 1000 test images"""
    torch.backends.cuda.matmul.allow_tf32 = False; R = FlowReadout(spec, 50)
    arr = np.load(f"{rsde2.U8}/test.npy", mmap_mode="r"); y = np.load(f"{rsde2.U8}/test_meta.npz")["y"]; ix = np.arange(0, len(arr), 10)[:1000]
    lg_env, lg_vit, lg_par, lg_fold = [], [], [], []
    if folded:
        import timm
        fv = timm.create_model(TEACHER, pretrained=False).to(dev).eval(); fv.load_state_dict(torch.load(folded, map_location=dev))
    gen = torch.Generator(dev).manual_seed(0)
    for i in range(0, len(ix), 50):
        x = R.imgs(np.asarray(arr[ix[i:i + 50]])); KV, c0, st, z, lg = R.env(x); lg_env.append(lg)
        with amp(): lg_vit.append(R.vit(x).float())
        c = c0[:, None].float()
        with amp():
            for k in range(R.K): c = R.block(k, c, KV)
            lg_par.append(R.vit.head(R.feat(c[:, 0])).float().softmax(-1))
        if folded:
            with amp(): lg_fold.append(fv(x).float())
    le, lv, lp = torch.cat(lg_env), torch.cat(lg_vit), torch.cat(lg_par); yy = torch.from_numpy(y[ix]).to(dev)
    print(f"{spec}: K={R.K} h={R.h:.3f} | acc env {100 * (le.argmax(1) == yy).float().mean():.2f}", flush=True)
    print(f"  vit(x) vs env: max |dlogit| {(lv - le).abs().max():.3e}, argmax agreement {(lv.argmax(1) == le.argmax(1)).float().mean():.4f}")
    print(f"  particle (no kernel) softmax vs env softmax: max |dp| {(lp - le.softmax(-1)).abs().max():.3e}, argmax agreement {(lp.argmax(1) == le.argmax(1)).float().mean():.4f}")
    if folded:
        lf = torch.cat(lg_fold); print(f"  folded timm ViT vs field: max |dlogit| {(lf - le).abs().max():.3e}, argmax agreement {(lf.argmax(1) == le.argmax(1)).float().mean():.4f}, acc folded {100 * (lf.argmax(1) == yy).float().mean():.2f}")


if __name__ == "__main__":
    rsde2.Readout = make
    if sys.argv[1] == "check": check(*sys.argv[2:]); sys.exit()
    if sys.argv[1] == "fit": FlowReadout.keep_kv = False; rsde2.fit(sys.argv[2:]); sys.exit()
    sys.argv[0] = rsde2.__file__; import argparse  # noqa: E401
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("model"); ap.add_argument("tag"); ap.add_argument("cfg", nargs="*"); ap.add_argument("--S", type=int, default=64); ap.add_argument("--bs", type=int, default=100)
    ap.add_argument("--sets", default="calB,test,v2,sketch,r,a,c,imagenet_o,dtd"); ap.add_argument("--n", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mem", type=float, default=0.15)
    rsde2.run(ap.parse_args())
