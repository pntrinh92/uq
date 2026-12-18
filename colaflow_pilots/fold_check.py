"""Fold a straightened E12 field into a plain ViT (2026-12-11) and check that it is the same function.

At the 12 Euler times t_k = k/12 the field uses expert k's weights, and its adaLN outputs (shift, scale, gate for the
attention and MLP branches) depend on t only, so they are 12 constant vectors. Folding them gives a ViT block:
  LayerNorm affine: gamma = 1 + scale, beta = shift   (the field's LayerNorm has no affine; the teacher's original
                                                      affine was already folded into qkv / fc1 at initialization)
  proj, fc2:        W <- diag(gate) W,  b <- gate * b
and an Euler step x + (1/12) * 12 (Block(x) - x) = Block(x). The folded model is the teacher's timm ViT with new block
weights: the same architecture, parameter count and FLOPs.

Usage: LADDER=<ladder> python fold_check.py <flownet ckpt> [n_images] [out .pt for the folded timm state dict]
"""
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder"))
os.environ.setdefault("COMPILE_FROM", "0")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from compile_flow import euler_rollout, load_models, load_net, timestep_embedding  # noqa: E402
from inl_common import get_npy, pick_gpu, readout, val_split  # noqa: E402


@torch.no_grad()
def fold(net, vit):
    out = copy.deepcopy(vit)
    for k, blk in enumerate(out.blocks):
        t = torch.full((1,), k / 12.0, device=net.knots.device)
        w = net.phi(t)[0]
        W = {n: torch.einsum("e,eoi->oi", w, net.w[n]) for n in ("qkv", "proj", "fc1", "fc2", "ada")}
        b = {n: w @ net.b[n] for n in W}
        ada = F.linear(F.silu(net.t_mlp(timestep_embedding(t))), W["ada"], b["ada"])[0]
        sh1, sc1, g1, sh2, sc2, g2 = ada.chunk(6)
        blk.norm1.weight.copy_(1 + sc1)
        blk.norm1.bias.copy_(sh1)
        blk.attn.qkv.weight.copy_(W["qkv"])
        blk.attn.qkv.bias.copy_(b["qkv"])
        blk.attn.proj.weight.copy_(g1[:, None] * W["proj"])
        blk.attn.proj.bias.copy_(g1 * b["proj"])
        blk.norm2.weight.copy_(1 + sc2)
        blk.norm2.bias.copy_(sh2)
        blk.mlp.fc1.weight.copy_(W["fc1"])
        blk.mlp.fc1.bias.copy_(b["fc1"])
        blk.mlp.fc2.weight.copy_(g2[:, None] * W["fc2"])
        blk.mlp.fc2.bias.copy_(g2 * b["fc2"])
        assert blk.norm1.eps == 1e-6 and isinstance(blk.ls1, torch.nn.Identity) and isinstance(blk.ls2, torch.nn.Identity)
    return out


@torch.no_grad()
def main(ckpt, n, save):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = pick_gpu(4000)
    vit = load_models(device).eval()
    net = load_net(ckpt, device).eval()
    folded = fold(net, vit).eval()
    ix = np.sort(val_split()["test"][:n])
    x0 = torch.from_numpy(np.asarray(get_npy("val_x0")[ix], dtype=np.float32)).to(device)
    lf, lv, lt = [], [], []
    for xb in x0.split(64):
        xr, _ = euler_rollout(net, xb)                       # fp32, 12 Euler steps of the field
        lf.append(readout(vit, xr)[1])
        h = xb
        for blk in folded.blocks:                            # the folded plain ViT
            h = blk(h)
        lv.append(readout(folded, h)[1])
        h = xb
        for blk in vit.blocks:                               # the teacher
            h = blk(h)
        lt.append(readout(vit, h)[1])
    lf, lv, lt = torch.cat(lf), torch.cat(lv), torch.cat(lt)
    kl = F.kl_div(F.log_softmax(lv, -1), F.log_softmax(lf, -1), log_target=True, reduction="batchmean")
    print(f"{ckpt}: {n} test images, fp32")
    print(f"  field (12 Euler steps) vs folded ViT: max |dlogit| {float((lf - lv).abs().max()):.2e}, "
          f"mean |dlogit| {float((lf - lv).abs().mean()):.2e}, argmax agreement {float((lf.argmax(1) == lv.argmax(1)).float().mean()):.4f}, KL {float(kl):.2e}")
    print(f"  folded ViT vs teacher: argmax agreement {float((lv.argmax(1) == lt.argmax(1)).float().mean()):.4f}, "
          f"mean |dlogit| {float((lv - lt).abs().mean()):.2e}")
    print(f"  parameters: teacher {sum(p.numel() for p in vit.parameters()) / 1e6:.2f}M, folded "
          f"{sum(p.numel() for p in folded.parameters()) / 1e6:.2f}M, field {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M")
    if save:
        torch.save(folded.state_dict(), save)
        print(f"  saved {save}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 512, sys.argv[3] if len(sys.argv) > 3 else "")
