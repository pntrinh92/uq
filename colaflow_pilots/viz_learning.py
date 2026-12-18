"""How CoDeS learns, measured on held-out images (2026-12-12). -> results/viz_learning.npz
err: |F(x_u,t) - 12 d| / |12 d| at x_u = x_k + u d (d = x_{k+1}-x_k of the ViT), per block k and u.
path: from the ViT's x_k, 32 small Euler steps inside block k: progress along d and distance off the segment (both / |d|).
full: 13 ViT states and 48-step rollouts of one image, projected on the first 2 PCs of the ViT states."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "imagenet_ladder"))
import numpy as np, torch
from compile_flow import euler_rollout, load_models, load_net, teacher_states
from inl_common import get_npy, val_split
CK = "/data/trinhpn/uq_ckpt/imagenet/"
NETS = [("init", "e12i_init"), ("10k", "in_r1_noada_step10000"), ("20k", "in_r1_noada_step20000"), ("30k", "in_r1_noada"), ("ms", "r1_ms")]
dev = torch.device("cuda"); N, U, M = 64, np.arange(16) / 16, 32
ix = np.sort(val_split()["test"][:N])
with torch.no_grad():
    vit = load_models(dev).eval()
    x0 = torch.from_numpy(np.asarray(get_npy("val_x0")[ix], dtype=np.float32)).to(dev)
    S = [torch.cat(c) for c in zip(*[teacher_states(vit, b) for b in x0.split(16)])]
    nrm = lambda a: a.flatten(1).norm(dim=1)
    P = torch.stack([s[0].flatten() for s in S]); mu = P.mean(0)
    V = torch.linalg.svd(P - mu, full_matrices=False)
    out = {"full_vit": ((P - mu) @ V.Vh[:2].T).cpu().numpy(), "pc_var": (V.S ** 2 / (V.S ** 2).sum()).cpu().numpy()}
    for name, f in NETS:
        net = load_net(CK + f + "_flownet.pt", dev).eval()
        err, path = np.zeros((12, 16, N)), np.zeros((12, M + 1, 2, N))
        for k in range(12):
            for c in range(0, N, 16):
                a, d = S[k][c:c + 16], S[k + 1][c:c + 16] - S[k][c:c + 16]; dn = nrm(d); n = len(a)
                for i, u in enumerate(U):
                    F = net(a + float(u) * d, torch.full((n,), (k + float(u)) / 12, device=dev))
                    err[k, i, c:c + n] = (nrm(F / 12 - d) / dn).cpu()
                x = a.clone()
                for j in range(M):
                    x = x + net(x, torch.full((n,), (k + j / M) / 12, device=dev)) / (12 * M)
                    r = x - a; p = (r * d).flatten(1).sum(1) / dn ** 2
                    path[k, j + 1, 0, c:c + n] = p.cpu(); path[k, j + 1, 1, c:c + n] = (nrm(r - p[:, None, None] * d) / dn).cpu()
        for n_ in (12, 48):   # rollout from x_0: state error at the block times, in the rollout loss's per-channel units
            E_ = np.zeros((12, N))
            for c in range(0, N, 16):
                st_ = euler_rollout(net, x0[c:c + 16], n_, keep_states=True)[1][n_ // 12 - 1::n_ // 12]
                for k in range(12):
                    sg = S[k + 1].flatten(0, 1).std(0)
                    E_[k, c:c + 16] = (((st_[k] - S[k + 1][c:c + 16]) / sg) ** 2).mean((1, 2)).sqrt().cpu()
            out[f"roll{n_}_{name}"] = E_
        nerr = np.zeros((12, 16, N))
        for k in range(12):
            sg = net.v_sigma[k] if float(net.v_sigma[k].std()) > 0 else (12 * (S[k + 1] - S[k])).flatten(0, 1).std(0)
            for c in range(0, N, 16):
                a, d = S[k][c:c + 16], S[k + 1][c:c + 16] - S[k][c:c + 16]
                for i, u in enumerate(U):
                    F = net(a + float(u) * d, torch.full((len(a),), (k + float(u)) / 12, device=dev))
                    nerr[k, i, c:c + 16] = (nrm((F - 12 * d) / sg) / nrm(12 * d / sg)).cpu()
        out[f"nerr_{name}"] = nerr
        print("   normalized err by u", nerr.mean((0, 2)).round(3)[[0, 4, 8, 12, 15]], "roll12", out[f"roll12_{name}"].mean(1).round(2), "roll48", out[f"roll48_{name}"].mean(1).round(2), flush=True)
        _, st = euler_rollout(net, x0[:1], 48, keep_states=True)
        Q = torch.stack([x0[0].flatten()] + [s[0].flatten() for s in st])
        out[f"full_{name}"] = ((Q - mu) @ V.Vh[:2].T).cpu().numpy()
        out[f"err_{name}"], out[f"path_{name}"] = err, path
        print(name, "err by u", err.mean((0, 2)).round(3)[[0, 4, 8, 12, 15]], "end off", path[:, -1].mean((0, 2)).round(3), flush=True)
        print("   by block: err", err.mean((1, 2)).round(2), "end", path[:, -1].mean(-1).round(2).tolist(), flush=True)
        del net
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results/viz_learning.npz"), **out)
print("pc var", out["pc_var"][:3], "VIZ_DONE")
