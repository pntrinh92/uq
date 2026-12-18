"""Time-routed experts with weights interpolated in t, for the NLP teachers of the DIRECTOR reproduction (2026-12-10).

The vision version is imagenet_ladder/compile_flow.InterpExpertFlowNet; this one replicates the authors'
TransformerEncoder block (models/layers.py of TransDiff/IMDB and TransDiff/CoLA) exactly:
  y = x + o(attn(la1(x)));  out = y + GELU(fc2(GELU(fc1(la2(y)))))
  with attention logits q k^T / sqrt(d_model) (not sqrt(d_head)), plus the 0/1 mask bias on CoLA; LayerNorm eps 1e-5.

Field: F(x, t) = K (Block[W(t)](x, t) - x), K = number of teacher blocks. E experts sit at knots tau_e = (init block)/K;
between knots the parameters are the linear interpolation of the two neighbouring experts' (hat functions, constant
outside the first/last knot), so F is continuous in t; adaLN time modulation (shift, scale, gate) per expert, initialized
at 0, 0, 1. LayerNorm gains are folded into qkv / fc1. A K-step Euler rollout from s_0 runs one block per step (the
teacher's FLOPs); with E = K the field is the teacher at initialization. Expert groups: dynamic programming on the
blocks' symmetry-invariant similarity (OV, QK and MLP circuits), each expert initialized from its group's medoid block.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def temb(t, dim=256, max_period=10_000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    a = (t[:, None] * 1000) * freqs[None]
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


class InterpExpertField(nn.Module):
    def __init__(self, n_experts, n_blocks, d, heads, mlp_hidden, ln_eps=1e-5):
        super().__init__()
        self.K, self.heads, E, h = n_blocks, heads, n_experts, mlp_hidden
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        shapes = {"qkv": (3 * d, d), "o": (d, d), "fc1": (h, d), "fc2": (d, h), "ada": (6 * d, d)}
        self.w = nn.ParameterDict({k: nn.Parameter(torch.zeros(E, *v)) for k, v in shapes.items()})
        self.b = nn.ParameterDict({k: nn.Parameter(torch.zeros(E, v[0])) for k, v in shapes.items()})
        with torch.no_grad():
            self.b["ada"][:, 2 * d:3 * d] = 1.0   # gate1
            self.b["ada"][:, 5 * d:] = 1.0        # gate2
        self.ln_eps = ln_eps
        self.register_buffer("knots", torch.arange(E, dtype=torch.float32))   # in units of K t
        self.register_buffer("group_of_block", torch.zeros(n_blocks, dtype=torch.long))
        self.register_buffer("v_mu", torch.zeros(n_blocks, d))
        self.register_buffer("v_sigma", torch.ones(n_blocks, d))

    def kidx(self, t):
        return (t * self.K + 1e-4).floor().long().clamp(0, self.K - 1)

    def phi(self, t):
        K, E = self.knots, self.knots.numel()
        out = torch.zeros(t.shape[0], E, device=t.device)
        if E == 1:
            return out + 1
        s = (t.float() * self.K).clamp(float(K[0]), float(K[-1]))
        j = (torch.searchsorted(K, s.contiguous(), right=True) - 1).clamp(0, E - 2)
        lam = (s - K[j]) / (K[j + 1] - K[j])
        out.scatter_(1, j[:, None], (1 - lam)[:, None])
        out.scatter_add_(1, (j + 1)[:, None], lam[:, None])
        return out

    def lin(self, name, h, w):
        """Per-sample parameters W_b = sum_e w[b, e] W_e, applied with one batched matmul. The layer is linear in its
        weights, so this equals blending the experts' outputs. No host sync, whatever the times in the batch (12-10
        evening: the earlier per-expert index loop synced several times per call and ran 5-20x slower on busy GPUs)."""
        W = torch.einsum("be,eoi->boi", w, self.w[name])
        b = w @ self.b[name]
        B = h.shape[0]
        y = torch.baddbmm(b[:, None], h.reshape(B, -1, h.shape[-1]), W.transpose(1, 2))
        return y.reshape(*h.shape[:-1], W.shape[1])

    def forward(self, x, t, bias=None):
        c = self.t_mlp(temb(t))
        w = self.phi(t)
        sh1, sc1, g1, sh2, sc2, g2 = self.lin("ada", F.silu(c), w)[:, None].chunk(6, dim=-1)
        B, N, D = x.shape
        h = F.layer_norm(x, (D,), eps=self.ln_eps) * (1 + sc1) + sh1
        q, k, v = self.lin("qkv", h, w).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        # the teacher divides the logits by sqrt(d_model); SDPA divides by sqrt(d_head): rescale q
        q = q * math.sqrt((D // self.heads) / D)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(B, N, D)
        y = x + g1 * self.lin("o", a, w)
        h = F.layer_norm(y, (D,), eps=self.ln_eps) * (1 + sc2) + sh2
        y = y + g2 * F.gelu(self.lin("fc2", F.gelu(self.lin("fc1", h, w)), w))
        return self.K * (y - x)

    def raw(self, x, t, bias=None):
        k = self.kidx(t)
        return (self.forward(x, t, bias) - self.v_mu[k][:, None]) / self.v_sigma[k][:, None]

    @torch.no_grad()
    def init_from_teacher(self, T, groups):
        """groups: [(first, last, init block)] covering 0..K-1; T.enc[k] = the authors' TransformerEncoder blocks."""
        assert len(groups) == self.knots.numel() and groups[0][0] == 0 and groups[-1][1] == self.K - 1
        for e, (a, b_, src) in enumerate(groups):
            blk = T.enc[src]
            m = blk.msa
            Wqkv = torch.cat([m.q.weight, m.k.weight, m.v.weight])
            bqkv = torch.cat([m.q.bias, m.k.bias, m.v.bias])
            self.w["qkv"][e] = Wqkv * blk.la1.weight[None]
            self.b["qkv"][e] = bqkv + Wqkv @ blk.la1.bias
            self.w["fc1"][e] = blk.mlp[0].weight * blk.la2.weight[None]
            self.b["fc1"][e] = blk.mlp[0].bias + blk.mlp[0].weight @ blk.la2.bias
            self.w["o"][e], self.b["o"][e] = m.o.weight, m.o.bias
            self.w["fc2"][e], self.b["fc2"][e] = blk.mlp[3].weight, blk.mlp[3].bias
            self.knots[e] = float(src)
            self.group_of_block[a:b_ + 1] = e


@torch.no_grad()
def block_similarity(T):
    """K x K mean cosine of the blocks' symmetry-invariant circuits (OV, QK, MLP; LayerNorm gains folded in)."""
    mats = {"ov": [], "qk": [], "mlp": []}
    for blk in T.enc:
        m = blk.msa
        g1, g2 = blk.la1.weight.float()[None], blk.la2.weight.float()[None]
        mats["ov"].append(m.o.weight.float() @ (m.v.weight.float() * g1))
        mats["qk"].append((m.q.weight.float() * g1).T @ (m.k.weight.float() * g1))
        mats["mlp"].append(blk.mlp[3].weight.float() @ (blk.mlp[0].weight.float() * g2))
    S = 0
    for v in mats.values():
        A = torch.stack(v).flatten(1)
        A = A / A.norm(dim=1, keepdim=True)
        S = S + A @ A.T
    return (S / len(mats)).cpu()


def expert_groups(S, n_experts):
    """Contiguous partition of the blocks into n_experts segments maximizing sum_k S[k, medoid] (DP)."""
    n = S.shape[0]

    def seg(a, b):
        idx = list(range(a, b + 1))
        scores = [sum(float(S[k, m]) for k in idx) for m in idx]
        j = int(np.argmax(scores))
        return scores[j], idx[j]

    best = {(0, 0): (0.0, [])}
    for used in range(1, n_experts + 1):
        for end in range(used, n + 1):
            cands = []
            for start in range(used - 1, end):
                if (start, used - 1) in best:
                    sc, src = seg(start, end - 1)
                    prev = best[(start, used - 1)]
                    cands.append((prev[0] + sc, prev[1] + [(start, end - 1, src)]))
            if cands:
                best[(end, used)] = max(cands, key=lambda c: c[0])
    return best[(n, n_experts)][1]


def build(T, n_experts, n_blocks, d, heads, mlp_hidden):
    """A teacher-initialized field with DP groups; returns (field, groups, similarity)."""
    S = block_similarity(T)
    groups = expert_groups(S, n_experts)
    net = InterpExpertField(n_experts, n_blocks, d, heads, mlp_hidden)
    net.init_from_teacher(T, groups)
    return net, groups, S
