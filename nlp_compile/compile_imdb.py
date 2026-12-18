"""Compile the IMDB baseline Transformer of the DIRECTOR reproduction into one velocity field (2026-12-05).

Teacher: the authors' softmax Transformer (TransDiff/IMDB, `--depth 5 --model transformer_imdb`, d = 128, 8 heads,
512 BERT tokens, mean pooling), checkpoint results/vit_out/imdb_softmax_transformer_imdb_<seed>/best_acc_net_1.pth,
the same checkpoint DIRECTOR's `--pretrained_dir ./results/vit_out --pretrained_seed <seed>` starts from.

Compile (all 5 blocks): s_0 = pos_encoder(embedding(ids)) and s_k = block k output are the teacher's states. One
field F(x, t), t in [0, 1], block index k = floor(5 t), replaces the 5 blocks; the teacher's embedding, positional
encoding and head (mean pool + LayerNorm + Linear) stay frozen and exact. Our objective, no labels:
  flow matching on interpolants  x = s_k + u (s_{k+1} - s_k), target velocity 5 (s_{k+1} - s_k), normalized per block
  and channel; plus, after a warm-up, ramp * (1.0 * rollout state error over all 5 states + 0.1 * KL(teacher || flow
  logits)) with a 5-step Euler rollout from s_0 (as compile_director.py "ours").
Field: DiT blocks with adaLN-Zero (FLOW_DEPTH, default 1 = DIRECTOR's IMDB transition model, trans_depth 1, 8 heads,
mlp_ratio 1), output F = sigma_k * net + mu_k with fixed per-block velocity statistics, initialized from teacher block 2.

Budget as DIRECTOR on IMDB (README): 20 epochs over the 20k training reviews, batch 32. Optimizer FLOW_LR (default
1e-3) AdamW with cosine decay (DIRECTOR: Adam 5e-3, warm-up + cosine; set FLOW_OPT=director to use theirs).
Selection without labels: the epoch with the highest top-1 agreement with the teacher on the 5k validation reviews.

Evaluation (`eval`): the 25k test reviews in the authors' test-loader order (batch 32, no shuffle: the teacher's
positional encoding adds pe[position in batch], so batch layout matters and is kept identical). Metrics with the
authors' formulas (val.validation): Acc, AUROC, AUPR, FPR95, AURC, EAURC, ECE, NLL, Brier, plus agreement and KL with
the teacher, for: the teacher, our flow at 3/5/10/20/40 Euler steps, and the authors' DIRECTOR checkpoint of the same
seed (its own stochastic forward, as their test.py, and its deterministic mean path).

Usage (director env, any cwd):
  python compile_imdb.py train <seed>      -> /data/trinhpn/uq_nlp/imdb/<tag>_s<seed>.pt, <tag>_s<seed>_log.json
  python compile_imdb.py eval <seed>       -> /data/trinhpn/uq_nlp/imdb/<tag>_s<seed>_eval.json
env: FLOW_LOSS (ours | end | fmend, as compile_director.py ours_end / ours_fmend), FLOW_TAG (default <loss>_d<depth>), FLOW_DEPTH, FLOW_LR, FLOW_EPOCHS, FLOW_OPT, FLOW_SMOKE=1 (few steps).
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMDB = "/ephemeral/trinhpn_uq/director_repro/TransDiff/IMDB"
OUT = os.environ.get("NLP_OUT", "/data/trinhpn/uq_nlp/imdb")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, IMDB)
os.chdir(IMDB)   # the authors' data loader reads ./data
MODE, SEED = sys.argv[1], int(sys.argv[2])
sys.argv = [sys.argv[0], "--depth", "5", "--attn-type", "softmax", "--model", "transformer_imdb", "--seed", str(SEED)]
import models.get_model  # noqa: E402
import utils.metrics  # noqa: E402
from utils.train_utils import get_args_parser  # noqa: E402

K = 5
DEPTH = int(os.environ.get("FLOW_DEPTH", "1"))
# Time-routed experts with weights interpolated in t (2026-12-10, interp_experts.py): FLOW_EXPERTS=E > 0 replaces the
# DiT field by E teacher-initialized blocks whose weights are interpolated in t (F continuous in t, one block per step).
EXPERTS = int(os.environ.get("FLOW_EXPERTS", "0"))
LR = float(os.environ.get("FLOW_LR", "1e-3"))
EPOCHS = int(os.environ.get("FLOW_EPOCHS", "20"))
OPT = os.environ.get("FLOW_OPT", "adamw")
LOSS = os.environ.get("FLOW_LOSS", "ours")   # ours | end (endpoints only, no FM) | fmend (FM + endpoints only)
assert LOSS in ("ours", "end", "fmend"), LOSS
TAG = os.environ.get("FLOW_TAG", f"ours_d{DEPTH}" if LOSS == "ours" else f"{LOSS}_d{DEPTH}")
if EXPERTS and "FLOW_TAG" not in os.environ:
    TAG = f"exp{EXPERTS}i" if LOSS == "ours" else f"{LOSS}_exp{EXPERTS}i"
SMOKE = os.environ.get("FLOW_SMOKE") == "1"
BATCH = 32
LAM_STATE, LAM_KL = 1.0, 0.1
ROLLOUT_START = int(os.environ.get("FLOW_ROLLOUT_START", "1000"))
DIRECTOR_DIR = f"{IMDB}/results/diffusion/imdb_softmax_diffusion_{SEED}_transformer_1_8_1.0_0.1_0.005_20"
TEACHER = f"{IMDB}/results/vit_out/imdb_softmax_transformer_imdb_{SEED}/best_acc_net_1.pth"
dev = torch.device("cuda")


class _Log:
    def info(self, *a):
        pass


def load_data():
    """Token ids and labels of train/val/test, tokenized once by the authors' loader and cached."""
    cache = "/data/trinhpn/uq_nlp/imdb_tokens.pt"
    if os.path.exists(cache):
        return torch.load(cache), 30522
    from data_loader import get_imdb_data
    tr, va, te, tok = get_imdb_data("./data", BATCH)
    d = {n: (l.dataset.encodings["input_ids"].to(torch.int32), torch.as_tensor(l.dataset.labels).long())
         for n, l in (("train", tr), ("val", va), ("test", te))}
    torch.save(d, cache)
    return d, len(tok.vocab)


def teacher(args, vocab):
    net = models.get_model.get_model("transformer_imdb", vocab, _Log(), args)
    net.load_state_dict(torch.load(TEACHER, map_location="cpu"))
    return net.to(dev).eval()


@torch.no_grad()
def t_states(T, ids):
    x = T.pos_encoder(T.embedding(ids))
    s = [x]
    for enc in T.enc:
        x = enc(x)
        s.append(x)
    return s


def readout(T, x):
    return T.fc(x.mean(1))


def temb(t, dim=256, max_period=10_000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    a = (t[:, None] * 1000) * freqs[None]
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


class DiTBlock(nn.Module):
    """Pre-LN transformer block with adaLN-Zero time conditioning (as imagenet_ladder/compile_flow.py), no mask:
    the teacher attends over all 512 positions, padding included."""

    def __init__(self, d, heads, mlp_ratio=1):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.fc1 = nn.Linear(d, mlp_ratio * d)
        self.fc2 = nn.Linear(mlp_ratio * d, d)
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c):
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(F.silu(c))[:, None].chunk(6, dim=-1)
        h = self.norm1(x) * (1 + sc1) + sh1
        B, N, D = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + g1 * self.proj(a)
        h = self.norm2(x) * (1 + sc2) + sh2
        return x + g2 * self.fc2(F.gelu(self.fc1(h)))


class Flow(nn.Module):
    def __init__(self, d=128, depth=DEPTH, heads=8):
        super().__init__()
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([DiTBlock(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        for m in (self.ada, self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.register_buffer("v_mu", torch.zeros(K, d))
        self.register_buffer("v_sigma", torch.ones(K, d))

    def kidx(self, t):
        return (t * K).floor().long().clamp(0, K - 1)

    def raw(self, x, t):
        c = self.t_mlp(temb(t))
        for b in self.blocks:
            x = b(x, c)
        sh, sc = self.ada(F.silu(c))[:, None].chunk(2, dim=-1)
        return self.out(self.norm(x) * (1 + sc) + sh)

    def forward(self, x, t):
        k = self.kidx(t)
        return self.v_sigma[k][:, None] * self.raw(x, t) + self.v_mu[k][:, None]

    def init_from_teacher(self, T, block=2):
        src = T.enc[block]
        with torch.no_grad():
            for b in self.blocks:
                b.qkv.weight.copy_(torch.cat([src.msa.q.weight, src.msa.k.weight, src.msa.v.weight]))
                b.qkv.bias.copy_(torch.cat([src.msa.q.bias, src.msa.k.bias, src.msa.v.bias]))
                b.proj.load_state_dict(src.msa.o.state_dict())
                b.fc1.load_state_dict(src.mlp[0].state_dict())
                b.fc2.load_state_dict(src.mlp[3].state_dict())


def make_field(T, state=None):
    """The field to train (state None: teacher-initialized) or to evaluate (state: a saved state dict)."""
    blk = T.enc[0]
    d, heads, hid = blk.msa.feats, blk.msa.head, blk.mlp[0].out_features
    if state is not None and "knots" not in state:
        net = Flow(d=d, heads=heads)
        net.load_state_dict(state)
        return net.to(dev)
    from interp_experts import InterpExpertField, build
    if state is not None:
        net = InterpExpertField(state["knots"].numel(), K, d, heads, hid)
        net.load_state_dict(state)
        return net.to(dev)
    net, groups, S = build(T, EXPERTS, K, d, heads, hid)
    print(json.dumps({"experts": EXPERTS, "groups": groups, "similarity": [[round(float(v), 3) for v in r] for r in S]}),
          flush=True)
    return net.to(dev)


def rollout(net, x, n=K):
    states, dt = [], 1.0 / n
    for j in range(n):
        x = x + dt * net(x, torch.full((x.shape[0],), j * dt, device=x.device))
        states.append(x)
    return x, states


@torch.no_grad()
def stats(T, ids):
    """Per-block, per-channel mean / std of the velocity 5 (s_{k+1} - s_k) and std of s_{k+1} (2000 reviews)."""
    s1 = torch.zeros(K, 128, device=dev, dtype=torch.float64)
    s2, q1, q2, cnt = s1.clone(), s1.clone(), s1.clone(), 0
    idx = np.sort(np.random.default_rng(7).choice(len(ids), 2000, replace=False))
    for i in range(0, 2000, BATCH):
        s = t_states(T, ids[torch.from_numpy(idx[i:i + BATCH])].long().to(dev))
        for k in range(K):
            v = (K * (s[k + 1] - s[k])).double().reshape(-1, 128)
            st = s[k + 1].double().reshape(-1, 128)
            s1[k] += v.sum(0)
            s2[k] += (v ** 2).sum(0)
            q1[k] += st.sum(0)
            q2[k] += (st ** 2).sum(0)
        cnt += v.shape[0]
    mu = s1 / cnt
    return mu.float(), (s2 / cnt - mu ** 2).clamp_min(1e-8).sqrt().float(), \
        (q2 / cnt - (q1 / cnt) ** 2).clamp_min(1e-8).sqrt().float()


@torch.no_grad()
def agree_eval(T, net, ids, n_steps=K, bs=BATCH):
    """Top-1 agreement, KL(teacher || flow), accuracy needs labels -> returned separately."""
    net.eval()
    ag, kl, preds = 0, 0.0, []
    for i in range(0, len(ids), bs):
        s0 = T.pos_encoder(T.embedding(ids[i:i + bs].long().to(dev)))
        lt = readout(T, t_states(T, ids[i:i + bs].long().to(dev))[-1])
        lf = readout(T, rollout(net, s0, n_steps)[0])
        ag += (lt.argmax(1) == lf.argmax(1)).sum().item()
        kl += F.kl_div(F.log_softmax(lf, -1), F.log_softmax(lt, -1), log_target=True, reduction="sum").item()
        preds.append(lf.argmax(1).cpu())
    net.train()
    return ag / len(ids), kl / len(ids), torch.cat(preds)


def train():
    torch.manual_seed(SEED)
    args = get_args_parser()
    data, vocab = load_data()
    T = teacher(args, vocab)
    for p in T.parameters():
        p.requires_grad_(False)
    xtr, _ = data["train"]
    xva, yva = data["val"]
    if EXPERTS:
        net = make_field(T)
    else:
        net = Flow().to(dev)
        net.init_from_teacher(T)
    mu, sig, ssig = stats(T, xtr)
    net.v_mu.copy_(mu)
    net.v_sigma.copy_(sig)
    spe = len(xtr) // BATCH if not SMOKE else 30
    epochs = EPOCHS if not SMOKE else 2
    total = spe * epochs
    if OPT == "director":   # Adam 5e-3, wd 1e-5, 5 warm-up epochs + cosine to 1e-4, stepped per epoch
        opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-5)
        lr_at = lambda st: 5e-3 * (st // spe + 1) / 5 if st // spe < 5 else \
            1e-4 + 0.5 * (5e-3 - 1e-4) * (1 + math.cos(math.pi * (st // spe - 5) / (epochs - 5)))  # noqa: E731
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
        lr_at = lambda st: LR * min(1.0, (st + 1) / 200) * 0.5 * (1 + math.cos(math.pi * st / total))  # noqa: E731
    gen = torch.Generator(device=dev).manual_seed(SEED)
    log, best, step, t0 = [], (-1.0, 0.0), 0, time.time()
    nva = len(xva) if not SMOKE else 256
    if EXPERTS:   # the merged field before training (E = K: the teacher itself)
        ag, kl_v, pred = agree_eval(T, net, xva[:nva])
        log.append({"epoch": -1, "step": 0, "val_agree": ag, "val_kl": kl_v,
                    "val_acc": (pred == yva[:nva]).float().mean().item(), "min": 0.0})
        print(json.dumps(log[-1]), flush=True)
    for ep in range(epochs):
        perm = torch.randperm(len(xtr))
        run = {"fm": 0.0, "state": 0.0, "state_all": 0.0, "kl": 0.0}
        for b in range(spe):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            ids = xtr[perm[b * BATCH:(b + 1) * BATCH]].long().to(dev)
            s = t_states(T, ids)
            lt = readout(T, s[-1])
            S = torch.stack(s, 1)
            n = ids.shape[0]
            kap = torch.randint(0, K, (n,), device=dev, generator=gen)
            u = torch.rand(n, device=dev, generator=gen)
            ar = torch.arange(n, device=dev)
            sk, sk1 = S[ar, kap], S[ar, kap + 1]
            xt = sk + u[:, None, None] * (sk1 - sk)
            tgt = (K * (sk1 - sk) - net.v_mu[kap][:, None]) / net.v_sigma[kap][:, None]
            if LOSS == "end":   # no flow matching: the field may take its own path from s_0
                fm = torch.zeros((), device=dev)
            else:
                fm = ((net.raw(xt, (kap + u) / K) - tgt) ** 2).mean()
            loss = fm
            ramp = 0.0 if step < ROLLOUT_START else min(1.0, (step - ROLLOUT_START) / 1000)
            if SMOKE or LOSS == "end":
                ramp = 1.0
            if ramp > 0:
                xr, st_ = rollout(net, s[0])
                lf = readout(T, xr)
                kl = F.kl_div(F.log_softmax(lf, -1), F.log_softmax(lt, -1), log_target=True, reduction="batchmean")
                st_k = torch.stack([(((a - b_) / ssig[k]) ** 2).mean() for k, (a, b_) in enumerate(zip(st_, s[1:]))])
                se = st_k.mean() if LOSS == "ours" else st_k[-1]   # end, fmend: final state only
                loss = loss + ramp * (LAM_STATE * se + LAM_KL * kl)
                run["state"] += se.item()
                run["state_all"] += st_k.mean().item()   # diagnostic: distance from the teacher's intermediate states
                run["kl"] += kl.item()
            run["fm"] += fm.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
        ag, kl_v, pred = agree_eval(T, net, xva[:nva])
        acc = (pred == yva[:nva]).float().mean().item()
        rec = {"epoch": ep, "step": step, "lr": lr_at(step - 1), **{k: v / spe for k, v in run.items()},
               "val_agree": ag, "val_kl": kl_v, "val_acc": acc, "min": (time.time() - t0) / 60}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if (ag, -kl_v) > best:
            best = (ag, -kl_v)
            torch.save(net.state_dict(), f"{OUT}/{TAG}_s{SEED}.pt")
        json.dump({"tag": TAG, "seed": SEED, "depth": DEPTH, "lr": LR, "opt": OPT, "loss": LOSS, "epochs": epochs,
                   "params": sum(p.numel() for p in net.parameters()), "log": log},
                  open(f"{OUT}/{TAG}_s{SEED}_log.json", "w"), indent=1)
    print(f"TRAIN_DONE {TAG} s{SEED} best val agree {best[0]:.4f}", flush=True)


def authors_metrics(sm, logit, tgt):
    """The tail of the authors' val.validation (same functions, same scaling)."""
    correct = sm.argmax(1) == tgt
    aurc, eaurc = utils.metrics.calc_aurc_eaurc(sm, correct)
    auroc, aupr_s, aupr, fpr = utils.metrics.calc_fpr_aupr(sm, correct)
    ece = utils.metrics.calc_ece(sm, tgt, bins=15)
    nll, brier = utils.metrics.calc_nll_brier(sm, logit, tgt)
    return {"Acc.": 100 * correct.mean(), "FPR": fpr * 100, "AUROC": auroc * 100, "AUPR": aupr * 100,
            "AURC": aurc * 1000, "EAURC": eaurc * 1000, "AUPR Succ.": aupr_s * 100, "ECE": ece * 100,
            "NLL": float(nll) * 10, "Brier": float(brier) * 100}


@torch.no_grad()
def evaluate():
    args = get_args_parser()
    data, vocab = load_data()
    T = teacher(args, vocab)
    xte, yte = data["test"]
    if SMOKE:
        xte, yte = xte[:320], yte[:320]
    tgt = yte.numpy()
    out = {}
    lg = {"teacher": []}
    flows = {}
    if os.path.exists(f"{OUT}/{TAG}_s{SEED}.pt"):
        net = make_field(T, torch.load(f"{OUT}/{TAG}_s{SEED}.pt", map_location=dev))
        flows = {f"{TAG}_n{n}": n for n in (3, 5, 10, 20, 40)}
        net.eval()
    for k in flows:
        lg[k] = []
    # DIRECTOR (authors' checkpoint, same seed): their model, their stochastic forward, and its mean path
    dargs = get_args_parser()
    for k_, v_ in dict(model="diffusion", backbone="transformer", trans_depth=1, trans_num_heads=8, trans_mlp_ratio=1.0,
                       trans_dropout=0.1).items():
        setattr(dargs, k_, v_)
    D = models.get_model.get_model("diffusion", vocab, _Log(), dargs).to(dev)
    D.load_state_dict(torch.load(f"{DIRECTOR_DIR}/best_acc_net_1_0.8_0.0_0.2.pth", map_location=dev))
    D.eval()
    lg["director"], lg["director_meanpath"] = [], []
    torch.manual_seed(SEED)
    for i in range(0, len(xte), BATCH):
        ids = xte[i:i + BATCH].long().to(dev)
        s = t_states(T, ids)
        lg["teacher"].append(readout(T, s[-1]).float().cpu())
        for k, n in flows.items():
            lg[k].append(readout(T, rollout(net, s[0], n)[0]).float().cpu())
        lg["director"].append(D(ids, train=False).float().cpu())
        x = D.pos_encoder(D.embedding(ids))
        for t in range(D.ViT_depth):
            x = D.forward_step(x, torch.full((x.shape[0],), t, device=dev))[0]
        x = D.solution_head_1(D.ln(x)) + x
        lg["director_meanpath"].append(D.solution_head_2(x.mean(1)).float().cpu())
    lt = torch.cat(lg["teacher"])
    pt = F.softmax(lt, 1)
    for k, v in lg.items():
        L = torch.cat(v)
        sm = F.softmax(L, 1)
        r = authors_metrics(sm.numpy(), L.numpy(), tgt)
        r["agree"] = 100 * (sm.argmax(1) == pt.argmax(1)).float().mean().item()
        r["kl_teacher"] = F.kl_div(F.log_softmax(L, 1), F.log_softmax(lt, 1), log_target=True,
                                   reduction="batchmean").item()
        r["mean_abs_dp"] = (sm[:, 1] - pt[:, 1]).abs().mean().item()
        out[k] = r
        print(f"{k:22s} " + " ".join(f"{m} {r[m]:.3f}" for m in ("Acc.", "agree", "kl_teacher", "AURC", "AUROC",
                                                                    "FPR", "ECE", "NLL", "Brier")), flush=True)
    json.dump(out, open(f"{OUT}/{TAG}_s{SEED}_eval{'_smoke' if SMOKE else ''}.json", "w"), indent=1)
    print(f"EVAL_DONE {TAG} s{SEED}", flush=True)


if __name__ == "__main__":
    {"train": train, "eval": evaluate}[MODE]()
