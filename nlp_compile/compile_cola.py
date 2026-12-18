"""Compile the CoLA baseline Transformer of the DIRECTOR reproduction into one velocity field (2026-12-05).

Teacher: the authors' softmax ViT for CoLA (TransDiff/CoLA, `--depth 5 --model vit_cola`, d = 256, 4 heads, ELMo +
token + position embedding projected to d, mean pooling over all positions), checkpoint
results/vit_out/cola_softmax_vit_cola_<seed>/best_mcc_net_1.pth: the checkpoint DIRECTOR starts from.
Its attention adds the 0/1 matrix mask_i * mask_j to the logits (padding is not removed); the field gets the same
additive bias. Data: the authors' get_data(seed) split (80% train, 20% test) and their DataLoader (batch 32; the test
loader is not shuffled, and padding to the batch maximum is kept identical, since mean pooling includes padding).

Compile (all 5 blocks) with our label-free objective, as compile_imdb.py: flow matching on interpolants of consecutive
block states + ramp * (rollout state error over the 5 states + 0.1 KL(teacher || flow)); teacher embedding (ELMo
included) and head frozen. Field: FLOW_DEPTH DiT blocks (default 1, 4 heads, mlp_ratio 1 = DIRECTOR's CoLA transition
model size). Budget as DIRECTOR on CoLA: 100 epochs, batch 32. AdamW FLOW_LR (1e-3) with cosine decay.
Selection: none, the last epoch is used. (The authors select the baseline and DIRECTOR by MCC on the test loader:
CoLA has no validation split in their code. We do not.)

Evaluation with the authors' val.validation (Acc, MCC = mean of per-batch MCC, AUROC, AUPR, FPR, AURC, ECE, NLL,
Brier) on the test split and on the out-of-domain dev set, plus agreement and KL with the teacher, for the teacher, our
flow at 3/5/10/20/40 Euler steps, and the authors' DIRECTOR checkpoint of the same seed.

ELMo cache: allennlp's ELMo biLM loops over time steps in Python and takes 3-5 s per batch of 32 on our shared GPUs
(100 epochs would take ~19 h per seed). ELMo's biLM is frozen, so its three layer activations are computed once per
sentence (`cache` mode, one pass: seed-0 training order, then test, then out-of-domain; the biLM is stateful, so this
fixes one realization of its carried state) and every model's own trainable scalar mix, token embedding, position
embedding and projection are applied on top. Teacher, flow and DIRECTOR all read the same cached activations; a batch
with a sentence missing from the cache (the authors' loader appends '@pad' to sentences of a max-length-5 batch) runs
the original ELMo.

Usage (cola env): python compile_cola.py cache 0  (once), then python compile_cola.py train|eval <seed>  -> /data/trinhpn/uq_nlp/cola/<tag>_s<seed>{.pt,_log.json,_eval.json}
"""
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

COLA = "/ephemeral/trinhpn_uq/director_repro/TransDiff/CoLA"
OUT = os.environ.get("NLP_OUT", "/data/trinhpn/uq_nlp/cola")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, COLA)
os.chdir(COLA)
MODE, SEED = sys.argv[1], int(sys.argv[2])
sys.argv = [sys.argv[0], "--depth", "5", "--attn-type", "softmax", "--model", "vit_cola", "--seed", str(SEED)]
import models.get_model  # noqa: E402
import val  # noqa: E402
from data_loader import DataLoader, get_data, get_vocab  # noqa: E402
from utils.train_utils import get_args_parser  # noqa: E402

K = 5
DEPTH = int(os.environ.get("FLOW_DEPTH", "1"))
# Time-routed experts with weights interpolated in t (2026-12-10, interp_experts.py): FLOW_EXPERTS=E > 0 replaces the
# DiT field by E teacher-initialized blocks whose weights are interpolated in t (F continuous in t, one block per step).
EXPERTS = int(os.environ.get("FLOW_EXPERTS", "0"))
LR = float(os.environ.get("FLOW_LR", "1e-3"))
EPOCHS = int(os.environ.get("FLOW_EPOCHS", "100"))
TAG = os.environ.get("FLOW_TAG", f"ours_d{DEPTH}")
if EXPERTS and "FLOW_TAG" not in os.environ:
    TAG = f"exp{EXPERTS}i"
SMOKE = os.environ.get("FLOW_SMOKE") == "1"
LAM_STATE, LAM_KL = 1.0, 0.1
ROLLOUT_START = int(os.environ.get("FLOW_ROLLOUT_START", "1000"))
TEACHER = f"{COLA}/results/vit_out/cola_softmax_vit_cola_{SEED}/best_mcc_net_1.pth"
DIRECTOR = f"{COLA}/results/diffusion/cola_softmax_diffusion_{SEED}_transformer_1_4_1.0_0.1_0.0005_100/best_mcc_net_1_0.8_0.0_0.2.pth"
dev = torch.device("cuda")
RAW = ['./data/cola_public/raw/in_domain_train.tsv', './data/cola_public/raw/in_domain_dev.tsv']
OOD = ['./data/cola_public/raw/out_of_domain_dev.tsv']


ELMO_CACHE = "/data/trinhpn/uq_nlp/cola/elmo_acts.pt"
_ACTS = {}


def _sent_acts(E, sents):
    """The three ELMo layer activations of each sentence, sentence boundaries removed: list of (3, len, 1024)."""
    from allennlp.modules.elmo import batch_to_ids
    from allennlp.nn.util import remove_sentence_boundaries
    out = E.elmo._elmo_lstm(batch_to_ids(sents).to(dev))
    layers = [remove_sentence_boundaries(a, out["mask"])[0] for a in out["activations"]]
    return [torch.stack([la[i, :len(sn)] for la in layers]) for i, sn in enumerate(sents)]


def cached_embedding(E):
    """Replace E.forward (vit_cola / diffusion Embeddings) by the same computation on cached ELMo activations."""
    orig = E.forward

    def forward(input_data, pos, data=None):
        b, n = input_data.shape
        acts = torch.zeros(3, b, n, 1024, device=input_data.device)
        for i, sn in enumerate(data):
            a = _ACTS.get(tuple(sn))
            if a is None or a.shape[1] != len(sn):
                return orig(input_data, pos, data)
            acts[:, i, :len(sn)] = a.float()
        rep = E.elmo.scalar_mix_0([acts[0], acts[1], acts[2]])
        out = torch.cat([rep, E.token_embeds(input_data)], dim=-1) + E.pos_embeds(pos)
        return E.dropout(E.project(out))
    E.forward = forward
    return E


@torch.no_grad()
def build_cache():
    args, (dtr, gtr, dte, gte, dood, good), w2i, T = setup(use_cache=False)
    acts, t0 = {}, time.time()
    order = list(dtr)
    random.Random(0).shuffle(order)
    for name, sents in (("train", order), ("test", dte), ("ood", dood)):
        uniq = [s for s in dict.fromkeys(tuple(x) for x in sents) if s not in acts]
        for i in range(0, len(uniq), 32):
            chunk = [list(x) for x in uniq[i:i + 32]]
            for sn, a in zip(chunk, _sent_acts(T.embedding, chunk)):
                acts[tuple(sn)] = a.half().cpu()
            if i % 1600 == 0:
                print(name, i, len(uniq), f"{(time.time() - t0) / 60:.1f} min", flush=True)
    torch.save(acts, ELMO_CACHE)
    print(f"CACHE_DONE {len(acts)} sentences", flush=True)


class _Log:
    def info(self, *a):
        pass


def setup(use_cache=True):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    args = get_args_parser()
    dtr, gtr, dte, gte, dood, good = get_data(RAW, OOD, SEED)
    w2i, _ = get_vocab(dtr, args.min_word_count)
    T = models.get_model.get_model("vit_cola", len(w2i), _Log(), args)
    T.load_state_dict(torch.load(TEACHER, map_location="cpu"))
    T = T.to(dev).eval()
    for p in T.parameters():
        p.requires_grad_(False)
    if use_cache:
        if not _ACTS:
            _ACTS.update({k: v.to(dev) for k, v in torch.load(ELMO_CACHE).items()})
        cached_embedding(T.embedding)
    return args, (dtr, gtr, dte, gte, dood, good), w2i, T


def next_batch(loader):
    """The authors' loader fills its tensors element by element; on a CUDA device that is hundreds of tiny copies
    per batch (2 s per step on a shared GPU), so it builds them on the CPU and they are moved here."""
    data, inp, mask, pos, ans = loader.__load_next__()
    return data, inp.to(dev), mask.to(dev), pos.to(dev), ans.to(dev)


def bias_of(mask):
    m = mask.float()
    return (m[:, :, None] * m[:, None, :])[:, None]   # (b, 1, n, n), added to the attention logits as the teacher does


@torch.no_grad()
def t_states(T, inputs, pos, mask, data):
    x = T.embedding(inputs, pos, data)
    s = [x]
    for enc in T.enc:
        x = enc(x, mask)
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

    def forward(self, x, c, bias):
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(F.silu(c))[:, None].chunk(6, dim=-1)
        h = self.norm1(x) * (1 + sc1) + sh1
        B, N, D = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D // self.heads) + bias
        a = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, N, D)
        x = x + g1 * self.proj(a)
        h = self.norm2(x) * (1 + sc2) + sh2
        return x + g2 * self.fc2(F.gelu(self.fc1(h)))


class Flow(nn.Module):
    def __init__(self, d=256, depth=DEPTH, heads=4):
        super().__init__()
        self.d = d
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

    def raw(self, x, t, bias):
        c = self.t_mlp(temb(t))
        for b in self.blocks:
            x = b(x, c, bias)
        sh, sc = self.ada(F.silu(c))[:, None].chunk(2, dim=-1)
        return self.out(self.norm(x) * (1 + sc) + sh)

    def forward(self, x, t, bias):
        k = self.kidx(t)
        return self.v_sigma[k][:, None] * self.raw(x, t, bias) + self.v_mu[k][:, None]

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


def rollout(net, x, bias, n=K):
    states, dt = [], 1.0 / n
    for j in range(n):
        x = x + dt * net(x, torch.full((x.shape[0],), j * dt, device=x.device), bias)
        states.append(x)
    return x, states


@torch.no_grad()
def stats(T, loader, d):
    """Per-block, per-channel mean / std of 5 (s_{k+1} - s_k) and std of s_{k+1}, over valid (non-padding) tokens."""
    s1 = torch.zeros(K, d, device=dev, dtype=torch.float64)
    s2, q1, q2, cnt = s1.clone(), s1.clone(), s1.clone(), 0
    for _ in range(min(loader.num_batches, 60)):
        data, inp, mask, pos, _ = next_batch(loader)
        s = t_states(T, inp, pos, mask, data)
        m = mask.bool()
        for k in range(K):
            v = (K * (s[k + 1] - s[k]))[m].double()
            st = s[k + 1][m].double()
            s1[k] += v.sum(0)
            s2[k] += (v ** 2).sum(0)
            q1[k] += st.sum(0)
            q2[k] += (st ** 2).sum(0)
        cnt += int(m.sum())
    mu = s1 / cnt
    return mu.float(), (s2 / cnt - mu ** 2).clamp_min(1e-8).sqrt().float(), \
        (q2 / cnt - (q1 / cnt) ** 2).clamp_min(1e-8).sqrt().float()


def train():
    args, (dtr, gtr, *_), w2i, T = setup()
    loader = DataLoader(dtr, gtr, 32, w2i, "cpu")
    if EXPERTS:
        net = make_field(T)
    else:
        net = Flow(d=args.hdim, heads=args.num_heads).to(dev)
        net.init_from_teacher(T)
    mu, sig, ssig = stats(T, loader, args.hdim)
    net.v_mu.copy_(mu)
    net.v_sigma.copy_(sig)
    spe = loader.num_batches if not SMOKE else 20
    epochs = EPOCHS if not SMOKE else 2
    total = spe * epochs
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    lr_at = lambda st: LR * min(1.0, (st + 1) / 200) * 0.5 * (1 + math.cos(math.pi * st / total))  # noqa: E731
    gen = torch.Generator(device=dev).manual_seed(SEED)
    log, step, t0 = [], 0, time.time()
    for ep in range(epochs):
        run = {"fm": 0.0, "state": 0.0, "kl": 0.0, "agree": 0.0}
        for _ in range(spe):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            data, inp, mask, pos, _ = next_batch(loader)
            s = t_states(T, inp, pos, mask, data)
            bias = bias_of(mask)
            lt = readout(T, s[-1])
            S = torch.stack(s, 1)
            n = inp.shape[0]
            kap = torch.randint(0, K, (n,), device=dev, generator=gen)
            u = torch.rand(n, device=dev, generator=gen)
            ar = torch.arange(n, device=dev)
            sk, sk1 = S[ar, kap], S[ar, kap + 1]
            xt = sk + u[:, None, None] * (sk1 - sk)
            tgt = (K * (sk1 - sk) - net.v_mu[kap][:, None]) / net.v_sigma[kap][:, None]
            fm = ((net.raw(xt, (kap + u) / K, bias) - tgt) ** 2).mean()   # all positions: padding is part of the
            loss = fm                                                     # state the mean-pooled head reads
            ramp = 1.0 if SMOKE else (0.0 if step < ROLLOUT_START else min(1.0, (step - ROLLOUT_START) / 1000))
            if ramp > 0:
                xr, st_ = rollout(net, s[0], bias)
                lf = readout(T, xr)
                kl = F.kl_div(F.log_softmax(lf, -1), F.log_softmax(lt, -1), log_target=True, reduction="batchmean")
                se = torch.stack([(((a - b_) / ssig[k]) ** 2).mean() for k, (a, b_) in enumerate(zip(st_, s[1:]))]).mean()
                loss = loss + ramp * (LAM_STATE * se + LAM_KL * kl)
                run["state"] += se.item()
                run["kl"] += kl.item()
                run["agree"] += (lf.argmax(1) == lt.argmax(1)).float().mean().item()
            run["fm"] += fm.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
        rec = {"epoch": ep, "step": step, "lr": lr_at(step - 1), **{k: v / spe for k, v in run.items()},
               "min": (time.time() - t0) / 60}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        torch.save(net.state_dict(), f"{OUT}/{TAG}_s{SEED}.pt")
        json.dump({"tag": TAG, "seed": SEED, "depth": DEPTH, "lr": LR, "epochs": epochs,
                   "params": sum(p.numel() for p in net.parameters()), "log": log},
                  open(f"{OUT}/{TAG}_s{SEED}_log.json", "w"), indent=1)
    print(f"TRAIN_DONE {TAG} s{SEED}", flush=True)


class FlowClassifier(nn.Module):
    """Teacher embedding -> compiled field (n Euler steps) -> teacher head; the authors' call signature."""

    def __init__(self, T, net, n):
        super().__init__()
        self.T, self.net, self.n = T, net, n

    def forward(self, inputs, positional, inputs_mask, data):
        x = self.T.embedding(inputs, positional, data)
        return readout(self.T, rollout(self.net, x, bias_of(inputs_mask), self.n)[0])


class Capture(nn.Module):
    """Records the logits of a wrapped model in loader order."""

    def __init__(self, m):
        super().__init__()
        self.m, self.logits = m, []

    def forward(self, *a, **kw):
        out = self.m(*a, **kw)
        self.logits.append(out.float().cpu())
        return out


@torch.no_grad()
def evaluate():
    args, (dtr, gtr, dte, gte, dood, good), w2i, T = setup()
    models_ = {"teacher": ("vit_cola", T)}
    ck = f"{OUT}/{TAG}_s{SEED}.pt"
    if os.path.exists(ck):
        net = make_field(T, torch.load(ck, map_location=dev))
        net.eval()
        for n in (3, 5, 10, 20, 40):
            models_[f"{TAG}_n{n}"] = ("vit_cola", FlowClassifier(T, net, n))
    dargs = get_args_parser()
    for k_, v_ in dict(model="diffusion", backbone="transformer", trans_depth=1, trans_num_heads=4, trans_mlp_ratio=1.0,
                       trans_dropout=0.1).items():
        setattr(dargs, k_, v_)
    D = models.get_model.get_model("diffusion", len(w2i), _Log(), dargs).to(dev)
    D.load_state_dict(torch.load(DIRECTOR, map_location=dev))
    cached_embedding(D.embedding)
    models_["director"] = ("diffusion", D)
    out = {}
    for split, (dd, gg) in (("test", (dte, gte)), ("ood", (dood, good))):
        lt = None
        for name, (mname, m) in models_.items():
            a = get_args_parser()
            a.model = mname
            torch.manual_seed(SEED)
            random.seed(SEED)
            cap = Capture(m).to(dev)   # passes through the authors' call signature (diffusion: train=False)
            loader = DataLoader([list(x) for x in dd], list(gg), 32, w2i, "cpu", shuffle=False)   # val moves to GPU
            r = val.validation(loader, cap, a)
            L = torch.cat(cap.logits)
            if lt is None:
                lt = L
            p, pt = F.softmax(L, 1), F.softmax(lt, 1)
            r = {k: float(v) for k, v in r.items()}
            r["agree"] = 100 * (p.argmax(1) == pt.argmax(1)).float().mean().item()
            r["kl_teacher"] = F.kl_div(F.log_softmax(L, 1), F.log_softmax(lt, 1), log_target=True,
                                       reduction="batchmean").item()
            out[f"{split}/{name}"] = r
            print(f"{split:4s} {name:18s} " + " ".join(f"{k} {r[k]:.3f}" for k in ("Acc.", "MCC", "agree", "kl_teacher",
                                                                                "AURC", "AUROC", "ECE", "NLL", "Brier")),
                  flush=True)
    json.dump(out, open(f"{OUT}/{TAG}_s{SEED}_eval{'_smoke' if SMOKE else ''}.json", "w"), indent=1)
    print(f"EVAL_DONE {TAG} s{SEED}", flush=True)


if __name__ == "__main__":
    {"train": train, "eval": evaluate, "cache": build_cache}[MODE]()
