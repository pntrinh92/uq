"""Flow-matching compile of a vision-language model (2026-12-17): the matched test of train_arms.py on the text layers of Qwen3-VL.

Every text layer is read as a field with a fixed clock, F(x, t_k) = Layer_k(x) - x. The student is the same network plus LoRA on the seven linear maps of
every layer: K steps and the FLOPs of the network. With s_k the network's state before layer k and d_k = Layer_k(s_k) - s_k, on all tokens of a question:
  roll   noisy rollout, drop-path DP on both residual branches: state error + LAM_KL KL(network || student) on the ten option letters
  fm     || F(s_k + u d_k, t_k) - d_k ||^2, u ~ U(0, 1), no noise         bm: the same at u = 0 (distillation without the flow)
  ce     LAM_CE cross-entropy of the true option
Arms: D = roll, E = roll + fm, F = roll + bm; suffix dp = no labels, dpce = with labels. All arms see the same questions, network pass and masks.
The first token (the same in every question, reads only itself, activation ~17,000) is a boundary term: no noise, no loss, no interpolation.
The image features injected after the first three layers (DeepStack) are impulses between two layers, equal for network and student.

  python vlm_compile.py check MODEL                             own layers against the model
  python vlm_compile.py train MODEL TAG --arms D_dp,E_dp [...]
  python vlm_compile.py sub MODEL network TAG:arm ... [--n 1000]         every layer in m Euler steps with the clock held: is the network a flow?
Evaluation with the thermostat: vlm_readout.py fit | run MODEL ... --lora TAG:arm
"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, torch.nn.functional as F  # noqa: E402
import vlm_readout as vr  # noqa: E402
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb  # noqa: E402

dev = vr.dev; DIR = f"{vr.DIR}/arms"; DT = torch.bfloat16
MAPS = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.o_proj", gate="mlp.gate_proj", up="mlp.up_proj", down="mlp.down_proj")


class Stop(Exception): pass


def lin(m, x, ab):
    y = m(x); return y if ab is None else y + F.linear(F.linear(x, ab[0].to(x.dtype)), ab[1].to(x.dtype))


def layer(ly, x, ctx, P=None, m1=None, m2=None):
    """one text layer on all tokens, residual sums in fp32; P = LoRA pairs of this layer, m1 / m2 = drop-path masks of the two branches"""
    a, f = ly.self_attn, ly.mlp; g = (lambda n: None) if P is None else P.get; B, N, _ = x.shape; sh = (B, N, -1, a.head_dim); h = ly.input_layernorm(x.to(DT))
    q, k, v = a.q_norm(lin(a.q_proj, h, g("q")).view(sh)).transpose(1, 2), a.k_norm(lin(a.k_proj, h, g("k")).view(sh)).transpose(1, 2), lin(a.v_proj, h, g("v")).view(sh).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *ctx["rope"]); r = a.num_key_value_groups; k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx["mask"]).transpose(1, 2).reshape(B, N, -1); r = lin(a.o_proj, o, g("o")).float(); x = x + (r if m1 is None else r * m1)
    h = ly.post_attention_layernorm(x.to(DT)); r = lin(f.down_proj, f.act_fn(lin(f.gate_proj, h, g("gate"))) * lin(f.up_proj, h, g("up")), g("down")).float(); return x + (r if m2 is None else r * m2)


class Net:
    """inputs of layer 0 for a batch of questions, then the layers one by one"""
    def __init__(s, V):
        s.V, s.cap, s.on = V, {}, False; V.lm.register_forward_pre_hook(lambda m, i, k: s.cap.update(vis=k.get("visual_pos_masks"), deep=k.get("deepstack_visual_embeds")), with_kwargs=True)
        def h0(m, i, k):
            if s.on: s.cap.update(x=i[0] if i else k["hidden_states"], mask=k["attention_mask"], rope=k["position_embeddings"]); raise Stop
        V.layers[0].register_forward_pre_hook(h0, with_kwargs=True)

    @torch.no_grad()
    def start(s, inp):
        s.V.net.model.rope_deltas = None; s.on = True
        try: s.V.net.model(**inp, use_cache=False)
        except Stop: pass
        s.on = False; c, m = s.cap, inp["attention_mask"].bool(); B, N = m.shape; first = torch.zeros_like(m); first[torch.arange(B), m.int().argmax(1)] = True
        assert c["mask"].dtype == torch.bool; mask = c["mask"] | torch.eye(N, dtype=torch.bool, device=m.device)          # a padding token reads itself (no empty rows); nobody reads it
        return dict(mask=mask, rope=c["rope"], vis=c["vis"], deep=c["deep"], first=first[..., None], w=(m & ~first).float()), c["x"].float()

    def inject(s, k, x, ctx):
        if ctx["deep"] is None or k >= len(ctx["deep"]): return x
        a = torch.zeros_like(x); a[ctx["vis"]] = ctx["deep"][k].float(); return x + a

    @torch.no_grad()
    def path(s, x, ctx, P=None):
        """states before every layer (K + 1 of them) and outputs of the layers before the injection"""
        S, O = [x], []
        for k, ly in enumerate(s.V.layers): O.append(layer(ly, S[-1], ctx, None if P is None else P[k])); S.append(s.inject(k, O[-1], ctx))
        return S, O


def err(e, sd, w): return ((e / sd).pow(2).mean(-1) * w).sum() / w.sum()


class Questions(torch.utils.data.Dataset):
    """micro-batches of random training questions: the image (random mirror), the true class and nine distractors in a random order"""
    def __init__(s, V, B, n, seed, st="trainB"):
        s.V, s.B, s.n, s.seed, s.st, s.arr = V, B, n, seed, st, None; s.y, s.top = np.load(f"{vr.DIR}/y_{st}.npy"), np.load(f"{vr.DIR}/top_{st}.npy"); rng = np.random.default_rng([seed, 5]); ep = math.ceil(n * B / len(s.y)); s.ix = np.concatenate([rng.permutation(len(s.y)) for _ in range(ep)])[: n * B].reshape(n, B)
    def __len__(s): return s.n
    def __getitem__(s, i):
        from PIL import Image
        if s.arr is None: s.arr = np.load(f"{vr.DIR}/{s.st}.npy", mmap_mode="r")
        rng = np.random.default_rng([s.seed, i, 9]); T, pos, I = [], [], []
        for j in s.ix[i]:
            c = np.array([t for t in s.top[j] if t != s.y[j]][: vr.NOPT - 1] + [s.y[j]]); p = rng.permutation(vr.NOPT); pos.append(int(np.where(p == vr.NOPT - 1)[0][0])); T.append(s.V.text(c[p])); x = np.asarray(s.arr[j]).transpose(1, 2, 0); I.append(Image.fromarray(x[:, ::-1].copy() if rng.random() < .5 else x))
        return dict(s.V.proc(text=T, images=I, padding=True, return_tensors="pt")), torch.tensor(pos)


def stream(V, B, n, seed, workers=6):
    for inp, pos in torch.utils.data.DataLoader(Questions(V, B, n, seed), batch_size=None, num_workers=workers, prefetch_factor=4): yield {k: v.to(dev, non_blocking=True) for k, v in inp.items()}, pos.to(dev)


def parse(n): k, z = n.split("_"); return dict(fm=k == "E", bm=k == "F", ce="ce" in z)


def train(a):
    names = a.arms.split(","); spec = [parse(n) for n in names]; out = lambda n: f"{DIR}/{a.tag}_{n}.pt"; os.makedirs(DIR, exist_ok=True); assert not any(os.path.exists(out(n)) for n in names), "finished arm: use a new tag"
    V = vr.VLM(a.model); E = Net(V); K, D = V.K, V.D; nets = []
    for _ in names:          # the same start for every arm: B = 0 is the network itself
        g = torch.Generator(dev).manual_seed(a.seed); P = []
        for ly in V.layers: P.append({n: (((torch.rand(a.rank, ly.get_submodule(m).in_features, device=dev, generator=g) * 2 - 1) / math.sqrt(ly.get_submodule(m).in_features)).requires_grad_(True), torch.zeros(ly.get_submodule(m).out_features, a.rank, device=dev, requires_grad=True)) for n, m in MAPS.items()})
        nets.append(P)
    ps = [[t for p in P for ab in p.values() for t in ab] for P in nets]; opts = [torch.optim.AdamW(p, lr=a.lr, weight_decay=a.wd, fused=True) for p in ps]; lrf = lambda s: min(1., (s + 1) / a.warm) * .5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))
    it = stream(V, a.micro, a.nstat + (a.steps + 1) * a.nmicro, a.seed); t0 = time.time(); log = []; v1, v2, q1, q2, n = [torch.zeros(K, D, dtype=torch.float64, device=dev) for _ in range(4)] + [0.]
    for _ in range(a.nstat):          # scale of every channel over the tokens that carry a loss
        inp, _ = next(it); ctx, x0 = E.start(inp); S, O = E.path(x0, ctx); w = ctx["w"] > 0; n += int(w.sum())
        for k in range(K): d = (O[k] - S[k])[w].double(); v1[k] += d.sum(0); v2[k] += (d ** 2).sum(0); d = O[k][w].double(); q1[k] += d.sum(0); q2[k] += (d ** 2).sum(0)
    sd = lambda m1, m2: (lambda v: v.clamp_min(1e-4 * v.mean(-1, keepdim=True)).sqrt().float())(m2 / n - (m1 / n) ** 2); sv, ss = sd(v1, v2), sd(q1, q2)
    print(f"{a.tag}: {a.model}, arms {names}, LoRA r={a.rank}, {sum(p.numel() for p in ps[0]) / 1e6:.1f}M parameters each, steps {a.steps}, lr {a.lr}, questions per step {a.micro} x {a.nmicro}, drop-path {a.dp}, lam_kl {a.lam_kl}, lam_ce {a.lam_ce}, seed {a.seed}", flush=True); gen = torch.Generator(dev).manual_seed(a.seed + 1000)
    for step in range(a.steps + 1):
        rec = [{} for _ in names]; add = lambda r, k, v: r.__setitem__(k, r.get(k, 0.) + v.detach() / a.nmicro)
        for o in opts:
            o.zero_grad(set_to_none=True)
            for g in o.param_groups: g["lr"] = a.lr * lrf(step)
        for _ in range(a.nmicro):
            inp, pos = next(it); ctx, x0 = E.start(inp); S, O = E.path(x0, ctx); B, w, fst = len(x0), ctx["w"], ctx["first"]
            with torch.no_grad(): lt = V.head(S[-1][:, -1]).log_softmax(-1)
            kap = torch.randperm(K, device=dev, generator=gen)[: a.nblk].tolist(); u = torch.rand(a.nblk, B, 1, 1, device=dev, generator=gen); keep = (torch.rand(K, 2, B, 1, 1, device=dev, generator=gen) >= a.dp).float() / (1 - a.dp)
            for P, sp, r in zip(nets, spec, rec):
                if sp["fm"] or sp["bm"]:
                    for j, k in enumerate(kap):
                        d = O[k] - S[k]; xu = S[k] + u[j] * d * ~fst if sp["fm"] else S[k]; e = err(layer(V.layers[k], xu, ctx, P[k]) - xu - d, sv[k], w) / a.nblk; (a.lam_fm * e / a.nmicro).backward(); add(r, "fm" if sp["fm"] else "bm", e)
                c, e = x0, 0.
                for k in range(K): m1, m2 = torch.where(fst, 1., keep[k, 0]), torch.where(fst, 1., keep[k, 1]); c = layer(V.layers[k], c, ctx, P[k], m1, m2); e = e + err(c - O[k], ss[k], w) / K; c = E.inject(k, c, ctx)
                lq = V.head(c[:, -1]).log_softmax(-1); kl = (lt.exp() * (lt - lq)).sum(-1).mean(); ce = F.nll_loss(lq, pos); ((a.lam_st * e + a.lam_kl * kl + (a.lam_ce * ce if sp["ce"] else 0.)) / a.nmicro).backward()
                add(r, "state", e); add(r, "kl", kl); add(r, "ce", ce); add(r, "acc", (lq.argmax(-1) == pos).float().mean())
        for o, p in zip(opts, ps): torch.nn.utils.clip_grad_norm_(p, 1.0); o.step()
        if step % a.show == 0: z = dict(step=step, sec=round(time.time() - t0), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), **{n: {k: round(float(v), 4) for k, v in r.items()} for n, r in zip(names, rec)}); log.append(z); print(z, flush=True)
        if step and step % 500 == 0: [save(out(n) + (".part" if step < a.steps else ""), a, P, log) for n, P in zip(names, nets)]
    for n, P in zip(names, nets):
        save(out(n), a, P, log)
        if os.path.exists(out(n) + ".part"): os.remove(out(n) + ".part")
    print("ARMS_TRAIN_DONE", flush=True)


def save(f, a, P, log): torch.save(dict(model=a.model, args=vars(a), log=log, lora=[{n: (A.detach().cpu(), B.detach().cpu()) for n, (A, B) in p.items()} for p in P]), f)


def load(spec): t, n = spec.split(":"); return [{n: (A.to(dev), B.to(dev)) for n, (A, B) in p.items()} for p in torch.load(f"{DIR}/{t}_{n}.pt", map_location="cpu")["lora"]]


class LoRA(torch.nn.Module):
    def __init__(s, base, ab): super().__init__(); s.base, s.ab = base, ab; s.in_features, s.out_features = base.in_features, base.out_features
    def forward(s, x): return lin(s.base, x, s.ab)


def attach(V, spec):
    """put a trained arm into the model (used by vlm_readout.py)"""
    for ly, p in zip(V.layers, load(spec)):
        for n, m in MAPS.items(): par, _, ch = m.rpartition("."); setattr(ly.get_submodule(par), ch, LoRA(ly.get_submodule(m), p[n]))


@torch.no_grad()
def sub(a):
    from scipy.optimize import minimize_scalar
    V = vr.VLM(a.model); E = Net(V); ms = [int(m) for m in a.ms.split(",")]; specs = [a.tag] + a.more; nets = {s: None if s == "network" else load(s) for s in specs}; T = {}; res = {}; sets = ["calB", "test", "v2", "sketch", "r", "a", "c"]
    for st in sets:
        arr, ix, Op, pos = vr.question_set(st, a.n); y = torch.from_numpy(pos).long(); L = {(s, m): [] for s in specs for m in ms}
        for i, inp in vr.loader(V, arr, ix, Op, a.micro):
            ctx, x0 = E.start(inp); fst = ctx["first"]
            for s, P in nets.items():
                for m in ms:
                    x = x0
                    for k, ly in enumerate(V.layers):
                        p = None if P is None else P[k]; z = x
                        for j in range(m):
                            y1 = layer(ly, z, ctx, p); full = y1 if j == 0 else full; z = z + (y1 - z) * ~fst / m          # the first token waits, then jumps
                        x = E.inject(k, y1 if m == 1 else torch.where(fst, full, z), ctx)
                    L[s, m].append(V.head(x[:, -1]).cpu())
        for q in L:
            l = torch.cat(L[q]).double()
            if st == "calB": T[q] = float(np.exp(minimize_scalar(lambda t: float(F.cross_entropy(l / np.exp(t), y)), bounds=(-2, 2), method="bounded").x))
            res[q, st] = (100 * float((l.argmax(1) == y).double().mean()), float(F.cross_entropy(l / T[q], y)))
        print(st, {f"{s} x{m}": tuple(round(v, 4) for v in res[(s, m), st]) for s, m in L}, flush=True)
    print(f"{'network':24s} {'steps':>5s} | test acc    NLL | shift acc    NLL")
    for s in specs:
        for m in ms: v = np.mean([res[(s, m), q] for q in sets[2:]], 0); t = res[(s, m), "test"]; print(f"{s:24s} {V.K * m:5d} | {t[0]:8.2f} {t[1]:.4f} | {v[0]:9.2f} {v[1]:.4f}", flush=True)


@torch.no_grad()
def check(a):
    """own layers against the model: final logits of the ten letters; LoRA with B = 0 is the identity; gradient reaches every LoRA matrix"""
    V = vr.VLM(a.model); E = Net(V); arr, ix, Op, pos = vr.question_set("trainB", 32); inp = V.inputs(np.asarray(arr[np.sort(ix[:8])]), Op[:8]); l0 = V.env(inp)[2]; ctx, x0 = E.start(inp); S, O = E.path(x0, ctx); l1 = V.head(S[-1][:, -1])
    print("own layers vs model: max |dlogit|", float((l0 - l1).abs().max()), "same answer", float((l0.argmax(-1) == l1.argmax(-1)).float().mean()), "| tokens", tuple(ctx["w"].shape), "with loss", ctx["w"].sum(1).tolist(), "| padding rows finite", bool(torch.isfinite(S[-1]).all()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("model"); ap.add_argument("tag", nargs="?", default=""); ap.add_argument("more", nargs="*"); ap.add_argument("--arms", default="D_dp,E_dp"); ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--micro", type=int, default=8); ap.add_argument("--nmicro", type=int, default=4)
    ap.add_argument("--rank", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--wd", type=float, default=0.01); ap.add_argument("--warm", type=int, default=100); ap.add_argument("--dp", type=float, default=0.05); ap.add_argument("--nblk", type=int, default=4); ap.add_argument("--nstat", type=int, default=24)
    ap.add_argument("--lam_st", type=float, default=1.0); ap.add_argument("--lam_fm", type=float, default=1.0); ap.add_argument("--lam_kl", type=float, default=0.1); ap.add_argument("--lam_ce", type=float, default=0.3); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--show", type=int, default=50); ap.add_argument("--mem", type=float, default=0.14)
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--ms", default="1,2"); a = ap.parse_args(); torch.cuda.set_per_process_memory_fraction(a.mem); torch.backends.cuda.matmul.allow_tf32 = True; dict(train=train, sub=sub, check=check)[a.cmd](a)
