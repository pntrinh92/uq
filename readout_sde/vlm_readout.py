"""Thermalized answer token of a vision-language model (2026-12-17): the class-token thermostat of rsde2.py on Qwen3-VL.

The last prompt token ("\\n" after "assistant") is the same for every question, it reads the image and the question through the cached keys / values,
and its final state gives the answer: the same structure as the class token of a ViT. So the same SDE applies: after layer k < K - 1
    c <- mu_k + a (c - mu_k) + sqrt(1 - a^2) Sigma_k^1/2 xi,        (mu_k, Sigma_k) = law of this token over training questions,
S particles, one prefill, prediction = mean of the softmax over the option letters.

Questions: ImageNet images (the same calB / test / V2 / Sketch / R / A / C images as the ViT runs, 224 x 224) with ten options: the true class and the
nine classes that ViT-B ranks highest among the others, in random order (fixed per image).

  python vlm_readout.py options                       ViT-B ranking of the classes for every set (distractors)
  python vlm_readout.py fit MODEL [--n_fit 20000]     law of the answer token over training questions
  python vlm_readout.py run MODEL TAG cfg ... [--n 2500] [--S 32]      ou:s  Gam:G  opt:G  perm:m (average over m option orders, m prefills)
"""
import argparse, glob, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, torch.nn.functional as F  # noqa: E402
import rsde2  # noqa: E402
from readout_compile import rates  # noqa: E402

dev = torch.device("cuda"); DIR = "/ephemeral/trinhpn_uq/rsde/vlm"; RES = "/ephemeral/trinhpn_uq/rsde/res"; LET = "ABCDEFGHIJ"; NOPT = 10; SETS = "calB,test,v2,sketch,r,a,c"


def class_names():
    from timm.data import ImageNetInfo
    i = ImageNetInfo(); n = [i.index_to_description(k).split(",")[0].strip() for k in range(1000)]; n[134], n[517], n[639] = "crane (bird)", "crane (machine)", "tank suit"; assert len(set(n)) == 1000; return n


def train_items(n, skip=0):
    """(jpeg bytes, label) of n training images, spread over the local shards"""
    import pyarrow.parquet as pq
    fs = sorted(glob.glob(f"{rsde2.IMAGENET}/train-*.parquet")); it, ys = [], []
    for f in fs:
        t = pq.read_table(f, columns=["image", "label"]); m = len(t); q = np.linspace(0, m - 1, 2 * math.ceil(n / len(fs)) + 2).astype(int)[skip::2][: math.ceil(n / len(fs))]
        t = t.take(q); it += [d["bytes"] for d in t.column("image").to_pylist()]; ys += t.column("label").to_pylist()
    return it[:n], np.array(ys[:n])


def options(a):
    from exact_flow import Fast, TEACHER
    os.makedirs(DIR, exist_ok=True); R = Fast(TEACHER, 50)
    @torch.no_grad()
    def top(x, cm=None): l = R.env(R.imgs(x))[4]; l = l if cm is None else l[:, cm]; return l.topk(NOPT + 1, -1).indices.cpu().numpy().astype(np.int16)
    for st in SETS.split(","):
        arr = np.load(f"{rsde2.U8}/{st}.npy", mmap_mode="r"); mt = dict(np.load(f"{rsde2.U8}/{st}_meta.npz")); cm = torch.from_numpy(mt["cmap"]).to(dev) if "cmap" in mt else None
        t = np.concatenate([top(np.asarray(arr[i:i + 50]), cm) for i in range(0, len(arr), 50)]); np.save(f"{DIR}/top_{st}.npy", t); print(st, t.shape, "ViT-B accuracy", round(100 * float((t[:, 0] == mt["y"]).mean()), 2), flush=True)
    for nm, skip in (("trainA", 0), ("trainB", 1)):          # two disjoint sets of training questions: laws / compile
        it, ys = train_items(a.n_fit, skip); dl = torch.utils.data.DataLoader(rsde2.Bytes(it, ys), batch_size=50, num_workers=16); X, T = [], []
        for x, _ in dl: X.append(x.numpy()); T.append(top(x))
        np.save(f"{DIR}/{nm}.npy", np.concatenate(X)); np.save(f"{DIR}/top_{nm}.npy", np.concatenate(T)); np.save(f"{DIR}/y_{nm}.npy", ys); print(nm, len(ys), "ViT-B accuracy", round(100 * float((np.concatenate(T)[:, 0] == ys).mean()), 2), flush=True)


def question_set(st, n=0):
    """images (memory map), index, labels, options (n, NOPT) as class ids, position of the true class"""
    if st.startswith("train"): arr, y, cm = np.load(f"{DIR}/{st}.npy", mmap_mode="r"), np.load(f"{DIR}/y_{st}.npy"), None
    else: arr = np.load(f"{rsde2.U8}/{st}.npy", mmap_mode="r"); mt = dict(np.load(f"{rsde2.U8}/{st}_meta.npz")); y, cm = mt["y"], mt.get("cmap")
    top = np.load(f"{DIR}/top_{st}.npy"); ix = np.arange(len(arr)); ix = ix[:: max(1, len(ix) // n)][:n] if n else ix; O, pos = [], []
    for i in ix:
        c = [t for t in top[i] if t != y[i]][: NOPT - 1] + [y[i]]; p = np.random.default_rng([int(i), 11]).permutation(NOPT); c = np.array(c)[p]; pos.append(int(np.where(p == NOPT - 1)[0][0])); O.append(cm[c] if cm is not None else c)
    return arr, ix, np.array(O), np.array(pos)


class VLM:
    def __init__(s, name):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        s.proc = AutoProcessor.from_pretrained(name, token=False); s.tok = s.proc.tokenizer; s.tok.padding_side = "left"; s.name = name
        s.net = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa", token=False).to(dev).eval().requires_grad_(False); lm = s.net.model.language_model; s.lm, s.layers = lm, lm.layers
        a = s.layers[0].self_attn; s.K, s.D, s.dh = len(s.layers), lm.config.hidden_size, a.head_dim; s.H = a.q_proj.out_features // s.dh; s.Hk = a.k_proj.out_features // s.dh
        ids = [s.tok.encode(c, add_special_tokens=False) for c in LET]; assert all(len(i) == 1 for i in ids); s.let = torch.tensor([i[0] for i in ids], device=dev); s.W = s.net.lm_head.weight[s.let].float(); s.names = class_names(); s.cap = {}
        s.layers[0].register_forward_pre_hook(lambda m, i, k: s.cap.__setitem__("c0", (i[0] if i else k["hidden_states"])[:, -1].float()), with_kwargs=True)
        s.st = [None] * s.K; [ly.register_forward_hook(lambda m, i, o, k=k: s.st.__setitem__(k, (o[0] if isinstance(o, tuple) else o)[:, -1].float())) for k, ly in enumerate(s.layers)]; lm.rotary_emb.register_forward_hook(lambda m, i, o: s.cap.__setitem__("rope", (o[0][:, -1:], o[1][:, -1:])))
        s.ip = s.proc.image_processor; print(f"{name}: {s.K} layers, width {s.D}, {s.H}/{s.Hk} heads", flush=True)

    def text(s, opts):
        q = "What is the main object in this image?\n" + "\n".join(f"{LET[j]}. {s.names[c]}" for j, c in enumerate(opts)) + "\nAnswer with the option's letter from the given choices directly."
        return s.proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], tokenize=False, add_generation_prompt=True)

    def inputs(s, imgs, opts):
        """uint8 images (B, 3, 224, 224) and options -> model inputs (left padding)"""
        from PIL import Image
        return s.proc(text=[s.text(o) for o in opts], images=[Image.fromarray(x.transpose(1, 2, 0)) for x in imgs], padding=True, return_tensors="pt").to(dev)

    @torch.no_grad()
    def env(s, inp):
        """one prefill. ctx = keys / values of all tokens but the last, padding mask, rotary terms of the last position"""
        s.net.model.rope_deltas = None; out = s.net.model(**inp, use_cache=True); pk = out.past_key_values; KV = [(pk.layers[k].keys[:, :, :-1], pk.layers[k].values[:, :, :-1]) for k in range(s.K)]
        return (KV, inp["attention_mask"][:, :-1].bool(), *s.cap["rope"]), s.cap["c0"], s.head(s.st[-1])

    def head(s, c): return s.lm.norm(c.to(torch.bfloat16)).float() @ s.W.T

    def block(s, k, c, ctx, w=None):
        """layer k for the answer token; c (B, S, D) in fp32, every particle attends to the cached tokens and to itself"""
        KV, mask, cos, sin = ctx; (K_, V_), ly = KV[k], s.layers[k]; a = ly.self_attn; B, S, _ = c.shape; dt = torch.bfloat16; x = ly.input_layernorm(c.to(dt)); sc = s.dh ** -0.5
        q, kk, v = a.q_proj(x).view(B, S, s.H, s.dh), a.k_proj(x).view(B, S, s.Hk, s.dh), a.v_proj(x).view(B, S, s.Hk, s.dh)
        if hasattr(a, "q_norm"): q, kk = a.q_norm(q), a.k_norm(kk)
        cs, sn = cos[:, :, None].to(dt), sin[:, :, None].to(dt); rot = lambda t: torch.cat([-t[..., s.dh // 2:], t[..., : s.dh // 2]], -1); q, kk = q * cs + rot(q) * sn, kk * cs + rot(kk) * sn; q = q.view(B, S, s.Hk, s.H // s.Hk, s.dh)
        l = torch.cat([(q * kk[:, :, :, None]).sum(-1, keepdim=True), torch.einsum("bshgd,bhnd->bshgn", q, K_)], -1).float() * sc; l[..., 1:].masked_fill_(~mask[:, None, None, None], float("-inf")); p = l.softmax(-1).to(dt)
        o = torch.einsum("bshgn,bhnd->bshgd", p[..., 1:], V_) + p[..., :1] * v[:, :, :, None]; c = c + a.o_proj(o.reshape(B, S, s.H * s.dh)).float(); return c + ly.mlp(ly.post_attention_layernorm(c.to(dt))).float()

    @torch.no_grad()
    def path(s, ctx, c0):
        c, st = c0[:, None], []
        for k in range(s.K): c = s.block(k, c, ctx); st.append(c[:, 0])
        return torch.stack(st, 1), s.head(c[:, 0])


def law_path(a): return f"{DIR}/laws_{a.model.split('/')[-1]}{'_' + a.lora.replace(':', '_') if a.lora else ''}.pt"


def model(a):
    """the network, or one of its compiled versions (vlm_compile.py) with --lora TAG:arm"""
    V = VLM(a.model)
    if a.lora: from vlm_compile import attach; attach(V, a.lora)
    return V


def loader(V, arr, ix, O, bs):
    """processor work in threads, a few batches ahead"""
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(4); js = list(range(0, len(ix), bs)); get = lambda i: V.inputs(np.asarray(arr[np.sort(ix[i:i + bs])]), O[i:i + bs]); fut = []
    for i in js[:4]: fut.append(ex.submit(get, i))
    for n, i in enumerate(js):
        yield i, fut.pop(0).result()
        if n + 4 < len(js): fut.append(ex.submit(get, js[n + 4]))


def fit(a):
    V = model(a); arr, ix, O, pos = question_set("trainA", a.n_fit); n, t0, ok, agree = 0, time.time(), 0, 0; su, sc = torch.zeros(V.K, V.D, dtype=torch.float64, device=dev), torch.zeros(V.K, V.D, V.D, dtype=torch.float32, device=dev)
    for i, inp in loader(V, arr, ix, O, a.bs):
        ctx, c0, l = V.env(inp); st = torch.stack(V.st, 1); l0 = V.path(ctx, c0)[1] if n < 200 else l; ref = st.mean(0) if n == 0 else ref; d = st - ref; su += d.double().sum(0); sc.baddbmm_(d.permute(1, 2, 0), d.permute(1, 0, 2)); n += len(st); y = torch.from_numpy(pos[i:i + a.bs]).to(dev); ok += int((l.argmax(1) == y).sum()); agree += int((l.argmax(1) == l0.argmax(1)).sum())
        if (i // a.bs) % 50 == 0: print(f"  {n} questions {time.time() - t0:.0f}s accuracy {100 * ok / n:.2f}%, own path = model on {100 * agree / n:.2f}%, start state identical {float((c0 - c0[:1]).abs().max()):.1e}", flush=True)
        if n % 4000 < a.bs or n >= len(ix): m = (su / n).cpu(); torch.save(dict(mu=(ref.cpu().double() + m).float(), C=torch.stack([(sc[k].cpu().double() / n - torch.outer(m[k], m[k])).float() for k in range(V.K)]), n=n), law_path(a) + ".part")   # on the CPU: little GPU memory is left
    os.replace(law_path(a) + ".part", law_path(a)); print("saved", law_path(a), n, f"training accuracy {100 * ok / n:.2f}%", flush=True)


@torch.no_grad()
def run(a):
    from scipy.optimize import minimize_scalar
    V = model(a); z = torch.load(law_path(a)); mu, Ls = z["mu"].to(dev), []
    for k in range(V.K): l, U = torch.linalg.eigh(z["C"][k].double().to(dev)); Ls.append((U * l.clamp_min(1e-3 * l.mean()).sqrt()).float())
    del z; sde = [c for c in a.cfg if not c.startswith("perm")]; Q, S = len(sde), a.S; al = torch.exp(-torch.tensor([rates(c, V.K) for c in sde], device=dev)).float(); cfgs = ["base"] + a.cfg; rec, T, Y = {c: {} for c in cfgs}, {}, {}
    for st in a.sets.split(","):
        arr, ix, O, pos = question_set(st, a.n); P = {c: [] for c in cfgs}; t0 = time.time()
        for i, inp in loader(V, arr, ix, O, a.bs):
            ctx, c0, _ = V.env(inp); B = len(c0); gen = torch.Generator(dev).manual_seed(1009 * i + 1); c = c0[:, None].expand(B, 1 + Q * S, V.D)
            for k in range(V.K):
                c = V.block(k, c, ctx)
                if k < V.K - 1 and Q: q = al[:, k].repeat_interleave(S)[None, :, None]; b, c = c[:, :1], c[:, 1:]; c = torch.cat([b, mu[k] + q * (c - mu[k]) + (1 - q * q).clamp_min(0).sqrt() * (torch.randn(B, S, V.D, device=dev, generator=gen) @ Ls[k].T).repeat(1, Q, 1)], 1)
            p = V.head(c).softmax(-1); P["base"].append(p[:, 0].cpu()); p = p[:, 1:].view(B, Q, S, -1).mean(2).cpu() if Q else None
            for j, nm in enumerate(sde): P[nm].append(p[:, j])
            for nm in (c for c in a.cfg if c.startswith("perm")):       # the same question with m orders of the options (the first order is the plain pass)
                m = int(nm.split(":")[1]); q = P["base"][-1].clone()
                for r in range(1, m):
                    pr = np.stack([np.random.default_rng([int(j), r, 5]).permutation(NOPT) for j in ix[i:i + B]]); o = np.take_along_axis(O[i:i + B], pr, 1); ctx2, c2, _ = V.env(V.inputs(np.asarray(arr[np.sort(ix[i:i + B])]), o)); pp = V.path(ctx2, c2)[1].softmax(-1).cpu(); q += torch.zeros_like(q).scatter_(1, torch.from_numpy(pr), pp)
                P[nm].append(q / m)
        y = torch.from_numpy(pos).long(); Y[st] = pos
        for c in cfgs:
            lp = torch.cat(P[c]).double().clamp_min(1e-12).log()
            if st == "calB": T[c] = float(np.exp(minimize_scalar(lambda t: float(F.cross_entropy(lp / np.exp(t), y)), bounds=(-2, 2), method="bounded").x))
            lt = (lp / T[c]).log_softmax(-1); pp, oh = lp.exp(), F.one_hot(y, NOPT)
            rec[c][st] = dict(pred=lp.argmax(1), nll=-lp.gather(1, y[:, None])[:, 0], conf=lp.max(1).values.exp(), nll_ts=-lt.gather(1, y[:, None])[:, 0], conf_ts=lt.max(1).values.exp(), ent=-(pp * lp).sum(1), brier=((pp - oh) ** 2).sum(1), brier_ts=((lt.exp() - oh) ** 2).sum(1))
            r = rec[c][st]; print(f"{st:6s} {c:10s} T {T[c]:.2f} | acc {100 * float((r['pred'] == y).double().mean()):.2f} NLL {float(r['nll'].mean()):.4f} | +TS NLL {float(r['nll_ts'].mean()):.4f} ECE {rsde2.ece(r['conf_ts'].numpy(), (r['pred'] == y).double().numpy()):.2f}", flush=True)
        print(f"-- {st} {len(ix)} questions {time.time() - t0:.0f}s", flush=True)
    np.savez(f"{RES}/{a.tag}.npz", cfgs=cfgs, T=[T[c] for c in cfgs], **{f"{c}|{st}|{k}": v.numpy().astype(np.float32) for c in cfgs for st in rec[c] for k, v in rec[c][st].items()}, **{f"y|{st}": v for st, v in Y.items()}); print("DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("model", nargs="?", default=""); ap.add_argument("tag", nargs="?", default=""); ap.add_argument("cfg", nargs="*"); ap.add_argument("--n", type=int, default=2500); ap.add_argument("--n_fit", type=int, default=20000)
    ap.add_argument("--S", type=int, default=32); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--sets", default=SETS); ap.add_argument("--lora", default=""); ap.add_argument("--mem", type=float, default=0.12); a = ap.parse_args(); torch.cuda.set_per_process_memory_fraction(a.mem); dict(options=options, fit=fit, run=run)[a.cmd](a)
