"""NLP rows of the 12-12 deck: interpolated-block field (exp5i, one weight set per block) vs its baselines on IMDB / CoLA.
Mean +- population std over seeds (as nlp_aggregate.py). -> results/nlp_1212.json"""
import glob, json
import numpy as np
D = "/data/trinhpn/uq_nlp"
out = {}
for task, splits in (("imdb", [""]), ("cola", ["test/", "ood/"])):
    ev = {t: {f.split("_s")[-1][0]: json.load(open(f)) for f in sorted(glob.glob(f"{D}/{task}/{t}_s[0-9]_eval.json"))}
          for t in ("exp5i", "ours_d1")}
    lg = {t: [json.load(open(f))["params"] for f in sorted(glob.glob(f"{D}/{task}/{t}_s[0-9]_log.json"))][0] for t in ev}
    out[f"{task}_params"] = lg
    for sp in splits:
        r = {}
        for name, t, k in [("teacher", "exp5i", "teacher"), ("director", "exp5i", "director")] + \
                [(f"{t}_n{n}", t, f"{t}_n{n}") for t in ev for n in (3, 5, 10, 20, 40)]:
            v = [e[sp + k] for e in ev[t].values() if sp + k in e]
            if v:
                r[name] = {"seeds": len(v), **{m: [float(np.mean([x[m] for x in v])), float(np.std([x[m] for x in v]))] for m in v[0]}}
        # paired differences exp5i - teacher
        r["paired"] = {m: [e[sp + "exp5i_n5"][m] - e[sp + "teacher"][m] for e in ev["exp5i"].values()] for m in e0} \
            if (e0 := next(iter(ev["exp5i"].values()))[sp + "teacher"]) else {}
        out[task + ("_" + sp[:-1] if sp else "")] = r
json.dump(out, open("/home/ai4life/trinhpn/uq/colaflow_pilots/results/nlp_1212.json", "w"), indent=1)
for s, r in out.items():
    if "params" in s: print(s, r); continue
    print("==", s)
    for n, m in r.items():
        if n == "paired": print("paired", {k: np.round(v, 3).tolist() for k, v in m.items() if k in ("Acc.", "MCC", "ECE", "NLL", "AURC", "AUROC")}); continue
        print(f"{n:12s} n={m['seeds']} " + " ".join(f"{c} {m[c][0]:.3f}±{m[c][1]:.2f}" for c in ("Acc.", "MCC", "agree", "kl_teacher", "ECE", "NLL", "Brier", "AURC", "AUROC") if c in m))
