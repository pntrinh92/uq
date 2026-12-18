"""Aggregate the NLP compile evaluations (compile_imdb.py / compile_cola.py eval) over seeds, 2026-12-05.

Rows: teacher (the authors' baseline Transformer), our compiled flow at n Euler steps (5 = one per block), the
endpoint-only variants, and the authors' DIRECTOR checkpoint (their stochastic forward). Columns: the authors' metrics
(their formulas; AURC and NLL shown on the scale of the reproduction tables, AURC x 1000 / 10 and NLL x 10), plus top-1
agreement with the teacher and KL(teacher || model). mean +- std over the seeds present.
Usage: python nlp_aggregate.py [imdb|cola]  ->  /data/trinhpn/uq_nlp/<task>/summary.{json,md}
"""
import glob
import json
import os
import sys

import numpy as np

TASK = sys.argv[1] if len(sys.argv) > 1 else "imdb"
D = f"/data/trinhpn/uq_nlp/{TASK}"
COLS = ["Acc.", "MCC", "agree", "kl_teacher", "AURC", "AUROC", "FPR", "ECE", "NLL", "Brier"]
SCALE = {"AURC": 0.1}
ROWS = [("teacher", "teacher", "Teacher (authors' baseline)"),
        ("ours_d1", "ours_d1_n5", "Ours, compiled, 5 steps"),
        ("ours_d1", "ours_d1_n3", "Ours, 3 steps"),
        ("ours_d1", "ours_d1_n10", "Ours, 10 steps"),
        ("ours_d1", "ours_d1_n40", "Ours, 40 steps"),
        ("ours_d2", "ours_d2_n5", "Ours, 2-block field, 5 steps"),
        ("ours_d1_diropt", "ours_d1_diropt_n5", "Ours, DIRECTOR optimizer, 5 steps"),
        ("end_d1", "end_d1_n5", "Endpoints only, 5 steps"),
        ("end_d1", "end_d1_n3", "Endpoints only, 3 steps"),
        ("end_d1", "end_d1_n10", "Endpoints only, 10 steps"),
        ("fmend_d1", "fmend_d1_n5", "FM + endpoints, 5 steps"),
        ("fmend_d1", "fmend_d1_n3", "FM + endpoints, 3 steps"),
        ("director", "director", "DIRECTOR (authors' checkpoint)")]


def load(tag):
    out = {}
    for f in sorted(glob.glob(f"{D}/{tag}_s[0-9]_eval.json")):
        out[int(f.split("_s")[-1][0])] = json.load(open(f))
    return out


def get(ev, key, split):
    return ev.get(key) if split is None else ev.get(f"{split}/{key}")


def table(split=None):
    evals = {t: load(t) for t in {r[0] for r in ROWS if r[0] not in ("teacher", "director")}}
    base = evals.get("ours_d1") or next((v for v in evals.values() if v), {})
    res, lines = {}, []
    cols = [c for c in COLS if c != "MCC" or TASK == "cola"]
    lines.append("| Model | seeds | " + " | ".join(cols) + " |")
    lines.append("|---|---|" + "---|" * len(cols))
    for tag, key, label in ROWS:
        src = base if tag in ("teacher", "director") else evals.get(tag, {})
        vals = {s: get(ev, key, split) for s, ev in src.items() if get(ev, key, split) is not None}
        if not vals:
            continue
        r = {"seeds": sorted(vals)}
        for c in cols:
            x = np.array([v[c] for v in vals.values()]) * SCALE.get(c, 1.0)
            r[c] = (float(x.mean()), float(x.std()))
        res[label] = r
        fmt = lambda c: f"{r[c][0]:.3f}" if c == "kl_teacher" else f"{r[c][0]:.2f}" + (f"±{r[c][1]:.2f}" if len(vals) > 1 else "")  # noqa: E731
        lines.append(f"| {label} | {','.join(map(str, r['seeds']))} | " + " | ".join(fmt(c) for c in cols) + " |")
    return res, lines


if __name__ == "__main__":
    splits = [None] if TASK == "imdb" else ["test", "ood"]
    out, md = {}, []
    for sp in splits:
        res, lines = table(sp)
        out[sp or "test"] = res
        md += [f"### {TASK.upper()} {sp or 'test'}", ""] + lines + [""]
    json.dump(out, open(f"{D}/summary.json", "w"), indent=1)
    open(f"{D}/summary.md", "w").write("\n".join(md))
    print("\n".join(md))
