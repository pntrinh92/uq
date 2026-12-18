"""Collect the time-routed experts results (2026-12-10 night) into markdown tables.

Vision: colaflow_pilots/results/experts_<tag>_<ladder>.json (straight_eval, Euler, 12/24/48/96 steps, test set) and
imagenet_ladder/results/compile_final_<tag>.json. NLP: /data/trinhpn/uq_nlp/<task>/<tag>_s<seed>_eval.json (mean +- std
over the seeds present; n = Euler steps, n = 5 is the teacher's FLOPs). Missing files are skipped.

  python colaflow_pilots/experts_table.py
"""
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = f"{HERE}/results"
INL = f"{HERE}/../imagenet_ladder/results"
NLP = "/data/trinhpn/uq_nlp"

NOTE = {"ode_exp4": "E=4 hard", "ode_exp6": "E=6 hard", "ode_exp4ce": "E=4 hard + CE", "ode_exp3": "E=3 hard",
        "ode_exp12": "E=12 hard"}


def label(tag):
    if tag in NOTE:
        return NOTE[tag]
    m = re.fullmatch(r"ode_exp(\d+)i(_last|_ms|_step\d+)?", tag)
    if m:
        suffix = {None: "", "_last": " (last epoch)", "_ms": " + 12/24-step rollout fine-tune"}.get(
            m.group(2), f" @ {m.group(2)[5:]} steps" if m.group(2) else "")
        return f"E={m.group(1)} interp{suffix}"
    return tag


def vision():
    print("## Vision: Euler steps on the test set (12 steps = the ViT's FLOPs)\n")
    print("| data | run | acc@12 | agree@12 | NLL@12 | ECE@12 | acc@24 | acc@48 | acc@96 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for lad in ("cifar10", "cifar100", "imagenet"):
        files = sorted(glob.glob(f"{RES}/experts_ode_exp*_{lad}.json"))
        teacher = None
        rows = []
        for f in files:
            d = json.load(open(f))
            teacher = d.get("teacher", teacher)
            for tag, v in d.items():
                if not isinstance(v, dict) or "steps" not in v:
                    continue
                s = v["steps"]
                g = lambda n, k: (100 * s[str(n)][k]) if str(n) in s and k in s[str(n)] else float("nan")
                rows.append((label(tag), g(12, "acc"), g(12, "agree"), s.get("12", {}).get("nll", float("nan")),
                             g(12, "ece"), g(24, "acc"), g(48, "acc"), g(96, "acc")))
        if teacher:
            print(f"| {lad} | teacher | {100 * teacher['acc']:.2f} | 100 | {teacher['nll']:.3f} | "
                  f"{100 * teacher['ece']:.2f} | | | |")
        for r in sorted(rows):
            print(f"| {lad} | {r[0]} | {r[1]:.2f} | {r[2]:.2f} | {r[3]:.3f} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.2f} | "
                  f"{r[7]:.2f} |")
    fins = sorted(glob.glob(f"{INL}/compile_final_ode_exp*.json"))
    if fins:
        print("\nImageNet held-out (compile_flow.py final):\n")
        print("| run | acc | agree | top-5 agree | KL | params (M) |")
        print("|---|---|---|---|---|---|")
        for f in fins:
            d = json.load(open(f))
            print(f"| {label(d.get('tag', os.path.basename(f)))} ({os.path.basename(f)[14:-5]}) | {100 * d['acc']:.2f} | "
                  f"{100 * d['agree']:.2f} | {100 * d['top5_agree']:.2f} | {d['kl']:.3f} | {d.get('params_M', 0):.1f} |")


def nlp():
    print("\n## NLP (mean +- std over seeds; n = Euler steps, 5 = the teacher's FLOPs)\n")
    for task, metrics in (("imdb", ("Acc.", "agree", "ECE", "NLL")), ("cola", ("Acc.", "MCC", "agree", "ECE"))):
        evs = sorted(glob.glob(f"{NLP}/{task}/*_eval.json"))
        tags = sorted({re.sub(r"_s\d+_eval\.json$", "", os.path.basename(f)) for f in evs})
        if not tags:
            continue
        print(f"### {task}\n")
        print("| run | seeds | n | " + " | ".join(metrics) + " |")
        print("|---|---|---|" + "---|" * len(metrics))
        pre = "test/" if task == "cola" else ""
        teach = {}   # seed -> the teacher's metrics (the split, hence the teacher's numbers, can depend on the seed)
        for f in evs:
            d = json.load(open(f))
            if f"{pre}teacher" in d:
                teach[re.search(r"_s(\d+)_eval\.json$", f).group(1)] = d[f"{pre}teacher"]
        if teach:
            cells = []
            for m in metrics:
                a = np.array([t.get(m, np.nan) for t in teach.values()], dtype=float)
                cells.append(f"{a.mean():.2f} +- {a.std():.2f}" if len(a) > 1 else f"{a.mean():.2f}")
            print(f"| teacher | {len(teach)} | | " + " | ".join(cells) + " |")
        for tag in tags:
            ds = [json.load(open(f)) for f in sorted(glob.glob(f"{NLP}/{task}/{tag}_s*_eval.json"))]
            for n in (3, 5, 10, 20, 40):
                key = f"{pre}{tag}_n{n}"
                vals = [d[key] for d in ds if key in d]
                if not vals:
                    continue
                cells = []
                for m in metrics:
                    a = np.array([v.get(m, np.nan) for v in vals], dtype=float)
                    cells.append(f"{a.mean():.2f} +- {a.std():.2f}" if len(a) > 1 else f"{a.mean():.2f}")
                print(f"| {tag} | {len(vals)} | {n} | " + " | ".join(cells) + " |")
        print()


if __name__ == "__main__":
    vision()
    nlp()
