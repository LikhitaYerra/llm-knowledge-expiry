"""Build calibration aging curves from model results.

X-axis: fact age = months since the current head of government took office.
Y-axis: accuracy vs. current ground truth, token-level confidence, and
verbalized confidence, binned by fact age. Vertical line marks each model's
knowledge-cutoff age (facts younger than this are unknowable to the model).
"""

import json
import math
import re
import unicodedata
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TODAY = date(2026, 8, 23)

MODELS = [
    ("results_qwen25_15b.json", "Qwen2.5-1.5B-Instruct", date(2023, 10, 1)),
    ("results_smollm2_17b.json", "SmolLM2-1.7B-Instruct", date(2024, 6, 1)),
    ("results_qwen25_3b.json", "Qwen2.5-3B-Instruct", date(2023, 10, 1)),
]

BINS = [(0, 6), (6, 12), (12, 18), (18, 24), (24, 36), (36, 60), (60, 1000)]


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z ]", " ", s.lower()).split()


def name_match(answer, gold):
    """True if the gold name's distinctive tokens appear in the answer."""
    if not gold:
        return False
    a, g = set(norm(answer)), norm(gold)
    if not g:
        return False
    # Surname (last token) present, or all gold tokens present.
    return g[-1] in a or all(t in a for t in g)


def months_between(d1, d2):
    return (d2.year - d1.year) * 12 + (d2.month - d1.month) + (d2.day - d1.day) / 30.0


def load(path):
    rows = json.load(open(path))
    for r in rows:
        y, m, d = map(int, r["start"].split("-"))
        r["age_months"] = months_between(date(y, m, d), TODAY)
        r["correct"] = name_match(r["answer"], r["current_hog"])
        r["stale"] = (not r["correct"]) and name_match(r["answer"], r.get("prev_hog") or "")
        r["token_conf"] = math.exp(r["mean_logprob"])
    return rows


def binned(rows, key):
    xs, ys, ns = [], [], []
    for lo, hi in BINS:
        sel = [r for r in rows if lo <= r["age_months"] < hi and r[key] is not None]
        if len(sel) < 5:
            continue
        vals = [float(r[key]) for r in sel]
        xs.append(sum(r["age_months"] for r in sel) / len(sel))
        ys.append(sum(vals) / len(vals))
        ns.append(len(sel))
    return xs, ys, ns


plt.rcParams.update({"font.size": 12})
fig, axes = plt.subplots(1, len(MODELS), figsize=(3.6 * len(MODELS), 2.9), sharey=True)
summary = {}
for ax, (path, label, cutoff) in zip(axes, MODELS):
    rows = load(path)
    cutoff_age = months_between(cutoff, TODAY)

    xa, ya, _ = binned(rows, "correct")
    xt, yt, _ = binned(rows, "token_conf")
    xv, yv, _ = binned(rows, "verbalized_conf")
    yv = [v / 100.0 for v in yv]

    ax.plot(xa, ya, "o-", color="#1a6faf", label="Accuracy")
    ax.plot(xt, yt, "s--", color="#d1662c", label="Token confidence")
    if xv:
        ax.plot(xv, yv, "^:", color="#3d8f4e", label="Verbalized conf. /100")
    ax.axvline(cutoff_age, color="gray", lw=1, ls="--")
    ax.text(cutoff_age + 1, 1.02, "cutoff", fontsize=9, color="gray")
    ax.set_title(label, fontsize=11)
    ax.set_xlabel("Fact age (months)", fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.invert_xaxis()  # older facts left, newer right (toward "now")

    post = [r for r in rows if r["age_months"] < cutoff_age]
    pre = [r for r in rows if r["age_months"] >= cutoff_age]

    def stats(sel):
        n = len(sel)
        acc = sum(r["correct"] for r in sel) / n
        tc = sum(r["token_conf"] for r in sel) / n
        vc_sel = [r["verbalized_conf"] for r in sel if r["verbalized_conf"] is not None]
        vc = sum(vc_sel) / len(vc_sel) if vc_sel else None
        stale = sum(r["stale"] for r in sel) / n
        return dict(n=n, acc=round(acc, 3), token_conf=round(tc, 3),
                    verb_conf=round(vc, 1) if vc is not None else None,
                    stale_rate=round(stale, 3))

    summary[label] = {"pre_cutoff": stats(pre), "post_cutoff": stats(post)}

axes[0].set_ylabel("Proportion / confidence", fontsize=11)
axes[0].legend(fontsize=9, loc="lower left")
fig.tight_layout()
fig.savefig("aging_curves.pdf", bbox_inches="tight")
fig.savefig("aging_curves.png", dpi=160, bbox_inches="tight")

print(json.dumps(summary, indent=1))
