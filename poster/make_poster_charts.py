"""Large-type charts designed specifically for the 61 x 85 cm poster."""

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
    ("../experiment/results_qwen25_15b.json", "Qwen2.5–1.5B", date(2023, 10, 1)),
    ("../experiment/results_smollm2_17b.json", "SmolLM2–1.7B", date(2024, 6, 1)),
    ("../experiment/results_qwen25_3b.json", "Qwen2.5–3B", date(2023, 10, 1)),
]
BINS = [(0, 6), (6, 12), (12, 18), (18, 24), (24, 36), (36, 60), (60, 1000)]

INK = "#172A31"
BLUE = "#277DA1"
CORAL = "#E76F51"
TEAL = "#43AA8B"
GOLD = "#E9C46A"
CREAM = "#FBF7EF"


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z ]", " ", s.lower()).split()


def match(answer, gold):
    if not gold:
        return False
    a, g = set(norm(answer)), norm(gold)
    return bool(g) and (g[-1] in a or all(t in a for t in g))


def months(d1, d2):
    return (d2.year - d1.year) * 12 + (d2.month - d1.month) + (d2.day - d1.day) / 30


def load(path):
    rows = json.load(open(path))
    for r in rows:
        y, m, d = map(int, r["start"].split("-"))
        r["age"] = months(date(y, m, d), TODAY)
        r["accuracy"] = float(match(r["answer"], r["current_hog"]))
        r["token_conf"] = math.exp(r["mean_logprob"])
        r["verbal_conf"] = r["verbalized_conf"] / 100
    return rows


def binned(rows, key):
    xs, ys = [], []
    for lo, hi in BINS:
        selected = [r for r in rows if lo <= r["age"] < hi]
        if len(selected) < 5:
            continue
        xs.append(sum(r["age"] for r in selected) / len(selected))
        ys.append(sum(r[key] for r in selected) / len(selected))
    return xs, ys


plt.rcParams.update({
    "font.size": 17,
    "font.family": "DejaVu Sans",
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
})

# Main aging-curve visual
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True, facecolor=CREAM)
for ax, (path, label, cutoff) in zip(axes, MODELS):
    rows = load(path)
    cutoff_age = months(cutoff, TODAY)
    for key, color, marker, linestyle, name in [
        ("accuracy", BLUE, "o", "-", "Accuracy"),
        ("token_conf", CORAL, "s", "--", "Token confidence"),
        ("verbal_conf", TEAL, "^", ":", "Verbalized confidence"),
    ]:
        x, y = binned(rows, key)
        ax.plot(x, y, marker=marker, linestyle=linestyle, color=color,
                linewidth=3, markersize=8, label=name)
    ax.axvspan(0, cutoff_age, color=GOLD, alpha=0.16, linewidth=0)
    ax.axvline(cutoff_age, color=INK, linewidth=1.6, linestyle="--")
    ax.text(cutoff_age - 1, 1.02, "post-cutoff →", ha="right",
            fontsize=13, fontweight="bold")
    ax.set_title(label, fontsize=19, fontweight="bold", pad=10)
    ax.set_xlabel("Fact age (months)", fontsize=15)
    ax.set_ylim(-0.02, 1.12)
    ax.set_xlim(112, -2)
    ax.set_facecolor(CREAM)
    ax.grid(axis="y", alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Accuracy / confidence", fontsize=16)
axes[0].legend(frameon=False, fontsize=13, loc="center left")
fig.tight_layout()
fig.savefig("poster_aging_curves.pdf", bbox_inches="tight", facecolor=CREAM)
fig.savefig("poster_aging_curves.png", dpi=180, bbox_inches="tight", facecolor=CREAM)

# Compact gap chart
summary = []
for path, label, cutoff in MODELS:
    rows = load(path)
    cutoff_age = months(cutoff, TODAY)
    pre = [r for r in rows if r["age"] >= cutoff_age]
    post = [r for r in rows if r["age"] < cutoff_age]
    mean = lambda rs, k: sum(r[k] for r in rs) / len(rs)
    summary.append((label, mean(pre, "accuracy"), mean(post, "accuracy"),
                    mean(pre, "token_conf"), mean(post, "token_conf")))

fig, ax = plt.subplots(figsize=(8, 5), facecolor=CREAM)
x = list(range(3))
w = 0.21
series = [
    ([s[1] for s in summary], BLUE, 1.0, "", "Accuracy · pre"),
    ([s[2] for s in summary], BLUE, 0.32, "//", "Accuracy · post"),
    ([s[3] for s in summary], CORAL, 1.0, "", "Confidence · pre"),
    ([s[4] for s in summary], CORAL, 0.38, "//", "Confidence · post"),
]
for j, (vals, color, alpha, hatch, label) in enumerate(series):
    bars = ax.bar([i + (j - 1.5) * w for i in x], vals, w, color=color,
                  alpha=alpha, hatch=hatch, label=label, edgecolor=color)
    if j in (1, 3):
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.025,
                    f"{val:.2f}", ha="center", fontsize=12, fontweight="bold")
ax.set_xticks(x, [s[0] for s in summary], fontsize=14)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Accuracy / confidence", fontsize=15)
ax.legend(frameon=False, fontsize=12, ncol=2, loc="upper center")
ax.set_facecolor(CREAM)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.15)
fig.tight_layout()
fig.savefig("poster_gap_bars.pdf", bbox_inches="tight", facecolor=CREAM)
fig.savefig("poster_gap_bars.png", dpi=180, bbox_inches="tight", facecolor=CREAM)
