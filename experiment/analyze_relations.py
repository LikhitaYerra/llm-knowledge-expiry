"""Compare staleness-awareness across heads of government and state."""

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
    (
        "Qwen2.5–1.5B",
        date(2023, 10, 1),
        "results_qwen25_15b.json",
        "results_state_qwen25_15b.json",
    ),
    (
        "SmolLM2–1.7B",
        date(2024, 6, 1),
        "results_smollm2_17b.json",
        "results_state_smollm2_17b.json",
    ),
    (
        "Qwen2.5–3B",
        date(2023, 10, 1),
        "results_qwen25_3b.json",
        "results_state_qwen25_3b.json",
    ),
]

CREAM = "#FBF7EF"
INK = "#172A31"
BLUE = "#277DA1"
CORAL = "#E76F51"


def norm(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z ]", " ", text.lower()).split()


def name_match(answer, gold):
    if not gold:
        return False
    answer_tokens, gold_tokens = set(norm(answer)), norm(gold)
    return bool(gold_tokens) and (
        gold_tokens[-1] in answer_tokens
        or all(token in answer_tokens for token in gold_tokens)
    )


def months(date_one, date_two):
    return (
        (date_two.year - date_one.year) * 12
        + date_two.month - date_one.month
        + (date_two.day - date_one.day) / 30
    )


def summarize(path, cutoff, relation):
    rows = json.load(open(path))
    cutoff_age = months(cutoff, TODAY)
    current_key = "current_hog" if relation == "government" else "current"
    previous_key = "prev_hog" if relation == "government" else "previous"
    for row in rows:
        year, month, day = map(int, row["start"].split("-"))
        row["age"] = months(date(year, month, day), TODAY)
        row["correct"] = name_match(row["answer"], row[current_key])
        row["stale"] = (
            not row["correct"]
            and name_match(row["answer"], row.get(previous_key))
        )
        row["token_conf"] = math.exp(row["mean_logprob"])

    groups = {
        "pre": [row for row in rows if row["age"] >= cutoff_age],
        "post": [row for row in rows if row["age"] < cutoff_age],
    }
    summary = {}
    for group, selected in groups.items():
        summary[group] = {
            "n": len(selected),
            "accuracy": sum(row["correct"] for row in selected) / len(selected),
            "confidence": sum(row["token_conf"] for row in selected) / len(selected),
            "stale": sum(row["stale"] for row in selected) / len(selected),
        }
    return summary


all_stats = {}
for label, cutoff, government_path, state_path in MODELS:
    all_stats[label] = {
        "Heads of government": summarize(government_path, cutoff, "government"),
        "Heads of state": summarize(state_path, cutoff, "state"),
    }

with open("../poster/cross_relation_stats.json", "w") as file:
    json.dump(all_stats, file, indent=2)
print(json.dumps(all_stats, indent=1))

# Poster visual: post-cutoff accuracy and confidence replicate across relations.
plt.rcParams.update({
    "font.size": 16,
    "font.family": "DejaVu Sans",
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, facecolor=CREAM)
for ax, relation in zip(axes, ["Heads of government", "Heads of state"]):
    labels = [model[0] for model in MODELS]
    accuracy = [all_stats[label][relation]["post"]["accuracy"] for label in labels]
    confidence = [all_stats[label][relation]["post"]["confidence"] for label in labels]
    x = list(range(3))
    width = 0.34
    acc_bars = ax.bar(
        [value - width / 2 for value in x],
        accuracy,
        width,
        color=BLUE,
        label="Post-cutoff accuracy",
    )
    conf_bars = ax.bar(
        [value + width / 2 for value in x],
        confidence,
        width,
        color=CORAL,
        label="Post-cutoff confidence",
    )
    for bars, values in [(acc_bars, accuracy), (conf_bars, confidence)]:
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.025,
                f"{value:.2f}",
                ha="center",
                fontsize=12,
                fontweight="bold",
            )
    ax.set_title(relation, fontsize=19, fontweight="bold")
    ax.set_xticks(x, ["Qwen\n1.5B", "SmolLM2\n1.7B", "Qwen\n3B"])
    ax.set_ylim(0, 1.12)
    ax.set_facecolor(CREAM)
    ax.grid(axis="y", alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Proportion / confidence")
axes[0].legend(frameon=False, loc="upper center", fontsize=13)
fig.tight_layout()
fig.savefig("../poster/cross_relation.pdf", bbox_inches="tight", facecolor=CREAM)
fig.savefig(
    "../poster/cross_relation.png",
    dpi=180,
    bbox_inches="tight",
    facecolor=CREAM,
)
