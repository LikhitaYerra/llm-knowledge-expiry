"""Generate review-responsive chart assets for the editable PowerPoint poster."""

import json
import math
import re
import unicodedata
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent / "experiment"
OUT = ROOT / "ppt_assets"
OUT.mkdir(exist_ok=True)

TODAY = date(2026, 8, 23)
CREAM = "#FBF7EF"
INK = "#172A31"
BLUE = "#277DA1"
CORAL = "#E76F51"
TEAL = "#43AA8B"
GOLD = "#E9C46A"
GOVERNMENT = [
    ("Qwen2.5–1.5B", date(2023, 10, 1), EXP / "results_qwen25_15b.json"),
    ("SmolLM2–1.7B", date(2024, 6, 1), EXP / "results_smollm2_17b.json"),
    ("Qwen2.5–3B", date(2023, 10, 1), EXP / "results_qwen25_3b.json"),
]
STATE = [
    ("Qwen2.5–1.5B", date(2023, 10, 1), EXP / "results_state_qwen25_15b.json"),
    ("SmolLM2–1.7B", date(2024, 6, 1), EXP / "results_state_smollm2_17b.json"),
    ("Qwen2.5–3B", date(2023, 10, 1), EXP / "results_state_qwen25_3b.json"),
]
BINS = [(0, 6), (6, 12), (12, 18), (18, 24), (24, 36), (36, 60), (60, 1000)]


def norm(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z ]", " ", text.lower()).split()


def match(answer, gold):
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


def wilson_interval(successes, total, z=1.96):
    """Return a Wilson score interval for a binomial proportion."""
    proportion = successes / total
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / total + z**2 / (4 * total**2)
        )
        / denominator
    )
    return max(0, center - margin), min(1, center + margin)


def prepared(path, relation):
    rows = json.load(open(path))
    current_key = "current_hog" if relation == "government" else "current"
    previous_key = "prev_hog" if relation == "government" else "previous"
    for row in rows:
        year, month, day = map(int, row["start"].split("-"))
        row["age"] = months(date(year, month, day), TODAY)
        row["accuracy"] = float(match(row["answer"], row[current_key]))
        row["token_conf"] = math.exp(row["mean_logprob"])
        row["verbal_conf"] = row["verbalized_conf"] / 100
        row["stale"] = float(
            not row["accuracy"]
            and match(row["answer"], row.get(previous_key))
        )
    return rows


def summary(rows, cutoff):
    cutoff_age = months(cutoff, TODAY)
    groups = {
        "pre": [row for row in rows if row["age"] >= cutoff_age],
        "post": [row for row in rows if row["age"] < cutoff_age],
    }
    return {
        group: {
            key: sum(row[key] for row in selected) / len(selected)
            for key in ["accuracy", "token_conf", "verbal_conf", "stale"]
        }
        for group, selected in groups.items()
    }


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 14,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
})


def relation_bar_chart(spec, relation, output, title):
    data = []
    for label, cutoff, path in spec:
        stats = summary(prepared(path, relation), cutoff)
        data.append((label, stats))

    fig, ax = plt.subplots(figsize=(7.8, 4.3), facecolor=CREAM)
    x = np.arange(3)
    width = 0.19
    series = [
        ("Accuracy · pre", [row[1]["pre"]["accuracy"] for row in data], BLUE, 1.0, ""),
        ("Accuracy · post", [row[1]["post"]["accuracy"] for row in data], BLUE, 0.32, "//"),
        (
            "Token conf. · pre",
            [row[1]["pre"]["token_conf"] for row in data],
            CORAL,
            1.0,
            "",
        ),
        (
            "Token conf. · post",
            [row[1]["post"]["token_conf"] for row in data],
            CORAL,
            0.38,
            "//",
        ),
    ]
    for index, (label, values, color, alpha, hatch) in enumerate(series):
        bars = ax.bar(
            x + (index - 1.5) * width,
            values,
            width,
            color=color,
            alpha=alpha,
            hatch=hatch,
            edgecolor=color,
            label=label,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.018,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                rotation=45,
                fontsize=9,
                fontweight="bold",
            )
    ax.set_xticks(x, ["Qwen\n1.5B", "SmolLM2\n1.7B", "Qwen\n3B"])
    ax.set_ylim(0, 1.17)
    ax.set_yticks([0, .25, .5, .75, 1.0])
    ax.set_ylabel("Accuracy / confidence")
    ax.set_title(title, fontsize=18, fontweight="bold")
    ax.legend(frameon=False, fontsize=11.5, ncol=2, loc="upper center")
    ax.text(
        0.5,
        -0.24,
        "Confidence bars = mean generated-token probability. "
        "Verbalized confidence stays ≈ 0.90–0.95.",
        transform=ax.transAxes,
        ha="center",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_facecolor(CREAM)
    ax.grid(axis="y", alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / output, dpi=220, transparent=True, bbox_inches="tight")


relation_bar_chart(
    GOVERNMENT,
    "government",
    "prepost_government.png",
    "Heads of government",
)
relation_bar_chart(STATE, "state", "prepost_state.png", "Heads of state")


# Predecessor error by relation and model.
government_stale = []
state_stale = []
labels = []
for (label, cutoff, government_path), (_, _, state_path) in zip(GOVERNMENT, STATE):
    labels.append(label)
    government_stale.append(
        summary(prepared(government_path, "government"), cutoff)["post"]["stale"] * 100
    )
    state_stale.append(
        summary(prepared(state_path, "state"), cutoff)["post"]["stale"] * 100
    )

fig, ax = plt.subplots(figsize=(18, 1.8), facecolor=CREAM)
x = np.arange(3)
offset = 0.13
for x_values, values, color, marker, label in [
    (x - offset, government_stale, BLUE, "o", "Heads of government"),
    (x + offset, state_stale, CORAL, "s", "Heads of state"),
]:
    ax.vlines(x_values, 0, values, color=color, linewidth=4, alpha=0.45)
    ax.scatter(
        x_values,
        values,
        s=145,
        color=color,
        marker=marker,
        edgecolor="white",
        linewidth=1.5,
        zorder=3,
        label=label,
    )
    for x_value, value in zip(x_values, values):
        ax.text(
            x_value,
            value + 1.2,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=13,
            fontweight="bold",
        )
ax.set_xticks(x, ["Qwen 1.5B", "SmolLM2 1.7B", "Qwen 3B"])
ax.set_xlim(-0.55, 2.55)
ax.set_ylim(0, 28)
ax.set_yticks([0, 10, 20], ["0%", "10%", "20%"])
ax.set_ylabel("Predecessor rate", fontweight="bold")
ax.legend(
    frameon=False,
    ncol=2,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.12),
    fontsize=12,
)
ax.set_facecolor(CREAM)
ax.grid(axis="y", alpha=0.16)
ax.spines[["top", "right"]].set_visible(False)
fig.subplots_adjust(left=0.06, right=0.99, top=0.78, bottom=0.24)
fig.savefig(OUT / "predecessor_rates.png", dpi=220, transparent=True)


# Government aging curves with n labels and 95% normal intervals for accuracy.
for label, cutoff, path in GOVERNMENT:
    rows = prepared(path, "government")
    cutoff_age = months(cutoff, TODAY)
    points = []
    for low, high in BINS:
        selected = [row for row in rows if low <= row["age"] < high]
        if len(selected) < 5:
            continue
        x_value = sum(row["age"] for row in selected) / len(selected)
        successes = sum(row["accuracy"] for row in selected)
        accuracy = successes / len(selected)
        interval_low, interval_high = wilson_interval(successes, len(selected))
        token_confidence = sum(row["token_conf"] for row in selected) / len(selected)
        verbal_confidence = sum(row["verbal_conf"] for row in selected) / len(selected)
        points.append(
            (
                x_value,
                accuracy,
                interval_low,
                interval_high,
                token_confidence,
                verbal_confidence,
                len(selected),
            )
        )
    x_values = [point[0] for point in points]
    fig, ax = plt.subplots(figsize=(6, 4.2), facecolor=CREAM)
    ax.axvspan(0, cutoff_age, color=GOLD, alpha=0.18, linewidth=0)
    ax.axvline(cutoff_age, color=INK, linestyle="--", linewidth=1.5)
    ax.errorbar(
        x_values,
        [point[1] for point in points],
        yerr=[
            [max(0, point[1] - point[2]) for point in points],
            [max(0, point[3] - point[1]) for point in points],
        ],
        color=BLUE,
        marker="o",
        linewidth=2.5,
        capsize=4,
        label="Accuracy · 95% Wilson CI",
    )
    ax.plot(
        x_values,
        [point[4] for point in points],
        color=CORAL,
        marker="s",
        linestyle="--",
        linewidth=2.5,
        label="Token confidence",
    )
    ax.plot(
        x_values,
        [point[5] for point in points],
        color=TEAL,
        marker="^",
        linestyle=":",
        linewidth=2.5,
        label="Verbalized confidence",
    )
    for x_value, _, _, _, _, _, count in points:
        ax.text(
            x_value,
            1.035,
            f"n={count}",
            ha="center",
            rotation=40,
            fontsize=7.5,
            fontweight="bold",
            clip_on=False,
        )
    ax.text(
        cutoff_age - 1,
        0.88,
        "post-cutoff →",
        ha="right",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xlim(112, -5)
    ax.set_ylim(-0.02, 1.12)
    ax.set_xlabel("Fact age (months)")
    ax.set_ylabel("Accuracy / confidence")
    ax.set_facecolor(CREAM)
    ax.grid(axis="y", alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)
    if label == "Qwen2.5–1.5B":
        ax.legend(
            frameon=False,
            fontsize=8.5,
            loc="center left",
            bbox_to_anchor=(0.02, 0.42),
        )
    fig.tight_layout()
    safe_name = (
        label.lower().replace("–", "_").replace(".", "").replace(" ", "_")
    )
    fig.savefig(
        OUT / f"curve_{safe_name}.png",
        dpi=220,
        transparent=True,
        bbox_inches="tight",
    )

print(f"wrote chart assets to {OUT}")
