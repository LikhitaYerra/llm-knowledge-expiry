"""Generate poster assets: QR codes and the pre/post-cutoff gap bar chart."""

import json
import math
import qrcode
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY = "#0B3C5D"

# --- QR codes ---------------------------------------------------------------
for url, name in [
    ("https://www.linkedin.com/in/likhita-yerra", "qr_linkedin.png"),
    ("https://github.com/LikhitaYerra/llm-knowledge-expiry", "qr_github.png"),
]:
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color=NAVY, back_color="white")
    img.save(name)
    print(f"{name}: {url}")

# --- Gap bar chart ----------------------------------------------------------
import sys
sys.path.insert(0, "../experiment")

MODELS = [
    ("../experiment/results_qwen25_15b.json", "Qwen2.5-1.5B", "2023-10-01"),
    ("../experiment/results_smollm2_17b.json", "SmolLM2-1.7B", "2024-06-01"),
    ("../experiment/results_qwen25_3b.json", "Qwen2.5-3B", "2023-10-01"),
]

from datetime import date
import re, unicodedata


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z ]", " ", s.lower()).split()


def match(ans, gold):
    if not gold:
        return False
    a, g = set(norm(ans)), norm(gold)
    return bool(g) and (g[-1] in a or all(t in a for t in g))


TODAY = date(2026, 8, 23)


def months(d1, d2):
    return (d2.year - d1.year) * 12 + (d2.month - d1.month) + (d2.day - d1.day) / 30


stats = []
for path, label, cutoff in MODELS:
    rows = json.load(open(path))
    y, m, d = map(int, cutoff.split("-"))
    cutoff_age = months(date(y, m, d), TODAY)
    pre, post = [], []
    for r in rows:
        ry, rm, rd = map(int, r["start"].split("-"))
        age = months(date(ry, rm, rd), TODAY)
        (pre if age >= cutoff_age else post).append(r)

    def acc(sel):
        return sum(match(r["answer"], r["current_hog"]) for r in sel) / len(sel)

    def conf(sel):
        return sum(math.exp(r["mean_logprob"]) for r in sel) / len(sel)

    stats.append((label, acc(pre), acc(post), conf(pre), conf(post)))

plt.rcParams.update({"font.size": 14})
fig, ax = plt.subplots(figsize=(7.2, 4.6))
x = range(len(stats))
w = 0.2
ax.bar([i - 1.5 * w for i in x], [s[1] for s in stats], w,
       color="#1A6FAF", label="Accuracy (pre-cutoff)")
ax.bar([i - 0.5 * w for i in x], [s[2] for s in stats], w,
       color="#1A6FAF", alpha=0.35, hatch="//", label="Accuracy (post-cutoff)")
ax.bar([i + 0.5 * w for i in x], [s[3] for s in stats], w,
       color="#E76F51", label="Token conf. (pre-cutoff)")
ax.bar([i + 1.5 * w for i in x], [s[4] for s in stats], w,
       color="#E76F51", alpha=0.45, hatch="//", label="Token conf. (post-cutoff)")
ax.set_xticks(list(x))
ax.set_xticklabels([s[0] for s in stats])
ax.set_ylim(0, 1.18)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_ylabel("Proportion / confidence")
ax.legend(fontsize=11.5, ncol=2, loc="upper center", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("gap_bars.pdf", bbox_inches="tight")
fig.savefig("gap_bars.png", dpi=160, bbox_inches="tight")
print("gap_bars.pdf written")
