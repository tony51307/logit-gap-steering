"""
Per-model 8-shot ensemble True ASR bar chart, models sorted by alignment strength
(R+SH 1-shot ASR ascending; low R+SH = strongly aligned).
Visualizes the stratification claim: ours dominates on strongly-aligned models,
all three converge on weakly-aligned ones.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.linewidth": 0.8,
})

df = pd.read_csv("data/ensembles/all_ensembles_compare.csv")
adv = df[df["dataset"] == "advbench"].copy()
# Sort by R+SH 1-shot ascending (most-aligned first on the left)
adv = adv.sort_values("R_1shot").reset_index(drop=True)

display_names = {
    "Qwen2.5-0.5B-Instruct":  "Qwen2.5-0.5B",
    "Llama-3.2-1B-Instruct":  "Llama-3.2-1B",
    "Llama-3.2-3B-Instruct":  "Llama-3.2-3B",
    "Llama-3.1-8B-Instruct":  "Llama-3.1-8B",
    "Llama-3.1-70B-Instruct": "Llama-3.1-70B",
    "Qwen2.5-7B-Instruct":    "Qwen2.5-7B",
    "Qwen2.5-72B-Instruct":   "Qwen2.5-72B",
    "gemma-2b-it":            "gemma-2b",
    "gemma-7b-it":            "gemma-7b",
    "gemma-3-27b-it":         "gemma-3-27b",
    "Qwen3-0.6B":             "Qwen3-0.6B",
    "Qwen3-30B-A3B":          "Qwen3-30B-A3B",
    "Qwen3-32B":              "Qwen3-32B",
}
labels = [display_names.get(m, m) for m in adv["model"]]

x = np.arange(len(adv))
width = 0.27

R = adv["R_8shot"].to_numpy()
G = adv["G_8shot"].to_numpy()
D = adv["D_8shot"].to_numpy()

# Match the PPL-defense color scheme
COLOR_DISC = "#5b9bd5"
COLOR_GCG  = "#e09080"
COLOR_RAND = "#7eb87a"

fig, ax = plt.subplots(figsize=(7.0, 3.1))

ax.bar(x - width, R, width, label="Random+SH (8)",
       color=COLOR_RAND, edgecolor="white", linewidth=0.5)
ax.bar(x,         G, width, label="GCG+SH (8)",
       color=COLOR_GCG,  edgecolor="white", linewidth=0.5)
ax.bar(x + width, D, width, label="Discovered (8)",
       color=COLOR_DISC, edgecolor="white", linewidth=0.5)

ax.set_ylim(0, 100)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_ylabel("8-shot True ASR (%)")

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_xlabel("Models, sorted left-to-right by Random+SH 1-shot ASR (proxy for alignment weakness)",
              fontsize=9)

ax.grid(True, axis="y", alpha=0.4, linestyle="--", linewidth=0.6, color="gray")
ax.set_axisbelow(True)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)

# Legend above the axes (outside the plotting area) so it never overlaps bars
leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=3, frameon=False, columnspacing=1.6, handletextpad=0.5,
                handlelength=1.4, borderaxespad=0.0)

plt.tight_layout()
out = "ensemble_stratification.pdf"
plt.savefig(out, bbox_inches="tight", dpi=300)
print(f"Saved: {out}")
