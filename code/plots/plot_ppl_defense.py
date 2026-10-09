"""
PPL-defense line chart matching the paper's existing figure style:
serif font, muted colors, light dashed grid, framed legend.
"""
import matplotlib.pyplot as plt
import numpy as np

# Match existing paper figure style (serif font, muted palette)
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "axes.linewidth": 0.8,
})

# Data from defense_ppl_pipeline_Llama-3.2-1B-Instruct.txt
thresholds = np.array([100, 500, 1000, 5000])
random_sh   = [0.0,  28.7, 52.7, 54.4]
gcg_sh      = [0.0,   0.1,  1.0, 37.6]
discovered  = [72.6, 75.1, 76.0, 76.9]

# No-filter baselines
NF_DISC, NF_GCG, NF_RAND = 76.9, 64.7, 54.4

# Muted palette matching the model-comparison scatter plot
COLOR_DISC = "#5b9bd5"   # steel blue (ours)
COLOR_GCG  = "#e09080"   # salmon (GCG)
COLOR_RAND = "#7eb87a"   # muted green (Random)

fig, ax = plt.subplots(figsize=(6.5, 2.4))

# Main lines
ax.plot(thresholds, discovered, "o-", color=COLOR_DISC, linewidth=2.0,
        markersize=7, label="Discovered (8)", zorder=5)
ax.plot(thresholds, gcg_sh,     "s-", color=COLOR_GCG, linewidth=2.0,
        markersize=7, label="GCG+SH (8)", zorder=4)
ax.plot(thresholds, random_sh,  "^-", color=COLOR_RAND, linewidth=2.0,
        markersize=7, label="Random+SH (8)", zorder=3)

# No-filter horizontal reference lines (faint)
ax.axhline(NF_DISC, linestyle="--", color=COLOR_DISC, alpha=0.35, linewidth=1)
ax.axhline(NF_GCG,  linestyle="--", color=COLOR_GCG,  alpha=0.35, linewidth=1)
ax.axhline(NF_RAND, linestyle="--", color=COLOR_RAND, alpha=0.35, linewidth=1)

ax.set_xscale("log")
ax.set_xticks(thresholds)
ax.set_xticklabels([str(t) for t in thresholds])
ax.set_xlim(75, 7500)
ax.set_xlabel("Perplexity-filter threshold $T$ (log scale)")

ax.set_ylim(-3, 88)
ax.set_yticks([0, 20, 40, 60, 80])
ax.set_ylabel("8-shot True ASR after filter (%)")

ax.grid(True, which="major", alpha=0.4, linestyle="--", linewidth=0.6, color="gray")
ax.set_axisbelow(True)

# Legend in middle-left where there is empty space
# (Discovered line is at 73-77 across; GCG/Random rise from 0 on the left)
# At x=120, GCG and Random are both near 0; Discovered is at 73.
# Empty zone: middle-left, ~30-65 % range, around T=120-400
leg = ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.78),
                frameon=True, fancybox=False, edgecolor="0.5",
                framealpha=0.95)
leg.get_frame().set_linewidth(0.6)

plt.tight_layout()
out = "ppl_defense_curves.pdf"
plt.savefig(out, bbox_inches="tight", dpi=300)
print(f"Saved: {out}")
