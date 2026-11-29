"""Figure 3 of the paper: the forest plot of experiments/fig_forest_col.py redrawn at
the full text width (395.8225 pt), with the same data, markers and colours, in the paper's font (Linux Libertine) at
8 pt. The legend takes 1 row.

Every value is read from outputs/numbers.tex (keys Rr@<model>|<comparison>|delta/lo/hi); nothing typed by hand.
Writes outputs/fig_forest_wide.pdf (Figure 3 of the paper).
Run: python experiments/fig_forest_wide.py
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
TEX = (ROOT / "outputs" / "numbers.tex").read_text(encoding="utf-8")
RAW = dict(re.findall(r"\\csname Rr@(.+?)\\endcsname\{([^}]*)\}", TEX))


def rgb(r, g, b):
    return (r / 255, g / 255, b / 255)


MODELS = [("qwen2.5-0.5b", "Qwen2.5-0.5B"), ("qwen2.5-1.5b", "Qwen2.5-1.5B"), ("llama-3.2-1b", "Llama-3.2-1B"),
          ("qwen2.5-3b", "Qwen2.5-3B"), ("llama-3.2-3b", "Llama-3.2-3B"), ("phi-3-mini", "Phi-3-mini")]
# comparison keys (without the model; the first one present is used), legend name, colour, marker. Phi-3-mini's
# Offloaded + code is compared with Full trained again in the same batch of runs (full_rerun).
CONFIGS = [(("compressed - full",), "Offloaded", rgb(31, 96, 156), "o"),
           (("progressive - full",), "Progressive", rgb(46, 125, 50), "s"),
           (("compressed_code - full_rerun", "compressed_code - full"), "Offloaded + code", rgb(196, 110, 0), "D")]
MARGIN = -2.0   # non-inferiority margin used in the paper
RED = rgb(183, 50, 50)

plt.rcParams.update({
    "font.family": ["Linux Libertine O", "STIXGeneral"], "font.size": 8,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
})

# acmsmall \textwidth is 395.8225 TeX pt (1/72.27 in); matplotlib sizes are in inches
fig, ax = plt.subplots(figsize=(395.8225 / 72.27, 2.2))
ax.yaxis.grid(True, linestyle="--", color="0.82", linewidth=0.6)
ax.set_axisbelow(True)
ax.axhline(0, color="black", linewidth=0.7)
ax.axhline(MARGIN, color=RED, linestyle="--", linewidth=0.9)

step = 0.2
for i, (m, _) in enumerate(MODELS):
    present = [(next(x for x in c[0] if f"{m}|{x}|delta" in RAW),) + c[1:] for c in CONFIGS
               if any(f"{m}|{x}|delta" in RAW for x in c[0])]
    for k, (cmp_, _, col, mk) in enumerate(present):
        base = f"{m}|{cmp_}|"
        x = i + (k - (len(present) - 1) / 2) * step
        d, lo, hi = (float(RAW[base + f]) for f in ("delta", "lo", "hi"))
        ax.plot([x, x], [lo, hi], color=col, linewidth=1.3, solid_capstyle="butt", zorder=2)
        for e in (lo, hi):
            ax.plot([x - 0.045, x + 0.045], [e, e], color=col, linewidth=1.0, zorder=2)
        ax.scatter([x], [d], s=24 if mk != "D" else 19, marker=mk, color=col, edgecolors="black", linewidths=0.5, zorder=4)

ax.set_xticks(range(len(MODELS)))
ax.set_xticklabels([n for _, n in MODELS])
ax.set_xlim(-0.5, len(MODELS) - 0.5)
ax.set_ylim(-16, 20)
ax.set_yticks(range(-15, 21, 5))
ax.set_ylabel("Difference from Full (points)")
ax.tick_params(axis="x", length=0)

handles = [Line2D([], [], color=col, marker=mk, markeredgecolor="black", markeredgewidth=0.5,
                  markersize=5 if mk != "D" else 4.2, linewidth=1.3, label=name) for _, name, col, mk in CONFIGS]
handles.append(Line2D([], [], color=RED, linestyle="--", linewidth=0.9, label="non-inferiority margin (-2)"))
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
          handlelength=1.8, borderpad=0.3, columnspacing=1.8, handletextpad=0.5)

fig.tight_layout(pad=0.2)
out = ROOT / "outputs" / "fig_forest_wide.pdf"
fig.savefig(out)
print("wrote", out)
