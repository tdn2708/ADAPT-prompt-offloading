"""Figure 5 of the paper: violation detection rate (%) per rule, mean over the seeds.

The heatmap of experiments/fig_map.py redrawn at the full text width (395.8225 TeX pt), with the same data, layout and
colours, in the paper's font (Linux Libertine): labels 8 pt, second lines and cell numbers 7 pt.
Every value is read from outputs/numbers.tex (Rr@ keys); nothing typed by hand.
Writes outputs/fig_map_wide.pdf (Figure 5 of the paper).
Run: python experiments/fig_map_wide.py
The layout is in points (1 data unit = 1 bp).
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
TEX = (ROOT / "outputs" / "numbers.tex").read_text(encoding="utf-8")
RAW = dict(re.findall(r"\\csname Rr@(.+?)\\endcsname\{([^}]*)\}", TEX))

RULES = ["payload", "reach_pick", "reach_place", "height", "clearance", "battery"]
RULE_NAMES = ["payload", "reach at pick", "reach at place", "place height", "clearance", "battery"]
GROUPS = [("lookup", 0, 0), ("compare|2 numbers", 1, 3), ("combine|numbers", 4, 5)]
# column labels "first line|second line": the second line is smaller and grey
BLOCKS = [
    ("SLM alone (Full)", [("qwen2.5-0.5b", "full", "Qwen2.5-0.5B"), ("qwen2.5-1.5b", "full", "Qwen2.5-1.5B"),
                         ("llama-3.2-1b", "full", "Llama-3.2-1B"), ("qwen2.5-3b", "full", "Qwen2.5-3B"),
                         ("llama-3.2-3b", "full", "Llama-3.2-3B"), ("phi-3-mini", "full", "Phi-3-mini"),
                         ("phi-3-mini", "full_4x_data", "Phi-3-mini|4 times the data"),
                         ("qwen2.5-7b", "full", "Qwen2.5-7B (4-bit)")]),
    ("Combinations|precomputed|by code", [("phi-3-mini", "full_code", "Phi-3-mini|Full + code"),
                                         ("phi-3-mini", "compressed_code", "Phi-3-mini|Offloaded + code"),
                                         ("llama-3.2-3b", "compressed_code", "Llama-3.2-3B|Offloaded + code")]),
    ("SLM reasons|step by step", [("qwen2.5-1.5b", "step_by_step", "Qwen2.5-1.5B"),
                                 ("llama-3.2-3b", "step_by_step", "Llama-3.2-3B"),
                                 ("phi-3-mini", "step_by_step", "Phi-3-mini")]),
]

BLUE = (31 / 255, 96 / 255, 156 / 255)
CMAP = LinearSegmentedColormap.from_list("w2b", [(1, 1, 1), BLUE])
FS, FS2, FSN = 8.0, 7.0, 7.0           # label, second-line and cell-number font sizes (pt)

# geometry in bp; acmsmall \textwidth is 395.8225 TeX pt = 393.98 bp
WIDTH = 395.8225 * 72 / 72.27
GX, RX = 2.0, 46.0                     # left edges of the rule-group and rule-name columns
XC = 104.0                             # left edge of the first cell
BGAP = 4.0                             # space between blocks
NCOL = sum(len(items) for _, items in BLOCKS)
CW = (WIDTH - XC - 1 - BGAP * (len(BLOCKS) - 1)) / NCOL
RH = 15.0                              # row height
HEAD_BOTTOM = 30.0                     # baseline area of the block headers
LAB = 74.0                             # height reserved for the rotated column labels
YC0 = HEAD_BOTTOM + 3 + LAB            # top of the first cell row
height = YC0 + RH * len(RULES) + 2.0

plt.rcParams.update({"font.family": ["Linux Libertine O", "STIXGeneral"], "font.size": FS, "pdf.fonttype": 42})
fig = plt.figure(figsize=(WIDTH / 72, height / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, WIDTH)
ax.set_ylim(height, 0)
ax.axis("off")

# column x positions per block
cols, x = [], XC
for bi, (head, items) in enumerate(BLOCKS):
    if bi:
        x += BGAP
    xa = x
    for m, c, text in items:
        cols.append((x, m, c, text))
        x += CW
    xb = x
    # block header: lines stacked upwards from HEAD_BOTTOM, bold, with a rule under it
    lines = head.split("|")
    for k, line in enumerate(reversed(lines)):
        ax.text((xa + xb) / 2, HEAD_BOTTOM - 5 - k * 9.4, line, ha="center", va="center", fontweight="bold")
    ax.plot([xa + 1, xb - 1], [HEAD_BOTTOM, HEAD_BOTTOM], color="0.45", linewidth=0.5)

# rotated column labels, read from bottom to top, starting just above the cells
for x0, m, c, text in cols:
    first, _, second = text.partition("|")
    xc = x0 + CW / 2
    if second:
        ax.text(xc - 4.2, YC0 - 3, first, rotation=90, rotation_mode="anchor", ha="left", va="center")
        ax.text(xc + 4.4, YC0 - 3, second, rotation=90, rotation_mode="anchor", ha="left", va="center",
                fontsize=FS2, color="0.3")
    else:
        ax.text(xc, YC0 - 3, first, rotation=90, rotation_mode="anchor", ha="left", va="center")

# cells
for i, rule in enumerate(RULES):
    y0 = YC0 + i * RH
    for x0, m, c, text in cols:
        v = float(RAW[f"{m}|{c}|{rule}"])
        fc = CMAP(v / 100)
        lum = 0.2126 * fc[0] + 0.7152 * fc[1] + 0.0722 * fc[2]
        ax.add_patch(Rectangle((x0, y0), CW, RH, facecolor=fc, edgecolor="white", linewidth=0.8))
        ax.text(x0 + CW / 2, y0 + RH / 2, "%.1f" % v, ha="center", va="center", fontsize=FSN,
                color="white" if lum < 0.5 else "black")
    ax.text(RX, y0 + RH / 2, RULE_NAMES[i], ha="left", va="center", fontsize=FS)

# rule groups on the left, with a thin bracket line
for name, a, b in GROUPS:
    ya, yb = YC0 + a * RH + 1.5, YC0 + (b + 1) * RH - 1.5
    lines = name.split("|")
    ym = (ya + yb) / 2
    for k, line in enumerate(lines):
        ax.text(GX, ym + (k - (len(lines) - 1) / 2) * 9.0, line, ha="left", va="center", style="italic")
    ax.plot([RX - 3, RX - 3], [ya, yb], color="0.45", linewidth=0.5)

# colour scale in the empty top-left corner
lx, lw, ly = 12.0, 60.0, 66.0
for k in range(60):
    ax.add_patch(Rectangle((lx + k * lw / 60, ly - 3), lw / 60, 6, facecolor=CMAP(k / 59), edgecolor="none"))
ax.add_patch(Rectangle((lx, ly - 3), lw, 6, facecolor="none", edgecolor="0.6", linewidth=0.4))
ax.text(lx, ly - 5, "0%", ha="center", va="bottom", fontsize=FS2)
ax.text(lx + lw, ly - 5, "100%", ha="center", va="bottom", fontsize=FS2)

out = ROOT / "outputs" / "fig_map_wide.pdf"
fig.savefig(out)
print("wrote", out, "size %.0f x %.0f bp, cell width %.1f bp" % (WIDTH, height, CW))
