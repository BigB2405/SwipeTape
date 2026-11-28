"""D6 figure for the final (v2) model, from reports/d6_v2_summary.json (run scripts/final_test_v2.py first).

Usage: uv run --frozen python scripts/plot_d6_v2.py   ->  reports/figures/d6_4_v2_test_results.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.loads(Path("reports/d6_v2_summary.json").read_text())
INK, INK2, GRID, SURF, GRAY, PINK = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#9a9994", "#fd267a"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})
order = [("B1 Popularity", "Popularity (baseline)"), ("M1 Cosine centroid (app)", "App's original method (M1)"),
         ("M5 alpha=2.0 leaf=10", "v1 audio + genre-mix kNN (M5)"), ("B2 Genre tags only", "Genre tags only (B2)"),
         ("M6 v2 (frozen, live)", "SoundSwipe v2 (M6, final)")]
fig, ax = plt.subplots(figsize=(7, 3.2))
for y, (m, lab) in enumerate(order):
    v = S["test"][m]
    lo, hi = v["r50_ci95"]
    ax.barh(y, v["r50"], height=0.55, color=PINK if m.startswith("M6") else GRAY)
    ax.errorbar(v["r50"], y, xerr=[[v["r50"] - lo], [hi - v["r50"]]], color=INK, lw=1.2, capsize=3)
    ax.text(hi + 0.008, y, f"{v['r50']:.3f}", va="center", fontsize=9, color=INK2)
ax.set_yticks(range(len(order)), [lab for _, lab in order])
ax.set_xlim(0, 0.6)
ax.set_xlabel(f"Recall@50, reserved test split (n = {S['n_users']} listeners), 95% CI")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_title("Final test: Recall@50 by model (v2 = final model)", loc="left", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig("reports/figures/d6_4_v2_test_results.png", dpi=200)
print("wrote reports/figures/d6_4_v2_test_results.png")
