"""Draw the manuscript figures from the saved analysis files only (no new statistics).

    python scripts/figures.py results/main-2026-12-22 docs/paper/figures
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
items = json.load(open(src / "analysis_item_level.json"))
seeds = json.load(open(src / "analysis_all_seeds.json"))
P, CI = items["point"], items["ci95"]["seed_and_item"]
FAM = items["ci95"]["seed_family_item"]
COL = {"C2": "#257de0", "C4": "#f47230"}  # validated categorical slots 1 and 2
INK, INK2 = "#191919", "#666666"
NAME = {"C2": "C2 adaptive loop", "C4": "C4 plain loop"}
T = range(1, 9)

plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.5, "lines.linewidth": 1.4, "pdf.fonttype": 42, "font.family": "sans-serif"})


def series(key, n, ci=CI, offset=0):
    return ([P[f"{key}[{j}]"] for j in range(offset, offset + n)], [ci[f"{key}[{j}]"][0] for j in range(offset, offset + n)],
            [ci[f"{key}[{j}]"][1] for j in range(offset, offset + n)])


def band(ax, x, m, lo, hi, c, label):
    ax.fill_between(x, lo, hi, color=COL[c], alpha=0.15, linewidth=0)
    ax.plot(x, m, color=COL[c], marker="o", markersize=3, label=label)


# Figure 1: eta_t and cumulative efficiency
fig, axes = plt.subplots(2, 1, figsize=(3.33, 3.3), sharex=True)
for c in ("C2", "C4"):
    band(axes[0], list(T), *series(f"{c}.eta", 8), c, NAME[c])
    band(axes[1], list(T), *series(f"{c}.cumeff", 8), c, NAME[c])
axes[0].axhline(0, color=INK2, linewidth=0.7)
axes[0].set_ylabel("eta_t (exam fraction\nper billed $)")
axes[1].set_ylabel("cumulative efficiency\n(per billed $)")
axes[1].set_xlabel("cycle")
axes[0].legend(frameon=False, loc="upper right")
axes[0].text(0.0, 1.02, "(a)", transform=axes[0].transAxes, fontsize=7)
axes[1].text(0.0, 1.02, "(b)", transform=axes[1].transAxes, fontsize=7)
fig.tight_layout()
fig.savefig(out / "fig1_eta.pdf")

# Figure 2: exam accuracy by skill and level
lv = {c: seeds["conditions"][c]["C_exam_by_level"] for c in ("C2", "C4")}
fig, axes = plt.subplots(2, 4, figsize=(7.0, 2.9), sharex=True, sharey=True)
for i, sk in enumerate(("algebra", "code")):
    for j in range(4):
        ax, key = axes[i, j], f"{sk}/{j + 1}"
        for c in ("C2", "C4"):
            m = [x["mean"] for x in lv[c][key]]
            lo = [x["seed_95"][0] for x in lv[c][key]]
            hi = [x["seed_95"][1] for x in lv[c][key]]
            ax.fill_between(range(9), lo, hi, color=COL[c], alpha=0.15, linewidth=0)
            ax.plot(range(9), m, color=COL[c], marker="o", markersize=2.2, label=NAME[c])
        ax.set_title(f"{sk}, level {j + 1}", fontsize=7)
        ax.set_ylim(0.15, 1.02)
        if i == 1:
            ax.set_xlabel("cycle")
    axes[i, 0].set_ylabel("exam accuracy")
axes[0, 0].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(out / "fig2_levels.pdf")

# Figure 3: C2 minus C4 on the exam, by cycle
fig, ax = plt.subplots(figsize=(3.33, 2.0))
for s in range(len(seeds["C2_minus_C4"]["exam_by_cycle"][0]["per_seed"])):
    ax.plot(list(T), [100 * x["per_seed"][s] for x in seeds["C2_minus_C4"]["exam_by_cycle"]], color="#9c9c9c", linewidth=0.6)
m, lo, hi = series("C2_minus_C4.exam", 8)
ax.fill_between(list(T), [100 * x for x in lo], [100 * x for x in hi], color=COL["C2"], alpha=0.15, linewidth=0)
ax.plot(list(T), [100 * x for x in m], color=COL["C2"], marker="o", markersize=3, label="mean over seeds (95% CI)")
ax.plot([], [], color="#9c9c9c", linewidth=0.6, label="individual seeds")
ax.axhline(0, color=INK2, linewidth=0.7)
ax.set_xlabel("cycle")
ax.set_ylabel("C2 minus C4, exam (points)")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(out / "fig3_c2_minus_c4.pdf")

# Figure 4: per-family unseen gain at cycle 8 (seed intervals)
fams = list(seeds["conditions"]["C2"]["unseen_family_gain_final"])
fig, ax = plt.subplots(figsize=(3.33, 3.6))
for k, c in enumerate(("C2", "C4")):
    g = seeds["conditions"][c]["unseen_family_gain_final"]
    y = [i + (0.18 if k == 0 else -0.18) for i in range(len(fams))]
    ax.errorbar([100 * g[f]["mean"] for f in fams], y,
                xerr=[[100 * (g[f]["mean"] - g[f]["seed_95"][0]) for f in fams], [100 * (g[f]["seed_95"][1] - g[f]["mean"]) for f in fams]],
                fmt="o", markersize=3, color=COL[c], elinewidth=0.8, capsize=0, label=NAME[c])
ax.axvline(0, color=INK2, linewidth=0.7)
ax.axhline(7.5, color="#cccccc", linewidth=0.6)
ax.set_yticks(range(len(fams)))
ax.set_yticklabels([f.split("/")[1].replace("pipeline_", "code: ") if f.startswith("code") else "algebra: " + f.split("/")[1] for f in fams])
ax.invert_yaxis()
ax.set_xlabel("unseen-family gain at cycle 8 (points)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(out / "fig4_unseen_families.pdf")

# Figure 5: dollar frontier
fig, ax = plt.subplots(figsize=(3.33, 2.2))
for c in ("C2", "C4"):
    x = [d["mean"] for d in seeds["conditions"][c]["cumulative_usd"]]
    m, lo, hi = series(f"{c}.exam", 9)
    ax.errorbar(x, m, yerr=[[a - b for a, b in zip(m, lo)], [b - a for a, b in zip(m, hi)]], color=COL[c], marker="o", markersize=3,
                elinewidth=0.6, capsize=0, label=NAME[c])
ax.set_xlabel("cumulative billed $ per run")
ax.set_ylabel("exam accuracy")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(out / "fig5_frontier.pdf")
print("wrote", sorted(p.name for p in out.glob("*.pdf")))
