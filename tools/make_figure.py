"""Builds assets/results.svg: accuracy of every memory on the two toy tasks, one dot per seed.

Copyright (c) 2026 Yann Souetre. MIT License. Run: python tools/make_figure.py (needs matplotlib)
"""
import glob
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COUPLED, UNCOUPLED, OTHER, GRU = "#1F5FA8", "#D9731A", "#8A8A84", "#2C2C2A"
ROWS = [  # variant, label, colour
    ("phase", "Phases, coupled", COUPLED),
    ("phase_j0", "Phases, no coupling", UNCOUPLED),
    ("phase_frozen", "Phases, random frozen coupling", OTHER),
    ("phase_noown", "Phases, no own motion", OTHER),
    ("sl", "Phases + amplitudes, coupled", COUPLED),
    ("sl_j0", "Phases + amplitudes, no coupling", UNCOUPLED),
    ("gru", "GRU of the same readable size", GRU),
    ("clocks", "Fixed clocks", OTHER),
    ("gpt_windowed", "No memory", OTHER),
]
PANELS = [("count", "Counting (T1): phases count\nwith or without coupling"),
          ("gcount", "Gated counting (T2):\nonly the GRU solves it")]
STYLE = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
         "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
         "axes.titleweight": "regular", "xtick.direction": "out", "ytick.direction": "out", "svg.fonttype": "none",
         "font.family": "sans-serif", "savefig.bbox": "tight"}


def load():
    acc = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "runs", "toy", "*.json"))):
        r = json.load(open(f))
        acc.setdefault((r["task"], r["variant"]), {})[r["seed"]] = 100 * r["eval"][str(r["train_T"][0])]["acc"]
    return acc


def build():
    acc = load()
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, (task, title) in zip(axes, PANELS):
        ax.axvline(20, color="#B4B2A9", lw=0.8, ls=(0, (4, 3)), zorder=1)
        for i, (variant, _, colour) in enumerate(ROWS):
            seeds = acc[(task, variant)]
            for seed, value in sorted(seeds.items()):          # one dot per seed, spread a little so none hides
                ax.plot(value, i + 0.2 * (seed - 1), "o", ms=4.2, color=colour, alpha=0.85, mec="white", mew=0.4,
                        zorder=3, clip_on=False)
            med = statistics.median(seeds.values())
            ax.plot([med, med], [i - 0.36, i + 0.36], color=colour, lw=1.6, zorder=2, solid_capstyle="butt")
        ax.set_title(title)
        ax.set_xlim(0, 103)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xticklabels(["0", "20\n(chance)", "40", "60", "80", "100"])
        ax.set_xlabel("Accuracy (%)")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels([label for _, label, _ in ROWS])
    for tick, (_, _, colour) in zip(axes[0].get_yticklabels(), ROWS):
        tick.set_color(colour if colour != OTHER else "#5F5E5A")
    axes[0].set_ylim(len(ROWS) - 0.45, -0.55)
    fig.subplots_adjust(left=0.345, right=0.985, top=0.86, bottom=0.2, wspace=0.08)
    return fig


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "assets"), exist_ok=True)
    out = os.path.join(ROOT, "assets", "results.svg")
    # Methods:
    # 1. Read the 54 toy runs (9 memories x 2 tasks x 3 seeds) from runs/toy/*.json.
    # 2. Accuracy is that of the final model on 512 fresh sequences, at the scored positions only.
    # 3. One dot per seed; the vertical tick is the median of the three seeds.
    # 4. The dashed line is chance (five possible answers).
    fig = build()
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)
