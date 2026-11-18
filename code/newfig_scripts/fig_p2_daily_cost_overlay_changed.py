"""Overlay daily planned and emergency costs with transparent green bars."""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "paper/build_5_3_cost"
os.environ["MPLCONFIGDIR"] = str(BUILD / "matplotlib")
LOCAL_PACKAGES = ROOT / "paper/build_4_3/python_packages"
if LOCAL_PACKAGES.is_dir():
    sys.path.insert(0, str(LOCAL_PACKAGES))

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np


def main() -> None:
    source = BUILD / "daily_cost_series_new.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 334:
        raise ValueError(f"Expected 334 daily records, found {len(rows)}.")

    x = np.asarray([int(row["day_number"]) for row in rows])
    plan = np.asarray([float(row["plan_cost_yuan"]) for row in rows]) / 10000
    emergency = np.asarray([float(row["emergency_cost_yuan"]) for row in rows]) / 10000
    if not np.array_equal(x, np.arange(1, 335)):
        raise ValueError("Evaluation-day sequence is not continuous from 1 to 334.")
    if np.any(plan < 0) or np.any(emergency < 0):
        raise ValueError("Cost series contains a negative value.")

    outputs = [
        ROOT / "paper/figures/fig_p2_daily_cost_overlay_changed.pdf",
        ROOT / "paper/figures/fig_p2_daily_cost_overlay_changed.png",
    ]
    if any(output.exists() for output in outputs):
        raise FileExistsError("Changed outputs already exist; refusing to overwrite them.")

    font_file = Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(str(font_file))
    family = font_manager.FontProperties(fname=str(font_file)).get_name()
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 12.5,
            "axes.labelsize": 12.5,
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
            "legend.fontsize": 12.5,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
        }
    )

    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.21, top=0.84)

    # Draw emergency cost first. The original dark green is then drawn over it
    # with low opacity, so red remains visible wherever the two bars overlap.
    red_bars = ax.bar(
        x,
        emergency,
        width=0.88,
        color="#CA4947",
        alpha=0.96,
        linewidth=0,
        label="日紧急购电费",
        rasterized=False,
        zorder=2,
    )
    green_bars = ax.bar(
        x,
        plan,
        width=0.88,
        color="#29855A",
        alpha=0.32,
        linewidth=0,
        label="日计划购电费",
        rasterized=False,
        zorder=3,
    )

    ax.set_xlim(0, 335)
    ax.set_xticks(np.arange(50, 334, 50))
    ax.set_xlabel("日期（评价期日序）", labelpad=6)
    ax.set_ylabel("购电费用（万元）", labelpad=7)
    ax.set_ylim(0, math.ceil(float(max(plan.max(), emergency.max()))))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    ax.tick_params(axis="both", length=3, pad=4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#777777")
    ax.grid(axis="y", color="#CDD4D7", linewidth=0.6, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(
        [green_bars, red_bars],
        ["日计划购电费", "日紧急购电费"],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        frameon=False,
        columnspacing=2.0,
        handlelength=1.6,
        borderaxespad=0,
    )

    for output in outputs:
        with output.open("xb") as stream:
            fig.savefig(stream, format=output.suffix[1:], dpi=260, facecolor="white")
        print(output)
    plt.close(fig)


if __name__ == "__main__":
    main()
