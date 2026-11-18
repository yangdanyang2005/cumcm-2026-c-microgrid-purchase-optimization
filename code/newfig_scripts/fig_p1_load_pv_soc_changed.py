"""Redraw the two panels in section 4.3 from the original Problem 1 results.

Read-only source: results/problem1.json (arrays load, pv, s, and scalar s0).
Original plotting conventions: code/1.py::plot_p1.
The original sample timing is preserved: load/PV at (1..144)/6 hours;
storage at (0..144)/6 hours, with s0 prepended to s.

Run from any working directory using Python with NumPy and Matplotlib:
    python -B code/newfig_scripts/fig_p1_load_pv_soc_changed.py

All generated images are saved ONLY to paper/figures. Existing files are
never overwritten. Use --tag v2 (etc.) for a separate reproducible version.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
LOCAL_PACKAGES = ROOT / "paper" / "build_4_3" / "python_packages"
if LOCAL_PACKAGES.is_dir():
    sys.path.insert(0, str(LOCAL_PACKAGES))
# Keep Matplotlib's font cache inside the permitted paper build directory.
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "paper" / "build_4_3" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np


def style_axes(ax, ylabel: str) -> None:
    ax.set_xlabel("时刻 / 小时", fontsize=17, labelpad=7)
    ax.set_ylabel(ylabel, fontsize=17, labelpad=9)
    ax.set_xlim(0, 24)
    ax.set_xticks(np.arange(0, 25, 4))
    ax.tick_params(axis="both", labelsize=14, length=4, pad=5)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#6B7280")
    ax.grid(axis="y", color="#CBD2D8", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)


def save_pair(fig, basename: str) -> None:
    # main() checks every target before any files are created.
    for extension in ("pdf", "png"):
        path = ROOT / "paper" / "figures" / f"{basename}.{extension}"
        with path.open("xb") as stream:
            fig.savefig(stream, format=extension, dpi=240,
                        facecolor="white", metadata={"Creator": Path(__file__).name}
                        if extension == "pdf" else None)
        print(f"Saved: {path}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="", help="Optional new version tag, e.g. v2")
    args = parser.parse_args()
    if args.tag and re.fullmatch(r"[A-Za-z0-9_-]+", args.tag) is None:
        parser.error("--tag must contain only ASCII letters, numbers, underscores or hyphens")
    middle = f"_{args.tag}" if args.tag else ""
    basenames = [f"fig_p1_load_pv{middle}_changed", f"fig_p1_soc{middle}_changed"]
    outdir = ROOT / "paper" / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    targets = [outdir / f"{name}.{ext}" for name in basenames for ext in ("pdf", "png")]
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing figures. Use --tag.\n" + "\n".join(existing))

    source = ROOT / "results" / "problem1.json"
    raw = source.read_bytes()
    results = json.loads(raw.decode("utf-8-sig"))
    load = np.asarray(results["load"], dtype=float)
    pv = np.asarray(results["pv"], dtype=float)
    s = np.asarray(results["s"], dtype=float)
    if load.shape != (144,) or pv.shape != load.shape or s.shape != load.shape:
        raise ValueError("Expected 144 original ten-minute slots in every source array")
    if not all(np.isfinite(a).all() for a in (load, pv, s)):
        raise ValueError("Non-finite source data")
    soc = np.r_[float(results["s0"]), s]
    if soc.min() < 1200 - 1e-6 or soc.max() > 10800 + 1e-6:
        raise ValueError("Storage result outside source-model capacity limits")

    # Explicit Chinese font selection avoids machine-dependent fallback glyphs.
    fontfile = Path("C:/Windows/Fonts/msyh.ttc")
    if fontfile.exists():
        font_manager.fontManager.addfont(str(fontfile))
        chinese_font = font_manager.FontProperties(fname=str(fontfile)).get_name()
    else:
        chinese_font = "Microsoft YaHei"
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [chinese_font, "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 140,
        "axes.linewidth": 0.8,
        "legend.fontsize": 13,
    })
    # Fixed identical canvas dimensions suit a vertical pair of paper panels.
    # Margins reserve enough space for enlarged Chinese labels and numeric ticks.
    def canvas():
        fig, ax = plt.subplots(figsize=(9, 3.15))
        fig.subplots_adjust(left=0.15, right=0.982, bottom=0.255, top=0.96)
        return fig, ax

    hours = (np.arange(144) + 1) / 6.0
    fig, ax = canvas()
    # interpolate=True includes the exact piecewise-linear crossing positions.
    # Fill only the area between the load and PV curves, never from zero.
    green_fill = ax.fill_between(hours, load, pv, where=pv >= load, interpolate=True,
                                 color="#68B779", alpha=0.40, linewidth=0,
                                 label="净光伏", zorder=1)
    red_fill = ax.fill_between(hours, load, pv, where=pv <= load, interpolate=True,
                               color="#E77570", alpha=0.37, linewidth=0,
                               label="净负载", zorder=1)
    load_line, = ax.plot(hours, load, color="#244F79", linewidth=1.8,
                         label="负载", zorder=3)
    pv_line, = ax.plot(hours, pv, color="#278A4D", linewidth=1.8,
                       label="光伏", zorder=3)
    style_axes(ax, "功率 / 千瓦")
    ax.set_ylim(-100, 9100)
    ax.set_yticks(np.arange(0, 8001, 2000))
    ax.legend(handles=[load_line, pv_line, green_fill, red_fill],
              loc="upper center", ncol=4, frameon=False,
              borderaxespad=0.15, handlelength=1.6, columnspacing=1.4)
    save_pair(fig, basenames[0])

    fig, ax = canvas()
    hours_soc = np.arange(145) / 6.0
    ax.plot(hours_soc, soc, color="#278A4D", linewidth=1.8,
            label="储电量", zorder=3)
    ax.axhline(1200, color="#BA4949", linestyle="--", linewidth=1.0, zorder=2)
    ax.axhline(10800, color="#BA4949", linestyle="--", linewidth=1.0, zorder=2)
    style_axes(ax, "储电量 / 千瓦时")
    ax.set_ylim(0, 12000)
    ax.set_yticks([0, 1200, 6000, 10800, 12000])
    save_pair(fig, basenames[1])
    print(f"Source: {source}")
    print(f"SHA256: {hashlib.sha256(raw).hexdigest()}")
    print(f"Source samples: {len(load)}; SOC including initial state: {len(soc)}")
    print(f"Strict sign-changing intersections: {np.count_nonzero(np.diff(np.sign(pv - load)))}")
    print(f"SOC range: {soc.min():.6f} to {soc.max():.6f} kWh")


if __name__ == "__main__":
    main()
