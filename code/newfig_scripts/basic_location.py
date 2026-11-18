"""重绘微网结构图：交流母线改为电力枢纽圆圈，不标注名称。"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).with_suffix(".pdf")

C_GRID_F = (0.855, 0.910, 0.988)
C_GRID_E = (0.424, 0.557, 0.749)
C_PV_F = (1.000, 0.949, 0.800)
C_PV_E = (0.839, 0.714, 0.337)
C_BUS_F = (0.882, 0.835, 0.906)
C_BUS_E = (0.588, 0.451, 0.651)
C_LOAD_F = (0.835, 0.910, 0.831)
C_LOAD_E = (0.510, 0.702, 0.400)
C_ST_F = (1.000, 0.902, 0.800)
C_ST_E = (0.843, 0.608, 0.000)
C_MG_F = (0.980, 0.984, 0.988)
C_MG_E = (0.400, 0.400, 0.400)
A_GRID = (0.184, 0.365, 0.624)
A_PV = (0.541, 0.427, 0.106)
A_CURT = (0.722, 0.329, 0.314)
A_LOAD = (0.239, 0.478, 0.227)
A_ST = (0.702, 0.420, 0.000)


def _box(ax, xy, w, h, fc, ec, text, fontsize=11, dy=0.0):
    ax.add_patch(
        FancyBboxPatch(
            xy,
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.08",
            linewidth=1.5,
            facecolor=fc,
            edgecolor=ec,
            mutation_aspect=0.9,
        )
    )
    cx, cy = xy[0] + w / 2, xy[1] + h / 2 + dy
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, color="#222222", linespacing=1.35)


def _arrow(ax, p0, p1, color, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>",
            mutation_scale=12,
            lw=1.7,
            color=color,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
        )
    )


def main():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8.70, 5.26))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.05)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.add_patch(
        FancyBboxPatch(
            (2.55, 0.35),
            7.15,
            5.35,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            linewidth=1.5,
            linestyle=(0, (6, 3.5)),
            facecolor=C_MG_F,
            edgecolor=C_MG_E,
        )
    )
    ax.text(2.82, 5.48, "微网", fontsize=11, color="#333333", va="center")

    grid = (0.18, 2.42, 1.95, 1.22)
    pv = (4.28, 4.22, 1.95, 0.95)
    load = (7.72, 2.42, 1.75, 1.22)
    st = (4.15, 0.55, 2.20, 1.22)
    hub = (5.26, 3.03)
    r_out, r_in = 0.42, 0.26

    _box(ax, grid[:2], grid[2], grid[3], C_GRID_F, C_GRID_E, "外部电网\n只购不售")
    _box(ax, pv[:2], pv[2], pv[3], C_PV_F, C_PV_E, "光伏发电")
    _box(ax, load[:2], load[2], load[3], C_LOAD_F, C_LOAD_E, "小区负载")
    _box(ax, st[:2], st[2], st[3], C_ST_F, C_ST_E, "储能设备\n容量窗 1200–10800 kWh\n功率 $\\leq$ 5000 kW，$\\eta=0.9$", fontsize=8.5, dy=0.02)

    ax.add_patch(Circle(hub, r_out, facecolor=C_BUS_F, edgecolor=C_BUS_E, linewidth=2.2, zorder=3))
    ax.add_patch(Circle(hub, r_in, facecolor="white", edgecolor=C_BUS_E, linewidth=1.6, zorder=4))
    ax.add_patch(Circle(hub, 0.06, facecolor=C_BUS_E, edgecolor=C_BUS_E, linewidth=0.4, zorder=5))

    gx = grid[0] + grid[2]
    gy = grid[1] + grid[3] / 2
    _arrow(ax, (gx + 0.06, gy), (hub[0] - r_out - 0.02, hub[1]), A_GRID)
    ax.text((gx + hub[0] - r_out) / 2, gy + 0.22, "购电 $g$ / 紧急 $e$", fontsize=9, color=A_GRID, ha="center")

    px = pv[0] + pv[2] / 2
    py = pv[1]
    _arrow(ax, (px, py - 0.04), (hub[0], hub[1] + r_out + 0.02), A_PV)
    ax.text(px + 0.55, (py + hub[1] + r_out) / 2, "消纳 $w$", fontsize=9, color=A_PV, ha="left")

    _arrow(ax, (pv[0] + pv[2] + 0.04, pv[1] + pv[3] / 2), (7.15, pv[1] + pv[3] / 2), A_CURT, ls=(0, (5, 2.2)))
    ax.text(7.28, pv[1] + pv[3] / 2, "弃光", fontsize=9, color=A_CURT, va="center")

    lx = load[0]
    ly = load[1] + load[3] / 2
    _arrow(ax, (hub[0] + r_out + 0.02, hub[1]), (lx - 0.06, ly), A_LOAD)
    ax.text((hub[0] + r_out + lx) / 2, ly + 0.22, "供电", fontsize=9, color=A_LOAD, ha="center")

    sx = st[0] + st[2] / 2
    sy = st[1] + st[3]
    _arrow(ax, (hub[0] - 0.18, hub[1] - r_out - 0.02), (sx - 0.22, sy + 0.04), A_ST)
    _arrow(ax, (sx + 0.22, sy + 0.04), (hub[0] + 0.18, hub[1] - r_out - 0.02), A_ST)
    ax.text(hub[0] - 0.72, (hub[1] + sy) / 2 - 0.02, "充电 $c$", fontsize=9, color=A_ST, ha="center")
    ax.text(hub[0] + 0.72, (hub[1] + sy) / 2 - 0.02, "放电 $d$", fontsize=9, color=A_ST, ha="center")

    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight", pad_inches=0.08, dpi=160)
    plt.close(fig)
    print("已写入", OUT)


if __name__ == "__main__":
    main()
