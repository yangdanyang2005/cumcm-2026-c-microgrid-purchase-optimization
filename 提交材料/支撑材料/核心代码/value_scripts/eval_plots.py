"""评价结果的数据图，输出到 results/value/figures。"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from eval_lib import FIG_DIR


def _setup():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png")
    plt.close(fig)


def plot_cost_vs_perfect(rows: list[dict]):
    _setup()
    names = [r["name"] for r in rows]
    actual = [r["actual"] / 1e4 for r in rows]
    ideal = [r["ideal"] / 1e4 for r in rows]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.bar(x - 0.18, actual, 0.36, color="#1f4e79", label="模型总费用")
    ax.bar(x + 0.18, ideal, 0.36, color="#70ad47", label="完全信息下界")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("总费用 / 万元")
    ax.legend(frameon=False)
    _save(fig, "fig_value_cost_vs_perfect")


def plot_emergency_tails(rows: list[dict]):
    _setup()
    names = [r["name"] for r in rows]
    p95 = [r["p95"] for r in rows]
    cvar = [r["cvar"] for r in rows]
    mx = [r["max"] for r in rows]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.bar(x - 0.25, p95, 0.25, color="#5b9bd5", label="P95")
    ax.bar(x, cvar, 0.25, color="#ed7d31", label="CVaR0.95")
    ax.bar(x + 0.25, mx, 0.25, color="#c00000", label="最大值")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("日紧急购电量 / 千瓦时")
    ax.legend(frameon=False)
    _save(fig, "fig_value_emergency_tail")


def plot_waste(rows: list[dict]):
    _setup()
    names = [r["name"] for r in rows]
    curtail = [r["curtail"] / 1e3 for r in rows]
    loss = [r["loss"] / 1e3 for r in rows]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.bar(x - 0.18, curtail, 0.36, color="#548235", label="弃光")
    ax.bar(x + 0.18, loss, 0.36, color="#7030a0", label="储能转换损耗")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("电量 / 兆瓦时")
    ax.legend(frameon=False)
    _save(fig, "fig_value_waste")


def plot_forecast_mae(blocks: list[dict]):
    _setup()
    labels = [b["label"] for b in blocks]
    vals = [b["mae"] for b in blocks]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.bar(labels, vals, color="#1f4e79")
    ax.set_ylabel("每次预测平均绝对偏差")
    ax.tick_params(axis="x", rotation=18)
    _save(fig, "fig_value_forecast_mae")


def plot_sensitivity(name: str, scenarios: dict, labels: dict, stem: str):
    _setup()
    keys = [k for k in labels if k != "base" and k in scenarios and "d_cost_pct" in scenarios[k]]
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.barh([labels[k] for k in keys], [scenarios[k]["d_cost_pct"] for k in keys], color="#c45911")
    ax.axvline(0.0, color="#333333", lw=0.8)
    ax.set_xlabel("相对基准费用变化 / %")
    _save(fig, stem)


def plot_daily_emergency(days, values, stem: str):
    _setup()
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.plot(np.arange(len(values)), values, color="#c00000", lw=1.0)
    ax.set_xlabel("从 2 月 1 日起的天数")
    ax.set_ylabel("日紧急购电量 / 千瓦时")
    _save(fig, stem)


def plot_daily_regret(days, extra, stem: str):
    _setup()
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.plot(np.arange(len(extra)), np.asarray(extra) / 1e3, color="#1f4e79", lw=1.0)
    ax.set_xlabel("从 2 月 1 日起的天数")
    ax.set_ylabel("相对完全信息的额外费用 / 千元")
    _save(fig, stem)
