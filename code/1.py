"""问题1：典型日循环经济调度。"""
from __future__ import annotations

import json

import mpl_backend  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from lp_microgrid import solve_day
from utils import (
    DT_H,
    E_MAX,
    E_MIN,
    ETA,
    FIGURES_DIR,
    RESULTS_DIR,
    T,
    block_charge_discharge_clock,
    load_attachment1,
    specified_slot_indices,
    write_result1,
)


def check_solution(price, load, pv, sol) -> dict:
    g, c, d, w, e, s = sol["g"], sol["c"], sol["d"], sol["w"], sol["e"], sol["s"]
    s_prev = sol["s0"]
    bal = []
    soc_res = []
    for t in range(T):
        bal.append(load[t] * DT_H - (g[t] + e[t] + w[t] + d[t] - c[t]))
        s_pred = s_prev + ETA * c[t] - d[t] / ETA
        soc_res.append(s[t] - s_pred)
        s_prev = s[t]
    return {
        "max_balance_abs": float(np.max(np.abs(bal))),
        "max_soc_dyn_abs": float(np.max(np.abs(soc_res))),
        "soc_min": float(s.min()),
        "soc_max": float(s.max()),
        "soc_box_ok": bool(s.min() >= E_MIN - 1e-6 and s.max() <= E_MAX + 1e-6),
        "cyclic_gap": float(sol["sT"] - sol["s0"]),
        "simultaneous_cd": float(np.max(np.minimum(c, d))),
        "pv_overuse": float(np.max(w - pv * DT_H)),
        "neg_g": float(g.min()),
    }


def _tables(sol, price, pv):
    slots = specified_slot_indices()
    table1 = {k: float(sol["g"][i]) for k, i in slots.items()}
    table1["全天购电量"] = float(sol["g"].sum())
    table1["全天购电费"] = float(sol["cost_plan"])
    blocks = block_charge_discharge_clock(sol["c"], sol["d"])
    table2 = {
        "blocks": [
            {"period": f"{h:02d}:00-{h+4:02d}:00", "charge": a, "discharge": b}
            for h, (a, b) in zip(range(0, 24, 4), blocks)
        ],
        "s0": sol["s0"],
        "sT": sol["sT"],
        "charge_sum": float(sol["c"].sum()),
        "discharge_sum": float(sol["d"].sum()),
        "curtail_sum": float((pv * DT_H - sol["w"]).sum()),
    }
    return table1, table2


def plot_p1(price, load, pv, sol):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.bbox"] = "tight"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    hours = (np.arange(T) + 1) / 6.0
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot(hours, price, color="#c45911", lw=1.4)
    ax.set_xlabel("时刻 / 小时")
    ax.set_ylabel("电价 / 元/千瓦时")
    ax.set_xlim(0, 24)
    fig.savefig(FIGURES_DIR / "fig_p1_price.pdf")
    fig.savefig(FIGURES_DIR / "fig_p1_price.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot(hours, load, color="#1f4e79", lw=1.4, label="负载")
    ax.plot(hours, pv, color="#548235", lw=1.4, label="光伏")
    ax.set_xlabel("时刻 / 小时")
    ax.set_ylabel("功率 / 千瓦")
    ax.set_xlim(0, 24)
    ax.legend(frameon=False)
    fig.savefig(FIGURES_DIR / "fig_p1_load_pv.pdf")
    fig.savefig(FIGURES_DIR / "fig_p1_load_pv.png")
    plt.close(fig)

    hours_soc = np.arange(T + 1) / 6.0
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot(hours, sol["g"], color="#1f4e79", lw=1.4, label="计划购电量")
    ax.set_xlabel("时刻 / 小时")
    ax.set_ylabel("购电量 / 千瓦时")
    ax.set_xlim(0, 24)
    fig.savefig(FIGURES_DIR / "fig_p1_purchase.pdf")
    fig.savefig(FIGURES_DIR / "fig_p1_purchase.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot(hours_soc, np.concatenate([[sol["s0"]], sol["s"]]), color="#548235", lw=1.6)
    ax.axhline(1200, color="#c00000", ls="--", lw=0.8)
    ax.axhline(10800, color="#c00000", ls="--", lw=0.8)
    ax.set_xlabel("时刻 / 小时")
    ax.set_ylabel("储电量 / 千瓦时")
    ax.set_xlim(0, 24)
    fig.savefig(FIGURES_DIR / "fig_p1_soc.pdf")
    fig.savefig(FIGURES_DIR / "fig_p1_soc.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.bar(hours, sol["c"], width=0.12, color="#5b9bd5", label="充电")
    ax.bar(hours, -sol["d"], width=0.12, color="#ed7d31", label="放电")
    ax.set_xlabel("时刻 / 小时")
    ax.set_ylabel("充放电量 / 千瓦时")
    ax.set_xlim(0, 24)
    ax.legend(frameon=False)
    fig.savefig(FIGURES_DIR / "fig_p1_charge_discharge.pdf")
    fig.savefig(FIGURES_DIR / "fig_p1_charge_discharge.png")
    plt.close(fig)


def main():
    att1 = load_attachment1()
    price, load, pv = att1["price"], att1["load"], att1["pv"]
    # 解答文件正式口径：E0=E144=6000 kWh
    sol = solve_day(price, load, pv, s_init=6000.0, cyclic=True, allow_emergency=False)
    chk = check_solution(price, load, pv, sol)
    sol_free = solve_day(price, load, pv, s_init=None, cyclic=True, allow_emergency=False)
    chk_free = check_solution(price, load, pv, sol_free)
    table1, table2 = _tables(sol, price, pv)
    table1_free, table2_free = _tables(sol_free, price, pv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_p1(price, load, pv, sol)
    write_result1(RESULTS_DIR / "result1.xlsx", sol["g"], sol["c"], sol["d"], sol["s0"], sol["sT"])
    out = {
        "table1": table1,
        "table2": table2,
        "check": chk,
        "data_stats": {
            "price_min": float(price.min()),
            "price_max": float(price.max()),
            "pv_max": float(pv.max()),
            "load_kwh": float((load * DT_H).sum()),
            "pv_kwh": float((pv * DT_H).sum()),
        },
        "alt_free_s0": {
            "table1": table1_free,
            "table2": table2_free,
            "check": chk_free,
        },
        "g": sol["g"].tolist(),
        "c": sol["c"].tolist(),
        "d": sol["d"].tolist(),
        "s": sol["s"].tolist(),
        "s0": sol["s0"],
        "price": price.tolist(),
        "load": load.tolist(),
        "pv": pv.tolist(),
    }
    out["time_align"] = "node_start"
    out["xlsx"] = str(RESULTS_DIR / "result1.xlsx")
    (RESULTS_DIR / "problem1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    from export_xlsx import write_problem1_summary

    write_problem1_summary(out)
    print("问题1 官方结果表", RESULTS_DIR / "result1.xlsx")
    print("问题1 汇总表", RESULTS_DIR / "result1_汇总.xlsx")
    print("问题1 购电费", round(sol["cost_plan"], 4), "元，购电量", round(sol["g"].sum(), 4), "千瓦时")
    print("起始储电量", round(sol["s0"], 4), "终止储电量", round(sol["sT"], 4), "千瓦时")
    print(
        "约束检查：功率平衡残差",
        f"{chk['max_balance_abs']:.2e}",
        "储电量箱约束",
        "满足" if chk["soc_box_ok"] else "不满足",
        "同时充放电",
        round(chk["simultaneous_cd"], 6),
        "弃光超量",
        round(chk["pv_overuse"], 6),
    )
    print("指定时段购电量", {k: round(v, 4) for k, v in table1.items()})
    print(
        "分时段充放电",
        [(round(b["charge"], 3), round(b["discharge"], 3)) for b in table2["blocks"]],
    )


if __name__ == "__main__":
    main()
