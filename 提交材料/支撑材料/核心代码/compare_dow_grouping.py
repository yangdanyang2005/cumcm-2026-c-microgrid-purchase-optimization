"""比较两种星期分组：哪一组内差异更大、更值得在预测时分开。

方案 A（旧代码）：周一至周五 vs 周六至周日
方案 B（问题2–4现用）：周五至周六 vs 其余五天（日、一、二、三、四）

两种方案都是「5 天 vs 2 天」，样本量结构相同，指标可直接对比。
判别对象以小区负载为主（星期规律主要体现在用电）；光伏作对照。
先扣除月份均值，避免季节把星期效应淹没或夸大。

运行（在 code/ 目录，或任意目录）：
    python compare_dow_grouping.py
    python compare_dow_grouping.py --no-plot
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import mpl_backend  # noqa: F401
import matplotlib.pyplot as plt
from scipy import stats

from utils import DT_H, FIGURES_DIR, RESULTS_DIR, T, load_attachment2

RNG = np.random.default_rng(2026)
DOW_CN = ["一", "二", "三", "四", "五", "六", "日"]
N_PERM = 999
HIST_WIN = 150
MIN_SAME = 8
WF_START = 56

SCHEMES = {
    "A_周末": {
        "name": "周一至周五 vs 周六至周日",
        "short": "A",
        "special_label": "周六日",
        "other_label": "周一至周五",
        "flag": lambda d: int(d.weekday() >= 5),
    },
    "B_周五六": {
        "name": "周五至周六 vs 其余五天",
        "short": "B",
        "special_label": "周五六",
        "other_label": "日一二三四",
        "flag": lambda d: int(d.weekday() in (4, 5)),
    },
}


def fourier_terms(doy: np.ndarray, kmax: int = 3) -> np.ndarray:
    cols = [np.sin(2 * np.pi * k * doy / 365.0) for k in range(1, kmax + 1)]
    cols += [np.cos(2 * np.pi * k * doy / 365.0) for k in range(1, kmax + 1)]
    return np.column_stack(cols)


def ols_r2(y: np.ndarray, X: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def month_center(Y: np.ndarray, months: np.ndarray) -> np.ndarray:
    """每个月减去该月平均日曲线，去掉季节水平与季节形态。"""
    Z = np.array(Y, dtype=float, copy=True)
    for m in range(1, 13):
        mask = months == m
        if mask.any():
            Z[mask] -= Y[mask].mean(axis=0)
    return Z


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    pooled = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    if pooled <= 0:
        return 0.0
    return float((b.mean() - a.mean()) / np.sqrt(pooled))


def eta_squared(y: np.ndarray, g: np.ndarray) -> float:
    y = np.asarray(y, float)
    grand = y.mean()
    sst = float(np.sum((y - grand) ** 2))
    if sst <= 0:
        return 0.0
    ssb = 0.0
    for lab in (0, 1):
        yi = y[g == lab]
        ssb += len(yi) * float(yi.mean() - grand) ** 2
    return ssb / sst


def ss_ratio(Y: np.ndarray, g: np.ndarray) -> tuple[float, float, float]:
    """返回 (组间平方和, 组内平方和, 组间/组内)。"""
    Y = np.asarray(Y, float)
    grand = Y.mean(axis=0)
    bss = wss = 0.0
    for lab in (0, 1):
        Yi = Y[g == lab]
        mu = Yi.mean(axis=0)
        bss += len(Yi) * float(np.sum((mu - grand) ** 2))
        wss += float(np.sum((Yi - mu) ** 2))
    return bss, wss, (bss / wss if wss > 0 else 0.0)


def calinski_harabasz(Y: np.ndarray, g: np.ndarray) -> float:
    n = len(Y)
    bss, wss, _ = ss_ratio(Y, g)
    if wss <= 0 or n <= 2:
        return 0.0
    return (bss / 1.0) / (wss / (n - 2))


def profile_l2(Y: np.ndarray, g: np.ndarray) -> float:
    mu0 = Y[g == 0].mean(axis=0)
    mu1 = Y[g == 1].mean(axis=0)
    return float(np.linalg.norm(mu1 - mu0))


def profile_l1(Y: np.ndarray, g: np.ndarray) -> float:
    mu0 = Y[g == 0].mean(axis=0)
    mu1 = Y[g == 1].mean(axis=0)
    return float(np.mean(np.abs(mu1 - mu0)))


def slotwise_cohen(Y: np.ndarray, g: np.ndarray) -> np.ndarray:
    out = np.zeros(Y.shape[1], dtype=float)
    a, b = Y[g == 0], Y[g == 1]
    for t in range(Y.shape[1]):
        out[t] = cohens_d(a[:, t], b[:, t])
    return out


def bh_significant(pvals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    thresh = alpha * (np.arange(1, n + 1) / n)
    hit = ranked <= thresh
    reject = np.zeros(n, dtype=bool)
    if hit.any():
        reject[order[: int(np.where(hit)[0].max()) + 1]] = True
    return reject


def perm_p_l2(Y: np.ndarray, g: np.ndarray, n_perm: int = N_PERM) -> float:
    obs = profile_l2(Y, g)
    count = 0
    for _ in range(n_perm):
        if profile_l2(Y, RNG.permutation(g)) >= obs - 1e-15:
            count += 1
    return (count + 1) / (n_perm + 1)


def walkforward_mae(Y: np.ndarray, g: np.ndarray) -> dict:
    """用历史同组日均曲线预测当天，对比「不分组的历史总均」。无未来信息。"""
    n = len(Y)
    err_group, err_all = [], []
    for i in range(WF_START, n):
        lo = max(0, i - HIST_WIN)
        hist = np.arange(lo, i)
        same = g[hist] == g[i]
        if int(same.sum()) < MIN_SAME:
            continue
        pred_g = Y[hist][same].mean(axis=0)
        pred_a = Y[hist].mean(axis=0)
        err_group.append(float(np.mean(np.abs(pred_g - Y[i]))))
        err_all.append(float(np.mean(np.abs(pred_a - Y[i]))))
    eg = float(np.mean(err_group)) if err_group else np.nan
    ea = float(np.mean(err_all)) if err_all else np.nan
    return {
        "mae_group": eg,
        "mae_all": ea,
        "mae_drop": (ea - eg) / ea if ea and ea > 0 else 0.0,
        "n_eval": len(err_group),
    }


def analyze_series(Y: np.ndarray, g: np.ndarray, months: np.ndarray, doy: np.ndarray) -> dict:
    daily = Y.sum(axis=1) * DT_H
    fou = fourier_terms(doy, 3)
    X0 = np.column_stack([np.ones(len(daily)), fou])
    X1 = np.column_stack([np.ones(len(daily)), fou, g.astype(float)])
    Z = month_center(Y, months)
    zdaily = Z.sum(axis=1) * DT_H

    a, b = daily[g == 0], daily[g == 1]
    za, zb = zdaily[g == 0], zdaily[g == 1]
    tt = stats.ttest_ind(za, zb, equal_var=False)

    slot_d = slotwise_cohen(Z, g)
    slot_p = np.array(
        [stats.ttest_ind(Z[g == 0, t], Z[g == 1, t], equal_var=False).pvalue for t in range(T)]
    )
    shape = Y / np.maximum(Y.mean(axis=1, keepdims=True), 1e-9)
    shape_z = month_center(shape, months)

    bss, wss, ratio = ss_ratio(Z, g)
    wf = walkforward_mae(Y, g)

    return {
        "n_other": int((g == 0).sum()),
        "n_special": int((g == 1).sum()),
        "daily_mean_other": float(a.mean()),
        "daily_mean_special": float(b.mean()),
        "daily_rel_diff": float(abs(b.mean() - a.mean()) / abs(a.mean())) if a.mean() else 0.0,
        "cohen_d_raw": abs(cohens_d(a, b)),
        "cohen_d_season": abs(cohens_d(za, zb)),
        "welch_p_season": float(tt.pvalue),
        "eta2_season": eta_squared(zdaily, g),
        "r2_season_only": ols_r2(daily, X0),
        "r2_season_plus_group": ols_r2(daily, X1),
        "delta_r2": ols_r2(daily, X1) - ols_r2(daily, X0),
        "profile_l1": profile_l1(Z, g),
        "profile_l2": profile_l2(Z, g),
        "shape_l2": profile_l2(shape_z, g),
        "slot_d_mean": float(np.mean(np.abs(slot_d))),
        "slot_d_max": float(np.max(np.abs(slot_d))),
        "slot_sig_fdr": int(bh_significant(slot_p).sum()),
        "ch_index": calinski_harabasz(Z, g),
        "bss": bss,
        "wss": wss,
        "bss_wss": ratio,
        "perm_p_l2": perm_p_l2(Z, g),
        **wf,
    }


def weekday_table(dates, load, pv) -> list[dict]:
    rows = []
    e_l = load.sum(axis=1) * DT_H
    e_p = pv.sum(axis=1) * DT_H
    dows = np.array([d.weekday() for d in dates])
    for w in range(7):
        m = dows == w
        rows.append(
            {
                "dow": w,
                "name": f"周{DOW_CN[w]}",
                "n": int(m.sum()),
                "load_kwh": float(e_l[m].mean()),
                "pv_kwh": float(e_p[m].mean()),
                "load_profile": load[m].mean(axis=0).tolist(),
            }
        )
    return rows


def setup_font():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25


def plot_all(dates, load, pv, flags, wd_rows, scores):
    setup_font()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    hours = (np.arange(T) + 1) / 6.0
    colors7 = ["#4e79a7", "#59a14f", "#f28e2b", "#e15759", "#b07aa1", "#edc948", "#76b7b2"]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(range(7), [r["load_kwh"] / 1000 for r in wd_rows], color=colors7)
    ax.set_xticks(range(7), [r["name"] for r in wd_rows])
    ax.set_ylabel("日均负载电量 / 兆瓦时")
    fig.savefig(FIGURES_DIR / "fig_dow_daily_load.pdf")
    fig.savefig(FIGURES_DIR / "fig_dow_daily_load.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for r, c in zip(wd_rows, colors7):
        ax.plot(hours, r["load_profile"], color=c, lw=1.8, label=r["name"])
    ax.set_xlabel("时刻 / 小时")
    ax.set_ylabel("平均负载 / 千瓦")
    ax.set_xlim(0, 24)
    ax.legend(frameon=False, ncol=4)
    fig.savefig(FIGURES_DIR / "fig_dow_load_profiles.pdf")
    fig.savefig(FIGURES_DIR / "fig_dow_load_profiles.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=True)
    for ax, key, spec in zip(axes, SCHEMES, SCHEMES.values()):
        g = flags[key]
        ax.plot(hours, load[g == 0].mean(axis=0), color="#1f4e79", lw=2.0, label=spec["other_label"])
        ax.plot(hours, load[g == 1].mean(axis=0), color="#c45911", lw=2.0, label=spec["special_label"])
        ax.set_title(spec["name"], fontsize=10)
        ax.set_xlabel("时刻 / 小时")
        ax.set_xlim(0, 24)
        ax.legend(frameon=False)
    axes[0].set_ylabel("平均负载 / 千瓦")
    fig.savefig(FIGURES_DIR / "fig_grouping_load_profiles.pdf")
    fig.savefig(FIGURES_DIR / "fig_grouping_load_profiles.png")
    plt.close(fig)

    metric_keys = [
        ("cohen_d_season", "日电量|d|"),
        ("delta_r2", "增量R²"),
        ("profile_l2", "曲线L2"),
        ("ch_index", "CH指数"),
        ("shape_l2", "形状L2"),
        ("mae_drop", "预测MAE降幅"),
    ]
    labels = [lab for _, lab in metric_keys]
    a_vals = [scores["A_周末"]["load"][k] for k, _ in metric_keys]
    b_vals = [scores["B_周五六"]["load"][k] for k, _ in metric_keys]
    # 量纲不同，按「该指标两方案中的较大值」归一化，仅用于图示
    a_n, b_n = [], []
    for va, vb in zip(a_vals, b_vals):
        m = max(abs(va), abs(vb), 1e-12)
        a_n.append(va / m)
        b_n.append(vb / m)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.bar(x - 0.18, a_n, 0.36, color="#1f4e79", label="方案A 周末")
    ax.bar(x + 0.18, b_n, 0.36, color="#c45911", label="方案B 周五六")
    ax.set_xticks(x, labels)
    ax.set_ylabel("相对较大方案归一化")
    ax.legend(frameon=False)
    fig.savefig(FIGURES_DIR / "fig_grouping_metrics.pdf")
    fig.savefig(FIGURES_DIR / "fig_grouping_metrics.png")
    plt.close(fig)


def fmt(x, nd=4):
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "nan"
    return f"{float(x):.{nd}f}"


def print_block(title: str, rows: list[tuple], lower_better: set[str] | None = None):
    lower_better = lower_better or set()
    print(f"\n{title}")
    print(f"{'指标':<28}{'方案A 周末':>14}{'方案B 周五六':>14}{'更强分离':>8}")
    print("-" * 64)
    for row in rows:
        name, va, vb = row[0], row[1], row[2]
        if name in lower_better:
            winner = "A" if va < vb else ("B" if vb < va else "平")
        else:
            winner = "A" if va > vb else ("B" if vb > va else "平")
        print(f"{name:<28}{fmt(va):>14}{fmt(vb):>14}{winner:>8}")


def verdict(scores: dict) -> dict:
    """负载上「越大表示两组越不同 / 越值得分开」的指标投票。"""
    keys = [
        ("cohen_d_season", "去季节后日电量 Cohen's d 绝对值"),
        ("delta_r2", "控制季节后分组增量 R²"),
        ("eta2_season", "去季节后日电量 η²"),
        ("profile_l2", "去季节后日曲线组均值 L2"),
        ("slot_d_mean", "逐时刻平均 |Cohen's d|"),
        ("ch_index", "日曲线 Calinski-Harabasz"),
        ("bss_wss", "组间/组内平方和比"),
        ("shape_l2", "去水平后的形态 L2"),
        ("mae_drop", "滚动预测中分组带来的 MAE 降幅"),
        ("slot_sig_fdr", "FDR 下显著不同的时刻数"),
    ]
    votes_a = votes_b = 0
    detail = []
    for k, lab in keys:
        va = scores["A_周末"]["load"][k]
        vb = scores["B_周五六"]["load"][k]
        win = "A" if va > vb else ("B" if vb > va else "tie")
        if win == "A":
            votes_a += 1
        elif win == "B":
            votes_b += 1
        detail.append({"metric": k, "label": lab, "A": va, "B": vb, "winner": win})

    if votes_a > votes_b:
        winner, reason = "A_周末", "负载多项分离度指标上，周六日分组更大"
    elif votes_b > votes_a:
        winner, reason = "B_周五六", "负载多项分离度指标上，周五六分组更大"
    else:
        # 平票时看最贴近建模用途的预测增益
        da = scores["A_周末"]["load"]["mae_drop"]
        db = scores["B_周五六"]["load"]["mae_drop"]
        winner = "A_周末" if da >= db else "B_周五六"
        reason = "指标票数打平，按滚动预测 MAE 降幅打破平局"

    return {
        "winner": winner,
        "winner_name": SCHEMES[winner]["name"],
        "votes_A": votes_a,
        "votes_B": votes_b,
        "reason": reason,
        "detail": detail,
    }


def main():
    parser = argparse.ArgumentParser(description="比较两种星期分组的规律差异")
    parser.add_argument("--no-plot", action="store_true", help="只算指标，不存图")
    args = parser.parse_args()

    att2 = load_attachment2()
    dates: list[date] = att2["dates"]
    load, pv = att2["load"], att2["pv"]
    months = np.array([d.month for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    flags = {k: np.array([spec["flag"](d) for d in dates], dtype=int) for k, spec in SCHEMES.items()}

    print("数据天数", len(dates), "每日时段", T)
    print("方案A：", SCHEMES["A_周末"]["name"], "特殊组天数", int(flags["A_周末"].sum()))
    print("方案B：", SCHEMES["B_周五六"]["name"], "特殊组天数", int(flags["B_周五六"].sum()))

    wd_rows = weekday_table(dates, load, pv)
    print("\n按星期几的日均电量（先看周五、周六、周日谁更像谁）")
    print(f"{'星期':<6}{'天数':>6}{'负载kWh':>14}{'光伏kWh':>14}")
    for r in wd_rows:
        print(f"{r['name']:<6}{r['n']:>6}{r['load_kwh']:>14.2f}{r['pv_kwh']:>14.2f}")

    scores = {}
    for key in SCHEMES:
        scores[key] = {
            "load": analyze_series(load, flags[key], months, doy),
            "pv": analyze_series(pv, flags[key], months, doy),
            "net": analyze_series(np.maximum(load - pv, 0.0), flags[key], months, doy),
        }

    sa, sb = scores["A_周末"]["load"], scores["B_周五六"]["load"]
    print_block(
        "负载：两组规律差多少（数值越大，越值得按该方案分开）",
        [
            ("特殊组天数", sa["n_special"], sb["n_special"]),
            ("日电量相对差", sa["daily_rel_diff"], sb["daily_rel_diff"]),
            ("Cohen's d（原始日电量）", sa["cohen_d_raw"], sb["cohen_d_raw"]),
            ("Cohen's d（去季节日电量）", sa["cohen_d_season"], sb["cohen_d_season"]),
            ("Welch p（去季节日电量）", sa["welch_p_season"], sb["welch_p_season"]),
            ("η²（去季节日电量）", sa["eta2_season"], sb["eta2_season"]),
            ("增量R²（季节+分组）", sa["delta_r2"], sb["delta_r2"]),
            ("日曲线组均值L1", sa["profile_l1"], sb["profile_l1"]),
            ("日曲线组均值L2", sa["profile_l2"], sb["profile_l2"]),
            ("形态L2（去掉日水平）", sa["shape_l2"], sb["shape_l2"]),
            ("逐时刻平均|d|", sa["slot_d_mean"], sb["slot_d_mean"]),
            ("FDR显著时刻数/144", sa["slot_sig_fdr"], sb["slot_sig_fdr"]),
            ("Calinski-Harabasz", sa["ch_index"], sb["ch_index"]),
            ("组间/组内平方和", sa["bss_wss"], sb["bss_wss"]),
            ("曲线L2置换p", sa["perm_p_l2"], sb["perm_p_l2"]),
            ("滚动预测MAE降幅", sa["mae_drop"], sb["mae_drop"]),
            ("分组预测MAE", sa["mae_group"], sb["mae_group"]),
        ],
        lower_better={"Welch p（去季节日电量）", "曲线L2置换p", "分组预测MAE"},
    )
    print("说明：p 值与分组预测 MAE 是越小越好；其余指标越大表示两组差得越开。投票只使用后者。")

    pa, pb = scores["A_周末"]["pv"], scores["B_周五六"]["pv"]
    print_block(
        "光伏对照（星期通常不应主导发电，两组差应都很小）",
        [
            ("Cohen's d（去季节日电量）", pa["cohen_d_season"], pb["cohen_d_season"]),
            ("增量R²", pa["delta_r2"], pb["delta_r2"]),
            ("日曲线组均值L2", pa["profile_l2"], pb["profile_l2"]),
            ("滚动预测MAE降幅", pa["mae_drop"], pb["mae_drop"]),
        ],
    )

    na, nb = scores["A_周末"]["net"], scores["B_周五六"]["net"]
    print_block(
        "净负载 max(负载-光伏,0) 补充",
        [
            ("Cohen's d（去季节日电量）", na["cohen_d_season"], nb["cohen_d_season"]),
            ("增量R²", na["delta_r2"], nb["delta_r2"]),
            ("日曲线组均值L2", na["profile_l2"], nb["profile_l2"]),
            ("滚动预测MAE降幅", na["mae_drop"], nb["mae_drop"]),
        ],
    )

    judge = verdict(scores)
    print("\n===== 结论（以负载为准）=====")
    print(f"投票  A={judge['votes_A']}  B={judge['votes_B']}")
    print(f"更值得分开的分组：方案{SCHEMES[judge['winner']]['short']}  {judge['winner_name']}")
    print(judge["reason"])
    print("若光伏两组差异都接近 0，说明星期分组应只作用于负载，不必强行用于光伏。")

    out = {
        "schemes": {k: v["name"] for k, v in SCHEMES.items()},
        "weekday": [{k: r[k] for k in ("dow", "name", "n", "load_kwh", "pv_kwh")} for r in wd_rows],
        "scores": scores,
        "verdict": judge,
        "notes": {
            "season": "曲线与日电量先减当月均值，增量R²在 Fourier 季节项之后加入分组哑变量",
            "prediction": f"从第{WF_START}天起，用过去{HIST_WIN}天同组日均曲线预测当天，对比不分组总均",
            "vote": "只在负载上对「越大越分离」的指标投票；p 值仅作显著性参考",
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "dow_grouping_compare.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已写入", path)

    if not args.no_plot:
        plot_all(dates, load, pv, flags, wd_rows, scores)
        print("图已保存到", FIGURES_DIR)


if __name__ == "__main__":
    main()
