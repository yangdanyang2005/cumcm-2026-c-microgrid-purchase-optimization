"""问题2：周五六/其余五天分类 + 季节自回归条件分布 + 两阶段随机购电。"""
from __future__ import annotations

import importlib
import json
from datetime import date, timedelta
from pathlib import Path

import mpl_backend  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import openpyxl

from lp_microgrid import solve_with_lookahead
from lp_stochastic import kmeans, plan_evp, settle_day, solve_two_stage
from utils import (
    DATE0,
    DATE_END,
    DATE_FEB1,
    DT_H,
    E_INIT,
    FIGURES_DIR,
    PAPER_DATES,
    RESULTS_DIR,
    T,
    attach_path,
    block_charge_discharge,
    daterange,
    excel_serial,
    load_attachment1,
    load_attachment2,
    serial_to_date,
    specified_slot_indices,
)

check_solution = importlib.import_module("1").check_solution

RNG = np.random.default_rng(2026)
ALPHA_RIDGE = 2.0
LAMBDA_WEEK = 0.12
H_HIST = 150
K_SCEN = 8
POOL_RES = 36
LOAD_TYPE_GAMMA = 0.20
PV_TYPE_GAMMA = 0.85

OUT_DIR = RESULTS_DIR
FIG_DIR = FIGURES_DIR
JSON_PATH = OUT_DIR / "problem2_classified.json"
XLSX_PATH = OUT_DIR / "result2.xlsx"


def merge_emergency(e: np.ndarray, thr: float = 1e-6) -> list[tuple[str, float]]:
    periods = []
    i = 0
    while i < T:
        if e[i] <= thr:
            i += 1
            continue
        j = i
        acc = 0.0
        while j < T and e[j] > thr:
            acc += float(e[j])
            j += 1
        start_min = (i + 1) * 10
        end_min = (j + 1) * 10
        periods.append((_hm(start_min) + "-" + _hm(end_min), acc))
        i = j
    return periods

def _hm(minutes: int) -> str:
    extra = ""
    if minutes >= 24 * 60:
        extra = "+1"
        minutes -= 24 * 60
    h, m = divmod(minutes, 60)
    return f"{h}:{m:02d}{extra}"

def shift_emergency_label(lab: str, minutes: int = 10) -> str:
    left, right = lab.split("-", 1)

    def _parse(s: str) -> int:
        plus = 1440 if "+1" in s else 0
        hh, mm = s.replace("+1", "").split(":")
        return int(hh) * 60 + int(mm) + plus

    return _hm(_parse(left) + minutes) + "-" + _hm(_parse(right) + minutes)

def write_result2(path, days_out, g_map, c_map, d_map, s0_map, sT_map, e_map, template="附件5/result2.xlsx"):
    src = attach_path(template)
    wb = openpyxl.load_workbook(src)
    ws = wb["计划购电量"]
    serial_row = {}
    for r in range(2, ws.max_row + 1):
        v = ws.cell(r, 1).value
        if v is None:
            continue
        serial_row[excel_serial(serial_to_date(v))] = r
    for d in days_out:
        r = serial_row.get(excel_serial(d))
        if r is None:
            continue
        g = g_map[d]
        for t in range(T):
            ws.cell(r, t + 2, round(float(g[t]), 4))

    ws2 = wb["充放电量"]
    ws2.delete_rows(2, ws2.max_row)
    ws2.cell(1, 1, "日期")
    ws2.cell(1, 2, "时间段")
    ws2.cell(1, 3, "充电量")
    ws2.cell(1, 4, "放电量")
    ws2.cell(1, 5, "时刻")
    ws2.cell(1, 6, "储电量")
    periods = ["0:00-4:00", "4:00-8:00", "8:00-12:00", "12:00-16:00", "16:00-20:00", "20:00-24:00"]
    r = 2
    for d in days_out:
        blocks = block_charge_discharge(c_map[d], d_map[d])
        for b, (cs, ds) in enumerate(blocks):
            if b == 0:
                ws2.cell(r, 1, excel_serial(d))
            ws2.cell(r, 2, periods[b])
            ws2.cell(r, 3, round(float(cs), 4))
            ws2.cell(r, 4, round(float(ds), 4))
            if b == 0:
                ws2.cell(r, 5, "0:00")
                ws2.cell(r, 6, round(float(s0_map[d]), 4))
            if b == 1:
                ws2.cell(r, 5, "24:00")
                ws2.cell(r, 6, round(float(sT_map[d]), 4))
            r += 1

    ws3 = wb["紧急购电量"]
    ws3.delete_rows(2, ws3.max_row)
    ws3.cell(1, 1, "日期")
    ws3.cell(1, 2, "购电时间段")
    ws3.cell(1, 3, "购电量")
    r = 2
    n_em_days = 0
    for d in days_out:
        periods_e = merge_emergency(e_map[d])
        if not periods_e:
            continue
        n_em_days += 1
        for k, (lab, qty) in enumerate(periods_e):
            if k == 0:
                ws3.cell(r, 1, excel_serial(d))
            ws3.cell(r, 2, lab)
            ws3.cell(r, 3, round(float(qty), 4))
            r += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        wb.save(path)
    except PermissionError:
        alt = path.with_name(path.stem + "_新" + path.suffix)
        wb.save(alt)
        print("原文件正在被占用，已改写到", alt.name)
    return n_em_days

def paper_tables(sol, price):
    slots = specified_slot_indices()
    t1 = {k: float(sol["g"][i]) for k, i in slots.items()}
    t1["全天购电量"] = float(sol["g"].sum())
    t1["全天购电费"] = float(np.dot(price, sol["g"]) + np.dot(5 * price, sol["e"]))
    t1["计划购电费"] = float(np.dot(price, sol["g"]))
    t1["紧急购电费"] = float(np.dot(5 * price, sol["e"]))
    blocks = block_charge_discharge(sol["c"], sol["d"])
    t2 = {
        "blocks": [
            {"period": f"{h:02d}:00-{h+4:02d}:00", "charge": a, "discharge": b}
            for h, (a, b) in zip(range(0, 24, 4), blocks)
        ],
        "s0": sol["s0"],
        "sT": sol["sT"],
    }
    t3 = merge_emergency(sol["e"])
    return t1, t2, t3

def _setup_font():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25


def is_rest_day(d: date) -> bool:
    """特殊日：周五、周六；其余五天（日、一、二、三、四）为对照日。"""
    return d.weekday() in (4, 5)


def fourier_terms(doy: np.ndarray, kmax: int = 3) -> np.ndarray:
    cols = []
    for k in range(1, kmax + 1):
        cols.append(np.sin(2 * np.pi * k * doy / 365.0))
        cols.append(np.cos(2 * np.pi * k * doy / 365.0))
    return np.column_stack(cols)


def ols_r2(y: np.ndarray, X: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def lag_corr_same_slot(arr: np.ndarray, lag: int) -> float:
    vals = []
    for t in range(arr.shape[1]):
        a = arr[:-lag, t]
        b = arr[lag:, t]
        if np.std(a) < 1e-8 or np.std(b) < 1e-8:
            continue
        vals.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.median(vals)) if vals else 0.0


def adjacent_corr(arr: np.ndarray) -> float:
    a = arr[:, :-1].ravel()
    b = arr[:, 1:].ravel()
    return float(np.corrcoef(a, b)[0, 1])


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    order = np.argsort(x)
    x, w = x[order], w[order]
    cdf = np.cumsum(w)
    cdf = cdf / cdf[-1]
    return float(np.interp(q, cdf, x))


def weighted_ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float) -> np.ndarray:
    sw = np.sqrt(np.clip(w, 1e-12, None))
    Xs = X * sw[:, None]
    ys = y * sw
    A = Xs.T @ Xs
    A[1:, 1:] += alpha
    b = Xs.T @ ys
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


def design_row(i: int, t: int, y: np.ndarray, rest: np.ndarray, fou: np.ndarray) -> np.ndarray:
    lag1 = y[i - 1, t] if i >= 1 else float(y[: max(i, 1), t].mean())
    lag7 = y[i - 7, t] if i >= 7 else lag1
    lag14 = y[i - 14, t] if i >= 14 else lag7
    ybar = float(y[i - 1].mean()) if i >= 1 else float(y[: max(i, 1)].mean())
    return np.array(
        [1.0, rest[i], fou[i, 0], fou[i, 1], fou[i, 2], fou[i, 3], lag1, lag7, lag14, ybar],
        dtype=float,
    )


def sample_weights(hist_idx: np.ndarray, target_i: int, rest: np.ndarray, doy: np.ndarray, gamma: float) -> np.ndarray:
    dt = target_i - hist_idx
    d_doy = np.abs(doy[hist_idx] - doy[target_i])
    d_doy = np.minimum(d_doy, 365 - d_doy)
    same = (rest[hist_idx] == rest[target_i]).astype(float)
    type_w = same + (1.0 - same) * gamma
    recency = np.exp(-LAMBDA_WEEK * dt / 7.0)
    season = np.exp(-d_doy / 40.0)
    return recency * season * type_w


def build_features(y, rest, fou, idx, t):
    return np.vstack([design_row(i, t, y, rest, fou) for i in idx])


def predict_day_distribution(
    y: np.ndarray,
    rest: np.ndarray,
    fou: np.ndarray,
    doy: np.ndarray,
    target_i: int,
    gamma: float,
    night_mask: np.ndarray | None = None,
):
    lo = max(14, target_i - H_HIST)
    hist = np.arange(lo, target_i)
    if len(hist) < 12:
        hist = np.arange(1, target_i)
    if len(hist) == 0:
        mu = y[0].copy()
        return mu, np.array([mu]), np.array([1.0])

    w_day = sample_weights(hist, target_i, rest, doy, gamma)
    mu = np.zeros(T)
    resid = np.zeros((len(hist), T))
    xmax = float(np.quantile(y[:target_i].ravel(), 0.995)) * 1.25
    for t in range(T):
        if night_mask is not None and night_mask[t]:
            mu[t] = 0.0
            continue
        X = build_features(y, rest, fou, hist, t)
        xt = design_row(target_i, t, y, rest, fou)
        beta = weighted_ridge(X, y[hist, t], w_day, ALPHA_RIDGE)
        mu[t] = float(xt @ beta)
        resid[:, t] = y[hist, t] - X @ beta
    mu = np.clip(mu, 0.0, xmax)
    if night_mask is not None:
        mu[night_mask] = 0.0
        resid[:, night_mask] = 0.0

    order = np.argsort(w_day)[::-1]
    take = order[: min(POOL_RES, len(order))]
    scen = np.clip(mu + resid[take], 0.0, xmax)
    if night_mask is not None:
        scen[:, night_mask] = 0.0
    ww = w_day[take]
    ww = ww / ww.sum()
    return mu, scen, ww


def cluster_joint_scenarios(load_scen, pv_scen, w_l, w_p, k=K_SCEN):
    n = min(len(load_scen), len(pv_scen))
    load_scen, pv_scen = load_scen[:n], pv_scen[:n]
    w = 0.5 * (w_l[:n] / w_l[:n].sum() + w_p[:n] / w_p[:n].sum())
    # resample according to weights so k-means reflects recency/season
    idx = RNG.choice(n, size=n, replace=True, p=w)
    X = np.hstack([load_scen[idx], pv_scen[idx]])
    kk = min(k, n)
    centers, weights = kmeans(X, kk, RNG)
    return centers[:, :T], np.clip(centers[:, T:], 0, None), weights


def night_slots(pv: np.ndarray) -> np.ndarray:
    return pv.mean(axis=0) < 5.0


def eda(att1, att2) -> dict:
    dates = att2["dates"]
    load, pv = att2["load"], att2["pv"]
    rest = np.array([is_rest_day(d) for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    e_load = load * DT_H
    e_pv = pv * DT_H
    daily_l = e_load.sum(axis=1)
    daily_p = e_pv.sum(axis=1)
    fou = fourier_terms(doy, 3)
    X = np.column_stack([np.ones(len(dates)), rest.astype(float), fou])
    monthly = []
    for m in range(1, 13):
        mask = np.array([d.month == m for d in dates])
        monthly.append(
            {
                "month": m,
                "n": int(mask.sum()),
                "load_kwh": float(daily_l[mask].mean()),
                "pv_kwh": float(daily_p[mask].mean()),
                "net_kwh": float((daily_l - daily_p)[mask].mean()),
            }
        )
    wd, we = ~rest, rest
    stats = {
        "n_work": int(wd.sum()),
        "n_rest": int(we.sum()),
        "load_work": float(daily_l[wd].mean()),
        "load_rest": float(daily_l[we].mean()),
        "load_rest_drop": float(1.0 - daily_l[we].mean() / daily_l[wd].mean()),
        "pv_work": float(daily_p[wd].mean()),
        "pv_rest": float(daily_p[we].mean()),
        "pv_rel_diff": float(abs(daily_p[we].mean() - daily_p[wd].mean()) / daily_p[wd].mean()),
        "load_month_max": max(monthly, key=lambda z: z["load_kwh"]),
        "load_month_min": min(monthly, key=lambda z: z["load_kwh"]),
        "pv_month_max": max(monthly, key=lambda z: z["pv_kwh"]),
        "pv_month_min": min(monthly, key=lambda z: z["pv_kwh"]),
        "monthly": monthly,
        "r2_load": ols_r2(daily_l, X),
        "r2_pv": ols_r2(daily_p, X),
        "load_adj_corr": adjacent_corr(load),
        "pv_adj_corr": adjacent_corr(pv),
        "load_lag1_slot": lag_corr_same_slot(load, 1),
        "load_lag7_slot": lag_corr_same_slot(load, 7),
        "load_lag14_slot": lag_corr_same_slot(load, 14),
        "pv_lag1_slot": lag_corr_same_slot(pv, 1),
        "pv_lag7_slot": lag_corr_same_slot(pv, 7),
        "pv_daily_lag1": float(np.corrcoef(daily_p[:-1], daily_p[1:])[0, 1]),
        "load_daily_lag1": float(np.corrcoef(daily_l[:-1], daily_l[1:])[0, 1]),
        "load_daily_lag7": float(np.corrcoef(daily_l[:-7], daily_l[7:])[0, 1]),
        "price_min": float(att1["price"].min()),
        "price_max": float(att1["price"].max()),
        "price_mean": float(att1["price"].mean()),
        "paper_dow": {str(d): ["一", "二", "三", "四", "五", "六", "日"][d.weekday()] for d in PAPER_DATES},
        "paper_rest": {str(d): is_rest_day(d) for d in PAPER_DATES},
        "profile_work_load": load[wd].mean(axis=0).tolist(),
        "profile_rest_load": load[we].mean(axis=0).tolist(),
        "profile_work_pv": pv[wd].mean(axis=0).tolist(),
        "profile_rest_pv": pv[we].mean(axis=0).tolist(),
        "profile_month_pv": {m: pv[np.array([d.month == m for d in dates])].mean(axis=0).tolist() for m in (3, 6, 9, 12)},
    }
    return stats


def plot_eda(att2, stats):
    _setup_font()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    hours = (np.arange(T) + 1) / 6.0
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(hours, stats["profile_work_load"], color="#1f4e79", lw=2.0, label="其余五天")
    ax.plot(hours, stats["profile_rest_load"], color="#c45911", lw=2.0, label="周五六")
    ax.set_xlabel("时刻 / 小时")
    ax.set_ylabel("平均负载 / 千瓦")
    ax.legend(frameon=False)
    ax.set_xlim(0, 24)
    fig.savefig(FIG_DIR / "fig_p2_weekday_load.pdf")
    fig.savefig(FIG_DIR / "fig_p2_weekday_load.png")
    plt.close(fig)

    months = [z["month"] for z in stats["monthly"]]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(months, [z["load_kwh"] / 1000 for z in stats["monthly"]], "o-", color="#1f4e79", label="负载电量")
    ax.plot(months, [z["pv_kwh"] / 1000 for z in stats["monthly"]], "s-", color="#548235", label="光伏电量")
    ax.set_xlabel("月份")
    ax.set_ylabel("日均电量 / 兆瓦时")
    ax.set_xticks(range(1, 13))
    ax.legend(frameon=False)
    fig.savefig(FIG_DIR / "fig_p2_season.pdf")
    fig.savefig(FIG_DIR / "fig_p2_season.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for m, lab, col in [(3, "3月", "#5b9bd5"), (6, "6月", "#70ad47"), (9, "9月", "#ed7d31"), (12, "12月", "#7030a0")]:
        ax.plot(hours, stats["profile_month_pv"][m], lw=1.8, color=col, label=lab)
    ax.set_xlabel("时刻 / 小时")
    ax.set_ylabel("平均光伏功率 / 千瓦")
    ax.legend(frameon=False, ncol=2)
    ax.set_xlim(0, 24)
    fig.savefig(FIG_DIR / "fig_p2_pv_season.pdf")
    fig.savefig(FIG_DIR / "fig_p2_pv_season.png")
    plt.close(fig)

    labels = ["负载相邻10分钟", "负载同槽1日", "负载同槽7日", "光伏相邻10分钟", "光伏同槽1日", "光伏日电量1日"]
    vals = [
        stats["load_adj_corr"],
        stats["load_lag1_slot"],
        stats["load_lag7_slot"],
        stats["pv_adj_corr"],
        stats["pv_lag1_slot"],
        stats["pv_daily_lag1"],
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    colors = ["#1f4e79"] * 3 + ["#548235"] * 3
    ax.bar(labels, vals, color=colors)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("相关系数")
    ax.tick_params(axis="x", rotation=18)
    fig.savefig(FIG_DIR / "fig_p2_acf.pdf")
    fig.savefig(FIG_DIR / "fig_p2_acf.png")
    plt.close(fig)


def summarize(rec_map, days, price):
    cost = em = gsum = loadsum = 0.0
    n_em_slot = 0
    n_em_day = 0
    for d in days:
        sol = rec_map[d]
        cost += float(np.dot(price, sol["g"]) + np.dot(5.0 * price, sol["e"]))
        em += float(sol["e"].sum())
        gsum += float(sol["g"].sum())
        n_em_slot += int((sol["e"] > 1e-6).sum())
        if sol["e"].sum() > 1e-6:
            n_em_day += 1
    total = gsum + em
    return {
        "cost": cost,
        "emergency_kwh": em,
        "plan_kwh": gsum,
        "total_buy_kwh": total,
        "emergency_rate": (em / total) if total else 0.0,
        "emergency_slot_rate": n_em_slot / (len(days) * T),
        "emergency_days": n_em_day,
    }


def forecast_pair(load, pv, rest, fou, doy, night, i):
    mu_l, sc_l, w_l = predict_day_distribution(load, rest, fou, doy, i, LOAD_TYPE_GAMMA)
    mu_p, sc_p, w_p = predict_day_distribution(pv, rest, fou, doy, i, PV_TYPE_GAMMA, night_mask=night)
    return mu_l, mu_p, sc_l, sc_p, w_l, w_p


def tomorrow_profile(load, pv, rest, fou, doy, night, i, n_days, mu_l, mu_p):
    j = min(i + 1, n_days - 1)
    # lag-1 of tomorrow would need today, which is unknown at 0:00; splice predicted today.
    load2 = load.copy()
    pv2 = pv.copy()
    load2[i] = mu_l
    pv2[i] = mu_p
    mu_l2, _, _ = predict_day_distribution(load2, rest, fou, doy, j, LOAD_TYPE_GAMMA)
    mu_p2, _, _ = predict_day_distribution(pv2, rest, fou, doy, j, PV_TYPE_GAMMA, night_mask=night)
    return mu_l2, mu_p2


def empirical_quantiles(scen, w, qs=(0.1, 0.5, 0.8, 0.9)):
    out = {}
    for q in qs:
        out[str(q)] = [weighted_quantile(scen[:, t], w, q) for t in range(T)]
    return out


def run_year(att1, att2):
    dates = att2["dates"]
    load, pv = att2["load"], att2["pv"]
    price = att1["price"]
    rest = np.array([1.0 if is_rest_day(d) else 0.0 for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    fou = fourier_terms(doy, 2)
    night = night_slots(pv[:31])  # January-based night mask, then update monthly
    n_days = len(dates)
    idx = {d: i for i, d in enumerate(dates)}

    rec = {"RP": {}, "EVP": {}, "NV": {}, "NAIVE": {}, "WS": {}}
    s = {k: E_INIT for k in rec}
    pred_err = {"load_mae": [], "pv_mae": [], "cover90": [], "pinball80": []}
    dist_paper = {}
    n_fail = 0

    for n, d in enumerate(daterange(DATE0, DATE_END)):
        i = idx[d]
        if d.day == 1:
            night = night_slots(pv[:i]) if i >= 14 else night_slots(pv[: max(i, 1)])

        if i < 14:
            mu_l, mu_p = load[:i].mean(axis=0) if i else att1["load"], pv[:i].mean(axis=0) if i else att1["pv"]
            sc_l = load[: max(i, 1)]
            sc_p = pv[: max(i, 1)]
            w_l = w_p = np.ones(len(sc_l)) / len(sc_l)
        else:
            mu_l, mu_p, sc_l, sc_p, w_l, w_p = forecast_pair(load, pv, rest, fou, doy, night, i)

        pred_err["load_mae"].append(float(np.mean(np.abs(mu_l - load[i]))))
        pred_err["pv_mae"].append(float(np.mean(np.abs(mu_p - pv[i]))))
        # 80% pinball on net energy
        net = (load[i] - pv[i]) * DT_H
        q80 = np.array([weighted_quantile(np.maximum(sc_l[:, t] - sc_p[:, t], 0) * DT_H, 0.5 * (w_l + w_p), 0.8) for t in range(T)])
        u = net - q80
        pred_err["pinball80"].append(float(np.mean(u * (0.8 - (u < 0)))))

        lo_q = np.array([weighted_quantile(sc_l[:, t], w_l, 0.05) for t in range(T)])
        hi_q = np.array([weighted_quantile(sc_l[:, t], w_l, 0.95) for t in range(T)])
        pred_err["cover90"].append(float(np.mean((load[i] >= lo_q) & (load[i] <= hi_q))))

        scL, scP, w = cluster_joint_scenarios(sc_l, sc_p, w_l, w_p, K_SCEN)
        mu_l2, mu_p2 = tomorrow_profile(load, pv, rest, fou, doy, night, i, n_days, mu_l, mu_p) if i >= 14 else (att1["load"], att1["pv"])

        try:
            sp = solve_two_stage(price, s["RP"], scL, scP, w, mu_l2, mu_p2, price_tom=price, time_limit=12.0)
            g_rp = sp["g"]
        except Exception as exc:
            n_fail += 1
            print("随机规划失败，改用条件均值", d, exc)
            g_rp = plan_evp(price, mu_l, mu_p, mu_l2, mu_p2, s["RP"], price_tom=price)

        g_evp = plan_evp(price, mu_l, mu_p, mu_l2, mu_p2, s["EVP"], price_tom=price)
        net_sc = np.maximum(sc_l - sc_p, 0.0) * DT_H
        w_net = 0.5 * (w_l[: len(net_sc)] / w_l[: len(net_sc)].sum() + w_p[: len(net_sc)] / w_p[: len(net_sc)].sum())
        g_nv = np.array([weighted_quantile(net_sc[:, t], w_net, 0.8) for t in range(T)])
        lag = i - 7 if i >= 7 else max(i - 1, 0)
        g_naive = plan_evp(price, load[lag], pv[lag], load[lag], pv[lag], s["NAIVE"], price_tom=price)

        rec["RP"][d] = settle_day(price, load[i], pv[i], g_rp, s["RP"])
        rec["EVP"][d] = settle_day(price, load[i], pv[i], g_evp, s["EVP"])
        rec["NV"][d] = settle_day(price, load[i], pv[i], g_nv, s["NV"])
        rec["NAIVE"][d] = settle_day(price, load[i], pv[i], g_naive, s["NAIVE"])
        rec["WS"][d] = solve_with_lookahead(price, load[i], pv[i], price, mu_l2, mu_p2, s_init=s["WS"], allow_emergency=True)
        for k in rec:
            s[k] = rec[k][d]["sT"]

        if d in PAPER_DATES:
            dist_paper[str(d)] = {
                "mu_load": mu_l.tolist(),
                "mu_pv": mu_p.tolist(),
                "actual_load": load[i].tolist(),
                "actual_pv": pv[i].tolist(),
                "q_load": empirical_quantiles(sc_l, w_l),
                "q_pv": empirical_quantiles(sc_p, w_p),
                "is_rest": bool(rest[i]),
            }

        if n % 20 == 0:
            print("日期", d, "正式策略费用", round(rec["RP"][d]["cost"], 1), "负载平均绝对误差", round(pred_err["load_mae"][-1], 1))

    rec["_n_fail"] = n_fail
    rec["_pred_err"] = {k: float(np.mean(v[31:])) for k, v in pred_err.items()}  # Feb-Dec
    rec["_dist_paper"] = dist_paper
    return rec


def plot_paper_forecast(dist_paper, att1):
    _setup_font()
    hours = (np.arange(T) + 1) / 6.0
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    axes = axes.ravel()
    for ax, d in zip(axes, PAPER_DATES):
        info = dist_paper[str(d)]
        q10 = np.array(info["q_load"]["0.1"])
        q90 = np.array(info["q_load"]["0.9"])
        ax.fill_between(hours, q10, q90, color="#9dc3e6", alpha=0.55, label="10%–90%区间")
        ax.plot(hours, info["mu_load"], color="#1f4e79", lw=1.6, label="条件均值")
        ax.plot(hours, info["actual_load"], color="#c00000", lw=1.2, label="实况")
        tag = "周五六" if info["is_rest"] else "其余五天"
        ax.set_title(f"{d}（{tag}）", fontsize=10)
        ax.set_xlim(0, 24)
        ax.set_ylabel("负载 / 千瓦")
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].set_xlabel("时刻 / 小时")
    axes[3].set_xlabel("时刻 / 小时")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_p2_load_interval.pdf")
    fig.savefig(FIG_DIR / "fig_p2_load_interval.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    axes = axes.ravel()
    for ax, d in zip(axes, PAPER_DATES):
        info = dist_paper[str(d)]
        q10 = np.array(info["q_pv"]["0.1"])
        q90 = np.array(info["q_pv"]["0.9"])
        ax.fill_between(hours, q10, q90, color="#c5e0b4", alpha=0.55, label="10%–90%区间")
        ax.plot(hours, info["mu_pv"], color="#548235", lw=1.6, label="条件均值")
        ax.plot(hours, info["actual_pv"], color="#c00000", lw=1.2, label="实况")
        tag = "周五六" if info["is_rest"] else "其余五天"
        ax.set_title(f"{d}（{tag}）", fontsize=10)
        ax.set_xlim(0, 24)
        ax.set_ylabel("光伏 / 千瓦")
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].set_xlabel("时刻 / 小时")
    axes[3].set_xlabel("时刻 / 小时")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_p2_pv_interval.pdf")
    fig.savefig(FIG_DIR / "fig_p2_pv_interval.png")
    plt.close(fig)


def main():
    global RNG
    RNG = np.random.default_rng(2026)
    att1 = load_attachment1()
    att2 = load_attachment2()
    print("已读取", len(att2["dates"]), "天")
    stats = eda(att1, att2)
    plot_eda(att2, stats)
    print(
        "探索性分析 其余五天/周五六天数", stats["n_work"], stats["n_rest"],
        "周五六负载相对差", round(100 * stats["load_rest_drop"], 2), "%",
        "光伏年周期可决系数", round(stats["r2_pv"], 3),
        "负载滞后7日相关", round(stats["load_lag7_slot"], 3),
    )
    recs = run_year(att1, att2)
    days_out = list(daterange(DATE_FEB1, DATE_END))
    rp = recs["RP"]
    n_em = write_result2(
        XLSX_PATH,
        days_out,
        {d: rp[d]["g"] for d in days_out},
        {d: rp[d]["c"] for d in days_out},
        {d: rp[d]["d"] for d in days_out},
        {d: rp[d]["s0"] for d in days_out},
        {d: rp[d]["sT"] for d in days_out},
        {d: rp[d]["e"] for d in days_out},
    )
    price = att1["price"]
    metrics = {name: summarize(recs[name], days_out, price) for name in ("RP", "EVP", "NV", "NAIVE", "WS")}
    c_rp, c_evp, c_nv, c_naive = (metrics[k]["cost"] for k in ("RP", "EVP", "NV", "NAIVE"))
    metrics["RP"]["save_vs_evp"] = (c_evp - c_rp) / c_evp
    metrics["RP"]["save_vs_nv"] = (c_nv - c_rp) / c_nv if c_nv else 0.0
    metrics["RP"]["save_vs_naive"] = (c_naive - c_rp) / c_naive
    metrics["VSS"] = c_evp - c_rp
    metrics["EVPI"] = c_rp - metrics["WS"]["cost"]

    plot_paper_forecast(recs["_dist_paper"], att1)
    _setup_font()
    hours = (np.arange(T) + 1) / 6.0
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    axes = axes.ravel()
    for ax, d in zip(axes, PAPER_DATES):
        sol = rp[d]
        ax.plot(hours, sol["g"] / DT_H, color="#1f4e79", lw=1.4, label="计划购电功率")
        ax.plot(hours, 5 * sol["e"] / DT_H, color="#c00000", lw=1.2, label="5倍紧急购电")
        ax.plot(hours, sol["s"], color="#548235", lw=1.2, label="储电量")
        ax.set_title(str(d), fontsize=10)
        ax.set_xlim(0, 24)
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].set_xlabel("时刻 / 小时")
    axes[3].set_xlabel("时刻 / 小时")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_p2_four_days.pdf")
    fig.savefig(FIG_DIR / "fig_p2_four_days.png")
    plt.close(fig)

    paper = {}
    for d in PAPER_DATES:
        t1, t2, t3 = paper_tables(rp[d], price)
        paper[str(d)] = {"table1": t1, "table2": t2, "table3": t3}

    chk_sol = dict(rp[DATE_FEB1])
    chk_sol["g"] = rp[DATE_FEB1]["g_use"]
    chk = check_solution(price, att2["load"][att2["dates"].index(DATE_FEB1)], att2["pv"][att2["dates"].index(DATE_FEB1)], chk_sol)

    monthly_cost = []
    for m in range(2, 13):
        ds = [d for d in days_out if d.month == m]
        monthly_cost.append({"month": m, **summarize({d: rp[d] for d in ds}, ds, price)})

    compact_paper_daily = {
        d.isoformat(): {
            "g": rp[d]["g"].tolist(),
            "e": rp[d]["e"].tolist(),
            "s0": rp[d]["s0"],
            "sT": rp[d]["sT"],
            "cost": rp[d]["cost"],
            "cost_plan": rp[d]["cost_plan"],
            "cost_em": rp[d]["cost_em"],
        }
        for d in PAPER_DATES
    }
    out = {
        "eda": {k: v for k, v in stats.items() if k.startswith("profile") is False},
        "pred_err_feb_dec": recs["_pred_err"],
        "n_emergency_days": n_em,
        "metrics": metrics,
        "n_fail": recs["_n_fail"],
        "feb1_check": chk,
        "paper": paper,
        "monthly_cost": monthly_cost,
        "paper_daily": compact_paper_daily,
        "s_jan1": rp[DATE0]["s0"],
        "s_jan31_end": rp[date(2025, 1, 31)]["sT"],
        "s_feb1_start": rp[DATE_FEB1]["s0"],
        "xlsx": str(XLSX_PATH),
        "time_align": "node_start",
    }
    # json cannot serialize check arrays easily; convert
    def _to_py(x):
        if isinstance(x, dict):
            return {k: _to_py(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_to_py(v) for v in x]
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.floating, np.integer)):
            return float(x)
        if isinstance(x, (np.bool_, bool)):
            return bool(x)
        return x

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(_to_py(out), ensure_ascii=False, indent=2), encoding="utf-8")
    from export_xlsx import write_problem2_summary

    write_problem2_summary(out)
    print(
        "问题2 正式策略费用", round(c_rp, 2),
        "紧急购电", round(metrics["RP"]["emergency_kwh"], 2), "千瓦时",
        "紧急购电率", round(100 * metrics["RP"]["emergency_rate"], 3), "%",
        "相对条件均值节省", round(100 * metrics["RP"]["save_vs_evp"], 3), "%",
        "相对朴素策略节省", round(100 * metrics["RP"]["save_vs_naive"], 3), "%",
        "求解失败天数", recs["_n_fail"],
        "负载平均绝对误差", round(recs["_pred_err"]["load_mae"], 2),
        "光伏平均绝对误差", round(recs["_pred_err"]["pv_mae"], 2),
    )
    return out


if __name__ == "__main__":
    main()
