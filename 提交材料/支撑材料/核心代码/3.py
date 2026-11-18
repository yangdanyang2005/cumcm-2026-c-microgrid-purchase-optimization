"""问题3：MOS校正 + DMA权重融合历史光伏与附件3预报，再滚动调整合同。"""
from __future__ import annotations

import importlib
import json
from datetime import date

import mpl_backend  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import openpyxl

from lp_microgrid import dispatch_realtime, solve_day, solve_with_lookahead
from lp_stochastic import plan_evp, solve_two_stage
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
    daterange,
    excel_serial,
    interpolate_hourly_forecast,
    load_attachment1,
    load_attachment2,
    load_attachment3,
    serial_to_date,
    block_charge_discharge,
)

_p1 = importlib.import_module("1")
_p2 = importlib.import_module("2")
check_solution = _p1.check_solution
merge_emergency = _p2.merge_emergency
paper_tables = _p2.paper_tables
LOAD_TYPE_GAMMA = _p2.LOAD_TYPE_GAMMA
PV_TYPE_GAMMA = _p2.PV_TYPE_GAMMA
cluster_joint_scenarios = _p2.cluster_joint_scenarios
fourier_terms = _p2.fourier_terms
is_rest_day = _p2.is_rest_day
night_slots = _p2.night_slots
predict_day_distribution = _p2.predict_day_distribution

ISSUE = [0, 6, 12, 18]
RNG = np.random.default_rng(2026)


def pv_forecast_day(forecast: dict, d: date, issue_hour: int) -> np.ndarray:
    fc = forecast[(d, issue_hour)]
    return interpolate_hourly_forecast(fc, issue_hour)

def stitch_remaining_pv(forecast: dict, d: date, issue_hour: int, pv_real: np.ndarray) -> np.ndarray:
    """Past slots: nan then filled by caller; future: latest forecast."""
    hat = pv_forecast_day(forecast, d, issue_hour)
    out = hat.copy()
    # slots with end time <= issue_hour should not be used
    slot_end_h = np.arange(1, T + 1) / 6.0
    out[slot_end_h <= issue_hour] = np.nan
    return out

def write_result3(path, days_out, rec, template="附件5/result3.xlsx"):
    src = attach_path(template)
    wb = openpyxl.load_workbook(src)
    serial_row = {}
    for name in ["计划购电量", "调整购电量"]:
        ws = wb[name]
        serial_row[name] = {}
        for r in range(2, ws.max_row + 1):
            v = ws.cell(r, 1).value
            if v is None:
                continue
            serial_row[name][excel_serial(serial_to_date(v))] = r
        key = "g0" if name == "计划购电量" else "g_adj"
        for d in days_out:
            r = serial_row[name].get(excel_serial(d))
            if r is None:
                continue
            arr = rec[d][key]
            for t in range(T):
                ws.cell(r, t + 2, round(float(arr[t]), 4))

    # reuse problem2 writers for charge / emergency by adapting maps
    write_result2 = importlib.import_module("2").write_result2

    # write a temp result2-like then copy sheets? simpler: duplicate logic
    ws2 = wb["充放电量"]
    ws2.delete_rows(2, ws2.max_row)
    ws2.cell(1, 1, "日期")
    ws2.cell(1, 2, "时间段")
    ws2.cell(1, 3, "充电量")
    ws2.cell(1, 4, "放电量")
    ws2.cell(1, 5, "时刻")
    ws2.cell(1, 6, "储电量")
    from utils import block_charge_discharge

    periods = ["0:00-4:00", "4:00-8:00", "8:00-12:00", "12:00-16:00", "16:00-20:00", "20:00-24:00"]
    r = 2
    for d in days_out:
        blocks = block_charge_discharge(rec[d]["c"], rec[d]["d"])
        for b, (cs, ds) in enumerate(blocks):
            if b == 0:
                ws2.cell(r, 1, excel_serial(d))
            ws2.cell(r, 2, periods[b])
            ws2.cell(r, 3, round(float(cs), 4))
            ws2.cell(r, 4, round(float(ds), 4))
            if b == 0:
                ws2.cell(r, 5, "0:00")
                ws2.cell(r, 6, round(float(rec[d]["s0"]), 4))
            if b == 1:
                ws2.cell(r, 5, "24:00")
                ws2.cell(r, 6, round(float(rec[d]["sT"]), 4))
            r += 1
    ws3 = wb["紧急购电量"]
    ws3.delete_rows(2, ws3.max_row)
    ws3.cell(1, 1, "日期")
    ws3.cell(1, 2, "购电时间段")
    ws3.cell(1, 3, "购电量")
    r = 2
    for d in days_out:
        for k, (lab, qty) in enumerate(merge_emergency(rec[d]["e"])):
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

def _setup_font():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25


def cost_natural(price, g0, gadj, e) -> float:
    over = np.maximum(gadj - g0, 0.0)
    under = np.maximum(g0 - gadj, 0.0)
    return float(
        np.dot(price, np.minimum(g0, gadj))
        + np.dot(0.5 * price, under)
        + np.dot(1.5 * price, over)
        + np.dot(5.0 * price, e)
    )


def interpolate_all(forecast, dates):
    out = np.zeros((len(dates), 4, T))
    for i, d in enumerate(dates):
        for k, h in enumerate(ISSUE):
            try:
                out[i, k] = pv_forecast_day(forecast, d, h)
            except KeyError:
                out[i, k] = 0.0
    return out


def mos_fit_apply(fc_now, fc_hist, y_hist, day_mask):
    if len(fc_hist) < 8:
        out = np.clip(fc_now, 0, None)
        out[~day_mask] = 0.0
        return out, (0.0, 1.0)
    x = fc_hist[:, day_mask].ravel()
    y = y_hist[:, day_mask].ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 30:
        out = np.clip(fc_now, 0, None)
        out[~day_mask] = 0.0
        return out, (0.0, 1.0)
    X = np.column_stack([np.ones(len(x)), x])
    ab, *_ = np.linalg.lstsq(X, y, rcond=None)
    a, b = float(ab[0]), float(ab[1])
    if not np.isfinite(b) or abs(b) < 1e-6:
        a, b = 0.0, 1.0
    out = np.clip(a + b * fc_now, 0, None)
    out[~day_mask] = 0.0
    return out, (a, b)


class DMAWeight:
    def __init__(self, lam=0.88, eta=0.008, w0=0.55):
        self.s_fc = 1.0
        self.s_hist = 1.0
        self.lam = lam
        self.eta = eta
        self.w = w0

    def update(self, mae_fc: float, mae_hist: float):
        self.s_fc = self.lam * self.s_fc + (1.0 - self.lam) * float(mae_fc)
        self.s_hist = self.lam * self.s_hist + (1.0 - self.lam) * float(mae_hist)
        num = np.exp(-self.eta * self.s_fc)
        den = num + np.exp(-self.eta * self.s_hist)
        self.w = float(np.clip(num / den, 0.08, 0.92))
        return self.w


def daytime_mae(a, b, mask) -> float:
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs(a[mask] - b[mask])))


def persist_bias(fc, actual, start, day_mask):
    m = day_mask.copy()
    m[start:] = False
    if m.sum() < 3:
        return fc
    err = float(np.mean(actual[m] - fc[m]))
    out = fc.copy()
    out[start:] = np.clip(out[start:] + 0.7 * err, 0, None)
    out[~day_mask] = 0.0
    return out


def hist_scale(hist, actual, start, day_mask):
    m = day_mask.copy()
    m[start:] = False
    num = float(actual[m].sum())
    den = float(hist[m].sum())
    if den < 1.0 or m.sum() < 3:
        return hist
    scale = 0.5 + 0.5 * np.clip(num / den, 0.4, 1.8)
    out = hist.copy()
    out[start:] = np.clip(out[start:] * scale, 0, None)
    return out


def fuse(fc_cor, hist, w, day_mask):
    out = w * fc_cor + (1.0 - w) * hist
    out = np.clip(out, 0, None)
    out[~day_mask] = 0.0
    return out


def make_pv_scenarios(fc_cor, hist_mu, hist_scen, w):
    resid = hist_scen - hist_mu
    mu = w * fc_cor + (1.0 - w) * hist_mu
    return np.clip(mu + resid, 0, None)


def soc_after_prefix(price, load, pv, g_contract, s_init, start_slot: int) -> float:
    if start_slot <= 0:
        return float(s_init)
    sol = solve_day(
        price,
        load,
        pv,
        s_init=s_init,
        cyclic=False,
        allow_emergency=True,
        start_slot=0,
        g_upper=g_contract,
        charge_g=False,
        terminal_soc_value=0.6,
    )
    return float(sol["s"][start_slot - 1])


def plan_contract(price, load_mu, pv_mu, sc_load, sc_pv, w_sc, s_init, load_tom, pv_tom):
    try:
        sp = solve_two_stage(
            price, s_init, sc_load, sc_pv, w_sc, load_tom, pv_tom, price_tom=price, time_limit=10.0
        )
        return sp["g"]
    except Exception:
        return plan_evp(price, load_mu, pv_mu, load_tom, pv_tom, s_init, price_tom=price)


def adjust_remaining(price, load_mu, pv_hat, g0, s_mid, start_slot):
    return solve_day(
        price,
        load_mu,
        pv_hat,
        s_init=s_mid,
        cyclic=False,
        allow_emergency=False,
        start_slot=start_slot,
        g_fixed=g0,
        end_penalty=(np.ones(T), np.ones(T)),
        charge_g=False,
        terminal_soc_value=float(np.min(price)),
    )


def simulate_year(price, att2, fc_all, preds, typical, rolling_hours, weight_mode="dma", label="自适应"):
    dates = att2["dates"]
    idx = {d: i for i, d in enumerate(dates)}
    load_real, pv_real = att2["load"], att2["pv"]
    dma = DMAWeight()
    s = E_INIT
    rec = {}
    w_path = []
    mos_ab = []
    for n, d in enumerate(daterange(DATE0, DATE_END)):
        i = idx[d]
        pr = preds[i]
        day_mask = pr["day_mask"]
        mu_l, mu_p = pr["mu_l"], pr["mu_p"]
        sc_l, sc_p, w_l, w_p = pr["sc_l"], pr["sc_p"], pr["w_l"], pr["w_p"]
        lo = max(0, i - 45)
        fc0 = fc_all[i, 0]
        fc_cor, ab = mos_fit_apply(fc0, fc_all[lo:i, 0], pv_real[lo:i], day_mask)
        mos_ab.append(ab)

        if weight_mode == "dma":
            w = dma.w
        elif weight_mode == "fc":
            w = 1.0
        elif weight_mode == "hist":
            w = 0.0
        else:
            w = 0.5

        pv0 = fuse(fc_cor, mu_p, w, day_mask)
        sc_pv0 = make_pv_scenarios(fc_cor, mu_p, sc_p, w)
        scL, scP, ww = cluster_joint_scenarios(sc_l, sc_pv0, w_l, w_p, k=6)
        g0 = plan_contract(price, mu_l, pv0, scL, scP, ww, s, typical["load"], typical["pv"])
        g_adj = g0.copy()

        for h in rolling_hours:
            start = int(round(h * 6))
            k = ISSUE.index(h)
            fc_h = fc_all[i, k].copy()
            fc_h = persist_bias(fc_h, pv_real[i], start, day_mask)
            fc_h, _ = mos_fit_apply(fc_h, fc_all[lo:i, k], pv_real[lo:i], day_mask)
            hist_h = hist_scale(mu_p, pv_real[i], start, day_mask)
            if weight_mode == "dma":
                mae_fc = daytime_mae(fc_cor, pv_real[i], day_mask & (np.arange(T) < start))
                mae_hist = daytime_mae(mu_p, pv_real[i], day_mask & (np.arange(T) < start))
                if (day_mask & (np.arange(T) < start)).sum() >= 3:
                    w = dma.update(mae_fc, mae_hist)
            pv_h = fuse(fc_h, hist_h, w, day_mask)
            s_mid = soc_after_prefix(price, load_real[i], pv_real[i], g_adj, s, start)
            try:
                remain = adjust_remaining(price, mu_l, pv_h, g0, s_mid, start)
                g_adj[start:] = remain["g"][start:]
            except Exception:
                pass

        real = dispatch_realtime(price, load_real[i], pv_real[i], g_adj, s)
        mae_fc_day = daytime_mae(fc_cor, pv_real[i], day_mask)
        mae_hist_day = daytime_mae(mu_p, pv_real[i], day_mask)
        if weight_mode == "dma":
            w = dma.update(mae_fc_day, mae_hist_day)
        w_path.append(float(w))
        rec[d] = {
            "g0": g0,
            "g": real["g"],
            "g_adj": g_adj,
            "c": real["c"],
            "d": real["d"],
            "e": real["e"],
            "w": real["w"],
            "s": real["s"],
            "s0": real["s0"],
            "sT": real["sT"],
            "cost": cost_natural(price, g0, g_adj, real["e"]),
            "weight": float(w),
            "mae_fc": mae_fc_day,
            "mae_hist": mae_hist_day,
        }
        s = real["sT"]
        if n % 40 == 0:
            print(label, d, "预报权重", round(float(w), 3), "费用", round(rec[d]["cost"], 1))
    rec["_w_path"] = w_path
    rec["_mos_ab"] = mos_ab
    return rec


def precompute_preds(att2):
    dates = att2["dates"]
    load, pv = att2["load"], att2["pv"]
    rest = np.array([1.0 if is_rest_day(d) else 0.0 for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    fou = fourier_terms(doy, 2)
    night = night_slots(pv[:31])
    out = []
    for i, d in enumerate(dates):
        if d.day == 1 and i >= 14:
            night = night_slots(pv[:i])
        day_mask = ~night
        if i < 14:
            mu_l = load[: max(i, 1)].mean(axis=0)
            mu_p = pv[: max(i, 1)].mean(axis=0)
            sc_l = load[: max(i, 1)]
            sc_p = pv[: max(i, 1)]
            w_l = w_p = np.ones(len(sc_l)) / len(sc_l)
        else:
            mu_l, sc_l, w_l = predict_day_distribution(load, rest, fou, doy, i, LOAD_TYPE_GAMMA)
            mu_p, sc_p, w_p = predict_day_distribution(pv, rest, fou, doy, i, PV_TYPE_GAMMA, night_mask=night)
        out.append(
            {
                "mu_l": mu_l,
                "mu_p": mu_p,
                "sc_l": sc_l,
                "sc_p": sc_p,
                "w_l": w_l,
                "w_p": w_p,
                "day_mask": day_mask,
            }
        )
        if i % 60 == 0:
            print("历史预测", d)
    return out


def summarize(rec, days):
    cost = em = g0 = gadj = 0.0
    n_em_day = 0
    for d in days:
        cost += rec[d]["cost"]
        em += float(rec[d]["e"].sum())
        g0 += float(rec[d]["g0"].sum())
        gadj += float(rec[d]["g_adj"].sum())
        if rec[d]["e"].sum() > 1e-6:
            n_em_day += 1
    return {
        "cost": cost,
        "emergency_kwh": em,
        "plan_kwh": g0,
        "adj_kwh": gadj,
        "emergency_days": n_em_day,
    }


def plot_results(rec_dma, rec_static, metrics, att2):
    _setup_font()
    FIG_DIR = FIGURES_DIR
    days = list(daterange(DATE_FEB1, DATE_END))
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    w = np.array(rec_dma["_w_path"][31:])  # from Feb 1 index 31
    ax.plot(np.arange(len(w)), w, color="#1f4e79", lw=1.2)
    ax.set_xlabel("从 2 月 1 日起的天数")
    ax.set_ylabel("预报权重")
    ax.set_ylim(0, 1)
    fig.savefig(FIG_DIR / "fig_p3_weight.pdf")
    fig.savefig(FIG_DIR / "fig_p3_weight.png")
    plt.close(fig)

    names = ["自适应滚动", "仅0:00自适应", "只信预报滚动", "只信历史滚动"]
    keys = ["dma_roll", "dma_static", "fc_roll", "hist_roll"]
    costs = [metrics[k]["cost"] / 1e4 for k in keys]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.bar(names, costs, color=["#1f4e79", "#5b9bd5", "#ed7d31", "#70ad47"])
    ax.set_ylabel("2–12 月总费用 / 万元")
    ax.tick_params(axis="x", rotation=12)
    fig.savefig(FIG_DIR / "fig_p3_cost.pdf")
    fig.savefig(FIG_DIR / "fig_p3_cost.png")
    plt.close(fig)

    hours = (np.arange(T) + 1) / 6.0
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    for ax, d in zip(axes.ravel(), PAPER_DATES):
        ax.plot(hours, rec_dma[d]["g0"] / DT_H, color="#9dc3e6", lw=1.2, label="0:00计划")
        ax.plot(hours, rec_dma[d]["g_adj"] / DT_H, color="#1f4e79", lw=1.4, label="调整后合同")
        ax.plot(hours, rec_dma[d]["e"] / DT_H, color="#c00000", lw=1.1, label="紧急购电")
        ax.set_title(str(d), fontsize=10)
        ax.set_xlim(0, 24)
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].set_xlabel("时刻 / 小时")
    axes[1, 1].set_xlabel("时刻 / 小时")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_p3_four_days.pdf")
    fig.savefig(FIG_DIR / "fig_p3_four_days.png")
    plt.close("all")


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


def main():
    p2c = importlib.import_module("2")

    p2c.RNG = np.random.default_rng(2026)
    att1 = load_attachment1()
    att2 = load_attachment2()
    att3 = load_attachment3()
    price = att1["price"]
    typical = {"load": att1["load"], "pv": att1["pv"]}
    print("正在插值光伏预报")
    fc_all = interpolate_all(att3["forecast"], att2["dates"])
    print("正在生成历史预测")
    preds = precompute_preds(att2)

    rec_dma = simulate_year(price, att2, fc_all, preds, typical, [6, 12, 18], "dma", "自适应滚动")
    rec_static = simulate_year(price, att2, fc_all, preds, typical, [], "dma", "仅零点自适应")
    rec_fc = simulate_year(price, att2, fc_all, preds, typical, [6, 12, 18], "fc", "只信预报滚动")
    rec_hist = simulate_year(price, att2, fc_all, preds, typical, [6, 12, 18], "hist", "只信历史滚动")

    days_out = list(daterange(DATE_FEB1, DATE_END))
    write_result3(RESULTS_DIR / "result3.xlsx", days_out, rec_dma)
    metrics = {
        "dma_roll": summarize(rec_dma, days_out),
        "dma_static": summarize(rec_static, days_out),
        "fc_roll": summarize(rec_fc, days_out),
        "hist_roll": summarize(rec_hist, days_out),
    }
    plot_results(rec_dma, rec_static, metrics, att2)

    paper = {}
    for d in PAPER_DATES:
        t1, t2, t3 = paper_tables(
            {
                "g": rec_dma[d]["g_adj"],
                "c": rec_dma[d]["c"],
                "d": rec_dma[d]["d"],
                "e": rec_dma[d]["e"],
                "s0": rec_dma[d]["s0"],
                "sT": rec_dma[d]["sT"],
            },
            price,
        )
        t1["全天购电费"] = rec_dma[d]["cost"]
        t1["计划购电量"] = float(rec_dma[d]["g0"].sum())
        t1["紧急购电费"] = float(np.dot(5 * price, rec_dma[d]["e"]))
        paper[str(d)] = {"table1": t1, "table2": t2, "table3": t3, "weight": rec_dma[d]["weight"]}
    compact_paper_daily = {
        d.isoformat(): {
            "g": rec_dma[d]["g_adj"].tolist(),
            "e": rec_dma[d]["e"].tolist(),
            "s0": rec_dma[d]["s0"],
            "sT": rec_dma[d]["sT"],
            "cost": rec_dma[d]["cost"],
            "weight": rec_dma[d]["weight"],
        }
        for d in PAPER_DATES
    }

    chk_sol = {
        "g": rec_dma[DATE_FEB1]["g"],
        "c": rec_dma[DATE_FEB1]["c"],
        "d": rec_dma[DATE_FEB1]["d"],
        "w": rec_dma[DATE_FEB1]["w"],
        "e": rec_dma[DATE_FEB1]["e"],
        "s": rec_dma[DATE_FEB1]["s"],
        "s0": rec_dma[DATE_FEB1]["s0"],
        "sT": rec_dma[DATE_FEB1]["sT"],
    }
    i_feb = att2["dates"].index(DATE_FEB1)
    chk = check_solution(price, att2["load"][i_feb], att2["pv"][i_feb], chk_sol)

    mae_fc = float(np.mean([rec_dma[d]["mae_fc"] for d in days_out]))
    mae_hist = float(np.mean([rec_dma[d]["mae_hist"] for d in days_out]))
    w_mean = float(np.mean(rec_dma["_w_path"][31:]))

    out = {
        "metrics": metrics,
        "need_adjust": metrics["dma_roll"]["cost"] + 1e-6 < metrics["dma_static"]["cost"],
        "save_vs_static": metrics["dma_static"]["cost"] - metrics["dma_roll"]["cost"],
        "save_vs_fc": metrics["fc_roll"]["cost"] - metrics["dma_roll"]["cost"],
        "save_vs_hist": metrics["hist_roll"]["cost"] - metrics["dma_roll"]["cost"],
        "paper": paper,
        "paper_daily": compact_paper_daily,
        "time_align": "node_start",
        "feb1_check": chk,
        "mae_fc": mae_fc,
        "mae_hist": mae_hist,
        "w_mean_feb_dec": w_mean,
        "s_jan1": rec_dma[DATE0]["s0"],
        "s_feb1": rec_dma[DATE_FEB1]["s0"],
        "w_path": rec_dma["_w_path"],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "problem3_adaptive.json").write_text(
        json.dumps(_to_py(out), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    from export_xlsx import write_problem3_summary

    write_problem3_summary(out)
    print("自适应滚动费用", round(metrics["dma_roll"]["cost"], 2), "仅零点自适应费用", round(metrics["dma_static"]["cost"], 2))
    print("只信预报滚动费用", round(metrics["fc_roll"]["cost"], 2), "只信历史滚动费用", round(metrics["hist_roll"]["cost"], 2))
    print("需要引入其他时刻预报", "是" if out["need_adjust"] else "否", "平均预报权重", round(w_mean, 3))
    return out


if __name__ == "__main__":
    main()
