"""第四问正式回测：0:00 不见当天电价；场景为负载-光伏-电价三元组；结算用附件4实况。"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date

import mpl_backend  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog
from scipy import sparse

import importlib

from lp_microgrid import dispatch_realtime, solve_day, solve_with_lookahead
from lp_stochastic import kmeans, plan_evp, settle_day

_p2 = importlib.import_module("2")
_p3 = importlib.import_module("3")
paper_tables = _p2.paper_tables
write_result2 = _p2.write_result2
ALPHA_RIDGE = _p2.ALPHA_RIDGE
H_HIST = _p2.H_HIST
LOAD_TYPE_GAMMA = _p2.LOAD_TYPE_GAMMA
POOL_RES = _p2.POOL_RES
PV_TYPE_GAMMA = _p2.PV_TYPE_GAMMA
build_features = _p2.build_features
design_row = _p2.design_row
fourier_terms = _p2.fourier_terms
is_rest_day = _p2.is_rest_day
night_slots = _p2.night_slots
sample_weights = _p2.sample_weights
weighted_ridge = _p2.weighted_ridge
write_result3 = _p3.write_result3
DMAWeight = _p3.DMAWeight
cost_natural = _p3.cost_natural
daytime_mae = _p3.daytime_mae
fuse = _p3.fuse
hist_scale = _p3.hist_scale
interpolate_all = _p3.interpolate_all
mos_fit_apply = _p3.mos_fit_apply
persist_bias = _p3.persist_bias
soc_after_prefix = _p3.soc_after_prefix
from utils import (
    C_MAX,
    DATE0,
    DATE_END,
    DATE_FEB1,
    DT_H,
    E_INIT,
    E_MAX,
    E_MIN,
    ETA,
    FIGURES_DIR,
    PAPER_DATES,
    RESULTS_DIR,
    T,
    daterange,
    load_attachment1,
    load_attachment2,
    load_attachment3,
    load_attachment4,
)

FIG_DIR = FIGURES_DIR
LABEL42 = {
    "NAIVE": "周滞后",
    "EVP": "条件均值",
    "RP": "随机规划",
    "WS": "事后最优",
    "PI": "已知电价",
}
COLOR42 = {
    "NAIVE": "#70ad47",
    "EVP": "#5b9bd5",
    "RP": "#1f4e79",
    "WS": "#ed7d31",
    "PI": "#7030a0",
}
LABEL43 = {
    "A": "仅0:00自适应",
    "B": "滚动不用新预报",
    "C": "自适应滚动",
    "D": "只信预报滚动",
    "E": "只信历史滚动",
    "F": "加密预报",
}
COLOR43 = {
    "A": "#5b9bd5",
    "B": "#ed7d31",
    "C": "#1f4e79",
    "D": "#7030a0",
    "E": "#70ad47",
    "F": "#c45911",
}

ISSUE = [0, 6, 12, 18]
EXTRA = [3, 9, 15, 21]
K_SCEN = 6
TIME_LIMIT = 8.0
PI_MIN = 0.005
PRICE_UPD_LAM = 0.70
RNG = np.random.default_rng(2026)


def _to_py(x):
    if isinstance(x, dict):
        return {str(k) if isinstance(k, date) else k: _to_py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_py(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    if isinstance(x, date):
        return str(x)
    return x


def dump(obj, name):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(_to_py(obj), ensure_ascii=False, indent=2), encoding="utf-8")
    print("已写入", path.name)


def predict_curve(y, rest, fou, doy, target_i, gamma, night_mask=None, ymin=0.0):
    lo = max(14, target_i - H_HIST)
    hist = np.arange(lo, target_i)
    if len(hist) < 12:
        hist = np.arange(max(1, target_i - max(target_i, 1)), target_i)
    if len(hist) == 0:
        mu = np.clip(y[0].copy(), ymin, None)
        return mu, np.array([mu]), np.array([1.0]), hist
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
    mu = np.clip(mu, ymin, xmax)
    if night_mask is not None:
        mu[night_mask] = 0.0
        resid[:, night_mask] = 0.0
    order = np.argsort(w_day)[::-1]
    take = order[: min(POOL_RES, len(order))]
    scen = np.clip(mu + resid[take], ymin, xmax)
    if night_mask is not None:
        scen[:, night_mask] = 0.0
    ww = w_day[take]
    ww = ww / ww.sum()
    return mu, scen, ww, hist[take]


def cluster_triple(sc_l, sc_p, sc_pi, w, k=K_SCEN):
    n = min(len(sc_l), len(sc_p), len(sc_pi), len(w))
    sc_l, sc_p, sc_pi, w = sc_l[:n], sc_p[:n], sc_pi[:n], np.asarray(w[:n], float)
    w = w / w.sum()
    idx = RNG.choice(n, size=n, replace=True, p=w)
    X = np.hstack([sc_l[idx], sc_p[idx], sc_pi[idx]])
    kk = min(k, n)
    centers, weights = kmeans(X, kk, RNG)
    return (
        np.clip(centers[:, :T], 0, None),
        np.clip(centers[:, T : 2 * T], 0, None),
        np.clip(centers[:, 2 * T :], PI_MIN, None),
        weights,
    )


def solve_two_stage_varprice(sc_load, sc_pv, sc_price, weights, s_init, load_tom, pv_tom, price_tom, time_limit=TIME_LIMIT):
    weights = np.asarray(weights, float)
    weights = weights / weights.sum()
    K = len(weights)
    n_per = 11 * T
    n_var = T + K * n_per

    def ig(t):
        return t

    def blk(k):
        return T + k * n_per

    def igu(k, t):
        return blk(k) + t

    def ic(k, t):
        return blk(k) + T + t

    def idp(k, t):
        return blk(k) + 2 * T + t

    def iw(k, t):
        return blk(k) + 3 * T + t

    def ie(k, t):
        return blk(k) + 4 * T + t

    def iss(k, t):
        return blk(k) + 5 * T + t

    def ig2(k, t):
        return blk(k) + 6 * T + t

    def ic2(k, t):
        return blk(k) + 7 * T + t

    def id2(k, t):
        return blk(k) + 8 * T + t

    def iw2(k, t):
        return blk(k) + 9 * T + t

    def is2(k, t):
        return blk(k) + 10 * T + t

    cobj = np.zeros(n_var)
    for k in range(K):
        pk = float(weights[k])
        for t in range(T):
            cobj[ig(t)] += pk * sc_price[k, t]
            cobj[ie(k, t)] = pk * 5.0 * sc_price[k, t]
            cobj[ig2(k, t)] = pk * price_tom[t]
    bounds = [(0.0, None)] * T
    e_load = sc_load * DT_H
    e_pv = np.clip(sc_pv, 0, None) * DT_H
    e_load2 = np.asarray(load_tom, float) * DT_H
    e_pv2 = np.clip(np.asarray(pv_tom, float), 0, None) * DT_H
    for k in range(K):
        bounds += [(0.0, None)] * T
        bounds += [(0.0, C_MAX)] * T
        bounds += [(0.0, C_MAX)] * T
        bounds += [(0.0, float(e_pv[k, t])) for t in range(T)]
        bounds += [(0.0, None)] * T
        bounds += [(E_MIN, E_MAX)] * T
        bounds += [(0.0, None)] * T
        bounds += [(0.0, C_MAX)] * T
        bounds += [(0.0, C_MAX)] * T
        bounds += [(0.0, float(e_pv2[t])) for t in range(T)]
        bounds += [(E_MIN, E_MAX)] * T
    rows, cols, data, b_eq = [], [], [], []
    ru, cu, du, b_ub = [], [], [], []

    def put(r, c, v):
        rows.append(r)
        cols.append(c)
        data.append(v)

    r = iu = 0
    inv_eta = 1.0 / ETA
    for k in range(K):
        for t in range(T):
            put(r, igu(k, t), 1.0)
            put(r, ie(k, t), 1.0)
            put(r, iw(k, t), 1.0)
            put(r, idp(k, t), 1.0)
            put(r, ic(k, t), -1.0)
            b_eq.append(float(e_load[k, t]))
            r += 1
            put(r, iss(k, t), 1.0)
            put(r, ic(k, t), -ETA)
            put(r, idp(k, t), inv_eta)
            if t == 0:
                b_eq.append(float(s_init))
            else:
                put(r, iss(k, t - 1), -1.0)
                b_eq.append(0.0)
            r += 1
            ru.append(iu)
            cu.append(igu(k, t))
            du.append(1.0)
            ru.append(iu)
            cu.append(ig(t))
            du.append(-1.0)
            b_ub.append(0.0)
            iu += 1
        for t in range(T):
            put(r, ig2(k, t), 1.0)
            put(r, iw2(k, t), 1.0)
            put(r, id2(k, t), 1.0)
            put(r, ic2(k, t), -1.0)
            b_eq.append(float(e_load2[t]))
            r += 1
            put(r, is2(k, t), 1.0)
            put(r, ic2(k, t), -ETA)
            put(r, id2(k, t), inv_eta)
            if t == 0:
                put(r, iss(k, T - 1), -1.0)
                b_eq.append(0.0)
            else:
                put(r, is2(k, t - 1), -1.0)
                b_eq.append(0.0)
            r += 1
    res = linprog(
        cobj,
        A_ub=sparse.coo_matrix((du, (ru, cu)), shape=(iu, n_var)).tocsr(),
        b_ub=np.asarray(b_ub, float),
        A_eq=sparse.coo_matrix((data, (rows, cols)), shape=(r, n_var)).tocsr(),
        b_eq=np.asarray(b_eq, float),
        bounds=bounds,
        method="highs",
        options={"time_limit": time_limit},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return np.maximum(np.asarray(res.x[:T], float), 0.0)


def plan_rp(sc_l, sc_p, sc_pi, w, s_init, load_tom, pv_tom, price_tom, mu_l, mu_p, mu_pi):
    try:
        return solve_two_stage_varprice(sc_l, sc_p, sc_pi, w, s_init, load_tom, pv_tom, price_tom)
    except Exception as exc:
        print("随机规划回退到条件均值", exc)
        return plan_evp(mu_pi, mu_l, mu_p, load_tom, pv_tom, s_init, price_tom=price_tom)


def update_price(hat0, real, start, lam=PRICE_UPD_LAM):
    out = hat0.copy()
    if start <= 0:
        return out
    pred = float(hat0[:start].mean())
    act = float(real[:start].mean())
    if pred < 1e-6:
        ratio = 1.0
    else:
        ratio = float(np.clip(act / pred, 0.6, 1.6))
    scale = lam * ratio + (1.0 - lam)
    out[start:] = np.clip(hat0[start:] * scale, PI_MIN, None)
    out[:start] = real[:start]
    return out


def scale_load(hat, real, start):
    if start < 3:
        return hat
    den = float(hat[:start].sum())
    if den < 1e-6:
        return hat
    scale = 0.3 + 0.7 * np.clip(float(real[:start].sum()) / den, 0.6, 1.6)
    out = hat.copy()
    out[start:] = np.clip(hat[start:] * scale, 0, None)
    return out


def interp_fc(fc_all, i, hour, day_mask):
    lefts = [h for h in ISSUE if h < hour]
    rights = [h for h in ISSUE if h > hour]
    if lefts and rights:
        left, right = max(lefts), min(rights)
        a = fc_all[i, ISSUE.index(left)]
        b = fc_all[i, ISSUE.index(right)]
        w = (hour - left) / (right - left)
        out = (1.0 - w) * a + w * b
    elif lefts:
        out = fc_all[i, ISSUE.index(max(lefts))].copy()
    else:
        out = fc_all[i, ISSUE.index(min(rights))].copy()
    out = np.clip(out, 0, None)
    out[~day_mask] = 0.0
    return out


def metrics_map(rec, days, prices, dates, use_adj=False):
    idx = {d: i for i, d in enumerate(dates)}
    cost = em = gsum = 0.0
    n_em = 0
    for d in days:
        sol = rec[d]
        pi = prices[idx[d]]
        g = sol["g_adj"] if use_adj else sol["g"]
        e = sol["e"]
        if use_adj:
            cost += sol["cost"]
        else:
            cost += float(np.dot(pi, g) + np.dot(5.0 * pi, e))
        em += float(e.sum())
        gsum += float(g.sum())
        if e.sum() > 1e-6:
            n_em += 1
    tot = gsum + em
    return {
        "cost": cost,
        "emergency_kwh": em,
        "plan_kwh": gsum,
        "total_buy_kwh": tot,
        "emergency_rate": (em / tot) if tot else 0.0,
        "emergency_days": n_em,
    }


def forecast_backtest(att2, att4):
    dates = att2["dates"]
    load, pv, prices = att2["load"], att2["pv"], att4["price"]
    rest = np.array([1.0 if is_rest_day(d) else 0.0 for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    fou = fourier_terms(doy, 2)
    night = night_slots(pv[:31])
    idx = {d: i for i, d in enumerate(dates)}
    days = list(daterange(DATE_FEB1, DATE_END))
    err = []
    err_w, err_r = [], []
    pred_daily, real_daily = [], []
    paper = {}
    naive7 = []
    for d in days:
        i = idx[d]
        mu, *_ = predict_curve(prices, rest, fou, doy, i, LOAD_TYPE_GAMMA, ymin=PI_MIN)
        real = prices[i]
        ae = np.abs(mu - real)
        err.append(ae)
        pred_daily.append(float(mu.mean()))
        real_daily.append(float(real.mean()))
        if d in PAPER_DATES:
            paper[d] = {"mu": mu.copy(), "real": real.copy(), "rest": bool(rest[i])}
        (err_r if rest[i] else err_w).append(ae)
        if i >= 7:
            naive7.append(np.abs(prices[i - 7] - real))
    err = np.asarray(err)
    real_all = np.vstack([prices[idx[d]] for d in days])
    rel = float(err.sum() / np.abs(real_all).sum())
    rel7 = float(np.asarray(naive7).sum() / np.abs(real_all).sum()) if naive7 else None
    return {
        "mae": float(err.mean()),
        "rel": rel,
        "mae_work": float(np.mean(err_w)),
        "mae_rest": float(np.mean(err_r)),
        "rel_weekago": rel7,
        "daily_corr": float(np.corrcoef(pred_daily, real_daily)[0, 1]),
        "att4_min": float(prices.min()),
        "att4_max": float(prices.max()),
        "att4_mean": float(prices.mean()),
        "work_mean": float(prices[~rest.astype(bool)].mean()) if False else float(prices[rest == 0].mean()),
        "rest_mean": float(prices[rest == 1].mean()),
        "daily_lag1": float(np.corrcoef(prices.mean(1)[:-1], prices.mean(1)[1:])[0, 1]),
        "daily_lag7": float(np.corrcoef(prices.mean(1)[:-7], prices.mean(1)[7:])[0, 1]),
        "corr_load_daily": float(np.corrcoef(prices.mean(1), load.mean(1))[0, 1]),
        "corr_pv_daily": float(np.corrcoef(prices.mean(1), pv.mean(1))[0, 1]),
        "corr_load_point": float(np.corrcoef(prices.ravel(), load.ravel())[0, 1]),
        "spread_mean": float((prices.max(1) - prices.min(1)).mean()),
        "att1_mean": None,
        "plot_pack": {
            "paper": paper,
            "pred_daily": np.asarray(pred_daily, float),
            "real_daily": np.asarray(real_daily, float),
            "rest": rest,
            "prices": prices,
        },
    }


def next_day_pred(series, rest, fou, doy, i, gamma, night=None, ymin=0.0):
    mu_today, *_ = predict_curve(series, rest, fou, doy, i, gamma, night, ymin)
    if i + 1 >= len(series):
        return mu_today
    tmp = series.copy()
    tmp[i] = mu_today
    mu_tom, *_ = predict_curve(tmp, rest, fou, doy, i + 1, gamma, night, ymin)
    return mu_tom


def run_p42(att1, att2, att4, only=None):
    dates = att2["dates"]
    load, pv, prices = att2["load"], att2["pv"], att4["price"]
    rest = np.array([1.0 if is_rest_day(d) else 0.0 for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    fou = fourier_terms(doy, 2)
    night = night_slots(pv[:31])
    typical = {"load": att1["load"], "pv": att1["pv"]}
    names = tuple(only) if only else ("NAIVE", "EVP", "RP", "WS", "PI")
    rec = {k: {} for k in names}
    s = {k: E_INIT for k in rec}
    n_fail = 0
    for n, d in enumerate(daterange(DATE0, DATE_END)):
        i = n
        mu_l, sc_l, w_l, _ = predict_curve(load, rest, fou, doy, i, LOAD_TYPE_GAMMA)
        mu_p, sc_p, w_p, _ = predict_curve(pv, rest, fou, doy, i, PV_TYPE_GAMMA, night)
        mu_pi, sc_pi, w_pi, _ = predict_curve(prices, rest, fou, doy, i, LOAD_TYPE_GAMMA, ymin=PI_MIN)
        w = 0.5 * (w_l / w_l.sum() + w_pi / w_pi.sum())
        scL, scP, scPi, ww = cluster_triple(sc_l, sc_p, sc_pi, w)
        l_tom = next_day_pred(load, rest, fou, doy, i, LOAD_TYPE_GAMMA)
        p_tom = next_day_pred(pv, rest, fou, doy, i, PV_TYPE_GAMMA, night)
        pi_tom = next_day_pred(prices, rest, fou, doy, i, LOAD_TYPE_GAMMA, ymin=PI_MIN)
        pi_real = prices[i]
        if "RP" in rec:
            g_rp = plan_rp(scL, scP, scPi, ww, s["RP"], l_tom, p_tom, pi_tom, mu_l, mu_p, mu_pi)
            rec["RP"][d] = settle_day(pi_real, load[i], pv[i], g_rp, s["RP"])
        if "EVP" in rec:
            g_evp = plan_evp(mu_pi, mu_l, mu_p, l_tom, p_tom, s["EVP"], price_tom=pi_tom)
            rec["EVP"][d] = settle_day(pi_real, load[i], pv[i], g_evp, s["EVP"])
        if "NAIVE" in rec:
            g_naive = plan_evp(
                prices[i - 7] if i >= 7 else mu_pi,
                load[i - 7] if i >= 7 else mu_l,
                pv[i - 7] if i >= 7 else mu_p,
                typical["load"],
                typical["pv"],
                s["NAIVE"],
                price_tom=pi_tom,
            )
            rec["NAIVE"][d] = settle_day(pi_real, load[i], pv[i], g_naive, s["NAIVE"])
        if "PI" in rec:
            sc_pi_real = np.repeat(pi_real[None, :], len(scL), axis=0)
            g_pi = plan_rp(scL, scP, sc_pi_real, ww, s["PI"], l_tom, p_tom, pi_tom, mu_l, mu_p, pi_real)
            rec["PI"][d] = settle_day(pi_real, load[i], pv[i], g_pi, s["PI"])
        if "WS" in rec:
            rec["WS"][d] = solve_with_lookahead(
                pi_real, load[i], pv[i], pi_tom, l_tom, p_tom, s_init=s["WS"], allow_emergency=True
            )
        for k in rec:
            s[k] = rec[k][d]["sT"]
        if n % 20 == 0 and "RP" in rec:
            print("问题4-2", d, "随机规划费用", round(rec["RP"][d]["cost"], 1), flush=True)
    rec["_n_fail"] = n_fail
    return rec


def run_one_p43(att1, att2, att4, fc_all, hours, weight_mode, use_new_fc, extra_hours=None):
    dates = att2["dates"]
    load, pv, prices = att2["load"], att2["pv"], att4["price"]
    rest = np.array([1.0 if is_rest_day(d) else 0.0 for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    fou = fourier_terms(doy, 2)
    night = night_slots(pv[:31])
    typical = {"load": att1["load"], "pv": att1["pv"]}
    dma = DMAWeight()
    s = E_INIT
    rec = {}
    extra_hours = extra_hours or []
    for n, d in enumerate(daterange(DATE0, DATE_END)):
        i = n
        day_mask = ~night
        mu_l, sc_l, w_l, _ = predict_curve(load, rest, fou, doy, i, LOAD_TYPE_GAMMA)
        mu_p, sc_p, w_p, _ = predict_curve(pv, rest, fou, doy, i, PV_TYPE_GAMMA, night)
        mu_pi, sc_pi, w_pi, _ = predict_curve(prices, rest, fou, doy, i, LOAD_TYPE_GAMMA, ymin=PI_MIN)
        l_tom = next_day_pred(load, rest, fou, doy, i, LOAD_TYPE_GAMMA)
        p_tom = next_day_pred(pv, rest, fou, doy, i, PV_TYPE_GAMMA, night)
        pi_tom = next_day_pred(prices, rest, fou, doy, i, LOAD_TYPE_GAMMA, ymin=PI_MIN)
        lo = max(0, i - 45)
        fc0 = fc_all[i, 0]
        fc_cor, _ = mos_fit_apply(fc0, fc_all[lo:i, 0], pv[lo:i], day_mask)
        if weight_mode == "dma":
            w = dma.w
        elif weight_mode == "fc":
            w = 1.0
        else:
            w = 0.0
        pv0 = fuse(fc_cor, mu_p, w, day_mask)
        resid = sc_p - mu_p
        sc_pv0 = np.clip(pv0 + resid[: len(sc_p)], 0, None)
        ww = 0.5 * (w_l / w_l.sum() + w_pi / w_pi.sum())
        scL, scP, scPi, psc = cluster_triple(sc_l, sc_pv0, sc_pi, ww)
        g0 = plan_rp(scL, scP, scPi, psc, s, l_tom, p_tom, pi_tom, mu_l, pv0, mu_pi)
        g_adj = g0.copy()
        hat_pi = mu_pi.copy()
        all_hours = list(hours) + list(extra_hours)
        for h in all_hours:
            start = int(round(h * 6))
            hat_pi = update_price(mu_pi, prices[i], start)
            mu_l_h = scale_load(mu_l, load[i], start)
            if h in ISSUE:
                k = ISSUE.index(h)
                fc_h = fc_all[i, k].copy()
            else:
                fc_h = interp_fc(fc_all, i, h, day_mask)
            fc_h = persist_bias(fc_h, pv[i], start, day_mask)
            if h in ISSUE:
                fc_h, _ = mos_fit_apply(fc_h, fc_all[lo:i, ISSUE.index(h)], pv[lo:i], day_mask)
            hist_h = hist_scale(mu_p, pv[i], start, day_mask)
            if weight_mode == "dma" and (day_mask & (np.arange(T) < start)).sum() >= 3:
                w = dma.update(
                    daytime_mae(fc_cor, pv[i], day_mask & (np.arange(T) < start)),
                    daytime_mae(mu_p, pv[i], day_mask & (np.arange(T) < start)),
                )
            if use_new_fc:
                pv_h = fuse(fc_h, hist_h, w, day_mask)
            else:
                pv_h = hist_h
            s_mid = soc_after_prefix(prices[i], load[i], pv[i], g_adj, s, start)
            try:
                remain = solve_day(
                    hat_pi,
                    mu_l_h,
                    pv_h,
                    s_init=s_mid,
                    cyclic=False,
                    allow_emergency=False,
                    start_slot=start,
                    g_fixed=g0,
                    end_penalty=(np.ones(T), np.ones(T)),
                    charge_g=False,
                    terminal_soc_value=float(np.min(pi_tom)),
                )
                g_adj[start:] = remain["g"][start:]
            except Exception:
                pass
        real = dispatch_realtime(prices[i], load[i], pv[i], g_adj, s)
        if weight_mode == "dma":
            w = dma.update(daytime_mae(fc_cor, pv[i], day_mask), daytime_mae(mu_p, pv[i], day_mask))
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
            "cost": cost_natural(prices[i], g0, g_adj, real["e"]),
            "weight": float(w),
        }
        s = real["sT"]
        if n % 20 == 0:
            print("问题4-3", weight_mode, "用新预报" if use_new_fc else "不用新预报", hours, d, round(rec[d]["cost"], 1), flush=True)
    return rec


def paper_pack(rec, prices, dates, use_adj=False):
    idx = {d: i for i, d in enumerate(dates)}
    out = {}
    for d in PAPER_DATES:
        sol = rec[d]
        pi = prices[idx[d]]
        packed = {
            "g": sol["g_adj"] if use_adj else sol["g"],
            "c": sol["c"],
            "d": sol["d"],
            "e": sol["e"],
            "s0": sol["s0"],
            "sT": sol["sT"],
        }
        t1, t2, t3 = paper_tables(packed, pi)
        if use_adj:
            t1["全天购电费"] = sol["cost"]
            t1["全天购电量"] = float(sol["g_adj"].sum())
            t1["weight"] = sol.get("weight")
        out[str(d)] = {"table1": t1, "table2": t2, "table3": t3}
    return out


def _setup_font():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25


def _price_forecast_pack(att2, att4):
    dates = att2["dates"]
    prices = att4["price"]
    rest = np.array([1.0 if is_rest_day(d) else 0.0 for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    fou = fourier_terms(doy, 2)
    idx = {d: i for i, d in enumerate(dates)}
    paper = {}
    pred_daily, real_daily = [], []
    for d in daterange(DATE_FEB1, DATE_END):
        i = idx[d]
        mu, *_ = predict_curve(prices, rest, fou, doy, i, LOAD_TYPE_GAMMA, ymin=PI_MIN)
        if d in PAPER_DATES:
            paper[d] = {"mu": mu, "real": prices[i], "rest": bool(rest[i])}
        pred_daily.append(float(mu.mean()))
        real_daily.append(float(prices[i].mean()))
    return {
        "paper": paper,
        "pred_daily": np.asarray(pred_daily, float),
        "real_daily": np.asarray(real_daily, float),
        "rest": rest,
        "prices": prices,
    }


def plot_p4_forecast(att2, att4, pack=None):
    _setup_font()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if pack is None:
        pack = _price_forecast_pack(att2, att4)
    hours = (np.arange(T) + 1) / 6.0
    prices, rest = pack["prices"], pack["rest"]

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot(hours, prices[rest == 0].mean(0), color="#1f4e79", lw=2.0, label="其余五天")
    ax.plot(hours, prices[rest == 1].mean(0), color="#c45911", lw=2.0, label="周五六")
    ax.set_xlabel("时刻 / 小时")
    ax.set_ylabel("平均电价 / 元/千瓦时")
    ax.set_xlim(0, 24)
    ax.legend(frameon=False)
    fig.savefig(FIG_DIR / "fig_p4_price_profile.pdf")
    fig.savefig(FIG_DIR / "fig_p4_price_profile.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    for ax, d in zip(axes.ravel(), PAPER_DATES):
        info = pack["paper"][d]
        ax.plot(hours, info["mu"], color="#1f4e79", lw=1.6, label="条件均值")
        ax.plot(hours, info["real"], color="#c00000", lw=1.2, label="附件4实况")
        tag = "周五六" if info["rest"] else "其余五天"
        ax.set_title(f"{d}（{tag}）", fontsize=10)
        ax.set_xlim(0, 24)
        ax.set_ylabel("电价 / 元/千瓦时")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].set_xlabel("时刻 / 小时")
    axes[1, 1].set_xlabel("时刻 / 小时")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_p4_price_forecast.pdf")
    fig.savefig(FIG_DIR / "fig_p4_price_forecast.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.plot(pack["real_daily"], color="#c00000", lw=1.0, label="实况日均价")
    ax.plot(pack["pred_daily"], color="#1f4e79", lw=1.0, label="预测日均价")
    ax.set_xlabel("从 2 月 1 日起的天数")
    ax.set_ylabel("日均电价 / 元/千瓦时")
    ax.legend(frameon=False)
    fig.savefig(FIG_DIR / "fig_p4_price_daily.pdf")
    fig.savefig(FIG_DIR / "fig_p4_price_daily.png")
    plt.close(fig)


def _bar_metrics(metrics, order, labels, colors, ylabel, stem):
    keys = [k for k in order if k in metrics]
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.bar([labels[k] for k in keys], [metrics[k] for k in keys], color=[colors[k] for k in keys])
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=12)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png")
    plt.close(fig)


def plot_p42(rec42, metrics):
    _setup_font()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    order = ("NAIVE", "EVP", "RP", "PI", "WS")
    _bar_metrics(
        {k: metrics[k]["cost"] / 1e4 for k in metrics if k in LABEL42},
        order,
        LABEL42,
        COLOR42,
        "2–12 月总费用 / 万元",
        "fig_p4_2_cost",
    )
    _bar_metrics(
        {k: metrics[k]["emergency_kwh"] for k in metrics if k in LABEL42},
        order,
        LABEL42,
        COLOR42,
        "2–12 月紧急购电 / 千瓦时",
        "fig_p4_2_emergency",
    )
    rp = rec42.get("RP") if rec42 else None
    if not rp or PAPER_DATES[0] not in rp:
        return
    hours = (np.arange(T) + 1) / 6.0
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    for ax, d in zip(axes.ravel(), PAPER_DATES):
        sol = rp[d]
        ax.plot(hours, sol["g"] / DT_H, color="#1f4e79", lw=1.4, label="计划购电")
        ax.plot(hours, sol["e"] / DT_H, color="#c00000", lw=1.1, label="紧急购电")
        ax.set_title(str(d), fontsize=10)
        ax.set_xlim(0, 24)
        ax.set_ylabel("功率 / 千瓦")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].set_xlabel("时刻 / 小时")
    axes[1, 1].set_xlabel("时刻 / 小时")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_p4_2_four_days.pdf")
    fig.savefig(FIG_DIR / "fig_p4_2_four_days.png")
    plt.close(fig)


def plot_p43(recs43, metrics, days):
    _setup_font()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    order = ("A", "B", "C", "D", "E", "F")
    _bar_metrics(
        {k: metrics[k]["cost"] / 1e4 for k in metrics if k in LABEL43},
        order,
        LABEL43,
        COLOR43,
        "2–12 月总费用 / 万元",
        "fig_p4_3_cost",
    )
    rec_c = recs43.get("C") if recs43 else None
    if rec_c and days and days[0] in rec_c:
        w = np.array([rec_c[d]["weight"] for d in days])
        fig, ax = plt.subplots(figsize=(8.4, 4.2))
        ax.plot(np.arange(len(w)), w, color="#1f4e79", lw=1.2)
        ax.set_xlabel("从 2 月 1 日起的天数")
        ax.set_ylabel("预报权重")
        ax.set_ylim(0, 1)
        fig.savefig(FIG_DIR / "fig_p4_3_weight.pdf")
        fig.savefig(FIG_DIR / "fig_p4_3_weight.png")
        plt.close(fig)
    if rec_c and PAPER_DATES[0] in rec_c:
        hours = (np.arange(T) + 1) / 6.0
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
        for ax, d in zip(axes.ravel(), PAPER_DATES):
            sol = rec_c[d]
            ax.plot(hours, sol["g0"] / DT_H, color="#9dc3e6", lw=1.2, label="0:00计划")
            ax.plot(hours, sol["g_adj"] / DT_H, color="#1f4e79", lw=1.4, label="调整后合同")
            ax.plot(hours, sol["e"] / DT_H, color="#c00000", lw=1.1, label="紧急购电")
            ax.set_title(str(d), fontsize=10)
            ax.set_xlim(0, 24)
            ax.set_ylabel("功率 / 千瓦")
        axes[0, 0].legend(frameon=False, fontsize=8)
        axes[1, 0].set_xlabel("时刻 / 小时")
        axes[1, 1].set_xlabel("时刻 / 小时")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig_p4_3_four_days.pdf")
        fig.savefig(FIG_DIR / "fig_p4_3_four_days.png")
        plt.close("all")


def plot_p4(att2, att4, rec42=None, recs43=None, m42=None, m43=None, days=None, skip_forecast=False):
    if not skip_forecast:
        plot_p4_forecast(att2, att4)
    if m42:
        plot_p42(rec42 or {}, m42)
    if m43:
        plot_p43(recs43 or {}, m43, days or list(daterange(DATE_FEB1, DATE_END)))
    print("问题4 图已保存到", FIG_DIR)


def _write_official_xlsx(rec42, rec43, days):
    write_result2(
        RESULTS_DIR / "result4-2.xlsx",
        days,
        {d: rec42["RP"][d]["g"] for d in days},
        {d: rec42["RP"][d]["c"] for d in days},
        {d: rec42["RP"][d]["d"] for d in days},
        {d: rec42["RP"][d]["s0"] for d in days},
        {d: rec42["RP"][d]["sT"] for d in days},
        {d: rec42["RP"][d]["e"] for d in days},
        template="附件5/result4-2.xlsx",
    )
    print("已写入 result4-2.xlsx")
    write_result3(RESULTS_DIR / "result4-3.xlsx", days, rec43["C"], template="附件5/result4-3.xlsx")
    print("已写入 result4-3.xlsx")


def write_summaries_from_json():
    from export_xlsx import write_problem4_summary

    path = write_problem4_summary()
    print("问题4 汇总表", path)
    return path


def main(official_only: bool = False, from_cache: bool = False):
    global RNG
    RNG = np.random.default_rng(2026)
    if from_cache:
        write_summaries_from_json()
        att2 = load_attachment2()
        att4 = load_attachment4()
        m42 = m43 = None
        p42 = RESULTS_DIR / "problem4_official_42.json"
        p43 = RESULTS_DIR / "problem4_official_43.json"
        if p42.exists():
            m42 = json.loads(p42.read_text(encoding="utf-8")).get("metrics")
        if p43.exists():
            m43 = json.loads(p43.read_text(encoding="utf-8")).get("metrics")
        plot_p4(att2, att4, m42=m42, m43=m43)
        print("问题4 已按已有回测写出汇总表", RESULTS_DIR / "result4_汇总.xlsx")
        return

    att1 = load_attachment1()
    att2 = load_attachment2()
    att3 = load_attachment3()
    att4 = load_attachment4()
    print("已读取", len(att2["dates"]), "天", flush=True)
    fcst = forecast_backtest(att2, att4)
    plot_pack = fcst.pop("plot_pack", None)
    fcst["att1_mean"] = float(att1["price"].mean())
    dump(fcst, "problem4_forecast.json")
    print(
        "电价平均绝对误差", round(fcst["mae"], 4),
        "相对误差", round(100 * fcst["rel"], 2), "%",
        "日均价相关", round(fcst["daily_corr"], 4),
        flush=True,
    )
    plot_p4_forecast(att2, att4, pack=plot_pack)
    print("问题4 电价图已保存到", FIG_DIR, flush=True)

    rec42 = run_p42(att1, att2, att4, only=("RP",) if official_only else None)
    days = list(daterange(DATE_FEB1, DATE_END))
    m42 = {k: metrics_map(rec42[k], days, att4["price"], att2["dates"]) for k in rec42 if k != "_n_fail"}
    out42 = {
        "metrics": m42,
        "paper": paper_pack(rec42["RP"], att4["price"], att2["dates"]),
        "soc_feb1": rec42["RP"][DATE_FEB1]["s0"],
        "time_align": "node_start",
        "xlsx": str(RESULTS_DIR / "result4-2.xlsx"),
    }
    if {"EVP", "RP"} <= set(m42):
        out42["vss"] = m42["EVP"]["cost"] - m42["RP"]["cost"]
    if {"RP", "WS"} <= set(m42):
        out42["evpi"] = m42["RP"]["cost"] - m42["WS"]["cost"]
    if {"RP", "PI"} <= set(m42):
        out42["price_info"] = m42["RP"]["cost"] - m42["PI"]["cost"]
    if official_only:
        prev_path = RESULTS_DIR / "problem4_official_42.json"
        if prev_path.exists():
            prev = json.loads(prev_path.read_text(encoding="utf-8"))
            metrics = dict(prev.get("metrics", {}))
            metrics.update(m42)
            out42 = dict(prev)
            out42.update({k: v for k, v in out42.items()})
            out42["metrics"] = metrics
            out42["paper"] = paper_pack(rec42["RP"], att4["price"], att2["dates"])
            out42["soc_feb1"] = rec42["RP"][DATE_FEB1]["s0"]
            out42["xlsx"] = str(RESULTS_DIR / "result4-2.xlsx")
            if {"EVP", "RP"} <= set(metrics):
                out42["vss"] = metrics["EVP"]["cost"] - metrics["RP"]["cost"]
            if {"RP", "WS"} <= set(metrics):
                out42["evpi"] = metrics["RP"]["cost"] - metrics["WS"]["cost"]
            if {"RP", "PI"} <= set(metrics):
                out42["price_info"] = metrics["RP"]["cost"] - metrics["PI"]["cost"]
    dump(out42, "problem4_official_42.json")
    print(
        "问题4-2 正式策略费用", round(m42["RP"]["cost"], 2),
        "紧急购电", round(m42["RP"]["emergency_kwh"], 2), "千瓦时",
        "计划购电", round(m42["RP"]["plan_kwh"], 2), "千瓦时",
        "相对条件均值节省", round(out42["vss"], 2),
        flush=True,
    )

    fc_all = interpolate_all(att3["forecast"], att2["dates"])
    recs43 = {}
    specs = {
        "A": ([], "dma", True, []),
        "B": ([6, 12, 18], "dma", False, []),
        "C": ([6, 12, 18], "dma", True, []),
        "D": ([6, 12, 18], "fc", True, []),
        "E": ([6, 12, 18], "hist", False, []),
        "F": ([6, 12, 18], "dma", True, EXTRA),
    }
    names = ["C"] if official_only else list(specs)
    for name in names:
        hours, mode, use_fc, extra = specs[name]
        print("开始问题4-3策略", name, flush=True)
        recs43[name] = run_one_p43(att1, att2, att4, fc_all, hours, mode, use_fc, extra)
    m43 = {k: metrics_map(recs43[k], days, att4["price"], att2["dates"], use_adj=True) for k in recs43}
    out43 = {
        "metrics": m43,
        "paper": paper_pack(recs43["C"], att4["price"], att2["dates"], use_adj=True),
        "paper_C": paper_pack(recs43["C"], att4["price"], att2["dates"], use_adj=True),
        "mean_w": float(np.mean([recs43["C"][d]["weight"] for d in days])),
        "time_align": "node_start",
        "xlsx": str(RESULTS_DIR / "result4-3.xlsx"),
    }
    if "B" in m43 and "C" in m43:
        out43["dC1"] = m43["B"]["cost"] - m43["C"]["cost"]
    if "C" in m43 and "F" in m43:
        out43["dC2"] = m43["C"]["cost"] - m43["F"]["cost"]
    if official_only:
        prev_path = RESULTS_DIR / "problem4_official_43.json"
        if prev_path.exists():
            prev = json.loads(prev_path.read_text(encoding="utf-8"))
            metrics = dict(prev.get("metrics", {}))
            metrics.update(m43)
            out43["metrics"] = metrics
            if "B" in metrics and "C" in metrics:
                out43["dC1"] = metrics["B"]["cost"] - metrics["C"]["cost"]
            if "C" in metrics and "F" in metrics:
                out43["dC2"] = metrics["C"]["cost"] - metrics["F"]["cost"]
    dump(out43, "problem4_official_43.json")
    dump({"forecast": fcst, "p42": out42, "p43": out43}, "problem4_official.json")
    plot_p4(att2, att4, rec42, recs43, m42, out43["metrics"], days, skip_forecast=True)
    _write_official_xlsx(rec42, recs43, days)
    write_summaries_from_json()
    print(
        "问题4-3 正式策略费用", round(out43["metrics"]["C"]["cost"], 2),
        "紧急购电", round(out43["metrics"]["C"]["emergency_kwh"], 2), "千瓦时",
        "计划购电", round(out43["metrics"]["C"]["plan_kwh"], 2), "千瓦时",
        flush=True,
    )
    print("问题4 汇总表", RESULTS_DIR / "result4_汇总.xlsx")


def run_only_f():
    global RNG
    RNG = np.random.default_rng(2026)
    att1 = load_attachment1()
    att2 = load_attachment2()
    att3 = load_attachment3()
    att4 = load_attachment4()
    days = list(daterange(DATE_FEB1, DATE_END))
    fc_all = interpolate_all(att3["forecast"], att2["dates"])
    print("开始问题4-3策略 加密预报", flush=True)
    rec_f = run_one_p43(att1, att2, att4, fc_all, [6, 12, 18], "dma", True, EXTRA)
    m_f = metrics_map(rec_f, days, att4["price"], att2["dates"], use_adj=True)
    prev_path = RESULTS_DIR / "problem4_official_43.json"
    prev = json.loads(prev_path.read_text(encoding="utf-8")) if prev_path.exists() else {}
    metrics = dict(prev.get("metrics", {}))
    metrics["F"] = m_f
    out43 = {
        "metrics": metrics,
        "dC1": metrics["B"]["cost"] - metrics["C"]["cost"] if "B" in metrics and "C" in metrics else None,
        "dC2": metrics["C"]["cost"] - m_f["cost"] if "C" in metrics else None,
        "paper_C": prev.get("paper_C", {}),
        "paper": prev.get("paper", prev.get("paper_C", {})),
        "mean_w": prev.get("mean_w"),
    }
    dump(out43, "problem4_official_43.json")
    print("加密预报完成", "费用", round(m_f["cost"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="复现问题4并写出结果表")
    parser.add_argument("--from-cache", action="store_true", help="不重跑全年，只写汇总表")
    parser.add_argument("--official-only", action="store_true", help="只重跑正式策略再写官方结果表")
    parser.add_argument("legacy", nargs="*", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.legacy == ["F"]:
        run_only_f()
    else:
        main(official_only=args.official_only, from_cache=args.from_cache)
