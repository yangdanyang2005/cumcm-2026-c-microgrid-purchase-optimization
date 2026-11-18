"""问题二：报童解释下的两阶段随机规划。"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy import sparse

from lp_microgrid import solve_day, solve_with_lookahead
from utils import C_MAX, DT_H, E_MAX, E_MIN, ETA, T


def kmeans(X: np.ndarray, k: int, rng: np.random.Generator, n_iter: int = 20):
    n = len(X)
    k = int(min(max(k, 1), n))
    centers = X[rng.choice(n, k, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(n_iter):
        dist = np.empty((n, k))
        for j in range(k):
            diff = X - centers[j]
            dist[:, j] = np.einsum("ij,ij->i", diff, diff)
        labels = dist.argmin(axis=1)
        for j in range(k):
            mask = labels == j
            if mask.any():
                centers[j] = X[mask].mean(axis=0)
            else:
                centers[j] = X[rng.integers(0, n)]
    weights = np.array([(labels == j).sum() for j in range(k)], dtype=float)
    keep = weights > 0
    weights = weights[keep]
    weights = weights / weights.sum()
    return centers[keep], weights


def month_indices(dates) -> dict[int, list[int]]:
    out = {m: [] for m in range(1, 13)}
    for i, d in enumerate(dates):
        out[d.month].append(i)
    return out


def scenarios_excluding(
    load: np.ndarray,
    pv: np.ndarray,
    idxs: list[int],
    exclude: int,
    k: int,
    rng: np.random.Generator,
):
    use = [i for i in idxs if i != exclude]
    if not use:
        use = list(idxs)
    X = np.hstack([load[use], pv[use]])
    kk = min(k, len(use))
    centers, weights = kmeans(X, kk, rng)
    return centers[:, :T], np.clip(centers[:, T:], 0, None), weights


def empirical_quantile_plan(load: np.ndarray, pv: np.ndarray, idxs: list[int], exclude: int, q: float = 0.8):
    use = [i for i in idxs if i != exclude] or list(idxs)
    net = np.maximum(load[use] - pv[use], 0.0) * DT_H
    return np.quantile(net, q, axis=0)


def mean_profile(load: np.ndarray, pv: np.ndarray, idxs: list[int], exclude: int):
    use = [i for i in idxs if i != exclude] or list(idxs)
    return load[use].mean(axis=0), np.clip(pv[use].mean(axis=0), 0, None)


def solve_two_stage(
    price: np.ndarray,
    s_init: float,
    sc_load: np.ndarray,
    sc_pv: np.ndarray,
    weights: np.ndarray,
    load_tom: np.ndarray,
    pv_tom: np.ndarray,
    price_tom: np.ndarray | None = None,
    time_limit: float = 20.0,
) -> dict:
    """Extensive-form two-stage newsvendor SP.

    First stage: contract g (take-or-pay).
    Second stage: offtake gu <= g, storage, emergency.
    Typical-day continuation prices leftover SOC.
    """
    price = np.asarray(price, float)
    price_tom = price if price_tom is None else np.asarray(price_tom, float)
    K = len(weights)
    n_per = 11 * T  # gu,c,d,w,e,s + g2,c2,d2,w2,s2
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
    for t in range(T):
        cobj[ig(t)] = price[t]
    for k in range(K):
        pk = float(weights[k])
        for t in range(T):
            cobj[ie(k, t)] = pk * 5.0 * price[t]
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

    rows, cols, data = [], [], []
    b_eq = []
    ru, cu, du = [], [], []
    b_ub = []

    def put(r, c, v):
        rows.append(r)
        cols.append(c)
        data.append(v)

    def putu(r, c, v):
        ru.append(r)
        cu.append(c)
        du.append(v)

    r = 0
    iu = 0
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
            putu(iu, igu(k, t), 1.0)
            putu(iu, ig(t), -1.0)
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

    A_eq = sparse.coo_matrix((data, (rows, cols)), shape=(r, n_var)).tocsr()
    A_ub = sparse.coo_matrix((du, (ru, cu)), shape=(iu, n_var)).tocsr()
    res = linprog(
        cobj,
        A_ub=A_ub,
        b_ub=np.asarray(b_ub, float),
        A_eq=A_eq,
        b_eq=np.asarray(b_eq, float),
        bounds=bounds,
        method="highs",
        options={"time_limit": time_limit},
    )
    if not res.success:
        raise RuntimeError(f"two-stage LP failed: {res.message}")
    g = np.maximum(np.asarray(res.x[:T], float), 0.0)
    return {"g": g, "fun": float(res.fun), "success": True, "n_var": n_var, "n_eq": r, "K": K}


def plan_evp(price, load_mean, pv_mean, load_tom, pv_tom, s_init, price_tom=None):
    pt = price if price_tom is None else price_tom
    sol = solve_with_lookahead(price, load_mean, pv_mean, pt, load_tom, pv_tom, s_init, allow_emergency=True)
    return sol["g"]


def settle_day(price, load_real, pv_real, g, s_init, terminal_soc_value: float = 0.6):
    """合同为 take-or-pay 上限：实况购电量不超过计划，缺额走紧急购电。"""
    rt = solve_day(
        price,
        load_real,
        pv_real,
        s_init=s_init,
        cyclic=False,
        allow_emergency=True,
        start_slot=0,
        g_upper=g,
        charge_g=False,
        terminal_soc_value=terminal_soc_value,
    )
    g_use = np.asarray(rt["g"], float).copy()
    rt["g_use"] = g_use
    rt["g"] = np.asarray(g, float).copy()
    rt["cost_plan"] = float(np.dot(price, rt["g"]))
    rt["cost_em"] = float(np.dot(5.0 * price, rt["e"]))
    rt["cost"] = rt["cost_plan"] + rt["cost_em"]
    return rt
