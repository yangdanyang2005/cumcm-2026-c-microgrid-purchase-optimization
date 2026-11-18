"""单日微网线性规划。"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from utils import C_MAX, DT_H, E_MAX, E_MIN, ETA, T


def solve_day(
    price: np.ndarray,
    load: np.ndarray,
    pv: np.ndarray,
    s_init: float | None,
    cyclic: bool = False,
    allow_emergency: bool = True,
    g_fixed: np.ndarray | None = None,
    g_lock: np.ndarray | None = None,
    g_upper: np.ndarray | None = None,
    charge_g: bool = True,
    start_slot: int = 0,
    end_penalty: tuple[np.ndarray, np.ndarray] | None = None,
    terminal_soc_value: float = 0.0,
) -> dict:
    """Solve slots [start_slot, T).

    Variables per slot t in active range: g, c, d, w, e, s_end
    plus s_start if s_init is None.

    end_penalty: (coef_over, coef_under) applied to (g - g_ref)+ and (g_ref - g)+
    where g_ref is g_fixed. Used for problem 3 adjustment cost on top of pi*g.
    If end_penalty is set, g_fixed must be the 0:00 plan (reference), not a freeze.
    Frozen past slots should be applied by start_slot > 0 and s_init given.
    """
    price = np.asarray(price, dtype=float)
    load = np.asarray(load, dtype=float)
    pv = np.asarray(pv, dtype=float)
    n_total = len(load)
    t0 = start_slot
    n = n_total - t0
    energy_load = load[t0:] * DT_H
    energy_pv = np.clip(pv[t0:] * DT_H, 0, None)
    pi = price[t0:]

    # var layout: [g(n), c(n), d(n), w(n), e(n), s(n), s0?]
    n_core = 6 * n
    has_s0 = s_init is None
    n_var = n_core + (1 if has_s0 else 0)

    def idx_g(i):
        return i

    def idx_c(i):
        return n + i

    def idx_d(i):
        return 2 * n + i

    def idx_w(i):
        return 3 * n + i

    def idx_e(i):
        return 4 * n + i

    def idx_s(i):
        return 5 * n + i  # SOC at end of active slot i

    def idx_s0():
        return n_core

    cobj = np.zeros(n_var)
    for i in range(n):
        if charge_g:
            cobj[idx_g(i)] = pi[i]
        if allow_emergency:
            cobj[idx_e(i)] = 5.0 * pi[i]
        if not charge_g:
            cobj[idx_c(i)] += 1e-4
            cobj[idx_d(i)] += 1e-4
    if terminal_soc_value:
        cobj[idx_s(n - 1)] -= float(terminal_soc_value)

    extra = 0
    if end_penalty is not None:
        extra = 2 * n  # u, v
        cobj = np.concatenate([cobj, np.zeros(extra)])
        n_var += extra
        coef_over, coef_under = end_penalty
        # g = g_ref + u - v, cost extra 1.5*pi*u + 0.5*pi*v already in settlement
        # total cost = pi*g + 1.5*pi*u + 0.5*pi*v = pi*(g_ref+u-v)+1.5*pi*u+0.5*pi*v
        # = pi*g_ref + 2.5*pi*u - 0.5*pi*v
        # constant pi*g_ref ignored. So c_g remains pi, plus extra on u,v:
        # wait if c_g = pi and g = g_ref+u-v, that's pi*g. We still need +1.5 pi u + 0.5 pi v
        for i in range(n):
            cobj[n_core + i] += 1.5 * pi[i]  # u
            cobj[n_core + n + i] += 0.5 * pi[i]  # v

    bounds = []
    for i in range(n):
        if g_lock is not None:
            gi = float(g_lock[t0 + i])
            bounds.append((gi, gi))
        elif g_upper is not None:
            bounds.append((0.0, max(0.0, float(g_upper[t0 + i]))))
        else:
            bounds.append((0, None))  # g
    for i in range(n):
        bounds.append((0, C_MAX))  # c
    for i in range(n):
        bounds.append((0, C_MAX))  # d
    for i in range(n):
        bounds.append((0, energy_pv[i]))  # w
    for i in range(n):
        if allow_emergency:
            bounds.append((0, None))
        else:
            bounds.append((0, 0))
    for i in range(n):
        bounds.append((E_MIN, E_MAX))  # s_end
    if has_s0:
        bounds.append((E_MIN, E_MAX))
    if extra:
        for _ in range(extra):
            bounds.append((0, None))

    eq_rows = []
    eq_rhs = []
    for i in range(n):
        # power balance: load = g + e + w + d - c
        row = np.zeros(n_var)
        row[idx_g(i)] = 1
        row[idx_e(i)] = 1
        row[idx_w(i)] = 1
        row[idx_d(i)] = 1
        row[idx_c(i)] = -1
        eq_rows.append(row)
        eq_rhs.append(energy_load[i])
        # SOC: s_i = s_prev + eta*c - d/eta
        row = np.zeros(n_var)
        row[idx_s(i)] = 1
        row[idx_c(i)] = -ETA
        row[idx_d(i)] = 1.0 / ETA
        if i == 0:
            if has_s0:
                row[idx_s0()] = -1
                eq_rhs.append(0.0)
            else:
                eq_rhs.append(float(s_init))
        else:
            row[idx_s(i - 1)] = -1
            eq_rhs.append(0.0)
        eq_rows.append(row)

    if cyclic:
        row = np.zeros(n_var)
        if has_s0:
            row[idx_s0()] = 1
            row[idx_s(n - 1)] = -1
            eq_rhs.append(0.0)
        else:
            row[idx_s(n - 1)] = 1
            eq_rhs.append(float(s_init))
        eq_rows.append(row)

    if end_penalty is not None:
        g_ref = np.asarray(g_fixed)[t0:]
        for i in range(n):
            row = np.zeros(n_var)
            row[idx_g(i)] = 1
            row[n_core + i] = -1  # -u
            row[n_core + n + i] = 1  # +v
            eq_rows.append(row)
            eq_rhs.append(float(g_ref[i]))

    A_eq = np.vstack(eq_rows)
    b_eq = np.array(eq_rhs, dtype=float)

    res = linprog(
        cobj,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
        options={"time_limit": 30},
    )
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")

    x = res.x
    g = np.zeros(n_total)
    c = np.zeros(n_total)
    d = np.zeros(n_total)
    w = np.zeros(n_total)
    e = np.zeros(n_total)
    s = np.zeros(n_total)
    g[t0:] = x[0:n]
    c[t0:] = x[n : 2 * n]
    d[t0:] = x[2 * n : 3 * n]
    w[t0:] = x[3 * n : 4 * n]
    e[t0:] = x[4 * n : 5 * n]
    s[t0:] = x[5 * n : 6 * n]
    s0 = float(x[idx_s0()]) if has_s0 else float(s_init)
    sT = float(s[-1])
    cost_plan = float(np.dot(price[t0:], g[t0:]))
    cost_em = float(np.dot(5.0 * price[t0:], e[t0:]))
    return {
        "success": True,
        "g": g,
        "c": c,
        "d": d,
        "w": w,
        "e": e,
        "s": s,
        "s0": s0,
        "sT": sT,
        "cost_plan": cost_plan,
        "cost_em": cost_em,
        "cost": cost_plan + cost_em,
        "fun": float(res.fun),
        "start_slot": t0,
    }


def slice_first_day(sol: dict) -> dict:
    out = dict(sol)
    for k in ("g", "c", "d", "w", "e", "s"):
        out[k] = np.asarray(sol[k][:T]).copy()
    out["sT"] = float(out["s"][-1])
    out["cost_plan"] = float(np.dot(sol["g"][:T], None) if False else 0)
    return out


def solve_with_lookahead(
    price_today, load_today, pv_today,
    price_tom, load_tom, pv_tom,
    s_init: float,
    allow_emergency: bool = True,
) -> dict:
    price = np.concatenate([np.asarray(price_today, float), np.asarray(price_tom, float)])
    load = np.concatenate([np.asarray(load_today, float), np.asarray(load_tom, float)])
    pv = np.concatenate([np.asarray(pv_today, float), np.asarray(pv_tom, float)])
    sol = solve_day(price, load, pv, s_init=s_init, cyclic=False, allow_emergency=allow_emergency)
    out = {k: (np.asarray(v)[:T].copy() if k in {"g", "c", "d", "w", "e", "s"} else v) for k, v in sol.items()}
    out["sT"] = float(out["s"][-1])
    out["cost_plan"] = float(np.dot(price_today, out["g"]))
    out["cost_em"] = float(np.dot(5.0 * price_today, out["e"]))
    out["cost"] = out["cost_plan"] + out["cost_em"]
    return out


def dispatch_realtime(
    price: np.ndarray,
    load: np.ndarray,
    pv_real: np.ndarray,
    g_contract: np.ndarray,
    s_init: float,
) -> dict:
    """Fix contract purchase g as an upper bound (take-or-pay), meet load with storage + emergency."""
    return solve_day(
        price,
        load,
        pv_real,
        s_init=s_init,
        cyclic=False,
        allow_emergency=True,
        start_slot=0,
        g_upper=g_contract,
        charge_g=False,
        terminal_soc_value=0.6,
    )
