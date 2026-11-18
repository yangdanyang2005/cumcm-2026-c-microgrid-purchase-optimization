"""在已有购电计划上施加负荷、光伏、连续阴天和价格尖峰扰动。"""
from __future__ import annotations

from datetime import date

import numpy as np

from eval_lib import EM_THR, T, reconstruct_day, storage_loss
from lp_microgrid import solve_day


def _copy_price(prices, i):
    return prices.copy() if np.ndim(prices) == 1 else prices[i].copy()


def _season_windows(days: list[date], pv_daily: np.ndarray, width: int = 3) -> list[list[date]]:
    seasons = {
        "冬末春初": (2, 3),
        "春末夏初": (4, 6),
        "盛夏": (7, 9),
        "秋冬": (10, 12),
    }
    out = []
    for lo, hi in seasons.values():
        idx = [k for k, d in enumerate(days) if lo <= d.month <= hi]
        if len(idx) < width:
            continue
        best = None
        best_sum = np.inf
        for a in range(idx[0], idx[-1] - width + 2):
            if a not in idx or a + width - 1 not in idx:
                continue
            s = float(pv_daily[a : a + width].sum())
            if s < best_sum:
                best_sum = s
                best = days[a : a + width]
        if best:
            out.append(list(best))
    return out


def _spike_mask(price: np.ndarray, q: float = 0.85) -> np.ndarray:
    thr = float(np.quantile(price, q))
    return price >= max(thr, 1e-9)


def apply_scenario(name: str, load, pv, price, days, idx, cloudy_set: set[date]):
    load2, pv2, price2 = load.copy(), pv.copy(), None
    if np.ndim(price) == 1:
        price2 = price.copy()
    else:
        price2 = price.copy()
    i_all = [idx[d] for d in days]
    if name == "base":
        pass
    elif name == "load_up10":
        load2[i_all] *= 1.10
    elif name == "load_down10":
        load2[i_all] *= 0.90
    elif name == "pv_down20":
        pv2[i_all] *= 0.80
    elif name == "cloudy_streak":
        for d in days:
            if d in cloudy_set:
                pv2[idx[d]] *= 0.25
    elif name == "price_spike":
        if np.ndim(price2) == 1:
            price2[_spike_mask(price2)] *= 2.5
        else:
            for i in i_all:
                m = _spike_mask(price2[i])
                price2[i, m] *= 2.5
    else:
        raise ValueError(name)
    return load2, pv2, price2


SCENARIO_LABELS = {
    "base": "基准实况",
    "load_up10": "负荷上浮10%",
    "load_down10": "负荷下浮10%",
    "pv_down20": "光伏下调20%",
    "cloudy_streak": "四季连续阴天",
    "price_spike": "高峰电价放大2.5倍",
}


def _pack_from_days(items: list[dict]) -> dict:
    cost = float(sum(x["cost"] for x in items))
    em = float(sum(x["emergency_kwh"] for x in items))
    curtail = float(sum(x["pv_curtail_kwh"] for x in items))
    loss = float(sum(x["storage_loss_kwh"] for x in items))
    daily_e = np.array([x["emergency_kwh"] for x in items], float)
    return {
        "cost_yuan": cost,
        "emergency_kwh": em,
        "pv_curtail_kwh": curtail,
        "storage_loss_kwh": loss,
        "emergency_days": int(np.sum(daily_e > EM_THR)),
        "emergency_p95": float(np.quantile(daily_e, 0.95)) if len(daily_e) else 0.0,
        "emergency_max": float(np.max(daily_e)) if len(daily_e) else 0.0,
    }


def stress_fixed_plan(
    days: list[date],
    prices,
    load,
    pv,
    g_map: dict,
    idx: dict,
    s0: float,
    g0_map: dict | None = None,
    cost_fn=None,
    label: str = "",
) -> dict:
    pv_daily = np.array([(pv[idx[d]] * (1.0 / 6.0)).sum() for d in days], float)
    windows = _season_windows(days, pv_daily, 3)
    cloudy = {d for w in windows for d in w}
    names = ["base", "load_up10", "load_down10", "pv_down20", "cloudy_streak", "price_spike"]
    out = {
        "cloudy_windows": [[d.isoformat() for d in w] for w in windows],
        "scenarios": {},
    }
    for name in names:
        print(f"  敏感性 {label} {SCENARIO_LABELS[name]}")
        load2, pv2, price2 = apply_scenario(name, load, pv, prices, days, idx, cloudy)
        s = float(s0)
        items = []
        for d in days:
            i = idx[d]
            price = price2 if np.ndim(price2) == 1 else price2[i]
            g = g_map[d]
            g0 = None if g0_map is None else g0_map.get(d, g)
            rec = reconstruct_day(price, load2[i], pv2[i], g, s, g0=g0, cost_fn=cost_fn)
            items.append(rec)
            s = rec["sT"]
        pack = _pack_from_days(items)
        if name != "base":
            base = out["scenarios"]["base"]
            pack["d_cost_yuan"] = pack["cost_yuan"] - base["cost_yuan"]
            pack["d_cost_pct"] = pack["d_cost_yuan"] / base["cost_yuan"] * 100.0 if base["cost_yuan"] else 0.0
            pack["d_emergency_kwh"] = pack["emergency_kwh"] - base["emergency_kwh"]
        out["scenarios"][name] = pack
    out["labels"] = SCENARIO_LABELS
    return out


def stress_problem1(price, load, pv, g_official) -> dict:
    """问题1同时给出：固定原计划再调度，以及扰动后重新优化。"""
    from eval_lib import storage_loss as _loss

    def solve(p, l, v, cyclic=True):
        sol = solve_day(p, l, v, s_init=6000.0, cyclic=cyclic, allow_emergency=False)
        w = np.asarray(sol["w"], float)
        pv_e = np.clip(v, 0, None) * (1.0 / 6.0)
        return {
            "cost_yuan": float(np.dot(p, sol["g"])),
            "purchase_kwh": float(np.asarray(sol["g"]).sum()),
            "emergency_kwh": float(np.asarray(sol["e"]).sum()),
            "pv_curtail_kwh": float((pv_e - w).sum()),
            "storage_loss_kwh": _loss(float(np.asarray(sol["c"]).sum()), float(np.asarray(sol["d"]).sum())),
        }

    def settle_fixed(p, l, v):
        rt = solve_day(
            p,
            l,
            v,
            s_init=6000.0,
            cyclic=False,
            allow_emergency=True,
            g_upper=g_official,
            charge_g=False,
            terminal_soc_value=0.6,
        )
        w = np.asarray(rt["w"], float)
        pv_e = np.clip(v, 0, None) * (1.0 / 6.0)
        return {
            "cost_yuan": float(np.dot(p, g_official) + np.dot(5.0 * p, rt["e"])),
            "purchase_kwh": float(np.asarray(g_official).sum() + np.asarray(rt["e"]).sum()),
            "emergency_kwh": float(np.asarray(rt["e"]).sum()),
            "pv_curtail_kwh": float((pv_e - w).sum()),
            "storage_loss_kwh": storage_loss(float(np.asarray(rt["c"]).sum()), float(np.asarray(rt["d"]).sum())),
        }

    cloudy = set()
    days = [date(2025, 1, 1)]
    idx = {days[0]: 0}
    load_a = load.reshape(1, T)
    pv_a = pv.reshape(1, T)
    names = ["base", "load_up10", "load_down10", "pv_down20", "cloudy_streak", "price_spike"]
    out = {"reoptimize": {}, "fixed_plan": {}, "labels": SCENARIO_LABELS}
    for name in names:
        if name == "cloudy_streak":
            l2, v2, p2 = load.copy(), pv * 0.25, price.copy()
        else:
            l2, v2, p2 = apply_scenario(name, load_a, pv_a, price, days, idx, cloudy)
            l2, v2 = l2[0], v2[0]
        ro = solve(p2, l2, v2)
        fx = settle_fixed(p2, l2, v2)
        if name != "base":
            for pack, base in ((ro, out["reoptimize"]["base"]), (fx, out["fixed_plan"]["base"])):
                pack["d_cost_yuan"] = pack["cost_yuan"] - base["cost_yuan"]
                pack["d_cost_pct"] = pack["d_cost_yuan"] / base["cost_yuan"] * 100.0 if base["cost_yuan"] else 0.0
                pack["d_emergency_kwh"] = pack["emergency_kwh"] - base["emergency_kwh"]
        out["reoptimize"][name] = ro
        out["fixed_plan"][name] = fx
    out["note"] = "重新优化衡量模型对扰动的适应能力；固定计划衡量原购电策略的鲁棒性。"
    return out
