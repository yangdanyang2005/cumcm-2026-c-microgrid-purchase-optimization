"""正式模型的参数敏感性：只重优化选定策略，不改正式结果文件。

对应论文第九部分。基准为紧急购电 5π、调减 0.5π、η=0.9；
扰动为紧急购电 4.5/5.5 倍、调减 0.6π、η=0.91。
"""
from __future__ import annotations

import argparse
import importlib
import json

import numpy as np

import paths  # noqa: F401

from lp_microgrid import solve_day
from lp_stochastic import settle_day, solve_two_stage
from utils import (
    DATE0,
    DATE_END,
    DATE_FEB1,
    E_INIT,
    RESULTS_DIR,
    daterange,
    load_attachment1,
    load_attachment2,
    reset_runtime,
    set_runtime,
)

OUT = RESULTS_DIR / "param_sensitivity.json"


def _dump_case(name: str, payload: dict):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    one = RESULTS_DIR / f"sens_{name}.json"
    one.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    all_out = {}
    if OUT.exists():
        try:
            all_out = json.loads(OUT.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            all_out = {}
    all_out[name] = payload
    OUT.write_text(json.dumps(all_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已写入", one.name, payload)


def run_p1(eta: float) -> dict:
    set_runtime(eta=eta, em_mult=5.0, adj_under=0.5, adj_over=1.5)
    att1 = load_attachment1()
    sol = solve_day(att1["price"], att1["load"], att1["pv"], s_init=6000.0, cyclic=True, allow_emergency=False)
    return {
        "eta": eta,
        "cost": float(sol["cost_plan"]),
        "charge": float(sol["c"].sum()),
        "discharge": float(sol["d"].sum()),
        "s0": float(sol["s0"]),
        "sT": float(sol["sT"]),
    }


def run_p2_rp(eta: float = 0.9, em_mult: float = 5.0) -> dict:
    set_runtime(eta=eta, em_mult=em_mult, adj_under=0.5, adj_over=1.5)
    p2 = importlib.import_module("2")
    p2.RNG = np.random.default_rng(2026)
    att1 = load_attachment1()
    att2 = load_attachment2()
    dates = att2["dates"]
    load, pv = att2["load"], att2["pv"]
    price = att1["price"]
    rest = np.array([1.0 if p2.is_rest_day(d) else 0.0 for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    fou = p2.fourier_terms(doy, 2)
    night = p2.night_slots(pv[:31])
    idx = {d: i for i, d in enumerate(dates)}
    n_days = len(dates)
    s = E_INIT
    rec = {}
    n_fail = 0
    for n, d in enumerate(daterange(DATE0, DATE_END)):
        i = idx[d]
        if d.day == 1:
            night = p2.night_slots(pv[:i]) if i >= 14 else p2.night_slots(pv[: max(i, 1)])
        if i < 14:
            mu_l = load[:i].mean(axis=0) if i else att1["load"]
            mu_p = pv[:i].mean(axis=0) if i else att1["pv"]
            sc_l = load[: max(i, 1)]
            sc_p = pv[: max(i, 1)]
            w_l = w_p = np.ones(len(sc_l)) / len(sc_l)
        else:
            mu_l, mu_p, sc_l, sc_p, w_l, w_p = p2.forecast_pair(load, pv, rest, fou, doy, night, i)
        scL, scP, w = p2.cluster_joint_scenarios(sc_l, sc_p, w_l, w_p, p2.K_SCEN)
        if i >= 14:
            mu_l2, mu_p2 = p2.tomorrow_profile(load, pv, rest, fou, doy, night, i, n_days, mu_l, mu_p)
        else:
            mu_l2, mu_p2 = att1["load"], att1["pv"]
        try:
            g = solve_two_stage(price, s, scL, scP, w, mu_l2, mu_p2, price_tom=price, time_limit=10.0)["g"]
        except Exception:
            n_fail += 1
            g = p2.plan_evp(price, mu_l, mu_p, mu_l2, mu_p2, s, price_tom=price)
        rec[d] = settle_day(price, load[i], pv[i], g, s)
        s = rec[d]["sT"]
        if n % 40 == 0:
            print("P2", d, "费用", round(rec[d]["cost"], 1), "eta", eta, "em", em_mult)
    days = list(daterange(DATE_FEB1, DATE_END))
    cost = float(sum(rec[d]["cost"] for d in days))
    em = float(sum(rec[d]["e"].sum() for d in days))
    plan = float(sum(rec[d]["g"].sum() for d in days))
    return {
        "eta": eta,
        "em_mult": em_mult,
        "cost": cost,
        "emergency_kwh": em,
        "plan_kwh": plan,
        "n_fail": n_fail,
        "n_days": len(days),
    }


def run_p3(eta: float = 0.9, em_mult: float = 5.0, adj_under: float = 0.5) -> dict:
    set_runtime(eta=eta, em_mult=em_mult, adj_under=adj_under, adj_over=1.5)
    p2 = importlib.import_module("2")
    p3 = importlib.import_module("3")
    p2.RNG = np.random.default_rng(2026)
    p3.RNG = np.random.default_rng(2026)
    att1 = load_attachment1()
    att2 = load_attachment2()
    from utils import load_attachment3

    att3 = load_attachment3()
    typical = {"load": att1["load"], "pv": att1["pv"]}
    fc_all = p3.interpolate_all(att3["forecast"], att2["dates"])
    preds = p3.precompute_preds(att2)
    rec = p3.simulate_year(att1["price"], att2, fc_all, preds, typical, [6, 12, 18], "dma", "sens")
    days = list(daterange(DATE_FEB1, DATE_END))
    return {
        "eta": eta,
        "em_mult": em_mult,
        "adj_under": adj_under,
        **p3.summarize(rec, days),
    }


CASES = {
    "p1_eta091": lambda: run_p1(0.91),
    "p2_em45": lambda: run_p2_rp(em_mult=4.5),
    "p2_em55": lambda: run_p2_rp(em_mult=5.5),
    "p2_eta091": lambda: run_p2_rp(eta=0.91),
    "p3_em45": lambda: run_p3(em_mult=4.5),
    "p3_em55": lambda: run_p3(em_mult=5.5),
    "p3_under60": lambda: run_p3(adj_under=0.6),
    "p3_eta091": lambda: run_p3(eta=0.91),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="all", choices=["all", *CASES])
    parser.add_argument("--export-xlsx", action="store_true", help="跑完后根据 JSON 刷新 results/param_sensitivity.xlsx")
    args = parser.parse_args()
    names = list(CASES) if args.case == "all" else [args.case]
    for name in names:
        reset_runtime()
        print("开始", name)
        payload = CASES[name]()
        _dump_case(name, payload)
        reset_runtime()
    print("完成", names)
    if args.export_xlsx:
        from export_xlsx import write_workbook

        write_workbook()


if __name__ == "__main__":
    main()
