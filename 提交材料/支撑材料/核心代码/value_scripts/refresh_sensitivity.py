"""只重算鲁棒性情景，并回写 results/value 中的 JSON、报告与图。"""
from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parent
ROOT = CODE_DIR.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from eval_lib import (
    VALUE_DIR,
    eval_days,
    eval_problem1,
    find_xlsx,
    load_attachments,
    load_json,
    load_perfect,
    load_strategy_xlsx,
)
from eval_plots import plot_sensitivity
from eval_sensitivity import SCENARIO_LABELS, SCENARIO_NAMES, stress_fixed_plan, stress_problem1
from run_evaluation import _s0_from_xlsx, write_report
from utils import E_INIT

_p3 = importlib.import_module("3")

PAPER_FIG = ROOT / "paper" / "figures"
STEMS = {
    "problem1": "fig_value_sens_p1",
    "problem2": "fig_value_sens_p2",
    "problem3": "fig_value_sens_p3",
    "problem4_2": "fig_value_sens_p42",
    "problem4_3": "fig_value_sens_p43",
}


def _drop_old(scenarios: dict) -> dict:
    return {k: v for k, v in scenarios.items() if k in SCENARIO_NAMES}


def _merge_new(old: dict, fresh: dict) -> dict:
    out = _drop_old(old)
    out.update(fresh)
    return {k: out[k] for k in SCENARIO_NAMES if k in out}


def _read_value(name: str) -> dict:
    return json.loads((VALUE_DIR / name).read_text(encoding="utf-8"))


def _refresh_multiday(name: str, xlsx_key: str, adjusted: bool, price_src: str, s0_hint: float, data: dict):
    block = _read_value(f"{name}_value.json")
    hinted = block.get("xlsx")
    xlsx_path = find_xlsx(xlsx_key, hinted)
    if xlsx_path is None:
        raise FileNotFoundError(f"{name} 找不到策略表")
    pack = load_strategy_xlsx(xlsx_path, adjusted=adjusted)
    days = [d for d in eval_days() if d in pack["g"]]
    att1, att2, att4, idx = data["att1"], data["att2"], data["att4"], data["idx"]
    prices = att1["price"] if price_src == "att1" else att4["price"]
    s0 = _s0_from_xlsx(pack, s0_hint)
    old = (block.get("sensitivity") or {}).get("scenarios") or {}
    need = ["pv_up20"]
    if "base" not in old:
        need = ["base", "pv_up20"]
    print(f"{name} 重算情景: {need}")
    fresh = stress_fixed_plan(
        days,
        prices,
        att2["load"],
        att2["pv"],
        pack["g"],
        idx,
        s0,
        g0_map=pack["g0"] if adjusted else None,
        cost_fn=_p3.cost_natural if adjusted else None,
        label=name,
        names=need,
    )
    scenarios = _merge_new(old, fresh["scenarios"])
    base = scenarios["base"]
    for k, pack_s in scenarios.items():
        if k == "base":
            continue
        pack_s["d_cost_yuan"] = pack_s["cost_yuan"] - base["cost_yuan"]
        pack_s["d_cost_pct"] = pack_s["d_cost_yuan"] / base["cost_yuan"] * 100.0 if base["cost_yuan"] else 0.0
        pack_s["d_emergency_kwh"] = pack_s["emergency_kwh"] - base["emergency_kwh"]
    block["sensitivity"] = {
        "cloudy_windows": fresh["cloudy_windows"],
        "scenarios": scenarios,
        "labels": SCENARIO_LABELS,
    }
    return block


def main():
    data = load_attachments()
    perfect = load_perfect()
    p1_js = load_json("problem1.json")
    p2_js = load_json("problem2_classified.json")
    p3_js = load_json("problem3_adaptive.json")

    print("评价问题1敏感性")
    p1 = eval_problem1(p1_js, perfect)
    p1["sensitivity"] = stress_problem1(p1["arrays"]["price"], p1["arrays"]["load"], p1["arrays"]["pv"], p1["arrays"]["g"])
    p1_out = {k: v for k, v in p1.items() if k != "arrays"}

    p2 = _refresh_multiday("problem2", "p2", False, "att1", float(p2_js.get("s_feb1_start", E_INIT)), data)
    p3 = _refresh_multiday("problem3", "p3", True, "att1", float(p3_js.get("s_feb1", E_INIT)), data)
    p42 = _refresh_multiday("problem4_2", "p42", False, "att4", E_INIT, data)
    p43 = _refresh_multiday("problem4_3", "p43", True, "att4", E_INIT, data)

    from eval_lib import dump_json

    dump_json(VALUE_DIR / "problem1_value.json", p1_out)
    dump_json(VALUE_DIR / "problem2_value.json", p2)
    dump_json(VALUE_DIR / "problem3_value.json", p3)
    dump_json(VALUE_DIR / "problem4_2_value.json", p42)
    dump_json(VALUE_DIR / "problem4_3_value.json", p43)

    summary = _read_value("summary.json")
    summary["problem1"] = p1_out
    summary["problem2"] = p2
    summary["problem3"] = p3
    summary["problem4_2"] = p42
    summary["problem4_3"] = p43
    dump_json(VALUE_DIR / "summary.json", summary)
    write_report(summary)

    plot_sensitivity("问题1", p1_out["sensitivity"]["reoptimize"], SCENARIO_LABELS, STEMS["problem1"])
    plot_sensitivity("问题2", p2["sensitivity"]["scenarios"], SCENARIO_LABELS, STEMS["problem2"])
    plot_sensitivity("问题3", p3["sensitivity"]["scenarios"], SCENARIO_LABELS, STEMS["problem3"])
    plot_sensitivity("问题4-2", p42["sensitivity"]["scenarios"], SCENARIO_LABELS, STEMS["problem4_2"])
    plot_sensitivity("问题4-3", p43["sensitivity"]["scenarios"], SCENARIO_LABELS, STEMS["problem4_3"])

    PAPER_FIG.mkdir(parents=True, exist_ok=True)
    from eval_lib import FIG_DIR

    for stem in STEMS.values():
        for ext in (".pdf", ".png"):
            src = FIG_DIR / f"{stem}{ext}"
            if src.exists():
                shutil.copy2(src, PAPER_FIG / f"{stem}{ext}")
    print("敏感性已更新", VALUE_DIR)


if __name__ == "__main__":
    main()
