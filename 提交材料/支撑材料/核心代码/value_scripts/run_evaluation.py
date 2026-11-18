"""评价四个问题的官方策略，结果写入 results/value。"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from eval_forecast import eval_problem2_forecast, eval_problem3_forecast, eval_problem4_forecast
from eval_lib import (
    FIG_DIR,
    JSON_NAMES,
    VALUE_DIR,
    cost_gap,
    dump_json,
    eval_days,
    eval_problem1,
    find_xlsx,
    load_attachments,
    load_json,
    load_perfect,
    load_strategy_xlsx,
    official_metrics_block,
    reconstruct_year,
    summarize_traces,
    write_daily_csv,
)
from eval_plots import (
    plot_cost_vs_perfect,
    plot_daily_emergency,
    plot_daily_regret,
    plot_emergency_tails,
    plot_forecast_mae,
    plot_sensitivity,
    plot_waste,
)
from eval_sensitivity import stress_fixed_plan, stress_problem1
from utils import E_INIT

import importlib

_p3 = importlib.import_module("3")


def _s0_from_xlsx(pack: dict, fallback: float) -> float:
    rec = pack.get("cd", {}).get(date(2025, 2, 1))
    if rec and rec.get("s0") is not None:
        return float(rec["s0"])
    return float(fallback)


def _ideal_of(perfect: dict, case: str) -> float:
    return float(perfect["json"]["cases"][case]["purchase_cost_yuan"])


def _attach_json_price(out: dict, official_cost: float, ideal_cost: float, ws_cost: float | None = None) -> None:
    out["price_official"] = cost_gap(official_cost, ideal_cost)
    if ws_cost is not None:
        out["price_vs_wait_and_see"] = cost_gap(official_cost, ws_cost)


def evaluate_multiday(
    name: str,
    official_key: str,
    js: dict,
    xlsx_key: str,
    adjusted: bool,
    data: dict,
    perfect: dict,
    perfect_case: str,
    price_src: str,
    s0_hint: float,
    do_rebuild: bool,
    do_sens: bool,
):
    days = eval_days()
    att1, att2, att4, idx = data["att1"], data["att2"], data["att4"], data["idx"]
    if price_src == "att1":
        prices = att1["price"]
    else:
        prices = att4["price"]
    official = official_metrics_block(js, official_key)
    hinted = js.get("xlsx")
    xlsx_path = find_xlsx(xlsx_key, hinted)
    pack = load_strategy_xlsx(xlsx_path, adjusted=adjusted) if xlsx_path else None
    s0 = _s0_from_xlsx(pack, s0_hint) if pack else s0_hint
    rec = {}
    if do_rebuild and pack and pack["g"]:
        missing = [d for d in days if d not in pack["g"]]
        if missing:
            print(f"{name} 策略表缺 {len(missing)} 天，仅评价能对上的日期")
        use_days = [d for d in days if d in pack["g"]]
        g0_map = pack["g0"] if adjusted else None
        rec = reconstruct_year(
            use_days,
            prices,
            att2["load"],
            att2["pv"],
            pack["g"],
            idx,
            s0,
            g0_map=g0_map,
            cost_fn=_p3.cost_natural if adjusted else None,
            label=name,
        )
        days = use_days
    traces = summarize_traces(rec, days, xlsx_e=None if pack is None else pack["e_daily"])
    if not rec and pack and pack["cd"]:
        # 无逐时还原时，至少用表内充放电估计储能损耗
        charge = float(sum(pack["cd"].get(d, {}).get("charge", 0.0) for d in days))
        discharge = float(sum(pack["cd"].get(d, {}).get("discharge", 0.0) for d in days))
        from eval_lib import storage_loss

        traces["charge_kwh"] = charge
        traces["discharge_kwh"] = discharge
        traces["storage_loss_kwh"] = storage_loss(charge, discharge)
    ideal = _ideal_of(perfect, perfect_case)
    official_cost = float(official.get("cost", traces["cost_yuan"] or 0.0))
    ws_cost = None
    if "WS" in js.get("metrics", {}):
        ws_cost = float(js["metrics"]["WS"]["cost"])
    elif name == "problem3":
        ws_cost = float(load_json(JSON_NAMES["p2"])["metrics"]["WS"]["cost"])
    elif name == "problem4_3":
        ws_cost = float(load_json(JSON_NAMES["p42"])["metrics"]["WS"]["cost"])
    out = {
        "name": name,
        "official_strategy": official_key,
        "xlsx": None if pack is None else pack["path"],
        "reconstructed_days": len(rec),
        "metrics_from_json": official,
        "traces": {k: v for k, v in traces.items() if not str(k).startswith("daily_")},
        "emergency_source": "xlsx_and_or_rebuild" if pack or rec else "json_only",
    }
    _attach_json_price(out, official_cost, ideal, ws_cost)
    if traces["cost_yuan"]:
        out["price_reconstructed"] = cost_gap(traces["cost_yuan"], ideal)
    if not traces["emergency"].get("slot_rate") and official.get("emergency_slot_rate") is not None:
        out["traces"]["emergency"]["slot_rate"] = float(official["emergency_slot_rate"])
    if not traces["emergency"].get("day_rate") and official.get("emergency_days"):
        out["traces"]["emergency"]["day_rate"] = float(official["emergency_days"]) / len(eval_days())
        out["traces"]["emergency"]["emergency_days"] = int(official["emergency_days"])
    if official.get("emergency_kwh") is not None and not traces["emergency_kwh"]:
        out["traces"]["emergency_kwh"] = float(official["emergency_kwh"])

    sens = None
    if do_sens and rec:
        sens = stress_fixed_plan(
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
        )
    out["sensitivity"] = sens
    pcase = perfect["daily"].get(perfect_case, {})
    if rec:
        write_daily_csv(VALUE_DIR / f"daily_{name}.csv", days, rec, pcase)
        out["daily_csv"] = str(VALUE_DIR / f"daily_{name}.csv")
        extra = []
        for d in days:
            pc = pcase.get(d.isoformat(), {}).get("cost")
            extra.append((rec[d]["cost"] - pc) if pc is not None else np.nan)
        out["daily_extra_cost"] = [None if np.isnan(x) else float(x) for x in extra]
        out["_plot_daily_e"] = traces["daily_emergency_kwh"]
        out["_plot_daily_extra"] = extra
    return out


def _md_pct(x, digits=2) -> str:
    return f"{x:.{digits}f}"


def write_report(bundle: dict) -> None:
    p1, p2, p3, p42, p43 = (bundle[k] for k in ("problem1", "problem2", "problem3", "problem4_2", "problem4_3"))
    lines = [
        "# 四个问题运行效果评价",
        "",
        "评价期：问题 1 为附件 1 代表日；问题 2–4 为 2025-02-01 至 2025-12-31（334 天）。",
        "完全信息下界来自 `results/perfect_outputs`：在优化期初即已知该期内全部实况负载、光伏和适用电价，且允许跨日连续储电。",
        "问题 2/4-2 的官方策略为随机规划（RP）；问题 3/4-3 的官方策略为自适应滚动（dma_roll / C）。",
        "",
        "## 1. 价格",
        "",
        "| 问题 | 实际总费用/元 | 完全信息下界/元 | 额外费用/元 | 额外比例/% | 相对事后最优/元 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def row(tag, block):
        pr = block.get("price_official") or block.get("price")
        ws = block.get("price_vs_wait_and_see")
        extra_ws = f"{ws['extra_yuan']:.2f}" if ws else "—"
        return (
            f"| {tag} | {pr['actual_yuan']:.2f} | {pr['ideal_yuan']:.2f} | "
            f"{pr['extra_yuan']:.2f} | {_md_pct(pr['extra_pct'])} | {extra_ws} |"
        )

    lines += [
        row("问题1", p1),
        row("问题2", p2),
        row("问题3", p3),
        row("问题4-2", p42),
        row("问题4-3", p43),
        "",
        "问题 1 本身就是已知全天信息的优化，因此与完全信息下界一致。问题 2–4 的额外费用主要来自预测误差、合同刚性和无法预知未来多日轨迹。",
        "",
        "## 2. 紧急购电",
        "",
        "| 问题 | 日期率/% | 时段率/% | P95/kWh | 最大值/kWh | CVaR0.95/kWh | 总量/kWh |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def em_row(tag, block):
        em = (block.get("traces") or {}).get("emergency") or block.get("emergency") or {}
        tot = (block.get("traces") or {}).get("emergency_kwh")
        if tot is None:
            tot = em.get("emergency_kwh", 0.0)
        slot = em.get("slot_rate")
        slot_s = "—" if slot is None else f"{100 * slot:.3f}"
        p95 = em.get("p95")
        mx = em.get("max")
        cvar = em.get("cvar95")

        def fmt(v):
            return "—" if v is None else f"{v:.2f}"

        return (
            f"| {tag} | {100 * float(em.get('day_rate') or 0):.2f} | {slot_s} | "
            f"{fmt(p95)} | {fmt(mx)} | {fmt(cvar)} | {float(tot):.2f} |"
        )

    lines += [
        em_row("问题1", p1),
        em_row("问题2", p2),
        em_row("问题3", p3),
        em_row("问题4-2", p42),
        em_row("问题4-3", p43),
        "",
        "- 日期率：出现紧急购电的天数 / 评价天数。",
        "- 时段率：紧急购电时段数 /（天数 × 144）。",
        "- P95：95% 的日期紧急购电量不超过该值。",
        "- 最大值：全年最严重一天的紧急购电量。",
        "- CVaR0.95：最严重 5% 日期的日均紧急购电量。",
        "",
        "## 3. 浪费",
        "",
        "| 问题 | 弃光/kWh | 弃光率/% | 储能损耗/kWh | 损耗占吞吐/% |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    def waste_row(tag, block):
        w = block.get("waste") or block.get("traces") or {}
        cur = float(w.get("pv_curtail_kwh") or 0.0)
        rate = float(w.get("pv_curtail_rate") or 0.0)
        loss = float(w.get("storage_loss_kwh") or 0.0)
        thr = float(w.get("storage_loss_vs_throughput") or 0.0)
        return f"| {tag} | {cur:.2f} | {100 * rate:.3f} | {loss:.2f} | {100 * thr:.2f} |"

    lines += [
        waste_row("问题1", p1),
        waste_row("问题2", p2),
        waste_row("问题3", p3),
        waste_row("问题4-2", p42),
        waste_row("问题4-3", p43),
        "",
        "弃光是可用光伏电量减去实际消纳；储能损耗按 $\\eta=0.9$ 计为 $c(1-\\eta)+d(1/\\eta-1)$。",
        "",
        "## 4. 预测效果",
        "",
    ]
    fc = bundle["forecast"]
    lines += [
        "| 对象 | 每次预测 MAE | 日均电量偏离 | 日均时段 MAE | 相对 MAE |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    def fc_row(tag, blk, unit_note=""):
        if not blk:
            return None
        return (
            f"| {tag} | {blk['slot_mae']:.4f}{unit_note} | {blk['daily_energy_mae']:.2f} | "
            f"{blk['daily_mean_slot_mae']:.4f} | {blk['rel_mae']:.4f} |"
        )

    if fc.get("p2"):
        lines.append(fc_row("问题2 负载/kW", fc["p2"]["load"]))
        lines.append(fc_row("问题2 光伏/kW", fc["p2"]["pv"]))
    if fc.get("p3"):
        lines.append(fc_row("问题3 负载/kW", fc["p3"]["load_hist"]))
        lines.append(fc_row("问题3 历史光伏/kW", fc["p3"]["pv_hist"]))
        lines.append(fc_row("问题3 0:00官方预报/kW", fc["p3"]["pv_official_0am"]))
        lines.append(fc_row("问题3 融合光伏/kW", fc["p3"]["pv_fused_0am"]))
        iss = fc["p3"].get("official_issue_slot_mae") or {}
        if iss:
            lines.append("")
            lines.append(
                "附件3各发布时间白天时段 MAE（kW）："
                + "，".join([f"{h}:00 为 {v:.2f}" for h, v in iss.items() if v is not None])
                + "。"
            )
    if fc.get("p4") and fc["p4"].get("load"):
        lines.append(fc_row("问题4 负载/kW", fc["p4"]["load"]))
        lines.append(fc_row("问题4 光伏/kW", fc["p4"]["pv"]))
        lines.append(fc_row("问题4 电价/(元/kWh)", fc["p4"]["price"]))
    lines += [
        "",
        "每次预测平均偏离量对应全部 10 分钟点的 MAE；日均偏离量对应每天预测电量与实况电量之差的绝对值再对日平均。",
        "",
        "## 5. 敏感性分析",
        "",
        "除问题 1 外，敏感性都保持原购电计划不变，只改变实况后重新结算，用来看策略本身稳不稳。",
        "问题 1 同时给出重新优化和固定原计划两种口径。",
        "",
    ]

    def sens_table(title, scenarios, labels):
        if not scenarios:
            return [f"### {title}", "", "缺少逐日购电计划，未能做扰动结算。", ""]
        out = [
            f"### {title}",
            "",
            "| 情景 | 总费用/元 | 费用变化/% | 紧急购电/kWh | 紧急购电变化/kWh |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for k, lab in labels.items():
            if k not in scenarios:
                continue
            s = scenarios[k]
            dlt = s.get("d_cost_pct")
            dem = s.get("d_emergency_kwh")
            out.append(
                f"| {lab} | {s['cost_yuan']:.2f} | "
                f"{'0.00' if dlt is None else f'{dlt:.2f}'} | {s['emergency_kwh']:.2f} | "
                f"{'0.00' if dem is None else f'{dem:.2f}'} |"
            )
        out.append("")
        return out

    from eval_sensitivity import SCENARIO_LABELS

    if p1.get("sensitivity"):
        lines += sens_table("问题1 重新优化", p1["sensitivity"]["reoptimize"], SCENARIO_LABELS)
        lines += sens_table("问题1 固定原计划", p1["sensitivity"]["fixed_plan"], SCENARIO_LABELS)
    for tag, block in (("问题2", p2), ("问题3", p3), ("问题4-2", p42), ("问题4-3", p43)):
        sens = block.get("sensitivity") or {}
        lines += sens_table(tag, sens.get("scenarios"), SCENARIO_LABELS)
        if sens.get("cloudy_windows"):
            lines.append("连续阴天窗口：" + "；".join(["~".join(w) for w in sens["cloudy_windows"]]))
            lines.append("")

    lines += [
        "## 6. 文件说明",
        "",
        "- `summary.json`：全部汇总数值",
        "- `problem*_value.json`：分问题明细",
        "- `daily_*.csv`：还原后的逐日费用、紧急购电、弃光和储能损耗",
        "- `figures/*.pdf`：论文可用评价图",
        "",
    ]
    (VALUE_DIR / "VALUE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="评价四个问题的官方策略")
    parser.add_argument("--skip-rebuild", action="store_true", help="不根据策略表重新结算逐日轨迹")
    parser.add_argument("--skip-forecast", action="store_true")
    parser.add_argument("--skip-sensitivity", action="store_true")
    args = parser.parse_args()

    VALUE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("读取附件与已有结果")
    data = load_attachments()
    perfect = load_perfect()
    p1_js = load_json(JSON_NAMES["p1"])
    p2_js = load_json(JSON_NAMES["p2"])
    p3_js = load_json(JSON_NAMES["p3"])
    p42_js = load_json(JSON_NAMES["p42"])
    p43_js = load_json(JSON_NAMES["p43"])

    print("评价问题1")
    p1 = eval_problem1(p1_js, perfect)
    if not args.skip_sensitivity:
        arr = p1["arrays"]
        p1["sensitivity"] = stress_problem1(arr["price"], arr["load"], arr["pv"], arr["g"])
    p1_out = {k: v for k, v in p1.items() if k != "arrays"}

    print("评价问题2")
    p2 = evaluate_multiday(
        "problem2",
        "RP",
        p2_js,
        "p2",
        False,
        data,
        perfect,
        "q23_feb_dec_continuous",
        "att1",
        float(p2_js.get("s_feb1_start", E_INIT)),
        not args.skip_rebuild,
        not args.skip_sensitivity,
    )
    print("评价问题3")
    p3 = evaluate_multiday(
        "problem3",
        "dma_roll",
        p3_js,
        "p3",
        True,
        data,
        perfect,
        "q23_feb_dec_continuous",
        "att1",
        float(p3_js.get("s_feb1", E_INIT)),
        not args.skip_rebuild,
        not args.skip_sensitivity,
    )
    print("评价问题4-2")
    p42 = evaluate_multiday(
        "problem4_2",
        "RP",
        p42_js,
        "p42",
        False,
        data,
        perfect,
        "q4_feb_dec_continuous",
        "att4",
        E_INIT,
        not args.skip_rebuild,
        not args.skip_sensitivity,
    )
    print("评价问题4-3")
    p43 = evaluate_multiday(
        "problem4_3",
        "C",
        p43_js,
        "p43",
        True,
        data,
        perfect,
        "q4_feb_dec_continuous",
        "att4",
        E_INIT,
        not args.skip_rebuild,
        not args.skip_sensitivity,
    )

    forecast = {}
    if not args.skip_forecast:
        forecast["p2"] = eval_problem2_forecast(data)
        forecast["p3"] = eval_problem3_forecast(data)
        forecast["p4"] = eval_problem4_forecast(data)

    bundle = {
        "period": "2025-02-01 至 2025-12-31",
        "problem1": p1_out,
        "problem2": p2,
        "problem3": p3,
        "problem4_2": p42,
        "problem4_3": p43,
        "forecast": forecast,
    }

    cost_rows = []
    em_rows = []
    waste_rows = []
    for tag, block in (
        ("问题1", p1_out),
        ("问题2", p2),
        ("问题3", p3),
        ("问题4-2", p42),
        ("问题4-3", p43),
    ):
        pr = block.get("price_official") or block.get("price")
        cost_rows.append({"name": tag, "actual": pr["actual_yuan"], "ideal": pr["ideal_yuan"]})
        em = (block.get("traces") or {}).get("emergency") or block.get("emergency") or {}
        if em.get("p95") is not None:
            em_rows.append({"name": tag, "p95": em["p95"], "cvar": em["cvar95"], "max": em["max"]})
        w = block.get("waste") or block.get("traces") or {}
        waste_rows.append(
            {
                "name": tag,
                "curtail": float(w.get("pv_curtail_kwh") or 0.0),
                "loss": float(w.get("storage_loss_kwh") or 0.0),
            }
        )

    plot_cost_vs_perfect(cost_rows)
    if em_rows:
        plot_emergency_tails(em_rows)
    plot_waste(waste_rows)
    fc_bars = []
    if forecast.get("p2"):
        fc_bars += [
            {"label": "问2负载", "mae": forecast["p2"]["load"]["slot_mae"]},
            {"label": "问2光伏", "mae": forecast["p2"]["pv"]["slot_mae"]},
        ]
    if forecast.get("p3"):
        fc_bars += [
            {"label": "问3官方光伏", "mae": forecast["p3"]["pv_official_0am"]["slot_mae"]},
            {"label": "问3融合光伏", "mae": forecast["p3"]["pv_fused_0am"]["slot_mae"]},
        ]
    if forecast.get("p4") and forecast["p4"].get("price"):
        fc_bars.append({"label": "问4电价×1000", "mae": 1000 * forecast["p4"]["price"]["slot_mae"]})
    if fc_bars:
        plot_forecast_mae(fc_bars)

    if p1_out.get("sensitivity"):
        plot_sensitivity("问题1", p1_out["sensitivity"]["reoptimize"], p1_out["sensitivity"]["labels"], "fig_value_sens_p1")
    for tag, block, stem in (
        ("问题2", p2, "fig_value_sens_p2"),
        ("问题3", p3, "fig_value_sens_p3"),
        ("问题4-2", p42, "fig_value_sens_p42"),
        ("问题4-3", p43, "fig_value_sens_p43"),
    ):
        if block.get("sensitivity"):
            plot_sensitivity(tag, block["sensitivity"]["scenarios"], block["sensitivity"]["labels"], stem)
        if block.get("_plot_daily_e"):
            plot_daily_emergency(eval_days(), block["_plot_daily_e"], stem.replace("sens", "emergency"))
        extra = block.get("_plot_daily_extra")
        if extra:
            plot_daily_regret(eval_days(), extra, stem.replace("sens", "regret"))

    # 绘图用的超大数组不进 JSON
    for block in (p2, p3, p42, p43):
        block.pop("_plot_daily_e", None)
        block.pop("_plot_daily_extra", None)

    dump_json(VALUE_DIR / "problem1_value.json", p1_out)
    dump_json(VALUE_DIR / "problem2_value.json", p2)
    dump_json(VALUE_DIR / "problem3_value.json", p3)
    dump_json(VALUE_DIR / "problem4_2_value.json", p42)
    dump_json(VALUE_DIR / "problem4_3_value.json", p43)
    dump_json(VALUE_DIR / "forecast_value.json", forecast)
    dump_json(VALUE_DIR / "summary.json", bundle)
    write_report(bundle)
    print("评价结果已写入", VALUE_DIR)


if __name__ == "__main__":
    main()
