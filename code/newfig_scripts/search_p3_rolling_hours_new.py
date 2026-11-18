"""独立测试原 DMA 模型的 6/12/18 点滚动时刻组合，不改原模型、数据或论文。

运行：python -B code/newfig_scripts/search_p3_rolling_hours_new.py --seed 2026
依赖与 compare_p3_dma_static_rolling_new.py 相同，并复用其只读模型加载与统计函数。

固定测试 7 个非空时刻子集与仅零点基准；每个方案从 1 月 1 日连续仿真。
每天聚类前使用 SeedSequence([seed, 日期序数])，使方案不依赖运行先后顺序。
这与原 main 连续消耗随机数的协议不同，属于新的同条件比较实验。
改变时刻也改变 DMA 日内更新次数，因此比较的是整体时刻配置。

2--9 月作为筛选期；10--12 月仅作冬季留出检验，期间 SOC/DMA 状态不中断。
按筛选期费用、日紧急 P95、弃光率分别选最小的非基准配置，去重后至多 3 个。
保存所有配置的全期/筛选期/留出期结果，不根据留出结果重新挑选。
输出仅在本脚本目录的新建时间戳子目录中，不绘图、不覆盖已有文件。
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import csv
from datetime import date, datetime
import importlib
import itertools
import json
from pathlib import Path
import time

import compare_p3_dma_static_rolling_new as base

np = base.np


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    started = time.monotonic()
    run = base.SCRIPT_DIR / f"p3_rolling_hours_{datetime.now():%Y%m%d_%H%M%S_%f}_new"
    run.mkdir(exist_ok=False)
    base.install_write_guard(run)
    hours_list = [()] + [c for n in (1, 2, 3) for c in itertools.combinations((6, 12, 18), n)]
    configurations = [("static" if not h else "h" + "_".join(map(str, h)), h) for h in hours_list]
    plan = {
        "seed": args.seed,
        "rng_protocol": "reset only clustering RNG each day using SeedSequence([seed, date.toordinal()]); preserve SOC and DMA state",
        "configurations": {k: list(h) for k, h in configurations},
        "screening": ["2025-02-01", "2025-09-30"],
        "winter_holdout": ["2025-10-01", "2025-12-31"],
        "selection_metrics": ["cost", "emergency_p95_kwh", "pv_curtail_rate"],
        "selection_rule": "For each screening metric select the minimum among six alternative nonempty configurations; exclude static and existing h6_12_18; deduplicate. Never reselect on holdout.",
    }
    base.write_json(run / "search_plan_new.json", plan)
    sources = [base.ROOT / "data" / f"附件{i}.xlsx" for i in (1, 2, 3)]
    sources += [base.ROOT / "code" / f"{n}.py" for n in ("1", "2", "3", "utils", "lp_microgrid", "lp_stochastic")]
    sources += [Path(base.__file__), Path(__file__)]
    hashes = {str(p.relative_to(base.ROOT)): base.sha256(p) for p in sources}
    print(f"输出目录：{run}", flush=True)
    sys.path.insert(0, str(base.ROOT / "code"))
    base.load_compute_module("1")
    p2 = base.load_compute_module("2")
    p3 = base.load_compute_module("3")
    utils = importlib.import_module("utils")
    utils.reset_runtime()
    att1, att2, att3 = p3.load_attachment1(), p3.load_attachment2(), p3.load_attachment3()
    fc_all = p3.interpolate_all(att3["forecast"], att2["dates"])
    print("预计算历史预测。", flush=True)
    preds = p3.precompute_preds(att2)
    days = list(p3.daterange(p3.DATE_FEB1, p3.DATE_END))
    all_days = list(p3.daterange(p3.DATE0, p3.DATE_END))
    masks = {"full": np.ones(len(days), dtype=bool),
             "screening": np.array([d < date(2025, 10, 1) for d in days]),
             "winter_holdout": np.array([d >= date(2025, 10, 1) for d in days])}
    assert [int(masks[k].sum()) for k in masks] == [334, 242, 92]
    cluster = p3.cluster_joint_scenarios
    results, rows, daily_rows = {}, [], []
    for key, hours in configurations:
        counter = [0]

        def paired_cluster(*a, **kw):
            today = all_days[counter[0]]
            p2.RNG = np.random.default_rng(np.random.SeedSequence([args.seed, today.toordinal()]))
            counter[0] += 1
            return cluster(*a, **kw)

        p3.cluster_joint_scenarios = paired_cluster
        print(f"开始 {key}：滚动时刻 {list(hours)}", flush=True)
        rec = p3.simulate_year(att1["price"], att2, fc_all, preds,
                              {"load": att1["load"], "pv": att1["pv"]}, list(hours), "dma", key)
        assert counter[0] == len(all_days)
        trace = base.pack_trace(rec, days, att2, utils.DT_H)
        result = {"hours": list(hours), "periods": {}}
        for period, mask in masks.items():
            subset = {k: v[mask] for k, v in trace.items()}
            metrics, daily, checks = base.calculate(subset, utils.RT.eta, utils.E_MIN, utils.E_MAX)
            emergency_days = subset["e"].sum(axis=1)
            tail_n = int(np.ceil(0.05 * len(emergency_days)))
            metrics["emergency_cvar95_kwh"] = float(np.sort(emergency_days)[-tail_n:].mean())
            metrics["emergency_max_kwh"] = float(emergency_days.max())
            result["periods"][period] = {"metrics": metrics, "checks": checks}
            rows.append({"configuration": key, "period": period, **metrics})
            if period == "full":
                for i, day in enumerate(days):
                    daily_rows.append({"configuration": key, "date": str(day), **{k: float(v[i]) for k, v in daily.items()}})
        results[key] = result
        base.write_json(run / f"{key}_metrics_new.json", result)
        with (run / f"{key}_traces_new.npz").open("xb") as f:
            np.savez_compressed(f, dates=np.array([str(d) for d in days]), eta=utils.RT.eta, **trace)
        m = result["periods"]["full"]["metrics"]
        print(f"完成 {key}: 费用={m['cost']:.2f}元, 弃光率={m['pv_curtail_rate']*100:.6f}%, 损耗率={m['storage_loss_vs_throughput']*100:.6f}%, P95={m['emergency_p95_kwh']:.3f}kWh", flush=True)
    p3.cluster_joint_scenarios = cluster

    candidates = [k for k, _ in configurations if k not in ("static", "h6_12_18")]
    selected = {}
    for metric in plan["selection_metrics"]:
        chosen = min(candidates, key=lambda k: (results[k]["periods"]["screening"]["metrics"][metric], k))
        selected.setdefault(chosen, []).append(metric)
    comparisons = []
    for key, _ in configurations:
        for period in masks:
            m = results[key]["periods"][period]["metrics"]
            for reference in ("static", "h6_12_18"):
                ref = results[reference]["periods"][period]["metrics"]
                for metric in ("cost", "emergency_p95_kwh", "pv_curtail_rate", "storage_loss_vs_throughput", "storage_loss_kwh", "emergency_cvar95_kwh"):
                    delta = m[metric] - ref[metric]
                    comparisons.append({"configuration": key, "period": period, "reference": reference, "metric": metric,
                                        "value": m[metric], "reference_value": ref[metric], "delta": delta,
                                        "relative_change_pct": 100 * delta / ref[metric] if ref[metric] else None})
    unchanged = hashes == {str(p.relative_to(base.ROOT)): base.sha256(p) for p in sources}
    checks_passed = unchanged and all(p["checks"]["passed"] for r in results.values() for p in r["periods"].values())
    report = {"plan": plan, "source_sha256": hashes,
              "versions": {"numpy": np.__version__, "scipy": base.scipy.__version__, "openpyxl": base.openpyxl.__version__},
              "configurations": results, "selected_on_screening_only": selected,
              "source_files_unchanged": unchanged, "checks_passed": checks_passed, "elapsed_seconds": time.monotonic()-started}
    base.write_json(run / "summary_new.json", report)
    for filename, items in (("all_metrics_new.csv", rows), ("all_comparisons_new.csv", comparisons), ("daily_metrics_new.csv", daily_rows)):
        with (run / filename).open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    print("\n仅按筛选期选择的候选：" + json.dumps(selected, ensure_ascii=False), flush=True)
    print(f"检查通过：{checks_passed}；耗时{report['elapsed_seconds']:.1f}秒；结果：{run}", flush=True)
    return 0 if checks_passed else 2


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
