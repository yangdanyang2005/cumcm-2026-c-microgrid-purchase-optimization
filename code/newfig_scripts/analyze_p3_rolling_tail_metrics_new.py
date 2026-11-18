"""只读重算动态融合仅 0 点与动态融合滚动的补购、费用尾部指标。

运行：python -B code/newfig_scripts/analyze_p3_rolling_tail_metrics_new.py
可选：--traces PATH 指定既有 traces_new.npz；不调用原模型或任何工作流。
依赖：Python >= 3.10、numpy >= 1.22。

默认分析上一轮重算的 2025-02-01 至 2025-12-31 全部 334 天，包含
零紧急购电日。P95/P99 使用线性插值；经验 CVaR95/CVaR99 分别使用
最高 ceil(n*0.05)/ceil(n*0.01) 天的均值（334 天对应 17/4 天）。
这属于同次回测上的探索性描述，极端 1% 只有 4 天，不能替代独立验证。

仅在脚本目录下创建 p3_tail_metrics_<时间戳>_new 新目录，输出 CSV/JSON，
不覆盖已有文件、不生成图片，不修改 tex、data、results 或原模型。
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import math
import os
import platform
from datetime import datetime
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRACES = SCRIPT_DIR / "p3_dma_comparison_20260913_143846_811468_new" / "traces_new.npz"
STRATEGIES = ("dma_static", "dma_roll")
LABELS = {"dma_static": "动态融合仅0点", "dma_roll": "动态融合并滚动"}
EPSILON_KWH = 1e-6
SLOTS_PER_DAY = 144
MINUTES_PER_SLOT = 10


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install_write_guard(output_dir: Path) -> None:
    """后续所有写操作必须在本次新输出目录内。"""
    def check_path(path):
        if isinstance(path, int):
            return
        target = Path(os.fsdecode(path)).resolve()
        if not target.is_relative_to(output_dir):
            raise PermissionError(f"禁止向本次输出目录以外写入：{target}")

    def hook(event, args):
        if event == "open":
            path, mode, flags = args
            writing = isinstance(mode, str) and any(c in mode for c in "wax+")
            writing = writing or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
            if writing:
                check_path(path)
        elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.utime"}:
            check_path(args[0])
        elif event in {"os.rename", "os.link", "os.symlink"}:
            check_path(args[0])
            check_path(args[1])

    sys.addaudithook(hook)


def top_tail(values: np.ndarray, dates: list[str], tail_percent: int) -> dict:
    # 整数算术精确计算 ceil(n * tail_percent / 100)，避免浮点取整误差。
    count = (len(values) * tail_percent + 99) // 100
    order = np.argsort(-values, kind="stable")
    selected = order[:count]
    return {
        "tail_percent_requested": tail_percent,
        "n_days_selected": count,
        "actual_fraction_selected": count / len(values),
        "mean": float(values[selected].mean()),
        "sort_rule": "按值降序；相等时按原日期顺序；取前 ceil(n*tail_percent/100) 天",
        "selected_days": [
            {"rank_descending_1based": rank + 1, "date": dates[int(index)], "value": float(values[index])}
            for rank, index in enumerate(selected)
        ],
    }


def quantile_audit(values: np.ndarray, dates: list[str], q: float) -> dict:
    order = np.argsort(values, kind="stable")
    position = (len(values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    value = float(np.quantile(values, q, method="linear"))
    reconstructed = float((1 - weight) * values[order[lower]] + weight * values[order[upper]])
    if not math.isclose(value, reconstructed, rel_tol=1e-12, abs_tol=1e-9):
        raise ValueError("分位数审计重建失败")
    return {
        "q": q, "method": "linear", "value": value,
        "interpolated_position_0based": position, "weight_of_upper": weight,
        "lower_rank_1based": lower + 1, "upper_rank_1based": upper + 1,
        "lower_value": float(values[order[lower]]), "upper_value": float(values[order[upper]]),
        "lower_date": dates[int(order[lower])], "upper_date": dates[int(order[upper])],
    }


def longest_runs(mask: np.ndarray) -> dict:
    """返回全部并列最长真值段，端点为从零开始的闭区间。"""
    mask = np.asarray(mask, dtype=bool).ravel()
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends_exclusive = np.flatnonzero(changes == -1)
    lengths = ends_exclusive - starts
    maximum = int(lengths.max()) if len(lengths) else 0
    return {
        "length": maximum,
        "intervals_0based_inclusive": [
            [int(start), int(end) - 1]
            for start, end, length in zip(starts, ends_exclusive, lengths)
            if int(length) == maximum
        ],
    }


def slot_start_label(flat_index: int, dates: list[str]) -> str:
    day_index, slot_index = divmod(flat_index, SLOTS_PER_DAY)
    minutes = slot_index * MINUTES_PER_SLOT
    return f"{dates[day_index]} {minutes // 60:02d}:{minutes % 60:02d}"


def analyze_strategy(e: np.ndarray, cost: np.ndarray, dates: list[str]) -> tuple[dict, dict, np.ndarray]:
    daily = e.sum(axis=1)
    p95 = quantile_audit(daily, dates, .95)
    p99 = quantile_audit(daily, dates, .99)
    cvar95 = top_tail(daily, dates, 5)
    cvar99 = top_tail(daily, dates, 1)
    cost_cvar95 = top_tail(cost, dates, 5)
    slot_runs = longest_runs(e > EPSILON_KWH)
    slot_runs["start_and_last_slot_start"] = [
        [slot_start_label(start, dates), slot_start_label(end, dates)]
        for start, end in slot_runs["intervals_0based_inclusive"]
    ]
    day_runs = longest_runs(daily > EPSILON_KWH)
    day_runs["start_and_end_dates_inclusive"] = [
        [dates[start], dates[end]] for start, end in day_runs["intervals_0based_inclusive"]
    ]
    max_within_day = max(longest_runs(row > EPSILON_KWH)["length"] for row in e)
    metrics = {
        "emergency_total_kwh": float(daily.sum()),
        "emergency_days": int((daily > EPSILON_KWH).sum()),
        "emergency_day_rate_pct": float((daily > EPSILON_KWH).mean() * 100),
        "emergency_slots": int((e > EPSILON_KWH).sum()),
        "emergency_slot_rate_pct": float((e > EPSILON_KWH).mean() * 100),
        "emergency_daily_p95_kwh": p95["value"],
        "emergency_daily_p99_kwh": p99["value"],
        "emergency_daily_max_kwh": float(daily.max()),
        "emergency_daily_cvar95_kwh": cvar95["mean"],
        "emergency_daily_cvar99_kwh": cvar99["mean"],
        "longest_emergency_slots_across_days": slot_runs["length"],
        "longest_emergency_slots_within_day": max_within_day,
        "longest_emergency_minutes_across_days": slot_runs["length"] * MINUTES_PER_SLOT,
        "longest_emergency_days": day_runs["length"],
        "emergency_days_gt5000_kwh": int((daily > 5000).sum()),
        "emergency_days_gt10000_kwh": int((daily > 10000).sum()),
        "total_cost_yuan": float(cost.sum()),
        "daily_cost_max_yuan": float(cost.max()),
        "daily_cost_cvar95_yuan": cost_cvar95["mean"],
    }
    audit = {
        "emergency_daily_p95": p95, "emergency_daily_p99": p99,
        "emergency_daily_cvar95": cvar95, "emergency_daily_cvar99": cvar99,
        "daily_cost_cvar95": cost_cvar95,
        "emergency_daily_max_dates": [dates[i] for i in np.flatnonzero(daily == daily.max())],
        "daily_cost_max_dates": [dates[i] for i in np.flatnonzero(cost == cost.max())],
        "longest_emergency_slots_across_days": slot_runs,
        "longest_emergency_days": day_runs,
        "days_gt5000_kwh": [dates[i] for i in np.flatnonzero(daily > 5000)],
        "days_gt10000_kwh": [dates[i] for i in np.flatnonzero(daily > 10000)],
    }
    return metrics, audit, daily


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES,
                        help="既有 traces_new.npz 路径；仅只读，不运行原模型")
    args = parser.parse_args()
    traces_path = args.traces.resolve(strict=True)
    input_hash = sha256(traces_path)
    with np.load(traces_path, allow_pickle=False) as archive:
        dates = [str(value) for value in archive["dates"]]
        series = {name: {key: archive[f"{name}__{key}"].copy() for key in ("e", "cost")}
                  for name in STRATEGIES}
    if not dates:
        raise ValueError("日期序列为空")
    parsed_dates = np.array(dates, dtype="datetime64[D]")
    if np.any(np.isnat(parsed_dates)) or np.any(np.diff(parsed_dates) != np.timedelta64(1, "D")):
        raise ValueError("日期必须按先后连续排列，才能计算连续日期/时段")
    for name, data in series.items():
        if data["e"].shape != (len(dates), SLOTS_PER_DAY) or data["cost"].shape != (len(dates),):
            raise ValueError(f"{name} 维度错误，应为(n_days,144)电量和(n_days,)日费用")
        if not all(np.isfinite(value).all() for value in data.values()):
            raise ValueError(f"{name} 存在非有限值")
        if data["e"].min() < -EPSILON_KWH:
            raise ValueError(f"{name} 存在显著负紧急购电量")

    metrics, audits, daily_values = {}, {}, {}
    for name in STRATEGIES:
        metrics[name], audits[name], daily_values[name] = analyze_strategy(
            series[name]["e"], series[name]["cost"], dates)
    comparison = []
    for key, static in metrics["dma_static"].items():
        rolling = metrics["dma_roll"][key]
        difference = rolling - static
        comparison.append({
            "metric": key, "dma_static": static, "dma_roll": rolling,
            "rolling_minus_static": difference,
            "rolling_relative_change_pct": (difference / static * 100) if static else None,
            "lower_is_better": True,
            "rolling_result": "持平" if difference == 0 else ("更低" if difference < 0 else "更高"),
        })
    daily_rows, ranked_rows = [], []
    for name in STRATEGIES:
        for index, date in enumerate(dates):
            daily_rows.append({
                "strategy": name, "date": date,
                "emergency_kwh": float(daily_values[name][index]),
                "emergency_slots": int((series[name]["e"][index] > EPSILON_KWH).sum()),
                "daily_cost_yuan": float(series[name]["cost"][index]),
            })
        for kind, values in (("emergency_kwh", daily_values[name]),
                             ("daily_cost_yuan", series[name]["cost"])):
            for rank, index in enumerate(np.argsort(-values, kind="stable"), 1):
                ranked_rows.append({"strategy": name, "quantity": kind,
                                    "rank_descending_1based": rank, "date": dates[int(index)],
                                    "value": float(values[index])})
    if sha256(traces_path) != input_hash:
        raise RuntimeError("计算期间输入文件发生变化，停止输出")
    metadata = {
        "input_path": str(traces_path), "input_sha256": input_hash,
        "script_path": str(Path(__file__).resolve()), "script_sha256": sha256(Path(__file__).resolve()),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "evaluation_start": dates[0], "evaluation_end": dates[-1], "n_days": len(dates),
        "all_days_including_zero_emergency": True, "slots_per_day": SLOTS_PER_DAY,
        "minutes_per_slot": MINUTES_PER_SLOT, "e_unit": "kWh per slot; directly summed, no extra 1/6 factor",
        "cost_unit": "yuan per day; directly uses supplied trace costs",
        "positive_emergency_threshold_kwh": EPSILON_KWH,
        "quantile_method": "numpy.quantile, method='linear'; position=(n-1)*q in ascending order",
        "cvar_method": "highest ceil(n*tail_percent/100) daily values averaged; empirical worst-day mean",
        "continuous_slots_definition": "concatenate all dates, count consecutive slots with e > 1e-6 kWh",
        "continuous_days_definition": "consecutive dates with sum(e) > 1e-6 kWh",
        "threshold_days_definition": "strictly >5000 / >10000 kWh; equal values excluded; fixed thresholds",
        "relative_change_definition": "100*(rolling-static)/static; negative means smaller; percent-rate absolute differences are percentage points",
        "strategy_labels": LABELS,
        "limitations": [
            "同次回测上的探索性描述性分析；未运行新方案，也未进行独立年份验证或统计显著性检验。",
            f"最高1%对应 ceil({len(dates)}*0.01)={(len(dates)+99)//100} 天；334天时仅4天，应与P95/CVaR95成组解读。",
            "同时输出全部预先列出的有利、不利和持平指标，不按结果筛选阈值或季节。",
            "此输入为上一轮重算轨迹，与旧汇总的小幅差异沿用，不调整或覆盖原结果。",
            "尾部均值按各方案自己的最严重日期选取，不要求两方案选中相同日期。",
        ],
    }
    output_dir = SCRIPT_DIR / f"p3_tail_metrics_{datetime.now():%Y%m%d_%H%M%S_%f}_new"
    output_dir.mkdir(exist_ok=False)
    install_write_guard(output_dir)
    with (output_dir / "summary_new.json").open("x", encoding="utf-8") as stream:
        json.dump({"metadata": metadata, "metrics": metrics, "comparison": comparison, "audit": audits},
                  stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    write_csv(output_dir / "comparison_new.csv", comparison)
    write_csv(output_dir / "daily_new.csv", daily_rows)
    write_csv(output_dir / "ranked_daily_new.csv", ranked_rows)
    print(f"Output: {output_dir}")
    print(f"Input SHA256: {input_hash}")
    print(f"Days: {len(dates)} (zero-emergency days included)")
    print("metric | dma_static | dma_roll | change_pct")
    for row in comparison:
        change = row["rolling_relative_change_pct"]
        change_text = "NA" if change is None else f"{change:+.6f}%"
        print(f"{row['metric']} | {row['dma_static']:.6f} | {row['dma_roll']:.6f} | {change_text}")


if __name__ == "__main__":
    main()
