"""对照两种随机协议下，仅0点与6/12/18点滚动的完整补购/费用指标。

python -B code/newfig_scripts/compare_p3_tail_protocols_new.py
可选参数：--legacy-traces PATH --paired-dir DIR。
只读既有轨迹，复用 analyze_p3_rolling_tail_metrics_new.py，不运行模型。
每次仅在脚本目录下新建 p3_tail_protocols_<时间戳>_new，保存 JSON/CSV。
不画图，不修改论文、原数据、模型、分析器或旧输出。
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import json
import platform
from datetime import datetime
from pathlib import Path

import numpy as np

import analyze_p3_rolling_tail_metrics_new as analyzer


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LEGACY = SCRIPT_DIR / "p3_dma_comparison_20260913_143846_811468_new" / "traces_new.npz"
DEFAULT_PAIRED = SCRIPT_DIR / "p3_rolling_hours_20260913_144652_719248_new"


def read_trace(path: Path, prefix: str = "") -> tuple[list[str], np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        dates = [str(value) for value in archive["dates"]]
        e = archive[f"{prefix}e"].copy()
        cost = archive[f"{prefix}cost"].copy()
    if not dates or e.shape != (len(dates), 144) or cost.shape != (len(dates),):
        raise ValueError(f"轨迹维度错误：{path}")
    parsed = np.array(dates, dtype="datetime64[D]")
    if np.any(np.isnat(parsed)) or np.any(np.diff(parsed) != np.timedelta64(1, "D")):
        raise ValueError(f"日期不连续或无效：{path}")
    if not np.isfinite(e).all() or not np.isfinite(cost).all() or e.min() < -analyzer.EPSILON_KWH:
        raise ValueError(f"轨迹存在无效值：{path}")
    return dates, e, cost


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-traces", type=Path, default=DEFAULT_LEGACY)
    parser.add_argument("--paired-dir", type=Path, default=DEFAULT_PAIRED)
    args = parser.parse_args()
    legacy_path = args.legacy_traces.resolve(strict=True)
    paired_dir = args.paired_dir.resolve(strict=True)
    paired_static = (paired_dir / "static_traces_new.npz").resolve(strict=True)
    paired_roll = (paired_dir / "h6_12_18_traces_new.npz").resolve(strict=True)
    input_paths = [legacy_path, paired_static, paired_roll]
    initial_hashes = {str(path): analyzer.sha256(path) for path in input_paths}
    datasets = {
        "legacy_shared_continuous_rng": {
            "dma_static": read_trace(legacy_path, "dma_static__"),
            "dma_roll": read_trace(legacy_path, "dma_roll__"),
        },
        "paired_daily_common_rng": {
            "dma_static": read_trace(paired_static),
            "dma_roll": read_trace(paired_roll),
        },
    }
    dates_reference = datasets["legacy_shared_continuous_rng"]["dma_static"][0]
    comparisons, results = [], {}
    for protocol, dataset in datasets.items():
        metrics, audits = {}, {}
        for strategy, (dates, e, cost) in dataset.items():
            if dates != dates_reference:
                raise ValueError("所有策略及随机协议的评价日期必须相同")
            metrics[strategy], audits[strategy], _ = analyzer.analyze_strategy(e, cost, dates)
        for key, static in metrics["dma_static"].items():
            rolling = metrics["dma_roll"][key]
            delta = rolling - static
            comparisons.append({
                "protocol": protocol, "metric": key,
                "dma_static": static, "dma_roll": rolling,
                "rolling_minus_static": delta,
                "rolling_relative_change_pct": delta / static * 100 if static else None,
                "lower_is_better": True,
                "rolling_result": "持平" if delta == 0 else ("更低" if delta < 0 else "更高"),
            })
        results[protocol] = {"metrics": metrics, "audit": audits}
    hashes_after = {str(path): analyzer.sha256(path) for path in input_paths}
    if initial_hashes != hashes_after:
        raise RuntimeError("输入文件在读取/计算期间改变，停止输出")
    metadata = {
        "input_sha256_before": initial_hashes, "input_sha256_after": hashes_after,
        "inputs_unchanged": True,
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": analyzer.sha256(Path(__file__).resolve()),
        "analyzer_path": str(Path(analyzer.__file__).resolve()),
        "analyzer_sha256": analyzer.sha256(Path(analyzer.__file__).resolve()),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "evaluation_start": dates_reference[0], "evaluation_end": dates_reference[-1],
        "n_days": len(dates_reference), "include_zero_emergency_days": True,
        "rolling_hours": [6, 12, 18], "baseline": "动态融合仅0点",
        "protocols": {
            "legacy_shared_continuous_rng": "旧复算：先滚动后仅0点，共享连续随机数流；不同调用次数可使两方案后续情景抽样不同。",
            "paired_daily_common_rng": "新对照：各方案使用同一按日期设定的种子协议；按日配对随机数以减弱方案调用顺序的影响。",
        },
        "definitions": {
            "emergency_unit": "e已经是各10分钟时段的kWh，逐日直接求和。",
            "quantile": "numpy.quantile(method='linear')，升序从零位置(n-1)*q处线性插值。",
            "cvar": "取各方案最高ceil(n*tail_percent/100)天均值，334天时CVaR95为17天、CVaR99为4天。",
            "positive_threshold": "时段e>1e-6 kWh；日期sum(e)>1e-6 kWh。",
            "continuous_slots": "日期按顺序串联，每日144个10分钟时段；另报告日内最长时段。",
            "fixed_threshold_days": "严格大于5000 / 10000 kWh的日期数，不含相等日期。",
            "cost": "直接采用轨迹中每日日总费用，单位元。",
            "comparison": "负相对变化表示滚动更低；所有指标低者优；比例指标绝对差为百分点。",
        },
        "limitations": [
            "两协议均为同一334天回测上的探索性描述，不是独立年份验证或多种子统计显著性检验。",
            "极端1%仅4天；应与P95、CVaR95、总费用和补购总量成组报告。",
            "不同随机协议的差异属于稳健性证据，不能只选旧协议中的有利结果。",
            "完整保留全部19项指标，每个随机协议均报告有利、不利及持平结果。",
            "本脚本只分析已保存轨迹，协议信息来自生成这些轨迹的实验设置，未重新求解。",
        ],
    }
    output_dir = SCRIPT_DIR / f"p3_tail_protocols_{datetime.now():%Y%m%d_%H%M%S_%f}_new"
    output_dir.mkdir(exist_ok=False)
    analyzer.install_write_guard(output_dir)
    with (output_dir / "summary_new.json").open("x", encoding="utf-8") as stream:
        json.dump({"metadata": metadata, "protocol_results": results, "comparison": comparisons},
                  stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    analyzer.write_csv(output_dir / "comparison_new.csv", comparisons)
    print(f"Output: {output_dir}")
    print("All input SHA256 hashes unchanged.")
    for row in comparisons:
        pct = row["rolling_relative_change_pct"]
        text = "NA" if pct is None else f"{pct:+.6f}%"
        print(f"{row['protocol']} | {row['metric']} | {row['dma_static']:.6f} | {row['dma_roll']:.6f} | {text}")


if __name__ == "__main__":
    main()
