"""仅输出 P99、CVaR99、最坏日补购量的两策略对比，单位均为 kWh。

运行：python -B code/newfig_scripts/compare_p3_three_tail_metrics_new.py
依赖：Python >= 3.10，numpy >= 1.22；可用 --traces 指定同格式轨迹。

默认输入是上一轮重算保存的 p3_dma_comparison_20260913_143846_811468_new
中的 traces_new.npz。本脚本仅描述这份轨迹，不重新求解模型。
评价期：2025-02-01 至 2025-12-31，共 334 天，包含零紧急购电日。
日补购量为 144 个时段电量直接求和（e 已是 kWh，不再乘 1/6）。
P99 使用线性插值；CVaR99 是最严重 ceil(334*0.01)=4 天的平均值；
最坏日补购量取日合计最大值。三项均越低越好。

正常运行只向控制台输出三行指标及两列策略数值，不创建其他文件。
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import csv
from pathlib import Path

import numpy as np


DEFAULT_TRACES = (
    Path(__file__).resolve().parent
    / "p3_dma_comparison_20260913_143846_811468_new"
    / "traces_new.npz"
)


def three_metrics(emergency: np.ndarray) -> tuple[float, float, float]:
    if emergency.shape != (334, 144) or not np.isfinite(emergency).all():
        raise ValueError("紧急购电轨迹必须为334天×144时段，且所有数值有限")
    if emergency.min() < -1e-6:
        raise ValueError("紧急购电轨迹存在负值")
    daily = emergency.sum(axis=1)
    worst_count = (len(daily) + 99) // 100
    return (
        float(np.quantile(daily, 0.99, method="linear")),
        float(np.sort(daily)[-worst_count:].mean()),
        float(daily.max()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES)
    args = parser.parse_args()
    with np.load(args.traces.resolve(strict=True), allow_pickle=False) as archive:
        dates = archive["dates"].astype("datetime64[D]")
        expected = np.arange(np.datetime64("2025-02-01"), np.datetime64("2026-01-01"))
        if not np.array_equal(dates, expected):
            raise ValueError("评价期必须完整覆盖2025年2—12月的334天")
        static = three_metrics(archive["dma_static__e"])
        rolling = three_metrics(archive["dma_roll__e"])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["指标", "动态融合仅0点（kWh）", "动态融合并滚动（kWh）"])
    for label, zero_value, rolling_value in zip(("P99", "CVaR99", "最坏日补购量"), static, rolling):
        writer.writerow([label, f"{zero_value:.3f}", f"{rolling_value:.3f}"])


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
