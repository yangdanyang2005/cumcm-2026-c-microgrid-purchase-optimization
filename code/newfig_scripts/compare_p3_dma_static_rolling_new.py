"""重算问题三：动态融合仅 0 点 vs 动态融合并滚动（不修改论文或原结果）。

在项目根目录运行：
    python -B code/newfig_scripts/compare_p3_dma_static_rolling_new.py
依赖：Python >= 3.10、numpy、scipy、openpyxl（不需要 matplotlib）。

本脚本读取原模型的计算函数，绝不调用原 main/写表/绘图函数。
为免导入绘图库产生缓存，内存加载时仅去掉两个绘图 import；算法保持原样。
按 code/3.py 的原顺序：RNG=2026，先滚动再仅零点，共享连续随机数流。
两方案均从 2025-01-01、SOC=6000 kWh 开始运行，1 月为预热期；
评价 2025-02-01 至 2025-12-31 共 334 天（包含零紧急购电日）。

弃光率 = sum(可用光伏电量 - 实际使用光伏电量) / sum(可用光伏电量)。
储能损耗 = sum((1-eta)*c + (1/eta-1)*d)，c、d 已经是时段电量 kWh。
储能损耗率 = 储能损耗 / sum(c+d)，不等于固定往返损耗率 1-eta**2。
日紧急购电 P95 = quantile(sum(e, axis=时段), 0.95, method='linear')。

每次运行在本脚本目录下创建新的 p3_dma_comparison_<时间>_new 文件夹，
保存 JSON、逐日 CSV 和逐时段 NPZ，不覆盖旧输出，不生成任何图片。
输出包含输入/代码 SHA256、依赖版本、平衡检查、与原汇总的复现核对。
计算有效性与原汇总的一致性分开报告，差异不会被覆盖或修正。
加 --require-reference-match 时，旧汇总超出 0.1 元/kWh 容差即返回非零码。
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import ast
import csv
import hashlib
import importlib
import json
import os
from datetime import datetime
from pathlib import Path
import platform
import time
import types

# 避免多线程 BLAS 抢占；必须在导入 numpy/scipy 前设置。
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import scipy
import openpyxl

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
KEYS = ("g", "g0", "g_adj", "c", "d", "w", "e", "s")
LABELS = {"dma_static": "动态融合，仅0点", "dma_roll": "动态融合并滚动"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install_write_guard(output_dir):
    """阻止向本次输出目录以外写文件；实际输出另用 x/xb 防止覆盖。"""
    def check(path):
        if isinstance(path, int):  # stdout/stderr 等已打开的描述符
            return
        p = Path(os.fsdecode(path)).resolve()
        if not p.is_relative_to(output_dir):
            raise PermissionError(f"禁止写入本次输出目录之外：{p}")

    def hook(event, args):
        if event == "open":
            path, mode, flags = args
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+"))
            writing = writing or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
            if writing:
                check(path)
        elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.utime"):
            check(args[0])
        elif event in ("os.rename", "os.link", "os.symlink"):
            check(args[0])
            check(args[1])
    sys.addaudithook(hook)


def load_compute_module(name):
    """只跳过绘图 import；函数体、常量和随机数调用全部保留原文件。"""
    path = ROOT / "code" / f"{name}.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    tree.body = [
        node for node in tree.body
        if not (isinstance(node, ast.Import)
                and any(alias.name in {"mpl_backend", "matplotlib.pyplot"}
                        for alias in node.names))
    ]
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


def pack_trace(rec, days, att2, dt):
    index = {d: i for i, d in enumerate(att2["dates"])}
    ids = [index[d] for d in days]
    trace = {k: np.stack([rec[d][k] for d in days]) for k in KEYS}
    trace.update({
        "s0": np.array([rec[d]["s0"] for d in days]),
        "sT": np.array([rec[d]["sT"] for d in days]),
        "cost": np.array([rec[d]["cost"] for d in days]),
        "load_kwh": att2["load"][ids] * dt,
        "pv_available_kwh": np.maximum(att2["pv"][ids] * dt, 0.0),
    })
    return trace


def calculate(trace, eta, e_min, e_max):
    c, d = trace["c"], trace["d"]
    loss = (1 - eta) * c + (1 / eta - 1) * d
    curtail = trace["pv_available_kwh"] - trace["w"]
    emergency_day = trace["e"].sum(axis=1)
    soc_prev = np.concatenate([trace["s0"][:, None], trace["s"][:, :-1]], axis=1)
    residual = trace["g"] + trace["e"] + trace["w"] + d - c - trace["load_kwh"]
    soc_residual = trace["s"] - soc_prev - eta * c + d / eta
    checks = {
        "balance_max_abs_kwh": float(np.max(np.abs(residual))),
        "soc_dynamics_max_abs_kwh": float(np.max(np.abs(soc_residual))),
        "soc_continuity_max_abs_kwh": float(np.max(np.abs(trace["s0"][1:] - trace["sT"][:-1]))),
        "storage_loss_identity_abs_kwh": float(abs(loss.sum() - (c.sum() - d.sum() - (trace["sT"][-1] - trace["s0"][0])))),
        "pv_overuse_max_kwh": float(max(0, -curtail.min())),
        "soc_bounds_ok": bool(trace["s"].min() >= e_min - 1e-5 and trace["s"].max() <= e_max + 1e-5),
    }
    checks["passed"] = all(v < 1e-5 for k, v in checks.items() if k != "soc_bounds_ok") and checks["soc_bounds_ok"]
    metrics = {
        "n_days": int(len(emergency_day)),
        "pv_available_kwh": float(trace["pv_available_kwh"].sum()),
        "pv_curtail_kwh": float(curtail.sum()),
        "pv_curtail_rate": float(curtail.sum() / trace["pv_available_kwh"].sum()),
        "charge_kwh": float(c.sum()),
        "discharge_kwh": float(d.sum()),
        "storage_loss_kwh": float(loss.sum()),
        "storage_loss_vs_throughput": float(loss.sum() / (c.sum() + d.sum())),
        "storage_loss_vs_load": float(loss.sum() / trace["load_kwh"].sum()),
        "emergency_p95_kwh": float(np.quantile(emergency_day, 0.95, method="linear")),
        "emergency_kwh": float(emergency_day.sum()),
        "emergency_days": int(np.count_nonzero(emergency_day > 1e-6)),
        "plan_kwh": float(trace["g0"].sum()),
        "adj_kwh": float(trace["g_adj"].sum()),
        "cost": float(trace["cost"].sum()),
        "evaluation_start_soc_kwh": float(trace["s0"][0]),
        "evaluation_end_soc_kwh": float(trace["sT"][-1]),
    }
    daily = {"pv_available_kwh": trace["pv_available_kwh"].sum(axis=1),
             "pv_curtail_kwh": curtail.sum(axis=1), "charge_kwh": c.sum(axis=1),
             "discharge_kwh": d.sum(axis=1), "storage_loss_kwh": loss.sum(axis=1),
             "emergency_kwh": emergency_day, "s0_kwh": trace["s0"], "sT_kwh": trace["sT"]}
    return metrics, daily, checks


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-traces", type=Path, help="仅读已有 traces_new.npz，重新计算指标，不重新求解、不写文件")
    parser.add_argument("--require-reference-match", action="store_true", help="严格要求原汇总各项差异不超过0.1元/kWh，日期数完全一致")
    args = parser.parse_args()
    if args.check_traces:
        all_checks_passed = True
        with np.load(args.check_traces, allow_pickle=False) as packed:
            for strategy in LABELS:
                trace = {key: packed[f"{strategy}__{key}"] for key in KEYS + ("s0", "sT", "cost", "load_kwh", "pv_available_kwh")}
                metrics, _, checks = calculate(trace, float(packed["eta"]), float(packed["e_min"]), float(packed["e_max"]))
                print(LABELS[strategy], json.dumps({"metrics": metrics, "checks": checks}, ensure_ascii=False))
                all_checks_passed = all_checks_passed and checks["passed"]
        return 0 if all_checks_passed else 2

    started = time.monotonic()
    run = SCRIPT_DIR / f"p3_dma_comparison_{datetime.now():%Y%m%d_%H%M%S_%f}_new"
    run.mkdir(exist_ok=False)
    install_write_guard(run)
    sys.path.insert(0, str(ROOT / "code"))
    sources = [ROOT / "data" / f"附件{i}.xlsx" for i in (1, 2, 3)]
    sources += [ROOT / "code" / f"{name}.py" for name in ("1", "2", "3", "utils", "lp_microgrid", "lp_stochastic")]
    sources += [ROOT / "results" / "problem3_adaptive.json", ROOT / "results" / "value" / "problem3_value.json"]
    before = {str(p.relative_to(ROOT)): sha256(p) for p in sources}
    print(f"输出目录：{run}", flush=True)
    load_compute_module("1")
    p2 = load_compute_module("2")
    p3 = load_compute_module("3")
    utils = importlib.import_module("utils")
    utils.reset_runtime()
    # 原 main 的初始化位置与先后顺序，不能在 static 前重新设种子。
    p2.RNG = np.random.default_rng(2026)
    att1, att2, att3 = p3.load_attachment1(), p3.load_attachment2(), p3.load_attachment3()
    print("开始插值预报并生成历史预测。", flush=True)
    fc_all = p3.interpolate_all(att3["forecast"], att2["dates"])
    preds = p3.precompute_preds(att2)
    days = list(p3.daterange(p3.DATE_FEB1, p3.DATE_END))
    assert len(days) == 334
    official = json.loads((ROOT / "results" / "problem3_adaptive.json").read_text(encoding="utf-8"))["metrics"]
    report = {
        "evaluation": {"start": str(days[0]), "end": str(days[-1]), "days": len(days), "warmup": "2025-01", "eta": utils.RT.eta,
                       "seed": 2026, "rng_protocol": "original: dma_roll then dma_static, shared continuous p2.RNG", "p95_method": "linear; includes zero-emergency days"},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "openpyxl": openpyxl.__version__},
        "blas_thread_limits": {key: os.environ[key] for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "reference_tolerance": {"absolute_yuan_or_kwh": 0.1, "emergency_days": 0},
        "source_sha256": before, "script_sha256": sha256(__file__), "strategies": {},
    }
    packed = {"dates": np.array([d.isoformat() for d in days]), "eta": utils.RT.eta, "e_min": utils.E_MIN, "e_max": utils.E_MAX}
    daily_rows = []
    for strategy, hours in (("dma_roll", [6, 12, 18]), ("dma_static", [])):
        print(f"开始重算 {LABELS[strategy]}；滚动时刻={hours}", flush=True)
        rec = p3.simulate_year(att1["price"], att2, fc_all, preds,
                               {"load": att1["load"], "pv": att1["pv"]}, hours, "dma", LABELS[strategy])
        trace = pack_trace(rec, days, att2, utils.DT_H)
        metrics, daily, checks = calculate(trace, utils.RT.eta, utils.E_MIN, utils.E_MAX)
        differences = {k: metrics[k] - v for k, v in official[strategy].items()}
        # 0.1 元/kWh 的容差仅用于判断是否复现原汇总，不用于修改重算值。
        reproduced = all(abs(v) <= (0 if k == "emergency_days" else 0.1) for k, v in differences.items())
        report["strategies"][strategy] = {"label": LABELS[strategy], "metrics": metrics, "checks": checks,
                                            "official_delta": differences, "official_reproduced": reproduced}
        for i, day in enumerate(days):
            daily_rows.append({"strategy": strategy, "date": day.isoformat(), **{k: float(v[i]) for k, v in daily.items()}})
        packed.update({f"{strategy}__{key}": value for key, value in trace.items()})
        print(json.dumps(report["strategies"][strategy], ensure_ascii=False, indent=2), flush=True)
        write_json(run / f"{strategy}_metrics_new.json", report["strategies"][strategy])

    static = report["strategies"]["dma_static"]["metrics"]
    rolling = report["strategies"]["dma_roll"]["metrics"]
    comparison = []
    for key, label, scale, unit in (
        ("pv_curtail_rate", "弃光率", 100, "%"),
        ("storage_loss_vs_throughput", "储能损耗率（损耗/充放电吞吐量）", 100, "%"),
        ("emergency_p95_kwh", "日紧急购电P95", 1, "kWh"),
        ("storage_loss_vs_load", "补充：储能损耗/负荷电量", 100, "%"),
    ):
        delta = rolling[key] - static[key]
        comparison.append({"metric": key, "label": label, "unit": unit,
                           "dma_static": static[key] * scale, "dma_roll": rolling[key] * scale,
                           "rolling_minus_static": delta * scale,
                           "difference_unit": "百分点" if scale == 100 else "kWh",
                           "rolling_relative_change_pct": delta / static[key] * 100,
                           "rolling_lower": bool(delta < 0)})
    report["comparison"] = comparison
    report["source_files_unchanged"] = before == {str(p.relative_to(ROOT)): sha256(p) for p in sources}
    report["elapsed_seconds"] = time.monotonic() - started
    report["calculation_checks_passed"] = report["source_files_unchanged"] and all(v["checks"]["passed"] for v in report["strategies"].values())
    report["reference_match_within_tolerance"] = all(v["official_reproduced"] for v in report["strategies"].values())
    write_json(run / "summary_new.json", report)
    for filename, rows in (("comparison_new.csv", comparison), ("daily_metrics_new.csv", daily_rows)):
        with (run / filename).open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (run / "traces_new.npz").open("xb") as f:
        np.savez_compressed(f, **packed)
    print("\n指标 | 仅0点 | 滚动 | 滚动-仅0点 | 滚动是否更低")
    for row in comparison:
        print(f"{row['label']} | {row['dma_static']:.9f} | {row['dma_roll']:.9f} | {row['rolling_minus_static']:+.9f} {row['difference_unit']} | {row['rolling_lower']}")
    print(f"\n计算与原文件保护检查：{report['calculation_checks_passed']}；旧汇总容差内一致：{report['reference_match_within_tolerance']}；耗时 {report['elapsed_seconds']:.1f} 秒\n{run}", flush=True)
    if not report["reference_match_within_tolerance"]:
        print("注意：以上是本次重算值，未完全复现旧汇总。原始差异详见 official_delta，勿将其当成旧结果的完整轨迹。", flush=True)
    valid = report["calculation_checks_passed"] and (report["reference_match_within_tolerance"] or not args.require_reference_match)
    return 0 if valid else 2


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
