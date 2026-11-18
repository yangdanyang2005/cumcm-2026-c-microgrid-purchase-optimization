"""Compute physically feasible perfect-information purchase-cost lower bounds.

The input data are read directly from the original XLSX workbooks in the local
``附件`` directory.  No input workbook is modified.

Two boundary conventions are reported for Questions 2--4:

1. ``continuous``: one physically continuous battery trajectory over the full
   evaluation period, with only the first and last SOC fixed at 6000 kWh.
2. ``daily_cycle``: every day starts and ends at 6000 kWh, matching the
   additional convention used by the existing daily-policy reports.

The continuous result is the literal omniscient lower bound.  The daily-cycle
result is included so it can be compared directly with the existing reports.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from datetime import time
from functools import lru_cache
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent.parent.parent
ROOT = SCRIPT_DIR.parent
LOCAL_DEPS = ROOT / ".deps"
if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags, eye, hstack, vstack


SOURCE = SCRIPT_DIR / "data"
A1_XLSX = SOURCE / "附件1.xlsx"
A2_XLSX = SOURCE / "附件2.xlsx"
A4_XLSX = SOURCE / "附件4.xlsx"

JSON_OUT = ROOT / "results" / "perfect_outputs" / "perfect_information_all_questions.json"
DAILY_OUT = ROOT / "results" / "perfect_outputs" / "perfect_information_all_questions_daily.csv"

DT_HOURS = 1.0 / 6.0
ETA_CHARGE = 0.9
ETA_DISCHARGE = 0.9
SOC_INITIAL_KWH = 6000.0
SOC_MIN_KWH = 1200.0
SOC_MAX_KWH = 10800.0
FLOW_MAX_KWH = 5000.0 * DT_HOURS
INTERVALS_PER_DAY = 144
TOL = 2e-5


def normalize_interval_label(value: object) -> str:
    """Normalize Excel time cells/headers so interval alignment is comparable."""
    if isinstance(value, time):
        return value.strftime("%H:%M:%S")
    label = str(value).strip()
    parts = label.split(":")
    if len(parts) in (2, 3):
        try:
            hour = int(parts[0])
            minute = int(parts[1])
            second = int(parts[2]) if len(parts) == 3 else 0
        except ValueError:
            return label
        if 0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59:
            return f"{hour:02d}:{minute:02d}:{second:02d}"
    return label


def numeric_block(frame: pd.DataFrame, *, start_column: int, source: str) -> np.ndarray:
    """Return a numeric slice while reporting malformed workbook cells clearly."""
    try:
        numeric = frame.iloc[:, start_column:].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric value in {source}") from exc
    return numeric.to_numpy(dtype=float)


def load_inputs() -> dict[str, object]:
    required_workbooks = (A1_XLSX, A2_XLSX, A4_XLSX)
    missing = [str(path) for path in required_workbooks if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required input workbook(s): " + ", ".join(missing))

    a1 = pd.read_excel(A1_XLSX, sheet_name="Sheet1", engine="openpyxl")
    expected_a1_columns = ["时间", "电价", "小区负载", "光伏发电预测功率"]
    if [str(column).strip() for column in a1.columns] != expected_a1_columns:
        raise ValueError(f"Unexpected Attachment 1 columns: {list(a1.columns)!r}")
    a1_values = numeric_block(a1, start_column=1, source="附件1.xlsx/Sheet1")
    fixed_price, q1_load_kw, q1_pv_kw = a1_values.T
    interval_labels = np.asarray(
        [normalize_interval_label(value) for value in a1.iloc[:, 0]], dtype=object
    )

    a2 = pd.read_excel(
        A2_XLSX,
        sheet_name=["小区负载", "光伏发电实际功率"],
        engine="openpyxl",
    )
    load_table = a2["小区负载"]
    pv_table = a2["光伏发电实际功率"]
    dates = pd.DatetimeIndex(pd.to_datetime(load_table.iloc[:, 0], errors="raise"))
    pv_dates = pd.DatetimeIndex(pd.to_datetime(pv_table.iloc[:, 0], errors="raise"))
    load_kw = numeric_block(load_table, start_column=1, source="附件2.xlsx/小区负载")
    pv_kw = numeric_block(pv_table, start_column=1, source="附件2.xlsx/光伏发电实际功率")

    price_table = pd.read_excel(A4_XLSX, sheet_name="Sheet1", engine="openpyxl")
    price_dates = pd.DatetimeIndex(pd.to_datetime(price_table.iloc[:, 0], errors="raise"))
    variable_price = numeric_block(price_table, start_column=1, source="附件4.xlsx/Sheet1")

    load_labels = [normalize_interval_label(value) for value in load_table.columns[1:]]
    pv_labels = [normalize_interval_label(value) for value in pv_table.columns[1:]]
    price_labels = [normalize_interval_label(value) for value in price_table.columns[1:]]

    expected = (365, INTERVALS_PER_DAY)
    if a1.shape != (INTERVALS_PER_DAY, 4) or fixed_price.shape != (INTERVALS_PER_DAY,):
        raise ValueError(f"Unexpected Attachment 1 shape: {fixed_price.shape}")
    if load_kw.shape != expected or pv_kw.shape != expected or variable_price.shape != expected:
        raise ValueError(
            f"Unexpected annual shapes: load={load_kw.shape}, pv={pv_kw.shape}, price={variable_price.shape}"
        )
    if load_labels != pv_labels or load_labels != price_labels:
        raise ValueError("The 144 interval labels do not align across Attachments 2 and 4")
    if interval_labels.tolist() != load_labels:
        raise ValueError("The 144 interval labels in Attachment 1 do not align with the annual tables")
    if dates.hasnans or pv_dates.hasnans or price_dates.hasnans:
        raise ValueError("Missing or invalid dates in Attachments 2 or 4")
    if not dates.equals(pv_dates) or not dates.equals(price_dates):
        raise ValueError("Dates do not align across Attachments 2 and 4")
    for name, values in {
        "fixed_price": fixed_price,
        "q1_load": q1_load_kw,
        "q1_pv": q1_pv_kw,
        "annual_load": load_kw,
        "annual_pv": pv_kw,
        "variable_price": variable_price,
    }.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in {name}")
    if np.any(fixed_price < 0.0) or np.any(variable_price < 0.0):
        raise ValueError("Negative prices require a separate no-arbitrage/export formulation")
    return {
        "dates": dates,
        "interval_labels": interval_labels,
        "fixed_price": fixed_price,
        "q1_load_kw": q1_load_kw,
        "q1_pv_kw": q1_pv_kw,
        "load_kw": load_kw,
        "pv_kw": pv_kw,
        "variable_price": variable_price,
    }


@lru_cache(maxsize=8)
def dispatch_equalities(n: int) -> csr_matrix:
    """Return balance, SOC recurrence and terminal-SOC equality rows."""
    ident = eye(n, format="csr")
    zero = csr_matrix((n, n))
    # Variables are [grid, used_PV, charge, discharge, end_of_interval_SOC].
    balance = hstack([ident, ident, -ident, ident, zero], format="csr")
    soc_link = diags(
        diagonals=[np.ones(n), -np.ones(n - 1)], offsets=[0, -1], shape=(n, n), format="csr"
    )
    storage = hstack(
        [zero, zero, -ETA_CHARGE * ident, (1.0 / ETA_DISCHARGE) * ident, soc_link],
        format="csr",
    )
    terminal = csr_matrix(
        (np.asarray([1.0]), (np.asarray([0]), np.asarray([5 * n - 1]))), shape=(1, 5 * n)
    )
    return vstack([balance, storage, terminal], format="csr")


def solve_dispatch(
    load_kw: np.ndarray,
    pv_kw: np.ndarray,
    price: np.ndarray,
    *,
    soc_start_kwh: float = SOC_INITIAL_KWH,
    soc_end_kwh: float = SOC_INITIAL_KWH,
) -> dict[str, object]:
    """Solve one continuous perfect-foresight LP with no export and PV curtailment."""
    load_kw = np.asarray(load_kw, dtype=float).ravel()
    pv_kw = np.asarray(pv_kw, dtype=float).ravel()
    price = np.asarray(price, dtype=float).ravel()
    if not (load_kw.shape == pv_kw.shape == price.shape):
        raise ValueError("load, PV and price arrays must have identical shapes")
    n = load_kw.size
    load_kwh = load_kw * DT_HOURS
    pv_available_kwh = pv_kw * DT_HOURS

    objective = np.zeros(5 * n)
    objective[:n] = price
    rhs = np.concatenate(
        [load_kwh, np.asarray([soc_start_kwh]), np.zeros(n - 1), np.asarray([soc_end_kwh])]
    )
    lower = np.concatenate(
        [np.zeros(4 * n), np.full(n, SOC_MIN_KWH)]
    )
    upper = np.concatenate(
        [
            np.full(n, np.inf),
            pv_available_kwh,
            np.full(n, FLOW_MAX_KWH),
            np.full(n, FLOW_MAX_KWH),
            np.full(n, SOC_MAX_KWH),
        ]
    )
    result = linprog(
        objective,
        A_eq=dispatch_equalities(n),
        b_eq=rhs,
        bounds=np.column_stack([lower, upper]),
        method="highs",
        options={"presolve": True},
    )
    if not result.success:
        raise RuntimeError(f"Perfect-information LP failed: {result.message}")

    grid, pv_used, charge, discharge, soc = np.split(result.x, 5)
    prev_soc = np.r_[soc_start_kwh, soc[:-1]]
    balance_residual = grid + pv_used + discharge - charge - load_kwh
    soc_residual = soc - prev_soc - ETA_CHARGE * charge + discharge / ETA_DISCHARGE
    real_cost = float(price @ grid)
    metrics = {
        "intervals": int(n),
        "days": float(n / INTERVALS_PER_DAY),
        "purchase_cost_yuan": real_cost,
        "purchase_energy_kwh": float(grid.sum()),
        "load_energy_kwh": float(load_kwh.sum()),
        "pv_available_kwh": float(pv_available_kwh.sum()),
        "pv_used_kwh": float(pv_used.sum()),
        "pv_curtailed_kwh": float((pv_available_kwh - pv_used).sum()),
        "charge_kwh": float(charge.sum()),
        "discharge_kwh": float(discharge.sum()),
        "storage_conversion_loss_kwh": float(
            (1.0 - ETA_CHARGE) * charge.sum()
            + (1.0 / ETA_DISCHARGE - 1.0) * discharge.sum()
        ),
        "no_storage_cost_yuan": float(price @ np.maximum(load_kwh - pv_available_kwh, 0.0)),
        "emergency_purchase_kwh": 0.0,
        "emergency_purchase_cost_yuan": 0.0,
        "soc_start_kwh": float(soc_start_kwh),
        "soc_end_kwh": float(soc[-1]),
        "soc_min_kwh": float(soc.min()),
        "soc_max_kwh": float(soc.max()),
        "solver_status": int(result.status),
        "solver_message": str(result.message),
        "solver_iterations": int(result.nit),
        "audit": {
            "max_abs_balance_residual_kwh": float(np.max(np.abs(balance_residual))),
            "max_abs_soc_recurrence_residual_kwh": float(np.max(np.abs(soc_residual))),
            "terminal_soc_error_kwh": float(abs(soc[-1] - soc_end_kwh)),
            "max_simultaneous_charge_discharge_kwh": float(np.max(np.minimum(charge, discharge))),
            "min_grid_purchase_kwh": float(grid.min()),
            "min_pv_used_kwh": float(pv_used.min()),
            "max_pv_upper_violation_kwh": float(np.max(pv_used - pv_available_kwh)),
            "max_charge_kwh": float(charge.max()),
            "max_discharge_kwh": float(discharge.max()),
            "cost_recalculation_error_yuan": float(abs(real_cost - result.fun)),
        },
    }
    metrics["saving_vs_no_storage_yuan"] = metrics["no_storage_cost_yuan"] - real_cost
    metrics["saving_vs_no_storage_percent"] = (
        100.0 * metrics["saving_vs_no_storage_yuan"] / metrics["no_storage_cost_yuan"]
    )
    metrics["audit"]["passed"] = bool(
        metrics["audit"]["max_abs_balance_residual_kwh"] <= TOL
        and metrics["audit"]["max_abs_soc_recurrence_residual_kwh"] <= TOL
        and metrics["audit"]["terminal_soc_error_kwh"] <= TOL
        and metrics["audit"]["max_simultaneous_charge_discharge_kwh"] <= TOL
        and metrics["audit"]["min_grid_purchase_kwh"] >= -TOL
        and metrics["audit"]["min_pv_used_kwh"] >= -TOL
        and metrics["audit"]["max_pv_upper_violation_kwh"] <= TOL
        and metrics["audit"]["max_charge_kwh"] <= FLOW_MAX_KWH + TOL
        and metrics["audit"]["max_discharge_kwh"] <= FLOW_MAX_KWH + TOL
    )
    return {
        "metrics": metrics,
        "grid": grid,
        "pv_used": pv_used,
        "charge": charge,
        "discharge": discharge,
        "soc": soc,
        "price": price,
        "load_kwh": load_kwh,
        "pv_available_kwh": pv_available_kwh,
    }


def daily_rows_from_continuous(
    case: str, solution: dict[str, object], dates: pd.DatetimeIndex
) -> list[dict[str, object]]:
    arrays = {
        key: np.asarray(solution[key]).reshape(len(dates), INTERVALS_PER_DAY)
        for key in ("grid", "pv_used", "charge", "discharge", "soc", "price", "load_kwh", "pv_available_kwh")
    }
    rows: list[dict[str, object]] = []
    for day, date in enumerate(dates):
        rows.append(
            {
                "case": case,
                "date": date.strftime("%Y-%m-%d"),
                "purchase_cost_yuan": float(arrays["price"][day] @ arrays["grid"][day]),
                "purchase_energy_kwh": float(arrays["grid"][day].sum()),
                "load_energy_kwh": float(arrays["load_kwh"][day].sum()),
                "pv_available_kwh": float(arrays["pv_available_kwh"][day].sum()),
                "pv_used_kwh": float(arrays["pv_used"][day].sum()),
                "charge_kwh": float(arrays["charge"][day].sum()),
                "discharge_kwh": float(arrays["discharge"][day].sum()),
                "soc_start_kwh": float(SOC_INITIAL_KWH if day == 0 else arrays["soc"][day - 1, -1]),
                "soc_end_kwh": float(arrays["soc"][day, -1]),
            }
        )
    return rows


def solve_daily_cycle(
    case: str,
    load_kw: np.ndarray,
    pv_kw: np.ndarray,
    price: np.ndarray,
    dates: pd.DatetimeIndex,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Solve independent daily cycles and aggregate the exact daily optima."""
    rows: list[dict[str, object]] = []
    day_metrics: list[dict[str, object]] = []
    for day, date in enumerate(dates):
        solution = solve_dispatch(load_kw[day], pv_kw[day], price[day])
        metric = solution["metrics"]
        day_metrics.append(metric)
        rows.extend(daily_rows_from_continuous(case, solution, pd.DatetimeIndex([date])))

    sum_keys = (
        "purchase_cost_yuan",
        "purchase_energy_kwh",
        "load_energy_kwh",
        "pv_available_kwh",
        "pv_used_kwh",
        "pv_curtailed_kwh",
        "charge_kwh",
        "discharge_kwh",
        "storage_conversion_loss_kwh",
        "no_storage_cost_yuan",
        "saving_vs_no_storage_yuan",
        "emergency_purchase_kwh",
        "emergency_purchase_cost_yuan",
    )
    metrics: dict[str, object] = {key: float(sum(m[key] for m in day_metrics)) for key in sum_keys}
    metrics.update(
        {
            "intervals": int(len(dates) * INTERVALS_PER_DAY),
            "days": int(len(dates)),
            "soc_start_kwh": SOC_INITIAL_KWH,
            "soc_end_kwh": SOC_INITIAL_KWH,
            "soc_min_kwh": float(min(m["soc_min_kwh"] for m in day_metrics)),
            "soc_max_kwh": float(max(m["soc_max_kwh"] for m in day_metrics)),
            "saving_vs_no_storage_percent": float(
                100.0 * sum(m["saving_vs_no_storage_yuan"] for m in day_metrics)
                / sum(m["no_storage_cost_yuan"] for m in day_metrics)
            ),
            "solver_status": 0,
            "solver_message": "All independent daily HiGHS solves optimal",
            "solver_iterations": int(sum(m["solver_iterations"] for m in day_metrics)),
            "audit": {
                "max_abs_balance_residual_kwh": float(
                    max(m["audit"]["max_abs_balance_residual_kwh"] for m in day_metrics)
                ),
                "max_abs_soc_recurrence_residual_kwh": float(
                    max(m["audit"]["max_abs_soc_recurrence_residual_kwh"] for m in day_metrics)
                ),
                "terminal_soc_error_kwh": float(
                    max(m["audit"]["terminal_soc_error_kwh"] for m in day_metrics)
                ),
                "max_simultaneous_charge_discharge_kwh": float(
                    max(m["audit"]["max_simultaneous_charge_discharge_kwh"] for m in day_metrics)
                ),
                "min_grid_purchase_kwh": float(
                    min(m["audit"]["min_grid_purchase_kwh"] for m in day_metrics)
                ),
                "max_pv_upper_violation_kwh": float(
                    max(m["audit"]["max_pv_upper_violation_kwh"] for m in day_metrics)
                ),
                "max_charge_kwh": float(max(m["audit"]["max_charge_kwh"] for m in day_metrics)),
                "max_discharge_kwh": float(max(m["audit"]["max_discharge_kwh"] for m in day_metrics)),
                "passed": bool(all(m["audit"]["passed"] for m in day_metrics)),
            },
        }
    )
    return metrics, rows


def round_floats(value: object, digits: int = 10) -> object:
    if isinstance(value, dict):
        return {key: round_floats(item, digits) for key, item in value.items()}
    if isinstance(value, list):
        return [round_floats(item, digits) for item in value]
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return str(value)
        return round(float(value), digits)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def save_daily_csv(rows: list[dict[str, object]]) -> None:
    DAILY_OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with DAILY_OUT.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_figure_data(cases: dict[str, dict[str, object]]) -> None:
    FIGURE_DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    labels = {
        "q1_single_day": "问题1（单日闭环）",
        "q23_feb_dec_daily_cycle": "问题2/3（每日闭环）",
        "q23_feb_dec_continuous": "问题2/3（跨日连续）",
        "q4_feb_dec_daily_cycle": "问题4-2/4-3（每日闭环）",
        "q4_feb_dec_continuous": "问题4-2/4-3（跨日连续）",
        "q23_full_year_continuous": "问题2/3（全年跨日）",
        "q4_full_year_continuous": "问题4-2/4-3（全年跨日）",
    }
    with FIGURE_DATA_OUT.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "label", "period", "purchase_cost_yuan", "purchase_energy_kwh"])
        for key, label in labels.items():
            writer.writerow(
                [key, label, cases[key]["period"], cases[key]["purchase_cost_yuan"], cases[key]["purchase_energy_kwh"]]
            )


def make_pdf(cases: dict[str, dict[str, object]]) -> None:
    """Create one compact vector PDF summarizing the comparable cost bounds."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont("SimHei", r"C:\Windows\Fonts\simhei.ttf"))
    page_w, page_h = landscape(A4)
    c = canvas.Canvas(str(PDF_OUT), pagesize=(page_w, page_h))
    navy = colors.HexColor("#244A64")
    blue = colors.HexColor("#2878B5")
    orange = colors.HexColor("#F28E2B")
    pale = colors.HexColor("#EEF3F7")
    gray = colors.HexColor("#66737D")

    c.setFillColor(navy)
    c.rect(0, page_h - 62, page_w, 62, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("SimHei", 20)
    c.drawString(40, page_h - 39, "完全信息下的购电费下界")
    c.setFont("SimHei", 9)
    c.drawRightString(page_w - 40, page_h - 37, "实际负荷、光伏与电价全程可见")

    q1 = cases["q1_single_day"]
    c.setFillColor(pale)
    c.roundRect(40, page_h - 137, page_w - 80, 53, 6, fill=1, stroke=0)
    c.setFillColor(navy)
    c.setFont("SimHei", 12)
    c.drawString(55, page_h - 107, "问题1 单日闭环")
    c.setFont("SimHei", 17)
    c.drawString(205, page_h - 111, f"{q1['purchase_cost_yuan']:,.2f} 元")
    c.setFont("SimHei", 9)
    c.setFillColor(gray)
    c.drawString(390, page_h - 108, f"购电量 {q1['purchase_energy_kwh']:,.2f} kWh；初末 SOC 均为 6000 kWh")

    keys = [
        "q23_feb_dec_daily_cycle",
        "q23_feb_dec_continuous",
        "q4_feb_dec_daily_cycle",
        "q4_feb_dec_continuous",
    ]
    labels = ["问2/3\n每日闭环", "问2/3\n跨日连续", "问4\n每日闭环", "问4\n跨日连续"]
    values = [float(cases[key]["purchase_cost_yuan"]) / 1e6 for key in keys]
    x0, y0, chart_w, chart_h = 62, 112, 500, 260
    y_min = math.floor((min(values) - 0.06) * 10) / 10
    y_max = math.ceil((max(values) + 0.06) * 10) / 10
    if y_max <= y_min:
        y_max = y_min + 0.2
    c.setFillColor(navy)
    c.setFont("SimHei", 12)
    c.drawString(x0, y0 + chart_h + 22, "2025-02-01 至 12-31：两种 SOC 边界口径")
    c.setFont("SimHei", 8)
    c.setFillColor(gray)
    c.drawString(x0, y0 + chart_h + 8, "纵轴：百万元；跨日连续为字面意义上的全知下界")
    c.setStrokeColor(colors.HexColor("#CBD4DC"))
    for j in range(5):
        val = y_min + (y_max - y_min) * j / 4
        yy = y0 + chart_h * j / 4
        c.line(x0, yy, x0 + chart_w, yy)
        c.setFillColor(gray)
        c.setFont("SimHei", 8)
        c.drawRightString(x0 - 7, yy - 3, f"{val:.2f}")
    bar_w = 70
    gap = (chart_w - 4 * bar_w) / 5
    for idx, (label, value) in enumerate(zip(labels, values)):
        xx = x0 + gap + idx * (bar_w + gap)
        hh = chart_h * (value - y_min) / (y_max - y_min)
        c.setFillColor(blue if idx < 2 else orange)
        c.rect(xx, y0, bar_w, max(hh, 0.5), fill=1, stroke=0)
        c.setFillColor(navy)
        c.setFont("SimHei", 8)
        c.drawCentredString(xx + bar_w / 2, y0 + hh + 7, f"{value:.4f}")
        parts = label.split("\n")
        c.drawCentredString(xx + bar_w / 2, y0 - 15, parts[0])
        c.drawCentredString(xx + bar_w / 2, y0 - 27, parts[1])

    table_x = 600
    c.setFillColor(navy)
    c.setFont("SimHei", 12)
    c.drawString(table_x, y0 + chart_h + 22, "关键结论")
    lines = [
        ("固定电价：问2 = 问3", cases["q23_feb_dec_continuous"]["purchase_cost_yuan"]),
        ("波动电价：问4-2 = 问4-3", cases["q4_feb_dec_continuous"]["purchase_cost_yuan"]),
        ("固定电价全年跨日", cases["q23_full_year_continuous"]["purchase_cost_yuan"]),
        ("波动电价全年跨日", cases["q4_full_year_continuous"]["purchase_cost_yuan"]),
    ]
    yy = y0 + chart_h - 13
    for label, value in lines:
        c.setFillColor(gray)
        c.setFont("SimHei", 9)
        c.drawString(table_x, yy, label)
        c.setFillColor(navy)
        c.setFont("SimHei", 11)
        c.drawString(table_x, yy - 19, f"{float(value):,.2f} 元")
        yy -= 58

    c.setFillColor(gray)
    c.setFont("SimHei", 7.5)
    c.drawString(40, 36, "口径：10 分钟步长；容量 12000 kWh；SOC 1200-10800 kWh；充放电功率 5000 kW；双向效率 0.9；禁止售电，可弃光。")
    c.drawString(40, 23, "费用仅含普通购电；完全信息下计划与实际一致，因此紧急购电费、违约费和调整溢价均为 0。")
    c.save()


def attach_period(metrics: dict[str, object], period: str, boundary: str) -> dict[str, object]:
    return {"period": period, "soc_boundary_convention": boundary, **metrics}


def main() -> None:
    data = load_inputs()
    dates: pd.DatetimeIndex = data["dates"]
    fixed = np.asarray(data["fixed_price"])
    load = np.asarray(data["load_kw"])
    pv = np.asarray(data["pv_kw"])
    variable = np.asarray(data["variable_price"])
    feb = 31
    eval_dates = dates[feb:]
    fixed_eval = np.broadcast_to(fixed, load[feb:].shape).copy()
    fixed_year = np.broadcast_to(fixed, load.shape).copy()

    cases: dict[str, dict[str, object]] = {}
    daily_rows: list[dict[str, object]] = []

    q1_solution = solve_dispatch(data["q1_load_kw"], data["q1_pv_kw"], fixed)
    cases["q1_single_day"] = attach_period(
        q1_solution["metrics"], "附件1代表日（24小时）", "0:00和24:00均为6000 kWh"
    )

    q23_eval_solution = solve_dispatch(load[feb:], pv[feb:], fixed_eval)
    cases["q23_feb_dec_continuous"] = attach_period(
        q23_eval_solution["metrics"],
        "2025-02-01至2025-12-31",
        "仅评价期首、期末为6000 kWh；允许真实跨日SOC连续",
    )
    daily_rows.extend(daily_rows_from_continuous("q23_feb_dec_continuous", q23_eval_solution, eval_dates))

    q4_eval_solution = solve_dispatch(load[feb:], pv[feb:], variable[feb:])
    cases["q4_feb_dec_continuous"] = attach_period(
        q4_eval_solution["metrics"],
        "2025-02-01至2025-12-31",
        "仅评价期首、期末为6000 kWh；允许真实跨日SOC连续",
    )
    daily_rows.extend(daily_rows_from_continuous("q4_feb_dec_continuous", q4_eval_solution, eval_dates))

    q23_daily_metrics, q23_daily_rows = solve_daily_cycle(
        "q23_feb_dec_daily_cycle", load[feb:], pv[feb:], fixed_eval, eval_dates
    )
    cases["q23_feb_dec_daily_cycle"] = attach_period(
        q23_daily_metrics, "2025-02-01至2025-12-31", "每天0:00和24:00均为6000 kWh"
    )
    daily_rows.extend(q23_daily_rows)

    q4_daily_metrics, q4_daily_rows = solve_daily_cycle(
        "q4_feb_dec_daily_cycle", load[feb:], pv[feb:], variable[feb:], eval_dates
    )
    cases["q4_feb_dec_daily_cycle"] = attach_period(
        q4_daily_metrics, "2025-02-01至2025-12-31", "每天0:00和24:00均为6000 kWh"
    )
    daily_rows.extend(q4_daily_rows)

    q23_year_solution = solve_dispatch(load, pv, fixed_year)
    cases["q23_full_year_continuous"] = attach_period(
        q23_year_solution["metrics"],
        "2025-01-01至2025-12-31",
        "仅全年期首、期末为6000 kWh；允许真实跨日SOC连续",
    )
    q4_year_solution = solve_dispatch(load, pv, variable)
    cases["q4_full_year_continuous"] = attach_period(
        q4_year_solution["metrics"],
        "2025-01-01至2025-12-31",
        "仅全年期首、期末为6000 kWh；允许真实跨日SOC连续",
    )

    comparisons = {
        "q23_cross_day_saving_vs_daily_cycle_yuan": float(
            cases["q23_feb_dec_daily_cycle"]["purchase_cost_yuan"]
            - cases["q23_feb_dec_continuous"]["purchase_cost_yuan"]
        ),
        "q4_cross_day_saving_vs_daily_cycle_yuan": float(
            cases["q4_feb_dec_daily_cycle"]["purchase_cost_yuan"]
            - cases["q4_feb_dec_continuous"]["purchase_cost_yuan"]
        ),
        "variable_vs_fixed_cross_day_cost_change_yuan": float(
            cases["q4_feb_dec_continuous"]["purchase_cost_yuan"]
            - cases["q23_feb_dec_continuous"]["purchase_cost_yuan"]
        ),
    }
    comparisons["variable_vs_fixed_cross_day_cost_change_percent"] = float(
        100.0 * comparisons["variable_vs_fixed_cross_day_cost_change_yuan"]
        / cases["q23_feb_dec_continuous"]["purchase_cost_yuan"]
    )

    result = {
        "interpretation": {
            "information": "At the start of the optimized horizon, all realized load, PV and applicable prices in that horizon are known exactly.",
            "physical_scope": "No export; PV may be curtailed; grid energy and used PV must balance load plus charging exactly; storage cannot dump energy.",
            "question_equivalence": "Under perfect information, Q2 equals Q3 and Q4-2 equals Q4-3 because revised forecasts, emergency purchases and adjustment penalties are unnecessary.",
            "primary_answer": "Use the continuous February-December cases as the literal omniscient lower bounds; daily-cycle cases are report-comparable sensitivities.",
        },
        "parameters": {
            "interval_hours": DT_HOURS,
            "storage_capacity_kwh": 12000.0,
            "soc_min_kwh": SOC_MIN_KWH,
            "soc_max_kwh": SOC_MAX_KWH,
            "initial_and_terminal_soc_kwh": SOC_INITIAL_KWH,
            "max_charge_discharge_power_kw": 5000.0,
            "max_charge_discharge_energy_per_interval_kwh": FLOW_MAX_KWH,
            "charge_efficiency": ETA_CHARGE,
            "discharge_efficiency": ETA_DISCHARGE,
        },
        "input_audit": {
            "attachment1_intervals": int(len(fixed)),
            "annual_shape": list(load.shape),
            "dates_start": dates[0].strftime("%Y-%m-%d"),
            "dates_end": dates[-1].strftime("%Y-%m-%d"),
            "missing_or_nonfinite_values": 0,
            "fixed_price_min": float(fixed.min()),
            "fixed_price_max": float(fixed.max()),
            "variable_price_min": float(variable.min()),
            "variable_price_max": float(variable.max()),
            "source_format": "Original XLSX workbooks in the bundled 附件 directory",
        },
        "cases": cases,
        "comparisons": comparisons,
        "all_constraint_audits_passed": bool(all(case["audit"]["passed"] for case in cases.values())),
    }
    result = round_floats(result)
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    save_daily_csv(daily_rows)
    save_figure_data(cases)
    make_pdf(cases)

    print(json.dumps({
        "json": str(JSON_OUT),
        "daily_csv": str(DAILY_OUT),
        "figure_data": str(FIGURE_DATA_OUT),
        "pdf": str(PDF_OUT),
        "costs": {key: value["purchase_cost_yuan"] for key, value in result["cases"].items()},
        "audits_passed": result["all_constraint_audits_passed"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
