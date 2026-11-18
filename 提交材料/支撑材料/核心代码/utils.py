"""C题数据读取、时间对齐与结果模板写入。"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ATTACH_DIR = DATA_DIR
TEMP_FALLBACK = Path(
    r"c:\Users\Wyf\OneDrive\Desktop\高教社大学生数学建模竞赛\解题过程\CUMCM2026Problems\C题\附件"
)
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
SOLUTION_DIR = Path(
    r"c:\Users\Wyf\OneDrive\Desktop\高教社大学生数学建模竞赛\解题过程\国赛解题（决策影响10分钟后结果）"
)

T = 144
DT_H = 10.0 / 60.0  # 1/6 hour
ETA = 0.9
E_MIN = 1200.0
E_MAX = 10800.0
E_INIT = 6000.0
P_BESS_MAX = 5000.0
C_MAX = P_BESS_MAX * DT_H  # kWh per slot
EXCEL_EPOCH = date(1899, 12, 30)
DATE0 = date(2025, 1, 1)
DATE_FEB1 = date(2025, 2, 1)
DATE_END = date(2025, 12, 31)
PAPER_DATES = [
    date(2025, 3, 20),
    date(2025, 6, 21),
    date(2025, 9, 23),
    date(2025, 12, 21),
]


def attach_path(name: str) -> Path:
    for base in (ATTACH_DIR, TEMP_FALLBACK):
        p = base / name
        if p.exists():
            try:
                p.open("rb").close()
                return p
            except OSError:
                continue
    return ATTACH_DIR / name


def excel_serial(d: date) -> int:
    return (d - EXCEL_EPOCH).days


def serial_to_date(n) -> date:
    if isinstance(n, datetime):
        return n.date()
    if isinstance(n, date):
        return n
    return EXCEL_EPOCH + timedelta(days=int(round(float(n))))


def daterange(d0: date, d1: date):
    d = d0
    while d <= d1:
        yield d
        d += timedelta(days=1)


def _cell_time_to_minutes(val) -> int | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.hour * 60 + val.minute
    if isinstance(val, (int, float)):
        return int(round(float(val) * 24 * 60))
    s = str(val).strip()
    if s in {"0:00+1", "24:00", "0:00+1"}:
        return 24 * 60
    if ":" in s:
        parts = s.replace("+1", "").split(":")
        return int(parts[0]) * 60 + int(parts[1])
    try:
        return int(round(float(s) * 24 * 60))
    except ValueError:
        return None


def load_attachment1() -> dict:
    wb = openpyxl.load_workbook(attach_path("附件1.xlsx"), data_only=True)
    ws = wb.active
    minutes, price, load, pv = [], [], [], []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        m = _cell_time_to_minutes(row[0])
        if m is None:
            continue
        minutes.append(m)
        price.append(float(row[1]))
        load.append(float(row[2]))
        pv.append(float(row[3]))
    minutes = np.array(minutes, dtype=int)
    order = np.argsort(minutes)
    minutes = minutes[order]
    assert minutes.tolist() == list(range(10, 1440 + 1, 10)), minutes[:5]
    return {
        "minutes": minutes,
        "price": np.array(price, dtype=float)[order],
        "load": np.array(load, dtype=float)[order],
        "pv": np.array(pv, dtype=float)[order],
    }


def _load_grid_sheet(path: Path, sheet: str | None = None) -> tuple[list[date], np.ndarray]:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws = wb[sheet] if sheet else wb.active
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    assert len(header) == 145, len(header)
    dates = []
    data = []
    for row in rows[1:]:
        if row[0] is None:
            continue
        dates.append(serial_to_date(row[0]))
        data.append([float(x) for x in row[1:]])
    arr = np.array(data, dtype=float)
    assert arr.shape == (365, T), arr.shape
    return dates, arr


def load_attachment2() -> dict:
    path = attach_path("附件2.xlsx")
    dates, load = _load_grid_sheet(path, "小区负载")
    dates2, pv = _load_grid_sheet(path, "光伏发电实际功率")
    assert dates == dates2
    return {"dates": dates, "load": load, "pv": pv}


def load_attachment4() -> dict:
    dates, price = _load_grid_sheet(attach_path("附件4.xlsx"))
    return {"dates": dates, "price": price}


def load_attachment3() -> dict:
    """forecast[(date, hour)] -> array shape (24,) power at t0+1h ... t0+24h."""
    wb = openpyxl.load_workbook(attach_path("附件3.xlsx"), data_only=True)
    ws = wb.active
    forecast = {}
    current_day = None
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] not in (None, ""):
            raw = row[0]
            if isinstance(raw, datetime):
                current_day = raw.date()
            elif isinstance(raw, date):
                current_day = raw
            else:
                s = str(raw).replace("年", "-").replace("月", "-").replace("日", "")
                parts = s.replace("/", "-").split("-")
                current_day = date(int(parts[0]), int(parts[1]), int(parts[2]))
        hour_s = str(row[1]).strip()
        hour = int(hour_s.split(":")[0])
        vals = np.array([float(x) for x in row[2:26]], dtype=float)
        forecast[(current_day, hour)] = vals
    return {"forecast": forecast}


def interpolate_hourly_forecast(fc24: np.ndarray, issue_hour: int) -> np.ndarray:
    """把 24 个整点预报插值到当天 144 个 10 分钟决策区间。

    fc24[k] 是发布时间 issue_hour 对 issue_hour+(k+1) 小时整点的功率。
    按节点起点口径，该整点代表其后 10 分钟；落地插值点与附件列一致，
    仍用 (t+1)/6 小时，与「第 t 列对应区间起点」对齐。
    """
    out = np.full(T, np.nan, dtype=float)
    # hourly points relative to 0:00 of that calendar day
    # k=0..23 -> time = issue_hour + (k+1) hours
    hour_abs = np.arange(1, 25) + issue_hour  # 1..24 if issue 0
    values = fc24.copy()
    # For interpolation we also need the issue instant. Night PV ~ 0.
    t_hours = hour_abs.astype(float)
    v = values
    # slot t (0-based) ends at (t+1)*10 minutes = (t+1)/6 hours
    slot_end_h = np.arange(1, T + 1) / 6.0
    for i, th in enumerate(slot_end_h):
        if th <= issue_hour:
            continue
        if th > hour_abs[-1]:
            continue
        out[i] = float(np.interp(th, t_hours, v))
    # 0:00 issue: slots before 1:00 have no positive hourly fc (hours 1-6 often 0)
    if issue_hour == 0:
        # interpolate including 0:00 = 0 at night
        t_ext = np.concatenate(([0.0], t_hours))
        v_ext = np.concatenate(([0.0], v))
        out = np.array([float(np.interp(th, t_ext, v_ext)) for th in slot_end_h])
    return out


def copy_template(template_name: str, dest: Path) -> openpyxl.Workbook:
    src = attach_path(Path("附件5") / template_name)
    wb = openpyxl.load_workbook(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    wb.save(dest)
    return openpyxl.load_workbook(dest)


def write_result1(path: Path, g: np.ndarray, c: np.ndarray, d: np.ndarray, s0: float, sT: float):
    wb = copy_template("result1.xlsx", path)
    ws = wb["计划购电量"]
    for i in range(T):
        ws.cell(i + 2, 2, round(float(g[i]), 4))
    blocks = block_charge_discharge_clock(c, d)
    ws2 = wb["充放电量"]
    for b, (cs, ds) in enumerate(blocks):
        ws2.cell(b + 2, 2, round(float(cs), 4))
        ws2.cell(b + 2, 3, round(float(ds), 4))
    ws2.cell(2, 5, round(float(s0), 4))
    ws2.cell(3, 5, round(float(sT), 4))
    wb.save(path)


def block_charge_discharge(c: np.ndarray, d: np.ndarray) -> list[tuple[float, float]]:
    """按附件列顺序每 24 步切一块（第二、三问沿用原回测切块）。"""
    out = []
    for b in range(6):
        sl = slice(b * 24, (b + 1) * 24)
        out.append((float(c[sl].sum()), float(d[sl].sum())))
    return out


def to_clock_order(arr: np.ndarray) -> np.ndarray:
    """附件最后一列是当天 0:00–0:10，循环并到最前，得到时钟顺序。"""
    a = np.asarray(arr, dtype=float)
    return np.concatenate([a[-1:], a[:-1]])


def block_charge_discharge_clock(c: np.ndarray, d: np.ndarray) -> list[tuple[float, float]]:
    """第一问四小时块按时钟切：0:00–4:00 含 0:00–0:10 至 3:50–4:00。"""
    return block_charge_discharge(to_clock_order(c), to_clock_order(d))


def specified_slot_indices() -> dict[str, int]:
    """节点数据决定其后 10 分钟。10:00 列对应 10:00–10:10，下标 59。"""
    labels = ["10:00-10:10", "12:00-12:10", "14:00-14:10", "16:00-16:10", "18:00-18:10", "20:00-20:10"]
    hours = [10, 12, 14, 16, 18, 20]
    return {lab: h * 6 - 1 for lab, h in zip(labels, hours)}
