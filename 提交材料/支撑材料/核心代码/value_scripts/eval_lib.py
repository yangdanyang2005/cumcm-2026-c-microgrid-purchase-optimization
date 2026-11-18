"""评价四个子问题运行效果：费用、紧急购电、浪费、预测、敏感性。"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import openpyxl

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import mpl_backend  # noqa: F401

from lp_microgrid import dispatch_realtime, solve_day
from lp_stochastic import settle_day
from utils import (
    DATE_END,
    DATE_FEB1,
    DT_H,
    E_INIT,
    ETA,
    RESULTS_DIR,
    SOLUTION_DIR,
    T,
    daterange,
    load_attachment1,
    load_attachment2,
    load_attachment3,
    load_attachment4,
    serial_to_date,
)

EM_THR = 1e-6
VALUE_DIR = RESULTS_DIR / "value"
FIG_DIR = VALUE_DIR / "figures"

XLSX_NAMES = {
    "p1": ("result1.xlsx", "result1_新.xlsx"),
    "p2": ("result2.xlsx", "result2_新.xlsx"),
    "p3": ("result3.xlsx", "result3_新.xlsx"),
    "p42": ("result4-2.xlsx", "result4-2_新.xlsx", "result4_2.xlsx"),
    "p43": ("result4-3.xlsx", "result4-3_新.xlsx", "result4_3.xlsx"),
}

JSON_NAMES = {
    "p1": "problem1.json",
    "p2": "problem2_classified.json",
    "p3": "problem3_adaptive.json",
    "p4": "problem4_official.json",
    "p42": "problem4_official_42.json",
    "p43": "problem4_official_43.json",
    "p4fc": "problem4_forecast.json",
    "perfect": "perfect_outputs/perfect_information_all_questions.json",
    "perfect_daily": "perfect_outputs/perfect_information_all_questions_daily.csv",
}


def _to_py(x):
    if isinstance(x, dict):
        return {str(k) if isinstance(k, date) else k: _to_py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_py(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, date):
        return x.isoformat()
    if isinstance(x, Path):
        return str(x)
    return x


def dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_py(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def eval_days() -> list[date]:
    return list(daterange(DATE_FEB1, DATE_END))


def search_roots() -> list[Path]:
    roots = [
        RESULTS_DIR,
        ROOT / "results",
        ROOT.parent / "results",
        SOLUTION_DIR,
        SOLUTION_DIR / "results",
        Path(r"D:\VSCode\code\shuxuejianmo_code\results"),
        Path(r"c:\Users\Wyf\OneDrive\Desktop\高教社大学生数学建模竞赛\解题过程\国赛解题（决策影响10分钟后结果）"),
    ]
    out, seen = [], set()
    for p in roots:
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp in seen:
            continue
        seen.add(rp)
        if rp.exists():
            out.append(rp)
    return out


def find_file(names: tuple[str, ...] | str, extra: list[Path] | None = None) -> Path | None:
    cands = [names] if isinstance(names, str) else list(names)
    extras = extra or []
    for base in extras + search_roots():
        for name in cands:
            p = base / name if base.is_dir() else base
            if p.is_file():
                return p
    return None


def load_json(rel: str) -> dict:
    p = RESULTS_DIR / rel
    if not p.exists():
        found = find_file(Path(rel).name)
        if found is None:
            raise FileNotFoundError(rel)
        p = found
    return json.loads(p.read_text(encoding="utf-8"))


def storage_loss(charge: float, discharge: float) -> float:
    return float(charge) * (1.0 - ETA) + float(discharge) * (1.0 / ETA - 1.0)


def tail_stats(values: np.ndarray, q: float = 0.95) -> dict:
    x = np.asarray(values, float)
    if x.size == 0:
        return {"p95": 0.0, "max": 0.0, "cvar95": 0.0, "mean": 0.0, "median": 0.0}
    k = max(1, int(np.ceil((1.0 - q) * x.size)))
    worst = np.sort(x)[-k:]
    return {
        "p95": float(np.quantile(x, q)),
        "max": float(np.max(x)),
        "cvar95": float(np.mean(worst)),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "worst_share_days": int(k),
    }


def emergency_rates(daily_e: np.ndarray, slot_e: np.ndarray | None, n_days: int) -> dict:
    day_hit = int(np.sum(np.asarray(daily_e) > EM_THR))
    out = {
        "emergency_days": day_hit,
        "n_days": int(n_days),
        "day_rate": day_hit / n_days if n_days else 0.0,
    }
    if slot_e is not None:
        n_slot = int(n_days * T)
        hit = int(np.sum(np.asarray(slot_e) > EM_THR))
        out["emergency_slots"] = hit
        out["slot_rate"] = hit / n_slot if n_slot else 0.0
    else:
        out["emergency_slots"] = None
        out["slot_rate"] = None
    return out


def cost_gap(actual: float, ideal: float) -> dict:
    extra = float(actual) - float(ideal)
    return {
        "actual_yuan": float(actual),
        "ideal_yuan": float(ideal),
        "extra_yuan": extra,
        "extra_pct": extra / float(ideal) * 100.0 if ideal else 0.0,
        "efficiency": float(ideal) / float(actual) if actual else 0.0,
    }


def error_pack(pred: np.ndarray, actual: np.ndarray, power: bool = True) -> dict:
    pred = np.asarray(pred, float)
    actual = np.asarray(actual, float)
    err = pred - actual
    abs_e = np.abs(err)
    slot_mae = float(np.mean(abs_e))
    slot_rmse = float(np.sqrt(np.mean(err**2)))
    scale = DT_H if power else 1.0
    daily_pred = pred.reshape(-1, T).sum(axis=1) * scale
    daily_real = actual.reshape(-1, T).sum(axis=1) * scale
    daily_abs = np.abs(daily_pred - daily_real)
    daily_slot_mae = abs_e.reshape(-1, T).mean(axis=1)
    mean_abs = float(np.mean(np.abs(actual)))
    nz = np.abs(actual) > (10.0 if power else 1e-3)
    mape = float(np.mean(abs_e[nz] / np.abs(actual[nz]))) * 100.0 if np.any(nz) else 0.0
    return {
        "slot_mae": slot_mae,
        "slot_rmse": slot_rmse,
        "slot_mape_pct": mape,
        "rel_mae": slot_mae / mean_abs if mean_abs else 0.0,
        "daily_energy_mae": float(np.mean(daily_abs)),
        "daily_energy_rmse": float(np.sqrt(np.mean((daily_pred - daily_real) ** 2))),
        "daily_mean_slot_mae": float(np.mean(daily_slot_mae)),
        "bias": float(np.mean(err)),
        "n_forecasts": int(pred.size),
        "n_days": int(pred.shape[0]),
    }


def period_slot_count(lab: str) -> int:
    left, right = str(lab).split("-", 1)

    def _mins(s: str) -> int:
        plus = 1440 if "+1" in s else 0
        hh, mm = s.replace("+1", "").split(":")
        return int(hh) * 60 + int(mm) + plus

    return max(1, (_mins(right) - _mins(left)) // 10)


def load_attachments() -> dict:
    att1 = load_attachment1()
    att2 = load_attachment2()
    try:
        att3 = load_attachment3()
    except Exception as exc:
        att3 = {"forecast": {}, "error": str(exc)}
    try:
        att4 = load_attachment4()
    except Exception as exc:
        att4 = {"dates": att2["dates"], "price": None, "error": str(exc)}
    idx = {d: i for i, d in enumerate(att2["dates"])}
    return {"att1": att1, "att2": att2, "att3": att3, "att4": att4, "idx": idx}


def load_perfect() -> dict:
    js = load_json(JSON_NAMES["perfect"])
    daily = {}
    p = RESULTS_DIR / JSON_NAMES["perfect_daily"]
    if not p.exists():
        found = find_file("perfect_information_all_questions_daily.csv")
        p = found if found is not None else p
    if p.exists():
        import csv

        with p.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                row = {(k or "").lstrip("\ufeff").strip(): v for k, v in raw.items()}
                if not row.get("case") or not row.get("date"):
                    continue
                daily.setdefault(row["case"], {})[row["date"]] = {
                    "cost": float(row["purchase_cost_yuan"]),
                    "energy": float(row["purchase_energy_kwh"]),
                    "load": float(row["load_energy_kwh"]),
                    "pv_available": float(row["pv_available_kwh"]),
                    "pv_used": float(row["pv_used_kwh"]),
                    "charge": float(row["charge_kwh"]),
                    "discharge": float(row["discharge_kwh"]),
                    "soc_start": float(row["soc_start_kwh"]),
                    "soc_end": float(row["soc_end_kwh"]),
                }
    return {"json": js, "daily": daily}


def find_xlsx(key: str, hinted: str | None = None) -> Path | None:
    extra = []
    if hinted:
        hp = Path(hinted)
        extra.append(hp.parent)
        if hp.is_file():
            return hp
    return find_file(XLSX_NAMES[key], extra=extra)


def _read_plan_sheet(ws) -> dict[date, np.ndarray]:
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        d = serial_to_date(row[0])
        vals = [0.0 if x is None else float(x) for x in row[1 : 1 + T]]
        if len(vals) < T:
            vals += [0.0] * (T - len(vals))
        out[d] = np.asarray(vals[:T], float)
    return out


def _read_emergency_sheet(ws) -> tuple[dict[date, float], int]:
    daily: dict[date, float] = {}
    n_slots = 0
    cur = None
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] not in (None, ""):
            cur = serial_to_date(row[0])
        if cur is None or row[2] in (None, ""):
            continue
        qty = float(row[2])
        daily[cur] = daily.get(cur, 0.0) + qty
        if row[1] not in (None, ""):
            n_slots += period_slot_count(row[1])
    return daily, n_slots


def _read_charge_sheet(ws) -> dict[date, dict]:
    out: dict[date, dict] = {}
    cur = None
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] not in (None, ""):
            cur = serial_to_date(row[0])
            out.setdefault(cur, {"charge": 0.0, "discharge": 0.0, "s0": None, "sT": None})
        if cur is None:
            continue
        rec = out[cur]
        if row[2] not in (None, ""):
            rec["charge"] += float(row[2])
        if row[3] not in (None, ""):
            rec["discharge"] += float(row[3])
        if row[4] in ("0:00", "00:00") and row[5] not in (None, ""):
            rec["s0"] = float(row[5])
        if row[4] in ("24:00", "0:00+1") and row[5] not in (None, ""):
            rec["sT"] = float(row[5])
    return out


def load_strategy_xlsx(path: Path, adjusted: bool = False) -> dict:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    names = set(wb.sheetnames)
    g0 = _read_plan_sheet(wb["计划购电量"]) if "计划购电量" in names else {}
    g_adj = {}
    if adjusted and "调整购电量" in names:
        g_adj = _read_plan_sheet(wb["调整购电量"])
    e_daily, e_slots = ({}, 0)
    if "紧急购电量" in names:
        e_daily, e_slots = _read_emergency_sheet(wb["紧急购电量"])
    cd = _read_charge_sheet(wb["充放电量"]) if "充放电量" in names else {}
    wb.close()
    return {
        "path": str(path),
        "g0": g0,
        "g_adj": g_adj,
        "g": g_adj if g_adj else g0,
        "e_daily": e_daily,
        "e_slots_from_periods": e_slots,
        "cd": cd,
        "adjusted": adjusted,
    }


def reconstruct_day(price, load, pv, g_contract, s_init, g0=None, cost_fn=None) -> dict:
    if g0 is not None and cost_fn is not None:
        rt = dispatch_realtime(price, load, pv, g_contract, s_init)
        e = np.asarray(rt["e"], float)
        cost = float(cost_fn(price, g0, g_contract, e))
        g_use = np.asarray(rt["g"], float)
        g_plan = np.asarray(g_contract, float)
    else:
        rt = settle_day(price, load, pv, g_contract, s_init)
        e = np.asarray(rt["e"], float)
        cost = float(rt["cost"])
        g_use = np.asarray(rt["g_use"], float)
        g_plan = np.asarray(rt["g"], float)
    c = np.asarray(rt["c"], float)
    d = np.asarray(rt["d"], float)
    w = np.asarray(rt["w"], float)
    pv_e = np.clip(pv, 0, None) * DT_H
    return {
        "g": g_plan,
        "g_use": g_use,
        "c": c,
        "d": d,
        "w": w,
        "e": e,
        "s0": float(rt["s0"]),
        "sT": float(rt["sT"]),
        "cost": cost,
        "plan_kwh": float(g_plan.sum()),
        "use_kwh": float(g_use.sum()),
        "emergency_kwh": float(e.sum()),
        "charge_kwh": float(c.sum()),
        "discharge_kwh": float(d.sum()),
        "pv_available_kwh": float(pv_e.sum()),
        "pv_used_kwh": float(w.sum()),
        "pv_curtail_kwh": float((pv_e - w).sum()),
        "storage_loss_kwh": storage_loss(c.sum(), d.sum()),
        "load_kwh": float((load * DT_H).sum()),
    }


def reconstruct_year(
    days: list[date],
    prices,
    load,
    pv,
    g_map: dict,
    idx: dict,
    s0: float,
    g0_map: dict | None = None,
    cost_fn=None,
    label: str = "",
) -> dict[date, dict]:
    rec = {}
    s = float(s0)
    for n, d in enumerate(days):
        i = idx[d]
        price = prices if np.ndim(prices) == 1 else prices[i]
        g = g_map[d]
        g0 = None if g0_map is None else g0_map.get(d, g)
        rec[d] = reconstruct_day(price, load[i], pv[i], g, s, g0=g0, cost_fn=cost_fn)
        s = rec[d]["sT"]
        if label and n % 40 == 0:
            print(f"  还原{label} {d} 费用 {rec[d]['cost']:.1f} 紧急 {rec[d]['emergency_kwh']:.1f}")
    return rec


def summarize_traces(rec: dict[date, dict], days: list[date], xlsx_e: dict | None = None) -> dict:
    daily_e = np.array(
        [
            float((xlsx_e or {}).get(d, rec[d]["emergency_kwh"])) if d in rec else float((xlsx_e or {}).get(d, 0.0))
            for d in days
        ],
        float,
    )
    if rec:
        slot_e = np.vstack([rec[d]["e"] for d in days])
        cost = float(sum(rec[d]["cost"] for d in days))
        plan = float(sum(rec[d]["plan_kwh"] for d in days))
        curtail = float(sum(rec[d]["pv_curtail_kwh"] for d in days))
        pv_av = float(sum(rec[d]["pv_available_kwh"] for d in days))
        pv_used = float(sum(rec[d]["pv_used_kwh"] for d in days))
        charge = float(sum(rec[d]["charge_kwh"] for d in days))
        discharge = float(sum(rec[d]["discharge_kwh"] for d in days))
        loss = float(sum(rec[d]["storage_loss_kwh"] for d in days))
        load_e = float(sum(rec[d]["load_kwh"] for d in days))
        em_kwh = float(sum(rec[d]["emergency_kwh"] for d in days))
    else:
        slot_e = None
        cost = plan = curtail = pv_av = pv_used = charge = discharge = loss = load_e = em_kwh = 0.0
    if xlsx_e:
        em_kwh = float(sum(xlsx_e.get(d, 0.0) for d in days))
        daily_e = np.array([float(xlsx_e.get(d, 0.0)) for d in days], float)
    rates = emergency_rates(daily_e, None if slot_e is None else slot_e.ravel(), len(days))
    if slot_e is not None:
        rates["slot_rate"] = float(np.mean(slot_e > EM_THR))
        rates["emergency_slots"] = int(np.sum(slot_e > EM_THR))
    return {
        "cost_yuan": cost,
        "plan_kwh": plan,
        "emergency_kwh": em_kwh,
        "load_kwh": load_e,
        "pv_available_kwh": pv_av,
        "pv_used_kwh": pv_used,
        "pv_curtail_kwh": curtail,
        "pv_curtail_rate": curtail / pv_av if pv_av else 0.0,
        "charge_kwh": charge,
        "discharge_kwh": discharge,
        "storage_loss_kwh": loss,
        "storage_loss_vs_throughput": loss / (charge + discharge) if (charge + discharge) else 0.0,
        "storage_loss_vs_load": loss / load_e if load_e else 0.0,
        "emergency": {**rates, **tail_stats(daily_e)},
        "daily_emergency_kwh": daily_e.tolist(),
        "daily_cost_yuan": [float(rec[d]["cost"]) for d in days] if rec else [],
        "daily_curtail_kwh": [float(rec[d]["pv_curtail_kwh"]) for d in days] if rec else [],
        "daily_loss_kwh": [float(rec[d]["storage_loss_kwh"]) for d in days] if rec else [],
        "n_days": len(days),
    }


def write_daily_csv(path: Path, days: list[date], rec: dict[date, dict], perfect_daily: dict | None = None) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "date",
        "cost_yuan",
        "perfect_cost_yuan",
        "extra_cost_yuan",
        "emergency_kwh",
        "plan_kwh",
        "load_kwh",
        "pv_available_kwh",
        "pv_used_kwh",
        "pv_curtail_kwh",
        "charge_kwh",
        "discharge_kwh",
        "storage_loss_kwh",
        "soc_start_kwh",
        "soc_end_kwh",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for d in days:
            row = rec[d]
            key = d.isoformat()
            pc = None
            if perfect_daily and key in perfect_daily:
                pc = perfect_daily[key]["cost"]
            w.writerow(
                {
                    "date": key,
                    "cost_yuan": row["cost"],
                    "perfect_cost_yuan": pc if pc is not None else "",
                    "extra_cost_yuan": (row["cost"] - pc) if pc is not None else "",
                    "emergency_kwh": row["emergency_kwh"],
                    "plan_kwh": row["plan_kwh"],
                    "load_kwh": row["load_kwh"],
                    "pv_available_kwh": row["pv_available_kwh"],
                    "pv_used_kwh": row["pv_used_kwh"],
                    "pv_curtail_kwh": row["pv_curtail_kwh"],
                    "charge_kwh": row["charge_kwh"],
                    "discharge_kwh": row["discharge_kwh"],
                    "storage_loss_kwh": row["storage_loss_kwh"],
                    "soc_start_kwh": row["s0"],
                    "soc_end_kwh": row["sT"],
                }
            )


def eval_problem1(p1: dict, perfect: dict) -> dict:
    g = np.asarray(p1["g"], float)
    c = np.asarray(p1["c"], float)
    d = np.asarray(p1["d"], float)
    load = np.asarray(p1["load"], float)
    pv = np.asarray(p1["pv"], float)
    e = np.zeros(T)
    w = load * DT_H - g - e - d + c
    pv_e = np.clip(pv, 0, None) * DT_H
    w = np.clip(w, 0, None)
    cost = float(p1["table1"]["全天购电费"])
    ideal = float(perfect["json"]["cases"]["q1_single_day"]["purchase_cost_yuan"])
    no_st = float(perfect["json"]["cases"]["q1_single_day"]["no_storage_cost_yuan"])
    curtail = float((pv_e - np.minimum(w, pv_e)).sum())
    loss = storage_loss(c.sum(), d.sum())
    return {
        "period": "附件1代表日",
        "official_strategy": "已知全天信息的循环储能调度",
        "price": cost_gap(cost, ideal),
        "vs_no_storage": cost_gap(cost, no_st),
        "purchase_kwh": float(g.sum()),
        "emergency": {
            **emergency_rates(np.array([0.0]), e, 1),
            **tail_stats(np.array([0.0])),
            "emergency_kwh": 0.0,
        },
        "waste": {
            "pv_available_kwh": float(pv_e.sum()),
            "pv_used_kwh": float(np.minimum(w, pv_e).sum()),
            "pv_curtail_kwh": curtail,
            "pv_curtail_rate": curtail / float(pv_e.sum()) if pv_e.sum() else 0.0,
            "charge_kwh": float(c.sum()),
            "discharge_kwh": float(d.sum()),
            "storage_loss_kwh": loss,
            "storage_loss_vs_throughput": loss / float(c.sum() + d.sum()),
            "note": "问题1已知全天数据，弃光来自储能功率/容量约束，不是预测误差。",
        },
        "forecast": {"applicable": False, "note": "问题1不需要预测。"},
        "check": p1.get("check", {}),
        "arrays": {"g": g, "c": c, "d": d, "w": w, "e": e, "load": load, "pv": pv, "price": np.asarray(p1["price"], float)},
    }


def official_metrics_block(js: dict, key: str) -> dict:
    return dict(js.get("metrics", {}).get(key, {}))
