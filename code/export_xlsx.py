"""把各问关键结果写成总结性工作簿，并按新时间口径刷新已有回测表。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import importlib

from expected import P1, P2, P3, P42, P43, P4_FORECAST
from utils import RESULTS_DIR, specified_slot_indices

_p2 = importlib.import_module("2")
merge_emergency = _p2.merge_emergency
shift_emergency_label = _p2.shift_emergency_label

def _save_wb(wb, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        wb.save(path)
        print("已写入", path.name)
        return path
    except PermissionError:
        alt = path.with_name(path.stem + "_新" + path.suffix)
        try:
            wb.save(alt)
            print("原文件正在被占用，已改写到", alt.name)
            return alt
        except PermissionError:
            print("未能写入", path.name, "请先关闭该 Excel 文件")
            return path


HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
HEADER_FONT = Font(color="FFFFFF", bold=True, name="微软雅黑", size=11)
BODY_FONT = Font(name="微软雅黑", size=10)
THIN = Border(
    left=Side(style="thin", color="B0B0B0"),
    right=Side(style="thin", color="B0B0B0"),
    top=Side(style="thin", color="B0B0B0"),
    bottom=Side(style="thin", color="B0B0B0"),
)
ALT_FILL = PatternFill("solid", fgColor="D6E3F0")


def _style_header(ws, ncols: int):
    for c in range(1, ncols + 1):
        cell = ws.cell(1, c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = THIN


def _style_body(ws, nrows: int, ncols: int):
    for r in range(2, nrows + 1):
        for c in range(1, ncols + 1):
            cell = ws.cell(r, c)
            cell.font = BODY_FONT
            cell.border = THIN
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            if r % 2 == 0:
                cell.fill = ALT_FILL


def _autosize(ws, min_w=12, max_w=28):
    for col in ws.columns:
        letter = get_column_letter(col[0].column)
        width = min_w
        for cell in col:
            if cell.value is None:
                continue
            width = max(width, min(max_w, len(str(cell.value)) + 2))
        ws.column_dimensions[letter].width = width
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def _write_sheet(wb, name: str, headers: list[str], rows: list[list]):
    if name in wb.sheetnames:
        del wb[name]
    ws = wb.create_sheet(name)
    for j, h in enumerate(headers, 1):
        ws.cell(1, j, h)
    for i, row in enumerate(rows, 2):
        for j, v in enumerate(row, 1):
            ws.cell(i, j, v)
    _style_header(ws, len(headers))
    _style_body(ws, 1 + len(rows), len(headers))
    _autosize(ws)
    return ws


def _new_wb() -> openpyxl.Workbook:
    wb = openpyxl.Workbook()
    default = wb.active
    wb.remove(default)
    return wb


def _round(v, nd=4):
    if v is None:
        return None
    return round(float(v), nd)


def write_problem1_summary(data: dict | None = None, path: Path | None = None) -> Path:
    if data is None:
        data = json.loads((RESULTS_DIR / "problem1.json").read_text(encoding="utf-8"))
    path = path or RESULTS_DIR / "result1_汇总.xlsx"
    t1, t2, chk, st = data["table1"], data["table2"], data["check"], data["data_stats"]
    wb = _new_wb()
    _write_sheet(
        wb,
        "总览",
        ["项目", "数值", "单位"],
        [
            ["全天购电费", _round(t1["全天购电费"], 3), "元"],
            ["全天购电量", _round(t1["全天购电量"], 3), "千瓦时"],
            ["起始储电量", _round(t2["s0"], 2), "千瓦时"],
            ["终止储电量", _round(t2["sT"], 2), "千瓦时"],
            ["负载电量", _round(st["load_kwh"], 3), "千瓦时"],
            ["光伏电量", _round(st["pv_kwh"], 3), "千瓦时"],
            ["充电合计", _round(t2["charge_sum"], 3), "千瓦时"],
            ["放电合计", _round(t2["discharge_sum"], 3), "千瓦时"],
            ["弃光", _round(t2["curtail_sum"], 4), "千瓦时"],
            ["最低电价", _round(st["price_min"], 4), "元/千瓦时"],
            ["最高电价", _round(st["price_max"], 4), "元/千瓦时"],
            ["光伏最大功率", _round(st["pv_max"], 3), "千瓦"],
            ["功率平衡残差", chk["max_balance_abs"], "千瓦时"],
            ["储电量箱约束", "满足" if chk["soc_box_ok"] else "不满足", ""],
            ["时间口径", "节点数据决定其后10分钟", ""],
        ],
    )
    slot_rows = [[k, _round(t1[k], 4)] for k in P1["slots"]]
    slot_rows.append(["全天购电量", _round(t1["全天购电量"], 4)])
    slot_rows.append(["全天购电费", _round(t1["全天购电费"], 4)])
    _write_sheet(wb, "表1指定时段购电", ["时间段", "计划购电量"], slot_rows)
    _write_sheet(
        wb,
        "表2分时段充放电",
        ["时间段", "充电量", "放电量"],
        [[b["period"], _round(b["charge"], 3), _round(b["discharge"], 3)] for b in t2["blocks"]],
    )
    if "g" in data:
        hours = [(i + 1) / 6.0 for i in range(len(data["g"]))]
        seq = []
        s_prev = data["s0"]
        for i, h in enumerate(hours):
            seq.append(
                [
                    h,
                    _round(data["price"][i], 4),
                    _round(data["load"][i], 4),
                    _round(data["pv"][i], 4),
                    _round(data["g"][i], 4),
                    _round(data["c"][i], 4),
                    _round(data["d"][i], 4),
                    _round(data["s"][i], 4),
                    _round(s_prev, 4),
                ]
            )
            s_prev = data["s"][i]
        _write_sheet(
            wb,
            "全日序列",
            ["区间起点小时", "电价", "负载功率", "光伏功率", "购电量", "充电量", "放电量", "时段末储电量", "时段初储电量"],
            seq,
        )
    return _save_wb(wb, path)


def refresh_problem2_paper(data: dict) -> dict:
    if data.get("time_align") == "node_start" and not data.get("paper_daily"):
        return data
    slots = specified_slot_indices()
    for day, daily in data.get("paper_daily", {}).items():
        if day not in data.get("paper", {}):
            continue
        g = daily["g"]
        for lab, i in slots.items():
            data["paper"][day]["table1"][lab] = float(g[i])
        if "e" in daily:
            data["paper"][day]["table3"] = [list(x) for x in merge_emergency(np.asarray(daily["e"], float))]
    data["time_align"] = "node_start"
    return data


def refresh_problem3_paper(data: dict) -> dict:
    slots = specified_slot_indices()
    if data.get("paper_daily"):
        for day, daily in data["paper_daily"].items():
            if day not in data.get("paper", {}):
                continue
            g = daily["g"]
            for lab, i in slots.items():
                data["paper"][day]["table1"][lab] = float(g[i])
            if "e" in daily:
                data["paper"][day]["table3"] = [list(x) for x in merge_emergency(np.asarray(daily["e"], float))]
        data["time_align"] = "node_start"
        return data
    if data.get("time_align") == "node_start":
        return data
    for day, exp in P3["paper"].items():
        if day not in data.get("paper", {}):
            continue
        for lab, v in exp["slots"].items():
            data["paper"][day]["table1"][lab] = float(v)
        t3 = data["paper"][day].get("table3") or []
        data["paper"][day]["table3"] = [[shift_emergency_label(lab), qty] for lab, qty in t3]
    data["time_align"] = "node_start"
    return data


def write_problem2_summary(data: dict | None = None, path: Path | None = None) -> Path:
    if data is None:
        data = json.loads((RESULTS_DIR / "problem2_classified.json").read_text(encoding="utf-8"))
    data = refresh_problem2_paper(data)
    path = path or RESULTS_DIR / "result2_汇总.xlsx"
    m = data["metrics"]
    names = {"NAIVE": "朴素策略", "EVP": "条件均值", "NV": "独立报童", "RP": "随机规划", "WS": "完全信息"}
    wb = _new_wb()
    _write_sheet(
        wb,
        "策略对比",
        ["策略", "购电费", "紧急购电量", "紧急购电率", "紧急天数"],
        [
            [
                names[k],
                _round(m[k]["cost"], 2),
                _round(m[k]["emergency_kwh"], 2),
                _round(100 * m[k].get("emergency_rate", 0), 3) if "emergency_rate" in m[k] else None,
                m[k].get("emergency_days"),
            ]
            for k in ("NAIVE", "EVP", "NV", "RP", "WS")
            if k in m
        ]
        + [
            ["随机规划相对条件均值节省", _round(m.get("VSS"), 2), "元", "", ""],
            ["完全信息价值", _round(m.get("EVPI"), 2), "元", "", ""],
        ],
    )
    pred = data["pred_err_feb_dec"]
    _write_sheet(
        wb,
        "预测误差",
        ["指标", "数值"],
        [
            ["负载平均绝对误差", _round(pred["load_mae"], 2)],
            ["光伏平均绝对误差", _round(pred["pv_mae"], 2)],
            ["九成区间覆盖率", _round(pred["cover90"], 3)],
            ["八十分位针球损失", _round(pred["pinball80"], 2)],
            ["1月1日起始储电量", _round(data["s_jan1"], 2)],
            ["2月1日起始储电量", _round(data["s_feb1_start"], 2)],
        ],
    )
    _write_sheet(
        wb,
        "月度费用",
        ["月份", "购电费", "紧急购电量", "紧急购电率", "紧急天数"],
        [
            [rec["month"], _round(rec["cost"], 2), _round(rec["emergency_kwh"], 2), _round(100 * rec["emergency_rate"], 3), rec.get("emergency_days")]
            for rec in data["monthly_cost"]
        ],
    )
    slot_headers = ["时间段"] + list(data["paper"])
    slot_rows = []
    for lab in P2["paper"]["2025-03-20"]["slots"]:
        slot_rows.append([lab] + [_round(data["paper"][d]["table1"][lab], 4) for d in data["paper"]])
    for key, title in (("全天购电量", "全天计划购电量"), ("全天购电费", "全天购电费"), ("紧急购电费", "其中紧急电费")):
        slot_rows.append([title] + [_round(data["paper"][d]["table1"][key], 4) for d in data["paper"]])
    _write_sheet(wb, "表1指定四日购电", slot_headers, slot_rows)
    t2_rows = []
    for d, rec in data["paper"].items():
        t2 = rec["table2"]
        t2_rows.append([d, "起始储电量", _round(t2["s0"], 2), "", ""])
        t2_rows.append([d, "终止储电量", _round(t2["sT"], 2), "", ""])
        for b in t2["blocks"]:
            t2_rows.append([d, b["period"], _round(b["charge"], 2), _round(b["discharge"], 2), ""])
    _write_sheet(wb, "表2充放电", ["日期", "项目", "充电量或储电量", "放电量", "备注"], t2_rows)
    t3_rows = []
    for d, rec in data["paper"].items():
        items = rec.get("table3") or []
        if not items:
            t3_rows.append([d, "无紧急购电", 0])
            continue
        for lab, qty in items:
            t3_rows.append([d, lab, _round(qty, 4)])
    _write_sheet(wb, "表3紧急购电", ["日期", "时间段", "购电量"], t3_rows)
    return _save_wb(wb, path)


def write_problem3_summary(data: dict | None = None, path: Path | None = None) -> Path:
    if data is None:
        data = json.loads((RESULTS_DIR / "problem3_adaptive.json").read_text(encoding="utf-8"))
    data = refresh_problem3_paper(data)
    path = path or RESULTS_DIR / "result3_汇总.xlsx"
    names = {
        "fc_roll": "只信预报滚动",
        "hist_roll": "只信历史滚动",
        "dma_static": "仅零点自适应",
        "dma_roll": "自适应滚动",
    }
    m = data["metrics"]
    wb = _new_wb()
    _write_sheet(
        wb,
        "策略对比",
        ["策略", "总费用", "紧急购电量", "紧急天数"],
        [
            [names[k], _round(m[k]["cost"], 2), _round(m[k]["emergency_kwh"], 2), m[k]["emergency_days"]]
            for k in ("fc_roll", "hist_roll", "dma_static", "dma_roll")
        ]
        + [
            ["相对仅零点节省", _round(data.get("save_vs_static"), 2), "元", ""],
            ["相对只信预报节省", _round(data.get("save_vs_fc"), 2), "元", ""],
            ["相对只信历史节省", _round(data.get("save_vs_hist"), 2), "元", ""],
            ["平均预报权重", _round(data["w_mean_feb_dec"], 3), "", ""],
            ["校正预报白天误差", _round(data["mae_fc"], 2), "千瓦", ""],
            ["历史模型白天误差", _round(data["mae_hist"], 2), "千瓦", ""],
            ["2月1日起始储电量", _round(data["s_feb1"], 2), "千瓦时", ""],
            ["是否需要引入其他时刻预报", "是" if data.get("need_adjust") else "否", "", ""],
        ],
    )
    slot_headers = ["时间段"] + list(data["paper"])
    slot_rows = []
    for lab in P3["paper"]["2025-03-20"]["slots"]:
        slot_rows.append([lab] + [_round(data["paper"][d]["table1"][lab], 4) for d in data["paper"]])
    for key, title in (("全天购电量", "全天合同购电量"), ("全天购电费", "全天购电费"), ("紧急购电费", "其中紧急电费")):
        slot_rows.append([title] + [_round(data["paper"][d]["table1"][key], 4) for d in data["paper"]])
    slot_rows.append(["日末预报权重"] + [_round(data["paper"][d]["weight"], 3) for d in data["paper"]])
    _write_sheet(wb, "表1指定四日购电", slot_headers, slot_rows)
    t2_rows = []
    for d, rec in data["paper"].items():
        t2 = rec["table2"]
        t2_rows.append([d, "起始储电量", _round(t2["s0"], 2), ""])
        t2_rows.append([d, "终止储电量", _round(t2["sT"], 2), ""])
        for b in t2["blocks"]:
            t2_rows.append([d, b["period"], _round(b["charge"], 2), _round(b["discharge"], 2)])
    _write_sheet(wb, "表2充放电", ["日期", "项目", "充电量或储电量", "放电量"], t2_rows)
    t3_rows = []
    for d, rec in data["paper"].items():
        items = rec.get("table3") or []
        if not items:
            t3_rows.append([d, "无紧急购电", 0])
            continue
        for lab, qty in items:
            t3_rows.append([d, lab, _round(qty, 4)])
    _write_sheet(wb, "表3紧急购电", ["日期", "时间段", "购电量"], t3_rows)
    return _save_wb(wb, path)


def _metric_buy(rec: dict) -> float:
    if rec.get("total_buy_kwh") is not None:
        return float(rec["total_buy_kwh"])
    return float(rec.get("plan_kwh") or 0) + float(rec.get("emergency_kwh") or 0)


def _paper_charge_rows(paper: dict) -> list[list]:
    rows = []
    for d, rec in paper.items():
        t2 = rec["table2"]
        rows.append([d, "起始储电量", _round(t2["s0"], 2), ""])
        rows.append([d, "终止储电量", _round(t2["sT"], 2), ""])
        for b in t2["blocks"]:
            rows.append([d, b["period"], _round(b["charge"], 2), _round(b["discharge"], 2)])
    return rows


def _paper_emergency_rows(paper: dict) -> list[list]:
    rows = []
    for d, rec in paper.items():
        items = rec.get("table3") or []
        if not items:
            rows.append([d, "无紧急购电", 0])
            continue
        for lab, qty in items:
            rows.append([d, lab, _round(qty, 4)])
    return rows


def write_problem4_summary() -> Path:
    fcst = json.loads((RESULTS_DIR / "problem4_forecast.json").read_text(encoding="utf-8"))
    p42 = json.loads((RESULTS_DIR / "problem4_official_42.json").read_text(encoding="utf-8"))
    p43 = json.loads((RESULTS_DIR / "problem4_official_43.json").read_text(encoding="utf-8"))
    paper43 = p43.get("paper") or p43.get("paper_C") or {}
    names42 = {"NAIVE": "朴素策略", "EVP": "条件均值", "RP": "随机规划", "WS": "完全信息", "PI": "电价日前已知"}
    names43 = {
        "A": "仅零点自适应",
        "B": "可调不用新预报",
        "C": "自适应滚动",
        "D": "只信预报滚动",
        "E": "只信历史滚动",
        "F": "加密预报",
    }
    m42 = p42["metrics"]
    m43 = p43["metrics"]
    rp = m42.get("RP", {})
    c43 = m43.get("C", {})
    wb = _new_wb()
    _write_sheet(
        wb,
        "总览",
        ["问题", "项目", "数值", "单位"],
        [
            ["问题4-2", "随机规划总购电费", _round(rp.get("cost"), 2), "元"],
            ["问题4-2", "随机规划计划购电量", _round(rp.get("plan_kwh"), 2), "千瓦时"],
            ["问题4-2", "随机规划紧急购电量", _round(rp.get("emergency_kwh"), 2), "千瓦时"],
            ["问题4-2", "随机规划总购电量", _round(_metric_buy(rp), 2), "千瓦时"],
            ["问题4-2", "随机规划紧急购电率", _round(100 * rp.get("emergency_rate", 0), 3), "%"],
            ["问题4-2", "随机规划紧急天数", rp.get("emergency_days"), "天"],
            ["问题4-2", "随机规划相对条件均值节省", _round(p42.get("vss"), 2), "元"],
            ["问题4-2", "完全信息价值", _round(p42.get("evpi"), 2), "元"],
            ["问题4-2", "电价信息价值", _round(p42.get("price_info"), 2), "元"],
            ["问题4-2", "2月1日起始储电量", _round(p42.get("soc_feb1"), 2), "千瓦时"],
            ["问题4-3", "自适应滚动总费用", _round(c43.get("cost"), 2), "元"],
            ["问题4-3", "自适应滚动计划购电量", _round(c43.get("plan_kwh"), 2), "千瓦时"],
            ["问题4-3", "自适应滚动紧急购电量", _round(c43.get("emergency_kwh"), 2), "千瓦时"],
            ["问题4-3", "自适应滚动总购电量", _round(_metric_buy(c43), 2), "千瓦时"],
            ["问题4-3", "自适应滚动紧急购电率", _round(100 * c43.get("emergency_rate", 0), 3), "%"],
            ["问题4-3", "自适应滚动紧急天数", c43.get("emergency_days"), "天"],
            ["问题4-3", "平均预报权重", _round(p43.get("mean_w"), 3), ""],
            ["问题4-3", "现有三次预报节省", _round(p43.get("dC1"), 2), "元"],
            ["问题4-3", "再加密预报节省", _round(p43.get("dC2"), 2), "元"],
            ["电价预测", "电价平均绝对误差", _round(fcst.get("mae"), 4), "元/千瓦时"],
            ["电价预测", "相对误差", _round(100 * fcst.get("rel", 0), 2), "%"],
        ],
    )
    _write_sheet(
        wb,
        "电价预测",
        ["指标", "数值"],
        [
            ["电价平均绝对误差", _round(fcst["mae"], 4)],
            ["相对误差", _round(100 * fcst["rel"], 2)],
            ["其余五天误差", _round(fcst["mae_work"], 4)],
            ["周五六误差", _round(fcst["mae_rest"], 4)],
            ["上周同日相对误差", _round(100 * fcst["rel_weekago"], 2)],
            ["日均价相关", _round(fcst["daily_corr"], 4)],
            ["附件4均值", _round(fcst["att4_mean"], 4)],
            ["2月1日起始储电量", _round(p42["soc_feb1"], 2)],
        ],
    )
    _write_sheet(
        wb,
        "问题4-2策略对比",
        ["策略", "购电费", "计划购电量", "紧急购电量", "总购电量", "紧急购电率", "紧急天数"],
        [
            [
                names42[k],
                _round(m42[k]["cost"], 2),
                _round(m42[k].get("plan_kwh"), 2),
                _round(m42[k]["emergency_kwh"], 2),
                _round(_metric_buy(m42[k]), 2),
                _round(100 * m42[k].get("emergency_rate", 0), 3),
                m42[k].get("emergency_days"),
            ]
            for k in ("NAIVE", "EVP", "RP", "WS", "PI")
            if k in m42
        ]
        + [
            ["随机规划相对条件均值节省", _round(p42.get("vss"), 2), "元", "", "", "", ""],
            ["完全信息价值", _round(p42.get("evpi"), 2), "元", "", "", "", ""],
            ["电价信息价值", _round(p42.get("price_info"), 2), "元", "", "", "", ""],
        ],
    )
    _write_sheet(
        wb,
        "问题4-3策略对比",
        ["策略", "总费用", "计划购电量", "紧急购电量", "总购电量", "紧急购电率", "紧急天数"],
        [
            [
                names43[k],
                _round(m43[k]["cost"], 2),
                _round(m43[k].get("plan_kwh"), 2),
                _round(m43[k]["emergency_kwh"], 2),
                _round(_metric_buy(m43[k]), 2),
                _round(100 * m43[k].get("emergency_rate", 0), 3),
                m43[k]["emergency_days"],
            ]
            for k in ("A", "B", "C", "D", "E", "F")
            if k in m43
        ]
        + [
            ["现有三次预报节省", _round(p43.get("dC1"), 2), "元", "", "", "", ""],
            ["再加密预报节省", _round(p43.get("dC2"), 2), "元", "", "", "", ""],
            ["平均预报权重", _round(p43.get("mean_w"), 3), "", "", "", "", ""],
        ],
    )

    def _paper_sheet(name, paper, slots_src, with_weight=False):
        headers = ["时间段"] + list(paper)
        rows = []
        for lab in slots_src:
            rows.append([lab] + [_round(paper[d]["table1"][lab], 4) for d in paper])
        rows.append(["全天购电量"] + [_round(paper[d]["table1"]["全天购电量"], 4) for d in paper])
        rows.append(["全天购电费"] + [_round(paper[d]["table1"]["全天购电费"], 4) for d in paper])
        rows.append(["其中紧急电费"] + [_round(paper[d]["table1"]["紧急购电费"], 4) for d in paper])
        if with_weight:
            rows.append(
                ["日末预报权重"]
                + [_round(paper[d]["table1"].get("weight", paper[d].get("weight")), 3) for d in paper]
            )
        _write_sheet(wb, name, headers, rows)

    _paper_sheet("表1问题4-2指定四日", p42["paper"], P42["paper"]["2025-03-20"]["slots"])
    _write_sheet(wb, "表2问题4-2充放电", ["日期", "项目", "充电量或储电量", "放电量"], _paper_charge_rows(p42["paper"]))
    _write_sheet(wb, "表3问题4-2紧急购电", ["日期", "时间段", "购电量"], _paper_emergency_rows(p42["paper"]))
    if paper43:
        _paper_sheet("表1问题4-3指定四日", paper43, P43["paper"]["2025-03-20"]["slots"], with_weight=True)
        _write_sheet(wb, "表2问题4-3充放电", ["日期", "项目", "充电量或储电量", "放电量"], _paper_charge_rows(paper43))
        _write_sheet(wb, "表3问题4-3紧急购电", ["日期", "时间段", "购电量"], _paper_emergency_rows(paper43))
    path = RESULTS_DIR / "result4_汇总.xlsx"
    return _save_wb(wb, path)


def relabel_official_emergency(path: Path) -> bool:
    """把已有官方结果表中的紧急购电时段按新口径后移 10 分钟。"""
    if not path.exists():
        return False
    wb = openpyxl.load_workbook(path)
    if "紧急购电量" not in wb.sheetnames:
        return False
    ws = wb["紧急购电量"]
    labels = [ws.cell(r, 2).value for r in range(2, ws.max_row + 1) if ws.cell(r, 2).value]
    if not labels:
        return False
    old_style = any(str(x).startswith("0:00-") and "+1" not in str(x).split("-")[0] for x in labels)
    if not old_style:
        return False
    for r in range(2, ws.max_row + 1):
        lab = ws.cell(r, 2).value
        if lab:
            ws.cell(r, 2, shift_emergency_label(str(lab)))
    wb.save(path)
    print("已按新口径改写紧急购电时段", path.name)
    return True


def write_all_summaries() -> Path:
    p1 = json.loads((RESULTS_DIR / "problem1.json").read_text(encoding="utf-8"))
    p2 = refresh_problem2_paper(json.loads((RESULTS_DIR / "problem2_classified.json").read_text(encoding="utf-8")))
    p3 = refresh_problem3_paper(json.loads((RESULTS_DIR / "problem3_adaptive.json").read_text(encoding="utf-8")))
    def _safe(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except PermissionError as exc:
            print("未能写入汇总表，文件可能正在被占用", exc)
            return None

    _safe(write_problem1_summary, p1)
    _safe(write_problem2_summary, p2)
    _safe(write_problem3_summary, p3)
    if (RESULTS_DIR / "problem4_official_42.json").exists():
        _safe(write_problem4_summary)
    relabel_official_emergency(RESULTS_DIR / "result2.xlsx")
    relabel_official_emergency(RESULTS_DIR / "result3.xlsx")
    (RESULTS_DIR / "problem2_classified.json").write_text(json.dumps(p2, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS_DIR / "problem3_adaptive.json").write_text(json.dumps(p3, ensure_ascii=False, indent=2), encoding="utf-8")
    path = RESULTS_DIR / "四问结果汇总.xlsx"
    wb = _new_wb()
    rows = [
        ["问题1", "全天购电费", _round(p1["table1"]["全天购电费"], 3), P1["cost"], "元"],
        ["问题1", "全天购电量", _round(p1["table1"]["全天购电量"], 3), P1["energy"], "千瓦时"],
        ["问题2", "随机规划费用", _round(p2["metrics"]["RP"]["cost"], 2), P2["metrics"]["RP"]["cost"], "元"],
        ["问题2", "紧急购电量", _round(p2["metrics"]["RP"]["emergency_kwh"], 2), P2["metrics"]["RP"]["emergency_kwh"], "千瓦时"],
        ["问题3", "自适应滚动费用", _round(p3["metrics"]["dma_roll"]["cost"], 2), P3["metrics"]["dma_roll"]["cost"], "元"],
        ["问题3", "紧急购电量", _round(p3["metrics"]["dma_roll"]["emergency_kwh"], 2), P3["metrics"]["dma_roll"]["emergency_kwh"], "千瓦时"],
        ["问题3", "平均预报权重", _round(p3["w_mean_feb_dec"], 3), P3["w_mean"], ""],
    ]
    if (RESULTS_DIR / "problem4_official_42.json").exists():
        p42 = json.loads((RESULTS_DIR / "problem4_official_42.json").read_text(encoding="utf-8"))
        p43 = json.loads((RESULTS_DIR / "problem4_official_43.json").read_text(encoding="utf-8"))
        rows += [
            ["问题4-2", "随机规划费用", _round(p42["metrics"]["RP"]["cost"], 2), P42["metrics"]["RP"]["cost"], "元"],
            ["问题4-2", "计划购电量", _round(p42["metrics"]["RP"].get("plan_kwh"), 2), None, "千瓦时"],
            ["问题4-2", "紧急购电量", _round(p42["metrics"]["RP"]["emergency_kwh"], 2), P42["metrics"]["RP"]["emergency_kwh"], "千瓦时"],
            ["问题4-2", "总购电量", _round(_metric_buy(p42["metrics"]["RP"]), 2), None, "千瓦时"],
            ["问题4-3", "自适应滚动费用", _round(p43["metrics"]["C"]["cost"], 2), P43["metrics"]["C"]["cost"], "元"],
            ["问题4-3", "计划购电量", _round(p43["metrics"]["C"].get("plan_kwh"), 2), None, "千瓦时"],
            ["问题4-3", "紧急购电量", _round(p43["metrics"]["C"]["emergency_kwh"], 2), P43["metrics"]["C"]["emergency_kwh"], "千瓦时"],
            ["问题4-3", "总购电量", _round(_metric_buy(p43["metrics"]["C"]), 2), None, "千瓦时"],
        ]
    _write_sheet(wb, "四问对照", ["问题", "项目", "计算值", "解答文件", "单位"], rows)
    return _save_wb(wb, path)


if __name__ == "__main__":
    write_all_summaries()
