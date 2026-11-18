"""生成与 example.tex 表20内容一致、版式贴近 result4_汇总.xlsx 的工作簿。"""
from __future__ import annotations

import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import paths  # noqa: F401

from utils import RESULTS_DIR

JSON_PATH = RESULTS_DIR / "param_sensitivity.json"
XLSX_PATH = RESULTS_DIR / "param_sensitivity.xlsx"
P1_JSON = RESULTS_DIR / "problem1.json"
P2_JSON = RESULTS_DIR / "problem2_classified.json"
P3_JSON = RESULTS_DIR / "problem3_adaptive.json"

HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
HEADER_FONT = Font(color="FFFFFF", bold=True, name="微软雅黑", size=11)
BODY_FONT = Font(name="微软雅黑", size=10)
INPUT_FONT = Font(name="微软雅黑", size=10, color="0000FF")
LINK_FONT = Font(name="微软雅黑", size=10, color="008000")
FORMULA_FONT = Font(name="微软雅黑", size=10)
ALT_FILL = PatternFill("solid", fgColor="D6E3F0")
INPUT_FILL = PatternFill("solid", fgColor="FFFF99")
THIN = Border(
    left=Side(style="thin", color="B0B0B0"),
    right=Side(style="thin", color="B0B0B0"),
    top=Side(style="thin", color="B0B0B0"),
    bottom=Side(style="thin", color="B0B0B0"),
)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)

PAPER_ROWS = [
    ("p2_em45", "紧急购电4.5倍", "问题二RP", "p2"),
    ("p2_em55", "紧急购电5.5倍", "问题二RP", "p2"),
    ("p3_em45", "紧急购电4.5倍", "问题三DMA滚动", "p3"),
    ("p3_em55", "紧急购电5.5倍", "问题三DMA滚动", "p3"),
    ("p3_under60", "调减违约金60%", "问题三DMA滚动", "p3"),
    ("p1_eta091", "单向损耗9%", "问题一LP", "p1"),
    ("p2_eta091", "单向损耗9%", "问题二RP", "p2"),
    ("p3_eta091", "单向损耗9%", "问题三DMA滚动", "p3"),
]


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _baselines() -> dict:
    p1 = _load_json(P1_JSON)
    p2 = _load_json(P2_JSON)
    p3 = _load_json(P3_JSON)
    sens = _load_json(JSON_PATH)
    rp = p2.get("metrics", {}).get("RP", {})
    dma = p3.get("metrics", {}).get("dma_roll", {})
    return {
        "p1": float(p1.get("table1", {}).get("全天购电费") or 35126.948589289634),
        "p2": float(rp.get("cost") or 13434018.539143713),
        "p3": float(dma.get("cost") or 13394711.206572957),
        "shocks": {key: float(sens[key]["cost"]) for key, *_ in PAPER_ROWS if key in sens},
    }


def _paint_header(ws, ncols: int):
    for c in range(1, ncols + 1):
        cell = ws.cell(1, c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = CENTER
        cell.border = THIN


def _paint_body(ws, nrows: int, ncols: int, font=None):
    font = font or BODY_FONT
    for r in range(2, nrows + 1):
        for c in range(1, ncols + 1):
            cell = ws.cell(r, c)
            if cell.font is None or cell.font.name != "微软雅黑" or cell.font.color is None:
                cell.font = font
            cell.alignment = CENTER
            cell.border = THIN
            if r % 2 == 0:
                if not (cell.fill and cell.fill.fgColor and cell.fill.fgColor.rgb in {"00FFFF99", "FFFF99"}):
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


def _write_inputs(ws, base: dict):
    headers = ["项目", "数值", "单位"]
    for c, h in enumerate(headers, 1):
        ws.cell(1, c, h)
    _paint_header(ws, 3)
    rows = [
        ("问题一基准费用", base["p1"], "元"),
        ("问题二RP基准费用", base["p2"], "元"),
        ("问题三DMA基准费用", base["p3"], "元"),
    ]
    for i, (name, val, unit) in enumerate(rows, start=2):
        ws.cell(i, 1, name)
        cell = ws.cell(i, 2, val)
        cell.number_format = "0.00"
        cell.font = INPUT_FONT
        cell.fill = INPUT_FILL
        cell.comment = Comment("输入：正式回测费用，改这里会重算参数敏感性表。", "sensitivity")
        ws.cell(i, 3, unit)
    for i, (key, shock, model, _grp) in enumerate(PAPER_ROWS):
        r = 5 + i
        ws.cell(r, 1, f"{key} 扰动后费用")
        cell = ws.cell(r, 2, base["shocks"][key])
        cell.number_format = "0.00"
        cell.font = INPUT_FONT
        cell.fill = INPUT_FILL
        ws.cell(r, 3, "元")
    _paint_body(ws, 12, 3)
    for r in range(2, 13):
        ws.cell(r, 2).font = INPUT_FONT
        ws.cell(r, 2).fill = INPUT_FILL
        ws.cell(r, 1).font = BODY_FONT
        ws.cell(r, 3).font = BODY_FONT
    _autosize(ws)


def _display_cost(grp: str, yuan_ref: str) -> str:
    if grp == "p1":
        return f"ROUND({yuan_ref},3)"
    return f"ROUND({yuan_ref}/10000,3)"


def _write_table(ws):
    headers = ["扰动对象", "作用模型", "基准费用", "扰动后费用", "相对变化"]
    for c, h in enumerate(headers, 1):
        ws.cell(1, c, h)
    _paint_header(ws, 5)

    base_cell = {"p1": "输入!B2", "p2": "输入!B3", "p3": "输入!B4"}
    for i, (_key, shock, model, grp) in enumerate(PAPER_ROWS):
        r = 2 + i
        shock_ref = f"输入!B{5 + i}"
        base_ref = base_cell[grp]
        ws.cell(r, 1, shock).font = BODY_FONT
        ws.cell(r, 2, model).font = BODY_FONT
        ws.cell(r, 3, f"={_display_cost(grp, base_ref)}")
        ws.cell(r, 3).font = LINK_FONT
        ws.cell(r, 3).number_format = "0.000"
        ws.cell(r, 4, f"={_display_cost(grp, shock_ref)}")
        ws.cell(r, 4).font = LINK_FONT
        ws.cell(r, 4).number_format = "0.000"
        ws.cell(r, 5, f'=IF(ABS(({shock_ref}-{base_ref})/{base_ref})<0.00001,"<0.001%",({shock_ref}-{base_ref})/{base_ref})')
        ws.cell(r, 5).font = FORMULA_FONT
        ws.cell(r, 5).number_format = "+0.00%;-0.00%"

    _paint_body(ws, 9, 5)
    for r in range(2, 10):
        ws.cell(r, 3).font = LINK_FONT
        ws.cell(r, 4).font = LINK_FONT
        ws.cell(r, 5).font = FORMULA_FONT
        if r % 2 == 0:
            for c in range(1, 6):
                ws.cell(r, c).fill = ALT_FILL
    _autosize(ws, min_w=12, max_w=22)
    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 16
    ws.column_dimensions["C"].width = 13
    ws.column_dimensions["D"].width = 13
    ws.column_dimensions["E"].width = 12


def write_workbook(path: Path | None = None) -> Path:
    path = path or XLSX_PATH
    if not JSON_PATH.exists():
        raise FileNotFoundError(f"缺少 {JSON_PATH}")
    base = _baselines()
    missing = [k for k, *_ in PAPER_ROWS if k not in base["shocks"]]
    if missing:
        raise KeyError(f"param_sensitivity.json 缺少算例 {missing}")
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "参数敏感性"
    _write_table(ws0)
    ws1 = wb.create_sheet("输入")
    _write_inputs(ws1, base)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    print("已写入", path)
    return path


def main():
    write_workbook()


if __name__ == "__main__":
    main()
