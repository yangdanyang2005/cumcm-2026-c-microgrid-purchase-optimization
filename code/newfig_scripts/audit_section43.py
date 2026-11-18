"""Read-only numerical audit of paper/example.tex section 4.3.

Run with ``python -B code/newfig_scripts/audit_section43.py``.
Uses only the standard library, does not import or run original project code,
and writes only the non-image report paper/build_4_3/audit_section43.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "paper" / "build_4_3" / "audit_section43.json"
DT = 1.0 / 6.0
ETA = 0.9
NUM_TOL = 1e-7
PHYS_TOL = 1e-8
PRINT_3DP_TOL = 0.000500001
PRINT_2DP_TOL = 0.005000001
checks: list[dict] = []


def check(name, actual, expected, abs_tol=NUM_TOL):
    if isinstance(expected, bool):
        passed = actual is expected
        error = None
    else:
        error = abs(float(actual) - float(expected))
        passed = math.isfinite(float(actual)) and error <= abs_tol
    checks.append({"name": name, "actual": actual, "expected": expected,
                   "abs_error": error, "abs_tolerance": abs_tol, "passed": passed})


def extract(pattern, text, name):
    match = re.search(pattern, text)
    check(name + ": text found", match is not None, True)
    return match


def tex_number(section, name, pattern, expected, tolerance=PRINT_3DP_TOL):
    match = extract(pattern, section, name)
    if match:
        check(name, float(match.group(1)), expected, tolerance)


def main():
    sources = {
        "problem1": ROOT / "results" / "problem1.json",
        "value": ROOT / "results" / "value" / "problem1_value.json",
        "perfect": ROOT / "results" / "perfect_outputs" / "perfect_information_all_questions.json",
        "paper": ROOT / "paper" / "example.tex",
    }
    p, value, perfect = [json.loads(sources[k].read_text(encoding="utf-8"))
                         for k in ("problem1", "value", "perfect")]
    ideal = perfect["cases"]["q1_single_day"]
    tex = sources["paper"].read_text(encoding="utf-8-sig")
    start = tex.index(r"\subsection{求解结果与分析}", tex.index(r"\section{问题一"))
    section = tex[start:tex.index(r"\section{问题二", start)]
    g, c, d, s, load, pv, price = [list(map(float, p[k]))
                                  for k in ("g", "c", "d", "s", "load", "pv", "price")]
    for key, arr in zip(("g", "c", "d", "s", "load", "pv", "price"),
                        (g, c, d, s, load, pv, price)):
        check("array length: " + key, len(arr), 144, 0)
        check("finite values: " + key, all(map(math.isfinite, arr)), True)

    # Source arrays follow attachment node labels 00:10, 00:20, ..., 24:00.
    # A node governs the following ten minutes. Thus the 10:00 node is index
    # 59, not 60. For clock blocks, move the final 00:00-equivalent node to
    # the front, exactly as the documented source table convention requires.
    hours = (10, 12, 14, 16, 18, 20)
    indices = [h * 6 - 1 for h in hours]
    slot_values = [g[i] for i in indices]
    c_clock, d_clock = c[-1:] + c[:-1], d[-1:] + d[:-1]
    blocks = [{"period": f"{h:02}:00-{h + 4:02}:00",
               "charge": sum(c_clock[b * 24:(b + 1) * 24]),
               "discharge": sum(d_clock[b * 24:(b + 1) * 24])}
              for b, h in enumerate(range(0, 24, 4))]
    for hour, amount in zip(hours, slot_values):
        label = f"{hour:02}:00-{hour:02}:10"
        check("source table1 " + label, amount, p["table1"][label])
    for b, block in enumerate(blocks):
        for k in ("charge", "discharge"):
            check(f"source table2 {block['period']} {k}", block[k], p["table2"]["blocks"][b][k])

    cost = sum(a * b for a, b in zip(g, price))
    purchase, charge, discharge = sum(g), sum(c), sum(d)
    load_energy, pv_energy = sum(load) * DT, sum(pv) * DT
    loss = (1 - ETA) * charge + (1 / ETA - 1) * discharge
    no_storage = sum(max(l - v, 0.0) * DT * q for l, v, q in zip(load, pv, price))
    saving = no_storage - cost
    saving_pct = 100 * saving / no_storage
    loss_throughput_pct = 100 * loss / (charge + discharge)
    # Reconstruct PV consumption from the recorded feasible deterministic
    # balance, which has no emergency purchases. Tiny roundoff is clipped.
    used_pv = [min(max(l * DT - a - y + x, 0.0), v * DT)
               for l, a, y, x, v in zip(load, g, d, c, pv)]
    curtail = sum(v * DT - w for v, w in zip(pv, used_pv))
    balance = [a + w + y - x - l * DT
               for a, w, y, x, l in zip(g, used_pv, d, c, load)]
    previous = [float(p["s0"])] + s[:-1]
    soc_residuals = [z - (before + ETA * x - y / ETA)
                     for z, before, x, y in zip(s, previous, c, d)]
    max_balance = max(map(abs, balance))
    max_soc = max(map(abs, soc_residuals))
    check("recomputed balance within physical tolerance", max_balance <= PHYS_TOL, True)
    check("recomputed SOC recurrence within physical tolerance", max_soc <= PHYS_TOL, True)
    check("daily energy balance", purchase + pv_energy - curtail - load_energy, loss)
    check("cyclic charge minus discharge equals conversion loss", charge - discharge, loss)
    check("SOC start", p["s0"], 6000)
    check("SOC end", s[-1], 6000)
    check("SOC minimum", min(s), 1200)
    check("SOC maximum", max(s), 10800)
    check("no simultaneous charging and discharging", max(min(x, y) for x, y in zip(c, d)), 0)

    comparisons = [
        ("cost / source", cost, p["table1"]["全天购电费"]),
        ("purchase / source", purchase, p["table1"]["全天购电量"]),
        ("load / source", load_energy, p["data_stats"]["load_kwh"]),
        ("PV / source", pv_energy, p["data_stats"]["pv_kwh"]),
        ("cost / value", cost, value["price"]["actual_yuan"]),
        ("cost / perfect", cost, ideal["purchase_cost_yuan"]),
        ("ideal / value", ideal["purchase_cost_yuan"], value["price"]["ideal_yuan"]),
        ("purchase / value", purchase, value["purchase_kwh"]),
        ("charge / value", charge, value["waste"]["charge_kwh"]),
        ("discharge / value", discharge, value["waste"]["discharge_kwh"]),
        ("PV available / value", pv_energy, value["waste"]["pv_available_kwh"]),
        ("PV used / value", sum(used_pv), value["waste"]["pv_used_kwh"]),
        ("PV curtail / value", curtail, value["waste"]["pv_curtail_kwh"]),
        ("storage loss / value", loss, value["waste"]["storage_loss_kwh"]),
        ("loss throughput ratio / value", loss / (charge + discharge), value["waste"]["storage_loss_vs_throughput"]),
        ("storage loss / perfect", loss, ideal["storage_conversion_loss_kwh"]),
        ("no storage cost / perfect", no_storage, ideal["no_storage_cost_yuan"]),
        ("saving / perfect", saving, ideal["saving_vs_no_storage_yuan"]),
        ("saving percentage / perfect", saving_pct, ideal["saving_vs_no_storage_percent"]),
        ("saving / value", saving, -value["vs_no_storage"]["extra_yuan"]),
        ("saving percentage / value", saving_pct, -value["vs_no_storage"]["extra_pct"]),
    ]
    for name, actual, expected in comparisons:
        check(name, actual, expected)
    for key in ("emergency_days", "emergency_slots", "day_rate", "slot_rate", "p95", "max", "cvar95", "emergency_kwh"):
        check("representative-day emergency " + key, value["emergency"][key], 0)
    check("one evaluation day", value["emergency"]["n_days"], 1, 0)
    check("forecast applicability", value["forecast"]["applicable"], False)

    tables = re.findall(r"\\begin\{table\}.*?\\end\{table\}", section, re.S)
    check("section has both original result tables", len(tables) >= 2, True)
    if len(tables) >= 2:
        first = extract(r"\\midrule\s*([0-9. &]+)\\\\", tables[0], "purchase table row")
        if first:
            printed = [float(x.strip()) for x in first.group(1).split("&")]
            check("purchase table column count", len(printed), 8, 0)
            for i, (actual, expected) in enumerate(zip(printed, slot_values + [purchase, cost])):
                check("TeX purchase table column " + str(i + 1), actual, expected, PRINT_3DP_TOL)
        for label, key in (("充电量", "charge"), ("放电量", "discharge")):
            row = extract(label + r"\s*&\s*([0-9. &]+)\\\\", tables[1], label + " row")
            if row:
                printed = [float(x.strip()) for x in row.group(1).split("&")]
                check(label + " column count", len(printed), 6, 0)
                for block, actual in zip(blocks, printed):
                    check("TeX " + label + " " + block["period"], actual, block[key], PRINT_3DP_TOL)

    number = r"([0-9.]+)"
    si = lambda prefix: re.escape(prefix) + r"\\SI\{" + number + r"\}"
    tex_fields = [
        ("initial and terminal SOC", si("0:00和24:00储电量均为"), 6000),
        ("load energy", si("全天负荷电量为"), load_energy),
        ("PV energy", si("光伏可发电量为"), pv_energy),
        ("charge energy", si("全天充电量"), charge),
        ("discharge energy", si("高于放电量"), discharge),
        ("actual and perfect cost", si("实际总费用与完全信息最优费用均为"), cost),
        ("no-storage cost", si("相比无储能方案的"), no_storage),
        ("saving", si("费用降低"), saving),
        ("storage loss", si("储能转换损耗为"), loss),
        ("emergency total", si("紧急购电总量为"), 0),
    ]
    for name, pattern, expected in tex_fields:
        tex_number(section, "TeX prose " + name, pattern, expected)
    tex_number(section, "TeX saving percentage", r"降幅为\$" + number + r"\\%", saving_pct, PRINT_2DP_TOL)
    tex_number(section, "TeX loss throughput percentage", r"总吞吐量.*?的\$" + number + r"\\%", loss_throughput_pct, PRINT_2DP_TOL)
    for name, prefix, field in (
        ("reported balance residual", "逐时段电量平衡的最大绝对残差为", "max_balance_abs"),
        ("reported SOC residual", "储能状态转移的最大绝对残差为", "max_soc_dyn_abs"),
    ):
        match = extract(re.escape(prefix) + r"\$([0-9.]+)\\times10\^\{(-?[0-9]+)\}", section, name)
        if match:
            reported = float(match.group(1)) * 10 ** int(match.group(2))
            # The prose reports the original solver residual. Re-evaluating
            # equivalent expressions can alter roundoff near machine epsilon.
            check("TeX " + name, reported, value["check"][field], 5.1e-16)
    for name, text in (
        ("zero emergency day rate", r"0/1=0\%"),
        ("zero emergency slot rate", r"0/144=0\%"),
        ("zero curtailment", "弃光量及弃光率均为零"),
        ("loss denominator", r"\sum_t(c_t+d_t)"),
        ("forecast MAE not applicable", "逐次预测MAE不适用"),
        ("one-day tail limitation", "单日样本也不足以进行有意义的P95"),
    ):
        check("TeX statement " + name, text in section, True)

    failed = [item for item in checks if not item["passed"]]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": not failed,
        "check_count": len(checks),
        "failed_count": len(failed),
        "scope": "Section 4.3 only; source files are read-only; no optimization rerun.",
        "sources": {k: {"path": str(path.relative_to(ROOT)),
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                    for k, path in sources.items()},
        "time_mapping": {
            "source_nodes": "00:10, 00:20, ..., 24:00; each node governs the following 10 minutes",
            "specified_hour_index": "hour * 6 - 1",
            "specified_indices": dict(zip(map(str, hours), indices)),
            "clock_blocks": "rotate last array element to the front, then take six blocks of 24 elements",
            "figure_axis": "Source figure time-axis convention retained; this audit does not rewrite figures or SOC labels.",
        },
        "recomputed": {
            "specified_purchase_kwh": dict(zip(map(str, hours), slot_values)),
            "clock_blocks_kwh": blocks,
            "purchase_kwh": purchase, "cost_yuan": cost,
            "load_kwh": load_energy, "pv_kwh": pv_energy,
            "charge_kwh": charge, "discharge_kwh": discharge,
            "storage_loss_kwh": loss, "loss_vs_throughput_pct": loss_throughput_pct,
            "no_storage_cost_yuan": no_storage, "saving_yuan": saving,
            "saving_pct": saving_pct, "curtail_kwh": curtail,
            "max_balance_abs_kwh": max_balance, "max_soc_dyn_abs_kwh": max_soc,
        },
        "omitted_items": [
            "Single-day P95, maximum and CVaR0.95 are all zero; annual tail-risk interpretation is not supported.",
            "Reoptimized and fixed-plan sensitivity scenarios are available in value JSON but not added to section 4.3.",
            "Free initial-SOC alternative changes the boundary condition and is not the comparable perfect-information benchmark.",
        ],
        "checks": checks,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": not failed, "checks": len(checks), "failures": len(failed),
                      "report": str(OUTPUT)}, ensure_ascii=False))
    if failed:
        print(json.dumps(failed, ensure_ascii=False, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
