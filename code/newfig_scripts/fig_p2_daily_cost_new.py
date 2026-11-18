"""Stack daily planned/emergency electricity costs for Problem 2.

Read-only sources:
  paper/build_5_3_cost/converted/result2.md (official Excel-to-Markdown output),
  results/problem1.json (144 fixed prices in original column order),
  results/value/daily_problem2.csv (334 daily reconstructed actual costs).
Plan cost = sum of each planned 10-minute quantity times its applicable price.
Emergency cost = reconstructed total cost minus plan cost.
Images are written exclusively to paper/figures with a _new suffix.
No existing image or data file is overwritten; use --tag for another version.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'paper/build_5_3_cost'
BUILD.mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(BUILD / 'matplotlib')
LOCAL = ROOT / 'paper/build_4_3/python_packages'
if LOCAL.is_dir():
    sys.path.insert(0, str(LOCAL))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np


def get_series():
    md = BUILD / 'converted/result2.md'
    price_file = ROOT / 'results/problem1.json'
    totals_file = ROOT / 'results/value/daily_problem2.csv'
    original_file = ROOT / 'results/problem2_classified.json'
    prices = json.loads(price_file.read_text(encoding='utf-8'))['price']
    assert len(prices) == 144
    section = md.read_text(encoding='utf-8').split('## 充放电量')[0]
    plans = {}
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
        if not cells or not re.fullmatch(r'2025-\d{2}-\d{2}', cells[0]):
            continue
        quantities = [float(v) for v in cells[1:145]]
        assert len(quantities) == 144 and all(math.isfinite(v) and v >= 0 for v in quantities)
        assert cells[0] not in plans
        plans[cells[0]] = (math.fsum(v*p for v,p in zip(quantities, prices)), math.fsum(quantities))
    with totals_file.open(encoding='utf-8-sig', newline='') as stream:
        totals = list(csv.DictReader(stream))
    assert len(totals) == len(plans) == 334
    rows = []
    for day_number, item in enumerate(totals, 1):
        expected = date(2025, 2, 1) + timedelta(days=day_number - 1)
        assert item['date'] == expected.isoformat()
        plan, quantity = plans[item['date']]
        total = float(item['cost_yuan'])
        emergency = total - plan
        assert abs(quantity - float(item['plan_kwh'])) < 1e-6
        assert emergency >= -1e-7
        # Only remove floating-point round-off below zero (about 1e-11 yuan).
        emergency = max(0.0, emergency)
        assert abs(plan + emergency - total) < 1e-7
        rows.append({'day_number': day_number, 'date': item['date'],
                     'plan_cost_yuan': plan, 'emergency_cost_yuan': emergency,
                     'total_cost_yuan': total})
    original = json.loads(original_file.read_text(encoding='utf-8'))
    lookup = {row['date']: row for row in rows}
    differences = {}
    for day, daily in original['paper_daily'].items():
        current = lookup[day]
        dp = current['plan_cost_yuan'] - daily['cost_plan']
        de = current['emergency_cost_yuan'] - daily['cost_em']
        assert abs(dp) < 0.01 and abs(de) < 0.01
        differences[day] = {'plan_difference_yuan': dp, 'emergency_difference_yuan': de}
    plan_sum = math.fsum(row['plan_cost_yuan'] for row in rows)
    emergency_sum = math.fsum(row['emergency_cost_yuan'] for row in rows)
    summary = {'days': 334, 'start_date': rows[0]['date'], 'end_date': rows[-1]['date'],
               'plan_cost_yuan': plan_sum, 'emergency_cost_yuan': emergency_sum,
               'total_cost_yuan': plan_sum + emergency_sum,
               'emergency_cost_share_pct': 100 * emergency_sum / (plan_sum + emergency_sum),
               'representative_day_differences': differences,
               'x_ticks': {i: rows[i-1]['date'] for i in range(50, 334, 50)},
               'max_emergency_cost_day': max(rows, key=lambda row: row['emergency_cost_yuan']),
               'sources_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (md, price_file, totals_file, original_file)}}
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    if args.tag and not re.fullmatch(r'[A-Za-z0-9]+', args.tag):
        parser.error('Use an alphanumeric tag.')
    tag = '_' + args.tag if args.tag else ''
    basename = f'fig_p2_daily_cost{tag}_new'
    targets = [ROOT / 'paper/figures' / f'{basename}.{ext}' for ext in ('pdf', 'png')]
    series_file = BUILD / f'daily_cost_series{tag}_new.csv'
    summary_file = BUILD / f'daily_cost_summary{tag}_new.json'
    if any(p.exists() for p in [*targets, series_file, summary_file]):
        raise FileExistsError('Use a fresh --tag; existing outputs are never overwritten.')
    rows, summary = get_series()
    fontfile = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(fontfile))
    family = font_manager.FontProperties(fname=str(fontfile)).get_name()
    plt.rcParams.update({'font.family': family, 'font.size': 12.5,
                         'axes.labelsize': 12.5, 'xtick.labelsize': 12.5,
                         'ytick.labelsize': 12.5, 'legend.fontsize': 12.5,
                         'axes.unicode_minus': False, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'axes.linewidth': 0.8})
    x = np.asarray([r['day_number'] for r in rows])
    plans = np.asarray([r['plan_cost_yuan'] for r in rows]) / 10000
    emergency = np.asarray([r['emergency_cost_yuan'] for r in rows]) / 10000
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.21, top=0.84)
    ax.bar(x, plans, width=0.88, color='#29855A', linewidth=0,
           label='日计划购电费', rasterized=False)
    ax.bar(x, emergency, bottom=plans, width=0.88, color='#CA4947', linewidth=0,
           label='日紧急购电费', rasterized=False)
    ax.set_xlim(0, 335)
    ax.set_xticks(np.arange(50, 334, 50))
    ax.set_xlabel('日期（评价期日序）', labelpad=6)
    ax.set_ylabel('购电费用（万元）', labelpad=7)
    ax.set_ylim(0, math.ceil(float((plans + emergency).max())))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
    ax.tick_params(axis='both', length=3, pad=4)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#777777')
    ax.grid(axis='y', color='#CDD4D7', linewidth=0.6, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.015), ncol=2,
              frameon=False, columnspacing=2.0, handlelength=1.6, borderaxespad=0)
    for output, ext in zip(targets, ('pdf', 'png')):
        with output.open('xb') as stream:
            fig.savefig(stream, format=ext, dpi=260, facecolor='white')
        print(output)
    plt.close(fig)
    with series_file.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with summary_file.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k:v for k,v in summary.items() if k in
                      ('days','plan_cost_yuan','emergency_cost_yuan','emergency_cost_share_pct')},
                     ensure_ascii=True))


if __name__ == '__main__':
    main()
