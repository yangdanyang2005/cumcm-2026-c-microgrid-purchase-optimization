"""Plot the 334-day emergency series and empirical tail statistics.

Read-only inputs: results/value/daily_problem3.csv and problem3_value.json.
P95 uses NumPy's linear quantile; CVaR95 is the arithmetic mean of the
largest ceil(0.05*n_days)=17 daily amounts, matching the saved summary.
CSV and summary values may differ at the sub-0.001 kWh reconstruction
level. All figures are exclusively saved to paper/figures with _new.
Existing figures are never overwritten; --tag selects a new version.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from datetime import datetime

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'paper/build_6_3'
BUILD.mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(BUILD / 'matplotlib')
sys.path.insert(0, str(BUILD / 'python_packages'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    if args.tag and not re.fullmatch(r'[A-Za-z0-9]+', args.tag):
        parser.error('--tag must be alphanumeric')
    tag = '_' + args.tag if args.tag else ''
    name = 'fig_p3_emergency_risk' + tag + '_new'
    outputs = [ROOT / 'paper/figures' / f'{name}.{ext}' for ext in ('pdf', 'png')]
    audit_path = BUILD / f'{name}.json'
    if any(path.exists() for path in [*outputs, audit_path]):
        raise FileExistsError('Output exists: use a fresh --tag; overwriting is forbidden.')
    source = ROOT / 'results/value/daily_problem3.csv'
    summary_source = ROOT / 'results/value/problem3_value.json'
    with source.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    dates = [datetime.fromisoformat(row['date']) for row in rows]
    y = np.array([float(row['emergency_kwh']) for row in rows])
    summary = json.loads(summary_source.read_text(encoding='utf-8-sig'))['traces']['emergency']
    n = len(rows)
    assert n == 334 and dates == sorted(dates) and len(set(dates)) == n
    assert np.isfinite(y).all() and y.min() >= -1e-7
    tail_n = math.ceil(n * .05)
    p95, max_value = float(np.quantile(y, .95)), float(y.max())
    cvar = float(np.sort(y)[-tail_n:].mean())
    for key, value in (('p95', p95), ('max', max_value), ('cvar95', cvar)):
        assert abs(value - summary[key]) < .001, (key, value, summary[key])
    assert tail_n == summary['worst_share_days']
    worst_i = int(y.argmax())
    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(),
                         'font.size': 12, 'axes.labelsize': 12, 'xtick.labelsize': 11.5,
                         'ytick.labelsize': 11.5, 'legend.fontsize': 11.5,
                         'axes.unicode_minus': False, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'axes.linewidth': 0.8})
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    fig.subplots_adjust(left=.137, right=.97, bottom=.19, top=.89)
    ax.plot(dates, y, color='#0072B2', linewidth=1.05, label='日紧急购电量', zorder=3)
    ax.axhline(p95, color='#E69F00', linestyle='--', linewidth=1.3,
               label=f'P95：{p95:,.2f} kWh', zorder=2)
    ax.axhline(cvar, color='#CC79A7', linestyle='-.', linewidth=1.3,
               label=f'CVaR95：{cvar:,.2f} kWh', zorder=2)
    ax.scatter([dates[worst_i]], [max_value], s=33, color='#D55E00',
               edgecolors='white', linewidth=.65, zorder=5)
    ax.annotate(f'最大值 {max_value:,.2f} kWh\n{dates[worst_i]:%Y.%m.%d}',
                xy=(dates[worst_i], max_value), xycoords='data',
                xytext=(.56, .77), textcoords='axes fraction', fontsize=11.5,
                color='#A44500', arrowprops={'arrowstyle': '-', 'color': '#A44500',
                                             'lw': .9},
                bbox={'boxstyle': 'round,pad=.2', 'facecolor': 'white',
                      'edgecolor': 'none', 'alpha': .88})
    ax.set_xlim(datetime(2025, 2, 1), datetime(2026, 1, 1))
    ax.set_ylim(0, 12400)
    ax.set_yticks([0, 3000, 6000, 9000, 12000])
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[2, 4, 6, 8, 10, 12]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m月'))
    ax.set_xlabel('2025 年日期', labelpad=5)
    ax.set_ylabel('日紧急购电量（kWh）', labelpad=7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#777777')
    ax.grid(axis='y', color='#DCE2E5', linewidth=.6, alpha=.8)
    ax.set_axisbelow(True)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.035), ncol=3,
               frameon=False, handlelength=1.8, columnspacing=1.1,
               handletextpad=.4, borderaxespad=0)
    for path in outputs:
        with path.open('xb') as stream:
            fig.savefig(stream, format=path.suffix[1:], dpi=260, facecolor='white')
        print(path)
    plt.close(fig)
    audit = {'sources': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (source, summary_source)},
             'n_days': n, 'p95_kwh': p95, 'max_kwh': max_value,
             'worst_date': dates[worst_i].date().isoformat(), 'cvar95_kwh': cvar,
             'tail_days': tail_n, 'cvar_definition': 'mean of largest ceil(0.05*334)=17 days',
             'summary_consistency_tolerance_kwh': .001,
             'data': [{'date': d.date().isoformat(), 'emergency_kwh': float(v)}
                      for d, v in zip(dates, y)]}
    with audit_path.open('x', encoding='utf-8') as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in audit.items() if k != 'data'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
