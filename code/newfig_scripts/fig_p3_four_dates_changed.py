"""Redraw results/figures/fig_p3_four_days.png from saved data only.

Source: results/problem3_adaptive.json, paper_daily[*].g/.e and paper tables.
The saved g/e are kWh per 10-minute interval, not kW. Clock order moves the
last source column to the front, exactly as utils.to_clock_order. The saved
data do not contain the 0:00 g0 plan, so only adjusted purchases are shown.
Each emergency axis has its own scale to keep small emergencies visible.
No original result, figure, or model code is modified. All output figures
go exclusively to paper/figures with the suffix _changed. Existing files
are never overwritten; use --tag v2 for a new version when needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'paper/build_6_3'
BUILD.mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(BUILD / 'matplotlib')
sys.path.insert(0, str(BUILD / 'python_packages'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

DATES = ('2025-03-20', '2025-06-21', '2025-09-23', '2025-12-21')
BLUE, ORANGE = '#0072B2', '#D55E00'


def index(clock):
    hour, minute = map(int, clock.split(':'))
    assert 0 <= hour <= 24 and minute % 10 == 0
    return hour * 6 + minute // 10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    if args.tag and not re.fullmatch(r'[A-Za-z0-9]+', args.tag):
        parser.error('--tag must be alphanumeric')
    tag = '_' + args.tag if args.tag else ''
    name = 'fig_p3_four_dates' + tag + '_changed'
    outputs = [ROOT / 'paper/figures' / f'{name}.{ext}' for ext in ('pdf', 'png')]
    audit_path = BUILD / f'{name}.json'
    if any(path.exists() for path in [*outputs, audit_path]):
        raise FileExistsError('Output exists: use a fresh --tag; overwriting is forbidden.')
    source = ROOT / 'results/problem3_adaptive.json'
    source_bytes = source.read_bytes()
    raw = json.loads(source_bytes.decode('utf-8-sig'))
    assert raw['time_align'] == 'node_start'
    audit = {}
    for date in DATES:
        g, e = (np.roll(np.array(raw['paper_daily'][date][key], dtype=float), 1)
                for key in ('g', 'e'))
        assert g.shape == e.shape == (144,)
        assert np.isfinite(g).all() and np.isfinite(e).all()
        assert g.min() >= -1e-7 and e.min() >= -1e-7
        table = raw['paper'][date]
        for period, value in table['table1'].items():
            if re.fullmatch(r'\d+:\d+-\d+:\d+', period):
                start, end = map(index, period.split('-'))
                assert end == start + 1 and abs(g[start] - value) < 1e-7
        assert abs(g.sum() - table['table1']['全天购电量']) < 1e-6
        covered = np.zeros(144, dtype=bool)
        for period, value in table['table3']:
            start, end = map(index, period.split('-'))
            covered[start:end] = True
            assert abs(e[start:end].sum() - value) < 1e-6
        assert np.abs(e[~covered]).max(initial=0) < 1e-6
        audit[date] = {'adjusted_kwh': g.tolist(), 'emergency_kwh': e.tolist(),
                       'adjusted_total_kwh': float(g.sum()),
                       'emergency_total_kwh': float(e.sum()),
                       'emergency_max_slot_kwh': float(e.max())}
    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(),
                         'font.size': 12, 'axes.labelsize': 12, 'xtick.labelsize': 11,
                         'ytick.labelsize': 11, 'legend.fontsize': 11.5,
                         'axes.unicode_minus': False, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'axes.linewidth': 0.8})
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.2))
    fig.subplots_adjust(left=0.085, right=0.907, bottom=0.12, top=0.86,
                        wspace=0.34, hspace=0.43)
    x = np.arange(144) / 6
    for ax, date in zip(axes.flat, DATES):
        values = audit[date]
        g, e = (np.array(values[key]) for key in ('adjusted_kwh', 'emergency_kwh'))
        emergency = ax.twinx()
        ax.step(np.r_[x, 24], np.r_[g, g[-1]], where='post', color=BLUE,
                linewidth=1.5, zorder=3)
        nz = np.flatnonzero(e > 1e-7)
        emergency.vlines(x[nz] + 1/12, 0, e[nz], color=ORANGE, linewidth=1.5, zorder=4)
        emergency.scatter(x[nz] + 1/12, e[nz], color=ORANGE, marker='o', s=14,
                          linewidths=0.3, edgecolors='white', zorder=5)
        ax.set_xlim(0, 24)
        ax.set_ylim(0, 1650)
        ax.set_yticks([0, 500, 1000, 1500])
        emergency.set_ylim(0, max(float(e.max()) * 1.2, 1))
        emergency.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, min_n_ticks=3))
        emergency.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
        ax.set_xticks([0, 6, 12, 18, 24], ['0', '6', '12', '18', '24'])
        ax.set_title(date.replace('-', '.'), fontsize=12, pad=8, loc='left')
        ax.tick_params(axis='y', colors=BLUE, length=3, pad=3)
        emergency.tick_params(axis='y', colors=ORANGE, length=3, pad=3)
        ax.tick_params(axis='x', length=3, pad=3)
        ax.spines['left'].set_color(BLUE)
        emergency.spines['right'].set_color(ORANGE)
        ax.spines['top'].set_visible(False)
        emergency.spines['top'].set_visible(False)
        ax.grid(axis='y', color='#DCE2E5', linewidth=0.6, alpha=0.8)
        ax.set_axisbelow(True)
    for ax in axes[-1, :]:
        ax.set_xlabel('时刻（小时）', labelpad=5)
    fig.text(0.014, 0.49, '调整后购电量（kWh/10 min）', va='center', rotation=90,
             color=BLUE, fontsize=12)
    fig.text(0.982, 0.49, '紧急购电量（kWh/10 min）', va='center', ha='right', rotation=90,
             color=ORANGE, fontsize=12)
    fig.legend([Line2D([0], [0], color=BLUE, lw=1.7),
                Line2D([0], [0], color=ORANGE, lw=1.5, marker='o', markersize=4)],
               ['调整后购电（左轴）', '紧急购电（右轴，各日刻度不同）'],
               loc='upper center', bbox_to_anchor=(0.50, 0.985), ncol=2,
               frameon=False, columnspacing=1.8, handlelength=1.8)
    for path in outputs:
        with path.open('xb') as stream:
            fig.savefig(stream, format=path.suffix[1:], dpi=260, facecolor='white')
        print(path)
    plt.close(fig)
    with audit_path.open('x', encoding='utf-8') as stream:
        json.dump({'source': str(source.relative_to(ROOT)),
                   'sha256': hashlib.sha256(source_bytes).hexdigest(),
                   'unit': 'kWh per 10-minute interval', 'clock_order': 'last column first',
                   'table1_table3_checks': 'passed; all four dates', 'data': audit},
                  stream, ensure_ascii=False, indent=2)
    print(json.dumps({d: {k: v for k, v in item.items() if not isinstance(v, list)}
                      for d, item in audit.items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
