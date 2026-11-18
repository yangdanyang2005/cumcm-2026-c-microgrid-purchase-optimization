"""Plot four-day planned/emergency purchases from read-only original results.

Source: results/problem2_classified.json, paper_daily[date].g / .e.
Input columns follow 00:10, 00:20, ..., 24:00 node order. In the project's
utils.to_clock_order convention, the last column is 00:00--00:10; move it
to the front before plotting natural clock order. Each plotted value is
kWh in [slot*10, (slot+1)*10) minutes, preserving the table timestamps.
No resampling or smoothing is performed. Table-selected planned values and
merged emergency intervals are independently checked before plotting.
Outputs: paper/figures/fig_p2_{plan,emergency}_four_dates[_tag]_new.{pdf,png}.
Existing images are never overwritten; use --tag for another version.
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
BUILD = ROOT / 'paper/build_5_3_lines'
BUILD.mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(BUILD / 'matplotlib')
LOCAL_PACKAGES = ROOT / 'paper/build_4_3/python_packages'
if LOCAL_PACKAGES.is_dir():
    sys.path.insert(0, str(LOCAL_PACKAGES))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

DATES = ('2025-03-20', '2025-06-21', '2025-09-23', '2025-12-21')
COLORS = ('#29855A', '#CA4947', '#E39427', '#337BB5')
STYLES = ('-', '--', '-.', ':')
MARKERS = ('o', 's', '^', 'D')


def slot(clock):
    hour, minute = map(int, clock.split(':'))
    assert minute % 10 == 0
    return hour * 6 + minute // 10


def validate(raw):
    assert raw['time_align'] == 'node_start'
    audit = {}
    for date in DATES:
        data = raw['paper_daily'][date]
        g, e = (np.roll(np.asarray(data[key], dtype=float), 1) for key in ('g', 'e'))
        assert g.shape == e.shape == (144,)
        assert np.isfinite(g).all() and np.isfinite(e).all()
        assert g.min() >= -1e-7 and e.min() >= -1e-7
        table = raw['paper'][date]
        for key, value in table['table1'].items():
            if re.fullmatch(r'\d+:\d+-\d+:\d+', key):
                start, end = map(slot, key.split('-'))
                assert end == start + 1
                assert abs(g[start] - value) < 1e-7
        assert abs(g.sum() - table['table1']['全天购电量']) < 1e-6
        covered = np.zeros(144, dtype=bool)
        for period, value in table['table3']:
            start, end = map(slot, period.split('-'))
            covered[start:end] = True
            assert abs(e[start:end].sum() - value) < 1e-6
        assert np.abs(e[~covered]).max(initial=0) < 1e-6
        audit[date] = {'plan_total_kwh': float(g.sum()),
                       'emergency_total_kwh': float(e.sum()),
                       'emergency_slot_max_kwh': float(e.max()),
                       'plan': g.tolist(), 'emergency': e.tolist()}
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    if args.tag and not re.fullmatch(r'[A-Za-z0-9]+', args.tag):
        parser.error('Use an alphanumeric version tag.')
    tag = f'_{args.tag}' if args.tag else ''
    names = [f'fig_p2_{kind}_four_dates{tag}_new' for kind in ('plan', 'emergency')]
    outdir = ROOT / 'paper/figures'
    outputs = [outdir / f'{name}.{ext}' for name in names for ext in ('pdf', 'png')]
    metadata = BUILD / f'lineplot_data{tag}_new.json'
    if any(path.exists() for path in [*outputs, metadata]):
        raise FileExistsError('Existing output found. Use a fresh --tag; no file is overwritten.')

    source = ROOT / 'results/problem2_classified.json'
    source_bytes = source.read_bytes()
    raw = json.loads(source_bytes.decode('utf-8-sig'))
    data = validate(raw)
    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font_path))
    family = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams.update({'font.family': family, 'font.size': 12.5,
                         'axes.labelsize': 12.5, 'xtick.labelsize': 12.5,
                         'ytick.labelsize': 12.5, 'legend.fontsize': 12.5,
                         'axes.unicode_minus': False, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'axes.linewidth': 0.8})
    x = np.arange(144) / 6
    ticks = [0, 24, 48, 72, 96, 120, 143]
    def interval_label(index):
        a, b = index * 10, (index + 1) * 10
        return f'{a//60:02d}:{a%60:02d}–\n{b//60:02d}:{b%60:02d}'

    for kind, name, ylabel in zip(('plan', 'emergency'), names,
                                  ('计划购电量（kWh）', '紧急购电量（kWh）')):
        fig, ax = plt.subplots(figsize=(7.2, 3.3))
        fig.subplots_adjust(left=0.115, right=0.975, bottom=0.255, top=0.84)
        for date, color, style, marker in zip(DATES, COLORS, STYLES, MARKERS):
            y = np.asarray(data[date][kind])
            ax.plot(x, y, color=color, linestyle=style, linewidth=1.6,
                    label=date.replace('-', '.'), zorder=3)
            # Sparse real observations make coincident lines distinguishable.
            marked = np.array([60, 72, 84, 96, 108, 120]) if kind == 'plan' else np.flatnonzero(y > 1e-6)
            if marked.size:
                ax.scatter(x[marked], y[marked], color=color, marker=marker,
                           s=16, edgecolors='white', linewidths=0.35, zorder=4)
        ax.set_xlim(-0.25, 24.1)
        peak = max(max(data[d][kind]) for d in DATES)
        ax.set_ylim(-0.035 * peak, 1.12 * peak)
        ax.set_xticks(np.asarray(ticks) / 6, [interval_label(i) for i in ticks])
        ax.get_xticklabels()[-1].set_ha('right')
        ax.set_xlabel('时间段（10 min）', labelpad=5)
        ax.set_ylabel(ylabel, labelpad=7)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, min_n_ticks=4))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
        ax.tick_params(axis='both', length=3, pad=4)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#777777')
        ax.grid(axis='y', color='#CDD4D7', linewidth=0.6, alpha=0.65)
        ax.set_axisbelow(True)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.015), ncol=4,
                  frameon=False, columnspacing=0.95, handlelength=1.65,
                  handletextpad=0.35, borderaxespad=0)
        for ext in ('pdf', 'png'):
            output = outdir / f'{name}.{ext}'
            with output.open('xb') as stream:
                fig.savefig(stream, format=ext, dpi=260, facecolor='white')
            print(output)
        plt.close(fig)
    with metadata.open('x', encoding='utf-8') as stream:
        json.dump({'source': str(source), 'sha256': hashlib.sha256(source_bytes).hexdigest(),
                   'slot_minutes': 10, 'time_align': 'node_start',
                   'clock_order': 'last source column first, as utils.to_clock_order',
                   'date_colors': dict(zip(DATES, COLORS)), 'data': data},
                  stream, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
