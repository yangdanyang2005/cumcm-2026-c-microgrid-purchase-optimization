"""Compare the saved 0:00 forecast errors for problem 3.

Read-only source: results/value/forecast_value.json, p3's load_hist,
pv_official_0am and pv_fused_0am. The first panel is slot_mae
in kW; the second is daily_energy_mae in kWh. All three displayed series evaluate
the same 334 days and 48,096 10-minute forecasts. These 0:00 evaluations
are distinct from the complete intraday rolling forecast paths. The
official_issue_slot_mae values have a different evaluation population
and are intentionally not mixed into either panel.
Revision: remove the PV historical forecast row from the existing figure, retaining the other three rows and their original values and colors. All figures are exclusively saved to paper/figures with _changed. Existing
figures are never overwritten; --tag selects a new version.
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
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    if args.tag and not re.fullmatch(r'[A-Za-z0-9]+', args.tag):
        parser.error('--tag must be alphanumeric')
    tag = '_' + args.tag if args.tag else ''
    name = 'fig_p3_forecast_accuracy_no_pv_history' + tag + '_changed'
    outputs = [ROOT / 'paper/figures' / f'{name}.{ext}' for ext in ('pdf', 'png')]
    audit_path = BUILD / f'{name}.json'
    if any(path.exists() for path in [*outputs, audit_path]):
        raise FileExistsError('Output exists: use a fresh --tag; overwriting is forbidden.')
    source = ROOT / 'results/value/forecast_value.json'
    source_bytes = source.read_bytes()
    forecast = json.loads(source_bytes.decode('utf-8-sig'))['p3']
    keys = ['load_hist', 'pv_official_0am', 'pv_fused_0am']
    labels = ['负荷：历史预测', '光伏：题给预报', '光伏：融合预测']
    data = [forecast[key] for key in keys]
    assert all(item['n_days'] == 334 and item['n_forecasts'] == 48096 for item in data)
    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(),
                         'font.size': 12, 'axes.labelsize': 12, 'xtick.labelsize': 11.5,
                         'ytick.labelsize': 12, 'axes.unicode_minus': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': .8})
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.8), sharey=True)
    fig.subplots_adjust(left=.205, right=.977, bottom=.23, top=.82, wspace=.28)
    colors = ['#6D7478', '#E69F00', '#0072B2']
    y = np.arange(len(keys))
    panels = [('slot_mae', '逐点功率 MAE（kW）', '(a) 10 分钟功率预测', 260),
              ('daily_energy_mae', '日电量 MAE（kWh）', '(b) 全天电量预测', 3900)]
    for ax, (key, xlabel, title, xmax) in zip(axes, panels):
        values = np.array([item[key] for item in data])
        assert np.isfinite(values).all() and values.min() >= 0
        bars = ax.barh(y, values, height=.58, color=colors, edgecolor='white', linewidth=.6,
                       zorder=3)
        for bar, value in zip(bars, values):
            ax.text(value + xmax * .018, bar.get_y() + bar.get_height() / 2,
                     f'{value:,.2f}', va='center', ha='left', fontsize=11.5, color='#333333')
        ax.set_yticks(y, labels)
        ax.set_xlim(0, xmax)
        ax.set_title(title, fontsize=12, loc='left', pad=10)
        ax.set_xlabel(xlabel, labelpad=7)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color('#777777')
        ax.tick_params(axis='y', length=0, pad=8)
        ax.grid(axis='x', color='#DCE2E5', linewidth=.6, alpha=.8)
        ax.set_axisbelow(True)
    axes[0].set_xticks([0, 100, 200])
    axes[1].set_xticks([0, 1000, 2000, 3000])
    axes[0].invert_yaxis()
    for path in outputs:
        with path.open('xb') as stream:
            fig.savefig(stream, format=path.suffix[1:], dpi=260, facecolor='white')
        print(path)
    plt.close(fig)
    audit = {'source': str(source.relative_to(ROOT)),
             'sha256': hashlib.sha256(source_bytes).hexdigest(),
             'issue_time': '0:00', 'n_days': 334, 'n_forecasts': 48096,
             'slot_mae_unit': 'kW', 'daily_energy_mae_unit': 'kWh',
             'scope': '0:00 forecast evaluation, not all realized intraday rolling updates',
             'data': {key: {'slot_mae': forecast[key]['slot_mae'],
                            'daily_energy_mae': forecast[key]['daily_energy_mae']}
                      for key in keys}}
    with audit_path.open('x', encoding='utf-8') as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2)
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == '__main__':
    main()
