"""Plot the archived paired count scores used in the fourth chapter."""

from csv import DictReader
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MultipleLocator


HERE = Path(__file__).resolve().parent
SUMMARY = HERE.parent / 'temporal' / '已核验结果' / 'count_summary.csv'
MODES = ('history', 'multienergy', 'multienergy_operations')
LABELS = ('Chronos-2 C+D历史', 'Chronos-2 多能级', 'Chronos-2 多能级加采动',
          'Chronos-3 C+D历史', 'Chronos-3 多能级', 'Chronos-3 多能级加采动')
MODELS = [f'{version}_{mode}' for version in ('chronos-2', 'chronos-3') for mode in MODES]


def main():
    with SUMMARY.open(encoding='utf-8-sig', newline='') as stream:
        scores = {(row['model'], row['split']): row for row in DictReader(stream)
                  if row['arm'] == 'locked_mix'}
    font_manager.fontManager.addfont('C:/Windows/Fonts/simsun.ttc')
    font_manager.fontManager.addfont('C:/Windows/Fonts/times.ttf')
    plt.rcParams.update({'font.family': ['Times New Roman', 'SimSun'], 'font.size': 10,
                         'axes.unicode_minus': False, 'axes.linewidth': 0.7})
    figure, panels = plt.subplots(1, 2, figsize=(7.1, 2.74), sharex=True, sharey=True)
    for axis, (period, title) in zip(panels, (('evaluation', '（a）主评价期（383日）'),
                                             ('extension', '（b）顺延期（93日）')), strict=True):
        axis.axvline(0, color='#505050', linewidth=0.75, linestyle='--')
        axis.axhline(2.5, color='#c5c5c5', linewidth=0.65)
        for index, model in enumerate(MODELS):
            row = scores[model, period]
            delta, low, high = (float(row[key]) for key in ('delta_count_nll', 'lo14', 'hi14'))
            emphasis = model == 'chronos-3_multienergy'
            color = '#133f59' if index >= 3 else '#686868'
            axis.errorbar(delta, index, xerr=[[delta - low], [high - delta]],
                          fmt='D' if emphasis else 'o', markersize=5.0 if emphasis else 3.7,
                          color=color, capsize=2.5, linewidth=1.35 if emphasis else 0.95)
        axis.set_title(title, fontsize=10.5, pad=7)
        axis.set_xlim(-0.162, 0.072)
        axis.set_ylim(5.7, -0.7)
        axis.xaxis.set_major_locator(MultipleLocator(0.05))
        axis.tick_params(axis='both', length=0)
        axis.grid(axis='x', color='#dddddd', linewidth=0.45, zorder=0)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right', 'left']].set_visible(False)
    panels[0].set_yticks(range(len(LABELS)), LABELS)
    figure.supxlabel('相对60日近期率的日次数NLL差', y=0.032, fontsize=10)
    figure.subplots_adjust(left=0.245, right=0.983, bottom=0.223, top=0.88, wspace=0.14)
    figure.savefig(HERE / '次数配对区间.png', dpi=360, facecolor='white')
    plt.close(figure)


if __name__ == '__main__':
    main()
