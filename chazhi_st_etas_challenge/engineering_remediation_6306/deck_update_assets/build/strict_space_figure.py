"""Render the archived paired XYZ scores for the group-meeting evidence slide."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = ROOT / 'trained_optimization'


def main():
    sources = pd.read_csv(ARCHIVE / 'results/space_forecasts.csv', dtype={'site': str})
    same = sources.site.eq('6306') & sources.cohort.eq('common') & sources.method.eq('route3')
    prior = sources.loc[same, ['date', 'event_id', 'mass_nll']]
    corrected = pd.read_csv(ARCHIVE / '6306/extended/evaluation_events.csv')
    corrected = corrected.loc[corrected.cohort.eq('common'), ['date', 'event_id', 'mass_nll']]
    paired = prior.merge(corrected, on=['date', 'event_id'], suffixes=('_base', '_new'), validate='one_to_one')
    assert len(paired) == len(prior) == len(corrected) == 137
    delta = paired.mass_nll_new.to_numpy() - paired.mass_nll_base.to_numpy()
    np.testing.assert_allclose(delta.mean(), -.13275676333824132, atol=1e-9)
    metrics = pd.read_csv(ARCHIVE / '6306/extended/evaluation_pairs.csv')
    check = metrics.query('cohort == "common" and reference == "route3" and metric == "mass_nll"').iloc[0]
    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(),
                         'axes.unicode_minus': True, 'savefig.facecolor': '#FFFFFF',
                         'axes.labelcolor': '#273F53', 'xtick.color': '#273F53', 'ytick.color': '#273F53'})
    fig, ax = plt.subplots(figsize=(7.15, 3.95), dpi=220)
    fig.subplots_adjust(left=.105, right=.969, top=.75, bottom=.227)
    lim = max(1.25, float(np.ceil(np.abs(delta).max() * 4)) / 4)
    bins = np.arange(-lim, lim + .251, .25)
    height, edges = np.histogram(delta, bins=bins)
    ax.bar(edges[:-1], height, width=.235, align='edge',
           color=np.where(edges[:-1] < -1e-9, '#3687A0', '#BDC8D4'), zorder=3)
    ax.axvline(0., color='#4D6275', linewidth=1.45, linestyle=(0, (4, 3)), zorder=4)
    ax.set_xlim(-lim, lim + .05)
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    ax.grid(axis='y', color='#E5EDF3', zorder=1)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.spines['left'].set_color('#A2B4C3')
    ax.spines['bottom'].set_color('#A2B4C3')
    ax.set_ylabel('事件数', fontsize=11, labelpad=6)
    ax.set_xlabel('逐震 NLL 差值（校正减参考）', fontsize=11, labelpad=5)
    ax.tick_params(labelsize=10)
    fig.text(.106, .92, '同一批事件的落点评分变化', fontsize=16, color='#174973', weight='bold')
    fig.text(.106, .825, '负值表示实际落点获得更高概率', fontsize=11, color='#46637A')
    fig.text(.106, .045, f'平均差 −0.133，14 日分块 95% 区间 [{check.lower_14d:.3f}, {check.upper_14d:.3f}]'.replace('-', '−'),
             fontsize=11, color='#174973', weight='bold')
    fig.savefig(HERE.parent / '6306_三维逐震配对评分.png')


if __name__ == '__main__':
    main()
