"""只画已读取的孔位与孔内层序，不插值或连接地层界面。"""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Patch
from PIL import Image


def set_font():
    candidates = [Path('/root/.local/share/fonts/CodexCJK.ttf'), Path('C:/Windows/Fonts/msyh.ttc'),
                  Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
    for p in candidates:
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(p)).get_name()
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 10,
                         'savefig.facecolor': 'white', 'axes.spines.top': False,
                         'axes.spines.right': False})


def style(lith):
    if '煤' in lith:
        return '#293849', ''
    if '互层' in lith:
        return '#afc4c5', '///'
    if any(s in lith for s in ['中粗', '中粒', '中砂']):
        return '#bc9256', ''
    if '细粒砂' in lith:
        return '#dec49c', ''
    if lith == '砾岩':
        return '#c1a99a', 'oo'
    if any(s in lith for s in ['粘土', '泥岩']):
        return '#cbb6b1', ''
    if '粉砂' in lith:
        return '#b8cbcc', ''
    if lith == '石灰岩':
        return '#c9d2a9', ''
    return '#eeeeee', '..'


def create_plots(inp, out, collars, intervals, seams):
    set_font()
    order = ['补37', '补30', '170', '东30']
    colors = ['#1e6f78', '#4167a5', '#b37833', '#a25055']
    cs = {r['borehole_id']: r for r in collars}
    fig = plt.figure(figsize=(13.5, 6.5), dpi=180)
    fig.text(.055, .94, '6306 四钻孔：孔口坐标与采掘平面图对应', fontsize=19, weight='bold', color='#172f43')
    fig.text(.055, .895, '采用柱状图表头坐标定位，并与原始DXF的钻孔圆符号核对', fontsize=11, color='#5c6873')
    ax = fig.add_axes([.065, .31, .9, .52])
    ext = json.loads((inp / 'background_extent.json').read_text(encoding='utf-8'))
    # The registration bundle describes the same fixed extent in local u,v.
    ax.imshow(Image.open(inp / 'registered_background.png'), extent=ext['extent_uv_m'], origin=ext['origin'], alpha=.72)
    for hole, col in zip(order, colors):
        c = cs[hole]; u, v = c['local_u_m'], c['local_v_m']
        ax.scatter([u], [v], s=85, c=col, edgecolors='white', linewidths=1.4, zorder=5)
        offset = (10, 17) if hole != '补30' else (10, -33)
        ax.annotate(f'{hole}\nu={u:.2f}, v={v:.2f} m', (u, v), xytext=offset,
                    textcoords='offset points', fontsize=10, color=col,
                    bbox={'facecolor': 'white', 'alpha': .95, 'edgecolor': 'none', 'pad': 3}, zorder=6)
    ax.set(xlim=(-230, 1550), ylim=(-180, 450), xlabel='工作面局部 u / m', ylabel='工作面局部 v / m')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=.15)
    rows = []
    for hole in order:
        r = next(x for x in seams if x['borehole_id'] == hole and x['preferred_for_coal3_review'])
        rows.append([hole, r['bank_cn'], f'{r["top_depth_m"]:.2f}—{r["bottom_depth_m"]:.2f}',
                     f'{r["thickness_m"]:.2f}', f'{r["collar_elevation_m"]:.2f}',
                     f'{cs[hole]["collar_plan_xy_discrepancy_m"]*1000:.2f}'])
    tb = fig.add_axes([.12, .075, .8, .15]); tb.axis('off')
    table = tb.table(cellText=rows, colLabels=['孔号', '煤层复核候选栏', '3上煤孔深区间 / m', '煤厚 / m', '孔口标高 / m', '图内位置差 / mm'],
                     cellLoc='center', loc='center', colWidths=[.09, .18, .24, .13, .17, .19])
    table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1, 1.3)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#dbe3e7')
        cell.set_facecolor('#eaf0f4' if r == 0 else ('white' if r % 2 else '#f5f8fa'))
    fig.text(.055, .025, '图内残差不代表现场测量精度。孔深不是绝对高程；未核孔斜和高程基准。此图不定义研究域或地质覆盖范围。', fontsize=9, color='#5c6873')
    fig.savefig(out / '6306_borehole_positions.png'); plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(14, 8), sharey=True, dpi=180)
    fig.subplots_adjust(left=.07, right=.98, top=.79, bottom=.17, wspace=.16)
    fig.text(.06, .94, '3上煤附近的孔内岩层：保留原始成果栏', fontsize=20, weight='bold', color='#172f43')
    fig.text(.06, .892, '各孔以本栏3上煤顶界为0；只展示读取到的层序，不将不同孔之间连层。数值为原图层厚。', fontsize=11, color='#5c6873')
    for ax, hole in zip(axes, order):
        bank = 'logging' if hole == '东30' else 'drilling'
        seam = next(r for r in seams if r['borehole_id'] == hole and r['bank'] == bank)
        reference_depth = seam['top_depth_m']
        rows = [r for r in intervals if r['borehole_id'] == hole and r['bank'] == bank]
        for r in rows:
            top = r['top_from_bottom_minus_thickness_m'] - reference_depth
            bottom = r['bottom_depth_m'] - reference_depth
            if bottom < -60 or top > 15:
                continue
            a, b = max(top, -60), min(bottom, 15)
            lith = r['lithology_text'] or r['coal_name']
            color, hatch = style(lith)
            ax.add_patch(Rectangle((0, a), .36, b-a, facecolor=color, edgecolor='#777777', linewidth=.5, hatch=hatch))
            if b-a >= 2.8:
                text = lith or '岩性未填文字'
                separator = '\n' if len(text) > 7 else ' '
                text = text.replace('长石石英中粒砂岩', '长石石英\n中粒砂岩')
                clipped = '*' if top < -60 or bottom > 15 else ''
                ax.text(.41, (a+b)/2, f'{text}{separator}{r["interpreted_gross_thickness_m"]:.2f} m{clipped}', fontsize=8.5, va='center')
        ax.axhline(0, color='#b45547', linewidth=1, linestyle='--', zorder=1)
        bank_name = '测井成果' if bank == 'logging' else '钻探成果'
        ax.set_title(f'{hole}｜{bank_name}\n3上煤顶界孔深 {reference_depth:.2f} m', fontsize=11, pad=12)
        ax.set(xlim=(-.05, 1.42), ylim=(15, -60), xticks=[])
        ax.grid(axis='y', alpha=.13)
        ax.spines['bottom'].set_visible(False)
    axes[0].set_ylabel('相对本孔本栏3上煤顶界的深度 / m\n负值位于煤层上方')
    legend = [Patch(facecolor=style(s)[0], edgecolor='#777', hatch=style(s)[1], label=label)
              for s, label in [('煤', '煤'), ('中粒砂岩', '中、粗砂岩'), ('细粒砂岩', '细砂岩'),
                               ('粉砂岩', '粉砂岩'), ('泥岩', '泥岩/粘土岩'), ('互层', '互层'), ('', '未获得岩性文字')]]
    fig.legend(handles=legend, ncol=7, loc='lower center', bbox_to_anchor=(.5, .085), fontsize=9, frameon=False)
    fig.text(.06, .045, '* 该段仅显示一部分，标注为原图全段厚度。东30的岩性图案暂未自动解释；报告中可关联的4段岩性另存。', fontsize=9, color='#5c6873')
    fig.text(.06, .02, '补30、补37的综合煤层深度与此处钻探栏有差异。颜色仅区分岩性名称，不代表力学强度。', fontsize=9, color='#5c6873')
    fig.savefig(out / '6306_near_coal_columns.png'); plt.close(fig)
