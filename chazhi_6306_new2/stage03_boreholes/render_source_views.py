"""将原生DXF局部按任意清晰度渲染；数字和文字来自原图，不经OCR。"""
from pathlib import Path
import argparse
import numpy as np
import ezdxf
from ezdxf import path as dxfpath
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection

from run import ROOT, extract_texts
from plots import set_font


def render(doc, dest, limits):
    x0, x1, y0, y1 = limits
    fig = plt.figure(figsize=(14, 14*(y1-y0)/(x1-x0)), dpi=180)
    ax = fig.add_axes([.015, .015, .97, .97])
    ax.set(xlim=(x0, x1), ylim=(y0, y1)); ax.set_aspect('equal'); ax.axis('off')
    lines, fills = [], []
    for e in doc.modelspace():
        typ = e.dxftype()
        if typ == 'TEXT':
            _, pos, _ = e.get_placement(); pos = e.ocs().to_wcs(pos)
            x, y = pos.x, pos.y
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            size = 14*.97/(x1-x0)*72*float(e.dxf.height)*.98
            ha = {0:'left',1:'center',2:'right',3:'left',4:'center',5:'left'}.get(e.dxf.halign, 'left')
            va = {0:'baseline',1:'bottom',2:'center',3:'top'}.get(e.dxf.valign, 'baseline')
            ax.text(x, y, e.plain_text(), fontsize=size, ha=ha, va=va, rotation=e.dxf.rotation, clip_on=True, zorder=4)
            continue
        if typ == 'CIRCLE':
            x, y, _ = e.dxf.center; r = e.dxf.radius
            if x+r < x0 or x-r > x1 or y+r < y0 or y-r > y1:
                continue
        paths = list(dxfpath.from_hatch(e)) if typ == 'HATCH' else [dxfpath.make_path(e)]
        for p in paths:
            for sub in p.sub_paths():
                pts = np.array([list(v)[:2] for v in sub.flattening(.08)])
                if len(pts) < 2 or pts[:,0].max()<x0 or pts[:,0].min()>x1 or pts[:,1].max()<y0 or pts[:,1].min()>y1:
                    continue
                if typ == 'HATCH' and e.dxf.solid_fill:
                    fills.append(pts)
                else:
                    lines.append(pts)
    ax.add_collection(PolyCollection(fills, facecolors='#555555', edgecolors='none', zorder=1))
    ax.add_collection(LineCollection(lines, linewidths=.35, colors='#222222', zorder=2))
    fig.savefig(dest, dpi=180, facecolor='white'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--extra-only', action='store_true')
    args = ap.parse_args()
    set_font()
    out = ROOT/'source_views'; out.mkdir(exist_ok=True)
    extras = {
        '补37': {'conflict_rows_29_31': (45, 73, -727, -715),
                 'conflict_row_60': (45, 73, -808, -794),
                 'conflict_row_65': (45, 73, -837, -815)},
        '东30': {'split_coal_10': (78, 90, -834, -826),
                 'split_coal_16': (78, 90, -919, -911),
                 'split_coal_17': (78, 90, -938, -930)}}
    for f in sorted((ROOT/'inputs/dxf').glob('*.dxf')):
        if args.extra_only and f.stem not in extras:
            continue
        doc = ezdxf.readfile(f)
        texts = extract_texts(doc)
        seam = min(r['y'] for r in texts if r['text'] == '3上煤')
        views = {} if args.extra_only else {'header':(0,110,-11,12), 'coal3':(45,108,seam-20,seam+45)}
        views.update(extras.get(f.stem, {}))
        for name, limits in views.items():
            render(doc, out/(f.stem+'_'+name+'.png'), limits)
        print('Rendered', f.stem, flush=True)


if __name__ == '__main__':
    main()
