"""独立二维高斯平滑并导出 XY、XZ、YZ 频次/能量 PNG。"""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.patches import Patch
import numpy as np

import settings as cfg

ROOT = Path(__file__).resolve().parent
VIEWS = {"XY": ("X", "Y"), "XZ": ("X", "Z"), "YZ": ("Y", "Z")}
INDEX = {"X": 1, "Y": 2, "Z": 3}


def write_csv(path, rows, names=None):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load():
    context = json.loads((ROOT / "data/context.json").read_text(encoding="utf-8"))
    origin = datetime.fromisoformat(context["calendar"][0]["day"])
    points = []
    with (ROOT / "data/events_2022H1.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if cfg.INSIDE_ONLY and not int(row["inside"]):
                continue
            hour = float(row["time_hours"])
            if not math.isfinite(hour) or not 0 <= hour < 24:
                raise ValueError("事件日内小时不在 [0,24)，不自动补时刻")
            t = (datetime.fromisoformat(row["source_day"]) - origin).total_seconds()/3600 + hour
            points.append((t, float(row["x_m"]), float(row["y_m"]), float(row["z_m"]),
                           float(row["energy_j"]) if row["energy_j"] else np.nan))
    events = np.array(sorted(points), dtype=float).reshape(-1, 5)
    edges = {a: np.asarray(context["edges"][a], dtype=float) for a in "XYZ"}
    if not np.isfinite(events[:, :4]).all():
        raise ValueError("事件坐标或时间无效")
    for axis, col in INDEX.items():
        if np.any((events[:, col] < edges[axis][0]) | (events[:, col] > edges[axis][-1])):
            raise ValueError(f"{axis} 坐标超出 HTML 网格，请先审计，不裁剪坐标")
    if np.any(np.isfinite(events[:, 4]) & (events[:, 4] <= 0)):
        raise ValueError("能量非正")
    return context, origin, events, edges


def bin_index(edges, value):
    if not edges[0] <= value <= edges[-1]:
        raise ValueError("坐标超出格网")
    return min(len(edges)-2, int(np.searchsorted(edges, value, side="right")-1))


def kernel(edges, center, sigma):
    if sigma == 0:
        return np.array([bin_index(edges, center)]), np.ones(1)
    lo = max(edges[0], center-cfg.CUTOFF_SIGMA*sigma)
    hi = min(edges[-1], center+cfg.CUTOFF_SIGMA*sigma)
    ids = np.arange(bin_index(edges, lo), bin_index(edges, hi)+1)
    scale = math.sqrt(2)*sigma
    weights = np.array([
        (math.erf((min(edges[i+1], hi)-center)/scale)
         - math.erf((max(edges[i], lo)-center)/scale))/2 for i in ids
    ])
    positive = weights > 0
    if not positive.any():
        return np.array([bin_index(edges, center)]), np.ones(1)
    return ids[positive], weights[positive]/weights[positive].sum()


def fields(events, edges, view):
    x, y = VIEWS[view]
    raw = np.zeros((2, len(edges[y])-1, len(edges[x])-1))
    smooth = np.zeros_like(raw)
    sx, sy = cfg.BANDWIDTH_M[view]
    for point in events:
        cx, cy = point[INDEX[x]], point[INDEX[y]]
        energy = point[4] if np.isfinite(point[4]) else 0
        mark = np.array([1, energy])
        raw[:, bin_index(edges[y], cy), bin_index(edges[x], cx)] += mark
        ix, wx = kernel(edges[x], cx, sx)
        iy, wy = kernel(edges[y], cy, sy)
        # 每个视图从事件投影坐标独立构造二维核，仅在本视图矩形格网边界归一化。
        smooth[:, iy[:, None], ix] += mark[:, None, None]*np.outer(wy, wx)
    if not np.allclose(raw.sum(axis=(1,2)), smooth.sum(axis=(1,2)), atol=1e-8, rtol=1e-12):
        raise ValueError("频次或已知能量不守恒")
    return raw, smooth


def configure_font():
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei"):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def decorations(ax, view, context, days, edges):
    if view == "XY":
        for feature in context["polygons"]:
            geom = feature["geometry"]
            polygons = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
            for polygon in polygons:
                ring = np.asarray(polygon[0])
                ax.plot(ring[:, 0], ring[:, 1], color="#476a77", lw=.7, zorder=4)
        for j, day in enumerate(days):
            p = context["positions"].get(day)
            if p:
                ax.plot([p["face_u_m"]]*2, [p["v_min_m"], p["v_max_m"]],
                        color=plt.cm.autumn(.1+.7*j/max(1,len(days)-1)), lw=1.6, ls="--",
                        label=f"工作面 {day}", zorder=5)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", fontsize=7, framealpha=.8)
        return
    bottom, top = edges["Z"][[0,-1]]
    for rock, _, _, ztop, zbottom, *_ in context["borehole170"]["layers"]:
        a, b = max(bottom, zbottom), min(top, ztop)
        if b > a:
            ax.axhspan(a, b, color=context["borehole170"]["colors"][rock],
                       alpha=cfg.LAYER_ALPHA, zorder=0)
            ax.axhline(a, color="#787878", lw=.35, alpha=.5, zorder=1)


def render(path, raw, smooth, view, channel, context, days, edges, start, end, n):
    x, y = VIEWS[view]
    k = 0 if channel == "count" else 1
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    unit = "次/投影格" if channel == "count" else "J/投影格"
    try:
        for ax, grid, label in zip(axes, (raw[k], smooth[k]), ("原始落格", "二维高斯")):
            decorations(ax, view, context, days, edges)
            limit = cfg.COLOR_MAX[channel] or float(grid.max()) or 1
            im = ax.pcolormesh(edges[x], edges[y], np.ma.masked_less_equal(grid, 0),
                               shading="flat", cmap="OrRd", alpha=cfg.FIELD_ALPHA,
                               norm=PowerNorm(cfg.GAMMA, vmin=0, vmax=limit), zorder=2)
            if cfg.SHOW_OBSERVED_POINTS:
                iy, ix = np.nonzero(raw[0])
                ax.scatter((edges[x][ix]+edges[x][ix+1])/2,
                           (edges[y][iy]+edges[y][iy+1])/2, s=6, facecolors="none",
                           edgecolors="#154c79", linewidths=.4, zorder=4)
            ax.set(xlim=(edges[x][0], edges[x][-1]), ylim=(edges[y][0], edges[y][-1]),
                   xlabel=f"{x} (m)", ylabel=f"{y} (m)", title=f"{view} | {label}")
            ax.grid(alpha=.12)
            if not grid.any():
                ax.text(.5,.5,"本窗无已知能量" if channel=="energy" and n else "本窗目录无记录",
                        transform=ax.transAxes, ha="center")
            fig.colorbar(im, ax=ax, ticks=limit*np.linspace(0,1,4)**(1/cfg.GAMMA),
                         format="%.3g", label=unit)
        note = "日级推进线为回顾性位置示意" if view=="XY" else "170孔层序水平延伸示意 · Z基准待核实"
        fig.suptitle(f"6306 | {start:%Y-%m-%d %H:%M} 至 {end:%Y-%m-%d %H:%M}（右端不含）\n"
                     f"{channel} | 事件 {n} | 二维带宽 {cfg.BANDWIDTH_M[view]} m | {note}", fontsize=11)
        if view != "XY":
            rocks = list(dict.fromkeys(layer[0] for layer in context["borehole170"]["layers"]
                                      if layer[3] > edges["Z"][0] and layer[4] < edges["Z"][-1]))
            fig.legend(handles=[Patch(facecolor=context["borehole170"]["colors"][r], label=r) for r in rocks],
                       loc="outside lower center", ncol=min(5,len(rocks)), fontsize=7)
        fig.savefig(path, dpi=cfg.DPI)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="输出子目录，默认采用 settings.py 的 OUTPUT_DIR")
    parser.add_argument("--limit", type=int, help="仅处理前N窗，用于快速检查")
    parser.add_argument("--no-png", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("limit 须为正数")
    scalars = (cfg.WINDOW_HOURS, cfg.STEP_HOURS, cfg.CUTOFF_SIGMA, cfg.GAMMA, cfg.DPI)
    if any(not math.isfinite(v) or v <= 0 for v in scalars):
        parser.error("时窗、步长、截断、gamma 和 dpi 须为有限正数")
    if any(len(s)!=2 or any(not math.isfinite(v) or v<0 for v in s) for s in cfg.BANDWIDTH_M.values()):
        parser.error("带宽须为两个非负有限数")
    if any(not 0<=a<=1 for a in (cfg.FIELD_ALPHA,cfg.LAYER_ALPHA)):
        parser.error("透明度须在0–1内")
    if any(v is not None and (not math.isfinite(v) or v<=0) for v in cfg.COLOR_MAX.values()):
        parser.error("色标上限须为正数或None")
    context, origin, events, edges = load()
    start, stop = datetime.fromisoformat(cfg.START), datetime.fromisoformat(cfg.END_EXCLUSIVE)
    coverage_stop = datetime.fromisoformat(context["calendar"][-1]["day"])+timedelta(days=1)
    if not origin <= start < stop <= coverage_stop:
        parser.error("选择时间超出准备好的目录日历")
    starts = []
    cursor = start
    while cursor+timedelta(hours=cfg.WINDOW_HOURS) <= stop:
        starts.append(cursor)
        cursor += timedelta(hours=cfg.STEP_HOURS)
    if args.limit:
        starts = starts[:args.limit]
    if not starts:
        parser.error("没有完整窗口")
    out = ROOT/(args.out or cfg.OUTPUT_DIR)
    # 每次输出到新目录，避免改时窗后混入上次旧图片。
    if out.exists():
        parser.error(f"输出目录已存在，请用 --out 指定新目录，避免混入旧图：{out}")
    out.mkdir(parents=True, exist_ok=False)
    for view in VIEWS:
        for channel in ("count", "energy"):
            (out/view/channel).mkdir(parents=True)
    if cfg.SAVE_ARRAYS:
        (out/"arrays").mkdir()
    configure_font()
    manifest, diagnostics = [], []
    for i, start in enumerate(starts):
        end = start+timedelta(hours=cfg.WINDOW_HOURS)
        a,b = ((dt-origin).total_seconds()/3600 for dt in (start,end))
        sample = events[(events[:,0]>=a)&(events[:,0]<b)]
        days = [r["day"] for r in context["calendar"]
                if datetime.fromisoformat(r["day"]) < end and
                datetime.fromisoformat(r["day"])+timedelta(days=1)>start]
        stem = f"{i:04d}_{start:%Y%m%dT%H%M}_to_{end:%Y%m%dT%H%M}"
        row = dict(window=i, start=start.isoformat(), end_exclusive=end.isoformat(),
                   events=len(sample), missing_energy=int(np.isnan(sample[:,4]).sum()),
                   monitoring_completeness="unknown",
                   face_days_present=";".join(day for day in days if day in context["positions"]),
                   face_days_missing=";".join(day for day in days if day not in context["positions"]))
        arrays = {}
        for view in VIEWS:
            raw,smooth = fields(sample,edges,view)
            for k,channel in enumerate(("count","energy")):
                filename = f"{view}/{channel}/{stem}.png"
                row[f"{view}_{channel}_png"] = filename if not args.no_png else ""
                if not args.no_png:
                    render(out/filename,raw,smooth,view,channel,context,days,edges,start,end,len(sample))
                total=raw[k].sum()
                diagnostics.append(dict(window=i,view=view,channel=channel,total=total,
                                        smooth_total=smooth[k].sum(),
                                        relative_l1=float(np.abs(raw[k]-smooth[k]).sum()/total) if total else "",
                                        rmse=float(np.sqrt(np.square(raw[k]-smooth[k]).mean()))))
            arrays.update({f"raw_{view}":raw.astype("float32"), f"smooth_{view}":smooth.astype("float32")})
        if cfg.SAVE_ARRAYS:
            np.savez_compressed(out/"arrays"/(stem+".npz"),**arrays,
                                **{"edges_"+a:e for a,e in edges.items()})
        manifest.append(row)
        if (i+1)%10==0 or i+1==len(starts):
            print(f"{i+1}/{len(starts)} 窗已完成",flush=True)
    write_csv(out/"windows.csv",manifest)
    write_csv(out/"same_window.csv",diagnostics)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (ROOT/"settings.py", ROOT/"data/events_2022H1.csv", ROOT/"data/context.json")}
    meta=dict(window_count=len(starts),config={k:v for k,v in vars(cfg).items() if k.isupper()},
              input_sha256=hashes, source=context["provenance"], png_count=0 if args.no_png else len(starts)*6,
              interpolation="per-view independent 2D event-centred Gaussian, rectangular edge renormalization",
              geology="170孔层序水平延伸示意，不参与核权重；目录与钻孔Z基准待核实",
              face="当窗各日回顾性推进位置代理，缺失日不填补")
    (out/"run.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print("输出目录",out)


if __name__=="__main__":
    main()
