"""以公共起报日比较时窗，并按前70%目录的可用性规则选取最短时窗。"""
import json
import numpy as np
from common import HIGH, HORIZONS, cli, csv_write, figure, load, plt, spans, stamp


def main():
    p = cli(__doc__)
    p.add_argument("--min-voxels", type=int, default=8)
    p.add_argument("--max-empty", type=float, default=.20)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    days, events, _, vox, splits, _ = load(args.archive, args.cell)
    rows = []
    for split, (a, b) in splits.items():
        starts = np.arange(a, b - max(HORIZONS) + 1, 24)
        for w in HORIZONS:
            lo, hi = spans(events, starts, w)
            counts = hi-lo
            occupied = [len(np.unique(vox[i:j])) for i,j in zip(lo,hi)]
            positive = [np.any(events[i:j, -1]>=HIGH) for i,j in zip(lo,hi)]
            rows.append(dict(split=split, hours=w, origins=len(starts), median_events=float(np.median(counts)),
                             median_voxels=float(np.median(occupied)), empty_fraction=float(np.mean(counts==0)),
                             positive_windows=int(sum(positive))))
    def pick(min_voxels, max_empty):
        return next((r["hours"] for r in rows if r["split"]=="calibration"
                     and r["median_voxels"]>=min_voxels and r["empty_fraction"]<=max_empty), None)
    chosen = pick(args.min_voxels,args.max_empty)
    csv_write(args.out/"window_metrics.csv",rows)
    (args.out/"window_choice.json").write_text(json.dumps(
        dict(hours=chosen,cell=args.cell,min_voxels=args.min_voxels,max_empty=args.max_empty,
             splits={k:[stamp(days,a),stamp(days,b)] for k,(a,b) in splits.items()},
             sensitivity=[dict(min_voxels=v,max_empty=e,hours=pick(v,e))
                          for v in (6,8,10,12) for e in (.15,.20,.25)]),indent=2),encoding="utf-8")
    fig,ax=plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    for split in splits:
        rr=[r for r in rows if r["split"]==split]
        ax[0].plot(HORIZONS,[r["median_voxels"] for r in rr],"o-",label=split)
        ax[1].plot(HORIZONS,[100*r["empty_fraction"] for r in rr],"o-",label=split)
    for a,limit,label in zip(ax,[args.min_voxels,100*args.max_empty],
                             ["Median occupied XYZ cells","Empty windows (%)"]):
        a.axhline(limit,color=".5",ls="--")
        if chosen:a.axvline(chosen,color="#9c3328",ls=":")
        a.set(xlabel="Target horizon (h)",ylabel=label,xticks=HORIZONS)
        a.grid(alpha=.2)
    ax[0].legend(frameon=False)
    figure(fig,args.out,"fig1_window_density")
    print("Selected horizon:", chosen)


if __name__=="__main__":
    main()
