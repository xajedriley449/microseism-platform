"""以独立的更新步长分析量化重叠、目录事件覆盖和候选样本数。"""
import json
import numpy as np
from common import HIGH, STEPS, cli, csv_write, figure, load, plt, spans


def main():
    p=cli(__doc__)
    p.add_argument("--max-overlap",type=float,default=2/3)
    p.add_argument("--min-high-coverage",type=float,default=.95)
    args=p.parse_args()
    choice=json.loads((args.out/"window_choice.json").read_text(encoding="utf-8"))
    w=choice["hours"]
    if not w or choice["cell"]!=args.cell: raise ValueError("请先用相同格长运行 analyze_window.py")
    _,events,_,_,splits,_=load(args.archive,args.cell)
    rows=[]
    for split,(a,b) in splits.items():
        i,j=spans(events,[a],b-a)
        i,j=int(i[0]),int(j[0])
        high=events[i:j,-1]>=HIGH
        for s in STEPS:
            starts=np.arange(a,b-w+1,s)
            lo,hi=spans(events,starts,w)
            hit=np.zeros(j-i,dtype=int)
            np.add.at(hit,lo[lo<hi]-i,1)
            end=np.zeros(j-i+1,dtype=int)
            np.add.at(end,hi[lo<hi]-i,1)
            hit=np.cumsum(hit-end[:-1])
            covered=int(np.sum((hit>0)&high))
            rows.append(dict(split=split,step_hours=s,windows=len(starts),overlap=max(0,1-s/w),
                             unique_events=int(np.sum(hit>0)),unique_high_covered=covered,unique_high_total=int(high.sum()),
                             high_coverage=covered/int(high.sum()) if high.any() else None,
                             assignments_per_covered_event=float(hit.sum()/max(1,np.sum(hit>0))),
                             positive_windows=int(sum(np.any(events[l:r,-1]>=HIGH) for l,r in zip(lo,hi)))))
    rr=[r for r in rows if r["split"]=="calibration"]
    chosen=next((r["step_hours"] for r in rr if r["overlap"]<=args.max_overlap+1e-12
                 and (r["high_coverage"] or 0)>=args.min_high_coverage),None)
    csv_write(args.out/"step_metrics.csv",rows)
    (args.out/"step_choice.json").write_text(json.dumps(dict(hours=chosen,horizon=w,cell=args.cell,
          max_overlap=args.max_overlap,min_high_coverage=args.min_high_coverage),indent=2),encoding="utf-8")
    fig,ax=plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    ax[0].plot(STEPS,[r["windows"] for r in rr],"o-",label="Candidate windows")
    ax[0].plot(STEPS,[r["positive_windows"] for r in rr],"s-",label="Positive windows")
    ax[0].legend(frameon=False)
    ax[1].plot(STEPS,[r["assignments_per_covered_event"] for r in rr],"o-",color="#216c75")
    for a,y in zip(ax,["Calibration window count","Assignments per covered event"]):
        a.set(xlabel="Update step (h)",ylabel=y,xticks=STEPS);a.grid(alpha=.2)
        if chosen:a.axvline(chosen,color="#9c3328",ls=":")
    figure(fig,args.out,"fig2_step_redundancy")
    print("Selected step:",chosen)


if __name__=="__main__":
    main()
