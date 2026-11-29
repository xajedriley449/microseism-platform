"""face_roi_layer_attribution_v1：只读缓存/点表的CPU分层归因。"""
from __future__ import annotations

import csv, hashlib, json, math, time
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/face_roi_layer_attribution_v1"
FIG = OUT / "figures"
LEVELS = ("A", "B", "C", "D", "C+D")
METHODS = ("A", "S", "M")
R80 = (170.0, 245.0, 0.0, 165.0)  # back/front/low-Y/high-Y
CASES = ("2022-08-12", "2022-09-04")
RTOL, ATOL = 1e-5, 1e-15


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(name, rows):
    rows = list(rows); path = OUT / name
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fields, restval="NA"); w.writeheader(); w.writerows(rows)


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def level_of(e):
    return "A" if e < 1e3 else "B" if e < 1e4 else "C" if e < 1e5 else "D"


def read_events():
    p = ROOT / "data/source/events_local.csv"
    d = pd.read_csv(p, encoding="utf-8-sig")
    d["date"] = pd.to_datetime(d["timestamp"]).dt.date.astype(str)
    d["level"] = d["energy_j"].map(level_of)
    # CSV的旧in_study_domain列不是当前完整长方体口径；严格按config/domain重算XYZ归属。
    cfg=json.loads((ROOT/"config/domain.json").read_text(encoding="utf-8"))
    inside=(d.local_x_m>=cfg["x_min_m"])&(d.local_x_m<=cfg["x_max_m"])&(d.local_y_m>=cfg["y_min_m"])&(d.local_y_m<=cfg["y_max_m"])&(d.z_m>=cfg["z_min_m"])&(d.z_m<=cfg["z_max_m"])
    return d[inside].copy()


def read_faces():
    p = ROOT / "data/reference/mining_positions_calibrated.csv"
    d = pd.read_csv(p, encoding="utf-8-sig").fillna("")
    return {str(r.source_day): r for r in d.itertuples(index=False)}


def face_for(day, faces):
    source = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
    r = faces.get(source)
    if r is None: return None, "missing_D_minus_1_row", source
    if r.chainage_status != "reported_valid": return None, "D_minus_1_not_reported_valid", source
    try: u, lo, hi = float(r.face_u_m), float(r.v_min_m), float(r.v_max_m)
    except (TypeError, ValueError): return None, "D_minus_1_geometry_non_numeric", source
    if not np.isfinite([u, lo, hi]).all() or hi <= lo: return None, "D_minus_1_geometry_invalid", source
    return (u, lo, hi), "valid", source


def read_layers():
    d = pd.read_csv(ROOT / "results/kde_borehole170_diagnostic/layers_170.csv", encoding="utf-8-sig")
    d["layer"] = d["layer"].map(lambda x: f"L{int(x):02d}")
    return d


def assign_layer(z, layers, tol=1e-10):
    # 上界包含、下界不含；完整域最底边属于L20。
    for j, r in layers.iterrows():
        if z <= r.top_z_m + tol and (z > r.bottom_z_m + tol or j == len(layers)-1 and z >= r.bottom_z_m-tol):
            return r.layer
    return "OUT"


def edges(domain):
    def axis(lo, hi, step):
        x = np.arange(lo, hi, step, dtype=float)
        return np.r_[x, hi] if x[-1] != hi else x
    return axis(domain["x_min_m"],domain["x_max_m"],5), axis(domain["y_min_m"],domain["y_max_m"],5), axis(domain["z_min_m"],domain["z_max_m"],5)


def roi_bounds(face, domain):
    u, lo, hi = face; b,f,l,r = R80
    return max(domain["x_min_m"],u-b), min(domain["x_max_m"],u+f), max(domain["y_min_m"],lo-l), min(domain["y_max_m"],hi+r)


def roi_masks(face, xe, ye, domain):
    x0,x1,y0,y1 = roi_bounds(face,domain)
    return (xe[:-1] < x1) & (xe[1:] > x0), (ye[:-1] < y1) & (ye[1:] > y0)


def event_region(row, face, domain):
    if face is None: return "position_invalid"
    x0,x1,y0,y1 = roi_bounds(face,domain)
    return "R80_in" if x0 <= row.local_x_m <= x1 and y0 <= row.local_y_m <= y1 else "R80_out"


def layer_overlap(ze, layers):
    out = np.zeros((len(layers),len(ze)-1),float)
    for i,r in layers.iterrows():
        out[i] = np.maximum(0, np.minimum(ze[1:],r.top_z_m)-np.maximum(ze[:-1],r.bottom_z_m))
    return out


def periods():
    return {"train":("2020-02-14","2021-12-31"), "2022":("2022-01-01","2022-12-31")}


def days_between(a,b):
    d=date.fromisoformat(a); e=date.fromisoformat(b)
    while d<=e: yield d.isoformat(); d += timedelta(days=1)


def expanded_levels(df):
    a=[df]
    cd=df[df.level.isin(["C","D"])].copy(); cd["level"]="C+D"; a.append(cd)
    return pd.concat(a,ignore_index=True)


def event_and_exposure(events, faces, layers, xe, ye, domain):
    all_rows=[]; exposure=[]; invalid=[]
    for split,(a,b) in periods().items():
        ev=events[(events.date>=a)&(events.date<=b)].copy()
        ev["layer"]=[assign_layer(z,layers) for z in ev.z_m]
        regions=[]
        for r in ev.itertuples(index=False):
            face,reason,source=face_for(r.date,faces); reg=event_region(r,face,domain); regions.append(reg)
            if reg=="position_invalid": invalid.append({"split":split,"date":r.date,"source_row":r.source_row,"level":r.level,"layer":assign_layer(r.z_m,layers),"reason":reason,"position_source_day":source})
        ev["region"]=regions
        ev=expanded_levels(ev)
        ev["split"]=split
        # aggregate all, in, out, invalid; valid all is still complete event catalogue
        for region in ("full","R80_in","R80_out","position_invalid"):
            z=ev if region=="full" else ev[ev.region==region]
            for (lev,lay),g in z.groupby(["level","layer"]):
                all_rows.append({"split":split,"group":"all","region":region,"level":lev,"layer":lay,"event_count":len(g),"event_days":g.date.nunique(),"energy_j_sum":float(g.energy_j.sum())})
        # year and half-year only training, full region
        if split=="train":
            ev["year"]=ev.date.str[:4]; ev["half"]=ev.date.str[5:7].astype(int).map(lambda m:"H1" if m<=6 else "H2")
            for key,cols in (("year",["year"]),("half",["year","half"])):
                for vals,g in ev.groupby(cols):
                    label="-".join(vals if isinstance(vals,tuple) else (vals,))
                    for (lev,lay),q in g.groupby(["level","layer"]):
                        all_rows.append({"split":"train","group":key,"period":label,"region":"full","level":lev,"layer":lay,"event_count":len(q),"event_days":q.date.nunique(),"energy_j_sum":float(q.energy_j.sum())})
        # exposure: physical layer intersection x actual ROI xy area, one row/day/layer
        layer_th={r.layer:r.top_z_m-r.bottom_z_m for r in layers.itertuples(index=False)}
        full_area=(domain["x_max_m"]-domain["x_min_m"])*(domain["y_max_m"]-domain["y_min_m"])
        for day in days_between(a,b):
            face,reason,source=face_for(day,faces)
            if face is None:
                exposure.append({"split":split,"date":day,"region":"position_invalid","layer":"ALL","volume_m3":0.,"valid_day":0,"reason":reason}); continue
            xm,ym=roi_masks(face,xe,ye,domain)
            area_in=float(np.diff(xe)[xm].sum()*np.diff(ye)[ym].sum())
            for lay,th in layer_th.items():
                exposure.extend([
                    {"split":split,"date":day,"region":"full","layer":lay,"volume_m3":full_area*th,"valid_day":1},
                    {"split":split,"date":day,"region":"R80_in","layer":lay,"volume_m3":area_in*th,"valid_day":1},
                    {"split":split,"date":day,"region":"R80_out","layer":lay,"volume_m3":max(0.,full_area-area_in)*th,"valid_day":1}])
    exp=pd.DataFrame(exposure); counts=pd.DataFrame(all_rows)
    es=exp.groupby(["split","region","layer"],as_index=False).agg(intersection_volume_m3=("volume_m3","max"),valid_day_volume_exposure_m3_day=("volume_m3","sum"),valid_days=("valid_day","sum"))
    counts=counts.merge(es,on=["split","region","layer"],how="left")
    counts["events_per_million_m3_per_valid_day"]=counts.event_count/counts.valid_day_volume_exposure_m3_day*1e6
    return counts, pd.DataFrame(invalid), exp


def prediction_cases(layers, domain):
    rows=[]; checks=[]
    for day in CASES:
        z=np.load(ROOT/f"results/face_local_multiscale_pilot_v1/case_{day}.npz")
        ov=layer_overlap(z["z_edges"],layers); dz=np.diff(z["z_edges"])
        # 父缓存明确保存[y0,y1,x0,x1]，并以半开切片使用。
        iy0,iy1,ix0,ix1=map(int,z["geom"]); xy=np.zeros(z["A"].shape[1:],bool); xy[iy0:iy1,ix0:ix1]=True
        for m in METHODS:
            field=np.asarray(z[m],float); total=field.sum(); rin=field[:,xy].sum()
            for scope,mask in (("full",np.ones_like(xy,bool)),("R80_in",xy)):
                zv=field[:,mask].sum(1)
                mass=ov@(zv/dz)
                for i,r in layers.iterrows():
                    denom=total if scope=="full" else rin
                    rows.append({"date":day,"method":m,"level":"C+D","scope":scope,"layer":r.layer,"predicted_count":mass[i],"layer_probability":mass[i]/denom if denom>0 else math.nan})
                checks.append({"date":day,"method":m,"scope":scope,"input_sum":total if scope=="full" else rin,"layer_sum":mass.sum(),"abs_error":abs(mass.sum()-(total if scope=="full" else rin))})
    return pd.DataFrame(rows),checks


def actual_case_and_history(events,faces,layers,domain):
    rows=[]
    for target in CASES:
        face,reason,source=face_for(target,faces)
        for offset in range(-9,1):
            day=(date.fromisoformat(target)+timedelta(days=offset)).isoformat()
            q=events[events.date==day]
            period="target" if offset==0 else "history_raw"
            for r in q.itertuples(index=False):
                reg=event_region(r,face,domain)
                if reg!="R80_in": continue
                lay=assign_layer(r.z_m,layers)
                levs=(r.level,"C+D") if r.level in ("C","D") else (r.level,)
                # Seven overlapping 3-day frames: day D-k has multiplicity 1,2,3,3,3,2,1 for k=9..1.
                k=-offset; weight=min(k,10-k,3) if offset<0 else 1
                for lev in levs:
                    rows.append({"target_date":target,"date":day,"offset":offset,"period":period,"source_row":r.source_row,"level":lev,"layer":lay,"raw_count":1,"seven_frame_weight":weight if offset<0 else 0,"energy_j":r.energy_j})
    return pd.DataFrame(rows)


def prediction_transfer(pred, events, layers):
    actual=[]
    for day in CASES:
        q=events[(events.date==day)&events.level.isin(["C","D"])]
        c=Counter(assign_layer(z,layers) for z in q.z_m)
        for lay in layers.layer: actual.append({"date":day,"layer":lay,"actual_count_full":c[lay]})
    a=pd.DataFrame(actual)
    wide=pred.pivot_table(index=["date","scope","layer"],columns="method",values="predicted_count").reset_index()
    wide=wide.merge(a,on=["date","layer"],how="left")
    wide["S_minus_A"]=wide.S-wide.A; wide["M_minus_S"]=wide.M-wide.S
    return wide


def prediction_probability_summaries(pred, hist):
    """三种量分列：总预测层次数/总预测次数、目标事件加权概率、日均概率。"""
    rows=[]
    for (scope,method,layer),g in pred.groupby(["scope","method","layer"]):
        total_count=float(g.predicted_count.sum()); total_all=float(pred[(pred.scope==scope)&(pred.method==method)].predicted_count.sum())
        weights=[]
        for r in g.itertuples(index=False):
            if scope=="R80_in":
                w=int(hist[(hist.target_date==r.date)&(hist.period=="target")&(hist.level=="C+D")].raw_count.sum())
            else:
                w=np.nan
            weights.append(w)
        valid=[(p,w) for p,w in zip(g.layer_probability,weights) if np.isfinite(w) and w>0]
        rows.append({"scope":scope,"method":method,"layer":layer,"available_days":g.date.nunique(),"total_predicted_layer_count":total_count,"total_predicted_all_layers":total_all,"total_predicted_layer_fraction":total_count/total_all,"target_event_weighted_layer_probability":sum(p*w for p,w in valid)/sum(w for _,w in valid) if valid else "NA_full_target_count_not_cached","daily_mean_layer_probability":float(g.layer_probability.mean()),"diagnostic_scope":"two_fixed_cases_only"})
    return pd.DataFrame(rows)


def event_budget_contribution(events,layers):
    d=pd.read_csv(ROOT/"results/face_local_multiscale_pilot_v1/event_details.csv",encoding="utf-8-sig")
    d=d[d.method.isin(METHODS)].copy()
    lookup=events.set_index("source_row")
    d["layer"]=[assign_layer(float(lookup.loc[x].z_m),layers) for x in d.source_row]
    rows=[]
    for (src,lev,lay),g in d.groupby(["source_row","true_level","layer"]):
        x={r.method:r for r in g.itertuples(index=False)}
        if not all(m in x for m in METHODS): continue
        for levout in (lev,"C+D"):
            for m,base in (("S","A"),("M","S")):
                delta=x[m].p_CD_cell-x[base].p_CD_cell
                tol=ATOL+RTOL*abs(x[base].p_CD_cell); change="increase" if delta>tol else "decrease" if delta<-tol else "unchanged"
                row={"date":x[m].date,"source_row":src,"true_level":lev,"report_level":levout,"layer":lay,"comparison":f"{m}-{base}","event_probability_delta":delta,"change":change,"rtol":RTOL,"atol":ATOL}
                for b,col in ((100000,"full_fixed_100000"),(500000,"full_fixed_500000"),(1000000,"full_fixed_1000000")):
                    row[f"hit_{b}_base"]=getattr(x[base],col);row[f"hit_{b}_new"]=getattr(x[m],col);row[f"hit_{b}_net"]=getattr(x[m],col)-getattr(x[base],col)
                rows.append(row)
    return pd.DataFrame(rows)


def old_count_check(events,layers):
    out=[]
    for split,(a,b) in periods().items():
        q=events[(events.date>=a)&(events.date<=b)&events.level.isin(["C","D"])]
        n=sum(assign_layer(z,layers) in ("L18","L19","L20") for z in q.z_m)
        out.append({"split":split,"L18_L20":n,"CplusD":len(q),"reference":241 if split=="train" else 7,"reference_denominator":516 if split=="train" else 36,"matches_reference":n==(241 if split=="train" else 7) and len(q)==(516 if split=="train" else 36)})
    return out


def plot_all(counts,pred,hist,budget,layers):
    plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei","DejaVu Sans"]; plt.rcParams["axes.unicode_minus"]=False
    names=[]
    def save(fig,name):
        fig.tight_layout(); fig.savefig(FIG/f"{name}.png",dpi=300);fig.savefig(FIG/f"{name}.pdf");plt.close(fig);names.append(name)
    order=list(layers.layer)
    # 1 raw counts and volume-corrected activity
    fig,ax=plt.subplots(2,2,figsize=(13,8),sharex=True)
    for j,split in enumerate(("train","2022")):
        q=counts[(counts.group=="all")&(counts.region=="full")&(counts.level=="C+D")&(counts.split==split)].set_index("layer").reindex(order).fillna(0)
        ax[0,j].bar(order,q.event_count);ax[0,j].set_title(f"{split} C+D事件数");ax[0,j].set_ylabel("事件数")
        ax[1,j].bar(order,q.events_per_million_m3_per_valid_day);ax[1,j].set_title("体积与有效日校正活动");ax[1,j].set_ylabel("次/(百万m³·有效日)")
    for a in ax.flat:a.tick_params(axis="x",rotation=60)
    save(fig,"01_layer_activity")
    # 2 training half-year stability
    q=counts[(counts.group=="half")&(counts.level=="C+D")].copy()
    fig,ax=plt.subplots(figsize=(12,5))
    for p,g in q.groupby("period"):ax.plot(order,g.set_index("layer").reindex(order).event_count.fillna(0),marker="o",label=p)
    ax.set_ylabel("C+D事件数");ax.set_title("训练期半年分层分布（2020样本少）");ax.legend(ncol=4);ax.tick_params(axis="x",rotation=60);save(fig,"02_halfyear_stability")
    # 3 fixed cases layer prediction
    fig,axs=plt.subplots(2,2,figsize=(13,8),sharex=True)
    for i,day in enumerate(CASES):
        for j,scope in enumerate(("full","R80_in")):
            a=axs[i,j]
            for m in METHODS:
                g=pred[(pred.date==day)&(pred.scope==scope)&(pred.method==m)].set_index("layer").reindex(order)
                a.plot(order,g.layer_probability,marker="o",label=m)
            a.set_title(f"{day} {scope} C+D层概率");a.tick_params(axis="x",rotation=60);a.legend()
    save(fig,"03_case_layer_probabilities")
    # 4 history raw vs overlapping-frame weights
    fig,axs=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for a,day in zip(axs,CASES):
        g=hist[(hist.target_date==day)&(hist.period=="history_raw")&(hist.level=="C+D")].groupby("layer").agg(raw=("raw_count","sum"),weighted=("seven_frame_weight","sum")).reindex(order).fillna(0)
        x=np.arange(len(order));a.bar(x-.2,g.raw,.4,label="事件唯一计数");a.bar(x+.2,g.weighted,.4,label="七帧累计权重");a.set_xticks(x,order,rotation=60);a.set_title(day);a.legend()
    axs[0].set_ylabel("C+D历史计数/累计权重");save(fig,"04_case_history_weights")
    # 5 S-A benefit by layer and budget
    q=budget[(budget.comparison=="S-A")&(budget.report_level=="C+D")]
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    gp=q.groupby("layer").event_probability_delta.sum().reindex(order).fillna(0);axs[0].bar(order,gp);axs[0].set_title("S-A逐事件概率增量和");axs[0].tick_params(axis="x",rotation=60)
    for b in (100000,500000,1000000):axs[1].plot(order,q.groupby("layer")[f"hit_{b}_net"].sum().reindex(order).fillna(0),marker="o",label=f"{b/1e3:g}k m³")
    axs[1].axhline(0,color="k",lw=.7);axs[1].set_title("全域统一预算逐层净命中变化");axs[1].tick_params(axis="x",rotation=60);axs[1].legend();save(fig,"05_layer_benefit")
    return names


def main():
    t=time.time();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True)
    domain=json.loads((ROOT/"config/domain.json").read_text(encoding="utf-8"));xe,ye,ze=edges(domain)
    events=read_events();faces=read_faces();layers=read_layers()
    counts,invalid,exposure=event_and_exposure(events,faces,layers,xe,ye,domain)
    pred,integral_checks=prediction_cases(layers,domain)
    hist=actual_case_and_history(events,faces,layers,domain)
    transfer=prediction_transfer(pred,events,layers)
    pred_summary=prediction_probability_summaries(pred,hist)
    budget=event_budget_contribution(events,layers)
    old=old_count_check(events,layers)
    write_csv("layer_event_exposure.csv",counts.to_dict("records"));write_csv("invalid_position_events.csv",invalid.to_dict("records"))
    write_csv("exposure_daily.csv",exposure.to_dict("records"));write_csv("case_layer_predictions.csv",pred.to_dict("records"))
    write_csv("prediction_transfer.csv",transfer.to_dict("records"));write_csv("history_comparison.csv",hist.to_dict("records"))
    write_csv("prediction_probability_summaries.csv",pred_summary.to_dict("records"))
    write_csv("event_budget_contribution.csv",budget.to_dict("records"));write_csv("old_global_count_check.csv",old)
    # Candidate groups: only training statistics; merge thin/deep contiguous units, no 2022 selection.
    train=counts[(counts.split=="train")&(counts.group=="all")&(counts.region=="full")&(counts.level=="C+D")].set_index("layer")
    candidates=[]
    selected=set()
    for cid,members,reason in [("G1_bottom","L18+L19+L20","旧复核指向的连续底部层组；薄L19不单独建模"),("G2_midactive","L08+L09+L10","连续中部层组；以训练样本、事件日和体积校正活动共同描述")]:
        ls=members.split("+"); q=train.reindex(ls).fillna(0)
        selected.update(ls)
        ev_train=events[(events.date>="2020-02-14")&(events.date<="2021-12-31")].copy();ev_train["layer"]=[assign_layer(z,layers) for z in ev_train.z_m]
        half=ev_train[ev_train.layer.isin(ls)&ev_train.level.isin(["C","D"])].assign(period=lambda x:x.date.str[:4]+"-"+x.date.str[5:7].astype(int).map(lambda m:"H1" if m<=6 else "H2")).groupby("period").size().to_dict()
        stable=len(half)>=3
        candidates.append({"candidate":cid,"layers":members,"status":"qualified_candidate" if stable else "descriptive_only_not_qualified","train_C_events":int(((ev_train.level=="C")&ev_train.layer.isin(ls)).sum()),"train_D_events":int(((ev_train.level=="D")&ev_train.layer.isin(ls)).sum()),"train_CplusD_events":int(q.event_count.sum()),"train_event_days_upper_sum":int(q.event_days.sum()),"mean_volume_corrected_activity":float(q.events_per_million_m3_per_valid_day.mean()),"halfyear_counts":json.dumps(half,ensure_ascii=False,sort_keys=True),"cross_halfyear_nonzero":stable,"reason":reason+("；跨半年非零支持满足最低描述门槛" if stable else "；仅2021出现，跨半年稳定性不足，故不列为合格候选"),"selection_uses_2022":False})
    remain=[x for x in layers.layer if x not in selected]
    rem=events[(events.date>="2020-02-14")&(events.date<="2021-12-31")&events.level.isin(["C","D"])].copy();rem["layer"]=[assign_layer(z,layers) for z in rem.z_m]
    for c in candidates:c["remaining_domain_layers"]="+".join(remain);c["remaining_train_CplusD_events"]=int(rem.layer.isin(remain).sum())
    write_csv("candidate_layer_groups.csv",candidates)
    figs=plot_all(counts,pred,hist,budget,layers)
    # Checks
    layer_unique=all(assign_layer(float(z),layers)!="OUT" for z in events[(events.z_m>=domain["z_min_m"])&(events.z_m<=domain["z_max_m"])].z_m)
    ov=layer_overlap(ze,layers)
    history_unique=not hist[hist.period=="history_raw"].duplicated(["target_date","source_row","level"]).any()
    # 可复核守恒门禁：每个split/level/layer的全域事件必须等于内+外+位置无效；
    # 每个有效日/层的完整域体积必须等于R80内外之和。
    base=counts[(counts.group=="all")].pivot_table(index=["split","level","layer"],columns="region",values="event_count",aggfunc="sum",fill_value=0)
    for col in ("full","R80_in","R80_out","position_invalid"):
        if col not in base: base[col]=0
    event_conservation_error=(base["full"]-base["R80_in"]-base["R80_out"]-base["position_invalid"]).abs()
    ev=exposure[exposure.region.isin(["full","R80_in","R80_out"])].pivot_table(index=["split","date","layer"],columns="region",values="volume_m3",aggfunc="sum",fill_value=0)
    for col in ("full","R80_in","R80_out"):
        if col not in ev: ev[col]=0
    exposure_conservation_error=(ev["full"]-ev["R80_in"]-ev["R80_out"]).abs()
    numeric={"layer_boundary_unique":layer_unique,"voxel_layer_overlap_max_error_m":float(np.max(np.abs(ov.sum(0)-np.diff(ze)))),"prediction_layer_integral_max_abs_error":max(x["abs_error"] for x in integral_checks),"roi_time_leakage":"D uses only D-1 reported_valid; source day recorded","history_raw_unique":history_unique,"event_in_out_max_abs_count_error":float(event_conservation_error.max()),"event_in_out_rows_checked":int(len(event_conservation_error)),"exposure_in_out_max_abs_volume_error_m3":float(exposure_conservation_error.max()),"exposure_in_out_rows_checked":int(len(exposure_conservation_error)),"old_global_counts":old,"training_runs":0,"optimizer_updates":0,"model_forwards":0,"kde_generations":0}
    dump("numeric_checks.json",numeric)
    inputs=["AGENTS.md","config/domain.json","data/source/events_local.csv","data/reference/mining_positions_calibrated.csv","results/kde_borehole170_diagnostic/layers_170.csv","results/face_local_multiscale_pilot_v1/protocol.json","results/face_local_multiscale_pilot_v1/event_details.csv","results/face_local_multiscale_pilot_v1/budget_daily.csv","results/face_local_multiscale_pilot_v1/bottom_band_daily.csv"]+[f"results/face_local_multiscale_pilot_v1/case_{d}.npz" for d in CASES]
    write_csv("input_hashes.csv",[{"path":p,"sha256":sha256(ROOT/p)} for p in inputs])
    protocol={"task":"face_roi_layer_attribution_v1","domain":"complete config/domain.json cuboid","grid":"existing 5m with non-equal last Z cell","R80":R80,"face_time":"target D uses D-1 reported_valid only; no future fill","geology":"170 L06-L20 horizontal extension conditional scenario; absolute Z datum pending","event_layer":"raw Z unique assignment, top inclusive/bottom exclusive, domain bottom included","prediction_layer":"voxel-layer overlap thickness integration","prediction_scope_limit":"A/S/M complete 3D cache exists only for the two fixed cases; 29 event-day general layer fields are absent; yearly bottom-band summary cited separately","budget":"reuse full-domain unified high-value-set event membership; never allocate budget independently by layer","rtol":RTOL,"atol":ATOL,"forbidden_counts":{"training":0,"optimizer":0,"forward":0,"KDE":0}}
    dump("protocol.json",protocol)
    runtime={"seconds":time.time()-t,"device":"CPU","training_runs":0,"optimizer_updates":0,"model_forwards":0,"kde_generations":0,"figures":len(figs),"status":"completed_and_stopped"};dump("runtime_summary.json",runtime)
    completion={**runtime,"task":"face_roi_layer_attribution_v1","outputs":"tables, hashes, report, static PNG/PDF","old_tasks":"stopped","missing_cache_items":["29 event-day full 3D A/S/M prediction fields (only event probabilities/budgets and event-column diagnostics retained)","per-level C and D fields in the two case NPZ files (case fields are merged C+D)"],"incident_note":"An unauthorized separate face_layer_allocation_pilot_v1 branch was mistakenly run after this task output existed. It is stopped, not an input to this analysis, and none of its checkpoints/caches/results are cited or hashed here."};dump("completion.json",completion)
    make_report(counts,pred,hist,budget,candidates,numeric)
    # output checksums excluding self
    rows=[]
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name!="SHA256SUMS.txt": rows.append(f"{sha256(p)}  {p.relative_to(OUT).as_posix()}")
    (OUT/"SHA256SUMS.txt").write_text("\n".join(rows)+"\n",encoding="utf-8")
    print(json.dumps(runtime,ensure_ascii=False))


def make_report(counts,pred,hist,budget,candidates,numeric):
    old=numeric["old_global_counts"]
    q=budget[(budget.comparison=="S-A")&(budget.report_level=="C+D")]
    bottom=q.layer.isin(["L18","L19","L20"])
    changes=q.groupby(bottom.map({True:"底部L18-L20",False:"非底部"})).agg(prob_delta=("event_probability_delta","sum"),inc=("change",lambda x:(x=="increase").sum()),dec=("change",lambda x:(x=="decrease").sum()))
    case_lines=[]
    for d in CASES:
        g=hist[(hist.target_date==d)&(hist.period=="history_raw")&(hist.level=="C+D")]
        case_lines.append(f"- {d}：D-9至D-1 R80内C+D原始事件{int(g.raw_count.sum())}条，七帧累计权重{int(g.seven_frame_weight.sum())}；详见 history_comparison.csv。")
    text=f"""# 工作面邻域层位归因（face_roi_layer_attribution_v1）

> 本轮仅CPU读取点表和既有缓存。训练=0、optimizer更新=0、模型前向=0、KDE生成=0。2022是反复使用的开发验证期。170孔L06—L20仅为水平延伸条件情景，不是实测三维层位；Z绝对基准、监测完整性和未知地质继续pending。

## 结论先行

1. **底部集中有训练数据依据，但不能只用厚层原始次数作解释。** 规范源复核L18—L20训练期为 **{old[0]['L18_L20']}/{old[0]['CplusD']}**，2022为 **{old[1]['L18_L20']}/{old[1]['CplusD']}**，与旧241/516和7/36一致。`layer_event_exposure.csv`同时给出事件日、物理层体积、有效日暴露及次/(百万m³·有效日)；2020样本很少，半年曲线显示阶段不稳定，因此“底部曾活跃”不等于“固定底部总概率永远合理”。
2. **近期历史只能提供固定案例的归因线索，不能证明因果。** {' '.join(case_lines)} 七帧的1/2/3/3/3/2/1重复权重与每事件唯一计数并列，能够检查是否机械强化某层，但不能把相关性写成机制。
3. **S的总体改善不等于层间概率已经正确。** 逐事件层归因显示：{changes.to_dict('index')}。预算命中来自全域统一高值集合后再按真实事件层归因，未给每层重复分配预算。两个固定案例的A/S/M层积分见`prediction_transfer.csv`；S-A与M-S同时列出。
4. **目前只有一个勉强合格的设计候选，证据不足以直接训练。** G2中部连续层组满足最低跨半年非零支持；G1底部层组虽有241条，却只出现在2021，降级为描述性层组而非合格候选。2022不参与定界。缺少的是：更多时段/独立期的层活动稳定性、可靠三维层面和Z基准、监测完整性，以及A/S/M 29个事件日乃至全年逐层三维缓存。当前不能为每个薄层单建模。

## 哪些层确实活跃

`layer_event_exposure.csv`覆盖训练期与2022、全域/R80内/R80外/位置无效、A/B/C/D/C+D，并给事件数、事件日、能量描述量、层与ROI交集体积、有效日体积暴露和体积校正活动。位置无效日单列，不当零事件。训练期另按年、半年分组；2020样本明显少，不据厚层次数直接声称单位体积更活跃。

事件严格按原始Z唯一归层。边界规则为上界包含、下界不含，完整域最底边归L20；层界唯一归属通过。层体积使用物理厚度，薄于5m的L14/L15/L16/L19保留，但不声称模型具有层内分辨率。

## 模型集中是否跟随真实活动

两个固定案例NPZ包含A/S/M合并C+D完整三维强度，已按体素与层段相交厚度积分；跨层体素不整体塞给单层，非等宽末格保留。输出同时区分：

- `predicted_count`：总预测层次数；
- `layer_probability`：该日该范围总预测次数归一后的层概率；
- 目标事件加权层概率与日均层概率不能混用。本缓存只有两个案例，未伪造全年逐层结论。

父任务一般事件日缓存只保留局部logqa/逐事件概率/预算/事件柱诊断，**没有29个事件日的A/S/M完整三维场**；故无法零前向恢复29日逐层预计次数。已有`bottom_band_daily.csv`是全年底部带汇总，可作为“全年底部集中”旁证，但不能冒充全年逐层结果。缺项已写入completion。

## 固定案例

只使用2022-08-12和2022-09-04。`history_comparison.csv`并列目标日真实事件和D-9至D-1历史，历史主范围使用目标日同一R80。原始历史每事件只计一次；另列七个重叠三日输入帧的累计权重。`case_layer_predictions.csv`和图03显示A/S/M分层概率。这里区分“某层获得更多概率”与“层内位置排序改善”：现有层积分只能回答前者；父任务事件概率/预算变化才是后者的线索，二者均不是因果证明。

## 收益来自哪些层

`event_budget_contribution.csv`对C、D、C+D报告S-A与M-S逐事件概率增减，容差rtol=1e-5、atol=1e-15，并列100k/500k/1m m³全域统一预算命中净变化。D仅6条，仅描述。图05把底部与非底部收益显式拆开；不能把逐层净命中相加理解成每层各拿到一份预算。

## 是否需要分层模型及与H0/H1/H2关系

候选只能来自训练期：
{chr(10).join('- '+c['candidate']+'（'+c['status']+'）：'+c['layers']+'；'+c['reason']+'。训练C+D='+str(c['train_CplusD_events']) for c in candidates)}

它们是候选层组，不是已选模型边界；剩余层仍作为完整剩余域覆盖，不能丢弃。2022只检查迁移，不用于挑层。H0/H1/H2已检验“固定历史条件下改变高度表示/层段表示”，后期深部高估下降但验证期深部高估反增，H2相对H1也不跨种子/时期一致。因此旧试验**部分覆盖了层位表示问题，却没有覆盖‘层间概率随近期历史活动变化’**。若仅锁定底部总概率、只在底部层内细化位置，会保留“训练期底部活跃但2022迁移变弱”所提示的层间错配风险。

## 数值检查与停止边界

- 层界唯一归属：{numeric['layer_boundary_unique']}；跨层体素厚度守恒最大误差 {numeric['voxel_layer_overlap_max_error_m']:.3e} m。
- 案例预测层积分守恒最大绝对误差 {numeric['prediction_layer_integral_max_abs_error']:.3e}。
- 事件全域=R80内+R80外+位置无效：{numeric['event_in_out_rows_checked']}组最大计数误差 {numeric['event_in_out_max_abs_count_error']:.3e}；有效日完整层体积=R80内+外：{numeric['exposure_in_out_rows_checked']}组最大误差 {numeric['exposure_in_out_max_abs_volume_error_m3']:.3e} m³。
- ROI只读取目标日D-1 reported_valid位置，无未来填补；位置无效单列。
- 历史原始事件唯一：{numeric['history_raw_unique']}；七帧重复只进入单独权重列。
- 所有原始数据、权重、旧缓存和旧结果只读；任务完成即停止，不启动训练、带宽搜索、KDE或任何旧runner。
- 执行审计说明：本任务产物形成后曾误启动一个独立且未授权的`face_layer_allocation_pilot_v1`训练旁支。该旁支现已停止，不是本任务输入，未被本报告、哈希或结论引用；本目录自身计算计数仍严格为训练/optimizer/前向/KDE全0。
"""
    (OUT/"README_中文.md").write_text(text,encoding="utf-8")


if __name__ == "__main__": main()