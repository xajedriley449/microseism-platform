"""冻结空间概率与T0/T1总量重组的纯统计核心；无训练与导入副作用。"""
import csv,hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.special import gammaln

LEVELS=("A","B","C","D");GROUPS=[("A",(0,)),("B",(1,)),("C",(2,)),("D",(3,)),("C+D",(2,3))]
BUDGETS=(.01,.025,.05,.1,.2)

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_frozen_rates(path,days,splits):
    """只读取冻结T0/T1 A-D；显式校验唯一键、日期、C+D既存行及类型。"""
    rows=[]
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] in ("T0","T1"):rows.append(r)
    by={};cd={}
    for r in rows:
        k=(r["date"],r["split"],r["method"],r["level"])
        if k in by or k in cd:raise ValueError(f"冻结总量键重复: {k}")
        q={**r,"observed":float(r["observed"]),"predicted_mu":float(r["predicted_mu"])}
        (cd if r["level"]=="C+D" else by)[k]=q
    out={};expected=0
    for split in ("validation","evaluation"):
        for i in map(int,splits[split]):
            day=str(days[i])
            for method in ("T0","T1"):
                vals=[]
                for lev in LEVELS:
                    k=(day,split,method,lev)
                    if k not in by:raise ValueError(f"冻结总量缺键: {k}")
                    vals.append(by[k]["predicted_mu"]);expected+=1
                ck=(day,split,method,"C+D")
                if ck not in cd or not np.isclose(cd[ck]["predicted_mu"],vals[2]+vals[3],rtol=1e-12,atol=1e-12):raise ValueError(f"C+D冻结合并不一致: {ck}")
                out[(i,method)]=np.asarray(vals,float)
    if len(by)!=expected:raise ValueError("冻结总量存在范围外或重复A-D行")
    return out

def mix_group(mu,p,levels):
    rate=float(np.asarray(mu)[list(levels)].sum())
    if rate<=0:return rate,None
    q=sum(float(mu[g])*p[g] for g in levels)/rate
    q=q/q.sum(dtype=np.float64)
    return rate,q

def sparse_voxel_score(mu,p,events):
    """精确稀疏体素Poisson NLL及分解；events为(z,y,x,n)。"""
    mu=float(mu);n=sum(int(e[3]) for e in events)
    if mu<0 or not np.isfinite(mu):raise ValueError("mu必须有限非负")
    if mu==0:
        if n:return {"voxel_nll":np.inf,"count_nll":np.inf,"position_nll":np.inf,"factorial_adjustment":np.nan}
        return {"voxel_nll":0.,"count_nll":0.,"position_nll":0.,"factorial_adjustment":0.}
    position=0.;cell_fact=0.
    for z,y,x,c in events:
        prob=float(p[z,y,x])
        if prob<=0:return {"voxel_nll":np.inf,"count_nll":float(mu-n*np.log(mu)+gammaln(n+1)),"position_nll":np.inf,"factorial_adjustment":float(sum(gammaln(e[3]+1) for e in events)-gammaln(n+1))}
        position-=c*np.log(prob);cell_fact+=gammaln(c+1)
    count=float(mu-n*np.log(mu)+gammaln(n+1));adj=float(cell_fact-gammaln(n+1))
    return {"voxel_nll":float(count+position+adj),"count_nll":count,"position_nll":float(position),"factorial_adjustment":adj}

def selections(p,volume,area,budgets=BUDGETS):
    def one(q,size):
        ids=np.flatnonzero(size>0);order=ids[np.argsort(-(q.flat[ids]/size.flat[ids]),kind="stable")];cum=np.cumsum(size.flat[order]);total=size.sum();out={}
        for b in budgets:
            n=np.searchsorted(cum,b*total,side="left")+1;take=order[:n];m=np.zeros(size.size,bool);m[take]=1;out[b]=(m.reshape(size.shape),float(size.flat[take].sum()/total))
        return out
    return one(p,volume),one(p.sum(0),area)

def layer_mass(p,volume,fractions):
    """p是体素概率质量；按体素与层真实相交厚度比例拆分并守恒。"""
    q=np.einsum("zyx,lz->l",p,fractions,optimize=True)
    if not np.isclose(q.sum(),p.sum(),rtol=1e-10,atol=1e-12):raise AssertionError("层积分不守恒")
    return q

def aggregate(rows,keys):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    out=[]
    for key,q in groups.items():
        ev=sum(int(x["observed"]) for x in q);d=len(q);r=dict(zip(keys,key));r.update({"days":d,"event_days":sum(int(x["observed"])>0 for x in q),"observed_events":ev,"predicted_total":sum(float(x["predicted_mu"]) for x in q),"daily_mae":sum(abs(float(x["observed"])-float(x["predicted_mu"])) for x in q)/d,"poisson_nll_per_day":sum(float(x["count_poisson_nll"]) for x in q)/d,"occurrence_brier":sum(float(x["occurrence_brier"]) for x in q)/d,"voxel_poisson_nll_per_day":sum(float(x["voxel_poisson_nll"]) for x in q)/d,"voxel_count_term_per_day":sum(float(x["count_poisson_nll"]) for x in q)/d,"voxel_position_term_per_day":sum(float(x["xyz_position_nll"]) if x["xyz_position_nll"]!="NA" else 0 for x in q)/d,"voxel_factorial_adjustment_per_day":sum(float(x["factorial_adjustment"]) for x in q)/d})
        for f in ("xyz_position_nll","xy_position_nll","conditional_height_nll","layer_position_nll"):
            r[f+"_per_event"]=sum(float(x[f]) for x in q if x[f]!="NA")/ev if ev else "NA"
        for b in BUDGETS:
            r[f"volume_coverage_{100*b:g}pct"]=sum(int(x[f"volume_hits_{100*b:g}pct"]) for x in q)/ev if ev else "NA";r[f"xy_coverage_{100*b:g}pct"]=sum(int(x[f"xy_hits_{100*b:g}pct"]) for x in q)/ev if ev else "NA"
        out.append(r)
    return out