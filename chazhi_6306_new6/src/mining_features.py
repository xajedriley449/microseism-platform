"""仅用D-8..D-2历史日报构造固定10维采动向量。"""
from pathlib import Path
from datetime import date,timedelta
import csv,hashlib,json,numpy as np

ROOT=Path(__file__).resolve().parents[1];DAILY=ROOT/"data/reference/production_daily.csv";RAW=ROOT/"data/reference/production_reports_raw.csv"
ORDER=("a1","S3","S7","L","R","a1_valid","S3_valid","S7_valid","L_valid","R_valid")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_daily(path=DAILY):
    out={}
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            d=r["source_day"];out[d]={"advance":float(r["advance_m"]) if r["advance_m"] else 0.,"valid":r["advance_valid"]=="1","source_rows":r["source_rows"],"issues":r["issues"]}
    return out
def raw5(day,rows):
    D=date.fromisoformat(str(day));ds=[(D-timedelta(days=k)).isoformat() for k in range(8,1,-1)];q=[rows.get(d,{"advance":0.,"valid":False,"source_rows":"","issues":"missing_day"}) for d in ds];v=np.array([x["advance"] for x in q]);ok=np.array([x["valid"] for x in q],bool)
    a1=v[-1];aok=ok[-1];s3=v[-3:].sum();s3ok=ok[-3:].all();s7=v.sum();s7ok=ok.all();L=0.;Lok=False
    if aok and a1>0:L=0.;Lok=True
    elif aok:
        n=0
        for j in range(6,-1,-1):
            if not ok[j]:break
            if v[j]>0:Lok=True;break
            n+=1
        if n==7:Lok=True
        L=float(n)
    Rok=bool(ok[-2:].all());R=float(Rok and v[-2]==0 and v[-1]>0)
    return np.array([a1,s3,s7,L,R],np.float64),np.array([aok,s3ok,s7ok,Lok,Rok],bool),ds,q
def build(days,train_ids,path=DAILY):
    rows=load_daily(path);train=[]
    for i in train_ids:
        x,m,_,_=raw5(days[int(i)],rows)
        if m[0]:train.append(x[0])
    if not train or np.ptp(train)<=0:raise AssertionError("训练有效进尺无变化")
    q=max(1.,float(np.quantile(train,.95)));feat=np.zeros((len(days),10),np.float32);trace=[]
    for i,d in enumerate(days):
        x,m,ds,src=raw5(d,rows);z=np.array([np.log1p(x[0])/np.log1p(q),np.log1p(x[1])/np.log1p(3*q),np.log1p(x[2])/np.log1p(7*q),x[3]/7,x[4]])
        feat[i,:5]=np.where(m,z,0);feat[i,5:]=m
        trace.append({"target_day":str(d),"source_days":"|".join(ds),"source_rows":"|".join(s["source_rows"] for s in src),"daily_valid":"|".join(str(int(s["valid"])) for s in src),"assumed_available":True})
    return feat,trace,{"feature_order":ORDER,"q95_train_advance_m":q,"daily_sha256":sha(path),"raw_sha256":sha(RAW),"availability":"target D 00:00 assumes only D-8..D-2 reports available"}
def groups(feature):
    m=feature[:,5:];v=feature[:,:5];return np.array(["资料不完整" if not x[2] else "历史7日全零" if y[2]==0 else "最新日报恢复推进" if y[4]==1 else "其他有效" for x,y in zip(m,v)],object)