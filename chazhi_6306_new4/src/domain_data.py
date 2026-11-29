"""new3唯一事件入口：完整events_local.csv与完整5m长方体计算域。"""
from dataclasses import dataclass
from datetime import date,timedelta
from pathlib import Path
import csv,hashlib,json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"data"/"source"/"events_local.csv"
CONFIG=ROOT/"config"/"domain.json"
START,END=date(2020,2,14),date(2024,1,18)
LEVELS=("A","B","C","D")
EXPECTED_SHA="5318666420a577d67e58c3525f3fd8043fdd03efd5570e8711600d04ce763108"
EXPECTED_TOTALS=(6553,6088,637,54)
EXPECTED_SPLITS=(3425,1476,8431)
Z_MIN,Z_MAX=-659.61,-288.68

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def energy_level(e):
    if not np.isfinite(e) or e<=0:raise ValueError(f"能量必须为正有限值: {e}")
    return 0 if e<1e3 else 1 if e<1e4 else 2 if e<1e5 else 3
def edges(cfg=None):
    c=cfg or json.loads(CONFIG.read_text(encoding="utf8"));x=np.arange(c["x_min_m"],c["x_max_m"]+2.5,5.);y=np.arange(c["y_min_m"],c["y_max_m"]+2.5,5.);z=np.r_[np.arange(c["z_min_m"],c["z_max_m"],5.),c["z_max_m"]]
    assert (len(x)-1,len(y)-1,len(z)-1)==tuple(c["shape_xyz"]);return x,y,z
def cell_index(v,e):
    i=int(np.searchsorted(e,v,side="right")-1)
    if v==e[-1]:i=len(e)-2
    return i
def split_indices(days):
    d=np.asarray(days);return {"train":np.flatnonzero(d<="2021-12-31"),"validation":np.flatnonzero((d>="2022-01-01")&(d<="2022-12-31")),"evaluation":np.flatnonzero(d>="2023-01-01")}

@dataclass
class DomainData:
    days:np.ndarray;counts:np.ndarray;events:list;x_edges:np.ndarray;y_edges:np.ndarray;z_edges:np.ndarray;metadata:dict;status:np.ndarray=None;completeness:np.ndarray=None;source_rows:list=None
    @property
    def splits(self):return split_indices(self.days)
    @property
    def areas(self):return np.full((len(self.y_edges)-1,len(self.x_edges)-1),25.,np.float32)

def build_data(source=SOURCE):
    source=Path(source);h=sha256(source)
    if h!=EXPECTED_SHA:raise AssertionError(f"完整事件表SHA不符: {h}")
    xe,ye,ze=edges();days=np.array([(START+timedelta(days=i)).isoformat() for i in range((END-START).days+1)]);di={d:i for i,d in enumerate(days)};counts=np.zeros((len(days),4,len(ye)-1,len(xe)-1),np.int16);events=[[] for _ in days];outside={"xy_only":0,"z_only":0,"xy_and_z":0};all_rows=set()
    with source.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            x=float(r["local_x_m"]);y=float(r["local_y_m"]);z=float(r["z_m"]);e=float(r["energy_j"]);day=r["timestamp"][:10];row=str(r["source_row"]);all_rows.add(row);xy=xe[0]<=x<=xe[-1] and ye[0]<=y<=ye[-1];zz=ze[0]<=z<=ze[-1]
            if not (xy and zz):outside["xy_and_z" if not xy and not zz else "xy_only" if not xy else "z_only"]+=1;continue
            if day not in di:raise AssertionError(f"域内事件日期超日历: {row}/{day}")
            ix,iy,iz=cell_index(x,xe),cell_index(y,ye),cell_index(z,ze);g=energy_level(e);i=di[day];counts[i,g,iy,ix]+=1;events[i].append((g,iz,iy,ix,1,row,x,y,z,e,r["event_id"]))
    totals=tuple(map(int,counts.sum((0,2,3),dtype=np.int64)));sp=tuple(int(counts[v].sum(dtype=np.int64)) for v in split_indices(days).values())
    assert totals==EXPECTED_TOTALS and sp==EXPECTED_SPLITS and sum(outside.values())==824 and len(days)==1435
    selected={q[5] for a in events for q in a};assert {"211","1660"}<=selected
    meta={"domain_id":json.loads(CONFIG.read_text(encoding="utf8"))["domain_id"],"source":str(source.relative_to(ROOT)),"source_sha256":h,"source_rows":len(all_rows),"selected_events":sum(totals),"level_totals":dict(zip(LEVELS,totals)),"split_totals":dict(zip(("train","validation","evaluation"),sp)),"outside":outside,"pending_data":"无记录日不等于确认无事件；Z绝对基准待核实。"}
    status=np.full(len(days),"未知",object);completeness=np.full(len(days),None,object)
    prod=ROOT/"data"/"reference"/"production_daily.csv"
    if prod.exists():
        with prod.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                day=r.get("source_day") or r.get("day") or r.get("date")
                if day in di:
                    valid=str(r.get("opinion_valid","")).strip().lower() in {"1","true","yes"};opinion=(r.get("production_opinion") or r.get("opinion") or "").strip();stops={"停止生产","未生产","停产检修","矿井检修","放假停产","停采"};status[di[day]]="正常生产" if valid and opinion=="正常生产" else "停产/未生产" if valid and opinion in stops else "未知";completeness[di[day]]=valid
    return DomainData(days,counts,events,xe,ye,ze,meta,status,completeness,sorted(selected,key=lambda x:int(x)))

def load_embedded():
    """兼容只读元数据API；事件明确来自规范CSV，工程几何不参与筛选。"""
    d=build_data();return {"edges":{"X":d.x_edges.tolist(),"Y":d.y_edges.tolist(),"Z":d.z_edges.tolist()},"events":{day:[[None,q[6],q[7],q[8],q[5],1,q[9]] for q in ev] for day,ev in zip(d.days,d.events)},"polygons":[]}

def build_projections(data):
    D,G,Y,X=data.counts.shape;Z=len(data.z_edges)-1;xz=np.zeros((D,G,Z,X),np.int16);yz=np.zeros((D,G,Z,Y),np.int16);xyz=[]
    for i,evs in enumerate(data.events):
        q={}
        for g,z,y,x,n,row,*rest in evs:xz[i,g,z,x]+=n;yz[i,g,z,y]+=n;q[(g,z,y,x)]=q.get((g,z,y,x),0)+n
        xyz.append([(*k,n) for k,n in q.items()])
    totals=data.counts.sum((2,3),dtype=np.int64);assert np.array_equal(xz.sum((2,3),dtype=np.int64),totals) and np.array_equal(yz.sum((2,3),dtype=np.int64),totals) and sum(n for q in xyz for *_,n in q)==int(totals.sum())
    return xz,yz,xyz

def rolling_three_day_log_frames(a):
    out=np.zeros(a.shape,np.float16)
    for i in range(2,len(a)):out[i]=np.log1p(a[i-2:i+1].sum(0,dtype=np.int32)).astype(np.float16)
    return out
def history_sequence(frames,i):
    if i<9:raise ValueError("目标日前历史不足9日")
    return np.stack([frames[j] for j in range(i-7,i)])

class RollingDataset:
    """按目标日前7张三日窗提供旧counthead兼容样本。"""
    def __init__(self,data,indices):self.data=data;self.indices=np.asarray([i for i in indices if i>=9]);self.frames=rolling_three_day_log_frames(data.counts);self.hist=count_history_features(data.counts);self.base=prior_recent_rate(data.counts,data.splits["train"])[0]
    def __len__(self):return len(self.indices)
    def __getitem__(self,k):
        i=int(self.indices[k]);return history_sequence(self.frames,i),self.data.counts[i].astype(np.float32),np.log1p(self.hist[i]),self.base[i].astype(np.float32),i