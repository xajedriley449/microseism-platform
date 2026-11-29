"""跨年份岩层叠加案例图集：固定权重有限日期推理、缓存、静态制图；绝不训练。"""
import sys,csv,json,math,time,hashlib,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np,torch
from scipy.special import ndtr
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import LogFormatterSciNotation

import input_bandwidth_selection as b
from checkpoint_io import load as old_load,protocol as old_protocol
from fouryear_data import build_data
from kde_borehole170 import load_layers,assign_layer,layer_fractions
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import build_sparse_xyz,make_model

OUT=ROOT/"results/bandwidth_geology_case_atlas_v1";CACHE=OUT/"cache"
QUOTAS={2020:3,2021:3,2022:4,2023:5,2024:1};SEED=20261111
NN=(('raw',None),('gaussian',5),('gaussian',10),('gaussian',20),('gaussian',40),('gaussian',80));KDES=(0,5,10,20,40,80)
COLORS=plt.get_cmap("tab20")(np.linspace(0,1,15))

def font():
    p=Path(r"C:\Windows\Fonts\msyh.ttc")
    if p.exists():fm.fontManager.addfont(p);name=fm.FontProperties(fname=p).get_name()
    else:name="DejaVu Sans"
    matplotlib.rcParams.update({"font.family":name,"font.sans-serif":[name],"axes.unicode_minus":False,"font.size":8.5});return name

def atomic_json(path,obj):
    p=Path(path);t=Path(str(p)+".tmp");t.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8");t.replace(p)

def write_csv(path,rows):
    rows=list(rows);fields=list(dict.fromkeys(k for r in rows for k in r));t=Path(str(path)+".tmp")
    with t.open("w",encoding="utf-8-sig",newline="") as f:w=csv.DictWriter(f,fields,restval="NA");w.writeheader();w.writerows(rows)
    t.replace(path)

def production():
    out={}
    with (ROOT/"data/reference/production_daily.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):out[r["source_day"]]=r
    return out

def split_name(data,i):
    if i in set(data.splits["train"]):return "训练期样本回看（非时外预测）"
    if i in set(data.splits["validation"]):return "验证期案例"
    return "后期历史案例"

def production_status(r):
    if not r:return "日报缺失"
    op=r["production_opinion"].strip();valid=r["opinion_valid"]=="1";av=r["advance_valid"]=="1";a=float(r["advance_m"]) if av and r["advance_m"] else None
    stop=any(x in op for x in ("停采","停产","检修","停止"))
    if valid and stop:return "停采"
    if av and a is not None and a>0:return "推进"
    if av and a==0:return "日报零进尺"
    return "未知/冲突"

def candidate_rows(data,layers):
    prod=production();bounds=np.array([x for r in layers for x in (r["top_z_m"],r["bottom_z_m"])]);rows=[]
    for i,day in enumerate(data.days):
        if i<9:continue
        ev=data.events[i];counts=[sum(e[4] for e in ev if e[0]==g) for g in range(4)];cd=[e for e in ev if e[0] in (2,3)];near=min((abs(e[8]-bounds).min() for e in cd),default=np.nan)
        pair=min((np.linalg.norm(np.asarray(a[6:9])-np.asarray(c[6:9])) for j,a in enumerate(cd) for c in cd[j+1:]),default=np.nan)
        layer_ids=[assign_layer(e[8],layers) for e in cd];r=prod.get(str(day));status=production_status(r)
        rows.append({"index":i,"date":str(day),"year":int(str(day)[:4]),"month":int(str(day)[5:7]),"split":split_name(data,i),"production_status":status,"advance_m":r["advance_m"] if r else "NA","advance_valid":r["advance_valid"] if r else "0","production_opinion":r["production_opinion"] if r else "NA","opinion_valid":r["opinion_valid"] if r else "0","production_source_rows":r["source_rows"] if r else "NA","A":counts[0],"B":counts[1],"C":counts[2],"D":counts[3],"total":sum(counts),"C+D":counts[2]+counts[3],"catalog_records":len(ev),"nearest_layer_boundary_m":near if np.isfinite(near) else "NA","nearest_cd_pair_m":pair if np.isfinite(pair) else "NA","cd_cross_layer":len(set(layer_ids))>1,"selection_reason":""})
    return rows

def choose_dates(rows):
    """先于预测、固定种子、有限贪心分层抽样。"""
    rng=np.random.default_rng(SEED);selected=[];counts={y:0 for y in QUOTAS};months={y:set() for y in QUOTAS}
    def add(pool,reason,n=1,years=None):
        q=[r for r in pool if r not in selected and r["year"] in QUOTAS and counts[r["year"]]<QUOTAS[r["year"]] and (years is None or r["year"] in years)]
        rng.shuffle(q);q.sort(key=lambda r:(r["month"] in months[r["year"]],min((abs(r["index"]-x["index"]) for x in selected if x["year"]==r["year"]),default=999)<21))
        for r in q[:n]:r["selection_reason"]=(r["selection_reason"]+";"+reason).strip(";");selected.append(r);counts[r["year"]]+=1;months[r["year"]].add(r["month"])
    # D级跨年且2023至少2日。
    for y in (2021,2022):add([r for r in rows if r["D"]>0],"D级事件跨年",1,{y})
    add([r for r in rows if r["D"]>0],"2023年D级事件",2,{2023})
    add([r for r in rows if r["C+D"]>=3],"C+D多事件",2)
    add([r for r in rows if r["nearest_layer_boundary_m"]!="NA" and float(r["nearest_layer_boundary_m"])<=5],"真实点距170孔参考层界≤5m",2)
    add([r for r in rows if r["production_status"]=="停采" and r["catalog_records"]==0],"日报停采且目录无记录",1)
    add([r for r in rows if r["production_status"] in ("停采","日报零进尺") and r["catalog_records"]>0],"停采/零进尺但目录有记录",1)
    add([r for r in rows if r["nearest_cd_pair_m"]!="NA" and float(r["nearest_cd_pair_m"])<30],"C+D近邻",1)
    for y,q in QUOTAS.items():add([r for r in rows if r["year"]==y],"年份配额随机补足",q-counts[y],{y})
    if any(counts[y]!=q for y,q in QUOTAS.items()):raise RuntimeError(f"年份配额无法满足: {counts}")
    selected.sort(key=lambda r:r["date"])
    # 重点日在预测前固定，覆盖2021/2022/2023和D、多事件、近界/跨层、低事件。
    focus=[]
    def focus_add(pool,reason):
        q=[r for r in pool if r in selected and r["C+D"]>0 and r not in focus]
        if q:q.sort(key=lambda r:(-r["D"],-r["C+D"],float(r["nearest_layer_boundary_m"]) if r["nearest_layer_boundary_m"]!="NA" else 1e9));q[0]["focus_reason"]=(q[0].get("focus_reason","")+";"+reason).strip(";");focus.append(q[0])
    focus_add([r for r in selected if r["year"]==2021 and r["D"]>0],"2021+D")
    focus_add([r for r in selected if r["year"]==2022],"2022代表")
    focus_add([r for r in selected if r["year"]==2023 and r["C+D"]>=3],"2023多事件")
    focus_add([r for r in selected if r["nearest_layer_boundary_m"]!="NA" and float(r["nearest_layer_boundary_m"])<=5 or r["cd_cross_layer"]],"近层界/跨层")
    focus_add([r for r in selected if r["year"]==2023],"2023低事件")
    for r in selected:
        if len(focus)>=4:break
        if r["C+D"]>0 and r not in focus:r["focus_reason"]="非零C+D补足";focus.append(r)
    focus=focus[:4]
    for r in selected:r["focus"]="yes" if r in focus else "no";r["focus_reason"]=r.get("focus_reason","NA")
    return selected,focus

def freeze_dates(data,layers):
    p=OUT/"case_dates.csv"
    if p.exists():
        with p.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
        ids=[int(r["index"]) for r in rows];focus=[int(r["index"]) for r in rows if r["focus"]=="yes"]
        if len(ids)!=16 or len(focus)!=4:raise RuntimeError("既有日期表不完整")
        return rows,ids,focus
    rows,focus=choose_dates(candidate_rows(data,layers));write_csv(p,rows);return rows,[r["index"] for r in rows],[r["index"] for r in focus]

def projections(field,data):
    # field是C+D次数质量[z,y,x]；图上换算为各投影平面次/m²。
    xy=field.sum(0)/25.;xz=field.sum(1)/(5*np.diff(data.z_edges)[:,None]);yz=field.sum(2)/(5*np.diff(data.z_edges)[:,None])
    return xy,xz,yz,field.sum((1,2))

def save_cache(path,key,items):
    arrays={};meta=[]
    for j,(i,mu,field) in enumerate(items):
        xy,xz,yz,z=projections(field,key["data"]);names={}
        for k,a in (("xy",xy),("xz",xz),("yz",yz),("z",z)):names[k]=f"{k}_{j}";arrays[names[k]]=a.astype(np.float32)
        meta.append({"index":int(i),"date":str(key["data"].days[i]),"mu_cd":float(mu),**names})
    clean={k:v for k,v in key.items() if k!="data"};arrays["metadata_json"]=np.asarray(json.dumps({"key":clean,"items":meta},ensure_ascii=False));tmp=Path(str(path)+".tmp.npz");np.savez_compressed(tmp,**arrays);tmp.replace(path)

def load_cache(path,key):
    if not path.exists():return None
    with np.load(path,allow_pickle=False) as z:
        m=json.loads(str(z["metadata_json"]));clean={k:v for k,v in key.items() if k!="data"}
        if m["key"]!=clean:return None
        return {int(r["index"]):{"mu":r["mu_cd"],**{k:z[r[k]].copy() for k in ("xy","xz","yz","z")}} for r in m["items"]}

def hash_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def compute_neural(data,state,ids,focus_ids):
    xz,yz,ze,w,agg,records,volume,dev=state;out={};actual=0
    for mode,sigma in NN:
        name=b.input_name(mode,sigma);use=ids if sigma==80 else focus_ids;cp=(ROOT/"results/rect5m_xyz_main/direct_xyz_seed42.pt") if sigma==80 else (ROOT/f"results/input_bandwidth_selection_v1/{name}_seed42.pt")
        key={"kind":"neural","candidate":name,"seed":42,"ids":list(map(int,use)),"checkpoint_sha256":hash_file(cp),"source_sha256":data.metadata["source_sha256"],"grid_shape":[75,107,304],"projection_unit":"count_per_m2","z_reference":"absolute_pending" ,"data":data};path=CACHE/f"neural_{name}.npz";cached=load_cache(path,key)
        if cached is not None:print("cache_reused",name,len(use),flush=True);out[name]=cached;continue
        cache=b.BandwidthCache(data,xz,yz,w,dev,mode,sigma);model=make_model(data,ze,agg,dev)
        if sigma==80:old_load(cp,model,old_protocol(data,"direct_xyz",42),dev)
        else:b.load_checkpoint(cp,model,b.selection_protocol(data,mode,sigma,42),dev)
        items=[];t=time.perf_counter()
        for i,mu,p in b.predict_model(model,cache,data,ids=use):field=mu[2]*p[2]+mu[3]*p[3];items.append((i,mu[2]+mu[3],field));actual+=1
        save_cache(path,key,items);out[name]=load_cache(path,key);print("candidate_done",name,len(use),"forwards",len(items),"seconds",time.perf_counter()-t,flush=True);del model,cache;torch.cuda.empty_cache();gc.collect()
    return out,actual

def compute_kde(data,records,volume,ids,focus_ids):
    constants=b.kde_constants(data,records,volume);out={};actual=0
    for h in KDES:
        name=f"kde_{h}m";use=ids if h==80 else focus_ids;key={"kind":"kde","candidate":name,"sigma_xy_m":h,"sigma_z_m":10,"ids":list(map(int,use)),"source_sha256":data.metadata["source_sha256"],"grid_shape":[75,107,304],"projection_unit":"count_per_m2","data":data};path=CACHE/f"{name}.npz";cached=load_cache(path,key)
        if cached is not None:print("cache_reused",name,len(use),flush=True);out[name]=cached;continue
        items=[];t=time.perf_counter()
        for i,mu,p in b.kde_predictions(data,records,volume,h,10,constants,ids=use):field=mu[2]*p[2]+mu[3]*p[3];items.append((i,mu[2]+mu[3],field));actual+=1
        save_cache(path,key,items);out[name]=load_cache(path,key);print("candidate_done",name,len(use),"fields",len(items),"seconds",time.perf_counter()-t,flush=True)
    return out,actual

def gaussian_mass(edges,centers,sigma):
    lo=(np.asarray(edges[:-1])[None]-np.asarray(centers)[:,None])/sigma;hi=(np.asarray(edges[1:])[None]-np.asarray(centers)[:,None])/sigma;p=np.where(lo>=0,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo));return p/p.sum(1,keepdims=True)

def reconstructions(data,focus_ids):
    out={}
    for i in focus_ids:
        ev=[e for e in data.events[i] if e[0] in (2,3)];d={};raw=np.zeros((75,107,304))
        for e in ev:raw[e[1],e[2],e[3]]+=e[4]
        d["raw"]={k:v for k,v in zip(("xy","xz","yz","z"),projections(raw,data))}
        xyz=np.array([[e[6],e[7],e[8]] for e in ev]);weights=np.array([e[4] for e in ev])
        for h in (5,10,20,40,80):
            px=gaussian_mass(data.x_edges,xyz[:,0],h);py=gaussian_mass(data.y_edges,xyz[:,1],h);pz=gaussian_mass(data.z_edges,xyz[:,2],10);field=np.einsum("i,iz,iy,ix->zyx",weights,pz,py,px,optimize=True);d[f"g{h}"]={k:v for k,v in zip(("xy","xz","yz","z"),projections(field,data))}
        out[i]=d
    return out

def lognorm(arrays):
    mx=max(float(a.max()) for a in arrays);pos=[a[a>0] for a in arrays if np.any(a>0)];return LogNorm(max(min(float(x.min()) for x in pos),mx*1e-5),mx) if mx>0 else None

def geology(ax,layers,axis,xlim):
    if axis=="XY":return
    for j,r in enumerate(layers):
        ax.axhspan(r["bottom_z_m"],r["top_z_m"],xmin=0,xmax=.035,color=COLORS[j],alpha=.75,zorder=6);ax.axhline(r["top_z_m"],color="#777",lw=.35,zorder=5)
        ax.text(xlim[0]+.012*(xlim[1]-xlim[0]),(r["top_z_m"]+r["bottom_z_m"])/2,f"L{r['layer']:02d}",fontsize=5.7,va="center",ha="left",zorder=7)

def event_points(ax,events,axis,all_levels=False):
    for e in events:
        if not all_levels and e[0]<2:continue
        if axis=="XY":u,v=e[6],e[7]
        elif axis=="XZ":u,v=e[6],e[8]
        else:u,v=e[7],e[8]
        if e[0]<2:ax.scatter(u,v,s=8,c="#999",alpha=.5,zorder=8)
        else:ax.scatter(u,v,s=30,marker="o" if e[0]==2 else "^",facecolors="none",edgecolors="#1565c0" if e[0]==2 else "#d32f2f",lw=1,zorder=9)

def heat(ax,a,axis,data,norm,title,events,layers,window=None):
    edges={"XY":(data.x_edges,data.y_edges),"XZ":(data.x_edges,data.z_edges),"YZ":(data.y_edges,data.z_edges)}[axis];cm=plt.get_cmap("YlOrRd").copy();cm.set_bad("white");cm.set_under("#fff8dc");im=ax.pcolormesh(*edges,np.ma.masked_equal(a,0),norm=norm,cmap=cm,shading="flat",rasterized=True)
    if window:ax.set_xlim(window[0],window[1]);ax.set_ylim(window[2],window[3])
    ax.set_aspect("equal",adjustable="box");ax.set_xlabel(f"{axis[0]} / m");ax.set_ylabel(f"{axis[1]} / m");ax.set_title(title,fontsize=8);event_points(ax,events,axis);geology(ax,layers,axis,ax.get_xlim());return im

def local_windows(events,data):
    cd=[e for e in events if e[0] in (2,3)];vals={"X":[e[6] for e in cd],"Y":[e[7] for e in cd],"Z":[e[8] for e in cd]}
    def w(v,pad,lo,hi):return max(lo,math.floor((min(v)-pad)/5)*5),min(hi,math.ceil((max(v)+pad)/5)*5)
    x=w(vals["X"],150,data.x_edges[0],data.x_edges[-1]);y=w(vals["Y"],150,data.y_edges[0],data.y_edges[-1]);z=w(vals["Z"],40,data.z_edges[0],data.z_edges[-1]);return {"XY":(*x,*y),"XZ":(*x,*z),"YZ":(*y,*z)}

def overview_plot(row,data,layers,nn,kde):
    i=int(row["index"]);ev=data.events[i];fig,axs=plt.subplots(3,3,figsize=(15.8,12),layout="constrained");fields=[nn["gaussian_80m"][i],kde["kde_80m"][i]]
    for c,axis in enumerate(("XY","XZ","YZ")):
        ax=axs[0,c];event_points(ax,ev,axis,True);ax.set_xlim((data.x_edges[0],data.x_edges[-1]) if axis!="YZ" else (data.y_edges[0],data.y_edges[-1]));ax.set_ylim((data.y_edges[0],data.y_edges[-1]) if axis=="XY" else (data.z_edges[0],data.z_edges[-1]));ax.set_aspect("equal");ax.set_title(f"原始坐标散点 {axis}");geology(ax,layers,axis,ax.get_xlim())
        norm=lognorm([f[axis.lower()] for f in fields]);heat(axs[1,c],fields[0][axis.lower()],axis,data,norm,"神经80m C+D",ev,layers);im=heat(axs[2,c],fields[1][axis.lower()],axis,data,norm,"KDE XY80/Z10 C+D",ev,layers);fig.colorbar(im,ax=axs[1:,c],label="C+D期望次数 / m²（LogNorm）",format=LogFormatterSciNotation())
    fig.suptitle(f"{row['date']}｜{row['split']}｜{row['production_status']}｜全能级={row['total']}，C+D={row['C+D']}\n垂向层线：170号钻孔水平层序参考（Z绝对基准pending）");p=OUT/"overview"/f"{row['date']}.png";p.parent.mkdir(parents=True,exist_ok=True);fig.savefig(p,dpi=180);plt.close(fig);return p

def six_plot(path,date,axis,data,layers,events,fields,titles,window,norm,subtitle):
    fig,axs=plt.subplots(2,3,figsize=(15.8,9),layout="constrained");ims=[]
    for ax,a,t in zip(axs.flat,fields,titles):ims.append(heat(ax,a,axis,data,norm,t,events,layers,window));
    fig.colorbar(ims[0],ax=axs,label="C+D期望次数 / m²（LogNorm）",format=LogFormatterSciNotation());fig.suptitle(f"{date} {subtitle}｜170号钻孔水平层序参考；XY带宽变化，Z固定10m");path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=190);plt.close(fig)

def layer_counts_plot(path,date,layers,actual,g80,n80,k80):
    names=[f"L{r['layer']:02d}" for r in layers];x=np.arange(15);series={"实际原始点":actual,"同日G80/10":g80,"神经80m":n80,"KDE80m":k80};fig,axs=plt.subplots(2,1,figsize=(13,8),layout="constrained")
    width=.2
    for j,(name,a) in enumerate(series.items()):axs[0].bar(x+(j-1.5)*width,a,width,label=name);s=a.sum();axs[1].plot(x,a/s if s>0 else np.full(15,np.nan),marker="o",ms=3,label=name)
    for ax in axs:ax.set_xticks(x,names,rotation=45);ax.grid(axis="y",alpha=.25);ax.legend(ncol=4)
    axs[0].set_ylabel("次数 / 期望次数");axs[1].set_ylabel("层内比例");fig.suptitle(f"{date} 分层次数｜预测采用5m网格内均匀密度积分近似；170号钻孔水平层序参考");path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=190);plt.close(fig)

def render_all(rows,focus_ids,data,layers,nn,kde,recon):
    files=[];lf=layer_fractions(data.z_edges,layers);layer_rows=[]
    for row in rows:files.append(overview_plot(row,data,layers,nn,kde))
    rowmap={int(r["index"]):r for r in rows}
    for i in focus_ids:
        row=rowmap[i];date=row["date"];ev=data.events[i];wins=local_windows(ev,data);folder=OUT/"focus"/date
        nnkeys=[b.input_name(*x) for x in NN];kkeys=[f"kde_{h}m" for h in KDES]
        for family,keys,source in (("nn",nnkeys,nn),("kde",kkeys,kde)):
            titles=(["RAW输入"]+[f"输入σXY={h}m" for h in (5,10,20,40,80)]) if family=="nn" else [f"KDE σXY={h}m, σZ=10m" for h in KDES]
            for axis in ("XY","XZ","YZ"):
                arr=[source[k][i][axis.lower()] for k in keys];norm=lognorm(arr);p=folder/f"{family}_{axis}.png";six_plot(p,date,axis,data,layers,ev,arr,titles,wins[axis],norm,"输入带宽对照（监督仍为原始计数）" if family=="nn" else "历史KDE带宽对照");files.append(p)
        for axis in ("XZ","YZ"):
            keys=["raw","g5","g10","g20","g40","g80"];arr=[recon[i][k][axis.lower()] for k in keys];norm=lognorm(arr);p=folder/f"reconstruction_{axis}.png";six_plot(p,date,axis,data,layers,ev,arr,["原始体素计数","同日G 5/10","同日G 10/10","同日G 20/10","同日G 40/10","同日G 80/10"],wins[axis],norm,"使用当日已知点的高斯插值示意（不是预测/训练标签）");files.append(p)
        actual=np.zeros(15)
        for e in ev:
            if e[0] in (2,3):actual[assign_layer(e[8],layers)]+=e[4]
        g80=lf@recon[i]["g80"]["z"];n80=lf@nn["gaussian_80m"][i]["z"];k80=lf@kde["kde_80m"][i]["z"]
        p=folder/"layer_counts.png";layer_counts_plot(p,date,layers,actual,g80,n80,k80);files.append(p)
        for j,r in enumerate(layers):layer_rows.append({"date":date,"layer":f"L{r['layer']:02d}","lithology":r["lithology"],"top_z_m":r["top_z_m"],"bottom_z_m":r["bottom_z_m"],"actual":actual[j],"same_day_G80_Z10":g80[j],"neural80":n80[j],"kde80_Z10":k80[j]})
    # 两页索引，直接使用overview缩略图。
    for page,chunk in enumerate((rows[:8],rows[8:]),1):
        fig,axs=plt.subplots(4,2,figsize=(13,16),layout="constrained")
        for ax,r in zip(axs.flat,chunk):im=plt.imread(OUT/"overview"/f"{r['date']}.png");ax.imshow(im);ax.axis("off");ax.set_title(f"{r['date']}｜{r['production_status']}｜总={r['total']} C+D={r['C+D']}",fontsize=8)
        p=OUT/f"00_index_{page}.png";fig.savefig(p,dpi=140);plt.close(fig);files.append(p)
    write_csv(OUT/"layer_counts.csv",layer_rows);return files

def main():
    started=time.perf_counter();font_name=font();OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True);data=build_data();layers=load_layers();rows,ids,focus_ids=freeze_dates(data,layers)
    atomic_json(OUT/"task_protocol.json",{"task_id":"bandwidth_geology_case_atlas_v1","random_seed":SEED,"ids":ids,"focus_ids":focus_ids,"year_quotas":QUOTAS,"training_runs":0,"optimizer_steps":0,"selection_unchanged":True,"geology":"170号钻孔L06-L20水平延伸参考；Z绝对基准pending"});print("dates_frozen",len(ids),"focus",focus_ids,flush=True)
    xz,yz,ze,th,w,cuts,agg,_=build_projections(data);records=build_sparse_xyz(data,ze);volume=np.diff(ze)[:,None,None]*data.areas[None];dev=torch.device("cuda" if torch.cuda.is_available() else "cpu");state=(xz,yz,ze,w,agg,records,volume,dev)
    nn,nforward=compute_neural(data,state,ids,focus_ids);kde,nkde=compute_kde(data,records,volume,ids,focus_ids);recon=reconstructions(data,focus_ids);files=render_all(rows,focus_ids,data,layers,nn,kde,recon)
    manifest={"status":"completed_and_stopped","task_id":"bandwidth_geology_case_atlas_v1","elapsed_seconds":time.perf_counter()-started,"font":font_name,"dates":[r["date"] for r in rows],"focus_dates":[next(r["date"] for r in rows if int(r["index"])==i) for i in focus_ids],"actual_neural_forward_calls":nforward,"actual_kde_field_generations":nkde,"training_runs":0,"optimizer_steps":0,"figures":len(files),"files":[str(p.relative_to(OUT)) for p in files],"selection_unchanged":True};atomic_json(OUT/"case_manifest.json",manifest)
    lines=["# 跨年份岩层叠加案例图集","","仅对预先固定的16个日期复用已有权重与历史KDE；不训练、不重选带宽。岩层为170号钻孔L06—L20水平延伸参考，不是已验证三维地质；Z绝对基准仍pending。训练期图片是样本回看，2023—2024仅为选中日期后期历史展示。","","## 日期"]+[f"- {r['date']}｜{r['split']}｜{r['production_status']}｜总={r['total']}，C+D={r['C+D']}｜{r['selection_reason']}" for r in rows]+["","## 重点日期"]+[f"- {next(r['date'] for r in rows if int(r['index'])==i)}" for i in focus_ids]+["","同日G图使用当天已知点，只展示插值扩散，不是预测或训练标签。预测分层量采用5m网格内均匀密度积分近似；XY带宽变化不等于找到岩层最优参数。"]
    (OUT/"README_中文.md").write_text("\n".join(lines)+"\n",encoding="utf8");print("completed_and_stopped",OUT,"figures",len(files),"forward",nforward,"kde",nkde,flush=True)

if __name__=="__main__":main()