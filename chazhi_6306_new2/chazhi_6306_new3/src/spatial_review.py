"""已有四年模型的全时期空间复核；只推理和评价，不训练。"""
import argparse,csv,json,math,sys
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse,parse_qs
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from fouryear_data import build_data,load_embedded,energy_level,LEVELS,SOURCE,Z_MIN,Z_MAX
from fouryear_model import EnergyConvLSTM,EnergyConvLSTMCountHeadV2
from run_fouryear_energy import Baselines,choose_mix,configure_plot_font
from run_fouryear_counthead_v2 import CountHeadDeviceData,infer_old,infer_v2,OLD,OUT as PARENT

OUT=PARENT/"spatial_review"; BUDGETS=(.01,.025,.05,.10,.20); NAMES=("original_convlstm","prior_recent_rate","counthead_v2")

def mask_for(p,area,budget):
    ids=np.flatnonzero(area>0); order=ids[np.argsort(-(p.flat[ids]/area.flat[ids]),kind="stable")]
    take=order[:np.searchsorted(np.cumsum(area.flat[order]),budget*area.sum(),side="left")+1]
    m=np.zeros(area.size,bool);m[take]=1;return m.reshape(area.shape),float(area.flat[take].sum()/area.sum())

def groups(mu,p,y):
    # exp(log-softmax) 的有限精度累计和可能微偏离1；评价前仅作数值归一，不改变排序。
    p=np.asarray(p,dtype=np.float64);p=p/p.sum(axis=(1,2),keepdims=True)
    out=[(float(mu[g]),p[g],y[g]) for g in range(4)]; cm=float(mu[2]+mu[3])
    cp=(mu[2]*p[2]+mu[3]*p[3])/cm if cm>0 else (p[2]+p[3])/2
    cp=cp/cp.sum(dtype=np.float64)
    return out+[(cm,cp,y[2]+y[3])]

def raw_context(data):
    raw=load_embedded(); selected=[f for f in raw["polygons"] if f.get("properties",{}).get("id") in {"6306_reference","6305_mined_reference"}]
    events={d:[] for d in data.days}
    from shapely.geometry import Point,shape
    from shapely.ops import unary_union
    domain=unary_union([shape(f["geometry"]) for f in selected])
    for day,rows in raw["events"].items():
        if day not in events:continue
        for t,x,y,z,row,flag,e in rows:
            if Z_MIN<=z<=Z_MAX and domain.covers(Point(x,y)):
                events[day].append({"x":x,"y":y,"z":z,"energy":e,"level":LEVELS[energy_level(float(e))],"source_row":str(row)})
    return raw,selected,events

def add_prediction(rows,summary,prod,data,split,name,seed,preds):
    for i in data.splits[split]:
        mu,p=preds[int(i)]; y=data.counts[i].astype(float)
        for gi,(rate,space,target) in enumerate(groups(mu,p,y)):
            if not np.isclose((rate * space).sum(dtype=np.float64), rate, rtol=1e-12, atol=1e-12):
                raise AssertionError(f"lambda 守恒失败: {split}/{name}/{seed}/{data.days[i]}/{gi}")
            level=LEVELS[gi] if gi<4 else "C+D"; n=int(target.sum()); pos=float(-(target[target>0]*np.log(np.maximum(space[target>0],1e-300))).sum()) if n else 0.
            hits={};actual={}
            for b in BUDGETS:
                m,a=mask_for(space,data.areas,b);hits[b]=int(target[m].sum());actual[b]=a
            rows.append({"date":data.days[i],"split":split,"model":name,"seed":seed,"level":level,"production_status":data.status[i],"actual_events":n,"predicted_mu":rate,"hit_events_10pct":hits[.1],"daily_coverage_10pct":hits[.1]/n if n else "NA","position_nll":pos if n else "NA","actual_area_fraction_10pct":actual[.1]})
            key=(split,name,str(seed),level); a=summary.setdefault(key,{"actual":0,"event_days":0,"pos":0,**{f"h{b}":0 for b in BUDGETS}})
            a["actual"]+=n;a["event_days"]+=n>0;a["pos"]+=pos
            for b in BUDGETS:a[f"h{b}"]+=hits[b]
            pk=(split,name,str(seed),level,str(data.status[i]));q=prod.setdefault(pk,{"actual":0,"days":0,"event_days":0,"pos":0,"hit":0});q["actual"]+=n;q["days"]+=1;q["event_days"]+=n>0;q["pos"]+=pos;q["hit"]+=hits[.1]

def write(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def plots(daily,summary):
    configure_plot_font(); colors={"正常生产":"#d8f0d2","停产/未生产":"#f4d6d2","未知":"#e3e3e3"}
    for level in (*LEVELS,"C+D"):
        rr=[r for r in daily if r["split"]=="evaluation" and r["level"]==level and (r["seed"]==42 or r["seed"]=="baseline")]
        fig,axes=plt.subplots(2,1,figsize=(15,8),sharex=True,layout="constrained")
        for name in NAMES:
            z=[r for r in rr if r["model"]==name];x=np.asarray([r["date"] for r in z],dtype="datetime64[D]");v=np.array([np.nan if r["daily_coverage_10pct"]=="NA" else r["daily_coverage_10pct"] for r in z]);n=np.array([r["actual_events"] for r in z])
            axes[0].scatter(x,v,s=np.clip(5+2*n,7,60),label=name,alpha=.7)
            hit=np.array([r["hit_events_10pct"] for r in z]);roll=np.full(len(z),np.nan)
            for j in range(len(z)): den=n[max(0,j-6):j+1].sum();roll[j]=hit[max(0,j-6):j+1].sum()/den if den else np.nan
            axes[1].plot(x,roll,lw=1,label=name)
        base=[r for r in rr if r["model"]=="prior_recent_rate"]
        for ax in axes:
            start=0
            for j in range(1,len(base)+1):
                if j==len(base) or base[j]["production_status"]!=base[start]["production_status"]:
                    ax.axvspan(np.datetime64(base[start]["date"]),np.datetime64(base[j-1]["date"])+1,color=colors[base[start]["production_status"]],alpha=.15);start=j
            ax.set_ylim(-.03,1.03);ax.grid(alpha=.15);ax.legend(ncol=3)
        axes[0].set_title(f"{level}：逐日10%有效面积事件覆盖率（点大小表示当天事件数；无事件日留白）");axes[1].set_title("7日滚动：窗口命中事件总数 / 窗口实际事件总数")
        fig.savefig(OUT/f"spatial_daily_{level.replace('+','plus')}.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,5,figsize=(20,4),sharey=True,layout="constrained")
    for ax,level in zip(axes,(*LEVELS,"C+D")):
        for name in NAMES:
            ys=[];lo=[];hi=[]
            for b in BUDGETS:
                vals=[]
                for seed in (("baseline",) if name=="prior_recent_rate" else (42,43,44)):
                    a=summary[("evaluation",name,str(seed),level)];vals.append(a[f"h{b}"]/a["actual"])
                ys.append(np.mean(vals));lo.append(min(vals));hi.append(max(vals))
            ax.plot(BUDGETS,ys,marker="o",label=name);ax.fill_between(BUDGETS,lo,hi,alpha=.15)
        ax.plot(BUDGETS,BUDGETS,"k--",lw=.8,label="均匀随机期望 y=x");ax.set_title(level);ax.grid(alpha=.2);ax.set_xlabel("有效面积预算")
    axes[0].set_ylabel("全期事件覆盖率");axes[-1].legend(fontsize=7);fig.savefig(OUT/"budget_coverage.png",dpi=160);plt.close(fig)

HTML='''<!doctype html><meta charset="utf-8"><title>四年模型全评价期空间复核</title><style>body{font-family:sans-serif;margin:16px}canvas{border:1px solid #aaa;width:32%;height:auto} .row{display:flex;gap:8px}.note{background:#fff4cf;padding:8px}button,select,input{margin:3px}</style><h1>全评价期空间结果浏览（seed42）</h1><p class=note>预测对象为监测目录事件。颜色模式“活跃倍数”中1倍=与有效面积均匀分布相同；“预计次数”为 λ=μp，不是实际次数。填色区域是按概率密度排序选满的10%有效面积，不表示10%发生概率；即使μ很低也会选满。显示颜色采用log1p变换和统一的当日跨模型色标，仅影响显示，不修改评价。</p><input id=d type=date min=2023-01-01 max=2024-01-18 value=2023-01-01><button onclick="step(-1)">前一天</button><button onclick="step(1)">后一天</button><select id=l><option>A</option><option>B</option><option>C</option><option>D</option><option>C+D</option></select><select id=mode><option value=ratio>空间分配：相对均匀活跃倍数</option><option value=lambda>预计次数 λ</option></select><button onclick=load()>显示</button><button onclick=jump(false)>跳到该能级下一有事件日</button><button onclick=jump(true)>跳到下一D事件日</button><div id=info></div><div class=row><canvas></canvas><canvas></canvas><canvas></canvas></div><p><a href="D_events.csv">全部D类事件表</a>｜<a href="README_中文.md">中文报告</a></p><script>
let meta=null,last=null;const names=['原版 ConvLSTM','近期率+训练空间先验','counthead_v2'];function step(n){let x=new Date(d.value+'T00:00:00Z');x.setUTCDate(x.getUTCDate()+n);d.value=x.toISOString().slice(0,10);load()}async function jump(allD){if(!meta)meta=await(await fetch('/api/meta')).json();let a=allD?meta.d_dates:meta.event_dates[l.value],i=a.findIndex(x=>x>d.value);d.value=a[i<0?0:i];load()}function poly(ctx,p,sx,sy,H){ctx.beginPath();p.forEach((q,i)=>(i?ctx.lineTo(...q):ctx.moveTo(...q)));ctx.strokeStyle='#222';ctx.lineWidth=1.5;ctx.stroke()}async function load(){last=await(await fetch('/api/day?date='+d.value+'&level='+encodeURIComponent(l.value))).json();info.textContent=last.note;let vals=last.models.flatMap(m=>m[mode.value]).filter(Number.isFinite),mx=Math.max(...vals,1e-12);document.querySelectorAll('canvas').forEach((c,k)=>{c.width=520;c.height=330;let x=c.getContext('2d'),m=last.models[k],W=c.width,H=c.height,xe=last.x_edges,ye=last.y_edges,sx=W/(xe.at(-1)-xe[0]),sy=(H-45)/(ye.at(-1)-ye[0]);x.clearRect(0,0,W,H);for(let j=0;j<m.cells.length;j++){let z=Math.log1p(m[mode.value][j])/Math.log1p(mx),q=m.cells[j],ix=q%304,iy=Math.floor(q/304);x.fillStyle=`rgb(${Math.round(255*z)},${Math.round(170*(1-z))},${Math.round(255*(1-z))})`;x.fillRect((xe[ix]-xe[0])*sx,H-45-(ye[iy+1]-ye[0])*sy,(xe[ix+1]-xe[ix])*sx+1,(ye[iy+1]-ye[iy])*sy+1);if(m.selected[j]){x.fillStyle='rgba(0,255,255,.28)';x.fillRect((xe[ix]-xe[0])*sx,H-45-(ye[iy+1]-ye[0])*sy,(xe[ix+1]-xe[ix])*sx+1,(ye[iy+1]-ye[iy])*sy+1)}}last.polygons.forEach(f=>{let p=f.coords.map(q=>[(q[0]-xe[0])*sx,H-45-(q[1]-ye[0])*sy]);poly(x,p);let q=p[0];x.fillStyle='#111';x.fillText(f.name,q[0],q[1])});last.events.forEach(e=>{x.beginPath();x.arc((e.x-xe[0])*sx,H-45-(e.y-ye[0])*sy,4,0,7);x.strokeStyle='red';x.lineWidth=2;x.stroke()});x.fillStyle='#000';x.fillText(names[k],5,14);x.fillText(`X ${xe[0]}–${xe.at(-1)} m；Y ${ye[0]}–${ye.at(-1)} m`,5,29);x.fillText(`实际 ${last.actual}；预测μ ${m.mu.toFixed(3)}；命中 ${m.hit}/${last.actual}；${last.actual?('覆盖率 '+(m.hit/last.actual).toFixed(3)):'目录无事件，空间覆盖率不适用'}`,5,H-26);x.fillText('红圈=原始XY；青色填充=10%入选区',5,H-10)})}let u=new URLSearchParams(location.search);if(u.get('date'))d.value=u.get('date');if(u.get('level'))l.value=u.get('level');load();</script>'''

def build():
    OUT.mkdir(parents=True,exist_ok=True);data=build_data();raw,polys,events=raw_context(data);device=torch.device("cuda" if torch.cuda.is_available() else "cpu");cache=CountHeadDeviceData(data,device);mix,_=choose_mix(data);base=Baselines(data,mix);ids=np.r_[data.splits["validation"],data.splits["evaluation"]];daily=[];summary={};prod={}
    bp={int(i):(cache.base[int(i)].cpu().numpy(),base.train_p.copy()) for i in ids}
    for split in ("validation","evaluation"):add_prediction(daily,summary,prod,data,split,"prior_recent_rate","baseline",bp)
    tm=data.counts[data.splits["train"]].sum((0,2,3))/len(data.splits["train"])
    for seed in (42,43,44):
        old=EnergyConvLSTM(4,tm,data.areas).to(device);old.load_state_dict(torch.load(OLD/f"convlstm_seed{seed}.pt",map_location=device)["state_dict"]);op=infer_old(old,cache,ids,32)
        v2=EnergyConvLSTMCountHeadV2(4,data.areas).to(device);v2.load_state_dict(torch.load(PARENT/f"convlstm_counthead_v2_seed{seed}.pt",map_location=device)["state_dict"]);vp=infer_v2(v2,cache,ids,32)
        for split in ("validation","evaluation"):add_prediction(daily,summary,prod,data,split,"original_convlstm",seed,op);add_prediction(daily,summary,prod,data,split,"counthead_v2",seed,vp)
        del old,v2,op,vp
    sr=[]
    for (split,name,seed,level),a in summary.items():
        r={"split":split,"model":name,"seed":seed,"level":level,"actual_events":a["actual"],"event_days":a["event_days"],"position_nll_per_event":a["pos"]/a["actual"] if a["actual"] else "NA"}
        for b in BUDGETS:r[f"hit_events_{100*b:g}pct"]=a[f"h{b}"];r[f"coverage_{100*b:g}pct"]=a[f"h{b}"]/a["actual"] if a["actual"] else "NA"
        sr.append(r)
    pr=[]
    for (split,name,seed,level,status),a in prod.items():pr.append({"split":split,"model":name,"seed":seed,"level":level,"production_status":status,"days":a["days"],"event_days":a["event_days"],"actual_events":a["actual"],"hit_events_10pct":a["hit"],"coverage_10pct":a["hit"]/a["actual"] if a["actual"] else "NA","position_nll_per_event":a["pos"]/a["actual"] if a["actual"] else "NA"})
    write(OUT/"spatial_daily_metrics.csv",daily);write(OUT/"spatial_summary.csv",sr);write(OUT/"spatial_by_production.csv",pr);plots(daily,summary)
    # 全部评价期D事件，seed42精确判定。
    seed42={};old=EnergyConvLSTM(4,tm,data.areas).to(device);old.load_state_dict(torch.load(OLD/'convlstm_seed42.pt',map_location=device)['state_dict']);seed42['original_convlstm']=infer_old(old,cache,data.splits['evaluation'],32);seed42['prior_recent_rate']={i:bp[i] for i in data.splits['evaluation']};v2=EnergyConvLSTMCountHeadV2(4,data.areas).to(device);v2.load_state_dict(torch.load(PARENT/'convlstm_counthead_v2_seed42.pt',map_location=device)['state_dict']);seed42['counthead_v2']=infer_v2(v2,cache,data.splits['evaluation'],32)
    dr=[]
    for i in data.splits["evaluation"]:
        for e in events[data.days[i]]:
            if e["level"]!="D":continue
            ix=np.searchsorted(data.x_edges,e["x"],side="right")-1;iy=np.searchsorted(data.y_edges,e["y"],side="right")-1;r={"date":data.days[i],"energy_J":e["energy"],"X":e["x"],"Y":e["y"],"Z":e["z"],"source_row":e["source_row"],"page_link":f"spatial_review.html?date={data.days[i]}&level=D"}
            for name in NAMES:mu,p=seed42[name][int(i)];r[name+"_mu_D"]=mu[3];r[name+"_hit_10pct"]=bool(mask_for(p[3],data.areas,.1)[0][iy,ix])
            dr.append(r)
    assert len(dr)==10;write(OUT/"D_events.csv",dr)
    (OUT/"spatial_review.html").write_text(HTML,encoding="utf8")
    meta={"source_sha256":data.metadata["source_sha256"],"event_dates":{l:sorted({r['date'] for r in daily if r['split']=='evaluation' and r['model']=='prior_recent_rate' and r['level']==l and r['actual_events']>0}) for l in (*LEVELS,'C+D')},"d_dates":sorted({r['date'] for r in dr})}
    (OUT/"page_meta.json").write_text(json.dumps(meta,ensure_ascii=False),encoding="utf8")
    # 与已有10%指标逐项核对。
    oldrows=list(csv.DictReader((PARENT/"metrics_by_level.csv").open(encoding="utf-8-sig")));lookup={(r['split'],r['model'],r['seed'],r['level']):r for r in sr}
    for r in oldrows:
        if r['model'] not in ('original_convlstm','counthead_v2'):continue
        q=lookup[(r['split'],r['model'],r['seed'],r['level'])];assert abs(float(r['budget_event_coverage'])-float(q['coverage_10pct']))<1e-12
    expected=(len(data.splits['validation'])+len(data.splits['evaluation']))*5*7
    assert len(daily)==expected
    assert all(r['hit_events_10pct']<=r['actual_events'] for r in daily)
    assert all(r['daily_coverage_10pct']=='NA' for r in daily if r['actual_events']==0)
    (OUT/"README_中文.md").write_text(f'''# 全评价期空间复核\n\n> **pending-data**：评价对象是监测目录事件；无记录日不能解释为真实无事件。本轮只加载已有检查点推理，未训练、调参或选模型。\n\n## 交付与口径\n\n- `spatial_daily_metrics.csv`：逐日10%命中；无事件日为NA。\n- `spatial_summary.csv`：验证/后期、1/2.5/5/10/20%预算的全期命中总数/实际总数。\n- `spatial_by_production.csv`：生产状态分组；状态仅用于解释。\n- `D_events.csv`：后期全部10次D事件，包含命中与漏报。\n- 五张逐日图、`budget_coverage.png`、`spatial_review.html`。\n\n全期覆盖率按总命中/总事件计算，不平均逐日比例。边缘格按有效面积排序，跨预算采用整格纳入，因此实际面积可略超目标。C+D先合并lambda再归一为空间概率。原三个固定日期继续保留在上级目录；它们均无C/D事件，不能证明高能事件定位成功。\n\n## 浏览\n\n运行：`python spatial_review.py --serve`，访问 `http://127.0.0.1:8765/spatial_review.html`。页面默认seed42，原始XY红圈、10%区域半透明填色；颜色可切换相对均匀活跃倍数与预计次数lambda。统计使用原始双精度概率，颜色显示变换不改变统计。\n\n## 核对\n\n- 新算10%覆盖率与上级 `metrics_by_level.csv` 神经模型逐项一致（容差1e-12）。\n- 10次D事件全部列出；命中不超过实际，无事件日覆盖率为NA。\n- 页面按请求日/能级从同一检查点重新推理，不缓存挑选日期。\n\n## 结论读取\n\n新版相对原版是改善、持平或下降，应以 `spatial_summary.csv` 的三种子位置NLL和覆盖率范围分能级判断；不同指标可能方向不一致，不概括成全面提升。全部D事件的逐条命中/漏报见 `D_events.csv`。各能级图若外观相似，只能描述共享活跃区现象；本轮未做能级间空间场相似度量化，**不宣称学到了高能事件专属规律**。\n''',encoding='utf8')
    print("built",OUT)

class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        u=urlparse(self.path)
        if u.path=="/api/meta":return self.send_json(json.loads((OUT/'page_meta.json').read_text(encoding='utf8')))
        if u.path=="/api/day":return self.day(parse_qs(u.query))
        return super().do_GET()
    def send_json(self,x):
        b=json.dumps(x,ensure_ascii=False,separators=(',',':')).encode();self.send_response(200);self.send_header('Content-Type','application/json;charset=utf-8');self.send_header('Content-Length',len(b));self.end_headers();self.wfile.write(b)
    def day(self,q):
        day=q['date'][0];level=q['level'][0];i=int(np.where(S_DATA.days==day)[0][0]);g=4 if level=='C+D' else LEVELS.index(level);res=[]
        bp=(S_CACHE.base[i].cpu().numpy(),S_BASE.train_p.copy())
        for name,model in (("original_convlstm",S_OLD),("prior_recent_rate",None),("counthead_v2",S_V2)):
            pred=bp if model is None else (infer_old(model,S_CACHE,[i],1)[i] if name.startswith('original') else infer_v2(model,S_CACHE,[i],1)[i]);mu,p=pred;rate,space,target=groups(mu,p,S_DATA.counts[i])[g];m,_=mask_for(space,S_DATA.areas,.1);ids=np.flatnonzero(S_DATA.areas>0);ratio=space.flat[ids]/(S_DATA.areas.flat[ids]/S_DATA.areas.sum());res.append({"mu":rate,"hit":int(target[m].sum()),"cells":ids.tolist(),"ratio":np.round(ratio,4).tolist(),"lambda":np.round(rate*space.flat[ids],7).tolist(),"selected":m.flat[ids].astype(int).tolist()})
        ev=[e for e in S_EVENTS[day] if e['level']==level or level=='C+D' and e['level'] in ('C','D')];poly=[{"name":f['properties']['id'].replace('_reference',''),"coords":f['geometry']['coordinates'][0]} for f in S_POLYS]
        self.send_json({"date":day,"level":level,"actual":int(S_DATA.counts[i,2:].sum() if g==4 else S_DATA.counts[i,g].sum()),"events":ev,"models":res,"polygons":poly,"x_edges":S_DATA.x_edges.tolist(),"y_edges":S_DATA.y_edges.tolist(),"note":f"{day} {level}；生产状态：{S_DATA.status[i]}；红圈为原始XY；统计事件数以目录数据为准。"})

def serve():
    global S_DATA,S_CACHE,S_BASE,S_OLD,S_V2,S_EVENTS,S_POLYS
    S_DATA=build_data();_,S_POLYS,S_EVENTS=raw_context(S_DATA);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');S_CACHE=CountHeadDeviceData(S_DATA,dev);mix,_=choose_mix(S_DATA);S_BASE=Baselines(S_DATA,mix);tm=S_DATA.counts[S_DATA.splits['train']].sum((0,2,3))/len(S_DATA.splits['train']);S_OLD=EnergyConvLSTM(4,tm,S_DATA.areas).to(dev);S_OLD.load_state_dict(torch.load(OLD/'convlstm_seed42.pt',map_location=dev)['state_dict']);S_V2=EnergyConvLSTMCountHeadV2(4,S_DATA.areas).to(dev);S_V2.load_state_dict(torch.load(PARENT/'convlstm_counthead_v2_seed42.pt',map_location=dev)['state_dict'])
    import os;os.chdir(OUT);print('http://127.0.0.1:8765/spatial_review.html');ThreadingHTTPServer(('127.0.0.1',8765),Handler).serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--build',action='store_true');p.add_argument('--serve',action='store_true');a=p.parse_args();build() if a.build else serve()