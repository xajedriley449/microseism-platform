"""new3完整矩形域正式主线：KDE、二维多投影编码、三维体素编码。"""
import os,subprocess,sys
def lock_gpu():
    text=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,memory.total","--format=csv,noheader,nounits"],text=True,encoding="utf8")
    rows=[[x.strip() for x in line.split(",")] for line in text.splitlines()];hit=[r for r in rows if "RTX 4080 SUPER" in r[0]]
    if len(hit)!=1:raise RuntimeError(f"必须唯一找到RTX 4080 SUPER: {rows}")
    os.environ["CUDA_VISIBLE_DEVICES"]=hit[0][1];return {"name":hit[0][0],"uuid":hit[0][1],"memory_total_MiB":float(hit[0][2])}
GPU=lock_gpu()

import argparse,csv,hashlib,json,time,threading
from pathlib import Path
import numpy as np,torch
from fouryear_data import build_data,count_history_features,prior_recent_rate
from run_fouryear_threeview import build_projections,write
from run_fouryear_kde_threeview import TrueProjectionCache,sha256
import run_fouryear_xyz_projection as xp
import run_fouryear_encoder3d_comparison as e
import formal_reporting as fr
from checkpoint_io import protocol,save,load

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/rect5m_xyz_main";SEEDS=(42,43,44)
DIRECT="direct_xyz";ENC="encoder3d_xyz";KDE="gaussian_kde_3d";CASE_DATE="2023-06-09"

def code_hash(*paths):
    h=hashlib.sha256()
    for p in paths:h.update((ROOT/p).read_bytes())
    return h.hexdigest()

def setup():
    dev=e.ensure_training_gpu()
    if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("正式运行禁止CPU或非目标GPU退化")
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=GPU["uuid"]:raise RuntimeError("CUDA_VISIBLE_DEVICES与锁定UUID不一致")
    data=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);rec=xp.build_sparse_xyz(data,ze);rows=xp.verify_sparse(data,rec,xz,yz,ze);cache=TrueProjectionCache(data,xz,yz,w,dev);batcher=e.SparseXYZBatcher(data,rec,ze,cache,dev);vol=np.diff(ze)[:,None,None]*data.areas[None]
    return data,xz,yz,ze,w,agg,rec,rows,dev,cache,batcher,vol

def protected_hashes():return json.loads((OUT/"pre_resume_protected_sha256.json").read_text(encoding="utf8"))
def verify_protected(base):
    bad=[]
    for name,h in base.items():
        p=Path(name)
        if not p.is_absolute():p=ROOT/p
        if not p.exists() or sha256(p)!=h:bad.append(name)
    if bad:raise RuntimeError(f"既有四权重/审计/预览保护失败: {bad[:5]}")

def verify():
    OUT.mkdir(parents=True,exist_ok=True);base=protected_hashes();verify_protected(base);data,xz,yz,ze,w,agg,rec,rows,dev,cache,batcher,vol=setup();checks={"selected_events":len(rows),"source_rows_unique":len(set(rows)),"gap_events":sum(q[4] for d in rec for q in d if 53<=q[2]<55),"status":{str(k):int((data.status==k).sum()) for k in ("正常生产","停产/未生产","未知")},"last_z_thickness_m":float(np.diff(ze)[-1])}
    assert checks["selected_events"]==13332 and {"211","1660"}<=set(rows) and checks["gap_events"]>0 and checks["status"]["正常生产"]>0
    c=np.zeros((12,4,1,1),np.int16);c[:,0,0,0]=np.arange(12);h=count_history_features(c);np.testing.assert_allclose(h[8,[0,4,8]],[7,6,4]);b,m=prior_recent_rate(c,np.arange(6));np.testing.assert_allclose(b[8,0],(6+7+5+2.5)/4)
    ids=[int(data.splits["train"][20])]
    for name in (DIRECT,ENC):
        model=xp.make_model(data,ze,agg,dev) if name==DIRECT else e.make_encoder3d(data,ze,agg,dev,42);model.train()
        if name==DIRECT:
            x,a,z,y,hh,r=xp.sequences(cache,ids)
            with torch.cuda.amp.autocast(True):mu,lxy,lrz=model(x,a,z,hh,r);parts=xp.loss_components(mu,lxy,lrz,y,xp.batch_events(rec,ids,dev));loss=(parts["count"]+parts["xyz"]).sum()
        else:
            x,y,hh,r=batcher.build(ids)
            with torch.cuda.amp.autocast(True):mu,lxy,lrz=model(x,hh,r);a,p=e.direct_loss(mu,lxy,lrz,y,xp.batch_events(rec,ids,dev));loss=(a+p).sum()
        loss.backward();assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None);_,prob=xp.dense_prob(mu,lxy,lrz);torch.testing.assert_close(prob.sum((2,3,4)),torch.ones_like(mu,dtype=torch.float64));spec=protocol(data,name,42);tmp=OUT/f"verify_{name}.pt";save(tmp,model,{"temporary":True},spec);clone=xp.make_model(data,ze,agg,dev) if name==DIRECT else e.make_encoder3d(data,ze,agg,dev,99);load(tmp,clone,spec,dev);tmp.unlink();del model,clone
    bad=protocol(data,DIRECT,42);bad["domain_id"]="legacy";tmp=OUT/"verify_bad.pt";save(tmp,xp.make_model(data,ze,agg,dev),{},protocol(data,DIRECT,42))
    try:load(tmp,xp.make_model(data,ze,agg,dev),bad,dev);raise AssertionError("假旧检查点未拒绝")
    except RuntimeError:pass
    tmp.unlink();verify_protected(base);checks.update({"gpu":GPU,"torch":torch.__version__,"cuda":torch.version.cuda,"device":torch.cuda.get_device_name(0),"forward_backward":True,"checkpoint_rejection":True,"projection_conservation":True,"protected_files":len(base)});(OUT/"verification.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf8");return checks

def load_runs(data,ze,agg,dev):
    runs={}
    for name in (DIRECT,ENC):
      for seed in SEEDS:
        cp=OUT/f"{name}_seed{seed}.pt";m=xp.make_model(data,ze,agg,dev) if name==DIRECT else e.make_encoder3d(data,ze,agg,dev,seed);q=load(cp,m,protocol(data,name,seed),dev);runs[f"{name}_seed{seed}"]={k:v for k,v in q.items() if k not in ("state_dict","protocol")};del m
    return runs

def train_missing():
    base=protected_hashes();verify_protected(base);state=setup();data,xz,yz,ze,w,agg,rec,rows,dev,cache,batcher,vol=state;runs={}
    for name in (DIRECT,ENC):
      for seed in SEEDS:
        cp=OUT/f"{name}_seed{seed}.pt";spec=protocol(data,name,seed)
        if cp.exists():
            m=xp.make_model(data,ze,agg,dev) if name==DIRECT else e.make_encoder3d(data,ze,agg,dev,seed);q=load(cp,m,spec,dev);print("checkpoint_valid_read_only",name,seed,flush=True)
        elif name==ENC and seed in (43,44):
            print("training_start",name,seed,flush=True);m,h,ep,sec,alloc,res=e.train_one(data,batcher,rec,ze,agg,seed,50,8,32,4,4,.001);q={"model":name,"seed":seed,"selected_epoch":ep,"elapsed_seconds":sec,"peak_allocated_MiB":alloc,"peak_reserved_MiB":res,"history":h,"parameter_count":sum(p.numel() for p in m.parameters())};save(cp,m,q,spec);print("training_complete",name,seed,"selected_epoch",ep,"seconds",sec,flush=True)
        else:raise RuntimeError(f"缺少不在授权补训范围内的checkpoint: {cp}")
        runs[f"{name}_seed{seed}"]={k:v for k,v in q.items() if k not in ("state_dict","protocol")};del m;torch.cuda.empty_cache()
    verify_protected(base);assert len(list(OUT.glob("direct_xyz_seed*.pt")))==3 and len(list(OUT.glob("encoder3d_xyz_seed*.pt")))==3
    return (*state,load_runs(data,ze,agg,dev))

def cache_key(cp,spec,split):return {"checkpoint_sha256":sha256(cp),"protocol_sha256":spec["protocol_sha256"],"split":split,"evaluation_code_sha256":code_hash("src/run_fouryear_xyz_projection.py","src/run_rect5m_xyz_main.py")}
def evaluate_cached(data,rec,vol,name,seed,split,predict,cp,spec):
    d=OUT/"evaluation_cache";d.mkdir(exist_ok=True);path=d/f"{name}_seed{seed}_{split}.json";key=cache_key(cp,spec,split)
    if path.exists():
        q=json.loads(path.read_text(encoding="utf8"))
        if q.get("key")==key:print("evaluation_cache_valid",name,seed,split,flush=True);return q["metrics"],q["daily"],q["production"],q["d_events"]
    t=time.perf_counter();a,b,c,drows=xp.evaluate_stream(data,rec,vol,split,name,seed,predict);path.write_text(json.dumps({"key":key,"elapsed_seconds":time.perf_counter()-t,"metrics":a,"daily":b,"production":c,"d_events":drows},ensure_ascii=False),encoding="utf8");return a,b,c,drows

class GpuSampler:
    def __init__(self,uuid):self.uuid=uuid;self.stop=threading.Event();self.rows=[]
    def start(self):
        def loop():
            while not self.stop.wait(.2):
                try:s=subprocess.check_output(["nvidia-smi","-i",self.uuid,"--query-gpu=utilization.gpu,memory.used,power.draw","--format=csv,noheader,nounits"],text=True,encoding="utf8").strip().splitlines()[0];self.rows.append(tuple(map(float,[x.strip() for x in s.split(",")])))
                except Exception:pass
        self.thread=threading.Thread(target=loop,daemon=True);self.thread.start()
    def finish(self):
        self.stop.set();self.thread.join();a=np.asarray(self.rows,float) if self.rows else None
        return {"gpu_sample_count":len(self.rows),"gpu_utilization_mean_pct":float(a[:,0].mean()) if a is not None else "NA","gpu_utilization_max_pct":float(a[:,0].max()) if a is not None else "NA","gpu_memory_mean_MiB":float(a[:,1].mean()) if a is not None else "NA","gpu_memory_max_MiB":float(a[:,1].max()) if a is not None else "NA","gpu_power_mean_W":float(a[:,2].mean()) if a is not None else "NA","gpu_power_max_W":float(a[:,2].max()) if a is not None else "NA"}

def benchmark(data,cache,batcher,rec,ze,agg,vol,dev):
    ids=[int(i) for i in data.splits["validation"] if rec[int(i)]];rows=[]
    for name in (DIRECT,ENC):
        m=xp.make_model(data,ze,agg,dev) if name==DIRECT else e.make_encoder3d(data,ze,agg,dev,42);load(OUT/f"{name}_seed42.pt",m,protocol(data,name,42),dev);m.eval()
        for bs in (1,4):
            use=ids[:bs];parts={k:[] for k in ("input_construction_ms","forward_gpu_ms","output_transfer_ms","metric_cpu_ms","end_to_end_ms")}
            def build():return xp.sequences(cache,use) if name==DIRECT else batcher.build(use)
            def forward(inp):
                with torch.inference_mode(),torch.cuda.amp.autocast(True):
                    if name==DIRECT:x,a,z,y,h,r=inp;mu,lxy,lrz=m(x,a,z,h,r)
                    else:x,y,h,r=inp;mu,lxy,lrz=m(x,h,r)
                    return xp.dense_prob(mu,lxy,lrz)
            for _ in range(3):forward(build());torch.cuda.synchronize()
            sampler=GpuSampler(GPU["uuid"]);sampler.start();torch.cuda.reset_peak_memory_stats()
            for _ in range(5):
                t0=time.perf_counter();inp=build();torch.cuda.synchronize();t1=time.perf_counter();mu,p=forward(inp);torch.cuda.synchronize();t2=time.perf_counter();mn,pn=mu.cpu().numpy(),p.cpu().numpy();t3=time.perf_counter();e.metric_kernel(data,vol,mn,pn);t4=time.perf_counter()
                for k,v in zip(parts,(t1-t0,t2-t1,t3-t2,t4-t3,t4-t0)):parts[k].append(v*1000)
            util=sampler.finish();rows.append({"model":name,"batch":bs,"warmup_repetitions":3,"repetitions":5,"eval":True,"inference_mode":True,"amp":True,"dense_probability_in_forward":True,**{k:float(np.median(v)) for k,v in parts.items()},"samples_per_second_end_to_end":1000*bs/float(np.median(parts["end_to_end_ms"])),"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,"peak_reserved_MiB":torch.cuda.max_memory_reserved()/2**20,**util})
        del m;torch.cuda.empty_cache()
    return rows

def engineering_features():
    q=json.loads((ROOT/"data/reference/engineering_polygons.geojson").read_text(encoding="utf8"));return [f for f in q["features"] if f.get("properties",{}).get("id") in {"6306_reference","6305_mined_reference"}]

def case_store(data,rec,ze,agg,cache,batcher,dev,mean,vol,selected):
    i=int(np.where(data.days==CASE_DATE)[0][0]);store={CASE_DATE:{"index":i,"actual":int(data.counts[i,2:].sum())}}
    for name in (DIRECT,ENC):
        m=xp.make_model(data,ze,agg,dev) if name==DIRECT else e.make_encoder3d(data,ze,agg,dev,42);load(OUT/f"{name}_seed42.pt",m,protocol(data,name,42),dev);pred=xp.neural_predictor(m,cache,rec,dev) if name==DIRECT else e.encoder_predictor(m,batcher,1);mu,p=pred(i);lam=mu[:,None,None,None]*p;cd=lam[2]+lam[3];store[CASE_DATE][name]={"XY":cd.sum(0),"XZ":cd.sum(1),"YZ":cd.sum(2),"mu":float(mu[2]+mu[3])};del m,pred;torch.cuda.empty_cache()
    mu=cache.base[i].float().cpu().numpy().astype(float);p=xp.kde_probability(data,rec,i,mean,vol,selected);cd=mu[2]*p[2]+mu[3]*p[3];store[CASE_DATE][KDE]={"XY":cd.sum(0),"XZ":cd.sum(1),"YZ":cd.sum(2),"mu":float(mu[2]+mu[3])};return store

def write_figure_sources(data,store,selected):
    d=OUT/"paper_figures";rows=[]
    for date,q in store.items():
      for m in fr.METHODS:
       for proj in ("XY","XZ","YZ"):
        a=q[m][proj]
        for ii,jj in np.ndindex(a.shape):rows.append({"date":date,"level_group":"C+D","method":m,"seed":"baseline" if m==KDE else 42,"projection":proj,"row_index":ii,"column_index":jj,"expected_count_per_projection_cell":float(a[ii,jj])})
    fr.write_csv(d/"case_projection_cells.csv",rows);manifest=[]
    for p in sorted(d.glob("*.png")):manifest.append({"file":p.name,"source":"formal metrics or case_projection_cells.csv","data_sha256":data.metadata["source_sha256"],"date":CASE_DATE if p.name.startswith("case_") else "evaluation","seed":"42 for neural case; three-seed mean/range for aggregate figures","kde_z_bandwidth_m":selected,"quantity":"expected count / coverage / NLL / measured cost as labelled","color_scale":"Blues linear for nonnegative fields; categorical/line elsewhere","truncated":False,"suggested_placement":"main text"})
    fr.write_csv(d/"figure_manifest.csv",manifest);(d/"captions_中文.md").write_text("# 正式图图注\n\n案例图为目标日2023-06-09的C+D次日期望次数投影；神经方法固定seed42，KDE使用验证选择带宽。同一投影三方法共用色标，事件点为原始坐标。汇总图神经阴影为三种子范围，不是95%置信区间。Z为目录坐标，绝对基准待核实。\n",encoding="utf8")

def evaluate_all(state):
    OUT.mkdir(parents=True,exist_ok=True);base=protected_hashes();verify_protected(base)
    if len(state)==12:
        data,xz,yz,ze,w,agg,rec,rows,dev,cache,batcher,vol=state;runs=load_runs(data,ze,agg,dev)
    else:data,xz,yz,ze,w,agg,rec,rows,dev,cache,batcher,vol,runs=state
    mean=xp.kde_train_mean(data,rec,(4,len(ze)-1,len(data.y_edges)-1,len(data.x_edges)-1));selected,krows=xp.select_kde_band(data,rec,mean,vol);write(OUT/"kde_z_bandwidth_validation.csv",krows);metrics=[];daily=[];prod=[];drows=[]
    for name in (DIRECT,ENC):
      for seed in SEEDS:
        cp=OUT/f"{name}_seed{seed}.pt";spec=protocol(data,name,seed);m=xp.make_model(data,ze,agg,dev) if name==DIRECT else e.make_encoder3d(data,ze,agg,dev,seed);load(cp,m,spec,dev);pred=xp.neural_predictor(m,cache,rec,dev) if name==DIRECT else e.encoder_predictor(m,batcher,4)
        for sp in ("validation","evaluation"):a,b,c,d=evaluate_cached(data,rec,vol,name,seed,sp,pred,cp,spec);metrics+=a;daily+=b;prod+=c;drows+=d
        del m,pred;torch.cuda.empty_cache()
    base_mu=cache.base.float().cpu().numpy();kpred=lambda i:(base_mu[i].astype(float),xp.kde_probability(data,rec,i,mean,vol,selected));kde_key=hashlib.sha256(json.dumps({"selected":selected,"rows":krows,"source":data.metadata["source_sha256"]},sort_keys=True).encode()).hexdigest()
    for sp in ("validation","evaluation"):
        path=OUT/"evaluation_cache"/f"{KDE}_seedbaseline_{sp}.json";key={"kde":True,"kde_protocol_sha256":kde_key,"split":sp,"evaluation_code_sha256":code_hash("src/run_fouryear_xyz_projection.py","src/run_rect5m_xyz_main.py")}
        q=json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
        if q.get("key")==key:a,b,c,d=q["metrics"],q["daily"],q["production"],q["d_events"]
        else:a,b,c,d=xp.evaluate_stream(data,rec,vol,sp,KDE,"baseline",kpred);path.parent.mkdir(exist_ok=True);path.write_text(json.dumps({"key":key,"metrics":a,"daily":b,"production":c,"d_events":d},ensure_ascii=False),encoding="utf8")
        metrics+=a;daily+=b;prod+=c;drows+=d
    summ=fr.summarize(metrics);pair=fr.paired(metrics);fr.write_csv(OUT/"metrics_by_level.csv",metrics);fr.write_csv(OUT/"daily_predictions.csv",daily);fr.write_csv(OUT/"metrics_by_production.csv",prod);fr.write_csv(OUT/"seed_summary.csv",summ);fr.write_csv(OUT/"paired_differences.csv",pair);fr.write_csv(OUT/"D_events.csv",drows)
    perf=benchmark(data,cache,batcher,rec,ze,agg,vol,dev);fr.write_csv(OUT/"performance_benchmark.csv",perf);cases=case_store(data,rec,ze,agg,cache,batcher,dev,mean,vol,selected);fr.result_plots(OUT,summ,daily,drows,perf);fr.case_plots(OUT,data,ze,cases,engineering_features());write_figure_sources(data,cases,selected)
    dcount=len({str(r["source_row"]) for r in drows});fr.report(OUT,summ,pair,selected,perf,dcount);m1=xp.make_model(data,ze,agg,dev);m2=e.make_encoder3d(data,ze,agg,dev);cfg={"command":f"{sys.executable} src/run_rect5m_xyz_main.py","gpu":GPU,"torch":torch.__version__,"cuda":torch.version.cuda,"source":data.metadata,"selected_kde_z_bandwidth_m":selected,"kde_xy_bandwidth_m":80,"training":runs,"seeds":SEEDS,"max_epochs":50,"patience":8,"effective_batch":32,"microbatch":4,"lr":.001,"evaluation_cache":"bound to protocol/checkpoint/evaluation-code hashes","parameter_count":{"direct_xyz":sum(p.numel() for p in m1.parameters()),"encoder3d_xyz":sum(p.numel() for p in m2.parameters())},"pending_data":"catalog completeness, location accuracy and absolute Z datum unresolved"};(OUT/"run_config_and_history.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf8");del m1,m2;verify_protected(base);fr.recursive_manifest(OUT);return selected

def performance_only():
    state=setup();data,xz,yz,ze,w,agg,rec,rows,dev,cache,batcher,vol=state;load_runs(data,ze,agg,dev);perf=benchmark(data,cache,batcher,rec,ze,agg,vol,dev);fr.write_csv(OUT/"performance_benchmark.csv",perf);return perf

def main():
    p=argparse.ArgumentParser();p.add_argument("--verify-only",action="store_true");p.add_argument("--evaluate-only",action="store_true");p.add_argument("--performance-only",action="store_true");a=p.parse_args();verify()
    if a.verify_only:return
    if a.performance_only:performance_only();return
    evaluate_all(setup() if a.evaluate_only else train_missing())
if __name__=="__main__":main()