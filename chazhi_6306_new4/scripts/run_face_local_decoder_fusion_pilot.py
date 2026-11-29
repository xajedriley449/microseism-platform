"""face_local_decoder_fusion_pilot_v1 独立执行入口。"""
from __future__ import annotations

import argparse, csv, hashlib, json, os, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import face_local_decoder_fusion_pilot as f
import face_roi_evaluation as old
import face_roi_multiscale_evaluation as ev
import input_target_factorial as base
from domain_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import make_model, sequences, dense_prob
from run_fouryear_energy import seed_all
from thesis_plot_style import configure_thesis_style

OUT = ROOT/"results/face_local_decoder_fusion_pilot_v1"
BASE = ROOT/"results/face_neighborhood_supervision_pilot_v1/checkpoints/A.pt"
CASES = ("2022-08-12", "2022-09-04")
METHODS = {"A": 0.0, "Fhalf": 0.5, "F1": 1.0}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic(path, value): old.atomic_json(path, value)
def load_json(path): return json.loads(Path(path).read_text(encoding="utf8"))


def task_lock():
    OUT.mkdir(parents=True, exist_ok=True); p = OUT/"run.lock"
    if p.exists():
        try: os.kill(int(p.read_text()), 0); raise RuntimeError("本任务已有活动进程")
        except ProcessLookupError: p.unlink()
        except ValueError: p.unlink()
    p.write_text(str(os.getpid())); return p


def geometry_table(data, faces):
    out = []
    for i, day in enumerate(data.days):
        face = old.dminus1_face(day, faces)
        windows = {name: (ev.roi_geometry(data, face, rng) if face["valid"] else None)
                   for name, rng in f.RANGES.items()}
        geom = f.geometry_from_roi(face, windows["R80"])
        out.append((geom, windows))
    return out


def make_protocol(data, base_payload, geoms, model):
    valid = [g for g, _ in geoms if g.valid]
    q = {"task":"face_local_decoder_fusion_pilot_v1", "seed":42,
         "source_sha256":data.metadata["source_sha256"], "domain_id":data.metadata["domain_id"],
         "baseline_path":str(BASE.relative_to(ROOT)), "baseline_sha256":sha(BASE),
         "baseline_best_epoch":base_payload["best_epoch"], "baseline_spec":base_payload["spec"],
         "axis_contract":"history [B,T,level,Y,X]/[B,T,level,Z,X]/[B,T,level,Z,Y]; probability [B,level,Z,Y,X]",
         "history":"7 three-day accumulated frames D-9..D-1; target day excluded",
         "local_input":"raw four-level counts, log1p, no Gaussian; aligned to target D-1 face",
         "R80":f.R80, "other_evaluation_windows":f.RANGES, "max_crop_hw":[max(g.height for g in valid), max(g.width for g in valid)],
         "model":{"plane_encoders":"three independent Conv3x3 29->8->8 SiLU, no pooling",
                  "decoder":"32->16->2 SiLU; 24 plane + dx/eta/z + 2 logqA + 3 masks",
                  "parameters":model.parameter_count, "last_layer_zero":True},
         "fusion":{"A":0.0,"Fhalf":0.5,"F1":1.0,"fixed_R_mass":True},
         "loss":"date mean of summed raw C/D R80 event -log qL; zero-event days omitted by constant factor",
         "optimizer":{"name":"AdamW","lr":1e-3,"weight_decay":1e-4,"clip":5,"batch":1,"amp":False},
         "selection":"2022 F1 C+D global joint NLL/day; epoch0 included; patience8; max50",
         "budgets":{"full":ev.FULL_BUDGETS,"roi":ev.ROI_BUDGETS,"fixed_m3":ev.FIXED},
         "cases":CASES,"forbidden":["bandwidth search","extra seed","2023-2024 evaluation","old runner"]}
    q["protocol_sha256"] = f.protocol_hash(q); return q


class LocalCache:
    def __init__(self, data, geoms):
        self.data=data; self.geoms=geoms; self.xy,self.xz,self.yz=f.rolling_raw_projections(data)
        valid=[g for g,_ in geoms if g.valid]; self.h=max(g.height for g in valid);self.w=max(g.width for g in valid)
    def input(self, i, logqa, device):
        geom=self.geoms[int(i)][0]; a=f.crop_pad_history(self.xy,self.xz,self.yz,i,geom,self.h,self.w)
        coords=f.coordinate_channels(self.data,geom,self.h,self.w)
        vals=[torch.from_numpy(x[None]).to(device) for x in a]
        return (*vals,torch.from_numpy(coords[None]).to(device),torch.as_tensor(logqa[None],device=device,dtype=torch.float32))


def baseline_local_logq(data, geoms, model, cache, i):
    geom=geoms[int(i)][0]; x,a,z,_,h,r=sequences(cache,[int(i)])
    with torch.inference_mode(), torch.cuda.amp.autocast(True): mu,lxy,lrz=model(x,a,z,h,r)
    lp=(lxy[0,2:,None].float()+lrz[0,2:].float())[:, :, geom.y0:geom.y1, geom.x0:geom.x1]
    pad=torch.full((2,lp.shape[1],max(g.height for g,_ in geoms if g.valid),max(g.width for g,_ in geoms if g.valid)),-torch.inf,device=lp.device)
    pad[:,:,:geom.height,:geom.width]=lp
    mask=torch.zeros((1,pad.shape[-2],pad.shape[-1]),device=lp.device);mask[:,:geom.height,:geom.width]=1
    return f.conditional_log_mass(pad[None],mask)[0].cpu().numpy().astype(np.float16)


def prepare_event_cache(data, ze, agg, geoms, ids, device):
    cdir=OUT/"cache/event_days";cdir.mkdir(parents=True,exist_ok=True)
    need=[int(i) for i in ids if f.local_events(data,int(i),geoms[int(i)][0])]
    missing=[i for i in need if not (cdir/f"day_{i:04d}.npz").exists()]
    if missing:
        xz,yz,_,_,w,_,_,_=build_projections(data);ic=base.InputCache(data,xz,yz,w,device,"I_80_0")
        bp=torch.load(BASE,map_location=device,weights_only=False);m=make_model(data,ze,agg,device);m.load_state_dict(bp["state_dict"]);m.eval()
        for n,i in enumerate(missing,1):
            q=baseline_local_logq(data,geoms,m,ic,i);tmp=cdir/f"day_{i:04d}.tmp.npz"
            np.savez_compressed(tmp,logqa=q);tmp.replace(cdir/f"day_{i:04d}.npz")
            if n%30==0: print("cache",n,"/",len(missing),flush=True)
        del m,ic;torch.cuda.empty_cache()
    return need


def get_logqa(i): return np.load(OUT/f"cache/event_days/day_{int(i):04d}.npz")["logqa"].astype(np.float32)


def validation_constant(data, ze, agg, geoms, device):
    p=OUT/"cache/baseline_validation.json"
    if p.exists(): return load_json(p)
    xz,yz,_,_,w,_,_,_=build_projections(data);ic=base.InputCache(data,xz,yz,w,device,"I_80_0")
    bp=torch.load(BASE,map_location=device,weights_only=False);m=make_model(data,ze,agg,device);m.load_state_dict(bp["state_dict"]);m.eval();score=0.
    with torch.inference_mode():
        for i in map(int,data.splits["validation"]):
            x,a,z,_,h,r=sequences(ic,[i])
            with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,a,z,h,r)
            for g in (2,3):
                n=sum(e[4] for e in data.events[i] if e[0]==g);u=float(mu[0,g]);score+=u-n*np.log(max(u,1e-30))
                for e in data.events[i]:
                    if e[0]==g:score-=e[4]*float(lxy[0,g,e[2],e[3]]+lrz[0,g,e[1],e[2],e[3]])
    out={"A_CD_global_joint_per_day":score/365.,"sum":score};atomic(p,out);del m,ic;torch.cuda.empty_cache();return out


def sample(local, i, logqa, device):
    return local.input(i,logqa,device)


def score_head(head, data, local, ids, base_score, device):
    head.eval();delta=0.
    with torch.inference_mode():
        for i in ids:
            geom=local.geoms[i][0];qa=get_logqa(i);args=sample(local,i,qa,device);logql,_=head(*args)
            for e in f.local_events(data,i,geom):delta+=e[4]*(-float(logql[0,e[0]-2,e[1],e[2]-geom.y0,e[3]-geom.x0])+float(qa[e[0]-2,e[1],e[2]-geom.y0,e[3]-geom.x0]))
    return base_score+delta/365.


def save_pt(path,value):
    tmp=Path(str(path)+".tmp");torch.save(value,tmp);tmp.replace(path)


def train_once(data, local, train_ids, val_ids, base_score, protocol, device):
    cdir=OUT/"checkpoints";cdir.mkdir(exist_ok=True);last=cdir/"last.pt";done=cdir/"best.pt"
    seed_all(42);head=f.FaceLocalDecoder().to(device);opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4)
    epoch=0;best=base_score;best_epoch=0;best_state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()};best_tr=(float("inf"),0,None);stale=0;hist=[{"epoch":0,"validation_F1_CD_global_joint_per_day":base_score}];updates=0
    if last.exists():
        q=torch.load(last,map_location=device,weights_only=False);assert q["protocol_sha256"]==protocol["protocol_sha256"]
        head.load_state_dict(q["model"]);opt.load_state_dict(q["optimizer"]);epoch=q["epoch"];best=q["best"];best_epoch=q["best_epoch"];best_state=q["best_state"];best_tr=q["best_trained"];stale=q["stale"];hist=q["history"];updates=q["updates"];random.setstate(q["rng_python"]);np.random.set_state(q["rng_numpy"]);torch.set_rng_state(q["rng_cpu"]);torch.cuda.set_rng_state_all(q["rng_cuda"])
    t=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for ep in range(epoch+1,51):
        et=time.perf_counter();head.train();order=np.random.default_rng(42+ep).permutation(train_ids);total=0.
        for i in order:
            geom=local.geoms[int(i)][0];qa=get_logqa(i);args=sample(local,int(i),qa,device);opt.zero_grad(set_to_none=True);logql,_=head(*args);loss=f.local_event_nll(logql,[f.local_events(data,int(i),geom)],[geom]).mean();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5);opt.step();updates+=1;total+=float(loss.detach())
        sc=score_head(head,data,local,val_ids,base_score,device);sec=time.perf_counter()-et;row={"epoch":ep,"train_local_nll_per_nonzero_day":total/len(train_ids),"validation_F1_CD_global_joint_per_day":sc,"epoch_seconds":sec,"updates":updates};hist.append(row)
        if sc<best-1e-7:best=sc;best_epoch=ep;best_state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()};stale=0
        else:stale+=1
        if sc<best_tr[0]:best_tr=(sc,ep,{k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
        payload={"complete_epoch":True,"protocol_sha256":protocol["protocol_sha256"],"epoch":ep,"model":head.state_dict(),"optimizer":opt.state_dict(),"best":best,"best_epoch":best_epoch,"best_state":best_state,"best_trained":best_tr,"stale":stale,"history":hist,"updates":updates,"rng_python":random.getstate(),"rng_numpy":np.random.get_state(),"rng_cpu":torch.get_rng_state(),"rng_cuda":torch.cuda.get_rng_state_all()};save_pt(last,payload)
        print(f"epoch={ep}/50 score={sc:.6f} best={best:.6f}@{best_epoch} sec={sec:.2f} stale={stale}",flush=True)
        if stale>=8:break
    save_pt(cdir/"epoch0.pt",{"state_dict":f.FaceLocalDecoder().state_dict(),"epoch":0,"protocol_sha256":protocol["protocol_sha256"]})
    save_pt(cdir/"best_trained.pt",{"state_dict":best_tr[2],"epoch":best_tr[1],"score":best_tr[0],"protocol_sha256":protocol["protocol_sha256"]})
    out={"complete":True,"state_dict":best_state,"best_epoch":best_epoch,"best_score":best,"last_epoch":hist[-1]["epoch"],"history":hist,"updates":updates,"elapsed_seconds":time.perf_counter()-t,"peak_gpu_MiB":torch.cuda.max_memory_allocated()/2**20,"protocol_sha256":protocol["protocol_sha256"]};save_pt(done,out);old.write_csv(OUT/"train_history.csv",hist);return out


def apply_head(head, local, i, p4, alpha, device):
    geom=local.geoms[i][0]
    if not geom.valid:return p4.copy()
    lp=np.log(np.maximum(p4[2:, :, geom.y0:geom.y1,geom.x0:geom.x1],1e-300));pad=np.full((2,len(local.data.z_edges)-1,local.h,local.w),-np.inf,np.float32);pad[:,:,:geom.height,:geom.width]=lp
    mask=np.zeros((1,local.h,local.w),np.float32);mask[:,:geom.height,:geom.width]=1;qa=f.conditional_log_mass(torch.from_numpy(pad[None]).to(device),torch.from_numpy(mask).to(device))[0].cpu().numpy();args=sample(local,i,qa,device)
    with torch.inference_mode():ql,_=head(*args)
    pa=torch.from_numpy(pad[None]).to(device).exp();fused,_=f.fuse_local(pa,ql,torch.from_numpy(mask).to(device),alpha);out=p4.copy();out[2:,:,geom.y0:geom.y1,geom.x0:geom.x1]=fused[0,:,:,:geom.height,:geom.width].cpu().numpy();return out


def evaluate_all(data,ze,agg,geoms,local,head,device):
    xz,yz,_,_,w,_,_,_=build_projections(data);ic=base.InputCache(data,xz,yz,w,device,"I_80_0");bp=torch.load(BASE,map_location=device,weights_only=False);m=make_model(data,ze,agg,device);m.load_state_dict(bp["state_dict"]);m.eval();volume=old.volume_grid(data);metrics=[];budgets=[];changes=[];case_fields={}
    with torch.inference_mode():
        for n,i in enumerate(map(int,data.splits["validation"]),1):
            x,a,z,_,h,r=sequences(ic,[i]);
            with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,a,z,h,r)
            u,p=dense_prob(mu,lxy,lrz);u=u[0].cpu().numpy();p4=p[0].cpu().numpy();rois={name:{"xy_mask":q["xy_mask"]} for name,q in geoms[i][1].items() if q is not None}
            fields={"A":p4};
            for name,alpha in METHODS.items():
                if name!="A":fields[name]=apply_head(head,local,i,p4,alpha,device)
                for lev,gs in ev.LEVELS.items():
                    rate,prob=ev.combine(u,fields[name],gs);events=[e for e in data.events[i] if e[0] in gs];mm,bb=ev.evaluate(name,42,data.days[i],lev,rate,prob,events,volume,rois,True);metrics+=mm;budgets+=bb
                    if lev=="C+D":
                        for e in events:changes.append({"method":name,"date":str(data.days[i]),"source_row":e[5],"level":"C" if e[0]==2 else "D","p_cell":float(prob[e[1],e[2],e[3]]),"R80_inside":bool(rois.get("R80",{"xy_mask":np.zeros(data.areas.shape,bool)})["xy_mask"][e[2],e[3]])})
                if str(data.days[i]) in CASES:
                    rate,prob=ev.combine(u,fields[name],(2,3));lam=rate*prob;case_fields[(str(data.days[i]),name)]=(lam,geoms[i][0])
            if n%50==0:print("evaluation",n,"/365",flush=True)
    del m,ic;torch.cuda.empty_cache();return metrics,budgets,changes,case_fields


def aggregate(metrics,budgets):
    sm=[]
    for k in dict.fromkeys((r["method"],r["level"],r["window"]) for r in metrics):
        z=[r for r in metrics if (r["method"],r["level"],r["window"])==k];na=sum(float(r["N_all"]) for r in z);ni=sum(float(r.get("N_in",r["N_all"])) for r in z);field="position_nll_sum" if k[2]=="full" else "conditional_nll_sum";vals=[float(r[field]) for r in z if r.get(field,"NA") not in ("NA","inf")];den=na if k[2]=="full" else ni;sm.append({"method":k[0],"level":k[1],"window":k[2],"N_all":na,"N_in":ni,"position_nll_per_event":sum(vals)/den if den else "NA","mean_p_R":float(np.mean([float(r.get("p_R",1)) for r in z])),"mu_sum":sum(float(r.get("mu_all",0)) for r in z),"N_sum":na})
    bs=[]
    for k in dict.fromkeys((r["method"],r["level"],r["scope"],r["window"],r["budget_kind"],float(r["budget"])) for r in budgets):
        z=[r for r in budgets if (r["method"],r["level"],r["scope"],r["window"],r["budget_kind"],float(r["budget"]))==k and r["applicable"]];hit=sum(float(r["expected_hits"]) for r in z);ni=sum(float(r["N_in_denominator"]) for r in z);na=sum(float(r["N_all_denominator"]) for r in z);bs.append({"method":k[0],"level":k[1],"scope":k[2],"window":k[3],"budget_kind":k[4],"budget":k[5],"expected_hits":hit,"N_in":ni,"N_all":na,"conditional_coverage":hit/ni if ni else "NA","coverage_over_all":hit/na if na else "NA"})
    return sm,bs


def save_cases(data,case_fields):
    cdir=OUT/"case_fields";cdir.mkdir(exist_ok=True)
    for day in CASES:
        geom=next(g for (d,m),(a,g) in case_fields.items() if d==day);payload={"x_edges":data.x_edges,"y_edges":data.y_edges,"z_edges":data.z_edges,"geom":np.array([geom.y0,geom.y1,geom.x0,geom.x1])}
        for name in METHODS:payload[name]=case_fields[(day,name)][0]
        np.savez_compressed(cdir/f"case_{day}.npz",**payload)


def render(data):
    configure_thesis_style();fd=OUT/"figures";fd.mkdir(exist_ok=True)
    for day in CASES:
        q=np.load(OUT/f"case_fields/case_{day}.npz");y0,y1,x0,x1=map(int,q["geom"]);fig,axs=plt.subplots(3,4,figsize=(15.8/2.54,8.5),constrained_layout=True)
        arrays={n:q[n] for n in METHODS};vmax=[max(float(a.sum(0)[y0:y1,x0:x1].max()) for a in arrays.values()),max(float(a.sum(1)[:,x0:x1].max()) for a in arrays.values()),max(float(a.sum(2)[:,y0:y1].max()) for a in arrays.values())]
        for r,name in enumerate(METHODS):
            a=arrays[name];axs[r,0].imshow(a.sum(0)[y0:y1,x0:x1],origin="lower",vmin=0,vmax=vmax[0],cmap="viridis",aspect="equal");axs[r,1].imshow(a.sum(1)[:,x0:x1],origin="lower",vmin=0,vmax=vmax[1],cmap="viridis",aspect="auto");axs[r,2].imshow(a.sum(2)[:,y0:y1],origin="lower",vmin=0,vmax=vmax[2],cmap="viridis",aspect="auto");axs[r,3].plot((data.z_edges[:-1]+data.z_edges[1:])/2,a.sum((1,2)));axs[r,0].set_ylabel(name);axs[r,0].set_title("R80局部XY");axs[r,1].set_title("R80窄域XZ积分");axs[r,2].set_title("R80窄域YZ积分");axs[r,3].set_title("C+D垂向边缘")
        fig.suptitle(f"{day}；R80训练期80%候选窗，非物理边界；单位：期望次数/投影格");fig.savefig(fd/f"case_{day}.png",dpi=600);fig.savefig(fd/f"case_{day}.pdf");plt.close(fig)


def finalize(data,runtime=None):
    metrics=list(csv.DictReader((OUT/"daily_metrics.csv").open(encoding="utf-8-sig")));budgets=list(csv.DictReader((OUT/"budget_daily.csv").open(encoding="utf-8-sig")));sm,bs=aggregate(metrics,budgets);old.write_csv(OUT/"metrics_summary.csv",sm);old.write_csv(OUT/"budget_summary.csv",bs);render(data)
    cd=[r for r in sm if r["level"]=="C+D"];full={r["method"]:r for r in cd if r["window"]=="full"};r80={r["method"]:r for r in cd if r["window"]=="R80"};b500={r["method"]:r for r in bs if r["level"]=="C+D" and r["window"]=="full" and r["budget_kind"]=="fixed_m3" and float(r["budget"])==500000.}
    cp=torch.load(OUT/"checkpoints/best.pt",map_location="cpu",weights_only=False);bt=torch.load(OUT/"checkpoints/best_trained.pt",map_location="cpu",weights_only=False)
    lines=["# 全域冻结＋R80局部原始信息编码解码试验","",f"> 正式选择 epoch **{cp['best_epoch']}**；best-trained epoch **{bt['epoch']}**。本轮仅seed42一次训练，未搜索。","","## C+D核心结果","|方法|全域位置NLL/事件|R80条件NLL/事件|全域500k m³命中/36|","|---|---:|---:|---:|"]+[f"|{n}|{float(full[n]['position_nll_per_event']):.6f}|{float(r80[n]['position_nll_per_event']):.6f}|{float(b500[n]['expected_hits']):.3f}|" for n in METHODS]+["","## 解释边界","- 局部分支比旧辅助监督多了直接的原始历史局部XY/XZ/YZ编码、真实dx/eta/z和逐体素联合解码；不是对A云图后处理。","- F1固定保留A进入R80的概率质量与全域mu，只重新分配R80内部C/D空间概率；因此不能改善区域质量p(R)或全域次数。","- Fhalf是固定0.5描述性融合，没有独立训练或选择。","- 2022是反复使用的开发验证期；D仅6条。Z绝对基准、监测完整性和未知地质保持pending。","- 未运行带宽搜索、额外seed、旧任务或2023—2024评价。"]
    (OUT/"README_中文.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    if runtime:atomic(OUT/"runtime_summary.json",runtime)
    checks={"validation_days":365,"C_events":30,"D_events":6,"selected_epoch":cp["best_epoch"],"parameter_count":f.FaceLocalDecoder().parameter_count,"finite_summary":all(np.isfinite(float(r["position_nll_per_event"])) for r in sm if r["position_nll_per_event"]!="NA"),"A_B_levels_unchanged_by_construction":True,"R_outside_unchanged_by_construction":True};atomic(OUT/"numeric_checks.json",checks)
    atomic(OUT/"completion.json",{"status":"completed_and_stopped","training_runs":1,"seed":[42],"selected_epoch":cp["best_epoch"],"best_trained_epoch":bt["epoch"],"bandwidth_search":0,"extra_models":0,"evaluation_2023_2024":0,"old_tasks_started":False})


def preflight(data,ze,agg,geoms,protocol,device):
    local=LocalCache(data,geoms);ids=prepare_event_cache(data,ze,agg,geoms,[int(i) for i in data.splits["train"] if i>=9],device);i=ids[0];qa=get_logqa(i);head=f.FaceLocalDecoder().to(device);args=sample(local,i,qa,device);torch.cuda.reset_peak_memory_stats();t=time.perf_counter();logq,_=head(*args);loss=f.local_event_nll(logq,[f.local_events(data,i,geoms[i][0])],[geoms[i][0]]).mean();loss.backward();sec=time.perf_counter()-t;estimate=sec*len(ids)*50
    ref=torch.as_tensor(qa[None],device=device);finite=torch.isfinite(ref);epoch0=float((logq[finite]-ref[finite]).abs().max())
    result={"passed":bool(np.isfinite(epoch0) and epoch0<=1e-4),"device":torch.cuda.get_device_name(0),"torch":torch.__version__,"parameters":head.parameter_count,"train_nonzero_days":len(ids),"single_update_seconds":sec,"estimated_50epoch_seconds_upper":estimate,"peak_gpu_MiB":torch.cuda.max_memory_allocated()/2**20,"max_crop_hw":[local.h,local.w],"epoch0_max_abs_valid":epoch0,"epoch0_tolerance":1e-4,"cache_dtype":"float16","finite_gradients":all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())};atomic(OUT/"preflight.json",result)
    if not result["passed"] or not result["finite_gradients"]:raise RuntimeError(f"数值预检失败: {result}")
    if estimate>1800:raise RuntimeError(f"预估{estimate:.1f}s超过30分钟门限")
    print("preflight_passed",result,flush=True)


def run(mode):
    if mode in ("finalize-only","render-only"):
        data=build_data();render(data) if mode=="render-only" else finalize(data,{"finalize_only":True,"training_runs":0,"model_forwards":0});return
    lk=task_lock();started=time.perf_counter()
    try:
        if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("正式计算需要RTX 4080 SUPER")
        data=build_data();xz,yz,ze,_,w,_,agg,_=build_projections(data);faces=old.load_face_rows();geoms=geometry_table(data,faces);bp=torch.load(BASE,map_location="cpu",weights_only=False)
        assert bp["complete"] and bp["best_epoch"]==40 and bp["spec"]["arm"]=="A" and bp["spec"]["seed"]==42
        probe=f.FaceLocalDecoder();protocol=make_protocol(data,bp,geoms,probe);atomic(OUT/"protocol.json",protocol);atomic(OUT/"checkpoint_manifest.json",{"A":{"path":str(BASE.relative_to(ROOT)),"sha256":sha(BASE),"best_epoch":40},"source_sha256":data.metadata["source_sha256"],"domain_sha256":sha(ROOT/"config/domain.json")})
        dev=torch.device("cuda");
        if mode=="preflight":preflight(data,ze,agg,geoms,protocol,dev);return
        local=LocalCache(data,geoms);train_ids=prepare_event_cache(data,ze,agg,geoms,[int(i) for i in data.splits["train"] if i>=9],dev);val_ids=prepare_event_cache(data,ze,agg,geoms,data.splits["validation"],dev);const=validation_constant(data,ze,agg,geoms,dev);runq=train_once(data,local,train_ids,val_ids,const["A_CD_global_joint_per_day"],protocol,dev)
        head=f.FaceLocalDecoder().to(dev);head.load_state_dict(runq["state_dict"]);head.eval();metrics,budgets,changes,cases=evaluate_all(data,ze,agg,geoms,local,head,dev);old.write_csv(OUT/"daily_metrics.csv",metrics);old.write_csv(OUT/"budget_daily.csv",budgets);old.write_csv(OUT/"event_changes.csv",changes);save_cases(data,cases)
        runtime={"device":torch.cuda.get_device_name(0),"training_runs":1,"training_seconds":runq["elapsed_seconds"],"best_epoch":runq["best_epoch"],"last_epoch":runq["last_epoch"],"optimizer_updates":runq["updates"],"peak_gpu_MiB":runq["peak_gpu_MiB"],"validation_model_days_A":365,"local_inference_valid_days":361,"elapsed_seconds":time.perf_counter()-started};finalize(data,runtime);print("completed_and_stopped",runtime,flush=True)
    finally:
        if lk.exists() and lk.read_text()==str(os.getpid()):lk.unlink()


if __name__=="__main__":
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument("--preflight",action="store_true");g.add_argument("--resume",action="store_true");g.add_argument("--finalize-only",action="store_true");g.add_argument("--render-only",action="store_true");a=p.parse_args();run("preflight" if a.preflight else "resume" if a.resume else "finalize-only" if a.finalize_only else "render-only")