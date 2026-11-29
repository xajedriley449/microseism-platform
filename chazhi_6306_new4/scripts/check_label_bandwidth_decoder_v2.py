import json,sys,time,traceback
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from fouryear_data import build_data
from run_fouryear_threeview import z_geometry
from label_bandwidth_stage_b import Targets
from label_bandwidth_decoder_v2 import LabelBandwidthDecoderV2,parameter_counts
from mining_features import build as mining_build
OUT=ROOT/"results/label_bandwidth_stage_b/decoder_fix_v1";CHECK=OUT/"implementation_check.json";PROGRESS=OUT/"progress.json"

def mark(stage,**extra):
 OUT.mkdir(parents=True,exist_ok=True);row={"task_id":"decoder_check_repair_once","stage":stage,"optimizer_steps":0,**extra};PROGRESS.write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding="utf8");print(stage,flush=True)
def history12(daily,i):return np.concatenate([daily[i-1],daily[i-3:i].mean(0),daily[i-7:i].mean(0)]).astype(np.float32)
def one_day_inputs(data,i,ze):
 Z=len(ze)-1;Y,X=data.counts.shape[2:];xy=[];xz=[];yz=[]
 for j in range(i-7,i):
  a=data.counts[j-2:j+1].sum(0,dtype=np.int64).astype(np.float32);bx=np.zeros((4,Z,X),np.float32);by=np.zeros((4,Z,Y),np.float32)
  for day in range(j-2,j+1):
   for e in data.events[day]:
    g,iz,iy,ix,w=e[0],e[1],e[2],e[3],float(e[4]);bx[g,iz,ix]+=w;by[g,iz,iy]+=w
  r=np.log1p(a);xy.append(np.concatenate((r,r),0));xz.append(np.log1p(bx));yz.append(np.log1p(by))
 return tuple(torch.from_numpy(np.asarray(q).astype(np.float16)).float().unsqueeze(0) for q in (xy,xz,yz))

def main():
 started=time.perf_counter();stage="load_data"
 try:
  mark(stage)
  if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("RTX 4080 SUPER CUDA unavailable")
  dev=torch.device("cuda:0");data=build_data();found=np.flatnonzero(np.asarray(data.days,dtype=str)=="2020-04-15")
  if len(found)!=1:raise RuntimeError("fixed date 2020-04-15 not found uniquely")
  i=int(found[0]);daily=data.counts.sum(axis=(2,3),dtype=np.float64);train=np.asarray(data.splits["train"],int);means=daily[train].mean(axis=0)
  stage="build_one_day";mark(stage,date=str(data.days[i]));ze,zthick,w,cuts,agg=z_geometry(data);xy,xz,yz=one_day_inputs(data,i,ze);hist=np.log1p(history12(daily,i))[None];base=((daily[i-3:i].sum(0)+means)/4)[None].astype(np.float32);mine,trace,meta=mining_build(data.days,data.splits["train"]);xc=(data.x_edges[:-1]+data.x_edges[1:])/2;yc=(data.y_edges[:-1]+data.y_edges[1:])/2;zc=(ze[:-1]+ze[1:])/2;model=LabelBandwidthDecoderV2(data.areas,data.areas.sum(0)>0,data.areas.sum(1)>0,zthick>0,agg,zthick,xc,yc,zc,means).to(dev);args=[q.to(dev) for q in (xy,xz,yz)]+[torch.from_numpy(hist).to(dev),torch.from_numpy(base).to(dev),torch.from_numpy(mine[i:i+1]).to(dev)]
  stage="forward";mark(stage);mu,lxy,lrz=model(*args);c,s,n=Targets(data,ze).loss(mu,lxy,lrz,[i],"G_narrow");loss=(c+s).sum()
  if not torch.isfinite(loss):raise FloatingPointError("nonfinite loss")
  stage="backward";mark(stage);loss.backward();grads={k:float(p.grad.norm()) for k,p in model.named_parameters() if p.grad is not None and k.startswith(("direct_count","context","xy_res","xz_res","yz_res"))}
  if not grads or not all(np.isfinite(list(grads.values()))) or not any(v>0 for v in grads.values()):raise FloatingPointError("new branch gradients missing/nonfinite")
  mass=max(float((lxy.exp().sum((-2,-1))-1).abs().max()),float((lrz.exp().sum(2)-1).abs().max()));stage="complete";result={"status":"smoke_check_passed","stage":stage,"optimizer_steps":0,"formal_B1_started":False,"date":str(data.days[i]),"device":torch.cuda.get_device_name(0),"train_daily_total_means":means.tolist(),"train_days":len(train),"input_shapes":{"xy":list(xy.shape),"xz":list(xz.shape),"yz":list(yz.shape),"hist":[1,12],"mining":[1,10]},"mu":mu.detach().cpu().tolist(),"parameter_counts":parameter_counts(model),"finite_loss":True,"loss":float(loss),"new_gradient_norms":grads,"max_probability_mass_error":mass,"mining_source_days":trace[i]["source_days"],"mining_source_rows":trace[i]["source_rows"],"mining_feature_order":list(meta["feature_order"]),"elapsed_seconds":time.perf_counter()-started};CHECK.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8");mark(stage,status=result["status"]);print(json.dumps(result,ensure_ascii=False),flush=True)
 except Exception:
  result={"status":"smoke_check_failed","stage":stage,"optimizer_steps":0,"traceback":traceback.format_exc(),"elapsed_seconds":time.perf_counter()-started};OUT.mkdir(parents=True,exist_ok=True);CHECK.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8");mark(stage,status=result["status"]);print(result["traceback"],file=sys.stderr,flush=True);raise
if __name__=="__main__":main()