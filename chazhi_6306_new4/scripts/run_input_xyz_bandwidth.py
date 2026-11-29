"""input_xyz_bandwidth_v2单行可恢复入口。"""
import sys,argparse,json,time,gc,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import input_xyz_bandwidth as v
import input_bandwidth_selection as old
from checkpoint_io import load as old_load,protocol as old_protocol
from fouryear_data import build_data
from kde_borehole170 import load_layers
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import build_sparse_xyz,make_model

OLD=ROOT/"results/input_bandwidth_selection_v1";BASE=ROOT/"results/rect5m_xyz_main"
def old_model(data,ze,agg,dev,xy,seed):
 m=make_model(data,ze,agg,dev)
 if xy==80:old_load(BASE/f"direct_xyz_seed{seed}.pt",m,old_protocol(data,"direct_xyz",seed),dev)
 else:old.load_checkpoint(OLD/f"gaussian_{xy}m_seed{seed}.pt",m,old.selection_protocol(data,"gaussian",xy,seed),dev)
 return m
def predict(m,cache,data,ids):return old.predict_model(m,cache,data,ids)
def mean_by_config(rows):
 out=[]
 for cid in dict.fromkeys(r["candidate"] for r in rows):
  z=[r for r in rows if r["candidate"]==cid];q={"candidate":cid,"seed_count":len(z),"seeds":",".join(str(r["seed"]) for r in z)}
  for k in ("xyz_nll","daily_mae","coverage5","coverage10","ball10","ball20","v50","layer_tv"):
   a=np.array([r[k] for r in z]);q[k]=float(a.mean());q[k+"_std"]=float(a.std());q[k+"_min"]=float(a.min());q[k+"_max"]=float(a.max())
  out.append(q)
 return out
def save_cases(cid,cases):
 arrays={};meta=[]
 for j,(date,q) in enumerate(cases.items()):
  d={}
  for axis in ("xy","xz","yz"):d[axis]=f"{axis}_{j}";arrays[d[axis]]=q[axis]
  meta.append({"date":date,**d})
 arrays["metadata_json"]=np.asarray(json.dumps(meta,ensure_ascii=False));p=v.OUT/f"cases_{cid}.npz";tmp=Path(str(p)+".tmp.npz");np.savez_compressed(tmp,**arrays);tmp.replace(p)
def main(finalize=False):
 v.OUT.mkdir(parents=True,exist_ok=True);(v.OUT/"checkpoints").mkdir(exist_ok=True);start=time.perf_counter();data=build_data();layers=load_layers();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);records=build_sparse_xyz(data,ze);volume=np.diff(ze)[:,None,None]*data.areas[None];dev=torch.device("cuda" if torch.cuda.is_available() else "cpu");case_ids=[next(i for i,d in enumerate(data.days) if str(d)==x) for x in v.DISPLAY_DATES]
 protocol={"task_id":"input_xyz_bandwidth_v2","status":"running","neural_grid":{"xy":v.XY,"z":v.Z,"short_epochs":10,"full_epochs":50,"max_finalists":2},"kde_grid":{"xy":v.KXY,"z":v.Z},"ranking":{"accuracy":["xyz_nll","daily_mae","coverage5"],"fidelity":["ball20","v50","layer_tv"],"compromise_weights":[.5,.5],"tie_break":["xyz_nll low","ball20 high","config id"]},"selection_split":"2022 validation only","training_authorized":True};v.atomic_json(v.OUT/"protocol.json",protocol)
 completion=[];metrics=[];screen=[];actual_train=0
 # A: 补齐Z0 seed43/44；所有Z0三种子评价。
 for xy in v.XY:
  cache=None
  for seed in (42,43,44):
   cid=v.config_id(xy,0);p=v.OUT/"checkpoints"/f"{cid}_seed{seed}_full.pt"
   if xy in (40,80) or seed==42:m=old_model(data,ze,agg,dev,xy,seed);source="old_reused";epochs=json.loads((OLD/f"evaluation_gaussian_{xy}m_seed{seed}.json").read_text(encoding="utf8"))["validation_days"] if False else "old_complete"
   else:
    if cache is None:cache=v.XYZCache(data,xz,yz,w,dev,xy,0)
    if p.exists():m,q=v.load_v2(p,data,xy,0,seed,50,dev,ze,agg);source="v2_reused"
    elif finalize:raise RuntimeError(f"finalize-only缺少 {p}")
    else:m,q=v.train_resumable(data,cache,records,ze,agg,xy,0,seed,50,p);source="new_full";actual_train+=1
    epochs=q["last_epoch"]
   ep=v.OUT/f"metrics_{cid}_seed{seed}.json"
   if ep.exists():row=json.loads(ep.read_text(encoding="utf8"));cases={}
   else:
    if cache is None:cache=v.XYZCache(data,xz,yz,w,dev,xy,0)
    row,cases=v.fast_metrics(data,records,ze,volume,layers,predict(m,cache,data,data.splits["validation"]),cid,seed,case_ids);v.atomic_json(ep,row)
    if seed==42:save_cases(cid,cases)
   metrics.append(row);completion.append({"candidate":cid,"xy":xy,"z":0,"seed":seed,"stage":"full","source":source,"epochs":epochs,"evaluated":True});del m;torch.cuda.empty_cache()
  del cache;gc.collect()
 # B: 20个短训seed42。
 short=[]
 for z in v.Z[1:]:
  for xy in v.XY:
   cid=v.config_id(xy,z);cache=v.XYZCache(data,xz,yz,w,dev,xy,z);p=v.OUT/"checkpoints"/f"{cid}_seed42_short.pt";ep=v.OUT/f"metrics_{cid}_seed42_short.json"
   if p.exists():m,q=v.load_v2(p,data,xy,z,42,10,dev,ze,agg);source="short_reused"
   elif finalize:raise RuntimeError(f"finalize-only缺少 {p}")
   else:m,q=v.train_resumable(data,cache,records,ze,agg,xy,z,42,10,p);source="new_short";actual_train+=1
   if ep.exists():row=json.loads(ep.read_text(encoding="utf8"))
   else:row,cases=v.fast_metrics(data,records,ze,volume,layers,predict(m,cache,data,data.splits["validation"]),cid,42,case_ids);v.atomic_json(ep,row);save_cases(cid+"_short",cases)
   row={**row,"last_epoch":q["last_epoch"],"best_epoch":q["selected_epoch"],"still_improving_at_cap":q["last_epoch"]==10 and q["selected_epoch"]>=9};short.append(row);completion.append({"candidate":cid,"xy":xy,"z":z,"seed":42,"stage":"short10","source":source,"epochs":q["last_epoch"],"evaluated":True});del m,cache;torch.cuda.empty_cache();gc.collect()
 ranked=v.rank_rows(short);ranked.sort(key=lambda r:(r["compromise_score"],r["xyz_nll"],-r["ball20"],r["candidate"]));final_ids=[r["candidate"] for r in ranked[:2]]
 # C: finalists seed42真实接续，43/44从头。
 for cid in final_ids:
  base=next(r for r in short if r["candidate"]==cid);xy=float(cid.split("_")[0][2:].replace("p","."));z=float(cid.split("_")[1][1:].replace("p","."));cache=v.XYZCache(data,xz,yz,w,dev,xy,z)
  for seed in (42,43,44):
   p=v.OUT/"checkpoints"/f"{cid}_seed{seed}_full.pt"
   if seed==42 and not Path(str(p)+".last.pt").exists():
    shortlast=v.OUT/"checkpoints"/f"{cid}_seed42_short.pt.last.pt";Path(str(p)+".last.pt").write_bytes(shortlast.read_bytes())
   if p.exists():m,q=v.load_v2(p,data,xy,z,seed,50,dev,ze,agg);source="full_reused"
   elif finalize:raise RuntimeError(f"finalize-only缺少 {p}")
   else:m,q=v.train_resumable(data,cache,records,ze,agg,xy,z,seed,50,p);source="continued_seed42" if seed==42 else "new_full";actual_train+=0 if seed==42 else 1
   ep=v.OUT/f"metrics_{cid}_seed{seed}_full.json"
   if ep.exists():row=json.loads(ep.read_text(encoding="utf8"));cases={}
   else:row,cases=v.fast_metrics(data,records,ze,volume,layers,predict(m,cache,data,data.splits["validation"]),cid,seed,case_ids);v.atomic_json(ep,row)
   metrics.append(row);completion.append({"candidate":cid,"xy":xy,"z":z,"seed":seed,"stage":"full","source":source,"epochs":q["last_epoch"],"evaluated":True});
   if seed==42 and cases:save_cases(cid,cases)
   del m;torch.cuda.empty_cache()
  del cache;gc.collect()
 # KDE30格。
 constants=old.kde_constants(data,records,volume);krows=[]
 for z in v.Z:
  for xy in v.KXY:
   cid=f"kde_xy{xy:g}_z{z:g}".replace(".","p");ep=v.OUT/f"metrics_{cid}.json"
   if ep.exists():row=json.loads(ep.read_text(encoding="utf8"));cases={}
   elif finalize:raise RuntimeError(f"finalize-only缺少 {ep}")
   else:row,cases=v.fast_metrics(data,records,ze,volume,layers,old.kde_predictions(data,records,volume,xy,z,constants,data.splits["validation"]),cid,"baseline",case_ids);v.atomic_json(ep,row);save_cases(cid,cases)
   krows.append(row);completion.append({"candidate":cid,"xy":xy,"z":z,"seed":"baseline","stage":"kde","source":"old_common_reused_plus_new_metrics" if z==10 else "new_evaluation","epochs":0,"evaluated":True})
 # 汇总与排名。
 finalmeans=mean_by_config(metrics);finalmeans=v.rank_rows(finalmeans);krows=v.rank_rows(krows)
 def best(rows,key):return sorted(rows,key=lambda r:(r[key],r["xyz_nll"],-r["ball20"],r["candidate"]))[0]["candidate"]
 selection={"status":"completed_and_stopped","neural":{"equal_compromise":best(finalmeans,"compromise_score"),"accuracy_priority":best(finalmeans,"accuracy_priority_score"),"fidelity_priority":best(finalmeans,"fidelity_priority_score"),"lowest_nll":min(finalmeans,key=lambda r:r["xyz_nll"])["candidate"],"highest_ball20":max(finalmeans,key=lambda r:r["ball20"])["candidate"],"finalists":final_ids},"kde":{"equal_compromise":best(krows,"compromise_score"),"accuracy_priority":best(krows,"accuracy_priority_score"),"fidelity_priority":best(krows,"fidelity_priority_score"),"lowest_nll":min(krows,key=lambda r:r["xyz_nll"])["candidate"],"highest_ball20":max(krows,key=lambda r:r["ball20"])["candidate"]},"actual_new_training_starts":actual_train,"old_bandwidth_selection_unchanged":True,"validation_cd_events":36};v.atomic_json(v.OUT/"tradeoff_selection.json",selection);v.write_csv(v.OUT/"completion_matrix.csv",completion);v.write_csv(v.OUT/"seed_completion.csv",[r for r in metrics if r["candidate"].endswith("z0")]);v.write_csv(v.OUT/"nn_xy_z_screen.csv",ranked+[{**r,"stage":"old_full_reference"} for r in finalmeans if r["candidate"].endswith("z0")]);v.write_csv(v.OUT/"nn_finalists.csv",finalmeans);v.write_csv(v.OUT/"kde_xy_z.csv",krows)
 # 最小静态汇总图。
 for rows,name,title in ((ranked,"nn_short_heatmap","神经10轮seed42初筛折中分数"),(finalmeans,"nn_full_tradeoff","神经完整三种子精度—保真"),(krows,"kde_heatmap","KDE XY×Z折中分数")):
  fig,ax=plt.subplots(figsize=(8,5));x=[r.get("accuracy_rank",0) for r in rows];y=[r.get("fidelity_rank",0) for r in rows];c=[r["compromise_score"] for r in rows];sc=ax.scatter(x,y,c=c,cmap="viridis_r");
  for r,a,bv in zip(rows,x,y):ax.annotate(r["candidate"],(a,bv),fontsize=6)
  ax.set_xlabel("准确度平均名次（低好）");ax.set_ylabel("保真代理平均名次（低好）");ax.set_title(title);fig.colorbar(sc,label="等权折中分数（低好）");fig.tight_layout();fig.savefig(v.OUT/f"{name}.png",dpi=180);plt.close(fig)
 (v.OUT/"README_中文.md").write_text(f"# 输入XY/Z与KDE核XY/Z联合筛选\n\n仅用2022验证期（C+D共36事件）。神经10轮初筛与完整三种子结果严格分表，未晋级组不作收敛优劣结论。等权折中推荐：神经 **{selection['neural']['equal_compromise']}**；KDE **{selection['kde']['equal_compromise']}**。准确度优先分别为 {selection['neural']['accuracy_priority']} / {selection['kde']['accuracy_priority']}；形态优先分别为 {selection['neural']['fidelity_priority']} / {selection['kde']['fidelity_priority']}。V50仅表示集中度，必须结合位置NLL、近点质量和层比例TV解释。神经Z是XZ/YZ输入平滑，不是监督或输出带宽；岩层TV基于170号钻孔水平层序参考与5m格内均匀密度近似。旧bandwidth_selection.json未覆盖。\n",encoding="utf8");protocol["status"]="completed_and_stopped";protocol["elapsed_seconds"]=time.perf_counter()-start;v.atomic_json(v.OUT/"protocol.json",protocol);print("completed_and_stopped",selection,flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--resume",action="store_true");p.add_argument("--finalize-only",action="store_true");a=p.parse_args();main(a.finalize_only)