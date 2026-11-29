"""local_triplane_besttrained_case_v1：只读epoch1缓存的单日诊断。"""
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np
OUT=ROOT/"results/local_triplane_besttrained_case_v1";PILOT=ROOT/"results/local_triplane_attention_pilot_v1";DAY="2023-06-09"
BASE_SHA="5e2c8dc177eb21ea01a094f4789b7ad248a023e1ef883b50028c24fe94dbcbe0"
CK={"B_local_MLP":PILOT/"checkpoints/B_joint_mlp_best_trained.pt","C_local_attention":PILOT/"checkpoints/C_local_crossplane_attention_best_trained.pt"}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_json(p,x):
 p=Path(p);t=Path(str(p)+".tmp");t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8");t.replace(p)
def write_csv(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));t=Path(str(p)+".tmp")
 with t.open("w",encoding="utf-8-sig",newline="") as f:w=csv.DictWriter(f,keys,restval="NA");w.writeheader();w.writerows(rows)
 t.replace(p)
def load_inputs():
 from fouryear_data import build_data
 from face_roi_evaluation import load_face_rows,dminus1_face
 d=build_data();i=int(np.flatnonzero(d.days==DAY)[0]);fc=PILOT/"feature_cache";a={k:np.load(fc/f"{k}.npy",mmap_mode="r") for k in ("fxy","fxz","fyz","lxy","bx","cy","mu","done")}
 man=json.loads((fc/"manifest.json").read_text(encoding="utf8"));assert int(a["done"][i])==1 and man["baseline_sha256"]==BASE_SHA and man["source_sha256"]==d.metadata["source_sha256"]
 face=dminus1_face(DAY,load_face_rows());assert face["valid"]
 ev=[e for e in d.events[i] if e[0] in (2,3)];assert [e[5] for e in ev]==["7693","7714","7719"] and all(e[0]==2 for e in ev)
 return d,i,a,face,ev,man
def infer():
 import torch
 from local_triplane_attention_pilot import JointMLP,LocalAttention,chunk_scores
 d,i,a,face,ev,man=load_inputs();xe,ye,ze=d.x_edges,d.y_edges,d.z_edges;dz=np.diff(ze).astype(np.float32)
 f=[torch.from_numpy(np.array(a[k][i],copy=True)).unsqueeze(0) for k in ("fxy","fxz","fyz")];lxy=torch.from_numpy(np.array(a["lxy"][i],copy=True));bx=torch.from_numpy(np.array(a["bx"][i],copy=True));cy=torch.from_numpy(np.array(a["cy"][i],copy=True));mu=np.asarray(a["mu"][i],np.float64)
 hz=bx[:,:,None]+cy[:,:,:,None]+torch.from_numpy(np.log(dz))[:,None,None]
 assert hz.shape==(4,len(dz),len(ye)-1,len(xe)-1)
 logp0=lxy[:,None]+hz-torch.logsumexp(hz,dim=1,keepdim=True)
 marginal_error=float((torch.logsumexp(logp0,dim=1)-lxy).abs().max())
 logs={"A_original":logp0.numpy()};ckmeta={}
 for name,path in CK.items():
  q=torch.load(path,map_location="cpu",weights_only=False);assert q.get("complete") and q.get("epoch")==1 and q.get("baseline_sha256")==BASE_SHA
  h=(JointMLP() if name.startswith("B") else LocalAttention());h.load_state_dict(q["head"]);h.eval();parts=[]
  with torch.inference_mode():
   for z0 in range(0,len(dz),5):parts.append(chunk_scores(h,*f,z0,min(z0+5,len(dz))).squeeze(0))
  raw=logp0+torch.cat(parts,1);logs[name]=(raw-torch.logsumexp(raw.flatten(1),1)[:,None,None,None]).numpy();ckmeta[name]={"path":str(path.relative_to(ROOT)),"sha256":sha(path),"epoch":q["epoch"]}
 probs={k:np.exp(v).astype(np.float32) for k,v in logs.items()};fields={k:(mu[2]*p[2]+mu[3]*p[3]).astype(np.float32) for k,p in probs.items()}
 OUT.mkdir(parents=True,exist_ok=True);tmp=OUT/"case_fields.npz.tmp"
 with tmp.open("wb") as f:np.savez_compressed(f,**{f"p_{m}":p[2:4] for m,p in probs.items()},**{f"lambda_{m}":v for m,v in fields.items()},mu=mu,x_edges=xe,y_edges=ye,z_edges=ze,date=DAY,source_sha256=d.metadata["source_sha256"],schema_version="fix_axis_v2",algorithm="Z_conditional_dim1_then_XYZ_residual_normalization")
 tmp.replace(OUT/"case_fields.npz")
 old=np.load(PILOT/"cache/case_2023-06-09.npz")["A_frozen"]
 pe=max(abs(float(p[g].sum())-1) for p in probs.values() for g in (2,3));le=max(abs(float(v.sum())-float(mu[2:4].sum())) for v in fields.values());proj=max(abs(float(v.sum(0).sum())-float(v.sum())) for v in fields.values());ad=float(np.max(np.abs(fields["A_original"]-old)));ap=fields["A_original"]/(mu[2]+mu[3]);op=old/old.sum();al1=float(np.abs(ap-op).sum());atv=al1/2;arel=float(np.abs(fields["A_original"]-old).sum()/np.abs(old).sum());evdiff=max(abs(float(ap[e[1],e[2],e[3]]-op[e[1],e[2],e[3]])) for e in ev)
 checks={"schema_version":"fix_axis_v2","tolerance_fp32_probability_L1":1e-5,"Z_marginal_log_error_max":marginal_error,"Z_marginal_pass":marginal_error<1e-5,"sum_p_error_max":pe,"sum_p_pass":pe<1e-5,"sum_lambda_error_max":le,"sum_lambda_pass":le<1e-5,"projection_conservation_error_max":proj,"projection_conservation_pass":proj<1e-5,"A_old_cache_max_abs":ad,"A_normalized_L1_vs_old":al1,"A_total_variation_vs_old":atv,"A_relative_L1_intensity_vs_old":arel,"A_event_probability_max_abs_vs_old":evdiff,"A_old_cache_pass":al1<1e-5,"mu_CD":float(mu[2:4].sum()),"B_C_mu_identical_to_A":True,"checkpoint":ckmeta,"encoder_forward_calls":0,"training_runs":0,"optimizer_created":0,"full_year_evaluation":0}
 atomic_json(OUT/"numeric_checks.json",checks);atomic_json(OUT/"manifest.json",{"task":"local_triplane_besttrained_case_v1_fix_axis","schema_version":"fix_axis_v2","date":DAY,"day_index":i,"feature_manifest":man,"face":face,"events":[{"source_row":e[5],"level":"C","x":e[6],"y":e[7],"z":e[8]} for e in ev],"R80_m":{"back":170,"front":245,"low_y":0,"high_y":165},"checkpoints":ckmeta})
 diagnose(d,face,ev,mu,fields);render(d,face,ev);return checks
def diagnose(d,face,ev,mu,fields):
 rows=[];er=[];base=fields["A_original"]/(mu[2]+mu[3])
 zc=(d.z_edges[:-1]+d.z_edges[1:])/2
 for name in fields:
  mix=fields[name]/(mu[2]+mu[3]);nll=-sum(np.log(max(float(mix[e[1],e[2],e[3]]),1e-300)) for e in ev)/len(ev);diff=fields[name]-fields["A_original"]
  rows.append({"model":name,"CD_position_nll_per_event":nll,"max_abs_lambda_difference_from_A":float(np.max(np.abs(diff))),"total_variation_probability_from_A":float(.5*np.abs(mix-base).sum()),"sum_lambda":float(fields[name].sum())})
  for e in ev:
   g,z,y,x=e[:4];col=fields[name][:,y,x];cm=float(col.sum());cond=float(col[z]/cm) if cm else 0.;pv=float(mix[z,y,x]);peak=float(zc[int(np.argmax(col/np.diff(d.z_edges)))]);er.append({"model":name,"source_row":e[5],"raw_x_m":e[6],"raw_y_m":e[7],"raw_z_m":e[8],"voxel_probability_CD":pv,"voxel_probability_ratio_to_A":pv/max(float(base[z,y,x]),1e-300),"XY_column_probability_CD":cm/(mu[2]+mu[3]),"conditional_Z_mass_at_event_voxel":cond,"conditional_Z_density_per_m":cond/np.diff(d.z_edges)[z],"conditional_density_peak_z_m":peak,"peak_abs_error_to_event_z_m":abs(peak-e[8])})
 write_csv(OUT/"case_metrics.csv",rows);write_csv(OUT/"event_comparison.csv",er)
def render(d,face,ev):
 import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
 from matplotlib import font_manager as fm
 fp=Path(r"C:\Windows\Fonts\msyh.ttc");
 if fp.exists():fm.fontManager.addfont(fp);plt.rcParams["font.family"]=fm.FontProperties(fname=fp).get_name()
 q=np.load(OUT/"case_fields.npz");models=["A_original","B_local_MLP","C_local_attention"];labs=["A 原模型","B 局部MLP(epoch1)","C 局部注意力(epoch1)"];xe,ye,ze=q["x_edges"],q["y_edges"],q["z_edges"]
 fields={m:q[f"lambda_{m}"] for m in models};x0,x1=face["face_u_m"]-170,face["face_u_m"]+245;y0,y1=face["v_min_m"],face["v_max_m"]+165;xm=(xe[:-1]<x1)&(xe[1:]>x0);ym=(ye[:-1]<y1)&(ye[1:]>y0);xx=np.flatnonzero(xm);yy=np.flatnonzero(ym);extxy=[xe[xx[0]],xe[xx[-1]+1],ye[yy[0]],ye[yy[-1]+1]]
 projs={m:(v.sum(0)[np.ix_(ym,xm)],v[:,ym][:,:,xm].sum(1),v[:,:,xm].sum(2)[:,ym]) for m,v in fields.items()};vmax=[max(float(projs[m][r].max()) for m in models) for r in range(3)]
 fig,ax=plt.subplots(3,3,figsize=(14,11));exts=[extxy,[extxy[0],extxy[1],ze[0],ze[-1]],[extxy[2],extxy[3],ze[0],ze[-1]]]
 for c,m in enumerate(models):
  for r in range(3):
   if r==0:im=ax[r,c].pcolormesh(xe[np.r_[xx,xx[-1]+1]],ye[np.r_[yy,yy[-1]+1]],projs[m][r],vmin=0,vmax=vmax[r],cmap="viridis",shading="flat")
   elif r==1:im=ax[r,c].pcolormesh(xe[np.r_[xx,xx[-1]+1]],ze,projs[m][r],vmin=0,vmax=vmax[r],cmap="viridis",shading="flat")
   else:im=ax[r,c].pcolormesh(ye[np.r_[yy,yy[-1]+1]],ze,projs[m][r],vmin=0,vmax=vmax[r],cmap="viridis",shading="flat")
   ax[r,c].set_title(f"{labs[c]} · {'XY(全Z)' if r==0 else 'XZ(局部Y)' if r==1 else 'YZ(局部X)'}；期望次数/投影格");ax[r,c].set_xlabel("X (m)" if r<2 else "Y (m)");ax[r,c].set_ylabel("Y (m)" if r==0 else "Z (m)");fig.colorbar(im,ax=ax[r,c])
   if r==0:
    ax[r,c].plot([face["face_u_m"]]*2,[face["v_min_m"],face["v_max_m"]],"w-",lw=3,label="D-1工作面");ax[r,c].scatter([e[6] for e in ev],[e[7] for e in ev],c="red",marker="x",label="真实C");ax[r,c].legend(fontsize=7)
 outside=sum(not(x0<=e[6]<=x1 and y0<=e[7]<=y1) for e in ev);fig.suptitle(f"2023-06-09 C+D强度；R80展示窗口（非唯一主ROI或物理边界）；窗口外事件{outside}");fig.tight_layout();save(fig,"01_local_comparison")
 # 窄带剖面
 yband=(ye[:-1]<115)&(ye[1:]>95);xband=(xe[:-1]<1020)&(xe[1:]>1000);fig,ax=plt.subplots(2,3,figsize=(14,8));layers=list(csv.DictReader((ROOT/"results/kde_borehole170_diagnostic/layers_170.csv").open(encoding="utf-8-sig")))
 arrs={m:(fields[m][:,yband][:,:,xm].sum(1),fields[m][:,:,xband].sum(2)[:,ym]) for m in models};vv=[max(float(arrs[m][r].max()) for m in models) for r in range(2)]
 for c,m in enumerate(models):
  for r in range(2):
   horiz=xe[np.r_[xx,xx[-1]+1]] if r==0 else ye[np.r_[yy,yy[-1]+1]];im=ax[r,c].pcolormesh(horiz,ze,arrs[m][r],vmin=0,vmax=vv[r],cmap="viridis",shading="flat");fig.colorbar(im,ax=ax[r,c]);ax[r,c].set_title(f"{labs[c]} · {'XZ Y=[95,115]m' if r==0 else 'YZ X=[1000,1020]m'}；期望次数/投影格");ax[r,c].set_xlabel("X (m)" if r==0 else "Y (m)");ax[r,c].set_ylabel("Z (m)")
   for L in layers:
    z=float(L["bottom_z_m"]);ax[r,c].axhline(z,color="white",lw=.45,alpha=.7)
   inside=[e for e in ev if (95<=e[7]<=115 if r==0 else 1000<=e[6]<=1020)];ax[r,c].scatter([e[6] if r==0 else e[7] for e in inside],[e[8] for e in inside],c="red",marker="x");ax[r,c].text(.01,.02,f"带内{len(inside)} / 带外{len(ev)-len(inside)}",transform=ax[r,c].transAxes,color="white")
 fig.suptitle("窄带剖面；170孔水平层界仅作参考，Z绝对基准pending，5m网格不辨识亚网格薄层");fig.tight_layout();save(fig,"02_narrow_sections")
 # 垂向密度
 fig,ax=plt.subplots(1,3,figsize=(14,5),sharey=True);zc=(ze[:-1]+ze[1:])/2;dz=np.diff(ze)
 for j,e in enumerate(ev):
  for m,lab in zip(models,labs):
   col=fields[m][:,e[2],e[3]];mass=float(col.sum());ax[j].plot(col/mass/dz,zc,label=f"{lab};柱质量={mass/float(q['mu'][2:4].sum()):.2e}")
  ax[j].axhline(e[8],color="red",ls="--",label=f"真实Z={e[8]:.2f}");
  for L in layers:ax[j].axhline(float(L["bottom_z_m"]),color="grey",lw=.4,alpha=.5)
  ax[j].set_title(f"source_row {e[5]}\nXY=({e[6]:.1f},{e[7]:.1f})");ax[j].set_xlabel("条件Z概率密度 /m");ax[j].legend(fontsize=6)
 ax[0].set_ylabel("Z（目录坐标，m）");fig.suptitle("三条真实C事件所在XY柱的C+D条件垂向曲线；尖锐不等同于更准确");fig.tight_layout();save(fig,"03_event_vertical_profiles")
def save(fig,name):fig.savefig(OUT/f"{name}.png",dpi=250);fig.savefig(OUT/f"{name}.pdf");import matplotlib.pyplot as plt;plt.close(fig)
def finalize(checks=None):
 metrics=list(csv.DictReader((OUT/"case_metrics.csv").open(encoding="utf-8-sig")));a,b,c=metrics
 txt=f"""# 单日训练后局部形态诊断（2023-06-09）\n\n本任务只读B/C best-trained epoch 1；训练、optimizer、编码器前向和全年评价均为0。正式验证选择仍回退A，本单日不用于重选模型。\n\n## 结论\n- B相对A总变差为{float(b['total_variation_probability_from_A']):.6g}，最大强度绝对差{float(b['max_abs_lambda_difference_from_A']):.6g}；C分别为{float(c['total_variation_probability_from_A']):.6g}和{float(c['max_abs_lambda_difference_from_A']):.6g}。训练后局部分配确有上述幅度变化。\n- 此日C+D位置NLL/事件：A={float(a['CD_position_nll_per_event']):.6f}，B={float(b['CD_position_nll_per_event']):.6f}，C={float(c['CD_position_nll_per_event']):.6f}。只能描述对这3个已看过事件的贴近程度，不能升级为泛化收益；更尖也不等于更准。\n- 垂向图使用实际dz将柱内概率质量换算为密度，并同时标注柱质量。170孔层界仅为水平参考；Z绝对基准pending，5m网格不能辨识亚网格薄层，也不能认定事件实际所属层。\n\n图件：`01_local_comparison`、`02_narrow_sections`、`03_event_vertical_profiles`（PNG+PDF）。数值见`case_metrics.csv`、`event_comparison.csv`和`numeric_checks.json`。\n""";(OUT/"README_中文.md").write_text(txt,encoding="utf8")
 atomic_json(OUT/"completion.json",{"status":"completed_and_stopped","date":DAY,"training_runs":0,"optimizer_created":0,"encoder_forward_calls":0,"correction_head_model_days":{"B":1,"C":1},"full_year_evaluation":0,"figures_png":3,"figures_pdf":3})
def main(render_only=False):
 if render_only:
  d,i,a,face,ev,man=load_inputs();before=sha(OUT/"case_fields.npz");q=np.load(OUT/"case_fields.npz");mu=q["mu"];fields={m:q[f"lambda_{m}"] for m in ("A_original","B_local_MLP","C_local_attention")};diagnose(d,face,ev,mu,fields);render(d,face,ev);after=sha(OUT/"case_fields.npz");assert before==after;checks=json.loads((OUT/"numeric_checks.json").read_text(encoding="utf8"));tol=1e-5;checks.update({"tolerance_fp32":tol,"sum_p_pass":checks["sum_p_error_max"]<tol,"sum_lambda_pass":checks["sum_lambda_error_max"]<tol,"projection_conservation_error_max":max(abs(float(v.sum(0).sum())-float(v.sum())) for v in fields.values()),"A_old_cache_pass":checks["A_old_cache_max_abs"]<tol,"B_C_mu_identical_to_A":True,"render_only_cache_sha_before":before,"render_only_cache_sha_after":after,"render_only_cache_unchanged":before==after,"render_only_inference_calls":0});checks["projection_conservation_pass"]=checks["projection_conservation_error_max"]<tol;atomic_json(OUT/"numeric_checks.json",checks);finalize();return
 checks=infer();finalize(checks)
if __name__=="__main__":p=argparse.ArgumentParser();p.add_argument("--render-only",action="store_true");a=p.parse_args();main(a.render_only)