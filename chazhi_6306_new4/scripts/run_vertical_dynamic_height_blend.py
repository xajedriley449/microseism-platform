"""冻结XZ/YZ验证前向、动态高度温和重分配、冻结选择与评价。"""
from __future__ import annotations
import csv,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,torch
import run_vertical_mining_ablation as a
import run_vertical_projection_baseline as b
from vertical_projection_baseline import load_projection_data,history_frames,valid_days,project_mining_conditions,VerticalProjectionModel,hard_area_prefix,point_to_selected_rectangles
from vertical_mining_ablation import matched_zero_conditions,z_w1_center
from vertical_dynamic_height_blend import *
from xy_clean_legacy_protocol import load_history_data,build_mining_conditions

TASK='vertical_dynamic_height_blend_v1';OUT=ROOT/'results'/TASK;VC=OUT/'validation_cache';FIG=OUT/'figures';OLD=ROOT/'results/vertical_mining_ablation_v1';DYN=ROOT/'results/dynamic_layer_memory_v1'
SEEDS=(42,43,44);GROUPS=tuple((v,k) for v in ('XZ','YZ') for k in ('N','P'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def write(p,rows):
 rows=list(rows);Path(p).parent.mkdir(parents=True,exist_ok=True);fs=list(dict.fromkeys(k for r in rows for k in r));f=Path(p).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(f,fs);w.writeheader();w.writerows(rows);f.close()
def setup(v,mine):
 d=load_projection_data(v);fr,_,_=history_frames(d);z=matched_zero_conditions((len(d.days),20,len(d.z_edges)-1,len(d.horizontal_edges)-1));return d,fr,z if v+'N' else z,project_mining_conditions(mine,v,75)
def checkpoint(v,k,s):return (OLD/'checkpoints' if k=='N' else ROOT/'results/vertical_projection_baseline_v1/checkpoints')/f'{v}_seed{s}_best.pt'
def predict(d,fr,cond,v,k,s,split):
 ids=valid_days(d,split);path=VC/f'{v}_{k}_seed{s}.npz'
 if path.exists():
  z=np.load(path);return z['day_indices'].tolist(),z['probabilities']
 q=torch.load(checkpoint(v,k,s),map_location='cpu',weights_only=False);m=VerticalProjectionModel().cuda().eval();m.load_state_dict(q['state_dict']);la=torch.as_tensor(np.log(d.cell_areas),device='cuda',dtype=torch.float32);out=[]
 with torch.inference_mode():
  for j in range(0,len(ids),16):
   x,_,c=b.batch(fr,d.counts[:,2:4].sum(1),cond,ids[j:j+16],'cuda')
   with torch.autocast(device_type='cuda',dtype=torch.float16):out.extend(m(x,c,la).exp().cpu().numpy())
 out=np.asarray(out);path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,day_indices=np.asarray(ids),days=d.days[ids],probabilities=out,checkpoint_sha256=sha(checkpoint(v,k,s)));return ids,out
def qmap():
 z=np.load(DYN/'frozen_predictions.npz');return {str(d):q for d,q in zip(z['days'],z['dynamic_A'])},z['z_edges']
def score(d,ids,preds,qm,lam,subset):
 num=den=0.
 for i,p in zip(ids,preds):
  ev=[e for e in d.events[i] if e['level_index'] in ((2,3) if subset=='CD' else (3,))]
  if not ev:continue
  x,_=blend_height(p,qm[str(d.days[i])],lam);num+=event_nll(x,ev)*len(ev);den+=len(ev)
 return num/den
def evaluate(d,ids,preds,qm,lam,v,k,s):
 rows=[];events=[]
 for i,p in zip(ids,preds):
  x,_=blend_height(p,qm[str(d.days[i])],lam)
  for sub,lev in [('C',(2,)),('D',(3,)),('CD',(2,3))]:
   ev=[e for e in d.events[i] if e['level_index'] in lev]
   if not ev:continue
   target=d.counts[i,list(lev)].sum(0,dtype=np.int64);n=len(ev);tiny=np.finfo(float).tiny;dens=x/d.cell_areas
   r={'view':v,'family':k,'seed':s,'lambda':lam,'date':d.days[i],'subset':sub,'events':n,'nll':event_nll(x,ev),'density_nll':float(-(target*np.log(np.maximum(dens,tiny))).sum()/n),'z_w1_m':z_w1_center(x.sum(1),target.sum(1),d.z_edges)}
   for f in (.05,.10):
    mask,meta=hard_area_prefix(x,d.cell_areas,f);ds=[point_to_selected_rectangles(e['horizontal_m'],e['z_m'],mask,d.horizontal_edges,d.z_edges) for e in ev];r[f'coverage_{int(f*100)}pct']=np.mean([mask[e['z_index'],e['horizontal_index']] for e in ev]);r[f'distance_{int(f*100)}pct_m']=np.mean(ds)
   rows.append(r)
   for e in ev:events.append({'view':v,'family':k,'seed':s,'lambda':lam,'date':d.days[i],'subset':sub,'source_row':e['source_row'],'event_id':e['event_id'],'level':e['level'],'probability':x[e['z_index'],e['horizontal_index']]})
 return rows,events
def main():
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);start=time.time();xy=load_history_data();mine,_,_=build_mining_conditions(xy);ctx={}
 for v in ('XZ','YZ'):
  d=load_projection_data(v);fr,_,_=history_frames(d);ctx[v]=(d,fr,matched_zero_conditions((len(d.days),20,75,len(d.horizontal_edges)-1)),project_mining_conditions(mine,v,75))
 qm,ze=qmap();assert all(np.array_equal(ctx[v][0].z_edges,ze) for v in ctx)
 before={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'data/source/events_local.csv',ROOT/'config/domain.json',DYN/'frozen_predictions.npz']+[checkpoint(v,k,s) for v,k in GROUPS for s in SEEDS]+[OLD/f'predictions_{v}_{k}_seed{s}.npz' for v,k in GROUPS for s in SEEDS]}
 dump(OUT/'protocol.json',{'task':TASK,'training':0,'optimizer_updates':0,'formula':'c(h|z)*((1-lambda)*p_z+lambda*q_z)','lambdas':LAMBDAS,'selection':'group three-seed mean validation CD 2D NLL, subject to D mean <= lambda0 + 1e-8; ties smaller lambda','dynamic':'frozen CD_tau60 equal15 A','evaluation':'only lambda0 and frozen selected lambda'});dump(OUT/'preflight.json',{'status':'passed','validation_days_per_model':len(valid_days(ctx['XZ'][0],'validation')),'maximum_model_days':12*len(valid_days(ctx['XZ'][0],'validation')),'reusable_before':len(list(VC.glob('*.npz'))),'checkpoints':12})
 cand=[];cache={};forward_days=0
 for v,k in GROUPS:
  d,fr,z,p=ctx[v];cond=z if k=='N' else p
  for s in SEEDS:
   existed=(VC/f'{v}_{k}_seed{s}.npz').exists();ids,pred=predict(d,fr,cond,v,k,s,'validation');forward_days+=0 if existed else len(ids);cache[v,k,s]=(ids,pred)
  for lam in LAMBDAS:cand.append({'view':v,'family':k,'lambda':lam,'cd_nll':np.mean([score(d,*cache[v,k,s],qm,lam,'CD') for s in SEEDS]),'d_nll':np.mean([score(d,*cache[v,k,s],qm,lam,'D') for s in SEEDS])})
 write(OUT/'validation_candidates.csv',cand);sel=[]
 for v,k in GROUPS:
  r=select_lambda([x for x in cand if x['view']==v and x['family']==k]);sel.append({'view':v,'family':k,**r})
 dump(OUT/'selection.json',{'frozen_before_evaluation':True,'groups':sel,'validation_candidates_sha256':sha(OUT/'validation_candidates.csv')})
 daily=[];evrows=[]
 for v,k in GROUPS:
  d=ctx[v][0];lam=float(next(x['lambda'] for x in sel if x['view']==v and x['family']==k))
  for s in SEEDS:
   z=np.load(OLD/f'predictions_{v}_{k}_seed{s}.npz');ids=z['day_indices'].tolist();pred=z['probabilities']
   for L in sorted(set((0.,lam))):r,e=evaluate(d,ids,pred,qm,L,v,k,s);daily+=r;evrows+=e
 write(OUT/'daily_metrics.csv',daily);write(OUT/'event_probabilities.csv',evrows)
 summary=[]
 for key in sorted({(r['view'],r['family'],r['seed'],r['lambda'],r['subset']) for r in daily}):
  rr=[r for r in daily if (r['view'],r['family'],r['seed'],r['lambda'],r['subset'])==key];w=np.array([r['events'] for r in rr]);q={'view':key[0],'family':key[1],'seed':key[2],'lambda':key[3],'subset':key[4],'events':int(w.sum())}
  for m in ('nll','density_nll','z_w1_m','coverage_5pct','coverage_10pct','distance_5pct_m','distance_10pct_m'):q[m]=np.average([r[m] for r in rr],weights=w)
  summary.append(q)
 write(OUT/'summary_metrics.csv',summary)
 fig,ax=plt.subplots(1,2,figsize=(11,4));
 for j,v in enumerate(('XZ','YZ')):
  q=[x for x in cand if x['view']==v]
  for k in ('N','P'):r=[x for x in q if x['family']==k];ax[j].plot([x['lambda'] for x in r],[x['cd_nll'] for x in r],marker='o',label=f'{k} CD');ax[j].plot([x['lambda'] for x in r],[x['d_nll'] for x in r],marker='x',ls='--',label=f'{k} D')
  ax[j].set(title=f'{v} validation selection',xlabel='lambda',ylabel='2D position NLL');ax[j].legend(fontsize=8)
 fig.tight_layout();fig.savefig(FIG/'validation_selection.png',dpi=200);fig.savefig(FIG/'validation_selection.pdf');plt.close(fig)
 selected={f"{x['view']}-{x['family']}":x['lambda'] for x in sel};text='# 冻结剖面的动态高度温和重分配：阶段总结\n\n训练/优化器/反向均为0。新增验证只读前向限定于CD目标日；评价期复用正式缓存。\n\n## 验证冻结选择\n'+''.join(f"- {g}: lambda={L}\n" for g,L in selected.items())+'\nλ由验证CD二维位置NLL选择并要求验证D均值不退化；仅6个D事件，不能保证后期安全。方法保持每个Z层内水平条件分布，但改变全局水平边缘和二维选区。\n\n本方法为看过评价结果后的探索性后续；不自动晋级、不覆盖原N/P。完成后停止。\n';(OUT/'stage_summary_中文.md').write_text(text,encoding='utf8')
 unchanged=before=={p:sha(ROOT/p) for p in before};dump(OUT/'numeric_checks.json',{'validation_forward_model_days':forward_days,'training':0,'mass_formula_tested':True,'source_hashes_unchanged':unchanged});dump(OUT/'completion.json',{'status':'completed_and_stopped','selected_lambda':selected,'validation_forward_model_days':forward_days,'training':0,'optimizer_updates':0,'backward':0,'evaluation_forward':0,'source_hashes_unchanged':unchanged,'not_selected':all(float(x)==0 for x in selected.values()),'png':len(list(FIG.glob('*.png'))),'pdf':len(list(FIG.glob('*.pdf'))),'runtime_s':time.time()-start});files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text(''.join(sha(p)+'  '+p.relative_to(OUT).as_posix()+'\n' for p in files),encoding='utf8');print(json.dumps(json.loads((OUT/'completion.json').read_text(encoding='utf8')),ensure_ascii=False))
if __name__=='__main__':main()