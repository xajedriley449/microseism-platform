"""XZ/YZ无采动六次匹配训练、P/N重评与170号孔层序代理恢复。"""
from __future__ import annotations
import argparse,csv,hashlib,json,sys,time,os,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,torch
import run_vertical_projection_baseline as b
from vertical_projection_baseline import *
from vertical_mining_ablation import *

TASK='vertical_mining_ablation_v1';OUT=ROOT/'results'/TASK;CK=OUT/'checkpoints';FIG=OUT/'figures';OLD=ROOT/'results/vertical_projection_baseline_v1'
SEEDS=(42,43,44);RUNS=tuple((v,s) for v in VIEWS for s in SEEDS);CURRENT_PLAN_SHA=sha256(ROOT/'.ai-bridge/current-plan.md')
_existing=next(CK.glob('*_last.pt'),None);PLAN_SHA=torch.load(_existing,map_location='cpu',weights_only=False)['plan_hash'] if _existing else CURRENT_PLAN_SHA
def dump(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def write(p,rows):
 rows=list(rows);Path(p).parent.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r));f=Path(p).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows);f.close()
def retry_atom(q,p):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(q,t)
 for k in range(8):
  try:os.replace(t,p);return
  except PermissionError:
   if k==7:raise
   time.sleep(.2*2**k)
def configure_base():b.TASK=TASK;b.OUT=OUT;b.CK=CK;b.FIG=FIG;b.PLAN_SHA=PLAN_SHA;b.atom=retry_atom
def setup(view):
 d=load_projection_data(view);frames,mean,std=history_frames(d);mining=matched_zero_conditions((len(d.days),20,len(d.z_edges)-1,len(d.horizontal_edges)-1))
 hs={'task_id':TASK,'plan_hash':PLAN_SHA,'view':view,'source_hash':d.source_hash,'domain_hash':d.domain_hash,'feature_hash':hashlib.sha256(frames.tobytes()).hexdigest(),'mining_hash':hashlib.sha256(mining.tobytes()).hexdigest(),'protocol_hash':b.protocol_hash(d,frames,mining)}
 return d,frames,mining,mean,std,hs
def protected():
 ps=[ROOT/'data/source/events_local.csv',ROOT/'config/domain.json',ROOT/'stratified_count_reconstruction/profile_excerpt.csv',ROOT/'data/reference/canonical_profiles.csv',ROOT/'src/vertical_projection_baseline.py',ROOT/'scripts/run_vertical_projection_baseline.py']+sorted((OLD/'checkpoints').glob('*.pt'))
 return {str(p.relative_to(ROOT)):sha256(p) for p in ps}
def preflight(ctx):
 old={(r['view'],int(r['seed'])):r for r in csv.DictReader((OLD/'initialization_manifest.csv').open(encoding='utf-8-sig'))};checks=[];manifest=[]
 for v,c in ctx.items():
  d,frames,zero,_,_,_=c
  assert not zero.any() and zero.shape[1]==20 and len(valid_days(d,'train'))==164
  assert sum(int(d.counts[i,2:4].sum()) for i in valid_days(d,'train'))==515
  assert sum(int(d.counts[i,2:4].sum()) for i in valid_days(d,'validation'))==36
  assert sum(int(d.counts[i,2:4].sum()) for i in valid_days(d,'evaluation'))==139
  for s in SEEDS:
   m=b.initial(v,s);h=state_sha256(m.state_dict());assert h==old[(v,s)]['initial_state_sha256'];assert sum(p.numel() for p in m.parameters())==7697
   manifest.append({'view':v,'seed':s,'initial_state_sha256':h,'old_initial_state_sha256':old[(v,s)]['initial_state_sha256'],'match':1,'parameters':7697});checks.append({'view':v,'seed':s,'initial_match':True,'zero_condition_nonzero':0})
 assert event_keys(ctx['XZ'][0],'evaluation')==event_keys(ctx['YZ'][0],'evaluation')
 write(OUT/'initialization_manifest.csv',manifest);dump(OUT/'protocol.json',{'task_id':TASK,'frozen_training_plan_sha256':PLAN_SHA,'current_addendum_plan_sha256':CURRENT_PLAN_SHA,'paired_parent':'vertical_projection_baseline_v1','formal_training_runs':6,'old_P_retraining_runs':0,'views':VIEWS,'seeds':SEEDS,'only_input_change':'all 20 mining channels are exactly zero; no mining source is read','architecture_parameters':7697,'history':'same D-9..D-1 AB/CD frames and train-only normalization','training':'identical parent arithmetic: Adam .001, batch16, AMP, clip5, max50, patience8, seed+epoch order','evaluation':'same frozen validation/evaluation events; P and N regenerated from frozen best; corrected center-mass Z W1','z_w1_primary':'sum(abs(CDFdiff[:-1])*diff(z_cell_centers)); independently checked with scipy.stats.wasserstein_distance','geology':'borehole170_horizontal_proxy; static L06-L20 only; no event reconstruction/target layer counts'});dump(OUT/'preflight.json',{'status':'passed','formal_training_runs_started':0,'checks':checks,'train_days':164,'train_events':515,'validation_events':36,'evaluation_events':139,'mining_source_reads_for_N':0})
def predict(d,frames,zero,v,s,kind,ids_override=None):
 cp=(CK if kind=='N' else OLD/'checkpoints')/f'{v}_seed{s}_best.pt';q=torch.load(cp,map_location='cpu',weights_only=False);m=VerticalProjectionModel().cuda().eval();m.load_state_dict(q['state_dict']);ids=valid_days(d,'evaluation') if ids_override is None else list(ids_override);out=[];la=torch.as_tensor(np.log(d.cell_areas),device='cuda',dtype=torch.float32)
 cond=zero if kind=='N' else None
 if kind=='P':
  from xy_clean_legacy_protocol import load_history_data,build_mining_conditions
  xy=load_history_data();mine,_,_=build_mining_conditions(xy);cond=project_mining_conditions(mine,v,len(d.z_edges)-1)
 with torch.inference_mode():
  for a in range(0,len(ids),16):
   x,_,c=b.batch(frames,d.counts[:,2:4].sum(1),cond,ids[a:a+16],'cuda')
   with torch.autocast(device_type='cuda',dtype=torch.float16):out.extend(m(x,c,la).exp().cpu().numpy())
 return ids,np.asarray(out),q
def eval_rows(d,ids,preds,method,seed):
 rows=b.evaluate_method(d,ids,preds,method,seed)
 for r,i,p in zip(rows,[i for i in ids for _ in [0]],preds):pass
 # evaluate_method expands C/D/CD; replace legacy W1 by center-mass W1 per row.
 k=0
 for i,p in zip(ids,preds):
  for subset,lev in [('C',(2,)),('D',(3,)),('CD',(2,3))]:
   t=d.counts[i,list(lev)].sum(0,dtype=np.int64)
   if not t.sum():continue
   rows[k]['z_w1_legacy_m']=rows[k]['z_w1_m'];rows[k]['z_w1_center_m']=z_w1_center(p.sum(1),t.sum(1),d.z_edges);k+=1
 return rows
def geology(ctx):
 G=OUT/'geology';G.mkdir(parents=True,exist_ok=True);layers=load_borehole170_layers();write(G/'source_inventory.csv',[{**x,'source_file':'stratified_count_reconstruction/profile_excerpt.csv','proxy_role':'borehole170_horizontal_proxy','assumed_extension':True} for x in layers])
 interfaces={}
 for v,c in ctx.items():
  d=c[0];f=borehole170_proxy(d.z_edges,d.horizontal_edges,layers);p=G/f'{v}_borehole170_horizontal_proxy.npz';np.savez_compressed(p,fractions=f,z_edges=d.z_edges,horizontal_edges=d.horizontal_edges,channels=np.array([x['layer'] for x in layers]+['unknown']),source_supported=np.zeros(len(d.horizontal_edges)-1,dtype=np.uint8),assumed_extension=np.ones(len(d.horizontal_edges)-1,dtype=np.uint8));interfaces[v]={'shape':list(f.shape),'sum_error':float(abs(f.sum(0)-1).max()),'unknown_fraction':float(f[-1].mean()),'source_xy_location_known':False,'sha256':sha256(p)}
 text='# 岩层来源追踪与恢复\n\n- `170`是单个钻孔编号，不是170个孔。静态L06–L20来自`profile_excerpt.csv`，其DXF源SHA为`543161...`，canonical快照SHA为`63b5...`。\n- 原重构读取该层序并把它水平延伸；重构中的目标日层计数、事件位置和输出场均未进入本轮预测。\n- 本接口名为`borehole170_horizontal_proxy`：按真实Z格与层段厚度交叠，L19的0.61m薄层保留；层序外为unknown。水平广播是条件情景假设，不是多孔三维插值或实测全域地质。\n- 另有8孔条件粗模型，但`is_observed_3d_truth=false`且Z基准未核验，故未替代本明确代理。微震—地质Z基准仍pending。\n- 下一轮若获授权，应以同通道数高度分箱/高度编码作对照，区分层序信息和单纯Z位置；本轮不训练地质模型。\n';(G/'source_trace_中文.md').write_text(text,encoding='utf8');dump(G/'interface_manifest.json',{'status':'restored_conditional_proxy','interfaces':interfaces,'not_used_for_training':True});return interfaces
def finalize(ctx):
 daily=[];runs=[];cache={}
 for v,c in ctx.items():
  d,frames,zero,*_=c
  for s in SEEDS:
   for kind in ('N','P'):
    ids,p,q=predict(d,frames,zero,v,s,kind);daily+=eval_rows(d,ids,p,kind,s);cache[(v,kind,s)]=(ids,p);np.savez_compressed(OUT/f'predictions_{v}_{kind}_seed{s}.npz',day_indices=np.asarray(ids),days=np.asarray([d.days[i] for i in ids]),probabilities=p)
   last=torch.load(CK/f'{v}_seed{s}_last.pt',map_location='cpu',weights_only=False);runs.append({'view':v,'seed':s,'best_epoch':last['best_epoch'],'last_epoch':last['epoch']-1,'optimizer_steps':last['optimizer_steps'],'training_complete':last['training_complete']})
 write(OUT/'daily_metrics.csv',daily);write(OUT/'training_runs.csv',runs)
 summary=[]
 for key in sorted({(r['view'],r['method'],str(r['seed']),r['subset']) for r in daily}):
  rr=[r for r in daily if (r['view'],r['method'],str(r['seed']),r['subset'])==key];w=np.array([r['events'] for r in rr],float);q={'view':key[0],'method':key[1],'seed':key[2],'subset':key[3],'events':int(w.sum())}
  for m in ('nll','density_nll','z_nll','z_density_nll','z_w1_legacy_m','z_w1_center_m','coverage_1pct','coverage_5pct','coverage_10pct','distance_1pct_m','distance_5pct_m','distance_10pct_m'):q[m]=float(np.average([r[m] for r in rr],weights=w))
  summary.append(q)
 write(OUT/'summary_metrics.csv',summary);pairs=[]
 for v in VIEWS:
  for s in SEEDS:
   for sp in ('C','D','CD'):
    n=next(r for r in summary if r['view']==v and r['method']=='N' and r['seed']==str(s) and r['subset']==sp);p=next(r for r in summary if r['view']==v and r['method']=='P' and r['seed']==str(s) and r['subset']==sp);pairs.append({'view':v,'seed':s,'subset':sp,**{f'P_minus_N_{m}':p[m]-n[m] for m in ('nll','z_nll','z_w1_center_m','coverage_5pct','distance_5pct_m')}})
 write(OUT/'paired_summary.csv',pairs);FIG.mkdir(parents=True,exist_ok=True)
 fig,ax=plt.subplots(1,2,figsize=(11,4));
 for a,v in zip(ax,VIEWS):
  q=[r for r in pairs if r['view']==v and r['subset']=='CD'];x=np.arange(3);a.bar(x-.18,[r['P_minus_N_nll'] for r in q],.36,label='NLL P-N');a.bar(x+.18,[r['P_minus_N_coverage_5pct'] for r in q],.36,label='5%覆盖 P-N');a.axhline(0,color='k',lw=.6);a.set(xticks=x,xticklabels=SEEDS,title=v);a.legend(fontsize=8)
 fig.tight_layout();fig.savefig(FIG/'paired_metrics.png',dpi=200);fig.savefig(FIG/'paired_metrics.pdf');plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(11,4));
 for a,v in zip(ax,VIEWS):
  q=[r for r in summary if r['view']==v and r['subset']=='CD'];a.bar(range(len(q)),[r['z_w1_center_m'] for r in q]);a.set(xticks=range(len(q)),title=f'{v} corrected center W1',ylabel='m');a.set_xticklabels([f"{r['method']}{r['seed']}" for r in q],rotation=45,ha='right')
 fig.tight_layout();fig.savefig(FIG/'corrected_z_w1.png',dpi=200);fig.savefig(FIG/'corrected_z_w1.pdf');plt.close(fig)
 geo=geology(ctx);best={v:{k:np.mean([r[k] for r in pairs if r['view']==v and r['subset']=='CD']) for k in ('P_minus_N_nll','P_minus_N_coverage_5pct','P_minus_N_z_w1_center_m')} for v in VIEWS}
 text='# XZ/YZ无采动匹配补充与岩层来源恢复\n\n严格新增六次N训练（XZ/YZ×42/43/44），旧P仅冻结前向、重训0。N与P结构、7697参数、初态、历史、标签、训练顺序和选模相同；唯一输入差异为N的20采动通道恒零，N训练路径未读取采动源。零通道对应权重无数据梯度，因此不夸称有效容量完全相同。\n\n## 配对结果（P-N，三seed均值）\n'
 for v in VIEWS:text+=f"- {v}: CD NLL差={best[v]['P_minus_N_nll']:+.6f}；5%覆盖差={best[v]['P_minus_N_coverage_5pct']:+.4f}；修正Z中心W1差={best[v]['P_minus_N_z_w1_center_m']:+.3f}m。逐seed/C/D见paired_summary.csv。\n"
 text+='\n主W1现把质量放在非等厚Z格中心，并由SciPy加权Wasserstein独立核验；旧边缘积分值仅以legacy列保留，未覆盖旧报告。\n\n岩层接口恢复为170号单孔L06–L20水平条件情景代理，逐格守恒、薄层保留、域外unknown；不是实测全域三维地质，也未使用目标日事件重构。详见geology/source_trace_中文.md。\n\n完成后停止；未训练地质模型、未融合XY、未增加seed或搜索。\n';(OUT/'stage_summary_中文.md').write_text(text,encoding='utf8')
 dump(OUT/'numeric_checks.json',{'six_N_runs':len(runs),'all_complete':all(r['training_complete'] for r in runs),'old_P_retraining_runs':0,'daily_rows':len(daily),'summary_rows':len(summary),'geology':geo,'protected_unchanged':protected()==json.loads((OUT/'protected_before.json').read_text(encoding='utf8'))});dump(OUT/'completion.json',{'status':'completed_and_stopped','formal_N_training_runs':6,'old_P_retraining_runs':0,'runs':runs,'paired_mean':best,'geology_status':'restored_conditional_proxy','figures':len(list(FIG.glob('*.png')))})
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--finalize-only',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);configure_base()
 if not (OUT/'protected_before.json').exists():dump(OUT/'protected_before.json',protected())
 ctx={v:setup(v) for v in VIEWS};preflight(ctx)
 if a.preflight:print(json.dumps({'status':'preflight_passed','training_runs_started':0}));return
 if not a.finalize_only:
  for v,s in RUNS:b.train(v,s,*ctx[v][:3],ctx[v][5])
 finalize(ctx);print(json.dumps({'status':'completed_and_stopped','output':str(OUT)},ensure_ascii=False))
if __name__=='__main__':main()