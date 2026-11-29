"""XY条纹修复v2：局部门控融合唯一seed42有限训练和候选评价。"""
from __future__ import annotations
import copy,csv,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fouryear_data import build_data,LEVELS
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
import run_fouryear_xyz_projection as xp
from checkpoint_io import protocol,load
from run_fouryear_energy import seed_all
from xy_local_gated_spatial_head import make_model
from xy_cross_stripe_diagnostic import stripe_stats

OUT=ROOT/'results/xy_cross_stripe_fix_v2';CP=OUT/'checkpoints';FIG=OUT/'figures';BASE=ROOT/'results/rect5m_xyz_main/direct_xyz_seed42.pt'
DATES=('2020-03-29','2021-05-18','2022-09-25','2023-06-09','2023-09-10','2024-01-18'); BUDGETS=(.05,.1,.2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def spec(data):
 q={'task':'xy_cross_stripe_fix_v2','base_protocol':protocol(data,'direct_xyz',42),'model':'local_gated_xy_spatial_head','seed':42,'change':'local gates modulate broadcast ax/ay into a zero-initialized 3x3 residual used only by lxy; mu uses original fused; lrz uses fxz/fyz','epochs':50,'patience':8,'effective_batch':32,'microbatch':4,'lr':.001}
 q['protocol_sha256']=hashlib.sha256(json.dumps(q,sort_keys=True,ensure_ascii=False).encode()).hexdigest();return q
def terms(m,c,rec,ids):return xp.component_terms(m,c,rec,ids,4)
def train(data,c,rec,ze,agg,proto):
 seed_all(42);m=make_model(data,ze,agg,c.device);opt=torch.optim.Adam(m.parameters(),lr=.001);sc=torch.cuda.amp.GradScaler(True)
 v=terms(m,c,rec,data.splits['validation']);score=float((v['count']+v['xyz']).sum());hist=[{'epoch':0,'validation':{k:x.tolist() for k,x in v.items()},'validation_common_joint':score}];best=(score,0,copy.deepcopy(m.state_dict()));stale=0;start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
 for ep in range(1,51):
  m.train();order=xp.shuffled_ids(data.splits['train'],c.device,42+ep);seen=0;tot={k:np.zeros(4) for k in v}
  for q0 in range(0,len(order),32):
   chunk=order[q0:q0+32];opt.zero_grad(set_to_none=True)
   for j in range(0,len(chunk),4):
    ii=chunk[j:j+4];x,a,z,y,h,r=xp.sequences(c,ii)
    with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,a,z,h,r);parts=xp.loss_components(mu,lxy,lrz,y,xp.batch_events(rec,ii,c.device));loss=(parts['count']+parts['xyz']).sum()/len(chunk)
    sc.scale(loss).backward();seen+=len(ii)
    for k in tot:tot[k]+=parts[k].detach().sum(0).double().cpu().numpy()
   sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(opt);sc.update()
  v=terms(m,c,rec,data.splits['validation']);score=float((v['count']+v['xyz']).sum());hist.append({'epoch':ep,'train':{k:(x/seen).tolist() for k,x in tot.items()},'validation':{k:x.tolist() for k,x in v.items()},'validation_common_joint':score});print('epoch',ep,'joint',score,flush=True)
  if score<best[0]-1e-7:best=(score,ep,copy.deepcopy(m.state_dict()));stale=0
  else:stale+=1
  torch.save({'complete':False,'epoch':ep,'best_epoch':best[1],'state_dict':m.state_dict(),'optimizer':opt.state_dict(),'history':hist,'protocol':proto},CP/'last.pt')
  if stale>=8:break
 m.load_state_dict(best[2]);q={'complete':True,'model':'local_gated_xy_spatial_head','seed':42,'selected_epoch':best[1],'elapsed_seconds':time.perf_counter()-start,'peak_gpu_MiB':torch.cuda.max_memory_allocated()/2**20,'history':hist,'protocol':proto,'state_dict':m.state_dict()};torch.save(q,CP/'best.pt');return m,q
def summary_eval(data,rec,vol,split,name,predict):
 rows,daily,_,_=xp.evaluate_stream(data,rec,vol,split,name,42,predict)
 return [r for r in rows if r['level'] in ('C','D','C+D')],daily
def main():
 if not torch.cuda.is_available():
  raise RuntimeError('需要CUDA')
 OUT.mkdir(exist_ok=True);CP.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True);started=time.perf_counter();base_sha=sha(BASE)
 data=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);rec=xp.build_sparse_xyz(data,ze);xp.verify_sparse(data,rec,xz,yz,ze);dev=torch.device('cuda');cache=TrueProjectionCache(data,xz,yz,w,dev);vol=np.diff(ze)[:,None,None]*data.areas[None];proto=spec(data);dump(OUT/'protocol.json',proto)
 bp=CP/'best.pt'
 if bp.exists():q=torch.load(bp,map_location=dev,weights_only=False);assert q.get('complete') and q['protocol']==proto;m=make_model(data,ze,agg,dev);m.load_state_dict(q['state_dict']);mode='reused_complete'
 else:m,q=train(data,cache,rec,ze,agg,proto);mode='trained_once'
 base=xp.make_model(data,ze,agg,dev);bmeta=load(BASE,base,protocol(data,'direct_xyz',42),dev);assert sha(BASE)==base_sha
 metrics=[];daily=[]
 for name,model in [('baseline',base),('local_gated_xy',m)]:
  pred=xp.neural_predictor(model,cache,rec,dev)
  for sp in ('validation','evaluation'):a,b=summary_eval(data,rec,vol,sp,name,pred);metrics+=a;daily+=b
 write(OUT/'metrics_by_period.csv',metrics);write(OUT/'daily_evaluation.csv',daily)
 # fixed baseline-mu CD attribution.
 fixed=[];stripes=[];index=[]
 bpred=xp.neural_predictor(base,cache,rec,dev);cpred=xp.neural_predictor(m,cache,rec,dev)
 for sp in ('validation','evaluation'):
  for i in map(int,data.splits[sp]):
   bm,bp3=bpred(i);cm,cp3=cpred(i);ev=[e for e in rec[i] if e[0] in (2,3)];n=sum(e[4] for e in ev)
   for name,p3 in [('baseline',bp3),('local_gated_xy',cp3)]:
    p=(bm[2]*p3[2]+bm[3]*p3[3])/(bm[2]+bm[3]);px=p.sum(0);fixed.append({'split':sp,'date':data.days[i],'model':name,'events':n,'fixed_baseline_mu_CD_xy_nll':sum(-e[4]*np.log(max(px[e[2],e[3]],1e-300)) for e in ev)/n if n else 'NA'})
 write(OUT/'fixed_baseline_mu_attribution.csv',fixed)
 valid=data.areas>0
 for date in DATES:
  i=int(np.where(data.days==date)[0][0]);fields={}
  for name,pred in [('baseline',bpred),('local_gated_xy',cpred)]:
   mu,p=pred(i);f=mu[2]*p[2].sum(0)+mu[3]*p[3].sum(0);fields[name]=f;s=stripe_stats(np.log(np.maximum(f/f.sum(),1e-300)),valid);stripes.append({'date':date,'model':name,**s})
  vmax=max(x.max() for x in fields.values());fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
  for a0,(name,f) in zip(ax,fields.items()):a0.imshow(f,origin='lower',aspect='equal',interpolation='nearest',vmin=0,vmax=vmax,cmap='magma');a0.set_title(name)
  fig.suptitle(f'{date} C+D XY expected count; shared linear scale; nearest');png=FIG/f'{date}_XY.png';fig.savefig(png,dpi=180);fig.savefig(FIG/f'{date}_XY.pdf');plt.close(fig);index.append({'date':date,'png':png.relative_to(OUT).as_posix()})
 write(OUT/'stripe_metrics.csv',stripes);write(OUT/'figure_index.csv',index)
 # gates
 seed_all(42);a=xp.make_model(data,ze,agg,dev);seed_all(42);b=make_model(data,ze,agg,dev);init_equal=all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict());i=int(data.splits['validation'][0]);x,xz0,yz0,y,h,r=xp.sequences(cache,[i]);checks={'parameter_count':sum(p.numel() for p in m.parameters()),'same_seed_initial_state_equal':init_equal,'xy_spatial_invariance_exact':False,'xyz_mass_max_abs':0.,'baseline_sha_unchanged':sha(BASE)==base_sha,'training_runs_this_invocation':1 if mode=='trained_once' else 0,'training_runs_total':1,'optimizer_model':'Adam','old_diagnostic_rerun':False}
 with torch.inference_mode(),torch.cuda.amp.autocast(True):
  mu,lxy,lrz=m(x,xz0,yz0,h,r);_,p=xp.dense_prob(mu,lxy,lrz);checks['xyz_mass_max_abs']=float((p.sum((2,3,4))-1).abs().max())
  _,lxy2,_=m(x,xz0+torch.randn_like(xz0)*.1,yz0,h,r);checks['xz_change_affects_xy_after_training']=bool(torch.nan_to_num(lxy2-lxy).abs().max()>0)
 checks.pop('xy_spatial_invariance_exact',None)
 dump(OUT/'numeric_checks.json',checks);runtime={'status':'completed_and_stopped','mode':mode,'selected_epoch':q['selected_epoch'],'training_seconds':q['elapsed_seconds'],'total_seconds':time.perf_counter()-started,'peak_gpu_MiB':q['peak_gpu_MiB'],'gpu':torch.cuda.get_device_name(0),'training_runs_total':1};dump(OUT/'runtime.json',runtime);dump(OUT/'completion.json',{**checks,**runtime,'candidate_auto_selected':False})
 lk={(r['split'],r['model'],r['level']):r for r in metrics};lines=['# XY条纹修复v2：局部门控融合单候选对照','',f"状态：`candidate_run_completed`。唯一候选seed42一次训练，选中epoch {q['selected_epoch']}；正式基线未重训、未覆盖。三方对照与最终报告由只读收尾脚本补齐。",'', '## 结构','', '- 门控3×3卷积由fxy生成gx/gy，局部调制对齐后的XZ/YZ广播；36→8→4两层3×3卷积形成仅供XY空间头的残差。原融合总量头和XZ/YZ条件高度头不变。','- 这是门控与局部卷积的联合候选；广播张量仍存在，不能声称数学上保证无条纹，也不能把结果单独归因于门控。','', '## 候选运行结果（最终三方表见收尾报告）','', '|时期|模型|能级|XY NLL|XYZ NLL|条件高度NLL|5%/10%/20% XY覆盖|日总量MAE|','|---|---|---|---:|---:|---:|---|---:|']
 for sp in ('validation','evaluation'):
  for name in ('baseline','local_gated_xy'):
   for L in ('C','D','C+D'):
    z=lk[(sp,name,L)];lines.append(f"|{sp}|{name}|{L}|{z['xy_position_nll_per_event']:.4f}|{z['xyz_position_nll_per_event']:.4f}|{z['conditional_height_nll_per_event']:.4f}|{z['xy_coverage_5pct']:.3f}/{z['xy_coverage_10pct']:.3f}/{z['xy_coverage_20pct']:.3f}|{z['daily_mae']:.4f}|")
 lines+=['','## 边界','', '- 六日同色标nearest静态图及行/列统计用于判断可见条纹，不当作准确率。全验证与既有历史评价决定性能描述。','- 后期是已查看的历史评价，不是独立测试；D样本少。Z绝对基准、监测完整性与未知地质仍pending。','- 候选不会自动替换论文主模型；本次不追加seed或结构搜索。']
 (OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(runtime,ensure_ascii=False),flush=True)
if __name__=='__main__':main()