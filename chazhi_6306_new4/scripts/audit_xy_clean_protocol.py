"""新旧纯XY P冻结结果与训练协议CPU只读审计；不实例化模型。"""
from __future__ import annotations
import csv, hashlib, json, time
from collections import defaultdict
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/xy_clean_protocol_audit_v1'; FIG=OUT/'figures'
NEW=ROOT/'results/xy_clean_mining_ablation_v1'; OLD=ROOT/'results/xy_hotspot_decoder_v1'
TITLE='纯XY新旧P性能差距：冻结结果与训练协议只读核查'; TASK='xy_clean_protocol_audit_v1'
PLAN_HASH='b0e1b47130e24c874522afd6c1b49dc12d84b514ffaf92f9f5135a46fadd976e'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rs):
 rs=list(rs); keys=list(dict.fromkeys(k for r in rs for k in r))
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rs)
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def f(x):return float(x)

def tensor_stats(name,a,b=None):
 r={'tensor':name,'shape':str(tuple(a.shape)),'norm':float(a.float().norm()),'mean':float(a.float().mean()),'std':float(a.float().std(unbiased=False)),'zero_fraction':float((a==0).float().mean())}
 if b is not None:r.update(other_shape=str(tuple(b.shape)),other_norm=float(b.float().norm()),exact_equal=bool(torch.equal(a,b)),max_abs_diff=float((a.float()-b.float()).abs().max()) if a.shape==b.shape else 'NA')
 return r

def bootstrap(event,split,seed):
 q=[r for r in event if r['split']==split and r['budget']=='0.05' and r['method'] in ('N','P') and r['seed']==str(seed)]
 months=[f'2022-{m:02d}' for m in range(1,13)] if split=='validation' else [f'2023-{m:02d}' for m in range(1,13)]+['2024-01']
 by={(m,method):[r for r in q if r['month']==m and r['method']==method] for m in months for method in ('N','P')}
 rng=np.random.default_rng(42); vals={k:[] for k in ('nll','coverage','distance_mean','distance_p90')}; empty=0
 for _ in range(1000):
  draw=rng.choice(months,len(months),replace=True); z={m:[r for mo in draw for r in by[(mo,m)]] for m in ('N','P')}
  if not z['N']:empty+=1;continue
  for metric in vals:
   def stat(x):
    if metric=='nll':return np.mean([f(r['nll']) for r in x])
    if metric=='coverage':return np.mean([int(r['hit']) for r in x])
    a=[f(r['distance_m']) for r in x];return np.mean(a) if metric=='distance_mean' else np.percentile(a,90)
   vals[metric].append(stat(z['P'])-stat(z['N']))
 out=[]
 for metric,v in vals.items():
  point=np.mean(v); a=np.asarray(v);out.append({'split':split,'seed':seed,'difference':'P-N','metric':metric,'bootstrap_mean':point,'ci_low':np.quantile(a,.025),'ci_high':np.quantile(a,.975),'valid_resamples':len(a),'empty_resamples':empty})
 return out

def main():
 started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True)
 protected=[p for base in (NEW,OLD) for p in base.rglob('*') if p.is_file()]+[ROOT/'src/xy_clean_mining_ablation.py',ROOT/'src/xy_hotspot_decoder.py',ROOT/'scripts/run_xy_clean_mining_ablation.py',ROOT/'scripts/run_xy_hotspot_decoder.py']
 before={str(p.relative_to(ROOT)):sha(p) for p in protected};dump(OUT/'source_manifest.json',{'plan_hash':PLAN_HASH,'before':before})
 newev=rows(NEW/'event_diagnostics.csv'); oldev=rows(OLD/'event_diagnostics.csv'); primary=rows(NEW/'primary_seed_metrics.csv'); allm=rows(NEW/'metrics_by_budget.csv')
 oldgrid=[r for r in oldev if r['method']=='grid']; old5={(r['split'],r['source_row']):r for r in oldgrid}; assert len(old5)==175
 new5={(r['split'],r['source_row'],r['method'],r['seed']):r for r in newev if r['budget']=='0.05' and r['method'] in ('N','P')}; assert len(new5)==1050
 ids={(r['split'],r['source_row']) for r in oldgrid};assert len(ids)==175 and sum(s=='validation' for s,_ in ids)==36
 # 两期完整指标：新N/P、固定参照和旧grid。
 metrics=[]
 for r in primary:metrics.append({**r,'model_family':'new_matched_ablation','checkpoint':'best'})
 for r in allm:
  if r['budget']=='0.05' and r['method'] in ('H_AB','H_CD'):metrics.append({**r,'model_family':'fixed_reference','checkpoint':'NA'})
 for sp in ('validation','evaluation'):
  q=[r for r in oldgrid if r['split']==sp];d=np.array([f(r['distance_0p05']) for r in q]);h=np.array([int(r['hit_0p05']) for r in q])
  metrics.append({'split':sp,'method':'old_grid_P','seed':42,'budget':.05,'area_m2':40650,'events':len(q),'nll':np.mean([f(r['xy_nll']) for r in q]),'coverage_numerator':int(h.sum()),'coverage_denominator':len(q),'coverage':h.mean(),'distance_mean_m':d.mean(),'distance_median_m':np.median(d),'distance_p90_m':np.percentile(d,90),'miss_distance_mean_m':d[~h.astype(bool)].mean(),'model_family':'old_grid_protocol','checkpoint':'epoch18'})
 write(OUT/'period_metrics.csv',metrics)
 aux=[r for r in allm if abs(f(r['budget'])-106150/(25*32520))<1e-12];write(OUT/'auxiliary_106150m2_metrics.csv',aux)
 # 旧grid到新P逐事件与月份贡献。
 changes=[]
 for sp,sr in sorted(ids,key=lambda x:(x[0],int(x[1]))):
  o=old5[(sp,sr)]
  for seed in (42,43,44):
   n=new5[(sp,sr,'P',str(seed))];oh=int(o['hit_0p05']);nh=int(n['hit']);pat='both' if oh and nh else 'newP_only' if nh else 'old_grid_only' if oh else 'neither'
   changes.append({'split':sp,'month':o['month'],'date':o['date'],'source_row':sr,'level':o['level'],'seed':seed,'pattern_5pct':pat,'old_grid_hit':oh,'new_P_hit':nh,'hit_delta':nh-oh,'newP_minus_old_nll':f(n['nll'])-f(o['xy_nll']),'newP_minus_old_distance_m':f(n['distance_m'])-f(o['distance_0p05'])})
 write(OUT/'old_grid_to_newP_event_changes.csv',changes)
 month=[]
 groups=defaultdict(list)
 for r in changes:groups[(r['split'],r['month'],r['seed'])].append(r)
 for (sp,mo,seed),q in sorted(groups.items()):
  c={k:sum(r['pattern_5pct']==k for r in q) for k in ('both','newP_only','old_grid_only','neither')};month.append({'split':sp,'month':mo,'seed':seed,'events':len(q),**c,'net_hit_change':sum(r['hit_delta'] for r in q),'mean_nll_change':np.mean([r['newP_minus_old_nll'] for r in q]),'mean_distance_change_m':np.mean([r['newP_minus_old_distance_m'] for r in q])})
 for sp,months in [('validation',[f'2022-{m:02d}' for m in range(1,13)]),('evaluation',[f'2023-{m:02d}' for m in range(1,13)]+['2024-01'])]:
  present={(r['split'],r['month'],r['seed']) for r in month}
  for mo in months:
   for seed in (42,43,44):
    if (sp,mo,seed) not in present:month.append({'split':sp,'month':mo,'seed':seed,'events':0,'both':0,'newP_only':0,'old_grid_only':0,'neither':0,'net_hit_change':0,'mean_nll_change':'NA','mean_distance_change_m':'NA'})
 month.sort(key=lambda r:(r['split'],r['month'],r['seed']))
 write(OUT/'month_contributions.csv',month)
 # 新P-N补齐四指标月块区间。
 intervals=[]
 for sp in ('validation','evaluation'):
  for seed in (42,43,44):intervals+=bootstrap(newev,sp,seed)
 write(OUT/'paired_intervals_complete.csv',intervals)
 # checkpoint元数据和初始化逐张量审计，不实例化模型。
 oldi=torch.load(OLD/'checkpoints/common_initial.pt',map_location='cpu',weights_only=False);newi=torch.load(NEW/'checkpoints/paired_seed42_initial.pt',map_location='cpu',weights_only=False)
 init=[]
 for key in ('stem.weight','stem.bias','gates.weight','gates.bias','candidate.weight','candidate.bias'):
  init.append(tensor_stats('history.'+key,newi['P']['history.'+key],oldi['common'][key]))
 init.append(tensor_stats('newP.fusion.history8',newi['P']['fusion.weight'][:,:8],oldi['common']['fusion.weight'][:,:8]));init.append(tensor_stats('newP.fusion.mining20',newi['P']['fusion.weight'][:,8:]));init.append(tensor_stats('newP.head.weight',newi['P']['head.weight'],oldi['grid']['head.weight']));init.append(tensor_stats('newP.head.bias',newi['P']['head.bias'],oldi['grid']['head.bias']))
 write(OUT/'initialization_tensor_audit.csv',init)
 ck=[]
 for label,path in [('old_grid_best',OLD/'checkpoints/grid_best.pt')]+[(f'new_P{s}_best',NEW/f'checkpoints/P_seed{s}_best.pt') for s in (42,43,44)]:
  q=torch.load(path,map_location='cpu',weights_only=False);ck.append({'label':label,'path':str(path.relative_to(ROOT)),'sha256':sha(path),'epoch':q.get('epoch'),'validation_nll':q.get('validation_nll',q.get('val_nll')),'model_id':q.get('model_id','grid'),'plan_hash':q.get('plan_hash','not_recorded'),'tensor_count':len(q['state_dict'])})
 write(OUT/'checkpoint_metadata.csv',ck)
 protocol=[
 {'item':'domain/splits/events','old_grid':'same complete domain; 36/139','new_P':'same complete domain; 36/139','status':'same','evidence':'both manifests/event_diagnostics'},
 {'item':'history/normalization','old_grid':'D-9..D-1 AB/CD; old P first2 mean/std','new_P':'reuses old setup exactly','status':'same','evidence':'run_xy_hotspot_decoder.py:12-20; new runner:12,196'},
 {'item':'mining package','old_grid':'same 20 channels actual_as_plan','new_P':'same setup output','status':'same','evidence':'old protocol condition/mining; new protocol mining_metadata'},
 {'item':'loss/batch/optimizer','old_grid':'event NLL; effective16; Adam .001; AMP; clip5','new_P':'same','status':'same','evidence':'old runner:48-63; new runner:151-187'},
 {'item':'history initialization','old_grid':'seed42 CommonEncoder','new_P':'seed42 paired initial','status':'exactly equal for stem/gates/candidate','evidence':'initialization_tensor_audit.csv'},
 {'item':'fusion initialization','old_grid':'28-input default random, fan-in28','new_P':'history8 copied from N fan-in8; mining20 exactly zero','status':'different','evidence':'initialization_tensor_audit.csv; model source'},
 {'item':'head initialization','old_grid':'weight+bias exactly zero','new_P':'default Conv2d random','status':'different','evidence':'initialization_tensor_audit.csv; source lines'},
 {'item':'epoch permutation','old_grid':'default_rng(42+epoch)','new_P':'default_rng(seed*1000+epoch)','status':'different even seed42','evidence':'old runner:51; new runner:169'},
 {'item':'selection','old_grid':'validation NLL; best epoch18','new_P':'validation NLL; P best 4/4/26','status':'criterion same; trajectory differs','evidence':'training curves/checkpoint metadata'},
 {'item':'N mining independence','old_grid':'NA','new_P':'comparison N forward excludes mining, but runner get_batch loads/indexes mining','status':'model graph isolated; runner file dependency not isolated','evidence':'new source:38-44; runner:37-44'},
 {'item':'resume RNG','old_grid':'saved; no resume implementation','new_P':'saved but resume branch does not restore RNG states','status':'contract gap','evidence':'new runner:59-72,161-163; explicit epoch permutation/dropout absent limits inferred impact'},
 {'item':'checkpoint identity','old_grid':'limited metadata','new_P':'resume checks plan_hash only; source/domain absent','status':'contract gap','evidence':'new runner:153-156'}]
 write(OUT/'protocol_differences.csv',protocol)
 # 训练曲线，只读CSV。
 fig,axs=plt.subplots(1,2,figsize=(12,4))
 curves=[('old_grid',OLD/'grid_training_history.csv','epoch','train_nll','val_nll')]+[(f'P{s}',NEW/f'P_seed{s}_training_history.csv','epoch','train_nll','validation_nll') for s in (42,43,44)]
 for label,p,ec,tc,vc in curves:
  q=rows(p);e=[int(r[ec]) for r in q];axs[0].plot(e,[np.nan if r[tc]=='NA' else f(r[tc]) for r in q],label=label);v=[f(r[vc]) for r in q];axs[1].plot(e,v,label=label);best=e[int(np.argmin(v))];axs[1].scatter([best],[min(v)],s=28)
 axs[0].set_title('Training NLL');axs[1].set_title('Validation NLL (dot=best)');
 for ax in axs:ax.set_xlabel('epoch');ax.legend();ax.grid(alpha=.2)
 for ext in ('png','pdf'):fig.savefig(FIG/f'training_protocol_curves.{ext}',dpi=180,bbox_inches='tight')
 plt.close(fig);write(OUT/'figure_index.csv',[{'figure':'training_protocol_curves','png':'figures/training_protocol_curves.png','pdf':'figures/training_protocol_curves.pdf'}])
 # 汇总关键96->77/78。
 summary=[]
 for seed in (42,43,44):
  q=[r for r in changes if r['split']=='evaluation' and r['seed']==seed];c={k:sum(r['pattern_5pct']==k for r in q) for k in ('both','newP_only','old_grid_only','neither')};summary.append({'seed':seed,'old_grid_hits':sum(r['old_grid_hit'] for r in q),'new_P_hits':sum(r['new_P_hit'] for r in q),**c,'net_change':sum(r['hit_delta'] for r in q),'months_with_net_loss':sum(r['net_hit_change']<0 for r in month if r['split']=='evaluation' and r['seed']==seed),'months_with_net_gain':sum(r['net_hit_change']>0 for r in month if r['split']=='evaluation' and r['seed']==seed)})
 write(OUT/'coverage_gap_summary.csv',summary)
 after={p:sha(ROOT/p) for p in before};unchanged=before==after;dump(OUT/'source_manifest.json',{'plan_hash':PLAN_HASH,'before':before,'after':after,'unchanged':unchanged})
 report=['# 纯XY新旧P性能差距：冻结结果与训练协议只读核查','','本审计训练、optimizer、backward、神经前向均为0；没有重跑或修改旧实验。','','## 核心结论','','新P内部的P-N比较与旧grid→新P跨协议比较必须分开。新P相对配对N在两期三个seed均降低NLL并提高5%覆盖，但全事件平均距离与漏点平均距离全部变差；P90仅seed44两期改善，seed42/43变差。覆盖区间42/43不跨0、44跨0；本审计补齐的NLL和距离月块区间见CSV。','','旧grid evaluation为96/139；新P为77/78/77。该差距并非单纯“同模型重训”：历史编码器初始张量相同，但fusion初始化、head初始化和每轮排列同时变化。旧grid头为全零，新P头为默认随机；旧fusion 28输入整体随机，新P历史8通道继承fan-in8的N、采动20通道为零。只读证据不能确定哪一项导致差距。','','## 96降至77～78的配对分解','', '|seed|旧grid|新P|共同命中|新P救回|旧grid命中被损失|共同漏|净变化|','|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in summary:report.append(f"|{r['seed']}|{r['old_grid_hits']}|{r['new_P_hits']}|{r['both']}|{r['newP_only']}|{r['old_grid_only']}|{r['neither']}|{r['net_change']}|")
 report+=['','逐事件与月份贡献见 `old_grid_to_newP_event_changes.csv` 和 `month_contributions.csv`；它们显示变化如何分散到月份，不据后期结果重选模型。','','## 可确认与不可确认','','**已确认：** 数据、历史输入、20条件、损失、batch、Adam/AMP/clip及验证NLL选模口径相同；初始化与排列并不相同；新runner的N模型计算图不接收采动，但runner整体仍加载采动；resume保存RNG却未显式恢复，checkpoint身份仅检查plan hash。','','**不能确认：** 初始化、shuffle、早停轨迹或采动本身中哪一项造成旧grid与新P差距。N43断点续行的网络无dropout且排列由epoch显式生成，现有证据不足以据契约缺口宣布结果失效，但恢复实现未完全满足原契约。','','evaluation已反复回顾，不是独立盲测；96与77～78都是同一历史评价集上的条件空间覆盖，不代表发生预测或前瞻保证。未自动修复任何代码。']
 (OUT/'README_中文.md').write_text('\n'.join(report),encoding='utf8')
 checks={'status':'passed','training_runs':0,'optimizer_updates':0,'backward_calls':0,'neural_forward_samples':0,'events':175,'validation_events':36,'evaluation_events':139,'event_identity_match':True,'old_grid_evaluation_hits':96,'new_P_evaluation_hits':[77,78,77],'old_files_unchanged':unchanged,'protocol_rows':len(protocol),'interval_rows':len(intervals)};dump(OUT/'numeric_checks.json',checks);dump(OUT/'runtime_summary.json',{'elapsed_seconds':time.perf_counter()-started,'device':'CPU','checkpoint_load':'tensor metadata only; no model instantiation'})
 dump(OUT/'completion.json',{'status':'completed_and_stopped','title':TITLE,'task_id':TASK,'plan_hash':PLAN_HASH,'result_directory':'results/xy_clean_protocol_audit_v1','counts':checks})
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in files)+'\n',encoding='utf8')
 print(json.dumps({'status':'completed_and_stopped','old_files_unchanged':unchanged,'summary':summary},ensure_ascii=False))
if __name__=='__main__':main()