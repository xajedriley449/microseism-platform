"""170孔地层边界感知核有限对照；CPU、无训练、无checkpoint。"""
import argparse,csv,json,hashlib,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import gammaln
from scipy.stats import poisson
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from domain_data import build_data
from run_fouryear_xyz_projection import build_sparse_xyz,kde_train_mean,kde_probability
from kde_borehole170 import load_layers,assign_layer
from mining_rate_recomposition import load_frozen_rates
from stratified_kernel import StratifiedKDE,soft_label
from thesis_plot_style import configure_thesis_style,FULL_WIDTH_CM,CM,save_figure
OUT=ROOT/'results/stratified_kernel_pilot';CACHE=OUT/'cache';FIG=OUT/'paper_figures';RATE=ROOT/'results/mining_conditioned_kde/count_daily_predictions.csv';TAUS=(1.,.5,.25);GROUPS=(('A',(0,)),('B',(1,)),('C',(2,)),('D',(3,)),('C+D',(2,3)))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,rows):
 rows=list(rows);p.parent.mkdir(parents=True,exist_ok=True);fs=[]
 for r in rows:
  for k in r:
   if k not in fs:fs.append(k)
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fs);w.writeheader();w.writerows(rows)
def atomic(p,q):p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(q,ensure_ascii=False),encoding='utf8');t.replace(p)
def cache_write(p,q,proto):atomic(p,{'protocol_sha256':proto['protocol_sha256'],'payload':q})
def cache_read(p,proto):
 q=json.loads(p.read_text(encoding='utf8'))
 if q.get('protocol_sha256')!=proto['protocol_sha256']:raise RuntimeError(f'缓存签名不匹配: {p}')
 return q['payload']
def protected():
 fs=[ROOT/'config/domain.json',ROOT/'data/source/events_local.csv',ROOT/'data/reference/canonical_profiles.csv',RATE,ROOT/'src/kde_borehole170.py',ROOT/'src/kde_prior_attribution.py',ROOT/'src/mining_rate_recomposition.py']
 return {str(x.relative_to(ROOT)):sha(x) for x in fs}
def protocol():
 q={'version':'stratified_kernel_pilot_normalization_fix_v3','algorithm_sha256':sha(ROOT/'src/stratified_kernel.py'),'runner_sha256':sha(Path(__file__)),'domain':'complete_rect5m','xy_bandwidth_m':80,'z_bandwidth_m':10,'truncate':4,'background':.01,'recent':'D-9..D-1','train_prior':'training sample-day mean','rates':'frozen T1','cache_block_days':50,'candidates':{'G':[1,.5,.25],'R':[1,.5,.25],'G_hard':[0]},'selection':{'split':'validation','metric':'C+D conditional_height_nll/event','tie':'difference<1e-10 choose larger tau'},'bootstrap':{'block_days':14,'repeats':1000,'seed':6306},'labels':['2023-06-09','nearest-boundary deterministic second date'],'training':False,'source_sha256':'5318666420a577d67e58c3525f3fd8043fdd03efd5570e8711600d04ce763108','profile_sha256':'63b5a0b974a2421cec84d98727ee924888b6be2310309b3172e307cfa7601833'};q['protocol_sha256']=hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest();return q
def setup():
 d=build_data();assert d.metadata['selected_events']==13332 and d.metadata['source_sha256']==protocol()['source_sha256'];assert sha(ROOT/'data/reference/canonical_profiles.csv')==protocol()['profile_sha256'];rec=build_sparse_xyz(d,d.z_edges);L=load_layers();k=StratifiedKDE(d,rec,L,d.splits['train']);rates=load_frozen_rates(RATE,d.days,d.splits);return d,rec,L,k,rates
def config_name(s,t):return 'K0' if t==1 else f'{s}_{str(t).replace(".","p")}'
def evaluate(state,split,configs,ids=None):
 d,rec,L,k,rates=state;ids=list(map(int,d.splits[split] if ids is None else ids));daily=[];layers=[];transfer_sum=defaultdict(float);D=[];t0=last=time.perf_counter()
 for pos,i in enumerate(ids):
  targets=sorted({(e[1],e[2],e[3]) for e in d.events[i]});idx={v:j for j,v in enumerate(targets)};actual=np.zeros((4,15),int)
  for e in d.events[i]:actual[e[0],assign_layer(e[8],L)]+=e[4]
  for scheme,tau,name in configs:
   lev=[k.sparse_level(i,g,scheme,tau,targets) for g in range(4)];mu=rates[(i,'T1')]
   for label,gs in GROUPS:
    rate=mu[list(gs)].sum();nat=sum(mu[g]*lev[g][2] for g in gs)/rate;vox=sum(mu[g]*lev[g][3] for g in gs)/rate;ev=[e for e in d.events[i] if e[0] in gs];xyz=xy=ln=0.
    for e in ev:
     j=idx[(e[1],e[2],e[3])];p=sum(mu[g]*lev[g][0][j] for g in gs)/rate;px=sum(mu[g]*lev[g][1][j] for g in gs)/rate;xyz-=e[4]*np.log(p);xy-=e[4]*np.log(px);ln-=e[4]*np.log(nat[assign_layer(e[8],L)])
    near=sum(e[4] for e in ev if min(abs(e[8]-L[assign_layer(e[8],L)]['top_z_m']),abs(e[8]-L[assign_layer(e[8],L)]['bottom_z_m']))<=5)
    daily.append({'date':str(d.days[i]),'split':split,'method':name,'scheme':scheme,'tau':tau,'level':label,'production_status':str(d.status[i]),'observed':sum(e[4] for e in ev),'near_boundary_events':near,'predicted_mu':rate,'xyz_nll_sum':xyz if ev else 'NA','xy_nll_sum':xy if ev else 'NA','conditional_height_nll_sum':xyz-xy if ev else 'NA','layer_nll_sum':ln if ev else 'NA'})
    if label in ('C','C+D'):
     for l,x in enumerate(L):layers.append({'date':str(d.days[i]),'split':split,'method':name,'level':label,'layer':x['layer'],'lithology':x['lithology'],'top_z_m':x['top_z_m'],'bottom_z_m':x['bottom_z_m'],'observed':int(actual[list(gs),l].sum()),'native_predicted':rate*nat[l],'voxel_reconstructed_predicted':rate*vox[l],'predicted_share':nat[l]})
   if name in ('K0','G_hard') or name.startswith('G_'):
    for g in range(4):
     for role,m in lev[g][4]['transfer'].items():
      for s in range(15):
       for z in range(15):
        if m[s,z]:transfer_sum[(split,name,'ABCD'[g],role,L[s]['layer'],L[z]['layer'])]+=m[s,z]
   if split=='evaluation':
    for e in d.events[i]:
     if e[0]==3:
      j=idx[(e[1],e[2],e[3])];D.append({'date':str(d.days[i]),'source_row':e[5],'x_m':e[6],'y_m':e[7],'z_m':e[8],'energy_j':e[9],'layer':L[assign_layer(e[8],L)]['layer'],'method':name,'voxel_probability':lev[3][0][j]})
  now=time.perf_counter()
  if now-last>=45 or pos+1==len(ids):print(split,pos+1,'/',len(ids),round(now-t0,1),flush=True);last=now
 transfer=[{'split':a,'method':b,'level':c,'source':r,'source_layer':s,'target_layer':z,'probability_mass':v} for (a,b,c,r,s,z),v in transfer_sum.items()]
 return {'daily':daily,'layers':layers,'transfer':transfer,'D':D,'seconds':time.perf_counter()-t0}
def evaluate_blocks(state,split,configs,proto,resume):
 ids=list(map(int,state[0].splits[split]));blocks=[]
 for start in range(0,len(ids),50):
  stop=min(start+50,len(ids));p=CACHE/f'{split}_{start:04d}_{stop:04d}.json'
  q=cache_read(p,proto) if resume and p.exists() else evaluate(state,split,configs,ids[start:stop])
  if not (resume and p.exists()):cache_write(p,q,proto)
  blocks.append(q);print(split,'cached',stop,'/',len(ids),flush=True)
 return {k:sum((q[k] for q in blocks),[]) for k in ('daily','layers','transfer','D')}|{'seconds':sum(q['seconds'] for q in blocks)}
def metrics(rows):
 out=[]
 for key in sorted({(x['split'],x['method'],x['level']) for x in rows}):
  q=[x for x in rows if (x['split'],x['method'],x['level'])==key];n=sum(x['observed'] for x in q);r={'split':key[0],'method':key[1],'level':key[2],'days':len(q),'observed_events':n,'predicted_total':sum(x['predicted_mu'] for x in q)}
  for a,b in [('xyz','xyz_nll_sum'),('xy','xy_nll_sum'),('conditional_height','conditional_height_nll_sum'),('layer','layer_nll_sum')]:r[a+'_nll_per_event']=sum(float(x[b]) for x in q if x[b]!='NA')/n if n else 'NA'
  out.append(r)
 return out
def choose(m,scheme):
 q=[x for x in m if x['split']=='validation' and x['level']=='C+D' and (x['method']=='K0' or x['method'].startswith(scheme+'_'))];q.sort(key=lambda x:(x['conditional_height_nll_per_event'],-(1 if x['method']=='K0' else float(x['method'].split('_')[1].replace('p','.')))));best=q[0];return 1. if best['method']=='K0' else float(best['method'].split('_')[1].replace('p','.'))
def bootstrap(daily,a,b,sp):
 qa={x['date']:x for x in daily if x['split']==sp and x['method']==a and x['level']=='C+D'};qb={x['date']:x for x in daily if x['split']==sp and x['method']==b and x['level']=='C+D'};days=sorted(qa);rng=np.random.default_rng(6306);vals=[]
 while len(vals)<1000:
  ids=[]
  while len(ids)<len(days):
   s=int(rng.integers(len(days)));ids.extend((s+np.arange(14))%len(days))
  ids=ids[:len(days)];n=sum(qa[days[j]]['observed'] for j in ids)
  if n:vals.append((sum(float(qa[days[j]]['conditional_height_nll_sum']) for j in ids if qa[days[j]]['observed'])-sum(float(qb[days[j]]['conditional_height_nll_sum']) for j in ids if qb[days[j]]['observed']))/n)
 return {'split':sp,'contrast':a+'-'+b,'estimate':(sum(float(x['conditional_height_nll_sum']) for x in qa.values() if x['observed'])-sum(float(x['conditional_height_nll_sum']) for x in qb.values() if x['observed']))/sum(x['observed'] for x in qa.values()),'q025':np.quantile(vals,.025),'q975':np.quantile(vals,.975),'valid_repeats':len(vals)}
def evidence():
 write(OUT/'evidence_rules.csv',[{'class':'A','rule':'非负、总量守恒、保留事件、分层积分闭合、完整长方体','enforcement':'强制'},{'class':'B','rule':'界面附近平滑可区别于层内；tau固定少量候选','enforcement':'待检验软假设'},{'class':'C','rule':'不设岩性零概率、永久风险或力学带宽','enforcement':'禁止强制'}]);write(OUT/'literature_crosswalk.csv',[{'reference':'R1/R3','relation':'厚硬覆岩及层位时变仅支持情景假设','limit':'不推出禁区/阈值'},{'reference':'R2','relation':'#6+#7细砂岩219.22+51.29=270.51m，与项目L06总厚度可对勘','limit':'L07仍有3.93m粉砂岩，不能按层号硬配；PDF未逐格核验'},{'reference':'R2','relation':'论文3.08m砂质泥岩 vs 项目L12粘土质粉砂岩；中砂岩简写差异','limit':'不改原层界或岩性'},{'reference':'R4/R6','relation':'借鉴留出似然与数量/空间分开评价','limit':'非煤矿行业验收标准'},{'reference':'R5/R7','relation':'边界核数学先例；定位误差为层归属限制','limit':'不移植生物参数或外矿定位精度'}])
def labels_and_cases(state,sel):
 d,rec,L,k,rates=state;cand=[]
 for sp in ('validation','evaluation'):
  for i in map(int,d.splits[sp]):
   for e in d.events[i]:
    if e[0] in (2,3):cand.append((min(abs(e[8]-L[assign_layer(e[8],L)]['top_z_m']),abs(e[8]-L[assign_layer(e[8],L)]['bottom_z_m'])),str(d.days[i]),str(e[5])))
 second=next(x[1] for x in sorted(cand) if x[1]!='2023-06-09');days=['2023-06-09',second];checks=[];cases={}
 for day in days:
  i=int(np.where(d.days==day)[0][0]);cases[day]={}
  for scheme,tau,name in [('G',1,'K0'),('G',sel,'selected_G'),('G',0,'G_hard')]:
   p,n,c=soft_label(d,i,L,scheme,tau,k);checks.append({'date':day,'method':name,'CplusD_observed':int(c[2:].sum()),'label_total':p[2:].sum(),'native_layer_total':n[2:].sum(),'native_max_layer_count_error':float(np.max(abs(n[2:].sum(0)-np.array([sum(e[4] for e in d.events[i] if e[0] in (2,3) and assign_layer(e[8],L)==j) for j in range(15)])))) if name=='G_hard' else 'NA'});mu=rates[(i,'T1')];xz=[];yz=[]
   for g in (2,3):a,b=k.projections(i,g,scheme,tau);xz.append(a);yz.append(b)
   cases[day][name]={'label_xz':p[2:].sum((0,2)).tolist(),'label_yz':p[2:].sum((0,3)).tolist(),'pred_xz':(mu[2]*xz[0]+mu[3]*xz[1]).tolist(),'pred_yz':(mu[2]*yz[0]+mu[3]*yz[1]).tolist(),'mu':float(mu[2:].sum())}
 write(OUT/'label_checks.csv',checks);atomic(CACHE/'cases.json',{'days':days,'cases':cases});return days,cases
def plots(state,met,lay,unc,days,cases,selg,selr):
 d,rec,L,k,rates=state;FIG.mkdir(parents=True,exist_ok=True);configure_thesis_style();methods=['K0',config_name('G',selg),config_name('R',selr)];src=[]
 fig,axs=plt.subplots(1,2,figsize=(FULL_WIDTH_CM*CM,6.5*CM),layout='constrained')
 for ax,sp in zip(axs,('validation','evaluation')):
  vals=[next(x['conditional_height_nll_per_event'] for x in met if x['split']==sp and x['level']=='C+D' and x['method']==m) for m in methods];ax.bar(methods,vals,color=['#777','#2b6cb0','#dd6b20']);ax.set_title(sp);ax.set_ylabel('C+D条件高度NLL/事件')
  uq=[x for x in unc if x['split']==sp];ax.text(.02,.98,'\n'.join(f"{x['contrast']}: {x['estimate']:+.3f} [{x['q025']:+.3f},{x['q975']:+.3f}]" for x in uq),transform=ax.transAxes,va='top',fontsize=6)
 save_figure(fig,FIG/'01_main_metrics');plt.close(fig)
 fig,axs=plt.subplots(2,1,figsize=(FULL_WIDTH_CM*CM,10*CM),sharex=True,layout='constrained');x=np.arange(15)
 for ax,sp in zip(axs,('validation','evaluation')):
  q=[z for z in lay if z['split']==sp and z['level']=='C+D'];obs=[sum(z['observed'] for z in q if z['method']=='K0' and z['layer']==l['layer']) for l in L];ax.plot(x,obs,'ko-',label='实际')
  for m in methods:ax.plot(x,[sum(z['native_predicted'] for z in q if z['method']==m and z['layer']==l['layer']) for l in L],'o-',label=m)
  ax.axvspan(8,14,color='#aaa',alpha=.1);ax.set_title(sp);ax.set_ylabel('累计次数');ax.legend(fontsize=7)
 axs[-1].set_xticks(x,[f"L{l['layer']:02d}" for l in L]);save_figure(fig,FIG/'02_layers');plt.close(fig)
 for number,(day,kind) in enumerate([(days[0],'label'),(days[0],'pred')],3):
  fig,axs=plt.subplots(2,3,figsize=(FULL_WIDTH_CM*CM,9*CM),layout='constrained');fields=[]
  for m in ('K0','selected_G','G_hard'):
   fields += [np.asarray(cases[day][m][kind+'_xz']),np.asarray(cases[day][m][kind+'_yz'])]
  vmax=max(x.max() for x in fields)
  for c,m in enumerate(('K0','selected_G','G_hard')):
   for r,proj in enumerate(('xz','yz')):
    f=np.asarray(cases[day][m][kind+'_'+proj]);ax=axs[r,c];edges=(d.x_edges,d.z_edges) if proj=='xz' else (d.y_edges,d.z_edges);im=ax.pcolormesh(*edges,f,cmap='Blues',vmin=0,vmax=vmax,rasterized=True)
    for z in L[:-1]:ax.axhline(z['bottom_z_m'],c='#777',lw=.25,alpha=.5)
    ax.set_xlabel(('X' if proj=='xz' else 'Y')+'（m）');ax.set_ylabel('Z（m）');ax.set_title(m)
  fig.colorbar(im,ax=axs,label='事件质量' if kind=='label' else '期望次数（预测期1日）');fig.suptitle(f"{day}｜{'目标日观测构造的软标签' if kind=='label' else '给定目标日采动的条件历史预测'}｜XZ/YZ投影");save_figure(fig,FIG/f'0{number}_{kind}_{day}');plt.close(fig)
  for m in ('K0','selected_G','G_hard'):
   for proj in ('xz','yz'):
    a=np.asarray(cases[day][m][kind+'_'+proj]);src.append({'figure':number,'date':day,'kind':kind,'method':m,'projection':proj.upper(),'sum':a.sum(),'max':a.max()})
 write(FIG/'plot_source_metrics.csv',met);write(FIG/'plot_source_layers.csv',lay);write(FIG/'plot_source_cases.csv',src);write(FIG/'plot_source_uncertainty.csv',unc);(FIG/'captions_中文.md').write_text('01：验证/后期C+D条件高度指标与固定选择下14日移动块描述区间。02：15层实际与native积分预计；阴影仅提示L14—L20。03：目标日观测构造软标签，不是预测。04：D-9至D-1、训练先验及给定目标日采动总量构造的条件历史预测。170孔层界均为水平延伸情景。\n',encoding='utf8')
def finalize(state,val,ev,selection,base):
 daily=val['daily']+ev['daily'];lay=val['layers']+ev['layers'];met=metrics(daily);sg,sr=selection['selected_G_tau'],selection['selected_R_tau'];gm=config_name('G',sg);rm=config_name('R',sr);unc=[bootstrap(daily,a,b,sp) for sp in ('validation','evaluation') for a,b in ((gm,'K0'),(gm,rm))];days,cases=labels_and_cases(state,sg)
 write(OUT/'daily_metrics.csv',daily);write(OUT/'metrics_by_level.csv',met);write(OUT/'layer_summary.csv',lay);write(OUT/'source_transfer.csv',val['transfer']+ev['transfer']);write(OUT/'D_events.csv',ev['D']);write(OUT/'uncertainty_summary.csv',unc)
 # 简洁条件泊松分层诊断（Holm列保留）。
 diag=[]
 for key in sorted({(x['split'],x['method'],x['level'],x['layer']) for x in lay}):
  q=[x for x in lay if (x['split'],x['method'],x['level'],x['layer'])==key];mu=sum(x['native_predicted'] for x in q);n=sum(x['observed'] for x in q);pv=min(1.,2*min(poisson.cdf(n,mu),poisson.sf(n-1,mu)));diag.append({'split':key[0],'method':key[1],'level':key[2],'layer':key[3],'observed':n,'expected':mu,'poisson_pi_low':poisson.ppf(.025,mu),'poisson_pi_high':poisson.ppf(.975,mu),'two_sided_p':pv})
 for g in {(x['split'],x['method'],x['level']) for x in diag}:
  q=sorted([x for x in diag if (x['split'],x['method'],x['level'])==g],key=lambda x:x['two_sided_p']);active=True;running=0.
  for j,x in enumerate(q):
   active=active and x['two_sided_p']<=.05/(len(q)-j);x['holm_reject_alpha_0p05']=active;running=max(running,(len(q)-j)*x['two_sided_p']);x['holm_adjusted_p']=min(1.,running)
 write(OUT/'layer_poisson_diagnostics.csv',diag);plots(state,met,lay,unc,days,cases,sg,sr)
 k0=[x for x in met if x['method']=='K0'];g=[x for x in met if x['method']==gm];strong=sg<1 and next(x for x in g if x['split']=='validation' and x['level']=='C+D')['conditional_height_nll_per_event']<next(x for x in k0 if x['split']=='validation' and x['level']=='C+D')['conditional_height_nll_per_event'] and all(x['q975']<0 for x in unc if x['split']=='evaluation')
 status='有较强历史支持' if strong else ('本轮不支持采用' if sg==1 else '有局部或不确定收益');txt=f'''# 地层边界感知核平滑有限对照

> 探索性条件历史评价；后期不是独立盲测。170孔为水平延伸情景，Z基准、定位精度和监测完整性仍pending。本轮不训练神经网络，也不宣称物理机制已验证。

## 固定选择
- G选择 tau={sg:g}；R选择 tau={sr:g}。只用2022验证C+D条件高度NLL选择。
- 研究推进判定：**{status}**。

## 边界
- 每个源核保持原域内质量，XY边缘、冻结T1和训练/近期/背景总贡献不变；变化仅为Z/层段重分配。
- native层质量保留子区间积分；voxel_reconstructed是5m体素再按厚度拆分，两者不可混称。
- 结果不能证明170孔代表全域真实三维地质，也不能称ConvLSTM性能已经提高。
''';(OUT/'README_中文.md').write_text(txt,encoding='utf8')
 now=protected();assert now==base;atomic(OUT/'protection_audit.json',{'unchanged':True,'before':base,'after':now});audit={'completed_and_stopped':True,'selected_G_tau':sg,'selected_R_tau':sr,'decision':status,'xy_invariant_by_construction':True,'mu_invariant':True,'source_protected':True,'validation_seconds':val['seconds'],'evaluation_seconds':ev['seconds'],'D_unique':len({x['source_row'] for x in ev['D']})};atomic(OUT/'numeric_audit.json',audit);manifest()
def manifest():
 from PIL import Image
 rows=[]
 for p in sorted(FIG.iterdir()):
  if p.name=='figure_manifest.csv':continue
  r={'file':p.name,'sha256':sha(p),'static':True}
  if p.suffix=='.png':im=Image.open(p);r|={'dpi_x':im.info.get('dpi',(0,))[0],'opaque':im.mode!='RGBA' or im.getextrema()[-1][0]==255}
  rows.append(r)
 write(FIG/'figure_manifest.csv',rows);fs=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in fs),encoding='utf8')
def run(final=False,resume=False):
 OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(exist_ok=True);pp=OUT/'protocol.json';proto=protocol()
 if pp.exists() and json.loads(pp.read_text(encoding='utf8'))!=proto:raise RuntimeError('既有protocol不匹配，禁止覆盖')
 atomic(pp,proto);bp=OUT/'protected_before.json';base=json.loads(bp.read_text(encoding='utf8')) if bp.exists() else protected();
 if not bp.exists():atomic(bp,base)
 if protected()!=base:raise RuntimeError('受保护输入变化')
 pf=json.loads((OUT/'preflight.json').read_text(encoding='utf8')) if (OUT/'preflight.json').exists() else None
 if not pf or not pf.get('passed') or pf.get('protocol_sha256')!=proto['protocol_sha256']:raise RuntimeError('必须先通过当前算法签名的--preflight')
 evidence();state=setup()
 if final:
  sel=json.loads((OUT/'selection.json').read_text());finalize(state,cache_read(CACHE/'validation.json',proto),cache_read(CACHE/'evaluation.json',proto),sel,base);return
 configs=[('G',1.,'K0'),('G',.5,'G_0p5'),('G',.25,'G_0p25'),('R',.5,'R_0p5'),('R',.25,'R_0p25')];vp=CACHE/'validation.json';val=cache_read(vp,proto) if resume and vp.exists() else evaluate_blocks(state,'validation',configs,proto,resume)
 if not (resume and vp.exists()):cache_write(vp,val,proto)
 vm=metrics(val['daily']);sel={'protocol_sha256':proto['protocol_sha256'],'selected_G_tau':choose(vm,'G'),'selected_R_tau':choose(vm,'R'),'selection_split':'validation'};atomic(OUT/'selection.json',sel);formal=[('G',1.,'K0'),('G',sel['selected_G_tau'],config_name('G',sel['selected_G_tau'])),('R',sel['selected_R_tau'],config_name('R',sel['selected_R_tau'])),('G',0.,'G_hard')];seen=[];formal=[x for x in formal if not (x[2] in seen or seen.append(x[2]))];ep=CACHE/'evaluation.json';ev=cache_read(ep,proto) if resume and ep.exists() else evaluate_blocks(state,'evaluation',formal,proto,resume)
 if not (resume and ep.exists()):cache_write(ep,ev,proto)
 finalize(state,val,ev,sel,base)
def preflight():
 OUT.mkdir(parents=True,exist_ok=True);proto=protocol();atomic(OUT/'protocol.json',proto);s=setup();d,rec,L,k,r=s;days=('2023-04-18','2023-06-09','2023-06-12');volume=np.diff(d.z_edges)[:,None,None]*d.areas[None];mean=kde_train_mean(d,rec,(4,k.nz,k.ny,k.nx));rows=[]
 for day in days:
  i=int(np.where(d.days==day)[0][0]);targets=sorted({(e[1],e[2],e[3]) for e in d.events[i]});ref=kde_probability(d,rec,i,mean,volume,10)
  for g in range(4):
   t=time.perf_counter();a=k.sparse_level(i,g,'G',1,targets);ts=time.perf_counter()-t;t=time.perf_counter();b=k.level(i,g,'G',1);td=time.perf_counter()-t;rv=np.asarray([ref[g,z,y,x] for z,y,x in targets]);rxy=np.asarray([ref[g,:,y,x].sum() for z,y,x in targets]);rows.append({'date':day,'level':'ABCD'[g],'sparse_formal_event_max_error':float(np.max(abs(a[0]-rv),initial=0)),'sparse_formal_event_allclose':bool(np.allclose(a[0],rv,rtol=1e-6,atol=1e-12)),'sparse_formal_xy_max_error':float(np.max(abs(a[1]-rxy),initial=0)),'sparse_formal_xy_allclose':bool(np.allclose(a[1],rxy,rtol=1e-6,atol=1e-12)),'dense_formal_max_error':float(np.max(abs(b[0]-ref[g]))),'dense_formal_allclose':bool(np.allclose(b[0],ref[g],rtol=1e-6,atol=1e-12)),'probability_mass_error':abs(b[0].sum()-1),'native_reconstructed_max_error':float(np.max(abs(b[1]-b[2]))),'sparse_seconds':ts,'dense_seconds':td})
 hard=[]
 for day in ('2023-06-09',):
  i=int(np.where(d.days==day)[0][0]);p,n,c=soft_label(d,i,L,'G',0,k);actual=np.zeros((4,15),int)
  for e in d.events[i]:actual[e[0],assign_layer(e[8],L)]+=e[4]
  hard.append(float(np.max(abs(n-actual))))
 limits={'formal_rtol':1e-6,'formal_atol':1e-12,'probability_atol':1e-12,'hard_layer_atol':1e-12};passed=all(x['sparse_formal_event_allclose'] and x['sparse_formal_xy_allclose'] and x['dense_formal_allclose'] for x in rows) and max(x['probability_mass_error'] for x in rows)<1e-12 and max(x['native_reconstructed_max_error'] for x in rows)<1e-12 and max(hard)<1e-12;q={'protocol_sha256':proto['protocol_sha256'],'events':d.metadata['selected_events'],'layers':len(L),'max_sparse_formal_event_error':max(x['sparse_formal_event_max_error'] for x in rows),'max_sparse_formal_xy_error':max(x['sparse_formal_xy_max_error'] for x in rows),'max_dense_formal_error':max(x['dense_formal_max_error'] for x in rows),'max_probability_mass_error':max(x['probability_mass_error'] for x in rows),'max_native_reconstructed_error':max(x['native_reconstructed_max_error'] for x in rows),'hard_layer_max_error':max(hard),'limits':limits,'passed':passed,'cpu_only':True}
 write(OUT/'kernel_validation.csv',rows);atomic(OUT/'preflight.json',q)
 if not passed:raise RuntimeError('K0前置核验失败，见preflight.json/kernel_validation.csv')
 return q
def main():
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--preflight',action='store_true');g.add_argument('--resume',action='store_true');g.add_argument('--finalize-only',action='store_true');a=p.parse_args()
 if a.preflight:print(json.dumps(preflight(),ensure_ascii=False));return
 run(a.finalize_only,a.resume)
if __name__=='__main__':main()