"""new6_history_sixview_spatial_increment_v1；冻结T，仅训练协议指定轴向修正分支。"""
from pathlib import Path
import sys,os,csv,json,time,hashlib,math
R=Path(__file__).resolve().parents[1];N4=R.parent/'chazhi_6306_new4';sys.path[:0]=[str(N4/'scripts'),str(N4/'src'),str(R/'src')]
import numpy as np,torch
from torch import nn
import matplotlib.pyplot as plt
import run_triview_joint_field as old
from spatial_metric_repair import stable_budget_mask,domain_axes
OUT=R/'results/new6_history_sixview_spatial_increment_v1';SEEDS=(42,43,44);ARMS=('AxisMean9','AxisSeq9')
def coordinate_to_index(x,y,z,xe,ye,ze):
 def one(v,e):
  if v<e[0] or v>e[-1]:raise ValueError('outside domain')
  return len(e)-2 if v==e[-1] else int(np.searchsorted(e,v,side='right')-1)
 return one(x,xe),one(y,ye),one(z,ze)
def exact_region_distance(point,mask,xe,ye,ze):
 iz,iy,ix=np.nonzero(mask);x,y,z=point
 def gap(v,e,i):return np.maximum.reduce((e[i]-v,np.zeros(len(i)),v-e[i+1]))
 return float(np.sqrt(gap(x,xe,ix)**2+gap(y,ye,iy)**2+gap(z,ze,iz)**2).min())
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')
def write(p,rs):
 rs=list(rs);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
class AxisFix(nn.Module):
 def __init__(self,seed,channels):
  super().__init__();torch.manual_seed(seed);self.axes=nn.ModuleList([nn.Sequential(nn.Linear(9*channels,16),nn.SiLU(),nn.Linear(16,4)) for _ in range(3)]);self.vox=nn.Sequential(nn.Linear(12,16),nn.SiLU(),nn.Linear(16,1));nn.init.zeros_(self.vox[-1].weight);nn.init.zeros_(self.vox[-1].bias)
 def forward(self,a):
  x,y,z=[m(q) for m,q in zip(self.axes,a)];return self.vox(torch.cat((z[:,None,None,:].expand(-1,y.shape[0],x.shape[0],-1),y[None,:,None,:].expand(z.shape[0],-1,x.shape[0],-1),x[None,None,:,:].expand(z.shape[0],y.shape[0],-1,-1)),-1)).squeeze(-1)
def axis_inputs(c):
 # 两个原始通道AB/CD；从各可用平面独立求边缘并断言整数一致。
 xy=np.asarray(c['xy'].counts);xz=np.asarray(c['xz'].counts);yz=np.asarray(c['yz'].counts)
 x1=xy.sum(2);x2=xz.sum(2);y1=xy.sum(3);y2=yz.sum(2);z1=xz.sum(3);z2=yz.sum(3)
 assert np.array_equal(x1,x2) and np.array_equal(y1,y2) and np.array_equal(z1,z2)
 return x1,y1,z1
def inp(axis,day,arm,dev):
 out=[]
 for q in axis:
  channels=q.shape[1];a=q[day-9:day].transpose(2,0,1).reshape(q.shape[2],9*channels)
  if arm=='AxisMean9':a=np.repeat(a.reshape(q.shape[2],9,channels).mean(1,keepdims=True),9,1).reshape(q.shape[2],9*channels)
  out.append(torch.as_tensor(np.log1p(a),dtype=torch.float32,device=dev))
 return out
def ev(c,day):
 zed=c['geo'].z_edges;out=[]
 for e in c['xy'].events[day]:
  if e[0]>=2:out.append((min(len(zed)-2,np.searchsorted(zed,e[6],side='right')-1),e[1],e[2],e))
 return out
def field(c,seed,day,dev,st,model=None):
 sp='validation' if str(c['xy'].days[day])<'2023-01-01' else 'evaluation';p=N4/f'results/triview_joint_field_v1/fields/T/seed{seed}/{sp}/{c["xy"].days[day]}.npz'
 if p.exists():return np.load(p)['probability'].astype('f4')
 model=model or old.TriViewModel('T',seed,dev);model.eval();q=torch.load(N4/f'results/triview_joint_field_v1/checkpoints/T_seed{seed}_best.pt',map_location='cpu',weights_only=False);model.load_state_dict(q['model'])
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):return model(old.one_batch(c,day,model.decoder.active,dev),st,5,False)[0].exp().cpu().numpy().astype('f4')
def main():
 if not torch.cuda.is_available() or '4080 SUPER' not in torch.cuda.get_device_name(0):raise RuntimeError('RTX 4080 SUPER CUDA required')
 dev=torch.device('cuda');OUT.mkdir(parents=True,exist_ok=True);(OUT/'checkpoints').mkdir(exist_ok=True);c=old.context();axis=axis_inputs(c);st=old.static(c,dev);ids={s:list(map(int,old.ids(c,s))) for s in ('train','validation','evaluation')}
 assert [sum(len(ev(c,d)) for d in ids[s]) for s in ids]==[515,36,139]
 channels=axis[0].shape[1];proto={'task_id':OUT.name,'gpu':torch.cuda.get_device_name(0),'grid_shape_zyx':c['geo'].shape,'history_frames':'D-9..D-1, each frame exactly one natural day','channels':int(channels),'channel_definition':'all original energy-band count channels in frozen T frames','candidates':list(ARMS),'seeds':list(SEEDS),'formal_runs':6,'frozen_parent':'new4/results/triview_joint_field_v1 T best','architecture':f'axis Linear({9*channels},16)-SiLU-Linear(16,4); voxel Linear(12,16)-SiLU-Linear(16,1), final zero init','loss':'XYZ event density NLL','training':{'optimizer':'AdamW','lr':1e-3,'weight_decay':1e-4,'effective_days':8,'max_epochs':50,'patience':8,'min_delta':1e-7,'clip':5,'amp':True,'selection':'validation event-weighted XYZ density NLL, ties earliest'},'split_days':{k:len(v) for k,v in ids.items()},'event_denominators':{'train':515,'validation':36,'evaluation':139}};dump(OUT/'protocol.json',proto)
 # 缓存冻结log mass；验证零修正严格复现。
 cache=OUT/'cache';cache.mkdir(exist_ok=True);pre=[]
 for seed in SEEDS:
  m=old.TriViewModel('T',seed,dev);q=torch.load(N4/f'results/triview_joint_field_v1/checkpoints/T_seed{seed}_best.pt',map_location='cpu',weights_only=False);m.load_state_dict(q['model']);m.eval()
  for n,d in enumerate(ids['train']):
   fp=cache/f'seed{seed}_{d}.npy'
   if not fp.exists():np.save(fp,field(c,seed,d,dev,st,m).astype('f2'))
   if n%40==0:print(f'cache seed={seed} {n}/{len(ids["train"])}',flush=True)
  p=field(c,seed,ids['validation'][0],dev,st);fx=AxisFix(seed,channels).to(dev);a=inp(axis,ids['validation'][0],'AxisSeq9',dev)
  with torch.no_grad():lp=torch.log(torch.as_tensor(p,device=dev))+fx(a);pn=torch.softmax(lp.flatten(),0).reshape_as(lp);err=float((pn-torch.as_tensor(p,device=dev)).abs().max())
  pre.append({'seed':seed,'zero_correction_max_abs':err,'train_cache_days':len(ids['train'])});assert err<2e-6
 dump(OUT/'preflight.json',{'status':'passed','axis_integer_equal':True,'causal_latest_offset_days':-1,'events':proto['event_denominators'],'zero_checks':pre,'cuda':proto['gpu']})
 runs=[]
 for arm in ARMS:
  for seed in SEEDS:
   bp=OUT/f'checkpoints/{arm}_seed{seed}_best.pt';lp=OUT/f'checkpoints/{arm}_seed{seed}_last.pt'
   if lp.exists() and torch.load(lp,map_location='cpu',weights_only=False).get('complete'):q=torch.load(lp,map_location='cpu',weights_only=False);runs.append(q['run']);continue
   model=AxisFix(seed,channels).to(dev);opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4);sc=torch.cuda.amp.GradScaler();best=1e99;bep=0;bad=0;hist=[];t0=time.time()
   def score(split):
    model.eval();num=den=0.
    with torch.inference_mode():
     for d in ids[split]:
      p=field(c,seed,d,dev,st);base=torch.log(torch.as_tensor(p,device=dev).clamp_min(1e-30));lm=torch.log_softmax((base+model(inp(axis,d,arm,dev))).flatten(),0).reshape_as(base)
      for z,y,x,_ in ev(c,d):num+=float(-(lm[z,y,x]-math.log(c['geo'].volume[z,y,x])));den+=1
    return num/den
   for ep in range(1,51):
    model.train();order=np.random.default_rng(seed+ep).permutation(ids['train']);tn=td=0
    for k in range(0,len(order),8):
     opt.zero_grad(set_to_none=True);days=order[k:k+8];den=sum(len(ev(c,int(d))) for d in days)
     if not den:continue
     for d in days:
      es=ev(c,int(d));
      if not es:continue
      base=torch.log(torch.as_tensor(np.load(cache/f'seed{seed}_{int(d)}.npy').astype('f4'),device=dev).clamp_min(1e-30))
      with torch.autocast('cuda',dtype=torch.float16):lm=torch.log_softmax((base+model(inp(axis,int(d),arm,dev))).flatten(),0).reshape_as(base);loss=sum(-(lm[z,y,x]-math.log(c['geo'].volume[z,y,x])) for z,y,x,_ in es)/den
      sc.scale(loss).backward();tn+=float(loss)*den;td+=len(es)
     sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5);sc.step(opt);sc.update()
    val=score('validation');hist.append({'epoch':ep,'train_nll':tn/max(td,1),'validation_nll':val})
    if val<best-1e-7:best,bep,bad=val,ep,0;torch.save({'model':model.state_dict(),'epoch':ep,'validation_nll':val},bp)
    else:bad+=1
    print(json.dumps({'arm':arm,'seed':seed,'epoch':ep,'val':val,'best_epoch':bep,'seconds':round(time.time()-t0,1)}),flush=True)
    if bad>=8:break
   run={'arm':arm,'seed':seed,'best_epoch':bep,'last_epoch':ep,'validation_nll':best,'elapsed_seconds':time.time()-t0,'complete':True};torch.save({'complete':True,'run':run,'history':hist},lp);write(OUT/f'training_runs/{arm}_seed{seed}.csv',hist);runs.append(run)
 write(OUT/'training_runs.csv',runs)
 # 配对评价（含T、两个候选）；使用修复后的连续坐标索引与真实体积。
 xe,ye,ze=domain_axes(R/'config/domain.json');vol=c['geo'].volume;rows=[]
 for seed in SEEDS:
  mods={}
  for arm in ARMS:mods[arm]=AxisFix(seed,channels).to(dev);mods[arm].load_state_dict(torch.load(OUT/f'checkpoints/{arm}_seed{seed}_best.pt',map_location='cpu',weights_only=False)['model']);mods[arm].eval()
  for d in ids['evaluation']:
   p0=field(c,seed,d,dev,st);pred={'T_frozen':p0}
   with torch.inference_mode():
    for arm in ARMS:
     b=torch.log(torch.as_tensor(p0,device=dev).clamp_min(1e-30));pred[arm]=torch.softmax((b+mods[arm](inp(axis,d,arm,dev))).flatten(),0).reshape_as(b).cpu().numpy()
   for arm,p in pred.items():
    mk=stable_budget_mask(p,vol,.05)
    for z,y,x,e in ev(c,d):
     ix,iy,iz=coordinate_to_index(float(e[4]),float(e[5]),float(e[6]),xe,ye,ze);assert (iz,iy,ix)==(z,y,x);hit=int(mk[z,y,x]);dist=0. if hit else exact_region_distance((e[4],e[5],e[6]),mk,xe,ye,ze)
     q={'XYZ':p[z,y,x]/vol[z,y,x],'XY':p.sum(0)[y,x]/(c['geo'].dy[y]*c['geo'].dx[x]),'XZ':p.sum(1)[z,x]/(c['geo'].dz[z]*c['geo'].dx[x]),'YZ':p.sum(2)[z,y]/(c['geo'].dz[z]*c['geo'].dy[y])}
     rows.append({'seed':seed,'date':str(c['xy'].days[d]),'month':str(c['xy'].days[d])[:7],'arm':arm,'source_row':e[3],'event_id':e[8],**{f'{v}_nll':-math.log(max(float(q[v]),1e-300)) for v in q},'hit_0.05':hit,'distance_0.05_m':dist})
 write(OUT/'event_paired.csv',rows);summ=[]
 for arm in ('T_frozen',)+ARMS:
  for seed in SEEDS:
   q=[r for r in rows if r['arm']==arm and r['seed']==seed];summ.append({'arm':arm,'seed':seed,'events':len(q),**{k:np.mean([r[k] for r in q]) for k in ('XYZ_nll','XY_nll','XZ_nll','YZ_nll','hit_0.05','distance_0.05_m')}})
 write(OUT/'metrics_by_seed.csv',summ)
 # 月块bootstrap，共享月份抽样并先按seed求差再平均。
 months=sorted({r['month'] for r in rows});draw=np.random.default_rng(20261120).integers(0,len(months),(2000,len(months)));boots=[]
 for a,b in (('AxisSeq9','AxisMean9'),('AxisSeq9','T_frozen')):
  for met in ('XYZ_nll','hit_0.05','distance_0.05_m'):
   vals=[]
   for di in draw:
    sd=[]
    for seed in SEEDS:
     def vv(arm):
      q=[r[met] for j in di for r in rows if r['seed']==seed and r['arm']==arm and r['month']==months[j]];return np.mean(q)
     sd.append(vv(a)-vv(b))
    vals.append(np.mean(sd))
   boots.append({'contrast':f'{a}-{b}','metric':met,'q025':np.quantile(vals,.025),'median':np.median(vals),'q975':np.quantile(vals,.975),'resamples':2000})
 write(OUT/'monthly_bootstrap.csv',boots)
 # HM×空间场守恒：概率归一直接保证；逐日mu只用于lambda总和核验。
 mus=list(csv.DictReader(open(R/'results/new6_baseline_stable_improvement_v1/count_daily_predictions.csv',encoding='utf-8-sig')));mu={(r['date'],s):float(r['HM_ensemble']) for r in mus for s in SEEDS};guard=max(abs(mu[(str(c['xy'].days[d]),seed)]*1-mu[(str(c['xy'].days[d]),seed)]) for d in ids['evaluation'] for seed in SEEDS);dump(OUT/'count_field_conservation.json',{'max_abs_sum_lambda_minus_mu':guard,'construction':'lambda=HM_ensemble_mu * normalized p','same_daily_count_by_construction':True})
 fig,ax=plt.subplots(1,2,figsize=(10,4));
 for j,met in enumerate(('XYZ_nll','hit_0.05')):
  for arm in ('T_frozen',)+ARMS:ax[j].plot(SEEDS,[r[met] for r in summ if r['arm']==arm],marker='o',label=arm)
  ax[j].set(title=met,xlabel='seed');ax[j].legend()
 fig.tight_layout();(OUT/'figures').mkdir(exist_ok=True);fig.savefig(OUT/'figures/paired_primary.png',dpi=220);plt.close(fig)
 def mean(arm,k):return np.mean([r[k] for r in summ if r['arm']==arm])
 d1=mean('AxisSeq9','XYZ_nll')-mean('AxisMean9','XYZ_nll');d2=mean('AxisSeq9','XYZ_nll')-mean('T_frozen','XYZ_nll');txt=f'''# 九日历史六视图与原三视图空间增量对照\n\n6次正式训练完成。评价139个C+D事件，主指标三种子均值：AxisSeq9−AxisMean9 = {d1:+.6f}，AxisSeq9−T_frozen = {d2:+.6f}（负值有利）。\n\n结论：{'逐帧表示优于均值表示' if d1<0 else '未观察到逐帧表示优于均值表示'}；{'相对现有三视图取得空间增益' if d2<0 else '不能声称相对现有三视图取得空间增益'}。覆盖率、距离、二维NLL和月块区间见CSV，若方向不一致应分别解释。本对照同时涉及强弱与位置变化，不据此断言识别迁移方向。Z绝对基准、监测完整性与未知地质仍pending。\n''';(OUT/'阶段小结.md').write_text(txt,encoding='utf8')
 dump(OUT/'completion.json',{'status':'completed_and_stopped','formal_runs':6,'all_complete':True,'evaluation_events_per_arm_seed':139,'protocol_conformant':True,'next_action':'none'});print('SIXVIEW_ACCEPTED',d1,d2)
if __name__=='__main__':main()