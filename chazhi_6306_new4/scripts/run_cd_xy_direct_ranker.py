"""唯一seed42共享CD直接XY排序候选；支持preflight/evaluate-only/finalize-only。"""
from __future__ import annotations
import argparse,csv,hashlib,json,random,sys,time
from datetime import date,timedelta
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from domain_data import build_data
from mining_features import build as mining_build
from cd_xy_direct_ranker import *
OUT=ROOT/'results/cd_xy_direct_ranker_v1';CK=OUT/'checkpoints';FIG=OUT/'figures';SRC=ROOT/'data/source/events_local.csv';FACE=ROOT/'data/reference/mining_positions_calibrated.csv';B0=ROOT/'results/cd_cross_projection_diagnostic_v1/event_projection_diagnostics.csv';B0W=ROOT/'results/history_preserving_xy_residual_v1/checkpoints/best.pt';V2=ROOT/'results/xy_cross_stripe_fix_v2/checkpoints/best.pt'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));tmp=Path(str(p)+'.tmp')
 with tmp.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
 tmp.replace(p)
def dump(p,x):tmp=Path(str(p)+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(p)
def setup():
 data=build_data();tr=data.splits['train'];mf,mt,mm=mining_build(data.days,tr);faces={r['source_day']:r for r in read(FACE)};yc=(data.y_edges[:-1]+data.y_edges[1:])/2;xc=(data.x_edges[:-1]+data.x_edges[1:])/2;Y,X=np.meshgrid(yc,xc,indexing='ij');valid=[i for i in range(9,len(data.days))];act={i:activity6(data.counts,i) for i in valid};stack=np.concatenate([act[i].reshape(-1,6) for i in tr if i>=9]);mean=stack.mean(0);std=np.maximum(stack.std(0),1e-6)
 feats={};avail=[]
 for i in valid:
  f=(act[i]-mean)/std;g,sd=face_dminus2(data.days[i],faces)
  if g is None:geo=np.zeros((*X.shape,5),np.float32);ok=0
  else:u,lo,hi=g;mid=(lo+hi)/2;geo=np.stack([(X-u)/80,np.abs(X-u)/80,(Y-mid)/80,np.abs(Y-mid)/80,np.ones_like(X)],-1).astype(np.float32);ok=1
  m=np.broadcast_to(mf[i],(*X.shape,10));feats[i]=np.concatenate([f,geo,m],-1).astype(np.float16);avail.append({'target_day':data.days[i],'face_source_day':sd,'geometry_valid':ok,'mining_S7_valid':int(mf[i,7]>0)})
 return data,feats,mean,std,mf,mm,avail
def event_days(data,ids):return [int(i) for i in ids if i>=9 and data.counts[i,2:4].sum()>0]
def loss_days(model,features,data,days,device):
 area=torch.as_tensor(data.areas.ravel(),device=device);loss=torch.zeros((),device=device);n=0
 for i in days:
  x=torch.as_tensor(features[i].reshape(-1,21),device=device);lp=model(x,area);c=torch.as_tensor(data.counts[i,2:4].sum(0).ravel(),device=device,dtype=torch.float32);loss-=torch.dot(c,lp);n+=int(c.sum())
 return loss/n,n
def eval_nll(model,features,data,ids,device):
 model.eval();s=0;n=0
 with torch.inference_mode():
  for i in event_days(data,ids):l,k=loss_days(model,features,data,[i],device);s+=float(l)*k;n+=k
 return s/n
def train(data,features,device):
 torch.manual_seed(42);np.random.seed(42);random.seed(42);m=Ranker().to(device);opt=torch.optim.Adam(m.parameters(),lr=.001);initial={'state_dict':m.state_dict(),'seed':42};torch.save(initial,CK/'initial.pt');best=eval_nll(m,features,data,data.splits['validation'],device);torch.save({'state_dict':m.state_dict(),'epoch':0,'val_nll':best},CK/'best.pt');hist=[{'epoch':0,'val_nll':best,'train_nll':'NA','optimizer_steps':0}];bad=0;steps=0;td=event_days(data,data.splits['train'])
 for ep in range(1,51):
  order=np.random.default_rng(42+ep).permutation(td);batches=[];q=[];ne=0
  for i in order:
   q.append(int(i));ne+=int(data.counts[i,2:4].sum())
   if ne>=16:batches.append(q);q=[];ne=0
  if q:batches.append(q)
  m.train();tot=0;nev=0
  for batch in batches:
   opt.zero_grad(set_to_none=True);l,n=loss_days(m,features,data,batch,device);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();steps+=1;tot+=float(l.detach())*n;nev+=n
  val=eval_nll(m,features,data,data.splits['validation'],device);row={'epoch':ep,'train_nll':tot/nev,'val_nll':val,'optimizer_steps':steps};hist.append(row);torch.save({'state_dict':m.state_dict(),'optimizer':opt.state_dict(),'epoch':ep,'optimizer_steps':steps,'best_val_nll':best,'training_complete':False},CK/'last.pt');write(OUT/'training_log.csv',hist)
  if val<best-1e-7:best=val;bad=0;torch.save({'state_dict':m.state_dict(),'epoch':ep,'val_nll':val},CK/'best.pt')
  else:bad+=1
  print(json.dumps(row),flush=True)
  if bad>=8:break
 last=torch.load(CK/'last.pt',map_location='cpu',weights_only=False);last['training_complete']=True;torch.save(last,CK/'last.pt');return steps
def references(data,i):
 ab=data.counts[i-9:i,0:2].sum((0,1),dtype=np.float32);cd=data.counts[i-9:i,2:4].sum((0,1),dtype=np.float32);area=data.areas/data.areas.sum();out=[]
 for a in (ab,cd):
  k=smooth_count(a);p=.99*k/k.sum()+.01*area if k.sum()>0 else area.copy();out.append(p)
 return out
def evaluate(data,features,device,steps):
 ck=torch.load(CK/'best.pt',map_location=device,weights_only=False);m=Ranker().to(device);m.load_state_dict(ck['state_dict']);m.eval();b0={(r['split'],r['source_row']):r for r in read(B0) if r['model']=='candidate'};rows=[];probs={};area=data.areas
 with torch.inference_mode():
  for sp in ('validation','evaluation'):
   for i in event_days(data,data.splits[sp]):
    x=torch.as_tensor(features[i].reshape(-1,21),device=device);ps=m(x,torch.as_tensor(area.ravel(),device=device)).exp().cpu().numpy().reshape(area.shape);ha,hc=references(data,i);probs[(i,'S')]=ps
    for ev in data.events[i]:
     g,z,y,x0,n,sr,cx,cy,cz,e,eid=ev
     if g<2:continue
     br=b0[(sp,sr)];bp=float(br['XY_probability']);methods={'S':ps,'H_AB':ha,'H_CD':hc}
     for name,p in methods.items():
      sel=top_selection(p,.05);rows.append({'split':sp,'date':data.days[i],'source_row':sr,'level':'ABCD'[g],'method':name,'probability':p[y,x0],'xy_nll':-np.log(max(p[y,x0],1e-300)),'hit_5pct':int(sel[y,x0]),'distance_5pct_m':rectangle_distance(cx,cy,sel,data.x_edges,data.y_edges)})
     rows.append({'split':sp,'date':data.days[i],'source_row':sr,'level':'ABCD'[g],'method':'B0','probability':bp,'xy_nll':float(br['XY_nll']),'hit_5pct':int(float(br['XY_hit_5pct'])>0),'distance_5pct_m':'NA'})
 write(OUT/'event_diagnostics.csv',rows);metrics=[]
 for sp in ('validation','evaluation'):
  for name in ('S','B0','H_AB','H_CD'):
   z=[r for r in rows if r['split']==sp and r['method']==name];d=[float(r['distance_5pct_m']) for r in z if r['distance_5pct_m']!='NA'];metrics.append({'split':sp,'method':name,'events':len(z),'xy_nll':np.mean([r['xy_nll'] for r in z]),'coverage_5pct':np.mean([r['hit_5pct'] for r in z]),'distance_mean_m':np.mean(d) if d else 'NA','distance_p90_m':np.percentile(d,90) if d else 'NA'})
 write(OUT/'metrics_by_period.csv',metrics);fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained')
 for j,key in enumerate(('xy_nll','coverage_5pct')):
  for sp,mark in [('validation','o'),('evaluation','s')]:
   z=[r for r in metrics if r['split']==sp];ax[j].plot([r['method'] for r in z],[float(r[key]) for r in z],marker=mark,label=sp)
  ax[j].set_ylabel(key);ax[j].legend()
 fig.savefig(FIG/'method_comparison.png',dpi=180);fig.savefig(FIG/'method_comparison.pdf');plt.close(fig);write(OUT/'figure_index.csv',[{'kind':'method_comparison','png':'figures/method_comparison.png','pdf':'figures/method_comparison.pdf'}]);return metrics,rows,ck['epoch']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--evaluate-only',action='store_true');ap.add_argument('--finalize-only',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True);protected={str(p):sha(p) for p in (SRC,FACE,B0,B0W,V2)};t0=time.perf_counter();data,features,mean,std,mf,mm,avail=setup();td=event_days(data,data.splits['train']);train_events=sum(int(data.counts[i,2:4].sum()) for i in td);assert len(td)==164 and train_events==515;dump(OUT/'protocol.json',{'seed':42,'input_dim':21,'hidden':16,'parameters':369,'history':'D-9..D-1','geometry':'D-2','training_days':164,'training_events':train_events,'plan_expected_events':514,'count_reconciliation':'canonical domain_data actual is 515; use source truth','max_epochs':50,'patience':8});dump(OUT/'feature_manifest.json',{'activity_features':6,'geometry_features':5,'mining_features':10,'activity_mean':mean.tolist(),'activity_std':std.tolist(),'mining':mm,'face_available_at_assumption':'D-2 reported_valid assumed available; available_at mostly unrecorded'});write(OUT/'availability_trace.csv',avail)
 if a.preflight:print(json.dumps({'status':'preflight_passed','geometry_valid_rate':np.mean([r['geometry_valid'] for r in avail]),'mining_valid_rate':np.mean([r['mining_S7_valid'] for r in avail]),'train_days':len(td),'train_events':train_events}));return
 steps=0
 if not (a.evaluate_only or a.finalize_only):
  if (CK/'last.pt').exists() and torch.load(CK/'last.pt',map_location='cpu',weights_only=False).get('training_complete'):steps=int(torch.load(CK/'last.pt',map_location='cpu',weights_only=False)['optimizer_steps'])
  else:steps=train(data,features,torch.device('cuda'))
 elif (CK/'last.pt').exists():steps=int(torch.load(CK/'last.pt',map_location='cpu',weights_only=False).get('optimizer_steps',0))
 metrics,rows,ep=evaluate(data,features,torch.device('cuda'),steps);after={str(p):sha(p) for p in (SRC,FACE,B0,B0W,V2)};q={(r['split'],r['method']):r for r in metrics};consistent=all(float(q[(sp,'S')]['xy_nll'])<float(q[(sp,'B0')]['xy_nll']) and float(q[(sp,'S')]['coverage_5pct'])>float(q[(sp,'B0')]['coverage_5pct']) for sp in ('validation','evaluation'));checks={'status':'completed_and_stopped','training_runs':1,'seed':42,'optimizer_steps':steps,'selected_epoch':ep,'event_rows':len(rows),'events':175,'protected_unchanged':protected==after,'dual_period_success':consistent,'promotion_recommended':consistent};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',checks);dump(OUT/'runtime.json',{'seconds':time.perf_counter()-t0,'gpu':torch.cuda.get_device_name(0),'peak_MiB':torch.cuda.max_memory_allocated()/2**20});dump(OUT/'source_model_manifest.json',{'protected_sha256':protected});(OUT/'README_中文.md').write_text('# 共享CD直接XY排序单候选\n\n'+f"状态：`completed_and_stopped`；唯一seed42，best epoch={ep}，optimizer steps={steps}。\n\n"+'\n'.join(f"- {sp} {m}: NLL={float(q[(sp,m)]['xy_nll']):.4f}, 5%覆盖={float(q[(sp,m)]['coverage_5pct']):.3f}" for sp in ('validation','evaluation') for m in ('S','B0','H_AB','H_CD'))+f"\n\n双期一致成功判定：{consistent}。单seed且后期为回顾评价，不证明AB或采动因果贡献；未启动后续实验。\n",encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(checks),flush=True)
if __name__=='__main__':main()