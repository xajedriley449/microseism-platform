"""统一旧协议N/P训练入口：P42只读复用，新增训练最多五次。"""
from __future__ import annotations
import argparse,copy,csv,hashlib,json,os,random,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
from xy_clean_legacy_protocol import *

TITLE="纯XY统一旧协议：复用P42的无采动与采动匹配对照";TASK_ID="xy_clean_legacy_protocol_v1";PLAN_HASH="e7e53d1955960dbf86f76df2241e008f784dfbd71c237d19510e73f64b8d484f"
OUT=ROOT/'results'/TASK_ID;CK=OUT/'checkpoints';OLD=ROOT/'results/xy_hotspot_decoder_v1';RUNS=(("N",42),("N",43),("N",44),("P",43),("P",44));GPU={}
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def write(p,rows):
 rows=list(rows);f=list(dict.fromkeys(k for r in rows for k in r));h=Path(p).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(h,f);w.writeheader();w.writerows(rows);h.close()
def atom(x,p):
 t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(x,t)
 for i in range(20):
  try:os.replace(t,p);return
  except PermissionError:
   if i==19:raise
   time.sleep(.1*(i+1))
def hashes(data,frames,mining=None):
 f=hashlib.sha256(frames.tobytes()).hexdigest();m=hashlib.sha256(mining.tobytes()).hexdigest() if mining is not None else None
 proto=hashlib.sha256(json.dumps({'task':TASK_ID,'plan':PLAN_HASH,'source':data.source_hash,'domain':data.domain_hash,'feature':f,'mining':m,'optimizer':'Adam.001/wd0/clip5','batch':16,'epochs':50,'patience':8,'delta':1e-7},sort_keys=True).encode()).hexdigest()
 return {'domain_hash':data.domain_hash,'source_hash':data.source_hash,'feature_hash':f,'mining_hash':m,'protocol_hash':proto}
def gate(data,frames,mining):
 ci=torch.load(OLD/'checkpoints/common_initial.pt',map_location='cpu',weights_only=False);best=torch.load(OLD/'checkpoints/grid_best.pt',map_location='cpu',weights_only=False);last=torch.load(OLD/'checkpoints/grid_last.pt',map_location='cpu',weights_only=False)
 old=np.load(OLD/'prediction_cache/new_fields.npz'); ids=list(map(int,old['ids'][:3]));m=XYModel(True);m.load_state_dict(state_from_old_grid(best['state_dict'],True));m.cuda().eval();x=torch.as_tensor(frames,device='cuda');c=torch.as_tensor(mining,device='cuda');ii=torch.tensor(ids,device='cuda');off=torch.arange(-9,0,device='cuda')
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):new=m(x[ii[:,None]+off],torch.zeros(data.areas.shape,device='cuda'),c[ii]).exp().cpu().numpy()
 diff=float(np.max(np.abs(new-old['grid'][:3])));checks={'common_grid_exact':all(torch.equal(v,ci['grid']['common.'+k]) for k,v in ci['common'].items()),'head_zero':not torch.count_nonzero(ci['grid']['head.weight']) and not torch.count_nonzero(ci['grid']['head.bias']),'best_epoch18':best['epoch']==18,'last_complete':last['training_complete'] and last['epoch']==26 and last['steps']==286,'train_manifest_equal':sha(OLD/'train_event_manifest.csv')==sha(ROOT/'results/xy_clean_mining_ablation_v1/train_event_manifest.csv'),'cache_forward_max_abs_diff':diff,'cache_tolerance':2e-6,'cache_forward_pass':diff<=2e-6}
 passed=all(checks[k] for k in ('common_grid_exact','head_zero','best_epoch18','last_complete','train_manifest_equal','cache_forward_pass'))
 ev={'status':'passed' if passed else 'failed','checks':checks,'reused_model':'P42','reused_existing':True,'formal_training_runs_this_task':0,'evidence_sha':{str(p.relative_to(ROOT)):sha(p) for p in [OLD/'checkpoints/common_initial.pt',OLD/'checkpoints/grid_best.pt',OLD/'checkpoints/grid_last.pt',OLD/'grid_training_history.csv',OLD/'protocol.json',OLD/'prediction_cache/new_fields.npz',ROOT/'src/xy_hotspot_decoder.py',ROOT/'scripts/run_xy_hotspot_decoder.py']}}
 dump(OUT/'P42_reuse_gate.json',ev);return ev,ci
def init(data,frames,mining,ci,hs,audit,meta):
 CK.mkdir(parents=True,exist_ok=True);write(OUT/'feature_time_audit.csv',audit);write(OUT/'train_event_manifest.csv',[{'date':data.days[i],'source_row':e[3],'level':'ABCD'[e[0]]} for i in valid_days(data,'train') for e in data.events[i] if e[0]>=2])
 dump(OUT/'protocol.json',{'title':TITLE,'task_id':TASK_ID,'plan_hash':PLAN_HASH,'new_formal_runs_max':5,'P42':'reused_existing epoch18','seeds':[42,43,44],'history':'D-9..D-1 raw-count log1p AB/CD; old stats','models':{'N':'8->16 no mining interface/dependency','P':'28->16 old 20 conditions'},'training':{'permutation':'default_rng(seed+epoch)','Adam_lr':.001,'weight_decay':0,'effective_batch':16,'microbatch':16,'AMP':True,'clip':5,'max_epochs':50,'patience':8,'min_delta':1e-7},'mining_meta':meta})
 mans=[]
 for s in (42,43,44):
  n,p=initial_pair(s,ci);q={'task_id':TASK_ID,'plan_hash':PLAN_HASH,'seed':s,'N':n.state_dict(),'P':p.state_dict(),'hashes':hs,'head_zero':not torch.count_nonzero(n.head.weight) and not torch.count_nonzero(p.head.weight),'shared_history_equal':all(torch.equal(v,p.history.state_dict()[k]) for k,v in n.history.state_dict().items()),'fusion_first8_equal':torch.equal(n.fusion.weight,p.fusion.weight[:,:8]),'fusion_bias_equal':torch.equal(n.fusion.bias,p.fusion.bias),'parameters_N':sum(x.numel() for x in n.parameters()),'parameters_P':sum(x.numel() for x in p.parameters())};atom(q,CK/f'paired_seed{s}_initial.pt');mans.append({k:v for k,v in q.items() if k not in ('N','P','hashes')})
 write(OUT/'initialization_manifest.csv',mans)
def check_payload(q,name,seed,hs):
 for k,v in {'task_id':TASK_ID,'plan_hash':PLAN_HASH,'model_id':name,'seed':seed,**hs}.items():
  if q.get(k)!=v:raise RuntimeError(f'checkpoint {k} mismatch')
def batch(data,ids,name):
 ii=torch.as_tensor(ids,device='cuda');off=torch.arange(-9,0,device='cuda');return GPU['frames'][ii[:,None]+off],GPU['target'][ii],GPU.get('mining')[ii] if name=='P' else None
def forward(name,m,x,c):return m(x,GPU['log_area'],c) if name=='P' else m(x,GPU['log_area'])
def validate(name,m,data,ids):
 m.eval();num=den=0.
 with torch.inference_mode():
  for a in range(0,len(ids),16):
   x,y,c=batch(data,ids[a:a+16],name)
   with torch.autocast('cuda',dtype=torch.float16):lp=forward(name,m,x,c)
   num+=float(-(y*lp).sum());den+=float(y.sum())
 return num/den
def payload(name,seed,m,o,s,epoch,next_batch,steps,best,bestep,bad,hist,enum,eden,complete,hs):return {'title':TITLE,'task_id':TASK_ID,'plan_hash':PLAN_HASH,'model_id':name,'seed':seed,**hs,'state_dict':m.state_dict(),'optimizer':o.state_dict(),'scaler':s.state_dict(),'epoch':epoch,'next_batch':next_batch,'optimizer_steps':steps,'best_val':best,'best_epoch':bestep,'bad_epochs':bad,'history':hist,'epoch_numerator':enum,'epoch_denominator':eden,'rng':rng_state(),'training_complete':complete}
def train(name,seed,data,hs):
 last,bestp=CK/f'{name}_seed{seed}_last.pt',CK/f'{name}_seed{seed}_best.pt';q=torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
 if q:check_payload(q,name,seed,hs)
 if q and q['training_complete']:return q
 ini=torch.load(CK/f'paired_seed{seed}_initial.pt',map_location='cpu',weights_only=False);m=XYModel(name=='P');m.load_state_dict(ini[name]);m.cuda();o=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=0);sc=torch.cuda.amp.GradScaler();td=valid_days(data,'train');vd=valid_days(data,'validation')
 if q:m.load_state_dict(q['state_dict']);o.load_state_dict(q['optimizer']);sc.load_state_dict(q['scaler']);epoch=q['epoch'];nb=q['next_batch'];steps=q['optimizer_steps'];best=q['best_val'];bestep=q['best_epoch'];bad=q['bad_epochs'];hist=q['history'];enum=q['epoch_numerator'];eden=q['epoch_denominator'];restore_rng(q['rng'])
 else:
  best=validate(name,m,data,vd);bestep=0;bad=steps=0;epoch=1;nb=0;enum=eden=0.;hist=[{'model':name,'seed':seed,'epoch':0,'train_nll':'NA','validation_nll':best,'optimizer_steps':0}];atom({'task_id':TASK_ID,'plan_hash':PLAN_HASH,'model_id':name,'seed':seed,**hs,'state_dict':m.state_dict(),'epoch':0,'validation_nll':best},bestp)
 started=time.perf_counter()
 while epoch<=50 and bad<8:
  m.train();order=np.random.default_rng(seed+epoch).permutation(td);batches=[list(map(int,order[a:a+16])) for a in range(0,len(order),16)]
  for bi in range(nb,len(batches)):
   ids=batches[bi];x,y,c=batch(data,ids,name);den=float(y.sum());o.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.float16):num=-(y*forward(name,m,x,c)).sum();loss=num/den
   sc.scale(loss).backward();sc.unscale_(o);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(o);sc.update();steps+=1;enum+=float(num.detach());eden+=den;atom(payload(name,seed,m,o,sc,epoch,bi+1,steps,best,bestep,bad,hist,enum,eden,False,hs),last)
  val=validate(name,m,data,vd)
  if val<best-1e-7:best=val;bestep=epoch;bad=0;atom({'task_id':TASK_ID,'plan_hash':PLAN_HASH,'model_id':name,'seed':seed,**hs,'state_dict':m.state_dict(),'epoch':epoch,'validation_nll':val},bestp)
  else:bad+=1
  hist.append({'model':name,'seed':seed,'epoch':epoch,'train_nll':enum/eden,'validation_nll':val,'optimizer_steps':steps});write(OUT/f'{name}_seed{seed}_training_history.csv',hist);complete=bad>=8 or epoch==50;epoch+=1;nb=0;enum=eden=0.;atom(payload(name,seed,m,o,sc,epoch,0,steps,best,bestep,bad,hist,0.,0.,complete,hs),last);print(json.dumps({'model':name,'seed':seed,'epoch':epoch-1,'best_epoch':bestep,'val':val,'steps':steps,'elapsed':time.perf_counter()-started}),flush=True)
 return torch.load(last,map_location='cpu',weights_only=False)
def preflight(data,frames,mining,ci,hs):
 rows=[];td=valid_days(data,'train');assert len(td)==164 and sum(int(data.counts[i,2:4].sum()) for i in td)==515;assert sum(int(data.counts[i,2:4].sum()) for i in valid_days(data,'validation'))==36;assert sum(int(data.counts[i,2:4].sum()) for i in valid_days(data,'evaluation'))==139
 for s in (42,43,44):
  ini=torch.load(CK/f'paired_seed{s}_initial.pt',map_location='cpu',weights_only=False)
  n,p=initial_pair(s,ci);n.load_state_dict(ini['N']);p.load_state_dict(ini['P']);x=torch.as_tensor(frames[:2+9][:2],dtype=torch.float32) if False else torch.as_tensor(np.stack([frames[0:9],frames[1:10]]),dtype=torch.float32);c=torch.as_tensor(mining[9:11],dtype=torch.float32);la=torch.zeros(data.areas.shape)
  with torch.inference_mode():a=n(x,la);b=p(x,la,c)
  assert torch.equal(a,b) and torch.allclose(a.exp().sum((1,2)),torch.ones(2));rows.append({'seed':s,'initial_equal':1,'uniform':int(float(a.std())<1e-7)})
 # 两步隔离梯度：首步head，更新后上游路径有限。
 n,_=initial_pair(42,ci);opt=torch.optim.SGD(n.parameters(),.1);x=torch.randn(2,9,2,8,9);la=torch.zeros(8,9);y=torch.zeros(2,8,9);y[:,3,4]=1
 loss=-(y*n(x,la)).sum()/2;loss.backward();assert n.head.weight.grad.abs().sum()>0 and n.history.stem.weight.grad.abs().sum()==0;opt.step();opt.zero_grad();(-(y*n(x,la)).sum()/2).backward();assert torch.isfinite(n.history.stem.weight.grad).all() and n.history.stem.weight.grad.abs().sum()>0
 # 合成恢复等价：保存模型/优化器/RNG后，恢复分支与不中断分支下一步逐张量一致。
 torch.manual_seed(7);a=torch.nn.Linear(4,2);oa=torch.optim.Adam(a.parameters(),.01);xx=torch.randn(5,4);yy=torch.randn(5,2)
 def step(mm,oo):oo.zero_grad();z=((mm(xx)-yy)**2).mean();z.backward();oo.step()
 step(a,oa);snap={'model':copy.deepcopy(a.state_dict()),'optimizer':copy.deepcopy(oa.state_dict()),'rng':rng_state()};step(a,oa)
 b=torch.nn.Linear(4,2);ob=torch.optim.Adam(b.parameters(),.01);b.load_state_dict(snap['model']);ob.load_state_dict(snap['optimizer']);restore_rng(snap['rng']);step(b,ob)
 assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
 dump(OUT/'preflight.json',{'status':'passed','formal_training_runs':0,'optimizer_updates':0,'P42_gate':'passed','train_days':164,'train_events':515,'validation_events':36,'evaluation_events':139,'ABCD':[6553,6088,637,54],'gpu':torch.cuda.get_device_name(0),'checks':rows,'synthetic_gradient_test':'passed','synthetic_resume_equivalence':'passed'})
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--finalize-only',action='store_true');a=ap.parse_args()
 if a.finalize_only:
  from finalize_xy_clean_legacy_protocol import main as f;return f()
 OUT.mkdir(parents=True,exist_ok=True);data=load_history_data();frames,mean,std=history_frames(data);mining,audit,meta=build_mining_conditions(data);hs=hashes(data,frames,mining);g,ci=gate(data,frames,mining)
 if g['status']!='passed':print(json.dumps(g));return
 init(data,frames,mining,ci,hs,audit,meta);GPU.update(frames=torch.as_tensor(frames,device='cuda'),target=torch.as_tensor(data.counts[:,2:4].sum(1),device='cuda',dtype=torch.float32),mining=torch.as_tensor(mining,device='cuda'),log_area=torch.zeros(data.areas.shape,device='cuda'));preflight(data,frames,mining,ci,hs)
 if a.preflight:print('{"status":"preflight_passed"}');return
 runs=[]
 for n,s in RUNS:
  q=train(n,s,data,hs);runs.append({'model':n,'seed':s,'selected_epoch':q['best_epoch'],'last_epoch':q['epoch']-1,'optimizer_steps':q['optimizer_steps'],'training_complete':q['training_complete'],'status':'new_training'})
 runs.append({'model':'P','seed':42,'selected_epoch':18,'last_epoch':26,'optimizer_steps':286,'training_complete':True,'status':'reused_existing_not_counted'})
 write(OUT/'training_runs.csv',runs);dump(OUT/'training_complete.json',{'status':'trained_waiting_for_finalize','new_formal_training_runs':5,'reused_existing_runs':1,'runs':runs});print(json.dumps({'status':'trained_waiting_for_finalize','runs':runs}),flush=True)
if __name__=='__main__':main()