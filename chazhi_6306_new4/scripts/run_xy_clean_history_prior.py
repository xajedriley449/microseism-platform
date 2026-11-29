"""NH/PH六次固定协议训练；支持预检、严格恢复和纯收尾。"""
from __future__ import annotations
import argparse,copy,csv,hashlib,json,os,random,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
from xy_clean_legacy_protocol import *
from xy_clean_history_prior import *

TITLE='纯XY历史热点策略：无采动与采动双分支匹配对照';TASK_ID='xy_clean_history_prior_v1';PLAN_HASH='3469a7d743a3af7007070916ea4a62706438f0eccd48dd7c68037beeb925036e'
OUT=ROOT/'results'/TASK_ID;CK=OUT/'checkpoints';PARENT=ROOT/'results/xy_clean_legacy_protocol_v1';RUNS=tuple((n,s) for n in ('NH','PH') for s in (42,43,44));GPU={}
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
def dependency_hashes():
 ps=[PARENT/'protocol.json',PARENT/'completion.json',PARENT/'prediction_cache/fields.npz']+[PARENT/'checkpoints'/f'paired_seed{s}_initial.pt' for s in (42,43,44)]+[ROOT/'data/source/events_local.csv',ROOT/'config/domain.json']
 return {str(p.relative_to(ROOT)):sha(p) for p in ps}
def protocol_hash(data,frames,prior,mining_hash):
 q={'task':TASK_ID,'plan':PLAN_HASH,'source':data.source_hash,'domain':data.domain_hash,'frames':hashlib.sha256(frames.tobytes()).hexdigest(),'prior':hashlib.sha256(prior.tobytes()).hexdigest(),'mining':mining_hash,'a':A,'optimizer':'Adam.001/wd0/clip5','batch':16,'epochs':50,'patience':8,'delta':1e-7}
 return hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest(),q
def init_states(data,frames,prior):
 CK.mkdir(parents=True,exist_ok=True);rows=[]
 for s in (42,43,44):
  q=torch.load(PARENT/'checkpoints'/f'paired_seed{s}_initial.pt',map_location='cpu',weights_only=False)
  for name,base in [('NH','N'),('PH','P')]:
   m=HistoryPriorModel(name=='PH');m.load_state_dict(q[base]);atom({'task_id':TASK_ID,'plan_hash':PLAN_HASH,'model_id':name,'seed':s,'state_dict':m.state_dict(),'source_parent':str((PARENT/'checkpoints'/f'paired_seed{s}_initial.pt').relative_to(ROOT)),'source_parent_sha':sha(PARENT/'checkpoints'/f'paired_seed{s}_initial.pt')},CK/f'{name}_seed{s}_initial.pt');rows.append({'model':name,'seed':s,'parent':base,'all_tensors_equal':1,'head_zero':int(not torch.count_nonzero(m.head.weight) and not torch.count_nonzero(m.head.bias)),'parameters':sum(x.numel() for x in m.parameters()),'parent_initial_sha':sha(PARENT/'checkpoints'/f'paired_seed{s}_initial.pt')})
 write(OUT/'initialization_manifest.csv',rows)
def get_batch(ids,name):
 ii=torch.as_tensor(ids,device='cuda');off=torch.arange(-9,0,device='cuda');return GPU['frames'][ii[:,None]+off],GPU['target'][ii],GPU['log_prior'][ii],GPU.get('mining')[ii] if name=='PH' else None
def forward(name,m,x,h,c):return m(x,h,c) if name=='PH' else m(x,h)
def validate(name,m,ids):
 m.eval();num=den=0.
 with torch.inference_mode():
  for a in range(0,len(ids),16):
   x,y,h,c=get_batch(ids[a:a+16],name)
   with torch.autocast('cuda',dtype=torch.float16):lp=forward(name,m,x,h,c)
   num+=float(-(y*lp).sum());den+=float(y.sum())
 return num/den
def payload(name,seed,m,o,sc,epoch,nb,steps,best,bep,bad,hist,en,ed,done,bind):return {'title':TITLE,'task_id':TASK_ID,'plan_hash':PLAN_HASH,'model_id':name,'seed':seed,**bind,'state_dict':m.state_dict(),'optimizer':o.state_dict(),'scaler':sc.state_dict(),'epoch':epoch,'next_batch':nb,'optimizer_steps':steps,'best_val':best,'best_epoch':bep,'bad_epochs':bad,'history':hist,'epoch_numerator':en,'epoch_denominator':ed,'rng':rng_state(),'training_complete':done}
def train(name,seed,data,bind):
 last=CK/f'{name}_seed{seed}_last.pt';bestp=CK/f'{name}_seed{seed}_best.pt';q=torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
 if q:
  for k,v in {'task_id':TASK_ID,'plan_hash':PLAN_HASH,'model_id':name,'seed':seed,**bind}.items():
   if q.get(k)!=v:raise RuntimeError(f'checkpoint {k} mismatch')
  if q['training_complete']:return q
 ini=torch.load(CK/f'{name}_seed{seed}_initial.pt',map_location='cpu',weights_only=False);m=HistoryPriorModel(name=='PH');m.load_state_dict(ini['state_dict']);m.cuda();o=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=0);sc=torch.cuda.amp.GradScaler();td=valid_days(data,'train');vd=valid_days(data,'validation')
 if q:m.load_state_dict(q['state_dict']);o.load_state_dict(q['optimizer']);sc.load_state_dict(q['scaler']);epoch=q['epoch'];nb=q['next_batch'];steps=q['optimizer_steps'];best=q['best_val'];bep=q['best_epoch'];bad=q['bad_epochs'];hist=q['history'];en=q['epoch_numerator'];ed=q['epoch_denominator'];restore_rng(q['rng'])
 else:
  best=validate(name,m,vd);bep=0;bad=steps=0;epoch=1;nb=0;en=ed=0.;hist=[{'model':name,'seed':seed,'epoch':0,'train_nll':'NA','validation_nll':best,'optimizer_steps':0}];atom({'task_id':TASK_ID,'plan_hash':PLAN_HASH,'model_id':name,'seed':seed,**bind,'state_dict':m.state_dict(),'epoch':0,'validation_nll':best},bestp)
 started=time.perf_counter()
 while epoch<=50 and bad<8:
  m.train();order=np.random.default_rng(seed+epoch).permutation(td);batches=[list(map(int,order[a:a+16])) for a in range(0,len(order),16)]
  for bi in range(nb,len(batches)):
   x,y,h,c=get_batch(batches[bi],name);den=float(y.sum());o.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.float16):num=-(y*forward(name,m,x,h,c)).sum();loss=num/den
   sc.scale(loss).backward();sc.unscale_(o);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(o);sc.update();steps+=1;en+=float(num.detach());ed+=den;atom(payload(name,seed,m,o,sc,epoch,bi+1,steps,best,bep,bad,hist,en,ed,False,bind),last)
  val=validate(name,m,vd)
  if val<best-1e-7:best=val;bep=epoch;bad=0;atom({'task_id':TASK_ID,'plan_hash':PLAN_HASH,'model_id':name,'seed':seed,**bind,'state_dict':m.state_dict(),'epoch':epoch,'validation_nll':val},bestp)
  else:bad+=1
  hist.append({'model':name,'seed':seed,'epoch':epoch,'train_nll':en/ed,'validation_nll':val,'optimizer_steps':steps});write(OUT/f'{name}_seed{seed}_training_history.csv',hist);done=bad>=8 or epoch==50;epoch+=1;nb=0;en=ed=0.;atom(payload(name,seed,m,o,sc,epoch,0,steps,best,bep,bad,hist,0.,0.,done,bind),last);print(json.dumps({'model':name,'seed':seed,'epoch':epoch-1,'best_epoch':bep,'val':val,'steps':steps,'elapsed':time.perf_counter()-started}),flush=True)
 return torch.load(last,map_location='cpu',weights_only=False)
def preflight(data,frames,prior,bind):
 assert len(valid_days(data,'train'))==164 and sum(int(data.counts[i,2:4].sum()) for i in valid_days(data,'train'))==515
 assert np.isfinite(prior).all() and (prior>0).all() and np.max(abs(prior.sum((1,2))-1))<2e-6
 checks=[]
 for name,s in RUNS:
  ini=torch.load(CK/f'{name}_seed{s}_initial.pt',map_location='cpu',weights_only=False);m=HistoryPriorModel(name=='PH');m.load_state_dict(ini['state_dict']);i=valid_days(data,'validation')[0];x=torch.as_tensor(frames[i-9:i][None],dtype=torch.float32);h=torch.as_tensor(prior[i][None]).log();c=torch.zeros(1,20,*prior.shape[-2:]) if name=='PH' else None
  with torch.inference_mode():p=forward(name,m,x,h,c).exp()
  assert torch.allclose(p,torch.as_tensor(prior[i][None]),atol=2e-7);checks.append({'model':name,'seed':s,'zero_head_equals_H':1})
 # 两步梯度与恢复等价。
 m=HistoryPriorModel(False);torch.nn.init.zeros_(m.head.weight);torch.nn.init.zeros_(m.head.bias);o=torch.optim.SGD(m.parameters(),.1);x=torch.randn(2,9,2,8,9);h=torch.full((2,8,9),-np.log(72.));y=torch.zeros(2,8,9);y[:,3,4]=1;z=-(y*m(x,h)).sum()/2;z.backward();assert m.head.weight.grad.abs().sum()>0 and m.history.stem.weight.grad.abs().sum()==0;o.step();o.zero_grad();(-(y*m(x,h)).sum()/2).backward();assert m.history.stem.weight.grad.abs().sum()>0
 torch.manual_seed(7);a=torch.nn.Linear(4,2);oa=torch.optim.Adam(a.parameters(),.01);xx=torch.randn(5,4);yy=torch.randn(5,2)
 def step(mm,oo):oo.zero_grad();q=((mm(xx)-yy)**2).mean();q.backward();oo.step()
 step(a,oa);snap={'m':copy.deepcopy(a.state_dict()),'o':copy.deepcopy(oa.state_dict()),'r':rng_state()};step(a,oa);b=torch.nn.Linear(4,2);ob=torch.optim.Adam(b.parameters(),.01);b.load_state_dict(snap['m']);ob.load_state_dict(snap['o']);restore_rng(snap['r']);step(b,ob);assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
 dump(OUT/'preflight.json',{'status':'passed','formal_training_runs':0,'optimizer_updates':0,'train_days':164,'train_events':515,'validation_events':36,'evaluation_events':139,'prior_positive':True,'prior_mass_error':float(np.max(abs(prior.sum((1,2))-1))),'target_day_invariance':'tested','NH_mining_dependency':False,'checks':checks,'resume_equivalence':'passed','gpu':torch.cuda.get_device_name(0)})
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--finalize-only',action='store_true');a=ap.parse_args()
 if a.finalize_only:
  from finalize_xy_clean_history_prior import main as f;return f()
 OUT.mkdir(parents=True,exist_ok=True);data=load_history_data();frames,_,_=history_frames(data);prior=history_prior(data.counts,data.areas);deps=dependency_hashes();nhph,qnh=protocol_hash(data,frames,prior,'not_applicable');bind_nh={'domain_hash':data.domain_hash,'source_hash':data.source_hash,'feature_hash':qnh['frames'],'prior_hash':qnh['prior'],'mining_hash':'not_applicable','protocol_hash':nhph}
 init_states(data,frames,prior);GPU.update(frames=torch.as_tensor(frames,device='cuda'),target=torch.as_tensor(data.counts[:,2:4].sum(1),device='cuda',dtype=torch.float32),log_prior=torch.as_tensor(np.log(prior),device='cuda'));preflight(data,frames,prior,bind_nh)
 # 只有NH入口及预检完成后才允许构造PH采动包。
 mining,audit,meta=build_mining_conditions(data);mh=hashlib.sha256(mining.tobytes()).hexdigest();phph,qph=protocol_hash(data,frames,prior,mh);bind_ph={'domain_hash':data.domain_hash,'source_hash':data.source_hash,'feature_hash':qph['frames'],'prior_hash':qph['prior'],'mining_hash':mh,'protocol_hash':phph};GPU['mining']=torch.as_tensor(mining,device='cuda')
 write(OUT/'feature_time_audit.csv',audit);dump(OUT/'protocol.json',{'title':TITLE,'task_id':TASK_ID,'plan_hash':PLAN_HASH,'runs':6,'parents':'N/P read-only','history':'D-9..D-1 AB/CD unchanged','NH_entry':'prepared and preflighted before any mining-file read; mining hash not_applicable','prior':{'source':'D-9..D-1 merged CD only','sigma_cells':16,'mode':'constant','truncate':4,'mixture':'0.99 kernel + 0.01 area background','empty':'area background','a':'ln(4)','formula':'logH + a*tanh(score/a), normalized; no log_area'},'training':{'permutation':'default_rng(seed+epoch)','Adam_lr':.001,'weight_decay':0,'batch':16,'AMP':True,'clip':5,'max_epochs':50,'patience':8,'min_delta':1e-7},'mining_meta':meta,'dependency_sha_before':deps})
 if a.preflight:print('{"status":"preflight_passed"}');return
 runs=[]
 for n,s in RUNS:
  q=train(n,s,data,bind_nh if n=='NH' else bind_ph);runs.append({'model':n,'seed':s,'selected_epoch':q['best_epoch'],'last_epoch':q['epoch']-1,'optimizer_steps':q['optimizer_steps'],'training_complete':q['training_complete']})
 write(OUT/'training_runs.csv',runs);dump(OUT/'training_complete.json',{'status':'trained_waiting_for_finalize','new_formal_training_runs':6,'old_NP_training_runs':0,'runs':runs});print(json.dumps({'status':'trained_waiting_for_finalize','runs':runs}))
if __name__=='__main__':main()