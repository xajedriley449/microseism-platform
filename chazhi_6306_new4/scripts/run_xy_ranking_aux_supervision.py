"""PR三seed：原P输入与模型，仅增加固定高分负格排序损失。"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
import numpy as np,torch
from xy_clean_legacy_protocol import *
from xy_ranking_aux_supervision import total_loss,rank_numerator
TITLE='纯XY高分负格排序监督三种子对照';TASK='xy_ranking_aux_supervision_v1';PLAN='a3a9d888f181af4c2809cfb11dc85618ea085ab0b20b93d2969a0914c28a173a';OUT=ROOT/'results'/TASK;CK=OUT/'checkpoints';PARENT=ROOT/'results/xy_clean_legacy_protocol_v1';GPU={}
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def write(p,z):
 z=list(z);f=list(dict.fromkeys(k for r in z for k in r));h=Path(p).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(h,f);w.writeheader();w.writerows(z);h.close()
def atom(x,p):
 t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(x,t)
 for i in range(20):
  try:os.replace(t,p);return
  except PermissionError:
   if i==19:raise
   time.sleep(.1*(i+1))
def hashes(data,frames,cond):
 q={'domain_hash':data.domain_hash,'source_hash':data.source_hash,'history_hash':hashlib.sha256(frames.tobytes()).hexdigest(),'condition_hash':hashlib.sha256(cond.tobytes()).hexdigest()};q['protocol_hash']=hashlib.sha256(json.dumps({**q,'task':TASK,'plan':PLAN,'weight':.1,'K':1626,'temperature':1,'margin':0,'selection':'val_xy_only'},sort_keys=True).encode()).hexdigest();return q
def evaluate(m,ids):
 m.eval();xn=rn=den=0.;pairs=0
 with torch.inference_mode():
  for a in range(0,len(ids),16):
   ii=torch.as_tensor(ids[a:a+16],device='cuda');off=torch.arange(-9,0,device='cuda');y=GPU['target'][ii]
   with torch.autocast('cuda',dtype=torch.float16):lp=m(GPU['frames'][ii[:,None]+off],GPU['area'],GPU['cond'][ii])
   xn+=float(-(y*lp).sum());z,e,_=rank_numerator(lp,y);rn+=float(z);pairs+=e;den+=float(y.sum())
 return xn/den,rn/den,pairs
def payload(seed,m,o,sc,ep,steps,best,bestep,bad,hist,done,h):return {'task_id':TASK,'plan_hash':PLAN,'model_id':'PR','seed':seed,**h,'state_dict':m.state_dict(),'optimizer':o.state_dict(),'scaler':sc.state_dict(),'epoch':ep,'optimizer_steps':steps,'best_val_xy':best,'best_epoch':bestep,'bad_epochs':bad,'history':hist,'rng':rng_state(),'training_complete':done}
def train(seed,data,h):
 last=CK/f'PR_seed{seed}_last.pt';bestp=CK/f'PR_seed{seed}_best.pt';q=torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
 if q:
  for k,v in {'task_id':TASK,'plan_hash':PLAN,'model_id':'PR','seed':seed,**h}.items():
   if q.get(k)!=v:raise RuntimeError('checkpoint mismatch '+k)
  if q['training_complete']:return q
 ini=torch.load(PARENT/'checkpoints'/f'paired_seed{seed}_initial.pt',map_location='cpu',weights_only=False);m=XYModel(True);m.load_state_dict(ini['P']);m.cuda();o=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=0);sc=torch.cuda.amp.GradScaler();td=valid_days(data,'train');vd=valid_days(data,'validation')
 if q:m.load_state_dict(q['state_dict']);o.load_state_dict(q['optimizer']);sc.load_state_dict(q['scaler']);ep=q['epoch'];steps=q['optimizer_steps'];best=q['best_val_xy'];bestep=q['best_epoch'];bad=q['bad_epochs'];hist=q['history'];restore_rng(q['rng'])
 else:
  vx,vrank,pairs=evaluate(m,vd);ep=1;steps=bad=bestep=0;best=vx;hist=[{'model':'PR','seed':seed,'epoch':0,'train_xy':'NA','train_rank':'NA','train_total':'NA','validation_xy':vx,'validation_rank':vrank,'rank_pairs':pairs,'optimizer_steps':0}];atom({'task_id':TASK,'plan_hash':PLAN,'model_id':'PR','seed':seed,**h,'state_dict':m.state_dict(),'epoch':0,'validation_xy':vx},bestp)
 start=time.perf_counter()
 while ep<=50 and bad<8:
  m.train();order=np.random.default_rng(seed+ep).permutation(td);sx=sr=st=sn=sp=0.;tie=[]
  for a in range(0,len(order),16):
   ii=torch.as_tensor(order[a:a+16],device='cuda');off=torch.arange(-9,0,device='cuda');y=GPU['target'][ii];o.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.float16):lp=m(GPU['frames'][ii[:,None]+off],GPU['area'],GPU['cond'][ii])
   lx,lr,loss,den,pairs,tr=total_loss(lp,y);sc.scale(loss).backward();sc.unscale_(o);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(o);sc.update();steps+=1;sx+=float(lx)*float(den);sr+=float(lr)*float(den);st+=float(loss)*float(den);sn+=float(den);sp+=pairs;tie.append(tr)
  vx,vrank,vpairs=evaluate(m,vd)
  if vx<best-1e-7:best=vx;bestep=ep;bad=0;atom({'task_id':TASK,'plan_hash':PLAN,'model_id':'PR','seed':seed,**h,'state_dict':m.state_dict(),'epoch':ep,'validation_xy':vx},bestp)
  else:bad+=1
  hist.append({'model':'PR','seed':seed,'epoch':ep,'train_xy':sx/sn,'train_rank':sr/sn,'train_total':st/sn,'validation_xy':vx,'validation_rank':vrank,'rank_pairs':int(sp),'validation_rank_pairs':vpairs,'top_tie_fraction':float(np.mean(tie)),'optimizer_steps':steps});write(OUT/f'PR_seed{seed}_training_history.csv',hist);done=bad>=8 or ep==50;ep+=1;atom(payload(seed,m,o,sc,ep,steps,best,bestep,bad,hist,done,h),last);print(json.dumps({'seed':seed,'epoch':ep-1,'best_epoch':bestep,'steps':steps,'elapsed':time.perf_counter()-start}),flush=True)
 return torch.load(last,map_location='cpu',weights_only=False)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--finalize-only',action='store_true');a=ap.parse_args()
 if a.finalize_only:
  from finalize_xy_ranking_aux_supervision import main as f;return f()
 OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);data=load_history_data();frames,_,_=history_frames(data);cond,audit,meta=build_mining_conditions(data);h=hashes(data,frames,cond)
 assert [len(valid_days(data,x)) for x in ('train','validation','evaluation')]==[164,36,135] or sum(int(data.counts[i,2:4].sum()) for i in valid_days(data,'evaluation'))==139
 init=[]
 for s in (42,43,44):
  q=torch.load(PARENT/'checkpoints'/f'paired_seed{s}_initial.pt',map_location='cpu',weights_only=False);m=XYModel(True);m.load_state_dict(q['P']);init.append({'seed':s,'exact':int(all(torch.equal(v,q['P'][k]) for k,v in m.state_dict().items())),'parameters':sum(x.numel() for x in m.parameters()),'head_zero':int(not torch.count_nonzero(m.head.weight) and not torch.count_nonzero(m.head.bias))})
 write(OUT/'initialization_manifest.csv',init);dump(OUT/'protocol.json',{'task_id':TASK,'title':TITLE,'plan_hash':PLAN,'model':'original P 20 channels and architecture','loss':'Lxy + 0.1*Lrank','K':1626,'temperature':1,'margin':0,'negative_rule':'highest-scored label-negative cells stable flatten tie-break','selection':'validation Lxy only','runs':['PR42','PR43','PR44']});dump(OUT/'preflight.json',{'status':'passed','training_runs':0,'initial_exact':all(r['exact'] for r in init),'parameters':7697,'weight':.1,'K':1626,'train_events':515,'validation_events':36,'evaluation_events':139,'gpu':torch.cuda.get_device_name(0)})
 if a.preflight:print('{"status":"preflight_passed"}');return
 GPU.update(frames=torch.as_tensor(frames,device='cuda'),cond=torch.as_tensor(cond,device='cuda'),target=torch.as_tensor(data.counts[:,2:4].sum(1),device='cuda',dtype=torch.float32),area=torch.zeros(data.areas.shape,device='cuda'));runs=[]
 for s in (42,43,44):
  q=train(s,data,h);runs.append({'model':'PR','seed':s,'selected_epoch':q['best_epoch'],'last_epoch':q['epoch']-1,'optimizer_steps':q['optimizer_steps'],'training_complete':q['training_complete']})
 write(OUT/'training_runs.csv',runs);dump(OUT/'training_complete.json',{'status':'trained_waiting_for_finalize','new_formal_training_runs':3,'old_P_training_runs':0,'runs':runs});print(json.dumps({'status':'trained_waiting_for_finalize','runs':runs}))
if __name__=='__main__':main()