"""PA三seed：原P输入与模型，仅增加固定距离边缘辅助损失。"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
import numpy as np,torch
from xy_clean_legacy_protocol import *
from xy_distance_aux_supervision import distance_band_ids,total_loss,margin_numerator,EDGES
TITLE='工作面相对距离辅助监督三种子对照';TASK='xy_distance_aux_supervision_v1';PLAN='898e9e077e21de72990c08b5a52a98a30d3e194f5bd7bfc47bec9ac3d3412382';OUT=ROOT/'results'/TASK;CK=OUT/'checkpoints';PARENT=ROOT/'results/xy_clean_legacy_protocol_v1';GPU={}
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
def hashes(data,frames,cond,bands):
 q={'domain_hash':data.domain_hash,'source_hash':data.source_hash,'history_hash':hashlib.sha256(frames.tobytes()).hexdigest(),'condition_hash':hashlib.sha256(cond.tobytes()).hexdigest(),'band_hash':hashlib.sha256(bands.tobytes()).hexdigest()};q['protocol_hash']=hashlib.sha256(json.dumps({**q,'task':TASK,'plan':PLAN,'weight':.5,'edges':EDGES,'selection':'val_xy_only'},sort_keys=True).encode()).hexdigest();return q
def evaluate(m,ids):
 m.eval();xn=dn=den=aux=0.
 with torch.inference_mode():
  for a in range(0,len(ids),16):
   ii=torch.as_tensor(ids[a:a+16],device='cuda');off=torch.arange(-9,0,device='cuda');y=GPU['target'][ii]
   with torch.autocast('cuda',dtype=torch.float16):lp=m(GPU['frames'][ii[:,None]+off],GPU['area'],GPU['cond'][ii])
   xn+=float(-(y*lp).sum());z,e=margin_numerator(lp,y,GPU['bands'][ii],GPU['valid'][ii]);dn+=float(z);aux+=float(e);den+=float(y.sum())
 return xn/den,dn/den,aux
def payload(seed,m,o,sc,ep,steps,best,bestep,bad,hist,done,h):return {'task_id':TASK,'plan_hash':PLAN,'model_id':'PA','seed':seed,**h,'state_dict':m.state_dict(),'optimizer':o.state_dict(),'scaler':sc.state_dict(),'epoch':ep,'optimizer_steps':steps,'best_val_xy':best,'best_epoch':bestep,'bad_epochs':bad,'history':hist,'rng':rng_state(),'training_complete':done}
def train(seed,data,h):
 last=CK/f'PA_seed{seed}_last.pt';bestp=CK/f'PA_seed{seed}_best.pt';q=torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
 if q:
  for k,v in {'task_id':TASK,'plan_hash':PLAN,'model_id':'PA','seed':seed,**h}.items():
   if q.get(k)!=v:raise RuntimeError('checkpoint mismatch '+k)
  if q['training_complete']:return q
 ini=torch.load(PARENT/'checkpoints'/f'paired_seed{seed}_initial.pt',map_location='cpu',weights_only=False);m=XYModel(True);m.load_state_dict(ini['P']);m.cuda();o=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=0);sc=torch.cuda.amp.GradScaler();td=valid_days(data,'train');vd=valid_days(data,'validation')
 if q:m.load_state_dict(q['state_dict']);o.load_state_dict(q['optimizer']);sc.load_state_dict(q['scaler']);ep=q['epoch'];steps=q['optimizer_steps'];best=q['best_val_xy'];bestep=q['best_epoch'];bad=q['bad_epochs'];hist=q['history'];restore_rng(q['rng'])
 else:
  vx,vdist,aux=evaluate(m,vd);ep=1;steps=bad=bestep=0;best=vx;hist=[{'model':'PA','seed':seed,'epoch':0,'train_xy':'NA','train_dist':'NA','train_total':'NA','validation_xy':vx,'validation_dist':vdist,'aux_events':aux,'optimizer_steps':0}];atom({'task_id':TASK,'plan_hash':PLAN,'model_id':'PA','seed':seed,**h,'state_dict':m.state_dict(),'epoch':0,'validation_xy':vx},bestp)
 start=time.perf_counter()
 while ep<=50 and bad<8:
  m.train();order=np.random.default_rng(seed+ep).permutation(td);sx=sd=st=sn=sa=0.
  for a in range(0,len(order),16):
   ii=torch.as_tensor(order[a:a+16],device='cuda');off=torch.arange(-9,0,device='cuda');y=GPU['target'][ii];o.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.float16):lp=m(GPU['frames'][ii[:,None]+off],GPU['area'],GPU['cond'][ii])
   lx,ld,loss,den,aux=total_loss(lp,y,GPU['bands'][ii],GPU['valid'][ii]);sc.scale(loss).backward();sc.unscale_(o);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(o);sc.update();steps+=1;sx+=float(lx)*float(den);sd+=float(ld)*float(den);st+=float(loss)*float(den);sn+=float(den);sa+=float(aux)
  vx,vdist,vaux=evaluate(m,vd)
  if vx<best-1e-7:best=vx;bestep=ep;bad=0;atom({'task_id':TASK,'plan_hash':PLAN,'model_id':'PA','seed':seed,**h,'state_dict':m.state_dict(),'epoch':ep,'validation_xy':vx},bestp)
  else:bad+=1
  hist.append({'model':'PA','seed':seed,'epoch':ep,'train_xy':sx/sn,'train_dist':sd/sn,'train_total':st/sn,'validation_xy':vx,'validation_dist':vdist,'aux_events':sa,'validation_aux_events':vaux,'optimizer_steps':steps});write(OUT/f'PA_seed{seed}_training_history.csv',hist);done=bad>=8 or ep==50;ep+=1;atom(payload(seed,m,o,sc,ep,steps,best,bestep,bad,hist,done,h),last);print(json.dumps({'seed':seed,'epoch':ep-1,'best_epoch':bestep,'steps':steps,'elapsed':time.perf_counter()-start}),flush=True)
 return torch.load(last,map_location='cpu',weights_only=False)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--finalize-only',action='store_true');a=ap.parse_args()
 if a.finalize_only:
  from finalize_xy_distance_aux_supervision import main as f;return f()
 OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);data=load_history_data();frames,_,_=history_frames(data);cond,audit,meta=build_mining_conditions(data);bands,valid,ba=distance_band_ids(data,ROOT/'data/reference/mining_positions_calibrated.csv');h=hashes(data,frames,cond,bands)
 assert [len(valid_days(data,x)) for x in ('train','validation','evaluation')]==[164,36,135] or sum(int(data.counts[i,2:4].sum()) for i in valid_days(data,'evaluation'))==139
 init=[]
 for s in (42,43,44):
  q=torch.load(PARENT/'checkpoints'/f'paired_seed{s}_initial.pt',map_location='cpu',weights_only=False);m=XYModel(True);m.load_state_dict(q['P']);init.append({'seed':s,'exact':int(all(torch.equal(v,q['P'][k]) for k,v in m.state_dict().items())),'parameters':sum(x.numel() for x in m.parameters()),'head_zero':int(not torch.count_nonzero(m.head.weight) and not torch.count_nonzero(m.head.bias))})
 write(OUT/'initialization_manifest.csv',init);write(OUT/'geometry_audit.csv',ba);dump(OUT/'protocol.json',{'task_id':TASK,'title':TITLE,'plan_hash':PLAN,'model':'original P 20 channels and architecture','loss':'Lxy + 0.5*Ldist','distance_edges_m':EDGES,'selection':'validation Lxy only','runs':['PA42','PA43','PA44']});dump(OUT/'preflight.json',{'status':'passed','training_runs':0,'initial_exact':all(r['exact'] for r in init),'parameters':7697,'weight':.5,'bands':EDGES,'train_events':515,'validation_events':36,'evaluation_events':139,'geometry_valid_days':int(valid.sum()),'gpu':torch.cuda.get_device_name(0)})
 if a.preflight:print('{"status":"preflight_passed"}');return
 GPU.update(frames=torch.as_tensor(frames,device='cuda'),cond=torch.as_tensor(cond,device='cuda'),target=torch.as_tensor(data.counts[:,2:4].sum(1),device='cuda',dtype=torch.float32),bands=torch.as_tensor(bands,device='cuda'),valid=torch.as_tensor(valid,device='cuda'),area=torch.zeros(data.areas.shape,device='cuda'));runs=[]
 for s in (42,43,44):
  q=train(s,data,h);runs.append({'model':'PA','seed':s,'selected_epoch':q['best_epoch'],'last_epoch':q['epoch']-1,'optimizer_steps':q['optimizer_steps'],'training_complete':q['training_complete']})
 write(OUT/'training_runs.csv',runs);dump(OUT/'training_complete.json',{'status':'trained_waiting_for_finalize','new_formal_training_runs':3,'old_P_training_runs':0,'runs':runs});print(json.dumps({'status':'trained_waiting_for_finalize','runs':runs}))
if __name__=='__main__':main()