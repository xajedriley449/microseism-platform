"""PS三seed训练；唯一输入变化为采动条件index 1。"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,random,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
import numpy as np,torch
from xy_clean_legacy_protocol import *
from xy_segment_distance_ablation import build_segment_conditions
TITLE='纯XY采动几何单因素：仅替换有限线段距离通道';TASK='xy_segment_distance_ablation_v1';PLAN='e722ad030b4c5c7d9a80121158ae85cded27dec5ae8210e3b05e4220eaa1bc42'
OUT=ROOT/'results'/TASK;CK=OUT/'checkpoints';PARENT=ROOT/'results/xy_clean_legacy_protocol_v1';GPU={}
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
def hs(data,frames,ps,p):
 q={'domain_hash':data.domain_hash,'source_hash':data.source_hash,'history_hash':hashlib.sha256(frames.tobytes()).hexdigest(),'ps_feature_hash':hashlib.sha256(ps.tobytes()).hexdigest(),'p_feature_hash':hashlib.sha256(p.tobytes()).hexdigest()};q['protocol_hash']=hashlib.sha256(json.dumps({**q,'task':TASK,'plan':PLAN,'optimizer':'Adam.001/wd0/clip5','batch':16,'epochs':50,'patience':8,'delta':1e-7},sort_keys=True).encode()).hexdigest();return q
def payload(seed,m,o,sc,ep,nb,steps,best,bestep,bad,hist,en,ed,done,h):return {'task_id':TASK,'plan_hash':PLAN,'model_id':'PS','seed':seed,**h,'state_dict':m.state_dict(),'optimizer':o.state_dict(),'scaler':sc.state_dict(),'epoch':ep,'next_batch':nb,'optimizer_steps':steps,'best_val':best,'best_epoch':bestep,'bad_epochs':bad,'history':hist,'epoch_numerator':en,'epoch_denominator':ed,'rng':rng_state(),'training_complete':done}
def check(q,s,h):
 for k,v in {'task_id':TASK,'plan_hash':PLAN,'model_id':'PS','seed':s,**h}.items():
  if q.get(k)!=v:raise RuntimeError('checkpoint mismatch '+k)
def val(m,data,ids):
 m.eval();num=den=0.
 with torch.inference_mode():
  for a in range(0,len(ids),16):
   ii=torch.as_tensor(ids[a:a+16],device='cuda');off=torch.arange(-9,0,device='cuda');y=GPU['target'][ii]
   with torch.autocast('cuda',dtype=torch.float16):lp=m(GPU['frames'][ii[:,None]+off],GPU['area'],GPU['ps'][ii])
   num+=float(-(y*lp).sum());den+=float(y.sum())
 return num/den
def train(seed,data,h):
 last=CK/f'PS_seed{seed}_last.pt';bestp=CK/f'PS_seed{seed}_best.pt';q=torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
 if q:check(q,seed,h)
 if q and q['training_complete']:return q
 ini=torch.load(PARENT/'checkpoints'/f'paired_seed{seed}_initial.pt',map_location='cpu',weights_only=False);m=XYModel(True);m.load_state_dict(ini['P']);m.cuda();o=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=0);sc=torch.cuda.amp.GradScaler();td=valid_days(data,'train');vd=valid_days(data,'validation')
 if q:m.load_state_dict(q['state_dict']);o.load_state_dict(q['optimizer']);sc.load_state_dict(q['scaler']);ep=q['epoch'];nb=q['next_batch'];steps=q['optimizer_steps'];best=q['best_val'];bestep=q['best_epoch'];bad=q['bad_epochs'];hist=q['history'];en=q['epoch_numerator'];ed=q['epoch_denominator'];restore_rng(q['rng'])
 else:
  best=val(m,data,vd);bestep=bad=steps=0;ep=1;nb=0;en=ed=0.;hist=[{'model':'PS','seed':seed,'epoch':0,'train_nll':'NA','validation_nll':best,'optimizer_steps':0}];atom({'task_id':TASK,'plan_hash':PLAN,'model_id':'PS','seed':seed,**h,'state_dict':m.state_dict(),'epoch':0,'validation_nll':best},bestp)
 start=time.perf_counter()
 while ep<=50 and bad<8:
  m.train();order=np.random.default_rng(seed+ep).permutation(td);batches=[order[a:a+16] for a in range(0,len(order),16)]
  for bi in range(nb,len(batches)):
   ii=torch.as_tensor(batches[bi],device='cuda');off=torch.arange(-9,0,device='cuda');y=GPU['target'][ii];den=float(y.sum());o.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.float16):num=-(y*m(GPU['frames'][ii[:,None]+off],GPU['area'],GPU['ps'][ii])).sum();loss=num/den
   sc.scale(loss).backward();sc.unscale_(o);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(o);sc.update();steps+=1;en+=float(num.detach());ed+=den;atom(payload(seed,m,o,sc,ep,bi+1,steps,best,bestep,bad,hist,en,ed,False,h),last)
  v=val(m,data,vd)
  if v<best-1e-7:best=v;bestep=ep;bad=0;atom({'task_id':TASK,'plan_hash':PLAN,'model_id':'PS','seed':seed,**h,'state_dict':m.state_dict(),'epoch':ep,'validation_nll':v},bestp)
  else:bad+=1
  hist.append({'model':'PS','seed':seed,'epoch':ep,'train_nll':en/ed,'validation_nll':v,'optimizer_steps':steps});write(OUT/f'PS_seed{seed}_training_history.csv',hist);done=bad>=8 or ep==50;ep+=1;nb=0;en=ed=0.;atom(payload(seed,m,o,sc,ep,0,steps,best,bestep,bad,hist,0.,0.,done,h),last);print(json.dumps({'seed':seed,'epoch':ep-1,'best_epoch':bestep,'steps':steps,'elapsed':time.perf_counter()-start}),flush=True)
 return torch.load(last,map_location='cpu',weights_only=False)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--finalize-only',action='store_true');a=ap.parse_args()
 if a.finalize_only:
  from finalize_xy_segment_distance_ablation import main as f;return f()
 OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);data=load_history_data();frames,_,_=history_frames(data);ps,p,diff,audit,meta=build_segment_conditions(data);h=hs(data,frames,ps,p);write(OUT/'single_channel_difference_audit.csv',diff)
 assert len(valid_days(data,'train'))==164 and sum(int(data.counts[i,2:4].sum()) for i in valid_days(data,'train'))==515
 assert sum(int(data.counts[i,2:4].sum()) for i in valid_days(data,'validation'))==36 and sum(int(data.counts[i,2:4].sum()) for i in valid_days(data,'evaluation'))==139
 delta=np.abs(ps.astype(np.float32)-p.astype(np.float32));assert np.delete(delta,1,axis=1).max()==0 and np.all(ps[:,1].astype(float)+1e-3>=p[:,1].astype(float));assert all(r['changed_channels'] in (0,1) for r in diff)
 init=[]
 for s in (42,43,44):
  q=torch.load(PARENT/'checkpoints'/f'paired_seed{s}_initial.pt',map_location='cpu',weights_only=False);m=XYModel(True);m.load_state_dict(q['P']);assert all(torch.equal(v,q['P'][k]) for k,v in m.state_dict().items());init.append({'seed':s,'state_sha':hashlib.sha256(b''.join(v.numpy().tobytes() for v in q['P'].values())).hexdigest(),'parameters':sum(x.numel() for x in m.parameters()),'head_zero':int(not torch.count_nonzero(m.head.weight) and not torch.count_nonzero(m.head.bias))})
 write(OUT/'initialization_manifest.csv',init);dump(OUT/'protocol.json',{'title':TITLE,'task_id':TASK,'plan_hash':PLAN,'only_change':'condition index1 abs(X-u)/80 -> finite proxy segment distance/80','unchanged':['other19 conditions','history','geometry validity including absent interpolated column','fusion','loss','initial states','optimizer','shuffle'],'training':{'runs':['PS42','PS43','PS44'],'max':3,'batch':16,'Adam_lr':.001,'clip':5,'epochs':50,'patience':8}});dump(OUT/'preflight.json',{'status':'passed','training_runs':0,'changed_channel_indices':[1],'other19_max_delta':float(np.delete(delta,1,axis=1).max()),'inside_identity':True,'outside_non_decrease':True,'samples':[164,515,36,139],'initial_states_exact':True,'parameters_equal':True,'gpu':torch.cuda.get_device_name(0)})
 if a.preflight:print('{"status":"preflight_passed"}');return
 GPU.update(frames=torch.as_tensor(frames,device='cuda'),ps=torch.as_tensor(ps,device='cuda'),target=torch.as_tensor(data.counts[:,2:4].sum(1),device='cuda',dtype=torch.float32),area=torch.zeros(data.areas.shape,device='cuda'));runs=[]
 for s in (42,43,44):
  q=train(s,data,h);runs.append({'model':'PS','seed':s,'selected_epoch':q['best_epoch'],'last_epoch':q['epoch']-1,'optimizer_steps':q['optimizer_steps'],'training_complete':q['training_complete']})
 write(OUT/'training_runs.csv',runs);dump(OUT/'training_complete.json',{'status':'trained_waiting_for_finalize','new_formal_training_runs':3,'old_P_training_runs':0,'runs':runs});print(json.dumps({'status':'trained_waiting_for_finalize','runs':runs}))
if __name__=='__main__':main()