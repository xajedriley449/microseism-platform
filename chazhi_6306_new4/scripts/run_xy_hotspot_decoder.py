"""仅训练入口：P条件下grid与固定八热点匹配训练。"""
import argparse,csv,json,random,sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
from domain_data import build_data
from mining_features import build as mining_build
from xy_hotspot_decoder import *
from run_cd_xy_translation_check import read,write,dump,sha
OUT=ROOT/'results/xy_hotspot_decoder_v1';CK=OUT/'checkpoints';REF=ROOT/'data/reference';OLD=ROOT/'results/xy_plan_conditioned_v1'
GPU={}
def setup():
 d=build_data();p=json.loads((OLD/'protocol.json').read_text(encoding='utf8'));mean=np.array(p['normalization']['mean'][:2],np.float32);std=np.array(p['normalization']['std'][:2],np.float32);raw=np.stack([np.log1p(d.counts[:,0:2].sum(1)),np.log1p(d.counts[:,2:4].sum(1))],1).astype(np.float32);frames=((raw-mean[None,:,None,None])/std[None,:,None,None]).astype(np.float16)
 mf,trace,mm=mining_build(d.days,d.splits['train']);prod={r['source_day']:r for r in read(REF/'production_daily.csv')};face={r['source_day']:r for r in read(REF/'mining_positions_calibrated.csv')};q=float(mm['q95_train_advance_m']);yc=(d.y_edges[:-1]+d.y_edges[1:])/2;xc=(d.x_edges[:-1]+d.x_edges[1:])/2;Y,X=np.meshgrid(yc,xc,indexing='ij');conds=[];tr=[]
 for i,day in enumerate(d.days):
  fr=face.get(str(day));pr=prod.get(str(day));ok=bool(fr and fr['chainage_status']=='reported_valid' and fr.get('interpolated','0') not in ('1','true'))
  if ok:u=float(fr['face_u_m']);mid=(float(fr['v_min_m'])+float(fr['v_max_m']))/2;z=[(X-u)/80,np.abs(X-u)/80,(Y-mid)/80,np.abs(Y-mid)/80,np.ones_like(X)]
  else:z=[np.zeros_like(X)]*5
  av=bool(pr and pr['advance_valid']=='1');a=float(pr['advance_m']) if av else 0;z += [np.full_like(X,np.log1p(max(a,0))/np.log1p(max(1,q)) if av else 0),np.full_like(X,av)];ov=bool(pr and pr['opinion_valid']=='1');op=pr['production_opinion'] if ov else '';z += [np.full_like(X,ov and op=='正常生产'),np.full_like(X,ov and op!='正常生产'),np.full_like(X,ov)];z += [np.full_like(X,v) for v in mf[i]];conds.append(np.stack(z).astype(np.float16));tr.append({'date':day,'geometry_valid':int(ok),'advance_valid':int(av),'opinion_valid':int(ov),'source_rows':pr['source_rows'] if pr else ''})
 return d,frames,np.stack(conds),tr,mm
def valid_days(d,sp):return [int(i) for i in d.splits[sp] if i>=9 and d.counts[i,2:4].sum()>0]
def models(d):return {'grid':GridXY(),'hotspot':HotspotXY((d.x_edges[:-1]+d.x_edges[1:])/2,(d.y_edges[:-1]+d.y_edges[1:])/2)}
def batch(d,frames,cond,ids,dev):
 if dev=='cuda' and GPU:
  ii=torch.as_tensor(ids,device='cuda');off=torch.arange(-9,0,device='cuda');return GPU['frames'][ii[:,None]+off],GPU['cond'][ii],GPU['target'][ii]
 return torch.as_tensor(np.stack([frames[i-9:i] for i in ids]),device=dev),torch.as_tensor(cond[ids],device=dev),torch.as_tensor(d.counts[ids,2:4].sum(1),device=dev)
def validation(m,d,frames,cond,ids,micro):
 m.eval();s=n=0.;la=torch.zeros(d.areas.shape,device='cuda')
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
  for a in range(0,len(ids),micro):x,c,y=batch(d,frames,cond,ids[a:a+micro],'cuda');lp=m(x,c,la);s+=float(-(y*lp).sum());n+=float(y.sum())
 return s/n
def benchmark(name,m,d,frames,cond):
 ids=valid_days(d,'train')[:16];rows=[];la=torch.zeros(d.areas.shape,device='cuda')
 for micro in (1,2,4,8,16):
  try:
   q=type(m)(*((((d.x_edges[:-1]+d.x_edges[1:])/2,(d.y_edges[:-1]+d.y_edges[1:])/2) if name=='hotspot' else ()))) .cuda();opt=torch.optim.Adam(q.parameters(),1e-3);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();t0=None
   for rep in range(8):
    if rep==3:torch.cuda.synchronize();t0=time.perf_counter()
    opt.zero_grad(set_to_none=True);den=sum(int(d.counts[i,2:4].sum()) for i in ids)
    for a in range(0,16,micro):
     x,c,y=batch(d,frames,cond,ids[a:a+micro],'cuda')
     with torch.autocast('cuda',dtype=torch.float16):loss=-(y*q(x,c,la)).sum()/den
     loss.backward()
    opt.step();torch.cuda.synchronize()
   torch.cuda.synchronize();sec=(time.perf_counter()-t0)/5;rows.append({'model':name,'microbatch':micro,'seconds_effective16':sec,'peak_MiB':torch.cuda.max_memory_allocated()/2**20,'feasible':1})
  except torch.cuda.OutOfMemoryError:rows.append({'model':name,'microbatch':micro,'seconds_effective16':'NA','peak_MiB':'NA','feasible':0});torch.cuda.empty_cache()
 ok=[r for r in rows if r['feasible'] and 16384-float(r['peak_MiB'])>=2048];return rows,int(min(ok,key=lambda r:float(r['seconds_effective16']))['microbatch'])
def train(name,m,d,frames,cond,micro):
 m=m.cuda();opt=torch.optim.Adam(m.parameters(),1e-3);scaler=torch.cuda.amp.GradScaler();td=valid_days(d,'train');vd=valid_days(d,'validation');la=torch.zeros(d.areas.shape,device='cuda');best=validation(m,d,frames,cond,vd,micro);hist=[{'epoch':0,'train_nll':'NA','val_nll':best,'steps':0}];bad=steps=0;torch.save({'state_dict':m.state_dict(),'epoch':0,'val_nll':best},CK/f'{name}_best.pt')
 for ep in range(1,51):
  m.train();order=np.random.default_rng(42+ep).permutation(td);tot=nev=0
  for a in range(0,len(order),16):
   ids=list(map(int,order[a:a+16]));den=sum(int(d.counts[i,2:4].sum()) for i in ids);opt.zero_grad(set_to_none=True)
   for b in range(0,len(ids),micro):
    x,c,y=batch(d,frames,cond,ids[b:b+micro],'cuda')
    with torch.autocast('cuda',dtype=torch.float16):lp=m(x,c,la);loss=-(y*lp).sum()/den
    scaler.scale(loss).backward();tot+=float(-(y*lp.detach()).sum());nev+=int(y.sum())
   scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);scaler.step(opt);scaler.update();steps+=1
  v=validation(m,d,frames,cond,vd,micro)
  if v<best-1e-7:best=v;bad=0;torch.save({'state_dict':m.state_dict(),'epoch':ep,'val_nll':v},CK/f'{name}_best.pt')
  else:bad+=1
  hist.append({'epoch':ep,'train_nll':tot/nev,'val_nll':v,'steps':steps});write(OUT/f'{name}_training_history.csv',hist);last={'state_dict':m.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'epoch':ep,'next_batch':0,'steps':steps,'best_val':best,'bad_epochs':bad,'rng_torch':torch.get_rng_state(),'rng_numpy':np.random.get_state()[1].tolist(),'training_complete':bad>=8 or ep==50};torch.save(last,CK/f'{name}_last.pt');print(json.dumps({'model':name,**hist[-1]}),flush=True)
  if bad>=8:break
 return steps,ep
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);d,frames,cond,trace,mm=setup();td=valid_days(d,'train');assert len(td)==164 and sum(int(d.counts[i,2:4].sum()) for i in td)==515;write(OUT/'train_event_manifest.csv',[{'date':d.days[i],'source_row':e[5],'level':'ABCD'[e[0]]} for i in td for e in d.events[i] if e[0]>=2]);write(OUT/'feature_trace.csv',trace);GPU.update(frames=torch.as_tensor(frames,device='cuda'),cond=torch.as_tensor(cond,device='cuda'),target=torch.as_tensor(d.counts[:,2:4].sum(1),device='cuda',dtype=torch.float32));torch.manual_seed(42);np.random.seed(42);random.seed(42);common=CommonEncoder();ms=models(d)
 for m in ms.values():m.common.load_state_dict(common.state_dict())
 torch.save({'common':common.state_dict(),'grid':ms['grid'].state_dict(),'hotspot':ms['hotspot'].state_dict(),'seed':42},CK/'common_initial.pt');rows=[];micros={}
 for n,m in ms.items():r,micros[n]=benchmark(n,m,d,frames,cond);rows+=r
 write(OUT/'microbatch_benchmark.csv',rows);dump(OUT/'protocol.json',{'seed':42,'history_channels':['log1p_raw_AB','log1p_raw_CD'],'normalization_source':'old P first two channels','condition':'D actual_as_plan, implemented 20 order','K':8,'effective_batch_days':16,'gpu_resident':True,'benchmark':'3 warmup + 5 timed, synchronized','microbatch':micros,'parameters':{n:parameter_count(m) for n,m in ms.items()},'mining':mm});dump(OUT/'preflight.json',{'status':'passed','train_days':164,'train_events':515,'validation_events':36,'evaluation_events':139,'gpu':torch.cuda.get_device_name(0),'formal_training_runs':0,'benchmark_optimizer_clones':10,'gpu_resident_frames_conditions_targets':True})
 if a.preflight:print(json.dumps({'status':'preflight_passed','microbatch':micros}));return
 steps={};epochs={}
 for n,m in ms.items():
  last=CK/f'{n}_last.pt'
  if last.exists() and torch.load(last,map_location='cpu',weights_only=False).get('training_complete'):q=torch.load(last,map_location='cpu',weights_only=False);steps[n]=q['steps'];epochs[n]=q['epoch']
  else:steps[n],epochs[n]=train(n,m,d,frames,cond,micros[n])
 dump(OUT/'training_complete.json',{'status':'trained_waiting_for_finalize','formal_training_runs':2,'steps':steps,'epochs':epochs});print(json.dumps({'status':'trained_waiting_for_finalize','steps':steps,'epochs':epochs}),flush=True)
if __name__=='__main__':main()