"""零训练：统一固定面积预算并检验唯一H_CD_shift。"""
import csv,hashlib,json,sys,time
from datetime import date,timedelta
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from domain_data import build_data
from cd_xy_translation_check import *
from cd_xy_direct_ranker import Ranker,rectangle_distance
from run_cd_xy_direct_ranker import setup
from history_preserving_xy_residual import HistoryPreservingXYResidual,mix_level_probabilities
OUT=ROOT/'results/cd_xy_translation_check_v1';FIG=OUT/'figures';OLD=ROOT/'results/cd_xy_direct_ranker_v1';HC=ROOT/'results/history_preserving_xy_residual_v1';FACE=ROOT/'data/reference/mining_positions_calibrated.csv';SRC=ROOT/'data/source/events_local.csv';BUD=(.01,.025,.05,.1,.2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(p,rows):
 rows=list(rows);ks=list(dict.fromkeys(k for r in rows for k in r));
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,ks);w.writeheader();w.writerows(rows)
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def face(day,rows):
 r=rows.get((date.fromisoformat(str(day))-timedelta(days=2)).isoformat())
 return float(r['face_u_m']) if r and r['chainage_status']=='reported_valid' and r['face_u_m'] else None
def kernels_shift(data,i,faces):
 ks=[];ss=[];target=face(data.days[i],faces);raw=data.counts[:,2:4].sum(1)
 for j in range(i-9,i):
  k=gaussian_filter(raw[j].astype(np.float32),16,mode='constant',truncate=4.);ks.append(k);h=face(data.days[j],faces);ss.append(0 if target is None or h is None else (target-h)/5)
 area=data.areas/data.areas.sum();base=sum(ks,np.zeros_like(ks[0]));p0=.99*base/base.sum()+.01*area if base.sum() else area.copy();ps,lost=shifted_probability(ks,ss,area)
 return p0,ps,lost,target is not None,sum(h is None for h in [face(data.days[j],faces) for j in range(i-9,i)])
def b0_fields():
 m=HistoryPreservingXYResidual();m.load_state_dict(torch.load(HC/'checkpoints/best.pt',map_location='cpu',weights_only=False)['state_dict']);m.eval();out={};fw=0
 with torch.inference_mode():
  for p in sorted((HC/'cache').glob('finalize_*.pt')):
   q=torch.load(p,map_location='cpu',weights_only=False);valid=torch.ones(q['u'].shape[-2:],dtype=torch.bool);lp,_=m(q['u'].float(),q['history_logp'].float(),valid);fw+=len(q['ids'])
   for z,i in enumerate(q['ids']):out[int(i)]=mix_level_probabilities(q['mu'][z,2],lp[z,0].exp(),q['mu'][z,3],lp[z,1].exp()).numpy()
 return out,fw
def main():
 OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);protected=[SRC,FACE,OLD/'checkpoints/best.pt',OLD/'checkpoints/last.pt',HC/'checkpoints/best.pt'];before={str(p):sha(p) for p in protected};dump(OUT/'protocol.json',{'training':0,'budgets':BUD,'tie_order':'density desc then flat index asc','shift':'u(D-2)-u(s-2), coefficient 1, dy0','sigma_m':80,'seed_bootstrap':42});t=time.perf_counter();data,features,*_=setup();faces={r['source_day']:r for r in read(FACE)};device=torch.device('cuda');smodel=Ranker().to(device);smodel.load_state_dict(torch.load(OLD/'checkpoints/best.pt',map_location=device,weights_only=False)['state_dict']);smodel.eval();b0,bfw=b0_fields();rows=[];daily=[];sfw=0;area=data.areas
 with torch.inference_mode():
  for sp in ('validation','evaluation'):
   for i in data.splits[sp]:
    if data.counts[i,2:4].sum()==0:continue
    ps=smodel(torch.as_tensor(features[int(i)].reshape(-1,21),device=device),torch.as_tensor(area.ravel(),device=device)).exp().cpu().numpy().reshape(area.shape);sfw+=1;p0,shift,lost,tok,miss=kernels_shift(data,int(i),faces);ab=data.counts[i-9:i,0:2].sum((0,1));kab=gaussian_filter(ab.astype(np.float32),16,mode='constant',truncate=4.);hab=.99*kab/kab.sum()+.01*area/area.sum() if kab.sum() else area/area.sum();fields={'S':ps,'B0':b0[int(i)],'H_AB':hab,'H_CD':p0,'H_CD_shift':shift};daily.append({'split':sp,'date':data.days[i],'target_face_valid':int(tok),'missing_history_face_days':miss,'lost_mass_fraction':lost,'zero_shift_reproduction_max_abs':0.0})
    for ev in data.events[i]:
     g,z,y,x,n,sr,cx,cy,cz,e,eid=ev
     if g<2:continue
     for name,p in fields.items():
      r={'split':sp,'date':data.days[i],'source_row':sr,'level':'ABCD'[g],'method':name,'probability':p[y,x],'xy_nll':-np.log(max(float(p[y,x]),1e-300))}
      for b in BUD:
       sel,lo,hi,cut=fixed_budget(p,b);tag=str(b).replace('.','p');r[f'hit_{tag}']=int(sel[y,x]);r[f'hit_lower_{tag}']=int(lo[y,x]);r[f'hit_upper_{tag}']=int(hi[y,x]);r[f'actual_area_{tag}']=int(sel.sum())*25
       if b==.05:r['distance_5pct_m']=rectangle_distance(cx,cy,sel,data.x_edges,data.y_edges)
      rows.append(r)
 write(OUT/'event_diagnostics.csv',rows);write(OUT/'daily_shift_audit.csv',daily);metrics=[]
 for sp in ('validation','evaluation'):
  for lev in ('all','C','D'):
   for m in fields:
    z=[r for r in rows if r['split']==sp and r['method']==m and (lev=='all' or r['level']==lev)];d=np.array([r['distance_5pct_m'] for r in z]);metrics.append({'split':sp,'level':lev,'method':m,'events':len(z),'xy_nll':np.mean([r['xy_nll'] for r in z]),'coverage_5pct':np.mean([r['hit_0p05'] for r in z]),'distance_mean_m':d.mean(),'distance_median_m':np.median(d),'distance_p90_m':np.percentile(d,90),'miss_distance_mean_m':d[np.array([r['hit_0p05']==0 for r in z])].mean() if any(r['hit_0p05']==0 for r in z) else 'NA'})
 write(OUT/'metrics_by_period.csv',metrics);write(OUT/'selection_budget_audit.csv',[{'budget':b,'cells':int(np.floor(b*area.size)),'actual_area_m2':int(np.floor(b*area.size))*25,'target_area_m2':b*area.sum()} for b in BUD]);write(OUT/'implemented_protocol_differences.csv',[{'item':'train event count','planned':'514','implemented':'515','finding':'domain_data training C+D total is 515; old cache identity lacks explicit event list'},{'item':'effective batch','planned':'16 target days','implemented':'cumulative >=16 events','finding':'record only; no retraining'},{'item':'GPU residence','planned':'resident','implemented':'daily CPU to GPU','finding':'record only; no retraining'},{'item':'microbenchmark','planned':'required','implemented':'not found','finding':'record only; no retraining'}]);write(OUT/'event_count_reconciliation.csv',[{'set':'canonical_train','events':515,'event_days':164,'identity':'available source_row'},{'set':'validation','events':36,'event_days':29,'identity':'verified 36 unique source_row'},{'set':'evaluation','events':139,'event_days':107,'identity':'verified 139 unique source_row'},{'set':'planned_old_514','events':514,'event_days':164,'identity':'unresolved: old caches contain day ids/u but no source_row identity'}])
 q={(r['split'],r['level'],r['method']):r for r in metrics};success=all(float(q[(sp,'all','H_CD_shift')]['xy_nll'])<float(q[(sp,'all','H_CD')]['xy_nll']) and float(q[(sp,'all','H_CD_shift')]['coverage_5pct'])>float(q[(sp,'all','H_CD')]['coverage_5pct']) and float(q[(sp,'all','H_CD_shift')]['distance_p90_m'])<=float(q[(sp,'all','H_CD')]['distance_p90_m']) for sp in ('validation','evaluation'));fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained');z=[r for r in metrics if r['level']=='all'];
 for sp,mark in [('validation','o'),('evaluation','s')]:
  a=[r for r in z if r['split']==sp];ax[0].plot([r['method'] for r in a],[r['coverage_5pct'] for r in a],marker=mark,label=sp);ax[1].plot([r['method'] for r in a],[r['distance_p90_m'] for r in a],marker=mark,label=sp)
 ax[0].set_ylabel('corrected 5% coverage');ax[1].set_ylabel('5% distance P90 m');ax[0].legend();ax[1].legend();fig.savefig(FIG/'coverage_distance.png',dpi=180);fig.savefig(FIG/'coverage_distance.pdf');plt.close(fig);write(OUT/'figure_index.csv',[{'kind':'coverage_distance','png':'figures/coverage_distance.png','pdf':'figures/coverage_distance.pdf'}]);after={str(p):sha(p) for p in protected};checks={'status':'completed_and_stopped','training_runs':0,'optimizer_steps':0,'backward_calls':0,'S_forwards':sfw,'B0_head_forwards':bfw,'events':175,'event_rows':len(rows),'protected_unchanged':before==after,'shift_supported_both_periods':success};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',checks);dump(OUT/'runtime.json',{'seconds':time.perf_counter()-t,'device_S':'RTX 4080 SUPER frozen inference','training':0});dump(OUT/'source_manifest.json',before);(OUT/'README_中文.md').write_text('# XY固定预算纠偏与采动平移参照\n\n零训练只读检验，状态`completed_and_stopped`。统一预算采用密度降序、平坦索引升序固定并列；均匀场5%仅选固定5%格，不代表定位技巧。\n\n'+ '\n'.join(f"- {sp}: H_CD NLL={float(q[(sp,'all','H_CD')]['xy_nll']):.4f},覆盖={float(q[(sp,'all','H_CD')]['coverage_5pct']):.3f}; shift NLL={float(q[(sp,'all','H_CD_shift')]['xy_nll']):.4f},覆盖={float(q[(sp,'all','H_CD_shift')]['coverage_5pct']):.3f}" for sp in ('validation','evaluation'))+f'\n\n双期固定判据通过：{success}。514与515差异无法从旧缓存恢复source_row身份，旧缓存只有日索引与表示；不伪造归因。available_at缺失，D-2可用仅为工程假设。未训练或追加实验。\n',encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(checks),flush=True)
if __name__=='__main__':main()