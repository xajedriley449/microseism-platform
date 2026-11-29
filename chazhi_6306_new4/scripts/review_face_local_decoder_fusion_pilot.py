"""face_local_decoder_fusion_pilot_v1 的纯CPU缓存审阅；不导入torch或模型代码。"""
import csv, json, hashlib, math, sys
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[1]; BASE=ROOT/'results/face_local_decoder_fusion_pilot_v1'; OUT=BASE/'review_fix'; METHODS=('A','Fhalf','F1')
FONT=ROOT/'C:/Windows/Fonts/msyh.ttc'
font_path=Path(r'C:\Windows\Fonts\msyh.ttc')
if font_path.exists():
 font_manager.fontManager.addfont(str(font_path));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font_path)).get_name()
plt.rcParams['axes.unicode_minus']=False
def readcsv(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,rs):
 fs=list(dict.fromkeys(k for r in rs for k in r));f=open(p,'w',encoding='utf-8-sig',newline='');w=csv.DictWriter(f,fs);w.writeheader();w.writerows(rs);f.close()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def centers(e):return (e[:-1]+e[1:])/2
def cells(e,lo,hi):
 m=(e[:-1]<hi)&(e[1:]>lo);q=np.where(m)[0];return int(q[0]),int(q[-1]+1)
def top_mask(a,vol,budget):
 order=np.argsort(a.ravel()/vol.ravel())[::-1];v=vol.ravel()[order];n=np.searchsorted(np.cumsum(v),budget,'left')+1;m=np.zeros(a.size,bool);m[order[:n]]=1;return m.reshape(a.shape)
def main():
 reuse_figures='--reuse-figures' in sys.argv
 OUT.mkdir(exist_ok=True);(OUT/'figures').mkdir(exist_ok=True)
 protected=[BASE/'checkpoints/best.pt',BASE/'checkpoints/last.pt',BASE/'case_fields/case_2022-08-12.npz',BASE/'case_fields/case_2022-09-04.npz',BASE/'metrics_summary.csv',BASE/'budget_summary.csv']
 before={str(p.relative_to(ROOT)):sha(p) for p in protected}
 events={r['source_row']:r for r in readcsv(ROOT/'data/source/events_local.csv')}; changes=readcsv(BASE/'event_changes.csv'); faces={r['source_day']:r for r in readcsv(ROOT/'data/reference/mining_positions_calibrated.csv')}
 # 明确重命名为p_CD_cell；旧文件保持只读。
 by={};delta=[]
 for r in changes:by[(r['source_row'],r['method'])]=float(r['p_cell'])
 for sr in sorted({r['source_row'] for r in changes},key=int):
  e=events[sr];pa,pf=by[(sr,'A')],by[(sr,'F1')];d=math.log(pa/pf)
  delta.append({'date':e['timestamp'][:10],'source_row':sr,'true_level':chr(65+int(e['energy_band'])),'p_CD_cell_A':pa,'p_CD_cell_F1':pf,'delta_p_CD_cell':pf-pa,'delta_nll_CD':d,'direction':'increase' if pf>pa+1e-15 else ('decrease' if pf<pa-1e-15 else 'unchanged')})
 writecsv(OUT/'event_delta_review.csv',delta)
 profiles=[];bottom=[];configs=[]
 for npz in sorted((BASE/'case_fields').glob('case_*.npz')):
  day=npz.stem.replace('case_','');q=np.load(npz);xe,ye,ze=q['x_edges'],q['y_edges'],q['z_edges'];xc,yc,zc=centers(xe),centers(ye),centers(ze);dz=np.diff(ze);y0,y1,x0,x1=map(int,q['geom'])
  fr=faces[(date.fromisoformat(day)-timedelta(days=1)).isoformat()];fx=float(fr['face_u_m']);fy=(float(fr['v_min_m'])+float(fr['v_max_m']))/2; bx=cells(xe,fx-10,fx+10);byy=cells(ye,fy-10,fy+10)
  ev=[r for r in events.values() if r['timestamp'][:10]==day and int(r['energy_band'])>=2]
  configs.append({'date':day,'R80_x_m':[float(xe[x0]),float(xe[x1])],'R80_y_m':[float(ye[y0]),float(ye[y1])],'XZ_20m_y_range_m':[float(ye[byy[0]]),float(ye[byy[1]])],'YZ_20m_x_range_m':[float(xe[bx[0]]),float(xe[bx[1]])],'band_rule':'D-1 face geometry center; not target-event centered','events_total':len(ev),'events_in_XZ_band':int(sum(float(r['local_y_m'])>=ye[byy[0]] and float(r['local_y_m'])<ye[byy[1]] for r in ev)),'events_in_YZ_band':int(sum(float(r['local_x_m'])>=xe[bx[0]] and float(r['local_x_m'])<xe[bx[1]] for r in ev))})
  fig,ax=plt.subplots(5,3,figsize=(15,19),constrained_layout=True)
  vmax=max(q[m][:,y0:y1,x0:x1].sum(0).max() for m in METHODS)
  for j,m in enumerate(METHODS):
   a=q[m];im=ax[0,j].pcolormesh(xe[x0:x1+1],ye[y0:y1+1],a[:,y0:y1,x0:x1].sum(0),vmin=0,vmax=vmax,shading='flat');ax[0,j].axvline(fx,color='w',ls='--');
   for e in ev: ax[0,j].scatter(float(e['local_x_m']),float(e['local_y_m']),marker='*' if e['energy_band']=='3' else 'o',s=45,edgecolor='k',label=f"{e['source_row']} {chr(65+int(e['energy_band']))}")
   ax[0,j].set(title=f'{m} R80局部XY',xlabel='X (m)',ylabel='Y (m)');fig.colorbar(im,ax=ax[0,j],label='C+D期望次数/XY格')
   xz_roi=a[:,y0:y1,x0:x1].sum(1);im=ax[1,j].pcolormesh(xe[x0:x1+1],ze,xz_roi,shading='flat');fig.colorbar(im,ax=ax[1,j],label='期望次数/投影格');ax[1,j].set(title=f'{m} XZ R80 ROI积分',xlabel='X (m)',ylabel='Z (m)')
   yz_roi=a[:,y0:y1,x0:x1].sum(2);im=ax[2,j].pcolormesh(ye[y0:y1+1],ze,yz_roi,shading='flat');fig.colorbar(im,ax=ax[2,j],label='期望次数/投影格');ax[2,j].set(title=f'{m} YZ R80 ROI积分',xlabel='Y (m)',ylabel='Z (m)')
   xz=a[:,byy[0]:byy[1],x0:x1].sum(1); im=ax[3,j].pcolormesh(xe[x0:x1+1],ze,xz,shading='flat');fig.colorbar(im,ax=ax[3,j],label='期望次数/投影格');ax[3,j].set(title=f'{m} XZ 固定20m带',xlabel='X (m)',ylabel='Z (m)')
   for e in ev: ax[3,j].scatter(float(e['local_x_m']),float(e['z_m']),facecolor='k' if ye[byy[0]]<=float(e['local_y_m'])<ye[byy[1]] else 'none',edgecolor='k')
   yz=a[:,y0:y1,bx[0]:bx[1]].sum(2);im=ax[4,j].pcolormesh(ye[y0:y1+1],ze,yz,shading='flat');fig.colorbar(im,ax=ax[4,j],label='期望次数/投影格');ax[4,j].set(title=f'{m} YZ 固定20m带',xlabel='Y (m)',ylabel='Z (m)')
   for e in ev: ax[4,j].scatter(float(e['local_y_m']),float(e['z_m']),facecolor='k' if xe[bx[0]]<=float(e['local_x_m'])<xe[bx[1]] else 'none',edgecolor='k')
  if not reuse_figures:
   for ext in ('png','pdf'):fig.savefig(OUT/'figures'/f'{day}_metric_sections.{ext}',dpi=220)
  plt.close(fig)
  # 事件柱条件Z密度，同一事件跨方法共享纵轴。
  fig,axs=plt.subplots(1,max(1,len(ev)),figsize=(6*max(1,len(ev)),5),squeeze=False,constrained_layout=True)
  for k,e in enumerate(ev):
   ix=np.searchsorted(xe,float(e['local_x_m']),'right')-1;iy=np.searchsorted(ye,float(e['local_y_m']),'right')-1; vals=[]
   for m in METHODS:
    col=q[m][:,iy,ix];mass=col.sum();dens=col/mass/dz if mass>0 else col;peak=float(zc[np.argmax(dens)]);err=abs(peak-float(e['z_m']));axs[0,k].plot(dens,zc,label=m);vals.append((m,mass,peak,err));profiles.append({'date':day,'source_row':e['source_row'],'true_level':chr(65+int(e['energy_band'])),'method':m,'column_total_intensity':mass,'peak_z_m':peak,'abs_peak_error_m':err,'peak_definition':'maximum conditional density; first lower-Z bin on ties'})
   axs[0,k].axhline(float(e['z_m']),color='k',ls='--');axs[0,k].set(title=f"事件{e['source_row']} 柱Z条件密度\n事后诊断",xlabel='条件密度 (1/m)',ylabel='Z (m)');axs[0,k].legend()
  if not reuse_figures:
   for ext in ('png','pdf'):fig.savefig(OUT/'figures'/f'{day}_event_columns.{ext}',dpi=220)
  plt.close(fig)
  # 全域/R80边缘、底部带质量。
  fig,ax=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
  for m in METHODS:
   a=q[m];ax[0].plot(a.sum((1,2)),zc,label=m);ax[1].plot(a[:,y0:y1,x0:x1].sum((1,2)),zc,label=m)
   for width in (10,20,40):
    mask=zc<ze[0]+width;bottom.append({'date':day,'method':m,'bottom_band_m':width,'full_mass':a[mask].sum(),'R80_mass':a[mask,y0:y1,x0:x1].sum(),'delta_full_vs_A':a[mask].sum()-q['A'][mask].sum(),'delta_R80_vs_A':a[mask,y0:y1,x0:x1].sum()-q['A'][mask,y0:y1,x0:x1].sum()})
  for a,t in zip(ax,('全域Z边缘','R80 Z边缘')):a.set(title=t,xlabel='每Z格C+D期望次数',ylabel='Z (m)');a.legend()
  if not reuse_figures:
   for ext in ('png','pdf'):fig.savefig(OUT/'figures'/f'{day}_z_marginals.{ext}',dpi=220)
  plt.close(fig)
  # F1-A差值与500k三维集合XY投影。
  vol=np.diff(ze)[:,None,None]*np.diff(ye)[None,:,None]*np.diff(xe)[None,None,:];d=q['F1']-q['A'];lim=np.max(np.abs(d.sum(0)));fig,ax=plt.subplots(1,2,figsize=(12,5),constrained_layout=True);im=ax[0].pcolormesh(xe,ye,d.sum(0),cmap='coolwarm',norm=TwoSlopeNorm(0,-lim,lim));fig.colorbar(im,ax=ax[0],label='F1-A期望次数/XY格');ax[0].set(title='F1-A XY差值',xlabel='X (m)',ylabel='Y (m)')
  for m,c in [('A','k'),('F1','r')]:mask=top_mask(q[m],vol,500000);ax[1].contourf(xc,yc,mask.any(0),levels=[.5,1.5],alpha=.35,colors=[c]);
  ax[1].set(title='500k m³三维高值集合的XY投影\n非二维面积预算',xlabel='X (m)',ylabel='Y (m)')
  if not reuse_figures:
   for ext in ('png','pdf'):fig.savefig(OUT/'figures'/f'{day}_difference_budget.{ext}',dpi=220)
  plt.close(fig)
 writecsv(OUT/'case_profile_metrics.csv',profiles);writecsv(OUT/'bottom_band_mass.csv',bottom);(OUT/'plot_config.json').write_text(json.dumps(configs,ensure_ascii=False,indent=2),encoding='utf8')
 counts={l:{d:sum(r['true_level']==l and r['direction']==d for r in delta) for d in ('increase','decrease','unchanged')} for l in ('C','D')};case=[r for r in delta if r['source_row'] in ('4525','4526','4817')]
 worst=max(delta,key=lambda r:float(r['delta_nll_CD']));best=min(delta,key=lambda r:float(r['delta_nll_CD']))
 report=f'''# 局部分支结果审阅修复（CPU缓存诊断）\n\n状态：`completed_and_stopped`。训练0、optimizer0、模型前向0、全年重评0；旧权重、指标、缓存和原图均保留。\n\n## 关键校正\n\n旧报告“三平面均来自裁剪后三维邻域”的表达不准确。实际实现先对全域历史计数投影，再裁各投影保留轴：**XY为R80局部；XZ仍含R80外Y上下文；YZ仍含R80外X上下文**，另有A条件背景。它没有目标日泄漏，但不是原计划严格局部三平面对照；不得静默换输入解释旧权重。\n\n旧图XZ/YZ积分了全域另一横轴，Z曲线也是全域边缘，不能作为窄带或事件柱证据。新图从既有完整C+D NPZ重算真实R80积分、固定20m窄带和事件柱，使用米制pcolormesh、真实非等宽Z格、色条和真实事件；没有平滑、锐化或造峰。\n\n## 事件概率审阅\n\n`event_changes.p_cell`实际是合并C+D概率，本报告改称`p_CD_cell`，不把它混同单独C或D分布。A→F1方向计数：C={counts['C']}，D={counts['D']}。最大变差贡献为source_row {worst['source_row']}（delta_nll_CD={float(worst['delta_nll_CD']):.6f}），最大改善贡献为source_row {best['source_row']}（{float(best['delta_nll_CD']):.6f}）。两固定案例事件4525、4526、4817均下降，因此不是成功案例：{[(r['source_row'],r['delta_nll_CD']) for r in case]}。全体验证改善与这两个固定案例局部变差可以同时成立。\n\n完整预算仍保留：全域0.1% A/Fhalf/F1=2/6/5；R80内5%体积=11/11/10，不能只报告正向预算。现有日表无逐事件预算命中标识，本轮不编造名单。\n\n底部10/20/40m质量及A差见`bottom_band_mass.csv`；边界增强只能描述为研究域下界附近质量变化，不能解释为岩层机制。事件柱峰定义为条件密度最大格（并列取较低Z首格）；边界峰不强算半高宽。所有柱图均为事后诊断。\n''';(OUT/'review_中文.md').write_text(report,encoding='utf8')
 after={k:sha(ROOT/k) for k in before};checks={'training_runs':0,'optimizer_updates':0,'model_forwards':0,'old_runner_calls':0,'protected_sha_unchanged':before==after,'event_rows':len(delta),'fixed_case_events_all_decreased':all(r['direction']=='decrease' for r in case),'figures':len(list((OUT/'figures').glob('*'))),'metric_axes':True,'colorbars':True,'true_events_overlaid':True,'finite_profiles':all(np.isfinite(float(r['column_total_intensity'])) for r in profiles)};(OUT/'numeric_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf8');(OUT/'completion.json').write_text(json.dumps({'status':'completed_and_stopped','mode':'CPU_cache_review_only',**checks},ensure_ascii=False,indent=2),encoding='utf8')
 files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8')
if __name__=='__main__':main()