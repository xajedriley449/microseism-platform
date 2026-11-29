"""只读补图：计划线、历史点、真实热点椭圆及六个事后案例。"""
import sys,csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from xy_hotspot_decoder import HotspotXY
from cd_xy_translation_check import fixed_budget
from run_xy_hotspot_decoder import setup,batch,GPU
from run_cd_xy_translation_check import read,write,dump
OUT=ROOT/'results/xy_hotspot_decoder_v1';FIG=OUT/'figures';CK=OUT/'checkpoints';FIX=('2022-09-25','2023-04-17','2023-06-09','2023-09-10')
def main():
 d,frames,cond,_,_=setup();GPU.update(frames=torch.as_tensor(frames,device='cuda'),cond=torch.as_tensor(cond,device='cuda'),target=torch.as_tensor(d.counts[:,2:4].sum(1),device='cuda',dtype=torch.float32));q=np.load(OUT/'prediction_cache/new_fields.npz');im={int(v):j for j,v in enumerate(q['ids'])};face={r['source_day']:r for r in read(ROOT/'data/reference/mining_positions_calibrated.csv')};events=read(OUT/'event_diagnostics.csv');cases=read(OUT/'posthoc_case_index.csv');dates=list(FIX)+[next(r['date'] for r in events if r['source_row']==c['source_row']) for c in cases];ids=[int(np.where(d.days==x)[0][0]) for x in dates]
 m=HotspotXY((d.x_edges[:-1]+d.x_edges[1:])/2,(d.y_edges[:-1]+d.y_edges[1:])/2).cuda();m.load_state_dict(torch.load(CK/'hotspot_best.pt',map_location='cuda',weights_only=False)['state_dict']);m.eval();x,c,_=batch(d,frames,cond,ids,'cuda')
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):w,cx,cy,s1,s2,th,_=m.parameters_decoded(x,c)
 pars={ds:(w[j].cpu().numpy(),cx[j].cpu().numpy(),cy[j].cpu().numpy(),s1[j].cpu().numpy(),s2[j].cpu().numpy(),th[j].cpu().numpy()) for j,ds in enumerate(dates)}
 np.savez_compressed(OUT/'prediction_cache/hotspot_parameters.npz',dates=np.array(dates),w=w.cpu(),cx=cx.cpu(),cy=cy.cpu(),s1=s1.cpu(),s2=s2.cpu(),theta=th.cpu())
 # 覆盖固定日期图：补历史灰点和目标日实际采动代理线。
 old=np.load(ROOT/'results/xy_plan_spatial_review_v1/prediction_cache/fields.npz');om={int(v):j for j,v in enumerate(old['ids'])};b0=np.load(ROOT/'results/xy_plan_spatial_review_v1/prediction_cache/b0_fields.npz');bm={int(v):j for j,v in enumerate(b0['ids'])};notes=[]
 for ds in FIX:
  i=int(np.where(d.days==ds)[0][0]);fields={'grid':q['grid'][im[i]],'hotspot':q['hotspot'][im[i]],'oldP':old['P'][om[i]],'B0':b0['B0'][bm[i]]};hs=np.argwhere(d.counts[i-9:i].sum((0,1))>0);y0,y1,x0,x1=0,d.areas.shape[0]-1,0,d.areas.shape[1]-1
  if len(hs):y0=max(0,hs[:,0].min()-16);y1=min(d.areas.shape[0]-1,hs[:,0].max()+16);x0=max(0,hs[:,1].min()-16);x1=min(d.areas.shape[1]-1,hs[:,1].max()+16)
  fig,ax=plt.subplots(2,4,figsize=(16,8),layout='constrained');v=max(p.max() for p in fields.values());ev=[e for e in d.events[i] if e[0]>=2];fr=face.get(ds)
  for j,(name,p) in enumerate(fields.items()):
   for rr,(xa,xb,ya,yb,title) in enumerate([(0,p.shape[1]-1,0,p.shape[0]-1,'全域'),(x0,x1,y0,y1,'历史定义局部')]):
    a=ax[rr,j];a.imshow(p,origin='lower',extent=[d.x_edges[0],d.x_edges[-1],d.y_edges[0],d.y_edges[-1]],vmin=0,vmax=v,interpolation='nearest',aspect='equal');
    if len(hs):a.scatter((d.x_edges[hs[:,1]]+d.x_edges[hs[:,1]+1])/2,(d.y_edges[hs[:,0]]+d.y_edges[hs[:,0]+1])/2,c='gray',s=3,alpha=.25)
    if fr:a.plot([float(fr['face_u_m'])]*2,[float(fr['v_min_m']),float(fr['v_max_m'])],c='magenta',lw=1.5)
    for e in ev:a.scatter(e[6],e[7],c='cyan' if e[0]==2 else 'lime',marker='x',s=32)
    for b,col in ((.01,'white'),(.05,'orange'),(.1,'red')):a.contour(fixed_budget(p,b)[0],levels=[.5],colors=col,linewidths=.5,origin='lower',extent=[d.x_edges[0],d.x_edges[-1],d.y_edges[0],d.y_edges[-1]])
    a.set_xlim(d.x_edges[xa],d.x_edges[xb+1]);a.set_ylim(d.y_edges[ya],d.y_edges[yb+1]);a.set_title(name+' '+title)
  fn='spatial_'+ds;fig.suptitle(ds+'；灰=历史，洋红=目标日实际采动代理，青=C，绿=D');fig.colorbar(ax[0,0].images[0],ax=ax);fig.savefig(FIG/(fn+'.png'),dpi=160);fig.savefig(FIG/(fn+'.pdf'));plt.close(fig);notes.append({'date':ds,'explanation_cn':'局部窗仅由D-9..D-1历史活动定义；洋红线是目标日实际采动作计划代理，不保证日初可得；不按未来事件裁剪。'})
 write(OUT/'fixed_case_explanations_cn.csv',notes)
 # 热点机制图：中心和1sigma椭圆，不作为预警选区。
 fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
 for a,ds in zip(ax.ravel(),FIX):
  i=int(np.where(d.days==ds)[0][0]);p=q['hotspot'][im[i]];a.imshow(p,origin='lower',extent=[d.x_edges[0],d.x_edges[-1],d.y_edges[0],d.y_edges[-1]],interpolation='nearest');ww,xx,yy,aa,bb,tt=pars[ds]
  for k in range(8):a.add_patch(Ellipse((xx[k],yy[k]),2*aa[k],2*bb[k],angle=np.degrees(tt[k]),fill=False,ec='white',lw=.8,alpha=min(1.,max(.2,float(ww[k+1]*6)))));a.scatter(xx[k],yy[k],s=8,c='red')
  a.set_title(ds+' 中心/1σ（机制，不是选区）')
 fig.savefig(FIG/'hotspot_mechanism.png',dpi=160);fig.savefig(FIG/'hotspot_mechanism.pdf');plt.close(fig)
 # 事后改善/恶化各3：同一色标显示grid、hotspot与差值，并标真值。
 fig,ax=plt.subplots(6,3,figsize=(12,22),layout='constrained')
 for rr,case in enumerate(cases):
  ds=next(r['date'] for r in events if r['source_row']==case['source_row']);i=int(np.where(d.days==ds)[0][0]);g=q['grid'][im[i]];h=q['hotspot'][im[i]];er=next(r for r in events if r['source_row']==case['source_row'] and r['method']=='grid');src=next(e for e in d.events[i] if str(e[5])==case['source_row']);v=max(g.max(),h.max())
  for j,(name,p) in enumerate([('grid',g),('hotspot',h),('hotspot-grid',h-g)]):
   a=ax[rr,j];a.imshow(p,origin='lower',extent=[d.x_edges[0],d.x_edges[-1],d.y_edges[0],d.y_edges[-1]],interpolation='nearest',vmin=-v if j==2 else 0,vmax=v,cmap='coolwarm' if j==2 else 'viridis');a.scatter(src[6],src[7],c='cyan' if src[0]==2 else 'lime',marker='x');a.set_title(f"{case['rank_type']} {case['rank']} row={case['source_row']} {name}\nΔNLL={float(case['nll_difference']):.3f}, hit={case['hit_pattern_5pct']}")
 fig.savefig(FIG/'posthoc_six_cases.png',dpi=150);fig.savefig(FIG/'posthoc_six_cases.pdf');plt.close(fig)
 idx=read(OUT/'figure_index.csv');idx +=[{'kind':'hotspot_mechanism','date':'four fixed','png':'figures/hotspot_mechanism.png','pdf':'figures/hotspot_mechanism.pdf'},{'kind':'posthoc_six_cases','date':'posthoc','png':'figures/posthoc_six_cases.png','pdf':'figures/posthoc_six_cases.pdf'}];write(OUT/'figure_index.csv',idx);print(json.dumps({'rendered':True,'frozen_parameter_forwards':len(ids),'training':0,'optimizer':0},ensure_ascii=False))
if __name__=='__main__':main()