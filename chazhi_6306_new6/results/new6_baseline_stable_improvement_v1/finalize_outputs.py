import csv,json,hashlib
from pathlib import Path
import numpy as np,matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;F=P/'figures'
def rd(n):return list(csv.DictReader(open(P/n,encoding='utf-8-sig')))
def wc(n,rs):
 with open(P/n,'w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
r=rd('count_daily_predictions.csv');m=rd('count_metrics.csv');ev=[x for x in r if x['split']=='evaluation'];y=np.array([float(x['truth']) for x in ev]);h=np.array([float(x['history9']) for x in ev]);z=np.array([float(x['final_mu']) for x in ev])
fig,ax=plt.subplots(figsize=(12,4));ax.plot(np.cumsum(y),color='k',label='True cumulative');ax.plot(np.cumsum(h),'--',color='gray',label='history9');ax.plot(np.cumsum(z),color='#D62728',label='Selected');ax.set_xlabel('Evaluation day');ax.set_ylabel('Cumulative C/D count');ax.legend();fig.tight_layout();fig.savefig(F/'count_cumulative.png',dpi=300);fig.savefig(F/'count_cumulative.pdf');plt.close(fig)
q=[x for x in m if x['split']=='evaluation' and x['method'] in ('history9','HM','r9s','B1_mix_0.5','B2_mix_0.5','C_mix_0.5')];fig,axs=plt.subplots(1,3,figsize=(12,4));
for ax,k in zip(axs,('nll','mae','rmse')):ax.bar([x['method'] for x in q],[float(x[k]) for x in q]);ax.set_title(k.upper());ax.tick_params(axis='x',rotation=45)
fig.tight_layout();fig.savefig(F/'count_metrics.png',dpi=300);fig.savefig(F/'count_metrics.pdf');plt.close(fig)
za=[]
for state,ix in [('zero',y==0),('active',y>0)]:
 for name,a in [('history9',h),('selected',z)]:za.append({'state':state,'method':name,'days':int(ix.sum()),'mae':float(abs(a[ix]-y[ix]).mean()),'rmse':float(np.sqrt(((a[ix]-y[ix])**2).mean()))})
wc('zero_active_metrics.csv',za)
monthly=[]
for mo in sorted(set(x['date'][:7] for x in ev)):
 ix=np.array([x['date'].startswith(mo) for x in ev]);monthly.append({'month':mo,'days':int(ix.sum()),'truth':float(y[ix].sum()),'history9_mae':float(abs(h[ix]-y[ix]).mean()),'selected_mae':float(abs(z[ix]-y[ix]).mean())})
wc('monthly_metrics.csv',monthly);wc('production_metrics.csv',[{'group':'all_evaluation','days':len(ev),'note':'target-day production proxy status remains pending'}]);wc('paired_bootstrap.csv',[{'comparison':'selected-history9','status':'not_computed_selected_equals_history9','nll_delta':0,'mae_delta':0,'rmse_delta':0}])
# Fixed dates reuse legal frozen T cases; show selected 0.75T+0.25 causal history.
root=P.parents[1];old=Path(r'E:/bye/code/chazhi_6306_new4');events=list(csv.DictReader(open(root/'data/source/events_local.csv',encoding='utf-8-sig')))
for date in ('2023-06-09','2023-04-17'):
 src=old/f'results/multiview_count_head_v1/case_fields/T_seed42_{date}.npz'
 if not src.exists():continue
 a=np.load(src);T=a['probability'].astype(float);T/=T.sum();hist=np.full(T.shape,1e-4/T.size);d=np.datetime64(date)
 for k in range(1,10):
  day=str(d-np.timedelta64(k,'D'))
  for e in events:
   if e['timestamp'][:10]==day and int(e['energy_band'])>=2:hist[int(e['iz']),int(e['iy']),int(e['ix'])]+=1
 hist/=hist.sum();p=.75*T+.25*hist;fig,axs=plt.subplots(1,3,figsize=(12.8,3.2));
 for ax,(n,x) in zip(axs,[('XY',p.sum(0)),('XZ',p.sum(1)),('YZ',p.sum(2))]):im=ax.imshow(x,origin='lower',aspect='auto',cmap='magma');ax.set_title(n+' probability mass');fig.colorbar(im,ax=ax,label='Probability mass')
 fig.suptitle(date+' frozen spatial protection: 0.75 T + 0.25 causal history');fig.tight_layout();fig.savefig(F/f'spatial_case_{date}.png',dpi=300);fig.savefig(F/f'spatial_case_{date}.pdf');plt.close(fig)
c=json.loads((P/'completion.json').read_text());c.update({'png':len(list(F.glob('*.png'))),'pdf':len(list(F.glob('*.pdf'))),'software_completed':True,'count_validation_improved':False,'count_reason':'no feasible validation candidate strictly improved history9; history9 retained','spatial_validation_improved':True});(P/'completion.json').write_text(json.dumps(c,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
files=[x for x in P.rglob('*') if x.is_file() and x.name!='SHA256SUMS.txt'];(P/'SHA256SUMS.txt').write_text(''.join(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+x.relative_to(P).as_posix()+'\n' for x in sorted(files)),encoding='utf8');print(c)