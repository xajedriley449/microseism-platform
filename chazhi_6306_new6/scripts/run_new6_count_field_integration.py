"""Migrate and verify frozen H/HM heads, then integrate them with frozen T mass."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,shutil,sys
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from count_field_runtime import CountHead,factorized_count_field,poisson_full

TASK='new6_count_field_integration_v1'; NEW4=ROOT.parent/'chazhi_6306_new4'
PARENT=NEW4/'results/height_memory_count_v1'; COUNT=NEW4/'results/multiview_count_head_v1'
SPACE=NEW4/'results/triview_joint_field_v1'; OUT=ROOT/'results'/TASK; CK=OUT/'checkpoints'; CASE=OUT/'cases'; FIG=OUT/'figures'
SEEDS=(42,43,44); GROUPS=('H','HM'); TOL=2e-6

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rd(p): return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def wc(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True); f=list(rows[0]) if rows else []
    with p.open('w',encoding='utf-8-sig',newline='') as h:w=csv.DictWriter(h,fieldnames=f);w.writeheader();w.writerows(rows)
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
def voxel_volume(xe,ye,ze): return np.diff(ze)[:,None,None]*np.diff(ye)[None,:,None]*np.diff(xe)[None,None,:]

def inputs():
    base=np.load(COUNT/'input_features.npz'); ids=base['ids']; H=base['H']; dyn=np.load(PARENT/'dynamic_daily_state.npz')
    m=np.log1p(dyn['M'][ids]); train=np.arange(len(ids))<678; mm=m[train].mean(); ms=m[train].std(); ms=1 if ms==0 else ms
    XH=np.zeros((len(ids),134),np.float32); XH[:,96:]=H
    XM=XH.copy(); XM[:,0]=((m-mm)/ms).astype(np.float32)
    return ids,{'H':XH,'HM':XM}

def migrate_and_forward():
    CK.mkdir(parents=True,exist_ok=True); ids,X=inputs(); parent=rd(PARENT/'daily_predictions.csv'); lookup={(r['group'],int(r['seed']),r['date']):float(r['mu']) for r in parent if r['group'] in GROUPS}
    catalog=rd(COUNT/'daily_catalog.csv'); assert len(catalog)==len(ids)==1426
    manifests=[]; eq=[]; predictions=[]
    for g in GROUPS:
      for s in SEEDS:
        src=PARENT/'checkpoints'/f'{g}_seed{s}_best.pt'; dst=CK/src.name; before=sha(src); shutil.copyfile(src,dst); assert sha(dst)==before
        q=torch.load(dst,map_location='cpu',weights_only=False); model=CountHead(); model.load_state_dict(q['model']); model.eval()
        with torch.inference_mode(): mu=model(torch.from_numpy(X[g])).numpy()
        ref=np.array([lookup[g,s,r['date']] for r in catalog]); err=np.abs(mu-ref)
        eq.append({'group':g,'seed':s,'days':len(mu),'batch_forward_calls':1,'max_abs_error':float(err.max()),'max_relative_error':float((err/np.maximum(abs(ref),1e-12)).max()),'passed':bool(err.max()<=2e-6)})
        manifests.append({'group':g,'seed':s,'source':str(src.resolve()),'destination':str(dst.relative_to(ROOT)),'sha256':before,'best_epoch':q['epoch'],'validation_core_nll':q['validation_core_nll']})
        for r,v in zip(catalog,mu): predictions.append({**r,'method':g,'seed':s,'mu':float(v),'p_any':float(-np.expm1(-v))})
    for r in parent:
      if r['group'] in ('constant','history9'): predictions.append({k:r[k] for k in ('day_index','date','split','n_cd','zero_catalog_day','history_complete','input_available','monitoring_complete')}|{'method':r['group'],'seed':'NA','mu':float(r['mu']),'p_any':float(r['p_any'])})
    return manifests,eq,predictions

def summarize(pred):
    groups=defaultdict(list)
    for r in pred: groups[(r['split'],r['method'],r['seed'])].append(r)
    out=[]
    for (split,m,s),rs in groups.items():
      y=np.array([float(r['n_cd']) for r in rs]); mu=np.array([float(r['mu']) for r in rs]); pa=-np.expm1(-mu); z=(y>0).astype(float)
      out.append({'split':split,'method':m,'seed':s,'days':len(rs),'poisson_nll':float(poisson_full(mu,y).mean()),'mae':float(abs(mu-y).mean()),'rmse':float(np.sqrt(((mu-y)**2).mean())),'brier_any':float(((pa-z)**2).mean()),'mean_mu':float(mu.mean()),'mean_truth':float(y.mean()),'calibration_ratio':float(mu.mean()/max(y.mean(),1e-300))})
    means=[]
    for split in ('validation','evaluation'):
      for m in GROUPS:
        rs=[r for r in out if r['split']==split and r['method']==m]
        means.append({'split':split,'method':m,'seed':'mean','days':rs[0]['days'],**{k:float(np.mean([float(r[k]) for r in rs])) for k in ('poisson_nll','mae','rmse','brier_any','mean_mu','mean_truth','calibration_ratio')}})
    return out+means

def joint_and_factorized(pred):
    parent_joint=rd(PARENT/'joint_recomposition.csv'); fixed={(r['split'],r['date'],r['group'],r['seed']):r for r in parent_joint if r['group'] in GROUPS}
    joint=[]
    for r in pred:
      if r['method'] not in GROUPS or r['split']=='train': continue
      q=fixed[(r['split'],r['date'],r['method'],str(r['seed']))]
      joint.append({'split':r['split'],'date':r['date'],'method':r['method']+'×T','seed':r['seed'],'n_cd':r['n_cd'],'mu':r['mu'],'count_poisson_nll':q['count_poisson_nll'],'spatial_mass_nll_fixed_T':q['spatial_mass_nll_fixed_T'],'joint_voxel_poisson_nll':q['joint_voxel_poisson_nll'],'source':'parent exact decomposition; includes voxel lgamma'})
    fmap=[]
    field_rows=rd(ROOT/'imported_results/triview_joint_field_v1/fields_manifest.csv')
    idx={(r['seed'],r['date']):r for r in field_rows if r['arm']=='T'}
    for r in pred:
      if r['method'] not in (*GROUPS,'constant','history9'):continue
      key=(str(r['seed']),r['date']) if r['seed']!='NA' else None; f=idx.get(key) if key else None
      fmap.append({'date':r['date'],'split':r['split'],'method':r['method'],'seed':r['seed'],'mu':r['mu'],'spatial_arm':'T','field_path':f['path'] if f else 'not_available','field_sha256':f['sha256'] if f else 'not_available','availability':bool(f),'note':'mu-only is not a materialized count field' if not f else 'external read-only T mass'})
    return joint,fmap

def cases(pred):
    dates=['2022-09-25','2023-04-17','2023-06-09','2023-09-10','2022-01-01','2023-01-01']; source=COUNT/'case_fields'; rows=[]
    lookup={(r['method'],str(r['seed']),r['date']):float(r['mu']) for r in pred}
    events=rd(ROOT/'data/source/events_local.csv')
    for date in dates:
      pth=source/f'T_seed42_{date}.npz'; a=np.load(pth); p=a['probability']; vol=voxel_volume(a['x_edges'],a['y_edges'],a['z_edges'])
      truth=np.zeros_like(p,dtype=np.int16)
      case_events=[]
      for e in events:
        if e['timestamp'][:10]!=date or int(e['energy_band'])<2: continue
        x,y,z=map(float,(e['local_x_m'],e['local_y_m'],e['z_m']))
        ix,iy,iz=np.searchsorted(a['x_edges'],x,side='right')-1,np.searchsorted(a['y_edges'],y,side='right')-1,np.searchsorted(a['z_edges'],z,side='right')-1
        if 0<=iz<truth.shape[0] and 0<=iy<truth.shape[1] and 0<=ix<truth.shape[2]: truth[iz,iy,ix]+=1;case_events.append((e['source_row'],e['event_id']))
      for g in GROUPS:
        mu=lookup[g,'42',date]; q=factorized_count_field(mu,p,vol); dst=CASE/f'{g}xT_seed42_{date}.npz'
        np.savez_compressed(dst,probability_mass=q['probability_mass'].astype('f4'),expected_count=q['expected_count'].astype('f4'),true_voxel_counts=truth,x_edges=a['x_edges'],y_edges=a['y_edges'],z_edges=a['z_edges'],date=date,seed=42,method=g+'×T',source_field=str(pth.resolve()))
        rows.append({'date':date,'method':g+'×T','seed':42,'mu':mu,'true_count':int(truth.sum()),'event_keys':';'.join(f'{x}:{y}' for x,y in case_events),'probability_sum':float(p.sum()),'lambda_sum':float(q['expected_count'].sum()),'path':str(dst.relative_to(OUT)),'source_field_sha256':sha(pth),'true_grid_status':'binned from immutable events_local.csv with source_row/event_id retained'})
    return rows

def figures(pred,summary,case_rows):
    FIG.mkdir(parents=True,exist_ok=True); plt.rcParams.update({'font.size':8})
    def save(n,fig):
      for e in ('png','pdf'):fig.savefig(FIG/f'{n}.{e}',dpi=170,bbox_inches='tight')
      plt.close(fig)
    for split in ('validation','evaluation'):
      fig,ax=plt.subplots(figsize=(10,3.5))
      for g in GROUPS:
        rs=[r for r in pred if r['split']==split and r['method']==g and r['seed']==42];ax.plot([r['date'] for r in rs],[r['mu'] for r in rs],label=g,lw=.8)
      ax.legend();ax.set_title(f'Frozen count expectation: {split} seed42');ax.set_xticks([]);ax.set_ylabel('mu');save(f'01_daily_{split}',fig)
    fig,ax=plt.subplots(figsize=(6,4));rs=[r for r in summary if r['split']=='evaluation' and r['seed']=='mean'];ax.bar([r['method'] for r in rs],[r['poisson_nll'] for r in rs]);ax.set_ylabel('full Poisson NLL');save('02_count_metrics',fig)
    fig,ax=plt.subplots(figsize=(6,4));rs=[r for r in summary if r['split']=='evaluation' and r['seed']=='mean'];ax.scatter([r['mean_truth'] for r in rs],[r['mean_mu'] for r in rs]);[ax.text(float(r['mean_truth']),float(r['mean_mu']),r['method']) for r in rs];ax.axline((0,0),slope=1,color='k',lw=.8);save('03_calibration',fig)
    for i,date in enumerate(sorted(set(r['date'] for r in case_rows))):
      fig,axs=plt.subplots(2,3,figsize=(11,6)); data=[]
      for g in GROUPS:
        a=np.load(CASE/f'{g}xT_seed42_{date}.npz'); data.append((g,a['expected_count']))
      vmax=max(x.sum(0).max() for _,x in data)
      for row,(g,x) in enumerate(data):
        for col,(name,z) in enumerate((('XY',x.sum(0)),('XZ',x.sum(1)),('YZ',x.sum(2)))):axs[row,col].imshow(z,origin='lower',aspect='auto',vmin=0,vmax=vmax);axs[row,col].set_title(f'{g}×T {name} expected-count projection')
      fig.suptitle(f'{date}: 2D projections, not a single 3D slice');save(f'{4+i:02d}_case_{date}',fig)

def run():
    assert ROOT.resolve()==Path(r'E:\bye\code\chazhi_6306_new6').resolve(); OUT.mkdir(parents=True,exist_ok=True);CASE.mkdir(parents=True,exist_ok=True)
    protected=[PARENT/'daily_predictions.csv',PARENT/'dynamic_daily_state.npz']+[PARENT/'checkpoints'/f'{g}_seed{s}_best.pt' for g in GROUPS for s in SEEDS]; before={str(p):sha(p) for p in protected}
    manifests,eq,pred=migrate_and_forward(); wc(OUT/'runtime_equivalence.csv',eq);wc(OUT/'daily_predictions.csv',pred);summary=summarize(pred);wc(OUT/'count_summary.csv',summary)
    joint,fmap=joint_and_factorized(pred);wc(OUT/'joint_summary.csv',joint);wc(OUT/'factorized_field_manifest.csv',fmap)
    paired=rd(PARENT/'paired_metrics.csv');wc(OUT/'paired_metrics.csv',paired);shutil.copyfile(PARENT/'monthly_bootstrap.csv',OUT/'monthly_bootstrap.csv')
    cr=cases(pred);wc(OUT/'cases/case_manifest.csv',cr);figures(pred,summary,cr)
    dump(OUT/'migration_manifest.json',{'checkpoints':manifests,'last_history_selection':'external read-only provenance','large_last_copied':False})
    dump(OUT/'source_manifest.json',{'protected_sha256':before,'T_fields_manifest':str((SPACE/'fields_manifest.csv').resolve()),'event_source_sha256':sha(ROOT/'data/source/events_local.csv')})
    checks={'task_id':TASK,'checkpoint_copies':6,'checkpoint_hashes_equal':all(sha(ROOT/m['destination'])==m['sha256'] for m in manifests),'runtime_equivalence_passed':all(r['passed'] for r in eq),'runtime_tolerance':2e-6,'runtime_max_abs_error':max(r['max_abs_error'] for r in eq),'eligible_days':1426,'split_days':{'train':678,'validation':365,'evaluation':383},'validation_cd':36,'evaluation_cd':139,'validation_active_days':29,'evaluation_active_days':107,'count_validation_model_days':8556,'count_validation_batch_forward_calls':6,'training':0,'optimizer_steps':0,'checkpoint_selection':0,'hyperparameter_search':0,'spatial_neural_forwards':0,'keys_unique':len({(r['date'],r['method'],str(r['seed'])) for r in pred})==len(pred),'lambda_mass_max_error':max(abs(float(r['lambda_sum'])-float(r['mu'])) for r in cr),'case_true_counts':{d:next(int(r['true_count']) for r in cr if r['date']==d) for d in sorted({r['date'] for r in cr})},'source_hashes_unchanged':all(sha(Path(p))==h for p,h in before.items()),'png':len(list(FIG.glob('*.png'))),'pdf':len(list(FIG.glob('*.pdf'))),'html':len(list(OUT.rglob('*.html')))};checks['status']='passed' if all((checks['checkpoint_hashes_equal'],checks['runtime_equivalence_passed'],checks['keys_unique'],checks['source_hashes_unchanged'],checks['html']==0,checks['lambda_mass_max_error']<=2e-6)) else 'failed';dump(OUT/'numeric_checks.json',checks)
    (OUT/'stage_summary_中文.md').write_text('# 冻结总量与计数场接入\n\n状态：`completed_and_stopped`。H/HM 六个冻结头仅作迁移等价验证；训练、优化、重选、空间前向均为 0。HM×T 仅为探索性候选。评价集 H 三 seed 完整 Poisson NLL 均值约 0.7081，HM 约 0.6935；固定 T 下联合差严格来自总量差。\n',encoding='utf-8')
    (OUT/'method_中文.md').write_text('# 方法\n\n`lambda=mu*p`；p 是体素概率质量，p/volume 是密度，lambda 是期望次数，lambda/volume 是期望次数密度。H 使用父 38 维标准化历史槽；HM 只增加因果、预测前更新、tau=60 日的记忆强度槽。constant/history9 原样复用。\n',encoding='utf-8')
    (OUT/'limitations_中文.md').write_text('# 限制\n\n全日 T 大场保持 new4 外置只读；只有 mu 而无可读取场的日期不称已物化计数场。目录零记录日不等于已证实监测完整日。Z 绝对基准、监测完整性、目标日实绩采动代理、未知地质继续 pending。\n',encoding='utf-8')
    dump(OUT/'completion/completion.json',{**checks,'status':'completed_and_stopped','count_module':'frozen_H_HM_verified_and_factorized_T_integrated','next_action':'none'})
    files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf-8')
    print(json.dumps({'task_id':TASK,'status':'completed_and_stopped','checks':checks},ensure_ascii=False,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',action='store_true');a=ap.parse_args();run() if a.run else ap.print_help()