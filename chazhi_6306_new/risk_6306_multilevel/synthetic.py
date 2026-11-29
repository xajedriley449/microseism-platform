"""Synthetic fixtures for numerical and full-workflow tests only."""
import numpy as np
import pandas as pd
from ._engineer._legacy.synthetic import fixture
from ._engineer._legacy._vendor.data import prepare_stage,select_period,time_bins
from ._engineer.features import build_aux,attach
from ._engineer.mining_source import clean_reports
from ._engineer._legacy._vendor.model import fit_loss_stats
from ._eval.context import Evidence
from .data import make_band_labels
from .model import BANDS


def make_context():
    raw=fixture(330);arr=raw['arr'];events=raw['events']
    arr['event_counts'].fill(0)
    for i,row in events.iterrows():
        energy=[500.,2000.,20000.,200000.][i%4]
        events.loc[i,'energy_J']=energy
        arr['inputs'][i,1:]=0;arr['inputs'][i,2 if energy>=1e5 else 1]=arr['inputs'][i,0]*energy
        arr['event_counts'][i,:,int(row.y_index),int(row.x_index)]=(energy>=np.array([1e4,1e5])).astype(int)
    arr['target']=(arr['event_counts']>0).astype(np.uint8)
    events['time_bin']=time_bins(events,4)
    raw['samples']['usable'] &= raw['samples'].target_index%7==0
    raw['samples']['monitoring_status']='unknown'
    dates=pd.to_datetime(arr['dates'])-pd.Timedelta(days=1)
    reports=pd.DataFrame([dict(source_row=i+2,date_raw=d.strftime('%y%m%d'),advance_m=1.,
        cumulative_m=20.+i,remaining_m=1000.-20.-i,production_opinion='正常生产') for i,d in enumerate(dates)])
    clean,ra=clean_reports(reports);aux,lineage=build_aux(clean,arr)
    stages={};stats={};periods={}
    for period in ('A','B'):
        train,ev=select_period(raw['samples'],period);periods[period]=(train,ev)
        stage=attach(prepare_stage(raw,train,bins=4,z_bins=3),aux,train)
        stage['band_labels']=make_band_labels(events,arr,stage);stages[period]=stage
        stats[period]={b:fit_loss_stats(dict(labels=stage['band_labels'][b],masks=stage['masks']),train) for b in BANDS}
    ec=dict(evidence=Evidence(),periods=periods,dates=arr['dates'],area=arr['cell_area_m2'],fractions=raw['fractions'],
            events=events,samples=raw['samples'],active=arr['active_mask'])
    return dict(ec=ec,raw=raw,stages=stages,stats=stats,weights={'A':[.1,.3],'B':[.1,.3]},
                report_lineage=lineage,clean_reports=clean,report_audit=ra,report_source={'synthetic_only':True})


TEST_SETTINGS=dict(epochs=2,hidden=2,batch_size=64,lr=.001,weight_decay=.0001,threads=2)


def write_source_project(project):
    """Real on-disk input schema for prepare() tests; not a real fitted experiment."""
    from pathlib import Path
    from ._eval.core import dump,sha,ARMS as OLD_ARMS
    from ._engineer._legacy._vendor.geometry import ORIGIN,to_cad
    from ._engineer._legacy._vendor.data import load_source
    from .data import SETTINGS
    project=Path(project);ctx=make_context();raw=ctx['raw']
    source=project/'output_6306_rotated_v1'/'session_synthetic'
    joint=project/'output_6306_engineering_joint_v1'/'session_main'
    levels=project/'input_6306_levels';daily=project/'input_6306_daily_xy';data=project/'data'
    for p in (source,joint/'audit',levels,daily,data):p.mkdir(parents=True,exist_ok=True)
    cfg=dict(seq_len=10,thresholds_J=[1e4,1e5],sigma_m=30.,requested_max_cell_m=100.,
             bounds_xy=[ORIGIN[0],ORIGIN[0]+240,ORIGIN[1],ORIGIN[1]+130])
    dump(levels/'config.json',cfg);dump(daily/'summary.json',dict(synthetic_only=True))
    pd.DataFrame(dict(date=raw['arr']['dates'],monitoring_status='unknown')).to_csv(daily/'daily_manifest.csv',index=False)
    events=raw['events'].copy();events['cad_x'],events['cad_y']=to_cad(events.x,events.y)
    for name in ('6306_all.csv','6306_xyzet_rotated.csv'):events.to_csv(data/name,index=False)
    identity=dict(original_dataset={'config.json':sha(levels/'config.json')},
        clean_source_hashes={n:sha(daily/n) for n in ('summary.json','daily_manifest.csv')},
        raw_catalog_sha256=sha(data/'6306_all.csv'),rotated_csv_sha256=sha(data/'6306_xyzet_rotated.csv'),
        summary_sha256=sha(daily/'summary.json'),match_audit={'matched_events':len(events)},
        grid_audit={'events_in_same_physical_domain':len(events),'area_budget_fractions':raw['fractions']})
    dump(source/'protocol.json',dict(identity=identity));dump(source/'coordinate_audit.json',identity)
    np.savez_compressed(source/'prepared_dataset.npz',**raw['arr'])
    raw['samples'].to_csv(source/'sample_manifest.csv',index=False);events.to_csv(source/'event_alignment.csv',index=False)
    names=('prepared_dataset.npz','sample_manifest.csv','event_alignment.csv','coordinate_audit.json')
    dump(source/'prepared_completed.json',dict(status='rotated_data_verified_and_rebuilt',hashes={n:sha(source/n) for n in names}))
    loaded=load_source(project,source)
    reportpath=project/'risk_6306_mining'/'source';reportpath.mkdir(parents=True)
    dates=pd.to_datetime(raw['arr']['dates'])-pd.Timedelta(days=1)
    reports=pd.DataFrame([dict(source_row=i+2,date_raw=d.strftime('%y%m%d'),advance_m=1.,cumulative_m=20.+i,
        remaining_m=1000.-20.-i,production_opinion='正常生产') for i,d in enumerate(dates)])
    reports.to_csv(reportpath/'reports_raw.csv',index=False)
    dump(reportpath/'source.json',dict(reports_sha256=sha(reportpath/'reports_raw.csv'),records=len(reports),synthetic_only=True))
    from ._engineer.features import load_reports
    clean,_,rhash,_=load_reports(reportpath/'reports_raw.csv');aux,_=build_aux(clean,loaded['arr'])
    protocol=dict(seeds=[42,43,44],comparisons=list(OLD_ARMS),source_fingerprints=loaded['fingerprints'],report_fingerprints=rhash)
    dump(joint/'protocol.json',protocol)
    for period in ('A','B'):
        train,ev=select_period(loaded['samples'],period)
        stage=attach(prepare_stage(loaded,train,4,16),aux,train)
        stats=fit_loss_stats(stage,train);dump(joint/'audit'/f'{period}_preprocessing.json',stage['audit'])
        for seed in (42,43,44):
            config=dict(arm='common',mode='engineering',settings=SETTINGS,seed=seed,weights=[.1,.3],
                        train_ids=train.tolist(),eval_ids=ev.tolist(),preprocessing=stage['audit'],stats=stats)
            dump(joint/'models'/f'{period}_common_engineering_seed{seed}'/'run_config.json',config)
    pd.DataFrame([dict(period=p,seed=s,arm=a) for p in ('A','B') for s in (42,43,44) for a in OLD_ARMS]).to_csv(joint/'metrics.csv',index=False)
    pd.DataFrame(columns=['date','period','seed','arm','day_score','events']).to_csv(joint/'daily_scores.csv',index=False)
    pd.DataFrame(columns=['date','period','seed','arm','time_bin','score','events']).to_csv(joint/'time_bin_scores.csv',index=False)
    dump(joint/'completed.json',dict(status='complete',hashes={p.relative_to(joint).as_posix():sha(p)
         for p in joint.rglob('*') if p.is_file() and p.name!='completed.json'}))
    return project,joint
