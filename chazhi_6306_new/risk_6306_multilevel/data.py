"""Identical causal inputs and original split; new hard event labels by energy band."""
from pathlib import Path
import numpy as np
import pandas as pd
from ._eval.context import load_context, manifest_file
from ._eval.core import require,read_json,sha,dump,table,energy_level
from ._engineer.features import load_reports,build_aux,attach
from ._engineer._legacy._vendor.data import load_source,prepare_stage,time_bins,VIEWS
from ._engineer._legacy._vendor.model import fit_loss_stats
from .model import BANDS

SETTINGS=dict(epochs=15,hidden=16,batch_size=16,lr=.001,weight_decay=.0001,threads=4)
SEEDS=(42,43,44)


def make_band_labels(events,arr,stage):
    n=len(arr['dates']);d,x,y=[events[c].to_numpy(int) for c in ('day_index','x_index','y_index')]
    t=time_bins(events,stage['bins']);ze=np.asarray(stage['audit']['z_edges'])
    z=np.clip(np.searchsorted(ze,events.z,side='right')-1,0,len(ze)-2)
    levels=energy_level(events.energy_J)
    result={}
    coords=dict(xy=(d,y,x),xz=(d,z,x),yz=(d,z,y),tx=(d,t,x),ty=(d,t,y),tz=(d,t,z))
    for band,level in zip(BANDS,(1,2,3)):
        mask=levels==level;labels={k:np.zeros_like(stage['labels'][k]) for k in VIEWS}
        for view,index in coords.items():np.add.at(labels[view],tuple(a[mask] for a in index),1)
        totals=labels['xy'].sum((1,2))
        for view in VIEWS:np.testing.assert_array_equal(labels[view].sum((1,2)),totals)
        result[band]=labels
    for k in VIEWS:np.testing.assert_array_equal(result['band3'][k],stage['labels'][k])
    return result


def grade_from_counts(counts):
    """counts shape: [N,3,...]; largest occupied energy band determines grade."""
    grades=np.arange(1,4).reshape((1,3)+(1,)*(counts.ndim-2))
    return np.max((counts>0)*grades,axis=1).astype(np.int8)


def unit_counts(stage,ids,unit):
    if unit=='cell_day':return np.stack([stage['band_labels'][b]['xy'][ids][:,stage['masks']['xy']] for b in BANDS],1)
    if unit=='day':return np.stack([stage['band_labels'][b]['xy'][ids].sum((1,2)) for b in BANDS],1)
    if unit=='time_bin':return np.stack([stage['band_labels'][b]['tx'][ids].sum(2) for b in BANDS],1)
    raise ValueError(unit)


def prepare(project,joint,reports=None):
    ec=load_context(project,joint)
    raw=load_source(project,ec['source_run'])
    np.testing.assert_array_equal(raw['arr']['dates'].astype(str),ec['dates'])
    reports=Path(reports or Path(project)/'risk_6306_mining'/'source'/'reports_raw.csv').resolve()
    clean,report_audit,rhash,report_source=load_reports(reports)
    # Bind report bytes to the exact engineering experiment, even after moving the project.
    for p,digest in rhash.items():
        matches=[v for k,v in ec['original_protocol']['report_fingerprints'].items()
                 if k.replace('\\','/').endswith('/'+Path(p).name)]
        require(len(matches)==1 and matches[0]==digest,'Engineering source changed: '+str(p))
        ec['evidence'].check(p,digest)
    aux,lineage=build_aux(clean,raw['arr'])
    stages={};weights={};stats={}
    for period,(train,ev) in ec['periods'].items():
        print('Preparing fixed inputs and hard labels:',period,flush=True)
        stage=attach(prepare_stage(raw,train,bins=4,z_bins=16),aux,train)
        require(stage['audit']==ec['audits'][period],'Original preprocessing did not reproduce: '+period)
        stage['band_labels']=make_band_labels(raw['events'],raw['arr'],stage)
        stats[period]={b:fit_loss_stats(dict(labels=stage['band_labels'][b],masks=stage['masks']),train) for b in BANDS}
        configs=[]
        for seed in SEEDS:
            path=manifest_file(joint,ec['manifest'],f'models/{period}_common_engineering_seed{seed}/run_config.json',ec['evidence'])
            cfg=read_json(path);configs.append(cfg)
            require(cfg['settings']==SETTINGS,'Original recipe differs')
            require(cfg['arm']=='common' and cfg['mode']=='engineering','Unexpected original model')
            np.testing.assert_array_equal(cfg['train_ids'],train);np.testing.assert_array_equal(cfg['eval_ids'],ev)
            require(cfg['preprocessing']==stage['audit'],'Preprocessing differs from original trained model')
            require(cfg['stats']==stats[period]['band3'],'Original loss normalization did not reproduce')
        require(all(c['weights']==configs[0]['weights'] for c in configs),'Original seed-specific weights differ')
        weights[period]=configs[0]['weights'];stages[period]=stage
    for p,digest in raw['fingerprints'].items():ec['evidence'].check(p,digest)
    return dict(ec=ec,raw=raw,stages=stages,stats=stats,weights=weights,report_lineage=lineage,
                clean_reports=clean,report_audit=report_audit,report_source=report_source)


def audit(ctx,out):
    ec=ctx['ec'];rows=[];grades=[]
    for period,stage in ctx['stages'].items():
        train,ev=ec['periods'][period]
        dump(out/'audit'/f'{period}_preprocessing.json',stage['audit'])
        dump(out/'audit'/f'{period}_loss_stats.json',ctx['stats'][period])
        for split,ids in [('training',train),('evaluation',ev)]:
            for b in BANDS:
                a=stage['band_labels'][b]['xy'][ids]
                rows.append(dict(period=period,split=split,band=b,days=len(ids),events=int(a.sum()),
                                 event_days=int((a.sum((1,2))>0).sum()),positive_cells=int((a>0).sum())))
            for unit in ('day','cell_day','time_bin'):
                truth=grade_from_counts(unit_counts(stage,ids,unit))
                for k in range(4):grades.append(dict(period=period,split=split,unit=unit,grade=k,
                    support=int((truth==k).sum()),units=int(truth.size)))
    table(out/'audit','energy_counts',rows);table(out/'audit','grade_counts',grades)
    table(out/'audit','sample_manifest',ec['samples'])
    table(out/'audit','report_frame_lineage',ctx['report_lineage'])
    table(out/'audit','reports_clean',ctx['clean_reports'])
    dump(out/'audit'/'reports_source.json',ctx['report_source'])
    dump(out/'audit'/'reports_audit.json',ctx['report_audit'])
