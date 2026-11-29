"""Usage from project root: python -m risk_6306_projection_supervision.run audit|run."""
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from .data import (load_source,select_period,inner_split,prepare_stage,sha,read_json,dump,verify,require)
from .model import fit_loss_stats
from .train import ARMS,choose_weights,fit_run
from .evaluate import evaluate,summarize

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent


def save_stage(out,key,stage,ctx,train,ev):
    folder=out/'prepared'/key
    folder.mkdir(parents=True,exist_ok=True)
    dump(folder/'audit.json',stage['audit'])
    np.savez_compressed(folder/'labels.npz',**stage['labels'],dates=ctx['arr']['dates'],
                        train_ids=train,eval_ids=ev,z_edges=stage['audit']['z_edges'],
                        x_edges=ctx['arr']['x_edges'],y_edges=ctx['arr']['y_edges'],
                        cell_area_m2=ctx['arr']['cell_area_m2'],time_edges_hours=stage['audit']['time_bin_edges_hours'])
    rows=[]
    for partition,ids in [('train',train),('evaluation_or_inner_validation',ev)]:
        counts=stage['labels']['xy'][ids]
        times=stage['labels']['tx'][ids].sum(2)
        rows.append(dict(stage=key,partition=partition,days=len(ids),start=str(ctx['arr']['dates'][ids[0]]),
                         end=str(ctx['arr']['dates'][ids[-1]]),events=int(counts.sum()),
                         positive_days=int((counts.sum((1,2))>0).sum()),positive_time_bins=int((times>0).sum())))
    return rows


def label_preview(out,stage,ctx,train_ids):
    # Training-only illustrative label. It is neither a forecast nor evaluation evidence.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ids=train_ids[stage['labels']['xy'][train_ids].sum((1,2))>0]
    require(len(ids)>0,'No positive training example for label preview')
    day=int(ids[0]);fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,(k,a) in zip(axes.ravel(),stage['labels'].items()):
        im=ax.imshow(a[day],origin='lower',aspect='auto',interpolation='nearest')
        ax.set_title(k.upper()+' hard event counts')
        ax.set_xlabel({'xy':'X bin','xz':'X bin','yz':'Y bin','tx':'X bin','ty':'Y bin','tz':'Z bin'}[k])
        ax.set_ylabel({'xy':'Y bin','xz':'Z bin','yz':'Z bin','tx':'Future time bin','ty':'Future time bin','tz':'Future time bin'}[k])
        fig.colorbar(im,ax=ax)
    fig.suptitle(str(ctx['arr']['dates'][day])+' training label only; no prediction')
    fig.tight_layout();fig.savefig(out/'label_preview.png',dpi=140);plt.close(fig)


def execute(ctx,out,action,settings,device='cuda',seeds=(42,43,44),bins=4,z_bins=16,candidates=(.1,.3,1.)):
    out=Path(out)
    implementation={p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.ps1')}
    protocol=dict(version=1,source_run=ctx['source_run'],source_hashes=ctx['fingerprints'],
                  implementation=implementation,settings=settings,device=device,seeds=list(seeds),arms=list(ARMS),
                  future_time_bins=bins,z_bins=z_bins,history_days=10,threshold_J=1e5,
                  selection=dict(validation_fraction=.2,purge_calendar_days=10,pilot_seed=42,
                                 candidates=list(candidates),criterion='common normalized XY/day BCE',
                                 single_class_fallback=[.1,.1]),
                  task='next natural day; Asia/Shanghai; historical XYZ only; consistent Poisson field',
                  study_status='exploratory; A/B already inspected; no old model weights loaded')
    if (out/'protocol.json').exists():
        require(read_json(out/'protocol.json')==protocol,'Protocol/source/code changed; use a new output')
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError('Nonempty unrelated output: '+str(out))
    if (out/'completed.json').exists():
        require(action=='run','Completed experiment; use a fresh output for audit')
        verify(out,read_json(out/'completed.json')['hashes'])
    out.mkdir(parents=True,exist_ok=True)
    dump(out/'protocol.json',protocol)
    stages={};splits={};coverage=[]
    for period in ('A','B'):
        train,ev=select_period(ctx['samples'],period);inner,val=inner_split(train)
        splits[period]=(train,ev,inner,val)
        for label,fit,score in [('inner',inner,val),('final',train,ev)]:
            key=period+'_'+label
            print('Preparing',key,'train',len(fit),'score',len(score),flush=True)
            stage=prepare_stage(ctx,fit,bins,z_bins);fit_loss_stats(stage,fit)
            stages[key]=stage
            coverage+=save_stage(out,key,stage,ctx,fit,score)
    pd.DataFrame(coverage).to_csv(out/'sample_coverage.csv',index=False,encoding='utf-8-sig')
    label_preview(out,stages['A_inner'],ctx,splits['A'][2])
    dump(out/'audit_completed.json',dict(status='projection_supervision_audit_passed',training_executed=False,
          time_edges_hours=np.linspace(0,24,bins+1).tolist(),
          source_run=ctx['source_run'],six_projection_count_conservation=True,
          all_next_day_xy_counts_match_rotated_source=True,
          expected_final_runs=2*len(seeds)*len(ARMS),maximum_selection_runs=2*(1+2*len(candidates)),
          timestamp_caveat='Precision is available in catalogue; physical accuracy not independently validated'))
    if action=='audit':
        print('Audit complete; NO model training:',out,flush=True)
        return out
    selections={};new=reused=0
    # Finish both internal selections before any A/B prediction is scored.
    for period in ('A','B'):
        _,_,inner,val=splits[period]
        selected,n,r=choose_weights(out/'selection'/period,stages[period+'_inner'],inner,val,
                                    protocol,device,settings,candidates)
        selections[period]=selected;new+=n;reused+=r
    dump(out/'selected_weights.json',selections)
    rows=[];daily=[];events=[];times=[];views=[];configs=[];initials={}
    for period in ('A','B'):
        train,ev,_,_=splits[period];stage=stages[period+'_final'];sel=selections[period]
        weights={'base':(0.,0.),'space':(sel['spatial'],0.),'six':(sel['spatial'],sel['temporal'])}
        for seed in seeds:
            for arm in ARMS:
                pred,cfg,was_reused=fit_run(out/'models'/f'{period}_{arm}_seed{seed}',stage,train,ev,
                                           seed,weights[arm],protocol,device,settings)
                new+=int(not was_reused);reused+=int(was_reused)
                initials.setdefault((period,seed),set()).add(cfg['initial_state_sha256'])
                configs.append(dict(period=period,seed=seed,arm=arm,parameters=cfg['parameters'],
                                     initial_state_sha256=cfg['initial_state_sha256'],
                                     spatial_weight=weights[arm][0],temporal_weight=weights[arm][1]))
                result=evaluate(pred,stage,ev,ctx,period,seed,arm)
                rows.append(result[0]);daily+=result[1];events+=result[2];times+=result[3];views+=result[4]
    require(all(len(v)==1 for v in initials.values()),'Paired initialization mismatch')
    require(len({c['parameters'] for c in configs})==1,'Parameter count mismatch')
    verify(Path('/'),ctx['fingerprints'])
    verify(HERE,implementation)
    child_completions=[]
    for root in (out/'models',out/'selection'):
        for completion in root.rglob('completed.json'):
            verify(completion.parent,read_json(completion)['hashes'])
            child_completions.append(str(completion.relative_to(out)).replace('\\','/'))
    summarize(out,rows,daily,events,times,views,configs,selections)
    names=['protocol.json','selected_weights.json','sample_coverage.csv','audit_completed.json',
           'metrics.csv','daily_scores.csv','event_cell_ranks.csv','time_bin_scores.csv','view_metrics.csv',
           'metrics_mean_sd.csv','paired_comparisons.csv','parameter_counts.csv','REPORT.md','label_preview.png']
    names += [str(p.relative_to(out)).replace('\\','/') for p in (out/'prepared').rglob('*') if p.is_file()]
    names += [str(p.relative_to(out)).replace('\\','/') for p in (out/'selection').rglob('*.json')]
    names += [str(p.relative_to(out)).replace('\\','/') for p in (out/'selection').rglob('candidates.csv')]
    names += child_completions
    dump(out/'completed.json',dict(status='projection_supervision_experiment_complete',
          final_runs=len(configs),selection_runs=sum(s['runs'] for s in selections.values()),
          new_runs_this_invocation=new,reused_runs_this_invocation=reused,old_checkpoints_reused=0,
          hashes={n:sha(out/n) for n in names}))
    print('Completed:',out,flush=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit','run'],nargs='?',default='audit')
    p.add_argument('--source-run',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--time-bins',type=int,choices=[2,3,4,6,8,12,24],default=4)
    p.add_argument('--seed42-only',action='store_true',help='Reduced final experiment, not three-seed evidence')
    a=p.parse_args()
    settings=dict(epochs=15,hidden=16,batch_size=16,lr=.001,weight_decay=.0001,threads=4)
    out=a.output or PROJECT/'output_6306_projection_supervision_v1'/('session_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    ctx=load_source(PROJECT,a.source_run)
    execute(ctx,out,a.action,settings,a.device,(42,) if a.seed42_only else (42,43,44),a.time_bins)


if __name__=='__main__':
    main()
