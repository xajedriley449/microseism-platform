"""Reconstruct the frozen task and prove whether old SIX runs can be reused."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .common import HERE,require,read_json,sha,verify,state_digest
from ._vendor.data import load_source,select_period,prepare_stage
from ._vendor.model import fit_loss_stats
from .models import build_pair,validate_predictions
from .train import predict,load_prediction


def find_baseline(project, explicit=None):
    if explicit: return Path(explicit).resolve()
    candidates=[]
    for p in sorted((Path(project)/'output_6306_projection_supervision_v1').glob('session_*')):
        end=p/'completed.json'
        if end.exists() and read_json(end).get('status')=='projection_supervision_experiment_complete': candidates.append(p)
    require(len(candidates)>0,'No completed projection-supervision session. Pass --baseline / -Baseline.')
    # Never choose a preferred test result. Multiple frozen sessions need an explicit identity.
    require(len(candidates)==1,'Multiple completed sessions found; pass -Baseline explicitly: '+', '.join(map(str,candidates)))
    return candidates[0].resolve()


def load_context(project, baseline, source_override=None):
    project=Path(project).resolve(); baseline=Path(baseline).resolve()
    end=read_json(baseline/'completed.json')
    require(end.get('status')=='projection_supervision_experiment_complete','Baseline experiment is incomplete')
    verify(baseline,end['hashes'])
    protocol=read_json(baseline/'protocol.json')
    require(protocol['history_days']==10 and protocol['threshold_J']==1e5,'Unexpected baseline task')
    require(protocol['seeds']==[42,43,44],'This comparison requires the original three seeds 42/43/44')
    require(protocol['settings']['epochs']==15,'Use the original 15-epoch SIX session, not 45-epoch diagnostics')
    for name in ('data.py','geometry.py','model.py','evaluate.py'):
        require(sha(HERE/'_vendor'/name)==protocol['implementation'][name],
                'The frozen baseline uses a different implementation: '+name)
    # Original train code documents the optimizer, minibatch order and clipping recipe.
    expected=read_json(HERE/'source_manifest.json')['original_files']['train.py']
    require(protocol['implementation'].get('train.py')==expected,'Unknown original training implementation')
    original_name=Path(protocol['source_run'].replace('\\','/')).name
    source=Path(source_override).resolve() if source_override else project/'output_6306_rotated_v1'/original_name
    ctx=load_source(project,source)
    # Match known path suffixes, never accept a different file solely because its hash exists somewhere.
    prefixes=('output_6306_rotated_v1/','input_6306_levels/','input_6306_daily_xy/','data/')
    current={str(Path(k).resolve()).replace('\\','/'):v for k,v in ctx['fingerprints'].items()}
    for oldpath,digest in protocol['source_hashes'].items():
        normalized=oldpath.replace('\\','/')
        found=False
        for prefix in prefixes:
            if prefix in normalized:
                suffix=prefix+normalized.split(prefix,1)[1]
                target=(project/suffix).resolve()
                if prefix=='output_6306_rotated_v1/' and source_override:
                    tail=normalized.split(prefix,1)[1].split('/',1)
                    require(len(tail)==2,'Unexpected source fingerprint path')
                    target=source/tail[1]
                require(current.get(str(target).replace('\\','/'))==digest,'Source changed: '+oldpath)
                found=True; break
        require(found,'Unrecognized baseline source path: '+oldpath)
    fingerprints={str(baseline/'completed.json'):sha(baseline/'completed.json')}
    fingerprints.update({str(baseline/n):v for n,v in end['hashes'].items()})
    selected=read_json(baseline/'selected_weights.json')
    tasks=[]; audit_rows=[]; issues=[]
    for period in ('A','B'):
        train,ev=select_period(ctx['samples'],period)
        stage=prepare_stage(ctx,train,protocol['future_time_bins'],protocol['z_bins'])
        require(stage['audit']==read_json(baseline/'prepared'/f'{period}_final'/'audit.json'),
                'Rebuilt preprocessing differs for '+period)
        stats=fit_loss_stats(stage,train)
        weights=[selected[period]['spatial'],selected[period]['temporal']]
        require(all(np.isfinite(weights)) and min(weights)>0,'SIX must enable both positive auxiliary weights')
        for seed in protocol['seeds']:
            folder=baseline/'models'/f'{period}_six_seed{seed}'
            meta,model,pred=check_run(folder,stage,train,ev,seed,weights,protocol)
            fingerprints[str(folder/'completed.json')]=sha(folder/'completed.json')
            fingerprints.update({str(folder/n):v for n,v in read_json(folder/'completed.json')['hashes'].items()})
            tasks.append(dict(period=period,seed=seed,stage=stage,train=train,ev=ev,weights=weights,
                              folder=folder,common_cfg=meta))
            audit_rows.append(dict(period=period,seed=seed,train_days=len(train),evaluation_days=len(ev),
                train_events=int(stage['labels']['xy'][train].sum()),evaluation_events=int(stage['labels']['xy'][ev].sum()),
                spatial_weight=weights[0],temporal_weight=weights[1],epochs=meta['settings']['epochs'],
                common_parameters=meta['parameters'],initial_backbone_sha256=meta['_backbone_sha256']))
            del model,pred
    return ctx,protocol,tasks,fingerprints,audit_rows


def check_run(folder,stage,train,ev,seed,weights,protocol):
    end=read_json(folder/'completed.json'); cfg=read_json(folder/'run_config.json')
    require(end.get('status')=='fixed_final_epoch' and end['epochs']==protocol['settings']['epochs'],'Wrong final epoch')
    require(set(end['hashes'])=={'run_config.json','loss_log.csv','last_model.pth','predictions.npz'},'Missing run artifacts')
    verify(folder,end['hashes'])
    require(cfg['protocol']==protocol and cfg['settings']==protocol['settings'],'Original run protocol mismatch')
    require(cfg['seed']==seed and cfg['weights']==weights,'Seed/weight mismatch')
    np.testing.assert_array_equal(cfg['train_ids'],train); np.testing.assert_array_equal(cfg['eval_ids'],ev)
    require(cfg['preprocessing']==stage['audit'] and cfg['stats']==fit_loss_stats(stage,train),'Train-only statistics mismatch')
    logs=pd.read_csv(folder/'loss_log.csv')
    np.testing.assert_array_equal(logs.epoch,np.arange(1,protocol['settings']['epochs']+1))
    require(np.isfinite(logs.to_numpy()).all(),'Nonfinite original training log')
    common,independent=build_pair(stage,cfg['stats'],cfg['settings'],seed)
    require(state_digest(common)==cfg['initial_state_sha256'],'Cannot reproduce original common initialization')
    require(sum(p.numel() for p in common.parameters())==cfg['parameters'],'Common parameter count mismatch')
    initial_backbone=state_digest(common,True)
    blob=torch.load(folder/'last_model.pth',map_location='cpu',weights_only=True)
    require(blob['config']==cfg,'Original checkpoint/config mismatch')
    common.load_state_dict(blob['model'],strict=True)
    require(all(torch.isfinite(v).all() for v in common.state_dict().values()),'Nonfinite original checkpoint')
    pred=load_prediction(folder,stage,ev,'common')
    # Numerical tolerance reflects float32 reductions, not a theoretical violation.
    from .metrics import consistency
    details=consistency(pred, {'arm':'common'})
    require(max(r['absolute_l1'] for r in details)<1e-4,'Original projections fail marginal consistency')
    meta={**cfg,'_backbone_sha256':initial_backbone,
          '_independent_parameters':sum(p.numel() for p in independent.parameters())}
    return meta,common,pred


def reuse_issues(tasks,device):
    result=[]
    for t in tasks:
        cfg=t['common_cfg']
        if cfg['torch_version']!=str(torch.__version__): result.append(f"{t['period']}/{t['seed']}: PyTorch version differs")
        if torch.device(cfg['device'])!=torch.device(device): result.append(f"{t['period']}/{t['seed']}: device type/index differs")
    return result


def reproduce(task,device,settings):
    """Recompute every saved score before reuse; does not fit weights or select models."""
    common,_=build_pair(task['stage'],task['common_cfg']['stats'],settings,task['seed'])
    blob=torch.load(task['folder']/'last_model.pth',map_location='cpu',weights_only=True)
    common.load_state_dict(blob['model']); common.to(device)
    fresh=predict(common,task['stage'],task['ev'],device,settings['batch_size'],'common')
    old=load_prediction(task['folder'],task['stage'],task['ev'],'common')
    errors={}
    for k in old:
        if k=='ids': np.testing.assert_array_equal(old[k],fresh[k]); continue
        np.testing.assert_allclose(fresh[k],old[k],rtol=2e-5,atol=1e-7,
                                   err_msg='Stored prediction cannot be reproduced: '+k)
        errors[k]=float(np.max(np.abs(fresh[k]-old[k])))
    return old,errors
