"""Validate and reproduce the existing independent-head comparator before reuse."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ._legacy.common import require,sha,read_json,verify,state_digest,environment
from ._legacy.models import build_pair
from ._legacy.train import load_prediction,predict
from ._legacy._vendor.model import fit_loss_stats

LEGACY=Path(__file__).resolve().parent/'_legacy'


def check_structure(root,baseline,tasks,device,require_environment=True):
    root=Path(root).resolve();end=read_json(root/'completed.json');spec=read_json(root/'protocol.json')
    require(end.get('status')=='complete','Old structure comparison is incomplete')
    require('protocol.json' in end['hashes'],'Old structure protocol missing from completion record')
    verify(root,{'protocol.json':end['hashes']['protocol.json']})
    require(spec['common_policy']=='reuse','Expected completed original structure comparison with common-policy reuse')
    require(Path(spec['baseline'].replace('\\','/')).name==Path(baseline).name,'Structure uses another projection baseline')
    require(spec['primary_time_source']=='tx','Different primary time head')
    for name in ['common.py','models.py','train.py','metrics.py','_vendor/data.py','_vendor/model.py','_vendor/geometry.py','_vendor/evaluate.py']:
        require(spec['implementation'][name]==sha(LEGACY/name),'Different original structure source: '+name)
    original_baseline_hash=spec['baseline_fingerprints']
    for task in tasks:
        for n in ('completed.json','last_model.pth','predictions.npz','run_config.json'):
            suffix='/models/'+task['folder'].name+'/'+n
            found=[h for k,h in original_baseline_hash.items() if k.replace('\\','/').endswith(suffix)]
            require(len(found)==1 and found[0]==sha(task['folder']/n),'Old common comparator changed: '+suffix)
    fingerprints={str(root/'protocol.json'):sha(root/'protocol.json'),str(root/'completed.json'):sha(root/'completed.json')}
    issues=[];info={}
    for task in tasks:
        period,seed=task['period'],task['seed'];folder=root/'models'/f'{period}_independent_seed{seed}'
        rel=(folder/'completed.json').relative_to(root).as_posix()
        require(rel in end['hashes'],'Old independent model lacks root completion evidence')
        verify(root,{rel:end['hashes'][rel]})
        ce=read_json(folder/'completed.json')
        require(ce.get('status')=='complete' and ce.get('epochs')==15,'Independent model is not the fixed final epoch')
        names=('protocol.json','run_config.json','last_model.pth','predictions.npz','loss_log.csv')
        require(set(names)<=set(ce['hashes']),'Independent run files missing')
        hashes={n:ce['hashes'][n] for n in names};verify(folder,hashes)
        fingerprints.update({str(folder/n):h for n,h in hashes.items()})
        fingerprints[str(folder/'completed.json')]=sha(folder/'completed.json')
        cfg=read_json(folder/'run_config.json')
        require(read_json(folder/'protocol.json')==cfg,'Independent model protocol/config mismatch')
        require(cfg['identity']['spec']==spec and cfg['identity']['period']==period,'Independent identity mismatch')
        require(cfg['arm']=='independent' and cfg['seed']==seed,'Independent arm/seed mismatch')
        require(cfg['settings']==task['common_cfg']['settings']==spec['settings'],'Training settings differ')
        require(cfg['weights']==task['weights'],'Projection loss weights differ')
        require(cfg['preprocessing']==task['stage']['audit'],'Independent preprocessing differs')
        require(cfg['stats']==fit_loss_stats(task['stage'],task['train']),'Independent loss statistics differ')
        np.testing.assert_array_equal(cfg['train_ids'],task['train']);np.testing.assert_array_equal(cfg['eval_ids'],task['ev'])
        log=pd.read_csv(folder/'loss_log.csv');np.testing.assert_array_equal(log.epoch,np.arange(1,16))
        require(np.isfinite(log.to_numpy()).all(),'Invalid independent training log')
        _,model=build_pair(task['stage'],cfg['stats'],cfg['settings'],seed)
        require(state_digest(model)==cfg['initial_state_sha256'],'Independent initialization cannot be reproduced')
        require(state_digest(model,True)==task['common_cfg']['_backbone_sha256'],'Old pair backbones differ')
        require(sum(p.numel() for p in model.parameters())==cfg['parameters'],'Independent parameter count mismatch')
        blob=torch.load(folder/'last_model.pth',map_location='cpu',weights_only=True)
        require(blob['config']==cfg,'Independent checkpoint/config mismatch');model.load_state_dict(blob['model'],strict=True)
        require(all(torch.isfinite(v).all() for v in model.state_dict().values()),'Nonfinite independent checkpoint')
        load_prediction(folder,task['stage'],task['ev'],'independent')
        if cfg['environment']!=environment(device):issues.append(f'{period}/{seed}: independent runtime differs')
        info[(period,seed)]=dict(folder=folder,cfg=cfg)
    if require_environment:require(not issues,'Cannot reuse old independent models in a different runtime. Use the original env2/device, or explicitly choose --policy refit with a new --output (24 fits).')
    return info,fingerprints,issues


def reproduce_independent(item,task,device):
    cfg=item['cfg'];folder=item['folder']
    _,model=build_pair(task['stage'],cfg['stats'],cfg['settings'],cfg['seed'])
    blob=torch.load(folder/'last_model.pth',map_location='cpu',weights_only=True)
    model.load_state_dict(blob['model']);model.to(device)
    fresh=predict(model,task['stage'],task['ev'],device,cfg['settings']['batch_size'],'independent')
    old=load_prediction(folder,task['stage'],task['ev'],'independent');errors={}
    for k in old:
        if k=='ids':np.testing.assert_array_equal(fresh[k],old[k]);continue
        np.testing.assert_allclose(fresh[k],old[k],rtol=2e-5,atol=1e-7,err_msg='Independent prediction cannot be reproduced: '+k)
        errors[k]=float(np.max(np.abs(fresh[k]-old[k])))
    return old,errors
