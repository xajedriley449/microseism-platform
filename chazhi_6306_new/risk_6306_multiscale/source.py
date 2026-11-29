"""Verify existing sources and reuse read-only full-field caches when available."""
from pathlib import Path
import numpy as np
import torch
from ._engine._compat.adapter import load, read, dump, sha, infer
from ._engine._compat._frozen.common import require, verify


def verify_intraday(root, tasks, settings, source_hashes):
    root=Path(root);end=read(root/'completed.json');spec=read(root/'protocol.json')
    require(end.get('status')=='complete','Intraday experiment must be complete')
    require(spec.get('task')=='historical_intraday_input_ablation','Wrong intraday source')
    require(spec['settings']==settings and spec['supervision']=='original_six_projection','Intraday recipe changed')
    require(end['hashes'].get('protocol.json')==sha(root/'protocol.json'),'Intraday protocol changed')
    require(all(spec['sources'].get(k)==h for k,h in source_hashes.items()),
            'Intraday input identity differs; use original project/source paths')
    hashes={str(root/'protocol.json'):sha(root/'protocol.json'),str(root/'completed.json'):sha(root/'completed.json')}
    bundle=Path(__file__).resolve().parent/'_engine'
    for name in ('models.py','features.py','training.py'):
        require(spec['implementation'].get(name)==sha(bundle/name),'Intraday engine differs: '+name)
    for t in tasks:
        model=root/'models'/f"{t['period']}_seed{t['seed']}_intraday"
        rel=model.relative_to(root).as_posix();cfg=read(model/'run_config.json')
        for name in ('completed.json','run_config.json','last_model.pth'):
            h=end['hashes'].get(rel+'/'+name)
            require(h is not None and sha(model/name)==h,'Changed intraday artifact: '+str(model/name))
            hashes[str(model/name)]=h
        require(cfg['arm']=='intraday' and cfg['period']==t['period'] and cfg['seed']==t['seed'],'Wrong intraday checkpoint')
        require(cfg['settings']==settings,'Intraday training recipe mismatch')
        require(cfg['identity']['root_protocol_sha256']==sha(root/'protocol.json'),'Intraday model provenance mismatch')
        np.testing.assert_array_equal(cfg['train_ids'],t['train']);np.testing.assert_array_equal(cfg['eval_ids'],t['ev'])
        t['intraday_checkpoint']=model/'last_model.pth'
    return hashes


def _read_cache(path, task, checkpoint, settings, expected_reference=None):
    path=Path(path);mp=path.with_suffix('.json')
    if not path.exists() and not mp.exists():return None
    require(path.exists() and mp.exists(),'Partial source cache; restore it or use a different source cache path: '+str(path))
    meta=read(mp);identity=meta['identity']
    require(identity['checkpoint_sha256']==sha(checkpoint),'Cache belongs to another checkpoint')
    require(identity['ids']==task['ev'].tolist(),'Cache dates differ')
    require(identity.get('batch_size')==settings['batch_size'],'Cache batch recipe differs')
    if expected_reference is not None:
        require(identity.get('label_sha256')==task['joint'].digest,'Cache labels differ')
        require(identity.get('reference_sha256')==sha(expected_reference),'Cache reference differs')
    require(meta['field_sha256']==sha(path),'Source field cache checksum failed')
    a=np.load(path,mmap_mode='r',allow_pickle=False)
    require(a.shape==(len(task['ev']),*task['joint'].shape),'Source cache dimensions differ')
    return a


def frozen_field(task, arm, stage, settings, device, paths, out):
    name=f"{task['period']}_seed{task['seed']}"
    if arm in ('projection','direct4d'):
        candidates=[paths['joint_eval']/'field_cache'/f'{name}_{arm}.npy']
        if arm=='projection':candidates.append(paths['intraday']/'field_cache'/f'{name}_spatial.npy')
        for path in candidates:
            a=_read_cache(path,task,task['checkpoints'][arm],settings,task['caches'][arm])
            if a is not None:
                return a,dict(mode='read_existing_cache',path=str(path),sha256=sha(path))
        path=Path(out)/f'{name}_{arm}.npy'
        a,errors=infer(task,arm,settings,device,path)
        return a,dict(mode='replay_checkpoint_no_training',path=str(path),sha256=sha(path),projection_replay_errors=errors)
    require(arm=='intraday','Unknown frozen arm')
    path=paths['intraday']/'field_cache'/f'{name}_intraday.npy'
    a=_read_cache(path,task,task['intraday_checkpoint'],settings)
    if a is not None:
        # Bind to the completed original run, not only a mutable sidecar.
        end=read(paths['intraday']/'completed.json')
        rel=path.relative_to(paths['intraday']).as_posix()
        require(end['hashes'].get(rel)==sha(path),'Intraday cache absent from completed source record')
        return a,dict(mode='read_existing_cache',path=str(path),sha256=sha(path))
    require(stage is not None,'Need reconstructed six-view inputs to replay intraday weights')
    from ._engine.training import predict
    path=Path(out)/f'{name}_intraday.npy'
    a=predict(task['intraday_checkpoint'],task,stage,settings,device,path)
    return a,dict(mode='replay_checkpoint_no_training',path=str(path),sha256=sha(path))
