"""Read-only bridge to byte-identical frozen source and old trained weights."""
from pathlib import Path
import json
import hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
DEFAULTS=dict(direct='output_6306_direct4d_v1/session_main',
              joint='output_6306_engineering_joint_v1/session_main',
              baseline='output_6306_projection_supervision_v1/session_20261101_094819_680064',
              source='output_6306_rotated_v1/session_20261101_083443_739680',
              reports='risk_6306_mining/source/reports_raw.csv')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.pending');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)

def package_check():
    manifest=read(HERE/'manifest.json')
    for n,h in manifest.items():
        if sha(HERE/n)!=h: raise ValueError('Package changed: '+n)
    return manifest

def resolve(project, values):
    return {k:(Path(values.get(k) or v) if Path(values.get(k) or v).is_absolute() else project/(values.get(k) or v)).resolve() for k,v in DEFAULTS.items()}

def load(project, paths, device):
    from ._frozen.context import load_context
    from ._frozen.common import verify, require
    import torch
    direct=paths['direct']; spec=read(direct/'protocol.json'); end=read(direct/'completed.json')
    require(end.get('status')=='complete','Direct4D experiment incomplete')
    require(spec['inputs']=='engineering' and spec['policy']=='reuse','Only frozen engineering/reuse experiment is supported')
    # Verify the entire completed source, then compare bundled files with the executed implementation.
    verify(direct,end['hashes'])
    for n,h in read(HERE/'frozen_manifest.json').items():
        require(spec['implementation'].get(n)==h,'Frozen source differs from executed direct4d: '+n)
    ctx, protocol, tasks, hashes, aux=load_context(project,paths['joint'],paths['baseline'],paths['source'],paths['reports'],'engineering',device,'reuse')
    require(spec['settings']==protocol['settings'] and spec['seeds']==protocol['seeds'],'Training recipe mismatch')
    hashes[str(direct/'completed.json')]=sha(direct/'completed.json')
    hashes.update({str(direct/n):h for n,h in end['hashes'].items()})
    for t in tasks:
        require(t['joint'].digest==spec['joint_label_sha256'][t['period']],'Joint labels changed')
        folder=direct/'models'/f"{t['period']}_direct4d_seed{t['seed']}"
        cfg=read(folder/'run_config.json')
        require(cfg['arm']=='direct4d' and cfg['mode']=='engineering' and cfg['seed']==t['seed'],'Wrong direct model')
        require(cfg['settings']==protocol['settings'] and cfg['preprocessing']==t['stage']['audit'],'Preprocessing mismatch')
        require(cfg['initial_state_sha256']==t['initial_state_sha256'],'Pair initialization mismatch')
        np.testing.assert_array_equal(cfg['train_ids'],t['train']);np.testing.assert_array_equal(cfg['eval_ids'],t['ev'])
        blob=torch.load(folder/'last_model.pth',map_location='cpu',weights_only=True)
        require(blob['config']==cfg,'Checkpoint metadata mismatch')
        t['checkpoints']={'projection':t['old_folder']/'last_model.pth','direct4d':folder/'last_model.pth'}
        t['caches']={arm:direct/'predictions'/f"{t['period']}_{arm}_seed{t['seed']}.npz" for arm in t['checkpoints']}
    return ctx,protocol,tasks,{**ctx['fingerprints'],**hashes}

def infer(task,arm,settings,device,out):
    """Stream into a .npy map; compare ALL original projections before accepting it."""
    import torch
    from ._frozen.train import load_model
    from ._frozen._snapshot._legacy._vendor.data import history_batch
    from ._frozen._snapshot._legacy._vendor.model import project_field
    path=Path(out);meta_path=path.with_suffix('.json')
    identity=dict(checkpoint_sha256=sha(task['checkpoints'][arm]),label_sha256=task['joint'].digest,
                  ids=task['ev'].tolist(),device=device,torch_version=str(torch.__version__),
                  reference_sha256=sha(task['caches'][arm]),batch_size=settings['batch_size'])
    if meta_path.exists():
        old=read(meta_path)
        if old['identity']!=identity or sha(path)!=old['field_sha256']: raise ValueError('Prediction cache changed')
        return np.load(path,mmap_mode='r'),old['errors']
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix('.pending.npy');ids=task['ev']
    field=np.lib.format.open_memmap(pending,mode='w+',dtype=np.float32,shape=(len(ids),*task['joint'].shape))
    model=load_model(task['checkpoints'][arm],task,settings,'engineering',device);model.eval()
    errors={}
    with np.load(task['caches'][arm],allow_pickle=False) as old, torch.no_grad():
        np.testing.assert_array_equal(old['ids'],ids)
        for start in range(0,len(ids),settings['batch_size']):
            batch=ids[start:start+settings['batch_size']]
            x={k:torch.from_numpy(v).to(device) for k,v in history_batch(task['stage']['views'],batch).items()}
            pred=model(x,return_field=True);r=pred.pop('field')
            recon=project_field(r)
            for k,v in pred.items():
                np.testing.assert_allclose(v.cpu().numpy(),recon[k].cpu().numpy(),rtol=2e-5,atol=1e-7)
                fresh=v.cpu().numpy();target=old[k][start:start+len(batch)]
                np.testing.assert_allclose(fresh,target,rtol=2e-5,atol=1e-7,err_msg='Replay mismatch '+k)
                errors[k]=max(errors.get(k,0.),float(np.max(np.abs(fresh-target))))
            field[start:start+len(batch)]=r.cpu().numpy()
    field.flush();del field,model
    pending.replace(path)
    dump(meta_path,dict(identity=identity,errors=errors,field_sha256=sha(path)))
    if str(device).startswith('cuda'): torch.cuda.empty_cache()
    return np.load(path,mmap_mode='r'),errors

def event_table(ctx,task):
    from ._frozen._snapshot._legacy._vendor.data import time_bins
    e=ctx['events'];e=e[(e.energy_J>=1e5)&e.day_index.isin(task['ev'])].copy()
    ze=np.asarray(task['stage']['audit']['z_edges']);e['t_bin']=time_bins(e,task['stage']['bins'])
    e['z_bin']=np.clip(np.searchsorted(ze,e.z,side='right')-1,0,len(ze)-2)
    e['z_outside_train_bounds']=(e.z<ze[0])|(e.z>ze[-1])
    e['y_bin']=e.y_index;e['x_bin']=e.x_index
    return e
