"""Fixed 15-epoch projection supervision; atomic epoch checkpoints and resume."""
from pathlib import Path
import time
import hashlib
import numpy as np
import torch
from .models import build
from ._compat.adapter import dump, read, sha
from ._compat._frozen.common import setup, completed, finish, environment, state_digest, require
from ._compat._frozen._snapshot._legacy._vendor.data import history_batch
from ._compat._frozen._snapshot._legacy._vendor.model import objective, fit_loss_stats, project_field

ARMS = ('intraday', 'clock_flat')


def train(folder, task, stage, settings, device, arm, identity, stop_after_epoch=None):
    require(arm in ARMS, 'Unknown training arm')
    folder=Path(folder);device=torch.device(device)
    model=build(task,settings)
    stats=fit_loss_stats(task['stage'],task['train'])
    config=dict(arm=arm, period=task['period'], seed=int(task['seed']),settings=settings,
                weights=list(task['weights']),identity=identity,train_ids=task['train'].tolist(),
                eval_ids=task['ev'].tolist(),stats=stats,environment=environment(device),
                initial_state_sha256=state_digest(model),base_initial_state_sha256=state_digest(model.base),
                parameters=sum(p.numel() for p in model.parameters()),
                selection='fixed_final_epoch; no A/B selection; trained from original random base initialization')
    setup(folder,config)
    if completed(folder):return config
    # Zero heads make both new networks exactly the old network at initialization.
    probe=task['train'][:1]
    x={k:torch.from_numpy(v) for k,v in history_batch(stage['views'],probe).items()}
    with torch.no_grad():
        a=model(x,return_field=True);b=model.base(x,return_field=True)
        for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    del a,b,x
    model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
    rng=np.random.default_rng(task['seed']);logs=[];start_epoch=1
    for epoch in range(1,settings['epochs']+1):
        ep=folder/'epochs'/f'{epoch:03d}'
        if not completed(ep):break
        row=read(ep/'record.json');require(row['epoch']==epoch,'Invalid epoch order')
        logs.append(row);start_epoch=epoch+1
    for epoch in range(start_epoch+1,settings['epochs']+1):
        require(not (folder/'epochs'/f'{epoch:03d}'/'completed.json').exists(),'Noncontiguous checkpoints')
    if start_epoch>1:
        blob=torch.load(folder/'epochs'/f'{start_epoch-1:03d}'/'checkpoint.pth',map_location='cpu',weights_only=True)
        require(blob['config']==config,'Resume identity mismatch')
        model.load_state_dict(blob['model']);opt.load_state_dict(blob['optimizer'])
        rng.bit_generator.state=blob['numpy_generator_state'];torch.set_rng_state(blob['torch_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(blob['cuda_rng'])
        print('RESUME',task['period'],task['seed'],arm,'epoch',start_epoch,flush=True)
    masks={k:torch.as_tensor(v,dtype=torch.bool,device=device) for k,v in stage['masks'].items()}
    for epoch in range(start_epoch,settings['epochs']+1):
        start=time.monotonic();model.train();ids=rng.permutation(task['train']);totals={}
        for j in range(0,len(ids),settings['batch_size']):
            batch=ids[j:j+settings['batch_size']]
            x={k:torch.from_numpy(v).to(device) for k,v in history_batch(stage['views'],batch).items()}
            y={k:torch.from_numpy(v[batch]).to(device) for k,v in stage['labels'].items()}
            opt.zero_grad(set_to_none=True)
            loss,parts=objective(model(x),y,masks,stats,*task['weights'])
            require(bool(torch.isfinite(loss)),'Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            for k,v in dict(objective=loss,**parts).items():totals[k]=totals.get(k,0.)+float(v.detach().cpu())*len(batch)/len(ids)
        row=dict(epoch=epoch,seconds=time.monotonic()-start,
                 batch_order_sha256=hashlib.sha256(ids.astype(np.int64).tobytes()).hexdigest(),**totals)
        ep=folder/'epochs'/f'{epoch:03d}';ep.mkdir(parents=True,exist_ok=True)
        pending=ep/'checkpoint.pth.pending'
        torch.save(dict(config=config,epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),
                        numpy_generator_state=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []),pending)
        pending.replace(ep/'checkpoint.pth');dump(ep/'record.json',row);finish(ep,epoch=epoch)
        logs.append(row)
        print(task['period'],task['seed'],arm,'epoch',epoch,'/',settings['epochs'],'loss',round(totals['objective'],6),flush=True)
        if stop_after_epoch==epoch:raise RuntimeError('SYNTHETIC_INTERRUPTION')
    import pandas as pd
    pd.DataFrame(logs).to_csv(folder/'loss_log.csv',index=False,encoding='utf-8-sig')
    # Also works when interruption happened immediately after the last epoch.
    torch.save(dict(model=model.state_dict(),config=config),folder/'last_model.pth.pending')
    (folder/'last_model.pth.pending').replace(folder/'last_model.pth')
    dump(folder/'run_config.json',config);finish(folder,epochs=settings['epochs'])
    del model,opt
    if device.type=='cuda':torch.cuda.empty_cache()
    return config


def predict(checkpoint,task,stage,settings,device,path):
    path=Path(path);meta=path.with_suffix('.json')
    identity=dict(checkpoint_sha256=sha(checkpoint),ids=task['ev'].tolist(),
                  torch_version=str(torch.__version__),device=str(device),batch_size=settings['batch_size'])
    if meta.exists():
        old=read(meta)
        require(old['identity']==identity and sha(path)==old['field_sha256'],'Inference cache changed')
        return np.load(path,mmap_mode='r')
    blob=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=build(task,settings);model.load_state_dict(blob['model'],strict=True);model.to(device);model.eval()
    path.parent.mkdir(parents=True,exist_ok=True);pending=path.with_suffix('.pending.npy')
    field=np.lib.format.open_memmap(pending,mode='w+',dtype=np.float32,shape=(len(task['ev']),*task['joint'].shape))
    with torch.no_grad():
        for j in range(0,len(task['ev']),settings['batch_size']):
            ids=task['ev'][j:j+settings['batch_size']]
            x={k:torch.from_numpy(v).to(device) for k,v in history_batch(stage['views'],ids).items()}
            out=model(x,return_field=True);r=out.pop('field')
            require(bool(torch.isfinite(r).all()) and bool((r>=0).all()),'Invalid predictions')
            for k,v in project_field(r).items():torch.testing.assert_close(out[k],v,rtol=0,atol=0)
            require(bool((r[:,:,:,~torch.as_tensor(stage['masks']['xy'],device=device)]==0).all()),'Inactive mass')
            field[j:j+len(ids)]=r.cpu().numpy()
    field.flush();del field,model
    pending.replace(path);dump(meta,dict(identity=identity,field_sha256=sha(path)))
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    return np.load(path,mmap_mode='r')
