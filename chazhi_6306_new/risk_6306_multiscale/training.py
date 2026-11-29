"""Paired six-view networks, identical initialization/order; loss alone differs."""
from pathlib import Path
import hashlib
import time
import numpy as np
import torch
from ._engine.models import build
from ._engine.training import predict
from ._engine._compat.adapter import read, dump
from ._engine._compat._frozen.common import setup, completed, finish, require, state_digest, environment, table
from ._engine._compat._frozen._snapshot._legacy._vendor.data import history_batch
from .scales import loss


def train(folder, task, stage, settings, stats, device, arm, identity, stop_after_epoch=None):
    folder=Path(folder); device=torch.device(device)
    model=build(task,settings)
    cfg=dict(arm=arm,period=task['period'],seed=int(task['seed']),settings=settings,
        identity=identity,normalizers=stats,train_ids=task['train'].tolist(),eval_ids=task['ev'].tolist(),
        initial_state_sha256=state_digest(model),parameters=sum(p.numel() for p in model.parameters()),
        inputs='xy,xz,yz,tx,ty,tz,causal_aux',environment=environment(device),
        selection='fixed_final_epoch',initialization='random; identical pair; no pretrained fine tuning')
    setup(folder,cfg)
    if completed(folder):return cfg
    model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
    rng=np.random.default_rng(task['seed']);logs=[];start_epoch=1
    for epoch in range(1,settings['epochs']+1):
        ep=folder/'epochs'/f'{epoch:03d}'
        if not completed(ep):break
        row=read(ep/'record.json');require(row['epoch']==epoch,'Invalid epoch sequence')
        logs.append(row);start_epoch=epoch+1
    for epoch in range(start_epoch+1,settings['epochs']+1):
        require(not (folder/'epochs'/f'{epoch:03d}'/'completed.json').exists(),'Noncontiguous checkpoints')
    if start_epoch>1:
        blob=torch.load(folder/'epochs'/f'{start_epoch-1:03d}'/'checkpoint.pth',map_location='cpu',weights_only=True)
        require(blob['config']==cfg,'Resume configuration mismatch')
        model.load_state_dict(blob['model']);opt.load_state_dict(blob['optimizer'])
        rng.bit_generator.state=blob['numpy_generator_state'];torch.set_rng_state(blob['torch_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(blob['cuda_rng'])
    mask=torch.as_tensor(stage['masks']['xy'],device=device)
    for epoch in range(start_epoch,settings['epochs']+1):
        start=time.monotonic();model.train();ids=rng.permutation(task['train']);totals={}
        for j in range(0,len(ids),settings['batch_size']):
            batch=ids[j:j+settings['batch_size']]
            inputs={k:torch.from_numpy(v).to(device) for k,v in history_batch(stage['views'],batch).items()}
            target=torch.from_numpy(task['joint'].batch(batch)).to(device)
            opt.zero_grad(set_to_none=True)
            rate=model(inputs,return_field=True)['field']
            objective,parts=loss(rate,target,mask,stats,arm)
            require(bool(torch.isfinite(objective)),'Nonfinite loss')
            objective.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            for k,v in dict(objective=objective,**parts).items():
                totals[k]=totals.get(k,0.)+float(v.detach().cpu())*len(batch)/len(ids)
        row=dict(epoch=epoch,seconds=time.monotonic()-start,
                 batch_order_sha256=hashlib.sha256(ids.astype(np.int64).tobytes()).hexdigest(),**totals)
        ep=folder/'epochs'/f'{epoch:03d}';ep.mkdir(parents=True,exist_ok=True)
        pending=ep/'checkpoint.pth.pending'
        torch.save(dict(config=cfg,epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),
            numpy_generator_state=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []),pending)
        pending.replace(ep/'checkpoint.pth');dump(ep/'record.json',row);finish(ep,epoch=epoch)
        logs.append(row)
        print(task['period'],task['seed'],arm,'epoch',epoch,'/',settings['epochs'],'loss',round(totals['objective'],6),flush=True)
        if stop_after_epoch==epoch:raise RuntimeError('SYNTHETIC_INTERRUPTION')
    table(folder,'loss_log',logs)
    torch.save(dict(model=model.state_dict(),config=cfg),folder/'last_model.pth.pending')
    (folder/'last_model.pth.pending').replace(folder/'last_model.pth')
    dump(folder/'run_config.json',cfg);finish(folder,epochs=settings['epochs'])
    del model,opt
    if device.type=='cuda':torch.cuda.empty_cache()
    return cfg
