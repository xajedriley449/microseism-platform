"""Fixed-budget training; atomic epoch checkpoints; no evaluation-based selection."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from ._legacy.common import (dump,setup,completed,finish,read_json,require,state_digest,environment,table,verify)
from .models import build_pair
from ._legacy.models import validate_predictions
from ._legacy._vendor.data import history_batch
from ._legacy._vendor.model import fit_loss_stats,objective


def predict(model, stage, ids, device, batch_size, arm):
    result = {}; model.eval()
    with torch.no_grad():
        for start in range(0,len(ids),batch_size):
            batch = ids[start:start+batch_size]
            x = {k:torch.from_numpy(v).to(device) for k,v in history_batch(stage['views'],batch).items()}
            for k,v in model(x).items(): result.setdefault(k,[]).append(v.detach().cpu().numpy())
    result = {k:np.concatenate(v) for k,v in result.items()}; result['ids'] = np.asarray(ids)
    validate_predictions(result,stage,ids,arm); return result


def load_prediction(folder, stage, ids, arm):
    with np.load(Path(folder)/'predictions.npz',allow_pickle=False) as z:
        pred = {k:z[k].copy() for k in z.files}
    validate_predictions(pred,stage,ids,arm); return pred


def fit(folder, stage, train_ids, eval_ids, seed, weights, settings, device, arm, identity,
        _stop_after_epoch=None, mode="engineering", defer_prediction=False):
    """The private stop option exists only for a synthetic interrupted-resume test."""
    folder = Path(folder); device = torch.device(device)
    stats = fit_loss_stats(stage,train_ids)
    pair = build_pair(stage,stats,settings,seed,mode); model = pair[0 if arm=='common' else 1]; del pair
    cfg = dict(arm=arm,mode=mode,seed=int(seed),weights=list(weights),settings=settings,identity=identity,
               train_ids=train_ids.tolist(),eval_ids=eval_ids.tolist(),stats=stats,
               preprocessing=stage['audit'],initial_state_sha256=state_digest(model),
               initial_backbone_sha256=state_digest(getattr(model,"base",model),True),
               engineering_initial_sha256=state_digest(model.engineering) if mode=="engineering" else None,
               parameters=sum(p.numel() for p in model.parameters()),environment=environment(device))
    setup(folder,cfg)
    if completed(folder): return (None if defer_prediction else predict_saved(folder,stage,eval_ids,device,settings["batch_size"],arm,mode)),cfg,True
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
    rng = np.random.default_rng(seed); logs=[]; start_epoch=1
    for epoch in range(1,settings['epochs']+1):
        ep = folder/'epochs'/f'{epoch:03d}'
        if not completed(ep): break
        row = read_json(ep/'record.json'); require(row['epoch']==epoch, 'Wrong epoch record')
        logs.append(row); start_epoch=epoch+1
    for epoch in range(start_epoch+1,settings['epochs']+1):
        require(not (folder/'epochs'/f'{epoch:03d}'/'completed.json').exists(), 'Noncontiguous checkpoints')
    if start_epoch > 1:
        blob = torch.load(folder/'epochs'/f'{start_epoch-1:03d}'/'checkpoint.pth',map_location='cpu',weights_only=True)
        require(blob['config']==cfg and blob['epoch']==start_epoch-1,'Resume checkpoint mismatch')
        model.load_state_dict(blob['model']); optimizer.load_state_dict(blob['optimizer'])
        rng.bit_generator.state=blob['numpy_generator_state']; torch.set_rng_state(blob['torch_rng'])
        if device.type=='cuda': torch.cuda.set_rng_state_all(blob['cuda_rng'])
        print('Resuming',folder.name,'at epoch',start_epoch,flush=True)
    masks={k:torch.as_tensor(v,dtype=torch.bool,device=device) for k,v in stage['masks'].items()}
    for epoch in range(start_epoch,settings['epochs']+1):
        start=time.monotonic(); model.train(); totals={}; ids=rng.permutation(train_ids)
        for j in range(0,len(ids),settings['batch_size']):
            batch=ids[j:j+settings['batch_size']]
            x={k:torch.from_numpy(v).to(device) for k,v in history_batch(stage['views'],batch).items()}
            y={k:torch.from_numpy(v[batch]).to(device) for k,v in stage['labels'].items()}
            optimizer.zero_grad(set_to_none=True)
            loss,parts=objective(model(x),y,masks,stats,*weights)
            require(bool(torch.isfinite(loss)),'Nonfinite objective')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); optimizer.step()
            for k,v in dict(objective=loss,**parts).items():
                totals[k]=totals.get(k,0.)+float(v.detach().cpu())*len(batch)/len(ids)
        row=dict(epoch=epoch,seconds=time.monotonic()-start,**totals)
        ep=folder/'epochs'/f'{epoch:03d}'; ep.mkdir(parents=True,exist_ok=True)
        tmp=ep/'checkpoint.pth.pending'
        torch.save(dict(config=cfg,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),
                        numpy_generator_state=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []),tmp)
        tmp.replace(ep/'checkpoint.pth'); dump(ep/'record.json',row); finish(ep,epoch=epoch)
        logs.append(row)
        print(folder.name,'epoch',epoch,'/',settings['epochs'],'loss',round(totals['objective'],6),flush=True)
        if _stop_after_epoch == epoch: raise RuntimeError('SYNTHETIC_INTERRUPTION')
    table(folder,'loss_log',logs)
    torch.save(dict(model=model.state_dict(),config=cfg),folder/'last_model.pth.pending')
    (folder/'last_model.pth.pending').replace(folder/'last_model.pth')
    dump(folder/'run_config.json',cfg)
    finish(folder,epochs=settings['epochs'],selection='fixed_final_epoch')
    pred=None if defer_prediction else predict_saved(folder,stage,eval_ids,device,settings["batch_size"],arm,mode)
    return pred,cfg,False


def predict_saved(folder,stage,ids,device,batch_size,arm,mode):
    folder=Path(folder)
    require(completed(folder), "Model training is not complete")
    cfg=read_json(folder/'run_config.json')
    pair=build_pair(stage,cfg['stats'],cfg['settings'],cfg['seed'],mode)
    model=pair[0 if arm=='common' else 1];del pair
    blob=torch.load(folder/'last_model.pth',map_location='cpu',weights_only=True)
    require(blob['config']==cfg, 'Saved checkpoint configuration mismatch')
    model.load_state_dict(blob['model'],strict=True);model.to(device)
    return predict(model,stage,ids,device,batch_size,arm)
