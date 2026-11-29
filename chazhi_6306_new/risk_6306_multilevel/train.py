"""Fixed epochs, paired initialization, atomic resume, deferred evaluation."""
from pathlib import Path
import time
import numpy as np
import torch
from .model import BANDS,build,initialization,loss_function
from ._eval.core import require,read_json,table
from ._engineer._legacy.common import dump,setup,completed,finish,environment
from ._engineer._legacy._vendor.data import history_batch
from ._engineer._legacy.models import validate_predictions


def batch_inputs(stage,ids,device):
    return {k:torch.from_numpy(v).to(device) for k,v in history_batch(stage['views'],ids).items()}


def fit(folder,stage,train_ids,eval_ids,stats,weights,settings,seed,arm,device,identity,_stop_after_epoch=None):
    folder=Path(folder);device=torch.device(device)
    model=build(stage,stats,settings,seed,arm);init=initialization(model)
    cfg=dict(arm=arm,seed=seed,settings=settings,weights=list(weights),stats=stats,
             train_ids=train_ids.tolist(),eval_ids=eval_ids.tolist(),preprocessing=stage['audit'],
             identity=identity,environment=environment(device),**init)
    setup(folder,cfg)
    if completed(folder):return cfg,True
    model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
    rng=np.random.default_rng(seed);logs=[];start_epoch=1
    checkpoint=folder/'resume.pth'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        require(state['config']==cfg,'Resume configuration changed; choose a new output')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        rng.bit_generator.state=state['numpy_generator_state'];torch.set_rng_state(state['torch_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
        logs=state['logs'];start_epoch=state['epoch']+1
        require(len(logs)==state['epoch'] and [r['epoch'] for r in logs]==list(range(1,start_epoch)),
                'Noncontiguous resume history')
        print('Resume:',folder.name,'epoch',start_epoch,flush=True)
    masks={k:torch.as_tensor(v,dtype=torch.bool,device=device) for k,v in stage['masks'].items()}
    bands=BANDS if arm=='multilevel' else ('band3',)
    for epoch in range(start_epoch,settings['epochs']+1):
        started=time.monotonic();model.train();totals={};order=rng.permutation(train_ids)
        for start in range(0,len(order),settings['batch_size']):
            ids=order[start:start+settings['batch_size']]
            x=batch_inputs(stage,ids,device)
            y={b:{k:torch.from_numpy(v[ids]).to(device) for k,v in stage['band_labels'][b].items()} for b in bands}
            optimizer.zero_grad(set_to_none=True)
            loss,parts=loss_function(model(x),y,masks,stats,weights)
            require(bool(torch.isfinite(loss)),'Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            for k,v in dict(objective=loss,**parts).items():
                totals[k]=totals.get(k,0.)+float(v.detach().cpu())*len(ids)/len(train_ids)
        row=dict(epoch=epoch,seconds=time.monotonic()-started,**totals);logs.append(row)
        torch.save(dict(config=cfg,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),logs=logs,
                        numpy_generator_state=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []),folder/'resume.pth.pending')
        (folder/'resume.pth.pending').replace(checkpoint)
        print(folder.name,'epoch',epoch,'/',settings['epochs'],'loss',round(totals['objective'],6),flush=True)
        if _stop_after_epoch==epoch:raise RuntimeError('SYNTHETIC_INTERRUPTION')
    torch.save(dict(config=cfg,model=model.state_dict()),folder/'last_model.pth.pending')
    (folder/'last_model.pth.pending').replace(folder/'last_model.pth')
    dump(folder/'run_config.json',cfg);table(folder,'loss_log',logs)
    finish(folder,status_detail='fixed_final_epoch',epochs=settings['epochs'])
    return cfg,False


def predict_saved(folder,stage,ids,device):
    require(completed(folder),'Model training incomplete')
    cfg=read_json(Path(folder)/'run_config.json')
    model=build(stage,cfg['stats'],cfg['settings'],cfg['seed'],cfg['arm'])
    state=torch.load(Path(folder)/'last_model.pth',map_location='cpu',weights_only=True)
    require(state['config']==cfg,'Checkpoint configuration mismatch')
    model.load_state_dict(state['model']);model.to(device);model.eval();result={}
    with torch.no_grad():
        for j in range(0,len(ids),cfg['settings']['batch_size']):
            batch=ids[j:j+cfg['settings']['batch_size']]
            for band,views in model(batch_inputs(stage,batch,device)).items():
                for k,value in views.items():result.setdefault(band+'__'+k,[]).append(value.detach().cpu().numpy())
    result={k:np.concatenate(v) for k,v in result.items()};result['ids']=np.asarray(ids)
    for band in (BANDS if cfg['arm']=='multilevel' else ('band3',)):
        pred={k:result[band+'__'+k] for k in stage['labels']}
        pred.update(day=result[band+'__day'],time=result[band+'__time'],ids=ids)
        validate_predictions(pred,stage,ids,'common')
    return result
