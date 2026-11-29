"""Deterministic paired training, internal selection, and verified completed-run reuse."""
from pathlib import Path
import hashlib
import random
import numpy as np
import pandas as pd
import torch
from .data import dump, read_json, sha, verify, require, history_batch
from .model import ProjectionNet, fit_loss_stats, objective, occupancy_probability

ARMS = ('base', 'space', 'six')


def state_digest(model):
    h = hashlib.sha256()
    for key, val in model.state_dict().items():
        h.update(key.encode()); h.update(val.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def fit_run(folder, stage, train_ids, eval_ids, seed, weights, protocol, device_name, settings):
    folder = Path(folder)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(settings['threads'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    device = torch.device(device_name)
    require(device.type != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable; activate env2 or pass -Device cpu')
    stats = fit_loss_stats(stage, train_ids)
    model = ProjectionNet(stage['area'],stage['z_bins'],stage['bins'],stats['mean_daily_count'],settings['hidden']).to(device)
    cfg = dict(protocol=protocol, seed=int(seed), weights=list(weights), train_ids=train_ids.tolist(),
               eval_ids=eval_ids.tolist(), stats=stats, preprocessing=stage['audit'], settings=settings,
               parameters=sum(p.numel() for p in model.parameters()), initial_state_sha256=state_digest(model),
               device=str(device), torch_version=str(torch.__version__))
    names = ('run_config.json','loss_log.csv','last_model.pth','predictions.npz')
    if folder.exists():
        require((folder/'completed.json').exists(), 'Incomplete run preserved; use a new -Output: '+str(folder))
        require(read_json(folder/'run_config.json') == cfg, 'Run/config/environment changed: '+str(folder))
        end = read_json(folder/'completed.json')
        require(end.get('epochs') == settings['epochs'] and end.get('status') == 'fixed_final_epoch', 'Incomplete run')
        require(set(end['hashes']) == set(names), 'Missing artifact hashes')
        verify(folder,end['hashes'])
        logs = pd.read_csv(folder/'loss_log.csv')
        np.testing.assert_array_equal(logs.epoch, np.arange(1,settings['epochs']+1))
        require(np.isfinite(logs.to_numpy()).all(), 'Nonfinite training log')
        with np.load(folder/'predictions.npz',allow_pickle=False) as z:
            pred = {k:z[k].copy() for k in z.files}
        validate_prediction(pred,stage,eval_ids)
        return pred,cfg,True
    folder.mkdir(parents=True)
    dump(folder/'run_config.json',cfg)
    optimizer = torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
    masks = {k:torch.as_tensor(v,dtype=torch.bool,device=device) for k,v in stage['masks'].items()}
    rng = np.random.default_rng(seed); logs = []
    for epoch in range(1,settings['epochs']+1):
        model.train(); totals = {}; num = 0
        ids = rng.permutation(train_ids)
        for start in range(0,len(ids),settings['batch_size']):
            batch = ids[start:start+settings['batch_size']]
            x = {k:torch.from_numpy(v).to(device) for k,v in history_batch(stage['views'],batch).items()}
            y = {k:torch.from_numpy(v[batch]).to(device) for k,v in stage['labels'].items()}
            optimizer.zero_grad(set_to_none=True)
            loss, parts = objective(model(x),y,masks,stats,*weights)
            require(bool(torch.isfinite(loss)), 'Nonfinite objective')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            for k,v in dict(objective=loss,**parts).items():
                totals[k] = totals.get(k,0.) + float(v.detach().cpu())*len(batch)
            num += len(batch)
        row = dict(epoch=epoch, **{k:v/num for k,v in totals.items()}); logs.append(row)
        print(folder.name, 'epoch',epoch,'objective',round(row['objective'],6),flush=True)
    # Publish the final log only once. Progress remains visible on stdout.
    # This also prevents asynchronous file sync from restoring an earlier epoch log.
    temporary_log = folder/'loss_log.pending.csv'
    pd.DataFrame(logs).to_csv(temporary_log,index=False)
    temporary_log.replace(folder/'loss_log.csv')
    torch.save(dict(model=model.state_dict(),config=cfg),folder/'last_model.pth')
    model.eval(); predictions = {}
    with torch.no_grad():
        for start in range(0,len(eval_ids),settings['batch_size']):
            batch = eval_ids[start:start+settings['batch_size']]
            x = {k:torch.from_numpy(v).to(device) for k,v in history_batch(stage['views'],batch).items()}
            for k,v in model(x).items():
                predictions.setdefault(k,[]).append(v.cpu().numpy())
    predictions = {k:np.concatenate(v) for k,v in predictions.items()}
    predictions['ids'] = np.asarray(eval_ids)
    validate_prediction(predictions,stage,eval_ids)
    np.savez_compressed(folder/'predictions.npz',**predictions)
    persisted_log = pd.read_csv(folder/'loss_log.csv')
    np.testing.assert_array_equal(persisted_log.epoch,np.arange(1,settings['epochs']+1))
    require(np.isfinite(persisted_log.to_numpy()).all(),'Invalid saved training log')
    dump(folder/'completed.json',dict(status='fixed_final_epoch',epochs=settings['epochs'],
                                     hashes={n:sha(folder/n) for n in names}))
    return predictions,cfg,False


def validate_prediction(pred,stage,ids):
    np.testing.assert_array_equal(pred['ids'],ids)
    for k in (*stage['labels'],'day','time'):
        require(k in pred and np.isfinite(pred[k]).all() and (pred[k] >= 0).all(), 'Invalid predicted rate: '+k)
        shape = stage['labels'][k][ids].shape if k in stage['labels'] else ((len(ids),) if k=='day' else (len(ids),stage['bins']))
        require(pred[k].shape == shape, 'Prediction shape: '+k)
    require((pred['xy'][:,~stage['masks']['xy']] == 0).all(), 'Outside-domain rate')
    for k in stage['labels']:
        np.testing.assert_allclose(pred[k].sum((1,2)),pred['day'],rtol=5e-6,atol=1e-7)
    np.testing.assert_allclose(pred['time'].sum(1),pred['day'],rtol=5e-6,atol=1e-7)
    for k in ('tx','ty','tz'):
        np.testing.assert_allclose(pred[k].sum(2),pred['time'],rtol=5e-6,atol=1e-7)


def validation_score(pred,stage,ids,stats):
    # Only common XY/day score decides auxiliary weights, never an A/B metric.
    from .model import occupancy_bce
    active = stage['masks']['xy']
    counts = stage['labels']['xy'][ids]
    y = torch.from_numpy((counts[:,active]>0).astype(np.float64))
    cell = occupancy_bce(torch.from_numpy(pred['xy'][:,active].astype(np.float64)),y).mean().item()
    day = occupancy_bce(torch.from_numpy(pred['day'].astype(np.float64)),
                        torch.from_numpy((counts.sum((1,2))>0).astype(np.float64))).mean().item()
    return .5*(cell/stats['cell_entropy']+day/stats['day_entropy'])


def choose_weights(folder,stage,train_ids,val_ids,protocol,device,settings,candidates=(.1,.3,1.)):
    positives = int((stage['labels']['xy'][val_ids].sum((1,2))>0).sum())
    if positives == 0 or positives == len(val_ids):
        # Predeclared fallback, not a search for a more convenient validation window.
        result = dict(spatial=.1,temporal=.1,selection='fixed_predeclared_fallback_validation_single_class',
                      validation_positive_days=positives,validation_days=len(val_ids),runs=0)
        Path(folder).mkdir(parents=True,exist_ok=True);dump(Path(folder)/'selection.json',result)
        return result,0,0
    rows=[];new=0;reused=0
    def pilot(name, weights):
        nonlocal new,reused
        pred,cfg,was_reused = fit_run(Path(folder)/name,stage,train_ids,val_ids,42,weights,protocol,device,settings)
        new += int(not was_reused); reused += int(was_reused)
        score = validation_score(pred,stage,val_ids,cfg['stats'])
        rows.append(dict(name=name,spatial=weights[0],temporal=weights[1],primary_validation_loss=score))
        return score
    pilot('base',(0.,0.))
    # Positive weights ensure the planned arms actually enable the stated constraints.
    spatial = min((pilot('space_'+str(w),(w,0.)),w) for w in candidates)[1]
    temporal = min((pilot('six_'+str(w),(spatial,w)),w) for w in candidates)[1]
    pd.DataFrame(rows).to_csv(Path(folder)/'candidates.csv',index=False)
    result = dict(spatial=spatial,temporal=temporal,selection='chronological_inner_validation_primary_BCE',
                  validation_positive_days=positives,validation_days=len(val_ids),pilot_seed=42,
                  candidates=list(candidates),runs=len(rows),
                  comparison='base also retained; positive candidates do not imply auxiliary supervision improves baseline')
    dump(Path(folder)/'selection.json',result)
    return result,new,reused
