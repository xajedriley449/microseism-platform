from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import torch
from risk_6306_projection_supervision.data import (read_json,sha,require,verify,load_source,
    select_period,inner_split,prepare_stage,history_batch)
from risk_6306_projection_supervision.model import ProjectionNet,fit_loss_stats,objective
from risk_6306_projection_supervision.train import state_digest,validate_prediction

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent


def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.pending')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def table(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    (rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)).to_csv(path,index=False,encoding='utf-8-sig')


def sliced_table(folder,name,rows,limit=90000):
    """One full CSV plus independently readable UTF8 shards, always below connector cap."""
    frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    table(folder/(name+'.csv'),frame)
    if frame.empty:return []
    header=frame.iloc[:0].to_csv(index=False);chunk=[];size=len(header.encode())+3;parts=[]
    def flush():
        path=folder/'readable_parts'/f'{name}_{len(parts)+1:03}.csv';path.parent.mkdir(exist_ok=True)
        path.write_text(header+''.join(chunk),encoding='utf-8-sig');parts.append(str(path.relative_to(folder)))
    for i in range(len(frame)):
        line=frame.iloc[[i]].to_csv(index=False,header=False);n=len(line.encode())
        require(n+len(header.encode())+3<=limit,'Single CSV row too large')
        if chunk and size+n>limit:flush();chunk=[];size=len(header.encode())+3
        chunk.append(line);size+=n
    if chunk:flush()
    return parts


def fingerprint_dict(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def setup(out,protocol):
    out=Path(out)
    if (out/'protocol.json').exists():
        require(read_json(out/'protocol.json')==protocol,'Changed protocol/input/code; use NEW -Output')
    elif out.exists() and any(out.iterdir()):raise FileExistsError('Nonempty unrelated output: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    if not (out/'protocol.json').exists():dump(out/'protocol.json',protocol)


def completed(folder,name='completed.json'):
    p=Path(folder)/name
    if not p.exists():return False
    end=read_json(p);verify(folder,end['hashes']);return True


def finish(folder,extra=None,name='completed.json'):
    folder=Path(folder)
    files=[p for p in folder.rglob('*') if p.is_file() and p!=folder/name and not p.name.endswith('.pending')]
    dump(folder/name,dict(status='complete',**(extra or {}),hashes={p.relative_to(folder).as_posix():sha(p) for p in files}))


def find_baseline(path=None):
    if path:return Path(path).resolve()
    candidates=sorted((PROJECT/'output_6306_projection_supervision_v1').glob('session_*'))
    candidates=[p for p in candidates if (p/'completed.json').exists() and
                read_json(p/'completed.json').get('status')=='projection_supervision_experiment_complete']
    require(bool(candidates),'No completed projection-supervision session; pass -Baseline')
    return candidates[-1]


def verify_baseline(root):
    end=read_json(root/'completed.json');require(end['status']=='projection_supervision_experiment_complete','Incomplete source')
    verify(root,end['hashes']);protocol=read_json(root/'protocol.json')
    verify(PROJECT/'risk_6306_projection_supervision',protocol['implementation'])
    require(protocol['history_days']==10 and protocol['future_time_bins']>=2,'Unexpected task')
    fingerprints={str(root/'completed.json'):sha(root/'completed.json')}
    for n,h in end['hashes'].items():fingerprints[str(root/n)]=h
    for folder in sorted((root/'models').iterdir()):
        if not folder.is_dir():continue
        c=read_json(folder/'completed.json');verify(folder,c['hashes'])
        require(c['epochs']==protocol['settings']['epochs'],'Unexpected model epoch')
        log=pd.read_csv(folder/'loss_log.csv')
        np.testing.assert_array_equal(log.epoch,np.arange(1,c['epochs']+1))
        require(np.isfinite(log.to_numpy()).all(),'Nonfinite source loss log')
        fingerprints.update({str(folder/n):h for n,h in c['hashes'].items()})
    return protocol,fingerprints


def prepare_context(root,protocol):
    # Resolve old absolute Windows paths through their known project-relative suffix.
    oldname=Path(protocol['source_run'].replace('\\','/')).name
    ctx=load_source(PROJECT,PROJECT/'output_6306_rotated_v1'/oldname)
    for oldpath,h in protocol['source_hashes'].items():
        relative=oldpath.replace('\\','/').split('/chazhi_6306_new/')[-1]
        # Prefer current known fingerprints by suffix, so moving the project is allowed.
        matches=[p for p,v in ctx['fingerprints'].items() if p.replace('\\','/').endswith(relative) and v==h]
        if not matches:
            require(any(v==h for v in ctx['fingerprints'].values()),'Source identity no longer matches baseline: '+oldpath)
    return ctx


def load_checkpoint(folder,stage,train,ev,device):
    cfg=read_json(folder/'run_config.json');end=read_json(folder/'completed.json');verify(folder,end['hashes'])
    np.testing.assert_array_equal(cfg['train_ids'],train);np.testing.assert_array_equal(cfg['eval_ids'],ev)
    require(cfg['preprocessing']==stage['audit'],'Rebuilt preprocessing differs from trained model')
    stats=fit_loss_stats(stage,train)
    require(cfg['stats']==stats,'Train-only loss statistics differ')
    model=ProjectionNet(stage['area'],stage['z_bins'],stage['bins'],stats['mean_daily_count'],cfg['settings']['hidden'])
    blob=torch.load(folder/'last_model.pth',map_location='cpu',weights_only=True)
    require(blob['config']==cfg,'Checkpoint configuration mismatch')
    model.load_state_dict(blob['model'],strict=True);model.to(device);model.eval()
    with np.load(folder/'predictions.npz',allow_pickle=False) as z:pred={k:z[k].copy() for k in z.files}
    validate_prediction(pred,stage,ev)
    return model,cfg,pred


def predict(model,stage,ids,device,batch=4):
    result={};model.eval()
    with torch.no_grad():
        for start in range(0,len(ids),batch):
            x={k:torch.from_numpy(v).to(device) for k,v in history_batch(stage['views'],ids[start:start+batch]).items()}
            for k,v in model(x).items():result.setdefault(k,[]).append(v.detach().cpu().numpy())
    result={k:np.concatenate(v) for k,v in result.items()};result['ids']=np.asarray(ids)
    validate_prediction(result,stage,ids);return result


def checkpoint_losses(pred,stage,ids,stats):
    # Fixed checkpoint over the whole split, distinct from online minibatch epoch logs.
    masks={k:torch.as_tensor(v) for k,v in stage['masks'].items()}
    y={k:torch.as_tensor(v[ids],dtype=torch.float64) for k,v in stage['labels'].items()}
    p={k:torch.as_tensor(v,dtype=torch.float64) for k,v in pred.items() if k!='ids'}
    _,parts=objective(p,y,masks,stats,0.,0.)
    return {k:float(v) for k,v in parts.items()}
