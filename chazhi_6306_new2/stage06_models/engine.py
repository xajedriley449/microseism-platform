from pathlib import Path
import json,time,os,math
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader,Subset
from common import atomic_json,load_json,save_checkpoint,read_checkpoint,sha
from data import DailyDataset,collate
from model import ForecastModel,forecast_loss
from metrics import evaluate_predictions

def move(batch,device):return {k:(v.to(device) if torch.is_tensor(v) else v) for k,v in batch.items()}
def loader(dataset,batch_size,indices=None):
    return DataLoader(dataset if indices is None else Subset(dataset,indices),batch_size=batch_size,shuffle=False,num_workers=0,collate_fn=collate)
def make_model(cat,cfg,scaler,kind,seed,device):
    return ForecastModel(kind,cat.shape,cfg['hidden_channels'],scaler['mean_daily_counts'],seed,cfg['auxiliary']).to(device)
def rng_state():
    return {'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
def set_rng(state):
    torch.set_rng_state(state['cpu_rng'].cpu())
    if torch.cuda.is_available() and state.get('cuda_rng'):torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])

@torch.no_grad()
def validation_loss(model,dataset,cfg,scaler,device):
    model.eval();total=0.;n=0
    for b in loader(dataset,cfg['batch_size']):
        b=move(b,device);pred=model(b);loss=forecast_loss(pred,b['target'],scaler['mean_daily_counts'],cfg)
        total+=float(loss)*len(b['dates']);n+=len(b['dates'])
    return total/max(n,1)

def train_one(cat,splits,scaler,cfg,run,kind,seed,identity,device,max_steps=None):
    job=Path(run)/f'{kind}_seed{seed}';job.mkdir(parents=True,exist_ok=True)
    if (job/'completed.json').exists():
        done=load_json(job/'completed.json')
        if done['identity']!=identity or sha(job/'best.pt')!=done['best_sha256']:raise ValueError('已完成模型身份或文件变化，拒绝跳过核验')
        print(f'复用已完成 {kind} seed{seed}',flush=True);return done
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    model=make_model(cat,cfg,scaler,kind,seed,device);optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    train=DailyDataset(cat,splits['train'],scaler);val=DailyDataset(cat,splits['validation'],scaler)
    state={'epoch':0,'next_batch':0,'best_validation':None,'best_epoch':None,'bad_epochs':0,'running_loss':0.,'running_n':0,'updates':0,'history':[],'training_seconds':0.}
    if (job/'last.pt').exists():
        saved=read_checkpoint(job/'last.pt',device)
        if saved['identity']!=identity or saved['kind']!=kind or saved['seed']!=seed:raise ValueError('断点身份不符')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);state=saved['state'];set_rng(saved)
        print(f'恢复 {kind} seed{seed} epoch={state["epoch"]+1} batch={state["next_batch"]}',flush=True)
    def checkpoint():
        save_checkpoint(job/'last.pt',{'identity':identity,'kind':kind,'seed':seed,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'state':state,**rng_state()})
    steps_this_call=0
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    while state['epoch']<cfg['epochs'] and state['bad_epochs']<cfg['patience']:
        ep=state['epoch'];model.train();order=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+1009*ep)).tolist()
        first_batch=state['next_batch'];remaining=order[first_batch*cfg['batch_size']:]
        tick=time.perf_counter()
        for offset,b in enumerate(loader(train,cfg['batch_size'],remaining)):
            batch_index=first_batch+offset;b=move(b,device);optimizer.zero_grad(set_to_none=True)
            lam=model(b);loss=forecast_loss(lam,b['target'],scaler['mean_daily_counts'],cfg)
            if not torch.isfinite(loss):raise FloatingPointError(f'{kind} seed{seed} epoch{ep+1} loss非有限')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip']);optimizer.step()
            n=len(b['dates']);state['running_loss']+=float(loss.detach())*n;state['running_n']+=n;state['next_batch']=batch_index+1;state['updates']+=1;steps_this_call+=1
            if state['updates']%cfg['checkpoint_every_batches']==0:
                state['training_seconds']+=time.perf_counter()-tick;tick=time.perf_counter()
                checkpoint();print(f'{kind}/{seed} epoch {ep+1}/{cfg["epochs"]} batch {state["next_batch"]}/{math.ceil(len(train)/cfg["batch_size"])}',flush=True)
            if max_steps and steps_this_call>=max_steps:
                state['training_seconds']+=time.perf_counter()-tick;checkpoint();return {'interrupted_for_test':True}
        state['training_seconds']+=time.perf_counter()-tick
        v=validation_loss(model,val,cfg,scaler,device)
        if not math.isfinite(v):raise FloatingPointError('验证损失非有限')
        improved=state['best_validation'] is None or v<state['best_validation']-1e-7
        if improved:
            state['best_validation']=v;state['best_epoch']=ep+1;state['bad_epochs']=0
            save_checkpoint(job/'best.pt',{'identity':identity,'kind':kind,'seed':seed,'model':model.state_dict(),'epoch':ep+1,'validation_loss':v})
        else:state['bad_epochs']+=1
        state['history'].append({'epoch':ep+1,'train_loss':state['running_loss']/max(state['running_n'],1),'validation_loss':v,'best':improved})
        pd.DataFrame(state['history']).to_csv(job/'training_history.csv',index=False,encoding='utf-8-sig')
        state.update(epoch=ep+1,next_batch=0,running_loss=0.,running_n=0);checkpoint()
        print(f'{kind} seed{seed} epoch {ep+1}: val={v:.5f}, best epoch={state["best_epoch"]}',flush=True)
    done={'identity':identity,'model':kind,'seed':seed,'best_epoch':state['best_epoch'],'best_validation_loss':state['best_validation'],
      'epochs_completed':state['epoch'],'optimizer_updates':state['updates'],'parameters':sum(p.numel() for p in model.parameters()),
      'training_seconds_excluding_validation':state['training_seconds'],'peak_cuda_allocated_mb':torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
      'best_sha256':sha(job/'best.pt'),'device':str(device),'auxiliary':cfg['auxiliary']}
    atomic_json(job/'completed.json',done);return done

@torch.no_grad()
def predict_model(cat,days,scaler,cfg,run,kind,seed,identity,device,split='test'):
    job=Path(run)/f'{kind}_seed{seed}';done=load_json(job/'completed.json')
    if done['identity']!=identity or sha(job/'best.pt')!=done['best_sha256']:raise ValueError('预测模型与当前任务身份不符')
    out=job/split;out.mkdir(exist_ok=True)
    if (out/'evaluation_complete.json').exists():
        x=load_json(out/'evaluation_complete.json')
        if x['identity']!=identity:raise ValueError('已有评价身份不符')
        return load_json(out/'metrics.json')
    checkpoint=read_checkpoint(job/'best.pt',device);model=make_model(cat,cfg,scaler,kind,seed,device);model.load_state_dict(checkpoint['model']);model.eval()
    dataset=DailyDataset(cat,days,scaler);pfile=out/'predictions.npy';p=np.lib.format.open_memmap(pfile,mode='w+',dtype=np.float32,shape=(len(days),4,cat.V));offset=0
    if device.type=='cuda':torch.cuda.synchronize(device)
    start=time.perf_counter()
    for b in loader(dataset,cfg['batch_size']):
        b=move(b,device);lam=model(b).flatten(2).cpu().numpy();p[offset:offset+len(lam)]=lam;offset+=len(lam)
    if device.type=='cuda':torch.cuda.synchronize(device)
    elapsed=time.perf_counter()-start;p.flush();del p
    meta={'model':kind,'seed':seed,'split':split,'parameters':done['parameters'],'inference_ms_per_day':elapsed*1000/len(days)}
    rows=evaluate_predictions(cat,days,pfile,out,cfg,meta)
    if not cfg['keep_dense_predictions']:pfile.unlink()
    atomic_json(out/'evaluation_complete.json',{'identity':identity,**meta,'days':len(days)})
    return rows

def evaluate_baselines(cat,splits,scaler,cfg,run,identity):
    counts=np.zeros((4,*cat.shape),np.float64)
    for day in splits['train']:counts+=cat.target(day)
    prior=(counts+1/cat.V)/len(splits['train'])
    np.savez_compressed(Path(run)/'audit/training_climatology.npz',rate=prior.astype(np.float32))
    days=splits['test']
    for kind in ['static_history','recent7_history']:
        out=Path(run)/'baselines'/kind;out.mkdir(parents=True,exist_ok=True)
        if (out/'evaluation_complete.json').exists():
            if load_json(out/'evaluation_complete.json')['identity']!=identity:raise ValueError('基线身份不符')
            continue
        pfile=out/'predictions.npy';p=np.lib.format.open_memmap(pfile,mode='w+',dtype=np.float32,shape=(len(days),4,cat.V))
        for i,day in enumerate(days):
            lam=prior
            if kind=='recent7_history':
                lam=prior.copy()
                for k in range(1,cfg['history_days']+1):lam+=cat.target(day-pd.Timedelta(days=k))
                lam/=cfg['history_days']+1
            p[i]=lam.reshape(4,-1)
        p.flush();del p
        evaluate_predictions(cat,days,pfile,out,cfg,{'model':kind,'seed':-1,'split':'test','parameters':0,'inference_ms_per_day':None})
        if not cfg['keep_dense_predictions']:pfile.unlink()
        atomic_json(out/'evaluation_complete.json',{'identity':identity,'model':kind})
