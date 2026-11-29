"""原网络和训练损失不变，同一次训练保存总体/高能两种验证选择。"""
from pathlib import Path
import math,time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from common import atomic_json,load_json,read_checkpoint,save_checkpoint,sha
from data import DailyDataset
from model import forecast_loss
from engine import make_model,loader,move,rng_state,set_rng
from metrics import safe_ap

SELECTORS={'overall':'overall_loss','high':'joint_nll_band3'}
FLOOR=1e-30

def forward_with_rate(model,batch):
    # 只读取原日总量头；不改变网络结构、参数、训练前向或模型权重格式。
    captured=[]
    hook=model.rate_head.register_forward_hook(lambda module,args,output:captured.append(output))
    try:lam=model(batch)
    finally:hook.remove()
    if len(captured)!=1:raise RuntimeError('日总量头调用次数异常')
    mu=F.softplus(captured[0])+1e-6
    return lam,mu

def nll_parts(lam,mu,y):
    """按批次和能级返回：joint=daily+spatial；省略与预测无关的计数阶乘项。"""
    a=lam.double().flatten(2);m=mu.double();target=y.double().flatten(2);count=target.sum(-1)
    if not torch.isfinite(a).all() or not torch.isfinite(m).all() or (a<0).any() or (m<=0).any():raise ValueError('预测含非法数值')
    # 原网络在21840个体素上用float32 softmax；实测CPU累加相对误差约1e-5。
    # 此处只核对守恒，不从体素反推mu，也不修改原训练前向。
    if not torch.allclose(a.sum(-1),m,rtol=2e-4,atol=1e-10):raise ValueError('体素总量与独立保存的日总量不一致')
    log_mu=torch.log(m.clamp_min(FLOOR));log_lam=torch.log(a.clamp_min(FLOOR))
    daily=m-count*log_mu;spatial=-(target*(log_lam-log_mu[...,None])).sum(-1)
    return daily+spatial,daily,spatial,count

@torch.no_grad()
def validate(model,dataset,cfg,scaler,device):
    model.eval();n=0;total=0.;joint=np.zeros(4);daily=np.zeros(4);space=np.zeros(4);events=np.zeros(4);rates=[];truth=[]
    for batch in loader(dataset,cfg['batch_size']):
        b=move(batch,device);lam,mu=forward_with_rate(model,b);size=len(b['dates'])
        loss=forecast_loss(lam,b['target'],scaler['mean_daily_counts'],cfg)
        parts=nll_parts(lam,mu,b['target'])
        for target,value in zip([joint,daily,space,events],parts):target+=value.sum(0).cpu().numpy()
        rates.append(mu.double().cpu().numpy());truth.append(parts[-1].cpu().numpy());total+=float(loss)*size;n+=size
    if not n or events[3]==0:raise ValueError('验证集必须包含高能事件，不能在全无高能标签上选择高能空间模型')
    rates=np.concatenate(rates);truth=np.concatenate(truth);result={'overall_loss':total/n}
    for c in range(4):
        result.update({f'joint_nll_band{c}':float(joint[c]/n),f'daily_nll_band{c}':float(daily[c]/n),
          f'spatial_nll_sum_per_day_band{c}':float(space[c]/n),f'spatial_nll_per_event_band{c}':float(space[c]/events[c]) if events[c] else None,
          f'events_band{c}':int(events[c]),f'day_AP_band{c}':safe_ap(truth[:,c],rates[:,c]),
          f'day_Brier_band{c}':float(np.mean((-np.expm1(-rates[:,c])-(truth[:,c]>0))**2)),f'expected_count_band{c}':float(rates[:,c].sum())})
    if any(not math.isfinite(v) for v in result.values() if v is not None):raise FloatingPointError('验证指标非有限')
    return result

def initial_state():
    return {'epoch':0,'next_batch':0,'updates':0,'running_loss':0.,'running_n':0,'history':[],
      'best':{k:None for k in SELECTORS},'best_epoch':{k:None for k in SELECTORS},'bad':{k:0 for k in SELECTORS},'training_seconds':0.,'validation_seconds':0.}

def update_selection(state,values,epoch,delta):
    improved=[]
    for name,metric in SELECTORS.items():
        v=values[metric]
        if not math.isfinite(v):raise FloatingPointError(metric)
        if state['best'][name] is None or v<state['best'][name]-delta:
            state['best'][name]=v;state['best_epoch'][name]=epoch;state['bad'][name]=0;improved.append(name)
        else:state['bad'][name]+=1
    return improved

def stop_training(state,cfg):
    return state['epoch']>=cfg['epochs'] or (state['epoch']>=cfg['min_epochs'] and all(v>=cfg['patience'] for v in state['bad'].values()))

def check_completed(job,identity,kind,seed):
    done=load_json(job/'completed.json')
    if (done['identity'],done['model'],done['seed'])!=(identity,kind,seed):raise ValueError('已完成模型身份不符')
    for k,v in done['best_sha256'].items():
        if sha(job/f'best_{k}.pt')!=v:raise ValueError('最优权重文件变化，拒绝静默复用')
    return done

def train_one08(cat,splits,scaler,cfg,run,kind,seed,identity,device,max_steps=None):
    job=Path(run)/'models'/f'{kind}_seed{seed}';job.mkdir(parents=True,exist_ok=True)
    if (job/'completed.json').exists():
        result=check_completed(job,identity,kind,seed);print(f'复用已完成 {kind}/{seed}',flush=True);return result
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    model=make_model(cat,cfg,scaler,kind,seed,device);opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    state=initial_state()
    if (job/'last.pt').exists():
        saved=read_checkpoint(job/'last.pt',device)
        if (saved['identity'],saved['kind'],saved['seed'])!=(identity,kind,seed):raise ValueError('断点身份不符')
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);state=saved['state'];set_rng(saved)
        print(f'恢复 {kind}/{seed} epoch={state["epoch"]+1} batch={state["next_batch"]}',flush=True)
    train=DailyDataset(cat,splits['train'],scaler);val=DailyDataset(cat,splits['validation'],scaler)
    def checkpoint():save_checkpoint(job/'last.pt',{'identity':identity,'kind':kind,'seed':seed,'model':model.state_dict(),'optimizer':opt.state_dict(),'state':state,**rng_state()})
    steps=0
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    while not stop_training(state,cfg):
        ep=state['epoch'];model.train();order=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+1009*ep)).tolist();first=state['next_batch'];tick=time.perf_counter()
        for offset,batch in enumerate(loader(train,cfg['batch_size'],order[first*cfg['batch_size']:])):
            b=move(batch,device);opt.zero_grad(set_to_none=True);loss=forecast_loss(model(b),b['target'],scaler['mean_daily_counts'],cfg)
            if not torch.isfinite(loss):raise FloatingPointError('训练损失非有限')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip']);opt.step()
            size=len(b['dates']);state['running_loss']+=float(loss.detach())*size;state['running_n']+=size;state['next_batch']=first+offset+1;state['updates']+=1;steps+=1
            if state['updates']%cfg['checkpoint_every_batches']==0 or (max_steps and steps>=max_steps):
                state['training_seconds']+=time.perf_counter()-tick;tick=time.perf_counter();checkpoint()
                print(f'{kind}/{seed} epoch {ep+1}/{cfg["epochs"]} batch {state["next_batch"]}/{math.ceil(len(train)/cfg["batch_size"])}',flush=True)
            if max_steps and steps>=max_steps:return {'interrupted_for_test':True}
        state['training_seconds']+=time.perf_counter()-tick;tick=time.perf_counter();values=validate(model,val,cfg,scaler,device);state['validation_seconds']+=time.perf_counter()-tick
        improved=update_selection(state,values,ep+1,cfg['min_delta'])
        for selector in improved:
            save_checkpoint(job/f'best_{selector}.pt',{'identity':identity,'kind':kind,'seed':seed,'model':model.state_dict(),'epoch':ep+1,'selector':selector,'validation':values})
        state['history'].append({'epoch':ep+1,'train_loss':state['running_loss']/max(1,state['running_n']),**values,
          'best_high':'high' in improved,'best_overall':'overall' in improved})
        pd.DataFrame(state['history']).to_csv(job/'training_history.csv',index=False,encoding='utf-8-sig')
        state.update(epoch=ep+1,next_batch=0,running_loss=0.,running_n=0);checkpoint()
        print(f'{kind}/{seed} epoch {ep+1}: overall={values["overall_loss"]:.5f}, high joint={values["joint_nll_band3"]:.5f}, best={state["best_epoch"]}',flush=True)
    done={'identity':identity,'model':kind,'seed':seed,'epochs_completed':state['epoch'],'best_epoch':state['best_epoch'],'best_validation':state['best'],
      'best_sha256':{k:sha(job/f'best_{k}.pt') for k in SELECTORS},'stop_reason':'max_epochs' if state['epoch']>=cfg['epochs'] else 'both_selectors_no_improvement',
      'parameters':sum(p.numel() for p in model.parameters()),'optimizer_updates':state['updates'],'training_seconds':state['training_seconds'],'validation_seconds':state['validation_seconds'],
      'peak_cuda_mb':torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None}
    atomic_json(job/'completed.json',done);return done

def select_architecture(jobs,identity):
    # 只接收训练完成记录；没有测试指标或测试文件入口。
    records=[]
    for job in jobs:
        d=load_json(Path(job)/'completed.json')
        if d['identity']!=identity:raise ValueError('选模记录身份不同')
        records.append(d)
    kinds=sorted({r['model'] for r in records})
    seedsets=[{r['seed'] for r in records if r['model']==k} for k in kinds]
    if not records or len({(r['model'],r['seed']) for r in records})!=len(records) or any(s!=seedsets[0] for s in seedsets):raise ValueError('编码器种子集合不完整或有重复')
    selected={}
    for selector in SELECTORS:
        scores={k:float(np.mean([r['best_validation'][selector] for r in records if r['model']==k])) for k in sorted({r['model'] for r in records})}
        kind=min(scores,key=scores.get);candidates=[r for r in records if r['model']==kind];seed=min(candidates,key=lambda r:r['best_validation'][selector])['seed']
        selected[selector]={'model':kind,'visual_seed':seed,'mean_validation_scores':scores}
    per_kind={k:min([r for r in records if r['model']==k],key=lambda r:r['best_validation']['high'])['seed'] for k in sorted({r['model'] for r in records})}
    return {'identity':identity,'primary':'high','choices':selected,'visual_seed_by_model':per_kind,'test_used_for_selection':False,
      'rule':'同一选择规则下，对各编码器的三个种子最佳验证值取均值；同分按A/B/C次序。展示种子按相应验证值选择。'}
