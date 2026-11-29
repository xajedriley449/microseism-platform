import gc,time
import numpy as np
import torch
from .utils import *
from .metrics import ap
from .network import loss_components
from .runtime import build_model,optimizer_for,EagerStep,GraphStep,autocast

@torch.no_grad()
def validate(model,cache,execution):
    cache.phase='validation';model.eval();values=[];components=[];ids=cache.ctx.indices['validation'];bs=execution['microbatch']
    for start in range(0,len(ids),bs):
        take=ids[start:start+bs];b,y,_=cache.batch(take,pad_to=bs)
        with autocast(cache.device,execution['precision']):views,mu=model(b)
        parts=loss_components(views,mu,y)
        objective=parts['day']+cache.ctx.cfg['space_weight']*parts['space']+cache.ctx.cfg['time_weight']*parts['time']
        components.append(objective[:len(take),3].cpu().numpy())
        values.append(mu[:len(take),3].cpu().numpy())
    mu=np.concatenate(values).astype(np.float64);y=cache.ctx.counts[ids,3]>0;p=-np.expm1(-mu)
    score=float(np.concatenate(components).mean());brier=float(np.mean((p-y)**2));average_precision=ap(y,p)
    if not np.isfinite(mu).all() or not np.isfinite(score):raise RuntimeError('验证出现非有限输出')
    if average_precision is None:raise ValueError('验证期没有高能事件，无法运行预设协议')
    return score,brier,average_precision

def selection_better(score,best):
    return best is None or score[0]<best[0]-1e-12 or (abs(score[0]-best[0])<=1e-12 and score[1]<best[1]-1e-12)

def train_one(ctx,cache,execution,variant,seed,stop):
    job=ctx.out/'models'/f'{variant}_seed{seed}';job.mkdir(parents=True,exist_ok=True)
    exid=identity(execution);done=job/'completed.json'
    expected={'identity':ctx.identity,'execution_identity':exid,'variant':variant,'seed':seed}
    if done.exists():
        d=read_json(done)
        if any(d[k]!=v for k,v in expected.items()) or sha(checkpoint_path(job/'best.pt'))!=d['best_sha256']:raise ValueError('已完成模型身份/校验不一致')
        print(f'跳过已完成 {variant}/{seed}',flush=True);return
    device=cache.device;cache.phase=f'setup {variant}/{seed}'
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    model=build_model(ctx,variant,seed,device);opt=optimizer_for(model,ctx.cfg,execution['cuda_graph'])
    scaler=torch.cuda.amp.GradScaler(enabled=execution['precision']=='fp16')
    epoch=1;offset=0;history=[];best=None;bad=0;loss_sum=0.;count=0;last=job/'last.pt'
    if checkpoint_exists(last):
        s=load_checkpoint(last,device)
        if any(s[k]!=v for k,v in expected.items()):raise ValueError('断点身份不一致')
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);scaler.load_state_dict(s['scaler'])
        epoch=s['next_epoch'];offset=s['next_offset'];history=s['history'];best=s['best'];bad=s['bad'];loss_sum=s['train_loss_sum'];count=s['train_count']
        print(f'续训 {variant}/{seed}: epoch={epoch}, offset={offset}',flush=True)
    cache.set_epoch(seed,epoch);model.train();tick=time.perf_counter()
    runner=GraphStep(model,opt,cache,execution,np.resize(ctx.indices['train'],ctx.cfg['effective_batch'])) if execution['cuda_graph'] else EagerStep(model,opt,cache,execution,scaler)
    setup_seconds=time.perf_counter()-tick
    def save(next_epoch,next_offset,total,num):
        save_checkpoint(last,{**expected,'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),
          'next_epoch':next_epoch,'next_offset':next_offset,'history':history,'best':best,'bad':bad,'train_loss_sum':float(total),'train_count':num})
    checkpoint_tick=time.perf_counter()
    while epoch<=ctx.cfg['epochs'] and not (epoch>ctx.cfg['min_epochs'] and bad>=ctx.cfg['patience']):
        cache.phase=f'train {variant}/{seed} epoch{epoch}';cache.set_epoch(seed,epoch);model.train()
        order=np.random.default_rng(seed*100000+epoch).permutation(ctx.indices['train'])
        total=torch.tensor(loss_sum,device=device);num=count;sync(device);tick=time.perf_counter();processed=0
        while offset<len(order):
            ids=order[offset:offset+ctx.cfg['effective_batch']];loss=runner.step(ids)
            total+=loss*len(ids);num+=len(ids);processed+=len(ids);offset+=len(ids)
            if stop.requested or time.perf_counter()-checkpoint_tick>=ctx.cfg['checkpoint_seconds']:
                if not bool(torch.isfinite(total)):raise RuntimeError('非有限训练损失，上一断点保留')
                save(epoch,offset,total,num);checkpoint_tick=time.perf_counter()
                print(f'{variant}/{seed} epoch{epoch} {offset}/{len(order)} 已保存',flush=True)
                if stop.requested:raise KeyboardInterrupt
        sync(device);train_seconds=time.perf_counter()-tick
        if not bool(torch.isfinite(total)):raise RuntimeError('非有限训练损失')
        tick=time.perf_counter();score=validate(model,cache,execution);sync(device);val_seconds=time.perf_counter()-tick
        improved=selection_better(score,best)
        if improved:
            best=score;bad=0
            save_checkpoint(job/'best.pt',{**expected,'model':model.state_dict(),'epoch':epoch,'validation_score':list(score)})
        else:bad+=1
        row={'epoch':epoch,'train_loss':float(total/num),'validation_objective':score[0],'validation_high_day_AP':score[2],'validation_high_day_Brier':score[1],
          'train_seconds_this_segment':train_seconds,'train_samples_this_segment':processed,'validation_seconds':val_seconds,
          'samples_per_second':processed/max(train_seconds,1e-9),'improved':improved,
          'cuda_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else 0}
        history.append(row);write_json(job/'history.json',history)
        print(f'{variant}/{seed} epoch {epoch}/{ctx.cfg["epochs"]}: 验证目标={score[0]:.5f} 日AP={score[2]:.5f} Brier={score[1]:.5f}, {row["samples_per_second"]:.1f}样本/s',flush=True)
        epoch+=1;offset=0;loss_sum=0.;count=0
        if improved or (epoch-1)%ctx.cfg['checkpoint_epochs']==0 or stop.requested:save(epoch,0,0.,0);checkpoint_tick=time.perf_counter()
        if stop.requested:raise KeyboardInterrupt
    save(epoch,0,0.,0)
    write_json(done,{**expected,'best_score':list(best),'best_sha256':sha(checkpoint_path(job/'best.pt')),'epochs':len(history),
      'graph_setup_seconds_this_invocation':setup_seconds,'parameters_total':sum(p.numel() for p in model.parameters()),
      'parameters_activity_modules':sum(p.numel() for module in (model.condition,model.activity_rate) for p in module.parameters()),
      'best_epoch':int(load_checkpoint(job/'best.pt')['epoch']),'smoke':ctx.smoke,
      'stopped_by':'epoch_budget' if epoch>ctx.cfg['epochs'] else 'validation_patience',
      'needs_convergence_review':bool(epoch>ctx.cfg['epochs'] and bad<ctx.cfg['patience'])})
    del runner,model,opt;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()

@torch.no_grad()
def predict(ctx,cache,execution,variant,seed,split,ablation=None):
    cache.phase=f'predict {variant}/{seed} {split}';cache.set_epoch(0,0)
    if ablation not in (None,'activity_values_zero'):raise ValueError('未知推理消融')
    kind=split if ablation is None else split+'__'+ablation
    dest=ctx.out/'predictions'/f'{variant}_seed{seed}'/kind;dest.mkdir(parents=True,exist_ok=True)
    weight=checkpoint_path(ctx.out/'models'/f'{variant}_seed{seed}'/'best.pt')
    key={'identity':ctx.identity,'weight':sha(weight),'execution_identity':identity(execution),'split':split,'ablation':ablation}
    marker=dest/'complete.json';path=dest/'views.npz'
    if marker.exists() and path.exists() and read_json(marker).get('key')==key and read_json(marker).get('prediction_sha256')==sha(path):
        with np.load(path,allow_pickle=False) as a:return {k:a[k] for k in a.files}
    s=load_checkpoint(weight,cache.device)
    if s['identity']!=ctx.identity:raise ValueError('预测权重身份不一致')
    m=build_model(ctx,variant,seed,cache.device);m.load_state_dict(s['model']);m.eval()
    lists={k:[] for k in (*VIEWS,'mu')};ids=ctx.indices[split];bs=execution['microbatch'];sync(cache.device);tick=time.perf_counter()
    for start in range(0,len(ids),bs):
        take=ids[start:start+bs];b,_,_=cache.batch(take,pad_to=bs)
        if ablation=='activity_values_zero':
            b['activity']=b['activity'].clone();b['activity'][:,:,:5]=0
        with autocast(cache.device,execution['precision']):views,mu=m(b)
        for k,a in {**views,'mu':mu}.items():lists[k].append(a[:len(take)].cpu().numpy())
    sync(cache.device);seconds=time.perf_counter()-tick;result={k:np.concatenate(v) for k,v in lists.items()}
    if any(not np.isfinite(a).all() or (a<0).any() for a in result.values()):raise ValueError('预测值非法')
    save_npz(path,**result);write_json(marker,{'key':key,'prediction_sha256':sha(path),'inference_seconds':seconds,'ms_per_day':seconds*1000/len(ids)})
    del m
    return result
