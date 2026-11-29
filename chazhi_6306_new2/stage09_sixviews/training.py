import signal, time
import numpy as np
import torch
from .utils import *
from .network import high_score_per_sample
from .runtime import build_model,optimizer_for,EagerStep,GraphStep,autocast

class StopRequested:
    def __init__(self):self.requested=False;self.previous=None
    def __enter__(self):
        self.previous=signal.getsignal(signal.SIGINT)
        def handler(*args):
            if self.requested:raise KeyboardInterrupt
            self.requested=True
            print('\n将在当前完整参数更新结束后保存断点；请等待退出。',flush=True)
        signal.signal(signal.SIGINT,handler);return self
    def __exit__(self,*args):signal.signal(signal.SIGINT,self.previous)

@torch.no_grad()
def validate(model,cache,execution):
    cache.phase='validation'
    model.eval();total=torch.zeros((),device=cache.device);n=0
    ids=cache.ctx.indices['validation'];batch=execution['microbatch']
    for i in range(0,len(ids),batch):
        take=ids[i:i+batch];b,y,mask=cache.batch(take,pad_to=batch)
        with autocast(cache.device,execution['precision']):views,_=model(b)
        score=high_score_per_sample(views,cache.prior,y)
        total+=(score*mask).sum();n+=len(take)
    result=float(total/n)
    if not np.isfinite(result):raise RuntimeError('验证分数出现NaN/Inf；保留上一安全断点，不能静默改变精度续训')
    return result

def train_one(ctx,cache,execution,variant,seed,stop):
    job=ctx.out/'models'/f'{variant}_seed{seed}';job.mkdir(parents=True,exist_ok=True)
    exid=identity(execution);done=job/'completed.json'
    if done.exists():
        d=read_json(done)
        if d['identity']!=ctx.identity or d['execution_identity']!=exid or sha(checkpoint_path(job/'best.pt'))!=d['best_sha256']:raise ValueError('已完成权重身份/哈希不一致')
        print(f'跳过已完成 {variant} seed{seed}',flush=True);return
    expected={'identity':ctx.identity,'execution_identity':exid,'variant':variant,'seed':seed}
    for name in ('best.pt','last.pt'):recover_legacy_checkpoint(job/name,expected)
    device=cache.device;cache.phase=f'setup {variant} seed{seed}'
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    model=build_model(ctx,variant,seed,device)
    opt=optimizer_for(model,ctx.cfg,execution['cuda_graph'])
    scaler=torch.cuda.amp.GradScaler(enabled=execution['precision']=='fp16')
    epoch=1;offset=0;history=[];best=float('inf');bad=0;loss_sum=0.;count=0
    last=job/'last.pt'
    if checkpoint_exists(last):
        s=load_pt(last,device)
        if s['identity']!=ctx.identity or s['execution_identity']!=exid:raise ValueError('断点实验配置不一致')
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);scaler.load_state_dict(s['scaler'])
        epoch=s['next_epoch'];offset=s['next_offset'];history=s['history'];best=s['best'];bad=s['bad']
        loss_sum=s['train_loss_sum'];count=s['train_count']
        print(f'续训 {variant} seed{seed}: epoch={epoch}, offset={offset}',flush=True)
    timer=time.perf_counter();model.train()
    runner=GraphStep(model,opt,cache,execution,np.resize(ctx.indices['train'],ctx.cfg['effective_batch'])) if execution['cuda_graph'] else EagerStep(model,opt,cache,execution,scaler)
    setup_seconds=time.perf_counter()-timer
    def save(next_epoch,next_offset,total,num):
        save_pt(last,{'identity':ctx.identity,'execution_identity':exid,'model':model.state_dict(),
          'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'next_epoch':next_epoch,'next_offset':next_offset,
          'history':history,'best':best,'bad':bad,'train_loss_sum':float(total),'train_count':num,
          'variant':variant,'seed':seed})
    checkpoint_tick=time.perf_counter()
    while epoch<=ctx.cfg['epochs'] and not (epoch>ctx.cfg['min_epochs'] and bad>=ctx.cfg['patience']):
        cache.phase=f'train {variant} seed{seed} epoch{epoch}'
        model.train();order=np.random.default_rng(seed*100000+epoch).permutation(ctx.indices['train'])
        total=torch.tensor(loss_sum,device=device);num=count;sync(device);tick=time.perf_counter();processed=0
        while offset<len(order):
            ids=order[offset:offset+ctx.cfg['effective_batch']]
            loss=runner.step(ids);total+=loss*len(ids);num+=len(ids);processed+=len(ids);offset+=len(ids)
            if stop.requested or time.perf_counter()-checkpoint_tick>=ctx.cfg['checkpoint_seconds']:
                if not bool(torch.isfinite(total)):raise RuntimeError('训练出现非有限损失；上一断点仍保留')
                save(epoch,offset,total,num);checkpoint_tick=time.perf_counter()
                print(f'{variant}/{seed} epoch {epoch} batch {offset}/{len(order)} 已保存',flush=True)
                if stop.requested:raise KeyboardInterrupt
        sync(device);train_sec=time.perf_counter()-tick
        if not bool(torch.isfinite(total)):raise RuntimeError('训练出现非有限损失')
        tick=time.perf_counter();score=validate(model,cache,execution);sync(device);val_sec=time.perf_counter()-tick
        improved=score<best-ctx.cfg['min_delta']
        if improved:
            best=score;bad=0
            save_pt(job/'best.pt',{'identity':ctx.identity,'execution_identity':exid,'model':model.state_dict(),
                'epoch':epoch,'validation_score':score,'variant':variant,'seed':seed})
        else:bad+=1
        row={'epoch':epoch,'train_loss':float(total/num),'validation_high_composite_nll':score,
          'best':best,'train_seconds_this_segment':train_sec,'train_samples_this_segment':processed,
          'validation_seconds':val_sec,'samples_per_second':processed/max(train_sec,1e-9),
          'cuda_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else 0,
          'improved':improved}
        history.append(row)
        write_json(job/'history.json',history)
        print(f'{variant}/{seed} epoch {epoch}/{ctx.cfg["epochs"]}: val={score:.6f}, train={train_sec:.2f}s val={val_sec:.2f}s {row["samples_per_second"]:.1f}样本/s',flush=True)
        epoch+=1;offset=0;loss_sum=0.;count=0;save(epoch,offset,0.,0)
        if stop.requested:raise KeyboardInterrupt
    write_json(done,{'identity':ctx.identity,'execution_identity':exid,'variant':variant,'seed':seed,
      'best_score':best,'best_sha256':sha(checkpoint_path(job/'best.pt')),'epochs':len(history),'graph_setup_seconds':setup_seconds,
      'parameters':sum(p.numel() for p in model.parameters()),'smoke':ctx.smoke,
      'stopped_by':'epoch_budget' if epoch>ctx.cfg['epochs'] else 'validation_patience',
      'best_epoch':int(load_pt(job/'best.pt')['epoch']),
      'needs_convergence_review':bool(epoch>ctx.cfg['epochs'] and bad<ctx.cfg['patience'])})
    del runner,model,opt
    if device.type=='cuda':torch.cuda.empty_cache()

@torch.no_grad()
def predict(ctx,cache,execution,variant,seed,split):
    cache.phase=f'predict {variant} seed{seed} {split}'
    dest=ctx.out/'predictions'/f'{variant}_seed{seed}'/split;dest.mkdir(parents=True,exist_ok=True)
    weight=checkpoint_path(ctx.out/'models'/f'{variant}_seed{seed}'/'best.pt')
    key={'identity':ctx.identity,'weight':sha(weight),'execution_identity':identity(execution),'split':split}
    marker=dest/'complete.json';path=dest/'views.npz'
    if marker.exists() and path.exists() and read_json(marker).get('key')==key:
        with np.load(path) as a:return {k:a[k] for k in a.files}
    s=load_pt(weight,cache.device)
    if s['identity']!=ctx.identity:raise ValueError('预测权重身份不一致')
    m=build_model(ctx,variant,seed,cache.device);m.load_state_dict(s['model']);m.eval()
    lists={k:[] for k in (VIEWS[:3] if variant=='P3' else VIEWS)};lists['mu']=[]
    ids=ctx.indices[split];bs=execution['microbatch'];sync(cache.device);tick=time.perf_counter()
    for i in range(0,len(ids),bs):
        take=ids[i:i+bs];b,y,mask=cache.batch(take,pad_to=bs)
        with autocast(cache.device,execution['precision']):views,mu=m(b)
        for k,a in views.items():lists[k].append(a[:len(take)].cpu().numpy())
        lists['mu'].append(mu[:len(take)].cpu().numpy())
    sync(cache.device);seconds=time.perf_counter()-tick
    result={k:np.concatenate(v) for k,v in lists.items()}
    if any(not np.isfinite(a).all() or (a<0).any() for a in result.values()):raise ValueError('预测值非法')
    temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,**result);replace_retry(temp,path)
    write_json(marker,{'key':key,'inference_seconds':seconds,'ms_per_day':seconds*1000/len(ids)})
    return result
