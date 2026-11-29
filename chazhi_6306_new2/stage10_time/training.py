import time
import numpy as np
import torch
from .utils import *
from .runtime import build_model,optimizer_for,EagerStep,GraphStep,autocast

@torch.no_grad()
def validate(model,cache,execution,variant,stats,ids):
    model.eval();cache.phase='rolling_validation'
    totals=torch.zeros(4,device=cache.device);counts=torch.zeros(4,device=cache.device)
    bs=execution['microbatch']
    for start in range(0,len(ids),bs):
        take=ids[start:start+bs];x,y,mask=cache.batch(take,variant,stats,pad_to=bs)
        with autocast(cache.device,execution['precision']):p=model(x)
        totals+=(-(y*p.clamp_min(1e-12).log()).sum((1,3,4))*mask[:,None]).sum(0)/3
        counts+=(y.sum((1,3,4))*mask[:,None]).sum(0)/3
    if not bool(torch.isfinite(totals).all()):raise RuntimeError('验证出现非有限值')
    return {'nll_sum':totals.cpu().tolist(),'event_count':counts.cpu().tolist()}

def train_job(ctx,cache,execution,variant,seed,fit,validation,epochs,name,stop):
    job=ctx.out/'models'/name;job.mkdir(parents=True,exist_ok=True)
    stats=ctx.stats(fit);exid=identity(execution)
    expected={'identity':ctx.identity,'execution_identity':exid,'variant':variant,'seed':seed,
      'job':name,'fit_ids':np.asarray(fit).tolist(),'validation_ids':np.asarray(validation).tolist(),
      'epochs':int(epochs),'stats':stats}
    jid=identity(expected);done=job/'completed.json';last=job/'last.pt'
    if done.exists():
        d=read_json(done)
        if d['job_identity']!=jid or sha(checkpoint_path(last))!=d['weight_sha256']:raise ValueError('已完成任务身份或权重不符：'+name)
        print('跳过已完成 '+name,flush=True);return read_json(job/'history.json')
    device=cache.device;cache.phase='setup '+name
    model=build_model(ctx,stats,seed,device);opt=optimizer_for(model,ctx.cfg,execution['cuda_graph'])
    scaler=torch.cuda.amp.GradScaler(enabled=execution['precision']=='fp16')
    epoch=1;offset=0;history=[];loss_sum=0.;count=0
    if checkpoint_exists(last):
        state=load_checkpoint(last,device)
        if state['job_identity']!=jid:raise ValueError('断点任务身份不符：'+name)
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        epoch=state['next_epoch'];offset=state['next_offset'];history=state['history'];loss_sum=state['loss_sum'];count=state['count']
        print(f'续训 {name} epoch={epoch}, offset={offset}',flush=True)
    def save():
        if any(not bool(torch.isfinite(v).all()) for v in model.state_dict().values()):raise RuntimeError('非有限权重，保留上一安全断点')
        save_checkpoint(last,{'job_identity':jid,'model':model.state_dict(),'optimizer':opt.state_dict(),
          'scaler':scaler.state_dict(),'next_epoch':epoch,'next_offset':offset,'history':history,
          'loss_sum':float(loss_sum),'count':int(count),'specification':expected})
        write_json(job/'history.json',history)
    tick=time.perf_counter();model.train()
    runner=GraphStep(model,opt,cache,execution,variant,stats,np.resize(fit,ctx.cfg['effective_batch'])) if execution['cuda_graph'] else EagerStep(model,opt,cache,execution,variant,stats,scaler)
    setup=time.perf_counter()-tick;checkpoint_tick=time.perf_counter()
    while epoch<=epochs:
        model.train();cache.phase=f'train {name} epoch{epoch}'
        order=np.random.default_rng(seed*100000+epoch).permutation(fit)
        total=torch.tensor(loss_sum,device=device);num=count;processed=0;sync(device);tick=time.perf_counter()
        while offset<len(order):
            take=order[offset:offset+ctx.cfg['effective_batch']]
            loss=runner.step(take);total+=loss*len(take);num+=len(take);offset+=len(take);processed+=len(take)
            if stop.requested or time.perf_counter()-checkpoint_tick>=ctx.cfg['checkpoint_seconds']:
                if not bool(torch.isfinite(total)):raise RuntimeError('非有限训练损失')
                loss_sum=float(total);count=num;save();checkpoint_tick=time.perf_counter()
                if stop.requested:raise KeyboardInterrupt
        sync(device);seconds=time.perf_counter()-tick
        if not bool(torch.isfinite(total)):raise RuntimeError('非有限训练损失')
        row={'epoch':int(epoch),'train_loss':float(total/num),'train_seconds_segment':seconds,
          'samples_per_second_segment':processed/max(seconds,1e-9),'samples_segment':processed}
        check=epoch%ctx.cfg['validation_interval']==0 or epoch==epochs
        if len(validation) and check:
            tick=time.perf_counter();row.update(validate(model,cache,execution,variant,stats,validation));sync(device)
            row['validation_seconds']=time.perf_counter()-tick
        history.append(row)
        if check:
            score=(row['nll_sum'][3]/row['event_count'][3]) if 'nll_sum' in row else None
            print(f'{name} {epoch}/{epochs}: loss={row["train_loss"]:.5f}, high_time_nll={score}, {row["samples_per_second_segment"]:.1f}样本/s',flush=True)
        epoch+=1;offset=0;loss_sum=0.;count=0
        if check or stop.requested:save();checkpoint_tick=time.perf_counter()
        if stop.requested:raise KeyboardInterrupt
    # 恢复恰好在末轮之后的断点也能补齐完成标记。
    if not checkpoint_exists(last):save()
    write_json(job/'history.json',history)
    write_json(done,{'job_identity':jid,**expected,'weight_sha256':sha(checkpoint_path(last)),
      'parameters':sum(p.numel() for p in model.parameters()),'graph_setup_seconds':setup,'smoke':ctx.smoke})
    del runner,model,opt
    if device.type=='cuda':torch.cuda.empty_cache()
    return history

def select_epoch(histories):
    shared=set.intersection(*[{r['epoch'] for r in h if 'nll_sum' in r} for h in histories])
    if not shared:raise ValueError('没有完整的共同验证轮次')
    scores=[]
    for epoch in sorted(shared):
        rows=[next(r for r in h if r['epoch']==epoch) for h in histories]
        n=sum(r['event_count'][3] for r in rows)
        if n<=0:raise ValueError('无高能验证事件')
        scores.append({'epoch':int(epoch),'high_time_nll':sum(r['nll_sum'][3] for r in rows)/n,'high_events':n})
    best=min(scores,key=lambda r:(r['high_time_nll'],r['epoch']))
    return {'selected_epoch':best['epoch'],'scores':scores,'selected_at_budget_end':best['epoch']==max(shared)}

def train_all(ctx,cache,execution,stop):
    frozen_path=ctx.out/'training_selection.json'
    if frozen_path.exists():
        chosen=read_json(frozen_path)
        if chosen['identity']!=ctx.identity or chosen['execution_identity']!=identity(execution):raise ValueError('训练轮数冻结身份不符')
    else:
        chosen={'identity':ctx.identity,'execution_identity':identity(execution),'variants':{},'folds':[],
          'criterion':'只在原训练期内滚动验证，按独立高能事件加权汇总3轴条件NLL；选择轮数后全训练期从头拟合'}
        for variant in ctx.cfg['variants']:
            histories=[]
            for fold in ctx.folds:
                name=f'cv_{fold["name"]}_{variant}_seed{ctx.cfg["cv_seed"]}'
                histories.append(train_job(ctx,cache,execution,variant,ctx.cfg['cv_seed'],fold['fit'],fold['validation'],ctx.cfg['max_epochs'],name,stop))
            chosen['variants'][variant]=select_epoch(histories)
        for fold in ctx.folds:
            s=ctx.stats(fold['fit']);y=np.asarray(ctx.raw[fold['validation'],0,:4]);pi=np.array(s['prior'])[None,:,:,None]
            chosen['folds'].append({'name':fold['name'],'stats':s,'prior_nll_sum':(-y*np.log(pi)).sum((0,2,3)).tolist(),
              'event_count':y.sum((0,2,3)).tolist()})
        write_json(frozen_path,chosen)
    for variant in ctx.cfg['variants']:
        for seed in ctx.cfg['seeds']:
            train_job(ctx,cache,execution,variant,seed,ctx.indices['train'],np.array([],int),
              chosen['variants'][variant]['selected_epoch'],f'{variant}_seed{seed}',stop)

@torch.no_grad()
def predict(ctx,cache,execution,variant,seed,split):
    job=ctx.out/'models'/f'{variant}_seed{seed}';done=read_json(job/'completed.json');weight=checkpoint_path(job/'last.pt')
    if sha(weight)!=done['weight_sha256'] or done['identity']!=ctx.identity:raise ValueError('时间头权重完整性检查失败')
    dest=ctx.out/'conditional_predictions'/f'{variant}_seed{seed}';path=dest/(split+'.npz');marker=dest/(split+'.json')
    key={'identity':ctx.identity,'weight':done['weight_sha256'],'execution_identity':identity(execution),'split':split}
    if marker.exists() and path.exists() and read_json(marker)['key']==key:
        if sha(path)!=read_json(marker)['sha256']:raise ValueError('条件预测文件校验失败')
        with np.load(path) as f:return f['p']
    stats=done['stats'];model=build_model(ctx,stats,seed,cache.device)
    model.load_state_dict(load_checkpoint(weight,cache.device)['model']);model.eval();cache.phase=f'predict {variant}/{seed}/{split}'
    values=[];ids=ctx.indices[split];bs=execution['microbatch'];sync(cache.device);tick=time.perf_counter()
    for start in range(0,len(ids),bs):
        take=ids[start:start+bs];x,_,_=cache.batch(take,variant,stats,pad_to=bs)
        with autocast(cache.device,execution['precision']):p=model(x)
        values.append(p[:len(take)].float().cpu().numpy())
    sync(cache.device);seconds=time.perf_counter()-tick;p=np.concatenate(values)
    if not np.isfinite(p).all() or not np.allclose(p.sum(3),1,atol=2e-6):raise ValueError('条件时间概率非法')
    save_npz(path,p=p);write_json(marker,{'key':key,'sha256':sha(path),'inference_seconds':seconds,'ms_per_day':1000*seconds/len(ids)})
    return p
