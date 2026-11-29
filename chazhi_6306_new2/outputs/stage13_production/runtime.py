"""Windows兼容的单进程显存缓存、AMP和原生CUDA Graphs；不依赖torch.compile/Triton。"""
import copy, gc, statistics, time
import numpy as np
import torch
from .utils import *
from .network import FusionModel, training_loss

def build_model(ctx,variant,seed,device):
    return FusionModel(ctx.shape,ctx.h,ctx.means,variant,seed,ctx.prior,ctx.cfg).to(device)

def autocast(device,precision):
    kind=torch.device(device).type
    if kind not in ('cpu','cuda'):raise ValueError('自动精度只支持CPU/CUDA')
    if precision not in ('fp32','bf16','fp16'):raise ValueError('未知精度：'+str(precision))
    if kind=='cpu' and precision=='fp16':raise ValueError('CPU不使用FP16；请用fp32进行流程检查')
    # PyTorch 2.1 CPU即使enabled=False也会设置fast_dtype，只接受BF16。
    # FP32仍显式关闭autocast，保证嵌套在外层AMP中时也保持全精度。
    dtype=torch.bfloat16 if kind=='cpu' or precision=='bf16' else torch.float16
    return torch.autocast(device_type=kind,dtype=dtype,enabled=precision!='fp32')

def optimizer_for(model,cfg,graph=False):
    return torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],
      foreach=True,capturable=graph)

def forward_loss(model,b,y,means,cfg,precision,device):
    return training_loss(model,b,y,means,cfg,lambda:autocast(device,precision))[0]

class EagerStep:
    def __init__(self,model,optimizer,cache,execution,scaler=None):
        self.model=model;self.opt=optimizer;self.cache=cache;self.execution=execution
        self.scaler=scaler or torch.cuda.amp.GradScaler(enabled=execution['precision']=='fp16')
    def step(self,ids):
        self.opt.zero_grad(set_to_none=True);n=len(ids);loss_sum=torch.zeros((),device=self.cache.device)
        micro=self.execution['microbatch']
        for start in range(0,n,micro):
            b,y,mask=self.cache.batch(ids[start:start+micro],pad_to=micro)
            losses=forward_loss(self.model,b,y,self.cache.means,self.cache.ctx.cfg,self.execution['precision'],self.cache.device)
            loss=(losses*mask).sum()/n
            self.scaler.scale(loss).backward();loss_sum+=loss.detach()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(),self.cache.ctx.cfg['gradient_clip'],foreach=True)
        self.scaler.step(self.opt);self.scaler.update()
        return loss_sum

class GraphStep:
    """捕获一个完整AdamW更新。仅用于physical=effective及FP32/BF16。"""
    def __init__(self,model,opt,cache,execution,example_ids):
        if cache.device.type!='cuda' or execution['precision']=='fp16':raise ValueError('CUDA Graphs仅支持CUDA FP32/BF16')
        if execution['microbatch']!=cache.ctx.cfg['effective_batch']:raise ValueError('图捕获不用于梯度累积')
        self.model=model;self.opt=opt;self.cache=cache;self.execution=execution
        self.b,self.y,self.mask=cache.batch(example_ids,pad_to=execution['microbatch'])
        # 在捕获前保存模型/优化器值；热身与捕获不会计入正式训练。
        model_values={k:v.detach().clone() for k,v in model.state_dict().items()}
        opt_values={p:{k:v.clone() if torch.is_tensor(v) else copy.deepcopy(v) for k,v in s.items()} for p,s in opt.state.items()}
        def update(zero=True):
            if zero:opt.zero_grad(set_to_none=True)
            losses=forward_loss(model,self.b,self.y,cache.means,cache.ctx.cfg,execution['precision'],cache.device)
            self.loss=(losses*self.mask).sum()/self.mask.sum().clamp_min(1)
            self.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cache.ctx.cfg['gradient_clip'],foreach=True)
            opt.step()
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):update()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph):update(zero=False)
        with torch.no_grad():
            for k,v in model.state_dict().items():v.copy_(model_values[k])
            for p,state in opt.state.items():
                old=opt_values.get(p,{})
                for k,v in state.items():
                    if torch.is_tensor(v):v.copy_(old[k]) if k in old else v.zero_()
                    elif k in old:state[k]=old[k]
        torch.cuda.synchronize()

    def step(self,ids):
        b,y,mask=self.cache.batch(ids,pad_to=self.execution['microbatch'])
        for k in b:self.b[k].copy_(b[k])
        for k in y:self.y[k].copy_(y[k])
        self.mask.copy_(mask);self.graph.replay()
        return self.loss.detach()

def precision_check(ctx,cache,precision):
    if precision=='fp32':return {'ok':True,'loss_relative_error':0.0,'gradient_relative_error':0.0}
    m=build_model(ctx,ctx.tune_variant,123,cache.device);opt=optimizer_for(m,ctx.cfg)
    ex={'precision':'fp32','microbatch':min(4,ctx.cfg['effective_batch'])}
    step=EagerStep(m,opt,cache,ex);ids=np.resize(ctx.indices['train'],ex['microbatch'])
    for _ in range(2):step.step(ids)
    b,y,_=cache.batch(ids)
    results=[]
    for mode in ['fp32',precision]:
        m.zero_grad(set_to_none=True)
        loss=forward_loss(m,b,y,cache.means,ctx.cfg,mode,cache.device).mean();loss.backward()
        grad=torch.cat([p.grad.detach().flatten().float() for p in m.parameters() if p.grad is not None])
        results.append((loss.detach().float(),grad))
    l0,g0=results[0];l1,g1=results[1]
    le=float((l1-l0).abs()/l0.abs().clamp_min(1e-8));ge=float(torch.linalg.vector_norm(g1-g0)/torch.linalg.vector_norm(g0).clamp_min(1e-8))
    ok=bool(torch.isfinite(l1)&torch.isfinite(g1).all()) and le<.02 and ge<.05
    return {'ok':ok,'loss_relative_error':le,'gradient_relative_error':ge}

def graph_check(ctx,cache,execution):
    ids=np.resize(ctx.indices['train'],ctx.cfg['effective_batch'])
    m1=build_model(ctx,ctx.tune_variant,357,cache.device);m2=build_model(ctx,ctx.tune_variant,357,cache.device)
    o1=optimizer_for(m1,ctx.cfg);o2=optimizer_for(m2,ctx.cfg,True)
    eager=EagerStep(m1,o1,cache,execution);graph=GraphStep(m2,o2,cache,execution,ids)
    for epoch in (1,2):
        cache.set_epoch(357,epoch);eager.step(ids);graph.step(ids)
    sync(cache.device)
    err=max(float((a-b).abs().max()) for a,b in zip(m1.parameters(),m2.parameters()))
    # CUDA算子/foreach执行顺序容许小数值差异，失败自动退回eager。
    return {'ok':err<2e-5,'max_parameter_absolute_error_after_two_updates':err}

def tune(ctx,cache,requested_precision='auto',graphs='auto'):
    path=ctx.out/'execution.json'
    if path.exists():
        saved=read_json(path)
        if saved.get('device')!=str(cache.device):raise ValueError('执行设备改变，请使用新输出目录')
        if saved['identity']!=ctx.identity:raise ValueError('执行配置身份不一致')
        if saved['environment']['gpu']!=environment()['gpu']:raise ValueError('GPU已改变；请使用新输出目录重新测速')
        if saved['environment']['torch']!=str(torch.__version__):raise ValueError('PyTorch版本已改变；请使用新输出目录')
        if requested_precision!='auto' and requested_precision!=saved['precision']:raise ValueError('已冻结不同精度；改变精度请用新输出目录')
        if graphs=='off' and saved['cuda_graph']:raise ValueError('已冻结CUDA Graphs；改用eager请用新输出目录')
        return saved
    device=cache.device;cuda=device.type=='cuda';cache.set_epoch(123,1)
    modes=['fp32']
    if cuda:
        modes=(['bf16'] if torch.cuda.is_bf16_supported() else [])+['fp16','fp32']
    if requested_precision!='auto':modes=[requested_precision]
    if not cuda and modes!=['fp32']:raise ValueError('CPU验证仅支持FP32')
    ids=np.resize(ctx.indices['train'],ctx.cfg['effective_batch']);records=[];checks={};best=None
    for precision in modes:
        try:checks[precision]=precision_check(ctx,cache,precision)
        except RuntimeError as e:checks[precision]={'ok':False,'error':str(e)}
        if not checks[precision]['ok']:
            print(f'跳过 {precision}：数值检查未通过',flush=True);continue
        candidates=ctx.cfg['microbatch_candidates'] if cuda else [min(ctx.cfg['microbatch_candidates'])]
        for micro in candidates:
            for use_graph in ([False,True] if cuda and graphs!='off' and precision!='fp16' and micro==ctx.cfg['effective_batch'] else [False]):
                ex={'precision':precision,'microbatch':micro,'cuda_graph':use_graph};record=dict(ex)
                m=opt=runner=None
                try:
                    gc.collect()
                    if cuda:torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                    if use_graph:
                        check=graph_check(ctx,cache,ex);record['equivalence']=check
                        if not check['ok']:raise RuntimeError('CUDA Graph更新对照未通过')
                        gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                    m=build_model(ctx,ctx.tune_variant,999,device);m.train();opt=optimizer_for(m,ctx.cfg,use_graph)
                    runner=GraphStep(m,opt,cache,ex,ids) if use_graph else EagerStep(m,opt,cache,ex)
                    for _ in range(2):runner.step(ids)
                    timings=[]
                    for _ in range(3):
                        sync(device);start=time.perf_counter()
                        loss=runner.step(ids)
                        sync(device);timings.append(time.perf_counter()-start)
                    if not bool(torch.isfinite(loss)):raise RuntimeError('测速损失非有限')
                    allocated=torch.cuda.max_memory_allocated() if cuda else 0
                    reserved=torch.cuda.max_memory_reserved() if cuda else 0
                    if cuda and reserved>torch.cuda.get_device_properties(device).total_memory*ctx.cfg['gpu_memory_fraction']:
                        raise RuntimeError('超过保守显存预算')
                    speed=ctx.cfg['effective_batch']/statistics.median(timings)
                    record.update(ok=True,samples_per_second=speed,seconds_per_update=statistics.median(timings),
                                  peak_allocated_gib=allocated/2**30,peak_reserved_gib=reserved/2**30)
                    # 小于5%的波动不用于切换模式，优先保持较早候选。
                    if best is None or speed>best['samples_per_second']*1.05:best=dict(record)
                    print(f'测速 {precision} micro={micro} graph={use_graph}: {speed:.1f} 样本/秒，峰值预留 {reserved/2**30:.2f} GiB',flush=True)
                except RuntimeError as e:
                    record.update(ok=False,error=str(e));print(f'跳过候选 {ex}: {str(e)[:180]}',flush=True)
                finally:
                    del runner,opt,m;gc.collect()
                    if cuda:torch.cuda.empty_cache()
                records.append(record)
    if best is None:raise RuntimeError('无可用执行配置；查看终端错误。没有启动正式训练。')
    saved={'identity':ctx.identity,'device':str(device),**{k:best[k] for k in ['precision','microbatch','cuda_graph']},
           'effective_batch':ctx.cfg['effective_batch'],'residency':cache.residency,'cache_gib':cache.bytes/2**30,
           'precision_checks':checks,'candidates':records,'environment':environment(),
           'selection':'训练样本短测的完整optimizer-step吞吐；无验证/测试成绩参与；不是整轮提速承诺'}
    write_json(path,saved);return saved
