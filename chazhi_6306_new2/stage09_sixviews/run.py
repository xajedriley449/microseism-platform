r"""python .\stage09_sixviews\run.py all"""
from pathlib import Path
import argparse, sys, traceback

HERE=Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:sys.path.insert(0,str(HERE.parent))

def configure_device(spec,memory_fraction):
    """所有后续模块收到明确的cuda:N；set_device始终传整数编号。"""
    import torch
    device=torch.device(spec)
    if device.type=='cpu':return device
    if device.type!='cuda':raise ValueError('本实验仅支持cpu或cuda:N')
    if not torch.cuda.is_available():raise RuntimeError('当前Python未检测到CUDA；请在env2运行。不会静默退回CPU训练。')
    index=0 if device.index is None else device.index
    count=torch.cuda.device_count()
    if not 0<=index<count:raise ValueError(f'请求cuda:{index}，但当前进程只看到{count}张CUDA显卡。编号从0开始。')
    torch.cuda.set_device(index)
    torch.cuda.set_per_process_memory_fraction(memory_fraction,device=index)
    return torch.device('cuda',index)

def main(argv=None):
    from stage09_sixviews.utils import read_json,write_json,setup_source,RunLock,environment
    p=argparse.ArgumentParser(description='Stage09 A编码器直接六图预测')
    p.add_argument('action',nargs='?',default='all',choices=['all','prepare','benchmark','train','evaluate','report','pack'])
    p.add_argument('--root',type=Path,default=HERE.parent)
    p.add_argument('--output',type=Path)
    p.add_argument('--config',type=Path,default=HERE/'config.json')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--precision',choices=['auto','fp32','bf16','fp16'],default='auto')
    p.add_argument('--cuda-graphs',choices=['auto','off'],default='auto')
    p.add_argument('--cache',choices=['auto','cpu','gpu'],default='auto')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args(argv);root=args.root.resolve();setup_source(root)
    import torch
    from stage09_sixviews.dataset import Context,Cache
    from stage09_sixviews.runtime import tune
    from stage09_sixviews.training import train_one,StopRequested
    from stage09_sixviews.evaluation import evaluate_all
    from stage09_sixviews.reporting import render,pack
    from stage09_sixviews.telemetry import Telemetry
    cfg=read_json(args.config)
    if args.smoke:cfg.update(epochs=2,min_epochs=1,patience=2,seeds=[42],effective_batch=4,microbatch_candidates=[2,4])
    out=(args.output if args.output else root/'outputs'/('stage09_sixviews_smoke' if args.smoke else 'stage09_sixviews_v1')).resolve()
    torch.set_num_threads(cfg['cpu_threads'])
    # GPU侧吞吐优化，随机种子与顺序记录；不承诺跨硬件逐位一致。
    torch.backends.cudnn.benchmark=True;torch.backends.cudnn.deterministic=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    args.device=str(configure_device(args.device,cfg['gpu_memory_fraction']))
    with RunLock(out/'run.lock'):
        ctx=Context(root,out,cfg,args.smoke);ctx.prepare()
        if args.action=='prepare':print('数据审计和缓存完成：',out);return
        if args.action=='pack':print(pack(ctx));return
        cache=Cache(ctx,args.device,args.cache)
        print(f'缓存={cache.residency}, 逐日数据={cache.bytes/2**30:.2f}GiB, device={args.device}',flush=True)
        cache.phase='benchmark'
        with Telemetry(out,lambda:cache.phase):
            execution=tune(ctx,cache,args.precision,args.cuda_graphs)
            print('冻结执行配置：',{k:execution[k] for k in ['precision','microbatch','effective_batch','cuda_graph','residency']},flush=True)
            if args.action=='benchmark':return
            if args.action in ['all','train']:
                with StopRequested() as stop:
                    for variant in cfg['variants']:
                        for seed in cfg['seeds']:train_one(ctx,cache,execution,variant,seed,stop)
                if args.action=='train':return
            df,daily,visual,truth,frozen=evaluate_all(ctx,cache,execution)
            cache.phase='render';render(ctx,df,daily,visual,truth,frozen)
        write_json(out/'completed.json',{'identity':ctx.identity,'success':True,'smoke':args.smoke,
          'environment':environment(),'trained_jobs':len(cfg['variants'])*len(cfg['seeds'])})
        archive=pack(ctx)
        print('\n完成：'+str(out/'report.html')+'\n反馈包：'+str(archive),flush=True)

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:
        print('\n已停止；重新运行相同命令会从最近安全断点继续。',flush=True);sys.exit(130)
    except Exception:
        traceback.print_exc();sys.exit(1)
