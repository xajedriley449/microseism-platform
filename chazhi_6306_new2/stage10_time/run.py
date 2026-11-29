r"""Windows: python .\stage10_time\run.py all --device cuda:0"""
import argparse,copy,sys,time,traceback
from pathlib import Path
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent));__package__='stage10_time'
from .utils import *
from .data import Context,Cache
from .runtime import tune
from .training import train_all
from .evaluation import evaluate_all
from .reporting import report,pack
from .telemetry import Telemetry

def main():
    parser=argparse.ArgumentParser(description='Stage10：冻结A/P6空间，学习先验残差时间头')
    parser.add_argument('action',nargs='?',default='all',choices=['all','prepare','train','evaluate','report','pack'])
    parser.add_argument('--root',type=Path,default=PACKAGE.parent)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--source-run',default=None)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--precision',choices=['auto','fp32','bf16','fp16'],default='auto')
    parser.add_argument('--cuda-graphs',choices=['auto','off'],default='auto')
    parser.add_argument('--smoke',action='store_true',help='真实数据子集2轮、1种子，全流程验收，不是科研成绩')
    args=parser.parse_args();root=args.root.resolve();cfg=read_json(PACKAGE/'config.json')
    if args.source_run:cfg['source_run']=args.source_run
    if args.smoke:cfg.update(seeds=[42],hidden_channels=4,max_epochs=2,validation_interval=1,effective_batch=4,microbatch_candidates=[2,4])
    out=args.output or root/'outputs'/('stage10_time_smoke_v1' if args.smoke else 'stage10_time_v1')
    if not out.is_absolute():out=root/out
    torch.set_num_threads(cfg['cpu_threads']);tick=time.perf_counter()
    with RunLock(out/'run.lock'),StopRequested() as stop:
        ctx=Context(root,out,cfg,args.smoke);write_json(out/'config_effective.json',cfg)
        if args.action=='pack':pack(ctx);return
        ctx.prepare()
        if args.action=='prepare':print('数据与源预测核对完成：'+str(out/'data_audit.json'));return
        if args.action=='report':report(ctx);pack(ctx);return
        device=configure_device(args.device,cfg['gpu_memory_fraction']);cache=Cache(ctx,device)
        with Telemetry(out,lambda:cache.phase):
            execution=tune(ctx,cache,args.precision,args.cuda_graphs)
            if args.action in ['all','train']:train_all(ctx,cache,execution,stop)
            if args.action in ['all','evaluate']:
                evaluate_all(ctx,cache,execution);cache.phase='report';report(ctx)
                write_json(out/'completed.json',{'identity':ctx.identity,'success':True,'smoke':ctx.smoke,
                  'last_invocation_seconds':time.perf_counter()-tick,'note':'该耗时只含本次调用；续跑/分步累计耗时另看invocations.json'})
        runs=read_json(out/'invocations.json') if (out/'invocations.json').exists() else []
        runs.append({'action':args.action,'seconds':time.perf_counter()-tick,'environment':environment()});write_json(out/'invocations.json',runs)
        if args.action in ['all','evaluate']:pack(ctx);print('完成。打开 '+str(out/'report.html'),flush=True)

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('已退出。重新执行同一命令继续；不要删除原断点。',flush=True);sys.exit(130)
    except Exception:
        traceback.print_exc();print('失败已显式报告，已有结果/断点保留。请保留完整报错。',flush=True);sys.exit(1)
