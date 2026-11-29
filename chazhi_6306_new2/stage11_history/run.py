"""Windows: python .\\stage11_history\\run.py all --device cuda:0"""
import argparse,sys,time,traceback
from pathlib import Path
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent));__package__='stage11_history'
from .utils import *
from .dataset import Context,Cache
from .runtime import tune
from .training import train_one
from .evaluation import evaluate_all
from .reporting import report,pack
from .telemetry import Telemetry

def main():
    parser=argparse.ArgumentParser(description='Stage11：历史遮挡重建辅助训练，同步预测未知次日')
    parser.add_argument('action',nargs='?',default='all',choices=['all','prepare','train','evaluate','report','pack'])
    parser.add_argument('--root',type=Path,default=PACKAGE.parent);parser.add_argument('--output',type=Path)
    parser.add_argument('--source-run');parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--precision',choices=['auto','fp32','bf16','fp16'],default='auto')
    parser.add_argument('--cuda-graphs',choices=['auto','off'],default='auto');parser.add_argument('--cache',choices=['auto','cpu','gpu'],default='auto')
    parser.add_argument('--smoke',action='store_true',help='真实数据子集、2轮、1种子、缩小主干；仅流程验收')
    args=parser.parse_args();root=args.root.resolve();cfg=read_json(PACKAGE/'config.json')
    if args.source_run:cfg['source_run']=args.source_run
    if args.smoke:cfg.update(seeds=[42],epochs=2,min_epochs=1,patience=2,effective_batch=2,microbatch_candidates=[1,2],checkpoint_epochs=1)
    out=args.output or root/'outputs'/('stage11_history_smoke_v1' if args.smoke else 'stage11_history_v1')
    if not out.is_absolute():out=root/out
    torch.set_num_threads(cfg['cpu_threads']);tick=time.perf_counter()
    with RunLock(out/'run.lock'),StopRequested() as stop:
        ctx=Context(root,out,cfg,args.smoke);write_json(out/'config_effective.json',cfg)
        if args.action=='pack':pack(ctx);return
        ctx.prepare()
        if args.action=='prepare':print('数据核对完成：'+str(out/'data_audit.json'));return
        if args.action=='report':report(ctx);pack(ctx);return
        device=configure_device(args.device,cfg['gpu_memory_fraction']);cache=Cache(ctx,device,args.cache)
        with Telemetry(out,lambda:cache.phase):
            execution=tune(ctx,cache,args.precision,args.cuda_graphs)
            if args.action in ('all','train'):
                for variant in cfg['variants']:
                    for seed in cfg['seeds']:train_one(ctx,cache,execution,variant,seed,stop)
            if args.action in ('all','evaluate'):
                evaluate_all(ctx,cache,execution);cache.phase='report';report(ctx)
                write_json(out/'completed.json',{'identity':ctx.identity,'success':True,'smoke':ctx.smoke,'last_invocation_seconds':time.perf_counter()-tick})
        invocations=read_json(out/'invocations.json') if (out/'invocations.json').exists() else []
        invocations.append({'action':args.action,'seconds':time.perf_counter()-tick,'environment':environment()});write_json(out/'invocations.json',invocations)
        if args.action in ('all','evaluate'):pack(ctx);print('完成。打开 '+str(out/'report.html'),flush=True)

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('已退出；重新运行同一命令续训，不要删除断点。',flush=True);sys.exit(130)
    except Exception:traceback.print_exc();print('失败已显式报告，已有安全断点保留。',flush=True);sys.exit(1)
