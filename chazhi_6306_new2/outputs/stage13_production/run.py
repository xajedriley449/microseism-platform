r"""Windows: python .\stage13_production\run.py all --device cuda:0"""
import argparse,sys,time,traceback
from pathlib import Path
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent));__package__='stage13_production'
from .utils import *
from .dataset import Context,Cache
from .runtime import tune
from .training import train_one
from .evaluation import evaluate_all
from .reporting import report,pack
from .telemetry import Telemetry


def default_root():
    for candidate in PACKAGE.parents:
        if (candidate/'stage06_models'/'data.py').is_file():return candidate
    return PACKAGE.parent


def main():
    parser=argparse.ArgumentParser(description='Stage13：日进尺与生产节奏接入A主干，P3/P6同条件对照')
    parser.add_argument('action',nargs='?',default='all',choices=['all','prepare','train','evaluate','report','pack'])
    parser.add_argument('--root',type=Path,default=default_root())
    parser.add_argument('--output',type=Path,help='运行集合目录；数据/配置变化自动创建新的身份子目录')
    parser.add_argument('--config',type=Path,default=PACKAGE/'config.json')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--precision',choices=['auto','fp32','bf16','fp16'],default='auto')
    parser.add_argument('--cuda-graphs',choices=['auto','off'],default='auto')
    parser.add_argument('--cache',choices=['auto','cpu','gpu'],default='auto')
    parser.add_argument('--availability-policy',choices=['lag_assumption','verified_only'])
    parser.add_argument('--lag-days',type=int,choices=[1,2,3],help='相对历史帧的额外滞后；1/2/3对应预测日D-2/D-3/D-4')
    parser.add_argument('--release-file',type=str,help='可选真实报送时间CSV，相对项目根目录')
    parser.add_argument('--smoke',action='store_true',help='真实小子集、2 轮、1 种子，只验收流程')
    args=parser.parse_args();root=args.root.resolve();cfg=read_json(args.config)
    if args.availability_policy:cfg['production_availability_policy']=args.availability_policy
    if args.lag_days is not None:cfg['production_lag_days_from_frame']=args.lag_days
    if args.release_file:cfg['production_release_file']=args.release_file
    if args.smoke:cfg.update(seeds=[42],epochs=2,min_epochs=1,patience=2,effective_batch=2,microbatch_candidates=[1,2],checkpoint_epochs=1)
    base=args.output or root/'outputs'/'stage13_production_v1'
    if not base.is_absolute():base=root/base
    torch.set_num_threads(cfg['cpu_threads']);tick=time.perf_counter()
    # 一个集合目录一次只运行一个进程，防止重复启动抢占 checkpoint。
    with RunLock(base/'run.lock'),StopRequested() as stop:
        ctx=Context(root,base,cfg,args.smoke);write_json(ctx.out/'config_effective.json',cfg)
        print('本次运行目录：'+str(ctx.out),flush=True)
        print('实际启用：'+', '.join(ctx.variants),flush=True)
        skipped=[g['variant'] for g in ctx.aux_audit['groups'] if not g['enabled']]
        if skipped:print('待数据组（不会冒充完成）：'+', '.join(skipped),flush=True)
        print('生产活动策略：'+ctx.aux_audit['production']['status']+'；本轮不使用煤壁位置及地质。',flush=True)
        print('逐组覆盖：'+str(ctx.aux_audit['production']['coverage']),flush=True)
        if args.action=='pack':pack(ctx);return
        ctx.prepare()
        if args.action=='prepare':print('数据与分组核对完成；尚未训练。');return
        if args.action=='report':report(ctx);pack(ctx);return
        device=configure_device(args.device,cfg['gpu_memory_fraction'])
        if device.type=='cuda':torch.backends.cudnn.benchmark=True
        cache=Cache(ctx,device,args.cache)
        with Telemetry(ctx.out,lambda:cache.phase):
            execution=tune(ctx,cache,args.precision,args.cuda_graphs)
            if args.action in ('all','train'):
                for variant in ctx.variants:
                    for seed in cfg['seeds']:train_one(ctx,cache,execution,variant,seed,stop)
            if args.action in ('all','evaluate'):
                evaluate_all(ctx,cache,execution);cache.phase='report';report(ctx)
                write_json(ctx.out/'completed.json',{'identity':ctx.identity,'success':True,'smoke':ctx.smoke,
                  'available_groups_completed':ctx.variants,'full_planned_matrix_complete':not bool(skipped),
                  'pending_groups':skipped,'last_invocation_seconds':time.perf_counter()-tick})
        calls=read_json(ctx.out/'invocations.json') if (ctx.out/'invocations.json').exists() else []
        calls.append({'action':args.action,'seconds':time.perf_counter()-tick,'environment':environment()})
        write_json(ctx.out/'invocations.json',calls)
        if args.action in ('all','evaluate'):
            pack(ctx);print('完成：'+str(ctx.out/'report.html'),flush=True)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:
        print('已停止；同一命令会从安全断点续训。');sys.exit(130)
    except Exception:
        traceback.print_exc();print('错误已显式报告；原有结果与安全断点保留。');sys.exit(1)
