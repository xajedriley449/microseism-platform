"""Complete daily XYZ count-energy experiment. All runs are exploration, not independent validation."""
import argparse
from pathlib import Path
import shutil
import tempfile
import time
import traceback
import zipfile
import numpy as np
from .utils import require,sha,dump,read_json,setup,digest,lock,safe_output,verified,finish,table

HERE=Path(__file__).resolve().parent
DEFAULTS=dict(epochs=15,hidden=16,batch_size=8,lr=.001,weight_decay=.0001,gradient_clip=5.,threads=4)


def code_identity():
    return {p.relative_to(HERE).as_posix():sha(p) for p in sorted(HERE.rglob('*.py'))}


def verify_package():
    path=HERE/'PACKAGE_SHA256.json'
    if path.exists():
        for name,value in read_json(path).items():
            require(sha(HERE/name)==value,'Package file changed: '+name+'. For intentional edits, use a new package/version and output.')


def archive(out):
    paths=[p for p in out.rglob('*') if p.is_file() and p.relative_to(out).parts[0] not in ('models','predictions')
           and p.suffix in ('.csv','.json','.md','.png') and p.name not in ('completed.json','ARCHIVE_MANIFEST.json','FAILED.json','INTERRUPTED.json')]
    dump(out/'ARCHIVE_MANIFEST.json',{p.relative_to(out).as_posix():sha(p) for p in paths})
    temp=out/'count_energy_results.zip.pending'
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in paths+[out/'ARCHIVE_MANIFEST.json']:
            z.write(p,p.relative_to(out))
    temp.replace(out/'count_energy_results.zip')


def execute(stages,out,settings,seeds,device,profile,fingerprints,action='run',figures=True,bootstrap=2000):
    import torch
    from .model import ARMS
    from .loss import normalizers
    from .train import fit,predict,environment
    from .baselines import build
    from .evaluate import evaluate,paired_intervals
    from .report import generate
    out=Path(out);started=time.perf_counter()
    require(device=='cpu' or torch.cuda.is_available(),'CUDA unavailable. Activate env2, or explicitly pass --device cpu.')
    runtime=[]
    for stage in stages:
        stats=stage.train_stats();norms=normalizers(stage,stats)
        dump(out/'audit'/f'{stage.name}_loss_normalizers.json',norms)
        backbone_hash=None
        for seed in seeds:
            pair=[]
            for arm in ARMS:
                name=f'{stage.name}_{arm}_seed{seed}';folder=out/'models'/name
                if action=='report':
                    require(verified(folder),'Report requires all model fits completed: '+name)
                    summary=read_json(folder/'training_summary.json')
                else:
                    summary=fit(folder,stage,stats,norms,arm,seed,settings,device,digest(read_json(out/'protocol.json')))
                pair.append(summary['initial_backbone_sha256'])
                if action!='train':
                    pred=predict(folder,stage,stage.evaluation,device,out/'predictions'/(name+'.npz'))
                    runtime.append(dict(period=stage.name,arm=arm,seed=seed,parameters=summary['parameters'],
                         training_seconds=summary['training_seconds'],peak_cuda_allocated_bytes=summary['peak_cuda_allocated_bytes'],
                         inference_seconds=pred['inference_seconds'],milliseconds_per_day=pred['milliseconds_per_day']))
            require(len(set(pair))==1,'Shared backbone initialization is not paired')
        if action!='train':
            build(stage,out/'predictions')
    if action=='train':
        print('TRAINING COMPLETE. Run the same profile with action report to evaluate.',flush=True);return
    table(out,'runtime',runtime)
    daily,summary=evaluate(stages,out,seeds)
    paired_intervals(daily,out,bootstrap)
    generate(out,stages,settings,profile,seeds,figures)
    for path,value in fingerprints.items():
        require(sha(path)==value,'Input changed during run: '+path)
    require(code_identity()==read_json(out/'protocol.json')['code'],'Implementation changed during run')
    dump(out/'invocation.json',dict(seconds=time.perf_counter()-started,environment=environment(device),
         synthetic=profile=='synthetic',source_hashes_verified=True))
    for name in ('FAILED.json','INTERRUPTED.json'):
        (out/name).unlink(missing_ok=True)
    archive(out)
    finish(out,['count_energy_results.zip','ARCHIVE_MANIFEST.json','protocol.json'],profile=profile,planned_fits=len(stages)*len(seeds)*4)
    print('COMPLETE:',out/'count_energy_results.zip',flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',nargs='?',default='run',choices=('audit','run','train','report'))
    parser.add_argument('--profile',choices=('pilot','quick','full'),default='full')
    parser.add_argument('--project',type=Path,default=HERE.parent)
    parser.add_argument('--source-run',type=Path);parser.add_argument('--reports',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--epochs',type=int,default=15);parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--threads',type=int,default=4);parser.add_argument('--no-figures',action='store_true')
    parser.add_argument('--clear-lock',action='store_true');parser.add_argument('--synthetic',action='store_true')
    args=parser.parse_args(argv);verify_package()
    require(args.epochs>0 and args.batch_size>0 and args.threads>0,'Positive epochs/batch size/threads required')
    profile='synthetic' if args.synthetic else args.profile
    settings=dict(DEFAULTS,epochs=args.epochs,batch_size=args.batch_size,threads=args.threads)
    seeds=[42,43,44] if profile=='full' else [42]
    out=safe_output(args.output or args.project/'output_6306_count_energy_v1'/profile,args.project)
    with lock(out,args.clear_lock):
        try:
            with tempfile.TemporaryDirectory(prefix='count_energy_prepare_') as temp:
                if args.synthetic:
                    from .synthetic import make_stage
                    stages=[make_stage()];fingerprints={}
                    dump(Path(temp)/'SYNTHETIC_ONLY.json',{'warning':'NOT REAL TRAINING OR SCIENTIFIC RESULTS'})
                else:
                    from .data import prepare
                    try:
                        stages,fingerprints=prepare(args.project,profile,Path(temp),args.source_run,args.reports)
                    except BaseException as exc:
                        failure=out.parent/(out.name+'_preparation_failure_'+time.strftime('%Y%m%d_%H%M%S'))
                        failure.mkdir(parents=True,exist_ok=False)
                        shutil.copytree(temp,failure,dirs_exist_ok=True)
                        dump(failure/'FAILED.json',dict(error=repr(exc),traceback=traceback.format_exc(),
                             advice='Inspect the source path/hash and any Z overflow audit. This package never silently clips targets or changes the coordinate domain.'))
                        shutil.make_archive(str(failure),'zip',failure)
                        print('Preparation diagnostics saved:',str(failure)+'.zip',flush=True)
                        raise
                spec=dict(version=1,experiment='daily_xyz_count_energy',profile=profile,settings=settings,seeds=seeds,
                     code=code_identity(),inputs=fingerprints,device=args.device,figures=not args.no_figures,
                     date_policy='complete calendar; eval through 2024-01-17',thresholds_J=[1000,10000,100000],
                     scales=[1,2,4,'day'],loss_weights={'count':1,'energy':1},energy_deviance_power=1.5,
                     stages={s.name:{'train':s.train.tolist(),'evaluation':s.evaluation.tolist(),'z_edges':s.z_edges.tolist()} for s in stages},
                     inference='Poisson occupancy/grade is a working assumption, not guaranteed calibration',
                     evaluation_status='synthetic_only' if args.synthetic else ('training_period_internal_validation' if profile=='pilot' else 'exploratory_previously_seen_A_B'))
                setup(out,spec)
                if args.action!='report' and verified(out):
                    print('Already complete and verified:',out/'count_energy_results.zip');return
                shutil.copytree(temp,out/'audit',dirs_exist_ok=True)
            print(f'Profile {profile}: {len(stages)*len(seeds)*4} fits x {settings["epochs"]} epochs; final checkpoints only.',flush=True)
            if args.action=='audit':
                print('AUDIT COMPLETE; no model training:',out/'audit');return
            execute(stages,out,settings,seeds,args.device,profile,fingerprints,args.action,not args.no_figures,
                    bootstrap=100 if args.synthetic else 2000)
        except BaseException as exc:
            if (out/'protocol.json').exists():
                dump(out/('INTERRUPTED.json' if isinstance(exc,KeyboardInterrupt) else 'FAILED.json'),
                     dict(error=repr(exc),traceback=traceback.format_exc(),resume='Rerun identical command; use --clear-lock only if an old process has stopped.'))
            raise


if __name__=='__main__':
    main()
