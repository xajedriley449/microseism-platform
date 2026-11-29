"""One-command cross-band daily total-energy ablation; pre-2023 DEV chooses alpha."""
import argparse
from pathlib import Path
import shutil
import tempfile
import time
import traceback
import zipfile
import pandas as pd
from .utils import require, sha, dump, read_json, setup, digest, lock, safe_output, verified, finish, table

HERE=Path(__file__).resolve().parent
DEFAULTS=dict(epochs=15,hidden=16,batch_size=8,lr=.001,weight_decay=.0001,gradient_clip=5.,threads=4)


def code_identity():
    return {p.relative_to(HERE).as_posix():sha(p) for p in sorted(HERE.rglob('*.py'))}


def verify_package():
    path=HERE/'PACKAGE_SHA256.json'
    if path.exists():
        for name,value in read_json(path).items():
            require(sha(HERE/name)==value,'Package file changed: '+name+'. Use the complete delivered package.')


def archive(out):
    out=Path(out)
    paths=[p for p in out.rglob('*') if p.is_file() and not {'models','predictions'}&set(p.relative_to(out).parts)
           and p.suffix in ('.csv','.json','.md','.png')
           and p.name not in ('completed.json','ARCHIVE_MANIFEST.json','FAILED.json','INTERRUPTED.json')]
    dump(out/'ARCHIVE_MANIFEST.json',{p.relative_to(out).as_posix():sha(p) for p in paths})
    tmp=out/'total_energy_results.zip.pending'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in paths+[out/'ARCHIVE_MANIFEST.json']:z.write(p,p.relative_to(out))
    tmp.replace(out/'total_energy_results.zip')


def training_audit(out):
    logs=[];summaries=[]
    for path in sorted(Path(out).rglob('training_summary.json')):
        cfg=read_json(path);frame=pd.read_csv(path.parent/'loss_log.csv')
        name=path.parent.relative_to(out).as_posix()
        frame.insert(0,'run',name);frame.insert(1,'alpha',cfg['alpha']);logs.append(frame)
        summaries.append(dict(run=name,seed=cfg['seed'],alpha=cfg['alpha'],epochs=cfg['settings']['epochs'],
            initial_model_sha256=cfg['initial_model_sha256'],parameters=cfg['parameters'],
            training_seconds=cfg['training_seconds'],peak_cuda_allocated_bytes=cfg['peak_cuda_allocated_bytes']))
    if logs:table(out,'training_curves',pd.concat(logs,ignore_index=True))
    table(out,'training_runs',summaries)


def execute(stages,out,settings,seeds,device,profile,fingerprints,action='run',figures=True,bootstrap=2000):
    import torch
    from .loss import normalizers
    from ._base.baselines import build
    from .selection import choose
    from .train import fit,predict,environment
    from .evaluate import evaluate,paired_intervals
    from .diagnostics import daily_records,summarize_records,paired_day_intervals
    from .energy_diagnostics import summarize_energy_records,paired_energy_intervals
    from .report import generate
    out=Path(out);started=time.perf_counter();protocol=read_json(out/'protocol.json');pid=digest(protocol)
    require(device=='cpu' or torch.cuda.is_available(),'CUDA unavailable. Activate env2, or explicitly use --device cpu.')
    dev=next(s for s in stages if s.name=='DEV');formal=[s for s in stages if s.name!='DEV']
    selection=choose(dev,out/'selection',settings,device,pid,report_only=action=='report')
    runtime=[];pairs=[];derived=[]
    for stage in formal:
        stats=stage.train_stats();norms=normalizers(stage,stats)
        dump(out/'audit'/f'{stage.name}_loss_normalizers.json',norms)
        for seed in seeds:
            initial=[]
            for arm,alpha in [('coupled_base',0.0),('coupled_total',selection['alpha'])]:
                name=f'{stage.name}_{arm}_seed{seed}';folder=out/'models'/name
                if action=='report':
                    require(verified(folder),'Report requires completed model: '+name)
                    summary=read_json(folder/'training_summary.json')
                else:
                    summary=fit(folder,stage,stats,norms,'coupled',seed,settings,device,pid,alpha=alpha)
                require(summary['alpha']==alpha and summary['protocol_id']==pid,'Model identity mismatch')
                initial.append(summary['initial_model_sha256'])
                if action!='train':
                    path=out/'predictions'/(name+'.npz');pred=predict(folder,stage,stage.evaluation,device,path)
                    derived.append(daily_records(stage,path,arm,seed))
                    runtime.append(dict(period=stage.name,arm=arm,seed=seed,alpha=alpha,parameters=summary['parameters'],
                        training_seconds=summary['training_seconds'],peak_cuda_allocated_bytes=summary['peak_cuda_allocated_bytes'],
                        inference_seconds=pred['inference_seconds'],milliseconds_per_day=pred['milliseconds_per_day']))
            require(len(set(initial))==1,'Paired full initialization differs')
            pairs.append(dict(period=stage.name,seed=seed,initial_model_sha256=initial[0],identical=True))
        if action!='train':
            build(stage,out/'predictions')
            for baseline in ('uniform','static','recent10'):
                derived.append(daily_records(stage,out/'predictions'/f'{stage.name}_{baseline}.npz',baseline,-1))
    training_audit(out);table(out,'paired_initialization',pairs)
    if action=='train':
        print('TRAINING COMPLETE. Use the same settings and action report.',flush=True);return
    if formal:
        table(out,'runtime',runtime)
        daily,summary=evaluate(formal,out,seeds);paired_intervals(daily,out,bootstrap)
        frame=pd.concat(derived,ignore_index=True);table(out,'daily_derived_fields',frame)
        table(out,'daily_grade_summary',summarize_records(frame));paired_day_intervals(frame,out,bootstrap)
        table(out,'daily_total_energy_summary',summarize_energy_records(frame))
        paired_energy_intervals(frame,out,bootstrap)
    generate(out,formal,settings,profile,seeds,selection,figures)
    for path,value in fingerprints.items():require(sha(path)==value,'Input changed during run: '+path)
    require(code_identity()==protocol['code'],'Implementation changed during run')
    dump(out/'invocation.json',dict(seconds=time.perf_counter()-started,environment=environment(device),
        synthetic=profile=='synthetic',source_hashes_verified=True,selected_alpha=selection['alpha']))
    for name in ('FAILED.json','INTERRUPTED.json'):(out/name).unlink(missing_ok=True)
    archive(out)
    finish(out,['total_energy_results.zip','ARCHIVE_MANIFEST.json','protocol.json','selection/selection.json'],
           profile=profile,planned_fits=4+2*len(formal)*len(seeds))
    print('COMPLETE:',out/'total_energy_results.zip',flush=True)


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
    require(args.epochs>0 and args.batch_size>0 and args.threads>0,'Positive settings required')
    profile='synthetic' if args.synthetic else args.profile
    settings=dict(DEFAULTS,epochs=args.epochs,batch_size=args.batch_size,threads=args.threads)
    seeds=[42,43,44] if profile=='full' else [42]
    out=safe_output(args.output or args.project/'output_6306_total_energy_v1'/profile,args.project)
    with lock(out,args.clear_lock):
        try:
            with tempfile.TemporaryDirectory(prefix='total_energy_prepare_') as temp:
                try:
                    if args.synthetic:
                        from .synthetic import make_stages
                        stages=make_stages();fingerprints={}
                        dump(Path(temp)/'SYNTHETIC_ONLY.json',dict(warning='NOT REAL MINE DATA OR SCIENTIFIC RESULTS'))
                    else:
                        from ._base.data import prepare
                        names=['DEV'] if profile=='pilot' else ['DEV','A','B']
                        stages,fingerprints=prepare(args.project,profile,Path(temp),args.source_run,args.reports,period_names=names)
                except BaseException as exc:
                    failure=out.parent/(out.name+'_preparation_failure_'+str(time.time_ns()))
                    shutil.copytree(temp,failure)
                    dump(failure/'FAILED.json',dict(error=repr(exc),traceback=traceback.format_exc(),
                        advice='Inspect source verification and Z audit; no silent clipping or missing-day imputation.'))
                    shutil.make_archive(str(failure),'zip',failure)
                    print('Preparation diagnostics saved:',str(failure)+'.zip',flush=True);raise
                spec=dict(version=1,experiment='daily_xyz_coupled_total_energy',profile=profile,settings=settings,seeds=seeds,
                    code=code_identity(),inputs=fingerprints,device=args.device,figures=not args.no_figures,
                    architecture='unchanged coupled Network; no classification head',
                    objective='original count+energy loss + alpha*normalized daily cross-band total-energy Tweedie mean deviance',
                    auxiliary_scale='sum physical joules over bands and XYZ first; divide by own training mean daily energy, floor 1 J',
                    alpha_candidates=[0,.1,.3,1.],selection_seed=42,
                    selection='last 20% of A training target dates; 10-day purge; positive alpha by minimum validation daily total-energy Tweedie deviance',
                    checkpoint='fixed final epoch; no A/B selection; same seeds and batch order for paired arms',
                    primary_metric='daily cross-band total-energy Tweedie mean deviance in sqrt(J); report A/B separately and pooled',
                    secondary='daily total-energy MAE/RMSE/bias/aggregate ratio, all grade recalls, high-day AP, count/energy field scores and XYZ physical-volume coverage',
                    thresholds_J=[1000,10000,100000],scales=[1,2,4,'day'],
                    stage_splits={s.name:dict(train=s.train.tolist(),evaluation=s.evaluation.tolist(),z_edges=s.z_edges.tolist()) for s in stages},
                    interpretation='total-energy auxiliary is a mean score, not a full energy likelihood; Poisson grade probabilities are diagnostics only',
                    evaluation_status='synthetic_only' if args.synthetic else 'exploratory; A/B previously inspected')
                setup(out,spec)
                if args.action!='report' and verified(out):
                    print('Already complete and verified:',out/'total_energy_results.zip');return
                shutil.copytree(temp,out/'audit',dirs_exist_ok=True)
            fits=4+2*(len(stages)-1)*len(seeds)
            print(f'Profile {profile}: {fits} fits x {settings["epochs"]} epochs.',flush=True)
            if args.action=='audit':
                print('AUDIT COMPLETE; no training:',out/'audit');return
            execute(stages,out,settings,seeds,args.device,profile,fingerprints,args.action,not args.no_figures,
                    bootstrap=100 if args.synthetic else 2000)
        except BaseException as exc:
            if (out/'protocol.json').exists():
                dump(out/('INTERRUPTED.json' if isinstance(exc,KeyboardInterrupt) else 'FAILED.json'),
                    dict(error=repr(exc),traceback=traceback.format_exc(),resume='Fix the cause; rerun identical command. Do not delete protocol.json.'))
            raise


if __name__=='__main__':main()
