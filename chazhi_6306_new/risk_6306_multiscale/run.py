"""Fixed multiresolution evaluation + paired six-view training (12 new fits)."""
import argparse
from pathlib import Path
import traceback
import sys
from ._engine._compat.adapter import read, dump, sha, resolve, DEFAULTS

HERE=Path(__file__).resolve().parent


def package_check():
    code=read(HERE/'manifest.json')
    for name,digest in code.items():
        if sha(HERE/name)!=digest:raise ValueError('Packaged source changed: '+name)
    return code


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='audit',choices=['check','smoke','audit','frozen','train','all','report','pack'])
    p.add_argument('--project',type=Path,default=HERE.parent)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--clear-lock',action='store_true')
    for name in DEFAULTS:p.add_argument('--'+name,type=Path)
    p.add_argument('--intraday',type=Path,default=Path('output_6306_intraday_v1/session_main'))
    p.add_argument('--joint-eval',type=Path,default=Path('output_6306_joint_eval_v1/session_main'))
    return p


def finalize_phase(out, phase):
    from ._engine._compat._frozen.common import completed, finish
    from .report import aggregate
    folder=out/phase
    if not completed(folder):
        aggregate(folder)
        finish(folder,stage=phase)


def run_frozen(ctx,tasks,extras,settings,device,paths,out):
    from .source import frozen_field
    from ._engine.features import attach
    from ._engine._compat._frozen.common import setup, completed, finish
    from .evaluation import evaluate_task
    folder=out/'frozen';setup(folder,dict(root_protocol_sha256=sha(out/'protocol.json'),stage='frozen'))
    if completed(folder):return
    for task in tasks:
        name=f"{task['period']}_seed{task['seed']}";dest=folder/'tasks'/name
        stage=attach(task['stage'],extras[task['period']])
        fields={};provenance={}
        for arm in ('projection','direct4d','intraday'):
            fields[arm],provenance[arm]=frozen_field(task,arm,stage,settings,device,paths,out/'field_cache')
        setup(dest,dict(task=name,root_protocol_sha256=sha(out/'protocol.json'),fields=provenance))
        if not completed(dest):
            evaluate_task(ctx,task,fields,dest);finish(dest,new_training_runs=0)
        del fields
    finalize_phase(out,'frozen')


def run_training(ctx,tasks,extras,normalizers,settings,device,out):
    import pandas as pd
    from ._engine.features import attach
    from .training import train,predict
    from .evaluation import evaluate_task
    from ._engine._compat._frozen.common import setup, completed, finish, require
    folder=out/'training';setup(folder,dict(root_protocol_sha256=sha(out/'protocol.json'),stage='training'))
    if completed(folder):return
    for task in tasks:
        name=f"{task['period']}_seed{task['seed']}";dest=folder/'tasks'/name
        setup(dest,dict(task=name,root_protocol_sha256=sha(out/'protocol.json')))
        if completed(dest):continue
        stage=attach(task['stage'],extras[task['period']]);fields={};configs={};logs={}
        for arm in ('fine','multiscale'):
            model=out/'models'/f'{name}_{arm}'
            configs[arm]=train(model,task,stage,settings,normalizers[task['period']],device,arm,
                dict(protocol_sha256=sha(out/'protocol.json'),
                     inputs_sha256=sha(out/f"input_audit_{task['period']}.json")))
            logs[arm]=pd.read_csv(model/'loss_log.csv')
            fields[arm]=predict(model/'last_model.pth',task,stage,settings,device,out/'field_cache'/f'{name}_{arm}.npy')
        require(configs['fine']['initial_state_sha256']==configs['multiscale']['initial_state_sha256'],'Paired initialization differs')
        require(configs['fine']['parameters']==configs['multiscale']['parameters'],'Paired capacity differs')
        require(logs['fine'].batch_order_sha256.tolist()==logs['multiscale'].batch_order_sha256.tolist(),'Paired batches differ')
        dump(dest/'pair_audit.json',dict(initial_state_sha256=configs['fine']['initial_state_sha256'],
            parameters_each=configs['fine']['parameters'],same_batch_order=True,
            same_inputs=True,same_epochs=True,sole_changed_factor='supervision objective',
            both_arms_have_exact_aggregation_coherence=True))
        evaluate_task(ctx,task,fields,dest);del fields
        finish(dest,new_training_runs=2)
    finalize_phase(out,'training')


def main(argv=None):
    args=parser().parse_args(argv);code=package_check()
    if args.action=='check':
        import unittest
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(HERE/'tests'),top_level_dir=str(HERE.parent)))
        if not result.wasSuccessful():raise SystemExit(1)
        return
    if args.action=='smoke':
        from .synthetic import smoke
        out=(args.output or HERE.parent/'output_6306_multiscale_smoke').resolve()
        smoke(out);return
    import numpy as np
    import torch
    from .source import load,verify_intraday
    from .scales import SCALES,describe,fit_normalizers
    from ._engine.features import prepare_intraday
    from ._engine._compat._frozen.common import safe_output,exclusive,setup,completed,finish,require,environment,verify
    from .report import archive
    project=args.project.resolve();paths=resolve(project,vars(args))
    for k in ('intraday','joint_eval'):
        v=getattr(args,k);paths[k]=(v if v.is_absolute() else project/v).resolve()
    out=(args.output or project/'output_6306_multiscale_v1'/'session_main').resolve()
    protected=[HERE,*[p if p.is_dir() else p.parent for p in paths.values()]]
    protected += [p for p in project.glob('output_6306_*') if p.name!='output_6306_multiscale_v1']
    safe_output(out,project,protected)
    with exclusive(out,args.clear_lock):
        owned=False
        try:
            if args.action in ('report','pack'):
                require((out/'protocol.json').exists(),'No run found')
                require(read(out/'protocol.json')['implementation']==code,'Report implementation differs from run')
                if (out/'completed.json').exists():
                    require(completed(out),'Incomplete output');print('Already complete:',out/'multiscale_results.zip');return
                if args.action=='report':
                    for phase in ('frozen','training'):
                        if (out/phase/'tasks').exists():finalize_phase(out,phase)
                phases=[p for p in ('frozen','training') if completed(out/p)]
                require(phases,'No completed phase to package; complete evaluation first')
                print('RESULT:',archive(out,phases));return
            print('Verify rotated data, completed runs and pinned model interfaces...',flush=True)
            ctx,protocol,tasks,hashes=load(project,paths,args.device)
            settings=protocol['settings']
            require(settings==dict(epochs=15,hidden=16,batch_size=16,lr=.001,weight_decay=.0001,threads=4),'Fixed recipe changed')
            require(sorted((t['period'],t['seed']) for t in tasks)==[(p,s) for p in ('A','B') for s in (42,43,44)],'Expected A/B x 3 seeds')
            intraday_hashes=verify_intraday(paths['intraday'],tasks,settings,hashes)
            hashes={**hashes,**intraday_hashes}
            spec=dict(version=1,task='multiresolution_joint_count_prediction',synthetic=False,
                implementation=code,paths={k:str(v) for k,v in paths.items()},sources=hashes,
                settings=settings,environment=environment(args.device),scales=[dict(s,factors=list(s['factors'])) for s in SCALES],
                source_labels={t['period']:t['joint'].digest for t in tasks},
                inputs='six historical projections plus unchanged causal mining auxiliary inputs',
                forecast_horizon_hours=24,timezone='Asia/Shanghai',history_days=10,threshold_J=1e5,
                arms=['fine','multiscale'],planned_new_fits=12,loss_weights=dict(fine=1.,multiscale_fine=.5,multiscale_coarse_total=.5),
                primary_contrast='multiscale minus fine on the same six-view network',
                primary_metrics=['same_scale_joint_information_gain','same_scale_poisson_nll','time_given_xyz_conditional_nll'],
                study_status='exploratory_previously_viewed_A_B',selection='none; fixed scales, weights and final epoch',
                probability_assumption='Poisson working model; coherent means alone do not validate the full distribution')
            setup(out,spec)
            owned=True
            if completed(out):print('Already complete:',out/'multiscale_results.zip');return
            torch.set_num_threads(settings['threads'])
            extras={};normalizers={};periods=[]
            for period in ('A','B'):
                t=next(t for t in tasks if t['period']==period)
                e,audit=prepare_intraday(ctx,t['stage'],t['train'])
                # Frozen scaler: compare against the completed intraday experiment.
                old=read(paths['intraday']/f'input_audit_{period}.json')
                require(audit==old,'Historical intraday preprocessing no longer reproduces original run')
                extras[period]=e['intraday'];del e
                normalizers[period]=fit_normalizers(t['joint'],t['train'],t['stage']['area'])
                dump(out/f'input_audit_{period}.json',audit)
                dump(out/f'normalizers_{period}.json',normalizers[period])
                geometry=describe(t['stage']);dump(out/f'scale_geometry_{period}.json',geometry)
                sel=np.isin(t['joint'].coordinates[:,0],t['ev'])
                periods.append(dict(period=period,train_days=len(t['train']),evaluation_days=len(t['ev']),
                    events=int(t['joint'].counts[sel].sum()),joint_shape=list(t['joint'].shape),
                    label_sha256=t['joint'].digest,scales=len(geometry)))
            dump(out/'audit.json',dict(periods=periods,source_identity=ctx['source_identity'],planned_new_fits=12,
                frozen_evaluation_new_fits=0,space_factors_ZYX=[[1,1,1],[1,2,2],[2,4,4]],time_resolutions_hours=[6,12,24],
                count_conservation='exact sum; no interpolation',causality='target D reads only D-10 ... D-1',
                evaluation_status='exploratory; no new independent high-energy events'))
            if args.action=='audit':print('AUDIT COMPLETE. No training and no forward inference.');return
            run_frozen(ctx,tasks,extras,settings,args.device,paths,out)
            from .report import archive
            archive(out,['frozen'])
            if args.action in ('all','train'):
                run_training(ctx,tasks,extras,normalizers,settings,args.device,out)
            verify(Path('/'),hashes);package_check()
            for name in ('FAILED.json','INTERRUPTED.json'):(out/name).unlink(missing_ok=True)
            full=args.action in ('all','train')
            dump(out/'runtime.json',dict(planned_new_fits=12,completed_new_fits=12 if full else 0,
                source_files_unchanged=True,python=sys.version,environment=environment(args.device)))
            result=archive(out)
            if full:finish(out,new_training_runs=12)
            print('COMPLETE. Return:',result,flush=True)
        except KeyboardInterrupt:
            if owned and not (out/'completed.json').exists():dump(out/'INTERRUPTED.json',dict(resume='Repeat the identical command; verified completed epochs/tasks are reused.'))
            raise
        except Exception as exc:
            if owned and not (out/'completed.json').exists():dump(out/'FAILED.json',dict(error=repr(exc),traceback=traceback.format_exc()))
            raise


if __name__=='__main__':main()
