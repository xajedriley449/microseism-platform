"""Fixed intraday-input ablation; two new arms x A/B x three seeds = 12 fits."""
import argparse
from pathlib import Path
import sys
import traceback
from ._compat.adapter import read,dump,sha,resolve,DEFAULTS

HERE=Path(__file__).resolve().parent


def package_check():
    code=read(HERE/'manifest.json')
    for n,h in code.items():
        if sha(HERE/n)!=h:raise ValueError('Package changed: '+n)
    return code


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='audit',choices=['check','audit','run'])
    p.add_argument('--project',type=Path,default=HERE.parent)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--clear-lock',action='store_true')
    for name in DEFAULTS:p.add_argument('--'+name,type=Path)
    args=p.parse_args(argv);code=package_check()
    if args.action=='check':
        import unittest
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(HERE/'tests'),top_level_dir=str(HERE.parent)))
        if not result.wasSuccessful():raise SystemExit(1)
        return
    import numpy as np
    import torch
    from ._compat.adapter import load,infer,event_table
    from ._compat._frozen.common import safe_output,exclusive,setup,completed,finish,verify,environment,require
    from .features import prepare_intraday,attach,array_digest
    from .training import train,predict
    from ._compat.evaluate import evaluate_task
    from .report import aggregate,extra_outputs,input_preview,archive
    project=args.project.resolve();paths=resolve(project,vars(args))
    out=(args.output or project/'output_6306_intraday_v1'/'session_main').resolve()
    protected=[HERE,*[v if v.is_dir() else v.parent for v in paths.values()]]
    protected += [p for p in project.glob('output_6306_*') if p.name!='output_6306_intraday_v1']
    safe_output(out,project,protected)
    print('Check pinned sources; new training will occur only with action run.',flush=True)
    with exclusive(out,args.clear_lock):
        try:
            ctx,protocol,tasks,hashes=load(project,paths,args.device)
            settings=protocol['settings']
            require(settings==dict(epochs=15,hidden=16,batch_size=16,lr=.001,weight_decay=.0001,threads=4),'Fixed training recipe changed')
            require(len(tasks)==6 and sorted({(t['period'],t['seed']) for t in tasks})==[(p,s) for p in ('A','B') for s in (42,43,44)],'Expected six paired tasks')
            require(all(list(t['weights'])==[.3,.3] for t in tasks),'Expected frozen spatial/temporal weights 0.3/0.3')
            spec=dict(version=1,task='historical_intraday_input_ablation',
                      paths={k:str(v) for k,v in paths.items()},implementation=code,sources=hashes,
                      environment=environment(args.device),settings=settings,supervision='original_six_projection',
                      arms=['spatial_frozen','clock_flat','intraday'],new_fits=12,threshold_J=1e5,
                      primary_contrast='intraday minus clock_flat',primary_metric='time_conditional_nll',
                      secondary_metrics=['joint_conditional_nll','time_given_xyz_conditional_nll','time_top1_recall','xyz_conditional_nll'],
                      study_status='exploratory_previously_viewed_A_B',selection='none; fixed original settings and final epoch',
                      budgets=[.01,.025,.05,.1,.2])
            setup(out,spec)
            if completed(out):print('Already complete:',out/'intraday_results.zip');return
            torch.set_num_threads(settings['threads'])
            extras={};audits={};periods=[]
            for period in ('A','B'):
                task=next(t for t in tasks if t['period']==period)
                print('Prepare timestamp-preserving inputs:',period,flush=True)
                extras[period],audits[period]=prepare_intraday(ctx,task['stage'],task['train'])
                dump(out/f'input_audit_{period}.json',audits[period])
                e=event_table(ctx,task)
                periods.append(dict(period=period,train_days=len(task['train']),evaluation_days=len(task['ev']),
                    high_events=len(e),z_overflow_high_events=int(e.z_outside_train_bounds.sum()),
                    z_edges=task['stage']['audit']['z_edges'],time_edges_hours=[0,6,12,18,24],
                    label_sha256=task['joint'].digest,spatial_input_hashes={k:array_digest(v) for k,v in task['stage']['views'].items()}))
                input_preview(task,extras[period],out/f'input_preview_{period}.png')
            dump(out/'audit.json',dict(source_identity=ctx['source_identity'],periods=periods,
                planned_new_training_runs=12,baseline_reused_models=6,expected_metric_rows=126,
                same_z_edges_A_B=bool(np.array_equal(periods[0]['z_edges'],periods[1]['z_edges'])),
                input_history_days=10,clock_bins=4,timezone='Asia/Shanghai'))
            if args.action=='audit':print('AUDIT COMPLETE. No training or model inference. Run action run.');return
            for task in tasks:
                name=f"{task['period']}_seed{task['seed']}";folder=out/'tasks'/name
                setup(folder,dict(task=name,source_protocol_sha256=sha(out/'protocol.json')))
                if completed(folder):print('Reuse completed task:',name,flush=True);continue
                # Reconstruct the exact old checkpoint before accepting a baseline.
                print('Replay frozen spatial baseline:',name,flush=True)
                fields={}
                fields['spatial'],errors=infer(task,'projection',settings,args.device,out/'field_cache'/f'{name}_spatial.npy')
                dump(folder/'baseline_replay_errors.json',errors)
                configs={}
                for arm in ('clock_flat','intraday'):
                    stage=attach(task['stage'],extras[task['period']][arm])
                    modeldir=out/'models'/f'{name}_{arm}'
                    identity=dict(root_protocol_sha256=sha(out/'protocol.json'),input_audit_sha256=sha(out/f"input_audit_{task['period']}.json"))
                    configs[arm]=train(modeldir,task,stage,settings,args.device,arm,identity)
                    fields[arm]=predict(modeldir/'last_model.pth',task,stage,settings,args.device,out/'field_cache'/f'{name}_{arm}.npy')
                require(configs['clock_flat']['initial_state_sha256']==configs['intraday']['initial_state_sha256'],'New arms initial states differ')
                require(configs['clock_flat']['parameters']==configs['intraday']['parameters'],'New arms capacity differs')
                dump(folder/'pair_audit.json',dict(initial_state_sha256=configs['intraday']['initial_state_sha256'],parameters_each=configs['intraday']['parameters'],
                    base_parameters=task['old_config']['parameters'],
                    base_initial_state_sha256=configs['intraday']['base_initial_state_sha256'],same_training_recipe=True,trained_from_random_initialization=True))
                print('Evaluate T / XYZ / TXYZ and fixed-prior controls:',name,flush=True)
                evaluate_task(ctx,task,fields,folder);extra_outputs(ctx,task,fields,folder)
                del fields
                finish(folder,new_training_runs=2)
            aggregate(out)
            verify(Path('/'),hashes);package_check()
            dump(out/'runtime.json',dict(new_training_runs=12,baseline_models_replayed=6,source_files_unchanged=True,python=sys.version,environment=environment(args.device)))
            for n in ('FAILED.json','INTERRUPTED.json'):(out/n).unlink(missing_ok=True)
            archive(out);finish(out,new_training_runs=12)
            print('COMPLETE. Return:',out/'intraday_results.zip',flush=True)
        except KeyboardInterrupt:
            if (out/'protocol.json').exists():dump(out/'INTERRUPTED.json',dict(resume='Run the identical command; verified completed epochs/tasks are reused.'))
            raise
        except Exception as e:
            if (out/'protocol.json').exists():dump(out/'FAILED.json',dict(error=repr(e),traceback=traceback.format_exc()))
            raise


if __name__=='__main__':main()
