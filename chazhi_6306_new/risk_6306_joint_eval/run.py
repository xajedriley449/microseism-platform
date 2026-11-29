"""6306 fixed-coordinate localization evaluation; NEVER trains a model."""
import argparse
import sys
import traceback
from pathlib import Path
from .adapter import HERE,DEFAULTS,read,dump,sha,package_check,resolve,load,infer


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='audit',choices=['check','audit','run'])
    p.add_argument('--project',type=Path,default=HERE.parent)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    for name in DEFAULTS:p.add_argument('--'+name,type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--clear-lock',action='store_true')
    args=p.parse_args(argv)
    code=package_check()
    if args.action=='check':
        import unittest
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(HERE/'tests'),top_level_dir=str(HERE.parent)))
        if not result.wasSuccessful():raise SystemExit(1)
        return
    import numpy as np
    import torch
    from ._frozen.common import safe_output,exclusive,setup,completed,finish,verify,environment
    from .evaluate import evaluate_task
    from .report import aggregate,case_figures,archive
    project=args.project.resolve();paths=resolve(project,vars(args))
    out=(args.output or project/'output_6306_joint_eval_v1'/'session_main').resolve()
    safe_output(out,project,[HERE,*[v if v.is_dir() else v.parent for v in paths.values()]])
    print('NO TRAINING. Checking pinned source sessions and checkpoints...',flush=True)
    with exclusive(out,args.clear_lock):
        try:
            ctx,protocol,tasks,hashes=load(project,paths,args.device)
            spec=dict(version=1,task='frozen_model_TXYZ_localization',paths={k:str(v) for k,v in paths.items()},
                      implementation=code,sources=hashes,environment=environment(args.device),
                      budgets=[.01,.025,.05,.1,.2],ranking='expected_count_per_physical_measure',
                      fit_count=0,study_status='exploratory_reused_A_B',threshold_J=1e5)
            setup(out,spec)
            if completed(out):print('Already complete:',out/'joint_eval_results.zip');return
            audit=[]
            from .adapter import event_table
            for period in ('A','B'):
                t=next(t for t in tasks if t['period']==period);e=event_table(ctx,t)
                check_count=int(t['joint'].counts[np.isin(t['joint'].coordinates[:,0],t['ev'])].sum())
                if len(e)!=check_count:raise ValueError('Event list/count mismatch')
                audit.append(dict(period=period,train_days=len(t['train']),evaluation_days=len(t['ev']),
                                  high_events=check_count,z_overflow_high_events=int(e.z_outside_train_bounds.sum()),
                                  z_edges=t['stage']['audit']['z_edges'],time_edges_hours=t['stage']['audit']['time_bin_edges_hours'],
                                  physical_area_m2=float(t['stage']['area'].sum()),coordinate_frame='rotated local face-aligned X/Y, catalogue Z',
                                  labels_sha256=t['joint'].digest))
            dump(out/'audit.json',dict(new_training_runs=0,source_identity=ctx['source_identity'],periods=audit,
                 expected_tasks=6,expected_models=12,expected_metric_rows=84,old_predictions_must_replay=True,
                 interpretation='Daily rankings/conditional localization; no operational alarm threshold selected.'))
            if args.action=='audit':print('AUDIT COMPLETE. No inference/training. Run with action run.');return
            torch.set_num_threads(protocol['settings']['threads'])
            for t in tasks:
                name=f"{t['period']}_seed{t['seed']}";folder=out/'tasks'/name
                setup(folder,dict(task=name,source_protocol_sha256=sha(out/'protocol.json')))
                if completed(folder):print('Reuse evaluated task:',name,flush=True);continue
                fields={};errors={}
                for arm in ('projection','direct4d'):
                    print('Replay frozen weights:',name,arm,flush=True)
                    fields[arm],errors[arm]=infer(t,arm,protocol['settings'],args.device,out/'field_cache'/f'{name}_{arm}.npy')
                dump(folder/'replay_errors.json',errors)
                print('Evaluating XYZ / T / TXYZ:',name,flush=True)
                evaluate_task(ctx,t,fields,folder)
                case_figures(ctx,t,fields,folder/'event_cases')
                del fields
                finish(folder,new_training_runs=0)
            aggregate(out)
            verify(Path('/'),hashes);package_check()
            dump(out/'runtime.json',dict(new_training_runs=0,completed_models_replayed=12,source_files_unchanged=True,
                                         python=sys.version,environment=environment(args.device)))
            for n in ('FAILED.json','INTERRUPTED.json'):(out/n).unlink(missing_ok=True)
            archive(out);finish(out,new_training_runs=0)
            print('COMPLETE. Return:',out/'joint_eval_results.zip',flush=True)
        except KeyboardInterrupt:
            if (out/'protocol.json').exists():dump(out/'INTERRUPTED.json',{'resume':'Run the identical command. Completed tasks and verified fields are reused.'})
            raise
        except Exception as e:
            if (out/'protocol.json').exists():dump(out/'FAILED.json',dict(error=repr(e),traceback=traceback.format_exc()))
            raise

if __name__=='__main__':main()
