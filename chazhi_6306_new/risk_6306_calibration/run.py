"""python -m risk_6306_calibration.run --project PROJECT --device cuda"""
import argparse
from pathlib import Path
import sys
import tempfile
import shutil
import traceback
import numpy as np
import torch
from ._base.utils import require,read_json,dump,table,sha,digest,setup,verified,finish,lock,safe_output,save_npz
from ._base.data import prepare
from ._base.loss import normalizers
from .sources import DEFAULT_ROOTS,plan_sources,inspect_sources,materialize,load_prediction
from .calibration import fit_calibration,transform,totals,budget_threshold,invariance
from .evaluation import evaluate_one,depth_audit,TIME_BUDGETS
from .report import create_report,archive

def parser():
    p=argparse.ArgumentParser(description='6306 frozen-DEV calibration and fixed-budget decision evaluation')
    p.add_argument('--project',type=Path,default=Path(__file__).resolve().parent.parent)
    p.add_argument('--output',type=Path)
    p.add_argument('--source-run',type=Path);p.add_argument('--reports',type=Path)
    for name in DEFAULT_ROOTS:p.add_argument('--'+name+'-run',type=Path)
    p.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    p.add_argument('--mode',default='run',choices=['run','audit','report','status'])
    p.add_argument('--bootstrap-repeats',type=int,default=2000)
    p.add_argument('--clear-lock',action='store_true')
    p.add_argument('--save-fields',action='store_true',help='Also save calibrated per-voxel NPZ (can require several GB)')
    p.add_argument('--synthetic',action='store_true',help='TEST ONLY; never mining evidence')
    return p

def code_identity():
    root=Path(__file__).parent
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*.py'))}

def finish_run(out):
    names=[p.relative_to(out).as_posix() for p in sorted(out.rglob('*')) if p.is_file()
           and p!=out/'completed.json' and p.name not in ('STATUS.json','FAILED.json')
           and not p.name.endswith('.pending')]
    finish(out,names)

def evaluate_registry(stages,registry,out,protocol_id,report_only=False,save_fields=False):
    by_stage={s.name:s for s in stages};dev=by_stage['DEV'];norms=normalizers(dev,dev.train_stats())
    yc,ye=dev.targets(dev.evaluation)
    methods=list(dict.fromkeys(r['method'] for r in registry))
    for method in methods:
        print('CALIBRATION',method,flush=True)
        dr=next(r for r in registry if r['method']==method and r['period']=='DEV')
        dp=load_prediction(dr['prediction'],dev)
        coef_file=out/'calibration'/(method+'.json')
        identity=dict(protocol_id=protocol_id,DEV_prediction_sha256=dr['sha256'],DEV_seed=dr['seed'])
        if coef_file.exists():
            coef=read_json(coef_file)
            require(coef['identity']==identity,'Changed calibration input')
            require(read_json(coef_file.with_suffix('.sha.json'))['sha256']==sha(coef_file),'Calibration coefficients changed')
        else:
            require(not report_only,'Report cannot fit missing calibration')
            coef=fit_calibration(dp,yc,ye,dev.dates[dev.evaluation],norms);coef['identity']=identity
            dump(coef_file,coef);dump(coef_file.with_suffix('.sha.json'),dict(sha256=sha(coef_file)))
        variants=['raw','calibrated']+(['projected'] if method=='independent' else [])
        thresholds={};threshold_rows=[]
        raw_scores=totals(dp['count'])[:,2] if 'count' in dp else None
        for variant in variants:
            d=dp if variant=='raw' else transform(dp,coef['a'] if variant=='calibrated' else [1]*3,
                                               coef['b'] if variant=='calibrated' else [1]*3)
            thresholds[variant]={}
            if 'count' in d:
                factor=coef['a'][2] if variant=='calibrated' else 1.
                score=raw_scores*factor
                for b in TIME_BUDGETS:
                    raw_threshold=budget_threshold(raw_scores,b)
                    threshold=raw_threshold*factor;thresholds[variant][str(b)]=threshold
                    thresholds[variant]['raw_'+str(b)]=raw_threshold
                    threshold_rows.append(dict(method=method,variant=variant,DEV_budget=b,threshold_lambda3=threshold,
                         DEV_days=len(score),DEV_alarm_days=int((score>threshold).sum()),
                         DEV_start=str(dev.dates[dev.evaluation[0]]),DEV_end=str(dev.dates[dev.evaluation[-1]]),
                         threshold_rule='strict >; ties not alerted; derived from DEV predictions only'))
        table(out/'thresholds',method,threshold_rows)
        del dp
        for record in registry:
            if record['method']!=method or record['period']=='DEV':continue
            stage=by_stage[record['period']];raw=None
            for variant in variants:
                ident=dict(period=stage.name,method=method,variant=variant,seed=record['seed'])
                folder=out/'evaluations'/f"{stage.name}_{method}_{variant}_seed{record['seed']}"
                spec=dict(identity=ident,protocol_id=protocol_id,source_sha256=record['sha256'],
                          calibration_sha256=sha(coef_file),thresholds=thresholds[variant])
                setup(folder,spec)
                if verified(folder):
                    print('REUSE EVALUATION',folder.name,flush=True);continue
                require(not report_only,'Report requires completed evaluation: '+str(folder))
                if raw is None:raw=load_prediction(record['prediction'],stage)
                pred=raw if variant=='raw' else transform(raw,coef['a'] if variant=='calibrated' else [1]*3,
                                                         coef['b'] if variant=='calibrated' else [1]*3)
                inv=invariance(raw,pred,stage.volume)
                day,event,structure,ap=evaluate_one(stage,pred,raw,ident,thresholds[variant])
                if variant!='raw' and structure:
                    require(all(r['lower_violations']==r['upper_violations']==r['zero_count_positive_energy']==0 for r in structure),
                            'Calibrated output violates physical band bounds')
                # Temporal decisions must also remain unchanged under constant band-3 scaling.
                if variant!='raw' and 'count' in raw:
                    raw_score=totals(raw['count'])[:,2]
                    for b in TIME_BUDGETS:
                        require(np.array_equal(raw_score>thresholds['raw'][str(b)],day[f'alert_{b:g}'].to_numpy().astype(bool)),
                                'Temporal decision changed under scalar calibration; inspect floating-point threshold ties')
                table(folder,'daily',day);table(folder,'events',event);table(folder,'structure',structure);table(folder,'ap',ap)
                dump(folder/'invariance.json',dict(**ident,**inv))
                names=['protocol.json','daily.csv','events.csv','structure.csv','ap.csv','invariance.json']
                if save_fields and variant=='calibrated':
                    save_npz(folder/'fields.npz',ids=stage.evaluation,dates=stage.dates[stage.evaluation],**pred)
                    names.append('fields.npz')
                finish(folder,names)
                dump(out/'STATUS.json',dict(status='running',last_completed=folder.name))
                print('EVALUATED',folder.name,flush=True)
                del pred
            del raw

def run(args):
    project=args.project.resolve()
    output=args.output or project/('output_6306_calibration_synthetic_v1' if args.synthetic else 'output_6306_calibration_v1')/'full'
    out=safe_output(output,project)
    if args.mode=='status':
        for name in ('STATUS.json','FAILED.json','SUMMARY.json'):
            if (out/name).exists():print(name,read_json(out/name))
        return out
    if args.mode=='report':
        with lock(out,args.clear_lock):
            require(verified(out),'Report mode requires a completed experiment; use run to resume an interrupted one')
            create_report(out,args.bootstrap_repeats);archive(out)
            finish_run(out)
        print('REPORT',out/'REPORT.html',flush=True);return out
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device
    require(device!='cuda' or torch.cuda.is_available(),'CUDA unavailable; activate env2 or explicitly use --device cpu')
    require(args.bootstrap_repeats>=100,'At least 100 bootstrap repeats (default 2000)')
    if args.synthetic:
        from .synthetic_sources import make_sources
        roots,synthetic_stages=make_sources(project/'calibration_synthetic_sources')
        seeds=(42,)
    else:
        roots={k:(getattr(args,k+'_run') or project/v).resolve() for k,v in DEFAULT_ROOTS.items()};seeds=(42,43,44)
    for root in roots.values():
        require(out!=root and root not in out.parents and out not in root.parents,'New output overlaps original experiment')
    plans=plan_sources(roots,seeds);inventory,settings,sources=inspect_sources(roots,plans)
    if args.mode=='audit':
        audit=out.parent/(out.name+'_preflight')
        table(audit,'source_inventory',inventory);dump(audit/'preflight.json',dict(sources=sources,settings=settings,
            extra_DEV_fits=3,expected_formal_refits=0,status='source caches verified; data/stage validation runs in full mode'))
        print('PREFLIGHT',audit,flush=True);return audit
    with lock(out,args.clear_lock):
        accepted_output=False
        try:
            with tempfile.TemporaryDirectory(prefix='calibration_audit_') as temp:
                temp=Path(temp)
                if args.synthetic:
                    stages=synthetic_stages;fingerprints={'synthetic':'not_real_mine_data'}
                else:
                    stages,fingerprints=prepare(project,'full',temp,args.source_run,args.reports,period_names=['DEV','A','B'])
                    for name,record in sources.items():
                        require(set(fingerprints.values()).issubset(set(record['inputs'].values())),
                                'Source input fingerprints differ from '+name+' experiment')
                protocol=dict(version=1,experiment='frozen_DEV_calibration_and_decision_audit',synthetic=args.synthetic,
                    code=code_identity(),sources=sources,inputs=fingerprints,settings=settings,seeds=list(seeds),device=device,
                    save_fields=args.save_fields,calibration=dict(fit_fraction=.7,gammas=[0,.25,.5,1],bounds=[.1,10],
                        count_pseudo_days=20,seed=42),time_budgets=list(TIME_BUDGETS),
                    stages={s.name:dict(train=s.train.tolist(),evaluation=s.evaluation.tolist(),
                        volume_digest=digest(s.volume),z_edges=s.z_edges.tolist()) for s in stages})
                setup(out,protocol);accepted_output=True;protocol_id=digest(protocol)
                if verified(out):
                    print('Already complete:',out/'REPORT.html',flush=True);return out
                shutil.copytree(temp,out/'audit',dirs_exist_ok=True)
            table(out,'source_inventory',inventory)
            table(out/'audit','depth_events',__import__('pandas').concat([depth_audit(s) for s in stages if s.name!='DEV'],ignore_index=True))
            for s in stages:
                dump(out/'audit'/(s.name+'_geometry.json'),dict(x_edges=s.x_edges,y_edges=s.y_edges,z_edges=s.z_edges,
                    volume_m3=s.volume,coordinates='Already rotated X=advance,Y=transverse. Original polygon mask retained.'))
            registry=materialize(plans,stages,out,settings,device,protocol_id)
            if (out/'registry.json').exists():require(read_json(out/'registry.json')==registry,'Prediction registry changed')
            else:dump(out/'registry.json',registry)
            evaluate_registry(stages,registry,out,protocol_id,save_fields=args.save_fields)
            create_report(out,args.bootstrap_repeats);archive(out)
            (out/'FAILED.json').unlink(missing_ok=True)
            dump(out/'STATUS.json',dict(status='complete',report=str(out/'REPORT.html'),archive=str(out/'calibration_results.zip')))
            finish_run(out)
            print('COMPLETE',out/'REPORT.html',flush=True)
            return out
        except Exception as exc:
            # Do not write into unrelated output if immutable setup itself failed.
            if accepted_output:
                dump(out/'FAILED.json',dict(error=str(exc),traceback=traceback.format_exc(),
                    action='Resolve the reported issue; rerun exactly the same command. Do not delete original experiments.'))
            raise

def main():
    args=parser().parse_args();run(args)

if __name__=='__main__':main()
