"""Read existing experiment caches; write missing DEV fits only to the NEW run."""
from pathlib import Path
import numpy as np
from ._base.utils import require,read_json,sha,digest,dump,verified
from ._base.train import fit,predict
from ._base.loss import normalizers
from ._base.baselines import build

DEFAULT_ROOTS=dict(count='output_6306_count_energy_v1/full',
                  fields='output_6306_derived_fields_v1/full_voxel',
                  grade='output_6306_derived_grade_v1/full',energy='output_6306_total_energy_v1/full')
REFERENCES=('uniform','static','recent10')
METHODS=('count_fixed','energy_only','independent','base','voxel_total_count','voxel_total_energy',
         'voxel_high_occupancy','voxel_max_grade','daily_grade','daily_energy')+REFERENCES

def plan_sources(roots, seeds=(42,43,44)):
    roots={k:Path(v).resolve() for k,v in roots.items()}; plans=[]
    for key,root in roots.items():
        require((root/'protocol.json').exists(),f'Missing {key} run: {root}; pass --{key}-run PATH')
    fsel=read_json(roots['fields']/'selection/selection.json')
    require(fsel['scope']=='voxel','Expected the existing full_voxel experiment')
    alphas={k:read_json(roots[k]/'selection/selection.json')['alpha'] for k in ('grade','energy')}
    for method in METHODS:
        if method in REFERENCES:continue
        key='fields' if method=='base' or method.startswith('voxel_') else (
            'grade' if method=='daily_grade' else 'energy' if method=='daily_energy' else 'count')
        root=roots[key]
        arm=method.removeprefix('voxel_')
        if method=='daily_grade':arm='coupled_grade'
        if method=='daily_energy':arm='coupled_total'
        if key=='count':dev=None
        elif key=='fields':dev='base' if method=='base' else fsel['choices'][arm]['positive_run']
        else:dev=f'alpha_{alphas[key]:g}_seed42'
        expected=dict(arm=method if key=='count' else 'coupled')
        if key=='fields':expected['weights']={} if method=='base' else {arm:fsel['choices'][arm]['best_positive_alpha']}
        if key in ('grade','energy'):expected['alpha']=alphas[key]
        plans.append(dict(method=method,period='DEV',seed=42,root=str(root),expected=expected,
                          model=str(root/'selection/models'/dev) if dev else None,
                          prediction=str(root/'selection/predictions'/(dev+'.npz')) if dev else None,
                          missing_dev=dev is None))
        for period in ('A','B'):
            for seed in seeds:
                name=f'{period}_{arm}_seed{seed}'
                plans.append(dict(method=method,period=period,seed=int(seed),root=str(root),expected=expected,
                                  model=str(root/'models'/name),prediction=str(root/'predictions'/(name+'.npz')),
                                  missing_dev=False))
    return plans

def inspect_sources(roots,plans):
    """Cheap preflight before preparing data/training. No silent model exclusions."""
    inventory=[]
    for r in plans:
        if r['missing_dev']:
            inventory.append(dict(**r,status='WILL_FIT_DEV_ONLY'));continue
        model=Path(r['model']); pred=Path(r['prediction'])
        require(verified(model),f'Missing/incomplete source model: {model}')
        cfg=read_json(model/'protocol.json')
        rootcfg=read_json(Path(r['root'])/'protocol.json')
        require(cfg['seed']==r['seed'] and cfg['period']==r['period'],f'Mislabeled source model: {model}')
        require(cfg['settings']==rootcfg['settings'],'Source model settings differ from experiment')
        for key,value in r['expected'].items():
            if key in ('weights','alpha') and rootcfg.get('synthetic_fixture'):continue
            require(cfg.get(key)==value,f'Source method configuration mismatch ({key}): {model}')
        if pred.exists():
            meta=read_json(pred.with_suffix('.json'))
            require(sha(pred)==meta['sha256'],f'Prediction hash mismatch: {pred}')
            require(meta['identity']['model_sha256']==sha(model/'model.pth'),f'Prediction/model mismatch: {pred}')
            status='REUSE'
        else:status='INFER_EXISTING_MODEL'
        inventory.append(dict(**r,status=status,model_sha256=sha(model/'model.pth')))
    settings=[]; source_records={}
    for key,root in roots.items():
        root=Path(root); cfg=read_json(root/'protocol.json'); settings.append(cfg['settings'])
        code=cfg['code']; pref='' if key=='count' else '_base/'
        for name in ('model.py','loss.py'):
            require(code.get(pref+name)==sha(Path(__file__).parent/'_base'/name),
                    f'Core {name} differs in {root}; do not mix changed model implementations')
        source_records[key]=dict(path=str(root),protocol_sha256=sha(root/'protocol.json'),
                                inputs=cfg.get('inputs',cfg.get('source_fingerprints',{})))
    require(all(s==settings[0] for s in settings),'Original experiments used different training settings')
    return inventory,settings[0],source_records

def check_stage_model(stage,cfg):
    require(cfg['train_ids']==stage.train.tolist() and cfg['eval_ids']==stage.evaluation.tolist(),
            'Training/evaluation IDs differ from reconstructed frozen stage')
    for key,value in stage.train_stats().items():
        np.testing.assert_allclose(value,cfg['stats'][key],rtol=1e-9,atol=1e-7,err_msg='Training statistics mismatch')

def load_prediction(path,stage):
    with np.load(path,allow_pickle=False) as z:
        require(np.array_equal(z['ids'],stage.evaluation),'Prediction IDs mismatch: '+str(path))
        require(np.array_equal(z['dates'].astype(str),stage.dates[stage.evaluation].astype(str)),
                'Prediction dates mismatch: '+str(path))
        result={k:z[k] for k in ('count','energy') if k in z}
    require('energy' in result,'Missing energy field')
    for k,x in result.items():
        require(x.shape==(len(stage.evaluation),3,*stage.volume.shape),'Unexpected '+k+' field shape')
        require(np.isfinite(x).all() and (x>=0).all(),'Invalid '+k+' values')
        require(np.all(x[:,:,stage.volume==0]==0),'Prediction has mass outside physical domain')
    return result

def materialize(plans,stages,out,settings,device,protocol_id,report_only=False):
    stages={s.name:s for s in stages}; registry=[]; norms=None
    for r in plans:
        stage=stages[r['period']]; method=r['method']; row=dict(r)
        print('SOURCE',r['period'],method,r['seed'],flush=True)
        if r['missing_dev']:
            model=out/'missing_dev/models'/method; path=out/'missing_dev/predictions'/(method+'.npz')
            if report_only:require(verified(model),'Report requires completed missing-DEV fit: '+str(model))
            else:
                if norms is None:norms=normalizers(stage,stage.train_stats())
                fit(model,stage,stage.train_stats(),norms,method,42,settings,device,protocol_id)
            cfg=read_json(model/'protocol.json');check_stage_model(stage,cfg)
            if report_only:require(path.exists(),'Report cannot generate missing predictions')
            else:predict(model,stage,stage.evaluation,device,path)
        else:
            model=Path(r['model']);path=Path(r['prediction']);cfg=read_json(model/'protocol.json')
            check_stage_model(stage,cfg)
            if not path.exists():
                path=out/'inferred'/f"{r['period']}_{method}_seed{r['seed']}.npz"
                if report_only:require(path.exists(),'Report cannot infer missing predictions')
                else:predict(model,stage,stage.evaluation,device,path)
        meta=read_json(path.with_suffix('.json'))
        require(sha(path)==meta['sha256'],'Changed prediction cache: '+str(path))
        require(meta['identity']['ids']==stage.evaluation.tolist(),'Prediction metadata IDs mismatch')
        require(meta['identity']['protocol_id']==cfg['protocol_id'] and
                meta['identity']['model_sha256']==sha(model/'model.pth'),'Prediction provenance mismatch')
        row.update(model=str(model),prediction=str(path),sha256=sha(path));registry.append(row)
    for stage in stages.values():
        dest=out/'references'; stamp=dest/(stage.name+'_identity.json')
        identity=dict(protocol_id=protocol_id,period=stage.name,ids=stage.evaluation.tolist())
        if stamp.exists():require(read_json(stamp)==identity,'Reference identity mismatch')
        else:
            require(not report_only,'Missing reference predictions');build(stage,dest);dump(stamp,identity)
        for method in REFERENCES:
            path=dest/f'{stage.name}_{method}.npz'
            require(sha(path)==read_json(path.with_suffix('.json'))['sha256'],'Reference cache changed')
            registry.append(dict(method=method,period=stage.name,seed=-1,prediction=str(path),sha256=sha(path)))
    return registry
