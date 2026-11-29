"""Choose a positive alpha only on a purged pre-2023 validation block."""
from pathlib import Path
import numpy as np
from ._base.loss import normalizers
from .train import fit, predict
from .diagnostics import daily_records, summarize
from .utils import require, verified, read_json, table, dump, finish, sha

ALPHAS=(0.0,0.1,0.3,1.0)
SELECTION_SEED=42


def choose_positive(rows):
    eligible=[r for r in rows if r['alpha']>0]
    require(len(eligible)>0 and all(np.isfinite(r['grade_NLL']) for r in rows),'Invalid validation scores')
    # The zero-weight run is a control, not a reason to suppress a negative result.
    return min(eligible,key=lambda r:(r['grade_NLL'],r['alpha']))


def choose(stage, root, settings, device, protocol_id, report_only=False):
    root=Path(root);stats=stage.train_stats();norms=normalizers(stage,stats)
    require(stage.name=='DEV','Selection must use DEV, never A/B evaluation')
    require(stage.train.max()<stage.evaluation.min()-10,'DEV needs a purged history boundary')
    require(str(stage.dates[stage.evaluation[-1]])<'2023-01-01','Validation crosses the formal A period')
    rows=[];initial=[]
    for alpha in ALPHAS:
        name=f'alpha_{alpha:g}_seed{SELECTION_SEED}';folder=root/'models'/name
        if report_only:
            require(verified(folder),'Report requires completed selection fit: '+name)
            summary=read_json(folder/'training_summary.json')
        else:
            summary=fit(folder,stage,stats,norms,'coupled',SELECTION_SEED,settings,device,protocol_id,alpha=alpha)
        require(summary['alpha']==alpha,'Selection alpha identity mismatch')
        initial.append(summary['initial_model_sha256'])
        path=root/'predictions'/(name+'.npz');predict(folder,stage,stage.evaluation,device,path)
        records=daily_records(stage,path,name,SELECTION_SEED)
        rows.append(dict(alpha=alpha,seed=SELECTION_SEED,**summarize(records)))
    require(len(set(initial))==1,'Alpha candidates did not have identical full initial weights')
    selected=choose_positive(rows);base=next(r for r in rows if r['alpha']==0)
    payload=dict(alpha=selected['alpha'],selection_seed=SELECTION_SEED,candidates=list(ALPHAS),
        criterion='minimum unweighted daily maximum-grade NLL among positive alphas; exact tie -> smaller alpha',
        selected_validation_NLL=selected['grade_NLL'],baseline_validation_NLL=base['grade_NLL'],
        positive_beats_zero_on_validation=bool(selected['grade_NLL']<base['grade_NLL']),
        train_start=str(stage.dates[stage.train[0]]),train_end=str(stage.dates[stage.train[-1]]),
        validation_start=str(stage.dates[stage.evaluation[0]]),validation_end=str(stage.dates[stage.evaluation[-1]]),
        validation_days=len(stage.evaluation),validation_grade_support=[selected[f'grade{j}_support'] for j in range(4)],
        protocol_id=protocol_id,initial_model_sha256=initial[0],uses_A_B_evaluation=False)
    if (root/'selection.json').exists():
        require(verified(root),'Selection record is incomplete or modified')
        require(read_json(root/'selection.json')==payload,'Frozen selection changed; use a NEW output')
    else:
        require(not report_only,'Report cannot create a missing selection decision')
        table(root,'validation_scores',rows);dump(root/'selection.json',payload)
        finish(root,['validation_scores.csv','selection.json'],alpha=payload['alpha'])
    print('FROZEN ALPHA:',payload['alpha'],'DEV improvement:',payload['positive_beats_zero_on_validation'],flush=True)
    return payload
