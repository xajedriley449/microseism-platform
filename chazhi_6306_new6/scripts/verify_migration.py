"""Finite migration equivalence: 18 best checkpoints x two fixed dates; no training."""
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from migrated_runtime import MigratedTriViewModel,context,one_batch,static
from triview_joint_field import density_budget_mask

ARMS=('Sxy','Sxz','Syz','D','T','Txyz'); SEEDS=(42,43,44); DATES=('2022-09-25','2023-06-09')
def sh(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(); p.add_argument('--run',action='store_true',help='execute the bounded read-only 36 model-day equivalence check'); a=p.parse_args()
 if not a.run: p.print_help(); return 0
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ctx=context(); st=static(ctx,dev); g=ctx['geo']; rows=[]
 for arm in ARMS:
  for seed in SEEDS:
   model=MigratedTriViewModel(arm,seed,dev)
   for date in DATES:
    i=int(np.flatnonzero(ctx['xy'].days==date)[0]); split='validation' if date<'2023-01-01' else 'evaluation'
    with torch.inference_mode():
     if dev.type=='cuda':
      with torch.autocast('cuda',dtype=torch.float16): pnew=model(one_batch(ctx,i,model.decoder.active,dev),st)[0].exp().cpu().numpy().astype(np.float32)
     else: pnew=model(one_batch(ctx,i,model.decoder.active,dev),st)[0].exp().cpu().numpy().astype(np.float32)
    refp=ROOT/'imported_results/triview_joint_field_v1/fixed_validation_fields'/arm/f'seed{seed}'/split/f'{date}.npz'
    pref=np.load(refp)['probability'].astype(np.float32); diff=np.abs(pnew-pref); den=np.maximum(np.abs(pref),1e-7)
    projections=max(float(np.max(np.abs(pnew.sum(ax)-pref.sum(ax)))) for ax in (0,1,2))
    budget=[]
    for frac in (.05,.1):
     x=density_budget_mask(pnew,g.volume,frac)[0]; y=density_budget_mask(pref,g.volume,frac)[0]; budget.append(float(np.mean(x!=y)))
    rows.append({'arm':arm,'seed':seed,'date':date,'device':str(dev),'precision':'AMP-FP16' if dev.type=='cuda' else 'FP32','sum':float(pnew.sum(dtype=np.float64)),'nonnegative':bool(np.all(pnew>=0)),'max_abs_diff':float(diff.max()),'max_relative_diff_gt1e-7':float((diff/den).max()),'max_projection_abs_diff':projections,'budget_5_disagreement':budget[0],'budget_10_disagreement':budget[1],'reference_sha256':sh(refp)})
 out=ROOT/'reports/migration'; out.mkdir(parents=True,exist_ok=True)
 with (out/'migration_equivalence.csv').open('w',encoding='utf-8-sig',newline='') as f: w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 tol=2e-5 if dev.type=='cuda' else 2e-6; passed=all(r['nonnegative'] and abs(r['sum']-1)<2e-5 and r['max_abs_diff']<=tol and r['budget_5_disagreement']==0 and r['budget_10_disagreement']==0 for r in rows)
 result={'task_id':'new6_migration_v1','status':'passed' if passed else 'failed','training':0,'optimizer_updates':0,'checkpoint_reselection':0,'model_days':len(rows),'actual_forward_calls':len(rows),'reference_forward_calls':0,'device':str(dev),'declared_max_abs_tolerance':tol,'rows':rows}
 (out/'migration_equivalence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False)); return 0 if passed else 2
if __name__=='__main__': raise SystemExit(main())
