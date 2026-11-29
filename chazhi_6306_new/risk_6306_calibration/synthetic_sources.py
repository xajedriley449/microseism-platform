"""Exercise real cache readers and missing-DEV training with TINY SYNTHETIC fixtures.
Auxiliary method names deliberately share a coupled fixture: this validates plumbing,
not auxiliary-loss training or scientific performance (already tested in prior packages).
"""
from pathlib import Path
import shutil
from .synthetic import make_stages
from ._base.train import fit,predict
from ._base.loss import normalizers
from ._base.utils import dump,sha,setup,verified

def make_sources(root):
    root=Path(root);stages=make_stages();settings=dict(epochs=2,hidden=4,batch_size=8,lr=.001,weight_decay=.0001,gradient_clip=5.,threads=1)
    roots={k:root/k for k in ('count','fields','grade','energy')};core=Path(__file__).parent/'_base'
    for k,r in roots.items():
        prefix='' if k=='count' else '_base/'
        setup(r,dict(settings=settings,inputs={'synthetic':'not_real_mine_data'},synthetic_fixture=True,
                     code={prefix+n:sha(core/n) for n in ('model.py','loss.py')}))
    dump(roots['fields']/'selection/selection.json',dict(scope='voxel',choices={
        m:dict(positive_run=m+'_a0p1',best_positive_alpha=.1) for m in ('total_count','total_energy','high_occupancy','max_grade')}))
    for key in ('grade','energy'):dump(roots[key]/'selection/selection.json',dict(alpha=.1))
    for s in stages:
        stats=s.train_stats();norms=normalizers(s,stats)
        for arm in (('coupled',) if s.name=='DEV' else ('coupled','count_fixed','energy_only','independent')):
            folder=root/'fixtures'/f'{s.name}_{arm}';pred=root/'fixtures'/(f'{s.name}_{arm}'+'.npz')
            fit(folder,s,stats,norms,arm,42,settings,'cpu','synthetic_calibration_source_v1')
            predict(folder,s,s.evaluation,'cpu',pred)
            targets=[]
            if s.name=='DEV':
                targets=[(roots['fields']/'selection','base')]
                targets += [(roots['fields']/'selection',m+'_a0p1') for m in ('total_count','total_energy','high_occupancy','max_grade')]
                targets += [(roots[k]/'selection','alpha_0.1_seed42') for k in ('grade','energy')]
            elif arm=='coupled':
                targets=[(roots['fields'],f'{s.name}_{m}_seed42') for m in ('base','total_count','total_energy','high_occupancy','max_grade')]
                targets += [(roots['grade'],f'{s.name}_coupled_grade_seed42'),(roots['energy'],f'{s.name}_coupled_total_seed42')]
            else:targets=[(roots['count'],f'{s.name}_{arm}_seed42')]
            for target,name in targets:
                dest=target/'models'/name
                if not dest.exists():shutil.copytree(folder,dest)
                destp=target/'predictions'/(name+'.npz');destp.parent.mkdir(parents=True,exist_ok=True)
                if not destp.exists():
                    shutil.copy2(pred,destp);shutil.copy2(pred.with_suffix('.json'),destp.with_suffix('.json'))
    return roots,stages
