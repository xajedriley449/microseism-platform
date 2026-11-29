"""Small end-to-end fixture. All outputs explicitly labeled SYNTHETIC."""
from pathlib import Path
import numpy as np
import torch
from ._engine._compat._frozen._snapshot._legacy.synthetic import fixture
from ._engine._compat._frozen._snapshot._legacy._vendor.data import prepare_stage
from ._engine._compat._frozen.joint import make_joint_counts
from ._engine._compat._frozen.train import build_model
from ._engine._compat._frozen.common import state_digest, setup, completed, finish, require
from ._engine._compat.adapter import dump
from ._engine.features import prepare_intraday, attach
from .scales import fit_normalizers, describe


def make_fixture():
    torch.set_num_threads(1)
    ctx=fixture(90);ids=np.arange(10,50)
    settings=dict(hidden=2,threads=1,batch_size=8,epochs=2,lr=.001,weight_decay=.0001)
    stage=prepare_stage(ctx,ids,4,3);ny,nx=stage['area'].shape
    stage['views']['aux']=np.zeros((90,7,ny,nx),np.float32)
    joint=make_joint_counts(ctx,stage)
    extra,audit=prepare_intraday(ctx,stage,ids)
    task=dict(period='A',seed=42,stage=stage,joint=joint,train=ids,ev=np.arange(55,64),weights=[.3,.3])
    task['initial_state_sha256']=state_digest(build_model(stage,settings,42,ids,'engineering'))
    return ctx,task,attach(stage,extra['intraday']),settings,audit


def smoke(out):
    from .training import train,predict
    from .evaluation import evaluate_task
    from .report import aggregate,archive
    out=Path(out)
    # Real data paths must never be reused as synthetic output.
    require('smoke' in out.name.lower() or 'synthetic' in out.name.lower(),
            'Synthetic output name must contain smoke or synthetic')
    ctx,task,stage,settings,audit=make_fixture()
    setup(out,dict(task='SYNTHETIC_ONLY',synthetic=True,settings=settings))
    if completed(out):print('Synthetic smoke already complete:',out);return
    dump(out/'audit.json',dict(synthetic=True,real_training=False))
    dump(out/'scale_geometry_A.json',describe(stage))
    dump(out/'input_audit_A.json',audit)
    normalizers=fit_normalizers(task['joint'],task['train'],stage['area'])
    dump(out/'normalizers_A.json',normalizers)
    folder=out/'training';setup(folder,dict(synthetic=True))
    dest=folder/'tasks'/'A_seed42';setup(dest,dict(synthetic=True))
    fields={}
    for arm in ('fine','multiscale'):
        model=out/'models'/f'A_seed42_{arm}'
        train(model,task,stage,settings,normalizers,'cpu',arm,{'synthetic':True})
        fields[arm]=predict(model/'last_model.pth',task,stage,settings,'cpu',out/'field_cache'/f'{arm}.npy')
    evaluate_task(ctx,task,fields,dest);del fields
    finish(dest,synthetic=True);aggregate(folder,repeats=100);finish(folder,synthetic=True)
    archive(out,['training']);finish(out,synthetic=True)
    print('SYNTHETIC SMOKE COMPLETE. No real microseismic experiment was trained:',out)
