"""Synthetic unequal-axis regression tests; outputs are NOT mine predictions."""
from pathlib import Path
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
import numpy as np
import pandas as pd
import replot_cases as app


def fixture(root):
    """Small rotated domain, non-square grids, boundary cells and an empty day."""
    source=root/'output_6306_rotated_v1/session_test';source.mkdir(parents=True)
    run=root/'output_6306_total_energy_v1/full';(run/'audit').mkdir(parents=True)
    (run/'predictions').mkdir()
    xe=np.array([0.,100.,200.,300.,400.]);ye=np.array([0.,100.,200.]);ze=np.array([-300.,-200.,-100.,0.])
    poly=np.array([[0.,100.],[300.,0.],[400.,100.],[100.,200.]])
    # Exact cell areas for this test parallelogram; all eight cells intersect it.
    area=np.array([[5000/3,5000,25000/3,5000],[5000,25000/3,5000,5000/3]])
    dates=np.array(['2023-04-18','2023-04-19','2023-09-10'])
    np.savez_compressed(source/'prepared_dataset.npz',x_edges=xe,y_edges=ye,cell_area_m2=area,domain_polygon=poly,dates=dates)
    audit={'grid_audit':{'effective_domain_area_m2':float(area.sum()),'active_cells':8},'match_audit':{'synthetic_only':True}}
    app.dump(source/'coordinate_audit.json',audit)
    inputs={str(p):app.sha(p) for p in source.iterdir()}
    protocol={'experiment':'daily_xyz_coupled_total_energy','seeds':[42],'inputs':inputs}
    app.dump(run/'protocol.json',protocol)
    pid=hashlib.sha256(json.dumps(protocol,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    rows=[]
    for period,ids in [('A',[0,1]),('B',[2])]:
        rows.extend(dict(period=period,partition='evaluation',index=i,date=dates[i]) for i in ids)
        app.dump(run/f'audit/{period}_preprocessing.json',{'z_edges':ze.tolist()})
        i=ids[0]
        e=pd.DataFrame([{'event_id':'e'+period,'date':dates[i],'x':150.,'y':75.,'z':-150.,'energy_J':1e5,
                         'day_index':i,'x_index':1,'y_index':0,'z_index':1,'band':2}])
        e.to_csv(run/f'audit/{period}_event_targets.csv',index=False)
        for arm in ['coupled_base','coupled_total']:
            c=np.arange(1,1+len(ids)*3*3*2*4,dtype=np.float32).reshape(len(ids),3,3,2,4)/100
            c[:,0]=0
            energy=c*100000
            p=run/'predictions'/f'{period}_{arm}_seed42.npz'
            np.savez_compressed(p,ids=np.array(ids),dates=dates[ids],count=c,energy=energy)
            app.dump(p.with_suffix('.json'),{'identity':{'ids':ids,'protocol_id':pid},'sha256':app.sha(p)})
    pd.DataFrame(rows).to_csv(run/'audit/sample_manifest.csv',index=False)
    manifest={p.relative_to(run).as_posix():app.sha(p) for p in run.rglob('*') if p.is_file() and 'predictions' not in p.parts}
    app.dump(run/'ARCHIVE_MANIFEST.json',manifest)
    return run


class ReplotTests(unittest.TestCase):
    def test_projection_axis_order_and_sums(self):
        a=np.zeros((3,2,4));a[2,1,3]=7;a[0,0,2]=5
        xy,xz,yz=app.project_field(a)
        self.assertEqual(xy.shape,(2,4));self.assertEqual(xz.shape,(3,4));self.assertEqual(yz.shape,(3,2))
        self.assertEqual(xy[1,3],7);self.assertEqual(xz[2,3],7);self.assertEqual(yz[2,1],7)
        np.testing.assert_array_equal([xy.sum(),xz.sum(),yz.sum()],[12,12,12])

    def test_zero_and_constant_color_scales(self):
        _,lo,hi=app.shared_norm([np.zeros((2,3))]);self.assertIsNone(lo);self.assertIsNone(hi)
        _,lo,hi=app.shared_norm([np.ones((2,3))]);self.assertLess(lo,1);self.assertGreater(hi,1)

    def test_pipeline_and_original_files_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=fixture(root);out=root/'redraw'
            before={str(p):app.sha(p) for p in run.rglob('*') if p.is_file()}
            with contextlib.redirect_stdout(io.StringIO()):
                app.main(['--project',str(root),'--output',str(out),'--formats','png','--dpi','72','--dates','2023-04-19','2023-09-10'])
            self.assertEqual(len(list((out/'figures').glob('*.png'))),4)
            self.assertTrue((out/'replot_results.zip').is_file())
            check=pd.read_csv(out/'projection_totals_check.csv')
            for k in ['xy_sum','xz_sum','yz_sum']:np.testing.assert_allclose(check[k],check.total)
            self.assertEqual(float(check[(check.date=='2023-04-19')&(check.model=='Observed')].total.sum()),0.)
            for p,h in before.items():self.assertEqual(app.sha(p),h)

    def test_corrupt_prediction_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=fixture(root);out=root/'redraw'
            p=run/'predictions/A_coupled_base_seed42.npz'
            with p.open('ab') as f:f.write(b'changed')
            with self.assertRaisesRegex(ValueError,'Prediction hash mismatch'):
                app.main(['--project',str(root),'--output',str(out)])
            self.assertFalse(out.exists())

    def test_nonzero_outside_mask_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=fixture(root);out=root/'redraw'
            source=root/'output_6306_rotated_v1/session_test'
            p=source/'prepared_dataset.npz'
            with np.load(p) as f:g={k:f[k].copy() for k in f.files}
            g['cell_area_m2'][1,0]=0
            np.savez_compressed(p,**g)
            audit=app.read_json(source/'coordinate_audit.json');audit['grid_audit'].update(active_cells=7,effective_domain_area_m2=float(g['cell_area_m2'].sum()))
            app.dump(source/'coordinate_audit.json',audit)
            protocol=app.read_json(run/'protocol.json');protocol['inputs']={str(p):app.sha(p) for p in source.iterdir()}
            app.dump(run/'protocol.json',protocol)
            pid=hashlib.sha256(json.dumps(protocol,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            for m in (run/'predictions').glob('*.json'):
                d=app.read_json(m);d['identity']['protocol_id']=pid;app.dump(m,d)
            manifest=app.read_json(run/'ARCHIVE_MANIFEST.json');manifest['protocol.json']=app.sha(run/'protocol.json');app.dump(run/'ARCHIVE_MANIFEST.json',manifest)
            with self.assertRaisesRegex(ValueError,'Predicted mass outside'):
                app.main(['--project',str(root),'--output',str(out)])
            self.assertFalse(out.exists())


if __name__=='__main__':unittest.main()
