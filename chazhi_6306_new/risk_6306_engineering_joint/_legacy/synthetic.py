"""Synthetic catalogue only; never replaces the real source loading path."""
import numpy as np
import pandas as pd
from ._vendor.data import HISTORY
from ._vendor.geometry import ORIGIN,make_grid,event_kernel

def fixture(days=330):
    """Small rotated physical domain, exact timestamps, synthetic periodic high events."""
    dates=pd.date_range('2022-10-01',periods=days).strftime('%Y-%m-%d').to_numpy(dtype='U10')
    grid=make_grid(ORIGIN[0]+np.array([0.,240.]),ORIGIN[1]+np.array([0.,130.]))
    ny,nx=grid['cell_area_m2'].shape
    area=grid['cell_area_m2'];active=area>0;cells=np.argwhere(active)
    inputs=np.zeros((days,3,ny,nx),np.float32);counts=np.zeros((days,2,ny,nx),np.int32)
    rows=[];wx=[];wy=[]
    for d,date in enumerate(dates):
        # Cell center may be outside a clipped boundary: pick an interior cell.
        iy,ix=cells[len(cells)//2]
        x=(grid['x_edges'][ix]+grid['x_edges'][ix+1])/2
        y=(grid['y_edges'][iy]+grid['y_edges'][iy+1])/2
        energy=2e5 if d%7==0 else 2e3
        z=-500.+(d%5)*20
        k=event_kernel(grid,x,y,30.)
        density=np.divide(k*10000,area,out=np.zeros_like(k),where=active)
        inputs[d,0]=density;inputs[d,2 if energy>=1e5 else 1]=density*energy
        counts[d,:,iy,ix]=(energy>=np.array([1e4,1e5])).astype(int)
        hour=(d%4)*6+1
        rows.append(dict(event_id='synthetic_'+str(d),date=date,datetime=f'{date}T{hour:02}:00:00+08:00',
                         x=x,y=y,z=z,energy_J=energy,day_index=d,x_index=ix,y_index=iy))
        wx.append(k.sum(0));wy.append(k.sum(1))
    arr=dict(inputs=inputs,event_counts=counts,target=(counts>0).astype(np.uint8),dates=dates,
             x_edges=grid['x_edges'],y_edges=grid['y_edges'],cell_area_m2=area,active_mask=active,
             domain_polygon=grid['domain_polygon'])
    samples=pd.DataFrame(dict(target_index=np.arange(days),target_date=dates,usable=np.arange(days)>=HISTORY))
    return dict(arr=arr,samples=samples,events=pd.DataFrame(rows),wx=np.array(wx),wy=np.array(wy),sigma=30.,
                fractions={'5':.048582995951417005,'10':.09716599190283401,'20':.19838056680161945},
                source_run='SYNTHETIC_ONLY',fingerprints={},source_identity={})


def write_source(project):
    """Real source-file schema on synthetic data, used to test the complete loader."""
    from pathlib import Path
    from .common import dump,sha
    from ._vendor.geometry import to_cad
    from ._vendor.data import load_source
    project=Path(project); ctx=fixture(330)
    source=project/'output_6306_rotated_v1'/'session_synthetic'; source.mkdir(parents=True)
    cfg=dict(seq_len=10,thresholds_J=[1e4,1e5],sigma_m=30.,requested_max_cell_m=100.,
             bounds_xy=[ORIGIN[0],ORIGIN[0]+240,ORIGIN[1],ORIGIN[1]+130])
    dump(project/'input_6306_levels'/'config.json',cfg)
    dump(project/'input_6306_daily_xy'/'summary.json',dict(synthetic_only=True))
    events=ctx['events'].copy(); events['cad_x'],events['cad_y']=to_cad(events.x,events.y)
    (project/'data').mkdir()
    for name in ('6306_all.csv','6306_xyzet_rotated.csv'): events.to_csv(project/'data'/name,index=False)
    identity=dict(original_dataset={'config.json':sha(project/'input_6306_levels'/'config.json')},
        clean_source_hashes={'summary.json':sha(project/'input_6306_daily_xy'/'summary.json')},
        raw_catalog_sha256=sha(project/'data'/'6306_all.csv'),
        rotated_csv_sha256=sha(project/'data'/'6306_xyzet_rotated.csv'),
        summary_sha256=sha(project/'input_6306_daily_xy'/'summary.json'),
        match_audit={'matched_events':len(events)},
        grid_audit={'events_in_same_physical_domain':len(events),'area_budget_fractions':ctx['fractions']})
    dump(source/'protocol.json',dict(identity=identity)); dump(source/'coordinate_audit.json',identity)
    np.savez_compressed(source/'prepared_dataset.npz',**ctx['arr'])
    samples=ctx['samples'].copy(); samples.usable &= samples.target_index%5==0
    samples.to_csv(source/'sample_manifest.csv',index=False); events.to_csv(source/'event_alignment.csv',index=False)
    names=['prepared_dataset.npz','sample_manifest.csv','event_alignment.csv','coordinate_audit.json']
    dump(source/'prepared_completed.json',dict(status='rotated_data_verified_and_rebuilt',hashes={n:sha(source/n) for n in names}))
    return load_source(project,source)
