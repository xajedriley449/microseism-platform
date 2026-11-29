"""Small deterministic fixture, entirely separate from real observations.

The original-result oracle below uses a separate threshold-set AP algorithm and
direct score-level area allocation, so regression checks do not call score_group.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from .core import ARMS, dump, sha


def oracle_ap(y, s):
    y = np.asarray(y, bool).ravel(); s = np.asarray(s, float).ravel()
    if not y.sum(): return None
    result = 0.; previous = 0
    for threshold in sorted(set(s), reverse=True):
        chosen = s >= threshold; tp = int(y[chosen].sum())
        result += (tp-previous)/y.sum() * tp/chosen.sum(); previous = tp
    return float(result)


def oracle_weights(s, area, fraction):
    out = np.zeros_like(area, dtype=float); before = 0.; budget = area.sum()*fraction
    for value in sorted(set(s[area > 0]), reverse=True):
        equal = (s == value) & (area > 0); size = area[equal].sum()
        out[equal] = np.clip((budget-before)/size, 0., 1.); before += size
    return out


def reference_row(pred, xy, tc, area, fractions):
    p = -np.expm1(-pred['xy'].astype(float)); day = -np.expm1(-pred['day'].astype(float))
    ts = -np.expm1(-pred['time'].astype(float)); mask = area > 0; y = xy > 0; yd = y.any((1, 2))
    row = dict(days=len(xy), events=int(xy.sum()), cell_AP=oracle_ap(y[:,mask], p[:,mask]),
               day_AP=oracle_ap(yd,day), time_bin_AP=oracle_ap(tc > 0,ts),
               cell_brier=float(np.mean((p[:,mask]-y[:,mask])**2)), day_brier=float(np.mean((day-yd)**2)),
               time_bin_brier=float(np.mean((ts-(tc > 0))**2)))
    for k, f in fractions.items():
        w = np.stack([oracle_weights(s,area,f) for s in p])
        row['recall_top'+k] = float((w*xy).sum()/xy.sum()) if xy.sum() else None
        row['area_top'+k] = float((w*area).sum()/len(xy)/area.sum())
    top = ts == ts.max(1,keepdims=True)
    row['event_time_top1_recall'] = float((tc*top/top.sum(1,keepdims=True)).sum()/tc.sum()) if tc.sum() else None
    return row, day, ts


def make_fixture(project):
    project = Path(project); project.mkdir(parents=True,exist_ok=True)
    source = project/'output_6306_rotated_v1'/'session_synthetic'
    joint = project/'output_6306_engineering_joint_v1'/'session_main'
    source.mkdir(parents=True); (joint/'predictions').mkdir(parents=True)
    (joint/'audit').mkdir(); (project/'input_6306_levels').mkdir(); (project/'input_6306_daily_xy').mkdir()
    dates = pd.date_range('2022-12-01','2023-07-06').strftime('%Y-%m-%d').to_numpy(dtype='U10')
    n = len(dates); di = {d:i for i,d in enumerate(dates)}
    area = np.array([[1.,2.,1.,1.],[2.,1.,1.,3.],[1.,1.,2.,0.]])
    usable = (np.arange(n)>=10) & ((dates<'2023-01-07') | (dates>='2023-07-01'))
    samples = pd.DataFrame(dict(target_index=np.arange(n),target_date=dates,usable=usable,reason=''))
    samples.to_csv(source/'sample_manifest.csv',index=False)
    pd.DataFrame(dict(date=dates,monitoring_status='unknown')).to_csv(project/'input_6306_daily_xy'/'daily_manifest.csv',index=False)
    rows = []
    def add(date, energy, x, y, hour, outside=False):
        rows.append(dict(event_id=f'SYN-{len(rows):04d}', date=date, datetime=f'{date}T{hour:02d}:15:00+08:00',
                         energy_J=energy,x=x+.5,y=y+.5,z=5.+len(rows)%2*10,
                         cad_x=10. if outside else x+.5,cad_y=y+.5))
    for j,en in enumerate([500,1000,10000,100000,200000]): add('2022-12-15',en,j%3,j%2,(j*6)%24)
    for base in ('2023-01-', '2023-07-'):
        for j,en in enumerate([500,999,1000,9999,10000,99999,100000,200000]):
            add(base+'01',en,j%3,j%2,(j*6)%24)
        add(base+'02',3000,0,0,6); add(base+'02',30000,1,1,12)
        add(base+'03',50,2,1,0); add(base+'04',100000,1,1,18)
        add(base+'05',25000,0,0,0)
    add('2023-07-04',300000,0,0,12)
    add('2023-01-06',900000,1,1,0,outside=True)
    events = pd.DataFrame(rows); events.to_csv(source/'event_alignment.csv',index=False)
    accepted = events[events.cad_x <= 4]
    counts = np.zeros((n,2,3,4),np.int32); time_counts = np.zeros((n,4),np.int32)
    for r in accepted.itertuples():
        d=di[r.date]; y=int(r.y); x=int(r.x)
        if r.energy_J>=1e4: counts[d,0,y,x]+=1
        if r.energy_J>=1e5:
            counts[d,1,y,x]+=1; time_counts[d,int(r.datetime[11:13])//6]+=1
    np.savez_compressed(source/'prepared_dataset.npz',dates=dates,x_edges=np.arange(5),y_edges=np.arange(4),
                        active_mask=area>0,cell_area_m2=area,event_counts=counts)
    fractions={'5':.048582995951417005,'10':.09716599190283401,'20':.19838056680161945}
    dump(source/'coordinate_audit.json',dict(match_audit=dict(matched_events=len(events)),
         grid_audit=dict(events_in_same_physical_domain=len(accepted),area_budget_fractions=fractions)))
    dump(project/'input_6306_levels'/'config.json',dict(bounds_xy=[0,4,0,3],seq_len=10,thresholds_J=[1e4,1e5]))
    source_files=list(source.iterdir())+[project/'input_6306_levels'/'config.json',project/'input_6306_daily_xy'/'daily_manifest.csv']
    protocol=dict(seeds=[42,43,44],comparisons=list(ARMS),source_fingerprints={
        'C:/synthetic_project/'+p.relative_to(project).as_posix():sha(p) for p in source_files})
    dump(joint/'protocol.json',protocol)
    metrics=[]; daily=[]; times=[]
    for period,cut in [('A','2023-01-01'),('B','2023-07-01')]:
        train=np.flatnonzero(usable & (dates<cut))
        ev=np.flatnonzero(usable & (dates>=cut) & ((dates<'2023-07-01') if period=='A' else True))
        dump(joint/'audit'/f'{period}_preprocessing.json',dict(train_ids=train,z_edges=[0,10,20],
             time_bin_edges_hours=[0.,6.,12.,18.,24.]))
        for a,arm in enumerate(ARMS):
            for seed in (42,43,44):
                rng=np.random.default_rng(seed+100*a+(period=='B')*1000)
                field=(rng.integers(1,9,size=(len(ev),4,2,3,4))*.001).astype(np.float32)
                field *= (area>0)[None,None,None]
                field[0]=.002*(area>0)[None,None]
                pred=dict(xy=field.sum((1,2)),xz=field.sum((1,3)),yz=field.sum((1,4)),
                          tx=field.sum((2,3)),ty=field.sum((2,4)),tz=field.sum((3,4)),
                          day=field.sum((1,2,3,4)),time=field.sum((2,3,4)))
                if arm.startswith('independent'):
                    pred['xz']*=.8; pred['yz']*=1.2; pred['ty']*=1.1
                np.savez_compressed(joint/'predictions'/f'{period}_{arm}_seed{seed}.npz',ids=ev,**pred)
                row,ds,ts=reference_row(pred,counts[ev,1],time_counts[ev],area,fractions)
                meta=dict(period=period,arm=arm,seed=seed);metrics.append(dict(**meta,**row))
                for i,d in enumerate(dates[ev]):
                    daily.append(dict(**meta,date=d,events=int(counts[ev[i],1].sum()),day_score=ds[i]))
                    for t in range(4):
                        times.append(dict(**meta,date=d,time_bin=t,events=int(time_counts[ev[i],t]),score=ts[i,t]))
    for name,rows in [('metrics',metrics),('daily_scores',daily),('time_bin_scores',times)]:
        pd.DataFrame(rows).to_csv(joint/(name+'.csv'),index=False)
    reseal(joint)
    return project,joint


def reseal(joint):
    dump(joint/'completed.json',dict(status='complete',hashes={p.relative_to(joint).as_posix():sha(p)
         for p in joint.rglob('*') if p.is_file() and p.name!='completed.json'}))
