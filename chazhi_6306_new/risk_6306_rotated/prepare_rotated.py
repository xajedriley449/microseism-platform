"""Read the existing rotated CSV, verify event identity, then rebuild all spatial labels."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from geometry import ORIGIN,ANGLE_DEG,to_local,make_grid,event_kernel

HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent
sys.path.insert(0,str(PROJECT/'risk_6306_views'))
import data_views as original
old=original.old;sha=original.sha;dump=original.dump
HISTORY=10;Z_BINS=16


def match_rotated(events,rotated_path,summary):
    """Join by time + verified XYZ/E values; never by row order; reject ambiguous rounding."""
    old.require(summary.get('completed') is True,'Source cleaning not completed')
    old.require(summary['rejected_rows']==0 and summary['excluded_time_events']==0,
                'Legacy time origin requires complete unfiltered source; explicit remapping needed')
    old.require(summary['clean_events']==summary['selected_events']==len(events),'Source inventory mismatch')
    raw=pd.read_csv(rotated_path,float_precision='round_trip')
    columns=['x','y','z','e','t'];old.require(set(columns)<=set(raw.columns),'Rotated CSV must contain x,y,z,e,t')
    raw=raw[columns].apply(pd.to_numeric,errors='raise')
    old.require(np.isfinite(raw).all().all() and (raw.e>0).all(),'Invalid rotated values')
    old.require((raw.t>=0).all() and np.equal(raw.t,np.floor(raw.t)).all(),'Expected integer elapsed seconds')
    old.require(len(raw)==summary['raw_rows'],'Rotated CSV row count differs from audited raw catalog')
    raw['csv_row']=np.arange(len(raw))+2
    unique=raw.drop_duplicates(columns).copy()
    old.require(len(raw)-len(unique)==summary['duplicate_rows'] and len(unique)==len(events),
                'Unexpected duplicates/rounding collisions; do not silently merge events')
    dt=pd.to_datetime(events.datetime,utc=True).dt.tz_convert('Asia/Shanghai')
    # Legacy conversion writes second-resolution timestamps. Retain original datetime
    # after matching; collisions between distinct events are detected below.
    rounded=dt.dt.floor('s');epoch=rounded.min()
    expected_t=((rounded-epoch).dt.total_seconds()).astype(np.int64).to_numpy()
    groups={int(t):g for t,g in unique.groupby('t')};used=set();rows=[];errors=[]
    for i,r in enumerate(events.itertuples(index=False)):
        g=groups.get(int(expected_t[i]));old.require(g is not None,f'No rotated timestamp match: {r.event_id}')
        u,v=to_local(r.x,r.y);expected=np.array([u+ORIGIN[0],v+ORIGIN[1],r.z,r.energy_J])
        actual=g[['x','y','z','e']].to_numpy(float)
        ok=(np.abs(actual[:,:2]-expected[:2])<=.000061).all(1)
        ok&=np.isclose(actual[:,2],expected[2],rtol=1e-10,atol=1e-7)
        ok&=np.isclose(actual[:,3],expected[3],rtol=1e-10,atol=1e-7)
        found=g.loc[ok]
        old.require(len(found)==1,f'Wrong rotation/frame or ambiguous event match: {r.event_id}')
        q=found.iloc[0];key=int(q.csv_row);old.require(key not in used,'Two canonical events map to one rotated row')
        used.add(key);errors.append(float(np.max(np.abs(q[['x','y']].to_numpy(float)-expected[:2]))))
        rows.append(dict(event_id=r.event_id,datetime=r.datetime,date=r.date,x=float(q.x-ORIGIN[0]),
            y=float(q.y-ORIGIN[1]),z=float(q.z),energy_J=float(q.e),t=int(q.t),rotated_csv_row=key,
            cad_x=float(r.x),cad_y=float(r.y)))
    old.require(len(used)==len(unique),'Unmatched rotated records')
    return pd.DataFrame(rows),dict(input_rows=len(raw),unique_events=len(unique),matched_events=len(used),
        duplicates_removed=len(raw)-len(unique),elapsed_seconds_origin=epoch.isoformat(),
        xy_max_rounding_error_m=max(errors),xy_tolerance_m=.000061,
        conversion='CSV already rotated around CAD pivot; subtract pivot only, no second rotation',
        coordinate_frame='X=advance, Y=transverse, Z=unchanged catalog coordinate; meters',
        clockwise_angle_deg=ANGLE_DEG,origin_cad=ORIGIN.tolist())


def rebuild(ctx,matched,max_cell_m=100.):
    original_arr=ctx['arr'];grid=make_grid(original_arr['x_edges'],original_arr['y_edges'],max_cell_m)
    # Preserve the SAME physical rectangle and event population, expressed as a rotated polygon.
    inside=matched.cad_x.between(original_arr['x_edges'][0],original_arr['x_edges'][-1]) & matched.cad_y.between(original_arr['y_edges'][0],original_arr['y_edges'][-1])
    e=matched[inside].copy();days=original_arr['dates'];index={str(v):i for i,v in enumerate(days)}
    area=grid['cell_area_m2'];ny,nx=area.shape;xe,ye=grid['x_edges'],grid['y_edges']
    mass=np.zeros((len(days),3,ny,nx),np.float64);counts=np.zeros((len(days),2,ny,nx),np.int32)
    for r in e.itertuples(index=False):
        i=index[r.date];k=event_kernel(grid,r.x,r.y,float(ctx['cfg']['sigma_m']))
        ch=2 if r.energy_J>=1e5 else 1;mass[i,0]+=k;mass[i,ch]+=r.energy_J*k
        ix=int(np.clip(np.searchsorted(xe,r.x,side='right')-1,0,nx-1));iy=int(np.clip(np.searchsorted(ye,r.y,side='right')-1,0,ny-1))
        old.require(area[iy,ix]>0,'Coordinate rounding assigned an event to an inactive cell; inspect boundary')
        counts[i,:,iy,ix]+=(r.energy_J>=np.array([1e4,1e5])).astype(np.int32)
    # Locations must change; date/energy event totals must not.
    np.testing.assert_array_equal(counts.sum((2,3)),original_arr['event_counts'].sum((2,3)))
    totals=np.zeros((len(days),3))
    for day,g in e.groupby('date'):
        totals[index[day]]=[len(g),g.loc[g.energy_J<1e5,'energy_J'].sum(),g.loc[g.energy_J>=1e5,'energy_J'].sum()]
    np.testing.assert_allclose(mass.sum((2,3)),totals,rtol=1e-10,atol=1e-6)
    inputs=np.divide(mass*10000,area[None,None],out=np.zeros_like(mass),where=area[None,None]>0).astype(np.float32)
    arr=dict(inputs=inputs,target=(counts>0).astype(np.uint8),event_counts=counts,dates=days.copy(),
             x_edges=xe,y_edges=ye,cell_area_m2=area,active_mask=area>0,domain_polygon=grid['domain_polygon'])
    old.validate_arrays(arr)
    nold=(len(original_arr['x_edges'])-1)*(len(original_arr['y_edges'])-1)
    fractions={str(f):int(np.floor(nold*f/100))/nold for f in [5,10,20]}
    audit=dict(original_grid_yx=list(original_arr['target'].shape[-2:]),rotated_grid_yx=[ny,nx],
        active_cells=int((area>0).sum()),boundary_cells=int(grid['boundary'].sum()),
        original_domain_area_m2=float(np.ptp(original_arr['x_edges'])*np.ptp(original_arr['y_edges'])),
        effective_domain_area_m2=float(area.sum()),bounding_box_area_m2=float(np.ptp(xe)*np.ptp(ye)),
        area_budget_fractions=fractions,events_in_same_physical_domain=len(e),events_outside_domain=int((~inside).sum()),
        daily_threshold_counts_preserved=True,original_usable_dates_preserved=True,
        kernel='Gaussian integrated over full cells analytically and clipped boundary polygons by order-5 triangle quadrature; per-event mass normalized in same physical domain',
        comparison='Grid tessellation changes: grid AP is not a strict one-variable paired comparison with old cells; day labels and physical area budgets preserved')
    return dict(ctx,arr=arr),e,grid,mass,audit


def build_views(ctx,events,xy_mass,period):
    arr=ctx['arr'];ti,ei=old.select_period(ctx['samples'],period)
    hist=np.unique(np.concatenate([np.arange(i-HISTORY,i) for i in ti]))
    fit=events[events.date.isin(arr['dates'][hist])];old.require(fit.z.nunique()>1,'Training Z missing/constant')
    sigma=float(ctx['cfg']['sigma_m']);lo=float(fit.z.min())-3*sigma;hi=float(fit.z.max())+3*sigma
    ze=np.linspace(lo,hi,Z_BINS+1);xe,ye=arr['x_edges'],arr['y_edges'];n=len(arr['dates'])
    xz=np.zeros((n,3,Z_BINS,len(xe)-1));yz=np.zeros((n,3,Z_BINS,len(ye)-1))
    index={str(v):i for i,v in enumerate(arr['dates'])};grid=ctx['grid']
    for r in events.itertuples(index=False):
        i=index[r.date];k=event_kernel(grid,r.x,r.y,sigma)
        wx=k.sum(0);wy=k.sum(1);wz=original.weights(ze,np.clip(r.z,lo,hi),sigma)
        ch=2 if r.energy_J>=1e5 else 1
        for a,weights in [(xz,np.outer(wz,wx)),(yz,np.outer(wz,wy))]:
            a[i,0]+=weights;a[i,ch]+=r.energy_J*weights
    np.testing.assert_allclose(xz.sum((2,3)),xy_mass.sum((2,3)),rtol=1e-10,atol=1e-6)
    np.testing.assert_allclose(yz.sum((2,3)),xy_mass.sum((2,3)),rtol=1e-10,atol=1e-6)
    raw=dict(xy=arr['inputs'],xz=(xz*10000/np.outer(np.diff(ze),np.diff(xe))).astype(np.float32),
        yz=(yz*10000/np.outer(np.diff(ze),np.diff(ye))).astype(np.float32),
        tx=xy_mass.sum(2).astype(np.float32),ty=xy_mass.sum(3).astype(np.float32),tz=xz.sum(3).astype(np.float32))
    normalized={};scales={}
    for name,a in raw.items():
        s=np.maximum(np.log1p(a[hist].astype(np.float64)).max(axis=(0,*range(2,a.ndim))),1e-6).astype(np.float32)
        normalized[name]=np.log1p(a).astype(np.float32)/s.reshape((1,3)+(1,)*(a.ndim-2));scales[name]=s.tolist()
    return normalized,dict(period=period,z_edges=ze.tolist(),scales=scales,fit_end=str(arr['dates'][hist[-1]]),
        z_overflow_events=int(((events.z<lo)|(events.z>hi)).sum()),train_samples=len(ti),eval_samples=len(ei),
        eval_high_events=int(arr['event_counts'][ei,1].sum()),eval_positive_days=int(arr['target'][ei,1].any((1,2)).sum()))


def prepare(data,source,rotated,raw,reports):
    ctx=old.prepare(data,reports);events=original.read_events(source,ctx)
    summary=old.read_json(Path(source)/'summary.json')
    old.require(len(summary['input_files'])==1,'Expected one source catalog')
    old.require(sha(raw)==summary['input_files'][0]['sha256'],'Raw source changed since audited cleaning')
    matched,match_audit=match_rotated(events,rotated,summary)
    new,e,grid,mass,grid_audit=rebuild(ctx,matched)
    new['grid']=grid
    identity=dict(original_dataset=ctx['protocol']['dataset_identity'],
        rotated_csv_sha256=sha(rotated),raw_catalog_sha256=sha(raw),summary_sha256=sha(Path(source)/'summary.json'),
        clean_source_hashes=ctx['cfg']['source_hashes'],match_audit=match_audit,grid_audit=grid_audit)
    return new,e,matched,grid,mass,identity
