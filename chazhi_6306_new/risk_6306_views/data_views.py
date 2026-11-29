"""Causal six-view representations on the frozen XY task; Z is a coordinate, not depth."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
from scipy.special import ndtr

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
sys.path.insert(0,str(PROJECT/'risk_6306_mining'))
import run_mining as old
from core import sha,dump

Z_BINS=16
HISTORY=10


def canonical_id(r):
    values=[pd.Timestamp(r.datetime).isoformat()]+[format(float(getattr(r,c)),'.17g') for c in ('x','y','z','energy_J')]
    return 'ev_'+hashlib.sha256('|'.join(values).encode()).hexdigest()[:24]


def read_events(source,ctx):
    source=Path(source)
    for name,h in ctx['cfg']['source_hashes'].items():
        old.require(sha(source/name)==h,f'Cleaned source changed: {name}')
    # Do not merge Z from another CSV by row order. Use the already audited event table.
    e=pd.read_csv(source/'events_selected.csv',dtype={'event_id':str},float_precision='round_trip')
    required={'event_id','date','datetime','x','y','z','energy_J'}
    old.require(required<=set(e.columns),'Cleaned event table lacks Z or event identity; audit required')
    old.require(e.event_id.notna().all() and not e.event_id.duplicated().any(),'Invalid event identity')
    old.require(np.isfinite(e[['x','y','z','energy_J']]).all().all(),'Missing/nonfinite coordinates or energy; do not drop samples silently')
    old.require((e.energy_J>0).all(),'Nonpositive energy')
    e['date']=pd.to_datetime(e.date).dt.strftime('%Y-%m-%d')
    dt=pd.to_datetime(e.datetime,utc=True).dt.tz_convert('Asia/Shanghai')
    old.require((dt.dt.strftime('%Y-%m-%d')==e.date).all(),'Event timestamp/day mismatch')
    old.require(e.date.isin(ctx['arr']['dates']).all(),'Event outside frozen calendar')
    # Event_id was made from parsed binary floats before CSV serialization. Do not
    # recompute it from decimal CSV and require bit-exact float round trips.
    # Identity is instead anchored by the frozen file hash and unique canonical IDs.
    old.require(e.event_id.str.fullmatch(r'ev_[0-9a-f]{24}').all(),'Malformed canonical event ID')
    return e


def weights(edges,value,sigma):
    w=np.diff(ndtr((edges-float(value))/sigma))
    old.require(np.isfinite(w).all() and w.sum()>0,'Zero/nonfinite Gaussian mass')
    return w/w.sum()


def build_period(ctx,events,period):
    """Z bounds/scales fit only actual training histories; same evaluation days retained."""
    arr=ctx['arr']; train,ev=old.select_period(ctx['samples'],period)
    hist=np.unique(np.concatenate([np.arange(i-HISTORY,i) for i in train]))
    xe,ye=arr['x_edges'],arr['y_edges']
    inside=events.x.between(xe[0],xe[-1]) & events.y.between(ye[0],ye[-1])
    e=events[inside].copy()
    fit=e[e.date.isin(arr['dates'][hist])]
    old.require(len(fit)>0 and fit.z.nunique()>1,'Training Z is empty/constant; six-view experiment not identifiable')
    sigma=float(ctx['cfg']['sigma_m'])
    lo=float(fit.z.min())-3*sigma; hi=float(fit.z.max())+3*sigma
    ze=np.linspace(lo,hi,Z_BINS+1)
    day_index={str(d):i for i,d in enumerate(arr['dates'])}
    n=len(arr['dates']); ny=len(ye)-1; nx=len(xe)-1
    xz=np.zeros((n,3,Z_BINS,nx),np.float64)
    yz=np.zeros((n,3,Z_BINS,ny),np.float64)
    xy=np.zeros((n,3,ny,nx),np.float64)
    counts=np.zeros_like(arr['event_counts'])
    daily=[]
    for day,group in e.groupby('date',sort=True):
        j=day_index[day]
        for r in group.itertuples(index=False):
            wx=weights(xe,r.x,sigma); wy=weights(ye,r.y,sigma)
            # Future overflow goes to the fixed boundary; it never expands a fitted axis.
            wz=weights(ze,np.clip(r.z,lo,hi),sigma)
            channel=2 if r.energy_J>=1e5 else 1
            for output,kernel in [(xy,np.outer(wy,wx)),(xz,np.outer(wz,wx)),(yz,np.outer(wz,wy))]:
                output[j,0]+=kernel; output[j,channel]+=r.energy_J*kernel
            ix=min(nx-1,np.searchsorted(xe,r.x,side='right')-1)
            iy=min(ny-1,np.searchsorted(ye,r.y,side='right')-1)
            counts[j,:,iy,ix]+=(r.energy_J>=np.array([1e4,1e5])).astype(np.int32)
        daily.append(dict(date=day,events=len(group),z_min=float(group.z.min()),z_max=float(group.z.max()),
                          z_below=int((group.z<lo).sum()),z_above=int((group.z>hi).sum())))
    area=np.outer(np.diff(ye),np.diff(xe))
    np.testing.assert_array_equal(counts,arr['event_counts'])
    np.testing.assert_allclose(xy*10000/area,arr['inputs'],rtol=3e-5,atol=2e-5,
                               err_msg='Re-rendered XY does not reproduce frozen inputs')
    np.testing.assert_allclose(xz.sum((2,3)),xy.sum((2,3)),rtol=1e-10,atol=1e-6)
    np.testing.assert_allclose(yz.sum((2,3)),xy.sum((2,3)),rtol=1e-10,atol=1e-6)
    # Preserve physical axis lengths. No resizing XZ/YZ into an XY image.
    raw=dict(xy=arr['inputs'].copy(),
             xz=(xz*10000/np.outer(np.diff(ze),np.diff(xe))).astype(np.float32),
             yz=(yz*10000/np.outer(np.diff(ze),np.diff(ye))).astype(np.float32),
             tx=xy.sum(2).astype(np.float32),ty=xy.sum(3).astype(np.float32),
             tz=xz.sum(3).astype(np.float32))
    scales={}; normalized={}
    for name,a in raw.items():
        s=np.maximum(np.log1p(a[hist].astype(np.float64)).max(axis=(0,*range(2,a.ndim))),1e-6).astype(np.float32)
        scales[name]=s.tolist()
        normalized[name]=np.log1p(a).astype(np.float32)/s.reshape((1,3)+(1,)*(a.ndim-2))
    audit=dict(period=period,history_days_used_for_fit=len(hist),fit_start=str(arr['dates'][hist[0]]),
        fit_end=str(arr['dates'][hist[-1]]),z_fit_min=float(fit.z.min()),z_fit_max=float(fit.z.max()),
        z_fit_unique=int(fit.z.nunique()),z_edges=ze.tolist(),sigma_m=sigma,scales=scales,
        source_events=len(events),inside_xy_events=len(e),outside_xy_events=int((~inside).sum()),
        z_overflow_events=int(((e.z<lo)|(e.z>hi)).sum()),
        train_samples=len(train),eval_samples=len(ev),eval_events=int(arr['event_counts'][ev,1].sum()),
        units='XY/XZ/YZ: count or J per 10000 coordinate-square-meters; TX/TY/TZ: mass per spatial bin per calendar day',
        z_interpretation='raw catalogue Z coordinate; datum and vertical location uncertainty are not independently verified',
        fit_policy='only actual training histories; no future expansion or scaling; overflow clipped and counted',
        time_view_policy='TX/TY/TZ are 10-day historical marginals; redundant representations, not extra observations',
        output='same next-natural-day XY labels; not exact occurrence time or 3-D location prediction')
    return normalized,audit,pd.DataFrame(daily)


def window(views,ids,mode):
    old.require(mode in ['xy','xyz','six'],'Invalid mode')
    old.require(all(int(i)>=HISTORY for i in ids),'Insufficient history')
    result={}
    for name,a in views.items():
        batches=np.stack([a[i-HISTORY:i] for i in ids])
        if name in ['tx','ty','tz']:
            batches=batches.transpose(0,2,1,3) # B,C,T,spatial-axis
        enabled=name=='xy' or (mode in ['xyz','six'] and name in ['xz','yz']) or mode=='six'
        result[name]=batches if enabled else np.zeros_like(batches)
    return result
