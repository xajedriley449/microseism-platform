"""Six global positive scales, selected using pre-2023 DEV only."""
import numpy as np
from scipy.optimize import minimize_scalar
from ._base.data import LOWER, UPPER
from ._base.utils import require

GAMMAS = (0., .25, .5, 1.)

def poisson(mu, y):
    mu = np.maximum(np.asarray(mu, float), 1e-12)
    y = np.asarray(y, float)
    return 2 * (mu-y + y*np.log(np.maximum(y, 1e-12)/mu))

def tweedie(mu, y):
    mu = np.maximum(np.asarray(mu, float), 1e-12)
    return 4*(np.sqrt(mu) + np.asarray(y)/np.sqrt(mu) - 2*np.sqrt(y))

def totals(x):
    return np.asarray(x, float).sum(axis=tuple(range(2, x.ndim)))

def transform(pred, a, b):
    """Project energy into band bounds AFTER scaling. Never mix spatial voxels."""
    shape = (1,3) + (1,)*(pred['energy'].ndim-2)
    a = np.asarray(a, float); b = np.asarray(b, float)
    require(a.shape == b.shape == (3,) and np.isfinite(a).all() and
            np.isfinite(b).all() and (a>0).all() and (b>0).all(), 'Invalid factors')
    q = np.asarray(pred['energy'], float)*b.reshape(shape)
    if 'count' not in pred:
        return {'energy': q}
    c = np.asarray(pred['count'], float)*a.reshape(shape)
    q = np.maximum(q, c*LOWER.reshape(shape))
    # Avoid inf*0 in the open upper band.
    q[:, :2] = np.minimum(q[:, :2], c[:, :2]*UPPER[:2].reshape((1,2)+(1,)*(q.ndim-2)))
    q[c == 0] = 0
    return {'count': c, 'energy': q}

class EnergyCurve:
    """Exact sum of clipped affine functions; sorted knots avoid rescanning fields."""
    def __init__(self, count, energy, j):
        self.rows = []
        for c, q in zip(np.asarray(count, float), np.asarray(energy, float)):
            c=c.ravel(); q=q.ravel(); mask=(c>0)&(q>0)
            lo=LOWER[j]*c; row=[float(lo.sum()), []]
            for bound in ([LOWER[j], UPPER[j]] if j<2 else [LOWER[j]]):
                t=bound*c[mask]/q[mask]; order=np.argsort(t); t=t[order]; w=q[mask][order]
                row[1].append((t, np.r_[0.,np.cumsum(w)], np.r_[0.,np.cumsum(w*t)]))
            self.rows.append(row)

    def __call__(self, a, b):
        x=b/a; out=[]
        for base, knots in self.rows:
            value=base
            for k,(t,pw,pt) in enumerate(knots):
                i=np.searchsorted(t,x,side='right')
                value += (1 if k==0 else -1)*(x*pw[i]-pt[i])
            out.append(a*max(base,value))
        return np.asarray(out)

def fit_calibration(pred, truth_count, truth_energy, dates, norms, *, stage_name='DEV'):
    dates=np.asarray(dates).astype(str)
    require(stage_name=='DEV' and len(dates)>=8 and np.all(dates<'2023-01-01'),
            'Calibration accepts DEV dates before 2023 only (at least 8 days)')
    require(np.all(dates[1:]>dates[:-1]), 'DEV dates must be strictly increasing')
    n=len(dates); split=int(np.floor(.7*n)); fit=np.arange(split); hold=np.arange(split,n)
    yc=totals(truth_count); ye=totals(truth_energy)
    require(yc.shape==ye.shape==(n,3), 'DEV target shape mismatch')
    counted='count' in pred; pc=totals(pred['count']) if counted else None
    pe=totals(pred['energy']); a=np.ones(3); b=np.ones(3); curves=[]; warnings=[]
    for j in range(3):
        if counted:
            predicted=pc[fit,j].sum(); pseudo=20.*pc[fit,j].mean()
            if predicted>0:
                a[j]=np.clip((yc[fit,j].sum()+pseudo)/(predicted+pseudo), .1, 10.)
            else:
                warnings.append(f'band{j+1}: zero DEV predicted count, scalar calibration cannot create support')
            curve=EnergyCurve(pred['count'][:,j],pred['energy'][:,j],j)
        else:
            curve=lambda aa,bb,j=j: pe[:,j]*bb
        curves.append(curve)
        result=minimize_scalar(lambda logb: tweedie(curve(a[j],np.exp(logb))[fit],ye[fit,j]).mean(),
                              bounds=(-np.log(10),np.log(10)),method='bounded',options={'xatol':1e-6})
        require(result.success and np.isfinite(result.fun), 'Energy calibration did not converge')
        # Include identity in scalar optimization, also handling flat/zero-support bands.
        candidates=[(.1,float(tweedie(curve(a[j],.1)[fit],ye[fit,j]).mean())),
                    (1.,float(tweedie(curve(a[j],1.)[fit],ye[fit,j]).mean())),
                    (10.,float(tweedie(curve(a[j],10.)[fit],ye[fit,j]).mean())),
                    (float(np.exp(result.x)),float(result.fun))]
        b[j]=min(candidates,key=lambda z:(z[1],abs(np.log(z[0]))))[0]
    scores=[]
    ec=np.asarray(norms['energy'])[3]*np.sqrt(LOWER)
    cc=np.asarray(norms['count'])[3]
    for gamma in GAMMAS:
        aa=a**gamma; bb=b**gamma
        eq=np.stack([curves[j](aa[j],bb[j]) for j in range(3)],1)
        se=float((tweedie(eq[hold],ye[hold])/ec).mean())
        sc=float((poisson(pc[hold]*aa,yc[hold])/cc).mean()) if counted else 0.
        scores.append(dict(gamma=gamma,energy_score=se,count_score=sc,score=se+sc))
    best=min(scores,key=lambda r:(r['score'],r['gamma']))
    # Treat numerical ties as ties, preferring the less adaptive candidate.
    best=next(r for r in scores if r['score']<=best['score']+1e-10*max(1,abs(best['score'])))
    gamma=best['gamma']
    return dict(a=(a**gamma).tolist(),b=(b**gamma).tolist(),fit_a=a.tolist(),fit_b=b.tolist(),gamma=gamma,
                validation_scores=scores,fit_start=dates[0],fit_end=dates[split-1],
                selection_start=dates[split],selection_end=dates[-1],fit_days=split,selection_days=n-split,
                fit_observed_counts=yc[fit].sum(0).tolist(),selection_observed_counts=yc[hold].sum(0).tolist(),
                count_pseudo_days=20,bounds=[.1,10.],count_available=counted,warnings=warnings,
                selection_seed=42,uses_A_B_labels=False,
                caveat='DEV was also used to select earlier auxiliary weights; this is reused development data, not a fresh confirmatory test.')

def budget_threshold(scores, fraction):
    """Strict threshold: DEV alerts never exceed floor(n*fraction), including ties."""
    s=np.asarray(scores,float)
    require(s.ndim==1 and len(s)>0 and np.isfinite(s).all() and 0<fraction<1, 'Invalid temporal budget')
    k=int(np.floor(len(s)*fraction))
    return float(np.sort(s)[-k-1]) if k<len(s) else float('-inf')

def invariance(raw, calibrated, volume):
    if 'count' not in raw:
        return dict(count_available=False)
    c=np.asarray(raw['count'],float); d=np.asarray(calibrated['count'],float); active=volume>0
    pc=c[:,:,active]; pd=d[:,:,active]
    sc=pc.sum(2,keepdims=True); sd=pd.sum(2,keepdims=True)
    shape_error=float(np.max(np.abs(pc/np.maximum(sc,1e-300)-pd/np.maximum(sd,1e-300))))
    # Sort once and test monotonicity and exact ties on calibrated densities.
    flips=0; ties=0
    for x,y in zip((pc/volume[active]).reshape(-1,active.sum()),(pd/volume[active]).reshape(-1,active.sum())):
        order=np.argsort(x,kind='stable'); dx=np.diff(x[order]); dy=np.diff(y[order])
        tolerance=1e-12*max(float(np.max(np.abs(y))),1e-300)
        flips+=int((dy < -tolerance).sum()); ties+=int(((dx==0)&(np.abs(dy)>tolerance)).sum())
    require(shape_error<1e-12 and flips==0 and ties==0,'Per-band count ranking changed')
    return dict(count_available=True,max_normalized_shape_error=shape_error,rank_reversals=flips,broken_ties=ties)
