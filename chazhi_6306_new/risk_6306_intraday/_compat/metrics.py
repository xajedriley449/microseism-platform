"""Physical-budget selection, event-weighted scores and causal reference fields.
Array axes: T,Z,Y,X. Rankings use expected-count density for volume budgets.
AP uses expected counts, matching the original occupancy ranking.
"""
import numpy as np
from scipy.special import gammaln
from sklearn.metrics import average_precision_score
EPS = 1e-12
BUDGETS = (.01, .025, .05, .10, .20)
METHODS = ('learned', 'fixed_time', 'uniform_time', 'independent_time', 'fixed_z', 'train_static', 'recent10')


def check(a, message):
    if not a: raise ValueError(message)


def physical_weights(area, z_edges, time_edges):
    a = np.asarray(area, float); dz = np.diff(z_edges); dt = np.diff(time_edges)
    check(a.ndim == 2 and np.isfinite(a).all() and (a >= 0).all() and a.sum() > 0, 'Invalid area')
    check(np.all(dz > 0) and np.all(dt > 0), 'Invalid Z/T boundaries')
    v = dz[:, None, None] * a
    w = dt[:, None, None, None] * v
    return a, v, w


def normalized(a):
    a = np.asarray(a, float)
    check(np.isfinite(a).all() and (a >= 0).all() and a.sum() > 0, 'Cannot normalize an empty/invalid distribution')
    return a / a.sum()


def budget_weights(rate, measure, budgets=BUDGETS):
    """Exact expected physical budget; all exact-score ties share one fraction.
    A partially selected cell represents randomized cell selection, not known
    within-cell event position. Zero-measure cells never participate.
    """
    r, w = np.asarray(rate, float), np.asarray(measure, float)
    check(r.shape == w.shape and np.isfinite(r).all() and (r >= 0).all(), 'Bad rate/measure')
    valid = w.ravel() > 0; indices = np.flatnonzero(valid)
    score = r.ravel()[indices] / w.ravel()[indices]
    order = np.argsort(-score, kind='stable'); ix = indices[order]; s = score[order]
    start = np.r_[0, np.flatnonzero(s[1:] != s[:-1])+1]
    mass = np.add.reduceat(w.ravel()[ix], start); before = np.r_[0, np.cumsum(mass)[:-1]]
    lengths = np.diff(np.r_[start, len(ix)])
    result = {}
    for b in budgets:
        check(0 < b <= 1, 'Budget must be in (0,1]')
        fractions = np.clip((b*w.sum()-before)/mass, 0, 1)
        chosen = np.zeros(r.size); chosen[ix] = np.repeat(fractions, lengths)
        chosen = chosen.reshape(r.shape)
        np.testing.assert_allclose((chosen*w).sum(), b*w.sum(), rtol=1e-10, atol=1e-8)
        result[b] = chosen
    return result


def ap(count, score):
    y = np.asarray(count).ravel() > 0
    return float(average_precision_score(y, np.asarray(score).ravel())) if y.any() else np.nan


def tie_rank(score, index):
    s = np.asarray(score).ravel(); v = s[index]
    return float(1 + (s > v).sum() + ((s == v).sum()-1)/2)


def top_hit(q, counts):
    top = np.asarray(q) == np.max(q)
    return float(np.asarray(counts)[top].sum()/top.sum())


def fit_priors(train_counts, volume, train_days):
    """One fixed pseudo-event spread by physical volume; no evaluation fitting."""
    n = np.asarray(train_counts, float)
    check(n.shape == volume.shape and train_days > 0, 'Invalid training prior')
    q = normalized(n + normalized(volume))
    return dict(q=q, time=q.sum((1,2,3)), z=q.sum((0,2,3)),
                mean=float(n.sum()/train_days), alpha=1.0, train_days=int(train_days), events=int(n.sum()))


def reference_fields(rate, prior, recent_counts, recent_days=10):
    r = np.asarray(rate, float); total = r.sum(); xyz = r.sum(0)
    qt = normalized(r.sum((1,2,3))) if total > 0 else prior['time']
    txy = r.sum(1)
    # The recent baseline only uses counts from target-10 through target-1.
    recent = np.asarray(recent_counts, float)
    check(recent.shape == r.shape and recent_days > 0, 'Invalid recent baseline')
    yield 'learned', r
    yield 'fixed_time', prior['time'][:,None,None,None] * xyz[None]
    yield 'uniform_time', np.ones(r.shape[0])[:,None,None,None]/r.shape[0] * xyz[None]
    yield 'independent_time', qt[:,None,None,None] * xyz[None]
    yield 'fixed_z', prior['z'][None,:,None,None] * txy[:,None]
    yield 'train_static', prior['mean'] * prior['q']
    # one prior day of pseudo-count, fixed before evaluation
    yield 'recent10', (recent + prior['mean']*prior['q'])/(recent_days+1)


def evaluate_day(rate, counts, measures, budgets=BUDGETS):
    r, n = np.asarray(rate, float), np.asarray(counts, float)
    a, v, w = measures; active = w > 0
    check(r.shape == n.shape == w.shape, 'Field axes/shape mismatch')
    check(np.isfinite(r).all() and (r >= 0).all() and (r[~active] == 0).all(), 'Invalid predicted field')
    check(np.isfinite(n).all() and (n >= 0).all() and (n == np.floor(n)).all() and (n[~active] == 0).all(), 'Invalid counts')
    total = float(r.sum()); ne = int(n.sum()); positive = n > 0
    check(total > 0, 'Zero predicted total: conditional distribution undefined')
    q = r/total; xyz, t, z = q.sum(0), q.sum((1,2,3)), q.sum((0,2,3))
    nx, nt, nz = n.sum(0), n.sum((1,2,3)), n.sum((0,2,3))
    def nll(p,c): return float(-(c[c>0]*np.log(np.maximum(p[c>0],EPS))).sum())
    row = dict(events=ne, predicted_count=total, day_probability=float(-np.expm1(-total)),
               day_brier=float((-np.expm1(-total)-int(ne>0))**2),
               poisson_nll=float(total + (-n[positive]*np.log(np.maximum(r[positive],EPS))+gammaln(n[positive]+1)).sum()),
               joint_nll_sum=nll(q,n), xyz_nll_sum=nll(xyz,nx), time_nll_sum=nll(t,nt), z_nll_sum=nll(z,nz),
               time_top1_hits=top_hit(t,nt), time_top1_bin=int(np.argmax(t)), time_top_ties=int((t==t.max()).sum()))
    row['time_given_xyz_nll_sum'] = row['joint_nll_sum']-row['xyz_nll_sum']
    row['xyz_given_time_nll_sum'] = row['joint_nll_sum']-row['time_nll_sum']
    selections = {}
    for dim, rr, nn, measure in [('xy',r.sum((0,1)),n.sum((0,1)),a),('xyz',r.sum(0),nx,v),('txyz',r,n,w)]:
        selections[dim] = budget_weights(rr,measure,budgets)
        for b, choose in selections[dim].items():
            row[f'{dim}_hits_{b:g}'] = float((choose*nn).sum())
    rows = []
    for ti,zi,yi,xi in np.argwhere(positive):
        idx = (ti,zi,yi,xi); index = np.ravel_multi_index(idx,r.shape)
        xyzidx = np.ravel_multi_index((zi,yi,xi),xyz.shape)
        density = np.divide(r,w,out=np.full_like(r,-np.inf),where=active)
        xyz_density = np.divide(r.sum(0),v,out=np.full_like(v,-np.inf),where=v>0)
        e = dict(t_bin=int(ti),z_bin=int(zi),y_bin=int(yi),x_bin=int(xi),events=int(n[idx]),
                 joint_probability=float(q[idx]), xyz_probability=float(xyz[zi,yi,xi]),
                 time_probability=float(t[ti]),z_probability=float(z[zi]),
                 time_given_xyz_probability=float(q[idx]/max(xyz[zi,yi,xi],EPS)),
                 joint_nll=-float(np.log(max(q[idx],EPS))),xyz_nll=-float(np.log(max(xyz[zi,yi,xi],EPS))),
                 time_nll=-float(np.log(max(t[ti],EPS))),
                 xyz_density_midrank=tie_rank(xyz_density,xyzidx),txyz_density_midrank=tie_rank(density,index))
        for dim, coordinate in [('xy',(yi,xi)),('xyz',(zi,yi,xi)),('txyz',idx)]:
            for b,s in selections[dim].items(): e[f'{dim}_selected_{b:g}']=float(s[coordinate])
        rows.append(e)
    return row, rows


def paired_block_interval(dates, differences, counts, block_days=14, repeats=2000, seed=6306):
    """Event-weighted paired difference, calendar blocks; no retraining uncertainty."""
    d=np.asarray(dates,dtype='datetime64[D]').astype('int64'); x=np.asarray(differences,float); n=np.asarray(counts,float)
    block=(d-d.min())//block_days; keys=np.unique(block)
    bx=np.array([x[block==k].sum() for k in keys]); bn=np.array([n[block==k].sum() for k in keys])
    rng=np.random.default_rng(seed); draws=rng.integers(0,len(keys),(repeats,len(keys)))
    den=bn[draws].sum(1); good=den>0; values=bx[draws][good].sum(1)/den[good]
    return dict(delta=float(x.sum()/n.sum()) if n.sum() else None,
                lower=float(np.quantile(values,.025)) if len(values) else None,
                upper=float(np.quantile(values,.975)) if len(values) else None,
                zero_event_resamples=int((~good).sum()),block_days=block_days,repeats=repeats)
