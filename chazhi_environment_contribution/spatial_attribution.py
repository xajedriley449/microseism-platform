"""Held-out group ablation and exact group Shapley for conditional XYZ."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from fields import COLUMNS, GROUPS
from site_data import HERE

MASKS = tuple(range(2**len(GROUPS)))
ARM_NAMES = {m: "+".join(g for bit,g in enumerate(GROUPS) if m & (1<<bit)) or "baseline" for m in MASKS}
ARM_NAMES[MASKS[-1]] = "full"


def quadrature(day, observed, count, seed):
    rng = np.random.default_rng(seed + int(day))
    strata = (np.arange(count)+rng.random(count))/count
    cumulative = np.cumsum(observed.mass,dtype=np.float64)
    cumulative /= cumulative[-1]
    rows = np.searchsorted(cumulative, strata)
    return observed.features[rows], observed.features[observed.targets].sum(axis=0), len(observed.targets)


def summarize_inputs(records):
    return (np.stack([r[0] for r in records]),
            np.stack([r[1] for r in records]),
            np.array([r[2] for r in records], dtype=float))


def fit_models(train, validation, groups):
    x_train, y_train, n_train = summarize_inputs(train)
    x_val, y_val, n_val = summarize_inputs(validation)
    p = x_train.shape[2]
    matrix = np.zeros((p,len(MASKS)), dtype=np.float32)
    diagnostics = [{"mask":0,"arm":"baseline","ridge":"off","validation_delta":0.0}]
    for mask in MASKS[1:]:
        cols = np.concatenate([groups[g] for i,g in enumerate(GROUPS) if mask & (1<<i)])
        x = np.ascontiguousarray(x_train[:,:,cols], dtype=np.float64)
        y = y_train[:,cols].sum(axis=0) / n_train.sum()
        a = np.ascontiguousarray(x_val[:,:,cols], dtype=np.float64)
        b = y_val[:,cols].sum(axis=0) / n_val.sum()
        n = n_train/n_train.sum()
        nv = n_val/n_val.sum()
        uniform_log = np.log(x.shape[1])

        def objective(beta, l2):
            logits = x @ beta
            normalizer = logsumexp(logits, axis=1)
            expected = np.einsum("ij,ijk->k",np.exp(logits-normalizer[:,None])*n[:,None],x)
            return (n @ (normalizer-uniform_log) - y @ beta + l2/2*(beta@beta),
                    expected-y+l2*beta)

        candidates = [(0.0, "off", np.zeros(len(cols)))]
        for l2 in (0.03,0.3):
            fit = minimize(objective, np.zeros(len(cols)), args=(l2,), jac=True,
                           method="L-BFGS-B", options={"maxiter":50,"gtol":1e-6})
            if not fit.success or not np.isfinite(fit.fun):
                raise RuntimeError(f"bad spatial fit {mask}/{l2}: {fit.message}")
            beta = fit.x
            score = nv @ (logsumexp(a@beta,axis=1)-np.log(a.shape[1]))-b@beta
            candidates.append((score,l2,beta))
        score,ridge,beta = min(candidates, key=lambda x:round(float(x[0]),9))
        matrix[cols,mask] = beta
        diagnostics.append({"mask":mask,"arm":ARM_NAMES[mask],"ridge":ridge,
                            "validation_delta":float(score),
                            **{str(c):float(v) for c,v in zip(cols,beta)}})
    return matrix, diagnostics


def exact_scores(observation, coefficients, volume):
    logits = observation.features @ coefficients
    log_mass = np.log(observation.mass)
    logits += log_mass[:,None]
    selected = logits[observation.targets]
    normalizers = logsumexp(logits,axis=0)
    nll = normalizers[None,:]-selected
    sizes = tuple(max(1,int(len(logits)*budget)) for budget in (.01,.025,.10))
    indices = [len(logits)-s for s in sizes]
    boundaries = np.partition(logits,indices,axis=0)[indices]
    hits = selected[:,:,None] > boundaries.T[None,:,:]
    # Stable ascending flattened-grid order resolves exact equal values.
    for i, (size,bound) in enumerate(zip(sizes,boundaries,strict=True)):
        for j in np.where(np.any(selected == bound[None,:],axis=0))[0]:
            column = logits[:,j]
            left = size - np.count_nonzero(column>bound[j])
            prefix = np.cumsum(column==bound[j])
            ties = (selected[:,j]==bound[j]) & (prefix[observation.targets]<=left)
            hits[:,j,i] |= ties
    return nll, nll+np.log(volume), hits


def shapley_by_observation(loss):
    out = np.zeros((len(loss),len(GROUPS)))
    players = len(GROUPS)
    for i in range(players):
        for mask in MASKS:
            if mask & (1<<i):
                continue
            n = mask.bit_count()
            weight = 1 / (players*math.comb(players-1,n))
            out[:,i] += weight*(loss[:,mask]-loss[:,mask|(1<<i)])
    np.testing.assert_allclose(out.sum(axis=1), loss[:,0]-loss[:,-1], rtol=2e-5, atol=1e-6)
    return out


def intervals(rows, days, seed=613):
    if not len(rows):
        return np.full(rows.shape[1],np.nan), np.full(rows.shape[1],np.nan)
    _, block = np.unique((days-days.min())//14,return_inverse=True)
    sizes = np.bincount(block)
    if len(sizes)<3:
        return np.full(rows.shape[1],np.nan), np.full(rows.shape[1],np.nan)
    sums = np.column_stack([np.bincount(block,weights=v) for v in rows.T])
    indices = np.random.default_rng(seed).integers(0,len(sizes),(1200,len(sizes)))
    boot = sums[indices].sum(axis=1)/sizes[indices].sum(axis=1)[:,None]
    return np.quantile(boot,[.025,.975],axis=0)


def evaluate_spatial(site, ordinals, losses, hits, density):
    low, high = intervals(losses[:,[0]]-losses,ordinals)
    summary = [{"site":site,"arm":ARM_NAMES[m],"mask":m,"events":len(losses),
                "mass_nll":float(losses[:,m].mean()),"density_nll_per_m3":float(density[:,m].mean()),
                "hit_1pct":int(hits[:,m,0].sum()),"hit_2_5pct":int(hits[:,m,1].sum()),
                "hit_10pct":int(hits[:,m,2].sum()),
                "nll_gain_vs_baseline":float((losses[:,0]-losses[:,m]).mean()),
                "gain_ci_low":low[m],"gain_ci_high":high[m]}
                for m in MASKS]
    contribution = shapley_by_observation(losses)
    lo, hi = intervals(contribution,ordinals)
    attribution = [{"site":site,"group":g,"shapley_nll_gain":contribution[:,i].mean(),
                    "gain_ci_low":lo[i],"gain_ci_high":hi[i],"events":len(losses)}
                   for i,g in enumerate(GROUPS)]
    return summary, attribution
