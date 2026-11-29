"""Frozen TRAIN-only gradient diagnostics; no optimizer, no parameter updates."""
import numpy as np
import torch
from .common import history_batch,objective,require,state_digest


def sample_strata(stage,train,limit=128,seed=6306):
    y=stage['labels']['xy'][train].sum((1,2))>0;rng=np.random.default_rng(seed)
    pos=train[y];neg=train[~y]
    if limit:
        require(limit>=2,'Gradient days must be zero (all) or >=2')
        npos=min(len(pos),max(1,limit//2));nneg=min(len(neg),max(1,limit-npos))
        pos=np.sort(rng.choice(pos,npos,replace=False));neg=np.sort(rng.choice(neg,nneg,replace=False))
    return {'positive':pos,'negative':neg},float(y.mean())


def compare_vectors(vectors,weights):
    result=[];norms={k:float(torch.linalg.vector_norm(v)) for k,v in vectors.items()}
    for a,b in [('primary','spatial'),('primary','temporal'),('spatial','temporal')]:
        dot=float(torch.dot(vectors[a],vectors[b]));den=norms[a]*norms[b]
        result.append(dict(left=a,right=b,norm_left=norms[a],norm_right=norms[b],
            cosine=dot/den if den>1e-20 else None,dot=dot,
            weighted_right_over_primary=weights[b]*norms[b]/max(norms['primary'],1e-20),
            opposing=bool(dot<0)))
    g=vectors['primary']+weights['spatial']*vectors['spatial']+weights['temporal']*vectors['temporal']
    d=float(torch.dot(vectors['primary'],g))
    result.append(dict(left='primary',right='weighted_total',norm_left=norms['primary'],norm_right=float(g.norm()),
        cosine=d/(norms['primary']*float(g.norm())) if norms['primary']*float(g.norm())>1e-20 else None,
        dot=d,weighted_right_over_primary=float(g.norm())/max(norms['primary'],1e-20),opposing=bool(d<0)))
    return result


def diagnose_gradients(model,stage,train,stats,weights,device,batch=4,limit=128):
    before=state_digest(model);model.eval()
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];params=[p for _,p in named]
    shared=torch.cat([torch.full((p.numel(),),n.startswith(('encoders.','fusion.')),dtype=torch.bool) for n,p in named])
    masks={k:torch.as_tensor(v,device=device) for k,v in stage['masks'].items()}
    strata,prevalence=sample_strata(stage,train,limit);means={};rows=[]
    for stratum,ids in strata.items():
        require(len(ids)>0,'Need positive and negative gradient samples')
        totals={k:torch.zeros(sum(p.numel() for p in params),dtype=torch.float64) for k in ('primary','spatial','temporal')}
        for start in range(0,len(ids),batch):
            ix=ids[start:start+batch]
            x={k:torch.from_numpy(v).to(device) for k,v in history_batch(stage['views'],ix).items()}
            y={k:torch.from_numpy(v[ix]).to(device) for k,v in stage['labels'].items()}
            _,parts=objective(model(x),y,masks,stats,*weights)
            for j,k in enumerate(totals):
                grads=torch.autograd.grad(parts[k],params,retain_graph=j<2,allow_unused=True)
                flat=torch.cat([(g.detach().flatten() if g is not None else torch.zeros_like(p).flatten()).cpu().double() for g,p in zip(grads,params)])
                require(bool(torch.isfinite(flat).all()),'Nonfinite gradient')
                totals[k]+=flat*len(ix)/len(ids)
        means[stratum]=totals
    means['prevalence_weighted']={k:prevalence*means['positive'][k]+(1-prevalence)*means['negative'][k] for k in means['positive']}
    for stratum,vectors in means.items():
        for scope,mask in [('all',torch.ones_like(shared)),('shared_encoder_fusion',shared)]:
            for row in compare_vectors({k:v[mask] for k,v in vectors.items()},dict(primary=1.,spatial=weights[0],temporal=weights[1])):
                rows.append(dict(stratum=stratum,scope=scope,**row))
    require(state_digest(model)==before,'Gradient diagnostic changed model')
    require(all(p.grad is None for p in params),'Unexpected parameter .grad accumulation')
    return rows,dict(sample_ids={k:v.tolist() for k,v in strata.items()},train_positive_fraction=prevalence,
        sample_seed=6306,limit_days=limit,model_unchanged=True,
        interpretation='Mean-loss gradients, before clipping/AdamW. Cosine describes local alignment, not causal proof. Negative days are sampled unless limit=0.')
