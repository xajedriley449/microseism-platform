"""纯XY冻结结果的只读空间验收原语。"""
import hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,label

def sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def integer_smoothing_audit(a,sigma=16.):
    a=np.asarray(a); old=gaussian_filter(a,sigma,mode='constant',truncate=4.)
    ref=gaussian_filter(a.astype(np.float64),sigma,mode='constant',truncate=4.)
    return old,ref,{'input_dtype':str(a.dtype),'implemented_dtype':str(old.dtype),
      'input_mass':float(a.sum()),'implemented_mass':float(old.sum()),'float_reference_mass':float(ref.sum()),
      'implemented_nonzero_fraction':float(np.mean(old!=0)),'float_reference_nonzero_fraction':float(np.mean(ref!=0)),
      'max_abs_integer_float_difference':float(np.max(np.abs(old.astype(float)-ref)))}

def boundary_length(mask,dx=5.,dy=5.):
    m=np.asarray(mask,bool); return float((m[:,0].sum()+m[:,-1].sum())*dy+(m[0].sum()+m[-1].sum())*dx+
      np.logical_xor(m[:,1:],m[:,:-1]).sum()*dy+np.logical_xor(m[1:],m[:-1]).sum()*dx)

def region_geometry(mask,prob,connectivity=4,cell_area=25.):
    m=np.asarray(mask,bool); structure=np.array([[0,1,0],[1,1,1],[0,1,0]]) if connectivity==4 else np.ones((3,3),int)
    lab,n=label(m,structure); sizes=np.bincount(lab.ravel())[1:]
    return {'connectivity':connectivity,'components':int(n),'actual_area_m2':float(m.sum()*cell_area),
      'largest_component_area_fraction':float(sizes.max()/m.sum()) if m.any() else np.nan,
      'small_component_area_fraction':float(sizes[sizes<=4].sum()/m.sum()) if m.any() else np.nan,
      'boundary_length_m':boundary_length(m),'selected_probability_mass':float(np.asarray(prob)[m].sum())}

def rank_area(prob,y,x,cell_area=25.,tol=1e-12):
    p=np.asarray(prob,float); density=p.ravel()/cell_area; target=density[np.ravel_multi_index((y,x),p.shape)]
    high=density>target+tol; tie=np.isclose(density,target,rtol=tol,atol=tol)
    before=high.sum()*cell_area; tied=tie.sum()*cell_area; flat=np.ravel_multi_index((y,x),p.shape)
    tie_before=np.sum(tie & (np.arange(p.size)<flat))*cell_area
    total=p.size*cell_area
    return {'area_lower_fraction':before/total,'area_upper_fraction':(before+tied)/total,
      'area_fixed_fraction':(before+tie_before+cell_area)/total,'area_lower_m2':before,'area_upper_m2':before+tied}

def full_month_bootstrap(events,months,comparisons,metrics,n=1000,seed=42,index_method='P'):
    """完整月份簇配对bootstrap；P90逐法重算后相减。"""
    rng=np.random.default_rng(seed); by={(r['source_row'],r['method']):r for r in events}; ids=sorted({r['source_row'] for r in events})
    month_ids={m:[s for s in ids if by[(s,index_method)]['month']==m] for m in months}; out=[]; sample_hash=hashlib.sha256()
    for left,right in comparisons:
      for metric in metrics:
        vals=[]; zero=0
        for _ in range(n):
          draw=list(rng.choice(months,len(months),replace=True)); sample_hash.update(('|'.join(draw)+'\n').encode()); ss=[s for m in draw for s in month_ids[m]]
          if not ss: zero+=1; vals.append(np.nan); continue
          source=metric.replace('distance_p90_source_','distance_');a=np.array([float(by[(s,left)][source]) for s in ss]); b=np.array([float(by[(s,right)][source]) for s in ss])
          vals.append(float(np.percentile(a,90)-np.percentile(b,90)) if metric.startswith('distance_p90_source_') else float(np.mean(a-b)))
        z=np.asarray(vals,float); valid=z[np.isfinite(z)];
        point_ids=[s for m in months for s in month_ids[m]]; a=np.array([float(by[(s,left)][metric.replace('distance_p90_source_','distance_')]) for s in point_ids]);b=np.array([float(by[(s,right)][metric.replace('distance_p90_source_','distance_')]) for s in point_ids])
        point=float(np.percentile(a,90)-np.percentile(b,90)) if metric.startswith('distance_p90_source_') else float(np.mean(a-b))
        lo,md,hi=np.quantile(valid,[.025,.5,.975])
        out.append({'comparison':left+'-'+right,'metric':metric,'point_estimate':point,'ci_low':lo,'bootstrap_median':md,'ci_high':hi,'zero_event_resamples':zero,'valid_resamples':len(valid)})
    return out,sample_hash.hexdigest()