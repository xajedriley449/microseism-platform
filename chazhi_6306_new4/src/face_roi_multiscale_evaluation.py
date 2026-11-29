"""冻结分布的多尺度ROI评价纯函数。"""
from __future__ import annotations
import math
import numpy as np
from training_face_relative_distribution import strict_cells

FULL_BUDGETS=(.001,.0025,.005,.01,.025,.05,.10)
ROI_BUDGETS=(.01,.025,.05,.10)
FIXED=(100_000.,500_000.,1_000_000.)
LEVELS={"C":(2,),"D":(3,),"C+D":(2,3)}

def roi_geometry(data,face,ranges):
 b,f,l,r=map(float,ranges);xm=strict_cells(data.x_edges,face["face_u_m"]-b,face["face_u_m"]+f,face["face_u_m"]);ym=strict_cells(data.y_edges,face["v_min_m"]-l,face["v_max_m"]+r)
 if not xm.any() or not ym.any():return None
 xi=np.flatnonzero(xm);yi=np.flatnonzero(ym)
 return {"xy_mask":ym[:,None]&xm[None,:],"design_x_min":face["face_u_m"]-b,"design_x_max":face["face_u_m"]+f,"design_y_min":face["v_min_m"]-l,"design_y_max":face["v_max_m"]+r,"actual_x_min":float(data.x_edges[xi[0]]),"actual_x_max":float(data.x_edges[xi[-1]+1]),"actual_y_min":float(data.y_edges[yi[0]]),"actual_y_max":float(data.y_edges[yi[-1]+1])}

def combine(mu,p4,levels):
 rate=float(np.asarray(mu)[list(levels)].sum())
 if rate<=0:return rate,None
 p=sum(float(mu[g])*np.asarray(p4[g],np.float64) for g in levels)/rate;p/=p.sum();return rate,p

def poisson(mu,n):
 if mu==0:return 0. if n==0 else "inf"
 return float(mu-n*math.log(mu)+math.lgamma(n+1))

def sorted_budget_hits(prob,volume,events,budgets,eligible=None):
 """一次排序派生多个预算；边界等密度组统一分数。"""
 p=np.asarray(prob,np.float64).ravel();v=np.asarray(volume,np.float64).ravel();ok=v>0
 if eligible is not None:ok &= np.asarray(eligible,bool).ravel()
 ids=np.flatnonzero(ok);total=float(v[ids].sum());dens=p[ids]/v[ids];order=np.argsort(-dens,kind="stable");ids=ids[order];dens=dens[order];vv=v[ids];cum=np.cumsum(vv)
 event_flat=np.array([np.ravel_multi_index((e[1],e[2],e[3]),prob.shape) for e in events],int);weights=np.array([e[4] for e in events],float);ed=p[event_flat]/v[event_flat] if len(events) else np.array([])
 out=[]
 for b in budgets:
  if b>total+1e-8:out.append(None);continue
  if b<=0 or not len(ids):out.append(0.);continue
  k=min(int(np.searchsorted(cum,b,"left")),len(ids)-1);bd=dens[k];before=dens>bd;tied=dens==bd;remain=b-float(vv[before].sum());frac=min(max(remain/float(vv[tied].sum()),0.),1.);out.append(float(weights[ed>bd].sum()+frac*weights[ed==bd].sum()))
 return out,total

def evaluate(method,seed,day,level,rate,prob,events,volume,rois,full_fraction=True):
 nall=float(sum(e[4] for e in events));metrics=[];budgets=[]
 if prob is None:
  metrics.append({"method":method,"seed":seed,"date":str(day),"level":level,"window":"full","N_all":nall,"mu_all":rate,"position_nll_sum":"inf" if nall else "NA","zero_rate":True});return metrics,budgets
 prob=np.asarray(prob,np.float64);prob/=prob.sum();pnll=-sum(e[4]*math.log(max(float(prob[e[1],e[2],e[3]]),1e-300)) for e in events) if nall else "NA"
 metrics.append({"method":method,"seed":seed,"date":str(day),"level":level,"window":"full","N_all":nall,"N_in":nall,"N_out":0,"mu_all":rate,"mu_in":rate,"mu_out":0,"p_R":1.,"position_nll_sum":pnll,"count_nll":poisson(rate,nall)})
 if nall:
  specs=[]
  if full_fraction:specs += [("fraction",q,q*volume.sum()) for q in FULL_BUDGETS]
  specs += [("fixed_m3",b,b) for b in FIXED]
  hits,total=sorted_budget_hits(prob,volume,events,[x[2] for x in specs])
  for x,h in zip(specs,hits):budgets.append({"method":method,"seed":seed,"date":str(day),"level":level,"scope":"full","window":"full","budget_kind":x[0],"budget":x[1],"budget_m3":x[2],"N_in_denominator":nall,"N_all_denominator":nall,"expected_hits":h,"applicable":h is not None})
 for name,roi in rois.items():
  mask=np.broadcast_to(roi["xy_mask"][None],prob.shape);inside=[e for e in events if roi["xy_mask"][e[2],e[3]]];nin=float(sum(e[4] for e in inside));nout=nall-nin;pr=float(prob[mask].sum());mi=rate*pr;mo=rate-mi;vr=float(volume[mask].sum());cond_nll=-sum(e[4]*math.log(max(float(prob[e[1],e[2],e[3]]/pr),1e-300)) for e in inside) if nin and pr>0 else ("inf" if nin else "NA");info=sum(e[4]*math.log(max(float(prob[e[1],e[2],e[3]]/pr),1e-300)/(float(volume[e[1],e[2],e[3]])/vr)) for e in inside) if nin and pr>0 else ("-inf" if nin else "NA")
  decomp=abs(float(pnll if pnll!="NA" else 0)+nin*math.log(max(pr,1e-300))-float(cond_nll)) if nin and cond_nll not in ("inf","NA") else "NA"
  metrics.append({"method":method,"seed":seed,"date":str(day),"level":level,"window":name,"N_all":nall,"N_in":nin,"N_out":nout,"mu_all":rate,"mu_in":mi,"mu_out":mo,"p_R":pr,"roi_volume_m3":vr,"conditional_nll_sum":cond_nll,"information_gain_sum":info,"roi_count_nll":poisson(mi,nin),"outside_count_nll":poisson(mo,nout),"decomposition_error":decomp})
  if nall:
   specs=[("fraction",q,q*vr) for q in ROI_BUDGETS]+[("fixed_m3",b,b) for b in FIXED];hits,total=sorted_budget_hits(prob,volume,inside,[x[2] for x in specs],mask)
   for x,h in zip(specs,hits):budgets.append({"method":method,"seed":seed,"date":str(day),"level":level,"scope":"roi","window":name,"budget_kind":x[0],"budget":x[1],"budget_m3":x[2],"N_in_denominator":nin,"N_all_denominator":nall,"expected_hits":0. if nin==0 and h is not None else h,"applicable":h is not None})
 return metrics,budgets