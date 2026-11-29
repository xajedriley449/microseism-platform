"""固定工作面相对距离边缘辅助监督原语。"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import torch

EDGES=(0.,20.,50.,100.,200.,float('inf'))

def distance_band_ids(data, face_path):
    with Path(face_path).open(encoding='utf-8-sig',newline='') as f: face={r['source_day']:r for r in csv.DictReader(f)}
    xc=(data.x_edges[:-1]+data.x_edges[1:])/2;yc=(data.y_edges[:-1]+data.y_edges[1:])/2;Y,X=np.meshgrid(yc,xc,indexing='ij')
    ids=np.full((len(data.days),*X.shape),-1,np.int8);valid=np.zeros(len(data.days),bool);audit=[]
    for i,d in enumerate(data.days):
        r=face.get(str(d));ok=bool(r and r['chainage_status']=='reported_valid' and r.get('interpolated','0') not in ('1','true'))
        if ok:
            u=float(r['face_u_m']);lo=float(r['v_min_m']);hi=float(r['v_max_m']);dist=np.hypot(X-u,np.maximum.reduce([lo-Y,np.zeros_like(Y),Y-hi]));ids[i]=np.searchsorted(EDGES,dist,side='right')-1;valid[i]=True
        audit.append({'date':d,'geometry_valid':int(ok),'interpolated':int(bool(r and r.get('interpolated','0') in ('1','true')))})
    return ids,valid,audit

def margin_numerator(logp, counts, band_ids, valid):
    """返回距离带NLL分子与有效辅助事件数；logp/counts均[B,H,W]。"""
    total=logp.new_zeros(());events=logp.new_zeros(())
    for i in range(len(logp)):
        if not bool(valid[i]):continue
        for b in range(5):
            mask=band_ids[i]==b;c=counts[i][mask].sum()
            if bool(c>0):
                if not bool(mask.any()):raise AssertionError('positive count in empty band')
                total=total-c*torch.logsumexp(logp[i][mask].float(),0);events=events+c
    return total,events

def total_loss(logp,counts,band_ids,valid,weight=.5):
    den=counts.sum().float();xy=-(counts*logp).sum().float();dist,aux=margin_numerator(logp,counts,band_ids,valid)
    return xy/den,dist/den,(xy+weight*dist)/den,den,aux