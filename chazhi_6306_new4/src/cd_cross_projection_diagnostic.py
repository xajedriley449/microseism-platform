"""共同三维概率场的投影、物理预算和条件轴诊断纯函数。"""
from __future__ import annotations
import numpy as np
from cd_location_history_diagnostic import tie_rank_interval,tie_fraction_selection

def projections(p3):
 p=np.asarray(p3,float);return p.sum(0),p.sum(1),p.sum(2) # XY, XZ[Z,X], YZ[Z,Y]
def event_view_values(p3,z,y,x):
 xy,xz,yz=projections(p3);return {'XY':xy[y,x],'XZ':xz[z,x],'YZ':yz[z,y],'XYZ':p3[z,y,x]}
def overlap_mass(prob,edges,true_value,radius):
 p=np.asarray(prob,float);e=np.asarray(edges,float);over=np.maximum(0,np.minimum(e[1:],true_value+radius)-np.maximum(e[:-1],true_value-radius));return float(np.sum(p*over/np.diff(e)))
def conditional_axis(prob,edges,true_value,index):
 p=np.asarray(prob,float);p=p/p.sum();w=np.diff(edges);density=p/w;peak=int(np.argmax(density));centers=(edges[:-1]+edges[1:])/2
 lo,hi=tie_rank_interval(p,w,(index,));return {'true_probability':float(p[index]),'density_peak_index':peak,'density_peak_distance':float(abs(centers[peak]-true_value)),'expected_absolute_error':float(np.sum(p*np.abs(centers-true_value))),'rank_low':lo,'rank_high':hi,'mass_10m':overlap_mass(p,edges,true_value,10),'mass_20m':overlap_mass(p,edges,true_value,20)}
def conditionals(p3,z,y,x):
 p=np.asarray(p3,float);xy,xz,yz=projections(p)
 return p[:,y,x]/xy[y,x],p[z,:,x]/xz[z,x],p[z,y,:]/yz[z,y,x] if yz.ndim==3 else p[z,y,:]/yz[z,y]
def hit_value(prob,measure,index,budget):return float(tie_fraction_selection(prob,measure,budget)[index])